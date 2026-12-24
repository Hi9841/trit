//! Whisper's decoder on a GPU: with CUDA next to an encoder of its own, and with
//! Vulkan or DirectX 12 after the encoder of `CpuWhisper`. When a step fails, the
//! caller reads the tokens of the window again on the CPU.

use super::{Buf, Config, CpuWhisper, PromptReq, StepReq, Whisper};
use crate::cpu::gemm::Dense;
use crate::cpu::team;
use crate::cpu::tensors::Tensors;
use crate::gpu::cuda::audio_encoder::CudaAudioEncoder;
use crate::gpu::cuda::whisper_decoder as cuda;
use crate::gpu::encoder::Mat;
use crate::gpu::host::HostMat;
use crate::gpu::whisper_decoder as wgpu;
use crate::gpu::{audio_encoder, try_run};
use crate::layers::Norm;
use crate::models::files::Files;
use crate::models::parts::beam::StepOut;
use crate::models::parts::silence::Thinned;
use crate::{Device, Precision};
use parking_lot::{Mutex, MutexGuard};
use std::sync::Arc;

pub(super) struct Engine {
    on: Backend,
    /// The decoder has the state of one window. Calls that ran together took it
    /// from each other and began again on the CPU.
    window: Mutex<()>,
}

enum Backend {
    Cuda(Box<(CudaAudioEncoder, cuda::WhisperCudaDecoder)>),
    Wgpu(Box<wgpu::WhisperDecoder>),
}

/// Where the GPU holds a session, and what the CPU needs to take over.
#[derive(Clone)]
pub(super) struct Place {
    /// Window slot in `0..batch_capacity` (`0` for single-window runs).
    batch_slot: usize,
    slot: u32,
    window: u64,
    mel: Arc<[f32]>,
    tokens: Vec<usize>,
}

impl Place {
    pub(super) fn rewind(&mut self, position: usize) {
        self.tokens.truncate(position);
    }

    pub(super) fn mel(&self) -> &Arc<[f32]> {
        &self.mel
    }

    pub(super) fn into_parts(self) -> (Arc<[f32]>, Vec<usize>) {
        (self.mel, self.tokens)
    }
}

impl Engine {
    /// The model on CUDA, straight from its files.
    pub(super) fn cuda(
        files: &Files,
        precision: Precision,
        c: &Config,
        device: Device,
    ) -> Option<Self> {
        if device != Device::Gpu || !crate::gpu::is_cuda_active() {
            return None;
        }
        let tensors = files.tensors(precision, Device::Cpu);
        Self::load_cuda(&tensors.ok()?, c)
            .inspect_err(|error| crate::gpu::log_fallback(error))
            .ok()
    }

    /// The decoder of `cpu` on Vulkan or DirectX 12, when its encoder is there.
    pub(super) fn wgpu(cpu: &CpuWhisper, c: &Config) -> Option<Self> {
        let encoder = cpu.encoder.on_gpu()?;
        // Not a failure: small models have f16 weights, for the CPU.
        Self::load_wgpu(cpu, encoder, c)
            .inspect_err(|why| crate::log(&format!("the decoder runs on the CPU: {why}")))
            .ok()
    }

    fn new(on: Backend) -> Self {
        let window = Mutex::new(());
        Self { on, window }
    }

    fn load_wgpu(
        cpu: &CpuWhisper,
        encoder: &audio_encoder::AudioEncoder,
        c: &Config,
    ) -> Result<Self, String> {
        let mat = |layer: &Dense| layer.gpu_mat().ok_or("a decoder layer has no GPU weights");
        let uploads = cpu
            .decoder
            .iter()
            .map(|l| {
                Ok(wgpu::LayerUpload {
                    norms: [&l.norm_self, &l.norm_cross, &l.norm_ffn].map(Norm::parts),
                    qkv: mat(&l.self_qkv)?,
                    out: mat(&l.self_out)?,
                    cross_q: mat(&l.cross_q)?,
                    cross_out: mat(&l.cross_out)?,
                    fc1: mat(&l.fc1)?,
                    fc2: mat(&l.fc2)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let cfg = wgpu::Cfg {
            d: size(c.d)?,
            heads: size(c.decoder_heads)?,
            ffn: size(c.decoder_ffn)?,
            vocab: size(c.vocab)?,
            positions: size(c.positions)?,
            max_tokens: size(c.max_tokens)?,
        };
        let head = cpu.embed.gpu_table()?;
        let last = cpu.decoder_norm.parts();
        let decoder = wgpu::WhisperDecoder::build(cfg, encoder, head, last, uploads)?;
        Ok(Self::new(Backend::Wgpu(Box::new(decoder))))
    }

    fn load_cuda(t: &Tensors, c: &Config) -> Result<Self, String> {
        let gpu = crate::gpu::cuda::CudaGpu::get()?;
        if c.decoder_layers == 0
            || !gpu.supports_cooperative_launch()
            || !c.decoder_ffn.is_multiple_of(8)
        {
            return Err("this decoder of Whisper does not run on CUDA".into());
        }
        let d = c.d;
        let cfg = cuda::Cfg {
            d: size(d)?,
            heads: size(c.decoder_heads)?,
            ffn: size(c.decoder_ffn)?,
            vocab: size(c.vocab)?,
            positions: size(c.positions)?,
            max_tokens: size(c.max_tokens)?,
        };
        cuda::WhisperCudaDecoder::check_budget(cfg, c.decoder_layers)?;
        let norm = |name: String| Norm::load(t, &name, d);
        let load = |parts: &[(&str, usize)], k| HostMat::load(t, parts, k);

        let of = |i: usize, name: &str| format!("model.encoder.layers.{i}.{name}");
        let norms = (0..c.encoder_layers)
            .map(|i| {
                Ok([
                    norm(of(i, "self_attn_layer_norm"))?,
                    norm(of(i, "final_layer_norm"))?,
                ])
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mats = read_mats::<4>(c.encoder_layers, |i, which| {
            let own = |name: &str| of(i, &format!("self_attn.{name}_proj"));
            match which {
                0 => load(&[(&own("q"), d), (&own("k"), d), (&own("v"), d)], d),
                1 => load(&[(&own("out"), d)], d),
                2 => load(&[(&of(i, "fc1"), c.encoder_ffn)], d),
                _ => load(&[(&of(i, "fc2"), d)], c.encoder_ffn),
            }
        })?;
        let uploads = norms.iter().zip(mats).map(|(norms, [qkv, out, fc1, fc2])| {
            audio_encoder::LayerUpload {
                norm_attn: norms[0].parts(),
                norm_ffn: norms[1].parts(),
                qkv,
                out,
                fc1,
                fc2,
            }
        });
        let encoder = CudaAudioEncoder::build(
            audio_encoder::Cfg {
                mels: size(c.mels)?,
                d: size(d)?,
                heads: size(c.encoder_heads)?,
                ffn: size(c.encoder_ffn)?,
                positions: size(c.positions)?,
                keep: 1,
            },
            load(&[("model.encoder.conv1", d)], 3 * c.mels)?.upload()?,
            load(&[("model.encoder.conv2", d)], 3 * d)?.upload()?,
            &t.f32_len("model.encoder.embed_positions.weight", c.positions * d)?,
            uploads.collect(),
            norm("model.encoder.layer_norm".into())?.parts(),
        )?;

        let of = |i: usize, name: &str| format!("model.decoder.layers.{i}.{name}");
        let norms = (0..c.decoder_layers)
            .map(|i| {
                Ok([
                    norm(of(i, "self_attn_layer_norm"))?,
                    norm(of(i, "encoder_attn_layer_norm"))?,
                    norm(of(i, "final_layer_norm"))?,
                ])
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mats = read_mats::<7>(c.decoder_layers, |i, which| {
            let own = |name: &str| of(i, &format!("self_attn.{name}_proj"));
            let cross = |name: &str| of(i, &format!("encoder_attn.{name}_proj"));
            match which {
                0 => load(&[(&cross("k"), d), (&cross("v"), d)], d),
                1 => load(&[(&own("q"), d), (&own("k"), d), (&own("v"), d)], d),
                2 => load(&[(&own("out"), d)], d),
                3 => load(&[(&cross("q"), d)], d),
                4 => load(&[(&cross("out"), d)], d),
                5 => load(&[(&of(i, "fc1"), c.decoder_ffn)], d),
                _ => load(&[(&of(i, "fc2"), d)], c.decoder_ffn),
            }
        })?;
        let mut cross_kv = Vec::with_capacity(c.decoder_layers);
        let mut uploads = Vec::with_capacity(c.decoder_layers);
        for (norms, mats) in norms.iter().zip(mats) {
            let [kv, self_qkv, self_out, cross_q, cross_out, fc1, fc2] = mats;
            cross_kv.push(kv);
            uploads.push(cuda::LayerUpload {
                norm_self: norms[0].parts(),
                self_qkv,
                self_out,
                norm_cross: norms[1].parts(),
                cross_q,
                cross_out,
                norm_ffn: norms[2].parts(),
                fc1,
                fc2,
            });
        }
        encoder.attach_cross_kv(cross_kv)?;
        let table = [("model.decoder.embed_tokens", c.vocab)];
        let decoder = cuda::WhisperCudaDecoder::build(
            cfg,
            HostMat::stored(t, &table, d, false)?,
            &t.f32_len("model.decoder.embed_positions.weight", c.max_tokens * d)?,
            norm("model.decoder.layer_norm".into())?.parts(),
            uploads,
        )?;
        Ok(Self::new(Backend::Cuda(Box::new((encoder, decoder)))))
    }

    pub(super) fn window(&self) -> MutexGuard<'_, ()> {
        self.window.lock()
    }

    /// The tokens that no step offers: `blocked`, and all above `eos`.
    pub(super) fn block(&self, eos: usize, blocked: &[usize]) {
        match &self.on {
            Backend::Cuda(cuda) => cuda.1.set_suppress_mask(eos, blocked),
            Backend::Wgpu(decoder) => decoder.set_blocked(eos, blocked),
        }
    }

    /// Maximum concurrent windows the GPU decoder can hold for `beams` beams.
    pub(super) fn batch_capacity(&self, beams: usize) -> usize {
        match &self.on {
            Backend::Cuda(cuda) if beams <= cuda::MAX_SLOTS => cuda.1.batch_capacity(beams),
            Backend::Wgpu(decoder) => decoder.batch_capacity(beams),
            _ => 1,
        }
    }

    /// Encodes `mel` into window slot `batch_slot` for a search with `beams`
    /// beams, running `while_running` on the CPU while the GPU works.
    pub(super) fn begin_slot<R>(
        &self,
        model: &Whisper,
        batch_slot: usize,
        mel: &[f32],
        beams: usize,
        while_running: impl FnOnce() -> R,
    ) -> (Option<Place>, Option<R>) {
        let c = &model.config;
        let window = match &self.on {
            Backend::Cuda(cuda) if beams <= cuda::MAX_SLOTS => {
                let (encoder, decoder) = &**cuda;
                let thin = Thinned::of(mel, c.mels, c.positions, c.keep);
                let encode = || encoder.encode_cross_kv_resident_f16(mel, thin.as_ref());
                let counts = thin.as_ref().map(|thin| thin.counts);
                decoder.begin_window(counts, || try_run(encode))
            }
            Backend::Wgpu(decoder) if beams <= wgpu::ROWS => model
                .cpu()
                .encoder
                .on_gpu()
                .and_then(|encoder| try_run(|| decoder.begin_window(batch_slot, encoder, mel))),
            _ => None,
        };
        let place = window.map(|window| Place {
            batch_slot,
            slot: 0,
            window,
            mel: Arc::from(mel),
            tokens: Vec::new(),
        });
        (place, Some(while_running()))
    }

    /// Feeds prompt tokens for one or more newly begun window slots in one GPU
    /// pass.
    pub(super) fn feed_batch(
        &self,
        model: &Whisper,
        reqs: &mut [PromptReq<'_>],
    ) -> Option<Vec<Buf>> {
        match &self.on {
            Backend::Cuda(cuda) => {
                let mut out = Vec::with_capacity(reqs.len());
                for req in reqs {
                    let place = req.session.place.as_mut()?;
                    if place.batch_slot != 0 {
                        return None;
                    }
                    let logits = cuda.1.feed(
                        place.window,
                        place.slot,
                        &place.tokens,
                        req.tokens,
                        req.both,
                    )?;
                    place.tokens.extend_from_slice(req.tokens);
                    req.session.position += req.tokens.len();
                    out.push(logits);
                }
                Some(out)
            }
            Backend::Wgpu(decoder) => {
                let mut rows = Vec::with_capacity(reqs.len());
                let mut meta = Vec::with_capacity(reqs.len());
                for req in reqs.iter() {
                    let place = req.session.place.as_ref()?;
                    let seen = place.tokens.len();
                    rows.push(model.cpu().rows(&model.config, req.tokens, |i| seen + i));
                    meta.push((place.batch_slot, place.window, seen, req.both));
                }
                let gpu_reqs: Vec<wgpu::WgpuPromptReq<'_>> = meta
                    .iter()
                    .zip(&rows)
                    .map(|(&(batch_slot, gen, seen, both), x)| wgpu::WgpuPromptReq {
                        batch_slot,
                        gen,
                        seen,
                        x,
                        both,
                    })
                    .collect();
                let out = try_run(|| decoder.feed_batch(&gpu_reqs))?;
                for req in reqs {
                    let place = req.session.place.as_mut().expect("checked above");
                    place.tokens.extend_from_slice(req.tokens);
                    req.session.position += req.tokens.len();
                }
                Some(out)
            }
        }
    }

    /// Runs one batched decoder step across all active windows in `reqs`.
    pub(super) fn step_batch(
        &self,
        model: &Whisper,
        reqs: &mut [StepReq<'_>],
    ) -> Option<Vec<StepOut>> {
        match &self.on {
            Backend::Cuda(cuda) => {
                let mut out = Vec::with_capacity(reqs.len());
                for req in reqs {
                    let places: Vec<&Place> = req
                        .sessions
                        .iter()
                        .map(|s| s.place.as_ref())
                        .collect::<Option<_>>()?;
                    let window = places.first()?.window;
                    if places.len() != req.tokens.len()
                        || places
                            .iter()
                            .any(|p| p.window != window || p.batch_slot != 0)
                    {
                        return None;
                    }
                    let slots: Vec<u32> = places.iter().map(|p| p.slot).collect();
                    let seen: Vec<&[usize]> = places.iter().map(|p| &p.tokens[..]).collect();
                    let step_out =
                        cuda.1
                            .step_beams(window, &slots, &seen, req.tokens, req.offered)?;
                    for (i, (session, &token)) in
                        req.sessions.iter_mut().zip(req.tokens).enumerate()
                    {
                        let place = session.place.as_mut().expect("checked above");
                        place.slot = i as u32;
                        place.tokens.push(token);
                        session.position += 1;
                    }
                    out.push(step_out);
                }
                Some(out)
            }
            Backend::Wgpu(decoder) => {
                let mut slots_vec = Vec::with_capacity(reqs.len());
                let mut seen_vec = Vec::with_capacity(reqs.len());
                let mut rows_vec = Vec::with_capacity(reqs.len());
                let mut meta_vec = Vec::with_capacity(reqs.len());
                for req in reqs.iter() {
                    let places: Vec<&Place> = req
                        .sessions
                        .iter()
                        .map(|s| s.place.as_ref())
                        .collect::<Option<_>>()?;
                    let first = *places.first()?;
                    if places.len() != req.tokens.len()
                        || places
                            .iter()
                            .any(|p| p.window != first.window || p.batch_slot != first.batch_slot)
                    {
                        return None;
                    }
                    let slots: Vec<u32> = places.iter().map(|p| p.slot).collect();
                    let seen: Vec<usize> = places.iter().map(|p| p.tokens.len()).collect();
                    let x = model.cpu().rows(&model.config, req.tokens, |i| seen[i]);
                    slots_vec.push(slots);
                    seen_vec.push(seen);
                    rows_vec.push(x);
                    meta_vec.push((first.batch_slot, first.window, req.offered));
                }
                let gpu_reqs: Vec<wgpu::WgpuStepReq<'_>> = meta_vec
                    .iter()
                    .zip(&slots_vec)
                    .zip(&seen_vec)
                    .zip(&rows_vec)
                    .map(
                        |(((&(batch_slot, gen, offered), from), seen), x)| wgpu::WgpuStepReq {
                            batch_slot,
                            gen,
                            from,
                            seen,
                            x,
                            offered,
                        },
                    )
                    .collect();
                let out = try_run(|| decoder.step_batch(&gpu_reqs))?;
                for req in reqs {
                    for (i, (session, &token)) in
                        req.sessions.iter_mut().zip(req.tokens).enumerate()
                    {
                        let place = session.place.as_mut().expect("checked above");
                        place.slot = i as u32;
                        place.tokens.push(token);
                        session.position += 1;
                    }
                }
                Some(out)
            }
        }
    }

    #[cfg(test)]
    fn fail_next_step(&self) {
        match &self.on {
            Backend::Cuda(cuda) => cuda.1.fail_next_step(),
            Backend::Wgpu(decoder) => decoder.fail_next_step(),
        }
    }
}

fn size(value: usize) -> Result<u32, String> {
    u32::try_from(value).map_err(|_| format!("a size of {value} does not fit in u32"))
}

/// The `N` matrices of each layer, `read(layer, which)`. All cores read, a few
/// layers at a time, so the host never holds the whole model.
fn read_mats<const N: usize>(
    layers: usize,
    read: impl Fn(usize, usize) -> Result<HostMat, String> + Sync,
) -> Result<Vec<[Mat; N]>, String> {
    const CHUNK: usize = 4;
    let mut out = Vec::with_capacity(layers);
    for first in (0..layers).step_by(CHUNK) {
        let count = CHUNK.min(layers - first);
        let mut read = team::map(count * N, |i| read(first + i / N, i % N)).into_iter();
        for _ in 0..count {
            let layer: Result<Vec<Mat>, String> =
                read.by_ref().take(N).map(|mat| mat?.upload()).collect();
            out.push(layer?.try_into().ok().expect("N matrices"));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::parts::beam::{search_fused, Best, Rules};
    use crate::models::tiny::{Folder, Tiny};

    /// Heads and a vocabulary that do not fill the last workgroup.
    const TINY: Config = Config {
        d: 192,
        encoder_layers: 1,
        decoder_layers: 2,
        encoder_heads: 3,
        decoder_heads: 3,
        encoder_ffn: 384,
        decoder_ffn: 384,
        mels: 80,
        vocab: 301,
        positions: 120,
        keep: 4,
        max_tokens: 128,
    };
    const EOS: usize = 290;

    fn tiny(folder: &str) -> Folder {
        let (c, mut t) = (&TINY, Tiny::new());
        let d = c.d;
        t.random("model.decoder.embed_tokens.weight", &[c.vocab, d], 0.08);
        // The token of the end is never the best one, so the texts are long.
        t.last()[EOS * d..][..d].fill(0.0);
        let mut weights = |name: &str, shape: &[usize], bias: bool| {
            t.random(format!("model.{name}.weight"), shape, 0.08);
            if bias {
                t.random(format!("model.{name}.bias"), &shape[..1], 0.02);
            }
        };
        weights("encoder.conv1", &[d, c.mels, 3], true);
        weights("encoder.conv2", &[d, d, 3], true);
        weights("encoder.embed_positions", &[c.positions, d], false);
        weights("decoder.embed_positions", &[c.max_tokens, d], false);
        let sides = [
            (
                "encoder",
                c.encoder_layers,
                c.encoder_ffn,
                &["self_attn"][..],
            ),
            (
                "decoder",
                c.decoder_layers,
                c.decoder_ffn,
                &["self_attn", "encoder_attn"],
            ),
        ];
        for (side, layers, ffn, attentions) in sides {
            for p in (0..layers).map(|i| format!("{side}.layers.{i}")) {
                for attention in attentions {
                    for part in ["q", "k", "v", "out"] {
                        let name = format!("{p}.{attention}.{part}_proj");
                        weights(&name, &[d, d], part != "k");
                    }
                }
                weights(&format!("{p}.fc1"), &[ffn, d], true);
                weights(&format!("{p}.fc2"), &[d, ffn], true);
            }
        }
        for (side, layers, _, attentions) in sides {
            let of_layer = |i: usize| {
                let norms = attentions.iter().chain(&["final"]);
                norms.map(move |norm| format!("model.{side}.layers.{i}.{norm}_layer_norm"))
            };
            let last = format!("model.{side}.layer_norm");
            for name in (0..layers).flat_map(of_layer).chain([last]) {
                t.same(format!("{name}.weight"), d, 1.0);
                t.same(format!("{name}.bias"), d, 0.0);
            }
        }
        t.write(folder)
    }

    fn load(files: &Files, device: Device) -> Whisper {
        Whisper::load_from_files(files, TINY, Precision::Q8_0, device).unwrap()
    }

    /// Sound for a part of the window, then silence: of that, some positions
    /// stand for four.
    fn window(sound: usize) -> Vec<f32> {
        let value = |i: usize| match i / TINY.mels < sound {
            true => ((i % 29) as f32 - 14.0) * 0.05,
            false => -0.6,
        };
        (0..2 * TINY.positions * TINY.mels).map(value).collect()
    }

    /// The logits after the first and the last token of the prompt, the best
    /// text, and whether the search ended on the CPU. Step `fail` is an error.
    fn search(model: &Whisper, mel: &[f32], fail: usize) -> (Vec<f32>, Best, bool) {
        // More tokens than one pass takes, and than the first cache holds.
        let prompt: Vec<usize> = (0..12).map(|i| 291 + i % 9).collect();
        let _window = model.window();
        let (mut session, _) = model.begin_slot(0, mel, 5, || ());
        let logits = model
            .feed_batch(&mut [PromptReq {
                session: &mut session,
                tokens: &prompt,
                both: true,
            }])
            .pop()
            .unwrap()
            .to_vec();
        let mut start = Buf::scratch(TINY.vocab);
        start.copy_from_slice(&logits[TINY.vocab..]);
        let (mut steps, mut on_cpu) = (0, false);
        let best = search_fused(
            (5, Rules::Transformers),
            (session, start),
            (100, EOS),
            |logits, _| {
                logits[7..9].fill(f32::NEG_INFINITY);
                logits[EOS + 1..].fill(f32::NEG_INFINITY);
            },
            |sessions, tokens, offered| {
                steps += 1;
                if let Some(engine) = model.gpu.as_ref().filter(|_| steps == fail) {
                    engine.fail_next_step();
                }
                let out = model
                    .step_batch(&mut [StepReq {
                        sessions,
                        tokens,
                        offered,
                    }])
                    .pop()
                    .unwrap();
                on_cpu = sessions.iter().all(|s| s.place.is_none());
                out
            },
        );
        (logits, best, on_cpu)
    }

    /// On the backend of `TRIT_GPU_BACKEND`: a process has one.
    #[test]
    fn beams_on_the_gpu_give_the_tokens_of_the_cpu_also_after_an_error() {
        let _lock = crate::gpu::test_lock();
        if crate::gpu::Gpu::get().is_err() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let dir = tiny("whisper_beams");
        let files = Files::open(&dir).unwrap();
        let (cpu, gpu) = (load(&files, Device::Cpu), load(&files, Device::Gpu));
        let engine = gpu
            .gpu
            .as_ref()
            .expect("the decoder did not load on the GPU");
        engine.block(EOS, &[7, 8]);
        let cuda = crate::gpu::is_cuda_active();
        let mut longest = 0;
        // The size of the window changes from one to the next, and not.
        for (sound, fail) in [(60, 0), (240, 0), (40, 4), (40, 0)] {
            let mel = window(sound);
            let (want, best, _) = search(&cpu, &mel, 0);
            longest = longest.max(best.tokens.len());
            // CUDA has its own encoder, and leaves the weights for the CPU out.
            let first_error = cuda && fail > 0;
            assert!(!first_error || gpu.cpu.loaded().is_none());
            let (got, got_best, on_cpu) = search(&gpu, &mel, fail);
            let apart = got.iter().zip(&want).map(|(a, b)| (a - b).abs());
            let most = apart.fold(0.0, f32::max);
            assert!(most < 0.05, "logits differ by {most}");
            assert_eq!(got_best.tokens, best.tokens, "error at {fail}");
            assert!((got_best.log_probability - best.log_probability).abs() < 0.01);
            assert_eq!(
                on_cpu,
                fail > 0,
                "only an error takes the search to the CPU"
            );
        }
        assert!(longest > 90, "a search must need a larger cache");
        assert_eq!(crate::gpu::failures_for_test(), 0);
        // More beams than the GPU takes go to the CPU before the prompt.
        let _window = gpu.window();
        assert!(gpu.begin_slot(0, &window(60), 9, || ()).0.place.is_none());
        assert!(gpu.begin_slot(0, &window(60), 5, || ()).0.place.is_some());
    }

    #[test]
    fn multi_window_batch_matches_single_window() {
        let _lock = crate::gpu::test_lock();
        if crate::gpu::Gpu::get().is_err() || crate::gpu::is_cuda_active() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let dir = tiny("whisper_batch");
        let files = Files::open(&dir).unwrap();
        let (cpu, gpu) = (load(&files, Device::Cpu), load(&files, Device::Gpu));
        let engine = gpu
            .gpu
            .as_ref()
            .expect("the decoder did not load on the GPU");
        engine.block(EOS, &[7, 8]);
        assert!(engine.batch_capacity(5) >= 3);

        let mels = [window(60), window(240), window(40)];
        let prompts: [Vec<usize>; 3] = [
            (0..12).map(|i| 291 + i % 9).collect(),
            (0..4).map(|i| 292 + i % 7).collect(),
            (0..7).map(|i| 293 + i % 6).collect(),
        ];
        let boths = [true, false, true];
        let _window = gpu.window();
        let mut sessions: Vec<super::super::Session> = (0..3)
            .map(|i| gpu.begin_slot(i, &mels[i], 5, || ()).0)
            .collect();
        assert!(sessions.iter().all(|s| s.place.is_some()));

        let mut prompt_reqs: Vec<PromptReq<'_>> = sessions
            .iter_mut()
            .zip(&prompts)
            .zip(boths)
            .map(|((session, tokens), both)| PromptReq {
                session,
                tokens,
                both,
            })
            .collect();
        let batch_logits = gpu.feed_batch(&mut prompt_reqs);
        let mut cpu_sessions: Vec<super::super::Session> = Vec::new();
        for (i, mel) in mels.iter().enumerate() {
            let (mut cs, _) = cpu.begin_slot(0, mel, 5, || ());
            let want = cpu
                .feed_batch(&mut [PromptReq {
                    session: &mut cs,
                    tokens: &prompts[i],
                    both: boths[i],
                }])
                .pop()
                .unwrap();
            let most = batch_logits[i]
                .iter()
                .zip(want.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(most < 0.05, "prompt win {i} logits differ by {most}");
            cpu_sessions.push(cs);
        }

        // Different beam counts (5, 3, 4 -> 12 rows > ROWS=5) and mixed offered (6, 0, 4).
        let beam_counts = [5usize, 3, 4];
        let offered = [6usize, 0, 4];
        let mut g_beams: Vec<Vec<super::super::Session>> = sessions
            .into_iter()
            .zip(beam_counts)
            .map(|(s, n)| vec![s; n])
            .collect();
        let mut c_beams: Vec<Vec<super::super::Session>> = cpu_sessions
            .into_iter()
            .zip(beam_counts)
            .map(|(s, n)| vec![s; n])
            .collect();
        for step in 0..8usize {
            let toks: Vec<Vec<usize>> = (0..3)
                .map(|w| {
                    (0..beam_counts[w])
                        .map(|b| 10 + (step * 7 + w * 13 + b))
                        .collect()
                })
                .collect();
            let mut g_reqs: Vec<StepReq<'_>> = g_beams
                .iter_mut()
                .zip(&toks)
                .zip(offered)
                .map(|((sessions, tokens), offered)| StepReq {
                    sessions,
                    tokens,
                    offered,
                })
                .collect();
            let g_outs = gpu.step_batch(&mut g_reqs);
            for w in 0..3 {
                let c_out = cpu
                    .step_batch(&mut [StepReq {
                        sessions: &mut c_beams[w],
                        tokens: &toks[w],
                        offered: offered[w],
                    }])
                    .pop()
                    .unwrap();
                match (&g_outs[w], &c_out) {
                    (StepOut::Logits(g), StepOut::Logits(c)) => {
                        let most = g
                            .iter()
                            .zip(c.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(most < 0.05, "step {step} win {w} logits differ by {most}");
                    }
                    (StepOut::Offers(g), StepOut::Offers(c)) => {
                        assert_eq!(g.len(), c.len());
                        for (b, (gb, cb)) in g.iter().zip(c).enumerate() {
                            assert_eq!(gb.len(), cb.len(), "step {step} win {w} beam {b}");
                            if !gb.is_empty() {
                                assert!(
                                    (gb[0].1 - cb[0].1).abs() < 0.02,
                                    "step {step} win {w} beam {b}: {:?} vs {:?}",
                                    gb[0],
                                    cb[0]
                                );
                            }
                        }
                    }
                    _ => panic!("mismatched StepOut variant"),
                }
            }
        }
        assert_eq!(crate::gpu::failures_for_test(), 0);
    }

    /// The weights for the CPU are read when the GPU fails. When their folder is
    /// gone by then, the logits were all zeros and the text was made up.
    #[test]
    fn a_fallback_without_its_files_is_an_error_and_not_a_text() {
        let _lock = crate::gpu::test_lock();
        if !crate::gpu::is_cuda_active() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let dir = tiny("whisper_gone");
        let model = load(&Files::open(&dir).unwrap(), Device::Gpu);
        drop(dir);
        let search = std::panic::AssertUnwindSafe(|| search(&model, &window(60), 1).1.tokens);
        let result = std::panic::catch_unwind(search);
        crate::gpu::reset_failures_for_test();
        assert!(result.is_err(), "the tokens {result:?} came from no model");
    }
}
