//! Whisper's decoder on a GPU: with CUDA next to an encoder of its own, and with
//! Vulkan or DirectX 12 after the encoder of `CpuWhisper`. When a step fails, the
//! caller reads the tokens of the window again on the CPU.

use super::{Buf, Config, CpuWhisper, PromptReq, StepReq, Turn, Whisper};
use crate::cpu::gemm::Dense;
use crate::cpu::tensors::Tensors;
use crate::gpu::cuda::audio_encoder::CudaAudioEncoder;
use crate::gpu::cuda::whisper_decoder as cuda;
use crate::gpu::encoder::Mat;
use crate::gpu::host::{upload_all, HostMat};
use crate::gpu::whisper_decoder as wgpu;
use crate::gpu::{audio_encoder, try_run};
use crate::layers::Norm;
use crate::models::files::Files;
use crate::models::parts::beam::StepOut;
use crate::models::parts::silence::Thinned;
use crate::{Device, Precision};
use parking_lot::Mutex;
use std::sync::Arc;

pub(super) struct Engine {
    on: Backend,
    /// The decoder has the state of one window. Calls that ran together took it
    /// from each other and began again on the CPU.
    window: Mutex<()>,
    /// A recording has it as long as its windows have their places.
    recording: Mutex<()>,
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
    /// Per-position beam slot index for 1-bank indexed self-KV caches.
    history: Vec<u8>,
}

impl Place {
    pub(super) fn rewind(&mut self, position: usize) {
        self.tokens.truncate(position);
        self.history.truncate(position);
        if position == 0 {
            self.slot = 0;
        }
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
        Self {
            on,
            window: Mutex::new(()),
            recording: Mutex::new(()),
        }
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
        let d = c.d;
        let cfg = cuda::Cfg {
            d: size(d)?,
            heads: size(c.decoder_heads)?,
            ffn: size(c.decoder_ffn)?,
            vocab: size(c.vocab)?,
            positions: size(c.positions)?,
            max_tokens: size(c.max_tokens)?,
        };
        // Before the encoder takes its time to load.
        cfg.check(c.decoder_layers)?;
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
            let [kv, mats @ ..] = mats;
            cross_kv.push(kv);
            let norms = [&norms[0], &norms[1], &norms[2]].map(Norm::parts);
            uploads.push(cuda::LayerUpload { norms, mats });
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

    pub(super) fn turn(&self, recording: bool) -> Turn<'_> {
        let recording = recording.then(|| self.recording.lock());
        Turn::new(self.window.lock(), recording)
    }

    /// The tokens that no step offers: `blocked`, and all above `eos`.
    pub(super) fn block(&self, eos: usize, blocked: &[usize]) {
        match &self.on {
            Backend::Cuda(cuda) => cuda.1.block(eos, blocked),
            Backend::Wgpu(decoder) => decoder.set_blocked(eos, blocked),
        }
    }

    /// The most windows that one pass takes with `beams` beams. One on Vulkan and
    /// DirectX 12: several were never tested there with real recordings.
    pub(super) fn batch_capacity(&self, beams: usize) -> usize {
        match &self.on {
            _ if !crate::gpu::usable() => 1,
            Backend::Cuda(cuda) if beams <= cuda::MAX_BEAMS => cuda.1.batch_capacity(beams),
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
        let (window, overlap) = match &self.on {
            Backend::Cuda(cuda) if beams <= cuda::MAX_BEAMS => {
                let (encoder, decoder) = &**cuda;
                let thin = Thinned::of(mel, c.mels, c.positions, c.keep);
                let encode = |to| encoder.encode_cross_kv_f16(mel, thin.as_ref(), to);
                let counts = thin.as_ref().map(|thin| thin.counts);
                let (window, r) = decoder.begin(batch_slot, beams, counts, encode, while_running);
                (window, Some(r))
            }
            Backend::Wgpu(decoder) if beams <= wgpu::ROWS => {
                let encoder = model.cpu().encoder.on_gpu();
                let begin = |encoder| try_run(|| decoder.begin_window(batch_slot, encoder, mel));
                (encoder.and_then(begin), Some(while_running()))
            }
            _ => (None, Some(while_running())),
        };
        let place = window.map(|window| Place {
            batch_slot,
            slot: 0,
            window,
            mel: Arc::from(mel),
            tokens: Vec::new(),
            history: Vec::new(),
        });
        (place, overlap)
    }

    /// Feeds the tokens of a prompt to each window that has begun, all in one pass.
    pub(super) fn feed_batch(
        &self,
        model: &Whisper,
        reqs: &mut [PromptReq<'_>],
    ) -> Option<Vec<Buf>> {
        let places = reqs.iter().map(|req| req.session.place.as_ref());
        let places: Vec<&Place> = places.collect::<Option<_>>()?;
        let asked = reqs.iter().zip(&places);
        let out = match &self.on {
            Backend::Cuda(cuda) => {
                let asks = asked.map(|(req, place)| cuda::CudaPromptReq {
                    batch_slot: place.batch_slot,
                    gen: place.window,
                    place: place.slot,
                    history: &place.history,
                    tokens: req.tokens,
                    both: req.both,
                });
                cuda.1.feed_batch(&asks.collect::<Vec<_>>())
            }
            Backend::Wgpu(decoder) => {
                let rows = asked.clone().map(|(req, place)| {
                    let at = |i| place.tokens.len() + i;
                    model.cpu().rows(&model.config, req.tokens, at)
                });
                let rows: Vec<Buf> = rows.collect();
                let asks = asked
                    .zip(&rows)
                    .map(|((req, place), x)| wgpu::WgpuPromptReq {
                        batch_slot: place.batch_slot,
                        gen: place.window,
                        seen: place.tokens.len(),
                        x,
                        both: req.both,
                    });
                let asks: Vec<_> = asks.collect();
                try_run(|| decoder.feed_batch(&asks))
            }
        }?;
        for req in reqs {
            let place = req.session.place.as_mut().expect("checked above");
            let at = std::iter::repeat_n(place.slot as u8, req.tokens.len());
            place.history.extend(at);
            place.tokens.extend_from_slice(req.tokens);
            req.session.position += req.tokens.len();
        }
        Some(out)
    }

    /// The next token of each beam of each window, all in one pass. Beam `i` of a
    /// window goes to its place `i`.
    pub(super) fn step_batch(
        &self,
        model: &Whisper,
        reqs: &mut [StepReq<'_>],
    ) -> Option<Vec<StepOut>> {
        let beams = |req: &StepReq<'_>| req.sessions.len() == req.tokens.len();
        let places = reqs.iter().map(|req| {
            let places = req.sessions.iter().map(|session| session.place.as_ref());
            places.collect::<Option<Vec<&Place>>>()
        });
        let places: Vec<Vec<&Place>> = places.collect::<Option<_>>()?;
        let one_window = |places: &Vec<&Place>| {
            let of = |place: &Place| (place.batch_slot, place.window);
            places.iter().all(|place| of(place) == of(places[0])) && !places.is_empty()
        };
        if !reqs.iter().all(beams) || !places.iter().all(one_window) {
            return None;
        }
        let asked = reqs.iter().zip(&places);
        let out = match &self.on {
            Backend::Cuda(cuda) => {
                let histories = places.iter();
                let histories = histories.map(|of| of.iter().map(|p| &p.history[..]).collect());
                let histories: Vec<Vec<&[u8]>> = histories.collect();
                let asks = asked.zip(&histories);
                let asks = asks.map(|((req, places), histories)| cuda::CudaStepReq {
                    batch_slot: places[0].batch_slot,
                    gen: places[0].window,
                    histories,
                    tokens: req.tokens,
                    offered: req.offered,
                });
                cuda.1.step_batch(&asks.collect::<Vec<_>>())
            }
            Backend::Wgpu(decoder) => {
                let inputs = asked.clone().map(|(req, places)| {
                    let from: Vec<u32> = places.iter().map(|p| p.slot).collect();
                    let seen: Vec<usize> = places.iter().map(|p| p.tokens.len()).collect();
                    let x = model.cpu().rows(&model.config, req.tokens, |i| seen[i]);
                    (from, seen, x)
                });
                let inputs: Vec<_> = inputs.collect();
                let asks = asked.zip(&inputs);
                let asks = asks.map(|((req, places), (from, seen, x))| wgpu::WgpuStepReq {
                    batch_slot: places[0].batch_slot,
                    gen: places[0].window,
                    from,
                    seen,
                    x,
                    offered: req.offered,
                });
                let asks: Vec<_> = asks.collect();
                try_run(|| decoder.step_batch(&asks))
            }
        }?;
        for req in reqs {
            for (i, (session, &token)) in req.sessions.iter_mut().zip(req.tokens).enumerate() {
                let place = session.place.as_mut().expect("checked above");
                place.slot = i as u32;
                place.history.push(i as u8);
                place.tokens.push(token);
                session.position += 1;
            }
        }
        Some(out)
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

/// The `N` matrices of each layer, `read(layer, which)`.
fn read_mats<const N: usize>(
    layers: usize,
    read: impl Fn(usize, usize) -> Result<HostMat, String> + Sync,
) -> Result<Vec<[Mat; N]>, String> {
    let mut mats = upload_all(layers * N, |i| read(i / N, i % N))?.into_iter();
    let layer = |_| std::array::from_fn(|_| mats.next().expect("N matrices for each layer"));
    Ok((0..layers).map(layer).collect())
}

#[cfg(test)]
mod tests {
    use super::super::tests::{tiny, window, EOS, TINY};
    use super::*;
    use crate::models::parts::beam::{search_fused, Best, Rules};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    fn load(files: &Files, device: Device) -> Whisper {
        Whisper::load_from_files(files, TINY, Precision::Q8_0, device).unwrap()
    }

    /// The logits after the first and the last token of the prompt, the best
    /// text, and whether the search ended on the CPU. Step `fail` is an error.
    fn search(model: &Whisper, mel: &[f32], fail: usize) -> (Vec<f32>, Best, bool) {
        // More tokens than one pass takes, and than the first cache holds.
        let prompt: Vec<usize> = (0..12).map(|i| 291 + i % 9).collect();
        let _window = model.turn(false);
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
        let dir = tiny("whisper_beams", &TINY);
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
        let _window = gpu.turn(false);
        assert!(gpu.begin_slot(0, &window(60), 9, || ()).0.place.is_none());
        assert!(gpu.begin_slot(0, &window(60), 5, || ()).0.place.is_some());
    }

    /// The logits of two windows of a recording, a few steps each. In the middle the
    /// recording passes until `ended` says that the short call has ended.
    fn recording(model: &Whisper, ended: impl Fn() -> bool) -> Vec<Vec<f32>> {
        let mut turn = model.turn(true).expect("on the GPU");
        let mels = [window(200), window(90)];
        let mut sessions: Vec<_> = (mels.iter().enumerate())
            .map(|(i, mel)| model.begin_slot(1 + i, mel, 1, || ()).0)
            .collect();
        let mut out = Vec::new();
        for token in [291, 17, 230, 5, 99, 140] {
            let start = Instant::now();
            while token == 5 && !ended() {
                assert!(start.elapsed() < Duration::from_secs(5), "it still waits");
                std::thread::sleep(Duration::from_millis(25));
                turn.pass();
            }
            let tokens = [token];
            let asks = sessions.iter_mut().map(|session| StepReq {
                sessions: std::slice::from_mut(session),
                tokens: &tokens,
                offered: 0,
            });
            for step in model.step_batch(&mut asks.collect::<Vec<_>>()) {
                let StepOut::Logits(logits) = step else {
                    unreachable!("asked for logits")
                };
                out.push(logits.to_vec());
            }
        }
        assert!(sessions.iter().all(|s| s.place.is_some()), "on the CPU");
        out
    }

    /// Next to a recording of 30 minutes, a short call waited 1.8 s for all windows that
    /// ran together. Neither call may change a bit of the other.
    #[test]
    fn a_short_call_runs_between_two_steps_of_a_recording() {
        let _lock = crate::gpu::test_lock();
        if crate::gpu::Gpu::get().is_err() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let dir = tiny("whisper_between", &TINY);
        let model = load(&Files::open(&dir).unwrap(), Device::Gpu);
        let engine = model.gpu.as_ref().expect("the decoder is on the GPU");
        engine.block(EOS, &[7, 8]);
        let most = match &engine.on {
            Backend::Cuda(cuda) => cuda.1.batch_capacity(5),
            Backend::Wgpu(decoder) => decoder.batch_capacity(5),
        };
        assert!(most >= 3, "no room for the windows of the test");
        let (alone, short) = (recording(&model, || true), search(&model, &window(60), 0));
        let (together, next) = std::thread::scope(|scope| {
            let next = std::cell::OnceCell::new();
            let together = recording(&model, || {
                let next = next.get_or_init(|| scope.spawn(|| search(&model, &window(60), 0)));
                next.is_finished()
            });
            (together, next.into_inner().unwrap().join().unwrap())
        });
        assert!(together == alone, "the recording has other logits");
        assert!(next.0 == short.0 && next.1.tokens == short.1.tokens && !next.2);
        assert_eq!(crate::gpu::failures_for_test(), 0);
    }

    /// Calls that never stop take the decoder at each pass. The recording has to end too.
    #[test]
    fn a_recording_ends_next_to_callers_that_never_stop() {
        let _lock = crate::gpu::test_lock();
        if crate::gpu::Gpu::get().is_err() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let dir = tiny("whisper_never_stop", &TINY);
        let model = load(&Files::open(&dir).unwrap(), Device::Gpu);
        let engine = model.gpu.as_ref().expect("the decoder is on the GPU");
        engine.block(EOS, &[7, 8]);
        let alone = recording(&model, || true);
        let (stop, calls) = (AtomicBool::new(false), AtomicUsize::new(0));
        let together = std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    while !stop.load(Ordering::Relaxed) {
                        search(&model, &window(30), 0);
                        calls.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
            let start = Instant::now();
            // It passes until 6 calls have ended, and then takes its last steps.
            let together = recording(&model, || calls.load(Ordering::Relaxed) >= 6);
            stop.store(true, Ordering::Relaxed);
            assert!(start.elapsed() < Duration::from_secs(20));
            together
        });
        assert!(together == alone, "the recording has other logits");
        assert_eq!(crate::gpu::failures_for_test(), 0);
    }

    #[test]
    fn multi_window_batch_matches_single_window() {
        let _lock = crate::gpu::test_lock();
        if crate::gpu::Gpu::get().is_err() || crate::gpu::is_cuda_active() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let dir = tiny("whisper_batch", &TINY);
        let files = Files::open(&dir).unwrap();
        let (cpu, gpu) = (load(&files, Device::Cpu), load(&files, Device::Gpu));
        let engine = gpu
            .gpu
            .as_ref()
            .expect("the decoder did not load on the GPU");
        engine.block(EOS, &[7, 8]);
        let Backend::Wgpu(decoder) = &engine.on else {
            unreachable!("CUDA has its own test")
        };
        assert!(decoder.batch_capacity(5) >= 3);
        // The family asks the engine, and a recording of three windows gets one at a time.
        for beams in 1..=wgpu::ROWS {
            assert_eq!(engine.batch_capacity(beams), 1);
        }

        let mels = [window(60), window(240), window(40)];
        let prompts: [Vec<usize>; 3] = [
            (0..12).map(|i| 291 + i % 9).collect(),
            (0..4).map(|i| 292 + i % 7).collect(),
            (0..7).map(|i| 293 + i % 6).collect(),
        ];
        let boths = [true, false, true];
        let _window = gpu.turn(false);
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

    /// All models of a process share the kernels. A model with fewer layers, loaded later, set the
    /// limit of their shared memory too low for the first one, which went on on the CPU.
    #[test]
    fn two_models_take_turns_on_the_gpu() {
        let _lock = crate::gpu::test_lock();
        if !crate::gpu::is_cuda_active() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let dir = tiny("whisper_two", &TINY);
        let files = Files::open(&dir).unwrap();
        let load_with = |decoder_layers: usize| {
            let config = Config {
                decoder_layers,
                ..TINY
            };
            let model = Whisper::load_from_files(&files, config, Precision::Q8_0, Device::Gpu);
            let model = model.unwrap();
            let engine = model.gpu.as_ref().expect("cuda decoder loaded");
            engine.block(EOS, &[7, 8]);
            model
        };
        let first = load_with(TINY.decoder_layers);
        let (logits, best, on_cpu) = search(&first, &window(60), 0);
        assert!(!on_cpu);
        let second = load_with(1);
        assert!(!search(&second, &window(60), 0).2, "the second model");
        let (again, best_again, on_cpu) = search(&first, &window(60), 0);
        assert!(!on_cpu, "the first model left the GPU");
        assert!(again == logits && best_again.tokens == best.tokens);
        assert_eq!(crate::gpu::failures_for_test(), 0);
    }

    /// The encoder has one buffer for the features, and it runs while the host goes on. So a
    /// window waits for the one before it, and a step for the windows that it has.
    #[test]
    fn windows_wait_for_an_encoder_that_is_late() {
        let _lock = crate::gpu::test_lock();
        if !crate::gpu::is_cuda_active() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let dir = tiny("whisper_late", &TINY);
        let model = load(&Files::open(&dir).unwrap(), Device::Gpu);
        let engine = model.gpu.as_ref().expect("cuda decoder loaded");
        let Backend::Cuda(cuda) = &engine.on else {
            unreachable!()
        };
        let mels = [window(60), window(200)];
        // The logits of two windows, in the order in which they begin.
        let logits = |order: [usize; 2], late: bool| {
            let _window = model.turn(false);
            let mut held = Vec::new();
            let mut sessions = Vec::new();
            for (slot, &which) in order.iter().enumerate() {
                if late {
                    held.push(cuda.0.hold_back().unwrap());
                }
                let session = model.begin_slot(slot, &mels[which], 1, || ()).0;
                assert!(session.place.is_some());
                sessions.push(session);
            }
            let mut asks: Vec<PromptReq> = sessions
                .iter_mut()
                .map(|session| PromptReq {
                    session,
                    tokens: &[291, 292],
                    both: false,
                })
                .collect();
            let out = model.feed_batch(&mut asks);
            [out[0].to_vec(), out[1].to_vec()]
        };
        let [first, second] = logits([0, 1], false);
        assert_ne!(first, second);
        // The places change, so what the windows before have left there is wrong.
        let [late_second, late_first] = logits([1, 0], true);
        assert!(
            second == late_second,
            "the features were gone before their use"
        );
        assert!(first == late_first, "the step did not wait for the encoder");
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
        let dir = tiny("whisper_gone", &TINY);
        let model = load(&Files::open(&dir).unwrap(), Device::Gpu);
        drop(dir);
        let search = std::panic::AssertUnwindSafe(|| search(&model, &window(60), 1).1.tokens);
        let result = std::panic::catch_unwind(search);
        crate::gpu::reset_failures_for_test();
        assert!(result.is_err(), "the tokens {result:?} came from no model");
    }

    /// Diverse windows (different lengths, silent, early-ending, and slot
    /// refill past capacity) run in one batched CUDA decoder pass and must
    /// produce the exact same tokens as single-window GPU and CPU, including
    /// across a mid-batch GPU error fallback.
    #[test]
    fn batches_of_diverse_windows_match_single_window_and_cpu() {
        let _lock = crate::gpu::test_lock();
        if !crate::gpu::is_cuda_active() {
            return;
        }
        use crate::models::parts::beam::Search;

        crate::gpu::reset_failures_for_test();
        let dir = tiny("whisper_batch_diverse", &TINY);
        let files = Files::open(&dir).unwrap();
        let (cpu, gpu) = (load(&files, Device::Cpu), load(&files, Device::Gpu));
        let engine = gpu.gpu.as_ref().expect("cuda decoder loaded");
        engine.block(EOS, &[7, 8]);
        let Backend::Cuda(cuda) = &engine.on else {
            unreachable!()
        };
        assert!(
            cuda.1.batch_capacity(5) >= 4,
            "expected VRAM for >= 4 slots"
        );

        // 5 windows: varied sound lengths, silent (0), early stop (max 18), and
        // a 5th window that refills the first freed slot in a 4-slot pool.
        let cases: &[(usize, usize)] = &[(60, 100), (240, 100), (0, 100), (60, 18), (40, 100)];
        let mels: Vec<Vec<f32>> = cases.iter().map(|&(s, _)| window(s)).collect();
        let prompt: Vec<usize> = (0..12).map(|i| 291 + i % 9).collect();

        let run_single = |model: &Whisper, mel: &[f32], limit: usize| -> Best {
            let _w = model.turn(false);
            let (mut session, _) = model.begin_slot(0, mel, 5, || ());
            let logits = model
                .feed_batch(&mut [PromptReq {
                    session: &mut session,
                    tokens: &prompt,
                    both: true,
                }])
                .pop()
                .unwrap();
            let mut start = Buf::scratch(TINY.vocab);
            start.copy_from_slice(&logits[TINY.vocab..]);
            search_fused(
                (5, Rules::Transformers),
                (session, start),
                (limit, EOS),
                |logits, _| {
                    logits[7..9].fill(f32::NEG_INFINITY);
                    logits[EOS + 1..].fill(f32::NEG_INFINITY);
                },
                |sessions, tokens, offered| {
                    model
                        .step_batch(&mut [StepReq {
                            sessions,
                            tokens,
                            offered,
                        }])
                        .pop()
                        .unwrap()
                },
            )
        };

        let cpu_refs: Vec<Best> = mels
            .iter()
            .zip(cases)
            .map(|(mel, &(_, lim))| run_single(&cpu, mel, lim))
            .collect();
        let gpu_singles: Vec<Best> = mels
            .iter()
            .zip(cases)
            .map(|(mel, &(_, lim))| run_single(&gpu, mel, lim))
            .collect();
        for i in 0..cases.len() {
            assert_eq!(gpu_singles[i].tokens, cpu_refs[i].tokens, "single win {i}");
        }

        let mask = |l: &mut [f32], _: &[usize]| {
            l[7..9].fill(f32::NEG_INFINITY);
            l[EOS + 1..].fill(f32::NEG_INFINITY);
        };

        let run_batched = |order: &[usize], fail_step: usize| -> (Vec<Best>, bool) {
            let cap = 4usize;
            let _w = gpu.turn(false);
            let mut active: Vec<(usize, usize, Search<super::super::Session>)> = Vec::new();
            let mut free_slots: Vec<usize> = (0..cap).rev().collect();
            let mut next_pos = 0usize;
            let mut results: Vec<Option<Best>> = (0..cases.len()).map(|_| None).collect();
            let mut steps = 0usize;
            let mut ended_on_cpu = false;

            while next_pos < order.len() || !active.is_empty() {
                let mut pending = Vec::new();
                while next_pos < order.len() {
                    let Some(slot) = free_slots.pop() else {
                        break;
                    };
                    let win_idx = order[next_pos];
                    let (session, _) = gpu.begin_slot(slot, &mels[win_idx], 5, || ());
                    pending.push((win_idx, slot, session));
                    next_pos += 1;
                }
                if !pending.is_empty() {
                    let mut preqs: Vec<PromptReq<'_>> = pending
                        .iter_mut()
                        .map(|(_, _, s)| PromptReq {
                            session: s,
                            tokens: &prompt,
                            both: true,
                        })
                        .collect();
                    let outs = gpu.feed_batch(&mut preqs);
                    for ((win_idx, slot, session), logits) in pending.into_iter().zip(outs) {
                        let mut start = Buf::scratch(TINY.vocab);
                        start.copy_from_slice(&logits[TINY.vocab..]);
                        let mut s =
                            Search::new((5, Rules::Transformers), session, (cases[win_idx].1, EOS));
                        if s.start(start, &mask) {
                            active.push((win_idx, slot, s));
                        } else {
                            results[win_idx] = Some(s.finish());
                            free_slots.push(slot);
                        }
                    }
                }
                if active.is_empty() {
                    break;
                }
                steps += 1;
                if fail_step > 0 && steps == fail_step {
                    engine.fail_next_step();
                }
                let mut reqs = Vec::with_capacity(active.len());
                for (_, _, s) in &mut active {
                    let (sessions, tokens, offered) = s.pending();
                    reqs.push(StepReq {
                        sessions,
                        tokens,
                        offered,
                    });
                }
                let step_outs = gpu.step_batch(&mut reqs);
                let mut still = Vec::with_capacity(active.len());
                for ((win_idx, slot, mut s), out) in active.into_iter().zip(step_outs) {
                    let (sessions, _, _) = s.pending();
                    ended_on_cpu |= sessions.iter().all(|sess| sess.place.is_none());
                    if s.advance(out, &mask) {
                        still.push((win_idx, slot, s));
                    } else {
                        results[win_idx] = Some(s.finish());
                        free_slots.push(slot);
                    }
                }
                active = still;
            }
            (
                results.into_iter().map(Option::unwrap).collect(),
                ended_on_cpu,
            )
        };

        let (batch_ok, on_cpu_ok) = run_batched(&[0, 1, 2, 3, 4], 0);
        assert!(!on_cpu_ok, "clean batched run stayed on GPU");
        let (batch_rev, on_cpu_rev) = run_batched(&[4, 3, 2, 1, 0], 0);
        assert!(!on_cpu_rev, "reversed batched run stayed on GPU");
        for i in 0..cases.len() {
            assert_eq!(
                batch_ok[i].tokens, cpu_refs[i].tokens,
                "batch win {i} vs cpu"
            );
            assert_eq!(
                batch_ok[i].tokens, gpu_singles[i].tokens,
                "batch win {i} vs single gpu"
            );
            // The neighbours of a window do not change a bit of it.
            for (what, other) in [("alone", &gpu_singles[i]), ("reversed", &batch_rev[i])] {
                assert_eq!(batch_ok[i].tokens, other.tokens, "window {i} {what}");
                let (a, b) = (batch_ok[i].log_probability, other.log_probability);
                assert_eq!(a.to_bits(), b.to_bits(), "window {i} {what}: {a} and {b}");
            }
            assert!(
                (batch_ok[i].log_probability - cpu_refs[i].log_probability).abs() < 0.01,
                "batch win {i} logprob drift"
            );
        }

        // Mid-batch GPU failure must fall back cleanly and match CPU tokens.
        let (batch_fail, on_cpu_fail) = run_batched(&[0, 1, 2, 3, 4], 5);
        assert!(on_cpu_fail, "error fallback moved to CPU");
        for i in 0..cases.len() {
            assert_eq!(
                batch_fail[i].tokens, cpu_refs[i].tokens,
                "fallback win {i} vs cpu"
            );
        }
        assert_eq!(crate::gpu::failures_for_test(), 0);
    }

    /// Exercises every beam count `1..=8`, shrinking sequences with arbitrary
    /// parent slots (both single-window megakernel and multi-window batched),
    /// and `d = 768` (covering `single_pass` LN and `split2` GEMV paths) in
    /// both Q8_0 and F16, checking exact match against CPU and zero CUDA errors.
    #[test]
    fn whisper_cuda_every_beam_count_and_slot_matches_cpu() {
        let _lock = crate::gpu::test_lock();
        if !crate::gpu::is_cuda_active() {
            return;
        }
        crate::gpu::reset_failures_for_test();

        let wide_cfg = Config {
            d: 768,
            encoder_layers: 1,
            decoder_layers: 1,
            encoder_heads: 12,
            decoder_heads: 12,
            encoder_ffn: 3072,
            decoder_ffn: 3072,
            mels: 80,
            vocab: 301,
            positions: 64,
            keep: 4,
            max_tokens: 64,
        };
        let make_mel = |cfg: &Config, sound: usize| -> Vec<f32> {
            (0..2 * cfg.positions * cfg.mels)
                .map(|i| match i / cfg.mels < sound {
                    true => ((i % 29) as f32 - 14.0) * 0.05,
                    false => -0.6,
                })
                .collect()
        };

        for (tag, cfg, prec) in [
            ("tiny_q8", TINY, Precision::Q8_0),
            ("wide_q8", wide_cfg.clone(), Precision::Q8_0),
            ("wide_f16", wide_cfg, Precision::F16),
        ] {
            let dir = tiny(&format!("whisper_vary_{tag}"), &cfg);
            let files = Files::open(&dir).unwrap();
            let cpu = Whisper::load_from_files(&files, cfg.clone(), prec, Device::Cpu).unwrap();
            let gpu = Whisper::load_from_files(&files, cfg.clone(), prec, Device::Gpu).unwrap();
            let engine = gpu.gpu.as_ref().expect("cuda decoder loaded");
            engine.block(EOS, &[7, 8]);
            let mel0 = make_mel(&cfg, 40);
            let mel1 = make_mel(&cfg, 24);
            let prompt = [291usize, 292, 293, 294];

            // 1. Single-window: test every beam count m = 1..=8 (full logits & fused top-K)
            //    plus shrinking sequences with non-zero parent slots (m -> 2 -> 1(slot 1)).
            for offered in [0usize, 6usize] {
                for m in 1..=8usize {
                    let _w = gpu.turn(false);
                    let (mut cs, _) = cpu.begin_slot(0, &mel0, m, || ());
                    let (mut gs, _) = gpu.begin_slot(0, &mel0, m, || ());
                    assert!(gs.place.is_some(), "{tag} m={m} on GPU");
                    let _ = cpu.feed_batch(&mut [PromptReq {
                        session: &mut cs,
                        tokens: &prompt,
                        both: false,
                    }]);
                    let _ = gpu.feed_batch(&mut [PromptReq {
                        session: &mut gs,
                        tokens: &prompt,
                        both: false,
                    }]);
                    let mut c_beams: Vec<_> = (0..m).map(|_| cs.clone()).collect();
                    let mut g_beams: Vec<_> = (0..m).map(|_| gs.clone()).collect();
                    let toks: Vec<usize> = (0..m).map(|i| 10 + i * 7).collect();
                    let cout = cpu
                        .step_batch(&mut [StepReq {
                            sessions: &mut c_beams,
                            tokens: &toks,
                            offered: 0,
                        }])
                        .pop()
                        .unwrap();
                    // The same step without offers, for the logits of the GPU.
                    let own = gpu
                        .step_batch(&mut [StepReq {
                            sessions: &mut g_beams.clone(),
                            tokens: &toks,
                            offered: 0,
                        }])
                        .pop()
                        .map(|out| match out {
                            StepOut::Logits(own) => own.to_vec(),
                            StepOut::Offers(_) => unreachable!(),
                        })
                        .unwrap();
                    // The best token of the first beam is one that no step may offer.
                    let free = |id: &usize| ![7, 8].contains(id);
                    let winner = (0..=EOS).filter(free);
                    let winner = winner.max_by(|&a, &b| own[a].total_cmp(&own[b])).unwrap();
                    let blocked = [7, 8, winner];
                    engine.block(EOS, &blocked);
                    let gout = gpu
                        .step_batch(&mut [StepReq {
                            sessions: &mut g_beams,
                            tokens: &toks,
                            offered,
                        }])
                        .pop()
                        .unwrap();
                    assert!(
                        g_beams.iter().all(|s| s.place.is_some()),
                        "{tag} single m={m} offered={offered} fell back to CPU"
                    );
                    match (cout, gout) {
                        (StepOut::Logits(cl), StepOut::Logits(gl)) => {
                            let diff = cl
                                .iter()
                                .zip(gl.iter())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            assert!(diff < 0.08, "{tag} single m={m} logits diff {diff}");
                        }
                        (StepOut::Logits(cl), StepOut::Offers(go)) => {
                            assert_eq!(go.len(), m);
                            for (b, offers) in go.iter().enumerate() {
                                let row = |of: &[f32]| of[b * cfg.vocab..][..cfg.vocab].to_vec();
                                let (own, cpu) = (row(&own), row(&cl));
                                let apart = own.iter().zip(&cpu).map(|(a, b)| (a - b).abs());
                                assert!(apart.fold(0.0f32, f32::max) < 0.08);
                                // The best tokens of the GPU's own logits, in their order.
                                let mut best: Vec<usize> =
                                    (0..=EOS).filter(|id| !blocked.contains(id)).collect();
                                best.sort_by(|&a, &b| own[b].total_cmp(&own[a]).then(a.cmp(&b)));
                                let got: Vec<usize> = offers.iter().map(|offer| offer.0).collect();
                                assert_eq!(got, best[..offered], "{tag} m={m} beam={b}");
                            }
                        }
                        _ => unreachable!(),
                    }
                    if m >= 3 {
                        let pick = [m - 1, m / 2];
                        let mut c_next: Vec<_> = pick.iter().map(|&i| c_beams[i].clone()).collect();
                        let mut g_next: Vec<_> = pick.iter().map(|&i| g_beams[i].clone()).collect();
                        let t2 = [31usize, 42];
                        let cout2 = cpu
                            .step_batch(&mut [StepReq {
                                sessions: &mut c_next,
                                tokens: &t2,
                                offered: 0,
                            }])
                            .pop()
                            .unwrap();
                        let gout2 = gpu
                            .step_batch(&mut [StepReq {
                                sessions: &mut g_next,
                                tokens: &t2,
                                offered,
                            }])
                            .pop()
                            .unwrap();
                        assert!(
                            g_next.iter().all(|s| s.place.is_some()),
                            "{tag} shrink {m}->2 offered={offered} fell back"
                        );
                        if let (StepOut::Logits(cl), StepOut::Logits(gl)) = (cout2, gout2) {
                            let diff = cl
                                .iter()
                                .zip(gl.iter())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            assert!(diff < 0.08, "{tag} shrink {m}->2 diff {diff}");
                        }
                        let mut c1 = vec![c_next[1].clone()];
                        let mut g1 = vec![g_next[1].clone()];
                        let cout1 = cpu
                            .step_batch(&mut [StepReq {
                                sessions: &mut c1,
                                tokens: &[55],
                                offered: 0,
                            }])
                            .pop()
                            .unwrap();
                        let gout1 = gpu
                            .step_batch(&mut [StepReq {
                                sessions: &mut g1,
                                tokens: &[55],
                                offered,
                            }])
                            .pop()
                            .unwrap();
                        assert!(
                            g1[0].place.is_some(),
                            "{tag} shrink 2->1(slot 1) offered={offered} fell back"
                        );
                        if let (StepOut::Logits(cl), StepOut::Logits(gl)) = (cout1, gout1) {
                            let diff = cl
                                .iter()
                                .zip(gl.iter())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            assert!(diff < 0.08, "{tag} shrink 2->1 diff {diff}");
                        }
                    }
                }
            }

            // 2. Multi-window batched: heterogeneous beam counts (5, 3) and
            //    shrinking with non-zero parent slots, plus lone non-zero batch_slot.
            {
                let _w = gpu.turn(false);
                let (mut c0, _) = cpu.begin_slot(0, &mel0, 5, || ());
                let (mut c1, _) = cpu.begin_slot(1, &mel1, 3, || ());
                let (mut g0, _) = gpu.begin_slot(0, &mel0, 5, || ());
                let (mut g1, _) = gpu.begin_slot(1, &mel1, 3, || ());
                let _ = cpu.feed_batch(&mut [
                    PromptReq {
                        session: &mut c0,
                        tokens: &prompt,
                        both: false,
                    },
                    PromptReq {
                        session: &mut c1,
                        tokens: &prompt[..2],
                        both: false,
                    },
                ]);
                let _ = gpu.feed_batch(&mut [
                    PromptReq {
                        session: &mut g0,
                        tokens: &prompt,
                        both: false,
                    },
                    PromptReq {
                        session: &mut g1,
                        tokens: &prompt[..2],
                        both: false,
                    },
                ]);
                let mut cb0: Vec<_> = (0..5).map(|_| c0.clone()).collect();
                let mut cb1: Vec<_> = (0..3).map(|_| c1.clone()).collect();
                let mut gb0: Vec<_> = (0..5).map(|_| g0.clone()).collect();
                let mut gb1: Vec<_> = (0..3).map(|_| g1.clone()).collect();
                let couts = cpu.step_batch(&mut [
                    StepReq {
                        sessions: &mut cb0,
                        tokens: &[11, 12, 13, 14, 15],
                        offered: 0,
                    },
                    StepReq {
                        sessions: &mut cb1,
                        tokens: &[21, 22, 23],
                        offered: 0,
                    },
                ]);
                let gouts = gpu.step_batch(&mut [
                    StepReq {
                        sessions: &mut gb0,
                        tokens: &[11, 12, 13, 14, 15],
                        offered: 0,
                    },
                    StepReq {
                        sessions: &mut gb1,
                        tokens: &[21, 22, 23],
                        offered: 0,
                    },
                ]);
                assert!(gb0.iter().chain(&gb1).all(|s| s.place.is_some()));
                for (co, go) in couts.into_iter().zip(gouts) {
                    if let (StepOut::Logits(cl), StepOut::Logits(gl)) = (co, go) {
                        let diff = cl
                            .iter()
                            .zip(gl.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(diff < 0.08, "{tag} multi mixed beams diff {diff}");
                    }
                }
                // Drop window 0, shrink window 1 (batch_slot = 1) from 3 -> 1 picking slot 2.
                let mut cb1_s = vec![cb1[2].clone()];
                let mut gb1_s = vec![gb1[2].clone()];
                let cout_s = cpu
                    .step_batch(&mut [StepReq {
                        sessions: &mut cb1_s,
                        tokens: &[66],
                        offered: 0,
                    }])
                    .pop()
                    .unwrap();
                let gout_s = gpu
                    .step_batch(&mut [StepReq {
                        sessions: &mut gb1_s,
                        tokens: &[66],
                        offered: 0,
                    }])
                    .pop()
                    .unwrap();
                assert!(gb1_s[0].place.is_some());
                if let (StepOut::Logits(cl), StepOut::Logits(gl)) = (cout_s, gout_s) {
                    let diff = cl
                        .iter()
                        .zip(gl.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(diff < 0.08, "{tag} lone non-zero batch_slot diff {diff}");
                }
            }
        }
        assert_eq!(crate::gpu::failures_for_test(), 0);
    }
}
