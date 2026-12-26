//! Moonshine (Useful Sensors, tiny and base): a conv stem over raw audio,
//! a transformer encoder and decoder with rotary positions, and a gated
//! SiLU MLP in the decoder. Tensor names follow the Hugging Face
//! `MoonshineForConditionalGeneration` files.

use crate::config::Json;
use crate::cpu::pace::Pace;
use crate::cpu::{activation, buf::Buf, gemm::Dense, kernels::Quantized, team};
use crate::layers::{
    argmax, attention, attention_step_kv_group, attention_steps, attention_with,
    attention_with_head, conv_columns, linear, stacked, Gelu, HeadMajor, Norm, Rotary,
};
use crate::models::files::Files;
use crate::models::parts::beam;
use crate::models::parts::logit_bias::{self as bias, Bias, BiasWeights};
use crate::models::parts::moonshine_streaming::{StreamConfig, StreamingEncoder};
use crate::models::{speech_windows, Family};
use crate::text::sentencepiece::Tokenizer;
use crate::{Device, Options, Precision, Segment};
use parking_lot::RwLock;
use std::sync::Arc;

/// Most tokens per second of speech that decoding may write, against
/// loops: what each model card's `token_limit_factor` gives for the
/// model's language (UsefulSensors/moonshine-tiny, -tiny-uk, -tiny-ar ...).
fn tokens_per_second(language: &str) -> f32 {
    match language {
        "en" => 6.5,
        "uk" => 8.0,
        _ => 13.0,
    }
}
/// Beams unless the caller sets `Options::beam`: on the 456 English test
/// clips 5 beams gave 557 and 415 errors (tiny, base), greedy 653 and 477.
const BEAMS: usize = 5;
/// Whose beam search rules to follow: those of Transformers, Moonshine's
/// reference implementation (557 and 415 errors, OpenAI's 561 and 417).
const BEAM_RULES: crate::models::parts::beam::Rules =
    crate::models::parts::beam::Rules::Transformers;
/// Longest window per pass; the decoder holds 194 positions.
const WINDOW_SAMPLES: usize = 30 * crate::SAMPLE_RATE as usize;

struct Config {
    d: usize,
    ffn: usize,
    heads: usize,
    encoder_layers: usize,
    decoder_layers: usize,
    vocab: usize,
    max_tokens: usize,
    bos: usize,
    eos: usize,
    rotary_dims: usize,
    rope_base: f32,
    /// The encoder MLP activation (`encoder_hidden_act`).
    gelu: Gelu,
    tokens_per_second: f32,
    /// Moonshine Streaming's encoder, else the conv stem and full attention.
    streaming: Option<StreamConfig>,
    /// The output head is the token table (Moonshine), or `proj_out`.
    tied: bool,
}

impl Config {
    fn parse(json: &Json) -> Result<Self, String> {
        let num = |key: &str| json.num(key);
        let d = num("hidden_size")?;
        let heads = num("encoder_num_attention_heads")?;
        let vocab = num("vocab_size")?;
        let max_tokens = num("max_position_embeddings")?;
        let bos = num("decoder_start_token_id")?;
        let eos = num("eos_token_id")?;
        if d == 0
            || heads == 0
            || vocab == 0
            || max_tokens == 0
            || bos >= vocab
            || eos >= vocab
            || num("decoder_num_attention_heads")? != heads
            || num("encoder_num_key_value_heads")? != heads
            || num("decoder_num_key_value_heads")? != heads
            || !d.is_multiple_of(heads)
        {
            return Err("config.json describes a Moonshine shape this engine does not run".into());
        }
        let factor = json.float("partial_rotary_factor").unwrap_or(1.0);
        // The share of a head that turns. A larger number asked for a
        // position table of that size (found by `bench/hostile.py`).
        if !(factor > 0.0 && factor <= 1.0) {
            return Err("config.json: partial_rotary_factor is not above 0 and at most 1".into());
        }
        Ok(Self {
            d,
            ffn: num("intermediate_size")?,
            heads,
            encoder_layers: num("encoder_num_hidden_layers")?,
            decoder_layers: num("decoder_num_hidden_layers")?,
            vocab,
            max_tokens,
            bos,
            eos,
            // int(head_dim * factor), rounded down to whole pairs.
            rotary_dims: ((d / heads) as f64 * factor) as usize / 2 * 2,
            rope_base: json.float("rope_theta").unwrap_or(10_000.0) as f32,
            gelu: Gelu::parse(json.str("encoder_hidden_act").unwrap_or("gelu"))?,
            // A GGUF file names the language; a Hugging Face folder is English.
            tokens_per_second: tokens_per_second(
                json.get("languages")
                    .get(0)
                    .and_then(|code| code.as_str())
                    .unwrap_or("en"),
            ),
            streaming: StreamConfig::parse(json)?,
            tied: json.flag("tie_word_embeddings") != Some(false),
        })
    }
}

struct EncoderLayer {
    norm_attn: Norm,
    qkv: Dense,
    out: Dense,
    norm_mlp: Norm,
    fc1: Dense,
    fc2: Dense,
}

struct DecoderLayer {
    norm_self: Norm,
    self_qkv: Dense,
    self_out: Dense,
    norm_cross: Norm,
    cross_q: Dense,
    cross_kv: Dense,
    cross_out: Dense,
    norm_mlp: Norm,
    /// `2 * ffn` outputs: the value half, then the gate half.
    fc1: Dense,
    fc2: Dense,
}

/// Moonshine's conv stem and encoder layers, or Moonshine Streaming's encoder.
enum Encoder {
    Conv(Box<ConvEncoder>),
    Streaming(Box<StreamingEncoder>),
}

struct ConvEncoder {
    conv1: Dense,
    group_norm: (Vec<f32>, Vec<f32>),
    conv2: Dense,
    conv3: Dense,
    layers: Vec<EncoderLayer>,
    norm: Norm,
}

pub struct Moonshine {
    config: Config,
    encoder: Encoder,
    decoder: Vec<DecoderLayer>,
    decoder_norm: Norm,
    /// How the threads share a beam step.
    pace: Pace,
    /// Token embeddings; also the output projection when tied.
    embed: Dense,
    /// The output projection of an untied model (Moonshine Streaming).
    head: Option<Dense>,
    rotary: Rotary,
    tokenizer: Tokenizer,
    dictionary: RwLock<Option<Arc<Bias>>>,
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    cuda: Option<crate::gpu::cuda::moonshine::MoonshineCuda>,
}

impl Moonshine {
    /// Encoder output, `frames x d`.
    fn encode(&self, samples: &[f32]) -> (Buf, usize) {
        let (conv1, group_norm, conv2, conv3, layers, norm) = match &self.encoder {
            Encoder::Streaming(stream) => return stream.encode(samples),
            Encoder::Conv(stem) => (
                &stem.conv1,
                &stem.group_norm,
                &stem.conv2,
                &stem.conv3,
                &stem.layers,
                &stem.norm,
            ),
        };
        let c = &self.config;
        let d = c.d;
        let l1 = (samples.len() - 127) / 64 + 1;
        let l2 = (l1 - 7) / 3 + 1;
        let frames = (l2 - 3) / 2 + 1;
        let mut x = {
            let mut h = {
                let mut h1 = {
                    let cols = conv_columns(samples, (samples.len(), 1), (127, 64, 0), l1);
                    conv1.forward(&cols, l1)
                };
                activation::tanh(&mut h1);
                // Group norm with one group: statistics over every channel and frame.
                let n = h1.len() as f32;
                let mean = h1.iter().sum::<f32>() / n;
                let var = h1.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
                let inv = 1.0 / (var + 1e-5).sqrt();
                let (weight, bias) = group_norm;
                team::chunks_mut(&mut h1, d, |_, row| {
                    for ((v, w), b) in row.iter_mut().zip(weight).zip(bias) {
                        *v = (*v - mean) * inv * w + b;
                    }
                });
                let cols = conv_columns(&h1, (l1, d), (7, 3, 0), l2);
                drop(h1);
                conv2.forward(&cols, l2)
            };
            // The conv stem always uses the exact form (`F.gelu`).
            Gelu::Exact.apply(&mut h, 2 * d);
            let cols = conv_columns(&h, (l2, 2 * d), (3, 2, 0), frames);
            drop(h);
            conv3.forward(&cols, frames)
        };
        Gelu::Exact.apply(&mut x, d);
        if layers.is_empty() {
            return (norm.apply(&x, d), frames);
        }
        let mut normed = layers[0].norm_attn.apply(&x, d);
        for (i, layer) in layers.iter().enumerate() {
            let att_out = {
                let att = {
                    let mut qkv = layer.qkv.forward(&normed, frames);
                    drop(normed);
                    self.rotary
                        .apply(&mut qkv, (frames, 3 * d), (c.heads, d / c.heads), 0);
                    self.rotary
                        .apply(&mut qkv[d..], (frames, 3 * d), (c.heads, d / c.heads), 0);
                    attention(
                        (&qkv, 3 * d),
                        (&qkv[d..], 3 * d),
                        (&qkv[2 * d..], 3 * d),
                        (frames, frames),
                        (d, c.heads, c.heads),
                        false,
                    )
                };
                layer.out.forward(&att, frames)
            };
            let normed_mlp = layer.norm_mlp.residual(&mut x, &att_out, 1.0);
            drop(att_out);
            let ffn_out = layer
                .fc1
                .forward_gelu_pair(&layer.fc2, &normed_mlp, frames, c.gelu);
            normed = match layers.get(i + 1) {
                Some(next) => next.norm_attn.residual(&mut x, &ffn_out, 1.0),
                None => norm.residual(&mut x, &ffn_out, 1.0),
            };
        }
        (normed, frames)
    }

    #[cfg(all(feature = "gpu", target_vendor = "apple"))]
    fn metal_cross_kv(
        &self,
        encoded: &[f32],
        frames: usize,
        pack: impl Fn(&[f32]) -> HeadMajor,
    ) -> Option<Vec<HeadMajor>> {
        if frames < crate::gpu::MIN_ROWS || self.decoder.len() < 2 {
            return None;
        }
        // Keep each submission within 8 MiB of output, even for long windows.
        let stride = encoded.len().checked_mul(2)?;
        let batch = (8usize << 20).checked_div(stride.checked_mul(4)?)?;
        if batch < 2 {
            return None;
        }
        let mats = self
            .decoder
            .iter()
            .map(|l| l.cross_kv.gpu_mat())
            .collect::<Option<Vec<_>>>()?;
        // Ternary products quantize directly from f32 and cannot share this conversion.
        if mats.iter().any(|m| m.is_ternary()) {
            return None;
        }
        let result = crate::gpu::try_product(|| {
            let mut cross = Vec::with_capacity(mats.len());
            for layers in mats.chunks(batch) {
                let kv = crate::gpu::metal::cross_kv(layers, encoded, frames, self.config.d)?;
                cross.extend(kv.chunks_exact(stride).map(&pack));
            }
            Ok(cross)
        });
        Some(result.unwrap_or_else(|| {
            // Discard all batches on error. Do not retry on the GPU.
            self.decoder
                .iter()
                .map(|l| pack(&l.cross_kv.forward_cpu(encoded, frames, false)))
                .collect()
        }))
    }

    fn cross_attention(&self, encoded: &[f32], frames: usize) -> Vec<HeadMajor> {
        let d = self.config.d;
        let heads = self.config.heads;
        let pack =
            |kv: &[f32]| HeadMajor::new((kv, 2 * d), (&kv[d..], 2 * d), frames, (d / heads, heads));
        #[cfg(all(feature = "gpu", target_vendor = "apple"))]
        if let Some(cross) = self.metal_cross_kv(encoded, frames, pack) {
            return cross;
        }
        self.decoder
            .iter()
            .map(|l| pack(&l.cross_kv.forward(encoded, frames)))
            .collect()
    }

    fn generate(
        &self,
        (encoded, frames): &(Buf, usize),
        limit: usize,
        beam: usize,
        dictionary: Option<&Bias>,
    ) -> Vec<usize> {
        let c = &self.config;
        let d = c.d;
        let cross = self.cross_attention(encoded, *frames);
        let mut cache = Cache {
            keys: vec![Vec::with_capacity(limit * d); c.decoder_layers],
            values: vec![Vec::with_capacity(limit * d); c.decoder_layers],
            position: 0,
        };
        let mut scratch = StepScratch::new(c.d, c.ffn, self.min_ff_group());
        let mut logits = self.step(&cross, &mut cache, c.bos, &mut scratch);
        // The dictionary works on greedy decoding; with one, decode greedy.
        if beam > 1 && dictionary.is_none() {
            let step = |caches: &mut [Cache], tokens: &[usize]| {
                self.step_beams(&cross, caches, tokens, &mut scratch)
            };
            return beam::search(
                (beam, BEAM_RULES),
                (cache, logits),
                (limit, c.eos),
                |_, _| {},
                step,
            )
            .tokens;
        }
        let mut ids = Vec::new();
        let mut run = dictionary.map(bias::Run::new);
        loop {
            let token = match &mut run {
                Some(run) => run.pick(&mut logits),
                None => argmax(&logits),
            };
            if token == c.eos {
                break;
            }
            match &mut run {
                Some(run) => run.push(token),
                None => ids.push(token),
            }
            if run.as_ref().map_or(ids.len(), bias::Run::len) == limit {
                break;
            }
            logits = self.step(&cross, &mut cache, token, &mut scratch);
        }
        run.map_or(ids, bias::Run::finish)
    }

    fn min_ff_group(&self) -> Option<usize> {
        let groups = self.decoder.iter().filter_map(|l| l.fc2.quant_spec());
        groups.map(|spec| spec.group).min()
    }

    fn supports_persistent_step(&self, m: usize) -> bool {
        if !team::persistent_enabled() || m == 0 || m > 8 || self.decoder.is_empty() {
            return false;
        }
        let out_proj = self.head.as_ref().unwrap_or(&self.embed);
        if !out_proj.supports_persistent_cpu() {
            return false;
        }
        let c = &self.config;
        self.decoder.iter().all(|l| {
            l.self_qkv.supports_persistent_cpu()
                && l.self_out.supports_persistent_cpu()
                && l.cross_q.supports_persistent_cpu()
                && l.cross_out.supports_persistent_cpu()
                && l.fc1.supports_persistent_cpu()
                && l.fc1.quant_spec().is_none()
                && l.fc2.supports_persistent_cpu()
                && l.fc2
                    .quant_spec()
                    .is_none_or(|spec| c.ffn.is_multiple_of(spec.group))
        })
    }

    fn step_beams(
        &self,
        cross: &[HeadMajor],
        caches: &mut [Cache],
        tokens: &[usize],
        scratch: &mut StepScratch,
    ) -> Buf {
        if self.supports_persistent_step(tokens.len()) {
            return self.step_beams_persistent(cross, caches, tokens, scratch);
        }
        self.step_beams_fallback(cross, caches, tokens)
    }

    fn step_beams_persistent(
        &self,
        cross: &[HeadMajor],
        caches: &mut [Cache],
        tokens: &[usize],
        scratch: &mut StepScratch,
    ) -> Buf {
        let c = &self.config;
        let (d, ff, heads, hd, m) = (c.d, c.ffn, c.heads, c.d / c.heads, tokens.len());
        scratch.ensure(m, d, ff);
        for (row, &token) in scratch.x[..m * d].chunks_exact_mut(d).zip(tokens) {
            self.embed.row(token, row);
        }
        let out_proj = self.head.as_ref().unwrap_or(&self.embed);
        let mut logits = Buf::scratch(m * c.vocab);
        let x_ptr = team::SendPtr::new(&mut scratch.x);
        let qkv_ptr = team::SendPtr::new(&mut scratch.qkv);
        let q_cross_ptr = team::SendPtr::new(&mut scratch.q_cross);
        let att_ptr = team::SendPtr::new(&mut scratch.att);
        let gated_ptr = team::SendPtr::new(&mut scratch.gated);
        let q_ff_slab = scratch.q_ff.as_mut().map(Quantized::slab);
        let cache_ptr = team::SendPtr::new(caches);
        let logits_ptr = team::SendPtr::new(&mut logits);

        team::persistent_step(&self.pace, |w| {
            macro_rules! barrier {
                () => {
                    if !w.barrier() {
                        return;
                    }
                };
            }
            STEP_LOCAL.with(|cell| {
                let mut local = cell.borrow_mut();
                let (norm_local, val_tile, gate_tile) = &mut *local;
                if norm_local.len() < m * d {
                    norm_local.resize(m * d, 0.0);
                }
                let norm_buf = &mut norm_local[..m * d];
                let ff_cols = w.aligned_range(ff, 4);
                let clen = ff_cols.len();
                let need_tile = m * clen;
                if val_tile.len() < need_tile {
                    val_tile.resize(need_tile, 0.0);
                }
                if gate_tile.len() < need_tile {
                    gate_tile.resize(need_tile, 0.0);
                }
                let val_buf = &mut val_tile[..need_tile];
                let gate_buf = &mut gate_tile[..need_tile];

                for (l, layer) in self.decoder.iter().enumerate() {
                    // SAFETY: all workers execute phases in lockstep between barriers;
                    // each phase writes disjoint column, beam, or head slices.
                    unsafe {
                        // Phase 1: local norm_self + self_qkv projection.
                        let x_slice = x_ptr.slice(0, m * d);
                        for (src, dst) in x_slice.chunks_exact(d).zip(norm_buf.chunks_exact_mut(d))
                        {
                            layer.norm_self.apply_row(src, dst);
                        }
                        layer.self_qkv.forward_worker_into(
                            norm_buf,
                            None,
                            m,
                            qkv_ptr.as_mut_ptr(),
                            w,
                        );
                        barrier!();

                        // Phase 2: per-beam rotary + K/V cache append.
                        for b in w.range(m) {
                            let row = qkv_ptr.slice_mut(b * 3 * d, 3 * d);
                            let cache = &mut cache_ptr.slice_mut(b, 1)[0];
                            let position = cache.position;
                            self.rotary.apply(row, (1, 3 * d), (heads, hd), position);
                            self.rotary
                                .apply(&mut row[d..], (1, 3 * d), (heads, hd), position);
                            cache.keys[l].extend_from_slice(&row[d..2 * d]);
                            cache.values[l].extend_from_slice(&row[2 * d..]);
                        }
                        barrier!();

                        // Phase 3: per-(beam, head) self-attention.
                        for task in w.range(m * heads) {
                            let (b, h) = (task / heads, task % heads);
                            let q_row = qkv_ptr.slice(b * 3 * d, 3 * d);
                            let cache = &cache_ptr.slice(b, 1)[0];
                            attention_step_kv_group(
                                q_row,
                                &cache.keys[l],
                                &cache.values[l],
                                (heads, heads, hd),
                                h,
                                |_, src| {
                                    att_ptr.slice_mut(b * d + h * hd, hd).copy_from_slice(src);
                                },
                            );
                        }
                        barrier!();

                        // Phase 4: x += self_out(att).
                        layer.self_out.forward_worker_residual(
                            att_ptr.slice(0, m * d),
                            None,
                            m,
                            1.0,
                            x_ptr.as_mut_ptr(),
                            w,
                        );
                        barrier!();

                        // Phase 5: local norm_cross + cross_q projection.
                        let x_slice = x_ptr.slice(0, m * d);
                        for (src, dst) in x_slice.chunks_exact(d).zip(norm_buf.chunks_exact_mut(d))
                        {
                            layer.norm_cross.apply_row(src, dst);
                        }
                        layer.cross_q.forward_worker_into(
                            norm_buf,
                            None,
                            m,
                            q_cross_ptr.as_mut_ptr(),
                            w,
                        );
                        barrier!();

                        // Phase 6: per-head cross-attention over cached encoder K/V.
                        let q_cross_slice = q_cross_ptr.slice(0, m * d);
                        for h in w.range(heads) {
                            attention_with_head(
                                (q_cross_slice, d),
                                &cross[l],
                                h,
                                m,
                                (d, heads),
                                false,
                                att_ptr.as_mut_ptr(),
                            );
                        }
                        barrier!();

                        // Phase 7: x += cross_out(att).
                        layer.cross_out.forward_worker_residual(
                            att_ptr.slice(0, m * d),
                            None,
                            m,
                            1.0,
                            x_ptr.as_mut_ptr(),
                            w,
                        );
                        barrier!();

                        // Phase 8: local norm_mlp + balanced fc1 value/gate + SiLU * -> gated.
                        let x_slice = x_ptr.slice(0, m * d);
                        for (src, dst) in x_slice.chunks_exact(d).zip(norm_buf.chunks_exact_mut(d))
                        {
                            layer.norm_mlp.apply_row(src, dst);
                        }
                        if clen > 0 {
                            layer.fc1.forward_cols_panel_into(
                                norm_buf,
                                m,
                                ff_cols.clone(),
                                val_buf.as_mut_ptr(),
                            );
                            layer.fc1.forward_cols_panel_into(
                                norm_buf,
                                m,
                                ff + ff_cols.start..ff + ff_cols.end,
                                gate_buf.as_mut_ptr(),
                            );
                            for r in 0..m {
                                let g_row = &mut gate_buf[r * clen..(r + 1) * clen];
                                let v_row = &val_buf[r * clen..(r + 1) * clen];
                                activation::silu(g_row);
                                let dst = gated_ptr.slice_mut(r * ff + ff_cols.start, clen);
                                for ((o, &v), &g) in dst.iter_mut().zip(v_row).zip(g_row.iter()) {
                                    *o = v * g;
                                }
                            }
                        }
                        barrier!();

                        // Phase 9: optional quantize + x += fc2(gated).
                        let gated_slice = gated_ptr.slice(0, m * ff);
                        let q_view = match (layer.fc2.quant_spec(), q_ff_slab) {
                            (Some(spec), Some(slab)) => {
                                for b in w.range(m) {
                                    slab.put(spec, &gated_slice[b * ff..(b + 1) * ff], b, ff, 0);
                                }
                                barrier!();
                                Some(slab.view(m, ff, spec.group))
                            }
                            _ => None,
                        };
                        layer.fc2.forward_worker_residual(
                            gated_slice,
                            q_view,
                            m,
                            1.0,
                            x_ptr.as_mut_ptr(),
                            w,
                        );
                        barrier!();
                    }
                }

                // Final norm + output head projection into `logits`.
                // SAFETY: `x` is read-only after the last layer's barrier; each worker owns
                // disjoint columns of `logits`.
                unsafe {
                    let x_slice = x_ptr.slice(0, m * d);
                    for (src, dst) in x_slice.chunks_exact(d).zip(norm_buf.chunks_exact_mut(d)) {
                        self.decoder_norm.apply_row(src, dst);
                    }
                    out_proj.forward_worker_into(norm_buf, None, m, logits_ptr.as_mut_ptr(), w);
                }
            });
        });

        caches.iter_mut().for_each(|cache| cache.position += 1);
        logits
    }

    fn step_beams_fallback(
        &self,
        cross: &[HeadMajor],
        caches: &mut [Cache],
        tokens: &[usize],
    ) -> Buf {
        let c = &self.config;
        let (d, m) = (c.d, tokens.len());
        let mut x = Buf::scratch(m * d);
        for (row, &token) in x.chunks_exact_mut(d).zip(tokens) {
            self.embed.row(token, row);
        }
        let normed = if self.decoder.is_empty() {
            self.decoder_norm.apply(&x, d)
        } else {
            let mut normed = self.decoder[0].norm_self.apply(&x, d);
            for (l, layer) in self.decoder.iter().enumerate() {
                let mut qkv = layer.self_qkv.forward(&normed, m);
                let mut att = Buf::scratch(m * d);
                for (row, cache) in qkv.chunks_exact_mut(3 * d).zip(caches.iter_mut()) {
                    let position = cache.position;
                    self.rotary
                        .apply(row, (1, 3 * d), (c.heads, d / c.heads), position);
                    self.rotary
                        .apply(&mut row[d..], (1, 3 * d), (c.heads, d / c.heads), position);
                    cache.keys[l].extend_from_slice(&row[d..2 * d]);
                    cache.values[l].extend_from_slice(&row[2 * d..]);
                }
                let seen = &*caches;
                attention_steps(
                    (&qkv, 3 * d),
                    |beam| (&seen[beam].keys[l][..], &seen[beam].values[l][..]),
                    m,
                    (d, c.heads, c.heads),
                    &mut att,
                );
                let normed_cross =
                    layer
                        .norm_cross
                        .residual(&mut x, &layer.self_out.forward(&att, m), 1.0);
                let q = layer.cross_q.forward(&normed_cross, m);
                let att = attention_with((&q, d), &cross[l], m, (d, c.heads), false);
                let normed_mlp =
                    layer
                        .norm_mlp
                        .residual(&mut x, &layer.cross_out.forward(&att, m), 1.0);
                let mut wide = layer.fc1.forward(&normed_mlp, m);
                let mut gated = Buf::scratch(m * c.ffn);
                for (row, out) in wide
                    .chunks_exact_mut(2 * c.ffn)
                    .zip(gated.chunks_exact_mut(c.ffn))
                {
                    let (value, gate) = row.split_at_mut(c.ffn);
                    activation::silu(gate);
                    for ((o, v), g) in out.iter_mut().zip(value.iter()).zip(gate.iter()) {
                        *o = v * g;
                    }
                }
                let ffn_out = layer.fc2.forward(&gated, m);
                normed = match self.decoder.get(l + 1) {
                    Some(next) => next.norm_self.residual(&mut x, &ffn_out, 1.0),
                    None => self.decoder_norm.residual(&mut x, &ffn_out, 1.0),
                };
            }
            normed
        };
        caches.iter_mut().for_each(|cache| cache.position += 1);
        self.head
            .as_ref()
            .unwrap_or(&self.embed)
            .forward(&normed, m)
    }

    fn step(
        &self,
        cross: &[HeadMajor],
        cache: &mut Cache,
        token: usize,
        scratch: &mut StepScratch,
    ) -> Buf {
        self.step_beams(cross, std::slice::from_mut(cache), &[token], scratch)
    }
}

impl Family for Moonshine {
    fn load(
        files: &Files,
        config: &Json,
        precision: Precision,
        device: Device,
    ) -> Result<Self, String> {
        let c = Config::parse(config)?;
        let t = files.tensors(precision, device)?;
        let d = c.d;
        let attn = |p: &str, n: &str| format!("{p}.{n}");
        let encoder_layers = if c.streaming.is_some() {
            0
        } else {
            c.encoder_layers
        };
        let layers = (0..encoder_layers)
            .map(|i| -> Result<EncoderLayer, String> {
                let p = format!("model.encoder.layers.{i}");
                let a = format!("{p}.self_attn");
                Ok(EncoderLayer {
                    norm_attn: Norm::load(&t, &format!("{p}.input_layernorm"), d)?,
                    qkv: stacked(
                        &t,
                        &[
                            &attn(&a, "q_proj"),
                            &attn(&a, "k_proj"),
                            &attn(&a, "v_proj"),
                        ],
                        d,
                        d,
                    )?,
                    out: linear(&t, &attn(&a, "o_proj"), d, d)?,
                    norm_mlp: Norm::load(&t, &format!("{p}.post_attention_layernorm"), d)?,
                    fc1: linear(&t, &format!("{p}.mlp.fc1"), c.ffn, d)?,
                    fc2: linear(&t, &format!("{p}.mlp.fc2"), d, c.ffn)?,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // A decoder step has at most one row per beam, below the GPU threshold.
        // Only cross_kv runs over all encoder frames. CUDA loads its own decoder.
        let step = |name: &str, out, input| Dense::load_deferred(&t, &[(name, out)], input);
        let decoder = (0..c.decoder_layers)
            .map(|i| -> Result<DecoderLayer, String> {
                let p = format!("model.decoder.layers.{i}");
                let own = format!("{p}.self_attn");
                let cross = format!("{p}.encoder_attn");
                Ok(DecoderLayer {
                    norm_self: Norm::load(&t, &format!("{p}.input_layernorm"), d)?,
                    self_qkv: Dense::load_deferred(
                        &t,
                        &[
                            (&attn(&own, "q_proj"), d),
                            (&attn(&own, "k_proj"), d),
                            (&attn(&own, "v_proj"), d),
                        ],
                        d,
                    )?,
                    self_out: step(&attn(&own, "o_proj"), d, d)?,
                    norm_cross: Norm::load(&t, &format!("{p}.post_attention_layernorm"), d)?,
                    cross_q: step(&attn(&cross, "q_proj"), d, d)?,
                    cross_kv: stacked(
                        &t,
                        &[&attn(&cross, "k_proj"), &attn(&cross, "v_proj")],
                        d,
                        d,
                    )?,
                    cross_out: step(&attn(&cross, "o_proj"), d, d)?,
                    norm_mlp: Norm::load(&t, &format!("{p}.final_layernorm"), d)?,
                    fc1: step(&format!("{p}.mlp.fc1"), 2 * c.ffn, d)?,
                    fc2: step(&format!("{p}.mlp.fc2"), d, c.ffn)?,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut c = c;
        let encoder = match c.streaming.take() {
            Some(stream) => Encoder::Streaming(Box::new(StreamingEncoder::load(&t, stream, d)?)),
            None => Encoder::Conv(Box::new(ConvEncoder {
                conv1: linear(&t, "model.encoder.conv1", d, 127)?,
                group_norm: (
                    t.f32_len("model.encoder.groupnorm.weight", d)?,
                    t.f32_len("model.encoder.groupnorm.bias", d)?,
                ),
                conv2: linear(&t, "model.encoder.conv2", 2 * d, 7 * d)?,
                conv3: linear(&t, "model.encoder.conv3", d, 3 * 2 * d)?,
                layers,
                norm: Norm::load(&t, "model.encoder.layer_norm", d)?,
            })),
        };
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        let cuda = if device == Device::Gpu
            && matches!(encoder, Encoder::Conv(_))
            && c.gelu == Gelu::Exact
            && crate::gpu::is_cuda_active()
        {
            match crate::gpu::cuda::moonshine::MoonshineCuda::load(
                &t,
                d,
                c.heads,
                c.ffn,
                c.encoder_layers,
                c.decoder_layers,
                c.vocab,
                c.max_tokens,
                c.bos,
                c.eos,
                c.rotary_dims,
                c.rope_base,
                c.tied,
            ) {
                Ok(m) => Some(m),
                Err(err) => {
                    crate::gpu::log_fallback(&err);
                    None
                }
            }
        } else {
            None
        };
        Ok(Self {
            encoder,
            head: match c.tied {
                true => None,
                false => Some(step("proj_out", c.vocab, d)?),
            },
            decoder,
            decoder_norm: Norm::load(&t, "model.decoder.norm", d)?,
            pace: Pace::default(),
            embed: Dense::table(&t, "model.decoder.embed_tokens.weight", c.vocab, d)?,
            rotary: Rotary::interleaved(c.rotary_dims, c.rope_base),
            tokenizer: Tokenizer::parse(files.json("tokenizer.json")?)?,
            dictionary: RwLock::new(None),
            config: c,
            #[cfg(all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            cuda,
        })
    }

    /// Moonshine is English only; `options.language` changes nothing.
    /// Terms to favor while decoding; with terms set, decoding is greedy (the
    /// bonuses follow one sequence). See `parakeet::bias`.
    fn set_dictionary(&self, terms: &[String], weights: BiasWeights) -> Vec<String> {
        let (bias, skipped) = bias::build(&self.tokenizer, terms, weights);
        *self.dictionary.write() = bias.map(Arc::new);
        skipped
    }

    fn segments(&self, samples: &[f32], options: &Options) -> Vec<Segment> {
        // A copy: a call must not wait for its turn with the lock (`cpu::turn`).
        let dictionary = self.dictionary.read().clone();
        speech_windows(samples, WINDOW_SAMPLES, options, |window| {
            // The encoder needs at least one output frame.
            let least = match &self.encoder {
                Encoder::Conv(_) => 127 + 64 * (6 + 2 * 3),
                Encoder::Streaming(stream) => stream.min_samples(),
            };
            if window.len() < least {
                return String::new();
            }
            let limit = ((window.len() as f32 / crate::SAMPLE_RATE as f32
                * self.config.tokens_per_second) as usize
                + 4)
            .min(self.config.max_tokens);
            let beams = options.beams(BEAMS);
            #[cfg(all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            if dictionary.is_none() {
                if let Some(cuda) = &self.cuda {
                    if beams == 1 {
                        if let Some(ids) = crate::gpu::try_run(|| {
                            cuda.transcribe_greedy(window, limit, self.config.rope_base)
                        }) {
                            return self.tokenizer.decode(&ids).trim().to_string();
                        }
                    } else if beams <= 8 {
                        if let Some((gen, logits)) =
                            crate::gpu::try_run(|| cuda.begin_beams(window, self.config.rope_base))
                        {
                            let mut ok = true;
                            let best = beam::search_fused(
                                (beams, BEAM_RULES),
                                (0u32, logits),
                                (limit, self.config.eos),
                                |_, _| {},
                                |slots: &mut [u32], tokens: &[usize], offered: usize| {
                                    let Some(out) = cuda.step_beams(gen, slots, tokens, offered)
                                    else {
                                        // No offers end the search.
                                        ok = false;
                                        return beam::StepOut::Offers(vec![
                                            Vec::new();
                                            slots.len()
                                        ]);
                                    };
                                    for (i, slot) in slots.iter_mut().enumerate() {
                                        *slot = i as u32;
                                    }
                                    out
                                },
                            );
                            if ok {
                                return self.tokenizer.decode(&best.tokens).trim().to_string();
                            }
                        }
                    }
                }
            }
            let encoded = self.encode(window);
            let _decode = crate::prof::span(crate::prof::Stage::Decoder);
            let ids = self.generate(&encoded, limit, beams, dictionary.as_deref());
            self.tokenizer.decode(&ids).trim().to_string()
        })
    }
}

thread_local! {
    static STEP_LOCAL: std::cell::RefCell<(Vec<f32>, Vec<f32>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

struct StepScratch {
    x: Vec<f32>,
    qkv: Vec<f32>,
    q_cross: Vec<f32>,
    att: Vec<f32>,
    gated: Vec<f32>,
    q_ff: Option<Quantized>,
    min_ff_group: Option<usize>,
}

impl StepScratch {
    fn new(d: usize, ff: usize, min_ff_group: Option<usize>) -> Self {
        Self {
            x: Vec::with_capacity(BEAMS * d),
            qkv: Vec::with_capacity(BEAMS * 3 * d),
            q_cross: Vec::with_capacity(BEAMS * d),
            att: Vec::with_capacity(BEAMS * d),
            gated: Vec::with_capacity(BEAMS * ff),
            q_ff: min_ff_group.map(|g| Quantized::workspace(BEAMS, ff, ff / g)),
            min_ff_group,
        }
    }

    fn ensure(&mut self, m: usize, d: usize, ff: usize) {
        for (values, len) in [
            (&mut self.x, m * d),
            (&mut self.qkv, m * 3 * d),
            (&mut self.q_cross, m * d),
            (&mut self.att, m * d),
            (&mut self.gated, m * ff),
        ] {
            if values.len() < len {
                values.resize(len, 0.0);
            }
        }
        if let (Some(q), Some(g)) = (&mut self.q_ff, self.min_ff_group) {
            q.ensure_capacity(m, ff, ff / g);
        }
    }
}

/// The decoder's self-attention caches; a clone is a beam that splits.
struct Cache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    position: usize,
}

impl Clone for Cache {
    fn clone(&self) -> Self {
        Self {
            keys: self.keys.clone(),
            values: self.values.clone(),
            position: self.position,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.keys.clone_from(&source.keys);
        self.values.clone_from(&source.values);
        self.position.clone_from(&source.position);
    }
}
