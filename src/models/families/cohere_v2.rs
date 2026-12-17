//! Cohere Transcribe 2 and 2 Nano (`cohere_asr_v2`): a FastConformer encoder
//! with SiLU depthwise-separable subsampling, RMSNorm, SwiGLU feed-forwards,
//! RoPE (halves/NEOX), QK-norm, and a depthwise conv module, paired with a GQA
//! Transformer decoder with QK-norm, RoPE, SwiGLU, and a tied output head.

use crate::audio::mel::MelFrontend;
use crate::config::Json;
use crate::cpu::kernels::{quantize_group_into, quantize_row_into, QuantRef, Quantized};
use crate::cpu::{activation, buf::Buf, fgemm, gemm::Dense, team, tensors::Tensors};
use crate::layers::{
    add_into, add_scaled_into, attention, attention_cache, attention_group_step, attention_with,
    linear, softmax_rows, stacked, HeadCache, HeadMajor, RmsNorm, Rotary,
};
use crate::models::files::Files;
use crate::models::Family;
use crate::text::sentencepiece::Tokenizer;
use crate::{Device, Options, Precision, Segment};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

#[repr(align(64))]
struct AlignedCounter(AtomicUsize);

thread_local! {
    static ENC_ATTN_SCRATCH: std::cell::RefCell<Vec<f32>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static ENC_TILE_SCRATCH: std::cell::RefCell<Vec<f32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

struct EncConfig {
    mels: usize,
    d: usize,
    layers: usize,
    heads: usize,
    head_dim: usize,
    ffn: usize,
    conv_kernel: usize,
    sub_channels: usize,
    sub_stages: usize,
    rms_eps: f32,
    conv_bn_eps: f32,
    rope_theta: f32,
    ffn_scale: f32,
}

struct DecConfig {
    d: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ffn: usize,
    vocab: usize,
    max_length: usize,
    eos: usize,
    rms_eps: f32,
    rope_theta: f32,
}

struct PromptConfig {
    prefix: Vec<usize>,
    default_style: usize,
    languages: Vec<(String, usize)>,
    auto_language: usize,
}

struct ChunkConfig {
    max_audio_clip_s: f64,
    overlap_s: f64,
    energy_window: usize,
}

struct Config {
    enc: EncConfig,
    dec: DecConfig,
    prompt: PromptConfig,
    chunk: ChunkConfig,
}

impl Config {
    fn parse(json: &Json) -> Result<Self, String> {
        let e = |k: &str| json.num(&format!("encoder_config.{k}"));
        let d = |k: &str| json.num(&format!("decoder_config.{k}"));
        let ef =
            |k: &str, def: f64| json.float(&format!("encoder_config.{k}")).unwrap_or(def) as f32;
        let df =
            |k: &str, def: f64| json.float(&format!("decoder_config.{k}")).unwrap_or(def) as f32;
        let sub_factor = e("subsampling_factor").unwrap_or(8);
        let sub_stages = sub_factor.trailing_zeros() as usize;
        if (1usize << sub_stages) != sub_factor || sub_stages < 1 {
            return Err(format!(
                "cohere_v2: unsupported subsampling_factor {sub_factor}"
            ));
        }
        let enc_d = e("hidden_size")?;
        let enc_heads = e("num_attention_heads")?;
        let enc_hd = e("head_dim").unwrap_or(enc_d / enc_heads.max(1));
        if enc_d == 0 || enc_heads == 0 || enc_hd * enc_heads != enc_d || !enc_hd.is_multiple_of(2)
        {
            return Err("cohere_v2: invalid encoder dimensions".into());
        }
        let dec_d = d("hidden_size")?;
        let dec_heads = d("num_attention_heads")?;
        let dec_kv_heads = d("num_key_value_heads")?;
        let dec_hd = d("head_dim").unwrap_or(dec_d / dec_heads.max(1));
        let vocab = d("vocab_size")?;
        let eos = json.num("eos_token_id")?;
        if dec_d == 0
            || dec_heads == 0
            || dec_kv_heads == 0
            || !dec_heads.is_multiple_of(dec_kv_heads)
            || dec_hd * dec_heads != dec_d
            || !dec_hd.is_multiple_of(2)
            || eos >= vocab
        {
            return Err("cohere_v2: invalid decoder dimensions".into());
        }
        let prefix = json
            .get("prompt.prefix_token_ids")
            .as_array()
            .ok_or("cohere_v2: missing prompt.prefix_token_ids")?
            .iter()
            .map(|v| v.as_u64().map(|n| n as usize).ok_or("bad prefix token id"))
            .collect::<Result<Vec<_>, _>>()?;
        let lang_names = json
            .get("prompt.languages")
            .as_array()
            .ok_or("cohere_v2: missing prompt.languages")?;
        let lang_ids = json
            .get("prompt.language_token_ids")
            .as_array()
            .ok_or("cohere_v2: missing prompt.language_token_ids")?;
        if lang_names.len() != lang_ids.len() {
            return Err("cohere_v2: languages and language_token_ids differ in length".into());
        }
        let languages = lang_names
            .iter()
            .zip(lang_ids)
            .filter_map(|(name, id)| Some((name.as_str()?.to_string(), id.as_u64()? as usize)))
            .collect();

        Ok(Self {
            enc: EncConfig {
                mels: e("num_mel_bins")?,
                d: enc_d,
                layers: e("num_hidden_layers")?,
                heads: enc_heads,
                head_dim: enc_hd,
                ffn: e("intermediate_size")?,
                conv_kernel: e("conv_kernel_size")?,
                sub_channels: e("subsampling_channels")?,
                sub_stages,
                rms_eps: ef("rms_norm_eps", 2.44140625e-10),
                conv_bn_eps: ef("conv_bn_eps", 1e-5),
                rope_theta: ef("rope_theta", 10000.0),
                ffn_scale: ef("feed_forward_residual_scale", 0.5),
            },
            dec: DecConfig {
                d: dec_d,
                layers: d("num_hidden_layers")?,
                heads: dec_heads,
                kv_heads: dec_kv_heads,
                head_dim: dec_hd,
                ffn: d("intermediate_size")?,
                vocab,
                max_length: json.num("max_length").unwrap_or(512),
                eos,
                rms_eps: df("rms_norm_eps", 2.44140625e-10),
                rope_theta: df("rope_theta", 10000.0),
            },
            prompt: PromptConfig {
                prefix,
                default_style: json.num("prompt.default_style_token_id")?,
                languages,
                auto_language: json.num("prompt.auto_language_token_id")?,
            },
            chunk: ChunkConfig {
                max_audio_clip_s: json.float("chunk.max_audio_clip_s").unwrap_or(35.0),
                overlap_s: json.float("chunk.overlap_s").unwrap_or(5.0),
                energy_window: json.num("chunk.energy_window_samples").unwrap_or(1600),
            },
        })
    }
}

/// Stride-2 2D depthwise-separable subsampling with SiLU activation.
struct Conv2d {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct Subsampling {
    channels: usize,
    conv0: Conv2d,
    stages: Vec<(Conv2d, Dense)>,
    out: Dense,
}

impl Subsampling {
    fn load(t: &Tensors, c: &EncConfig) -> Result<Self, String> {
        let ch = c.sub_channels;
        let conv = |idx: usize| -> Result<Conv2d, String> {
            let w = t.f32_len(&format!("enc.pre_encode.conv.{idx}.weight"), ch * 9)?;
            let b = t.f32_len(&format!("enc.pre_encode.conv.{idx}.bias"), ch)?;
            let tap_major = (0..9 * ch).map(|i| w[(i % ch) * 9 + i / ch]).collect();
            Ok(Conv2d {
                weight: tap_major,
                bias: b,
            })
        };
        let conv0 = conv(0)?;
        let mut stages = Vec::with_capacity(c.sub_stages - 1);
        for s in 0..c.sub_stages - 1 {
            let idw = 3 * (s + 1) - 1;
            let ipw = 3 * (s + 1);
            let dw = conv(idw)?;
            let pw = Dense::load_cpu(t, &[(&format!("enc.pre_encode.conv.{ipw}"), ch)], ch)?;
            stages.push((dw, pw));
        }
        let mut freq = c.mels;
        for _ in 0..c.sub_stages {
            freq = sub_len(freq);
        }
        let out = Dense::load_cpu(t, &[("enc.pre_encode.out", c.d)], ch * freq)?;
        Ok(Self {
            channels: ch,
            conv0,
            stages,
            out,
        })
    }

    /// `features` is `t_full x mels` (with trailing frame zeroed if `t_full > t_valid`).
    /// Returns `(out_frames x d, t_full, t_valid)`.
    fn forward(
        &self,
        features: &[f32],
        t_full: usize,
        t_valid: usize,
        mels: usize,
    ) -> (Buf, usize, usize) {
        let ch = self.channels;
        let (mut h, mut w) = (sub_len(t_full), sub_len(mels));
        let mut hv = sub_len(t_valid);
        let mut x = Buf::scratch(h * w * ch);
        team::chunks_mut(&mut x, w * ch, |oh, row| {
            if oh >= hv {
                row.fill(0.0);
                return;
            }
            conv0_row(
                features,
                (t_full, mels),
                &self.conv0.weight,
                &self.conv0.bias,
                ch,
                oh,
                row,
            );
            activation::silu(row);
        });
        for (dw, pw) in &self.stages {
            let (nh, nw) = (sub_len(h), sub_len(w));
            let nhv = sub_len(hv);
            let mut dw_out = Buf::scratch(nh * nw * ch);
            team::chunks_mut(&mut dw_out, nw * ch, |oh, row| {
                if oh >= nhv {
                    row.fill(0.0);
                    return;
                }
                depthwise2d_row(&x, (h, w, ch), &dw.weight, &dw.bias, oh, row);
            });
            drop(x);
            let mut pw_out = pw.forward(&dw_out, nh * nw);
            drop(dw_out);
            team::chunks_mut(&mut pw_out, nw * ch, |oh, row| {
                if oh >= nhv {
                    row.fill(0.0);
                } else {
                    activation::silu(row);
                }
            });
            x = pw_out;
            h = nh;
            w = nw;
            hv = nhv;
        }
        let mut flat = Buf::scratch(h * ch * w);
        team::chunks_mut(&mut flat, ch * w, |oh, row| {
            for ow in 0..w {
                let src = &x[(oh * w + ow) * ch..][..ch];
                for c in 0..ch {
                    row[c * w + ow] = src[c];
                }
            }
        });
        drop(x);
        (self.out.forward(&flat, h), h, hv)
    }
}

fn sub_len(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        (n - 1) / 2 + 1
    }
}

multiversion! {
    fn conv0_row(
        features: &[f32],
        shape: (usize, usize),
        weight: &[f32],
        bias: &[f32],
        ch: usize,
        oh: usize,
        row: &mut [f32],
    ) {
        let (rows, cols) = shape;
        for (ow, cell) in row.chunks_exact_mut(ch).enumerate() {
            cell.copy_from_slice(bias);
            for tap in 0..9 {
                let ih = 2 * oh + tap / 3;
                let iw = 2 * ow + tap % 3;
                if ih == 0 || iw == 0 || ih > rows || iw > cols {
                    continue;
                }
                let v = features[(ih - 1) * cols + (iw - 1)];
                for (o, &wt) in cell.iter_mut().zip(&weight[tap * ch..(tap + 1) * ch]) {
                    *o += wt * v;
                }
            }
        }
    }
}

multiversion! {
    fn depthwise2d_row(
        src: &[f32],
        shape: (usize, usize, usize),
        weight: &[f32],
        bias: &[f32],
        oh: usize,
        row: &mut [f32],
    ) {
        let (h, w, ch) = shape;
        for (ow, cell) in row.chunks_exact_mut(ch).enumerate() {
            cell.copy_from_slice(bias);
            for i in 0..3 {
                for j in 0..3 {
                    let (ih, iw) = (2 * oh + i, 2 * ow + j);
                    if ih == 0 || iw == 0 || ih > h || iw > w {
                        continue;
                    }
                    let input = &src[((ih - 1) * w + (iw - 1)) * ch..][..ch];
                    let taps = &weight[(i * 3 + j) * ch..][..ch];
                    for ((o, &wt), &v) in cell.iter_mut().zip(taps).zip(input) {
                        *o += wt * v;
                    }
                }
            }
        }
    }
}

struct EncBlock {
    norm_ff1: RmsNorm,
    ff1_gate_up: Dense,
    ff1_down: Dense,
    norm_attn: RmsNorm,
    attn_qkv: Dense,
    attn_q_norm: RmsNorm,
    attn_k_norm: RmsNorm,
    attn_out: Dense,
    norm_conv: RmsNorm,
    conv_pw1: Dense,
    conv_dw_taps: Vec<f32>,
    conv_bn_scale: Vec<f32>,
    conv_bn_shift: Vec<f32>,
    conv_pw2: Dense,
    norm_ff2: RmsNorm,
    ff2_gate_up: Dense,
    ff2_down: Dense,
}

impl EncBlock {
    fn load(t: &Tensors, c: &EncConfig, idx: usize) -> Result<Self, String> {
        let p = format!("enc.blocks.{idx}");
        let (d, ff, hd, kc) = (c.d, c.ffn, c.head_dim, c.conv_kernel);
        let dw_w = t.f32_len(&format!("{p}.conv.depthwise.weight"), d * kc)?;
        let dw_b = if t.has(&format!("{p}.conv.depthwise.bias")) {
            t.f32_len(&format!("{p}.conv.depthwise.bias"), d)?
        } else {
            vec![0.0; d]
        };
        let bn_w = t.f32_len(&format!("{p}.conv.bn.weight"), d)?;
        let bn_b = t.f32_len(&format!("{p}.conv.bn.bias"), d)?;
        let bn_rm = t.f32_len(&format!("{p}.conv.bn.running_mean"), d)?;
        let bn_rv = t.f32_len(&format!("{p}.conv.bn.running_var"), d)?;
        let scale: Vec<f32> = bn_w
            .iter()
            .zip(&bn_rv)
            .map(|(w, v)| w / (v + c.conv_bn_eps).sqrt())
            .collect();
        let shift: Vec<f32> = (0..d)
            .map(|i| bn_b[i] + (dw_b[i] - bn_rm[i]) * scale[i])
            .collect();
        let conv_dw_taps = (0..kc * d).map(|i| dw_w[(i % d) * kc + i / d]).collect();

        Ok(Self {
            norm_ff1: RmsNorm::load(t, &format!("{p}.norm_ff1"), d, c.rms_eps)?,
            ff1_gate_up: stacked(
                t,
                &[&format!("{p}.ff1.gate_proj"), &format!("{p}.ff1.up_proj")],
                ff,
                d,
            )?,
            ff1_down: linear(t, &format!("{p}.ff1.down_proj"), d, ff)?,
            norm_attn: RmsNorm::load(t, &format!("{p}.norm_attn"), d, c.rms_eps)?,
            attn_qkv: stacked(
                t,
                &[
                    &format!("{p}.attn.linear_q"),
                    &format!("{p}.attn.linear_k"),
                    &format!("{p}.attn.linear_v"),
                ],
                d,
                d,
            )?,
            attn_q_norm: RmsNorm::load(t, &format!("{p}.attn.q_norm"), hd, c.rms_eps)?,
            attn_k_norm: RmsNorm::load(t, &format!("{p}.attn.k_norm"), hd, c.rms_eps)?,
            attn_out: linear(t, &format!("{p}.attn.linear_out"), d, d)?,
            norm_conv: RmsNorm::load(t, &format!("{p}.norm_conv"), d, c.rms_eps)?,
            conv_pw1: linear(t, &format!("{p}.conv.pointwise1"), 2 * d, d)?,
            conv_dw_taps,
            conv_bn_scale: scale,
            conv_bn_shift: shift,
            conv_pw2: linear(t, &format!("{p}.conv.pointwise2"), d, d)?,
            norm_ff2: RmsNorm::load(t, &format!("{p}.norm_ff2"), d, c.rms_eps)?,
            ff2_gate_up: stacked(
                t,
                &[&format!("{p}.ff2.gate_proj"), &format!("{p}.ff2.up_proj")],
                ff,
                d,
            )?,
            ff2_down: linear(t, &format!("{p}.ff2.down_proj"), d, ff)?,
        })
    }

    fn forward(
        &self,
        x: &mut [f32],
        t_full: usize,
        t_valid: usize,
        c: &EncConfig,
        rotary: &Rotary,
    ) {
        let (d, ff, heads, hd) = (c.d, c.ffn, c.heads, c.head_dim);

        // 1. x += 0.5 * FFN1(RMSNorm(x))
        {
            let h = self.norm_ff1.apply(x);
            let gu = self.ff1_gate_up.forward(&h, t_full);
            drop(h);
            let sw = swiglu(&gu, ff, t_full);
            drop(gu);
            let out = self.ff1_down.forward(&sw, t_full);
            add_scaled_into(x, &out, c.ffn_scale);
        }

        // 2. x += Attn(RMSNorm(x))
        {
            let h = self.norm_attn.apply(x);
            let mut qkv = self.attn_qkv.forward(&h, t_full);
            drop(h);
            apply_head_rms(&mut qkv, t_full, 3 * d, 0, heads, hd, &self.attn_q_norm);
            apply_head_rms(&mut qkv, t_valid, 3 * d, d, heads, hd, &self.attn_k_norm);
            rotary.apply(&mut qkv, (t_full, 3 * d), (heads, hd), 0);
            rotary.apply(&mut qkv[d..], (t_valid, 3 * d), (heads, hd), 0);
            let att = attention(
                (&qkv, 3 * d),
                (&qkv[d..], 3 * d),
                (&qkv[2 * d..], 3 * d),
                (t_full, t_valid),
                (d, heads, heads),
                false,
            );
            drop(qkv);
            let out = self.attn_out.forward(&att, t_full);
            add_into(x, &out);
        }

        // 3. x += Conv(RMSNorm(x))
        {
            let h = self.norm_conv.apply(x);
            let pw1 = self.conv_pw1.forward(&h, t_full);
            drop(h);
            let mut gated = glu(&pw1, d, t_full);
            drop(pw1);
            if t_valid < t_full {
                gated[t_valid * d..].fill(0.0);
            }
            let kc = c.conv_kernel;
            let pad = (kc - 1) / 2;
            let mut conv_out = Buf::scratch(t_full * d);
            let rows_per_task = team::balanced_rows(t_full, d);
            team::chunks_mut(&mut conv_out, rows_per_task * d, |block, dst| {
                let first = block * rows_per_task;
                depthwise1d_bn_silu(
                    &gated,
                    t_full,
                    d,
                    kc,
                    pad,
                    &self.conv_dw_taps,
                    &self.conv_bn_scale,
                    &self.conv_bn_shift,
                    first,
                    dst,
                );
            });
            drop(gated);
            let out = self.conv_pw2.forward(&conv_out, t_full);
            add_into(x, &out);
        }

        // 4. x += 0.5 * FFN2(RMSNorm(x))
        {
            let h = self.norm_ff2.apply(x);
            let gu = self.ff2_gate_up.forward(&h, t_full);
            drop(h);
            let sw = swiglu(&gu, ff, t_full);
            drop(gu);
            let out = self.ff2_down.forward(&sw, t_full);
            add_scaled_into(x, &out, c.ffn_scale);
        }
    }
}

struct DecBlock {
    norm_self: RmsNorm,
    self_qkv: Dense,
    self_q_norm: RmsNorm,
    self_k_norm: RmsNorm,
    self_out: Dense,
    norm_cross: RmsNorm,
    cross_q: Dense,
    cross_q_norm: RmsNorm,
    /// Stacked `[cross_k | cross_v]` (`2 * qd x d`): one projection per layer.
    cross_kv: Dense,
    cross_k_norm: RmsNorm,
    cross_out: Dense,
    norm_ff: RmsNorm,
    ff_gate_up: Dense,
    ff_down: Dense,
}

impl DecBlock {
    fn load(t: &Tensors, c: &DecConfig, idx: usize) -> Result<Self, String> {
        let p = format!("dec.blocks.{idx}");
        let (d, ff, hd) = (c.d, c.ffn, c.head_dim);
        let qd = c.heads * hd;
        let kvd = c.kv_heads * hd;
        // Decoder runs on CPU for `CpuModel` (`m <= prompt.len() < MIN_ROWS`),
        // so never waste VRAM uploading dead Tier-1 GPU weight copies.
        let cpu_lin = |name: &str, out, inp| Dense::load_cpu(t, &[(name, out)], inp);
        Ok(Self {
            norm_self: RmsNorm::load(t, &format!("{p}.norm_self"), d, c.rms_eps)?,
            self_qkv: Dense::load_cpu(
                t,
                &[
                    (&format!("{p}.self_attn.q"), qd),
                    (&format!("{p}.self_attn.k"), kvd),
                    (&format!("{p}.self_attn.v"), kvd),
                ],
                d,
            )?,
            self_q_norm: RmsNorm::load(t, &format!("{p}.self_attn.q_norm"), hd, c.rms_eps)?,
            self_k_norm: RmsNorm::load(t, &format!("{p}.self_attn.k_norm"), hd, c.rms_eps)?,
            self_out: cpu_lin(&format!("{p}.self_attn.out"), d, qd)?,
            norm_cross: RmsNorm::load(t, &format!("{p}.norm_cross"), d, c.rms_eps)?,
            cross_q: cpu_lin(&format!("{p}.cross_attn.q"), qd, d)?,
            cross_q_norm: RmsNorm::load(t, &format!("{p}.cross_attn.q_norm"), hd, c.rms_eps)?,
            cross_kv: Dense::load_cpu(
                t,
                &[
                    (&format!("{p}.cross_attn.k"), qd),
                    (&format!("{p}.cross_attn.v"), qd),
                ],
                d,
            )?,
            cross_k_norm: RmsNorm::load(t, &format!("{p}.cross_attn.k_norm"), hd, c.rms_eps)?,
            cross_out: cpu_lin(&format!("{p}.cross_attn.out"), d, qd)?,
            norm_ff: RmsNorm::load(t, &format!("{p}.norm_ff"), d, c.rms_eps)?,
            ff_gate_up: Dense::load_cpu(
                t,
                &[
                    (&format!("{p}.ffn.gate_proj"), ff),
                    (&format!("{p}.ffn.up_proj"), ff),
                ],
                d,
            )?,
            ff_down: cpu_lin(&format!("{p}.ffn.down_proj"), d, ff)?,
        })
    }
}

struct CpuModel {
    subsampling: Subsampling,
    enc_blocks: Vec<EncBlock>,
    enc_rotary: Rotary,
    enc_final_norm: RmsNorm,
    enc_dec_proj: Dense,
    embed: Dense,
    dec_blocks: Vec<DecBlock>,
    dec_rotary: Rotary,
    dec_final_norm: RmsNorm,
}

impl CpuModel {
    fn load(
        files: &Files,
        c: &Config,
        precision: Precision,
        device: Device,
    ) -> Result<Self, String> {
        let t = files.tensors(precision, device)?;
        let subsampling = Subsampling::load(&t, &c.enc)?;
        let enc_blocks = team::map(c.enc.layers, |i| EncBlock::load(&t, &c.enc, i))
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let enc_final_norm = RmsNorm::load(&t, "enc.final_norm", c.enc.d, c.enc.rms_eps)?;
        let enc_dec_proj = linear(&t, "enc_dec_proj", c.dec.d, c.enc.d)?;
        let embed = Dense::table(&t, "dec.embed.token.weight", c.dec.vocab, c.dec.d)?;
        let dec_blocks = team::map(c.dec.layers, |i| DecBlock::load(&t, &c.dec, i))
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let dec_final_norm = RmsNorm::load(&t, "dec.final_norm", c.dec.d, c.dec.rms_eps)?;
        let enc_rotary = Rotary::halves(c.enc.head_dim, c.enc.rope_theta);
        let dec_rotary = Rotary::halves(c.dec.head_dim, c.dec.rope_theta);
        Ok(Self {
            subsampling,
            enc_blocks,
            enc_rotary,
            enc_final_norm,
            enc_dec_proj,
            embed,
            dec_blocks,
            dec_rotary,
            dec_final_norm,
        })
    }
}

pub struct CohereV2 {
    config: Config,
    frontend: MelFrontend,
    tokenizer: Tokenizer,
    model_dir: PathBuf,
    precision: Precision,
    cpu: OnceLock<Result<CpuModel, String>>,
    #[cfg(all(feature = "gpu", target_vendor = "apple"))]
    metal: Option<crate::gpu::metal::cohere_v2::CohereV2Metal>,
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    cuda: Option<crate::gpu::cuda::cohere_v2::CohereV2Cuda>,
}

impl CohereV2 {
    fn cpu_model(&self) -> Option<&CpuModel> {
        let res = self.cpu.get_or_init(|| {
            crate::cpu::store::in_turn(|| {
                let files = Files::open(&self.model_dir)?;
                CpuModel::load(&files, &self.config, self.precision, Device::Cpu)
            })
        });
        match res {
            Ok(m) => Some(m),
            Err(err) => {
                crate::log(&format!("cohere_v2 CPU fallback load failed: {err}"));
                None
            }
        }
    }

    fn prompt_for(&self, language: Option<&str>) -> Vec<usize> {
        let p = &self.config.prompt;
        let mut out = p.prefix.clone();
        out.push(p.default_style);
        let lang_id = language
            .and_then(|code| {
                p.languages
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(code.trim()))
                    .map(|(_, id)| *id)
            })
            .unwrap_or(p.auto_language);
        out.push(lang_id);
        out
    }

    fn transcribe_piece(&self, samples: &[f32], options: &Options) -> String {
        #[cfg(all(feature = "gpu", target_vendor = "apple"))]
        if let Some(metal) = &self.metal {
            let prompt = self.prompt_for(options.language.as_deref());
            if let Some(ids) = crate::gpu::try_run(|| metal.decode_piece(samples, &prompt, options))
            {
                return self.tokenizer.decode(&ids).trim().to_string();
            }
        }
        let (mut features, n_valid) = self.frontend.compute(samples);
        if n_valid < 8 {
            return String::new();
        }
        // Match CohereAsrFeatureExtractor: T_mel = n_valid + 1 with trailing zero frame.
        let mels = self.config.enc.mels;
        let t_mel = n_valid + 1;
        features.resize(t_mel * mels, 0.0);

        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let Some(cuda) = &self.cuda {
            let prompt = self.prompt_for(options.language.as_deref());
            if let Some(ids) = crate::gpu::try_run(|| {
                cuda.decode_features(&features, t_mel, n_valid, &prompt, options)
            }) {
                return self.tokenizer.decode(&ids).trim().to_string();
            }
        }

        let Some(cpu) = self.cpu_model() else {
            return String::new();
        };

        let (mut x, t_full, t_valid) = cpu.subsampling.forward(&features, t_mel, n_valid, mels);
        if t_valid == 0 {
            return String::new();
        }
        if cpu.can_run_persistent_enc(&self.config.enc) {
            cpu.encode_persistent(&mut x, t_full, t_valid, &self.config.enc, options);
            if options.cancelled() {
                return String::new();
            }
        } else {
            for block in &cpu.enc_blocks {
                if options.cancelled() {
                    return String::new();
                }
                block.forward(&mut x, t_full, t_valid, &self.config.enc, &cpu.enc_rotary);
            }
        }
        let valid_x = &x[..t_valid * self.config.enc.d];
        let fin = cpu.enc_final_norm.apply(valid_x);
        drop(x);
        let enc_out = cpu.enc_dec_proj.forward(&fin, t_valid);
        drop(fin);

        let prompt = self.prompt_for(options.language.as_deref());
        // Phase-aware spread: switch from AllCores (48-layer encoder) to
        // OneCache (single L3 V-Cache domain) for the m=1 autoregressive decoder.
        let _dec_team = crate::cpu::enter(crate::Spread::OneCache);
        let ids = self.decode(cpu, &enc_out, t_valid, &prompt, options);
        self.tokenizer.decode(&ids).trim().to_string()
    }

    fn decode(
        &self,
        cpu: &CpuModel,
        enc_out: &[f32],
        frames: usize,
        prompt: &[usize],
        options: &Options,
    ) -> Vec<usize> {
        let c = &self.config.dec;
        let (d, heads, kv_heads, hd) = (c.d, c.heads, c.kv_heads, c.head_dim);
        // Quantize `enc_out` once and reuse across all decoder `cross_kv` layers.
        let shared_spec = cpu
            .dec_blocks
            .first()
            .and_then(|b| b.cross_kv.quant_spec())
            .filter(|spec| {
                cpu.dec_blocks
                    .iter()
                    .all(|b| b.cross_kv.quant_spec() == Some(*spec))
            });
        let shared_q = shared_spec.map(|spec| {
            Quantized::grouped(spec.isa, enc_out, frames, d, spec.group, spec.half_scales)
        });
        let cross_raw: Vec<Buf> = cpu
            .dec_blocks
            .iter()
            .map(|b| {
                let mut kv = match (&shared_q, b.cross_kv.as_int8()) {
                    (Some(q), Some((w, bias))) => w.forward_biased_quantized(q, frames, bias),
                    _ => b.cross_kv.forward(enc_out, frames),
                };
                apply_head_rms(&mut kv, frames, 2 * d, 0, heads, hd, &b.cross_k_norm);
                kv
            })
            .collect();
        drop(shared_q);

        let mut cache: Vec<HeadCache> = (0..c.layers)
            .map(|_| HeadCache::new(kv_heads, c.max_length, hd))
            .collect();

        if cpu.can_run_persistent_dec(c) && !prompt.is_empty() {
            // Repack cross K/V into contiguous head-major `[head][frame][hd]` once
            // for both prompt prefill and persistent single-token decoding.
            let mut cross_k_hm: Vec<Vec<f32>> = Vec::with_capacity(c.layers);
            let mut cross_v_hm: Vec<Vec<f32>> = Vec::with_capacity(c.layers);
            for kv in &cross_raw {
                let mut kh = vec![0.0f32; heads * frames * hd];
                let mut vh = vec![0.0f32; heads * frames * hd];
                for f in 0..frames {
                    let row = &kv[f * 2 * d..];
                    for h in 0..heads {
                        let dst = h * frames * hd + f * hd;
                        kh[dst..dst + hd].copy_from_slice(&row[h * hd..h * hd + hd]);
                        vh[dst..dst + hd].copy_from_slice(&row[d + h * hd..d + h * hd + hd]);
                    }
                }
                cross_k_hm.push(kh);
                cross_v_hm.push(vh);
            }
            drop(cross_raw);
            return self.decode_persistent(
                cpu,
                &cross_k_hm,
                &cross_v_hm,
                frames,
                prompt,
                &mut cache,
                options,
            );
        }

        let cross: Vec<HeadMajor> = cross_raw
            .iter()
            .map(|kv| HeadMajor::new((kv, 2 * d), (&kv[d..], 2 * d), frames, (hd, heads)))
            .collect();
        drop(cross_raw);

        let mut token = self.dec_step_argmax(cpu, prompt, 0, &cross, &mut cache);
        let mut out = Vec::new();
        let mut pos = prompt.len();
        while pos < c.max_length {
            if options.cancelled() {
                out.clear();
                break;
            }
            if token == c.eos {
                break;
            }
            out.push(token);
            token = self.dec_step_argmax(cpu, &[token], pos, &cross, &mut cache);
            pos += 1;
        }
        out
    }

    fn dec_step_argmax(
        &self,
        cpu: &CpuModel,
        tokens: &[usize],
        first: usize,
        cross: &[HeadMajor],
        cache: &mut [HeadCache],
    ) -> usize {
        let last = self.dec_step_hidden(cpu, tokens, first, cross, cache);
        cpu.embed.forward_argmax_all(&last, 1, 1.0)[0]
    }

    fn dec_step_hidden(
        &self,
        cpu: &CpuModel,
        tokens: &[usize],
        first: usize,
        cross: &[HeadMajor],
        cache: &mut [HeadCache],
    ) -> Buf {
        let c = &self.config.dec;
        let (d, m, heads, kv_heads, hd) = (c.d, tokens.len(), c.heads, c.kv_heads, c.head_dim);
        let qd = heads * hd;
        let kvd = kv_heads * hd;
        let qkv_stride = qd + 2 * kvd;

        let mut x = Buf::scratch(m * d);
        for (row, &tok) in x.chunks_exact_mut(d).zip(tokens) {
            cpu.embed.row(tok, row);
        }

        for (l, b) in cpu.dec_blocks.iter().enumerate() {
            // 1. Self-attention (GQA + QK-norm + RoPE)
            let h = b.norm_self.apply(&x);
            let mut qkv = b.self_qkv.forward(&h, m);
            drop(h);
            apply_head_rms(&mut qkv, m, qkv_stride, 0, heads, hd, &b.self_q_norm);
            apply_head_rms(&mut qkv, m, qkv_stride, qd, kv_heads, hd, &b.self_k_norm);
            for r in 0..m {
                let row = &mut qkv[r * qkv_stride..(r + 1) * qkv_stride];
                let (q_part, rest) = row.split_at_mut(qd);
                cpu.dec_rotary.apply_qk_row(
                    q_part,
                    &mut rest[..kvd],
                    heads,
                    kv_heads,
                    hd,
                    first + r,
                );
            }
            cache[l].append_strided(&qkv, qkv_stride, qd, qd + kvd);
            let att = attention_cache((&qkv, qkv_stride), &cache[l], m, (d, heads), true);
            drop(qkv);
            add_into(&mut x, &b.self_out.forward(&att, m));

            // 2. Cross-attention (QK-norm, no RoPE)
            let h = b.norm_cross.apply(&x);
            let mut q = b.cross_q.forward(&h, m);
            drop(h);
            apply_head_rms(&mut q, m, qd, 0, heads, hd, &b.cross_q_norm);
            let att = attention_with((&q, qd), &cross[l], m, (d, heads), false);
            drop(q);
            add_into(&mut x, &b.cross_out.forward(&att, m));

            // 3. SwiGLU MLP
            let h = b.norm_ff.apply(&x);
            let gu = b.ff_gate_up.forward(&h, m);
            drop(h);
            let sw = swiglu(&gu, c.ffn, m);
            drop(gu);
            add_into(&mut x, &b.ff_down.forward(&sw, m));
        }

        cpu.dec_final_norm.apply(&x[(m - 1) * d..])
    }

    /// Persistent fused CPU autoregressive decoder for Cohere Transcribe 2.
    /// Runs prompt prefill + the entire greedy token loop inside ONE
    /// `team::persistent_run` session with zero per-op `team::for_each` barriers,
    /// zero `Buf::scratch` pool locks, fused SwiGLU+quant, and fused `embed` argmax.
    #[allow(clippy::too_many_arguments)]
    fn decode_persistent(
        &self,
        cpu: &CpuModel,
        cross_k: &[Vec<f32>],
        cross_v: &[Vec<f32>],
        frames: usize,
        prompt: &[usize],
        cache: &mut [HeadCache],
        options: &Options,
    ) -> Vec<usize> {
        #[repr(align(64))]
        #[derive(Clone, Copy)]
        struct BestTok {
            val: f32,
            id: usize,
        }

        let c = &self.config.dec;
        let (d, ff, heads, kv_heads, hd) = (c.d, c.ffn, c.heads, c.kv_heads, c.head_dim);
        let group = heads / kv_heads;
        let qd = heads * hd;
        let kvd = kv_heads * hd;
        let qkv_stride = qd + 2 * kvd;

        // Prefill prompt tokens using the HeadMajor-free causal path.
        // For short prompts (6 tokens), running prefill once populates `cache`.
        let first_tok = {
            let cross_hm: Vec<HeadMajor> = (0..c.layers)
                .map(|l| {
                    let mut kv = vec![0.0f32; frames * 2 * d];
                    for f in 0..frames {
                        for h in 0..heads {
                            let src = h * frames * hd + f * hd;
                            kv[f * 2 * d + h * hd..][..hd]
                                .copy_from_slice(&cross_k[l][src..src + hd]);
                            kv[f * 2 * d + d + h * hd..][..hd]
                                .copy_from_slice(&cross_v[l][src..src + hd]);
                        }
                    }
                    HeadMajor::new((&kv, 2 * d), (&kv[d..], 2 * d), frames, (hd, heads))
                })
                .collect();
            self.dec_step_argmax(cpu, prompt, 0, &cross_hm, cache)
        };
        if options.cancelled() || first_tok == c.eos || prompt.len() >= c.max_length {
            return Vec::new();
        }

        let mut min_d_group = d;
        let mut min_ff_group = ff;
        for b in &cpu.dec_blocks {
            for lin in [
                &b.self_qkv,
                &b.self_out,
                &b.cross_q,
                &b.cross_out,
                &b.ff_gate_up,
            ] {
                min_d_group = min_d_group.min(lin.quant_spec().expect("checked").group);
            }
            min_ff_group = min_ff_group.min(b.ff_down.quant_spec().expect("checked").group);
        }

        let mut x = vec![0.0f32; d];
        let mut norm_buf = vec![0.0f32; d];
        let mut qkv_buf = vec![0.0f32; qkv_stride];
        let mut q_cross_buf = vec![0.0f32; qd];
        let mut att_buf = vec![0.0f32; qd];
        let mut q_d = Quantized::workspace(1, d, d / min_d_group);
        let mut q_ff = Quantized::workspace(1, ff, ff / min_ff_group);

        let max_workers = team::threads().max(1);
        let mut partials = vec![
            BestTok {
                val: f32::NEG_INFINITY,
                id: 0,
            };
            max_workers
        ];
        // ctrl: [done, pos, cur_tok]
        let mut ctrl = [0usize, prompt.len(), first_tok];
        let out_tokens = parking_lot::Mutex::new(vec![first_tok]);

        // Pre-embed first token and prepare layer 0 norm_self + quant.
        cpu.embed.row(first_tok, &mut x);
        {
            let b0 = &cpu.dec_blocks[0];
            let (sqkv0, _) = b0.self_qkv.as_int8().expect("checked");
            let spec0 = sqkv0.quant_spec().expect("checked");
            let groups0 = d / spec0.group;
            b0.norm_self.apply_row(&x, &mut norm_buf);
            let (qd_v, qd_s, qd_m) = q_d.raw_ptrs();
            // SAFETY: exclusive ownership before `persistent_run`.
            unsafe {
                quantize_row_into(
                    spec0,
                    &norm_buf,
                    qd_v.slice_mut(0, d),
                    qd_s.slice_mut(0, groups0),
                    qd_m.slice_mut(0, groups0),
                );
            }
        }

        let x_ptr = team::SendPtr::new(&mut x);
        let norm_ptr = team::SendPtr::new(&mut norm_buf);
        let qkv_ptr = team::SendPtr::new(&mut qkv_buf);
        let qc_ptr = team::SendPtr::new(&mut q_cross_buf);
        let att_ptr = team::SendPtr::new(&mut att_buf);
        let (qd_v, qd_s, qd_m) = q_d.raw_ptrs();
        let (qff_v, qff_s, qff_m) = q_ff.raw_ptrs();
        let cache_ptr = team::SendPtr::new(cache);
        let partials_ptr = team::SendPtr::new(&mut partials);
        let ctrl_ptr = team::SendPtr::new(&mut ctrl);

        let inv_vocab_rows = c.vocab;
        let q_d_len = d;

        team::persistent_run(|w| {
            let rank = w.rank();
            let active = w.count();
            let mut tile_a = [0.0f32; 128];
            let mut tile_b = [0.0f32; 128];
            let mut lm_tile = [0.0f32; 64];
            let lm_rows = w.aligned_range(inv_vocab_rows, 8);

            loop {
                // SAFETY: written by rank 0 before barrier.
                let (done, pos) = unsafe {
                    let s = ctrl_ptr.slice(0, 3);
                    (s[0] != 0, s[1])
                };
                if done {
                    break;
                }

                for (l, b) in cpu.dec_blocks.iter().enumerate() {
                    let (self_qkv, self_qkv_b) = b.self_qkv.as_int8().expect("checked");
                    let (self_out, self_out_b) = b.self_out.as_int8().expect("checked");
                    let (cross_q, cross_q_b) = b.cross_q.as_int8().expect("checked");
                    let (cross_out, cross_out_b) = b.cross_out.as_int8().expect("checked");
                    let (ff_gu, ff_gu_b) = b.ff_gate_up.as_int8().expect("checked");
                    let (ff_dn, ff_dn_b) = b.ff_down.as_int8().expect("checked");

                    let sqkv_spec = self_qkv.quant_spec().expect("checked");
                    let sout_spec = self_out.quant_spec().expect("checked");
                    let cq_spec = cross_q.quant_spec().expect("checked");
                    let cout_spec = cross_out.quant_spec().expect("checked");
                    let gu_spec = ff_gu.quant_spec().expect("checked");
                    let dn_spec = ff_dn.quant_spec().expect("checked");

                    // 1a. self_qkv GEMV (m=1)
                    {
                        let groups = q_d_len / sqkv_spec.group;
                        let units = w.range(self_qkv.units());
                        // SAFETY: disjoint column units of `qkv_buf`.
                        unsafe {
                            let q_in = QuantRef {
                                m: 1,
                                values: qd_v.slice(0, q_d_len),
                                scales: qd_s.slice(0, groups),
                                sums: qd_m.slice(0, groups),
                            };
                            self_qkv.forward_q_units(
                                q_in,
                                units,
                                self_qkv_b,
                                qkv_ptr.as_mut_ptr(),
                                qkv_stride,
                            );
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 1b. QK-norm + RoPE + append KV cache on rank 0 (~1.5 us for 1 token)
                    if rank == 0 {
                        // SAFETY: rank 0 exclusively mutates `qkv_buf` and `cache[l]` between barriers.
                        unsafe {
                            let qkv = qkv_ptr.slice_mut(0, qkv_stride);
                            for h in 0..heads {
                                b.self_q_norm
                                    .apply_row_in_place(&mut qkv[h * hd..(h + 1) * hd]);
                            }
                            for g in 0..kv_heads {
                                b.self_k_norm
                                    .apply_row_in_place(&mut qkv[qd + g * hd..qd + (g + 1) * hd]);
                            }
                            let (q_part, rest) = qkv.split_at_mut(qd);
                            cpu.dec_rotary.apply_qk_row(
                                q_part,
                                &mut rest[..kvd],
                                heads,
                                kv_heads,
                                hd,
                                pos,
                            );
                            let c_layer = &mut cache_ptr.slice_mut(l, 1)[0];
                            c_layer.append_strided(qkv, qkv_stride, qd, qd + kvd);
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 1c. GQA self-attention + direct head quantization into `q_d`
                    {
                        let gph = hd / sout_spec.group;
                        let g_range = w.range(kv_heads);
                        // SAFETY: each KV head group `g` writes disjoint `g * group * hd` slices of `att_buf` and `q_d`.
                        unsafe {
                            let qkv = qkv_ptr.slice(0, qkv_stride);
                            let c_layer = &cache_ptr.slice(l, 1)[0];
                            let tk = c_layer.len();
                            for g in g_range {
                                let (kh, vh) = c_layer.head(g);
                                let dst = att_ptr.slice_mut(g * group * hd, group * hd);
                                attention_group_step(
                                    &qkv[g * group * hd..][..group * hd],
                                    kh,
                                    vh,
                                    group,
                                    tk,
                                    hd,
                                    dst,
                                );
                                for sub in 0..group {
                                    let h = g * group + sub;
                                    quantize_row_into(
                                        sout_spec,
                                        &dst[sub * hd..(sub + 1) * hd],
                                        qd_v.slice_mut(h * hd, hd),
                                        qd_s.slice_mut(h * gph, gph),
                                        qd_m.slice_mut(h * gph, gph),
                                    );
                                }
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 1d. self_out + residual into `x`
                    {
                        let groups = qd / sout_spec.group;
                        let units = w.range(self_out.units());
                        // SAFETY: disjoint columns of `x`.
                        unsafe {
                            let q_in = QuantRef {
                                m: 1,
                                values: qd_v.slice(0, qd),
                                scales: qd_s.slice(0, groups),
                                sums: qd_m.slice(0, groups),
                            };
                            self_out.forward_q_units_residual(
                                q_in,
                                units,
                                self_out_b,
                                1.0,
                                x_ptr.as_mut_ptr(),
                                d,
                            );
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 2a. norm_cross + quant(cross_q) on rank 0
                    if rank == 0 {
                        let groups = d / cq_spec.group;
                        // SAFETY: rank 0 exclusive write to `norm_buf` and `q_d`.
                        unsafe {
                            let nb = norm_ptr.slice_mut(0, d);
                            b.norm_cross.apply_row(x_ptr.slice(0, d), nb);
                            quantize_row_into(
                                cq_spec,
                                nb,
                                qd_v.slice_mut(0, d),
                                qd_s.slice_mut(0, groups),
                                qd_m.slice_mut(0, groups),
                            );
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 2b. cross_q GEMV
                    {
                        let groups = d / cq_spec.group;
                        let units = w.range(cross_q.units());
                        // SAFETY: disjoint column units of `q_cross_buf`.
                        unsafe {
                            let q_in = QuantRef {
                                m: 1,
                                values: qd_v.slice(0, d),
                                scales: qd_s.slice(0, groups),
                                sums: qd_m.slice(0, groups),
                            };
                            cross_q.forward_q_units(
                                q_in,
                                units,
                                cross_q_b,
                                qc_ptr.as_mut_ptr(),
                                qd,
                            );
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 2c. cross Q-norm + cross-attention + direct head quantization into `q_d`
                    {
                        let gph = hd / cout_spec.group;
                        let h_range = w.range(heads);
                        let ck_layer = &cross_k[l];
                        let cv_layer = &cross_v[l];
                        // SAFETY: each head `h` owns disjoint slices of `q_cross_buf`, `att_buf`, and `q_d`.
                        unsafe {
                            for h in h_range {
                                let qh = qc_ptr.slice_mut(h * hd, hd);
                                b.cross_q_norm.apply_row_in_place(qh);
                                let dst = att_ptr.slice_mut(h * hd, hd);
                                let off = h * frames * hd;
                                attention_group_step(
                                    qh,
                                    &ck_layer[off..off + frames * hd],
                                    &cv_layer[off..off + frames * hd],
                                    1,
                                    frames,
                                    hd,
                                    dst,
                                );
                                quantize_row_into(
                                    cout_spec,
                                    dst,
                                    qd_v.slice_mut(h * hd, hd),
                                    qd_s.slice_mut(h * gph, gph),
                                    qd_m.slice_mut(h * gph, gph),
                                );
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 2d. cross_out + residual into `x`
                    {
                        let groups = qd / cout_spec.group;
                        let units = w.range(cross_out.units());
                        // SAFETY: disjoint columns of `x`.
                        unsafe {
                            let q_in = QuantRef {
                                m: 1,
                                values: qd_v.slice(0, qd),
                                scales: qd_s.slice(0, groups),
                                sums: qd_m.slice(0, groups),
                            };
                            cross_out.forward_q_units_residual(
                                q_in,
                                units,
                                cross_out_b,
                                1.0,
                                x_ptr.as_mut_ptr(),
                                d,
                            );
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 3a. norm_ff + quant(ff_gate_up) on rank 0
                    if rank == 0 {
                        let groups = d / gu_spec.group;
                        // SAFETY: rank 0 exclusive write to `norm_buf` and `q_d`.
                        unsafe {
                            let nb = norm_ptr.slice_mut(0, d);
                            b.norm_ff.apply_row(x_ptr.slice(0, d), nb);
                            quantize_row_into(
                                gu_spec,
                                nb,
                                qd_v.slice_mut(0, d),
                                qd_s.slice_mut(0, groups),
                                qd_m.slice_mut(0, groups),
                            );
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 3b. Fused ff_gate_up -> SwiGLU -> quant(ff_down) into `q_ff`
                    {
                        let in_groups = d / gu_spec.group;
                        let g_size = dn_spec.group;
                        let ff_groups = ff / g_size;
                        let u_rows = ff_gu.unit_rows();
                        let upg = g_size / u_rows;
                        let ff_units = ff / u_rows;
                        let g_range = w.range(ff_groups);
                        // SAFETY: each group `g` writes disjoint ranges of `q_ff`.
                        unsafe {
                            let q_in = QuantRef {
                                m: 1,
                                values: qd_v.slice(0, d),
                                scales: qd_s.slice(0, in_groups),
                                sums: qd_m.slice(0, in_groups),
                            };
                            for g in g_range {
                                let gu0 = g * upg;
                                let uu0 = ff_units + gu0;
                                ff_gu.forward_q_units_tiled(
                                    q_in,
                                    gu0..gu0 + upg,
                                    0..1,
                                    ff_gu_b,
                                    tile_a.as_mut_ptr(),
                                    g_size,
                                    0,
                                    gu0 * u_rows,
                                );
                                ff_gu.forward_q_units_tiled(
                                    q_in,
                                    uu0..uu0 + upg,
                                    0..1,
                                    ff_gu_b,
                                    tile_b.as_mut_ptr(),
                                    g_size,
                                    0,
                                    uu0 * u_rows,
                                );
                                activation::silu(&mut tile_a[..g_size]);
                                for i in 0..g_size {
                                    tile_a[i] *= tile_b[i];
                                }
                                let (sc, sum) = quantize_group_into(
                                    dn_spec,
                                    &tile_a[..g_size],
                                    qff_v.slice_mut(g * g_size, g_size),
                                );
                                qff_s.slice_mut(g, 1)[0] = sc;
                                qff_m.slice_mut(g, 1)[0] = sum;
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 3c. ff_down + residual into `x`
                    {
                        let ff_groups = ff / dn_spec.group;
                        let units = w.range(ff_dn.units());
                        // SAFETY: disjoint columns of `x`.
                        unsafe {
                            let q_in = QuantRef {
                                m: 1,
                                values: qff_v.slice(0, ff),
                                scales: qff_s.slice(0, ff_groups),
                                sums: qff_m.slice(0, ff_groups),
                            };
                            ff_dn.forward_q_units_residual(
                                q_in,
                                units,
                                ff_dn_b,
                                1.0,
                                x_ptr.as_mut_ptr(),
                                d,
                            );
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 3d. Prepare next layer's norm_self + quant, OR dec_final_norm on last layer
                    if rank == 0 {
                        // SAFETY: rank 0 exclusive write to `norm_buf` and `q_d`.
                        unsafe {
                            let nb = norm_ptr.slice_mut(0, d);
                            if let Some(next) = cpu.dec_blocks.get(l + 1) {
                                let (nqkv, _) = next.self_qkv.as_int8().expect("checked");
                                let nspec = nqkv.quant_spec().expect("checked");
                                let groups = d / nspec.group;
                                next.norm_self.apply_row(x_ptr.slice(0, d), nb);
                                quantize_row_into(
                                    nspec,
                                    nb,
                                    qd_v.slice_mut(0, d),
                                    qd_s.slice_mut(0, groups),
                                    qd_m.slice_mut(0, groups),
                                );
                            } else {
                                cpu.dec_final_norm.apply_row(x_ptr.slice(0, d), nb);
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }
                }

                // 4. Fused LM head (`cpu.embed`) + per-worker partial argmax
                let mut best = BestTok {
                    val: f32::NEG_INFINITY,
                    id: 0,
                };
                if !lm_rows.is_empty() {
                    // SAFETY: `norm_buf` is read-only after barrier.
                    let nb = unsafe { norm_ptr.slice(0, d) };
                    let mut r = lm_rows.start;
                    while r < lm_rows.end {
                        let end = (r + lm_tile.len()).min(lm_rows.end);
                        let out = &mut lm_tile[..end - r];
                        cpu.embed.matvec_rows_into(nb, r..end, out);
                        for (off, &v) in out.iter().enumerate() {
                            if v > best.val {
                                best.val = v;
                                best.id = r + off;
                            }
                        }
                        r = end;
                    }
                }
                // SAFETY: each worker writes only `partials[rank]`.
                unsafe {
                    partials_ptr.slice_mut(rank, 1)[0] = best;
                }
                if !w.barrier() {
                    return;
                }

                if rank == 0 {
                    // SAFETY: rank 0 reduces `partials`, checks EOS/cancel, and preps next token.
                    unsafe {
                        let all = partials_ptr.slice(0, active);
                        let mut best_v = f32::NEG_INFINITY;
                        let mut best_id = 0usize;
                        for p in all {
                            if p.val > best_v || (p.val == best_v && p.id < best_id) {
                                best_v = p.val;
                                best_id = p.id;
                            }
                        }
                        let next_pos = pos + 1;
                        let s = ctrl_ptr.slice_mut(0, 3);
                        if options.cancelled() {
                            out_tokens.lock().clear();
                            s[0] = 1;
                        } else if best_id == c.eos || next_pos >= c.max_length {
                            s[0] = 1;
                        } else {
                            out_tokens.lock().push(best_id);
                            s[1] = next_pos;
                            s[2] = best_id;
                            let xr = x_ptr.slice_mut(0, d);
                            cpu.embed.row(best_id, xr);
                            let b0 = &cpu.dec_blocks[0];
                            let (sqkv0, _) = b0.self_qkv.as_int8().expect("checked");
                            let spec0 = sqkv0.quant_spec().expect("checked");
                            let groups0 = d / spec0.group;
                            let nb = norm_ptr.slice_mut(0, d);
                            b0.norm_self.apply_row(xr, nb);
                            quantize_row_into(
                                spec0,
                                nb,
                                qd_v.slice_mut(0, d),
                                qd_s.slice_mut(0, groups0),
                                qd_m.slice_mut(0, groups0),
                            );
                        }
                    }
                }
                if !w.barrier() {
                    return;
                }
            }
        });

        out_tokens.into_inner()
    }
}

impl CpuModel {
    fn can_run_persistent_enc(&self, c: &EncConfig) -> bool {
        let (d, ff, heads, hd) = (c.d, c.ffn, c.heads, c.head_dim);
        if self.enc_blocks.is_empty() || d == 0 || heads == 0 || hd == 0 {
            return false;
        }
        self.enc_blocks.iter().all(|b| {
            let (
                Some((ff1_gu, _)),
                Some((ff1_dn, _)),
                Some((qkv, _)),
                Some((out, _)),
                Some((pw1, _)),
                Some((pw2, _)),
                Some((ff2_gu, _)),
                Some((ff2_dn, _)),
            ) = (
                b.ff1_gate_up.as_int8(),
                b.ff1_down.as_int8(),
                b.attn_qkv.as_int8(),
                b.attn_out.as_int8(),
                b.conv_pw1.as_int8(),
                b.conv_pw2.as_int8(),
                b.ff2_gate_up.as_int8(),
                b.ff2_down.as_int8(),
            )
            else {
                return false;
            };
            let (
                Some(s_ff1_gu),
                Some(s_ff1_dn),
                Some(s_qkv),
                Some(s_out),
                Some(s_pw1),
                Some(s_pw2),
                Some(s_ff2_gu),
                Some(s_ff2_dn),
            ) = (
                ff1_gu.quant_spec(),
                ff1_dn.quant_spec(),
                qkv.quant_spec(),
                out.quant_spec(),
                pw1.quant_spec(),
                pw2.quant_spec(),
                ff2_gu.quant_spec(),
                ff2_dn.quant_spec(),
            )
            else {
                return false;
            };
            s_ff1_gu.group <= 128
                && s_ff1_dn.group <= 128
                && s_qkv.group <= 128
                && s_out.group <= 128
                && s_pw1.group <= 128
                && s_pw2.group <= 128
                && s_ff2_gu.group <= 128
                && s_ff2_dn.group <= 128
                && ff.is_multiple_of(s_ff1_dn.group)
                && s_ff1_dn.group.is_multiple_of(ff1_gu.unit_rows())
                && ff.is_multiple_of(ff1_gu.unit_rows())
                && ff.is_multiple_of(s_ff2_dn.group)
                && s_ff2_dn.group.is_multiple_of(ff2_gu.unit_rows())
                && ff.is_multiple_of(ff2_gu.unit_rows())
                && d.is_multiple_of(qkv.unit_rows())
                && hd.is_multiple_of(qkv.unit_rows())
                && hd.is_multiple_of(s_out.group)
                && d.is_multiple_of(pw1.unit_rows())
        })
    }

    fn can_run_persistent_dec(&self, c: &DecConfig) -> bool {
        let (d, ff, heads, hd) = (c.d, c.ffn, c.heads, c.head_dim);
        if self.dec_blocks.is_empty() || !self.embed.supports_matvec_rows() {
            return false;
        }
        self.dec_blocks.iter().all(|b| {
            let (
                Some((sqkv, _)),
                Some((sout, _)),
                Some((cq, _)),
                Some((cout, _)),
                Some((gu, _)),
                Some((dn, _)),
            ) = (
                b.self_qkv.as_int8(),
                b.self_out.as_int8(),
                b.cross_q.as_int8(),
                b.cross_out.as_int8(),
                b.ff_gate_up.as_int8(),
                b.ff_down.as_int8(),
            )
            else {
                return false;
            };
            let (Some(s1), Some(s2), Some(s3), Some(s4), Some(s5), Some(s6)) = (
                sqkv.quant_spec(),
                sout.quant_spec(),
                cq.quant_spec(),
                cout.quant_spec(),
                gu.quant_spec(),
                dn.quant_spec(),
            ) else {
                return false;
            };
            s1.group <= 128
                && s2.group <= 128
                && s3.group <= 128
                && s4.group <= 128
                && s5.group <= 128
                && s6.group <= 128
                && hd.is_multiple_of(s2.group)
                && hd.is_multiple_of(s4.group)
                && ff.is_multiple_of(s6.group)
                && s6.group.is_multiple_of(gu.unit_rows())
                && ff.is_multiple_of(gu.unit_rows())
                && heads * hd == d
        })
    }

    /// Persistent fused 48-layer CPU Conformer encoder for Cohere Transcribe 2:
    /// - Runs all blocks in one `team::persistent_run` (eliminating ~1,500 fork-join barriers)
    /// - Precomputes RoPE `(sin, cos)` table once across all 48 blocks
    /// - Fuses `ff_gate_up -> SwiGLU -> quant(ff_down)` inside L1d tiles (eliminating `gu` & `sw`)
    /// - Fuses `qkv -> direct Q[h][t][hd], K[h][t][hd], V[h][t][hd]` + QK-norm + RoPE + attention -> `quant(out)`
    /// - Fuses `pw1 -> GLU`, `dw1d_bn_silu -> quant(pw2)`, and all 4 residuals directly into `x`
    fn encode_persistent(
        &self,
        x: &mut Buf,
        t_full: usize,
        t_valid: usize,
        c: &EncConfig,
        options: &Options,
    ) {
        let (d, ff, heads, hd) = (c.d, c.ffn, c.heads, c.head_dim);
        let half = hd / 2;
        let kc = c.conv_kernel;
        let pad = (kc - 1) / 2;
        let n_layers = self.enc_blocks.len();

        // Precompute RoPE (sin, cos) table once for all 48 layers.
        let inv_freq = self.enc_rotary.inv_freq();
        let mut rope_sin = vec![0.0f32; t_full * half];
        let mut rope_cos = vec![0.0f32; t_full * half];
        for r in 0..t_full {
            let pos = r as f32;
            for (i, &f) in inv_freq.iter().enumerate() {
                let (s, co) = (pos * f).sin_cos();
                rope_sin[r * half + i] = s;
                rope_cos[r * half + i] = co;
            }
        }

        let mut min_d_group = d;
        let mut min_ff_group = ff;
        let mut max_pw1_u = 1usize;
        for b in &self.enc_blocks {
            for lin in [
                &b.ff1_gate_up,
                &b.attn_qkv,
                &b.attn_out,
                &b.conv_pw1,
                &b.conv_pw2,
                &b.ff2_gate_up,
            ] {
                min_d_group = min_d_group.min(lin.quant_spec().expect("checked").group);
            }
            for lin in [&b.ff1_down, &b.ff2_down] {
                min_ff_group = min_ff_group.min(lin.quant_spec().expect("checked").group);
            }
            max_pw1_u = max_pw1_u.max(b.conv_pw1.as_int8().expect("checked").0.unit_rows());
        }

        // Reusable workspaces across all 48 layers:
        // `q_or_gated` holds `Q[h][t_full][hd]` during attention, then `gated[t_full][d]` during conv.
        let mut q_or_gated = Buf::scratch(t_full * d);
        let mut k_by_head = Buf::scratch(t_valid * d);
        let mut v_by_head = Buf::scratch(t_valid * d);
        let mut q_d = Quantized::workspace(t_full, d, d / min_d_group);
        let mut q_ff = Quantized::workspace(t_full, ff, ff / min_ff_group);

        // 9 dynamic work-stealing counters per layer.
        let phase_next: Vec<AlignedCounter> = (0..n_layers * 9)
            .map(|_| AlignedCounter(AtomicUsize::new(0)))
            .collect();

        let x_ptr = team::SendPtr::new(x);
        let qg_ptr = team::SendPtr::new(&mut q_or_gated);
        let k_ptr = team::SendPtr::new(&mut k_by_head);
        let v_ptr = team::SendPtr::new(&mut v_by_head);
        let (qd_v, qd_s, qd_m) = q_d.raw_ptrs();
        let (qff_v, qff_s, qff_m) = q_ff.raw_ptrs();

        let scale = 1.0f32 / (hd as f32).sqrt();
        let att_chunk = 32usize.min(t_full);
        let att_chunks = t_full.div_ceil(att_chunk);
        let att_total_tasks = heads * att_chunks;
        const STRIP: usize = 48;

        team::persistent_run(|w| {
            ENC_TILE_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let need = d + 2 * STRIP * 128 + 2 * STRIP * max_pw1_u;
                if scratch.len() < need {
                    scratch.resize(need, 0.0);
                }
                let (row_tmp, rest) = scratch.split_at_mut(d);
                let (gate_tile, rest) = rest.split_at_mut(STRIP * 128);
                let (up_tile, rest) = rest.split_at_mut(STRIP * 128);
                let (tile_a, tile_b) = rest.split_at_mut(STRIP * max_pw1_u);
                let tile_b = &mut tile_b[..STRIP * max_pw1_u];

                // Phase 0: block 0 norm_ff1 + quant(ff1_gate_up)
                {
                    let (gu0, _) = self.enc_blocks[0].ff1_gate_up.as_int8().expect("checked");
                    let spec0 = gu0.quant_spec().expect("checked");
                    let groups0 = d / spec0.group;
                    let rows = w.range(t_full);
                    // SAFETY: disjoint rows of `q_d`.
                    unsafe {
                        for r in rows {
                            self.enc_blocks[0]
                                .norm_ff1
                                .apply_row(x_ptr.slice(r * d, d), row_tmp);
                            quantize_row_into(
                                spec0,
                                row_tmp,
                                qd_v.slice_mut(r * d, d),
                                qd_s.slice_mut(r * groups0, groups0),
                                qd_m.slice_mut(r * groups0, groups0),
                            );
                        }
                    }
                }
                if w.rank() == 0 && options.cancelled() {
                    w.abort();
                }
                if !w.barrier() {
                    return;
                }

                for (l, block) in self.enc_blocks.iter().enumerate() {
                    let pbase = l * 9;
                    let (ff1_gu, ff1_gu_b) = block.ff1_gate_up.as_int8().expect("checked");
                    let (ff1_dn, ff1_dn_b) = block.ff1_down.as_int8().expect("checked");
                    let (qkv, qkv_b) = block.attn_qkv.as_int8().expect("checked");
                    let (aout, aout_b) = block.attn_out.as_int8().expect("checked");
                    let (pw1, pw1_b) = block.conv_pw1.as_int8().expect("checked");
                    let (pw2, pw2_b) = block.conv_pw2.as_int8().expect("checked");
                    let (ff2_gu, ff2_gu_b) = block.ff2_gate_up.as_int8().expect("checked");
                    let (ff2_dn, ff2_dn_b) = block.ff2_down.as_int8().expect("checked");

                    let s_ff1_gu = ff1_gu.quant_spec().expect("checked");
                    let s_ff1_dn = ff1_dn.quant_spec().expect("checked");
                    let s_qkv = qkv.quant_spec().expect("checked");
                    let s_aout = aout.quant_spec().expect("checked");
                    let s_pw1 = pw1.quant_spec().expect("checked");
                    let s_pw2 = pw2.quant_spec().expect("checked");
                    let s_ff2_gu = ff2_gu.quant_spec().expect("checked");
                    let s_ff2_dn = ff2_dn.quant_spec().expect("checked");

                    // 1a. Fused FF1 gate_up -> SwiGLU -> quant(ff1_down)
                    {
                        let in_groups = d / s_ff1_gu.group;
                        let g_size = s_ff1_dn.group;
                        let ff_groups = ff / g_size;
                        let u_rows = ff1_gu.unit_rows();
                        let upg = g_size / u_rows;
                        let ff_units = ff / u_rows;
                        let next_g = &phase_next[pbase].0;
                        // SAFETY: disjoint groups of `q_ff`.
                        unsafe {
                            let q_in = QuantRef {
                                m: t_full,
                                values: qd_v.slice(0, t_full * d),
                                scales: qd_s.slice(0, t_full * in_groups),
                                sums: qd_m.slice(0, t_full * in_groups),
                            };
                            loop {
                                let g = next_g.fetch_add(1, Ordering::Relaxed);
                                if g >= ff_groups {
                                    break;
                                }
                                let gu0 = g * upg;
                                let uu0 = ff_units + gu0;
                                let mut f0 = 0;
                                while f0 < t_full {
                                    let f1 = (f0 + STRIP).min(t_full);
                                    let len = f1 - f0;
                                    ff1_gu.forward_q_units_tiled(
                                        q_in,
                                        gu0..gu0 + upg,
                                        f0..f1,
                                        ff1_gu_b,
                                        gate_tile.as_mut_ptr(),
                                        g_size,
                                        f0,
                                        gu0 * u_rows,
                                    );
                                    ff1_gu.forward_q_units_tiled(
                                        q_in,
                                        uu0..uu0 + upg,
                                        f0..f1,
                                        ff1_gu_b,
                                        up_tile.as_mut_ptr(),
                                        g_size,
                                        f0,
                                        uu0 * u_rows,
                                    );
                                    let n_elem = len * g_size;
                                    activation::silu(&mut gate_tile[..n_elem]);
                                    for i in 0..n_elem {
                                        gate_tile[i] *= up_tile[i];
                                    }
                                    for local in 0..len {
                                        let frame = f0 + local;
                                        let row = &gate_tile[local * g_size..(local + 1) * g_size];
                                        let (sc, sum) = quantize_group_into(
                                            s_ff1_dn,
                                            row,
                                            qff_v.slice_mut(frame * ff + g * g_size, g_size),
                                        );
                                        qff_s.slice_mut(frame * ff_groups + g, 1)[0] = sc;
                                        qff_m.slice_mut(frame * ff_groups + g, 1)[0] = sum;
                                    }
                                    f0 = f1;
                                }
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 1b. Fused FF1_down + 0.5 residual into `x`
                    {
                        let ff_groups = ff / s_ff1_dn.group;
                        let total_units = ff1_dn.units();
                        let next_u = &phase_next[pbase + 1].0;
                        // SAFETY: disjoint columns of `x`.
                        unsafe {
                            let q_in = QuantRef {
                                m: t_full,
                                values: qff_v.slice(0, t_full * ff),
                                scales: qff_s.slice(0, t_full * ff_groups),
                                sums: qff_m.slice(0, t_full * ff_groups),
                            };
                            loop {
                                let u = next_u.fetch_add(1, Ordering::Relaxed);
                                if u >= total_units {
                                    break;
                                }
                                ff1_dn.forward_q_units_residual(
                                    q_in,
                                    u..u + 1,
                                    ff1_dn_b,
                                    c.ffn_scale,
                                    x_ptr.as_mut_ptr(),
                                    d,
                                );
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 2a. norm_attn + quant(qkv)
                    {
                        let groups = d / s_qkv.group;
                        let rows = w.range(t_full);
                        // SAFETY: disjoint rows of `q_d`.
                        unsafe {
                            for r in rows {
                                block.norm_attn.apply_row(x_ptr.slice(r * d, d), row_tmp);
                                quantize_row_into(
                                    s_qkv,
                                    row_tmp,
                                    qd_v.slice_mut(r * d, d),
                                    qd_s.slice_mut(r * groups, groups),
                                    qd_m.slice_mut(r * groups, groups),
                                );
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 2b. Fused QKV -> direct Q[h][t_full][hd], K[h][t_valid][hd], V[h][t_valid][hd]
                    {
                        let groups = d / s_qkv.group;
                        let u_rows = qkv.unit_rows();
                        let d_units = d / u_rows;
                        let total_units = 3 * d_units;
                        let next_u = &phase_next[pbase + 2].0;
                        // SAFETY: disjoint `(h, e0..e0+u_rows)` ranges in `q_or_gated`, `k_by_head`, `v_by_head`.
                        unsafe {
                            let q_in = QuantRef {
                                m: t_full,
                                values: qd_v.slice(0, t_full * d),
                                scales: qd_s.slice(0, t_full * groups),
                                sums: qd_m.slice(0, t_full * groups),
                            };
                            loop {
                                let u = next_u.fetch_add(1, Ordering::Relaxed);
                                if u >= total_units {
                                    break;
                                }
                                if u < d_units {
                                    let col = u * u_rows;
                                    let h = col / hd;
                                    let e0 = col % hd;
                                    qkv.forward_q_units_tiled(
                                        q_in,
                                        u..u + 1,
                                        0..t_full,
                                        qkv_b,
                                        qg_ptr.as_mut_ptr().add(h * t_full * hd + e0),
                                        hd,
                                        0,
                                        col,
                                    );
                                } else if u < 2 * d_units {
                                    let col = (u - d_units) * u_rows;
                                    let h = col / hd;
                                    let e0 = col % hd;
                                    qkv.forward_q_units_tiled(
                                        q_in,
                                        u..u + 1,
                                        0..t_valid,
                                        qkv_b,
                                        k_ptr.as_mut_ptr().add(h * t_valid * hd + e0),
                                        hd,
                                        0,
                                        u * u_rows,
                                    );
                                } else {
                                    let col = (u - 2 * d_units) * u_rows;
                                    let h = col / hd;
                                    let e0 = col % hd;
                                    qkv.forward_q_units_tiled(
                                        q_in,
                                        u..u + 1,
                                        0..t_valid,
                                        qkv_b,
                                        v_ptr.as_mut_ptr().add(h * t_valid * hd + e0),
                                        hd,
                                        0,
                                        u * u_rows,
                                    );
                                }
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 2c. Per-head QK-RMSNorm + precomputed NEOX RoPE in-place (parallel over `heads * t_full`)
                    {
                        let total = heads * t_full;
                        let span = w.range(total);
                        // SAFETY: each `(h, r)` slice is disjoint in `q_or_gated` and `k_by_head`.
                        unsafe {
                            for idx in span {
                                let (h, r) = (idx / t_full, idx % t_full);
                                let sin = &rope_sin[r * half..(r + 1) * half];
                                let cos = &rope_cos[r * half..(r + 1) * half];
                                let q_row = qg_ptr.slice_mut(h * t_full * hd + r * hd, hd);
                                block.attn_q_norm.apply_row_in_place(q_row);
                                apply_rope_halves_precomputed(q_row, sin, cos);
                                if r < t_valid {
                                    let k_row = k_ptr.slice_mut(h * t_valid * hd + r * hd, hd);
                                    block.attn_k_norm.apply_row_in_place(k_row);
                                    apply_rope_halves_precomputed(k_row, sin, cos);
                                }
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 2d. Bidirectional attention -> direct quant(attn_out)
                    {
                        let o_groups = d / s_aout.group;
                        let gph = hd / s_aout.group;
                        let next_task = &phase_next[pbase + 3].0;
                        // SAFETY: `q_or_gated`, `k_by_head`, `v_by_head` read-only; disjoint `(row, head)` in `q_d`.
                        unsafe {
                            ENC_ATTN_SCRATCH.with(|cell| {
                                let mut att_s = cell.borrow_mut();
                                loop {
                                    let task = next_task.fetch_add(1, Ordering::Relaxed);
                                    if task >= att_total_tasks {
                                        break;
                                    }
                                    let (h, blk) = (task / att_chunks, task % att_chunks);
                                    let rows = blk * att_chunk..((blk + 1) * att_chunk).min(t_full);
                                    let m = rows.len();
                                    let need = m * (2 * hd + t_valid);
                                    if att_s.len() < need {
                                        att_s.resize(need, 0.0);
                                    }
                                    let (qh, rest) = att_s.split_at_mut(m * hd);
                                    let (probs, rest) = rest.split_at_mut(m * t_valid);
                                    let head_out = &mut rest[..m * hd];
                                    let q_head = qg_ptr.slice(h * t_full * hd, t_full * hd);
                                    let k_head = k_ptr.slice(h * t_valid * hd, t_valid * hd);
                                    let v_head = v_ptr.slice(h * t_valid * hd, t_valid * hd);
                                    for (dst, i) in qh.chunks_exact_mut(hd).zip(rows.clone()) {
                                        for (o, &qv) in dst.iter_mut().zip(&q_head[i * hd..][..hd])
                                        {
                                            *o = qv * scale;
                                        }
                                    }
                                    fgemm::matmul_into(qh, m, hd, k_head, t_valid, probs);
                                    softmax_rows(probs, t_valid, |_| t_valid);
                                    fgemm::matmul_nn_into(probs, m, t_valid, v_head, hd, head_out);
                                    for (part, i) in head_out.chunks_exact(hd).zip(rows) {
                                        quantize_row_into(
                                            s_aout,
                                            part,
                                            qd_v.slice_mut(i * d + h * hd, hd),
                                            qd_s.slice_mut(i * o_groups + h * gph, gph),
                                            qd_m.slice_mut(i * o_groups + h * gph, gph),
                                        );
                                    }
                                }
                            });
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 2e. Fused attn_out + residual into `x`
                    {
                        let o_groups = d / s_aout.group;
                        let total_units = aout.units();
                        let next_u = &phase_next[pbase + 4].0;
                        // SAFETY: disjoint columns of `x`.
                        unsafe {
                            let q_in = QuantRef {
                                m: t_full,
                                values: qd_v.slice(0, t_full * d),
                                scales: qd_s.slice(0, t_full * o_groups),
                                sums: qd_m.slice(0, t_full * o_groups),
                            };
                            loop {
                                let u = next_u.fetch_add(1, Ordering::Relaxed);
                                if u >= total_units {
                                    break;
                                }
                                aout.forward_q_units_residual(
                                    q_in,
                                    u..u + 1,
                                    aout_b,
                                    1.0,
                                    x_ptr.as_mut_ptr(),
                                    d,
                                );
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 3a. norm_conv + quant(pw1)
                    {
                        let groups = d / s_pw1.group;
                        let rows = w.range(t_full);
                        // SAFETY: disjoint rows of `q_d`.
                        unsafe {
                            for r in rows {
                                block.norm_conv.apply_row(x_ptr.slice(r * d, d), row_tmp);
                                quantize_row_into(
                                    s_pw1,
                                    row_tmp,
                                    qd_v.slice_mut(r * d, d),
                                    qd_s.slice_mut(r * groups, groups),
                                    qd_m.slice_mut(r * groups, groups),
                                );
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 3b. Fused PW1 -> GLU into `q_or_gated` (zeroing invalid frames >= t_valid)
                    {
                        let groups = d / s_pw1.group;
                        let u_rows = pw1.unit_rows();
                        let d_units = d / u_rows;
                        let next_u = &phase_next[pbase + 5].0;
                        // SAFETY: disjoint columns of `q_or_gated`.
                        unsafe {
                            let q_in = QuantRef {
                                m: t_full,
                                values: qd_v.slice(0, t_full * d),
                                scales: qd_s.slice(0, t_full * groups),
                                sums: qd_m.slice(0, t_full * groups),
                            };
                            loop {
                                let u = next_u.fetch_add(1, Ordering::Relaxed);
                                if u >= d_units {
                                    break;
                                }
                                let col0 = u * u_rows;
                                let mut f0 = 0;
                                while f0 < t_valid {
                                    let f1 = (f0 + STRIP).min(t_valid);
                                    let len = f1 - f0;
                                    let n_elem = len * u_rows;
                                    pw1.forward_q_units_tiled(
                                        q_in,
                                        u..u + 1,
                                        f0..f1,
                                        pw1_b,
                                        tile_a.as_mut_ptr(),
                                        u_rows,
                                        f0,
                                        col0,
                                    );
                                    pw1.forward_q_units_tiled(
                                        q_in,
                                        d_units + u..d_units + u + 1,
                                        f0..f1,
                                        pw1_b,
                                        tile_b.as_mut_ptr(),
                                        u_rows,
                                        f0,
                                        d + col0,
                                    );
                                    activation::sigmoid(&mut tile_b[..n_elem]);
                                    for local in 0..len {
                                        let dst = qg_ptr.slice_mut((f0 + local) * d + col0, u_rows);
                                        let a = &tile_a[local * u_rows..(local + 1) * u_rows];
                                        let b_s = &tile_b[local * u_rows..(local + 1) * u_rows];
                                        for ((o, &av), &bv) in dst.iter_mut().zip(a).zip(b_s) {
                                            *o = av * bv;
                                        }
                                    }
                                    f0 = f1;
                                }
                                for f in t_valid..t_full {
                                    qg_ptr.slice_mut(f * d + col0, u_rows).fill(0.0);
                                }
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 3c. Fused depthwise1d + BN + SiLU + quant(pw2)
                    {
                        let groups = d / s_pw2.group;
                        let rows = w.range(t_full);
                        // SAFETY: `q_or_gated` read-only; disjoint rows of `q_d`.
                        unsafe {
                            let gated = qg_ptr.slice(0, t_full * d);
                            for r in rows {
                                depthwise1d_bn_silu(
                                    gated,
                                    t_full,
                                    d,
                                    kc,
                                    pad,
                                    &block.conv_dw_taps,
                                    &block.conv_bn_scale,
                                    &block.conv_bn_shift,
                                    r,
                                    row_tmp,
                                );
                                quantize_row_into(
                                    s_pw2,
                                    row_tmp,
                                    qd_v.slice_mut(r * d, d),
                                    qd_s.slice_mut(r * groups, groups),
                                    qd_m.slice_mut(r * groups, groups),
                                );
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 3d. Fused PW2 + residual into `x`
                    {
                        let groups = d / s_pw2.group;
                        let total_units = pw2.units();
                        let next_u = &phase_next[pbase + 6].0;
                        // SAFETY: disjoint columns of `x`.
                        unsafe {
                            let q_in = QuantRef {
                                m: t_full,
                                values: qd_v.slice(0, t_full * d),
                                scales: qd_s.slice(0, t_full * groups),
                                sums: qd_m.slice(0, t_full * groups),
                            };
                            loop {
                                let u = next_u.fetch_add(1, Ordering::Relaxed);
                                if u >= total_units {
                                    break;
                                }
                                pw2.forward_q_units_residual(
                                    q_in,
                                    u..u + 1,
                                    pw2_b,
                                    1.0,
                                    x_ptr.as_mut_ptr(),
                                    d,
                                );
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 4a. norm_ff2 + quant(ff2_gate_up)
                    {
                        let groups = d / s_ff2_gu.group;
                        let rows = w.range(t_full);
                        // SAFETY: disjoint rows of `q_d`.
                        unsafe {
                            for r in rows {
                                block.norm_ff2.apply_row(x_ptr.slice(r * d, d), row_tmp);
                                quantize_row_into(
                                    s_ff2_gu,
                                    row_tmp,
                                    qd_v.slice_mut(r * d, d),
                                    qd_s.slice_mut(r * groups, groups),
                                    qd_m.slice_mut(r * groups, groups),
                                );
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 4b. Fused FF2 gate_up -> SwiGLU -> quant(ff2_down)
                    {
                        let in_groups = d / s_ff2_gu.group;
                        let g_size = s_ff2_dn.group;
                        let ff_groups = ff / g_size;
                        let u_rows = ff2_gu.unit_rows();
                        let upg = g_size / u_rows;
                        let ff_units = ff / u_rows;
                        let next_g = &phase_next[pbase + 7].0;
                        // SAFETY: disjoint groups of `q_ff`.
                        unsafe {
                            let q_in = QuantRef {
                                m: t_full,
                                values: qd_v.slice(0, t_full * d),
                                scales: qd_s.slice(0, t_full * in_groups),
                                sums: qd_m.slice(0, t_full * in_groups),
                            };
                            loop {
                                let g = next_g.fetch_add(1, Ordering::Relaxed);
                                if g >= ff_groups {
                                    break;
                                }
                                let gu0 = g * upg;
                                let uu0 = ff_units + gu0;
                                let mut f0 = 0;
                                while f0 < t_full {
                                    let f1 = (f0 + STRIP).min(t_full);
                                    let len = f1 - f0;
                                    ff2_gu.forward_q_units_tiled(
                                        q_in,
                                        gu0..gu0 + upg,
                                        f0..f1,
                                        ff2_gu_b,
                                        gate_tile.as_mut_ptr(),
                                        g_size,
                                        f0,
                                        gu0 * u_rows,
                                    );
                                    ff2_gu.forward_q_units_tiled(
                                        q_in,
                                        uu0..uu0 + upg,
                                        f0..f1,
                                        ff2_gu_b,
                                        up_tile.as_mut_ptr(),
                                        g_size,
                                        f0,
                                        uu0 * u_rows,
                                    );
                                    let n_elem = len * g_size;
                                    activation::silu(&mut gate_tile[..n_elem]);
                                    for i in 0..n_elem {
                                        gate_tile[i] *= up_tile[i];
                                    }
                                    for local in 0..len {
                                        let frame = f0 + local;
                                        let row = &gate_tile[local * g_size..(local + 1) * g_size];
                                        let (sc, sum) = quantize_group_into(
                                            s_ff2_dn,
                                            row,
                                            qff_v.slice_mut(frame * ff + g * g_size, g_size),
                                        );
                                        qff_s.slice_mut(frame * ff_groups + g, 1)[0] = sc;
                                        qff_m.slice_mut(frame * ff_groups + g, 1)[0] = sum;
                                    }
                                    f0 = f1;
                                }
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 4c. Fused FF2_down + 0.5 residual into `x`
                    {
                        let ff_groups = ff / s_ff2_dn.group;
                        let total_units = ff2_dn.units();
                        let next_u = &phase_next[pbase + 8].0;
                        // SAFETY: disjoint columns of `x`.
                        unsafe {
                            let q_in = QuantRef {
                                m: t_full,
                                values: qff_v.slice(0, t_full * ff),
                                scales: qff_s.slice(0, t_full * ff_groups),
                                sums: qff_m.slice(0, t_full * ff_groups),
                            };
                            loop {
                                let u = next_u.fetch_add(1, Ordering::Relaxed);
                                if u >= total_units {
                                    break;
                                }
                                ff2_dn.forward_q_units_residual(
                                    q_in,
                                    u..u + 1,
                                    ff2_dn_b,
                                    c.ffn_scale,
                                    x_ptr.as_mut_ptr(),
                                    d,
                                );
                            }
                        }
                    }
                    if w.rank() == 0 && options.cancelled() {
                        w.abort();
                    }
                    if !w.barrier() {
                        return;
                    }

                    // 4d. Next block's norm_ff1 + quant(ff1_gate_up)
                    if let Some(next) = self.enc_blocks.get(l + 1) {
                        let (ngu, _) = next.ff1_gate_up.as_int8().expect("checked");
                        let nspec = ngu.quant_spec().expect("checked");
                        let groups = d / nspec.group;
                        let rows = w.range(t_full);
                        // SAFETY: disjoint rows of `q_d`.
                        unsafe {
                            for r in rows {
                                next.norm_ff1.apply_row(x_ptr.slice(r * d, d), row_tmp);
                                quantize_row_into(
                                    nspec,
                                    row_tmp,
                                    qd_v.slice_mut(r * d, d),
                                    qd_s.slice_mut(r * groups, groups),
                                    qd_m.slice_mut(r * groups, groups),
                                );
                            }
                        }
                        if !w.barrier() {
                            return;
                        }
                    }
                }
            });
        });
    }
}

#[inline]
fn apply_rope_halves_precomputed(head: &mut [f32], sin: &[f32], cos: &[f32]) {
    let half = sin.len();
    let (lo, hi) = head.split_at_mut(half);
    for (((a, b), &s), &c) in lo.iter_mut().zip(hi.iter_mut()).zip(sin).zip(cos) {
        let (av, bv) = (*a, *b);
        *a = av * c - bv * s;
        *b = bv * c + av * s;
    }
}

impl Family for CohereV2 {
    fn load(
        files: &Files,
        config: &Json,
        precision: Precision,
        device: Device,
    ) -> Result<Self, String> {
        let c = Config::parse(config)?;
        let frontend = MelFrontend::new(c.enc.mels);
        let tokenizer = Tokenizer::parse(&files.read("tokenizer.json")?)?;
        #[cfg(all(feature = "gpu", target_vendor = "apple"))]
        let metal = if device == Device::Gpu && crate::gpu::metal::enabled() {
            let mt = files.tensors(precision, Device::Cpu)?;
            let spec = crate::gpu::metal::cohere_v2::Spec {
                mels: c.enc.mels,
                enc_d: c.enc.d,
                enc_layers: c.enc.layers,
                enc_heads: c.enc.heads,
                enc_hd: c.enc.head_dim,
                enc_ffn: c.enc.ffn,
                conv_kernel: c.enc.conv_kernel,
                sub_channels: c.enc.sub_channels,
                sub_stages: c.enc.sub_stages,
                enc_rms_eps: c.enc.rms_eps,
                conv_bn_eps: c.enc.conv_bn_eps,
                enc_rope_theta: c.enc.rope_theta,
                ffn_scale: c.enc.ffn_scale,
                dec_d: c.dec.d,
                dec_layers: c.dec.layers,
                dec_heads: c.dec.heads,
                dec_kv_heads: c.dec.kv_heads,
                dec_hd: c.dec.head_dim,
                dec_ffn: c.dec.ffn,
                vocab: c.dec.vocab,
                max_length: c.dec.max_length,
                eos: c.dec.eos,
                dec_rms_eps: c.dec.rms_eps,
                dec_rope_theta: c.dec.rope_theta,
                max_audio_clip_s: c.chunk.max_audio_clip_s,
            };
            match crate::gpu::metal::cohere_v2::CohereV2Metal::load(&mt, &frontend, spec) {
                Ok(engine) => Some(engine),
                Err(err) => {
                    crate::log(&format!(
                        "native Metal Cohere V2 unavailable ({err}); using fallback backend"
                    ));
                    None
                }
            }
        } else {
            None
        };
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        let cuda = if device == Device::Gpu && crate::gpu::is_cuda_active() {
            let ct = files.tensors(precision, Device::Cpu)?;
            let spec = crate::gpu::cuda::cohere_v2::Spec {
                mels: c.enc.mels,
                enc_d: c.enc.d,
                enc_layers: c.enc.layers,
                enc_heads: c.enc.heads,
                enc_hd: c.enc.head_dim,
                enc_ffn: c.enc.ffn,
                conv_kernel: c.enc.conv_kernel,
                sub_channels: c.enc.sub_channels,
                sub_stages: c.enc.sub_stages,
                enc_rms_eps: c.enc.rms_eps,
                conv_bn_eps: c.enc.conv_bn_eps,
                enc_rope_theta: c.enc.rope_theta,
                ffn_scale: c.enc.ffn_scale,
                dec_d: c.dec.d,
                dec_layers: c.dec.layers,
                dec_heads: c.dec.heads,
                dec_kv_heads: c.dec.kv_heads,
                dec_hd: c.dec.head_dim,
                dec_ffn: c.dec.ffn,
                vocab: c.dec.vocab,
                max_length: c.dec.max_length,
                eos: c.dec.eos,
                dec_rms_eps: c.dec.rms_eps,
                dec_rope_theta: c.dec.rope_theta,
            };
            match crate::gpu::cuda::cohere_v2::CohereV2Cuda::load(&ct, spec) {
                Ok(engine) => Some(engine),
                Err(err) => {
                    crate::log(&format!(
                        "native CUDA Cohere V2 unavailable ({err}); using fallback backend"
                    ));
                    None
                }
            }
        } else {
            None
        };
        #[cfg(all(feature = "gpu", target_vendor = "apple"))]
        let load_cpu_now = metal.is_none();
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        let load_cpu_now = cuda.is_none();
        #[cfg(not(any(
            all(feature = "gpu", target_vendor = "apple"),
            all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            )
        )))]
        let load_cpu_now = true;
        let cpu = OnceLock::new();
        if load_cpu_now {
            let loaded = CpuModel::load(files, &c, precision, device)?;
            let _ = cpu.set(Ok(loaded));
        }
        Ok(Self {
            config: c,
            frontend,
            tokenizer,
            model_dir: files
                .dir()
                .canonicalize()
                .unwrap_or_else(|_| files.dir().to_path_buf()),
            precision,
            cpu,
            #[cfg(all(feature = "gpu", target_vendor = "apple"))]
            metal,
            #[cfg(all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            cuda,
        })
    }

    fn languages(&self) -> Option<Vec<String>> {
        Some(
            self.config
                .prompt
                .languages
                .iter()
                .map(|(code, _)| code.clone())
                .collect(),
        )
    }

    fn segments(&self, samples: &[f32], options: &Options) -> Vec<Segment> {
        let sr = crate::SAMPLE_RATE as f64;
        let spans = split_audio_chunks_energy(samples, &self.config.chunk, sr);
        let mut segments = Vec::with_capacity(spans.len());
        for (start, end) in spans {
            if options.cancelled() {
                segments.clear();
                break;
            }
            let piece = &samples[start..end];
            if piece.len() < crate::SAMPLE_RATE as usize / 10 || crate::audio::is_silent(piece) {
                continue;
            }
            let text = self.transcribe_piece(piece, options);
            if !text.is_empty() {
                segments.push(Segment {
                    start: (start as f64 / sr) as f32,
                    end: (end as f64 / sr) as f32,
                    text,
                });
            }
        }
        segments
    }
}

/// Reference CohereAsrFeatureExtractor energy chunker (35 s max, 5 s overlap).
fn split_audio_chunks_energy(samples: &[f32], c: &ChunkConfig, sr: f64) -> Vec<(usize, usize)> {
    let total = samples.len();
    let duration_s = total as f64 / sr;
    let threshold = (c.max_audio_clip_s - c.overlap_s).max(0.0);
    if duration_s <= threshold {
        return vec![(0, total)];
    }
    let chunk_size = (c.max_audio_clip_s * sr).round_ties_even().max(1.0) as usize;
    let context = (c.overlap_s * sr).round_ties_even().max(1.0) as usize;
    let window = c.energy_window.max(1);
    if total <= chunk_size {
        return vec![(0, total)];
    }
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < total {
        if idx + chunk_size >= total {
            out.push((idx, total));
            break;
        }
        let search_start = if chunk_size > context {
            idx + chunk_size - context
        } else {
            idx
        };
        let search_end = (idx + chunk_size).min(total);
        let split = if search_end <= search_start {
            idx + chunk_size
        } else {
            find_split_point_energy(samples, search_start, search_end, window)
        };
        let split = split.clamp(idx + 1, total);
        out.push((idx, split));
        idx = split;
    }
    out
}

fn find_split_point_energy(pcm: &[f32], start: usize, end: usize, window: usize) -> usize {
    let seg_len = end - start;
    if seg_len <= window {
        return (start + end) / 2;
    }
    let mut min_energy = f32::INFINITY;
    let mut quietest = start;
    let upper = seg_len - window;
    let mut i = 0;
    while i < upper {
        let mut acc = 0.0f64;
        for &v in &pcm[start + i..start + i + window] {
            acc += f64::from(v * v);
        }
        let energy = ((acc / window as f64) as f32).sqrt();
        if energy < min_energy {
            min_energy = energy;
            quietest = start + i;
        }
        i += window;
    }
    quietest
}

fn swiglu(gate_up: &[f32], ffn: usize, rows: usize) -> Buf {
    let mut out = Buf::scratch(rows * ffn);
    let rows_per_task = team::balanced_rows(rows, ffn);
    team::chunks_mut(&mut out, rows_per_task * ffn, |block, dst| {
        let first = block * rows_per_task;
        for (r, out_row) in dst.chunks_exact_mut(ffn).enumerate() {
            let src = &gate_up[(first + r) * 2 * ffn..];
            out_row.copy_from_slice(&src[..ffn]);
            activation::silu(out_row);
            for (o, &u) in out_row.iter_mut().zip(&src[ffn..2 * ffn]) {
                *o *= u;
            }
        }
    });
    out
}

fn glu(pw1: &[f32], d: usize, rows: usize) -> Buf {
    let mut out = Buf::scratch(rows * d);
    let rows_per_task = team::balanced_rows(rows, d);
    team::chunks_mut(&mut out, rows_per_task * d, |block, dst| {
        let first = block * rows_per_task;
        for (r, out_row) in dst.chunks_exact_mut(d).enumerate() {
            let src = &pw1[(first + r) * 2 * d..];
            out_row.copy_from_slice(&src[d..2 * d]);
            activation::sigmoid(out_row);
            for (o, &a) in out_row.iter_mut().zip(&src[..d]) {
                *o *= a;
            }
        }
    });
    out
}

fn apply_head_rms(
    x: &mut [f32],
    rows: usize,
    stride: usize,
    col_off: usize,
    heads: usize,
    hd: usize,
    norm: &RmsNorm,
) {
    let total = rows * heads;
    if total == 0 {
        return;
    }
    let chunk = team::balanced_rows(total, hd);
    let ptr = team::SendPtr::new(x);
    team::for_each(total.div_ceil(chunk), |block| {
        let start = block * chunk;
        let end = (start + chunk).min(total);
        for idx in start..end {
            let r = idx / heads;
            let h = idx % heads;
            let at = r * stride + col_off + h * hd;
            // SAFETY: each (r, h) slice of length `hd` is disjoint.
            let slice = unsafe { ptr.slice_mut(at, hd) };
            norm.apply_in_place(slice);
        }
    });
}

multiversion! {
    #[allow(clippy::too_many_arguments)]
    fn depthwise1d_bn_silu(
        src: &[f32],
        frames: usize,
        d: usize,
        kernel: usize,
        pad: usize,
        taps: &[f32],
        scale: &[f32],
        shift: &[f32],
        first_row: usize,
        dst: &mut [f32],
    ) {
        for (offset, out_row) in dst.chunks_exact_mut(d).enumerate() {
            let t = first_row + offset;
            out_row.fill(0.0);
            for k in 0..kernel {
                let it = t + k;
                if it < pad || it - pad >= frames {
                    continue;
                }
                let in_row = &src[(it - pad) * d..][..d];
                let w_row = &taps[k * d..][..d];
                for ((o, &v), &w) in out_row.iter_mut().zip(in_row).zip(w_row) {
                    *o += v * w;
                }
            }
            for ((o, &s), &b) in out_row.iter_mut().zip(scale).zip(shift) {
                *o = *o * s + b;
            }
            activation::silu(out_row);
        }
    }
}
