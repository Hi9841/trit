//! Cohere Transcribe 2 and 2 Nano (`cohere_asr_v2`): a FastConformer encoder
//! with SiLU depthwise-separable subsampling, RMSNorm, SwiGLU feed-forwards,
//! RoPE (halves/NEOX), QK-norm, and a depthwise conv module, paired with a GQA
//! Transformer decoder with QK-norm, RoPE, SwiGLU, and a tied output head.

use crate::audio::mel::MelFrontend;
use crate::config::Json;
use crate::cpu::kernels::{QuantRef, QuantSlab, QuantSpec, Quantized};
use crate::cpu::pace::Pace;
use crate::cpu::{activation, buf::Buf, fgemm, gemm::Dense, int8::Int8, team, tensors::Tensors};
use crate::layers::{
    add_into, add_scaled_into, attention, attention_cache, attention_group_step, attention_with,
    linear, softmax_rows, stacked, HeadCache, HeadMajor, RmsNorm, Rotary,
};
use crate::models::files::Files;
use crate::models::on_cpu::OnCpu;
use crate::models::parts::audio_encoder::QLayer;
use crate::models::{has_speech, Family};
use crate::text::sentencepiece::Tokenizer;
use crate::{Device, Options, Precision, Segment};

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

#[cfg(feature = "gpu")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuSpec {
    pub(crate) mels: usize,
    pub(crate) enc_d: usize,
    pub(crate) enc_layers: usize,
    pub(crate) enc_heads: usize,
    pub(crate) enc_hd: usize,
    pub(crate) enc_ffn: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) sub_channels: usize,
    pub(crate) sub_stages: usize,
    pub(crate) enc_rms_eps: f32,
    pub(crate) conv_bn_eps: f32,
    pub(crate) enc_rope_theta: f32,
    pub(crate) ffn_scale: f32,
    pub(crate) dec_d: usize,
    pub(crate) dec_layers: usize,
    pub(crate) dec_heads: usize,
    pub(crate) dec_kv_heads: usize,
    pub(crate) dec_hd: usize,
    pub(crate) dec_ffn: usize,
    pub(crate) vocab: usize,
    pub(crate) max_length: usize,
    pub(crate) eos: usize,
    pub(crate) dec_rms_eps: f32,
    pub(crate) dec_rope_theta: f32,
    #[cfg(target_vendor = "apple")]
    pub(crate) max_audio_clip_s: f64,
}

impl Config {
    #[cfg(feature = "gpu")]
    fn gpu_spec(&self) -> GpuSpec {
        GpuSpec {
            mels: self.enc.mels,
            enc_d: self.enc.d,
            enc_layers: self.enc.layers,
            enc_heads: self.enc.heads,
            enc_hd: self.enc.head_dim,
            enc_ffn: self.enc.ffn,
            conv_kernel: self.enc.conv_kernel,
            sub_channels: self.enc.sub_channels,
            sub_stages: self.enc.sub_stages,
            enc_rms_eps: self.enc.rms_eps,
            conv_bn_eps: self.enc.conv_bn_eps,
            enc_rope_theta: self.enc.rope_theta,
            ffn_scale: self.enc.ffn_scale,
            dec_d: self.dec.d,
            dec_layers: self.dec.layers,
            dec_heads: self.dec.heads,
            dec_kv_heads: self.dec.kv_heads,
            dec_hd: self.dec.head_dim,
            dec_ffn: self.dec.ffn,
            vocab: self.dec.vocab,
            max_length: self.dec.max_length,
            eos: self.dec.eos,
            dec_rms_eps: self.dec.rms_eps,
            dec_rope_theta: self.dec.rope_theta,
            #[cfg(target_vendor = "apple")]
            max_audio_clip_s: self.chunk.max_audio_clip_s,
        }
    }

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

pub(crate) fn sub_len(n: usize) -> usize {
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
    dec_pace: Pace,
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
            dec_pace: Pace::default(),
        })
    }
}

pub struct CohereV2 {
    config: Config,
    frontend: MelFrontend,
    tokenizer: Tokenizer,
    cpu: OnCpu<CpuModel>,
    #[cfg(all(feature = "gpu", target_vendor = "apple"))]
    metal: Option<crate::gpu::metal::cohere_v2::CohereV2Metal>,
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    cuda: Option<crate::gpu::cuda::cohere_v2::CohereV2Cuda>,
    #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
    wgpu: Option<crate::gpu::cohere_v2::CohereV2Wgpu>,
}

impl CohereV2 {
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

    /// Maximum concurrent windows the active GPU backend can run together.
    fn batch_capacity(&self) -> usize {
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let Some(cuda) = &self.cuda {
            return cuda.batch_capacity().max(1);
        }
        #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
        if let Some(wgpu) = &self.wgpu {
            return wgpu.batch_capacity().max(1);
        }
        1
    }

    /// Decodes one or more windows in waves up to `batch_capacity`, falling back
    /// per window to the CPU on GPU error.
    fn transcribe_pieces(&self, pieces: &[&[f32]], options: &Options) -> Vec<String> {
        let cap = self.batch_capacity();
        let mels = self.config.enc.mels;
        let prompt = self.prompt_for(options.language.as_deref());
        let mut results = vec![String::new(); pieces.len()];
        for (wave_idx, chunk) in pieces.chunks(cap).enumerate() {
            if options.cancelled() {
                return Vec::new();
            }
            let base = wave_idx * cap;
            #[cfg(all(feature = "gpu", target_vendor = "apple"))]
            if let Some(metal) = &self.metal {
                let mut all_ok = true;
                for (offset, &piece) in chunk.iter().enumerate() {
                    if let Some(ids) =
                        crate::gpu::try_run(|| metal.decode_piece(piece, &prompt, options))
                    {
                        results[base + offset] = self.tokenizer.decode(&ids).trim().to_string();
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    continue;
                }
            }
            let mut prepared: Vec<(usize, Vec<f32>, usize, usize)> =
                Vec::with_capacity(chunk.len());
            for (offset, &piece) in chunk.iter().enumerate() {
                let (mut features, n_valid) = self.frontend.compute(piece);
                if n_valid < 8 {
                    continue;
                }
                // Match CohereAsrFeatureExtractor: T_mel = n_valid + 1 with trailing zero frame.
                let t_mel = n_valid + 1;
                features.resize(t_mel * mels, 0.0);
                prepared.push((base + offset, features, t_mel, n_valid));
            }
            if prepared.is_empty() {
                continue;
            }
            #[cfg(all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            if let Some(cuda) = &self.cuda {
                let reqs: Vec<crate::models::batch::FeatureWindow<'_>> = prepared
                    .iter()
                    .map(
                        |(_, features, t_mel, n_valid)| crate::models::batch::FeatureWindow {
                            features,
                            t_mel: *t_mel,
                            n_valid: *n_valid,
                            prompt: &prompt,
                        },
                    )
                    .collect();
                if let Some(batch_ids) =
                    crate::gpu::try_run(|| cuda.decode_features_batch(&reqs, options))
                {
                    for ((idx, _, _, _), ids) in prepared.iter().zip(batch_ids) {
                        results[*idx] = self.tokenizer.decode(&ids).trim().to_string();
                    }
                    continue;
                }
            }
            #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
            if let Some(wgpu) = &self.wgpu {
                let reqs: Vec<crate::models::batch::FeatureWindow<'_>> = prepared
                    .iter()
                    .map(
                        |(_, features, t_mel, n_valid)| crate::models::batch::FeatureWindow {
                            features,
                            t_mel: *t_mel,
                            n_valid: *n_valid,
                            prompt: &prompt,
                        },
                    )
                    .collect();
                if let Some(batch_ids) =
                    crate::gpu::try_run(|| wgpu.decode_features_batch(&reqs, options))
                {
                    for ((idx, _, _, _), ids) in prepared.iter().zip(batch_ids) {
                        results[*idx] = self.tokenizer.decode(&ids).trim().to_string();
                    }
                    continue;
                }
            }
            let load = |files: &Files, precision| {
                CpuModel::load(files, &self.config, precision, Device::Cpu)
            };
            let cpu = self.cpu.get(load);
            for (idx, features, t_mel, n_valid) in prepared {
                if options.cancelled() {
                    return Vec::new();
                }
                let (mut x, t_full, t_valid) =
                    cpu.subsampling.forward(&features, t_mel, n_valid, mels);
                if t_valid == 0 {
                    continue;
                }
                let enc = &self.config.enc;
                if let Some(blocks) = cpu.persistent_blocks(enc) {
                    cpu.encode_persistent(&blocks, &mut x, (t_full, t_valid), enc, options);
                    if options.cancelled() {
                        return Vec::new();
                    }
                } else {
                    for block in &cpu.enc_blocks {
                        if options.cancelled() {
                            return Vec::new();
                        }
                        block.forward(&mut x, t_full, t_valid, enc, &cpu.enc_rotary);
                    }
                }
                let valid_x = &x[..t_valid * self.config.enc.d];
                let fin = cpu.enc_final_norm.apply(valid_x);
                drop(x);
                let enc_out = cpu.enc_dec_proj.forward(&fin, t_valid);
                drop(fin);

                let _decode = crate::prof::span(crate::prof::Stage::Decoder);
                let ids = self.decode(cpu, &enc_out, t_valid, &prompt, options);
                results[idx] = self.tokenizer.decode(&ids).trim().to_string();
            }
        }
        results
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
        // Run all cross_kv projections back-to-back while `shared_q` is hot in L2/L3.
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
        let blocks = cpu.persistent_dec_blocks(c).filter(|_| !prompt.is_empty());
        let mut rows = Vec::with_capacity(c.layers);
        enum Cross {
            Packed(HeadMajor),
            Rows(usize),
        }
        let mut fallback = Vec::new();
        let mut token = self.dec_step(cpu, prompt, 0, &mut cache, |l, q| {
            let kv = &cross_raw[l];
            let keys = HeadMajor::new((kv, 2 * d), (&kv[d..], 2 * d), frames, (hd, heads));
            let att = attention_with((q, d), &keys, prompt.len(), (d, heads), false);
            // The persistent decoder reads every head in frame order. Keep
            // the original reduction order for each fallback layer as well.
            if blocks.is_some()
                || cpu.dec_blocks[l]
                    .cross_out
                    .quant_spec()
                    .is_some_and(|s| hd.is_multiple_of(s.group))
            {
                let mut head = HeadCache::new(heads, frames, hd);
                head.append_strided(kv, 2 * d, 0, d);
                rows.push(head);
                if blocks.is_none() {
                    fallback.push(Cross::Rows(rows.len() - 1));
                }
            } else {
                fallback.push(Cross::Packed(keys));
            }
            att
        });
        drop(cross_raw);
        if let Some(blocks) = blocks {
            return cpu.decode_persistent(
                &blocks,
                &rows,
                frames,
                token,
                prompt.len(),
                &mut cache,
                c,
                options,
            );
        }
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
            token = self.dec_step(cpu, &[token], pos, &mut cache, |l, q| match &fallback[l] {
                Cross::Rows(i) => attention_cache((q, d), &rows[*i], 1, (d, heads), false),
                Cross::Packed(kv) => attention_with((q, d), kv, 1, (d, heads), false),
            });
            pos += 1;
        }
        out
    }

    fn dec_step(
        &self,
        cpu: &CpuModel,
        tokens: &[usize],
        first: usize,
        cache: &mut [HeadCache],
        mut cross_attention: impl FnMut(usize, &[f32]) -> Buf,
    ) -> usize {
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
            let att = cross_attention(l, &q);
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

        let last = cpu.dec_final_norm.apply(&x[(m - 1) * d..]);
        cpu.embed.forward_argmax_all(&last, 1, 1.0)[0]
    }
}

/// Frames of one tile of the persistent encoder: 24 KB of products with a
/// scale group of 128 values.
const STRIP: usize = 48;
/// The most values in one scale group that a tile holds.
const MAX_GROUP: usize = 128;
/// Queries of one head in one attention task.
const QUERY_ROWS: usize = 32;

/// The int8 layers of one encoder block.
struct QBlock<'a> {
    ff1_gate_up: QLayer<'a>,
    ff1_down: QLayer<'a>,
    qkv: QLayer<'a>,
    attn_out: QLayer<'a>,
    pw1: QLayer<'a>,
    pw2: QLayer<'a>,
    ff2_gate_up: QLayer<'a>,
    ff2_down: QLayer<'a>,
}

impl<'a> QBlock<'a> {
    /// `None` when a layer is not int8, or when a shape does not divide into
    /// the tiles of the persistent encoder.
    fn of(block: &'a EncBlock, c: &EncConfig) -> Option<Self> {
        let q = Self {
            ff1_gate_up: QLayer::of(&block.ff1_gate_up)?,
            ff1_down: QLayer::of(&block.ff1_down)?,
            qkv: QLayer::of(&block.attn_qkv)?,
            attn_out: QLayer::of(&block.attn_out)?,
            pw1: QLayer::of(&block.conv_pw1)?,
            pw2: QLayer::of(&block.conv_pw2)?,
            ff2_gate_up: QLayer::of(&block.ff2_gate_up)?,
            ff2_down: QLayer::of(&block.ff2_down)?,
        };
        let (d, ff, hd) = (c.d, c.ffn, c.head_dim);
        // A feed-forward tile is one scale group of `down`, in whole units of `gate_up`.
        let tiles = |gate_up: &QLayer, down: &QLayer| {
            let unit = gate_up.w.unit_rows();
            ff.is_multiple_of(down.spec.group) && down.spec.group.is_multiple_of(unit)
        };
        let fits = tiles(&q.ff1_gate_up, &q.ff1_down)
            && tiles(&q.ff2_gate_up, &q.ff2_down)
            && d.is_multiple_of(q.qkv.w.unit_rows())
            && hd.is_multiple_of(q.qkv.w.unit_rows())
            && hd.is_multiple_of(q.attn_out.spec.group)
            && d.is_multiple_of(q.pw1.w.unit_rows());
        fits.then_some(q)
    }
}

/// The int8 layers of one decoder block.
struct DecQBlock<'a> {
    self_qkv: QLayer<'a>,
    self_out: QLayer<'a>,
    cross_q: QLayer<'a>,
    cross_out: QLayer<'a>,
    ff_gate_up: QLayer<'a>,
    ff_down: QLayer<'a>,
}

impl<'a> DecQBlock<'a> {
    fn of(block: &'a DecBlock, c: &DecConfig) -> Option<Self> {
        let q = Self {
            self_qkv: QLayer::of(&block.self_qkv)?,
            self_out: QLayer::of(&block.self_out)?,
            cross_q: QLayer::of(&block.cross_q)?,
            cross_out: QLayer::of(&block.cross_out)?,
            ff_gate_up: QLayer::of(&block.ff_gate_up)?,
            ff_down: QLayer::of(&block.ff_down)?,
        };
        let (d, ff, hd) = (c.d, c.ffn, c.head_dim);
        let fits = d.is_multiple_of(q.self_qkv.spec.group)
            && d.is_multiple_of(q.cross_q.spec.group)
            && d.is_multiple_of(q.ff_gate_up.spec.group)
            && hd.is_multiple_of(q.self_out.spec.group)
            && hd.is_multiple_of(q.cross_out.spec.group)
            && ff.is_multiple_of(q.ff_down.spec.group)
            && q.ff_down
                .spec
                .group
                .is_multiple_of(q.ff_gate_up.w.unit_rows())
            && ff.is_multiple_of(q.ff_gate_up.w.unit_rows());
        fits.then_some(q)
    }
}

#[repr(align(64))]
#[derive(Clone, Copy)]
struct BestTok {
    val: f32,
    id: usize,
}

/// Buffers shared across the single-token autoregressive loop of one
/// `team::persistent_run` decoder session.
struct DecRun<'a> {
    c: &'a DecConfig,
    frames: usize,
    qkv_stride: usize,
    x: team::SendPtr<f32>,
    norm: team::SendPtr<f32>,
    qkv: team::SendPtr<f32>,
    q_cross: team::SendPtr<f32>,
    att: team::SendPtr<f32>,
    q_d: QuantSlab<'a>,
    q_ff: QuantSlab<'a>,
    cache: team::SendPtr<HeadCache>,
    cross: &'a [HeadCache],
    partials: team::SendPtr<BestTok>,
    ctrl: team::SendPtr<usize>,
}

impl DecRun<'_> {
    /// Rank 0 writes `norm(x)` into `norm` and quantizes it into `q_d`.
    unsafe fn norm_quant(&self, norm: &RmsNorm, spec: QuantSpec) {
        let d = self.c.d;
        let nb = self.norm.slice_mut(0, d);
        norm.apply_row(self.x.slice(0, d), nb);
        self.q_d.put(spec, nb, 0, d, 0);
    }

    /// `dst = layer(q_d)` across the worker's static unit slice.
    unsafe fn q_matvec(
        &self,
        w: &team::Worker<'_>,
        layer: QLayer<'_>,
        dst: team::SendPtr<f32>,
        stride: usize,
    ) {
        let q_in = self.q_d.view(1, self.c.d, layer.spec.group);
        let units = w.range(layer.w.units());
        layer
            .w
            .forward_q_units(q_in, units, layer.bias, dst.as_mut_ptr(), stride);
    }

    /// `x += layer(q)` across the worker's static unit slice.
    unsafe fn q_residual(&self, w: &team::Worker<'_>, layer: QLayer<'_>, q: QuantRef<'_>) {
        layer.add_own(w, q, self.x.as_mut_ptr(), self.c.d);
    }

    /// Rank 0 applies QK-norm, RoPE at `pos`, and appends K/V to `cache[l]`.
    unsafe fn qk_norm_rope_append(
        &self,
        block: &DecBlock,
        rotary: &Rotary,
        layer: usize,
        pos: usize,
    ) {
        let (heads, kv_heads, hd) = (self.c.heads, self.c.kv_heads, self.c.head_dim);
        let (qd, kvd) = (heads * hd, kv_heads * hd);
        let qkv = self.qkv.slice_mut(0, self.qkv_stride);
        for h in 0..heads {
            block
                .self_q_norm
                .apply_row_in_place(&mut qkv[h * hd..(h + 1) * hd]);
        }
        for g in 0..kv_heads {
            block
                .self_k_norm
                .apply_row_in_place(&mut qkv[qd + g * hd..qd + (g + 1) * hd]);
        }
        let (q_part, rest) = qkv.split_at_mut(qd);
        rotary.apply_qk_row(q_part, &mut rest[..kvd], heads, kv_heads, hd, pos);
        self.cache.slice_mut(layer, 1)[0].append_strided(qkv, self.qkv_stride, qd, qd + kvd);
    }

    /// GQA self-attention and direct head quantization into `q_d`.
    unsafe fn self_attn_quant(&self, w: &team::Worker<'_>, layer: usize, out: QuantSpec) {
        let (d, heads, kv_heads, hd) = (self.c.d, self.c.heads, self.c.kv_heads, self.c.head_dim);
        let group = heads / kv_heads;
        let qkv = self.qkv.slice(0, self.qkv_stride);
        let c_layer = &self.cache.slice(layer, 1)[0];
        let tk = c_layer.len();
        for g in w.range(kv_heads) {
            let (kh, vh) = c_layer.head(g);
            let off = g * group * hd;
            let dst = self.att.slice_mut(off, group * hd);
            attention_group_step(&qkv[off..off + group * hd], kh, vh, group, tk, hd, dst);
            self.q_d.put(out, dst, 0, d, off);
        }
    }

    /// Cross Q-norm, cross-attention over cached encoder K/V, and quantization into `q_d`.
    unsafe fn cross_attn_quant(
        &self,
        w: &team::Worker<'_>,
        block: &DecBlock,
        layer: usize,
        out: QuantSpec,
    ) {
        let (d, heads, hd) = (self.c.d, self.c.heads, self.c.head_dim);
        let cross = &self.cross[layer];
        for h in w.range(heads) {
            let off = h * hd;
            let qh = self.q_cross.slice_mut(off, hd);
            block.cross_q_norm.apply_row_in_place(qh);
            let dst = self.att.slice_mut(off, hd);
            let (kh, vh) = cross.head(h);
            attention_group_step(qh, kh, vh, 1, self.frames, hd, dst);
            self.q_d.put(out, dst, 0, d, off);
        }
    }

    /// Fused `ff_gate_up` -> SwiGLU -> quantization into `q_ff`.
    #[inline]
    unsafe fn swiglu_quant(
        &self,
        w: &team::Worker<'_>,
        gate_up: QLayer<'_>,
        down: QuantSpec,
        (gate, up): (&mut [f32], &mut [f32]),
    ) {
        let (d, ff) = (self.c.d, self.c.ffn);
        let q_in = self.q_d.view(1, d, gate_up.spec.group);
        let group = down.group;
        let ff_groups = ff / group;
        let unit = gate_up.w.unit_rows();
        let (upg, ff_units) = (group / unit, ff / unit);
        for g in w.range(ff_groups) {
            let g0 = g * upg;
            let u0 = ff_units + g0;
            gate_up.w.forward_q_units_tiled(
                q_in,
                g0..g0 + upg,
                0..1,
                gate_up.bias,
                gate.as_mut_ptr(),
                group,
                0,
                g0 * unit,
            );
            gate_up.w.forward_q_units_tiled(
                q_in,
                u0..u0 + upg,
                0..1,
                gate_up.bias,
                up.as_mut_ptr(),
                group,
                0,
                u0 * unit,
            );
            activation::silu(&mut gate[..group]);
            for (a, &b) in gate[..group].iter_mut().zip(&up[..group]) {
                *a *= b;
            }
            self.q_ff.put_group(down, &gate[..group], 0, ff_groups, g);
        }
    }

    /// Fused tied-embedding LM head and per-worker partial argmax.
    unsafe fn lm_head_argmax(
        &self,
        w: &team::Worker<'_>,
        embed: &Dense,
        rows: std::ops::Range<usize>,
        tile: &mut [f32; 64],
    ) {
        let mut best = BestTok {
            val: f32::NEG_INFINITY,
            id: 0,
        };
        if !rows.is_empty() {
            let _product =
                crate::prof::product(crate::prof::Product::Q8Vector, rows.len(), self.c.d, 1);
            let nb = self.norm.slice(0, self.c.d);
            let mut r = rows.start;
            while r < rows.end {
                let end = (r + tile.len()).min(rows.end);
                let out = &mut tile[..end - r];
                embed.matvec_rows_into(nb, r..end, out);
                for (off, &v) in out.iter().enumerate() {
                    if v > best.val {
                        best.val = v;
                        best.id = r + off;
                    }
                }
                r = end;
            }
        }
        self.partials.slice_mut(w.rank(), 1)[0] = best;
    }
}

/// What the phases of one persistent encoder run share. Between two barriers
/// every participant runs the same phase; a phase writes ranges that its
/// tasks own (the rows of `Worker::range`, or the pieces of `team::claim`) and
/// reads what earlier phases wrote.
struct Run<'a> {
    c: &'a EncConfig,
    t_full: usize,
    t_valid: usize,
    /// The residual stream, `[t_full][d]`.
    x: team::SendPtr<f32>,
    /// Q as `[head][t_full][hd]` for the attention, then the gated input of
    /// the convolution as `[t_full][d]`.
    q_or_gated: team::SendPtr<f32>,
    /// K and V as `[head][t_valid][hd]`.
    k: team::SendPtr<f32>,
    v: team::SendPtr<f32>,
    /// The quantized input of the next product: `d` values a row, or `ffn`.
    q_d: QuantSlab<'a>,
    q_ff: QuantSlab<'a>,
    /// The rotary sines and cosines, `[t_full][hd / 2]`.
    rope_sin: &'a [f32],
    rope_cos: &'a [f32],
}

/// The phases. Safety of each: call it from every participant of one
/// `team::persistent_run`, between the same two barriers, with the buffers
/// of `Run` alive.
impl Run<'_> {
    /// `q_d` gets the rows of `x` after `norm`, quantized for `spec`.
    unsafe fn norm_quant(
        &self,
        w: &team::Worker<'_>,
        norm: &RmsNorm,
        spec: QuantSpec,
        row: &mut [f32],
    ) {
        let d = self.c.d;
        for r in w.range(self.t_full) {
            norm.apply_row(self.x.slice(r * d, d), row);
            self.q_d.put(spec, row, r, d, 0);
        }
    }

    /// `x += scale * layer(q)`, a unit of output columns at a time.
    unsafe fn add_product(
        &self,
        shares: team::Shares<'_>,
        layer: QLayer<'_>,
        q: QuantRef<'_>,
        scale: f32,
    ) {
        for (unit, frames) in shares.pieces(layer.w.units(), q.m, Int8::CUT_ROWS) {
            layer.w.forward_q_units_residual(
                q,
                unit..unit + 1,
                frames,
                layer.bias,
                scale,
                self.x.as_mut_ptr(),
                self.c.d,
            );
        }
    }

    /// `q_ff` gets `silu(gate) * up` of `gate_up(q_d)`, quantized for `down`:
    /// one scale group of `down` at a time, in strips of frames.
    #[inline]
    unsafe fn swiglu_quant(
        &self,
        shares: team::Shares<'_>,
        gate_up: QLayer<'_>,
        down: QuantSpec,
        (gate, up): (&mut [f32], &mut [f32]),
    ) {
        let (t, d, ff) = (self.t_full, self.c.d, self.c.ffn);
        let q_in = self.q_d.view(t, d, gate_up.spec.group);
        let group = down.group;
        let ff_groups = ff / group;
        let unit = gate_up.w.unit_rows();
        // The units of one group, and the first unit of the `up` half.
        let (units, up_first) = (group / unit, ff / unit);
        for (g, cut) in shares.pieces(ff_groups, t, Int8::CUT_ROWS) {
            for f0 in cut.clone().step_by(STRIP) {
                let frames = f0..(f0 + STRIP).min(cut.end);
                let product = |first: usize, tile: &mut [f32]| {
                    gate_up.w.forward_q_units_tiled(
                        q_in,
                        first..first + units,
                        frames.clone(),
                        gate_up.bias,
                        tile.as_mut_ptr(),
                        group,
                        f0,
                        first * unit,
                    );
                };
                product(g * units, gate);
                product(up_first + g * units, up);
                let n = frames.len() * group;
                activation::silu(&mut gate[..n]);
                for (a, &b) in gate[..n].iter_mut().zip(&up[..n]) {
                    *a *= b;
                }
                for (frame, row) in frames.zip(gate[..n].chunks_exact(group)) {
                    self.q_ff.put_group(down, row, frame, ff_groups, g);
                }
            }
        }
    }

    /// Q, K and V of `qkv(q_d)`, each by head; K and V for the `t_valid`
    /// frames that the attention reads.
    #[inline]
    unsafe fn qkv_by_head(&self, shares: team::Shares<'_>, qkv: QLayer<'_>) {
        let (d, hd) = (self.c.d, self.c.head_dim);
        let q_in = self.q_d.view(self.t_full, d, qkv.spec.group);
        let unit = qkv.w.unit_rows();
        let units = d / unit;
        for u in shares.tasks(3 * units) {
            let (out, frames, col) = if u < units {
                (self.q_or_gated, self.t_full, u * unit)
            } else if u < 2 * units {
                (self.k, self.t_valid, (u - units) * unit)
            } else {
                (self.v, self.t_valid, (u - 2 * units) * unit)
            };
            let (h, e) = (col / hd, col % hd);
            qkv.w.forward_q_units_tiled(
                q_in,
                u..u + 1,
                0..frames,
                qkv.bias,
                out.as_mut_ptr().add(h * frames * hd + e),
                hd,
                0,
                u * unit,
            );
        }
    }

    /// QK-norm and the rotary turn of each row of Q and K, in place.
    #[inline]
    unsafe fn qk_norm_rope(&self, w: &team::Worker<'_>, block: &EncBlock) {
        let (heads, hd) = (self.c.heads, self.c.head_dim);
        let (t_full, t_valid, half) = (self.t_full, self.t_valid, hd / 2);
        for index in w.range(heads * t_full) {
            let (h, r) = (index / t_full, index % t_full);
            let sin = &self.rope_sin[r * half..(r + 1) * half];
            let cos = &self.rope_cos[r * half..(r + 1) * half];
            let q_row = self.q_or_gated.slice_mut((h * t_full + r) * hd, hd);
            block.attn_q_norm.apply_row_in_place(q_row);
            apply_rope_halves_precomputed(q_row, sin, cos);
            if r < t_valid {
                let k_row = self.k.slice_mut((h * t_valid + r) * hd, hd);
                block.attn_k_norm.apply_row_in_place(k_row);
                apply_rope_halves_precomputed(k_row, sin, cos);
            }
        }
    }

    /// `q_d` gets the attention of each head, quantized for `out`:
    /// `QUERY_ROWS` queries of one head at a time.
    unsafe fn attention_quant(&self, shares: team::Shares<'_>, out: QuantSpec) {
        let (d, heads, hd) = (self.c.d, self.c.heads, self.c.head_dim);
        let (t_full, t_valid) = (self.t_full, self.t_valid);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let chunk = QUERY_ROWS.min(t_full);
        let chunks = t_full.div_ceil(chunk);
        ENC_ATTN_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            for task in shares.tasks(heads * chunks) {
                let (h, first) = (task / chunks, (task % chunks) * chunk);
                let rows = first..(first + chunk).min(t_full);
                let m = rows.len();
                let need = m * (2 * hd + t_valid);
                if scratch.len() < need {
                    scratch.resize(need, 0.0);
                }
                let (qh, rest) = scratch.split_at_mut(m * hd);
                let (probs, rest) = rest.split_at_mut(m * t_valid);
                let head_out = &mut rest[..m * hd];
                let q_head = self
                    .q_or_gated
                    .slice((h * t_full + rows.start) * hd, m * hd);
                let k_head = self.k.slice(h * t_valid * hd, t_valid * hd);
                let v_head = self.v.slice(h * t_valid * hd, t_valid * hd);
                for (o, &q) in qh.iter_mut().zip(q_head) {
                    *o = q * scale;
                }
                fgemm::matmul_into(qh, m, hd, k_head, t_valid, probs);
                softmax_rows(probs, t_valid, |_| t_valid);
                fgemm::matmul_nn_into(probs, m, t_valid, v_head, hd, head_out);
                for (part, r) in head_out.chunks_exact(hd).zip(rows) {
                    self.q_d.put(out, part, r, d, h * hd);
                }
            }
        });
    }

    /// `q_or_gated` gets the gated input of the convolution: the first half
    /// of `pw1(q_d)` times the sigmoid of the second, and zeros for the
    /// frames after `t_valid`.
    unsafe fn glu(
        &self,
        shares: team::Shares<'_>,
        pw1: QLayer<'_>,
        (a, b): (&mut [f32], &mut [f32]),
    ) {
        let (d, t_full, t_valid) = (self.c.d, self.t_full, self.t_valid);
        let q_in = self.q_d.view(t_full, d, pw1.spec.group);
        let unit = pw1.w.unit_rows();
        let units = d / unit;
        for u in shares.tasks(units) {
            let col = u * unit;
            for f0 in (0..t_valid).step_by(STRIP) {
                let frames = f0..(f0 + STRIP).min(t_valid);
                let product = |unit_index: usize, tile: &mut [f32]| {
                    pw1.w.forward_q_units_tiled(
                        q_in,
                        unit_index..unit_index + 1,
                        frames.clone(),
                        pw1.bias,
                        tile.as_mut_ptr(),
                        unit,
                        f0,
                        unit_index * unit,
                    );
                };
                product(u, a);
                product(units + u, b);
                let n = frames.len() * unit;
                activation::sigmoid(&mut b[..n]);
                let halves = a[..n].chunks_exact(unit).zip(b[..n].chunks_exact(unit));
                for (frame, (a, b)) in frames.zip(halves) {
                    let dst = self.q_or_gated.slice_mut(frame * d + col, unit);
                    for ((o, &a), &b) in dst.iter_mut().zip(a).zip(b) {
                        *o = a * b;
                    }
                }
            }
            for frame in t_valid..t_full {
                self.q_or_gated.slice_mut(frame * d + col, unit).fill(0.0);
            }
        }
    }

    /// `q_d` gets the depthwise convolution of the gated rows with its batch
    /// norm and SiLU, quantized for `pw2`.
    unsafe fn conv_quant(
        &self,
        w: &team::Worker<'_>,
        block: &EncBlock,
        pw2: QuantSpec,
        row: &mut [f32],
    ) {
        let (d, kernel) = (self.c.d, self.c.conv_kernel);
        let gated = self.q_or_gated.slice(0, self.t_full * d);
        for r in w.range(self.t_full) {
            depthwise1d_bn_silu(
                gated,
                self.t_full,
                d,
                kernel,
                (kernel - 1) / 2,
                &block.conv_dw_taps,
                &block.conv_bn_scale,
                &block.conv_bn_shift,
                r,
                row,
            );
            self.q_d.put(pw2, row, r, d, 0);
        }
    }
}

impl CpuModel {
    /// Only compatible int8 decoder blocks with a row-matvec output embedding
    /// can share one worker session.
    fn persistent_dec_blocks(&self, c: &DecConfig) -> Option<Vec<DecQBlock<'_>>> {
        if self.dec_blocks.is_empty()
            || c.d == 0
            || c.ffn == 0
            || c.heads == 0
            || c.kv_heads == 0
            || c.head_dim == 0
            || c.vocab == 0
            || !c.heads.is_multiple_of(c.kv_heads)
            || c.d != c.heads * c.head_dim
            || !self.embed.supports_matvec_rows()
        {
            return None;
        }
        self.dec_blocks
            .iter()
            .map(|b| DecQBlock::of(b, c))
            .collect()
    }

    /// Runs the single-token autoregressive decoder loop inside one
    /// `team::persistent_run` session on the already-active `OneCache` team,
    /// reading the cached `HeadCache` cross K/V produced during prompt prefill.
    #[allow(clippy::too_many_arguments)]
    fn decode_persistent(
        &self,
        blocks: &[DecQBlock<'_>],
        cross: &[HeadCache],
        frames: usize,
        first_tok: usize,
        start_pos: usize,
        cache: &mut [HeadCache],
        c: &DecConfig,
        options: &Options,
    ) -> Vec<usize> {
        if options.cancelled() || first_tok == c.eos || start_pos >= c.max_length {
            return Vec::new();
        }
        let (d, ff, heads, kv_heads, hd) = (c.d, c.ffn, c.heads, c.kv_heads, c.head_dim);
        let qkv_stride = heads * hd + 2 * kv_heads * hd;

        let (mut min_d_group, mut min_ff_group) = (d, ff);
        for q in blocks {
            for layer in [q.self_qkv, q.self_out, q.cross_q, q.cross_out, q.ff_gate_up] {
                min_d_group = min_d_group.min(layer.spec.group);
            }
            min_ff_group = min_ff_group.min(q.ff_down.spec.group);
        }

        let mut x = vec![0.0f32; d];
        let mut norm_buf = vec![0.0f32; d];
        let mut qkv_buf = vec![0.0f32; qkv_stride];
        let mut q_cross_buf = vec![0.0f32; d];
        let mut att_buf = vec![0.0f32; d];
        let mut q_d = Quantized::workspace(1, d, d / min_d_group);
        let mut q_ff = Quantized::workspace(1, ff, ff / min_ff_group);
        let mut partials = vec![
            BestTok {
                val: f32::NEG_INFINITY,
                id: 0,
            };
            team::threads().max(1)
        ];
        // ctrl: [done, pos]
        let mut ctrl = [0usize, start_pos];
        let out_tokens = parking_lot::Mutex::new(vec![first_tok]);

        // Pre-embed `first_tok` and quantize layer 0 input before entering the session.
        self.embed.row(first_tok, &mut x);
        let run = DecRun {
            c,
            frames,
            qkv_stride,
            x: team::SendPtr::new(&mut x),
            norm: team::SendPtr::new(&mut norm_buf),
            qkv: team::SendPtr::new(&mut qkv_buf),
            q_cross: team::SendPtr::new(&mut q_cross_buf),
            att: team::SendPtr::new(&mut att_buf),
            q_d: q_d.slab(),
            q_ff: q_ff.slab(),
            cache: team::SendPtr::new(cache),
            cross,
            partials: team::SendPtr::new(&mut partials),
            ctrl: team::SendPtr::new(&mut ctrl),
        };
        // SAFETY: exclusive ownership before `persistent_run`.
        unsafe { run.norm_quant(&self.dec_blocks[0].norm_self, blocks[0].self_qkv.spec) };

        team::persistent_step(&self.dec_pace, |w| {
            let rank = w.rank();
            let active = w.count();
            let mut tile_a = [0.0f32; MAX_GROUP];
            let mut tile_b = [0.0f32; MAX_GROUP];
            let mut lm_tile = [0.0f32; 64];
            macro_rules! barrier {
                () => {
                    if !w.barrier() {
                        return;
                    }
                };
            }

            loop {
                // SAFETY: `ctrl` was written by rank 0 before the barrier.
                let (done, pos) = unsafe {
                    let s = run.ctrl.slice(0, 2);
                    (s[0] != 0, s[1])
                };
                if done {
                    break;
                }

                for (l, (block, q)) in self.dec_blocks.iter().zip(blocks).enumerate() {
                    // SAFETY: all participants execute phases in lockstep between barriers.
                    unsafe {
                        run.q_matvec(w, q.self_qkv, run.qkv, qkv_stride);
                        barrier!();
                        if rank == 0 {
                            run.qk_norm_rope_append(block, &self.dec_rotary, l, pos);
                        }
                        barrier!();
                        run.self_attn_quant(w, l, q.self_out.spec);
                        barrier!();
                        let q_self = run.q_d.view(1, d, q.self_out.spec.group);
                        run.q_residual(w, q.self_out, q_self);
                        barrier!();

                        if rank == 0 {
                            run.norm_quant(&block.norm_cross, q.cross_q.spec);
                        }
                        barrier!();
                        run.q_matvec(w, q.cross_q, run.q_cross, d);
                        barrier!();
                        run.cross_attn_quant(w, block, l, q.cross_out.spec);
                        barrier!();
                        let q_cross = run.q_d.view(1, d, q.cross_out.spec.group);
                        run.q_residual(w, q.cross_out, q_cross);
                        barrier!();

                        if rank == 0 {
                            run.norm_quant(&block.norm_ff, q.ff_gate_up.spec);
                        }
                        barrier!();
                        run.swiglu_quant(
                            w,
                            q.ff_gate_up,
                            q.ff_down.spec,
                            (&mut tile_a, &mut tile_b),
                        );
                        barrier!();
                        let q_ff_view = run.q_ff.view(1, ff, q.ff_down.spec.group);
                        run.q_residual(w, q.ff_down, q_ff_view);
                        barrier!();

                        if rank == 0 {
                            if let Some((next_b, next_q)) =
                                self.dec_blocks.get(l + 1).zip(blocks.get(l + 1))
                            {
                                run.norm_quant(&next_b.norm_self, next_q.self_qkv.spec);
                            } else {
                                self.dec_final_norm
                                    .apply_row(run.x.slice(0, d), run.norm.slice_mut(0, d));
                            }
                        }
                        barrier!();
                    }
                }

                // The vector kernels take 8 rows at a time.
                let blocks_8 = w.range(c.vocab.div_ceil(8));
                let lm_rows = (8 * blocks_8.start).min(c.vocab)..(8 * blocks_8.end).min(c.vocab);
                // SAFETY: `norm` is read-only after the last layer's barrier; each worker writes `partials[rank]`.
                unsafe { run.lm_head_argmax(w, &self.embed, lm_rows, &mut lm_tile) };
                barrier!();

                if rank == 0 {
                    // SAFETY: rank 0 alone mutates `ctrl`, `x`, `norm`, and `q_d` between barriers.
                    unsafe {
                        let mut best = BestTok {
                            val: f32::NEG_INFINITY,
                            id: 0,
                        };
                        for &p in run.partials.slice(0, active) {
                            if p.val > best.val || (p.val == best.val && p.id < best.id) {
                                best = p;
                            }
                        }
                        let next_pos = pos + 1;
                        let s = run.ctrl.slice_mut(0, 2);
                        if options.cancelled() {
                            out_tokens.lock().clear();
                            s[0] = 1;
                        } else if best.id == c.eos || next_pos >= c.max_length {
                            s[0] = 1;
                        } else {
                            out_tokens.lock().push(best.id);
                            s[1] = next_pos;
                            self.embed.row(best.id, run.x.slice_mut(0, d));
                            run.norm_quant(&self.dec_blocks[0].norm_self, blocks[0].self_qkv.spec);
                        }
                    }
                    w.end_step();
                }
                barrier!();
            }
        });

        out_tokens.into_inner()
    }

    /// Only compatible int8 blocks can share one worker session. Keep this
    /// choice independent of load because the two attention paths round differently.
    fn persistent_blocks(&self, c: &EncConfig) -> Option<Vec<QBlock<'_>>> {
        if self.enc_blocks.is_empty() {
            return None;
        }
        self.enc_blocks.iter().map(|b| QBlock::of(b, c)).collect()
    }

    /// Run all encoder blocks in one worker session. Each tile writes the
    /// quantized input to the next product or adds directly to the residual.
    /// Attention sums in a different order than `EncBlock::forward`.
    fn encode_persistent(
        &self,
        blocks: &[QBlock<'_>],
        x: &mut Buf,
        (t_full, t_valid): (usize, usize),
        c: &EncConfig,
        options: &Options,
    ) {
        let (d, ff, half) = (c.d, c.ffn, c.head_dim / 2);

        // The rotary table, once for all blocks.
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

        let (mut min_d_group, mut min_ff_group, mut max_pw1_unit) = (d, ff, 1);
        for q in blocks {
            for layer in [
                q.ff1_gate_up,
                q.qkv,
                q.attn_out,
                q.pw1,
                q.pw2,
                q.ff2_gate_up,
            ] {
                min_d_group = min_d_group.min(layer.spec.group);
            }
            for layer in [q.ff1_down, q.ff2_down] {
                min_ff_group = min_ff_group.min(layer.spec.group);
            }
            max_pw1_unit = max_pw1_unit.max(q.pw1.w.unit_rows());
        }

        // One set of buffers for all blocks.
        let mut q_or_gated = Buf::scratch(t_full * d);
        let mut k_by_head = Buf::scratch(t_valid * d);
        let mut v_by_head = Buf::scratch(t_valid * d);
        let mut q_d = Quantized::workspace(t_full, d, d / min_d_group);
        let mut q_ff = Quantized::workspace(t_full, ff, ff / min_ff_group);
        let homes = team::Homes::new();
        let run = Run {
            c,
            t_full,
            t_valid,
            x: team::SendPtr::new(x),
            q_or_gated: team::SendPtr::new(&mut q_or_gated),
            k: team::SendPtr::new(&mut k_by_head),
            v: team::SendPtr::new(&mut v_by_head),
            q_d: q_d.slab(),
            q_ff: q_ff.slab(),
            rope_sin: &rope_sin,
            rope_cos: &rope_cos,
        };

        team::persistent_run(|w| {
            ENC_TILE_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let need = d + 2 * STRIP * MAX_GROUP + 2 * STRIP * max_pw1_unit;
                if scratch.len() < need {
                    scratch.resize(need, 0.0);
                }
                let (row, rest) = scratch.split_at_mut(d);
                let (gate, rest) = rest.split_at_mut(STRIP * MAX_GROUP);
                let (up, rest) = rest.split_at_mut(STRIP * MAX_GROUP);
                let (a, b) = rest.split_at_mut(STRIP * max_pw1_unit);
                macro_rules! barrier {
                    () => {
                        if !w.barrier() {
                            return;
                        }
                    };
                }
                let phase = std::cell::Cell::new(0);
                for (block, q) in self.enc_blocks.iter().zip(blocks) {
                    let work = || homes.phase(w, &phase);
                    let d_rows = |layer: QLayer<'_>| {
                        // SAFETY: the phase that reads the view comes after the barrier
                        // that ends the phase which wrote `q_d`.
                        unsafe { run.q_d.view(t_full, d, layer.spec.group) }
                    };
                    let ff_rows = |layer: QLayer<'_>| {
                        // SAFETY: as for `d_rows`, for `q_ff`.
                        unsafe { run.q_ff.view(t_full, ff, layer.spec.group) }
                    };
                    // SAFETY: every participant runs these phases in this order with a
                    // barrier after each (see `Run`), and the buffers outlive the run.
                    unsafe {
                        // x += ffn_scale * FFN1(norm_ff1(x))
                        run.norm_quant(w, &block.norm_ff1, q.ff1_gate_up.spec, row);
                        if w.rank() == 0 && options.cancelled() {
                            w.abort();
                        }
                        barrier!();
                        run.swiglu_quant(
                            work(),
                            q.ff1_gate_up,
                            q.ff1_down.spec,
                            (&mut *gate, &mut *up),
                        );
                        barrier!();
                        run.add_product(work(), q.ff1_down, ff_rows(q.ff1_down), c.ffn_scale);
                        barrier!();

                        // x += Attention(norm_attn(x))
                        run.norm_quant(w, &block.norm_attn, q.qkv.spec, row);
                        barrier!();
                        run.qkv_by_head(work(), q.qkv);
                        barrier!();
                        run.qk_norm_rope(w, block);
                        barrier!();
                        run.attention_quant(work(), q.attn_out.spec);
                        barrier!();
                        run.add_product(work(), q.attn_out, d_rows(q.attn_out), 1.0);
                        barrier!();

                        // x += Conv(norm_conv(x))
                        run.norm_quant(w, &block.norm_conv, q.pw1.spec, row);
                        barrier!();
                        run.glu(work(), q.pw1, (&mut *a, &mut *b));
                        barrier!();
                        run.conv_quant(w, block, q.pw2.spec, row);
                        barrier!();
                        run.add_product(work(), q.pw2, d_rows(q.pw2), 1.0);
                        barrier!();

                        // x += ffn_scale * FFN2(norm_ff2(x))
                        run.norm_quant(w, &block.norm_ff2, q.ff2_gate_up.spec, row);
                        barrier!();
                        run.swiglu_quant(
                            work(),
                            q.ff2_gate_up,
                            q.ff2_down.spec,
                            (&mut *gate, &mut *up),
                        );
                        barrier!();
                        run.add_product(work(), q.ff2_down, ff_rows(q.ff2_down), c.ffn_scale);
                        barrier!();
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
            let spec = c.gpu_spec();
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
            let spec = c.gpu_spec();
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
        #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
        let wgpu = if device == Device::Gpu && !crate::gpu::is_cuda_active() {
            let wt = files.tensors(precision, Device::Cpu)?;
            let spec = c.gpu_spec();
            match crate::gpu::cohere_v2::CohereV2Wgpu::load(&wt, spec) {
                Ok(engine) => Some(engine),
                Err(err) => {
                    crate::log(&format!(
                        "wgpu Cohere V2 unavailable ({err}); using fallback backend"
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
        let load_cpu_now = cuda.is_none() && wgpu.is_none();
        #[cfg(all(
            feature = "gpu",
            not(target_vendor = "apple"),
            not(all(target_pointer_width = "64", any(windows, unix)))
        ))]
        let load_cpu_now = wgpu.is_none();
        #[cfg(not(feature = "gpu"))]
        let load_cpu_now = true;
        let cpu = match load_cpu_now {
            true => OnCpu::ready(CpuModel::load(files, &c, precision, device)?),
            #[cfg(feature = "gpu")]
            false => OnCpu::later(files, precision),
            #[cfg(not(feature = "gpu"))]
            false => unreachable!("only a GPU engine leaves the CPU weights out"),
        };
        Ok(Self {
            config: c,
            frontend,
            tokenizer,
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
            #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
            wgpu,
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
        let seconds = |n: usize| (n as f64 / sr) as f32;
        let cap = self.batch_capacity().max(1);
        let speech: Vec<(usize, usize, &[f32])> = spans
            .into_iter()
            .map(|(start, end)| (start, end, &samples[start..end]))
            .filter(|(_, _, piece)| has_speech(piece))
            .collect();
        let waves: Vec<&[(usize, usize, &[f32])]> = speech.chunks(cap).collect();
        let nested = crate::cpu::turn::parts(
            waves.len(),
            cap == 1,
            || options.cancelled(),
            |wave_idx| {
                let wave = waves[wave_idx];
                let pieces: Vec<&[f32]> = wave.iter().map(|&(_, _, p)| p).collect();
                let texts = self.transcribe_pieces(&pieces, options);
                wave.iter()
                    .zip(texts)
                    .filter(|(_, text)| !text.is_empty())
                    .map(|(&(start, end, _), text)| Segment {
                        start: seconds(start),
                        end: seconds(end),
                        text,
                    })
                    .collect::<Vec<_>>()
            },
        );
        if options.cancelled() {
            return Vec::new();
        }
        nested.into_iter().flatten().collect()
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

#[cfg(all(test, feature = "gpu", not(target_vendor = "apple")))]
mod tests {
    use super::*;
    use crate::models::tiny::{Agreement, Folder, Tiny};

    const VOCAB: usize = 300;

    fn tiny() -> (Folder, Json) {
        let (mels, ch, d, ff, kernel) = (80, 32, 256, 512, 9);
        let (dec, dec_ff, hd) = (128, 256, 64);
        let mut m = Tiny::new();
        let layer = |m: &mut Tiny, name: String, out: usize, input: usize, bias: bool| {
            m.random(format!("{name}.weight"), &[out, input], 0.2);
            if bias {
                m.random(format!("{name}.bias"), &[out], 0.1);
            }
        };
        let norm = |m: &mut Tiny, name: String, len: usize| {
            m.random(format!("{name}.weight"), &[len], 0.3);
            m.last().iter_mut().for_each(|w| *w += 1.0);
        };
        for i in [0, 2, 5] {
            let conv = format!("enc.pre_encode.conv.{i}");
            m.random(format!("{conv}.weight"), &[ch, 1, 3, 3], 0.5);
            m.random(format!("{conv}.bias"), &[ch], 0.1);
        }
        layer(&mut m, "enc.pre_encode.conv.3".into(), ch, ch, true);
        layer(&mut m, "enc.pre_encode.conv.6".into(), ch, ch, true);
        layer(&mut m, "enc.pre_encode.out".into(), d, ch * mels / 8, true);
        for i in 0..2 {
            let p = format!("enc.blocks.{i}");
            for (name, len) in [
                ("norm_ff1", d),
                ("norm_attn", d),
                ("norm_conv", d),
                ("norm_ff2", d),
                ("attn.q_norm", d / 2),
                ("attn.k_norm", d / 2),
            ] {
                norm(&mut m, format!("{p}.{name}"), len);
            }
            for (name, out, input) in [
                ("ff1.gate_proj", ff, d),
                ("ff1.up_proj", ff, d),
                ("ff1.down_proj", d, ff),
                ("ff2.gate_proj", ff, d),
                ("ff2.up_proj", ff, d),
                ("ff2.down_proj", d, ff),
                ("attn.linear_q", d, d),
                ("attn.linear_k", d, d),
                ("attn.linear_v", d, d),
                ("attn.linear_out", d, d),
                ("conv.pointwise1", 2 * d, d),
                ("conv.pointwise2", d, d),
            ] {
                layer(&mut m, format!("{p}.{name}"), out, input, false);
            }
            m.random(format!("{p}.conv.depthwise.weight"), &[d, 1, kernel], 0.5);
            for (stat, value) in [
                ("weight", 1.0),
                ("bias", 0.0),
                ("running_mean", 0.0),
                ("running_var", 1.0),
            ] {
                m.same(format!("{p}.conv.bn.{stat}"), d, value);
            }
        }
        norm(&mut m, "enc.final_norm".into(), d);
        layer(&mut m, "enc_dec_proj".into(), dec, d, true);
        m.random("dec.embed.token.weight", &[VOCAB, dec], 0.5);
        for i in 0..2 {
            let p = format!("dec.blocks.{i}");
            for (name, len) in [
                ("norm_self", dec),
                ("norm_cross", dec),
                ("norm_ff", dec),
                ("self_attn.q_norm", hd),
                ("self_attn.k_norm", hd),
                ("cross_attn.q_norm", hd),
                ("cross_attn.k_norm", hd),
            ] {
                norm(&mut m, format!("{p}.{name}"), len);
            }
            for (name, out, input) in [
                ("self_attn.q", dec, dec),
                ("self_attn.k", hd, dec),
                ("self_attn.v", hd, dec),
                ("self_attn.out", dec, dec),
                ("cross_attn.q", dec, dec),
                ("cross_attn.k", dec, dec),
                ("cross_attn.v", dec, dec),
                ("cross_attn.out", dec, dec),
                ("ffn.gate_proj", dec_ff, dec),
                ("ffn.up_proj", dec_ff, dec),
                ("ffn.down_proj", dec, dec_ff),
            ] {
                layer(&mut m, format!("{p}.{name}"), out, input, false);
            }
        }
        norm(&mut m, "dec.final_norm".into(), dec);
        let dir = m.write("cohere_v2");
        // Each token is a word: its number.
        let vocab: Vec<_> = (0..VOCAB).map(|id| (format!("\u{2581}{id}"), 0)).collect();
        let tokenizer = serde_json::json!({ "model": { "vocab": vocab } });
        std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        let config = serde_json::json!({
            "eos_token_id": 7,
            "max_length": 90,
            "encoder_config": {
                "num_mel_bins": mels, "hidden_size": d, "num_hidden_layers": 2,
                "num_attention_heads": 2, "head_dim": d / 2, "intermediate_size": ff,
                "conv_kernel_size": kernel, "subsampling_channels": ch,
                "subsampling_factor": 8,
            },
            "decoder_config": {
                "hidden_size": dec, "num_hidden_layers": 2, "num_attention_heads": 2,
                "num_key_value_heads": 1, "head_dim": hd, "intermediate_size": dec_ff,
                "vocab_size": VOCAB,
            },
            "prompt": {
                "prefix_token_ids": [1, 2], "default_style_token_id": 3,
                "languages": ["en", "de"], "language_token_ids": [4, 5],
                "auto_language_token_id": 6,
            },
        });
        (dir, Json::parse(&config.to_string()).unwrap())
    }

    /// Every shader of the engine for Vulkan and DirectX 12, and every kernel
    /// of that for CUDA.
    #[test]
    fn the_gpu_engines_give_the_text_of_the_cpu() {
        let _lock = crate::gpu::test_lock();
        if crate::gpu::Gpu::get().is_err() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let (dir, config) = tiny();
        let files = Files::open(&dir).unwrap();
        // Fewer frames than a tile, more than the first buffers hold, and between.
        let lengths = (0..12).map(|i| 3_000 + 4_321 * i).chain([352_123]);
        let sounds: Vec<Vec<f32>> = lengths
            .enumerate()
            .map(|(i, samples)| {
                let mut noise = Tiny::new();
                let tone = 0.07 * (i + 1) as f32;
                (0..samples)
                    .map(|at| 0.2 * noise.next() + 0.3 * (tone * at as f32).sin())
                    .collect()
            })
            .collect();
        // The tokens of each sound.
        let run = |precision, device| -> Vec<Vec<String>> {
            let model = CohereV2::load(&files, &config, precision, device).unwrap();
            let on_gpu = device == Device::Gpu;
            assert_eq!(model.cpu.loaded().is_none(), on_gpu, "{device:?}");
            let texts = sounds.iter().zip(["en", "de"].iter().cycle());
            let texts = texts.map(|(sound, language)| {
                let options = Options {
                    language: Some(language.to_string()),
                    ..Options::default()
                };
                let text = model
                    .transcribe_pieces(&[sound], &options)
                    .pop()
                    .unwrap_or_default();
                text.split(' ').map(String::from).collect()
            });
            let texts = texts.collect();
            assert_eq!(
                model.cpu.loaded().is_none(),
                on_gpu,
                "a call ran on the CPU"
            );
            texts
        };
        let (f16, q8) = (
            run(Precision::F16, Device::Cpu),
            run(Precision::Q8_0, Device::Cpu),
        );
        let different: std::collections::HashSet<_> = f16.iter().collect();
        assert!(different.len() > 6, "the text does not depend on the sound");
        for (precision, cpu, other) in [(Precision::F16, &f16, &q8), (Precision::Q8_0, &q8, &f16)] {
            let mut tokens = Agreement::default();
            for ((got, cpu), other) in run(precision, Device::Gpu).iter().zip(cpu).zip(other) {
                tokens.add(got, cpu, other);
            }
            tokens.check(200, &format!("{precision:?}"));
        }
        assert_eq!(crate::gpu::failures_for_test(), 0);
    }

    #[test]
    fn batched_gpu_windows_match_single_window() {
        let _lock = crate::gpu::test_lock();
        if crate::gpu::Gpu::get().is_err() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let (dir, config) = tiny();
        let files = Files::open(&dir).unwrap();
        let sounds: Vec<Vec<f32>> = [3_000usize, 15_963, 28_926, 46_210]
            .into_iter()
            .enumerate()
            .map(|(i, samples)| {
                let mut noise = Tiny::new();
                let tone = 0.07 * (i + 1) as f32;
                (0..samples)
                    .map(|at| 0.2 * noise.next() + 0.3 * (tone * at as f32).sin())
                    .collect()
            })
            .collect();
        let options = Options {
            language: Some("en".into()),
            ..Options::default()
        };
        let model = CohereV2::load(&files, &config, Precision::Q8_0, Device::Gpu).unwrap();
        assert!(
            model.batch_capacity() >= 2,
            "expected multi-window capacity on GPU, got {}",
            model.batch_capacity()
        );
        let single: Vec<String> = sounds
            .iter()
            .map(|s| {
                model
                    .transcribe_pieces(&[s.as_slice()], &options)
                    .pop()
                    .unwrap_or_default()
            })
            .collect();
        let refs: Vec<&[f32]> = sounds.iter().map(Vec::as_slice).collect();
        let batched = model.transcribe_pieces(&refs, &options);
        assert_eq!(batched, single);
        assert_eq!(crate::gpu::failures_for_test(), 0);
    }
}
