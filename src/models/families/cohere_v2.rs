//! Cohere Transcribe 2 and 2 Nano (`cohere_asr_v2`): a FastConformer encoder
//! with SiLU depthwise-separable subsampling, RMSNorm, SwiGLU feed-forwards,
//! RoPE (halves/NEOX), QK-norm, and a depthwise conv module, paired with a GQA
//! Transformer decoder with QK-norm, RoPE, SwiGLU, and a tied output head.

use crate::audio::mel::MelFrontend;
use crate::config::Json;
use crate::cpu::{activation, buf::Buf, gemm::Dense, team, tensors::Tensors};
use crate::layers::{
    add_into, add_scaled_into, argmax, attention, attention_cache, attention_with, linear, stacked,
    HeadCache, HeadMajor, RmsNorm, Rotary,
};
use crate::models::files::Files;
use crate::models::Family;
use crate::text::sentencepiece::Tokenizer;
use crate::{Device, Options, Precision, Segment};
use std::path::PathBuf;
use std::sync::OnceLock;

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
    cross_k: Dense,
    cross_k_norm: RmsNorm,
    cross_v: Dense,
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
        Ok(Self {
            norm_self: RmsNorm::load(t, &format!("{p}.norm_self"), d, c.rms_eps)?,
            self_qkv: Dense::load(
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
            self_out: linear(t, &format!("{p}.self_attn.out"), d, qd)?,
            norm_cross: RmsNorm::load(t, &format!("{p}.norm_cross"), d, c.rms_eps)?,
            cross_q: linear(t, &format!("{p}.cross_attn.q"), qd, d)?,
            cross_q_norm: RmsNorm::load(t, &format!("{p}.cross_attn.q_norm"), hd, c.rms_eps)?,
            cross_k: linear(t, &format!("{p}.cross_attn.k"), qd, d)?,
            cross_k_norm: RmsNorm::load(t, &format!("{p}.cross_attn.k_norm"), hd, c.rms_eps)?,
            cross_v: linear(t, &format!("{p}.cross_attn.v"), qd, d)?,
            cross_out: linear(t, &format!("{p}.cross_attn.out"), d, qd)?,
            norm_ff: RmsNorm::load(t, &format!("{p}.norm_ff"), d, c.rms_eps)?,
            ff_gate_up: stacked(
                t,
                &[&format!("{p}.ffn.gate_proj"), &format!("{p}.ffn.up_proj")],
                ff,
                d,
            )?,
            ff_down: linear(t, &format!("{p}.ffn.down_proj"), d, ff)?,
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
        let Some(cpu) = self.cpu_model() else {
            return String::new();
        };
        let (mut features, n_valid) = self.frontend.compute(samples);
        if n_valid < 8 {
            return String::new();
        }
        // Match CohereAsrFeatureExtractor: T_mel = n_valid + 1 with trailing zero frame.
        let mels = self.config.enc.mels;
        let t_mel = n_valid + 1;
        features.resize(t_mel * mels, 0.0);

        let (mut x, t_full, t_valid) = cpu.subsampling.forward(&features, t_mel, n_valid, mels);
        if t_valid == 0 {
            return String::new();
        }
        for block in &cpu.enc_blocks {
            if options.cancelled() {
                return String::new();
            }
            block.forward(&mut x, t_full, t_valid, &self.config.enc, &cpu.enc_rotary);
        }
        let valid_x = &x[..t_valid * self.config.enc.d];
        let fin = cpu.enc_final_norm.apply(valid_x);
        drop(x);
        let enc_out = cpu.enc_dec_proj.forward(&fin, t_valid);
        drop(fin);

        let prompt = self.prompt_for(options.language.as_deref());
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
        let cross: Vec<HeadMajor> = cpu
            .dec_blocks
            .iter()
            .map(|b| {
                let mut k = b.cross_k.forward(enc_out, frames);
                apply_head_rms(&mut k, frames, d, 0, heads, hd, &b.cross_k_norm);
                let v = b.cross_v.forward(enc_out, frames);
                HeadMajor::new((&k, d), (&v, d), frames, (hd, heads))
            })
            .collect();

        let mut cache: Vec<HeadCache> = (0..c.layers)
            .map(|_| HeadCache::new(kv_heads, c.max_length, hd))
            .collect();
        let mut logits = self.dec_step(cpu, prompt, 0, &cross, &mut cache);
        let mut out = Vec::new();
        let mut pos = prompt.len();
        while pos < c.max_length {
            if options.cancelled() {
                out.clear();
                break;
            }
            let token = argmax(&logits);
            if token == c.eos {
                break;
            }
            out.push(token);
            logits = self.dec_step(cpu, &[token], pos, &cross, &mut cache);
            pos += 1;
        }
        out
    }

    fn dec_step(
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
            cpu.dec_rotary
                .apply(&mut qkv, (m, qkv_stride), (heads, hd), first);
            cpu.dec_rotary
                .apply(&mut qkv[qd..], (m, qkv_stride), (kv_heads, hd), first);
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

        let last = cpu.dec_final_norm.apply(&x[(m - 1) * d..]);
        cpu.embed.forward(&last, 1)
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
        #[cfg(all(feature = "gpu", target_vendor = "apple"))]
        let load_cpu_now = metal.is_none();
        #[cfg(not(all(feature = "gpu", target_vendor = "apple")))]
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
