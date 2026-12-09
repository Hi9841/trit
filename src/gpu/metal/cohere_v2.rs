//! End-to-end GPU-resident Cohere Transcribe 2 and 2 Nano engine on Metal.
//!
//! Runs the full pipeline on Apple Silicon unified memory using the shared
//! kernels in `src/gpu/metal/shaders/{common,gemm_m4}.metal`:
//! 1. Log-mel spectrogram + per-bin stats (`mel_frames`, `mel_stats`).
//! 2. Channel-last depthwise-separable stride-2 subsampler (`sub_conv0`,
//!    `sub_dw`, fused SiLU + `t_valid` masked pointwise GEMM, reordered `sub.out`).
//! 3. `fp16` matrix-unit Conformer encoder (Metal 4 `mpp::tensor_ops::matmul2d`
//!    on macOS 26+, Metal 3 `simdgroup_half8x8` on macOS 13-15) with `fp32`
//!    residual stream, fused SwiGLU/GLU/residual epilogues, QK-norm + RoPE,
//!    flash attention (`attn_enc`), and BatchNorm-folded `dwconv_silu`.
//! 4. Precomputed cross-attention KV (folding unbiased `enc_dec_proj` directly
//!    into `cross_k` and `cross_v` at load time).
//! 5. Lookahead async autoregressive GPU decoder using native GGML `Q4_0`/`Q8_0`
//!    or on-GPU quantized 4-bit affine / 8-bit row GEMV with fused RMSNorm,
//!    data-race-free single-writer `dec_self_attn_one`, split-KV cross-attention,
//!    and GPU `dec_next` greedy argmax with `DecState::done` early exit.
//!
//! Reads directly from Trit's `Tensors` (HF safetensors or GGUF) without
//! altering files on disk. Modeled on `cohere-metal` (MIT, Bradley Farquharson).

use super::{
    dispatch_tg, pick_tile_m3, pick_tile_m4, profile_enabled, set_buf, set_bytes, DecState, Epi,
    GemmParams, GemvFormat, GemvParams, MetalBuf, MetalGpu, PendingCb, Pipe,
};
use crate::audio::mel::{self, MelFrontend};
use crate::cpu::fgemm;
use crate::cpu::ggml_quants::Q8_0_BYTES;
use crate::cpu::tensors::{f16_to_f32, f32_to_f16, Tensors};
use crate::Options;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::fmt;
use std::time::Instant;

const ALIGN: usize = 256;
const MAX_PROMPT_CHUNK: usize = 8;
const Q4_0_BYTES: usize = 18;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NormParams {
    d: i32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NormRopeParams {
    row_stride: i32,
    q_heads: i32,
    k_heads: i32,
    q_off: i32,
    k_off: i32,
    q_rows: i32,
    k_rows: i32,
    pos0: i32,
    rope: i32,
    eps: f32,
    pad: [i32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnEncParams {
    t_q: i32,
    t_k: i32,
    d: i32,
    qkv_stride: i32,
    k_off: i32,
    v_off: i32,
    pad: [i32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DwConvParams {
    t_full: i32,
    t_valid: i32,
    c: i32,
    ks: i32,
    pad: i32,
    unused: [i32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MelParams {
    samples: i32,
    frames: i32,
    mels: i32,
    pad: i32,
    preemphasis: f32,
    log_guard: f32,
    pad_f: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MelStatsParams {
    frames: i32,
    mels: i32,
    eps: f32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SubConvParams {
    t_in: i32,
    t_in_valid: i32,
    t_out: i32,
    t_out_valid: i32,
    f_in: i32,
    f_out: i32,
    ch: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecEmbedParams {
    m: i32,
    d: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecAttnParams {
    m: i32,
    q_heads: i32,
    kv_heads: i32,
    qkv_stride: i32,
    k_off: i32,
    v_off: i32,
    s: i32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecNextParams {
    v: i32,
    d: i32,
}

/// Configuration passed from `families::cohere_v2`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Spec {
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
    pub(crate) max_audio_clip_s: f64,
}

#[derive(Default)]
struct ArenaBuilder {
    len: usize,
    chunks: Vec<(usize, Vec<u8>)>,
}

impl ArenaBuilder {
    fn reserve(&mut self, len: usize) -> Result<usize, String> {
        let off = align_up(self.len)?;
        self.len = off
            .checked_add(len)
            .ok_or_else(|| format!("CohereV2Metal: arena size overflow at {off} + {len}"))?;
        Ok(off)
    }

    fn push_owned(&mut self, data: Vec<u8>) -> Result<usize, String> {
        let off = self.reserve(data.len())?;
        if !data.is_empty() {
            self.chunks.push((off, data));
        }
        Ok(off)
    }

    fn push_bytes(&mut self, data: &[u8]) -> Result<usize, String> {
        self.push_owned(data.to_vec())
    }

    fn push_f32(&mut self, data: &[f32]) -> Result<usize, String> {
        self.push_bytes(bytemuck::cast_slice(data))
    }

    fn push_f16(&mut self, data: &[u16]) -> Result<usize, String> {
        self.push_bytes(bytemuck::cast_slice(data))
    }

    fn finish(self, gpu: &MetalGpu, is_weight: bool) -> Result<MetalBuf, String> {
        let mut buf = gpu.alloc_shared(self.len, is_weight)?;
        for (off, data) in self.chunks {
            buf.write_bytes(off, &data);
            drop(data);
        }
        Ok(buf)
    }
}

fn checked_prod(factors: &[usize], label: &str) -> Result<usize, String> {
    let mut acc = 1usize;
    for &f in factors {
        acc = acc
            .checked_mul(f)
            .ok_or_else(|| format!("CohereV2Metal: `{label}` size overflows usize"))?;
    }
    Ok(acc)
}

fn align_up(len: usize) -> Result<usize, String> {
    len.checked_add(ALIGN - 1)
        .map(|n| n & !(ALIGN - 1))
        .ok_or_else(|| format!("CohereV2Metal: arena offset overflow aligning {len}"))
}

fn to_i32(val: usize, label: &str) -> Result<i32, String> {
    i32::try_from(val).map_err(|_| format!("CohereV2Metal: `{label}` ({val}) exceeds i32::MAX"))
}

#[derive(Clone, Copy, Debug)]
struct ValidatedDims {
    max_samples: usize,
    max_t_mel: usize,
    max_t_enc: usize,
    sub_final_freq: usize,
    sub_in: usize,
    qd: usize,
    kvd: usize,
    qkv_stride: usize,
    cache_stride: usize,
    cross_stride: usize,
    audio_bytes: usize,
    mel_bytes: usize,
    mel_stats_bytes: usize,
    sub_bytes: usize,
    x_bytes: usize,
    xn_bytes: usize,
    h_bytes: usize,
    qkv_bytes: usize,
    ah_bytes: usize,
    g_bytes: usize,
    g2_bytes: usize,
    enc_bytes: usize,
    enc_proj_bytes: usize,
    cross_kv_bytes: usize,
    xd_bytes: usize,
    dqkv_bytes: usize,
    dah_bytes: usize,
    dq_bytes: usize,
    dh_bytes: usize,
    logits_bytes: usize,
    cache_kv_bytes: usize,
    tokens_bytes: usize,
}

fn validate_spec(spec: Spec) -> Result<ValidatedDims, String> {
    if !spec.max_audio_clip_s.is_finite()
        || spec.max_audio_clip_s <= 0.0
        || spec.max_audio_clip_s > 600.0
    {
        return Err(format!(
            "CohereV2Metal: invalid max_audio_clip_s {}",
            spec.max_audio_clip_s
        ));
    }
    if spec.max_length < 2 || spec.max_length > 65_536 {
        return Err(format!(
            "CohereV2Metal: unsupported max_length {}",
            spec.max_length
        ));
    }
    if spec.enc_layers == 0 || spec.dec_layers == 0 || spec.vocab == 0 {
        return Err("CohereV2Metal: layer counts and vocab must be non-zero".into());
    }
    if spec.sub_stages == 0
        || spec.mels == 0
        || spec.mels > 256
        || spec.sub_channels == 0
        || spec.conv_kernel == 0
        || spec.enc_d == 0
        || spec.enc_hd == 0
        || spec.enc_ffn == 0
        || spec.dec_d == 0
        || spec.dec_ffn == 0
    {
        return Err("CohereV2Metal: unsupported zero or out-of-range dimensions".into());
    }
    if spec.enc_heads == 0 || spec.enc_heads.checked_mul(spec.enc_hd) != Some(spec.enc_d) {
        return Err("CohereV2Metal: invalid encoder head dimensions".into());
    }
    if spec.dec_heads == 0
        || spec.dec_kv_heads == 0
        || !spec.dec_heads.is_multiple_of(spec.dec_kv_heads)
    {
        return Err("CohereV2Metal: invalid decoder head counts".into());
    }
    if !spec.dec_d.is_multiple_of(32) || !spec.dec_ffn.is_multiple_of(32) {
        return Err("CohereV2Metal: dec_d and dec_ffn must be multiples of 32".into());
    }
    let qd = spec
        .dec_heads
        .checked_mul(spec.dec_hd)
        .filter(|&v| v > 0 && v.is_multiple_of(32))
        .ok_or_else(|| "CohereV2Metal: invalid decoder query dimension".to_string())?;
    let kvd = spec
        .dec_kv_heads
        .checked_mul(spec.dec_hd)
        .filter(|&v| v > 0)
        .ok_or_else(|| "CohereV2Metal: invalid decoder kv dimension".to_string())?;

    let base_samples = (spec.max_audio_clip_s.max(1.0) * crate::SAMPLE_RATE as f64).ceil() as usize;
    let max_samples = base_samples
        .checked_add(16_000)
        .ok_or_else(|| "CohereV2Metal: max_samples overflows usize".to_string())?;
    let max_n_valid = max_samples / mel::HOP;
    let max_t_mel = max_n_valid
        .checked_add(1)
        .ok_or_else(|| "CohereV2Metal: max_t_mel overflows usize".to_string())?;
    let mut max_t_enc = max_t_mel;
    let mut sub_final_freq = spec.mels;
    for _ in 0..spec.sub_stages {
        max_t_enc = sub_len(max_t_enc);
        sub_final_freq = sub_len(sub_final_freq);
        if max_t_enc <= 1 && sub_final_freq <= 1 {
            break;
        }
    }
    if max_t_enc == 0 || sub_final_freq == 0 {
        return Err("CohereV2Metal: subsampling collapsed dimension to 0".into());
    }

    let sub_first_elems =
        checked_prod(&[sub_len(max_t_mel), sub_len(spec.mels)], "sub_first_elems")?;
    let sub_in = checked_prod(&[spec.sub_channels, sub_final_freq], "sub_in")?;
    let max_sub_elems = checked_prod(&[sub_first_elems, spec.sub_channels], "max_sub_elems")?;
    let qkv_stride = checked_prod(&[2, kvd], "2*kvd")?
        .checked_add(qd)
        .ok_or_else(|| "CohereV2Metal: `qkv_stride` overflows usize".to_string())?;
    let cache_stride = checked_prod(
        &[spec.dec_kv_heads, spec.max_length, spec.dec_hd, 2],
        "cache_stride",
    )?;
    let cross_stride = checked_prod(&[max_t_enc, 2, qd, 2], "cross_stride")?;

    let _ = to_i32(max_samples, "max_samples")?;
    let _ = to_i32(max_t_mel, "max_t_mel")?;
    let _ = to_i32(max_t_enc, "max_t_enc")?;
    let _ = to_i32(checked_prod(&[3, spec.enc_d], "3*enc_d")?, "3*enc_d")?;
    let _ = to_i32(checked_prod(&[2, qd], "2*qd")?, "2*qd")?;
    let _ = to_i32(qkv_stride, "qkv_stride")?;
    let _ = to_i32(spec.vocab, "vocab")?;
    let _ = to_i32(spec.max_length, "max_length")?;
    let _ = to_i32(spec.enc_ffn, "enc_ffn")?;
    let _ = to_i32(spec.dec_ffn, "dec_ffn")?;
    let _ = to_i32(checked_prod(&[2, spec.dec_ffn], "2*dec_ffn")?, "2*dec_ffn")?;
    let _ = to_i32(sub_first_elems, "sub_first_elems")?;
    let _ = to_i32(sub_in, "sub_in")?;
    let _ = to_i32(spec.conv_kernel, "conv_kernel")?;
    let _ = to_i32(spec.mels, "mels")?;
    let _ = to_i32(
        checked_prod(&[MAX_PROMPT_CHUNK, spec.dec_d], "prompt_chunk*dec_d")?,
        "prompt_chunk*dec_d",
    )?;
    let _ = to_i32(spec.eos, "eos")?;

    let qkv_rows = max_t_enc
        .checked_add(32)
        .ok_or_else(|| "CohereV2Metal: `qkv_rows` overflows usize".to_string())?;
    Ok(ValidatedDims {
        max_samples,
        max_t_mel,
        max_t_enc,
        sub_final_freq,
        sub_in,
        qd,
        kvd,
        qkv_stride,
        cache_stride,
        cross_stride,
        audio_bytes: checked_prod(&[max_samples, 4], "audio")?,
        mel_bytes: checked_prod(&[max_t_mel, spec.mels, 4], "mel")?,
        mel_stats_bytes: checked_prod(&[spec.mels, 8], "mel_stats")?,
        sub_bytes: checked_prod(&[max_sub_elems, 2], "sub")?,
        x_bytes: checked_prod(&[max_t_enc, spec.enc_d, 4], "x")?,
        xn_bytes: checked_prod(&[max_t_enc, spec.enc_d, 2], "xn")?,
        h_bytes: checked_prod(&[max_t_enc, spec.enc_ffn, 2], "h")?,
        qkv_bytes: checked_prod(&[qkv_rows, 3, spec.enc_d, 2], "qkv")?,
        ah_bytes: checked_prod(&[max_t_enc, spec.enc_d, 2], "ah")?,
        g_bytes: checked_prod(&[max_t_enc, spec.enc_d, 2], "g")?,
        g2_bytes: checked_prod(&[max_t_enc, spec.enc_d, 2], "g2")?,
        enc_bytes: checked_prod(&[max_t_enc, spec.enc_d, 2], "enc")?,
        enc_proj_bytes: checked_prod(&[max_t_enc, spec.dec_d, 2], "enc_proj")?,
        cross_kv_bytes: checked_prod(&[spec.dec_layers, cross_stride], "cross_kv")?,
        xd_bytes: checked_prod(&[MAX_PROMPT_CHUNK, spec.dec_d, 4], "xd")?,
        dqkv_bytes: checked_prod(&[MAX_PROMPT_CHUNK, qkv_stride, 2], "dqkv")?,
        dah_bytes: checked_prod(&[MAX_PROMPT_CHUNK, qd, 2], "dah")?,
        dq_bytes: checked_prod(&[MAX_PROMPT_CHUNK, qd, 2], "dq")?,
        dh_bytes: checked_prod(&[MAX_PROMPT_CHUNK, spec.dec_ffn, 2], "dh")?,
        logits_bytes: checked_prod(&[spec.vocab, 4], "logits")?,
        cache_kv_bytes: checked_prod(&[spec.dec_layers, cache_stride], "cache_kv")?,
        tokens_bytes: checked_prod(&[spec.max_length, 4], "tokens")?,
    })
}

#[derive(Clone, Copy)]
struct LinearOff {
    w: usize,
    b: Option<usize>,
}

struct SubStageOff {
    dw_w: usize,
    dw_b: usize,
    pw: LinearOff,
}

struct EncLayerOff {
    norm_ff1: usize,
    ff1_gu: LinearOff,
    ff1_down: LinearOff,
    norm_attn: usize,
    attn_qkv: LinearOff,
    attn_qn: usize,
    attn_kn: usize,
    attn_out: LinearOff,
    norm_conv: usize,
    conv_pw1: LinearOff,
    conv_dw_w: usize,
    conv_dw_b: usize,
    conv_pw2: LinearOff,
    norm_ff2: usize,
    ff2_gu: LinearOff,
    ff2_down: LinearOff,
}

struct DecMat {
    q: usize,
    s: usize,
    bias: Option<usize>,
    rows_per_sg: usize,
    pipe_one: Pipe,
    pipe_multi: Pipe,
}

struct DecLayerOff {
    norm_self: usize,
    self_qkv: DecMat,
    self_qn: usize,
    self_kn: usize,
    self_out: DecMat,
    norm_cross: usize,
    cross_q: DecMat,
    cross_qn: usize,
    cross_kv: LinearOff,
    cross_kn: usize,
    cross_out: DecMat,
    norm_ff: usize,
    ff_gu: DecMat,
    ff_down: DecMat,
    cache_off: usize,
    cross_kv_off: usize,
}

struct Workspace {
    max_samples: usize,
    max_t_mel: usize,
    max_t_enc: usize,
    audio: MetalBuf,
    mel: MetalBuf,
    mel_stats: MetalBuf,
    sub_a: MetalBuf,
    sub_b: MetalBuf,
    x: MetalBuf,
    xn: MetalBuf,
    h: MetalBuf,
    qkv: MetalBuf,
    ah: MetalBuf,
    g: MetalBuf,
    g2: MetalBuf,
    enc: MetalBuf,
    enc_proj: Option<MetalBuf>,
    cross_kv: MetalBuf,
    xd: MetalBuf,
    dqkv: MetalBuf,
    dah: MetalBuf,
    dq: MetalBuf,
    dh: MetalBuf,
    logits: MetalBuf,
    cache_k: MetalBuf,
    cache_v: MetalBuf,
    tokens: MetalBuf,
    state: MetalBuf,
}

struct Pipes {
    mel_frames: Pipe,
    mel_stats: Pipe,
    sub_conv0: Pipe,
    sub_dw: Pipe,
    rmsnorm: Pipe,
    enc_norm_rope: Pipe,
    dec_norm_rope: Pipe,
    attn_enc: Pipe,
    dwconv_silu: Pipe,
    dec_embed: Pipe,
    dec_prep: Pipe,
    dec_self_attn: Pipe,
    dec_self_attn_one: Pipe,
    dec_cross_attn: Pipe,
    dec_next: Pipe,
}

#[derive(Clone, Copy)]
enum DecRole {
    Qkv,
    SelfOut,
    CrossQ,
    CrossOut,
    GateUp,
    Down,
    Head,
}

enum RawDecSource {
    Q4_0 { qs: Vec<u8>, scales: Vec<u16> },
    Q8_0 { codes: Vec<u8>, scales: Vec<u16> },
    F16 { bits: Vec<u16>, target: GemvFormat },
}

/// GPU-resident Cohere Transcribe 2 / 2 Nano Metal engine.
pub(crate) struct CohereV2Metal {
    gpu: &'static MetalGpu,
    spec: Spec,
    weights: MetalBuf,
    packed_dec: MetalBuf,
    mel_filters: usize,
    mel_cos: usize,
    mel_sin: usize,
    enc_cos: usize,
    enc_sin: usize,
    dec_cos: usize,
    dec_sin: usize,
    sub_conv0_w: usize,
    sub_conv0_b: usize,
    sub_stages: Vec<SubStageOff>,
    sub_out: LinearOff,
    sub_final_freq: usize,
    enc_layers: Vec<EncLayerOff>,
    enc_final_norm: usize,
    /// `None` when `enc_dec_proj` was algebraically folded into each `cross_kv`.
    enc_dec_proj: Option<LinearOff>,
    embed_f16: usize,
    dec_layers: Vec<DecLayerOff>,
    dec_final_norm: usize,
    head: DecMat,
    pipes: Pipes,
    work: Mutex<Workspace>,
}

impl fmt::Debug for CohereV2Metal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CohereV2Metal")
            .field("enc_layers", &self.spec.enc_layers)
            .field("enc_d", &self.spec.enc_d)
            .field("dec_layers", &self.spec.dec_layers)
            .field("dec_d", &self.spec.dec_d)
            .field("metal4", &self.gpu.has_metal4())
            .field("folded_bridge", &self.enc_dec_proj.is_none())
            .finish()
    }
}

fn sub_len(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        (n - 1) / 2 + 1
    }
}

fn qk_norm_kernel(hd: usize) -> Result<&'static str, String> {
    match hd {
        64 => Ok("qk_norm_rope64"),
        80 => Ok("qk_norm_rope80"),
        96 => Ok("qk_norm_rope96"),
        128 => Ok("qk_norm_rope128"),
        160 => Ok("qk_norm_rope160"),
        other => Err(format!(
            "Metal qk_norm_rope does not support head_dim {other}"
        )),
    }
}

fn attn_enc_kernel(hd: usize) -> Result<&'static str, String> {
    match hd {
        64 => Ok("attn_enc64"),
        96 => Ok("attn_enc96"),
        128 => Ok("attn_enc128"),
        160 => Ok("attn_enc160"),
        other => Err(format!("Metal attn_enc does not support head_dim {other}")),
    }
}

fn dec_attn_kernels(
    hd: usize,
) -> Result<(&'static str, &'static str, &'static str, &'static str), String> {
    match hd {
        64 => Ok((
            "dec_prep64",
            "dec_self_attn64",
            "dec_self_attn_one64",
            "dec_cross_attn64",
        )),
        96 => Ok((
            "dec_prep96",
            "dec_self_attn96",
            "dec_self_attn_one96",
            "dec_cross_attn96",
        )),
        128 => Ok((
            "dec_prep128",
            "dec_self_attn128",
            "dec_self_attn_one128",
            "dec_cross_attn128",
        )),
        160 => Ok((
            "dec_prep160",
            "dec_self_attn160",
            "dec_self_attn_one160",
            "dec_cross_attn160",
        )),
        other => Err(format!(
            "Metal decoder attention does not support head_dim {other}"
        )),
    }
}

fn reserve_bias(
    t: &Tensors,
    arena: &mut ArenaBuilder,
    parts: &[(&str, usize)],
) -> Result<Option<usize>, String> {
    let mut any = false;
    let mut total = 0usize;
    for &(name, rows) in parts {
        if t.has(&format!("{name}.bias")) {
            any = true;
        }
        total = total
            .checked_add(rows)
            .ok_or_else(|| "CohereV2Metal: bias rows overflow".to_string())?;
    }
    if !any {
        return Ok(None);
    }
    let bytes = checked_prod(&[total, 4], "bias")?;
    Ok(Some(arena.reserve(bytes)?))
}

fn reserve_f16_stacked(
    t: &Tensors,
    arena: &mut ArenaBuilder,
    parts: &[(&str, usize)],
    cols: usize,
) -> Result<LinearOff, String> {
    let mut total_rows = 0usize;
    for &(_, rows) in parts {
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| "CohereV2Metal: stacked rows overflow".to_string())?;
    }
    let bytes = checked_prod(&[total_rows, cols, 2], "f16_stacked")?;
    let w = arena.reserve(bytes)?;
    let b = reserve_bias(t, arena, parts)?;
    Ok(LinearOff { w, b })
}

fn write_slice(dst: &mut [u8], base: usize, off: usize, src: &[u8]) {
    let rel = off - base;
    dst[rel..rel + src.len()].copy_from_slice(src);
}

fn write_f32_slice(dst: &mut [u8], base: usize, off: usize, src: &[f32]) {
    write_slice(dst, base, off, bytemuck::cast_slice(src));
}

fn fill_tensor_f16_bytes(
    t: &Tensors,
    key: &str,
    count: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    let expect_bytes = checked_prod(&[count, 2], key)?;
    if dst.len() != expect_bytes {
        return Err(format!(
            "CohereV2Metal: `{key}` dst len {} != {expect_bytes}",
            dst.len()
        ));
    }
    if t.dtype_of(key) == Some("Q8_0") && count.is_multiple_of(32) {
        let raw = t.raw_bytes(key)?;
        let expect = (count / 32) * Q8_0_BYTES;
        if raw.len() != expect {
            return Err(format!(
                "tensor {key} has {} bytes, expected {expect}",
                raw.len()
            ));
        }
        for (blk, out_blk) in raw
            .as_chunks::<Q8_0_BYTES>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<64>().0)
        {
            let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for (i, &code) in blk[2..34].iter().enumerate() {
                let bits = f32_to_f16(scale * f32::from(code as i8));
                let [lo, hi] = bits.to_le_bytes();
                out_blk[i * 2] = lo;
                out_blk[i * 2 + 1] = hi;
            }
        }
        return Ok(());
    }
    let bits = t.f16_bits(key, count)?;
    dst.copy_from_slice(bytemuck::cast_slice(&bits));
    Ok(())
}

fn fill_f16_stacked(
    t: &Tensors,
    dst: &mut [u8],
    base: usize,
    lin: LinearOff,
    parts: &[(&str, usize)],
    cols: usize,
) -> Result<(), String> {
    let mut w_off = lin.w;
    for &(name, rows) in parts {
        let count = checked_prod(&[rows, cols], name)?;
        let bytes_len = checked_prod(&[count, 2], name)?;
        let rel = w_off - base;
        fill_tensor_f16_bytes(
            t,
            &format!("{name}.weight"),
            count,
            &mut dst[rel..rel + bytes_len],
        )?;
        w_off += bytes_len;
    }
    if let Some(mut b_off) = lin.b {
        for &(name, rows) in parts {
            let key = format!("{name}.bias");
            if t.has(&key) {
                let b = t.f32_len(&key, rows)?;
                let bytes: &[u8] = bytemuck::cast_slice(&b);
                write_slice(dst, base, b_off, bytes);
                b_off += bytes.len();
            } else {
                let bytes = rows * 4;
                let rel = b_off - base;
                dst[rel..rel + bytes].fill(0);
                b_off += bytes;
            }
        }
    }
    Ok(())
}

fn fill_enc_layer(
    t: &Tensors,
    spec: Spec,
    idx: usize,
    base: usize,
    off: &EncLayerOff,
    dst: &mut [u8],
) -> Result<(), String> {
    let p = format!("enc.blocks.{idx}");
    let (d, ff, hd, kc) = (spec.enc_d, spec.enc_ffn, spec.enc_hd, spec.conv_kernel);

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
    let mut folded_w = vec![0.0f32; d * kc];
    let mut folded_b = vec![0.0f32; d];
    for c in 0..d {
        let sc = bn_w[c] / (bn_rv[c] + spec.conv_bn_eps).sqrt();
        folded_b[c] = bn_b[c] + (dw_b[c] - bn_rm[c]) * sc;
        for k in 0..kc {
            folded_w[c * kc + k] = dw_w[c * kc + k] * sc;
        }
    }
    write_f32_slice(dst, base, off.conv_dw_w, &folded_w);
    write_f32_slice(dst, base, off.conv_dw_b, &folded_b);
    drop((dw_w, dw_b, bn_w, bn_b, bn_rm, bn_rv, folded_w, folded_b));

    write_f32_slice(
        dst,
        base,
        off.norm_ff1,
        &t.f32_len(&format!("{p}.norm_ff1.weight"), d)?,
    );
    fill_f16_stacked(
        t,
        dst,
        base,
        off.ff1_gu,
        &[
            (&format!("{p}.ff1.gate_proj"), ff),
            (&format!("{p}.ff1.up_proj"), ff),
        ],
        d,
    )?;
    fill_f16_stacked(
        t,
        dst,
        base,
        off.ff1_down,
        &[(&format!("{p}.ff1.down_proj"), d)],
        ff,
    )?;

    write_f32_slice(
        dst,
        base,
        off.norm_attn,
        &t.f32_len(&format!("{p}.norm_attn.weight"), d)?,
    );
    fill_f16_stacked(
        t,
        dst,
        base,
        off.attn_qkv,
        &[
            (&format!("{p}.attn.linear_q"), d),
            (&format!("{p}.attn.linear_k"), d),
            (&format!("{p}.attn.linear_v"), d),
        ],
        d,
    )?;
    write_f32_slice(
        dst,
        base,
        off.attn_qn,
        &t.f32_len(&format!("{p}.attn.q_norm.weight"), hd)?,
    );
    write_f32_slice(
        dst,
        base,
        off.attn_kn,
        &t.f32_len(&format!("{p}.attn.k_norm.weight"), hd)?,
    );
    fill_f16_stacked(
        t,
        dst,
        base,
        off.attn_out,
        &[(&format!("{p}.attn.linear_out"), d)],
        d,
    )?;

    write_f32_slice(
        dst,
        base,
        off.norm_conv,
        &t.f32_len(&format!("{p}.norm_conv.weight"), d)?,
    );
    fill_f16_stacked(
        t,
        dst,
        base,
        off.conv_pw1,
        &[(&format!("{p}.conv.pointwise1"), 2 * d)],
        d,
    )?;
    fill_f16_stacked(
        t,
        dst,
        base,
        off.conv_pw2,
        &[(&format!("{p}.conv.pointwise2"), d)],
        d,
    )?;

    write_f32_slice(
        dst,
        base,
        off.norm_ff2,
        &t.f32_len(&format!("{p}.norm_ff2.weight"), d)?,
    );
    fill_f16_stacked(
        t,
        dst,
        base,
        off.ff2_gu,
        &[
            (&format!("{p}.ff2.gate_proj"), ff),
            (&format!("{p}.ff2.up_proj"), ff),
        ],
        d,
    )?;
    fill_f16_stacked(
        t,
        dst,
        base,
        off.ff2_down,
        &[(&format!("{p}.ff2.down_proj"), d)],
        ff,
    )?;

    Ok(())
}

fn fill_encoder_layers_parallel(
    t: &Tensors,
    spec: Spec,
    weights_len: usize,
    enc_region: &mut [u8],
    enc_spans: &[(usize, usize)],
    enc_layers: &[EncLayerOff],
) -> Result<(), String> {
    struct EncLayerWork<'a> {
        idx: usize,
        base: usize,
        off: &'a EncLayerOff,
        dst: &'a mut [u8],
    }

    let mut work_items = Vec::with_capacity(enc_layers.len());
    let mut rest = enc_region;
    for (idx, (&(base, layer_len), off)) in enc_spans.iter().zip(enc_layers).enumerate() {
        let (head, tail) = rest.split_at_mut(layer_len);
        work_items.push(EncLayerWork {
            idx,
            base,
            off,
            dst: head,
        });
        rest = tail;
    }
    work_items.reverse();
    let queue = Mutex::new(work_items);
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    let cap = if cfg!(target_os = "ios") {
        2
    } else if weights_len >= (1usize << 30) {
        4
    } else {
        8
    };
    let workers = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(cap)
        .min(enc_layers.len())
        .max(1);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                if first_err.lock().is_some() {
                    break;
                }
                let Some(item) = queue.lock().pop() else {
                    break;
                };
                if let Err(err) = fill_enc_layer(t, spec, item.idx, item.base, item.off, item.dst) {
                    let mut guard = first_err.lock();
                    if guard.is_none() {
                        *guard = Some(err);
                    }
                    break;
                }
            });
        }
    });
    if let Some(err) = first_err.into_inner() {
        return Err(err);
    }
    Ok(())
}

fn load_bias(
    t: &Tensors,
    arena: &mut ArenaBuilder,
    parts: &[(&str, usize)],
) -> Result<Option<usize>, String> {
    let mut any = false;
    let mut total = 0usize;
    for &(_, rows) in parts {
        total = total
            .checked_add(rows)
            .ok_or_else(|| "CohereV2Metal: bias rows overflow".to_string())?;
    }
    let mut out = Vec::with_capacity(total);
    for &(name, rows) in parts {
        let key = format!("{name}.bias");
        if t.has(&key) {
            out.extend(t.f32_len(&key, rows)?);
            any = true;
        } else {
            out.extend(std::iter::repeat_n(0.0f32, rows));
        }
    }
    any.then(|| arena.push_f32(&out)).transpose()
}

fn load_f16_stacked(
    t: &Tensors,
    arena: &mut ArenaBuilder,
    parts: &[(&str, usize)],
    cols: usize,
) -> Result<LinearOff, String> {
    let mut total_rows = 0usize;
    for &(_, rows) in parts {
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| "CohereV2Metal: stacked rows overflow".to_string())?;
    }
    let total = total_rows
        .checked_mul(cols)
        .ok_or_else(|| format!("Metal weight {total_rows}x{cols} overflows"))?;
    let total_bytes = checked_prod(&[total, 2], "f16_stacked")?;
    let mut bytes = vec![0u8; total_bytes];
    let mut pos = 0usize;
    for &(name, rows) in parts {
        let count = checked_prod(&[rows, cols], name)?;
        let len = checked_prod(&[count, 2], name)?;
        fill_tensor_f16_bytes(
            t,
            &format!("{name}.weight"),
            count,
            &mut bytes[pos..pos + len],
        )?;
        pos += len;
    }
    let w = arena.push_owned(bytes)?;
    let b = load_bias(t, arena, parts)?;
    Ok(LinearOff { w, b })
}

fn load_dec_source(
    t: &Tensors,
    parts: &[(&str, usize)],
    cols: usize,
    forced: Option<GemvFormat>,
) -> Result<RawDecSource, String> {
    let mut total_rows = 0usize;
    for &(_, rows) in parts {
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| "Metal decoder weight rows overflow".to_string())?;
    }
    let total = total_rows
        .checked_mul(cols)
        .ok_or_else(|| format!("Metal decoder weight {total_rows}x{cols} overflows"))?;
    let all_q4_0 = cols.is_multiple_of(32)
        && parts
            .iter()
            .all(|(name, _)| t.dtype_of(&format!("{name}.weight")) == Some("Q4_0"));
    let all_q8_0 = cols.is_multiple_of(32)
        && parts
            .iter()
            .all(|(name, _)| t.dtype_of(&format!("{name}.weight")) == Some("Q8_0"));

    if forced.is_none() && all_q4_0 {
        let groups = total / 32;
        let mut qs = Vec::with_capacity(groups * 16);
        let mut scales = Vec::with_capacity(groups);
        for &(name, rows) in parts {
            let key = format!("{name}.weight");
            let raw = t.raw_bytes(&key)?;
            let expect = (rows * cols / 32) * Q4_0_BYTES;
            if raw.len() != expect {
                return Err(format!(
                    "tensor {key} has {} bytes, expected {expect}",
                    raw.len()
                ));
            }
            for blk in raw.as_chunks::<Q4_0_BYTES>().0 {
                scales.push(u16::from_le_bytes([blk[0], blk[1]]));
                qs.extend_from_slice(&blk[2..18]);
            }
        }
        return Ok(RawDecSource::Q4_0 { qs, scales });
    }
    if !matches!(forced, Some(GemvFormat::Q4Affine)) && all_q8_0 {
        let groups = total / 32;
        let mut codes = Vec::with_capacity(total);
        let mut scales = Vec::with_capacity(groups);
        for &(name, rows) in parts {
            let key = format!("{name}.weight");
            let raw = t.raw_bytes(&key)?;
            let expect = (rows * cols / 32) * Q8_0_BYTES;
            if raw.len() != expect {
                return Err(format!(
                    "tensor {key} has {} bytes, expected {expect}",
                    raw.len()
                ));
            }
            for blk in raw.as_chunks::<Q8_0_BYTES>().0 {
                scales.push(u16::from_le_bytes([blk[0], blk[1]]));
                codes.extend_from_slice(&blk[2..34]);
            }
        }
        return Ok(RawDecSource::Q8_0 { codes, scales });
    }
    let mut bits = Vec::with_capacity(total);
    for &(name, rows) in parts {
        bits.extend(t.f16_bits(&format!("{name}.weight"), rows * cols)?);
    }
    let target = forced.unwrap_or(GemvFormat::Q8Row);
    Ok(RawDecSource::F16 { bits, target })
}

fn dec_role_spec(role: DecRole) -> (Epi, bool) {
    match role {
        DecRole::Qkv | DecRole::CrossQ => (Epi::Store, true),
        DecRole::SelfOut | DecRole::CrossOut | DecRole::Down => (Epi::Residual, false),
        DecRole::GateUp => (Epi::SwiGlu, true),
        DecRole::Head => (Epi::Float, true),
    }
}

fn pick_gemv_rows(role: DecRole, fmt: GemvFormat) -> usize {
    if fmt.is_4bit() {
        match role {
            DecRole::Head => 2,
            _ => 1,
        }
    } else {
        match role {
            DecRole::GateUp => 2,
            _ => 4,
        }
    }
}

fn gemv_kernel_name(fmt: GemvFormat, rows: usize) -> &'static str {
    match (fmt, rows) {
        (GemvFormat::Q4Affine, 1) => "gemv_q4_affine_r1",
        (GemvFormat::Q4Affine, 2) => "gemv_q4_affine_r2",
        (GemvFormat::Q4Affine, 4) => "gemv_q4_affine_r4",
        (GemvFormat::Q4Affine, _) => "gemv_q4_affine_r8",
        (GemvFormat::Q4_0, 1) => "gemv_q4_0_r1",
        (GemvFormat::Q4_0, 2) => "gemv_q4_0_r2",
        (GemvFormat::Q4_0, 4) => "gemv_q4_0_r4",
        (GemvFormat::Q4_0, _) => "gemv_q4_0_r8",
        (GemvFormat::Q8_0, 1) => "gemv_q8_0_r1",
        (GemvFormat::Q8_0, 2) => "gemv_q8_0_r2",
        (GemvFormat::Q8_0, 4) => "gemv_q8_0_r4",
        (GemvFormat::Q8_0, _) => "gemv_q8_0_r8",
        (GemvFormat::Q8Row, 1) => "gemv_q8_row_r1",
        (GemvFormat::Q8Row, 2) => "gemv_q8_row_r2",
        (GemvFormat::Q8Row, 4) => "gemv_q8_row_r4",
        (GemvFormat::Q8Row, _) => "gemv_q8_row_r8",
    }
}

fn gemv_multi_kernel_name(fmt: GemvFormat) -> &'static str {
    match fmt {
        GemvFormat::Q4Affine => "gemv_q4_affine_r1_rows",
        GemvFormat::Q4_0 => "gemv_q4_0_r1_rows",
        GemvFormat::Q8_0 => "gemv_q8_0_r1_rows",
        GemvFormat::Q8Row => "gemv_q8_row_r1_rows",
    }
}

/// Computes `(cos, sin)` tables matching `crate::layers::Rotary::halves` in `f32`.
fn rope_tables(positions: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| theta.powf(-((2 * i) as f32) / head_dim as f32))
        .collect();
    let mut cos_t = vec![0.0f32; positions * half];
    let mut sin_t = vec![0.0f32; positions * half];
    for p in 0..positions {
        let pos = p as f32;
        for i in 0..half {
            let (s, c) = (pos * inv_freq[i]).sin_cos();
            cos_t[p * half + i] = c;
            sin_t[p * half + i] = s;
        }
    }
    (cos_t, sin_t)
}

/// Folds `W_cross [out, dec_d] @ W_bridge [dec_d, enc_d] -> [out, enc_d]` as `f16` bits.
fn fold_projection(
    w_cross: &[f32],
    w_bridge: &[f32],
    out: usize,
    dec_d: usize,
    enc_d: usize,
) -> Vec<u16> {
    // Transpose `w_bridge` from [dec_d, enc_d] to [enc_d, dec_d] so `matmul_then`
    // computes `w_cross * w_bridge_t^T = w_cross @ w_bridge` in one parallel pass.
    let mut bridge_t = vec![0.0f32; enc_d * dec_d];
    for r in 0..dec_d {
        let row = &w_bridge[r * enc_d..(r + 1) * enc_d];
        for c in 0..enc_d {
            bridge_t[c * dec_d + r] = row[c];
        }
    }
    let prod = fgemm::matmul_then(w_cross, out, dec_d, &bridge_t, enc_d, None, false);
    prod.iter().copied().map(f32_to_f16).collect()
}

struct PendingQuant {
    src_off: usize,
    q_off: usize,
    s_off: usize,
    rows: usize,
    cols: usize,
    fmt: GemvFormat,
}

#[allow(clippy::too_many_arguments)]
fn register_dec_mat(
    gpu: &MetalGpu,
    dec_arena: &mut ArenaBuilder,
    stage_f16: &mut ArenaBuilder,
    pending: &mut Vec<PendingQuant>,
    src: RawDecSource,
    rows: usize,
    cols: usize,
    role: DecRole,
    bias: Option<usize>,
) -> Result<DecMat, String> {
    let total = checked_prod(&[rows, cols], "dec_mat")?;
    let (fmt, q_off, s_off) = match src {
        RawDecSource::Q4_0 { qs, scales } => (
            GemvFormat::Q4_0,
            dec_arena.push_owned(qs)?,
            dec_arena.push_f16(&scales)?,
        ),
        RawDecSource::Q8_0 { codes, scales } => (
            GemvFormat::Q8_0,
            dec_arena.push_owned(codes)?,
            dec_arena.push_f16(&scales)?,
        ),
        RawDecSource::F16 { bits, target } => {
            let src_off = stage_f16.push_f16(&bits)?;
            drop(bits);
            let (q_len, s_len) = match target {
                GemvFormat::Q4Affine => {
                    let g = total / 32;
                    (total / 2, checked_prod(&[g, 4], "q4_scales")?)
                }
                GemvFormat::Q8Row => (total, checked_prod(&[rows, 4], "q8_scales")?),
                _ => unreachable!(),
            };
            let q_off = dec_arena.reserve(q_len)?;
            let s_off = dec_arena.reserve(s_len)?;
            pending.push(PendingQuant {
                src_off,
                q_off,
                s_off,
                rows,
                cols,
                fmt: target,
            });
            (target, q_off, s_off)
        }
    };
    let (epi, norm) = dec_role_spec(role);
    let rows_per_sg = pick_gemv_rows(role, fmt);
    let ints = [(0usize, epi as i32)];
    let bools = [(1usize, bias.is_some()), (2usize, true), (4usize, norm)];
    let pipe_one = gpu.pipeline(gemv_kernel_name(fmt, rows_per_sg), &ints, &bools)?;
    let pipe_multi = gpu.pipeline(gemv_multi_kernel_name(fmt), &ints, &bools)?;
    Ok(DecMat {
        q: q_off,
        s: s_off,
        bias,
        rows_per_sg,
        pipe_one,
        pipe_multi,
    })
}

impl CohereV2Metal {
    pub(crate) fn load(t: &Tensors, frontend: &MelFrontend, spec: Spec) -> Result<Self, String> {
        let dims = validate_spec(spec)?;
        let gpu = MetalGpu::get()?;
        let enc_nr_name = qk_norm_kernel(spec.enc_hd)?;
        let dec_nr_name = qk_norm_kernel(spec.dec_hd)?;
        let attn_enc_name = attn_enc_kernel(spec.enc_hd)?;
        let (prep_name, self_name, self_one_name, cross_name) = dec_attn_kernels(spec.dec_hd)?;

        let forced_dec = match std::env::var("TRIT_METAL_DECODER").as_deref() {
            Ok("q4") => Some(GemvFormat::Q4Affine),
            Ok("q8") => Some(GemvFormat::Q8Row),
            _ => None,
        };

        let mut arena = ArenaBuilder::default();

        // 1. Mel DFT tables matching `MelFrontend`.
        let mel_filters = {
            let dense_filters = frontend.dense_filters();
            arena.push_f32(&dense_filters)?
        };
        let (mel_cos, mel_sin) = {
            let win = frontend.hann_window();
            let nb = mel::N_FFT / 2 + 1;
            let left = (mel::N_FFT - mel::WIN_LENGTH) / 2;
            let mut cos_t = vec![0.0f32; mel::WIN_LENGTH * nb];
            let mut sin_t = vec![0.0f32; mel::WIN_LENGTH * nb];
            for i in 0..mel::WIN_LENGTH {
                let wv = win[left + i];
                for k in 0..nb {
                    let a = 2.0 * std::f64::consts::PI * (k as f64) * ((i + left) as f64)
                        / mel::N_FFT as f64;
                    cos_t[i * nb + k] = (wv * a.cos()) as f32;
                    sin_t[i * nb + k] = (wv * a.sin()) as f32;
                }
            }
            (arena.push_f32(&cos_t)?, arena.push_f32(&sin_t)?)
        };

        // 2. Rotary position tables.
        let (ec, es) = rope_tables(dims.max_t_enc + 8, spec.enc_hd, spec.enc_rope_theta);
        let enc_cos = arena.push_f32(&ec)?;
        let enc_sin = arena.push_f32(&es)?;
        drop((ec, es));
        let (dc, ds) = rope_tables(spec.max_length + 8, spec.dec_hd, spec.dec_rope_theta);
        let dec_cos = arena.push_f32(&dc)?;
        let dec_sin = arena.push_f32(&ds)?;
        drop((dc, ds));

        // 3. Subsampler (channel-last layout; `sub.out` columns reordered (ch, f) -> (f, ch)).
        let ch = spec.sub_channels;
        let conv_w_len = checked_prod(&[ch, 9], "sub_conv_w")?;
        let sub_conv0_w =
            arena.push_f32(&t.f32_len("enc.pre_encode.conv.0.weight", conv_w_len)?)?;
        let sub_conv0_b = arena.push_f32(&t.f32_len("enc.pre_encode.conv.0.bias", ch)?)?;
        let mut sub_stages = Vec::with_capacity((spec.sub_stages - 1).min(32));
        for s in 0..spec.sub_stages - 1 {
            let idw = 3 * (s + 1) - 1;
            let ipw = 3 * (s + 1);
            let dw_w = arena
                .push_f32(&t.f32_len(&format!("enc.pre_encode.conv.{idw}.weight"), conv_w_len)?)?;
            let dw_b =
                arena.push_f32(&t.f32_len(&format!("enc.pre_encode.conv.{idw}.bias"), ch)?)?;
            let pw = load_f16_stacked(
                t,
                &mut arena,
                &[(&format!("enc.pre_encode.conv.{ipw}"), ch)],
                ch,
            )?;
            sub_stages.push(SubStageOff { dw_w, dw_b, pw });
        }
        let sub_final_freq = dims.sub_final_freq;
        let sub_in = dims.sub_in;
        let sub_out_elems = checked_prod(&[spec.enc_d, sub_in], "enc.pre_encode.out")?;
        let sub_out_w = {
            let raw_sub_out = t.f16_bits("enc.pre_encode.out.weight", sub_out_elems)?;
            let mut reordered = vec![0u16; sub_out_elems];
            for r in 0..spec.enc_d {
                let src = &raw_sub_out[r * sub_in..(r + 1) * sub_in];
                let dst = &mut reordered[r * sub_in..(r + 1) * sub_in];
                for f in 0..sub_final_freq {
                    for c in 0..ch {
                        dst[f * ch + c] = src[c * sub_final_freq + f];
                    }
                }
            }
            drop(raw_sub_out);
            arena.push_f16(&reordered)?
        };
        let sub_out = LinearOff {
            w: sub_out_w,
            b: load_bias(t, &mut arena, &[("enc.pre_encode.out", spec.enc_d)])?,
        };

        // 4. Reserve encoder layer spans in `arena` (filled in parallel straight into `weights`).
        let (d, ff, hd, kc) = (spec.enc_d, spec.enc_ffn, spec.enc_hd, spec.conv_kernel);
        let norm_d_bytes = checked_prod(&[d, 4], "enc_norm_d")?;
        let norm_hd_bytes = checked_prod(&[hd, 4], "enc_norm_hd")?;
        let dw_w_bytes = checked_prod(&[d, kc, 4], "enc_dw_w")?;
        let enc_region_start = arena.reserve(0)?;
        let mut enc_spans = Vec::with_capacity(spec.enc_layers);
        let mut enc_layers = Vec::with_capacity(spec.enc_layers);
        for i in 0..spec.enc_layers {
            let p = format!("enc.blocks.{i}");
            let base = arena.reserve(0)?;
            let layer = EncLayerOff {
                norm_ff1: arena.reserve(norm_d_bytes)?,
                ff1_gu: reserve_f16_stacked(
                    t,
                    &mut arena,
                    &[
                        (&format!("{p}.ff1.gate_proj"), ff),
                        (&format!("{p}.ff1.up_proj"), ff),
                    ],
                    d,
                )?,
                ff1_down: reserve_f16_stacked(
                    t,
                    &mut arena,
                    &[(&format!("{p}.ff1.down_proj"), d)],
                    ff,
                )?,
                norm_attn: arena.reserve(norm_d_bytes)?,
                attn_qkv: reserve_f16_stacked(
                    t,
                    &mut arena,
                    &[
                        (&format!("{p}.attn.linear_q"), d),
                        (&format!("{p}.attn.linear_k"), d),
                        (&format!("{p}.attn.linear_v"), d),
                    ],
                    d,
                )?,
                attn_qn: arena.reserve(norm_hd_bytes)?,
                attn_kn: arena.reserve(norm_hd_bytes)?,
                attn_out: reserve_f16_stacked(
                    t,
                    &mut arena,
                    &[(&format!("{p}.attn.linear_out"), d)],
                    d,
                )?,
                norm_conv: arena.reserve(norm_d_bytes)?,
                conv_pw1: reserve_f16_stacked(
                    t,
                    &mut arena,
                    &[(&format!("{p}.conv.pointwise1"), 2 * d)],
                    d,
                )?,
                conv_dw_w: arena.reserve(dw_w_bytes)?,
                conv_dw_b: arena.reserve(norm_d_bytes)?,
                conv_pw2: reserve_f16_stacked(
                    t,
                    &mut arena,
                    &[(&format!("{p}.conv.pointwise2"), d)],
                    d,
                )?,
                norm_ff2: arena.reserve(norm_d_bytes)?,
                ff2_gu: reserve_f16_stacked(
                    t,
                    &mut arena,
                    &[
                        (&format!("{p}.ff2.gate_proj"), ff),
                        (&format!("{p}.ff2.up_proj"), ff),
                    ],
                    d,
                )?,
                ff2_down: reserve_f16_stacked(
                    t,
                    &mut arena,
                    &[(&format!("{p}.ff2.down_proj"), d)],
                    ff,
                )?,
            };
            let end = arena.reserve(0)?;
            enc_spans.push((base, end - base));
            enc_layers.push(layer);
        }
        let enc_region_end = arena.reserve(0)?;
        let enc_final_norm = arena.push_f32(&t.f32_len("enc.final_norm.weight", d)?)?;

        // 5. Fold `enc_dec_proj` into cross-attention K/V when all three are unbiased.
        let can_fold_bridge = !t.has("enc_dec_proj.bias")
            && (0..spec.dec_layers).all(|i| {
                !t.has(&format!("dec.blocks.{i}.cross_attn.k.bias"))
                    && !t.has(&format!("dec.blocks.{i}.cross_attn.v.bias"))
            });
        let (bridge_f32, enc_dec_proj) = if can_fold_bridge {
            let bridge_elems = checked_prod(&[spec.dec_d, d], "enc_dec_proj")?;
            (Some(t.f32_len("enc_dec_proj.weight", bridge_elems)?), None)
        } else {
            (
                None,
                Some(load_f16_stacked(
                    t,
                    &mut arena,
                    &[("enc_dec_proj", spec.dec_d)],
                    d,
                )?),
            )
        };

        // 6. Decoder layers + embedding (fp16 lookup table) + packed quantized decoder arena.
        let dec_final_norm = arena.push_f32(&t.f32_len("dec.final_norm.weight", spec.dec_d)?)?;

        let mut dec_arena = ArenaBuilder::default();
        let mut stage_f16 = ArenaBuilder::default();
        let mut pending: Vec<PendingQuant> = Vec::new();

        let (dd, dff, dhd) = (spec.dec_d, spec.dec_ffn, spec.dec_hd);
        let qd = dims.qd;
        let kvd = dims.kvd;
        let cross_kv_elems = checked_prod(&[qd, dd], "cross_attn.kv")?;
        let mut dec_layers = Vec::with_capacity(spec.dec_layers);
        for i in 0..spec.dec_layers {
            let p = format!("dec.blocks.{i}");
            let norm_self = arena.push_f32(&t.f32_len(&format!("{p}.norm_self.weight"), dd)?)?;
            let qkv_parts = [
                (format!("{p}.self_attn.q"), qd),
                (format!("{p}.self_attn.k"), kvd),
                (format!("{p}.self_attn.v"), kvd),
            ];
            let qkv_refs: Vec<(&str, usize)> =
                qkv_parts.iter().map(|(s, r)| (s.as_str(), *r)).collect();
            let qkv_b = load_bias(t, &mut arena, &qkv_refs)?;
            let qkv_src = load_dec_source(t, &qkv_refs, dd, forced_dec)?;
            let self_qkv = register_dec_mat(
                gpu,
                &mut dec_arena,
                &mut stage_f16,
                &mut pending,
                qkv_src,
                dims.qkv_stride,
                dd,
                DecRole::Qkv,
                qkv_b,
            )?;
            let self_qn =
                arena.push_f32(&t.f32_len(&format!("{p}.self_attn.q_norm.weight"), dhd)?)?;
            let self_kn =
                arena.push_f32(&t.f32_len(&format!("{p}.self_attn.k_norm.weight"), dhd)?)?;
            let so_name = format!("{p}.self_attn.out");
            let so_b = load_bias(t, &mut arena, &[(&so_name, dd)])?;
            let so_src = load_dec_source(t, &[(&so_name, dd)], qd, forced_dec)?;
            let self_out = register_dec_mat(
                gpu,
                &mut dec_arena,
                &mut stage_f16,
                &mut pending,
                so_src,
                dd,
                qd,
                DecRole::SelfOut,
                so_b,
            )?;

            let norm_cross = arena.push_f32(&t.f32_len(&format!("{p}.norm_cross.weight"), dd)?)?;
            let cq_name = format!("{p}.cross_attn.q");
            let cq_b = load_bias(t, &mut arena, &[(&cq_name, qd)])?;
            let cq_src = load_dec_source(t, &[(&cq_name, qd)], dd, forced_dec)?;
            let cross_q = register_dec_mat(
                gpu,
                &mut dec_arena,
                &mut stage_f16,
                &mut pending,
                cq_src,
                qd,
                dd,
                DecRole::CrossQ,
                cq_b,
            )?;
            let cross_qn =
                arena.push_f32(&t.f32_len(&format!("{p}.cross_attn.q_norm.weight"), dhd)?)?;
            let cross_kn =
                arena.push_f32(&t.f32_len(&format!("{p}.cross_attn.k_norm.weight"), dhd)?)?;
            let cross_kv = if let Some(bridge) = bridge_f32.as_deref() {
                let wk = t.f32_len(&format!("{p}.cross_attn.k.weight"), cross_kv_elems)?;
                let mut folded = fold_projection(&wk, bridge, qd, dd, d);
                drop(wk);
                let wv = t.f32_len(&format!("{p}.cross_attn.v.weight"), cross_kv_elems)?;
                folded.extend(fold_projection(&wv, bridge, qd, dd, d));
                drop(wv);
                let w = arena.push_f16(&folded)?;
                drop(folded);
                LinearOff { w, b: None }
            } else {
                load_f16_stacked(
                    t,
                    &mut arena,
                    &[
                        (&format!("{p}.cross_attn.k"), qd),
                        (&format!("{p}.cross_attn.v"), qd),
                    ],
                    dd,
                )?
            };
            let co_name = format!("{p}.cross_attn.out");
            let co_b = load_bias(t, &mut arena, &[(&co_name, dd)])?;
            let co_src = load_dec_source(t, &[(&co_name, dd)], qd, forced_dec)?;
            let cross_out = register_dec_mat(
                gpu,
                &mut dec_arena,
                &mut stage_f16,
                &mut pending,
                co_src,
                dd,
                qd,
                DecRole::CrossOut,
                co_b,
            )?;

            let norm_ff = arena.push_f32(&t.f32_len(&format!("{p}.norm_ff.weight"), dd)?)?;
            let g_name = format!("{p}.ffn.gate_proj");
            let u_name = format!("{p}.ffn.up_proj");
            let gu_refs = [(g_name.as_str(), dff), (u_name.as_str(), dff)];
            let gu_b = load_bias(t, &mut arena, &gu_refs)?;
            let gu_src = load_dec_source(t, &gu_refs, dd, forced_dec)?;
            let ff_gu = register_dec_mat(
                gpu,
                &mut dec_arena,
                &mut stage_f16,
                &mut pending,
                gu_src,
                2 * dff,
                dd,
                DecRole::GateUp,
                gu_b,
            )?;
            let fd_name = format!("{p}.ffn.down_proj");
            let fd_b = load_bias(t, &mut arena, &[(&fd_name, dd)])?;
            let fd_src = load_dec_source(t, &[(&fd_name, dd)], dff, forced_dec)?;
            let ff_down = register_dec_mat(
                gpu,
                &mut dec_arena,
                &mut stage_f16,
                &mut pending,
                fd_src,
                dd,
                dff,
                DecRole::Down,
                fd_b,
            )?;

            dec_layers.push(DecLayerOff {
                norm_self,
                self_qkv,
                self_qn,
                self_kn,
                self_out,
                norm_cross,
                cross_q,
                cross_qn,
                cross_kv,
                cross_kn,
                cross_out,
                norm_ff,
                ff_gu,
                ff_down,
                cache_off: i * dims.cache_stride,
                cross_kv_off: i * dims.cross_stride,
            });
        }
        drop(bridge_f32);

        let embed_elems = checked_prod(&[spec.vocab, dd], "dec.embed.token")?;
        let head_key = "dec.embed.token.weight";
        let head_native_q4 = forced_dec.is_none() && t.dtype_of(head_key) == Some("Q4_0");
        let head_native_q8 = !matches!(forced_dec, Some(GemvFormat::Q4Affine))
            && t.dtype_of(head_key) == Some("Q8_0");
        let (embed_f16, head_src) = if head_native_q4 || head_native_q8 {
            let mut embed_bytes = vec![0u8; checked_prod(&[embed_elems, 2], "dec.embed.token")?];
            fill_tensor_f16_bytes(t, head_key, embed_elems, &mut embed_bytes)?;
            let embed_f16 = arena.push_owned(embed_bytes)?;
            let head_src = load_dec_source(t, &[("dec.embed.token", spec.vocab)], dd, forced_dec)?;
            (embed_f16, head_src)
        } else {
            let embed_bits = t.f16_bits(head_key, embed_elems)?;
            let embed_f16 = arena.push_f16(&embed_bits)?;
            let head_src = RawDecSource::F16 {
                bits: embed_bits,
                target: forced_dec.unwrap_or(GemvFormat::Q8Row),
            };
            (embed_f16, head_src)
        };
        let head = register_dec_mat(
            gpu,
            &mut dec_arena,
            &mut stage_f16,
            &mut pending,
            head_src,
            spec.vocab,
            dd,
            DecRole::Head,
            None,
        )?;

        let mut weights = arena.finish(gpu, true)?;
        let weights_len = weights.len();
        fill_encoder_layers_parallel(
            t,
            spec,
            weights_len,
            &mut weights.as_mut_slice()[enc_region_start..enc_region_end],
            &enc_spans,
            &enc_layers,
        )?;
        let packed_dec = dec_arena.finish(gpu, true)?;

        // Run any on-GPU load-time decoder quantization (for fp16/bf16/f32 checkpoints).
        if !pending.is_empty() {
            let staging = stage_f16.finish(gpu, false)?;
            let q4_pipe = gpu.pipeline("quantize_rows_q4_affine", &[], &[])?;
            let q8_pipe = gpu.pipeline("quantize_rows_q8_row", &[], &[])?;
            let cb = gpu.command_buffer()?;
            let enc = MetalGpu::compute_encoder(&cb)?;
            for job in &pending {
                set_buf(&enc, &staging, job.src_off, 0);
                set_buf(&enc, &packed_dec, job.q_off, 1);
                set_buf(&enc, &packed_dec, job.s_off, 2);
                match job.fmt {
                    GemvFormat::Q4Affine => {
                        let nk = [
                            to_i32(job.rows, "quant_rows")?,
                            to_i32(job.cols, "quant_cols")?,
                        ];
                        set_bytes(&enc, &nk, 3);
                        enc.setComputePipelineState(&q4_pipe);
                        let g = job.cols / 32;
                        dispatch_tg(&enc, (g.div_ceil(32), job.rows.div_ceil(8), 1), (32, 8, 1));
                    }
                    GemvFormat::Q8Row => {
                        let k = to_i32(job.cols, "quant_cols")?;
                        set_bytes(&enc, &k, 3);
                        enc.setComputePipelineState(&q8_pipe);
                        dispatch_tg(&enc, (job.rows, 1, 1), (256, 1, 1));
                    }
                    _ => unreachable!(),
                }
            }
            enc.finish();
            let _ = MetalGpu::commit(cb).wait()?;
            drop(staging);
        }

        let pipes = Pipes {
            mel_frames: gpu.pipeline("mel_frames", &[], &[])?,
            mel_stats: gpu.pipeline("mel_stats", &[], &[])?,
            sub_conv0: gpu.pipeline("sub_conv0", &[], &[])?,
            sub_dw: gpu.pipeline("sub_dw", &[], &[])?,
            rmsnorm: gpu.pipeline("rmsnorm_rows", &[], &[])?,
            enc_norm_rope: gpu.pipeline(enc_nr_name, &[], &[])?,
            dec_norm_rope: gpu.pipeline(dec_nr_name, &[], &[])?,
            attn_enc: gpu.pipeline(attn_enc_name, &[], &[])?,
            dwconv_silu: gpu.pipeline("dwconv_silu", &[], &[])?,
            dec_embed: gpu.pipeline("dec_embed", &[], &[])?,
            dec_prep: gpu.pipeline(prep_name, &[], &[])?,
            dec_self_attn: gpu.pipeline(self_name, &[], &[])?,
            dec_self_attn_one: gpu.pipeline(self_one_name, &[], &[])?,
            dec_cross_attn: gpu.pipeline(cross_name, &[], &[])?,
            dec_next: gpu.pipeline("dec_next", &[], &[])?,
        };
        for (label, pipe) in [
            (self_name, &pipes.dec_self_attn),
            (self_one_name, &pipes.dec_self_attn_one),
            (cross_name, &pipes.dec_cross_attn),
            ("dec_next", &pipes.dec_next),
        ] {
            let limit = pipe.maxTotalThreadsPerThreadgroup();
            if limit < 1024 {
                return Err(format!(
                    "Metal kernel `{label}` allows at most {limit} threads/threadgroup (need 1024)"
                ));
            }
        }

        // Pre-warm encoder GEMM pipelines up front using the checkpoint's actual bias flags.
        let sub_pw_bias = sub_stages.first().is_some_and(|st| st.pw.b.is_some());
        let bridge_bias = enc_dec_proj.map(|p| p.b.is_some());
        warm_encoder_gemms(
            gpu,
            spec,
            sub_in,
            sub_pw_bias,
            sub_out.b.is_some(),
            enc_layers.first(),
            bridge_bias,
        )?;

        let work = Workspace {
            max_samples: dims.max_samples,
            max_t_mel: dims.max_t_mel,
            max_t_enc: dims.max_t_enc,
            audio: gpu.alloc_shared(dims.audio_bytes, false)?,
            mel: gpu.alloc_shared(dims.mel_bytes, false)?,
            mel_stats: gpu.alloc_shared(dims.mel_stats_bytes, false)?,
            sub_a: gpu.alloc_shared(dims.sub_bytes, false)?,
            sub_b: gpu.alloc_shared(dims.sub_bytes, false)?,
            x: gpu.alloc_shared(dims.x_bytes, false)?,
            xn: gpu.alloc_shared(dims.xn_bytes, false)?,
            h: gpu.alloc_shared(dims.h_bytes, false)?,
            // +32 padding rows so `attn_enc` tail `simdgroup_load` stays strictly in bounds.
            qkv: gpu.alloc_shared(dims.qkv_bytes, false)?,
            ah: gpu.alloc_shared(dims.ah_bytes, false)?,
            g: gpu.alloc_shared(dims.g_bytes, false)?,
            g2: gpu.alloc_shared(dims.g2_bytes, false)?,
            enc: gpu.alloc_shared(dims.enc_bytes, false)?,
            enc_proj: (!can_fold_bridge)
                .then(|| gpu.alloc_shared(dims.enc_proj_bytes, false))
                .transpose()?,
            cross_kv: gpu.alloc_shared(dims.cross_kv_bytes, false)?,
            xd: gpu.alloc_shared(dims.xd_bytes, false)?,
            dqkv: gpu.alloc_shared(dims.dqkv_bytes, false)?,
            dah: gpu.alloc_shared(dims.dah_bytes, false)?,
            dq: gpu.alloc_shared(dims.dq_bytes, false)?,
            dh: gpu.alloc_shared(dims.dh_bytes, false)?,
            logits: gpu.alloc_shared(dims.logits_bytes, false)?,
            cache_k: gpu.alloc_shared(dims.cache_kv_bytes, false)?,
            cache_v: gpu.alloc_shared(dims.cache_kv_bytes, false)?,
            tokens: gpu.alloc_shared(dims.tokens_bytes, false)?,
            state: gpu.alloc_shared(std::mem::size_of::<DecState>(), false)?,
        };

        Ok(Self {
            gpu,
            spec,
            weights,
            packed_dec,
            mel_filters,
            mel_cos,
            mel_sin,
            enc_cos,
            enc_sin,
            dec_cos,
            dec_sin,
            sub_conv0_w,
            sub_conv0_b,
            sub_stages,
            sub_out,
            sub_final_freq,
            enc_layers,
            enc_final_norm,
            enc_dec_proj,
            embed_f16,
            dec_layers,
            dec_final_norm,
            head,
            pipes,
            work: Mutex::new(work),
        })
    }

    /// Transcribes one audio chunk on the Metal GPU, returning generated token IDs.
    pub(crate) fn decode_piece(
        &self,
        samples: &[f32],
        prompt: &[usize],
        options: &Options,
    ) -> Result<Vec<usize>, String> {
        self.gpu.check_alive()?;
        let n_valid = samples.len() / mel::HOP;
        if n_valid < 8 || prompt.is_empty() {
            return Ok(Vec::new());
        }
        if prompt.len() >= self.spec.max_length {
            return Ok(Vec::new());
        }
        if prompt.iter().any(|&id| id >= self.spec.vocab) {
            return Err("CohereV2Metal: prompt token id out of range".into());
        }
        let t_mel = n_valid + 1;
        let mut work = self.work.lock();
        if samples.len() > work.max_samples || t_mel > work.max_t_mel {
            return Err(format!(
                "CohereV2Metal: clip of {} samples exceeds workspace capacity {}",
                samples.len(),
                work.max_samples
            ));
        }
        work.audio.write_pod(0, samples);

        let prompt_i32: Vec<i32> = prompt.iter().map(|&id| id as i32).collect();
        work.tokens.write_pod(0, &prompt_i32);

        let wall0 = Instant::now();
        let cb_enc = self.gpu.command_buffer()?;
        let enc = MetalGpu::compute_encoder(&cb_enc)?;
        let t_valid = self.encode_encoder(&enc, &work, samples.len(), t_mel, n_valid)?;
        if t_valid == 0 {
            enc.finish();
            return Ok(Vec::new());
        }

        // Prefill prompt in chunks of up to MAX_PROMPT_CHUNK (single chunk for standard prompts).
        let first_chunk = prompt.len().min(MAX_PROMPT_CHUNK);
        let init_state = DecState {
            pos: (first_chunk - 1) as i32,
            done: 0,
            prompt_len: prompt.len() as i32,
            max_len: self.spec.max_length as i32,
            eos: self.spec.eos as i32,
            pad: [0; 3],
        };
        work.state.write_pod(0, &[init_state]);
        self.encode_embed(&enc, &work, first_chunk);

        if prompt.len() > MAX_PROMPT_CHUNK {
            // Run prefix chunks synchronously before lookahead decoding.
            self.encode_prefill_only(&enc, &work, t_valid, first_chunk);
            enc.finish();
            let enc_gpu_s = MetalGpu::commit(cb_enc).wait()?;
            let mut offset = first_chunk;
            while offset + MAX_PROMPT_CHUNK < prompt.len() {
                if options.cancelled() {
                    return Ok(Vec::new());
                }
                let chunk = MAX_PROMPT_CHUNK;
                let st = DecState {
                    pos: (offset + chunk - 1) as i32,
                    ..init_state
                };
                work.state.write_pod(0, &[st]);
                let cb_p = self.gpu.command_buffer()?;
                let ep = MetalGpu::compute_encoder(&cb_p)?;
                self.encode_embed(&ep, &work, chunk);
                self.encode_prefill_only(&ep, &work, t_valid, chunk);
                ep.finish();
                let _ = MetalGpu::commit(cb_p).wait()?;
                offset += chunk;
            }
            if options.cancelled() {
                return Ok(Vec::new());
            }
            let rem = prompt.len() - offset;
            let st = DecState {
                pos: (prompt.len() - 1) as i32,
                ..init_state
            };
            work.state.write_pod(0, &[st]);
            let cb_tail = self.gpu.command_buffer()?;
            let et = MetalGpu::compute_encoder(&cb_tail)?;
            self.encode_embed(&et, &work, rem);
            et.finish();
            return self.run_lookahead(
                &work,
                MetalGpu::commit(cb_tail),
                t_valid,
                rem,
                samples.len(),
                prompt.len(),
                Some(enc_gpu_s),
                options,
                wall0,
            );
        }

        enc.finish();
        self.run_lookahead(
            &work,
            MetalGpu::commit(cb_enc),
            t_valid,
            first_chunk,
            samples.len(),
            prompt.len(),
            None,
            options,
            wall0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_lookahead(
        &self,
        work: &Workspace,
        first_cb: PendingCb,
        t_valid: usize,
        first_rows: usize,
        samples_len: usize,
        prompt_len: usize,
        prior_enc_gpu_s: Option<f64>,
        options: &Options,
        wall0: Instant,
    ) -> Result<Vec<usize>, String> {
        let max_steps = self.spec.max_length - prompt_len;
        let audio_s = samples_len as f64 / crate::SAMPLE_RATE as f64;
        let estimate = (1 + (audio_s * 5.0) as usize + 4).min(max_steps);
        let mut encoded = 0usize;
        let mut inflight: VecDeque<PendingCb> = VecDeque::new();
        inflight.push_back(first_cb);
        let mut enc_gpu_s = prior_enc_gpu_s.unwrap_or(0.0);
        let mut first_done = prior_enc_gpu_s.is_some();
        let mut cancelled = false;

        let mut first_err: Option<String> = None;
        while encoded < max_steps && work.state.read_i32_atomic(4) == 0 {
            if options.cancelled() {
                cancelled = true;
                break;
            }
            if encoded >= estimate {
                while inflight.len() >= 2 {
                    if let Some(cb) = inflight.pop_front() {
                        match cb.wait() {
                            Ok(dt) if !first_done => {
                                enc_gpu_s = dt;
                                first_done = true;
                            }
                            Ok(_) => {}
                            Err(err) => {
                                first_err = Some(err);
                                break;
                            }
                        }
                    }
                }
                if first_err.is_some() || work.state.read_i32_atomic(4) != 0 {
                    break;
                }
            }
            let batch = if encoded < estimate {
                8.min(estimate - encoded)
            } else {
                4
            }
            .min(max_steps - encoded);
            let cb_step = match self.gpu.command_buffer() {
                Ok(cb) => cb,
                Err(err) => {
                    first_err = Some(err);
                    break;
                }
            };
            let ep = match MetalGpu::compute_encoder(&cb_step) {
                Ok(ep) => ep,
                Err(err) => {
                    first_err = Some(err);
                    break;
                }
            };
            let step_first_rows = if encoded == 0 { first_rows } else { 1 };
            self.encode_steps(&ep, work, batch, t_valid, step_first_rows);
            ep.finish();
            inflight.push_back(MetalGpu::commit(cb_step));
            encoded += batch;
        }

        while let Some(cb) = inflight.pop_front() {
            match cb.wait() {
                Ok(dt) if !first_done => {
                    enc_gpu_s = dt;
                    first_done = true;
                }
                Ok(_) => {}
                Err(err) if first_err.is_none() => first_err = Some(err),
                Err(_) => {}
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        if cancelled {
            return Ok(Vec::new());
        }

        let final_pos = work.state.read_i32_atomic(0).max(0) as usize;
        let count = (final_pos + 2).min(self.spec.max_length);
        let mut raw_tokens = vec![0i32; count];
        work.tokens.read_pod(0, &mut raw_tokens);
        let start = prompt_len.min(count);
        let mut out = Vec::with_capacity(count.saturating_sub(start));
        for &tok in &raw_tokens[start..count] {
            if tok < 0 || tok as usize == self.spec.eos {
                break;
            }
            out.push(tok as usize);
        }
        if profile_enabled() {
            let total_ms = wall0.elapsed().as_secs_f64() * 1000.0;
            crate::log(&format!(
                "metal cohere_v2: {:.2} s audio -> {:.2} ms total (enc_gpu {:.2} ms, {} tokens, {} queued steps, {})",
                audio_s,
                total_ms,
                enc_gpu_s * 1000.0,
                out.len(),
                encoded,
                if self.gpu.has_metal4() { "m4" } else { "m3" }
            ));
        }
        Ok(out)
    }

    fn encode_encoder(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &Workspace,
        samples: usize,
        t_mel: usize,
        n_valid: usize,
    ) -> Result<usize, String> {
        let s = &self.spec;
        // 1. Log-mel frames + stats over `n_valid` valid frames.
        enc.setComputePipelineState(&self.pipes.mel_frames);
        set_buf(enc, &w.audio, 0, 0);
        set_buf(enc, &self.weights, self.mel_cos, 1);
        set_buf(enc, &self.weights, self.mel_sin, 2);
        set_buf(enc, &self.weights, self.mel_filters, 3);
        set_buf(enc, &w.mel, 0, 4);
        let mp = MelParams {
            samples: samples as i32,
            frames: n_valid as i32,
            mels: s.mels as i32,
            pad: 0,
            preemphasis: mel::PREEMPHASIS,
            log_guard: 5.960_464_5e-8,
            pad_f: [0.0; 2],
        };
        set_bytes(enc, &mp, 5);
        dispatch_tg(enc, (n_valid.div_ceil(8), 1, 1), (256, 1, 1));

        enc.setComputePipelineState(&self.pipes.mel_stats);
        set_buf(enc, &w.mel, 0, 0);
        set_buf(enc, &w.mel_stats, 0, 1);
        let msp = MelStatsParams {
            frames: n_valid as i32,
            mels: s.mels as i32,
            eps: 1e-5,
            pad: 0,
        };
        set_bytes(enc, &msp, 2);
        dispatch_tg(enc, (s.mels, 1, 1), (256, 1, 1));

        // 2. Depthwise-separable stride-2 subsampler (`sub_a` / `sub_b` ping-pong).
        let ch = s.sub_channels;
        let (mut h, mut f) = (sub_len(t_mel), sub_len(s.mels));
        let mut hv = sub_len(n_valid);
        enc.setComputePipelineState(&self.pipes.sub_conv0);
        set_buf(enc, &w.mel, 0, 0);
        set_buf(enc, &self.weights, self.sub_conv0_w, 1);
        set_buf(enc, &self.weights, self.sub_conv0_b, 2);
        set_buf(enc, &w.sub_a, 0, 3);
        let sc0 = SubConvParams {
            t_in: t_mel as i32,
            t_in_valid: n_valid as i32,
            t_out: h as i32,
            t_out_valid: hv as i32,
            f_in: s.mels as i32,
            f_out: f as i32,
            ch: ch as i32,
            pad: 0,
        };
        set_bytes(enc, &sc0, 4);
        set_buf(enc, &w.mel_stats, 0, 5);
        let tg_x = ch.clamp(1, 256);
        dispatch_tg(enc, (ch.div_ceil(tg_x), f, h), (tg_x, 1, 1));

        for stage in &self.sub_stages {
            let (nh, nf) = (sub_len(h), sub_len(f));
            let nhv = sub_len(hv);
            enc.setComputePipelineState(&self.pipes.sub_dw);
            set_buf(enc, &w.sub_a, 0, 0);
            set_buf(enc, &self.weights, stage.dw_w, 1);
            set_buf(enc, &self.weights, stage.dw_b, 2);
            set_buf(enc, &w.sub_b, 0, 3);
            let scp = SubConvParams {
                t_in: h as i32,
                t_in_valid: hv as i32,
                t_out: nh as i32,
                t_out_valid: nhv as i32,
                f_in: f as i32,
                f_out: nf as i32,
                ch: ch as i32,
                pad: 0,
            };
            set_bytes(enc, &scp, 4);
            dispatch_tg(enc, (ch.div_ceil(tg_x), nf, nh), (tg_x, 1, 1));

            self.enc_gemm(
                enc,
                (&w.sub_b, 0),
                stage.pw,
                (&w.sub_a, 0),
                nh * nf,
                ch,
                ch,
                nhv * nf,
                Epi::Silu,
                1.0,
                nhv < nh,
            )?;
            h = nh;
            f = nf;
            hv = nhv;
        }
        if hv == 0 {
            return Ok(0);
        }
        let (t_full, t_valid) = (h, hv);
        debug_assert!(t_full <= w.max_t_enc);
        self.enc_gemm(
            enc,
            (&w.sub_a, 0),
            self.sub_out,
            (&w.x, 0),
            t_full,
            s.enc_d,
            ch * self.sub_final_freq,
            t_full,
            Epi::Float,
            1.0,
            false,
        )?;

        // 3. Conformer encoder blocks.
        let (d, ff) = (s.enc_d, s.enc_ffn);
        let dw_pad = (s.conv_kernel - 1) / 2;
        for layer in &self.enc_layers {
            // FFN 1
            self.encode_rmsnorm(enc, &w.x, layer.norm_ff1, &w.xn, t_full, d, s.enc_rms_eps);
            self.enc_gemm(
                enc,
                (&w.xn, 0),
                layer.ff1_gu,
                (&w.h, 0),
                t_full,
                ff,
                d,
                t_full,
                Epi::SwiGlu,
                1.0,
                false,
            )?;
            self.enc_gemm(
                enc,
                (&w.h, 0),
                layer.ff1_down,
                (&w.x, 0),
                t_full,
                d,
                ff,
                t_full,
                Epi::Residual,
                s.ffn_scale,
                false,
            )?;

            // Self-attention
            self.encode_rmsnorm(enc, &w.x, layer.norm_attn, &w.xn, t_full, d, s.enc_rms_eps);
            self.enc_gemm(
                enc,
                (&w.xn, 0),
                layer.attn_qkv,
                (&w.qkv, 0),
                t_full,
                3 * d,
                d,
                t_full,
                Epi::Store,
                1.0,
                false,
            )?;
            enc.setComputePipelineState(&self.pipes.enc_norm_rope);
            set_buf(enc, &w.qkv, 0, 0);
            set_buf(enc, &self.weights, layer.attn_qn, 1);
            set_buf(enc, &self.weights, layer.attn_kn, 2);
            set_buf(enc, &self.weights, self.enc_cos, 3);
            set_buf(enc, &self.weights, self.enc_sin, 4);
            let nrp = NormRopeParams {
                row_stride: (3 * d) as i32,
                q_heads: s.enc_heads as i32,
                k_heads: s.enc_heads as i32,
                q_off: 0,
                k_off: d as i32,
                q_rows: t_full as i32,
                k_rows: t_valid as i32,
                pos0: 0,
                rope: 1,
                eps: s.enc_rms_eps,
                pad: [0; 2],
            };
            set_bytes(enc, &nrp, 5);
            dispatch_tg(enc, (t_full, 2 * s.enc_heads, 1), (32, 1, 1));

            enc.setComputePipelineState(&self.pipes.attn_enc);
            set_buf(enc, &w.qkv, 0, 0);
            set_buf(enc, &w.ah, 0, 1);
            let aep = AttnEncParams {
                t_q: t_full as i32,
                t_k: t_valid as i32,
                d: d as i32,
                qkv_stride: (3 * d) as i32,
                k_off: d as i32,
                v_off: (2 * d) as i32,
                pad: [0; 2],
            };
            set_bytes(enc, &aep, 2);
            dispatch_tg(enc, (t_full.div_ceil(32), s.enc_heads, 1), (128, 1, 1));
            self.enc_gemm(
                enc,
                (&w.ah, 0),
                layer.attn_out,
                (&w.x, 0),
                t_full,
                d,
                d,
                t_full,
                Epi::Residual,
                1.0,
                false,
            )?;

            // Convolution module
            self.encode_rmsnorm(enc, &w.x, layer.norm_conv, &w.xn, t_full, d, s.enc_rms_eps);
            self.enc_gemm(
                enc,
                (&w.xn, 0),
                layer.conv_pw1,
                (&w.g, 0),
                t_full,
                d,
                d,
                t_full,
                Epi::Glu,
                1.0,
                false,
            )?;
            enc.setComputePipelineState(&self.pipes.dwconv_silu);
            set_buf(enc, &w.g, 0, 0);
            set_buf(enc, &self.weights, layer.conv_dw_w, 1);
            set_buf(enc, &self.weights, layer.conv_dw_b, 2);
            set_buf(enc, &w.g2, 0, 3);
            let dwp = DwConvParams {
                t_full: t_full as i32,
                t_valid: t_valid as i32,
                c: d as i32,
                ks: s.conv_kernel as i32,
                pad: dw_pad as i32,
                unused: [0; 3],
            };
            set_bytes(enc, &dwp, 4);
            dispatch_tg(enc, (d.div_ceil(256), t_full, 1), (256, 1, 1));
            self.enc_gemm(
                enc,
                (&w.g2, 0),
                layer.conv_pw2,
                (&w.x, 0),
                t_full,
                d,
                d,
                t_full,
                Epi::Residual,
                1.0,
                false,
            )?;

            // FFN 2
            self.encode_rmsnorm(enc, &w.x, layer.norm_ff2, &w.xn, t_full, d, s.enc_rms_eps);
            self.enc_gemm(
                enc,
                (&w.xn, 0),
                layer.ff2_gu,
                (&w.h, 0),
                t_full,
                ff,
                d,
                t_full,
                Epi::SwiGlu,
                1.0,
                false,
            )?;
            self.enc_gemm(
                enc,
                (&w.h, 0),
                layer.ff2_down,
                (&w.x, 0),
                t_full,
                d,
                ff,
                t_full,
                Epi::Residual,
                s.ffn_scale,
                false,
            )?;
        }

        // 4. Final encoder RMSNorm over `t_valid` frames + precomputed cross-attention KV.
        self.encode_rmsnorm(
            enc,
            &w.x,
            self.enc_final_norm,
            &w.enc,
            t_valid,
            d,
            s.enc_rms_eps,
        );
        let (cross_src, cross_in_k) =
            if let (Some(proj), Some(dst)) = (self.enc_dec_proj, w.enc_proj.as_ref()) {
                self.enc_gemm(
                    enc,
                    (&w.enc, 0),
                    proj,
                    (dst, 0),
                    t_valid,
                    s.dec_d,
                    d,
                    t_valid,
                    Epi::Store,
                    1.0,
                    false,
                )?;
                (dst, s.dec_d)
            } else {
                (&w.enc, d)
            };
        let qd = s.dec_heads * s.dec_hd;
        for layer in &self.dec_layers {
            self.enc_gemm(
                enc,
                (cross_src, 0),
                layer.cross_kv,
                (&w.cross_kv, layer.cross_kv_off),
                t_valid,
                2 * qd,
                cross_in_k,
                t_valid,
                Epi::Store,
                1.0,
                false,
            )?;
            enc.setComputePipelineState(&self.pipes.dec_norm_rope);
            set_buf(enc, &w.cross_kv, layer.cross_kv_off, 0);
            set_buf(enc, &self.weights, layer.cross_kn, 1);
            set_buf(enc, &self.weights, layer.cross_kn, 2);
            set_buf(enc, &self.weights, self.dec_cos, 3);
            set_buf(enc, &self.weights, self.dec_sin, 4);
            let nrp = NormRopeParams {
                row_stride: (2 * qd) as i32,
                q_heads: 0,
                k_heads: s.dec_heads as i32,
                q_off: 0,
                k_off: 0,
                q_rows: 0,
                k_rows: t_valid as i32,
                pos0: 0,
                rope: 0,
                eps: s.dec_rms_eps,
                pad: [0; 2],
            };
            set_bytes(enc, &nrp, 5);
            dispatch_tg(enc, (t_valid, s.dec_heads, 1), (32, 1, 1));
        }
        Ok(t_valid)
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_gemm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: (&MetalBuf, usize),
        lin: LinearOff,
        out: (&MetalBuf, usize),
        m: usize,
        n: usize,
        k: usize,
        valid_rows: usize,
        epi: Epi,
        scale: f32,
        mask_valid: bool,
    ) -> Result<(), String> {
        self.gpu.encode_gemm(
            enc,
            x,
            (&self.weights, lin.w),
            lin.b.map(|off| (&self.weights, off)),
            out,
            GemmParams {
                m: m as i32,
                n: n as i32,
                k: k as i32,
                valid_rows: valid_rows as i32,
                scale,
                pad: [0; 3],
            },
            epi,
            mask_valid,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rmsnorm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuf,
        w_off: usize,
        y: &MetalBuf,
        rows: usize,
        d: usize,
        eps: f32,
    ) {
        enc.setComputePipelineState(&self.pipes.rmsnorm);
        set_buf(enc, x, 0, 0);
        set_buf(enc, &self.weights, w_off, 1);
        set_buf(enc, y, 0, 2);
        let np = NormParams { d: d as i32, eps };
        set_bytes(enc, &np, 3);
        dispatch_tg(enc, (rows, 1, 1), (256, 1, 1));
    }

    fn encode_embed(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &Workspace,
        rows: usize,
    ) {
        enc.setComputePipelineState(&self.pipes.dec_embed);
        set_buf(enc, &self.weights, self.embed_f16, 0);
        set_buf(enc, &w.tokens, 0, 1);
        set_buf(enc, &w.xd, 0, 2);
        set_buf(enc, &w.state, 0, 3);
        let ep = DecEmbedParams {
            m: rows as i32,
            d: self.spec.dec_d as i32,
        };
        set_bytes(enc, &ep, 4);
        dispatch_tg(
            enc,
            ((rows * self.spec.dec_d).div_ceil(256), 1, 1),
            (256, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        mat: &DecMat,
        x: &MetalBuf,
        x_off: usize,
        out: &MetalBuf,
        state: &MetalBuf,
        n: usize,
        k: usize,
        rows: usize,
        norm_off: usize,
    ) {
        let pipe = if rows > 1 {
            &mat.pipe_multi
        } else {
            &mat.pipe_one
        };
        enc.setComputePipelineState(pipe);
        set_buf(enc, &self.packed_dec, mat.q, 0);
        set_buf(enc, x, x_off, 1);
        set_buf(enc, &self.packed_dec, mat.s, 2);
        set_buf(enc, out, 0, 3);
        let gp = GemvParams {
            n: n as i32,
            k: k as i32,
            m: rows as i32,
            scale: 1.0,
            eps: self.spec.dec_rms_eps,
            pad: [0; 3],
        };
        set_bytes(enc, &gp, 4);
        set_buf(enc, state, 0, 5);
        set_buf(enc, &self.weights, norm_off, 6);
        match mat.bias {
            Some(off) => set_buf(enc, &self.weights, off, 7),
            None => set_buf(enc, self.gpu.dummy(), 0, 7),
        }
        let per_tg = 8 * if rows > 1 { 1 } else { mat.rows_per_sg };
        dispatch_tg(enc, (n.div_ceil(per_tg), 1, 1), (256, 1, 1));
    }

    fn encode_decoder_layers(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &Workspace,
        t_valid: usize,
        rows: usize,
    ) {
        let s = &self.spec;
        let dd = s.dec_d;
        let qd = s.dec_heads * s.dec_hd;
        let kvd = s.dec_kv_heads * s.dec_hd;
        let qkv_n = qd + 2 * kvd;
        let dap = DecAttnParams {
            m: rows as i32,
            q_heads: s.dec_heads as i32,
            kv_heads: s.dec_kv_heads as i32,
            qkv_stride: qkv_n as i32,
            k_off: qd as i32,
            v_off: (qd + kvd) as i32,
            s: t_valid as i32,
            eps: s.dec_rms_eps,
        };
        for l in &self.dec_layers {
            self.encode_gemv(
                enc,
                &l.self_qkv,
                &w.xd,
                0,
                &w.dqkv,
                &w.state,
                qkv_n,
                dd,
                rows,
                l.norm_self,
            );
            if rows == 1 {
                enc.setComputePipelineState(&self.pipes.dec_self_attn_one);
                set_buf(enc, &w.dqkv, 0, 0);
                set_buf(enc, &self.weights, l.self_qn, 1);
                set_buf(enc, &self.weights, l.self_kn, 2);
                set_buf(enc, &self.weights, self.dec_cos, 3);
                set_buf(enc, &self.weights, self.dec_sin, 4);
                set_buf(enc, &w.cache_k, l.cache_off, 5);
                set_buf(enc, &w.cache_v, l.cache_off, 6);
                set_buf(enc, &w.state, 0, 7);
                set_bytes(enc, &dap, 8);
                set_buf(enc, &w.dah, 0, 9);
                dispatch_tg(enc, (s.dec_heads, 1, 1), (1024, 1, 1));
            } else {
                enc.setComputePipelineState(&self.pipes.dec_prep);
                set_buf(enc, &w.dqkv, 0, 0);
                set_buf(enc, &self.weights, l.self_qn, 1);
                set_buf(enc, &self.weights, l.self_kn, 2);
                set_buf(enc, &self.weights, self.dec_cos, 3);
                set_buf(enc, &self.weights, self.dec_sin, 4);
                set_buf(enc, &w.cache_k, l.cache_off, 5);
                set_buf(enc, &w.cache_v, l.cache_off, 6);
                set_buf(enc, &w.state, 0, 7);
                set_bytes(enc, &dap, 8);
                dispatch_tg(enc, (s.dec_heads + s.dec_kv_heads, rows, 1), (32, 1, 1));

                enc.setComputePipelineState(&self.pipes.dec_self_attn);
                set_buf(enc, &w.dqkv, 0, 0);
                set_buf(enc, &w.cache_k, l.cache_off, 1);
                set_buf(enc, &w.cache_v, l.cache_off, 2);
                set_buf(enc, &w.dah, 0, 3);
                set_buf(enc, &w.state, 0, 4);
                set_bytes(enc, &dap, 5);
                dispatch_tg(enc, (s.dec_heads, rows, 1), (1024, 1, 1));
            }
            self.encode_gemv(
                enc,
                &l.self_out,
                &w.dah,
                0,
                &w.xd,
                &w.state,
                dd,
                qd,
                rows,
                0,
            );
            self.encode_gemv(
                enc,
                &l.cross_q,
                &w.xd,
                0,
                &w.dq,
                &w.state,
                qd,
                dd,
                rows,
                l.norm_cross,
            );

            enc.setComputePipelineState(&self.pipes.dec_cross_attn);
            set_buf(enc, &w.dq, 0, 0);
            set_buf(enc, &self.weights, l.cross_qn, 1);
            set_buf(enc, &w.cross_kv, l.cross_kv_off, 2);
            set_buf(enc, &w.dah, 0, 3);
            set_buf(enc, &w.state, 0, 4);
            set_bytes(enc, &dap, 5);
            dispatch_tg(enc, (s.dec_heads, rows, 1), (1024, 1, 1));

            self.encode_gemv(
                enc,
                &l.cross_out,
                &w.dah,
                0,
                &w.xd,
                &w.state,
                dd,
                qd,
                rows,
                0,
            );
            self.encode_gemv(
                enc, &l.ff_gu, &w.xd, 0, &w.dh, &w.state, s.dec_ffn, dd, rows, l.norm_ff,
            );
            self.encode_gemv(
                enc, &l.ff_down, &w.dh, 0, &w.xd, &w.state, dd, s.dec_ffn, rows, 0,
            );
        }
    }

    fn encode_prefill_only(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &Workspace,
        t_valid: usize,
        rows: usize,
    ) {
        self.encode_decoder_layers(enc, w, t_valid, rows);
    }

    fn encode_steps(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &Workspace,
        count: usize,
        t_valid: usize,
        first_rows: usize,
    ) {
        let dd = self.spec.dec_d;
        let dnp = DecNextParams {
            v: self.spec.vocab as i32,
            d: dd as i32,
        };
        for step in 0..count {
            let rows = if step == 0 { first_rows } else { 1 };
            self.encode_decoder_layers(enc, w, t_valid, rows);
            self.encode_gemv(
                enc,
                &self.head,
                &w.xd,
                (rows - 1) * dd * 4,
                &w.logits,
                &w.state,
                self.spec.vocab,
                dd,
                1,
                self.dec_final_norm,
            );
            enc.setComputePipelineState(&self.pipes.dec_next);
            set_buf(enc, &w.logits, 0, 0);
            set_buf(enc, &w.tokens, 0, 1);
            set_buf(enc, &w.state, 0, 2);
            set_bytes(enc, &dnp, 3);
            set_buf(enc, &self.weights, self.embed_f16, 4);
            set_buf(enc, &w.xd, 0, 5);
            dispatch_tg(enc, (1, 1, 1), (1024, 1, 1));
        }
    }
}

fn warm_encoder_gemms(
    gpu: &MetalGpu,
    s: Spec,
    sub_in: usize,
    sub_pw_bias: bool,
    sub_out_bias: bool,
    sample: Option<&EncLayerOff>,
    bridge_bias: Option<bool>,
) -> Result<(), String> {
    let (d, ff, ch, dd, qd) = (
        s.enc_d as i32,
        s.enc_ffn as i32,
        s.sub_channels as i32,
        s.dec_d as i32,
        (s.dec_heads * s.dec_hd) as i32,
    );
    let folded_bridge = bridge_bias.is_none();
    let cross_k = if folded_bridge { d } else { dd };
    let mut shapes = vec![
        (ch, ch, Epi::Silu, sub_pw_bias, false),
        (ch, ch, Epi::Silu, sub_pw_bias, true),
        (d, sub_in as i32, Epi::Float, sub_out_bias, false),
        (2 * qd, cross_k, Epi::Store, !folded_bridge, false),
    ];
    if let Some(has_bias) = bridge_bias {
        shapes.push((dd, d, Epi::Store, has_bias, false));
    }
    if let Some(l) = sample {
        shapes.extend([
            (ff, d, Epi::SwiGlu, l.ff1_gu.b.is_some(), false),
            (d, ff, Epi::Residual, l.ff1_down.b.is_some(), false),
            (3 * d, d, Epi::Store, l.attn_qkv.b.is_some(), false),
            (d, d, Epi::Residual, l.attn_out.b.is_some(), false),
            (d, d, Epi::Glu, l.conv_pw1.b.is_some(), false),
            (d, d, Epi::Residual, l.conv_pw2.b.is_some(), false),
        ]);
    }
    for &(n, k, epi, has_bias, mask_valid) in &shapes {
        let ints = [(0usize, epi as i32)];
        let bools = [(1usize, has_bias), (5usize, mask_valid)];
        for m in [32, 64, 128, 400] {
            if gpu.has_metal4() {
                let (_, _, _, name) = pick_tile_m4(m, n, k, epi.paired());
                if gpu.pipeline_m4(name, &ints, &bools).is_ok() {
                    continue;
                }
            }
            let (_, _, _, name) = pick_tile_m3(m, n, epi.paired());
            let _ = gpu.pipeline(name, &ints, &bools)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_test_spec() -> Spec {
        Spec {
            mels: 128,
            enc_d: 768,
            enc_layers: 16,
            enc_heads: 12,
            enc_hd: 64,
            enc_ffn: 2048,
            conv_kernel: 9,
            sub_channels: 256,
            sub_stages: 3,
            enc_rms_eps: 1e-5,
            conv_bn_eps: 1e-5,
            enc_rope_theta: 10000.0,
            ffn_scale: 0.5,
            dec_d: 1024,
            dec_layers: 4,
            dec_heads: 8,
            dec_kv_heads: 4,
            dec_hd: 128,
            dec_ffn: 3072,
            vocab: 16384,
            max_length: 512,
            eos: 2,
            dec_rms_eps: 1e-5,
            dec_rope_theta: 10000.0,
            max_audio_clip_s: 35.0,
        }
    }

    #[test]
    fn cohere_param_struct_sizes_match_msl() {
        assert_eq!(std::mem::size_of::<NormParams>(), 8);
        assert_eq!(std::mem::size_of::<NormRopeParams>(), 48);
        assert_eq!(std::mem::size_of::<AttnEncParams>(), 32);
        assert_eq!(std::mem::size_of::<DwConvParams>(), 32);
        assert_eq!(std::mem::size_of::<MelParams>(), 32);
        assert_eq!(std::mem::size_of::<MelStatsParams>(), 16);
        assert_eq!(std::mem::size_of::<SubConvParams>(), 32);
        assert_eq!(std::mem::size_of::<DecEmbedParams>(), 8);
        assert_eq!(std::mem::size_of::<DecAttnParams>(), 32);
        assert_eq!(std::mem::size_of::<DecNextParams>(), 8);
    }

    #[test]
    fn validate_spec_rejects_hostile_configs() {
        let base = valid_test_spec();
        assert!(validate_spec(base).is_ok());

        for bad_clip in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            0.0,
            1000.0,
        ] {
            let mut s = base;
            s.max_audio_clip_s = bad_clip;
            assert!(
                validate_spec(s).is_err(),
                "expected reject for max_audio_clip_s={bad_clip}"
            );
        }

        for bad_len in [0, 1, 100_000] {
            let mut s = base;
            s.max_length = bad_len;
            assert!(
                validate_spec(s).is_err(),
                "expected reject for max_length={bad_len}"
            );
        }

        {
            let mut s = base;
            s.enc_layers = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_layers = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.vocab = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.sub_stages = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.mels = 0;
            assert!(validate_spec(s).is_err());
            s.mels = 257;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.sub_channels = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.conv_kernel = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.enc_heads = 10;
            assert!(validate_spec(s).is_err());
            s.enc_heads = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_heads = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_kv_heads = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_heads = 7;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_d = 1000;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_ffn = 3000;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_hd = 16;
            s.dec_heads = 1;
            s.dec_kv_heads = 1;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_hd = usize::MAX / 2;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_layers = usize::MAX / 2;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.enc_ffn = i32::MAX as usize + 1;
            assert!(validate_spec(s).is_err());
        }
    }

    #[test]
    fn checked_math_and_arena_overflow_guards() {
        assert!(checked_prod(&[usize::MAX, 2], "overflow").is_err());
        assert_eq!(checked_prod(&[3, 4, 5], "ok").unwrap(), 60);
        assert!(align_up(usize::MAX).is_err());
        assert_eq!(align_up(0).unwrap(), 0);
        assert_eq!(align_up(1).unwrap(), ALIGN);
        assert_eq!(align_up(ALIGN).unwrap(), ALIGN);
        assert!(to_i32(i32::MAX as usize + 1, "big").is_err());

        let mut arena = ArenaBuilder::default();
        assert_eq!(arena.reserve(10).unwrap(), 0);
        assert_eq!(arena.reserve(4).unwrap(), ALIGN);
        assert!(arena.reserve(usize::MAX).is_err());
    }
}
