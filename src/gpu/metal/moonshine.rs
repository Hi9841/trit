//! End-to-end GPU-resident Moonshine (`Encoder::Conv`, tiny and base) engine on Metal.
//!
//! Runs the full pipeline on Apple Silicon unified memory using `shaders/moonshine.metal`:
//! 1. Conv1d stem (`conv1(127, 64) -> tanh -> 1-group GroupNorm -> conv2(7, 3) -> exact GELU -> conv3(3, 2) -> exact GELU`)
//!    with `fp32` residual output.
//! 2. Transformer encoder (`layers`: LayerNorm, `fp16` `simdgroup_half8x8` GEMMs, partial interleaved RoPE,
//!    online-softmax attention for arbitrary even `hd <= 128`, exact/tanh GELU MLP) + all decoder
//!    `cross_kv` projections in ONE single `MTLCommandBuffer` submission, leaving `cross_kv_half`
//!    resident on GPU.
//! 3. Batched beam-search decoder (`m = 1..=8` beams in ONE `MTLCommandBuffer` per step) with
//!    ping-pong race-free KV cache (`[2][max_beams][dec_layers][heads][max_tokens][hd]` `half`),
//!    fused single-weight-read `ms_gemv_f16_m`, `value * silu(gate)` MLP, and split-K self/cross attention.

use super::{dispatch_tg, profile_enabled, set_buf, set_bytes, MetalBuf, MetalGpu};
use crate::cpu::buf::Buf;
use crate::cpu::tensors::Tensors;
use crate::layers::argmax;
use crate::models::parts::beam::{self, Rules};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSObjectProtocol, NSProcessInfo, NSString};
use objc2_metal::{
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
    MTLLanguageVersion, MTLLibrary, MTLMathMode, MTLResource,
};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::fmt;
use std::ops::Deref;
use std::sync::OnceLock;
use std::time::Instant;

const MOONSHINE_METAL: &str = include_str!("shaders/moonshine.metal");
const MAX_BEAMS: usize = 8;
const MAX_TOKENS_CAP: usize = 16_384;
const ALIGN: usize = 256;
const CONV_LEAST_SAMPLES: usize = 127 + 64 * (6 + 2 * 3);
const NORM_EPS: f32 = 1e-5;
const BEAM_RULES: Rules = Rules::Transformers;

const MS_EPI_HALF: u32 = 0;
const MS_EPI_GELU_EXACT_HALF: u32 = 1;
const MS_EPI_GELU_TANH_HALF: u32 = 2;
const MS_EPI_F32: u32 = 3;
const MS_EPI_RESIDUAL_F32: u32 = 4;
const MS_EPI_TANH_F32: u32 = 6;
const MS_EPI_GELU_EXACT_F32: u32 = 7;

struct SendHandle<T: ?Sized>(Retained<T>);

// SAFETY: Metal libraries and compute pipeline states are documented as thread-safe
// by Apple and safe to share across threads.
unsafe impl<T: ?Sized> Send for SendHandle<T> {}
// SAFETY: Same Metal thread-safety guarantee as `Send`.
unsafe impl<T: ?Sized> Sync for SendHandle<T> {}

impl<T: ?Sized> Deref for SendHandle<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: objc2::Message> Clone for SendHandle<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

type LibHandle = SendHandle<ProtocolObject<dyn MTLLibrary>>;
type Pipe = SendHandle<ProtocolObject<dyn MTLComputePipelineState>>;

static MOONSHINE_LIB: OnceLock<Result<LibHandle, String>> = OnceLock::new();
static MOONSHINE_PIPES: OnceLock<Mutex<HashMap<&'static str, Pipe>>> = OnceLock::new();

fn compile_options() -> Retained<MTLCompileOptions> {
    let opts = MTLCompileOptions::new();
    let os_major = NSProcessInfo::processInfo()
        .operatingSystemVersion()
        .majorVersion;
    let ver = if (cfg!(any(target_os = "ios", target_os = "tvos")) && os_major >= 17)
        || (!cfg!(any(target_os = "ios", target_os = "tvos")) && os_major >= 14)
    {
        Some(MTLLanguageVersion::Version3_1)
    } else {
        None
    };
    if let Some(v) = ver {
        opts.setLanguageVersion(v);
    }
    if opts.respondsToSelector(objc2::sel!(setMathMode:)) {
        opts.setMathMode(MTLMathMode::Fast);
    } else {
        #[allow(deprecated)]
        opts.setFastMathEnabled(true);
    }
    opts
}

fn moonshine_lib(gpu: &MetalGpu) -> Result<&'static ProtocolObject<dyn MTLLibrary>, String> {
    MOONSHINE_LIB
        .get_or_init(|| {
            let device = gpu.dummy().raw().device();
            let opts = compile_options();
            let src = NSString::from_str(MOONSHINE_METAL);
            let lib = device
                .newLibraryWithSource_options_error(&src, Some(&opts))
                .map_err(|e| {
                    format!(
                        "failed to compile Metal Moonshine shaders: {}",
                        e.localizedDescription()
                    )
                })?;
            Ok(SendHandle(lib))
        })
        .as_ref()
        .map(|lib| &**lib)
        .map_err(Clone::clone)
}

fn ms_pipeline(gpu: &MetalGpu, name: &'static str) -> Result<Pipe, String> {
    let cache = MOONSHINE_PIPES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(cached) = cache.lock().get(name) {
        return Ok(cached.clone());
    }
    let lib = moonshine_lib(gpu)?;
    let ns_name = NSString::from_str(name);
    let func = lib
        .newFunctionWithName(&ns_name)
        .ok_or_else(|| format!("Metal Moonshine function `{name}` not found"))?;
    let device = gpu.dummy().raw().device();
    let state = device
        .newComputePipelineStateWithFunction_error(&func)
        .map_err(|e| {
            format!(
                "Metal Moonshine pipeline `{name}` failed: {}",
                e.localizedDescription()
            )
        })?;
    let pipe = SendHandle(state);
    cache.lock().insert(name, pipe.clone());
    Ok(pipe)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsConvColsParams {
    in_len: u32,
    in_ch: u32,
    out_len: u32,
    ksize: u32,
    stride: u32,
    pad: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsGnReduceParams {
    total: u32,
    num_tg: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsGnFinalizeParams {
    num_partials: u32,
    total: u32,
    mode: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsGnApplyParams {
    total: u32,
    d: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsNormParams {
    rows: u32,
    d: u32,
    eps: f32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsGemmParams {
    m: i32,
    n: i32,
    k: i32,
    epi: u32,
    has_bias: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsRopeParams {
    rows: u32,
    row_stride: u32,
    k_off: u32,
    heads: u32,
    hd: u32,
    rotary_half: u32,
    pos_offset: u32,
    pos_step: u32,
    table_len: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsEncAttnParams {
    frames: u32,
    d: u32,
    heads: u32,
    hd: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsEmbedParams {
    m: u32,
    d: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsGemvParams {
    n: i32,
    k: i32,
    epi: u32,
    has_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsMlpActParams {
    m: u32,
    ffn: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsKvAppendParams {
    m: u32,
    heads: u32,
    hd: u32,
    d: u32,
    pos: u32,
    t_base: u32,
    src_bank: u32,
    dst_bank: u32,
    bank_stride: u32,
    beam_stride: u32,
    layer_off: u32,
    head_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsDecSelfAttnParams {
    m: u32,
    heads: u32,
    hd: u32,
    d: u32,
    nkeys: u32,
    bank_off: u32,
    beam_stride: u32,
    layer_off: u32,
    head_stride: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsDecCrossAttnParams {
    m: u32,
    heads: u32,
    hd: u32,
    d: u32,
    frames: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

/// Configuration passed from `families::moonshine`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Spec {
    pub(crate) d: usize,
    pub(crate) ffn: usize,
    pub(crate) heads: usize,
    pub(crate) hd: usize,
    pub(crate) encoder_layers: usize,
    pub(crate) decoder_layers: usize,
    pub(crate) vocab: usize,
    pub(crate) max_tokens: usize,
    pub(crate) rotary_dims: usize,
    pub(crate) rope_base: f32,
    pub(crate) gelu_tanh: bool,
    pub(crate) tied: bool,
}

fn checked_prod(factors: &[usize], label: &str) -> Result<usize, String> {
    let mut acc = 1usize;
    for &f in factors {
        acc = acc
            .checked_mul(f)
            .ok_or_else(|| format!("MoonshineMetal: `{label}` size overflows usize"))?;
    }
    Ok(acc)
}

fn align_up(len: usize) -> Result<usize, String> {
    len.checked_add(ALIGN - 1)
        .map(|n| n & !(ALIGN - 1))
        .ok_or_else(|| format!("MoonshineMetal: arena offset overflow aligning {len}"))
}

fn to_u32(val: usize, label: &str) -> Result<u32, String> {
    u32::try_from(val).map_err(|_| format!("MoonshineMetal: `{label}` ({val}) exceeds u32::MAX"))
}

fn to_i32(val: usize, label: &str) -> Result<i32, String> {
    i32::try_from(val).map_err(|_| format!("MoonshineMetal: `{label}` ({val}) exceeds i32::MAX"))
}

#[derive(Clone, Copy, Debug)]
struct CacheLayout {
    head_stride: usize,
    layer_stride: usize,
    beam_stride: usize,
    bank_stride: usize,
    total_bytes: usize,
}

fn validate_spec(spec: Spec) -> Result<CacheLayout, String> {
    if spec.d == 0 || spec.ffn == 0 || spec.heads == 0 || spec.hd == 0 || spec.vocab == 0 {
        return Err("MoonshineMetal: dimensions and vocab must be non-zero".into());
    }
    if spec.max_tokens == 0 || spec.max_tokens > MAX_TOKENS_CAP {
        return Err(format!(
            "MoonshineMetal: unsupported max_tokens {}",
            spec.max_tokens
        ));
    }
    if spec.heads.checked_mul(spec.hd) != Some(spec.d) {
        return Err("MoonshineMetal: heads * hd != d".into());
    }
    if spec.hd > 128 {
        return Err(format!(
            "MoonshineMetal: head_dim {} exceeds 128 limit",
            spec.hd
        ));
    }
    if spec.rotary_dims > spec.hd || !spec.rotary_dims.is_multiple_of(2) {
        return Err(format!(
            "MoonshineMetal: invalid rotary_dims {} for hd {}",
            spec.rotary_dims, spec.hd
        ));
    }
    if spec.rotary_dims > 0 && (!spec.rope_base.is_finite() || spec.rope_base <= 0.0) {
        return Err(format!(
            "MoonshineMetal: invalid rope_base {}",
            spec.rope_base
        ));
    }
    let _ = to_i32(checked_prod(&[7, spec.d], "7*d")?, "7*d")?;
    let _ = to_i32(checked_prod(&[3, spec.d], "3*d")?, "3*d")?;
    let _ = to_i32(checked_prod(&[2, spec.ffn], "2*ffn")?, "2*ffn")?;
    let _ = to_i32(spec.vocab, "vocab")?;
    let _ = to_u32(spec.heads, "heads")?;
    let _ = to_u32(spec.hd, "hd")?;

    let head_stride = checked_prod(&[spec.max_tokens, spec.hd], "head_stride")?;
    let layer_stride = checked_prod(&[spec.heads, head_stride], "layer_stride")?;
    let beam_stride = checked_prod(&[spec.decoder_layers, layer_stride], "beam_stride")?;
    let bank_stride = checked_prod(&[MAX_BEAMS, beam_stride], "bank_stride")?;
    let total_elems = checked_prod(&[2, bank_stride], "cache_total_elems")?;
    let total_bytes = checked_prod(&[total_elems, 2], "cache_total_bytes")?;
    let _ = to_u32(head_stride, "head_stride")?;
    let _ = to_u32(beam_stride, "beam_stride")?;
    let _ = to_u32(bank_stride, "bank_stride")?;
    Ok(CacheLayout {
        head_stride,
        layer_stride,
        beam_stride,
        bank_stride,
        total_bytes,
    })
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
            .ok_or_else(|| format!("MoonshineMetal: arena size overflow at {off} + {len}"))?;
        Ok(off)
    }

    fn push_owned(&mut self, data: Vec<u8>) -> Result<usize, String> {
        let off = self.reserve(data.len())?;
        if !data.is_empty() {
            self.chunks.push((off, data));
        }
        Ok(off)
    }

    fn push_f32(&mut self, data: &[f32]) -> Result<usize, String> {
        self.push_owned(bytemuck::cast_slice(data).to_vec())
    }

    fn push_f16(&mut self, data: &[u16]) -> Result<usize, String> {
        self.push_owned(bytemuck::cast_slice(data).to_vec())
    }

    fn finish(self, gpu: &MetalGpu, is_weight: bool) -> Result<MetalBuf, String> {
        let mut buf = gpu.alloc_shared(self.len, is_weight)?;
        for (off, data) in self.chunks {
            buf.write_bytes(off, &data);
        }
        Ok(buf)
    }
}

#[derive(Clone, Copy)]
struct LinearOff {
    w: usize,
    b: Option<usize>,
}

#[derive(Clone, Copy)]
struct NormOff {
    w: usize,
    b: Option<usize>,
}

struct EncLayerOff {
    norm_attn: NormOff,
    qkv: LinearOff,
    out: LinearOff,
    norm_mlp: NormOff,
    fc1: LinearOff,
    fc2: LinearOff,
}

struct DecLayerOff {
    norm_self: NormOff,
    self_qkv: LinearOff,
    self_out: LinearOff,
    norm_cross: NormOff,
    cross_q: LinearOff,
    cross_kv: LinearOff,
    cross_out: LinearOff,
    norm_mlp: NormOff,
    fc1: LinearOff,
    fc2: LinearOff,
    layer_off: u32,
}

struct Pipes {
    conv_cols_f32_to_half: Pipe,
    conv_cols_half: Pipe,
    gn_sum_partials: Pipe,
    gn_var_partials: Pipe,
    gn_finalize: Pipe,
    groupnorm1_f32_to_half: Pipe,
    ln_f32_to_half: Pipe,
    gemm_32x32: Pipe,
    gemm_32x64: Pipe,
    gemm_64x64: Pipe,
    rope_interleaved: Pipe,
    enc_attn: Pipe,
    embed_lookup: Pipe,
    gemv_m: [Pipe; MAX_BEAMS],
    dec_mlp_act_f32_to_half: Pipe,
    kv_reorder_append: Pipe,
    dec_self_attn: Pipe,
    dec_cross_attn: Pipe,
}

struct Work {
    cache_k: Option<MetalBuf>,
    cache_v: Option<MetalBuf>,
    gn_partials: MetalBuf,
    gn_stats: MetalBuf,
    tokens_u32: MetalBuf,
    parents_u32: MetalBuf,
    dec_x_f32: MetalBuf,
    dec_xn_f16: MetalBuf,
    dec_qkv_f16: MetalBuf,
    dec_q_f16: MetalBuf,
    dec_att_f16: MetalBuf,
    dec_wide_f32: MetalBuf,
    dec_gated_f16: MetalBuf,
    logits_f32: MetalBuf,
    samples_f32: Option<MetalBuf>,
    cols_f16: Option<MetalBuf>,
    enc_x_f32: Option<MetalBuf>,
    enc_h_a_f16: Option<MetalBuf>,
    enc_h_b_f16: Option<MetalBuf>,
    enc_xn_f16: Option<MetalBuf>,
    enc_qkv_f16: Option<MetalBuf>,
    enc_att_f16: Option<MetalBuf>,
    enc_ffn_f16: Option<MetalBuf>,
    cross_kv_half: Option<MetalBuf>,
    encoded_frames: usize,
    cur_bank: usize,
    cur_beams: usize,
    expected_pos: usize,
}

impl Work {
    fn ensure<'a>(
        slot: &'a mut Option<MetalBuf>,
        gpu: &MetalGpu,
        bytes: usize,
    ) -> Result<&'a mut MetalBuf, String> {
        let need = bytes.max(16);
        if slot.as_ref().is_none_or(|b| b.len() < need) {
            *slot = Some(gpu.alloc_shared(need, false)?);
        }
        Ok(slot.as_mut().expect("buffer allocated"))
    }
}

/// GPU-resident Moonshine (`Encoder::Conv`) engine on Apple Silicon Metal.
pub(crate) struct MoonshineMetal {
    gpu: &'static MetalGpu,
    spec: Spec,
    cache: CacheLayout,
    weights: MetalBuf,
    conv1: LinearOff,
    groupnorm_w: usize,
    groupnorm_b: usize,
    conv2: LinearOff,
    conv3: LinearOff,
    enc_layers: Vec<EncLayerOff>,
    enc_norm: NormOff,
    dec_layers: Vec<DecLayerOff>,
    dec_norm: NormOff,
    embed_off: usize,
    head: LinearOff,
    rotary_inv_freq: usize,
    rotary_cos: usize,
    rotary_sin: usize,
    rotary_table_len: usize,
    pipes: Pipes,
    work: Mutex<Work>,
}

impl fmt::Debug for MoonshineMetal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MoonshineMetal")
            .field("d", &self.spec.d)
            .field("heads", &self.spec.heads)
            .field("hd", &self.spec.hd)
            .field("enc_layers", &self.spec.encoder_layers)
            .field("dec_layers", &self.spec.decoder_layers)
            .field("vocab", &self.spec.vocab)
            .finish()
    }
}

fn load_norm(
    t: &Tensors,
    arena: &mut ArenaBuilder,
    name: &str,
    d: usize,
) -> Result<NormOff, String> {
    let w = arena.push_f32(&t.f32_len(&format!("{name}.weight"), d)?)?;
    let b_key = format!("{name}.bias");
    let b = if t.has(&b_key) {
        Some(arena.push_f32(&t.f32_len(&b_key, d)?)?)
    } else {
        None
    };
    Ok(NormOff { w, b })
}

fn load_linear(
    t: &Tensors,
    arena: &mut ArenaBuilder,
    parts: &[(&str, usize)],
    cols: usize,
) -> Result<LinearOff, String> {
    let mut total_rows = 0usize;
    for &(_, rows) in parts {
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| "MoonshineMetal: linear rows overflow".to_string())?;
    }
    let total = checked_prod(&[total_rows, cols], "linear_weight")?;
    let mut bits = Vec::with_capacity(total);
    for &(name, rows) in parts {
        let count = checked_prod(&[rows, cols], name)?;
        bits.extend(t.f16_bits(&format!("{name}.weight"), count)?);
    }
    let w = arena.push_f16(&bits)?;
    drop(bits);

    let any_bias = parts.iter().any(|(name, _)| t.has(&format!("{name}.bias")));
    let b = if any_bias {
        let mut bias = Vec::with_capacity(total_rows);
        for &(name, rows) in parts {
            let key = format!("{name}.bias");
            if t.has(&key) {
                bias.extend(t.f32_len(&key, rows)?);
            } else {
                bias.extend(std::iter::repeat_n(0.0f32, rows));
            }
        }
        Some(arena.push_f32(&bias)?)
    } else {
        None
    };
    Ok(LinearOff { w, b })
}

fn load_pipes(gpu: &MetalGpu, hd: usize) -> Result<Pipes, String> {
    let le64 = hd <= 64;
    let enc_attn_name = if le64 {
        "ms_enc_attn_half64"
    } else {
        "ms_enc_attn_half128"
    };
    let dec_self_name = if le64 {
        "ms_dec_self_attn_m64"
    } else {
        "ms_dec_self_attn_m128"
    };
    let dec_cross_name = if le64 {
        "ms_dec_cross_attn_m64"
    } else {
        "ms_dec_cross_attn_m128"
    };
    let gemv_names = [
        "ms_gemv_f16_m1",
        "ms_gemv_f16_m2",
        "ms_gemv_f16_m3",
        "ms_gemv_f16_m4",
        "ms_gemv_f16_m5",
        "ms_gemv_f16_m6",
        "ms_gemv_f16_m7",
        "ms_gemv_f16_m8",
    ];
    let gemv_m = [
        ms_pipeline(gpu, gemv_names[0])?,
        ms_pipeline(gpu, gemv_names[1])?,
        ms_pipeline(gpu, gemv_names[2])?,
        ms_pipeline(gpu, gemv_names[3])?,
        ms_pipeline(gpu, gemv_names[4])?,
        ms_pipeline(gpu, gemv_names[5])?,
        ms_pipeline(gpu, gemv_names[6])?,
        ms_pipeline(gpu, gemv_names[7])?,
    ];
    Ok(Pipes {
        conv_cols_f32_to_half: ms_pipeline(gpu, "ms_conv_cols_f32_to_half")?,
        conv_cols_half: ms_pipeline(gpu, "ms_conv_cols_half")?,
        gn_sum_partials: ms_pipeline(gpu, "ms_gn_sum_partials")?,
        gn_var_partials: ms_pipeline(gpu, "ms_gn_var_partials")?,
        gn_finalize: ms_pipeline(gpu, "ms_gn_finalize")?,
        groupnorm1_f32_to_half: ms_pipeline(gpu, "ms_groupnorm1_f32_to_half")?,
        ln_f32_to_half: ms_pipeline(gpu, "ms_ln_f32_to_half")?,
        gemm_32x32: ms_pipeline(gpu, "ms_gemm_f16_32x32")?,
        gemm_32x64: ms_pipeline(gpu, "ms_gemm_f16_32x64")?,
        gemm_64x64: ms_pipeline(gpu, "ms_gemm_f16_64x64")?,
        rope_interleaved: ms_pipeline(gpu, "ms_rope_interleaved_half")?,
        enc_attn: ms_pipeline(gpu, enc_attn_name)?,
        embed_lookup: ms_pipeline(gpu, "ms_embed_lookup")?,
        gemv_m,
        dec_mlp_act_f32_to_half: ms_pipeline(gpu, "ms_dec_mlp_act_f32_to_half")?,
        kv_reorder_append: ms_pipeline(gpu, "ms_kv_reorder_append")?,
        dec_self_attn: ms_pipeline(gpu, dec_self_name)?,
        dec_cross_attn: ms_pipeline(gpu, dec_cross_name)?,
    })
}

impl MoonshineMetal {
    pub(crate) fn load(t: &Tensors, spec: Spec) -> Result<Self, String> {
        let cache = validate_spec(spec)?;
        let gpu = MetalGpu::get()?;
        let (d, ffn) = (spec.d, spec.ffn);

        let mut arena = ArenaBuilder::default();
        let conv1 = load_linear(t, &mut arena, &[("model.encoder.conv1", d)], 127)?;
        let groupnorm_w = arena.push_f32(&t.f32_len("model.encoder.groupnorm.weight", d)?)?;
        let groupnorm_b = arena.push_f32(&t.f32_len("model.encoder.groupnorm.bias", d)?)?;
        let conv2 = load_linear(
            t,
            &mut arena,
            &[("model.encoder.conv2", 2 * d)],
            checked_prod(&[7, d], "conv2_in")?,
        )?;
        let conv3 = load_linear(
            t,
            &mut arena,
            &[("model.encoder.conv3", d)],
            checked_prod(&[6, d], "conv3_in")?,
        )?;

        let mut enc_layers = Vec::with_capacity(spec.encoder_layers);
        for i in 0..spec.encoder_layers {
            let p = format!("model.encoder.layers.{i}");
            let a = format!("{p}.self_attn");
            enc_layers.push(EncLayerOff {
                norm_attn: load_norm(t, &mut arena, &format!("{p}.input_layernorm"), d)?,
                qkv: load_linear(
                    t,
                    &mut arena,
                    &[
                        (&format!("{a}.q_proj"), d),
                        (&format!("{a}.k_proj"), d),
                        (&format!("{a}.v_proj"), d),
                    ],
                    d,
                )?,
                out: load_linear(t, &mut arena, &[(&format!("{a}.o_proj"), d)], d)?,
                norm_mlp: load_norm(t, &mut arena, &format!("{p}.post_attention_layernorm"), d)?,
                fc1: load_linear(t, &mut arena, &[(&format!("{p}.mlp.fc1"), ffn)], d)?,
                fc2: load_linear(t, &mut arena, &[(&format!("{p}.mlp.fc2"), d)], ffn)?,
            });
        }
        let enc_norm = load_norm(t, &mut arena, "model.encoder.layer_norm", d)?;

        let mut dec_layers = Vec::with_capacity(spec.decoder_layers);
        for i in 0..spec.decoder_layers {
            let p = format!("model.decoder.layers.{i}");
            let own = format!("{p}.self_attn");
            let cross = format!("{p}.encoder_attn");
            dec_layers.push(DecLayerOff {
                norm_self: load_norm(t, &mut arena, &format!("{p}.input_layernorm"), d)?,
                self_qkv: load_linear(
                    t,
                    &mut arena,
                    &[
                        (&format!("{own}.q_proj"), d),
                        (&format!("{own}.k_proj"), d),
                        (&format!("{own}.v_proj"), d),
                    ],
                    d,
                )?,
                self_out: load_linear(t, &mut arena, &[(&format!("{own}.o_proj"), d)], d)?,
                norm_cross: load_norm(t, &mut arena, &format!("{p}.post_attention_layernorm"), d)?,
                cross_q: load_linear(t, &mut arena, &[(&format!("{cross}.q_proj"), d)], d)?,
                cross_kv: load_linear(
                    t,
                    &mut arena,
                    &[
                        (&format!("{cross}.k_proj"), d),
                        (&format!("{cross}.v_proj"), d),
                    ],
                    d,
                )?,
                cross_out: load_linear(t, &mut arena, &[(&format!("{cross}.o_proj"), d)], d)?,
                norm_mlp: load_norm(t, &mut arena, &format!("{p}.final_layernorm"), d)?,
                fc1: load_linear(t, &mut arena, &[(&format!("{p}.mlp.fc1"), 2 * ffn)], d)?,
                fc2: load_linear(t, &mut arena, &[(&format!("{p}.mlp.fc2"), d)], ffn)?,
                layer_off: to_u32(
                    checked_prod(&[i, cache.layer_stride], "layer_off")?,
                    "layer_off",
                )?,
            });
        }
        let dec_norm = load_norm(t, &mut arena, "model.decoder.norm", d)?;

        let embed_elems = checked_prod(&[spec.vocab, d], "embed")?;
        let embed_bits = t.f16_bits("model.decoder.embed_tokens.weight", embed_elems)?;
        let embed_off = arena.push_f16(&embed_bits)?;
        drop(embed_bits);

        let head = if spec.tied {
            LinearOff {
                w: embed_off,
                b: None,
            }
        } else {
            load_linear(t, &mut arena, &[("proj_out", spec.vocab)], d)?
        };

        let rotary_half = spec.rotary_dims / 2;
        let rotary_table_len = if rotary_half > 0 {
            spec.max_tokens.max(1536)
        } else {
            0
        };
        let (rotary_inv_freq, rotary_cos, rotary_sin) = if rotary_half > 0 {
            let inv_freq: Vec<f32> = (0..rotary_half)
                .map(|i| {
                    spec.rope_base
                        .powf(-((2 * i) as f32) / spec.rotary_dims as f32)
                })
                .collect();
            let table_elems = checked_prod(&[rotary_table_len, rotary_half], "rotary_table")?;
            let mut cos_t = vec![0.0f32; table_elems];
            let mut sin_t = vec![0.0f32; table_elems];
            for pos in 0..rotary_table_len {
                let p = pos as f32;
                let row = pos * rotary_half;
                for (i, &freq) in inv_freq.iter().enumerate() {
                    let (s, c) = (p * freq).sin_cos();
                    cos_t[row + i] = c;
                    sin_t[row + i] = s;
                }
            }
            (
                arena.push_f32(&inv_freq)?,
                arena.push_f32(&cos_t)?,
                arena.push_f32(&sin_t)?,
            )
        } else {
            (0, 0, 0)
        };

        let weights = arena.finish(gpu, true)?;
        let pipes = load_pipes(gpu, spec.hd)?;

        let (cache_k, cache_v) = if cache.total_bytes > 0 {
            (
                Some(gpu.alloc_shared(cache.total_bytes, false)?),
                Some(gpu.alloc_shared(cache.total_bytes, false)?),
            )
        } else {
            (None, None)
        };

        let work = Work {
            cache_k,
            cache_v,
            gn_partials: gpu.alloc_shared(256 * 4, false)?,
            gn_stats: gpu.alloc_shared(16, false)?,
            tokens_u32: gpu.alloc_shared(MAX_BEAMS * 4, false)?,
            parents_u32: gpu.alloc_shared(MAX_BEAMS * 4, false)?,
            dec_x_f32: gpu.alloc_shared(checked_prod(&[MAX_BEAMS, d, 4], "dec_x")?, false)?,
            dec_xn_f16: gpu.alloc_shared(checked_prod(&[MAX_BEAMS, d, 2], "dec_xn")?, false)?,
            dec_qkv_f16: gpu
                .alloc_shared(checked_prod(&[MAX_BEAMS, 3, d, 2], "dec_qkv")?, false)?,
            dec_q_f16: gpu.alloc_shared(checked_prod(&[MAX_BEAMS, d, 2], "dec_q")?, false)?,
            dec_att_f16: gpu.alloc_shared(checked_prod(&[MAX_BEAMS, d, 2], "dec_att")?, false)?,
            dec_wide_f32: gpu
                .alloc_shared(checked_prod(&[MAX_BEAMS, 2, ffn, 4], "dec_wide")?, false)?,
            dec_gated_f16: gpu
                .alloc_shared(checked_prod(&[MAX_BEAMS, ffn, 2], "dec_gated")?, false)?,
            logits_f32: gpu
                .alloc_shared(checked_prod(&[MAX_BEAMS, spec.vocab, 4], "logits")?, false)?,
            samples_f32: None,
            cols_f16: None,
            enc_x_f32: None,
            enc_h_a_f16: None,
            enc_h_b_f16: None,
            enc_xn_f16: None,
            enc_qkv_f16: None,
            enc_att_f16: None,
            enc_ffn_f16: None,
            cross_kv_half: None,
            encoded_frames: 0,
            cur_bank: 0,
            cur_beams: 0,
            expected_pos: 0,
        };

        Ok(Self {
            gpu,
            spec,
            cache,
            weights,
            conv1,
            groupnorm_w,
            groupnorm_b,
            conv2,
            conv3,
            enc_layers,
            enc_norm,
            dec_layers,
            dec_norm,
            embed_off,
            head,
            rotary_inv_freq,
            rotary_cos,
            rotary_sin,
            rotary_table_len,
            pipes,
            work: Mutex::new(work),
        })
    }

    #[cfg(test)]
    pub(crate) fn encode_with_cross_kv(&self, samples: &[f32]) -> Result<usize, String> {
        let mut work = self.work.lock();
        self.encode_with_cross_kv_locked(&mut work, samples)
    }

    #[cfg(test)]
    pub(crate) fn start_decode(&self, bos: usize) -> Result<Buf, String> {
        let mut work = self.work.lock();
        let (buf, _) = self.decode_step_locked(&mut work, &[0], &[bos], 0, false)?;
        Ok(buf)
    }

    #[cfg(test)]
    pub(crate) fn step_beams(
        &self,
        parents: &[u32],
        tokens: &[usize],
        pos: usize,
    ) -> Result<Buf, String> {
        let mut work = self.work.lock();
        let (buf, _) = self.decode_step_locked(&mut work, parents, tokens, pos, true)?;
        Ok(buf)
    }

    pub(crate) fn generate(
        &self,
        samples: &[f32],
        bos: usize,
        eos: usize,
        limit: usize,
        beam_width: usize,
    ) -> Result<Vec<usize>, String> {
        if bos >= self.spec.vocab || eos >= self.spec.vocab {
            return Err("MoonshineMetal: bos or eos out of vocabulary range".into());
        }
        let width = beam_width.max(1);
        if width > MAX_BEAMS {
            return Err(format!(
                "MoonshineMetal: beam_width {width} exceeds max {MAX_BEAMS}"
            ));
        }
        let limit = limit.min(self.spec.max_tokens);
        if limit == 0 {
            return Ok(Vec::new());
        }

        let wall0 = Instant::now();
        let mut work = self.work.lock();
        let frames = self.encode_with_cross_kv_locked(&mut work, samples)?;
        let enc_elapsed_ms = wall0.elapsed().as_secs_f64() * 1000.0;

        let dec0 = Instant::now();
        let (logits, mut dec_gpu_s) = self.decode_step_locked(&mut work, &[0], &[bos], 0, false)?;

        if width == 1 {
            let mut ids = Vec::new();
            let mut cur_logits = logits;
            let mut pos = 1usize;
            loop {
                let token = argmax(&cur_logits);
                if token == eos {
                    break;
                }
                ids.push(token);
                if ids.len() == limit {
                    break;
                }
                let (next_logits, dt) =
                    self.decode_step_locked(&mut work, &[0], &[token], pos, true)?;
                dec_gpu_s += dt;
                cur_logits = next_logits;
                pos += 1;
            }
            if profile_enabled() {
                crate::log(&format!(
                    "metal moonshine: {:.2}s frames={frames} beams=1 tokens={} wall={:.2}ms (enc={:.2}ms dec_wall={:.2}ms dec_gpu={:.2}ms)",
                    samples.len() as f64 / crate::SAMPLE_RATE as f64,
                    ids.len(),
                    wall0.elapsed().as_secs_f64() * 1000.0,
                    enc_elapsed_ms,
                    dec0.elapsed().as_secs_f64() * 1000.0,
                    dec_gpu_s * 1000.0
                ));
            }
            return Ok(ids);
        }

        let vocab = self.spec.vocab;
        let mut pos = 1usize;
        let mut step_err: Option<String> = None;
        let mut steps_run = 0usize;
        let best = {
            let step = |states: &mut [u32], tokens: &[usize]| -> Buf {
                if step_err.is_some() {
                    let mut dummy = Buf::zeroed(states.len() * vocab);
                    for row in dummy.chunks_exact_mut(vocab) {
                        row[eos] = 1e6;
                    }
                    return dummy;
                }
                match self.decode_step_locked(&mut work, states, tokens, pos, true) {
                    Ok((buf, dt)) => {
                        dec_gpu_s += dt;
                        pos += 1;
                        steps_run += 1;
                        for (i, slot) in states.iter_mut().enumerate() {
                            *slot = i as u32;
                        }
                        buf
                    }
                    Err(err) => {
                        step_err = Some(err);
                        let mut dummy = Buf::zeroed(states.len() * vocab);
                        for row in dummy.chunks_exact_mut(vocab) {
                            row[eos] = 1e6;
                        }
                        dummy
                    }
                }
            };
            beam::search(
                (width, BEAM_RULES),
                (0u32, logits),
                (limit, eos),
                |_, _| {},
                step,
            )
        };
        if let Some(err) = step_err {
            return Err(err);
        }
        if profile_enabled() {
            crate::log(&format!(
                "metal moonshine: {:.2}s frames={frames} beams={width} steps={steps_run} tokens={} wall={:.2}ms (enc={:.2}ms dec_wall={:.2}ms dec_gpu={:.2}ms)",
                samples.len() as f64 / crate::SAMPLE_RATE as f64,
                best.tokens.len(),
                wall0.elapsed().as_secs_f64() * 1000.0,
                enc_elapsed_ms,
                dec0.elapsed().as_secs_f64() * 1000.0,
                dec_gpu_s * 1000.0
            ));
        }
        Ok(best.tokens)
    }

    fn encode_with_cross_kv_locked(
        &self,
        work: &mut Work,
        samples: &[f32],
    ) -> Result<usize, String> {
        self.gpu.check_alive()?;
        if samples.len() < CONV_LEAST_SAMPLES {
            return Err(format!(
                "MoonshineMetal: clip has {} samples, need at least {CONV_LEAST_SAMPLES}",
                samples.len()
            ));
        }
        let d = self.spec.d;
        let ffn = self.spec.ffn;
        let l1 = (samples.len() - 127) / 64 + 1;
        let l2 = (l1 - 7) / 3 + 1;
        let frames = (l2 - 3) / 2 + 1;
        if l1 == 0 || l2 == 0 || frames == 0 {
            return Err("MoonshineMetal: conv stem collapsed to 0 frames".into());
        }

        let _ = to_u32(samples.len(), "samples")?;
        let _ = to_i32(l1, "l1")?;
        let _ = to_i32(l2, "l2")?;
        let _ = to_i32(frames, "frames")?;
        let total_gn = checked_prod(&[l1, d], "gn_total")?;
        let _ = to_u32(total_gn, "gn_total")?;

        let cols1_elems = checked_prod(&[l1, 127], "cols1")?;
        let cols2_elems = checked_prod(&[l2, 7 * d], "cols2")?;
        let cols3_elems = checked_prod(&[frames, 6 * d], "cols3")?;
        let _ = to_u32(cols1_elems, "cols1")?;
        let _ = to_u32(cols2_elems, "cols2")?;
        let _ = to_u32(cols3_elems, "cols3")?;
        let max_cols_elems = cols1_elems.max(cols2_elems).max(cols3_elems);

        let samples_bytes = checked_prod(&[samples.len(), 4], "samples_bytes")?;
        let cols_bytes = checked_prod(&[max_cols_elems, 2], "cols_bytes")?;
        let enc_x_bytes = checked_prod(&[l1.max(frames), d, 4], "enc_x_bytes")?;
        let h_a_bytes = checked_prod(&[l1, d, 2], "h_a_bytes")?;
        let h_b_bytes = checked_prod(&[l2, 2 * d, 2], "h_b_bytes")?;
        let xn_bytes = checked_prod(&[frames, d, 2], "enc_xn_bytes")?;

        Work::ensure(&mut work.samples_f32, self.gpu, samples_bytes)?.write_pod(0, samples);
        Work::ensure(&mut work.cols_f16, self.gpu, cols_bytes)?;
        Work::ensure(&mut work.enc_x_f32, self.gpu, enc_x_bytes)?;
        Work::ensure(&mut work.enc_h_a_f16, self.gpu, h_a_bytes)?;
        Work::ensure(&mut work.enc_h_b_f16, self.gpu, h_b_bytes)?;
        Work::ensure(&mut work.enc_xn_f16, self.gpu, xn_bytes)?;

        if !self.enc_layers.is_empty() {
            let qkv_bytes = checked_prod(&[frames, 3 * d, 2], "enc_qkv_bytes")?;
            let att_bytes = checked_prod(&[frames, d, 2], "enc_att_bytes")?;
            let ffn_bytes = checked_prod(&[frames, ffn, 2], "enc_ffn_bytes")?;
            Work::ensure(&mut work.enc_qkv_f16, self.gpu, qkv_bytes)?;
            Work::ensure(&mut work.enc_att_f16, self.gpu, att_bytes)?;
            Work::ensure(&mut work.enc_ffn_f16, self.gpu, ffn_bytes)?;
        }

        let cross_layer_bytes = checked_prod(&[frames, 2 * d, 2], "cross_layer_bytes")?;
        if !self.dec_layers.is_empty() {
            let cross_total_bytes =
                checked_prod(&[self.dec_layers.len(), cross_layer_bytes], "cross_total")?;
            Work::ensure(&mut work.cross_kv_half, self.gpu, cross_total_bytes)?;
        }

        let samples_f32 = work.samples_f32.as_ref().expect("allocated");
        let cols_f16 = work.cols_f16.as_ref().expect("allocated");
        let enc_x_f32 = work.enc_x_f32.as_ref().expect("allocated");
        let enc_h_a_f16 = work.enc_h_a_f16.as_ref().expect("allocated");
        let enc_h_b_f16 = work.enc_h_b_f16.as_ref().expect("allocated");
        let enc_xn_f16 = work.enc_xn_f16.as_ref().expect("allocated");

        let wall0 = Instant::now();
        let cb = self.gpu.command_buffer()?;
        let enc = MetalGpu::compute_encoder(&cb)?;

        // 1. Conv1: im2col(127, 64, 0) + GEMM -> tanh(f32)
        self.encode_conv_cols(
            &enc,
            false,
            samples_f32,
            cols_f16,
            samples.len(),
            1,
            l1,
            127,
            64,
            0,
        );
        self.encode_gemm(
            &enc,
            (cols_f16, 0),
            self.conv1,
            (enc_x_f32, 0),
            l1,
            d,
            127,
            MS_EPI_TANH_F32,
            1.0,
        );

        // 2. 1-group GroupNorm over all l1 * d elements (two-pass mean + variance) -> f16
        let num_tg = total_gn.div_ceil(256).clamp(1, 256);
        let reduce_params = MsGnReduceParams {
            total: total_gn as u32,
            num_tg: num_tg as u32,
            pad0: 0,
            pad1: 0,
        };
        enc.setComputePipelineState(&self.pipes.gn_sum_partials);
        set_buf(&enc, enc_x_f32, 0, 0);
        set_buf(&enc, &work.gn_partials, 0, 1);
        set_bytes(&enc, &reduce_params, 2);
        dispatch_tg(&enc, (num_tg, 1, 1), (256, 1, 1));

        let fin_mean = MsGnFinalizeParams {
            num_partials: num_tg as u32,
            total: total_gn as u32,
            mode: 0,
            eps: NORM_EPS,
        };
        enc.setComputePipelineState(&self.pipes.gn_finalize);
        set_buf(&enc, &work.gn_partials, 0, 0);
        set_buf(&enc, &work.gn_stats, 0, 1);
        set_bytes(&enc, &fin_mean, 2);
        dispatch_tg(&enc, (1, 1, 1), (256, 1, 1));

        enc.setComputePipelineState(&self.pipes.gn_var_partials);
        set_buf(&enc, enc_x_f32, 0, 0);
        set_buf(&enc, &work.gn_stats, 0, 1);
        set_buf(&enc, &work.gn_partials, 0, 2);
        set_bytes(&enc, &reduce_params, 3);
        dispatch_tg(&enc, (num_tg, 1, 1), (256, 1, 1));

        let fin_var = MsGnFinalizeParams {
            num_partials: num_tg as u32,
            total: total_gn as u32,
            mode: 1,
            eps: NORM_EPS,
        };
        enc.setComputePipelineState(&self.pipes.gn_finalize);
        set_buf(&enc, &work.gn_partials, 0, 0);
        set_buf(&enc, &work.gn_stats, 0, 1);
        set_bytes(&enc, &fin_var, 2);
        dispatch_tg(&enc, (1, 1, 1), (256, 1, 1));

        let gn_apply = MsGnApplyParams {
            total: total_gn as u32,
            d: d as u32,
            pad0: 0,
            pad1: 0,
        };
        enc.setComputePipelineState(&self.pipes.groupnorm1_f32_to_half);
        set_buf(&enc, enc_x_f32, 0, 0);
        set_buf(&enc, &work.gn_stats, 0, 1);
        set_buf(&enc, &self.weights, self.groupnorm_w, 2);
        set_buf(&enc, &self.weights, self.groupnorm_b, 3);
        set_buf(&enc, enc_h_a_f16, 0, 4);
        set_bytes(&enc, &gn_apply, 5);
        dispatch_tg(&enc, (total_gn.div_ceil(256), 1, 1), (256, 1, 1));

        // 3. Conv2(7, 3) -> Gelu::Exact(half), Conv3(3, 2) -> Gelu::Exact(f32)
        self.encode_conv_cols(&enc, true, enc_h_a_f16, cols_f16, l1, d, l2, 7, 3, 0);
        self.encode_gemm(
            &enc,
            (cols_f16, 0),
            self.conv2,
            (enc_h_b_f16, 0),
            l2,
            2 * d,
            7 * d,
            MS_EPI_GELU_EXACT_HALF,
            1.0,
        );
        self.encode_conv_cols(
            &enc,
            true,
            enc_h_b_f16,
            cols_f16,
            l2,
            2 * d,
            frames,
            3,
            2,
            0,
        );
        self.encode_gemm(
            &enc,
            (cols_f16, 0),
            self.conv3,
            (enc_x_f32, 0),
            frames,
            d,
            6 * d,
            MS_EPI_GELU_EXACT_F32,
            1.0,
        );

        // 4. Transformer encoder blocks
        if !self.enc_layers.is_empty() {
            let enc_qkv_f16 = work.enc_qkv_f16.as_ref().expect("allocated");
            let enc_att_f16 = work.enc_att_f16.as_ref().expect("allocated");
            let enc_ffn_f16 = work.enc_ffn_f16.as_ref().expect("allocated");
            let gelu_epi = if self.spec.gelu_tanh {
                MS_EPI_GELU_TANH_HALF
            } else {
                MS_EPI_GELU_EXACT_HALF
            };
            let attn_params = MsEncAttnParams {
                frames: frames as u32,
                d: d as u32,
                heads: self.spec.heads as u32,
                hd: self.spec.hd as u32,
            };

            for layer in &self.enc_layers {
                self.encode_norm(&enc, enc_x_f32, layer.norm_attn, enc_xn_f16, frames, d);
                self.encode_gemm(
                    &enc,
                    (enc_xn_f16, 0),
                    layer.qkv,
                    (enc_qkv_f16, 0),
                    frames,
                    3 * d,
                    d,
                    MS_EPI_HALF,
                    1.0,
                );
                self.encode_rope(&enc, enc_qkv_f16, frames, 3 * d, d, 0, 1);

                enc.setComputePipelineState(&self.pipes.enc_attn);
                set_buf(&enc, enc_qkv_f16, 0, 0);
                set_buf(&enc, enc_att_f16, 0, 1);
                set_bytes(&enc, &attn_params, 2);
                dispatch_tg(&enc, (frames.div_ceil(4), self.spec.heads, 1), (128, 1, 1));

                self.encode_gemm(
                    &enc,
                    (enc_att_f16, 0),
                    layer.out,
                    (enc_x_f32, 0),
                    frames,
                    d,
                    d,
                    MS_EPI_RESIDUAL_F32,
                    1.0,
                );

                self.encode_norm(&enc, enc_x_f32, layer.norm_mlp, enc_xn_f16, frames, d);
                self.encode_gemm(
                    &enc,
                    (enc_xn_f16, 0),
                    layer.fc1,
                    (enc_ffn_f16, 0),
                    frames,
                    ffn,
                    d,
                    gelu_epi,
                    1.0,
                );
                self.encode_gemm(
                    &enc,
                    (enc_ffn_f16, 0),
                    layer.fc2,
                    (enc_x_f32, 0),
                    frames,
                    d,
                    ffn,
                    MS_EPI_RESIDUAL_F32,
                    1.0,
                );
            }
        }

        // 5. Final encoder norm + decoder cross_kv projections
        self.encode_norm(&enc, enc_x_f32, self.enc_norm, enc_xn_f16, frames, d);
        if !self.dec_layers.is_empty() {
            let cross_kv_half = work.cross_kv_half.as_ref().expect("allocated");
            for (l, layer) in self.dec_layers.iter().enumerate() {
                self.encode_gemm(
                    &enc,
                    (enc_xn_f16, 0),
                    layer.cross_kv,
                    (cross_kv_half, l * cross_layer_bytes),
                    frames,
                    2 * d,
                    d,
                    MS_EPI_HALF,
                    1.0,
                );
            }
        }

        enc.finish();
        let gpu_sec = super::MetalGpu::commit(cb).wait()?;
        if profile_enabled() {
            crate::log(&format!(
                "metal moonshine encode_with_cross_kv: frames={frames} wall={:.2}ms gpu={:.2}ms",
                wall0.elapsed().as_secs_f64() * 1000.0,
                gpu_sec * 1000.0
            ));
        }

        work.encoded_frames = frames;
        work.cur_bank = 0;
        work.cur_beams = 0;
        work.expected_pos = 0;
        Ok(frames)
    }

    fn decode_step_locked(
        &self,
        work: &mut Work,
        parents: &[u32],
        tokens: &[usize],
        pos: usize,
        is_step: bool,
    ) -> Result<(Buf, f64), String> {
        self.gpu.check_alive()?;
        let frames = work.encoded_frames;
        if frames == 0 {
            return Err("MoonshineMetal: decode called before encode_with_cross_kv".into());
        }
        let m = tokens.len();
        if m == 0 || m > MAX_BEAMS {
            return Err(format!(
                "MoonshineMetal: beam batch size {m} must be in 1..={MAX_BEAMS}"
            ));
        }
        if parents.len() != m {
            return Err(format!(
                "MoonshineMetal: parents len {} != tokens len {m}",
                parents.len()
            ));
        }
        if pos >= self.spec.max_tokens {
            return Err(format!(
                "MoonshineMetal: decode position {pos} exceeds max_tokens {}",
                self.spec.max_tokens
            ));
        }
        if is_step {
            if pos != work.expected_pos {
                return Err(format!(
                    "MoonshineMetal: expected decode position {}, got {pos}",
                    work.expected_pos
                ));
            }
            for &p in parents {
                if (p as usize) >= work.cur_beams {
                    return Err(format!(
                        "MoonshineMetal: parent beam {p} >= live beams {}",
                        work.cur_beams
                    ));
                }
            }
        }
        for &tok in tokens {
            if tok >= self.spec.vocab {
                return Err(format!(
                    "MoonshineMetal: token {tok} >= vocab {}",
                    self.spec.vocab
                ));
            }
        }

        let (src_bank, dst_bank, copy_past) = if !is_step {
            (0usize, 0usize, false)
        } else {
            let src = work.cur_bank;
            let identity = parents.iter().enumerate().all(|(b, &p)| p as usize == b);
            if identity {
                (src, src, false)
            } else {
                (src, 1 - src, true)
            }
        };

        let mut tok_u32 = [0u32; MAX_BEAMS];
        for (dst, &src) in tok_u32.iter_mut().zip(tokens.iter()) {
            *dst = src as u32;
        }
        work.tokens_u32.write_pod(0, &tok_u32[..m]);
        if copy_past {
            work.parents_u32.write_pod(0, parents);
        }

        let (d, ffn, heads, hd, vocab) = (
            self.spec.d,
            self.spec.ffn,
            self.spec.heads,
            self.spec.hd,
            self.spec.vocab,
        );
        let hd_tg = hd.clamp(32, 128).next_power_of_two();
        let cross_layer_bytes = frames * 2 * d * 2;
        let bank_off_u32 = to_u32(dst_bank * self.cache.bank_stride, "bank_off")?;

        let cb = self.gpu.command_buffer()?;
        let enc = MetalGpu::compute_encoder(&cb)?;

        // 1. Token embedding lookup -> dec_x_f32
        let embed_params = MsEmbedParams {
            m: m as u32,
            d: d as u32,
            pad0: 0,
            pad1: 0,
        };
        enc.setComputePipelineState(&self.pipes.embed_lookup);
        set_buf(&enc, &self.weights, self.embed_off, 0);
        set_buf(&enc, &work.tokens_u32, 0, 1);
        set_buf(&enc, &work.dec_x_f32, 0, 2);
        set_bytes(&enc, &embed_params, 3);
        dispatch_tg(&enc, ((m * d).div_ceil(256), 1, 1), (256, 1, 1));

        // 2. Decoder layers
        if let Some(first) = self.dec_layers.first() {
            let cache_k = work.cache_k.as_ref().expect("allocated");
            let cache_v = work.cache_v.as_ref().expect("allocated");
            let cross_kv_half = work.cross_kv_half.as_ref().expect("allocated");
            self.encode_norm(
                &enc,
                &work.dec_x_f32,
                first.norm_self,
                &work.dec_xn_f16,
                m,
                d,
            );

            let mlp_act_params = MsMlpActParams {
                m: m as u32,
                ffn: ffn as u32,
                pad0: 0,
                pad1: 0,
            };
            let cross_params = MsDecCrossAttnParams {
                m: m as u32,
                heads: heads as u32,
                hd: hd as u32,
                d: d as u32,
                frames: frames as u32,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };

            for (l, layer) in self.dec_layers.iter().enumerate() {
                self.encode_gemv(
                    &enc,
                    m,
                    &work.dec_xn_f16,
                    layer.self_qkv,
                    &work.dec_qkv_f16,
                    3 * d,
                    d,
                    MS_EPI_HALF,
                );
                self.encode_rope(&enc, &work.dec_qkv_f16, m, 3 * d, d, pos, 0);

                let kv_params = MsKvAppendParams {
                    m: m as u32,
                    heads: heads as u32,
                    hd: hd as u32,
                    d: d as u32,
                    pos: pos as u32,
                    t_base: if copy_past { 0 } else { pos as u32 },
                    src_bank: src_bank as u32,
                    dst_bank: dst_bank as u32,
                    bank_stride: self.cache.bank_stride as u32,
                    beam_stride: self.cache.beam_stride as u32,
                    layer_off: layer.layer_off,
                    head_stride: self.cache.head_stride as u32,
                };
                enc.setComputePipelineState(&self.pipes.kv_reorder_append);
                set_buf(&enc, &work.dec_qkv_f16, 0, 0);
                set_buf(&enc, &work.parents_u32, 0, 1);
                set_buf(&enc, cache_k, 0, 2);
                set_buf(&enc, cache_v, 0, 3);
                set_bytes(&enc, &kv_params, 4);
                dispatch_tg(
                    &enc,
                    (if copy_past { (pos + 1).div_ceil(32) } else { 1 }, heads, m),
                    (hd_tg, 1, 1),
                );

                let self_params = MsDecSelfAttnParams {
                    m: m as u32,
                    heads: heads as u32,
                    hd: hd as u32,
                    d: d as u32,
                    nkeys: (pos + 1) as u32,
                    bank_off: bank_off_u32,
                    beam_stride: self.cache.beam_stride as u32,
                    layer_off: layer.layer_off,
                    head_stride: self.cache.head_stride as u32,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                };
                enc.setComputePipelineState(&self.pipes.dec_self_attn);
                set_buf(&enc, &work.dec_qkv_f16, 0, 0);
                set_buf(&enc, cache_k, 0, 1);
                set_buf(&enc, cache_v, 0, 2);
                set_buf(&enc, &work.dec_att_f16, 0, 3);
                set_bytes(&enc, &self_params, 4);
                dispatch_tg(&enc, (heads, m, 1), (128, 1, 1));

                self.encode_gemv(
                    &enc,
                    m,
                    &work.dec_att_f16,
                    layer.self_out,
                    &work.dec_x_f32,
                    d,
                    d,
                    MS_EPI_RESIDUAL_F32,
                );
                self.encode_norm(
                    &enc,
                    &work.dec_x_f32,
                    layer.norm_cross,
                    &work.dec_xn_f16,
                    m,
                    d,
                );

                self.encode_gemv(
                    &enc,
                    m,
                    &work.dec_xn_f16,
                    layer.cross_q,
                    &work.dec_q_f16,
                    d,
                    d,
                    MS_EPI_HALF,
                );
                enc.setComputePipelineState(&self.pipes.dec_cross_attn);
                set_buf(&enc, &work.dec_q_f16, 0, 0);
                set_buf(&enc, cross_kv_half, l * cross_layer_bytes, 1);
                set_buf(&enc, &work.dec_att_f16, 0, 2);
                set_bytes(&enc, &cross_params, 3);
                dispatch_tg(&enc, (heads, m, 1), (128, 1, 1));

                self.encode_gemv(
                    &enc,
                    m,
                    &work.dec_att_f16,
                    layer.cross_out,
                    &work.dec_x_f32,
                    d,
                    d,
                    MS_EPI_RESIDUAL_F32,
                );
                self.encode_norm(
                    &enc,
                    &work.dec_x_f32,
                    layer.norm_mlp,
                    &work.dec_xn_f16,
                    m,
                    d,
                );

                self.encode_gemv(
                    &enc,
                    m,
                    &work.dec_xn_f16,
                    layer.fc1,
                    &work.dec_wide_f32,
                    2 * ffn,
                    d,
                    MS_EPI_F32,
                );
                enc.setComputePipelineState(&self.pipes.dec_mlp_act_f32_to_half);
                set_buf(&enc, &work.dec_wide_f32, 0, 0);
                set_buf(&enc, &work.dec_gated_f16, 0, 1);
                set_bytes(&enc, &mlp_act_params, 2);
                dispatch_tg(&enc, ((m * ffn).div_ceil(256), 1, 1), (256, 1, 1));

                self.encode_gemv(
                    &enc,
                    m,
                    &work.dec_gated_f16,
                    layer.fc2,
                    &work.dec_x_f32,
                    d,
                    ffn,
                    MS_EPI_RESIDUAL_F32,
                );

                let next_norm = self
                    .dec_layers
                    .get(l + 1)
                    .map_or(self.dec_norm, |next| next.norm_self);
                self.encode_norm(&enc, &work.dec_x_f32, next_norm, &work.dec_xn_f16, m, d);
            }
        } else {
            self.encode_norm(&enc, &work.dec_x_f32, self.dec_norm, &work.dec_xn_f16, m, d);
        }

        // 3. Output head -> [m, vocab] f32 logits
        self.encode_gemv(
            &enc,
            m,
            &work.dec_xn_f16,
            self.head,
            &work.logits_f32,
            vocab,
            d,
            MS_EPI_F32,
        );

        enc.finish();
        let gpu_sec = super::MetalGpu::commit(cb).wait()?;
        work.cur_bank = dst_bank;
        work.cur_beams = m;
        work.expected_pos = pos + 1;

        let mut out = Buf::scratch(m * vocab);
        work.logits_f32.read_pod(0, &mut out);
        Ok((out, gpu_sec))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_conv_cols(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        from_half: bool,
        x: &MetalBuf,
        cols: &MetalBuf,
        in_len: usize,
        in_ch: usize,
        out_len: usize,
        ksize: usize,
        stride: usize,
        pad: usize,
    ) {
        let total = out_len * in_ch * ksize;
        if total == 0 {
            return;
        }
        let params = MsConvColsParams {
            in_len: in_len as u32,
            in_ch: in_ch as u32,
            out_len: out_len as u32,
            ksize: ksize as u32,
            stride: stride as u32,
            pad: pad as u32,
            pad0: 0,
            pad1: 0,
        };
        let pipe = if from_half {
            &self.pipes.conv_cols_half
        } else {
            &self.pipes.conv_cols_f32_to_half
        };
        enc.setComputePipelineState(pipe);
        set_buf(enc, x, 0, 0);
        set_buf(enc, cols, 0, 1);
        set_bytes(enc, &params, 2);
        dispatch_tg(enc, (total.div_ceil(256), 1, 1), (256, 1, 1));
    }

    fn encode_norm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuf,
        norm: NormOff,
        y: &MetalBuf,
        rows: usize,
        d: usize,
    ) {
        if rows == 0 || d == 0 {
            return;
        }
        let params = MsNormParams {
            rows: rows as u32,
            d: d as u32,
            eps: NORM_EPS,
            flags: u32::from(norm.b.is_some()),
        };
        enc.setComputePipelineState(&self.pipes.ln_f32_to_half);
        set_buf(enc, x, 0, 0);
        set_buf(enc, &self.weights, norm.w, 1);
        match norm.b {
            Some(off) => set_buf(enc, &self.weights, off, 2),
            None => set_buf(enc, self.gpu.dummy(), 0, 2),
        }
        set_buf(enc, y, 0, 3);
        set_bytes(enc, &params, 4);
        let tpg = d.clamp(32, 256).next_power_of_two();
        dispatch_tg(enc, (rows, 1, 1), (tpg, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: (&MetalBuf, usize),
        lin: LinearOff,
        out: (&MetalBuf, usize),
        m: usize,
        n: usize,
        k: usize,
        epi: u32,
        scale: f32,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        let (tm, tn, pipe) = if m >= 256 && n >= 256 {
            (64usize, 64usize, &self.pipes.gemm_64x64)
        } else if n >= 64 && (m.div_ceil(32) * n.div_ceil(64) >= 48 || n >= 512) {
            (32usize, 64usize, &self.pipes.gemm_32x64)
        } else {
            (32usize, 32usize, &self.pipes.gemm_32x32)
        };
        let params = MsGemmParams {
            m: m as i32,
            n: n as i32,
            k: k as i32,
            epi,
            has_bias: u32::from(lin.b.is_some()),
            scale,
            pad0: 0,
            pad1: 0,
        };
        enc.setComputePipelineState(pipe);
        set_buf(enc, x.0, x.1, 0);
        set_buf(enc, &self.weights, lin.w, 1);
        match lin.b {
            Some(off) => set_buf(enc, &self.weights, off, 2),
            None => set_buf(enc, self.gpu.dummy(), 0, 2),
        }
        set_buf(enc, out.0, out.1, 3);
        set_bytes(enc, &params, 4);
        dispatch_tg(enc, (n.div_ceil(tn), m.div_ceil(tm), 1), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rope(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        qkv: &MetalBuf,
        rows: usize,
        row_stride: usize,
        k_off: usize,
        pos_offset: usize,
        pos_step: usize,
    ) {
        let rotary_half = self.spec.rotary_dims / 2;
        if rotary_half == 0 || rows == 0 {
            return;
        }
        let params = MsRopeParams {
            rows: rows as u32,
            row_stride: row_stride as u32,
            k_off: k_off as u32,
            heads: self.spec.heads as u32,
            hd: self.spec.hd as u32,
            rotary_half: rotary_half as u32,
            pos_offset: pos_offset as u32,
            pos_step: pos_step as u32,
            table_len: self.rotary_table_len as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.setComputePipelineState(&self.pipes.rope_interleaved);
        set_buf(enc, qkv, 0, 0);
        set_buf(enc, &self.weights, self.rotary_cos, 1);
        set_buf(enc, &self.weights, self.rotary_sin, 2);
        set_buf(enc, &self.weights, self.rotary_inv_freq, 3);
        set_bytes(enc, &params, 4);
        let tg_x = rotary_half.clamp(32, 64).next_power_of_two();
        dispatch_tg(enc, (rows, 2 * self.spec.heads, 1), (tg_x, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        m: usize,
        x: &MetalBuf,
        lin: LinearOff,
        out: &MetalBuf,
        n: usize,
        k: usize,
        epi: u32,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        let pipe = &self.pipes.gemv_m[m - 1];
        let params = MsGemvParams {
            n: n as i32,
            k: k as i32,
            epi,
            has_bias: u32::from(lin.b.is_some()),
        };
        enc.setComputePipelineState(pipe);
        set_buf(enc, &self.weights, lin.w, 0);
        set_buf(enc, x, 0, 1);
        match lin.b {
            Some(off) => set_buf(enc, &self.weights, off, 2),
            None => set_buf(enc, self.gpu.dummy(), 0, 2),
        }
        set_buf(enc, out, 0, 3);
        set_bytes(enc, &params, 4);
        dispatch_tg(enc, (n.div_ceil(4), 1, 1), (128, 1, 1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::activation;
    use crate::cpu::fgemm;
    use crate::cpu::tensors::f32_to_f16;
    use crate::layers::{attention, conv_columns, Gelu, HeadMajor, Norm, Rotary};
    use crate::{Device, Precision};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn test_gpu() -> Option<&'static MetalGpu> {
        let require = std::env::var("TRIT_TEST_REQUIRE_GPU").as_deref() == Ok("1");
        match MetalGpu::get() {
            Ok(g) => Some(g),
            Err(err) if require => {
                panic!("TRIT_TEST_REQUIRE_GPU=1 but MetalGpu unavailable: {err}")
            }
            Err(_) => None,
        }
    }

    fn det_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_add(0x9E37_79B9);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let u = (x & 0xFFFF) as f32 / 32768.0 - 1.0;
                u * scale
            })
            .collect()
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
        assert_eq!(got.len(), want.len(), "{tag}: len mismatch");
        let mut max_err = 0.0f32;
        let mut max_idx = 0usize;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(g.is_finite(), "{tag}: non-finite at {i}: {g}");
            let e = (g - w).abs();
            if e > max_err {
                max_err = e;
                max_idx = i;
            }
        }
        assert!(
            max_err <= tol,
            "{tag}: max_err={max_err} > {tol} at {max_idx} (got={}, want={})",
            got[max_idx],
            want[max_idx]
        );
    }

    struct TempDir(std::path::PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_safetensors_dir(tensors: &[(&str, Vec<usize>, Vec<f32>)]) -> TempDir {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "trit_moonshine_metal_test_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp test dir");

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, values) in tensors {
            let start = data.len();
            for &v in values {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file_bytes).expect("write safetensors");
        TempDir(dir)
    }

    fn base_spec() -> Spec {
        Spec {
            d: 288,
            ffn: 1152,
            heads: 8,
            hd: 36,
            encoder_layers: 6,
            decoder_layers: 6,
            vocab: 32768,
            max_tokens: 194,
            rotary_dims: 32,
            rope_base: 10_000.0,
            gelu_tanh: false,
            tied: true,
        }
    }

    #[test]
    fn moonshine_param_struct_sizes_match_msl() {
        assert_eq!(std::mem::size_of::<MsConvColsParams>(), 32);
        assert_eq!(std::mem::size_of::<MsGnReduceParams>(), 16);
        assert_eq!(std::mem::size_of::<MsGnFinalizeParams>(), 16);
        assert_eq!(std::mem::size_of::<MsGnApplyParams>(), 16);
        assert_eq!(std::mem::size_of::<MsNormParams>(), 16);
        assert_eq!(std::mem::size_of::<MsGemmParams>(), 32);
        assert_eq!(std::mem::size_of::<MsRopeParams>(), 48);
        assert_eq!(std::mem::size_of::<MsEncAttnParams>(), 16);
        assert_eq!(std::mem::size_of::<MsEmbedParams>(), 16);
        assert_eq!(std::mem::size_of::<MsGemvParams>(), 16);
        assert_eq!(std::mem::size_of::<MsMlpActParams>(), 16);
        assert_eq!(std::mem::size_of::<MsKvAppendParams>(), 48);
        assert_eq!(std::mem::size_of::<MsDecSelfAttnParams>(), 48);
        assert_eq!(std::mem::size_of::<MsDecCrossAttnParams>(), 32);
    }

    #[test]
    fn validate_spec_rejects_invalid_shapes() {
        assert!(validate_spec(base_spec()).is_ok());

        for mutate in [
            (|s: &mut Spec| s.d = 0) as fn(&mut Spec),
            |s| s.ffn = 0,
            |s| s.heads = 0,
            |s| s.hd = 0,
            |s| s.vocab = 0,
            |s| s.max_tokens = 0,
            |s| s.d += 1,
            |s| {
                s.hd = 129;
                s.d = s.heads * s.hd;
            },
            |s| s.rotary_dims = 33,
            |s| s.rotary_dims = 38,
            |s| s.max_tokens = MAX_TOKENS_CAP + 1,
            |s| s.rope_base = 0.0,
            |s| s.rope_base = f32::NAN,
        ] {
            let mut s = base_spec();
            mutate(&mut s);
            assert!(validate_spec(s).is_err());
        }
    }

    #[test]
    fn metal_moonshine_norm_and_residual_norm_match_cpu() {
        let Some(gpu) = test_gpu() else { return };
        let _guard = crate::gpu::test_lock();

        let (rows, d) = (5usize, 72usize);
        let x_init = det_vec(rows * d, 51, 1.0);
        let res = det_vec(rows * d, 52, 0.4);
        let w = det_vec(d, 53, 0.2)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>();
        let b = det_vec(d, 54, 0.1);

        let p_ln = ms_pipeline(gpu, "ms_ln_f32_to_half").unwrap();
        let p_res_ln = ms_pipeline(gpu, "ms_res_ln_f32_to_half").unwrap();

        let norm_cpu = Norm::new(w.clone(), b.clone(), NORM_EPS);
        let want_ln = norm_cpu.apply(&x_init, d);

        let mut x_cpu_res = x_init.clone();
        let want_res_ln = norm_cpu.residual(&mut x_cpu_res, &res, 1.0);

        let b_x = gpu.upload_pod(&x_init, false).unwrap();
        let b_res = gpu.upload_pod(&res, false).unwrap();
        let b_w = gpu.upload_pod(&w, false).unwrap();
        let b_b = gpu.upload_pod(&b, false).unwrap();
        let b_y1 = gpu.alloc_shared(rows * d * 2, false).unwrap();
        let b_y2 = gpu.alloc_shared(rows * d * 2, false).unwrap();

        let cb = gpu.command_buffer().unwrap();
        let enc = MetalGpu::compute_encoder(&cb).unwrap();
        let params = MsNormParams {
            rows: rows as u32,
            d: d as u32,
            eps: NORM_EPS,
            flags: 1,
        };
        enc.setComputePipelineState(&p_ln);
        set_buf(&enc, &b_x, 0, 0);
        set_buf(&enc, &b_w, 0, 1);
        set_buf(&enc, &b_b, 0, 2);
        set_buf(&enc, &b_y1, 0, 3);
        set_bytes(&enc, &params, 4);
        dispatch_tg(&enc, (rows, 1, 1), (128, 1, 1));

        enc.setComputePipelineState(&p_res_ln);
        set_buf(&enc, &b_x, 0, 0);
        set_buf(&enc, &b_res, 0, 1);
        set_buf(&enc, &b_w, 0, 2);
        set_buf(&enc, &b_b, 0, 3);
        set_buf(&enc, &b_y2, 0, 4);
        set_bytes(&enc, &params, 5);
        dispatch_tg(&enc, (rows, 1, 1), (128, 1, 1));
        enc.finish();
        let _ = MetalGpu::commit(cb).wait().unwrap();

        let mut y1_bits = vec![0u16; rows * d];
        let mut y2_bits = vec![0u16; rows * d];
        let mut x_got = vec![0.0f32; rows * d];
        b_y1.read_pod(0, &mut y1_bits);
        b_y2.read_pod(0, &mut y2_bits);
        b_x.read_pod(0, &mut x_got);
        let y1: Vec<f32> = y1_bits
            .into_iter()
            .map(crate::cpu::tensors::f16_to_f32)
            .collect();
        let y2: Vec<f32> = y2_bits
            .into_iter()
            .map(crate::cpu::tensors::f16_to_f32)
            .collect();
        assert_close(&y1, &want_ln, 3e-3, "ms_ln_f32_to_half");
        assert_close(&x_got, &x_cpu_res, 1e-5, "ms_res_ln residual update");
        assert_close(&y2, &want_res_ln, 3e-3, "ms_res_ln_f32_to_half");
    }

    #[test]
    fn metal_moonshine_conv_stem_and_groupnorm1_match_cpu() {
        let Some(gpu) = test_gpu() else { return };
        let _guard = crate::gpu::test_lock();

        let d = 72usize;
        let samples_len = 2_000usize;
        let samples = det_vec(samples_len, 11, 0.8);
        let l1 = (samples_len - 127) / 64 + 1;
        let l2 = (l1 - 7) / 3 + 1;
        let frames = (l2 - 3) / 2 + 1;

        let w1 = det_vec(d * 127, 12, 0.15);
        let b1 = det_vec(d, 13, 0.05);
        let gn_w = det_vec(d, 14, 0.5)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>();
        let gn_b = det_vec(d, 15, 0.05);
        let w2 = det_vec(2 * d * 7 * d, 16, 0.08);
        let w3 = det_vec(d * 6 * d, 17, 0.08);

        // CPU reference
        let cols1_cpu = conv_columns(&samples, (samples_len, 1), (127, 64, 0), l1);
        let mut h1 = fgemm::matmul_then(&cols1_cpu, l1, 127, &w1, d, Some(&b1), false);
        activation::tanh(&mut h1);
        let n = h1.len() as f32;
        let mean = h1.iter().sum::<f32>() / n;
        let var = h1.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + NORM_EPS).sqrt();
        for row in h1.chunks_exact_mut(d) {
            for ((v, &w), &b) in row.iter_mut().zip(&gn_w).zip(&gn_b) {
                *v = (*v - mean) * inv * w + b;
            }
        }
        let cols2_cpu = conv_columns(&h1, (l1, d), (7, 3, 0), l2);
        let mut h2 = fgemm::matmul_then(&cols2_cpu, l2, 7 * d, &w2, 2 * d, None, false);
        Gelu::Exact.apply(&mut h2, 2 * d);
        let cols3_cpu = conv_columns(&h2, (l2, 2 * d), (3, 2, 0), frames);
        let mut want = fgemm::matmul_then(&cols3_cpu, frames, 6 * d, &w3, d, None, false);
        Gelu::Exact.apply(&mut want, d);

        // GPU run
        let p_c1 = ms_pipeline(gpu, "ms_conv_cols_f32_to_half").unwrap();
        let p_c2 = ms_pipeline(gpu, "ms_conv_cols_half").unwrap();
        let p_gemm = ms_pipeline(gpu, "ms_gemm_f16_32x32").unwrap();
        let p_sum = ms_pipeline(gpu, "ms_gn_sum_partials").unwrap();
        let p_var = ms_pipeline(gpu, "ms_gn_var_partials").unwrap();
        let p_fin = ms_pipeline(gpu, "ms_gn_finalize").unwrap();
        let p_gn = ms_pipeline(gpu, "ms_groupnorm1_f32_to_half").unwrap();

        let to_f16 = |v: &[f32]| -> Vec<u16> { v.iter().copied().map(f32_to_f16).collect() };
        let b_samples = gpu.upload_pod(&samples, false).unwrap();
        let b_w1 = gpu.upload_pod(&to_f16(&w1), false).unwrap();
        let b_b1 = gpu.upload_pod(&b1, false).unwrap();
        let b_gn_w = gpu.upload_pod(&gn_w, false).unwrap();
        let b_gn_b = gpu.upload_pod(&gn_b, false).unwrap();
        let b_w2 = gpu.upload_pod(&to_f16(&w2), false).unwrap();
        let b_w3 = gpu.upload_pod(&to_f16(&w3), false).unwrap();

        let b_cols = gpu
            .alloc_shared((l1 * 127).max(l2 * 7 * d).max(frames * 6 * d) * 2, false)
            .unwrap();
        let b_x = gpu.alloc_shared(l1 * d * 4, false).unwrap();
        let b_h1 = gpu.alloc_shared(l1 * d * 2, false).unwrap();
        let b_h2 = gpu.alloc_shared(l2 * 2 * d * 2, false).unwrap();
        let b_part = gpu.alloc_shared(256 * 4, false).unwrap();
        let b_stats = gpu.alloc_shared(16, false).unwrap();

        let cb = gpu.command_buffer().unwrap();
        let enc = MetalGpu::compute_encoder(&cb).unwrap();

        enc.setComputePipelineState(&p_c1);
        set_buf(&enc, &b_samples, 0, 0);
        set_buf(&enc, &b_cols, 0, 1);
        set_bytes(
            &enc,
            &MsConvColsParams {
                in_len: samples_len as u32,
                in_ch: 1,
                out_len: l1 as u32,
                ksize: 127,
                stride: 64,
                pad: 0,
                pad0: 0,
                pad1: 0,
            },
            2,
        );
        dispatch_tg(&enc, ((l1 * 127).div_ceil(256), 1, 1), (256, 1, 1));

        enc.setComputePipelineState(&p_gemm);
        set_buf(&enc, &b_cols, 0, 0);
        set_buf(&enc, &b_w1, 0, 1);
        set_buf(&enc, &b_b1, 0, 2);
        set_buf(&enc, &b_x, 0, 3);
        set_bytes(
            &enc,
            &MsGemmParams {
                m: l1 as i32,
                n: d as i32,
                k: 127,
                epi: MS_EPI_TANH_F32,
                has_bias: 1,
                scale: 1.0,
                pad0: 0,
                pad1: 0,
            },
            4,
        );
        dispatch_tg(&enc, (d.div_ceil(32), l1.div_ceil(32), 1), (128, 1, 1));

        let total_gn = l1 * d;
        let num_tg = total_gn.div_ceil(256).min(256);
        let red_p = MsGnReduceParams {
            total: total_gn as u32,
            num_tg: num_tg as u32,
            pad0: 0,
            pad1: 0,
        };
        enc.setComputePipelineState(&p_sum);
        set_buf(&enc, &b_x, 0, 0);
        set_buf(&enc, &b_part, 0, 1);
        set_bytes(&enc, &red_p, 2);
        dispatch_tg(&enc, (num_tg, 1, 1), (256, 1, 1));

        enc.setComputePipelineState(&p_fin);
        set_buf(&enc, &b_part, 0, 0);
        set_buf(&enc, &b_stats, 0, 1);
        set_bytes(
            &enc,
            &MsGnFinalizeParams {
                num_partials: num_tg as u32,
                total: total_gn as u32,
                mode: 0,
                eps: NORM_EPS,
            },
            2,
        );
        dispatch_tg(&enc, (1, 1, 1), (256, 1, 1));

        enc.setComputePipelineState(&p_var);
        set_buf(&enc, &b_x, 0, 0);
        set_buf(&enc, &b_stats, 0, 1);
        set_buf(&enc, &b_part, 0, 2);
        set_bytes(&enc, &red_p, 3);
        dispatch_tg(&enc, (num_tg, 1, 1), (256, 1, 1));

        enc.setComputePipelineState(&p_fin);
        set_buf(&enc, &b_part, 0, 0);
        set_buf(&enc, &b_stats, 0, 1);
        set_bytes(
            &enc,
            &MsGnFinalizeParams {
                num_partials: num_tg as u32,
                total: total_gn as u32,
                mode: 1,
                eps: NORM_EPS,
            },
            2,
        );
        dispatch_tg(&enc, (1, 1, 1), (256, 1, 1));

        enc.setComputePipelineState(&p_gn);
        set_buf(&enc, &b_x, 0, 0);
        set_buf(&enc, &b_stats, 0, 1);
        set_buf(&enc, &b_gn_w, 0, 2);
        set_buf(&enc, &b_gn_b, 0, 3);
        set_buf(&enc, &b_h1, 0, 4);
        set_bytes(
            &enc,
            &MsGnApplyParams {
                total: total_gn as u32,
                d: d as u32,
                pad0: 0,
                pad1: 0,
            },
            5,
        );
        dispatch_tg(&enc, (total_gn.div_ceil(256), 1, 1), (256, 1, 1));

        enc.setComputePipelineState(&p_c2);
        set_buf(&enc, &b_h1, 0, 0);
        set_buf(&enc, &b_cols, 0, 1);
        set_bytes(
            &enc,
            &MsConvColsParams {
                in_len: l1 as u32,
                in_ch: d as u32,
                out_len: l2 as u32,
                ksize: 7,
                stride: 3,
                pad: 0,
                pad0: 0,
                pad1: 0,
            },
            2,
        );
        dispatch_tg(&enc, ((l2 * 7 * d).div_ceil(256), 1, 1), (256, 1, 1));

        enc.setComputePipelineState(&p_gemm);
        set_buf(&enc, &b_cols, 0, 0);
        set_buf(&enc, &b_w2, 0, 1);
        set_buf(&enc, gpu.dummy(), 0, 2);
        set_buf(&enc, &b_h2, 0, 3);
        set_bytes(
            &enc,
            &MsGemmParams {
                m: l2 as i32,
                n: (2 * d) as i32,
                k: (7 * d) as i32,
                epi: MS_EPI_GELU_EXACT_HALF,
                has_bias: 0,
                scale: 1.0,
                pad0: 0,
                pad1: 0,
            },
            4,
        );
        dispatch_tg(
            &enc,
            ((2 * d).div_ceil(32), l2.div_ceil(32), 1),
            (128, 1, 1),
        );

        enc.setComputePipelineState(&p_c2);
        set_buf(&enc, &b_h2, 0, 0);
        set_buf(&enc, &b_cols, 0, 1);
        set_bytes(
            &enc,
            &MsConvColsParams {
                in_len: l2 as u32,
                in_ch: (2 * d) as u32,
                out_len: frames as u32,
                ksize: 3,
                stride: 2,
                pad: 0,
                pad0: 0,
                pad1: 0,
            },
            2,
        );
        dispatch_tg(&enc, ((frames * 6 * d).div_ceil(256), 1, 1), (256, 1, 1));

        enc.setComputePipelineState(&p_gemm);
        set_buf(&enc, &b_cols, 0, 0);
        set_buf(&enc, &b_w3, 0, 1);
        set_buf(&enc, gpu.dummy(), 0, 2);
        set_buf(&enc, &b_x, 0, 3);
        set_bytes(
            &enc,
            &MsGemmParams {
                m: frames as i32,
                n: d as i32,
                k: (6 * d) as i32,
                epi: MS_EPI_GELU_EXACT_F32,
                has_bias: 0,
                scale: 1.0,
                pad0: 0,
                pad1: 0,
            },
            4,
        );
        dispatch_tg(&enc, (d.div_ceil(32), frames.div_ceil(32), 1), (128, 1, 1));

        enc.finish();
        let _ = MetalGpu::commit(cb).wait().unwrap();

        let mut got = vec![0.0f32; frames * d];
        b_x.read_pod(0, &mut got);
        assert_close(&got, &want, 1e-2, "moonshine conv stem + groupnorm1");
    }

    #[test]
    fn metal_moonshine_interleaved_partial_rope_hd36_rotary32_matches_cpu() {
        let Some(gpu) = test_gpu() else { return };
        let _guard = crate::gpu::test_lock();

        let (rows, heads, hd, rotary_dims) = (9usize, 2usize, 36usize, 32usize);
        let d = heads * hd;
        let stride = 3 * d;
        let rotary_half = rotary_dims / 2;
        let base = 10_000.0f32;
        let qkv_raw = det_vec(rows * stride, 21, 1.5);
        let qkv_bits: Vec<u16> = qkv_raw.iter().copied().map(f32_to_f16).collect();
        let qkv_f32: Vec<f32> = qkv_bits
            .iter()
            .copied()
            .map(crate::cpu::tensors::f16_to_f32)
            .collect();

        let inv_freq: Vec<f32> = (0..rotary_half)
            .map(|i| base.powf(-((2 * i) as f32) / rotary_dims as f32))
            .collect();
        let table_len = 6usize;
        let mut cos_t = vec![0.0f32; table_len * rotary_half];
        let mut sin_t = vec![0.0f32; table_len * rotary_half];
        for p in 0..table_len {
            for (i, &freq) in inv_freq.iter().enumerate() {
                let (s, c) = ((p as f32) * freq).sin_cos();
                cos_t[p * rotary_half + i] = c;
                sin_t[p * rotary_half + i] = s;
            }
        }

        let b_cos = gpu.upload_pod(&cos_t, false).unwrap();
        let b_sin = gpu.upload_pod(&sin_t, false).unwrap();
        let b_inv = gpu.upload_pod(&inv_freq, false).unwrap();
        let p_rope = ms_pipeline(gpu, "ms_rope_interleaved_half").unwrap();
        let rotary = Rotary::interleaved(rotary_dims, base);

        for (pos_offset, pos_step) in [(0usize, 1usize), (7usize, 0usize)] {
            let b_qkv = gpu.upload_pod(&qkv_bits, false).unwrap();
            let cb = gpu.command_buffer().unwrap();
            let enc = MetalGpu::compute_encoder(&cb).unwrap();
            enc.setComputePipelineState(&p_rope);
            set_buf(&enc, &b_qkv, 0, 0);
            set_buf(&enc, &b_cos, 0, 1);
            set_buf(&enc, &b_sin, 0, 2);
            set_buf(&enc, &b_inv, 0, 3);
            set_bytes(
                &enc,
                &MsRopeParams {
                    rows: rows as u32,
                    row_stride: stride as u32,
                    k_off: d as u32,
                    heads: heads as u32,
                    hd: hd as u32,
                    rotary_half: rotary_half as u32,
                    pos_offset: pos_offset as u32,
                    pos_step: pos_step as u32,
                    table_len: table_len as u32,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                },
                4,
            );
            dispatch_tg(&enc, (rows, 2 * heads, 1), (32, 1, 1));
            enc.finish();
            let _ = MetalGpu::commit(cb).wait().unwrap();

            let mut got_bits = vec![0u16; rows * stride];
            b_qkv.read_pod(0, &mut got_bits);
            let got: Vec<f32> = got_bits
                .iter()
                .copied()
                .map(crate::cpu::tensors::f16_to_f32)
                .collect();

            let mut want = qkv_f32.clone();
            if pos_step == 1 {
                rotary.apply(&mut want, (rows, stride), (heads, hd), pos_offset);
                rotary.apply(&mut want[d..], (rows, stride), (heads, hd), pos_offset);
            } else {
                for r in 0..rows {
                    let row = &mut want[r * stride..][..stride];
                    rotary.apply(row, (1, stride), (heads, hd), pos_offset);
                    rotary.apply(&mut row[d..], (1, stride), (heads, hd), pos_offset);
                }
            }
            assert_close(&got, &want, 4e-3, "interleaved partial rope");
            // Check untouched dimensions rotary_dims..hd and V slice are bit-identical.
            for r in 0..rows {
                for h in 0..heads {
                    for tail in rotary_dims..hd {
                        let qi = r * stride + h * hd + tail;
                        let ki = r * stride + d + h * hd + tail;
                        assert_eq!(got_bits[qi], qkv_bits[qi]);
                        assert_eq!(got_bits[ki], qkv_bits[ki]);
                    }
                }
                for v_i in 0..d {
                    let idx = r * stride + 2 * d + v_i;
                    assert_eq!(got_bits[idx], qkv_bits[idx]);
                }
            }
        }
    }

    #[test]
    fn metal_moonshine_encoder_attention_hd36_and_hd52_match_cpu() {
        let Some(gpu) = test_gpu() else { return };
        let _guard = crate::gpu::test_lock();

        let p_attn = ms_pipeline(gpu, "ms_enc_attn_half64").unwrap();
        for (frames, heads, hd) in [(43usize, 4usize, 36usize), (37usize, 3usize, 52usize)] {
            let d = heads * hd;
            let qkv_bits: Vec<u16> = det_vec(frames * 3 * d, 31 + hd as u32, 0.7)
                .into_iter()
                .map(f32_to_f16)
                .collect();
            let qkv_f32: Vec<f32> = qkv_bits
                .iter()
                .copied()
                .map(crate::cpu::tensors::f16_to_f32)
                .collect();

            let want = attention(
                (&qkv_f32, 3 * d),
                (&qkv_f32[d..], 3 * d),
                (&qkv_f32[2 * d..], 3 * d),
                (frames, frames),
                (d, heads, heads),
                false,
            );

            let b_qkv = gpu.upload_pod(&qkv_bits, false).unwrap();
            let b_out = gpu.alloc_shared(frames * d * 2, false).unwrap();
            let cb = gpu.command_buffer().unwrap();
            let enc = MetalGpu::compute_encoder(&cb).unwrap();
            enc.setComputePipelineState(&p_attn);
            set_buf(&enc, &b_qkv, 0, 0);
            set_buf(&enc, &b_out, 0, 1);
            set_bytes(
                &enc,
                &MsEncAttnParams {
                    frames: frames as u32,
                    d: d as u32,
                    heads: heads as u32,
                    hd: hd as u32,
                },
                2,
            );
            dispatch_tg(&enc, (frames.div_ceil(4), heads, 1), (128, 1, 1));
            enc.finish();
            let _ = MetalGpu::commit(cb).wait().unwrap();

            let mut got_bits = vec![0u16; frames * d];
            b_out.read_pod(0, &mut got_bits);
            let got: Vec<f32> = got_bits
                .iter()
                .copied()
                .map(crate::cpu::tensors::f16_to_f32)
                .collect();
            assert_close(&got, &want, 2e-3, &format!("enc_attn hd={hd}"));
        }
    }

    #[test]
    fn metal_moonshine_dec_mlp_act_matches_cpu() {
        let Some(gpu) = test_gpu() else { return };
        let _guard = crate::gpu::test_lock();

        let (m, ffn) = (5usize, 144usize);
        let wide_raw = det_vec(m * 2 * ffn, 41, 2.5);
        let wide_bits: Vec<u16> = wide_raw.iter().copied().map(f32_to_f16).collect();
        let wide_f16_f32: Vec<f32> = wide_bits
            .iter()
            .copied()
            .map(crate::cpu::tensors::f16_to_f32)
            .collect();

        let cpu_act = |wide: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; m * ffn];
            for (row, o_row) in wide.chunks_exact(2 * ffn).zip(out.chunks_exact_mut(ffn)) {
                let (value, gate) = row.split_at(ffn);
                let mut g_buf = gate.to_vec();
                activation::silu(&mut g_buf);
                for ((o, &v), &g) in o_row.iter_mut().zip(value).zip(&g_buf) {
                    *o = v * g;
                }
            }
            out
        };

        let want_f32 = cpu_act(&wide_raw);
        let want_f16 = cpu_act(&wide_f16_f32);

        let p_f32 = ms_pipeline(gpu, "ms_dec_mlp_act_f32_to_half").unwrap();
        let p_f16 = ms_pipeline(gpu, "ms_dec_mlp_act_half").unwrap();
        let b_in_f32 = gpu.upload_pod(&wide_raw, false).unwrap();
        let b_in_f16 = gpu.upload_pod(&wide_bits, false).unwrap();
        let b_out_a = gpu.alloc_shared(m * ffn * 2, false).unwrap();
        let b_out_b = gpu.alloc_shared(m * ffn * 2, false).unwrap();

        let cb = gpu.command_buffer().unwrap();
        let enc = MetalGpu::compute_encoder(&cb).unwrap();
        let params = MsMlpActParams {
            m: m as u32,
            ffn: ffn as u32,
            pad0: 0,
            pad1: 0,
        };
        enc.setComputePipelineState(&p_f32);
        set_buf(&enc, &b_in_f32, 0, 0);
        set_buf(&enc, &b_out_a, 0, 1);
        set_bytes(&enc, &params, 2);
        dispatch_tg(&enc, ((m * ffn).div_ceil(256), 1, 1), (256, 1, 1));

        enc.setComputePipelineState(&p_f16);
        set_buf(&enc, &b_in_f16, 0, 0);
        set_buf(&enc, &b_out_b, 0, 1);
        set_bytes(&enc, &params, 2);
        dispatch_tg(&enc, ((m * ffn).div_ceil(256), 1, 1), (256, 1, 1));
        enc.finish();
        let _ = MetalGpu::commit(cb).wait().unwrap();

        let mut got_a_bits = vec![0u16; m * ffn];
        let mut got_b_bits = vec![0u16; m * ffn];
        b_out_a.read_pod(0, &mut got_a_bits);
        b_out_b.read_pod(0, &mut got_b_bits);
        let got_a: Vec<f32> = got_a_bits
            .into_iter()
            .map(crate::cpu::tensors::f16_to_f32)
            .collect();
        let got_b: Vec<f32> = got_b_bits
            .into_iter()
            .map(crate::cpu::tensors::f16_to_f32)
            .collect();
        assert_close(&got_a, &want_f32, 5e-3, "dec_mlp_act f32_to_half");
        assert_close(&got_b, &want_f16, 5e-3, "dec_mlp_act half");
    }

    #[test]
    fn metal_moonshine_full_1layer_encode_and_beam_steps_match_cpu() {
        let Some(_) = test_gpu() else { return };
        let _guard = crate::gpu::test_lock();

        let (d, heads, hd, rotary_dims, ffn, vocab, max_tokens) = (
            72usize, 2usize, 36usize, 32usize, 144usize, 64usize, 16usize,
        );
        let spec = Spec {
            d,
            ffn,
            heads,
            hd,
            encoder_layers: 1,
            decoder_layers: 1,
            vocab,
            max_tokens,
            rotary_dims,
            rope_base: 10_000.0,
            gelu_tanh: false,
            tied: true,
        };

        let mut tensors = Vec::new();
        let mut seed = 100u32;
        let mut push_w = |name: &str, rows: usize, cols: usize, scale: f32| {
            seed += 1;
            tensors.push((
                name.to_string(),
                vec![rows, cols],
                det_vec(rows * cols, seed, scale),
            ));
        };
        let mut push_v = |name: &str, len: usize, scale: f32, bias_one: f32| {
            seed += 1;
            let v = det_vec(len, seed, scale)
                .into_iter()
                .map(|x| x + bias_one)
                .collect();
            tensors.push((name.to_string(), vec![len], v));
        };

        push_w("model.encoder.conv1.weight", d, 127, 0.15);
        push_v("model.encoder.groupnorm.weight", d, 0.1, 1.0);
        push_v("model.encoder.groupnorm.bias", d, 0.05, 0.0);
        push_w("model.encoder.conv2.weight", 2 * d, 7 * d, 0.08);
        push_v("model.encoder.conv2.bias", 2 * d, 0.03, 0.0);
        push_w("model.encoder.conv3.weight", d, 6 * d, 0.08);
        push_v("model.encoder.conv3.bias", d, 0.03, 0.0);

        push_v("model.encoder.layers.0.input_layernorm.weight", d, 0.1, 1.0);
        push_w("model.encoder.layers.0.self_attn.q_proj.weight", d, d, 0.12);
        push_w("model.encoder.layers.0.self_attn.k_proj.weight", d, d, 0.12);
        push_w("model.encoder.layers.0.self_attn.v_proj.weight", d, d, 0.12);
        push_w("model.encoder.layers.0.self_attn.o_proj.weight", d, d, 0.12);
        push_v(
            "model.encoder.layers.0.post_attention_layernorm.weight",
            d,
            0.1,
            1.0,
        );
        push_w("model.encoder.layers.0.mlp.fc1.weight", ffn, d, 0.12);
        push_v("model.encoder.layers.0.mlp.fc1.bias", ffn, 0.03, 0.0);
        push_w("model.encoder.layers.0.mlp.fc2.weight", d, ffn, 0.12);
        push_v("model.encoder.layers.0.mlp.fc2.bias", d, 0.03, 0.0);
        push_v("model.encoder.layer_norm.weight", d, 0.1, 1.0);

        push_v("model.decoder.layers.0.input_layernorm.weight", d, 0.1, 1.0);
        push_w("model.decoder.layers.0.self_attn.q_proj.weight", d, d, 0.12);
        push_w("model.decoder.layers.0.self_attn.k_proj.weight", d, d, 0.12);
        push_w("model.decoder.layers.0.self_attn.v_proj.weight", d, d, 0.12);
        push_w("model.decoder.layers.0.self_attn.o_proj.weight", d, d, 0.12);
        push_v(
            "model.decoder.layers.0.post_attention_layernorm.weight",
            d,
            0.1,
            1.0,
        );
        push_w(
            "model.decoder.layers.0.encoder_attn.q_proj.weight",
            d,
            d,
            0.12,
        );
        push_w(
            "model.decoder.layers.0.encoder_attn.k_proj.weight",
            d,
            d,
            0.12,
        );
        push_w(
            "model.decoder.layers.0.encoder_attn.v_proj.weight",
            d,
            d,
            0.12,
        );
        push_w(
            "model.decoder.layers.0.encoder_attn.o_proj.weight",
            d,
            d,
            0.12,
        );
        push_v("model.decoder.layers.0.final_layernorm.weight", d, 0.1, 1.0);
        push_w("model.decoder.layers.0.mlp.fc1.weight", 2 * ffn, d, 0.12);
        push_w("model.decoder.layers.0.mlp.fc2.weight", d, ffn, 0.12);
        push_v("model.decoder.norm.weight", d, 0.1, 1.0);
        push_w("model.decoder.embed_tokens.weight", vocab, d, 0.25);

        let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        let dir = write_safetensors_dir(&refs);
        let t = Tensors::open_dir(&dir.0, Precision::F32, Device::Cpu).unwrap();

        let before_weights = crate::gpu::weight_bytes();
        let metal = MoonshineMetal::load(&t, spec).unwrap();
        assert!(crate::gpu::weight_bytes() > before_weights);

        // CPU reference for the exact same weights
        let samples = det_vec(2_000, 999, 0.5);
        let get = |name: &str| -> &[f32] {
            &tensors
                .iter()
                .find(|(n, _, _)| n == name)
                .unwrap_or_else(|| panic!("missing {name}"))
                .2
        };
        let stack2 = |a: &str, b: &str| -> Vec<f32> {
            let mut out = get(a).to_vec();
            out.extend_from_slice(get(b));
            out
        };
        let stack3 = |a: &str, b: &str, c: &str| -> Vec<f32> {
            let mut out = get(a).to_vec();
            out.extend_from_slice(get(b));
            out.extend_from_slice(get(c));
            out
        };

        let l1 = (samples.len() - 127) / 64 + 1;
        let l2 = (l1 - 7) / 3 + 1;
        let frames = (l2 - 3) / 2 + 1;

        let cols1 = conv_columns(&samples, (samples.len(), 1), (127, 64, 0), l1);
        let mut h1 = fgemm::matmul_then(
            &cols1,
            l1,
            127,
            get("model.encoder.conv1.weight"),
            d,
            None,
            false,
        );
        activation::tanh(&mut h1);
        let n = h1.len() as f32;
        let mean = h1.iter().sum::<f32>() / n;
        let var = h1.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + NORM_EPS).sqrt();
        for row in h1.chunks_exact_mut(d) {
            for ((v, &w), &b) in row
                .iter_mut()
                .zip(get("model.encoder.groupnorm.weight"))
                .zip(get("model.encoder.groupnorm.bias"))
            {
                *v = (*v - mean) * inv * w + b;
            }
        }
        let cols2 = conv_columns(&h1, (l1, d), (7, 3, 0), l2);
        let mut h2 = fgemm::matmul_then(
            &cols2,
            l2,
            7 * d,
            get("model.encoder.conv2.weight"),
            2 * d,
            Some(get("model.encoder.conv2.bias")),
            false,
        );
        Gelu::Exact.apply(&mut h2, 2 * d);
        let cols3 = conv_columns(&h2, (l2, 2 * d), (3, 2, 0), frames);
        let mut enc_x = fgemm::matmul_then(
            &cols3,
            frames,
            6 * d,
            get("model.encoder.conv3.weight"),
            d,
            Some(get("model.encoder.conv3.bias")),
            false,
        );
        Gelu::Exact.apply(&mut enc_x, d);

        let rotary = Rotary::interleaved(rotary_dims, 10_000.0);
        let enc_n0 = Norm::new(
            get("model.encoder.layers.0.input_layernorm.weight").to_vec(),
            vec![0.0; d],
            NORM_EPS,
        );
        let enc_n1 = Norm::new(
            get("model.encoder.layers.0.post_attention_layernorm.weight").to_vec(),
            vec![0.0; d],
            NORM_EPS,
        );
        let enc_nf = Norm::new(
            get("model.encoder.layer_norm.weight").to_vec(),
            vec![0.0; d],
            NORM_EPS,
        );

        let normed0 = enc_n0.apply(&enc_x, d);
        let enc_qkv_w = stack3(
            "model.encoder.layers.0.self_attn.q_proj.weight",
            "model.encoder.layers.0.self_attn.k_proj.weight",
            "model.encoder.layers.0.self_attn.v_proj.weight",
        );
        let mut enc_qkv = fgemm::matmul_then(&normed0, frames, d, &enc_qkv_w, 3 * d, None, false);
        rotary.apply(&mut enc_qkv, (frames, 3 * d), (heads, hd), 0);
        rotary.apply(&mut enc_qkv[d..], (frames, 3 * d), (heads, hd), 0);
        let enc_att = attention(
            (&enc_qkv, 3 * d),
            (&enc_qkv[d..], 3 * d),
            (&enc_qkv[2 * d..], 3 * d),
            (frames, frames),
            (d, heads, heads),
            false,
        );
        let enc_att_out = fgemm::matmul_then(
            &enc_att,
            frames,
            d,
            get("model.encoder.layers.0.self_attn.o_proj.weight"),
            d,
            None,
            false,
        );
        let normed_mlp = enc_n1.residual(&mut enc_x, &enc_att_out, 1.0);
        let mut enc_mid = fgemm::matmul_then(
            &normed_mlp,
            frames,
            d,
            get("model.encoder.layers.0.mlp.fc1.weight"),
            ffn,
            Some(get("model.encoder.layers.0.mlp.fc1.bias")),
            false,
        );
        Gelu::Exact.apply(&mut enc_mid, ffn);
        let enc_ffn_out = fgemm::matmul_then(
            &enc_mid,
            frames,
            ffn,
            get("model.encoder.layers.0.mlp.fc2.weight"),
            d,
            Some(get("model.encoder.layers.0.mlp.fc2.bias")),
            false,
        );
        let encoded = enc_nf.residual(&mut enc_x, &enc_ffn_out, 1.0);

        let cross_kv_w = stack2(
            "model.decoder.layers.0.encoder_attn.k_proj.weight",
            "model.decoder.layers.0.encoder_attn.v_proj.weight",
        );
        let cross_raw = fgemm::matmul_then(&encoded, frames, d, &cross_kv_w, 2 * d, None, false);
        let cross = HeadMajor::new(
            (&cross_raw, 2 * d),
            (&cross_raw[d..], 2 * d),
            frames,
            (hd, heads),
        );

        let dec_n0 = Norm::new(
            get("model.decoder.layers.0.input_layernorm.weight").to_vec(),
            vec![0.0; d],
            NORM_EPS,
        );
        let dec_n1 = Norm::new(
            get("model.decoder.layers.0.post_attention_layernorm.weight").to_vec(),
            vec![0.0; d],
            NORM_EPS,
        );
        let dec_n2 = Norm::new(
            get("model.decoder.layers.0.final_layernorm.weight").to_vec(),
            vec![0.0; d],
            NORM_EPS,
        );
        let dec_nf = Norm::new(
            get("model.decoder.norm.weight").to_vec(),
            vec![0.0; d],
            NORM_EPS,
        );
        let dec_qkv_w = stack3(
            "model.decoder.layers.0.self_attn.q_proj.weight",
            "model.decoder.layers.0.self_attn.k_proj.weight",
            "model.decoder.layers.0.self_attn.v_proj.weight",
        );
        let embed_w = get("model.decoder.embed_tokens.weight");

        #[derive(Clone)]
        struct CpuCache {
            k: Vec<f32>,
            v: Vec<f32>,
            pos: usize,
        }
        let cpu_step = |caches: &mut [CpuCache], toks: &[usize]| -> Vec<f32> {
            let m = toks.len();
            let mut x = vec![0.0f32; m * d];
            for (row, &tok) in x.chunks_exact_mut(d).zip(toks) {
                row.copy_from_slice(&embed_w[tok * d..(tok + 1) * d]);
            }
            let norm0 = dec_n0.apply(&x, d);
            let mut qkv = fgemm::matmul_then(&norm0, m, d, &dec_qkv_w, 3 * d, None, false);
            for (row, cache) in qkv.chunks_exact_mut(3 * d).zip(caches.iter_mut()) {
                rotary.apply(row, (1, 3 * d), (heads, hd), cache.pos);
                rotary.apply(&mut row[d..], (1, 3 * d), (heads, hd), cache.pos);
                cache.k.extend_from_slice(&row[d..2 * d]);
                cache.v.extend_from_slice(&row[2 * d..]);
            }
            let mut att = vec![0.0f32; m * d];
            crate::layers::attention_steps(
                (&qkv, 3 * d),
                |b| (&caches[b].k, &caches[b].v),
                m,
                (d, heads, heads),
                &mut att,
            );
            let self_out = fgemm::matmul_then(
                &att,
                m,
                d,
                get("model.decoder.layers.0.self_attn.o_proj.weight"),
                d,
                None,
                false,
            );
            let norm1 = dec_n1.residual(&mut x, &self_out, 1.0);
            let cq = fgemm::matmul_then(
                &norm1,
                m,
                d,
                get("model.decoder.layers.0.encoder_attn.q_proj.weight"),
                d,
                None,
                false,
            );
            let catt = crate::layers::attention_with((&cq, d), &cross, m, (d, heads), false);
            let cout = fgemm::matmul_then(
                &catt,
                m,
                d,
                get("model.decoder.layers.0.encoder_attn.o_proj.weight"),
                d,
                None,
                false,
            );
            let norm2 = dec_n2.residual(&mut x, &cout, 1.0);
            let mut wide = fgemm::matmul_then(
                &norm2,
                m,
                d,
                get("model.decoder.layers.0.mlp.fc1.weight"),
                2 * ffn,
                None,
                false,
            );
            let mut gated = vec![0.0f32; m * ffn];
            for (row, out_r) in wide
                .chunks_exact_mut(2 * ffn)
                .zip(gated.chunks_exact_mut(ffn))
            {
                let (v_half, g_half) = row.split_at_mut(ffn);
                activation::silu(g_half);
                for ((o, &v), &g) in out_r.iter_mut().zip(v_half.iter()).zip(g_half.iter()) {
                    *o = v * g;
                }
            }
            let ffn_out = fgemm::matmul_then(
                &gated,
                m,
                ffn,
                get("model.decoder.layers.0.mlp.fc2.weight"),
                d,
                None,
                false,
            );
            let fin = dec_nf.residual(&mut x, &ffn_out, 1.0);
            caches.iter_mut().for_each(|c| c.pos += 1);
            fgemm::matmul_then(&fin, m, d, embed_w, vocab, None, false)
        };

        let got_frames = metal.encode_with_cross_kv(&samples).unwrap();
        assert_eq!(got_frames, frames);

        // Step 0: bos
        let bos = 1usize;
        let eos = 2usize;
        let mut caches = vec![CpuCache {
            k: Vec::new(),
            v: Vec::new(),
            pos: 0,
        }];
        let want0 = cpu_step(&mut caches, &[bos]);
        let got0 = metal.start_decode(bos).unwrap();
        assert_close(&got0, &want0, 1.5e-2, "step 0 bos logits");

        // Step 1: m = 3 split from beam 0
        let toks1 = [5usize, 11usize, 19usize];
        let mut caches1 = vec![caches[0].clone(), caches[0].clone(), caches[0].clone()];
        let want1 = cpu_step(&mut caches1, &toks1);
        let got1 = metal.step_beams(&[0, 0, 0], &toks1, 1).unwrap();
        assert_close(&got1, &want1, 1.5e-2, "step 1 beam split logits");

        // Step 2: m = 3 reorder [2, 0, 1]
        let toks2 = [7usize, 23usize, 41usize];
        let mut caches2 = vec![caches1[2].clone(), caches1[0].clone(), caches1[1].clone()];
        let want2 = cpu_step(&mut caches2, &toks2);
        let got2 = metal.step_beams(&[2, 0, 1], &toks2, 2).unwrap();
        assert_close(&got2, &want2, 1.5e-2, "step 2 beam reorder logits");

        // Full beam search & greedy generate
        let gpu_beam = metal.generate(&samples, bos, eos, 5, 3).unwrap();
        let cpu_beam = {
            let init = CpuCache {
                k: Vec::new(),
                v: Vec::new(),
                pos: 0,
            };
            let mut init_c = [init];
            let init_l = Buf::scratch(vocab);
            let mut init_buf = init_l;
            init_buf.copy_from_slice(&cpu_step(&mut init_c, &[bos]));
            beam::search(
                (3, BEAM_RULES),
                (init_c[0].clone(), init_buf),
                (5, eos),
                |_, _| {},
                |cs, ts| {
                    let v = cpu_step(cs, ts);
                    let mut b = Buf::scratch(v.len());
                    b.copy_from_slice(&v);
                    b
                },
            )
            .tokens
        };
        assert_eq!(gpu_beam, cpu_beam, "beam=3 generated tokens mismatch");

        let gpu_greedy = metal.generate(&samples, bos, eos, 5, 1).unwrap();
        assert!(!gpu_greedy.is_empty() && gpu_greedy.len() <= 5);

        drop(metal);
        assert_eq!(crate::gpu::weight_bytes(), before_weights);
    }
}
