//! End-to-end resident NVIDIA CUDA Tensor Core engine for Cohere Transcribe 2
//! (`cohere_asr_v2`).
//!
//! Runs the entire clip on one CUDA stream with zero intermediate DtoH copies
//! and zero CPU fallback weight loading on startup:
//! 1. Stride-2 depthwise-separable SiLU subsampling with `t_valid` masking.
//! 2. CUDA-graphed Conformer encoder (RMSNorm, SwiGLU, QK-RMSNorm + Halves RoPE,
//!    Tensor Core FlashAttention, GLU + depthwise Conv1d + BatchNorm + SiLU).
//! 3. Resident `enc_final_norm -> enc_dec_proj -> cross_kv -> K-RMSNorm` into
//!    head-major packed F16 `[L, H, t_valid, 2, HD]`.
//! 4. Single-launch cooperative greedy GQA decoder megakernel running prompt
//!    prefill + all autoregressive tokens until EOS or `max_length`, returning
//!    only `[count, tokens...]`.

use super::{
    profile_enabled, CudaBuf, CudaEvent, CudaGpu, CudaGraphExec, CudaLayer, CudaProfiler,
    CudaStream, PinnedBuf,
};
use crate::cpu::gemm::Precision;
use crate::cpu::tensors::Tensors;
use crate::Options;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;

const GRAPH_CACHE_CAP: usize = 16;
const C2_MAT_BIAS: i32 = 1;
const C2_MAT_INT8: i32 = 2;
const DEC_MAX_PROMPT: usize = 32;
const DEC_MAX_PREFILL: usize = 8;
const DEC_MAX_GRID: usize = 1024;

use crate::models::families::cohere_v2::GpuSpec as Spec;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct C2MatDesc {
    w_ptr: u64,
    s_ptr: u64,
    bias_ptr: u64,
    n: i32,
    k: i32,
    flags: i32,
    gshift: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct C2DecLayerDesc {
    norm_self_w: u64,
    self_q_norm_w: u64,
    self_k_norm_w: u64,
    norm_cross_w: u64,
    cross_q_norm_w: u64,
    norm_ff_w: u64,
    self_qkv: C2MatDesc,
    self_out: C2MatDesc,
    cross_q: C2MatDesc,
    cross_out: C2MatDesc,
    ff_gate_up: C2MatDesc,
    ff_down: C2MatDesc,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct C2BestRec {
    val: f32,
    id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct C2DecArgs {
    layers_ptr: u64,
    final_norm_w: u64,
    rope_cs: u64,
    cross_kv_f16: u64,
    k_cache_f16: u64,
    v_cache_f16: u64,
    x_f32: u64,
    norm_f32: u64,
    qkv_f32: u64,
    att_f32: u64,
    ffn_f32: u64,
    x_q8: u64,
    x_qs: u64,
    partials: u64,
    cross_partial: u64,
    state_ctrl: u64,
    bars: u64,
    out_buf: u64,
    embed: C2MatDesc,
    prompt: [u32; DEC_MAX_PROMPT],
    rms_eps: f32,
    n_layers: i32,
    d: i32,
    heads: i32,
    kv_heads: i32,
    ffn: i32,
    vocab: i32,
    frames: i32,
    prompt_len: i32,
    max_length: i32,
    eos: i32,
    max_out: i32,
}

struct Conv2dCuda {
    w: Arc<CudaBuf>,
    b: Arc<CudaBuf>,
}

struct SubsamplingCuda {
    channels: usize,
    conv0: Conv2dCuda,
    stages: Vec<(Conv2dCuda, CudaLayer)>,
    out: CudaLayer,
}

struct EncBlockCuda {
    norm_ff1: Arc<CudaBuf>,
    ff1_gate_up: CudaLayer,
    ff1_down: CudaLayer,
    norm_attn: Arc<CudaBuf>,
    attn_qkv: CudaLayer,
    attn_q_norm: Arc<CudaBuf>,
    attn_k_norm: Arc<CudaBuf>,
    attn_out: CudaLayer,
    norm_conv: Arc<CudaBuf>,
    conv_pw1: CudaLayer,
    conv_dw_taps: Arc<CudaBuf>,
    conv_bn_scale: Arc<CudaBuf>,
    conv_bn_shift: Arc<CudaBuf>,
    conv_pw2: CudaLayer,
    norm_ff2: Arc<CudaBuf>,
    ff2_gate_up: CudaLayer,
    ff2_down: CudaLayer,
}

/// Decoder matrix with row-major `[n, groups]` Q8 scales (zero transpose,
/// 1-cache-line coalesced warp loads in `cohere2_dec_megakernel`).
struct DecMatCuda {
    _weights: Arc<CudaBuf>,
    _scales: Option<Arc<CudaBuf>>,
    _bias: Option<Arc<CudaBuf>>,
    desc: C2MatDesc,
}

struct DecBlockCuda {
    norm_self: Arc<CudaBuf>,
    self_qkv: DecMatCuda,
    self_q_norm: Arc<CudaBuf>,
    self_k_norm: Arc<CudaBuf>,
    self_out: DecMatCuda,
    norm_cross: Arc<CudaBuf>,
    cross_q: DecMatCuda,
    cross_q_norm: Arc<CudaBuf>,
    cross_kv: CudaLayer,
    cross_k_norm: Arc<CudaBuf>,
    cross_out: DecMatCuda,
    norm_ff: Arc<CudaBuf>,
    ff_gate_up: DecMatCuda,
    ff_down: DecMatCuda,
}

struct EncAct {
    cap: u32,
    stream: CudaBuf,
    branch: CudaBuf,
    norm: CudaBuf,
    wide: CudaBuf,
    qkv_f32: CudaBuf,
    qkv_f16: CudaBuf,
    att: CudaBuf,
    gated: CudaBuf,
    xq: CudaBuf,
    xs: CudaBuf,
    enc_out: CudaBuf,
    cross_tmp: CudaBuf,
    cross_kv_f16: CudaBuf,
}

impl EncAct {
    fn alloc(gpu: &CudaGpu, s: &Spec, cap: u32) -> Result<Self, String> {
        let cap_u = cap as usize;
        let d = s.enc_d;
        let ffn = s.enc_ffn;
        let dec_d = s.dec_d;
        let qd = s.dec_heads * s.dec_hd;
        let wide_cols = (2 * ffn).max(2 * d);
        let xq_cols = ffn.max(d).max(dec_d);

        Ok(Self {
            cap,
            stream: gpu.alloc_dev((cap_u * d * 4).max(16))?,
            branch: gpu.alloc_dev((cap_u * d * 4).max(16))?,
            norm: gpu.alloc_dev((cap_u * d * 4).max(16))?,
            wide: gpu.alloc_dev((cap_u * wide_cols * 4).max(16))?,
            qkv_f32: gpu.alloc_dev((cap_u * 3 * d * 4).max(16))?,
            qkv_f16: gpu.alloc_dev((cap_u * 3 * d * 2).max(16))?,
            att: gpu.alloc_dev((cap_u * d * 4).max(16))?,
            gated: gpu.alloc_dev((cap_u * d * 4).max(16))?,
            xq: gpu.alloc_dev((cap_u * xq_cols).max(16))?,
            xs: gpu.alloc_dev((cap_u * xq_cols.div_ceil(32) * 4).max(16))?,
            enc_out: gpu.alloc_dev((cap_u * dec_d * 4).max(16))?,
            cross_tmp: gpu.alloc_dev((cap_u * 2 * qd * 4).max(16))?,
            cross_kv_f16: gpu.alloc_dev((s.dec_layers.max(1) * cap_u * 2 * qd * 2).max(16))?,
        })
    }
}

struct DecScratch {
    k_cache_f16: CudaBuf,
    v_cache_f16: CudaBuf,
    x_f32: CudaBuf,
    norm_f32: CudaBuf,
    qkv_f32: CudaBuf,
    att_f32: CudaBuf,
    ffn_f32: CudaBuf,
    x_q8: CudaBuf,
    x_qs: CudaBuf,
    partials: CudaBuf,
    cross_partial: CudaBuf,
    state_ctrl: CudaBuf,
    bars: CudaBuf,
    out_buf: CudaBuf,
    args_dev: CudaBuf,
    pinned_args: PinnedBuf,
    pinned_out: PinnedBuf,
}

struct State {
    stream: CudaStream,
    wait_ev: CudaEvent,
    lengths_dev: CudaBuf,
    pinned_lengths: PinnedBuf,
    pinned_mel: Option<PinnedBuf>,
    sub_a: Option<CudaBuf>,
    sub_b: Option<CudaBuf>,
    sub_xq: Option<CudaBuf>,
    sub_xs: Option<CudaBuf>,
    enc_rope_cap: usize,
    enc_rope_cs: CudaBuf,
    act: EncAct,
    graphs: VecDeque<(u32, CudaGraphExec)>,
    dec: DecScratch,
}

pub(crate) struct CohereV2Cuda {
    gpu: &'static CudaGpu,
    spec: Spec,
    sub: SubsamplingCuda,
    enc_blocks: Vec<EncBlockCuda>,
    enc_final_norm: Arc<CudaBuf>,
    enc_dec_proj: CudaLayer,
    _embed: DecMatCuda,
    embed_desc: C2MatDesc,
    dec_blocks: Vec<DecBlockCuda>,
    dec_layers_desc: Arc<CudaBuf>,
    dec_final_norm: Arc<CudaBuf>,
    dec_rope_cs: Arc<CudaBuf>,
    dec_grid_x: u32,
    state: Mutex<State>,
}

impl fmt::Debug for CohereV2Cuda {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CohereV2Cuda")
            .field("enc_d", &self.spec.enc_d)
            .field("enc_layers", &self.spec.enc_layers)
            .field("dec_d", &self.spec.dec_d)
            .field("dec_layers", &self.spec.dec_layers)
            .finish_non_exhaustive()
    }
}

fn sub_len(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        (n - 1) / 2 + 1
    }
}

fn build_rope_cs(max_pos: usize, hd: usize, theta: f32) -> Vec<f32> {
    let half = hd / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / hd as f32))
        .collect();
    let mut out = vec![0.0f32; max_pos * hd];
    for pos in 0..max_pos {
        let p = pos as f32;
        let row = &mut out[pos * hd..(pos + 1) * hd];
        for (i, &freq) in inv_freq.iter().enumerate() {
            let (sin, cos) = (p * freq).sin_cos();
            row[i] = cos;
            row[half + i] = sin;
        }
    }
    out
}

enum HostMat {
    Q8 {
        n: usize,
        k: usize,
        codes: Vec<i8>,
        scales: Vec<f32>,
        bias: Option<Vec<f32>>,
    },
    Q8F16 {
        n: usize,
        k: usize,
        codes: Vec<i8>,
        scales_f16: Vec<u16>,
        bias: Option<Vec<f32>>,
    },
    F16 {
        n: usize,
        k: usize,
        bits: Vec<u16>,
        bias: Option<Vec<f32>>,
    },
}

impl HostMat {
    fn load_stacked(
        t: &Tensors,
        parts: &[(&str, usize)],
        k: usize,
        f16_scales: bool,
    ) -> Result<Self, String> {
        let total_out: usize = parts.iter().map(|(_, n)| *n).sum();
        let all_q8 = k.is_multiple_of(32)
            && parts
                .iter()
                .all(|(name, _)| t.precision_of(&format!("{name}.weight")) == Precision::Q8_0);
        let any_bias = parts.iter().any(|(name, _)| t.has(&format!("{name}.bias")));
        let bias = if any_bias {
            let mut b = Vec::with_capacity(total_out);
            for &(name, n) in parts {
                let bname = format!("{name}.bias");
                if t.has(&bname) {
                    b.extend_from_slice(&t.f32_len(&bname, n)?);
                } else {
                    b.resize(b.len() + n, 0.0);
                }
            }
            Some(b)
        } else {
            None
        };
        if all_q8 {
            let groups = k / 32;
            let mut codes = Vec::with_capacity(total_out * k);
            if f16_scales {
                let mut scales_f16 = Vec::with_capacity(total_out * groups);
                for &(name, n) in parts {
                    t.read_q8_0_into(
                        &format!("{name}.weight"),
                        n * k,
                        &mut codes,
                        Some(&mut scales_f16),
                        None,
                    )?;
                }
                Ok(Self::Q8F16 {
                    n: total_out,
                    k,
                    codes,
                    scales_f16,
                    bias,
                })
            } else {
                let mut scales = Vec::with_capacity(total_out * groups);
                for &(name, n) in parts {
                    t.read_q8_0_into(
                        &format!("{name}.weight"),
                        n * k,
                        &mut codes,
                        None,
                        Some(&mut scales),
                    )?;
                }
                Ok(Self::Q8 {
                    n: total_out,
                    k,
                    codes,
                    scales,
                    bias,
                })
            }
        } else {
            let mut bits = Vec::with_capacity(total_out * k);
            for &(name, n) in parts {
                let part = t.f16_bits(&format!("{name}.weight"), n * k)?;
                bits.extend_from_slice(&part);
            }
            Ok(Self::F16 {
                n: total_out,
                k,
                bits,
                bias,
            })
        }
    }

    fn load_table(t: &Tensors, name: &str, rows: usize, k: usize) -> Result<Self, String> {
        if k.is_multiple_of(32) && t.precision_of(name) == Precision::Q8_0 {
            let mut codes = Vec::with_capacity(rows * k);
            let mut scales_f16 = Vec::with_capacity(rows * (k / 32));
            t.read_q8_0_into(name, rows * k, &mut codes, Some(&mut scales_f16), None)?;
            Ok(Self::Q8F16 {
                n: rows,
                k,
                codes,
                scales_f16,
                bias: None,
            })
        } else {
            let bits = t.f16_bits(name, rows * k)?;
            Ok(Self::F16 {
                n: rows,
                k,
                bits,
                bias: None,
            })
        }
    }

    /// Uploads for Tensor Core GEMM (`[groups, n]` scale layout).
    fn into_cuda_layer(self) -> Result<CudaLayer, String> {
        match self {
            Self::Q8 {
                n,
                k,
                codes,
                scales,
                bias,
            } => CudaLayer::int8_bytes(n, k, 32, &codes, &scales, bias.as_deref()),
            Self::Q8F16 {
                n,
                k,
                codes,
                scales_f16,
                bias,
            } => {
                let scales: Vec<f32> = scales_f16
                    .iter()
                    .map(|&b| crate::cpu::tensors::f16_to_f32(b))
                    .collect();
                CudaLayer::int8_bytes(n, k, 32, &codes, &scales, bias.as_deref())
            }
            Self::F16 { n, k, bits, bias } => CudaLayer::f16_bits(n, k, &bits, bias.as_deref()),
        }
    }

    /// Uploads for the decoder megakernel with row-major `[n, groups]` scales (no transpose).
    fn into_dec_mat(self, gpu: &CudaGpu) -> Result<DecMatCuda, String> {
        match self {
            Self::Q8F16 {
                n,
                k,
                codes,
                scales_f16,
                bias,
            } => {
                let weights = gpu.upload_weight_bytes(bytemuck::cast_slice(&codes))?;
                let scales_buf = gpu.upload_weight_bytes(bytemuck::cast_slice(&scales_f16))?;
                let (bias_buf, bias_ptr, flags) = match bias {
                    Some(b) => {
                        let buf = gpu.upload_weight_bytes(bytemuck::cast_slice(&b))?;
                        let ptr = buf.ptr();
                        (Some(buf), ptr, C2_MAT_INT8 | C2_MAT_BIAS)
                    }
                    None => (None, gpu.dummy_bias_ptr(), C2_MAT_INT8),
                };
                let desc = C2MatDesc {
                    w_ptr: weights.ptr(),
                    s_ptr: scales_buf.ptr(),
                    bias_ptr,
                    n: n as i32,
                    k: k as i32,
                    flags,
                    gshift: 5,
                };
                Ok(DecMatCuda {
                    _weights: weights,
                    _scales: Some(scales_buf),
                    _bias: bias_buf,
                    desc,
                })
            }
            Self::Q8 {
                n,
                k,
                codes,
                scales,
                bias,
            } => {
                let weights = gpu.upload_weight_bytes(bytemuck::cast_slice(&codes))?;
                let scales_f16: Vec<u16> = scales
                    .iter()
                    .map(|&s| crate::cpu::tensors::f32_to_f16(s))
                    .collect();
                let scales_buf = gpu.upload_weight_bytes(bytemuck::cast_slice(&scales_f16))?;
                let (bias_buf, bias_ptr, flags) = match bias {
                    Some(b) => {
                        let buf = gpu.upload_weight_bytes(bytemuck::cast_slice(&b))?;
                        let ptr = buf.ptr();
                        (Some(buf), ptr, C2_MAT_INT8 | C2_MAT_BIAS)
                    }
                    None => (None, gpu.dummy_bias_ptr(), C2_MAT_INT8),
                };
                let desc = C2MatDesc {
                    w_ptr: weights.ptr(),
                    s_ptr: scales_buf.ptr(),
                    bias_ptr,
                    n: n as i32,
                    k: k as i32,
                    flags,
                    gshift: 5,
                };
                Ok(DecMatCuda {
                    _weights: weights,
                    _scales: Some(scales_buf),
                    _bias: bias_buf,
                    desc,
                })
            }
            Self::F16 { n, k, bits, bias } => {
                let weights = gpu.upload_weight_bytes(bytemuck::cast_slice(&bits))?;
                let (bias_buf, bias_ptr, flags) = match bias {
                    Some(b) => {
                        let buf = gpu.upload_weight_bytes(bytemuck::cast_slice(&b))?;
                        let ptr = buf.ptr();
                        (Some(buf), ptr, C2_MAT_BIAS)
                    }
                    None => (None, gpu.dummy_bias_ptr(), 0),
                };
                let desc = C2MatDesc {
                    w_ptr: weights.ptr(),
                    s_ptr: 0,
                    bias_ptr,
                    n: n as i32,
                    k: k as i32,
                    flags,
                    gshift: 0,
                };
                Ok(DecMatCuda {
                    _weights: weights,
                    _scales: None,
                    _bias: bias_buf,
                    desc,
                })
            }
        }
    }
}

fn upload_f32_weight(gpu: &CudaGpu, data: &[f32]) -> Result<Arc<CudaBuf>, String> {
    gpu.upload_weight_bytes(bytemuck::cast_slice(data))
}

fn load_stacked_cuda(t: &Tensors, parts: &[(&str, usize)], k: usize) -> Result<CudaLayer, String> {
    HostMat::load_stacked(t, parts, k, false)?.into_cuda_layer()
}

fn load_conv2d_cuda(
    gpu: &CudaGpu,
    t: &Tensors,
    idx: usize,
    ch: usize,
) -> Result<Conv2dCuda, String> {
    let w = t.f32_len(&format!("enc.pre_encode.conv.{idx}.weight"), ch * 9)?;
    let b = t.f32_len(&format!("enc.pre_encode.conv.{idx}.bias"), ch)?;
    let tap_major: Vec<f32> = (0..9 * ch).map(|i| w[(i % ch) * 9 + i / ch]).collect();
    Ok(Conv2dCuda {
        w: upload_f32_weight(gpu, &tap_major)?,
        b: upload_f32_weight(gpu, &b)?,
    })
}

fn ensure_dev_buf(gpu: &CudaGpu, slot: &mut Option<CudaBuf>, bytes: usize) -> Result<u64, String> {
    let need = bytes.max(16);
    if slot.as_ref().is_none_or(|b| b.bytes() < need) {
        *slot = Some(gpu.alloc_dev(need.next_power_of_two())?);
    }
    Ok(slot.as_ref().expect("allocated").ptr())
}

fn ensure_pinned_buf(
    gpu: &CudaGpu,
    slot: &mut Option<PinnedBuf>,
    bytes: usize,
) -> Result<(), String> {
    let need = bytes.max(256);
    if slot.as_ref().is_none_or(|b| b.cap() < need) {
        *slot = Some(gpu.alloc_pinned(need.next_power_of_two())?);
    }
    Ok(())
}

impl CohereV2Cuda {
    pub(crate) fn load(t: &Tensors, spec: Spec) -> Result<Self, String> {
        let gpu = CudaGpu::get()?;
        gpu.check_alive()?;
        if !gpu.supports_cooperative_launch() {
            return Err("CUDA cooperative launch unavailable for Cohere V2".into());
        }
        if !(spec.enc_hd == 160 || spec.enc_hd == 128 || spec.enc_hd == 96)
            || !(spec.dec_hd == 128 || spec.dec_hd == 64)
            || !spec.enc_d.is_multiple_of(32)
            || !spec.enc_ffn.is_multiple_of(32)
            || !spec.dec_d.is_multiple_of(32)
            || spec.dec_d > 2048
            || !spec.dec_ffn.is_multiple_of(32)
            || spec.sub_stages == 0
            || spec.max_length == 0
            || spec.dec_heads == 0
            || spec.dec_kv_heads == 0
            || !spec.dec_heads.is_multiple_of(spec.dec_kv_heads)
        {
            return Err("Cohere V2 CUDA dimensions unsupported".into());
        }
        gpu.set_current()?;

        let dec_fn = if spec.dec_hd == 128 {
            gpu.fns().cohere2_dec_megakernel_hd128
        } else {
            gpu.fns().cohere2_dec_megakernel_hd64
        };
        let occ = gpu.max_active_blocks_per_sm(dec_fn, 512, 0)?;
        if occ == 0 {
            return Err("Cohere V2 CUDA decoder occupancy is zero".into());
        }
        let min_grid = spec.dec_heads as u32;
        let max_grid = (gpu.sm_count() * occ).min(DEC_MAX_GRID as u32);
        let dec_grid_x = gpu.sm_count().max(min_grid).min(max_grid);
        if (dec_grid_x as usize) < spec.dec_heads {
            return Err("Cohere V2 CUDA decoder grid too small for head count".into());
        }

        // 1. Subsampling
        let ch = spec.sub_channels;
        let conv0 = load_conv2d_cuda(gpu, t, 0, ch)?;
        let mut stages = Vec::with_capacity(spec.sub_stages - 1);
        for s in 0..spec.sub_stages - 1 {
            let idw = 3 * (s + 1) - 1;
            let ipw = 3 * (s + 1);
            let dw = load_conv2d_cuda(gpu, t, idw, ch)?;
            let pw = load_stacked_cuda(t, &[(&format!("enc.pre_encode.conv.{ipw}"), ch)], ch)?;
            stages.push((dw, pw));
        }
        let mut freq = spec.mels;
        for _ in 0..spec.sub_stages {
            freq = sub_len(freq);
        }
        let sub_out = load_stacked_cuda(t, &[("enc.pre_encode.out", spec.enc_d)], ch * freq)?;
        let sub = SubsamplingCuda {
            channels: ch,
            conv0,
            stages,
            out: sub_out,
        };

        // 2. Encoder blocks (parallel chunked host unpack, then sequential CUDA upload)
        struct EncBlockHost {
            norm_ff1: Vec<f32>,
            ff1_gate_up: HostMat,
            ff1_down: HostMat,
            norm_attn: Vec<f32>,
            attn_qkv: HostMat,
            attn_q_norm: Vec<f32>,
            attn_k_norm: Vec<f32>,
            attn_out: HostMat,
            norm_conv: Vec<f32>,
            conv_pw1: HostMat,
            conv_dw_taps: Vec<f32>,
            conv_bn_scale: Vec<f32>,
            conv_bn_shift: Vec<f32>,
            conv_pw2: HostMat,
            norm_ff2: Vec<f32>,
            ff2_gate_up: HostMat,
            ff2_down: HostMat,
        }
        let (d, ff, hd, kc) = (spec.enc_d, spec.enc_ffn, spec.enc_hd, spec.conv_kernel);
        let mut enc_blocks = Vec::with_capacity(spec.enc_layers);
        const ENC_UNPACK_CHUNK: usize = 4;
        for chunk_start in (0..spec.enc_layers).step_by(ENC_UNPACK_CHUNK) {
            let chunk_len = ENC_UNPACK_CHUNK.min(spec.enc_layers - chunk_start);
            let unpacked: Vec<Result<EncBlockHost, String>> =
                crate::cpu::team::map(chunk_len, |off| {
                    let idx = chunk_start + off;
                    let p = format!("enc.blocks.{idx}");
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
                    let conv_bn_scale: Vec<f32> = bn_w
                        .iter()
                        .zip(&bn_rv)
                        .map(|(w, v)| w / (v + spec.conv_bn_eps).sqrt())
                        .collect();
                    let conv_bn_shift: Vec<f32> = (0..d)
                        .map(|i| bn_b[i] + (dw_b[i] - bn_rm[i]) * conv_bn_scale[i])
                        .collect();
                    let conv_dw_taps: Vec<f32> =
                        (0..kc * d).map(|i| dw_w[(i % d) * kc + i / d]).collect();
                    Ok(EncBlockHost {
                        norm_ff1: t.f32_len(&format!("{p}.norm_ff1.weight"), d)?,
                        ff1_gate_up: HostMat::load_stacked(
                            t,
                            &[
                                (&format!("{p}.ff1.gate_proj"), ff),
                                (&format!("{p}.ff1.up_proj"), ff),
                            ],
                            d,
                            false,
                        )?,
                        ff1_down: HostMat::load_stacked(
                            t,
                            &[(&format!("{p}.ff1.down_proj"), d)],
                            ff,
                            false,
                        )?,
                        norm_attn: t.f32_len(&format!("{p}.norm_attn.weight"), d)?,
                        attn_qkv: HostMat::load_stacked(
                            t,
                            &[
                                (&format!("{p}.attn.linear_q"), d),
                                (&format!("{p}.attn.linear_k"), d),
                                (&format!("{p}.attn.linear_v"), d),
                            ],
                            d,
                            false,
                        )?,
                        attn_q_norm: t.f32_len(&format!("{p}.attn.q_norm.weight"), hd)?,
                        attn_k_norm: t.f32_len(&format!("{p}.attn.k_norm.weight"), hd)?,
                        attn_out: HostMat::load_stacked(
                            t,
                            &[(&format!("{p}.attn.linear_out"), d)],
                            d,
                            false,
                        )?,
                        norm_conv: t.f32_len(&format!("{p}.norm_conv.weight"), d)?,
                        conv_pw1: HostMat::load_stacked(
                            t,
                            &[(&format!("{p}.conv.pointwise1"), 2 * d)],
                            d,
                            false,
                        )?,
                        conv_dw_taps,
                        conv_bn_scale,
                        conv_bn_shift,
                        conv_pw2: HostMat::load_stacked(
                            t,
                            &[(&format!("{p}.conv.pointwise2"), d)],
                            d,
                            false,
                        )?,
                        norm_ff2: t.f32_len(&format!("{p}.norm_ff2.weight"), d)?,
                        ff2_gate_up: HostMat::load_stacked(
                            t,
                            &[
                                (&format!("{p}.ff2.gate_proj"), ff),
                                (&format!("{p}.ff2.up_proj"), ff),
                            ],
                            d,
                            false,
                        )?,
                        ff2_down: HostMat::load_stacked(
                            t,
                            &[(&format!("{p}.ff2.down_proj"), d)],
                            ff,
                            false,
                        )?,
                    })
                });
            for h in unpacked {
                let h = h?;
                enc_blocks.push(EncBlockCuda {
                    norm_ff1: upload_f32_weight(gpu, &h.norm_ff1)?,
                    ff1_gate_up: h.ff1_gate_up.into_cuda_layer()?,
                    ff1_down: h.ff1_down.into_cuda_layer()?,
                    norm_attn: upload_f32_weight(gpu, &h.norm_attn)?,
                    attn_qkv: h.attn_qkv.into_cuda_layer()?,
                    attn_q_norm: upload_f32_weight(gpu, &h.attn_q_norm)?,
                    attn_k_norm: upload_f32_weight(gpu, &h.attn_k_norm)?,
                    attn_out: h.attn_out.into_cuda_layer()?,
                    norm_conv: upload_f32_weight(gpu, &h.norm_conv)?,
                    conv_pw1: h.conv_pw1.into_cuda_layer()?,
                    conv_dw_taps: upload_f32_weight(gpu, &h.conv_dw_taps)?,
                    conv_bn_scale: upload_f32_weight(gpu, &h.conv_bn_scale)?,
                    conv_bn_shift: upload_f32_weight(gpu, &h.conv_bn_shift)?,
                    conv_pw2: h.conv_pw2.into_cuda_layer()?,
                    norm_ff2: upload_f32_weight(gpu, &h.norm_ff2)?,
                    ff2_gate_up: h.ff2_gate_up.into_cuda_layer()?,
                    ff2_down: h.ff2_down.into_cuda_layer()?,
                });
            }
        }

        let enc_final_norm = upload_f32_weight(gpu, &t.f32_len("enc.final_norm.weight", d)?)?;
        let enc_dec_proj = load_stacked_cuda(t, &[("enc_dec_proj", spec.dec_d)], d)?;

        // 3. Decoder blocks + tied embed (row-major scales, parallel host unpack)
        let (dd, dff, dhd) = (spec.dec_d, spec.dec_ffn, spec.dec_hd);
        let qd = spec.dec_heads * dhd;
        let kvd = spec.dec_kv_heads * dhd;
        let embed =
            HostMat::load_table(t, "dec.embed.token.weight", spec.vocab, dd)?.into_dec_mat(gpu)?;
        let embed_desc = embed.desc;

        struct DecBlockHost {
            norm_self: Vec<f32>,
            self_qkv: HostMat,
            self_q_norm: Vec<f32>,
            self_k_norm: Vec<f32>,
            self_out: HostMat,
            norm_cross: Vec<f32>,
            cross_q: HostMat,
            cross_q_norm: Vec<f32>,
            cross_kv: HostMat,
            cross_k_norm: Vec<f32>,
            cross_out: HostMat,
            norm_ff: Vec<f32>,
            ff_gate_up: HostMat,
            ff_down: HostMat,
        }
        let dec_unpacked: Vec<Result<DecBlockHost, String>> =
            crate::cpu::team::map(spec.dec_layers, |idx| {
                let p = format!("dec.blocks.{idx}");
                Ok(DecBlockHost {
                    norm_self: t.f32_len(&format!("{p}.norm_self.weight"), dd)?,
                    self_qkv: HostMat::load_stacked(
                        t,
                        &[
                            (&format!("{p}.self_attn.q"), qd),
                            (&format!("{p}.self_attn.k"), kvd),
                            (&format!("{p}.self_attn.v"), kvd),
                        ],
                        dd,
                        true,
                    )?,
                    self_q_norm: t.f32_len(&format!("{p}.self_attn.q_norm.weight"), dhd)?,
                    self_k_norm: t.f32_len(&format!("{p}.self_attn.k_norm.weight"), dhd)?,
                    self_out: HostMat::load_stacked(
                        t,
                        &[(&format!("{p}.self_attn.out"), dd)],
                        qd,
                        true,
                    )?,
                    norm_cross: t.f32_len(&format!("{p}.norm_cross.weight"), dd)?,
                    cross_q: HostMat::load_stacked(
                        t,
                        &[(&format!("{p}.cross_attn.q"), qd)],
                        dd,
                        true,
                    )?,
                    cross_q_norm: t.f32_len(&format!("{p}.cross_attn.q_norm.weight"), dhd)?,
                    cross_kv: HostMat::load_stacked(
                        t,
                        &[
                            (&format!("{p}.cross_attn.k"), qd),
                            (&format!("{p}.cross_attn.v"), qd),
                        ],
                        dd,
                        false,
                    )?,
                    cross_k_norm: t.f32_len(&format!("{p}.cross_attn.k_norm.weight"), dhd)?,
                    cross_out: HostMat::load_stacked(
                        t,
                        &[(&format!("{p}.cross_attn.out"), dd)],
                        qd,
                        true,
                    )?,
                    norm_ff: t.f32_len(&format!("{p}.norm_ff.weight"), dd)?,
                    ff_gate_up: HostMat::load_stacked(
                        t,
                        &[
                            (&format!("{p}.ffn.gate_proj"), dff),
                            (&format!("{p}.ffn.up_proj"), dff),
                        ],
                        dd,
                        true,
                    )?,
                    ff_down: HostMat::load_stacked(
                        t,
                        &[(&format!("{p}.ffn.down_proj"), dd)],
                        dff,
                        true,
                    )?,
                })
            });

        let mut dec_blocks = Vec::with_capacity(spec.dec_layers);
        let mut dec_descs = Vec::with_capacity(spec.dec_layers);
        for h in dec_unpacked {
            let h = h?;
            let b = DecBlockCuda {
                norm_self: upload_f32_weight(gpu, &h.norm_self)?,
                self_qkv: h.self_qkv.into_dec_mat(gpu)?,
                self_q_norm: upload_f32_weight(gpu, &h.self_q_norm)?,
                self_k_norm: upload_f32_weight(gpu, &h.self_k_norm)?,
                self_out: h.self_out.into_dec_mat(gpu)?,
                norm_cross: upload_f32_weight(gpu, &h.norm_cross)?,
                cross_q: h.cross_q.into_dec_mat(gpu)?,
                cross_q_norm: upload_f32_weight(gpu, &h.cross_q_norm)?,
                cross_kv: h.cross_kv.into_cuda_layer()?,
                cross_k_norm: upload_f32_weight(gpu, &h.cross_k_norm)?,
                cross_out: h.cross_out.into_dec_mat(gpu)?,
                norm_ff: upload_f32_weight(gpu, &h.norm_ff)?,
                ff_gate_up: h.ff_gate_up.into_dec_mat(gpu)?,
                ff_down: h.ff_down.into_dec_mat(gpu)?,
            };
            dec_descs.push(C2DecLayerDesc {
                norm_self_w: b.norm_self.ptr(),
                self_q_norm_w: b.self_q_norm.ptr(),
                self_k_norm_w: b.self_k_norm.ptr(),
                norm_cross_w: b.norm_cross.ptr(),
                cross_q_norm_w: b.cross_q_norm.ptr(),
                norm_ff_w: b.norm_ff.ptr(),
                self_qkv: b.self_qkv.desc,
                self_out: b.self_out.desc,
                cross_q: b.cross_q.desc,
                cross_out: b.cross_out.desc,
                ff_gate_up: b.ff_gate_up.desc,
                ff_down: b.ff_down.desc,
            });
            dec_blocks.push(b);
        }
        let dec_layers_desc = if dec_descs.is_empty() {
            gpu.upload_weight_bytes(&[0u8; 16])?
        } else {
            gpu.upload_weight_bytes(bytemuck::cast_slice(&dec_descs))?
        };
        let dec_final_norm = upload_f32_weight(gpu, &t.f32_len("dec.final_norm.weight", dd)?)?;
        let dec_rope_cs = upload_f32_weight(
            gpu,
            &build_rope_cs(spec.max_length, dhd, spec.dec_rope_theta),
        )?;

        // 4. Runtime buffers
        let init_enc_cap = 512usize;
        let enc_rope_vec = build_rope_cs(init_enc_cap, hd, spec.enc_rope_theta);
        let enc_rope_cs = gpu.alloc_dev(enc_rope_vec.len() * 4)?;
        gpu.upload_htod(&enc_rope_cs, bytemuck::cast_slice(&enc_rope_vec))?;

        let act = EncAct::alloc(gpu, &spec, 256)?;
        let kv_cache_bytes = (spec.dec_layers.max(1) * kvd * spec.max_length * 2).max(16);
        let max_dec_k = dd.max(dff).max(qd).max(32);
        let out_words = 1 + spec.max_length;
        let cross_partial_bytes = (spec.dec_heads * 16 * (4 + dhd) * 4).max(16);
        let dec_scratch = DecScratch {
            k_cache_f16: gpu.alloc_dev(kv_cache_bytes)?,
            v_cache_f16: gpu.alloc_dev(kv_cache_bytes)?,
            x_f32: gpu.alloc_dev((DEC_MAX_PREFILL * dd * 4).max(16))?,
            norm_f32: gpu.alloc_dev((dd * 4).max(16))?,
            qkv_f32: gpu.alloc_dev((DEC_MAX_PREFILL * (qd + 2 * kvd) * 4).max(16))?,
            att_f32: gpu.alloc_dev((DEC_MAX_PREFILL * qd * 4).max(16))?,
            ffn_f32: gpu.alloc_dev((DEC_MAX_PREFILL * dff * 4).max(16))?,
            x_q8: gpu.alloc_dev((DEC_MAX_PREFILL * max_dec_k).max(16))?,
            x_qs: gpu.alloc_dev((DEC_MAX_PREFILL * max_dec_k.div_ceil(32) * 4).max(16))?,
            partials: gpu.alloc_dev((dec_grid_x as usize * size_of::<C2BestRec>()).max(16))?,
            cross_partial: gpu.alloc_dev(cross_partial_bytes)?,
            state_ctrl: gpu.alloc_dev(32)?,
            bars: gpu.alloc_dev_zeroed(64 * 4)?,
            out_buf: gpu.alloc_dev((out_words * 4).max(16))?,
            args_dev: gpu.alloc_dev(size_of::<C2DecArgs>())?,
            pinned_args: gpu.alloc_pinned(size_of::<C2DecArgs>().max(256))?,
            pinned_out: gpu.alloc_pinned((out_words * 4).max(256))?,
        };

        // Pre-allocate subsampling scratch & pinned mel buffer (~20 s audio) to
        // eliminate first-call cuMemAlloc stalls on Windows WDDM.
        const INIT_T_MEL: usize = 2048;
        let init_h1 = sub_len(INIT_T_MEL);
        let init_w1 = sub_len(spec.mels);
        let mut init_max_elems = (INIT_T_MEL * spec.mels).max(init_h1 * init_w1 * ch);
        let (mut sh, mut sw) = (init_h1, init_w1);
        for _ in 0..sub.stages.len() {
            sh = sub_len(sh);
            sw = sub_len(sw);
            init_max_elems = init_max_elems.max(sh * sw * ch);
        }
        let init_rows_pw = (init_h1 * init_w1).max(sh);
        let init_max_k = ch.max(ch * sw);
        let pinned_mel = Some(gpu.alloc_pinned((INIT_T_MEL * spec.mels * 4).next_power_of_two())?);
        let sub_a = Some(gpu.alloc_dev((init_max_elems * 4).max(16).next_power_of_two())?);
        let sub_b = Some(gpu.alloc_dev((init_max_elems * 4).max(16).next_power_of_two())?);
        let sub_xq = Some(gpu.alloc_dev((init_rows_pw * init_max_k).max(16).next_power_of_two())?);
        let sub_xs = Some(
            gpu.alloc_dev(
                (init_rows_pw * init_max_k.div_ceil(32) * 4)
                    .max(16)
                    .next_power_of_two(),
            )?,
        );

        Ok(Self {
            gpu,
            spec,
            sub,
            enc_blocks,
            enc_final_norm,
            enc_dec_proj,
            _embed: embed,
            embed_desc,
            dec_blocks,
            dec_layers_desc,
            dec_final_norm,
            dec_rope_cs,
            dec_grid_x,
            state: Mutex::new(State {
                stream: gpu.create_stream()?,
                wait_ev: gpu.create_event(false)?,
                lengths_dev: gpu.alloc_dev(16)?,
                pinned_lengths: gpu.alloc_pinned(256)?,
                pinned_mel,
                sub_a,
                sub_b,
                sub_xq,
                sub_xs,
                enc_rope_cap: init_enc_cap,
                enc_rope_cs,
                act,
                graphs: VecDeque::new(),
                dec: dec_scratch,
            }),
        })
    }

    pub(crate) fn decode_features(
        &self,
        features: &[f32],
        t_mel: usize,
        n_valid: usize,
        prompt: &[usize],
        options: &Options,
    ) -> Result<Vec<usize>, String> {
        if options.cancelled()
            || prompt.is_empty()
            || prompt.len() > DEC_MAX_PROMPT
            || prompt.len() > self.spec.max_length
        {
            return Err("cohere2 cuda unsupported prompt or cancelled".into());
        }
        let mels = self.spec.mels;
        if features.len() != t_mel * mels {
            return Err("cohere2 cuda feature length mismatch".into());
        }

        // Compute subsampled output dimensions.
        let mut t_full = t_mel;
        let mut t_valid = n_valid;
        for _ in 0..self.spec.sub_stages {
            t_full = sub_len(t_full);
            t_valid = sub_len(t_valid);
        }
        if t_valid == 0 || t_full == 0 {
            return Ok(Vec::new());
        }
        let tile = if t_full <= 64 { 16 } else { 32 };
        let t_pad = t_full.next_multiple_of(tile);
        let t_pad_u32 = u32::try_from(t_pad).map_err(|_| "cohere2 t_pad overflow")?;

        self.gpu.check_alive()?;
        self.gpu.set_current()?;
        let mut state = self.state.lock();

        if t_pad > state.enc_rope_cap {
            let next = t_pad.next_power_of_two();
            let tbl = build_rope_cs(next, self.spec.enc_hd, self.spec.enc_rope_theta);
            let buf = self.gpu.alloc_dev(tbl.len() * 4)?;
            self.gpu.upload_htod(&buf, bytemuck::cast_slice(&tbl))?;
            state.enc_rope_cs = buf;
            state.enc_rope_cap = next;
            state.graphs.clear();
        }
        if t_pad_u32 > state.act.cap {
            let next_cap = t_pad_u32.max(state.act.cap.saturating_mul(2));
            state.act = EncAct::alloc(self.gpu, &self.spec, next_cap)?;
            state.graphs.clear();
        }

        let mel_bytes = features.len() * 4;
        ensure_pinned_buf(self.gpu, &mut state.pinned_mel, mel_bytes)?;
        state
            .pinned_mel
            .as_mut()
            .expect("allocated")
            .as_mut_bytes(mel_bytes)
            .copy_from_slice(bytemuck::cast_slice(features));

        let lengths_words = [t_full as u32, t_pad_u32, t_valid as u32, 0u32];
        state
            .pinned_lengths
            .as_mut_bytes(16)
            .copy_from_slice(bytemuck::cast_slice(&lengths_words));

        let stream = state.stream.raw();
        let wait_ev = state.wait_ev.raw();
        let mut prof = CudaProfiler::new();

        self.gpu.upload_htod_async(
            state.lengths_dev.ptr(),
            state.pinned_lengths.as_ptr(),
            16,
            stream,
        )?;

        // 1. Subsampling on GPU -> state.act.stream[0..t_full, enc_d]
        prof.mark(self.gpu, stream, "subsampling");
        self.run_subsampling_gpu(&mut state, t_mel, n_valid, t_full, t_pad, stream)?;

        // 2. 48-layer Conformer Encoder (CUDA-graphed by t_pad)
        if profile_enabled() {
            self.record_encoder_blocks(
                &state.act,
                state.lengths_dev.ptr(),
                state.enc_rope_cs.ptr(),
                t_pad_u32,
                stream,
                &mut prof,
            )?;
        } else if let Some(pos) = state.graphs.iter().position(|(gt, _)| *gt == t_pad_u32) {
            let entry = state.graphs.remove(pos).expect("valid");
            let rc = self.gpu.launch_graph(&entry.1, stream);
            state.graphs.push_back(entry);
            rc?;
        } else {
            let mut no_prof = CudaProfiler::new();
            match self.gpu.capture_graph(stream, || {
                self.record_encoder_blocks(
                    &state.act,
                    state.lengths_dev.ptr(),
                    state.enc_rope_cs.ptr(),
                    t_pad_u32,
                    stream,
                    &mut no_prof,
                )
            }) {
                Ok(Some(exec)) => {
                    self.gpu.launch_graph(&exec, stream)?;
                    if state.graphs.len() >= GRAPH_CACHE_CAP {
                        state.graphs.pop_front();
                    }
                    state.graphs.push_back((t_pad_u32, exec));
                }
                Ok(None) | Err(_) => {
                    self.record_encoder_blocks(
                        &state.act,
                        state.lengths_dev.ptr(),
                        state.enc_rope_cs.ptr(),
                        t_pad_u32,
                        stream,
                        &mut no_prof,
                    )?;
                }
            }
        }

        // 3. Final enc norm (+ block L-1 residual) -> enc_dec_proj -> cross_kv F16
        let t_valid_u32 = t_valid as u32;
        prof.mark(self.gpu, stream, "enc_final_proj");
        if self.enc_blocks.is_empty() {
            self.launch_rmsnorm_then_gemm(
                stream,
                &state.act,
                state.act.stream.ptr(),
                None,
                self.enc_final_norm.ptr(),
                &self.enc_dec_proj,
                state.act.enc_out.ptr(),
                t_valid_u32,
                self.spec.enc_d as u32,
                self.spec.enc_rms_eps,
            )?;
        } else {
            self.launch_rmsnorm_then_gemm(
                stream,
                &state.act,
                state.act.stream.ptr(),
                Some((state.act.branch.ptr(), self.spec.ffn_scale)),
                self.enc_final_norm.ptr(),
                &self.enc_dec_proj,
                state.act.enc_out.ptr(),
                t_valid_u32,
                self.spec.enc_d as u32,
                self.spec.enc_rms_eps,
            )?;
        }

        prof.mark(self.gpu, stream, "cross_kv");
        let shared_gs = self
            .dec_blocks
            .first()
            .and_then(|b| b.cross_kv.group_shift())
            .filter(|&gs| {
                self.dec_blocks
                    .iter()
                    .all(|b| b.cross_kv.group_shift() == Some(gs))
            });
        if let Some(gs) = shared_gs {
            self.gpu.launch_quantize_i8(
                stream,
                state.act.enc_out.ptr(),
                state.act.xq.ptr(),
                state.act.xs.ptr(),
                t_valid_u32,
                self.spec.dec_d as u32,
                gs,
                false,
            )?;
        }
        let qd = self.spec.dec_heads * self.spec.dec_hd;
        let layer_kv_bytes = t_valid * 2 * qd * 2;
        for (l, db) in self.dec_blocks.iter().enumerate() {
            if shared_gs.is_some() {
                self.gpu.launch_prequant_gemm(
                    stream,
                    &db.cross_kv,
                    state.act.xq.ptr(),
                    state.act.xs.ptr(),
                    state.act.cross_tmp.ptr(),
                    t_valid_u32,
                    0,
                )?;
            } else {
                self.gpu.encode_layer_gemm(
                    stream,
                    &db.cross_kv,
                    state.act.enc_out.ptr(),
                    state.act.xq.ptr(),
                    state.act.xs.ptr(),
                    state.act.cross_tmp.ptr(),
                    t_valid_u32,
                    0,
                )?;
            }
            let dst_f16 = state.act.cross_kv_f16.ptr() + (l * layer_kv_bytes) as u64;
            let mut a_kv = state.act.cross_tmp.ptr();
            let mut a_nw = db.cross_k_norm.ptr();
            let mut a_dst = dst_f16;
            let mut a_fr = t_valid as i32;
            let mut a_h = self.spec.dec_heads as i32;
            let mut a_hd = self.spec.dec_hd as i32;
            let mut a_eps = self.spec.dec_rms_eps;
            let mut args = [
                (&raw mut a_kv).cast(),
                (&raw mut a_nw).cast(),
                (&raw mut a_dst).cast(),
                (&raw mut a_fr).cast(),
                (&raw mut a_h).cast(),
                (&raw mut a_hd).cast(),
                (&raw mut a_eps).cast(),
            ];
            self.gpu.launch_kernel(
                self.gpu.fns().cohere2_cross_kv_knorm_f16,
                (t_valid_u32, self.spec.dec_heads as u32, 1),
                (128, 1, 1),
                stream,
                &mut args,
            )?;
        }

        // 4. Autonomous cooperative decoder megakernel (prefill + all greedy tokens!)
        prof.mark(self.gpu, stream, "decoder_mega");
        let mut prompt_arr = [0u32; DEC_MAX_PROMPT];
        for (dst, &tok) in prompt_arr.iter_mut().zip(prompt) {
            if tok >= self.spec.vocab {
                return Err(format!("cohere2 prompt token {tok} >= vocab"));
            }
            *dst = tok as u32;
        }
        let max_out = self.spec.max_length;
        let dec_args = C2DecArgs {
            layers_ptr: self.dec_layers_desc.ptr(),
            final_norm_w: self.dec_final_norm.ptr(),
            rope_cs: self.dec_rope_cs.ptr(),
            cross_kv_f16: state.act.cross_kv_f16.ptr(),
            k_cache_f16: state.dec.k_cache_f16.ptr(),
            v_cache_f16: state.dec.v_cache_f16.ptr(),
            x_f32: state.dec.x_f32.ptr(),
            norm_f32: state.dec.norm_f32.ptr(),
            qkv_f32: state.dec.qkv_f32.ptr(),
            att_f32: state.dec.att_f32.ptr(),
            ffn_f32: state.dec.ffn_f32.ptr(),
            x_q8: state.dec.x_q8.ptr(),
            x_qs: state.dec.x_qs.ptr(),
            partials: state.dec.partials.ptr(),
            cross_partial: state.dec.cross_partial.ptr(),
            state_ctrl: state.dec.state_ctrl.ptr(),
            bars: state.dec.bars.ptr(),
            out_buf: state.dec.out_buf.ptr(),
            embed: self.embed_desc,
            prompt: prompt_arr,
            rms_eps: self.spec.dec_rms_eps,
            n_layers: self.spec.dec_layers as i32,
            d: self.spec.dec_d as i32,
            heads: self.spec.dec_heads as i32,
            kv_heads: self.spec.dec_kv_heads as i32,
            ffn: self.spec.dec_ffn as i32,
            vocab: self.spec.vocab as i32,
            frames: t_valid as i32,
            prompt_len: prompt.len() as i32,
            max_length: self.spec.max_length as i32,
            eos: self.spec.eos as i32,
            max_out: max_out as i32,
        };
        let args_bytes = size_of::<C2DecArgs>();
        state
            .dec
            .pinned_args
            .as_mut_bytes(args_bytes)
            .copy_from_slice(bytemuck::bytes_of(&dec_args));

        self.gpu
            .memset_d32_async(state.dec.bars.ptr(), 0, 64, stream)?;
        self.gpu.upload_htod_async(
            state.dec.args_dev.ptr(),
            state.dec.pinned_args.as_ptr(),
            args_bytes,
            stream,
        )?;
        let dec_fn = if self.spec.dec_hd == 128 {
            self.gpu.fns().cohere2_dec_megakernel_hd128
        } else {
            self.gpu.fns().cohere2_dec_megakernel_hd64
        };
        let mut a_args = state.dec.args_dev.ptr();
        let mut kargs: [*mut c_void; 1] = [(&raw mut a_args).cast()];
        self.gpu.launch_cooperative_kernel(
            dec_fn,
            (self.dec_grid_x, 1, 1),
            (512, 1, 1),
            0,
            stream,
            &mut kargs,
        )?;
        prof.mark(self.gpu, stream, "end");

        let out_bytes = (1 + max_out) * 4;
        let host_out = state.dec.pinned_out.as_mut_ptr();
        self.gpu
            .download_dtoh_async(host_out, state.dec.out_buf.ptr(), out_bytes, stream)?;
        self.gpu.wait_stream(stream, wait_ev, "cuda cohere2")?;
        if profile_enabled() {
            prof.report(self.gpu);
        }

        if options.cancelled() {
            return Ok(Vec::new());
        }
        let words: &[u32] = bytemuck::cast_slice(state.dec.pinned_out.as_mut_bytes(out_bytes));
        let count = (words[0] as usize).min(max_out);
        Ok(words[1..1 + count].iter().map(|&id| id as usize).collect())
    }

    fn run_subsampling_gpu(
        &self,
        state: &mut State,
        t_mel: usize,
        n_valid: usize,
        t_full: usize,
        t_pad: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let ch = self.sub.channels;
        let mels = self.spec.mels;
        let mel_bytes = t_mel * mels * 4;
        let (h1, w1, hv1) = (sub_len(t_mel), sub_len(mels), sub_len(n_valid));

        // Ensure scratch buffers hold largest intermediate stage.
        let mut max_elems = (t_mel * mels).max(h1 * w1 * ch);
        let (mut sh, mut sw) = (h1, w1);
        for _ in 0..self.sub.stages.len() {
            sh = sub_len(sh);
            sw = sub_len(sw);
            max_elems = max_elems.max(sh * sw * ch);
        }
        let max_rows_pw = (h1 * w1).max(t_full);
        let max_k = ch.max(ch * sw);
        let a_ptr = ensure_dev_buf(self.gpu, &mut state.sub_a, max_elems * 4)?;
        let b_ptr = ensure_dev_buf(self.gpu, &mut state.sub_b, max_elems * 4)?;
        let xq_ptr = ensure_dev_buf(self.gpu, &mut state.sub_xq, max_rows_pw * max_k)?;
        let xs_ptr = ensure_dev_buf(
            self.gpu,
            &mut state.sub_xs,
            max_rows_pw * max_k.div_ceil(32) * 4,
        )?;

        // Upload mel features into `b_ptr`.
        let mel_host = state.pinned_mel.as_ref().expect("allocated").as_ptr();
        self.gpu
            .upload_htod_async(b_ptr, mel_host, mel_bytes, stream)?;

        // conv0 + SiLU + mask: b -> a
        {
            let tiles = w1.div_ceil(4);
            let mut a_x = b_ptr;
            let mut a_w = self.sub.conv0.w.ptr();
            let mut a_b = self.sub.conv0.b.ptr();
            let mut a_y = a_ptr;
            let mut p0 = t_mel as i32;
            let mut p1 = mels as i32;
            let mut p2 = ch as i32;
            let mut p3 = h1 as i32;
            let mut p4 = hv1 as i32;
            let mut p5 = w1 as i32;
            let mut args = [
                (&raw mut a_x).cast(),
                (&raw mut a_w).cast(),
                (&raw mut a_b).cast(),
                (&raw mut a_y).cast(),
                (&raw mut p0).cast(),
                (&raw mut p1).cast(),
                (&raw mut p2).cast(),
                (&raw mut p3).cast(),
                (&raw mut p4).cast(),
                (&raw mut p5).cast(),
            ];
            self.gpu.launch_kernel(
                self.gpu.fns().cohere2_sub_conv0_silu_f32,
                ((h1 * tiles) as u32, ch.div_ceil(256) as u32, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
        }

        let (mut h, mut w, mut hv) = (h1, w1, hv1);
        for (dw, pw) in &self.sub.stages {
            let (nh, nw, nhv) = (sub_len(h), sub_len(w), sub_len(hv));
            // dw2d: a -> b
            {
                let tiles = nw.div_ceil(4);
                let mut a_x = a_ptr;
                let mut a_w = dw.w.ptr();
                let mut a_b = dw.b.ptr();
                let mut a_y = b_ptr;
                let mut p0 = h as i32;
                let mut p1 = w as i32;
                let mut p2 = ch as i32;
                let mut p3 = nh as i32;
                let mut p4 = nhv as i32;
                let mut p5 = nw as i32;
                let mut args = [
                    (&raw mut a_x).cast(),
                    (&raw mut a_w).cast(),
                    (&raw mut a_b).cast(),
                    (&raw mut a_y).cast(),
                    (&raw mut p0).cast(),
                    (&raw mut p1).cast(),
                    (&raw mut p2).cast(),
                    (&raw mut p3).cast(),
                    (&raw mut p4).cast(),
                    (&raw mut p5).cast(),
                ];
                self.gpu.launch_kernel(
                    self.gpu.fns().cohere2_sub_dw2d_f32,
                    ((nh * tiles) as u32, ch.div_ceil(256) as u32, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
            // pw GEMM: b -> a
            self.gpu.encode_layer_gemm(
                stream,
                pw,
                b_ptr,
                xq_ptr,
                xs_ptr,
                a_ptr,
                (nh * nw) as u32,
                0,
            )?;
            // SiLU + mask invalid rows: in-place on a
            {
                let total = nh * nw * ch;
                let mut a_x = a_ptr;
                let mut a_rv = (nhv * nw) as i32;
                let mut a_rt = (nh * nw) as i32;
                let mut a_c = ch as i32;
                let mut args = [
                    (&raw mut a_x).cast(),
                    (&raw mut a_rv).cast(),
                    (&raw mut a_rt).cast(),
                    (&raw mut a_c).cast(),
                ];
                self.gpu.launch_kernel(
                    self.gpu.fns().cohere2_silu_mask_f32,
                    (total.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
            h = nh;
            w = nw;
            hv = nhv;
        }

        // Flatten [h, w, ch] (a) -> [h, ch * w] (b)
        {
            let total = h * w * ch;
            let mut a_x = a_ptr;
            let mut a_y = b_ptr;
            let mut a_h = h as i32;
            let mut a_w = w as i32;
            let mut a_c = ch as i32;
            let mut args = [
                (&raw mut a_x).cast(),
                (&raw mut a_y).cast(),
                (&raw mut a_h).cast(),
                (&raw mut a_w).cast(),
                (&raw mut a_c).cast(),
            ];
            self.gpu.launch_kernel(
                self.gpu.fns().cohere2_sub_flatten_f32,
                (total.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
        }

        // sub.out GEMM: b -> state.act.stream[0..t_full, enc_d]
        self.gpu.encode_layer_gemm(
            stream,
            &self.sub.out,
            b_ptr,
            xq_ptr,
            xs_ptr,
            state.act.stream.ptr(),
            h as u32,
            0,
        )?;
        if t_pad > t_full {
            let tail_off = (t_full * self.spec.enc_d * 4) as u64;
            let tail_words = (t_pad - t_full) * self.spec.enc_d;
            self.gpu
                .memset_d32_async(state.act.stream.ptr() + tail_off, 0, tail_words, stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rmsnorm_then_gemm(
        &self,
        stream: *mut c_void,
        act: &EncAct,
        x_ptr: u64,
        residual: Option<(u64, f32)>,
        norm_w: u64,
        mat: &CudaLayer,
        out_ptr: u64,
        rows: u32,
        d: u32,
        eps: f32,
    ) -> Result<(), String> {
        let fns = self.gpu.fns();
        if let Some(gs) = mat.group_shift() {
            if let Some((br_ptr, scale)) = residual {
                let mut a_x = x_ptr;
                let mut a_br = br_ptr;
                let mut a_sc = scale;
                let mut a_w = norm_w;
                let mut a_yq = act.xq.ptr();
                let mut a_ys = act.xs.ptr();
                let mut a_r = rows as i32;
                let mut a_d = d as i32;
                let mut a_eps = eps;
                let mut a_gs = gs as i32;
                let mut args = [
                    (&raw mut a_x).cast(),
                    (&raw mut a_br).cast(),
                    (&raw mut a_sc).cast(),
                    (&raw mut a_w).cast(),
                    (&raw mut a_yq).cast(),
                    (&raw mut a_ys).cast(),
                    (&raw mut a_r).cast(),
                    (&raw mut a_d).cast(),
                    (&raw mut a_eps).cast(),
                    (&raw mut a_gs).cast(),
                ];
                self.gpu.launch_kernel(
                    fns.res_scale_rmsnorm_quant_i8,
                    (rows, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            } else {
                let mut a_x = x_ptr;
                let mut a_w = norm_w;
                let mut a_yq = act.xq.ptr();
                let mut a_ys = act.xs.ptr();
                let mut a_r = rows as i32;
                let mut a_d = d as i32;
                let mut a_eps = eps;
                let mut a_gs = gs as i32;
                let mut args = [
                    (&raw mut a_x).cast(),
                    (&raw mut a_w).cast(),
                    (&raw mut a_yq).cast(),
                    (&raw mut a_ys).cast(),
                    (&raw mut a_r).cast(),
                    (&raw mut a_d).cast(),
                    (&raw mut a_eps).cast(),
                    (&raw mut a_gs).cast(),
                ];
                self.gpu.launch_kernel(
                    fns.rmsnorm_quant_i8,
                    (rows, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
            self.gpu
                .launch_prequant_gemm(stream, mat, act.xq.ptr(), act.xs.ptr(), out_ptr, rows, 0)
        } else {
            if let Some((br_ptr, scale)) = residual {
                let mut a_x = x_ptr;
                let mut a_br = br_ptr;
                let mut a_sc = scale;
                let mut a_w = norm_w;
                let mut a_y = act.norm.ptr();
                let mut a_r = rows as i32;
                let mut a_d = d as i32;
                let mut a_eps = eps;
                let mut args = [
                    (&raw mut a_x).cast(),
                    (&raw mut a_br).cast(),
                    (&raw mut a_sc).cast(),
                    (&raw mut a_w).cast(),
                    (&raw mut a_y).cast(),
                    (&raw mut a_r).cast(),
                    (&raw mut a_d).cast(),
                    (&raw mut a_eps).cast(),
                ];
                self.gpu.launch_kernel(
                    fns.res_scale_rmsnorm_f32,
                    (rows, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            } else {
                let mut a_x = x_ptr;
                let mut a_w = norm_w;
                let mut a_y = act.norm.ptr();
                let mut a_r = rows as i32;
                let mut a_d = d as i32;
                let mut a_eps = eps;
                let mut args = [
                    (&raw mut a_x).cast(),
                    (&raw mut a_w).cast(),
                    (&raw mut a_y).cast(),
                    (&raw mut a_r).cast(),
                    (&raw mut a_d).cast(),
                    (&raw mut a_eps).cast(),
                ];
                self.gpu.launch_kernel(
                    fns.rmsnorm_f32,
                    (rows, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
            self.gpu.encode_layer_gemm(
                stream,
                mat,
                act.norm.ptr(),
                act.xq.ptr(),
                act.xs.ptr(),
                out_ptr,
                rows,
                0,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_swiglu_then_gemm(
        &self,
        stream: *mut c_void,
        act: &EncAct,
        mat: &CudaLayer,
        out_ptr: u64,
        rows: u32,
        ffn: u32,
    ) -> Result<(), String> {
        let fns = self.gpu.fns();
        if let Some(gs) = mat.group_shift() {
            let groups = rows * (ffn >> gs);
            let mut a_w = act.wide.ptr();
            let mut a_xq = act.xq.ptr();
            let mut a_xs = act.xs.ptr();
            let mut a_r = rows as i32;
            let mut a_f = ffn as i32;
            let mut a_gs = gs as i32;
            let mut args = [
                (&raw mut a_w).cast(),
                (&raw mut a_xq).cast(),
                (&raw mut a_xs).cast(),
                (&raw mut a_r).cast(),
                (&raw mut a_f).cast(),
                (&raw mut a_gs).cast(),
            ];
            self.gpu.launch_kernel(
                fns.swiglu_quant_i8,
                (groups.div_ceil(4), 1, 1),
                (128, 1, 1),
                stream,
                &mut args,
            )?;
            self.gpu
                .launch_prequant_gemm(stream, mat, act.xq.ptr(), act.xs.ptr(), out_ptr, rows, 0)
        } else {
            let total = rows * ffn;
            let mut a_w = act.wide.ptr();
            let mut a_o = act.qkv_f32.ptr(); // scratch >= rows * ffn
            let mut a_r = rows as i32;
            let mut a_f = ffn as i32;
            let mut args = [
                (&raw mut a_w).cast(),
                (&raw mut a_o).cast(),
                (&raw mut a_r).cast(),
                (&raw mut a_f).cast(),
            ];
            self.gpu.launch_kernel(
                fns.swiglu_f32,
                (total.div_ceil(256), 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
            self.gpu.encode_layer_gemm(
                stream,
                mat,
                act.qkv_f32.ptr(),
                act.xq.ptr(),
                act.xs.ptr(),
                out_ptr,
                rows,
                0,
            )
        }
    }

    fn record_encoder_blocks(
        &self,
        act: &EncAct,
        lengths_ptr: u64,
        rope_cs_ptr: u64,
        t_pad: u32,
        stream: *mut c_void,
        prof: &mut CudaProfiler,
    ) -> Result<(), String> {
        let fns = self.gpu.fns();
        let d = self.spec.enc_d as u32;
        let ffn = self.spec.enc_ffn as u32;
        let heads = self.spec.enc_heads as u32;
        let hd = self.spec.enc_hd as u32;
        let eps = self.spec.enc_rms_eps;
        let ffn_scale = self.spec.ffn_scale;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let attn_fn = match hd {
            160 => fns.cohere2_flash_attn_hd160,
            128 => fns.cohere2_flash_attn_hd128,
            _ => fns.cohere2_flash_attn_hd96,
        };

        for (i, block) in self.enc_blocks.iter().enumerate() {
            // 1. FF1: (residual from prev FF2) + norm_ff1 -> gate_up -> SwiGLU -> down
            prof.mark(self.gpu, stream, "enc_ff1");
            let prev_res = if i > 0 {
                Some((act.branch.ptr(), ffn_scale))
            } else {
                None
            };
            self.launch_rmsnorm_then_gemm(
                stream,
                act,
                act.stream.ptr(),
                prev_res,
                block.norm_ff1.ptr(),
                &block.ff1_gate_up,
                act.wide.ptr(),
                t_pad,
                d,
                eps,
            )?;
            self.launch_swiglu_then_gemm(
                stream,
                act,
                &block.ff1_down,
                act.branch.ptr(),
                t_pad,
                ffn,
            )?;

            // 2. Attention: res(ffn_scale) + norm_attn -> qkv -> QK-norm+RoPE -> FlashAttn -> out
            prof.mark(self.gpu, stream, "enc_qkv");
            self.launch_rmsnorm_then_gemm(
                stream,
                act,
                act.stream.ptr(),
                Some((act.branch.ptr(), ffn_scale)),
                block.norm_attn.ptr(),
                &block.attn_qkv,
                act.qkv_f32.ptr(),
                t_pad,
                d,
                eps,
            )?;
            prof.mark(self.gpu, stream, "enc_rope");
            {
                let mut a_in = act.qkv_f32.ptr();
                let mut a_qn = block.attn_q_norm.ptr();
                let mut a_kn = block.attn_k_norm.ptr();
                let mut a_cs = rope_cs_ptr;
                let mut a_out = act.qkv_f16.ptr();
                let mut a_len = lengths_ptr;
                let mut a_h = heads as i32;
                let mut a_hd = hd as i32;
                let mut a_eps = eps;
                let mut a_sc = attn_scale;
                let mut args = [
                    (&raw mut a_in).cast(),
                    (&raw mut a_qn).cast(),
                    (&raw mut a_kn).cast(),
                    (&raw mut a_cs).cast(),
                    (&raw mut a_out).cast(),
                    (&raw mut a_len).cast(),
                    (&raw mut a_h).cast(),
                    (&raw mut a_hd).cast(),
                    (&raw mut a_eps).cast(),
                    (&raw mut a_sc).cast(),
                ];
                self.gpu.launch_kernel(
                    fns.cohere2_qk_norm_rope_f16,
                    (t_pad, heads, 1),
                    (128, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
            prof.mark(self.gpu, stream, "enc_attn");
            {
                let mut a_qkv = act.qkv_f16.ptr();
                let mut a_out = act.att.ptr();
                let mut a_len = lengths_ptr;
                let mut a_h = heads as i32;
                let mut args = [
                    (&raw mut a_qkv).cast(),
                    (&raw mut a_out).cast(),
                    (&raw mut a_len).cast(),
                    (&raw mut a_h).cast(),
                ];
                self.gpu.launch_kernel(
                    attn_fn,
                    (t_pad.div_ceil(64), heads, 1),
                    (128, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
            prof.mark(self.gpu, stream, "enc_attn_out");
            self.gpu.encode_layer_gemm(
                stream,
                &block.attn_out,
                act.att.ptr(),
                act.xq.ptr(),
                act.xs.ptr(),
                act.branch.ptr(),
                t_pad,
                0,
            )?;

            // 3. Conv: res(1.0) + norm_conv -> pw1 -> GLU+mask -> DW+BN+SiLU -> pw2
            prof.mark(self.gpu, stream, "enc_conv");
            self.launch_rmsnorm_then_gemm(
                stream,
                act,
                act.stream.ptr(),
                Some((act.branch.ptr(), 1.0)),
                block.norm_conv.ptr(),
                &block.conv_pw1,
                act.wide.ptr(),
                t_pad,
                d,
                eps,
            )?;
            {
                let td = t_pad * d;
                let mut a_w = act.wide.ptr();
                let mut a_g = act.gated.ptr();
                let mut a_len = lengths_ptr;
                let mut a_d = d as i32;
                let mut args = [
                    (&raw mut a_w).cast(),
                    (&raw mut a_g).cast(),
                    (&raw mut a_len).cast(),
                    (&raw mut a_d).cast(),
                ];
                self.gpu.launch_kernel(
                    fns.cohere2_glu_mask_f32,
                    (td.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
            if let Some(gs) = block.conv_pw2.group_shift() {
                let groups = t_pad * (d >> gs);
                let mut a_x = act.gated.ptr();
                let mut a_w = block.conv_dw_taps.ptr();
                let mut a_bs = block.conv_bn_scale.ptr();
                let mut a_bf = block.conv_bn_shift.ptr();
                let mut a_yq = act.xq.ptr();
                let mut a_ys = act.xs.ptr();
                let mut a_len = lengths_ptr;
                let mut a_d = d as i32;
                let mut a_k = self.spec.conv_kernel as i32;
                let mut a_pad = (self.spec.conv_kernel as i32 - 1) / 2;
                let mut a_gs = gs as i32;
                let mut args = [
                    (&raw mut a_x).cast(),
                    (&raw mut a_w).cast(),
                    (&raw mut a_bs).cast(),
                    (&raw mut a_bf).cast(),
                    (&raw mut a_yq).cast(),
                    (&raw mut a_ys).cast(),
                    (&raw mut a_len).cast(),
                    (&raw mut a_d).cast(),
                    (&raw mut a_k).cast(),
                    (&raw mut a_pad).cast(),
                    (&raw mut a_gs).cast(),
                ];
                self.gpu.launch_kernel(
                    fns.dw_conv1d_bn_silu_quant_i8,
                    (groups.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    stream,
                    &mut args,
                )?;
                self.gpu.launch_prequant_gemm(
                    stream,
                    &block.conv_pw2,
                    act.xq.ptr(),
                    act.xs.ptr(),
                    act.branch.ptr(),
                    t_pad,
                    0,
                )?;
            } else {
                let mut a_x = act.gated.ptr();
                let mut a_w = block.conv_dw_taps.ptr();
                let mut a_bs = block.conv_bn_scale.ptr();
                let mut a_bf = block.conv_bn_shift.ptr();
                let mut a_y = act.att.ptr();
                let mut a_len = lengths_ptr;
                let mut a_d = d as i32;
                let mut a_k = self.spec.conv_kernel as i32;
                let mut a_pad = (self.spec.conv_kernel as i32 - 1) / 2;
                let mut args = [
                    (&raw mut a_x).cast(),
                    (&raw mut a_w).cast(),
                    (&raw mut a_bs).cast(),
                    (&raw mut a_bf).cast(),
                    (&raw mut a_y).cast(),
                    (&raw mut a_len).cast(),
                    (&raw mut a_d).cast(),
                    (&raw mut a_k).cast(),
                    (&raw mut a_pad).cast(),
                ];
                self.gpu.launch_kernel(
                    fns.dw_conv1d_bn_silu_f32,
                    (d.div_ceil(256), t_pad, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
                self.gpu.encode_layer_gemm(
                    stream,
                    &block.conv_pw2,
                    act.att.ptr(),
                    act.xq.ptr(),
                    act.xs.ptr(),
                    act.branch.ptr(),
                    t_pad,
                    0,
                )?;
            }

            // 4. FF2: res(1.0) + norm_ff2 -> gate_up -> SwiGLU -> down
            //    (FF2's `stream += ffn_scale * branch` fuses into next block or enc_final_norm!)
            prof.mark(self.gpu, stream, "enc_ff2");
            self.launch_rmsnorm_then_gemm(
                stream,
                act,
                act.stream.ptr(),
                Some((act.branch.ptr(), 1.0)),
                block.norm_ff2.ptr(),
                &block.ff2_gate_up,
                act.wide.ptr(),
                t_pad,
                d,
                eps,
            )?;
            self.launch_swiglu_then_gemm(
                stream,
                act,
                &block.ff2_down,
                act.branch.ptr(),
                t_pad,
                ffn,
            )?;
        }
        Ok(())
    }
}
