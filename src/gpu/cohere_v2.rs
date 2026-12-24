//! End-to-end resident wgpu (Vulkan & DirectX 12) engine for Cohere Transcribe 2
//! and 2 Nano (`cohere_asr_v2`).
//!
//! Runs subsampling, all Conformer encoder layers, cross-KV projection, prompt
//! prefill, and multi-step GPU-autonomous greedy decoding in portable standard
//! WGSL (`< 16 KB` workgroup storage, zero subgroup or vendor-specific
//! extensions) with lazy CPU fallback weight loading.

use super::encoder::{
    dispatch_elem, layout, make_group, put, storage, uniform, MatKind, Quad, SlotKind, STRIDE,
};
use super::int8_dot;
use super::wgpu_imp::WgpuGpu;
use super::{
    pipeline, pop_scopes, prefer_vec4_32, push_scopes, read_mapped, Gpu, FLAG_BIAS, VEC4_TILE,
    VEC4_TILE_32,
};
use crate::cpu::gemm::Precision;
use crate::cpu::tensors::Tensors;
use crate::models::families::cohere_v2::GpuSpec as Spec;
use crate::Options;
use parking_lot::Mutex;
use std::fmt;

const MAX_PROMPT: usize = 32;
const FIRST_DEC_CHUNK: usize = 24;
const NEXT_DEC_CHUNK: usize = 32;
const LM_HEAD_ITERS: u32 = 4;

const DEC_FLAG_NORM: u32 = 1;
const DEC_FLAG_BIAS: u32 = 2;
const DEC_EPI_STORE: u32 = 0 << 2;
const DEC_EPI_RESIDUAL: u32 = 1 << 2;
const DEC_EPI_SWIGLU: u32 = 2 << 2;
const DEC_EPI_ARGMAX: u32 = 3 << 2;
const DEC_FLAG_IS_Q8: u32 = 16;
const DEC_FLAG_SKIP_PREFILL: u32 = 32;

const S_SUB_CONV0: usize = 0;
const S_SUB_FLATTEN: usize = 1;
const S_SUB_OUT_GEMM: usize = 2;
const S_RMS_PLAIN: usize = 3;
const S_RMS_FFN: usize = 4;
const S_RMS_ONE: usize = 5;
const S_RMS_FINAL: usize = 6;
const S_SWIGLU: usize = 7;
const S_QK_ROPE: usize = 8;
const S_FLASH: usize = 9;
const S_GLU: usize = 10;
const S_DWCONV: usize = 11;
const S_ENC_DEC_PROJ: usize = 12;
const S_DEC_EMBED_INIT: usize = 13;
const S_DEC_LM_HEAD: usize = 14;
const S_DEC_NEXT: usize = 15;
const S_BASE: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SubConvParams {
    h: u32,
    w: u32,
    ch: u32,
    h_out: u32,
    hv_out: u32,
    w_out: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsParams {
    rows: u32,
    d: u32,
    eps: f32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct QkRopeParams {
    t_full: u32,
    t_valid: u32,
    d: u32,
    heads: u32,
    hd: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FlashParams {
    t_full: u32,
    t_valid: u32,
    d: u32,
    heads: u32,
    hd: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DwConvParams {
    t_full: u32,
    t_valid: u32,
    d: u32,
    kernel_size: u32,
    pad: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CrossKvParams {
    t_valid: u32,
    stride_t: u32,
    layer_idx: u32,
    heads: u32,
    hd: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecGemvParams {
    n_out: u32,
    k: u32,
    flags: u32,
    iters: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecSelfAttnParams {
    layer_idx: u32,
    heads: u32,
    kv_heads: u32,
    hd: u32,
    max_len: u32,
    qd: u32,
    kvd: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecCrossAttnParams {
    layer_idx: u32,
    heads: u32,
    hd: u32,
    eps: f32,
}

type OpPair = (wgpu::BindGroupLayout, wgpu::ComputePipeline);

pub(crate) struct CoherePipes {
    sub_conv0: OpPair,
    sub_dw2d: OpPair,
    silu_mask: OpPair,
    sub_flatten: OpPair,
    rmsnorm_res: OpPair,
    swiglu: OpPair,
    qk_norm_rope: OpPair,
    flash_attn: OpPair,
    glu_mask: OpPair,
    dwconv: OpPair,
    cross_kv_knorm: OpPair,
    dec_embed_init: OpPair,
    dec_gemv: OpPair,
    dec_self_attn: OpPair,
    dec_cross_attn: OpPair,
    dec_next: OpPair,
}

impl CoherePipes {
    pub(super) fn build(gpu: &WgpuGpu) -> Result<Self, String> {
        use SlotKind::{Read as R, Uniform as U, Write as W};
        let device = gpu.device();
        let op =
            |kinds: &[SlotKind], src: &str, entry: &str, label: &str| -> Result<OpPair, String> {
                let l = layout(device, kinds, &format!("trit-c2-{label}"));
                let p = pipeline(device, &l, src, entry, &format!("c2-{label}"))?;
                Ok((l, p))
            };
        Ok(Self {
            sub_conv0: op(
                &[R, R, R, W, U],
                include_str!("shaders/cohere_v2/sub_conv0_silu.wgsl"),
                "sub_conv0_silu",
                "sub-conv0",
            )?,
            sub_dw2d: op(
                &[R, R, R, W, U],
                include_str!("shaders/cohere_v2/sub_dw2d.wgsl"),
                "sub_dw2d",
                "sub-dw2d",
            )?,
            silu_mask: op(
                &[W, U],
                include_str!("shaders/cohere_v2/silu_mask.wgsl"),
                "silu_mask",
                "silu-mask",
            )?,
            sub_flatten: op(
                &[R, W, U],
                include_str!("shaders/cohere_v2/sub_flatten.wgsl"),
                "sub_flatten",
                "sub-flatten",
            )?,
            rmsnorm_res: op(
                &[W, R, R, W, U],
                include_str!("shaders/cohere_v2/rmsnorm_res.wgsl"),
                "rmsnorm_res",
                "rmsnorm-res",
            )?,
            swiglu: op(
                &[R, W, U],
                include_str!("shaders/cohere_v2/swiglu.wgsl"),
                "swiglu",
                "swiglu",
            )?,
            qk_norm_rope: op(
                &[W, R, R, R, U],
                include_str!("shaders/cohere_v2/qk_norm_rope.wgsl"),
                "qk_norm_rope",
                "qk-norm-rope",
            )?,
            flash_attn: op(
                &[R, W, U],
                include_str!("shaders/cohere_v2/flash_attn.wgsl"),
                "flash_attn",
                "flash-attn",
            )?,
            glu_mask: op(
                &[R, W, U],
                include_str!("shaders/cohere_v2/glu_mask.wgsl"),
                "glu_mask",
                "glu-mask",
            )?,
            dwconv: op(
                &[R, R, R, R, W, U],
                include_str!("shaders/cohere_v2/dwconv1d_bn_silu.wgsl"),
                "dwconv1d_bn_silu",
                "dwconv",
            )?,
            cross_kv_knorm: op(
                &[R, R, W, U],
                include_str!("shaders/cohere_v2/cross_kv_knorm.wgsl"),
                "cross_kv_knorm",
                "cross-kv-knorm",
            )?,
            dec_embed_init: op(
                &[R, R, R, W, R, U],
                include_str!("shaders/cohere_v2/dec_embed_init.wgsl"),
                "dec_embed_init",
                "dec-embed-init",
            )?,
            dec_gemv: op(
                &[R, R, R, R, R, W, R, U],
                include_str!("shaders/cohere_v2/dec_gemv.wgsl"),
                "dec_gemv",
                "dec-gemv",
            )?,
            dec_self_attn: op(
                &[R, R, R, R, W, W, W, R, U],
                include_str!("shaders/cohere_v2/dec_self_attn.wgsl"),
                "dec_self_attn",
                "dec-self-attn",
            )?,
            dec_cross_attn: op(
                &[R, R, R, W, R, U],
                include_str!("shaders/cohere_v2/dec_cross_attn.wgsl"),
                "dec_cross_attn",
                "dec-cross-attn",
            )?,
            dec_next: op(
                &[R, R, W, W, R, R, W, U],
                include_str!("shaders/cohere_v2/dec_next.wgsl"),
                "dec_next",
                "dec-next",
            )?,
        })
    }
}

#[derive(Clone, Copy)]
enum GemmPipeKind {
    F32,
    F32Vec4,
    F16,
    F16Vec4,
    Int8,
}

struct GemmPipes {
    f32: Option<wgpu::ComputePipeline>,
    f32_vec4: Option<wgpu::ComputePipeline>,
    f32_vec4_32: Option<wgpu::ComputePipeline>,
    f16: Option<wgpu::ComputePipeline>,
    f16_vec4: Option<wgpu::ComputePipeline>,
    f16_vec4_32: Option<wgpu::ComputePipeline>,
    int8: Option<wgpu::ComputePipeline>,
    int8_32: Option<wgpu::ComputePipeline>,
    f32_tile: (u32, u32),
    f16_tile: (u32, u32),
    gemm_layout: wgpu::BindGroupLayout,
    ternary_layout: wgpu::BindGroupLayout,
}

impl GemmPipes {
    fn dispatch(
        &self,
        kind: GemmPipeKind,
        tile: (u32, u32),
        m: u32,
        n: u32,
    ) -> (&wgpu::ComputePipeline, (u32, u32)) {
        if prefer_vec4_32(m, n) {
            let p32 = match kind {
                GemmPipeKind::F32Vec4 => self.f32_vec4_32.as_ref(),
                GemmPipeKind::F16Vec4 => self.f16_vec4_32.as_ref(),
                GemmPipeKind::Int8 => self.int8_32.as_ref(),
                _ => None,
            };
            if let Some(p) = p32 {
                return (p, VEC4_TILE_32);
            }
        }
        (self.pipeline(kind), tile)
    }

    fn pipeline(&self, kind: GemmPipeKind) -> &wgpu::ComputePipeline {
        match kind {
            GemmPipeKind::F32 => self.f32.as_ref().expect("f32 gemm verified at load"),
            GemmPipeKind::F32Vec4 => self
                .f32_vec4
                .as_ref()
                .or(self.f32.as_ref())
                .expect("f32 gemm verified at load"),
            GemmPipeKind::F16 => self.f16.as_ref().expect("f16 gemm verified at load"),
            GemmPipeKind::F16Vec4 => self
                .f16_vec4
                .as_ref()
                .or(self.f16.as_ref())
                .expect("f16 gemm verified at load"),
            GemmPipeKind::Int8 => self.int8.as_ref().expect("int8 gemm verified at load"),
        }
    }

    fn choose(&self, mat: &WgpuMat) -> (GemmPipeKind, (u32, u32)) {
        let k_vec4 = mat.k.is_multiple_of(4);
        match mat.kind {
            MatKind::F32 if k_vec4 && self.f32_vec4.is_some() => (GemmPipeKind::F32Vec4, VEC4_TILE),
            MatKind::F32 => (GemmPipeKind::F32, self.f32_tile),
            MatKind::F16 if k_vec4 && self.f16_vec4.is_some() => (GemmPipeKind::F16Vec4, VEC4_TILE),
            MatKind::F16 => (GemmPipeKind::F16, self.f16_tile),
            MatKind::Int8 => (GemmPipeKind::Int8, VEC4_TILE),
            MatKind::Ternary => unreachable!("Cohere V2 does not use ternary weights"),
        }
    }
}

struct WgpuMat {
    kind: MatKind,
    n: u32,
    k: u32,
    flags: u32,
    weight: wgpu::Buffer,
    scales: Option<wgpu::Buffer>,
    bias: Option<wgpu::Buffer>,
}

struct DecMatWgpu {
    is_q8: bool,
    n: u32,
    k: u32,
    weight: wgpu::Buffer,
    scales: Option<wgpu::Buffer>,
    bias: Option<wgpu::Buffer>,
}

struct Conv2dWgpu {
    w: wgpu::Buffer,
    b: wgpu::Buffer,
}

struct SubWgpu {
    channels: usize,
    freq_out: usize,
    conv0: Conv2dWgpu,
    stages: Vec<(Conv2dWgpu, WgpuMat)>,
    out: WgpuMat,
}

struct EncBlockWgpu {
    norm_ff1: wgpu::Buffer,
    ff1_gate_up: WgpuMat,
    ff1_down: WgpuMat,
    norm_attn: wgpu::Buffer,
    attn_qkv: WgpuMat,
    attn_q_norm: wgpu::Buffer,
    attn_k_norm: wgpu::Buffer,
    attn_out: WgpuMat,
    norm_conv: wgpu::Buffer,
    conv_pw1: WgpuMat,
    conv_dw_taps: wgpu::Buffer,
    conv_bn_scale: wgpu::Buffer,
    conv_bn_shift: wgpu::Buffer,
    conv_pw2: WgpuMat,
    norm_ff2: wgpu::Buffer,
    ff2_gate_up: WgpuMat,
    ff2_down: WgpuMat,
}

struct DecBlockWgpu {
    norm_self: wgpu::Buffer,
    self_qkv: DecMatWgpu,
    self_q_norm: wgpu::Buffer,
    self_k_norm: wgpu::Buffer,
    self_out: DecMatWgpu,
    norm_cross: wgpu::Buffer,
    cross_q: DecMatWgpu,
    cross_q_norm: wgpu::Buffer,
    cross_kv: WgpuMat,
    cross_k_norm: wgpu::Buffer,
    cross_out: DecMatWgpu,
    norm_ff: wgpu::Buffer,
    ff_gate_up: DecMatWgpu,
    ff_down: DecMatWgpu,
}

enum HostMat {
    Q8 {
        n: usize,
        k: usize,
        codes: Vec<i8>,
        scales: Vec<f32>,
        bias: Option<Vec<f32>>,
    },
    F16 {
        n: usize,
        k: usize,
        bits: Vec<u16>,
        bias: Option<Vec<f32>>,
    },
    F32 {
        n: usize,
        k: usize,
        vals: Vec<f32>,
        bias: Option<Vec<f32>>,
    },
}

impl HostMat {
    fn load_stacked(
        t: &Tensors,
        parts: &[(&str, usize)],
        k: usize,
        allow_f32: bool,
    ) -> Result<Self, String> {
        let total_out: usize = parts.iter().map(|(_, n)| *n).sum();
        let all_q8 = k.is_multiple_of(32)
            && parts
                .iter()
                .all(|(name, _)| t.precision_of(&format!("{name}.weight")) == Precision::Q8_0);
        let all_f32 = allow_f32
            && parts
                .iter()
                .all(|(name, _)| t.precision_of(&format!("{name}.weight")) == Precision::F32);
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
        } else if all_f32 {
            let mut vals = Vec::with_capacity(total_out * k);
            for &(name, n) in parts {
                vals.extend_from_slice(&t.f32_len(&format!("{name}.weight"), n * k)?);
            }
            Ok(Self::F32 {
                n: total_out,
                k,
                vals,
                bias,
            })
        } else {
            let mut bits = Vec::with_capacity(total_out * k);
            for &(name, n) in parts {
                bits.extend_from_slice(&t.f16_bits(&format!("{name}.weight"), n * k)?);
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
            let mut scales = Vec::with_capacity(rows * (k / 32));
            t.read_q8_0_into(name, rows * k, &mut codes, None, Some(&mut scales))?;
            Ok(Self::Q8 {
                n: rows,
                k,
                codes,
                scales,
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

    fn upload_gemm(self, gpu: &WgpuGpu) -> Result<WgpuMat, String> {
        match self {
            Self::Q8 {
                n,
                k,
                codes,
                scales,
                bias,
            } => {
                let mut flags = 5u32 << 2;
                let bias_buf = match bias {
                    Some(b) => {
                        flags |= FLAG_BIAS;
                        Some(gpu.upload("trit-c2-bias", bytemuck::cast_slice(&b))?)
                    }
                    None => None,
                };
                Ok(WgpuMat {
                    kind: MatKind::Int8,
                    n: n as u32,
                    k: k as u32,
                    flags,
                    weight: gpu.upload("trit-c2-q8", bytemuck::cast_slice(&codes))?,
                    scales: Some(gpu.upload("trit-c2-sc", bytemuck::cast_slice(&scales))?),
                    bias: bias_buf,
                })
            }
            Self::F16 { n, k, bits, bias } => {
                let mut flags = 0u32;
                let bias_buf = match bias {
                    Some(b) => {
                        flags |= FLAG_BIAS;
                        Some(gpu.upload("trit-c2-bias", bytemuck::cast_slice(&b))?)
                    }
                    None => None,
                };
                Ok(WgpuMat {
                    kind: MatKind::F16,
                    n: n as u32,
                    k: k as u32,
                    flags,
                    weight: gpu.upload("trit-c2-f16", bytemuck::cast_slice(&bits))?,
                    scales: None,
                    bias: bias_buf,
                })
            }
            Self::F32 { n, k, vals, bias } => {
                let mut flags = 0u32;
                let bias_buf = match bias {
                    Some(b) => {
                        flags |= FLAG_BIAS;
                        Some(gpu.upload("trit-c2-bias", bytemuck::cast_slice(&b))?)
                    }
                    None => None,
                };
                Ok(WgpuMat {
                    kind: MatKind::F32,
                    n: n as u32,
                    k: k as u32,
                    flags,
                    weight: gpu.upload("trit-c2-f32", bytemuck::cast_slice(&vals))?,
                    scales: None,
                    bias: bias_buf,
                })
            }
        }
    }

    fn upload_dec(self, gpu: &WgpuGpu) -> Result<DecMatWgpu, String> {
        match self {
            Self::Q8 {
                n,
                k,
                codes,
                scales,
                bias,
            } => {
                let bias_buf = match bias {
                    Some(b) => Some(gpu.upload("trit-c2-dec-bias", bytemuck::cast_slice(&b))?),
                    None => None,
                };
                Ok(DecMatWgpu {
                    is_q8: true,
                    n: n as u32,
                    k: k as u32,
                    weight: gpu.upload("trit-c2-dec-q8", bytemuck::cast_slice(&codes))?,
                    scales: Some(gpu.upload("trit-c2-dec-sc", bytemuck::cast_slice(&scales))?),
                    bias: bias_buf,
                })
            }
            Self::F16 { n, k, bits, bias } => {
                let bias_buf = match bias {
                    Some(b) => Some(gpu.upload("trit-c2-dec-bias", bytemuck::cast_slice(&b))?),
                    None => None,
                };
                Ok(DecMatWgpu {
                    is_q8: false,
                    n: n as u32,
                    k: k as u32,
                    weight: gpu.upload("trit-c2-dec-f16", bytemuck::cast_slice(&bits))?,
                    scales: None,
                    bias: bias_buf,
                })
            }
            Self::F32 { n, k, vals, bias } => {
                let bits: Vec<u16> = vals
                    .iter()
                    .map(|&v| crate::cpu::tensors::f32_to_f16(v))
                    .collect();
                Self::F16 { n, k, bits, bias }.upload_dec(gpu)
            }
        }
    }
}

struct GemmBind {
    pipe: GemmPipeKind,
    group: wgpu::BindGroup,
    dot: Option<int8_dot::Product>,
    n: u32,
    tile: (u32, u32),
}

struct EncLayerBind {
    rms_ff1: wgpu::BindGroup,
    ff1_gu: GemmBind,
    ff1_down: GemmBind,
    rms_attn: wgpu::BindGroup,
    attn_qkv: GemmBind,
    qk_rope: wgpu::BindGroup,
    attn_out: GemmBind,
    rms_conv: wgpu::BindGroup,
    conv_pw1: GemmBind,
    dwconv: wgpu::BindGroup,
    conv_pw2: GemmBind,
    rms_ff2: wgpu::BindGroup,
    ff2_gu: GemmBind,
    ff2_down: GemmBind,
}

struct DecLayerBind {
    cross_kv_gemm: GemmBind,
    cross_kv_knorm: wgpu::BindGroup,
    self_qkv: wgpu::BindGroup,
    self_attn: wgpu::BindGroup,
    self_out: wgpu::BindGroup,
    cross_q: wgpu::BindGroup,
    cross_attn: wgpu::BindGroup,
    cross_out: wgpu::BindGroup,
    ff_gate_up: wgpu::BindGroup,
    ff_down: wgpu::BindGroup,
}

struct SubStageBind {
    dw: wgpu::BindGroup,
    pw: GemmBind,
    silu: wgpu::BindGroup,
}

struct Bound {
    sub_cap: usize,
    enc_cap: u32,
    enc_rope_cap: usize,
    int8_cap: usize,
    sub_conv0: wgpu::BindGroup,
    sub_stages: Vec<SubStageBind>,
    sub_flatten: wgpu::BindGroup,
    sub_out: GemmBind,
    enc_layers: Vec<EncLayerBind>,
    swiglu: wgpu::BindGroup,
    flash_attn: wgpu::BindGroup,
    glu_mask: wgpu::BindGroup,
    enc_final_rms: wgpu::BindGroup,
    enc_dec_proj: GemmBind,
    dec_layers: Vec<DecLayerBind>,
    dec_embed_init: wgpu::BindGroup,
    dec_lm_head: wgpu::BindGroup,
    dec_next: wgpu::BindGroup,
}

struct Act {
    /// Frames of features that `sub_a` and `sub_b` have room for.
    sub_cap: usize,
    sub_a: wgpu::Buffer,
    sub_b: wgpu::Buffer,
    enc_cap: u32,
    stream: wgpu::Buffer,
    branch: wgpu::Buffer,
    norm: wgpu::Buffer,
    wide: wgpu::Buffer,
    qkv: wgpu::Buffer,
    att: wgpu::Buffer,
    gated: wgpu::Buffer,
    enc_out: wgpu::Buffer,
    cross_tmp: wgpu::Buffer,
    cross_kv: wgpu::Buffer,
    enc_rope_cap: usize,
    enc_rope_cs: wgpu::Buffer,
    int8_cap: usize,
    int8_x: Option<int8_dot::Input>,
    // Decoder fixed buffers
    dec_x: wgpu::Buffer,
    dec_qkv: wgpu::Buffer,
    dec_q_cross: wgpu::Buffer,
    dec_att: wgpu::Buffer,
    dec_ffn: wgpu::Buffer,
    dec_partials: wgpu::Buffer,
    dec_k_cache: wgpu::Buffer,
    dec_v_cache: wgpu::Buffer,
    dec_prompt: wgpu::Buffer,
    dec_st: wgpu::Buffer,
    dec_out_tokens: wgpu::Buffer,
    readback: wgpu::Buffer,
    readback_bytes: u64,
}

struct State {
    act: Act,
    bound: Option<Bound>,
    params: wgpu::Buffer,
    params_cpu: Vec<u8>,
}

/// GPU-resident Cohere Transcribe 2 / 2 Nano wgpu engine (Vulkan & DirectX 12).
pub(crate) struct CohereV2Wgpu {
    gpu: &'static WgpuGpu,
    spec: Spec,
    pipes: &'static CoherePipes,
    gemm: GemmPipes,
    int8_dot: Option<&'static int8_dot::Ops>,
    any_sub_int8: bool,
    sub: SubWgpu,
    enc_blocks: Vec<EncBlockWgpu>,
    enc_final_norm: wgpu::Buffer,
    enc_dec_proj: WgpuMat,
    embed: DecMatWgpu,
    dec_blocks: Vec<DecBlockWgpu>,
    dec_final_norm: wgpu::Buffer,
    dec_rope_cs: wgpu::Buffer,
    lm_head_groups: u32,
    state: Mutex<State>,
}

impl fmt::Debug for CohereV2Wgpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CohereV2Wgpu")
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

/// Values that the two buffers of the subsampler hold for `frames` frames: the
/// output of the first convolution, and the features or what the later ones
/// give, a quarter of it.
fn sub_elems(spec: &Spec, frames: usize) -> (usize, usize) {
    let ch = spec.sub_channels;
    let (mut h, mut w) = (sub_len(frames), sub_len(spec.mels));
    let first = h * w * ch;
    let mut rest = frames * spec.mels;
    for _ in 1..spec.sub_stages {
        (h, w) = (sub_len(h), sub_len(w));
        rest = rest.max(h * w * ch);
    }
    (first, rest)
}

fn upload_f32(gpu: &WgpuGpu, label: &str, data: &[f32]) -> Result<wgpu::Buffer, String> {
    gpu.upload(label, bytemuck::cast_slice(data))
}

fn load_conv2d(gpu: &WgpuGpu, t: &Tensors, idx: usize, ch: usize) -> Result<Conv2dWgpu, String> {
    let w = t.f32_len(&format!("enc.pre_encode.conv.{idx}.weight"), ch * 9)?;
    let b = t.f32_len(&format!("enc.pre_encode.conv.{idx}.bias"), ch)?;
    let tap_major: Vec<f32> = (0..9 * ch).map(|i| w[(i % ch) * 9 + i / ch]).collect();
    Ok(Conv2dWgpu {
        w: upload_f32(gpu, "trit-c2-sub-w", &tap_major)?,
        b: upload_f32(gpu, "trit-c2-sub-b", &b)?,
    })
}

fn alloc_rw(device: &wgpu::Device, label: &str, bytes: u64) -> Result<wgpu::Buffer, String> {
    let size = bytes.max(16).next_multiple_of(16);
    let limits = device.limits();
    if size > limits.max_buffer_size || size > limits.max_storage_buffer_binding_size {
        return Err(format!(
            "{label} is {size} bytes, above the GPU buffer limit"
        ));
    }
    Ok(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    }))
}

impl CohereV2Wgpu {
    fn sub_dw_slot(&self, s: usize) -> usize {
        S_BASE + s * 3
    }

    fn sub_pw_slot(&self, s: usize) -> usize {
        S_BASE + s * 3 + 1
    }

    fn sub_silu_slot(&self, s: usize) -> usize {
        S_BASE + s * 3 + 2
    }

    fn enc_mat_slot(&self, layer: usize, which: usize) -> usize {
        S_BASE + self.sub.stages.len() * 3 + layer * 8 + which
    }

    fn dec_slot(&self, layer: usize, which: usize) -> usize {
        S_BASE + self.sub.stages.len() * 3 + self.enc_blocks.len() * 8 + layer * 10 + which
    }

    pub(crate) fn load(t: &Tensors, spec: Spec) -> Result<Self, String> {
        let gpu = Gpu::get()?;
        if gpu.is_cuda() {
            return Err("CUDA is active; CohereV2Wgpu is for wgpu backends".into());
        }
        let gpu = gpu.wgpu();
        let align = gpu.device().limits().min_uniform_buffer_offset_alignment as usize;
        if align > STRIDE {
            return Err(format!("GPU uniform alignment is {align}, above {STRIDE}"));
        }
        if !matches!(spec.enc_hd, 64 | 96 | 128 | 160)
            || !matches!(spec.dec_hd, 64 | 128)
            || !spec.enc_d.is_multiple_of(32)
            || !spec.enc_ffn.is_multiple_of(32)
            || !spec.dec_d.is_multiple_of(32)
            || spec.dec_d > 3072
            || !spec.dec_ffn.is_multiple_of(32)
            || spec.dec_ffn > 3072
            || spec.sub_stages == 0
            || spec.max_length == 0
            || spec.dec_heads == 0
            || spec.dec_kv_heads == 0
            || !spec.dec_heads.is_multiple_of(spec.dec_kv_heads)
        {
            return Err("Cohere V2 wgpu dimensions unsupported".into());
        }

        let pipes = gpu.cohere_v2_ops()?;
        let (f32_p, f32_tile) = gpu.gemm_f32_entry()?;
        let (f16_p, f16_tile) = gpu.gemm_f16_entry()?;
        let gemm = GemmPipes {
            f32: Some(f32_p.clone()),
            f32_vec4: gpu.gemm_f32_vec4_pipeline().cloned(),
            f32_vec4_32: gpu.gemm_f32_vec4_32_pipeline().cloned(),
            f16: Some(f16_p.clone()),
            f16_vec4: gpu.gemm_f16_vec4_pipeline().cloned(),
            f16_vec4_32: gpu.gemm_f16_vec4_32_pipeline().cloned(),
            int8: gpu.int8_tiled_pipeline().cloned(),
            int8_32: gpu.int8_tiled_32_pipeline().cloned(),
            f32_tile: *f32_tile,
            f16_tile: *f16_tile,
            gemm_layout: gpu.gemm_layout().clone(),
            ternary_layout: gpu.ternary_layout().clone(),
        };

        // 1. Subsampling
        let ch = spec.sub_channels;
        let conv0 = load_conv2d(gpu, t, 0, ch)?;
        let mut stages = Vec::with_capacity(spec.sub_stages - 1);
        for s in 0..spec.sub_stages - 1 {
            let idw = 3 * (s + 1) - 1;
            let ipw = 3 * (s + 1);
            let dw = load_conv2d(gpu, t, idw, ch)?;
            let pw =
                HostMat::load_stacked(t, &[(&format!("enc.pre_encode.conv.{ipw}"), ch)], ch, true)?
                    .upload_gemm(gpu)?;
            stages.push((dw, pw));
        }
        let mut freq_out = spec.mels;
        for _ in 0..spec.sub_stages {
            freq_out = sub_len(freq_out);
        }
        let sub_out = HostMat::load_stacked(
            t,
            &[("enc.pre_encode.out", spec.enc_d)],
            ch * freq_out,
            true,
        )?
        .upload_gemm(gpu)?;
        let sub = SubWgpu {
            channels: ch,
            freq_out,
            conv0,
            stages,
            out: sub_out,
        };

        // 2. Encoder blocks (parallel chunked host unpack, then GPU upload)
        struct EncHost {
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
        const CHUNK: usize = 4;
        for start in (0..spec.enc_layers).step_by(CHUNK) {
            let count = CHUNK.min(spec.enc_layers - start);
            let unpacked: Vec<Result<EncHost, String>> = crate::cpu::team::map(count, |off| {
                let idx = start + off;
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
                Ok(EncHost {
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
                enc_blocks.push(EncBlockWgpu {
                    norm_ff1: upload_f32(gpu, "trit-c2-norm", &h.norm_ff1)?,
                    ff1_gate_up: h.ff1_gate_up.upload_gemm(gpu)?,
                    ff1_down: h.ff1_down.upload_gemm(gpu)?,
                    norm_attn: upload_f32(gpu, "trit-c2-norm", &h.norm_attn)?,
                    attn_qkv: h.attn_qkv.upload_gemm(gpu)?,
                    attn_q_norm: upload_f32(gpu, "trit-c2-qnorm", &h.attn_q_norm)?,
                    attn_k_norm: upload_f32(gpu, "trit-c2-knorm", &h.attn_k_norm)?,
                    attn_out: h.attn_out.upload_gemm(gpu)?,
                    norm_conv: upload_f32(gpu, "trit-c2-norm", &h.norm_conv)?,
                    conv_pw1: h.conv_pw1.upload_gemm(gpu)?,
                    conv_dw_taps: upload_f32(gpu, "trit-c2-dw", &h.conv_dw_taps)?,
                    conv_bn_scale: upload_f32(gpu, "trit-c2-bns", &h.conv_bn_scale)?,
                    conv_bn_shift: upload_f32(gpu, "trit-c2-bnf", &h.conv_bn_shift)?,
                    conv_pw2: h.conv_pw2.upload_gemm(gpu)?,
                    norm_ff2: upload_f32(gpu, "trit-c2-norm", &h.norm_ff2)?,
                    ff2_gate_up: h.ff2_gate_up.upload_gemm(gpu)?,
                    ff2_down: h.ff2_down.upload_gemm(gpu)?,
                });
            }
        }

        let enc_final_norm = upload_f32(
            gpu,
            "trit-c2-enc-final-norm",
            &t.f32_len("enc.final_norm.weight", d)?,
        )?;
        let enc_dec_proj = HostMat::load_stacked(t, &[("enc_dec_proj", spec.dec_d)], d, false)?
            .upload_gemm(gpu)?;

        // 3. Decoder blocks + tied embedding table
        let (dd, dff, dhd) = (spec.dec_d, spec.dec_ffn, spec.dec_hd);
        let qd = spec.dec_heads * dhd;
        let kvd = spec.dec_kv_heads * dhd;
        let embed =
            HostMat::load_table(t, "dec.embed.token.weight", spec.vocab, dd)?.upload_dec(gpu)?;

        struct DecHost {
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
        let dec_unpacked: Vec<Result<DecHost, String>> =
            crate::cpu::team::map(spec.dec_layers, |idx| {
                let p = format!("dec.blocks.{idx}");
                Ok(DecHost {
                    norm_self: t.f32_len(&format!("{p}.norm_self.weight"), dd)?,
                    self_qkv: HostMat::load_stacked(
                        t,
                        &[
                            (&format!("{p}.self_attn.q"), qd),
                            (&format!("{p}.self_attn.k"), kvd),
                            (&format!("{p}.self_attn.v"), kvd),
                        ],
                        dd,
                        false,
                    )?,
                    self_q_norm: t.f32_len(&format!("{p}.self_attn.q_norm.weight"), dhd)?,
                    self_k_norm: t.f32_len(&format!("{p}.self_attn.k_norm.weight"), dhd)?,
                    self_out: HostMat::load_stacked(
                        t,
                        &[(&format!("{p}.self_attn.out"), dd)],
                        qd,
                        false,
                    )?,
                    norm_cross: t.f32_len(&format!("{p}.norm_cross.weight"), dd)?,
                    cross_q: HostMat::load_stacked(
                        t,
                        &[(&format!("{p}.cross_attn.q"), qd)],
                        dd,
                        false,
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
                        false,
                    )?,
                    norm_ff: t.f32_len(&format!("{p}.norm_ff.weight"), dd)?,
                    ff_gate_up: HostMat::load_stacked(
                        t,
                        &[
                            (&format!("{p}.ffn.gate_proj"), dff),
                            (&format!("{p}.ffn.up_proj"), dff),
                        ],
                        dd,
                        false,
                    )?,
                    ff_down: HostMat::load_stacked(
                        t,
                        &[(&format!("{p}.ffn.down_proj"), dd)],
                        dff,
                        false,
                    )?,
                })
            });

        let mut dec_blocks = Vec::with_capacity(spec.dec_layers);
        for h in dec_unpacked {
            let h = h?;
            dec_blocks.push(DecBlockWgpu {
                norm_self: upload_f32(gpu, "trit-c2-dec-norm", &h.norm_self)?,
                self_qkv: h.self_qkv.upload_dec(gpu)?,
                self_q_norm: upload_f32(gpu, "trit-c2-dec-qn", &h.self_q_norm)?,
                self_k_norm: upload_f32(gpu, "trit-c2-dec-kn", &h.self_k_norm)?,
                self_out: h.self_out.upload_dec(gpu)?,
                norm_cross: upload_f32(gpu, "trit-c2-dec-norm", &h.norm_cross)?,
                cross_q: h.cross_q.upload_dec(gpu)?,
                cross_q_norm: upload_f32(gpu, "trit-c2-dec-qn", &h.cross_q_norm)?,
                cross_kv: h.cross_kv.upload_gemm(gpu)?,
                cross_k_norm: upload_f32(gpu, "trit-c2-dec-kn", &h.cross_k_norm)?,
                cross_out: h.cross_out.upload_dec(gpu)?,
                norm_ff: upload_f32(gpu, "trit-c2-dec-norm", &h.norm_ff)?,
                ff_gate_up: h.ff_gate_up.upload_dec(gpu)?,
                ff_down: h.ff_down.upload_dec(gpu)?,
            });
        }
        let dec_final_norm = upload_f32(
            gpu,
            "trit-c2-dec-final-norm",
            &t.f32_len("dec.final_norm.weight", dd)?,
        )?;
        let dec_rope_cs = upload_f32(
            gpu,
            "trit-c2-dec-rope",
            &build_rope_cs(spec.max_length, dhd, spec.dec_rope_theta),
        )?;

        // Check int8 pipeline availability if any GEMM matrix is Int8.
        let any_sub_int8 = sub.stages.iter().any(|(_, m)| m.kind == MatKind::Int8);
        let any_int8 = any_sub_int8
            || sub.out.kind == MatKind::Int8
            || enc_dec_proj.kind == MatKind::Int8
            || enc_blocks.iter().any(|b| {
                [
                    &b.ff1_gate_up,
                    &b.ff1_down,
                    &b.attn_qkv,
                    &b.attn_out,
                    &b.conv_pw1,
                    &b.conv_pw2,
                    &b.ff2_gate_up,
                    &b.ff2_down,
                ]
                .iter()
                .any(|m| m.kind == MatKind::Int8)
            })
            || dec_blocks.iter().any(|b| b.cross_kv.kind == MatKind::Int8);
        if any_int8 && gemm.int8.is_none() {
            return Err("GPU int8 tiled pipeline is unavailable for Cohere V2".into());
        }
        let int8_dot = if any_int8 { gpu.int8_dot_ops() } else { None };

        // Flush staged weight uploads before building runtime workspace.
        gpu.queue().submit([]);
        gpu.instance().poll_all(true);

        let lm_head_groups = (spec.vocab as u32).div_ceil(4 * LM_HEAD_ITERS);
        let init_enc_cap = 256u32;
        let init_rope_cap = 512usize;
        let init_sub_cap = 2048;
        let init_int8_need = if int8_dot.is_some() {
            Self::int8_values_needed(&spec, &sub, any_sub_int8, init_sub_cap, init_enc_cap)
        } else {
            0
        };
        let device = gpu.device();
        let readback_bytes = ((8 + spec.max_length) * 4) as u64;
        let act = Self::alloc_act(
            device,
            gpu,
            &spec,
            init_sub_cap,
            init_enc_cap,
            init_rope_cap,
            init_int8_need,
            lm_head_groups,
            readback_bytes,
        )?;

        let total_slots =
            S_BASE + sub.stages.len() * 3 + enc_blocks.len() * 8 + dec_blocks.len() * 10;
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-c2-params"),
            size: (total_slots * STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let state = State {
            act,
            bound: None,
            params,
            params_cpu: vec![0u8; total_slots * STRIDE],
        };

        let engine = Self {
            gpu,
            spec,
            pipes,
            gemm,
            int8_dot,
            any_sub_int8,
            sub,
            enc_blocks,
            enc_final_norm,
            enc_dec_proj,
            embed,
            dec_blocks,
            dec_final_norm,
            dec_rope_cs,
            lm_head_groups,
            state: Mutex::new(state),
        };
        // Pre-populate static decoder uniform params and pre-build all bind groups.
        {
            let mut st = engine.state.lock();
            engine.fill_static_decoder_params(&mut st.params_cpu);
            engine.rebuild_binds(&mut st);
        }
        Ok(engine)
    }

    fn int8_values_needed(
        spec: &Spec,
        sub: &SubWgpu,
        any_sub_int8: bool,
        sub_cap: usize,
        enc_cap: u32,
    ) -> usize {
        let sub_out_k = if sub.out.kind == MatKind::Int8 {
            sub.freq_out * sub.channels
        } else {
            0
        };
        let cols = spec.enc_d.max(spec.enc_ffn).max(spec.dec_d).max(sub_out_k);
        let mut need = (enc_cap as usize).saturating_mul(cols);
        if any_sub_int8 {
            need = need.max(sub_elems(spec, sub_cap).1);
        }
        need
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_act(
        device: &wgpu::Device,
        gpu: &WgpuGpu,
        s: &Spec,
        sub_cap: usize,
        enc_cap: u32,
        enc_rope_cap: usize,
        int8_need: usize,
        lm_head_groups: u32,
        readback_bytes: u64,
    ) -> Result<Act, String> {
        let cap = enc_cap as usize;
        let (d, ffn, dd, dff, dhd) = (s.enc_d, s.enc_ffn, s.dec_d, s.dec_ffn, s.dec_hd);
        let qd = s.dec_heads * dhd;
        let kvd = s.dec_kv_heads * dhd;
        let wide_cols = (2 * ffn).max(2 * d);
        let qkv_cols = (3 * d).max(ffn);
        let rope_tbl = build_rope_cs(enc_rope_cap, s.enc_hd, s.enc_rope_theta);
        let enc_rope_cs = upload_f32(gpu, "trit-c2-enc-rope", &rope_tbl)?;
        let (int8_cap, int8_x) = if int8_need > 0 {
            let cap_i8 = int8_need.next_power_of_two();
            match u32::try_from(cap_i8)
                .ok()
                .and_then(|v| int8_dot::Input::try_new(device, v).ok())
            {
                Some(buf) => (cap_i8, Some(buf)),
                None => (cap_i8, None),
            }
        } else {
            (0, None)
        };

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-c2-readback"),
            size: readback_bytes.next_multiple_of(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (first, rest) = sub_elems(s, sub_cap);

        Ok(Act {
            sub_cap,
            sub_a: alloc_rw(device, "trit-c2-sub-a", (first * 4) as u64)?,
            sub_b: alloc_rw(device, "trit-c2-sub-b", (rest * 4) as u64)?,
            enc_cap,
            stream: alloc_rw(device, "trit-c2-stream", (cap * d * 4) as u64)?,
            branch: alloc_rw(device, "trit-c2-branch", (cap * d * 4) as u64)?,
            norm: alloc_rw(device, "trit-c2-norm", (cap * d * 4) as u64)?,
            wide: alloc_rw(device, "trit-c2-wide", (cap * wide_cols * 4) as u64)?,
            qkv: alloc_rw(device, "trit-c2-qkv", (cap * qkv_cols * 4) as u64)?,
            att: alloc_rw(device, "trit-c2-att", (cap * d * 4) as u64)?,
            gated: alloc_rw(device, "trit-c2-gated", (cap * d * 4) as u64)?,
            enc_out: alloc_rw(device, "trit-c2-enc-out", (cap * dd * 4) as u64)?,
            cross_tmp: alloc_rw(device, "trit-c2-cross-tmp", (cap * 2 * qd * 4) as u64)?,
            cross_kv: alloc_rw(
                device,
                "trit-c2-cross-kv",
                (s.dec_layers.max(1) * cap * 2 * qd * 2) as u64,
            )?,
            enc_rope_cap,
            enc_rope_cs,
            int8_cap,
            int8_x,
            dec_x: alloc_rw(device, "trit-c2-dec-x", (dd * 4) as u64)?,
            dec_qkv: alloc_rw(device, "trit-c2-dec-qkv", ((qd + 2 * kvd) * 4) as u64)?,
            dec_q_cross: alloc_rw(device, "trit-c2-dec-qc", (qd * 4) as u64)?,
            dec_att: alloc_rw(device, "trit-c2-dec-att", (qd * 4) as u64)?,
            dec_ffn: alloc_rw(device, "trit-c2-dec-ffn", (dff * 4) as u64)?,
            dec_partials: alloc_rw(device, "trit-c2-dec-part", u64::from(lm_head_groups) * 8)?,
            dec_k_cache: alloc_rw(
                device,
                "trit-c2-k-cache",
                (s.dec_layers.max(1) * kvd * s.max_length * 2) as u64,
            )?,
            dec_v_cache: alloc_rw(
                device,
                "trit-c2-v-cache",
                (s.dec_layers.max(1) * kvd * s.max_length * 2) as u64,
            )?,
            dec_prompt: alloc_rw(device, "trit-c2-prompt", (MAX_PROMPT * 4) as u64)?,
            dec_st: alloc_rw(device, "trit-c2-st", 32)?,
            dec_out_tokens: alloc_rw(device, "trit-c2-out-tok", (s.max_length * 4) as u64)?,
            readback,
            readback_bytes,
        })
    }

    fn ensure_capacity(
        &self,
        state: &mut State,
        frames: usize,
        enc_need: u32,
    ) -> Result<(), String> {
        let device = self.gpu.device();
        let mut grew = false;
        if frames > state.act.sub_cap {
            let cap = frames.next_power_of_two();
            let (first, rest) = sub_elems(&self.spec, cap);
            state.act.sub_a = alloc_rw(device, "trit-c2-sub-a", (first * 4) as u64)?;
            state.act.sub_b = alloc_rw(device, "trit-c2-sub-b", (rest * 4) as u64)?;
            state.act.sub_cap = cap;
            grew = true;
        }
        if enc_need > state.act.enc_cap {
            let cap_u32 = enc_need.max(64).next_power_of_two();
            let cap = cap_u32 as usize;
            let s = &self.spec;
            let (d, ffn, dd, dhd) = (s.enc_d, s.enc_ffn, s.dec_d, s.dec_hd);
            let qd = s.dec_heads * dhd;
            let wide_cols = (2 * ffn).max(2 * d);
            let qkv_cols = (3 * d).max(ffn);
            state.act.stream = alloc_rw(device, "trit-c2-stream", (cap * d * 4) as u64)?;
            state.act.branch = alloc_rw(device, "trit-c2-branch", (cap * d * 4) as u64)?;
            state.act.norm = alloc_rw(device, "trit-c2-norm", (cap * d * 4) as u64)?;
            state.act.wide = alloc_rw(device, "trit-c2-wide", (cap * wide_cols * 4) as u64)?;
            state.act.qkv = alloc_rw(device, "trit-c2-qkv", (cap * qkv_cols * 4) as u64)?;
            state.act.att = alloc_rw(device, "trit-c2-att", (cap * d * 4) as u64)?;
            state.act.gated = alloc_rw(device, "trit-c2-gated", (cap * d * 4) as u64)?;
            state.act.enc_out = alloc_rw(device, "trit-c2-enc-out", (cap * dd * 4) as u64)?;
            state.act.cross_tmp = alloc_rw(device, "trit-c2-cross-tmp", (cap * 2 * qd * 4) as u64)?;
            state.act.cross_kv = alloc_rw(
                device,
                "trit-c2-cross-kv",
                (s.dec_layers.max(1) * cap * 2 * qd * 2) as u64,
            )?;
            state.act.enc_cap = cap_u32;
            grew = true;
        }
        if (enc_need as usize) > state.act.enc_rope_cap {
            let next = (enc_need as usize).next_power_of_two();
            let tbl = build_rope_cs(next, self.spec.enc_hd, self.spec.enc_rope_theta);
            state.act.enc_rope_cs = upload_f32(self.gpu, "trit-c2-enc-rope", &tbl)?;
            state.act.enc_rope_cap = next;
            grew = true;
        }
        if self.int8_dot.is_some() {
            let need_i8 = Self::int8_values_needed(
                &self.spec,
                &self.sub,
                self.any_sub_int8,
                state.act.sub_cap,
                state.act.enc_cap,
            );
            if need_i8 > state.act.int8_cap {
                let cap_i8 = need_i8.next_power_of_two();
                let had = state.act.int8_x.is_some();
                state.act.int8_x = u32::try_from(cap_i8)
                    .ok()
                    .and_then(|v| int8_dot::Input::try_new(device, v).ok());
                state.act.int8_cap = cap_i8;
                if had || state.act.int8_x.is_some() {
                    grew = true;
                }
            }
        }
        if grew {
            state.bound = None;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_gemm(
        &self,
        params: &wgpu::Buffer,
        mat: &WgpuMat,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        slot: usize,
        int8_x: Option<&int8_dot::Input>,
        quantize: bool,
    ) -> GemmBind {
        let device = self.gpu.device();
        let dummy = self.gpu.dummy();
        let bias = mat.bias.as_ref().unwrap_or(dummy);
        let (pipe, tile) = self.gemm.choose(mat);
        let dot = match (self.int8_dot, int8_x) {
            (Some(ops), Some(input))
                if ops.takes_raw(mat.kind, mat.scales.is_some(), mat.k, mat.flags) =>
            {
                Some(int8_dot::Product::from_parts(
                    device,
                    dummy,
                    ops,
                    (mat.n, mat.k, mat.flags),
                    (&mat.weight, mat.scales.as_ref(), mat.bias.as_ref()),
                    input,
                    (x, y),
                    (params, slot),
                    quantize,
                ))
            }
            _ => None,
        };
        let group = match mat.kind {
            MatKind::Int8 => {
                let scales = mat.scales.as_ref().unwrap_or(dummy);
                make_group(
                    device,
                    &self.gemm.ternary_layout,
                    "trit-c2-int8",
                    &[
                        storage(0, x),
                        storage(1, &mat.weight),
                        storage(2, scales),
                        storage(3, y),
                        storage(4, bias),
                        uniform(5, params, slot),
                    ],
                )
            }
            MatKind::F32 | MatKind::F16 => make_group(
                device,
                &self.gemm.gemm_layout,
                "trit-c2-gemm",
                &[
                    storage(0, x),
                    storage(1, &mat.weight),
                    storage(2, y),
                    storage(3, bias),
                    uniform(4, params, slot),
                ],
            ),
            MatKind::Ternary => unreachable!(),
        };
        GemmBind {
            pipe,
            group,
            dot,
            n: mat.n,
            tile,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_dec_gemv(
        &self,
        params: &wgpu::Buffer,
        act: &Act,
        x: &wgpu::Buffer,
        norm_w: Option<&wgpu::Buffer>,
        mat: &DecMatWgpu,
        out: &wgpu::Buffer,
        slot: usize,
    ) -> wgpu::BindGroup {
        let device = self.gpu.device();
        let dummy = self.gpu.dummy();
        make_group(
            device,
            &self.pipes.dec_gemv.0,
            "trit-c2-dec-gemv",
            &[
                storage(0, x),
                storage(1, norm_w.unwrap_or(dummy)),
                storage(2, &mat.weight),
                storage(3, mat.scales.as_ref().unwrap_or(dummy)),
                storage(4, mat.bias.as_ref().unwrap_or(dummy)),
                storage(5, out),
                storage(6, &act.dec_st),
                uniform(7, params, slot),
            ],
        )
    }

    fn rebuild_binds(&self, state: &mut State) {
        if state.bound.as_ref().is_some_and(|b| {
            b.sub_cap == state.act.sub_cap
                && b.enc_cap == state.act.enc_cap
                && b.enc_rope_cap == state.act.enc_rope_cap
                && b.int8_cap == state.act.int8_cap
        }) {
            return;
        }
        let device = self.gpu.device();
        let dummy = self.gpu.dummy();
        let params = &state.params;
        let act = &state.act;
        let int8_x = act.int8_x.as_ref();
        let pipes = self.pipes;

        let sub_conv0 = make_group(
            device,
            &pipes.sub_conv0.0,
            "trit-c2-sub0",
            &[
                storage(0, &act.sub_b),
                storage(1, &self.sub.conv0.w),
                storage(2, &self.sub.conv0.b),
                storage(3, &act.sub_a),
                uniform(4, params, S_SUB_CONV0),
            ],
        );
        let mut sub_stages = Vec::with_capacity(self.sub.stages.len());
        for (s, (dw, pw)) in self.sub.stages.iter().enumerate() {
            sub_stages.push(SubStageBind {
                dw: make_group(
                    device,
                    &pipes.sub_dw2d.0,
                    "trit-c2-sub-dw",
                    &[
                        storage(0, &act.sub_a),
                        storage(1, &dw.w),
                        storage(2, &dw.b),
                        storage(3, &act.sub_b),
                        uniform(4, params, self.sub_dw_slot(s)),
                    ],
                ),
                pw: self.bind_gemm(
                    params,
                    pw,
                    &act.sub_b,
                    &act.sub_a,
                    self.sub_pw_slot(s),
                    int8_x,
                    true,
                ),
                silu: make_group(
                    device,
                    &pipes.silu_mask.0,
                    "trit-c2-sub-silu",
                    &[
                        storage(0, &act.sub_a),
                        uniform(1, params, self.sub_silu_slot(s)),
                    ],
                ),
            });
        }
        let sub_flatten = make_group(
            device,
            &pipes.sub_flatten.0,
            "trit-c2-sub-flat",
            &[
                storage(0, &act.sub_a),
                storage(1, &act.sub_b),
                uniform(2, params, S_SUB_FLATTEN),
            ],
        );
        let sub_out = self.bind_gemm(
            params,
            &self.sub.out,
            &act.sub_b,
            &act.stream,
            S_SUB_OUT_GEMM,
            int8_x,
            true,
        );

        let mut enc_layers = Vec::with_capacity(self.enc_blocks.len());
        for (l, b) in self.enc_blocks.iter().enumerate() {
            let rms_ff1_slot = if l == 0 { S_RMS_PLAIN } else { S_RMS_FFN };
            enc_layers.push(EncLayerBind {
                rms_ff1: make_group(
                    device,
                    &pipes.rmsnorm_res.0,
                    "trit-c2-rms-ff1",
                    &[
                        storage(0, &act.stream),
                        storage(1, &act.branch),
                        storage(2, &b.norm_ff1),
                        storage(3, &act.norm),
                        uniform(4, params, rms_ff1_slot),
                    ],
                ),
                ff1_gu: self.bind_gemm(
                    params,
                    &b.ff1_gate_up,
                    &act.norm,
                    &act.wide,
                    self.enc_mat_slot(l, 0),
                    int8_x,
                    true,
                ),
                ff1_down: self.bind_gemm(
                    params,
                    &b.ff1_down,
                    &act.qkv,
                    &act.branch,
                    self.enc_mat_slot(l, 1),
                    int8_x,
                    true,
                ),
                rms_attn: make_group(
                    device,
                    &pipes.rmsnorm_res.0,
                    "trit-c2-rms-attn",
                    &[
                        storage(0, &act.stream),
                        storage(1, &act.branch),
                        storage(2, &b.norm_attn),
                        storage(3, &act.norm),
                        uniform(4, params, S_RMS_FFN),
                    ],
                ),
                attn_qkv: self.bind_gemm(
                    params,
                    &b.attn_qkv,
                    &act.norm,
                    &act.qkv,
                    self.enc_mat_slot(l, 2),
                    int8_x,
                    true,
                ),
                qk_rope: make_group(
                    device,
                    &pipes.qk_norm_rope.0,
                    "trit-c2-qk-rope",
                    &[
                        storage(0, &act.qkv),
                        storage(1, &b.attn_q_norm),
                        storage(2, &b.attn_k_norm),
                        storage(3, &act.enc_rope_cs),
                        uniform(4, params, S_QK_ROPE),
                    ],
                ),
                attn_out: self.bind_gemm(
                    params,
                    &b.attn_out,
                    &act.att,
                    &act.branch,
                    self.enc_mat_slot(l, 3),
                    int8_x,
                    true,
                ),
                rms_conv: make_group(
                    device,
                    &pipes.rmsnorm_res.0,
                    "trit-c2-rms-conv",
                    &[
                        storage(0, &act.stream),
                        storage(1, &act.branch),
                        storage(2, &b.norm_conv),
                        storage(3, &act.norm),
                        uniform(4, params, S_RMS_ONE),
                    ],
                ),
                conv_pw1: self.bind_gemm(
                    params,
                    &b.conv_pw1,
                    &act.norm,
                    &act.wide,
                    self.enc_mat_slot(l, 4),
                    int8_x,
                    true,
                ),
                dwconv: make_group(
                    device,
                    &pipes.dwconv.0,
                    "trit-c2-dwconv",
                    &[
                        storage(0, &act.gated),
                        storage(1, &b.conv_dw_taps),
                        storage(2, &b.conv_bn_scale),
                        storage(3, &b.conv_bn_shift),
                        storage(4, &act.att),
                        uniform(5, params, S_DWCONV),
                    ],
                ),
                conv_pw2: self.bind_gemm(
                    params,
                    &b.conv_pw2,
                    &act.att,
                    &act.branch,
                    self.enc_mat_slot(l, 5),
                    int8_x,
                    true,
                ),
                rms_ff2: make_group(
                    device,
                    &pipes.rmsnorm_res.0,
                    "trit-c2-rms-ff2",
                    &[
                        storage(0, &act.stream),
                        storage(1, &act.branch),
                        storage(2, &b.norm_ff2),
                        storage(3, &act.norm),
                        uniform(4, params, S_RMS_ONE),
                    ],
                ),
                ff2_gu: self.bind_gemm(
                    params,
                    &b.ff2_gate_up,
                    &act.norm,
                    &act.wide,
                    self.enc_mat_slot(l, 6),
                    int8_x,
                    true,
                ),
                ff2_down: self.bind_gemm(
                    params,
                    &b.ff2_down,
                    &act.qkv,
                    &act.branch,
                    self.enc_mat_slot(l, 7),
                    int8_x,
                    true,
                ),
            });
        }

        let swiglu = make_group(
            device,
            &pipes.swiglu.0,
            "trit-c2-swiglu",
            &[
                storage(0, &act.wide),
                storage(1, &act.qkv),
                uniform(2, params, S_SWIGLU),
            ],
        );
        let flash_attn = make_group(
            device,
            &pipes.flash_attn.0,
            "trit-c2-flash",
            &[
                storage(0, &act.qkv),
                storage(1, &act.att),
                uniform(2, params, S_FLASH),
            ],
        );
        let glu_mask = make_group(
            device,
            &pipes.glu_mask.0,
            "trit-c2-glu",
            &[
                storage(0, &act.wide),
                storage(1, &act.gated),
                uniform(2, params, S_GLU),
            ],
        );
        let enc_final_rms = make_group(
            device,
            &pipes.rmsnorm_res.0,
            "trit-c2-final-rms",
            &[
                storage(0, &act.stream),
                storage(1, &act.branch),
                storage(2, &self.enc_final_norm),
                storage(3, &act.norm),
                uniform(4, params, S_RMS_FINAL),
            ],
        );
        let enc_dec_proj = self.bind_gemm(
            params,
            &self.enc_dec_proj,
            &act.norm,
            &act.enc_out,
            S_ENC_DEC_PROJ,
            int8_x,
            true,
        );

        let mut dec_layers = Vec::with_capacity(self.dec_blocks.len());
        let mut enc_out_quant_shift: Option<u32> = None;
        for (l, b) in self.dec_blocks.iter().enumerate() {
            let shift = (b.cross_kv.flags >> 2) & 15;
            let takes = self.int8_dot.is_some_and(|ops| {
                ops.takes_raw(
                    b.cross_kv.kind,
                    b.cross_kv.scales.is_some(),
                    b.cross_kv.k,
                    b.cross_kv.flags,
                )
            });
            let quantize_enc_out = !takes || enc_out_quant_shift != Some(shift);
            if takes && int8_x.is_some() {
                enc_out_quant_shift = Some(shift);
            }
            dec_layers.push(DecLayerBind {
                cross_kv_gemm: self.bind_gemm(
                    params,
                    &b.cross_kv,
                    &act.enc_out,
                    &act.cross_tmp,
                    self.dec_slot(l, 0),
                    int8_x,
                    quantize_enc_out,
                ),
                cross_kv_knorm: make_group(
                    device,
                    &pipes.cross_kv_knorm.0,
                    "trit-c2-ckv-knorm",
                    &[
                        storage(0, &act.cross_tmp),
                        storage(1, &b.cross_k_norm),
                        storage(2, &act.cross_kv),
                        uniform(3, params, self.dec_slot(l, 1)),
                    ],
                ),
                self_qkv: self.bind_dec_gemv(
                    params,
                    act,
                    &act.dec_x,
                    Some(&b.norm_self),
                    &b.self_qkv,
                    &act.dec_qkv,
                    self.dec_slot(l, 2),
                ),
                self_attn: make_group(
                    device,
                    &pipes.dec_self_attn.0,
                    "trit-c2-self-attn",
                    &[
                        storage(0, &act.dec_qkv),
                        storage(1, &b.self_q_norm),
                        storage(2, &b.self_k_norm),
                        storage(3, &self.dec_rope_cs),
                        storage(4, &act.dec_k_cache),
                        storage(5, &act.dec_v_cache),
                        storage(6, &act.dec_att),
                        storage(7, &act.dec_st),
                        uniform(8, params, self.dec_slot(l, 3)),
                    ],
                ),
                self_out: self.bind_dec_gemv(
                    params,
                    act,
                    &act.dec_att,
                    None,
                    &b.self_out,
                    &act.dec_x,
                    self.dec_slot(l, 4),
                ),
                cross_q: self.bind_dec_gemv(
                    params,
                    act,
                    &act.dec_x,
                    Some(&b.norm_cross),
                    &b.cross_q,
                    &act.dec_q_cross,
                    self.dec_slot(l, 5),
                ),
                cross_attn: make_group(
                    device,
                    &pipes.dec_cross_attn.0,
                    "trit-c2-cross-attn",
                    &[
                        storage(0, &act.dec_q_cross),
                        storage(1, &b.cross_q_norm),
                        storage(2, &act.cross_kv),
                        storage(3, &act.dec_att),
                        storage(4, &act.dec_st),
                        uniform(5, params, self.dec_slot(l, 6)),
                    ],
                ),
                cross_out: self.bind_dec_gemv(
                    params,
                    act,
                    &act.dec_att,
                    None,
                    &b.cross_out,
                    &act.dec_x,
                    self.dec_slot(l, 7),
                ),
                ff_gate_up: self.bind_dec_gemv(
                    params,
                    act,
                    &act.dec_x,
                    Some(&b.norm_ff),
                    &b.ff_gate_up,
                    &act.dec_ffn,
                    self.dec_slot(l, 8),
                ),
                ff_down: self.bind_dec_gemv(
                    params,
                    act,
                    &act.dec_ffn,
                    None,
                    &b.ff_down,
                    &act.dec_x,
                    self.dec_slot(l, 9),
                ),
            });
        }

        let dec_embed_init = make_group(
            device,
            &pipes.dec_embed_init.0,
            "trit-c2-embed-init",
            &[
                storage(0, &self.embed.weight),
                storage(1, self.embed.scales.as_ref().unwrap_or(dummy)),
                storage(2, &act.dec_prompt),
                storage(3, &act.dec_x),
                storage(4, &act.dec_st),
                uniform(5, params, S_DEC_EMBED_INIT),
            ],
        );
        let dec_lm_head = self.bind_dec_gemv(
            params,
            act,
            &act.dec_x,
            Some(&self.dec_final_norm),
            &self.embed,
            &act.dec_partials,
            S_DEC_LM_HEAD,
        );
        let dec_next = make_group(
            device,
            &pipes.dec_next.0,
            "trit-c2-dec-next",
            &[
                storage(0, &act.dec_partials),
                storage(1, &act.dec_prompt),
                storage(2, &act.dec_out_tokens),
                storage(3, &act.dec_st),
                storage(4, &self.embed.weight),
                storage(5, self.embed.scales.as_ref().unwrap_or(dummy)),
                storage(6, &act.dec_x),
                uniform(7, params, S_DEC_NEXT),
            ],
        );

        state.bound = Some(Bound {
            sub_cap: act.sub_cap,
            enc_cap: act.enc_cap,
            enc_rope_cap: act.enc_rope_cap,
            int8_cap: act.int8_cap,
            sub_conv0,
            sub_stages,
            sub_flatten,
            sub_out,
            enc_layers,
            swiglu,
            flash_attn,
            glu_mask,
            enc_final_rms,
            enc_dec_proj,
            dec_layers,
            dec_embed_init,
            dec_lm_head,
            dec_next,
        });
    }

    fn fill_static_decoder_params(&self, buf: &mut [u8]) {
        let s = &self.spec;
        let qd = (s.dec_heads * s.dec_hd) as u32;
        let kvd = (s.dec_kv_heads * s.dec_hd) as u32;
        let eps = s.dec_rms_eps;
        let is_q8_flag = |m: &DecMatWgpu| if m.is_q8 { DEC_FLAG_IS_Q8 } else { 0 };
        let bias_flag = |m: &DecMatWgpu| if m.bias.is_some() { DEC_FLAG_BIAS } else { 0 };

        put(
            buf,
            S_DEC_EMBED_INIT,
            &Quad {
                a: s.dec_d as u32,
                b: u32::from(self.embed.is_q8),
                c: 0,
                d: 0,
            },
        );
        put(
            buf,
            S_DEC_LM_HEAD,
            &DecGemvParams {
                n_out: s.vocab as u32,
                k: s.dec_d as u32,
                flags: DEC_FLAG_NORM
                    | DEC_EPI_ARGMAX
                    | DEC_FLAG_SKIP_PREFILL
                    | is_q8_flag(&self.embed)
                    | bias_flag(&self.embed),
                iters: LM_HEAD_ITERS,
                eps,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        );
        put(
            buf,
            S_DEC_NEXT,
            &Quad {
                a: self.lm_head_groups,
                b: s.dec_d as u32,
                c: u32::from(self.embed.is_q8),
                d: 0,
            },
        );

        for (l, b) in self.dec_blocks.iter().enumerate() {
            put(
                buf,
                self.dec_slot(l, 2),
                &DecGemvParams {
                    n_out: b.self_qkv.n,
                    k: b.self_qkv.k,
                    flags: DEC_FLAG_NORM
                        | DEC_EPI_STORE
                        | is_q8_flag(&b.self_qkv)
                        | bias_flag(&b.self_qkv),
                    iters: 1,
                    eps,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                },
            );
            put(
                buf,
                self.dec_slot(l, 3),
                &DecSelfAttnParams {
                    layer_idx: l as u32,
                    heads: s.dec_heads as u32,
                    kv_heads: s.dec_kv_heads as u32,
                    hd: s.dec_hd as u32,
                    max_len: s.max_length as u32,
                    qd,
                    kvd,
                    eps,
                },
            );
            put(
                buf,
                self.dec_slot(l, 4),
                &DecGemvParams {
                    n_out: b.self_out.n,
                    k: b.self_out.k,
                    flags: DEC_EPI_RESIDUAL | is_q8_flag(&b.self_out) | bias_flag(&b.self_out),
                    iters: 1,
                    eps,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                },
            );
            put(
                buf,
                self.dec_slot(l, 5),
                &DecGemvParams {
                    n_out: b.cross_q.n,
                    k: b.cross_q.k,
                    flags: DEC_FLAG_NORM
                        | DEC_EPI_STORE
                        | is_q8_flag(&b.cross_q)
                        | bias_flag(&b.cross_q),
                    iters: 1,
                    eps,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                },
            );
            put(
                buf,
                self.dec_slot(l, 6),
                &DecCrossAttnParams {
                    layer_idx: l as u32,
                    heads: s.dec_heads as u32,
                    hd: s.dec_hd as u32,
                    eps,
                },
            );
            put(
                buf,
                self.dec_slot(l, 7),
                &DecGemvParams {
                    n_out: b.cross_out.n,
                    k: b.cross_out.k,
                    flags: DEC_EPI_RESIDUAL | is_q8_flag(&b.cross_out) | bias_flag(&b.cross_out),
                    iters: 1,
                    eps,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                },
            );
            put(
                buf,
                self.dec_slot(l, 8),
                &DecGemvParams {
                    n_out: s.dec_ffn as u32,
                    k: b.ff_gate_up.k,
                    flags: DEC_FLAG_NORM
                        | DEC_EPI_SWIGLU
                        | is_q8_flag(&b.ff_gate_up)
                        | bias_flag(&b.ff_gate_up),
                    iters: 1,
                    eps,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                },
            );
            put(
                buf,
                self.dec_slot(l, 9),
                &DecGemvParams {
                    n_out: b.ff_down.n,
                    k: b.ff_down.k,
                    flags: DEC_EPI_RESIDUAL | is_q8_flag(&b.ff_down) | bias_flag(&b.ff_down),
                    iters: 1,
                    eps,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                },
            );
        }
    }

    fn fill_clip_params(
        &self,
        buf: &mut [u8],
        t_mel: usize,
        n_valid: usize,
        t_full: u32,
        t_valid: u32,
    ) -> Vec<(usize, usize)> {
        let s = &self.spec;
        let ch = self.sub.channels;
        let (h1, w1, hv1) = (sub_len(t_mel), sub_len(s.mels), sub_len(n_valid));
        put(
            buf,
            S_SUB_CONV0,
            &SubConvParams {
                h: t_mel as u32,
                w: s.mels as u32,
                ch: ch as u32,
                h_out: h1 as u32,
                hv_out: hv1 as u32,
                w_out: w1 as u32,
                pad0: 0,
                pad1: 0,
            },
        );
        let mut stage_dims = Vec::with_capacity(self.sub.stages.len());
        let (mut h, mut w, mut hv) = (h1, w1, hv1);
        for (idx, (_, pw)) in self.sub.stages.iter().enumerate() {
            let (nh, nw, nhv) = (sub_len(h), sub_len(w), sub_len(hv));
            put(
                buf,
                self.sub_dw_slot(idx),
                &SubConvParams {
                    h: h as u32,
                    w: w as u32,
                    ch: ch as u32,
                    h_out: nh as u32,
                    hv_out: nhv as u32,
                    w_out: nw as u32,
                    pad0: 0,
                    pad1: 0,
                },
            );
            put(
                buf,
                self.sub_pw_slot(idx),
                &Quad {
                    a: (nh * nw) as u32,
                    b: pw.n,
                    c: pw.k,
                    d: pw.flags,
                },
            );
            put(
                buf,
                self.sub_silu_slot(idx),
                &Quad {
                    a: (nh * nw * ch) as u32,
                    b: (nhv * nw * ch) as u32,
                    c: 0,
                    d: 0,
                },
            );
            stage_dims.push((nh, nw));
            h = nh;
            w = nw;
            hv = nhv;
        }
        put(
            buf,
            S_SUB_FLATTEN,
            &Quad {
                a: h as u32,
                b: w as u32,
                c: ch as u32,
                d: 0,
            },
        );
        put(
            buf,
            S_SUB_OUT_GEMM,
            &Quad {
                a: t_full,
                b: self.sub.out.n,
                c: self.sub.out.k,
                d: self.sub.out.flags,
            },
        );

        put(
            buf,
            S_RMS_PLAIN,
            &RmsParams {
                rows: t_full,
                d: s.enc_d as u32,
                eps: s.enc_rms_eps,
                scale: 0.0,
            },
        );
        put(
            buf,
            S_RMS_FFN,
            &RmsParams {
                rows: t_full,
                d: s.enc_d as u32,
                eps: s.enc_rms_eps,
                scale: s.ffn_scale,
            },
        );
        put(
            buf,
            S_RMS_ONE,
            &RmsParams {
                rows: t_full,
                d: s.enc_d as u32,
                eps: s.enc_rms_eps,
                scale: 1.0,
            },
        );
        put(
            buf,
            S_RMS_FINAL,
            &RmsParams {
                rows: t_valid,
                d: s.enc_d as u32,
                eps: s.enc_rms_eps,
                scale: if self.enc_blocks.is_empty() {
                    0.0
                } else {
                    s.ffn_scale
                },
            },
        );
        put(
            buf,
            S_SWIGLU,
            &Quad {
                a: t_full,
                b: s.enc_ffn as u32,
                c: 0,
                d: 0,
            },
        );
        put(
            buf,
            S_QK_ROPE,
            &QkRopeParams {
                t_full,
                t_valid,
                d: s.enc_d as u32,
                heads: s.enc_heads as u32,
                hd: s.enc_hd as u32,
                eps: s.enc_rms_eps,
                pad0: 0,
                pad1: 0,
            },
        );
        put(
            buf,
            S_FLASH,
            &FlashParams {
                t_full,
                t_valid,
                d: s.enc_d as u32,
                heads: s.enc_heads as u32,
                hd: s.enc_hd as u32,
                scale: 1.0 / (s.enc_hd as f32).sqrt(),
                pad0: 0,
                pad1: 0,
            },
        );
        put(
            buf,
            S_GLU,
            &Quad {
                a: t_full,
                b: t_valid,
                c: s.enc_d as u32,
                d: 0,
            },
        );
        put(
            buf,
            S_DWCONV,
            &DwConvParams {
                t_full,
                t_valid,
                d: s.enc_d as u32,
                kernel_size: s.conv_kernel as u32,
                pad: ((s.conv_kernel - 1) / 2) as u32,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        );
        for (l, b) in self.enc_blocks.iter().enumerate() {
            let mats = [
                &b.ff1_gate_up,
                &b.ff1_down,
                &b.attn_qkv,
                &b.attn_out,
                &b.conv_pw1,
                &b.conv_pw2,
                &b.ff2_gate_up,
                &b.ff2_down,
            ];
            for (w_idx, mat) in mats.into_iter().enumerate() {
                put(
                    buf,
                    self.enc_mat_slot(l, w_idx),
                    &Quad {
                        a: t_full,
                        b: mat.n,
                        c: mat.k,
                        d: mat.flags,
                    },
                );
            }
        }
        put(
            buf,
            S_ENC_DEC_PROJ,
            &Quad {
                a: t_valid,
                b: self.enc_dec_proj.n,
                c: self.enc_dec_proj.k,
                d: self.enc_dec_proj.flags,
            },
        );
        for (l, b) in self.dec_blocks.iter().enumerate() {
            put(
                buf,
                self.dec_slot(l, 0),
                &Quad {
                    a: t_valid,
                    b: b.cross_kv.n,
                    c: b.cross_kv.k,
                    d: b.cross_kv.flags,
                },
            );
            put(
                buf,
                self.dec_slot(l, 1),
                &CrossKvParams {
                    t_valid,
                    stride_t: t_valid,
                    layer_idx: l as u32,
                    heads: s.dec_heads as u32,
                    hd: s.dec_hd as u32,
                    eps: s.dec_rms_eps,
                    pad0: 0,
                    pad1: 0,
                },
            );
        }
        stage_dims
    }

    fn dispatch_gemm(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        gemm: &GemmBind,
        rows: u32,
        limit: u32,
    ) {
        if let (Some(ops), Some(dot)) = (self.int8_dot, &gemm.dot) {
            if dot.fits(rows, limit) {
                dot.dispatch(ops, pass, rows);
                return;
            }
        }
        let (pipe, (tm, tn)) = self.gemm.dispatch(gemm.pipe, gemm.tile, rows, gemm.n);
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &gemm.group, &[]);
        pass.dispatch_workgroups(gemm.n.div_ceil(tn), rows.div_ceil(tm), 1);
    }

    fn record_decoder_steps(&self, pass: &mut wgpu::ComputePass<'_>, bound: &Bound, steps: usize) {
        let s = &self.spec;
        let dec_heads = s.dec_heads as u32;
        let qd = (s.dec_heads * s.dec_hd) as u32;
        let kvd = (s.dec_kv_heads * s.dec_hd) as u32;
        let qkv_n = qd + 2 * kvd;
        let dd = s.dec_d as u32;
        let dff = s.dec_ffn as u32;
        let pipes = self.pipes;

        for _ in 0..steps {
            for layer in &bound.dec_layers {
                pass.set_pipeline(&pipes.dec_gemv.1);
                pass.set_bind_group(0, &layer.self_qkv, &[]);
                pass.dispatch_workgroups(qkv_n.div_ceil(4), 1, 1);

                pass.set_pipeline(&pipes.dec_self_attn.1);
                pass.set_bind_group(0, &layer.self_attn, &[]);
                pass.dispatch_workgroups(dec_heads, 1, 1);

                pass.set_pipeline(&pipes.dec_gemv.1);
                pass.set_bind_group(0, &layer.self_out, &[]);
                pass.dispatch_workgroups(dd.div_ceil(4), 1, 1);

                pass.set_bind_group(0, &layer.cross_q, &[]);
                pass.dispatch_workgroups(qd.div_ceil(4), 1, 1);

                pass.set_pipeline(&pipes.dec_cross_attn.1);
                pass.set_bind_group(0, &layer.cross_attn, &[]);
                pass.dispatch_workgroups(dec_heads, 1, 1);

                pass.set_pipeline(&pipes.dec_gemv.1);
                pass.set_bind_group(0, &layer.cross_out, &[]);
                pass.dispatch_workgroups(dd.div_ceil(4), 1, 1);

                pass.set_bind_group(0, &layer.ff_gate_up, &[]);
                pass.dispatch_workgroups(dff.div_ceil(4), 1, 1);

                pass.set_bind_group(0, &layer.ff_down, &[]);
                pass.dispatch_workgroups(dd.div_ceil(4), 1, 1);
            }
            pass.set_pipeline(&pipes.dec_gemv.1);
            pass.set_bind_group(0, &bound.dec_lm_head, &[]);
            pass.dispatch_workgroups(self.lm_head_groups, 1, 1);

            pass.set_pipeline(&pipes.dec_next.1);
            pass.set_bind_group(0, &bound.dec_next, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    fn read_state_and_tokens(&self, act: &mut Act) -> Result<(u32, u32, Vec<usize>), String> {
        let bytes = act.readback_bytes;
        let max_len = self.spec.max_length;
        let res = read_mapped(&act.readback, bytes, "cohere2 wgpu readback", |view| {
            let words: &[u32] =
                bytemuck::try_cast_slice(view).map_err(|e| format!("cohere2 readback: {e}"))?;
            if words.len() < 8 + max_len {
                return Err("cohere2 readback truncated".into());
            }
            let done = words[1];
            let count = (words[2] as usize).min(max_len);
            let tokens = if done != 0 {
                words[8..8 + count].iter().map(|&v| v as usize).collect()
            } else {
                Vec::new()
            };
            Ok((done, count as u32, tokens))
        });
        if res.is_err() {
            // Re-create staging buffer on error so a pending map cannot poison later calls.
            act.readback = self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("trit-c2-readback"),
                size: bytes.next_multiple_of(16),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        res
    }

    pub(crate) fn decode_features(
        &self,
        features: &[f32],
        t_mel: usize,
        n_valid: usize,
        prompt: &[usize],
        options: &Options,
    ) -> Result<Vec<usize>, String> {
        if options.cancelled() {
            return Ok(Vec::new());
        }
        if prompt.is_empty() || prompt.len() > MAX_PROMPT || prompt.len() > self.spec.max_length {
            return Err("cohere2 wgpu unsupported prompt".into());
        }
        let s = &self.spec;
        if features.len() != t_mel * s.mels {
            return Err("cohere2 wgpu feature length mismatch".into());
        }

        let mut t_full = t_mel;
        let mut t_valid = n_valid;
        for _ in 0..s.sub_stages {
            t_full = sub_len(t_full);
            t_valid = sub_len(t_valid);
        }
        if t_full == 0 || t_valid == 0 {
            return Ok(Vec::new());
        }
        let t_full_u32 = u32::try_from(t_full).map_err(|_| "cohere2 t_full overflow")?;
        let t_valid_u32 = u32::try_from(t_valid).map_err(|_| "cohere2 t_valid overflow")?;

        let ch = self.sub.channels;
        let (h1, w1) = (sub_len(t_mel), sub_len(s.mels));

        let limit = self
            .gpu
            .device()
            .limits()
            .max_compute_workgroups_per_dimension;
        if t_full_u32 > limit
            || (t_full_u32 * (s.enc_ffn as u32)).div_ceil(256) > limit
            || ((h1 * w1.div_ceil(4)) as u32) > limit
            || self.lm_head_groups > limit
        {
            return Err("cohere2 wgpu clip exceeds adapter workgroup limit".into());
        }

        let mut prompt_u32 = [0u32; MAX_PROMPT];
        for (dst, &tok) in prompt_u32.iter_mut().zip(prompt) {
            if tok >= s.vocab {
                return Err(format!("cohere2 prompt token {tok} >= vocab"));
            }
            *dst = tok as u32;
        }
        let st_init = [
            0u32,                // pos
            0u32,                // done
            0u32,                // out_count
            s.eos as u32,        // eos
            s.max_length as u32, // max_length
            prompt.len() as u32, // prompt_len
            t_valid_u32,         // frames
            t_valid_u32,         // stride_t
        ];

        let mut state = self.state.lock();
        self.ensure_capacity(&mut state, t_mel, t_full_u32)?;
        self.rebuild_binds(&mut state);
        let stage_dims = self.fill_clip_params(
            &mut state.params_cpu,
            t_mel,
            n_valid,
            t_full_u32,
            t_valid_u32,
        );

        let queue = self.gpu.queue();
        let device = self.gpu.device();
        queue.write_buffer(&state.params, 0, &state.params_cpu);
        queue.write_buffer(&state.act.sub_b, 0, bytemuck::cast_slice(features));
        queue.write_buffer(&state.act.dec_prompt, 0, bytemuck::cast_slice(&prompt_u32));
        queue.write_buffer(&state.act.dec_st, 0, bytemuck::cast_slice(&st_init));

        let first_steps = (prompt.len() + FIRST_DEC_CHUNK).min(s.max_length + 1);
        let scopes = push_scopes(device);
        {
            let bound = state.bound.as_ref().expect("bound built");
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("trit-c2-main"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("trit-c2-main"),
                    timestamp_writes: None,
                });

                // 1. Subsampling -> act.stream [t_full, enc_d]
                pass.set_pipeline(&self.pipes.sub_conv0.1);
                pass.set_bind_group(0, &bound.sub_conv0, &[]);
                pass.dispatch_workgroups(
                    (h1 * w1.div_ceil(4)) as u32,
                    (ch as u32).div_ceil(256),
                    1,
                );
                for (st_bind, &(nh, nw)) in bound.sub_stages.iter().zip(&stage_dims) {
                    pass.set_pipeline(&self.pipes.sub_dw2d.1);
                    pass.set_bind_group(0, &st_bind.dw, &[]);
                    pass.dispatch_workgroups(
                        (nh * nw.div_ceil(4)) as u32,
                        (ch as u32).div_ceil(256),
                        1,
                    );
                    self.dispatch_gemm(&mut pass, &st_bind.pw, (nh * nw) as u32, limit);
                    dispatch_elem(
                        &mut pass,
                        &self.pipes.silu_mask.1,
                        &st_bind.silu,
                        (nh * nw * ch) as u32,
                    );
                }
                dispatch_elem(
                    &mut pass,
                    &self.pipes.sub_flatten.1,
                    &bound.sub_flatten,
                    t_full_u32 * (self.sub.freq_out * ch) as u32,
                );
                self.dispatch_gemm(&mut pass, &bound.sub_out, t_full_u32, limit);

                // 2. Encoder Conformer layers
                let enc_d = s.enc_d as u32;
                let enc_ffn = s.enc_ffn as u32;
                let enc_heads = s.enc_heads as u32;
                for layer in &bound.enc_layers {
                    pass.set_pipeline(&self.pipes.rmsnorm_res.1);
                    pass.set_bind_group(0, &layer.rms_ff1, &[]);
                    pass.dispatch_workgroups(t_full_u32, 1, 1);

                    self.dispatch_gemm(&mut pass, &layer.ff1_gu, t_full_u32, limit);
                    dispatch_elem(
                        &mut pass,
                        &self.pipes.swiglu.1,
                        &bound.swiglu,
                        t_full_u32 * enc_ffn,
                    );
                    self.dispatch_gemm(&mut pass, &layer.ff1_down, t_full_u32, limit);

                    pass.set_pipeline(&self.pipes.rmsnorm_res.1);
                    pass.set_bind_group(0, &layer.rms_attn, &[]);
                    pass.dispatch_workgroups(t_full_u32, 1, 1);

                    self.dispatch_gemm(&mut pass, &layer.attn_qkv, t_full_u32, limit);

                    pass.set_pipeline(&self.pipes.qk_norm_rope.1);
                    pass.set_bind_group(0, &layer.qk_rope, &[]);
                    pass.dispatch_workgroups(t_full_u32, enc_heads, 1);

                    pass.set_pipeline(&self.pipes.flash_attn.1);
                    pass.set_bind_group(0, &bound.flash_attn, &[]);
                    pass.dispatch_workgroups(t_full_u32.div_ceil(8), enc_heads, 1);

                    self.dispatch_gemm(&mut pass, &layer.attn_out, t_full_u32, limit);

                    pass.set_pipeline(&self.pipes.rmsnorm_res.1);
                    pass.set_bind_group(0, &layer.rms_conv, &[]);
                    pass.dispatch_workgroups(t_full_u32, 1, 1);

                    self.dispatch_gemm(&mut pass, &layer.conv_pw1, t_full_u32, limit);
                    dispatch_elem(
                        &mut pass,
                        &self.pipes.glu_mask.1,
                        &bound.glu_mask,
                        t_full_u32 * enc_d,
                    );
                    pass.set_pipeline(&self.pipes.dwconv.1);
                    pass.set_bind_group(0, &layer.dwconv, &[]);
                    pass.dispatch_workgroups(enc_d.div_ceil(256), t_full_u32, 1);

                    self.dispatch_gemm(&mut pass, &layer.conv_pw2, t_full_u32, limit);

                    pass.set_pipeline(&self.pipes.rmsnorm_res.1);
                    pass.set_bind_group(0, &layer.rms_ff2, &[]);
                    pass.dispatch_workgroups(t_full_u32, 1, 1);

                    self.dispatch_gemm(&mut pass, &layer.ff2_gu, t_full_u32, limit);
                    dispatch_elem(
                        &mut pass,
                        &self.pipes.swiglu.1,
                        &bound.swiglu,
                        t_full_u32 * enc_ffn,
                    );
                    self.dispatch_gemm(&mut pass, &layer.ff2_down, t_full_u32, limit);
                }

                // 3. enc_final_norm (+ last residual) -> enc_dec_proj -> cross_kv
                pass.set_pipeline(&self.pipes.rmsnorm_res.1);
                pass.set_bind_group(0, &bound.enc_final_rms, &[]);
                pass.dispatch_workgroups(t_valid_u32, 1, 1);

                self.dispatch_gemm(&mut pass, &bound.enc_dec_proj, t_valid_u32, limit);

                let dec_heads = s.dec_heads as u32;
                for layer in &bound.dec_layers {
                    self.dispatch_gemm(&mut pass, &layer.cross_kv_gemm, t_valid_u32, limit);
                    pass.set_pipeline(&self.pipes.cross_kv_knorm.1);
                    pass.set_bind_group(0, &layer.cross_kv_knorm, &[]);
                    pass.dispatch_workgroups(t_valid_u32, dec_heads, 1);
                }

                // 4. Embed prompt[0] + prompt prefill + first decode chunk
                dispatch_elem(
                    &mut pass,
                    &self.pipes.dec_embed_init.1,
                    &bound.dec_embed_init,
                    s.dec_d as u32,
                );
                self.record_decoder_steps(&mut pass, bound, first_steps);
            }
            encoder.copy_buffer_to_buffer(&state.act.dec_st, 0, &state.act.readback, 0, 32);
            encoder.copy_buffer_to_buffer(
                &state.act.dec_out_tokens,
                0,
                &state.act.readback,
                32,
                (s.max_length * 4) as u64,
            );
            queue.submit([encoder.finish()]);
        }

        let (mut done, _count, mut tokens) = self.read_state_and_tokens(&mut state.act)?;
        pop_scopes(scopes)?;

        let mut total_steps = first_steps;
        let max_total_steps = s.max_length + prompt.len() + 2;
        while done == 0 && total_steps < max_total_steps {
            if options.cancelled() {
                return Ok(Vec::new());
            }
            let chunk = NEXT_DEC_CHUNK.min(max_total_steps - total_steps);
            let scopes = push_scopes(device);
            {
                let bound = state.bound.as_ref().expect("bound built");
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("trit-c2-dec-chunk"),
                });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("trit-c2-dec-chunk"),
                        timestamp_writes: None,
                    });
                    self.record_decoder_steps(&mut pass, bound, chunk);
                }
                encoder.copy_buffer_to_buffer(&state.act.dec_st, 0, &state.act.readback, 0, 32);
                encoder.copy_buffer_to_buffer(
                    &state.act.dec_out_tokens,
                    0,
                    &state.act.readback,
                    32,
                    (s.max_length * 4) as u64,
                );
                queue.submit([encoder.finish()]);
            }
            let (d_now, _c_now, t_now) = self.read_state_and_tokens(&mut state.act)?;
            pop_scopes(scopes)?;
            done = d_now;
            tokens = t_now;
            total_steps += chunk;
        }

        if options.cancelled() {
            return Ok(Vec::new());
        }
        if done == 0 {
            return Err("cohere2 wgpu decoder did not terminate".into());
        }
        Ok(tokens)
    }
}
