//! The Parakeet conformer on the GPU.
//! Subsampling stays on the CPU. One call uploads the frames, runs every
//! layer, and reads the encoder output back. Weights stay on the device.

use super::wgpu_imp::WgpuGpu;
use super::{pipeline, read_buf, Gpu, Layer, Weights};
use crate::cpu::buf::Buf;
use parking_lot::Mutex;
use std::num::NonZeroU64;

pub(crate) const STRIDE: usize = 256;
pub(crate) const LANE: u32 = 256;
/// Timestamp slots for one profiled encode. 24 layers use about 630.
pub(crate) const STAMPS: u32 = 1024;

const S_LN: usize = 0;
const S_SILU_F: usize = 1;
const S_SILU_D: usize = 2;
const S_HALF: usize = 3;
const S_ONE: usize = 4;
const S_SPLIT: usize = 5;
const S_REL: usize = 6;
const S_SOFTMAX: usize = 7;
const S_ATTN: usize = 8;
const S_GLU: usize = 9;
const S_DW: usize = 10;
const S_SCALE: usize = 11;
const S_HEADS: usize = 12;
const S_BASE: usize = 13;
const MATS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Quad {
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub d: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ScaleParams {
    pub n: u32,
    pub scale: f32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RelParams {
    t: u32,
    hd: u32,
    heads: u32,
    reach: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SlotKind {
    Read,
    Write,
    Uniform,
}

/// Widths of one Parakeet encoder.
pub(crate) struct Cfg {
    pub d: u32,
    pub f: u32,
    pub heads: u32,
    pub kernel: u32,
    /// `sqrt(hidden)` or 1. The value 1 skips the scale dispatch.
    pub input_scale: f32,
    /// Smallest reach the growth rule keeps. This is `POSITION_REACH`.
    pub min_reach: u32,
    /// Feed-forward residual weight. `Block::forward` multiplies by this after the add.
    pub ff_w1: f32,
    /// Attention and conv residual weight. The same value under `gpu_shape`.
    pub conv_w1: f32,
    /// Epsilon of every encoder layer norm.
    pub norm_eps: f32,
    /// Chunk size for cache-aware chunked attention (0 = full attention).
    pub attn_chunk: u32,
    /// Past chunks attended in chunked attention (ignored when `attn_chunk == 0`).
    pub attn_left_chunks: u32,
    /// Left padding for depthwise conv1d (`(kernel - 1) / 2` symmetric, `kernel - 1` causal).
    pub conv_pad: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MatKind {
    F32,
    F16,
    Int8,
    Ternary,
}

enum MatInner {
    Wgpu {
        kind: MatKind,
        flags: u32,
        weight: wgpu::Buffer,
        scales: Option<wgpu::Buffer>,
        bias: Option<wgpu::Buffer>,
    },
    Cuda(super::cuda::CudaLayer),
}

pub(crate) struct Mat {
    n: u32,
    k: u32,
    inner: MatInner,
}

impl Mat {
    #[cfg(all(
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub(crate) fn from_cuda(layer: super::cuda::CudaLayer) -> Self {
        Self {
            n: layer.rows(),
            k: layer.cols(),
            inner: MatInner::Cuda(layer),
        }
    }

    pub(crate) fn from_layer(layer: &Layer) -> Self {
        if let Some(cuda) = layer.as_cuda() {
            return Self {
                n: layer.rows(),
                k: layer.cols(),
                inner: MatInner::Cuda(cuda.clone()),
            };
        }
        let mut flags = u32::from(layer.bias().is_some());
        let (kind, weight, scales) = match layer.weights() {
            Weights::F32(weight) => (MatKind::F32, weight.clone(), None),
            Weights::F16(weight) => (MatKind::F16, weight.clone(), None),
            Weights::Int8 {
                codes,
                scales,
                group_shift,
            } => {
                flags |= (group_shift & 0xf) << 2;
                (MatKind::Int8, codes.clone(), Some(scales.clone()))
            }
            Weights::Ternary { codes, scales } => {
                (MatKind::Ternary, codes.clone(), Some(scales.clone()))
            }
        };
        Self {
            n: layer.rows(),
            k: layer.cols(),
            inner: MatInner::Wgpu {
                kind,
                flags,
                weight,
                scales,
                bias: layer.bias().cloned(),
            },
        }
    }

    #[cfg(all(
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub(crate) fn as_cuda(&self) -> Result<&super::cuda::CudaLayer, String> {
        match &self.inner {
            MatInner::Cuda(layer) => Ok(layer),
            MatInner::Wgpu { .. } => Err("expected CUDA matrix layer, found wgpu".into()),
        }
    }

    pub(crate) fn kind(&self) -> MatKind {
        match &self.inner {
            MatInner::Wgpu { kind, .. } => *kind,
            MatInner::Cuda(_) => unreachable!("wgpu Mat::kind invoked on CUDA layer"),
        }
    }

    pub(crate) fn n(&self) -> u32 {
        self.n
    }

    pub(crate) fn k(&self) -> u32 {
        self.k
    }

    pub(crate) fn flags(&self) -> u32 {
        match &self.inner {
            MatInner::Wgpu { flags, .. } => *flags,
            MatInner::Cuda(_) => unreachable!("wgpu Mat::flags invoked on CUDA layer"),
        }
    }

    pub(crate) fn weight(&self) -> &wgpu::Buffer {
        match &self.inner {
            MatInner::Wgpu { weight, .. } => weight,
            MatInner::Cuda(_) => unreachable!("wgpu Mat::weight invoked on CUDA layer"),
        }
    }

    pub(crate) fn scales(&self) -> Option<&wgpu::Buffer> {
        match &self.inner {
            MatInner::Wgpu { scales, .. } => scales.as_ref(),
            MatInner::Cuda(_) => unreachable!("wgpu Mat::scales invoked on CUDA layer"),
        }
    }

    pub(crate) fn bias(&self) -> Option<&wgpu::Buffer> {
        match &self.inner {
            MatInner::Wgpu { bias, .. } => bias.as_ref(),
            MatInner::Cuda(_) => unreachable!("wgpu Mat::bias invoked on CUDA layer"),
        }
    }
}

pub(crate) struct LayerUpload<'a> {
    /// Layer norms in order: ff1, attention, conv, ff2, out. Each pair is weight, bias.
    pub norms: [(&'a [f32], &'a [f32]); 5],
    /// Products in order: ff1 up, ff1 down, qkv, o, pointwise 1, pointwise 2, ff2 up, ff2 down.
    pub mats: Vec<Mat>,
    pub rel_k: Mat,
    pub bias_u: &'a [f32],
    pub bias_v: &'a [f32],
    pub dw: &'a [f32],
    pub bn_scale: &'a [f32],
    pub bn_shift: &'a [f32],
    /// When `Some`, `bn_scale`/`bn_shift` hold conv LayerNorm `(weight, bias)`
    /// and this holds the depthwise conv bias applied before LayerNorm + SiLU.
    pub conv_dw_bias: Option<&'a [f32]>,
}

type OpPair = (wgpu::BindGroupLayout, wgpu::ComputePipeline);

pub(crate) struct OpPipes {
    ln: OpPair,
    residual: OpPair,
    scale: OpPair,
    silu: OpPair,
    glu: OpPair,
    dw: OpPair,
    softmax: OpPair,
    rel: OpPair,
    attn: OpPair,
    split_qkv: OpPair,
    split_heads: OpPair,
}

impl OpPipes {
    pub(super) fn build(gpu: &WgpuGpu) -> Result<Self, String> {
        use SlotKind::{Read as R, Uniform as U, Write as W};
        let device = gpu.device();
        let op =
            |kinds: &[SlotKind], src: &str, entry: &str, label: &str| -> Result<OpPair, String> {
                let l = layout(device, kinds, &format!("trit-{label}"));
                let p = pipeline(device, &l, src, entry, label)?;
                Ok((l, p))
            };
        Ok(Self {
            ln: gpu.shared_ln()?.clone(),
            residual: gpu.shared_res()?.clone(),
            scale: op(
                &[W, U],
                include_str!("shaders/encoder/scale.wgsl"),
                "apply_scale",
                "scale",
            )?,
            silu: op(
                &[W, U],
                include_str!("shaders/encoder/silu.wgsl"),
                "silu",
                "silu",
            )?,
            glu: op(
                &[R, W, U],
                include_str!("shaders/encoder/glu.wgsl"),
                "glu",
                "glu",
            )?,
            dw: op(
                &[R, R, R, R, W, U],
                include_str!("shaders/encoder/depthwise_conv1d_bn.wgsl"),
                "depthwise_conv1d_bn",
                "dw",
            )?,
            softmax: op(
                &[W, U],
                include_str!("shaders/encoder/softmax_rows.wgsl"),
                "softmax_rows",
                "softmax",
            )?,
            rel: op(
                &[R, R, R, R, R, W, U],
                include_str!("shaders/encoder/rel_pos_scores.wgsl"),
                "rel_pos_scores",
                "rel",
            )?,
            attn: op(
                &[R, R, W, U],
                include_str!("shaders/encoder/attn_weighted_sum.wgsl"),
                "attn_weighted_sum",
                "attn",
            )?,
            split_qkv: op(
                &[R, W, W, W, U],
                include_str!("shaders/encoder/split_qkv.wgsl"),
                "split_qkv",
                "split-qkv",
            )?,
            split_heads: op(
                &[R, W, U],
                include_str!("shaders/encoder/split_heads.wgsl"),
                "split_heads",
                "split-heads",
            )?,
        })
    }
}

struct Pipes {
    ops: &'static OpPipes,
    gemm_f32: Option<wgpu::ComputePipeline>,
    gemm_f32_vec4: Option<wgpu::ComputePipeline>,
    gemm_f16: Option<wgpu::ComputePipeline>,
    gemm_f16_vec4: Option<wgpu::ComputePipeline>,
    gemm_int8: Option<wgpu::ComputePipeline>,
    ternary: Option<wgpu::ComputePipeline>,
    quantize: Option<wgpu::ComputePipeline>,
    f32_tile: (u32, u32),
    f16_tile: (u32, u32),
    ternary_tile: (u32, u32),
    gemm_layout: wgpu::BindGroupLayout,
    ternary_layout: wgpu::BindGroupLayout,
    quantize_layout: wgpu::BindGroupLayout,
}

struct Act {
    cap: u32,
    a: wgpu::Buffer,
    b: wgpu::Buffer,
    branch: wgpu::Buffer,
    hidden: wgpu::Buffer,
    xq: wgpu::Buffer,
    qkv: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    scores: wgpu::Buffer,
    ctx: wgpu::Buffer,
    wide: wgpu::Buffer,
    gated: wgpu::Buffer,
    sine: wgpu::Buffer,
    projected: wgpu::Buffer,
    table_rows: u32,
    staging: wgpu::Buffer,
    staging_bytes: u64,
}

struct LayerW {
    norms: Vec<(wgpu::Buffer, wgpu::Buffer)>,
    mats: Vec<Mat>,
    rel_k: Mat,
    bias_u: wgpu::Buffer,
    bias_v: wgpu::Buffer,
    dw: wgpu::Buffer,
    bn_scale: wgpu::Buffer,
    bn_shift: wgpu::Buffer,
    rel: wgpu::Buffer,
}

#[derive(Clone, Copy, Debug)]
enum ProductPipe {
    F32,
    F16,
    Int8,
    Ternary,
    F32Vec4,
    F16Vec4,
}

impl Pipes {
    fn product_pipeline(&self, pipe: ProductPipe) -> &wgpu::ComputePipeline {
        match pipe {
            ProductPipe::F32 => self
                .gemm_f32
                .as_ref()
                .expect("f32 pipeline verified when encoder was built"),
            ProductPipe::F16 => self
                .gemm_f16
                .as_ref()
                .expect("f16 pipeline verified when encoder was built"),
            ProductPipe::Int8 => self
                .gemm_int8
                .as_ref()
                .expect("int8 pipeline verified when encoder was built"),
            ProductPipe::Ternary => self
                .ternary
                .as_ref()
                .expect("ternary pipeline verified when encoder was built"),
            ProductPipe::F32Vec4 => self
                .gemm_f32_vec4
                .as_ref()
                .or(self.gemm_f32.as_ref())
                .expect("f32 pipeline verified when encoder was built"),
            ProductPipe::F16Vec4 => self
                .gemm_f16_vec4
                .as_ref()
                .or(self.gemm_f16.as_ref())
                .expect("f16 pipeline verified when encoder was built"),
        }
    }
}

struct GemmBind {
    pipe: ProductPipe,
    group: wgpu::BindGroup,
    /// Pre-quantize `(bind_group, k / 128)` before a decoupled tiled ternary product.
    quantize: Option<(wgpu::BindGroup, u32)>,
    n: u32,
    tile: (u32, u32),
}

struct LayerBind {
    lns: Vec<wgpu::BindGroup>,
    res_half: wgpu::BindGroup,
    res_one: wgpu::BindGroup,
    /// `stream += pointwise 2`. That product writes the norm buffer, not `branch`.
    res_conv: wgpu::BindGroup,
    gemms: Vec<GemmBind>,
    dw: wgpu::BindGroup,
    rel: wgpu::BindGroup,
}

struct Bound {
    layers: Vec<LayerBind>,
    silu_f: wgpu::BindGroup,
    silu_d: wgpu::BindGroup,
    split: wgpu::BindGroup,
    softmax: wgpu::BindGroup,
    attn: wgpu::BindGroup,
    glu: wgpu::BindGroup,
    scale: Option<wgpu::BindGroup>,
    cap: u32,
    reach: u32,
}

struct Inner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    instance: wgpu::Instance,
    dummy: wgpu::Buffer,
    params: wgpu::Buffer,
    params_cpu: Vec<u8>,
    pipes: Pipes,
    cfg: Cfg,
    layers: Vec<LayerW>,
    act: Act,
    bound: Option<Bound>,
    reach: u32,
    limit: u32,
    profile: bool,
}

enum EncoderInner {
    #[cfg(all(
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    Cuda(Box<super::cuda::fastconformer::CudaEncoder>),
    Wgpu(Box<Mutex<Inner>>),
}

/// The resident encoder. Calls share the activation buffers.
pub(crate) struct Encoder {
    inner: EncoderInner,
}

#[cfg(all(
    feature = "gpu",
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
pub(crate) struct SubsamplingUpload<'a> {
    pub pad: usize,
    pub mels: usize,
    pub conv: [&'a (Vec<f32>, Vec<f32>); 3],
    pub dense: [(Vec<f32>, Vec<f32>); 3],
}

impl Encoder {
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub(crate) fn from_cuda(enc: super::cuda::fastconformer::CudaEncoder) -> Self {
        Self {
            inner: EncoderInner::Cuda(Box::new(enc)),
        }
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub(crate) fn cuda_mut(&mut self) -> Option<&mut super::cuda::fastconformer::CudaEncoder> {
        match &mut self.inner {
            EncoderInner::Cuda(enc) => Some(enc),
            _ => None,
        }
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub(crate) fn cuda(&self) -> Option<&super::cuda::fastconformer::CudaEncoder> {
        match &self.inner {
            EncoderInner::Cuda(enc) => Some(enc),
            _ => None,
        }
    }

    /// Upload the norms and the position table. `sine` is the sinusoid for `reach`.
    pub(crate) fn build(
        cfg: Cfg,
        uploads: Vec<LayerUpload<'_>>,
        sine: &[f32],
        reach: u32,
    ) -> Result<Self, String> {
        if cfg.heads == 0 || !cfg.d.is_multiple_of(cfg.heads) {
            return Err("encoder heads do not divide the hidden size".into());
        }
        let gpu = Gpu::get()?;
        #[cfg(all(
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if gpu.is_cuda() {
            return super::cuda::fastconformer::CudaEncoder::build(cfg, uploads, sine, reach).map(
                |enc| Self {
                    inner: EncoderInner::Cuda(Box::new(enc)),
                },
            );
        }
        let gpu = gpu.wgpu();
        let align = gpu.device().limits().min_uniform_buffer_offset_alignment as usize;
        if align > STRIDE {
            return Err(format!("GPU uniform alignment is {align}, above {STRIDE}"));
        }
        let pipes = build_pipes(gpu, &uploads)?;
        let check_mat = |mat: &Mat| -> Result<(), String> {
            if mat.kind() == MatKind::Int8 {
                if pipes.gemm_int8.is_none() {
                    return Err("GPU int8 tiled pipeline is unavailable".into());
                }
                if !mat.k.is_multiple_of(32) || mat.scales().is_none() {
                    return Err(format!(
                        "encoder int8 weight {}x{} does not match int8 layout",
                        mat.n, mat.k
                    ));
                }
            }
            Ok(())
        };
        let mut layers = Vec::with_capacity(uploads.len());
        for upload in uploads {
            if upload.mats.len() != MATS {
                return Err("encoder layer is missing a weight".into());
            }
            check_mat(&upload.rel_k)?;
            for mat in &upload.mats {
                check_mat(mat)?;
            }
            let expect = cfg.kernel as usize * cfg.d as usize;
            if upload.dw.len() != expect
                || upload.bn_scale.len() != cfg.d as usize
                || upload.bn_shift.len() != cfg.d as usize
                || upload.bias_u.len() != cfg.d as usize
                || upload.bias_v.len() != cfg.d as usize
            {
                return Err("encoder conv weights do not match the config".into());
            }
            let mut norms = Vec::with_capacity(5);
            for (index, (weight, bias)) in upload.norms.into_iter().enumerate() {
                if weight.len() != cfg.d as usize || bias.len() != cfg.d as usize {
                    return Err("encoder norm does not match the hidden size".into());
                }
                norms.push((
                    gpu.upload(
                        &format!("trit-norm-w-{index}"),
                        bytemuck::cast_slice(weight),
                    )?,
                    gpu.upload(&format!("trit-norm-b-{index}"), bytemuck::cast_slice(bias))?,
                ));
            }
            layers.push(LayerW {
                norms,
                mats: upload.mats,
                rel_k: upload.rel_k,
                bias_u: gpu.upload("trit-bias-u", bytemuck::cast_slice(upload.bias_u))?,
                bias_v: gpu.upload("trit-bias-v", bytemuck::cast_slice(upload.bias_v))?,
                dw: gpu.upload("trit-dw", bytemuck::cast_slice(upload.dw))?,
                bn_scale: gpu.upload("trit-bn-scale", bytemuck::cast_slice(upload.bn_scale))?,
                bn_shift: gpu.upload("trit-bn-shift", bytemuck::cast_slice(upload.bn_shift))?,
                rel: gpu.device().create_buffer(&wgpu::BufferDescriptor {
                    label: Some("trit-rel-pending"),
                    size: 4,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            });
        }
        let slots = S_BASE + layers.len() * 9;
        let params = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-encoder-params"),
            size: (slots * STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let limit = gpu.device().limits().max_compute_workgroups_per_dimension;
        let mut inner = Inner {
            device: gpu.device().clone(),
            queue: gpu.queue().clone(),
            instance: gpu.instance().clone(),
            dummy: gpu.dummy().clone(),
            params,
            params_cpu: vec![0u8; slots * STRIDE],
            pipes,
            cfg,
            layers,
            act: Act::empty(gpu.device()),
            bound: None,
            reach: 0,
            limit,
            profile: gpu.timestamps(),
        };
        // 256 frames is about 20.4 s. Longer takes grow dynamically.
        inner.ensure_cap(256)?;
        inner.project(reach, sine)?;
        inner.rebuild_binds()?;
        Ok(Self {
            inner: EncoderInner::Wgpu(Box::new(Mutex::new(inner))),
        })
    }

    pub(crate) fn encode(
        &self,
        x: &[f32],
        frames: usize,
        sine: impl Fn(usize) -> Vec<f32>,
    ) -> Result<Buf, String> {
        let mut inner = match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            EncoderInner::Cuda(enc) => return enc.encode(x, frames, sine),
            EncoderInner::Wgpu(inner) => inner.lock(),
        };
        let t = u32::try_from(frames).map_err(|_| format!("encoder has {frames} frames"))?;
        if t == 0 {
            return Ok(Buf::scratch(0));
        }
        let d = inner.cfg.d as usize;
        let cells = frames
            .checked_mul(d)
            .ok_or_else(|| format!("encoder input {frames}x{d} overflows"))?;
        if x.len() < cells {
            return Err(format!(
                "encoder input has {} values, needs {cells}",
                x.len()
            ));
        }
        if frames > inner.reach as usize + 1 {
            let reach = (frames - 1)
                .max(inner.cfg.min_reach as usize)
                .max((inner.reach as usize).saturating_mul(2));
            let reach = u32::try_from(reach).map_err(|_| format!("position reach {reach}"))?;
            let table = sine(reach as usize);
            inner.project(reach, &table)?;
            inner.rebuild_binds()?;
        }
        inner.ensure_cap(t)?;
        inner.rebuild_binds()?;
        inner.run(&x[..cells], t)
    }
}

impl Act {
    fn empty(device: &wgpu::Device) -> Self {
        let tiny = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-act-empty"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-encoder-staging"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            cap: 0,
            a: tiny.clone(),
            b: tiny.clone(),
            branch: tiny.clone(),
            hidden: tiny.clone(),
            xq: tiny.clone(),
            qkv: tiny.clone(),
            q: tiny.clone(),
            k: tiny.clone(),
            v: tiny.clone(),
            scores: tiny.clone(),
            ctx: tiny.clone(),
            wide: tiny.clone(),
            gated: tiny,
            sine: staging.clone(),
            projected: staging.clone(),
            table_rows: 0,
            staging,
            staging_bytes: 4,
        }
    }
}

impl Inner {
    fn alloc(&self, label: &str, elems: u32) -> Result<wgpu::Buffer, String> {
        let bytes = u64::from(elems) * 4;
        let limits = self.device.limits();
        if bytes == 0
            || bytes > limits.max_buffer_size
            || bytes > limits.max_storage_buffer_binding_size
        {
            return Err(format!(
                "{label} is {bytes} bytes, above the GPU buffer limit"
            ));
        }
        Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    }

    fn ensure_cap(&mut self, t: u32) -> Result<(), String> {
        if t <= self.act.cap {
            return Ok(());
        }
        let cap = t
            .max(64)
            .checked_next_power_of_two()
            .ok_or_else(|| format!("encoder length {t} overflows GPU capacity"))?;
        let (d, f, h) = (self.cfg.d, self.cfg.f, self.cfg.heads);
        let act = Act {
            cap,
            a: self.alloc("trit-x", mul(cap, d)?)?,
            b: self.alloc("trit-norm", mul(cap, d)?)?,
            branch: self.alloc("trit-branch", mul(cap, d)?)?,
            hidden: self.alloc("trit-hidden", mul(cap, f)?)?,
            xq: self.alloc("trit-xq", mul(cap, d.max(f))?)?,
            qkv: self.alloc("trit-qkv", mul(cap, mul(3, d)?)?)?,
            q: self.alloc("trit-q", mul(cap, d)?)?,
            k: self.alloc("trit-k", mul(cap, d)?)?,
            v: self.alloc("trit-v", mul(cap, d)?)?,
            scores: self.alloc("trit-scores", mul(h, mul(cap, cap)?)?)?,
            ctx: self.alloc("trit-ctx", mul(cap, d)?)?,
            wide: self.alloc("trit-wide", mul(cap, mul(2, d)?)?)?,
            gated: self.alloc("trit-gated", mul(cap, d)?)?,
            sine: self.act.sine.clone(),
            projected: self.act.projected.clone(),
            table_rows: self.act.table_rows,
            staging: self.act.staging.clone(),
            staging_bytes: self.act.staging_bytes,
        };
        self.act = act;
        self.bound = None;
        Ok(())
    }

    fn ensure_table(&mut self, rows: u32) -> Result<(), String> {
        if rows <= self.act.table_rows {
            return Ok(());
        }
        let elems = mul(rows, self.cfg.d)?;
        let sine = self.alloc("trit-sine", elems)?;
        let projected = self.alloc("trit-proj", elems)?;
        let mut rels = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            rels.push(self.alloc("trit-rel", elems)?);
        }
        self.act.sine = sine;
        self.act.projected = projected;
        for (layer, rel) in self.layers.iter_mut().zip(rels) {
            layer.rel = rel;
        }
        self.act.table_rows = rows;
        self.bound = None;
        Ok(())
    }

    fn ensure_staging(&mut self, bytes: u64) -> Result<(), String> {
        if self.act.staging_bytes >= bytes {
            return Ok(());
        }
        let cap = bytes.next_power_of_two().max(256);
        self.act.staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-encoder-staging"),
            size: cap,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.act.staging_bytes = cap;
        Ok(())
    }

    fn project(&mut self, reach: u32, sine: &[f32]) -> Result<(), String> {
        let rows = reach
            .checked_mul(2)
            .and_then(|rows| rows.checked_add(1))
            .ok_or_else(|| format!("position reach {reach} overflows"))?;
        let elems = mul(rows, self.cfg.d)? as usize;
        if sine.len() < elems {
            return Err(format!(
                "position table has {} values, needs {elems}",
                sine.len()
            ));
        }
        self.ensure_table(rows)?;
        self.queue
            .write_buffer(&self.act.sine, 0, bytemuck::cast_slice(&sine[..elems]));
        let hd = self.cfg.d / self.cfg.heads;
        put(
            &mut self.params_cpu,
            S_HEADS,
            &Quad {
                a: rows,
                b: self.cfg.heads,
                c: hd,
                d: 0,
            },
        );
        for (index, layer) in self.layers.iter().enumerate() {
            put(
                &mut self.params_cpu,
                mat_slot(index, MATS),
                &Quad {
                    a: rows,
                    b: layer.rel_k.n,
                    c: layer.rel_k.k,
                    d: layer.rel_k.flags(),
                },
            );
        }
        self.queue.write_buffer(&self.params, 0, &self.params_cpu);
        let any_ternary_rel = self
            .layers
            .iter()
            .any(|layer| layer.rel_k.kind() == MatKind::Ternary);
        if any_ternary_rel && self.pipes.quantize.is_some() && rows > self.limit {
            return Err(format!(
                "position table for {rows} rows exceeds the GPU workgroup limit"
            ));
        }
        let xq_sine = if any_ternary_rel && self.pipes.quantize.is_some() {
            Some(self.alloc("trit-xq-sine", mul(rows, self.cfg.d)?)?)
        } else {
            None
        };
        let scopes = super::push_scopes(&self.device);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("trit-positions"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("trit-positions"),
                timestamp_writes: None,
            });
            if let (Some(q_pipe), Some(xq)) = (&self.pipes.quantize, &xq_sine) {
                if let Some((first_idx, _)) = self
                    .layers
                    .iter()
                    .enumerate()
                    .find(|(_, layer)| layer.rel_k.kind() == MatKind::Ternary)
                {
                    let slot = mat_slot(first_idx, MATS);
                    let q_group = make_group(
                        &self.device,
                        &self.pipes.quantize_layout,
                        "trit-quantize-sine",
                        &[
                            storage(0, &self.act.sine),
                            storage(1, xq),
                            uniform(2, &self.params, slot),
                        ],
                    );
                    pass.set_pipeline(q_pipe);
                    pass.set_bind_group(0, &q_group, &[]);
                    pass.dispatch_workgroups(self.cfg.d / 128, rows, 1);
                }
            }
            let count = self.layers.len();
            for index in 0..count {
                let slot = mat_slot(index, MATS);
                let src = if self.layers[index].rel_k.kind() == MatKind::Ternary {
                    xq_sine.as_ref().unwrap_or(&self.act.sine)
                } else {
                    &self.act.sine
                };
                let group = bind_product(
                    &ProductGpu {
                        device: &self.device,
                        dummy: &self.dummy,
                        params: &self.params,
                        pipes: &self.pipes,
                    },
                    &self.layers[index].rel_k,
                    src,
                    &self.act.projected,
                    slot,
                );
                dispatch_product(
                    &mut pass,
                    &self.pipes,
                    &self.layers[index].rel_k,
                    &group,
                    rows,
                );
                let split = make_group(
                    &self.device,
                    &self.pipes.ops.split_heads.0,
                    "trit-split-heads",
                    &[
                        storage(0, &self.act.projected),
                        storage(1, &self.layers[index].rel),
                        uniform(2, &self.params, S_HEADS),
                    ],
                );
                pass.set_pipeline(&self.pipes.ops.split_heads.1);
                pass.set_bind_group(0, &split, &[]);
                let n = mul(rows, self.cfg.d)?;
                pass.dispatch_workgroups(n.div_ceil(LANE), 1, 1);
            }
        }
        self.queue.submit([encoder.finish()]);
        // The queue runs this before the next encode. Poll so a bad shader fails here.
        self.instance.poll_all(true);
        super::pop_scopes(scopes)?;
        self.reach = reach;
        self.bound = None;
        Ok(())
    }

    fn fill_params(&mut self, t: u32) {
        let d = self.cfg.d;
        let f = self.cfg.f;
        let heads = self.cfg.heads;
        let hd = d / heads;
        let buf = &mut self.params_cpu;
        put(
            buf,
            S_LN,
            &Quad {
                a: t,
                b: d,
                c: self.cfg.norm_eps.to_bits(),
                d: 0,
            },
        );
        put(
            buf,
            S_SILU_F,
            &Quad {
                a: t.saturating_mul(f),
                b: 0,
                c: 0,
                d: 0,
            },
        );
        put(
            buf,
            S_SILU_D,
            &Quad {
                a: t.saturating_mul(d),
                b: 0,
                c: 0,
                d: 0,
            },
        );
        put(
            buf,
            S_HALF,
            &ScaleParams {
                n: t.saturating_mul(d),
                scale: self.cfg.ff_w1,
                pad0: 0,
                pad1: 0,
            },
        );
        put(
            buf,
            S_ONE,
            &ScaleParams {
                n: t.saturating_mul(d),
                scale: self.cfg.conv_w1,
                pad0: 0,
                pad1: 0,
            },
        );
        put(
            buf,
            S_SPLIT,
            &Quad {
                a: t,
                b: d,
                c: 0,
                d: 0,
            },
        );
        put(
            buf,
            S_REL,
            &RelParams {
                t,
                hd,
                heads,
                reach: self.reach,
                scale: 1.0 / (hd as f32).sqrt(),
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        );
        put(
            buf,
            S_SOFTMAX,
            &Quad {
                a: heads.saturating_mul(t),
                b: t,
                c: 0,
                d: 0,
            },
        );
        put(
            buf,
            S_ATTN,
            &Quad {
                a: t,
                b: hd,
                c: heads,
                d: 0,
            },
        );
        put(
            buf,
            S_GLU,
            &Quad {
                a: t,
                b: d,
                c: 0,
                d: 0,
            },
        );
        put(
            buf,
            S_DW,
            &Quad {
                a: t,
                b: d,
                c: self.cfg.kernel,
                d: 0,
            },
        );
        put(
            buf,
            S_SCALE,
            &ScaleParams {
                n: t.saturating_mul(d),
                scale: self.cfg.input_scale,
                pad0: 0,
                pad1: 0,
            },
        );
        for (index, layer) in self.layers.iter().enumerate() {
            for (which, mat) in layer.mats.iter().enumerate() {
                put(
                    buf,
                    mat_slot(index, which),
                    &Quad {
                        a: t,
                        b: mat.n,
                        c: mat.k,
                        d: mat.flags(),
                    },
                );
            }
        }
    }

    fn rebuild_binds(&mut self) -> Result<(), String> {
        if self
            .bound
            .as_ref()
            .is_some_and(|bound| bound.cap == self.act.cap && bound.reach == self.reach)
        {
            return Ok(());
        }
        let mut layers = Vec::with_capacity(self.layers.len());
        for index in 0..self.layers.len() {
            layers.push(self.bind_layer(index));
        }
        let device = &self.device;
        let params = &self.params;
        let pipes = &self.pipes;
        let act = &self.act;
        let scale_input = self.cfg.input_scale != 1.0;
        let cap = act.cap;
        let reach = self.reach;
        let bound = Bound {
            silu_f: make_group(
                device,
                &pipes.ops.silu.0,
                "trit-silu-f",
                &[storage(0, &act.hidden), uniform(1, params, S_SILU_F)],
            ),
            silu_d: make_group(
                device,
                &pipes.ops.silu.0,
                "trit-silu-d",
                &[storage(0, &act.branch), uniform(1, params, S_SILU_D)],
            ),
            split: make_group(
                device,
                &pipes.ops.split_qkv.0,
                "trit-split-qkv",
                &[
                    storage(0, &act.qkv),
                    storage(1, &act.q),
                    storage(2, &act.k),
                    storage(3, &act.v),
                    uniform(4, params, S_SPLIT),
                ],
            ),
            softmax: make_group(
                device,
                &pipes.ops.softmax.0,
                "trit-softmax",
                &[storage(0, &act.scores), uniform(1, params, S_SOFTMAX)],
            ),
            attn: make_group(
                device,
                &pipes.ops.attn.0,
                "trit-attn",
                &[
                    storage(0, &act.scores),
                    storage(1, &act.v),
                    storage(2, &act.ctx),
                    uniform(3, params, S_ATTN),
                ],
            ),
            glu: make_group(
                device,
                &pipes.ops.glu.0,
                "trit-glu",
                &[
                    storage(0, &act.wide),
                    storage(1, &act.gated),
                    uniform(2, params, S_GLU),
                ],
            ),
            scale: scale_input.then(|| {
                make_group(
                    device,
                    &pipes.ops.scale.0,
                    "trit-scale",
                    &[storage(0, &act.a), uniform(1, params, S_SCALE)],
                )
            }),
            layers,
            cap,
            reach,
        };
        self.bound = Some(bound);
        Ok(())
    }

    fn bind_layer(&self, index: usize) -> LayerBind {
        let (device, params, pipes, act, layer) = (
            &self.device,
            &self.params,
            &self.pipes,
            &self.act,
            &self.layers[index],
        );
        let (stream, norm) = if index.is_multiple_of(2) {
            (&act.a, &act.b)
        } else {
            (&act.b, &act.a)
        };
        let lns = layer
            .norms
            .iter()
            .map(|(w, b)| {
                make_group(
                    device,
                    &pipes.ops.ln.0,
                    "trit-ln",
                    &[
                        storage(0, stream),
                        storage(1, w),
                        storage(2, b),
                        storage(3, norm),
                        uniform(4, params, S_LN),
                    ],
                )
            })
            .collect();
        let add = |y: &wgpu::Buffer, slot: usize| {
            make_group(
                device,
                &pipes.ops.residual.0,
                "trit-res",
                &[storage(0, stream), storage(1, y), uniform(2, params, slot)],
            )
        };
        let pairs = [
            (norm, &act.hidden),
            (&act.hidden, &act.branch),
            (norm, &act.qkv),
            (&act.ctx, &act.branch),
            (norm, &act.wide),
            (&act.branch, norm),
            (norm, &act.hidden),
            (&act.hidden, &act.branch),
        ];
        let mut gemms = Vec::with_capacity(MATS);
        for (which, (x, y)) in pairs.into_iter().enumerate() {
            let mat = &layer.mats[which];
            let slot = mat_slot(index, which);
            let (src, quantize) = if mat.kind() == MatKind::Ternary && pipes.quantize.is_some() {
                let q_group = make_group(
                    device,
                    &pipes.quantize_layout,
                    "trit-quantize",
                    &[storage(0, x), storage(1, &act.xq), uniform(2, params, slot)],
                );
                (&act.xq, Some((q_group, mat.k / 128)))
            } else {
                (x, None)
            };
            let (pipe, tile) = product_pipe(pipes, mat);
            gemms.push(GemmBind {
                pipe,
                group: bind_product(
                    &ProductGpu {
                        device,
                        dummy: &self.dummy,
                        params,
                        pipes,
                    },
                    mat,
                    src,
                    y,
                    slot,
                ),
                quantize,
                n: mat.n,
                tile,
            });
        }
        LayerBind {
            lns,
            res_half: add(&act.branch, S_HALF),
            res_one: add(&act.branch, S_ONE),
            res_conv: add(norm, S_ONE),
            gemms,
            dw: make_group(
                device,
                &pipes.ops.dw.0,
                "trit-dw",
                &[
                    storage(0, &act.gated),
                    storage(1, &layer.dw),
                    storage(2, &layer.bn_scale),
                    storage(3, &layer.bn_shift),
                    storage(4, &act.branch),
                    uniform(5, params, S_DW),
                ],
            ),
            rel: make_group(
                device,
                &pipes.ops.rel.0,
                "trit-rel-scores",
                &[
                    storage(0, &act.q),
                    storage(1, &act.k),
                    storage(2, &layer.rel),
                    storage(3, &layer.bias_u),
                    storage(4, &layer.bias_v),
                    storage(5, &act.scores),
                    uniform(6, params, S_REL),
                ],
            ),
        }
    }

    fn run(&mut self, x: &[f32], t: u32) -> Result<Buf, String> {
        self.check_limits(t)?;
        self.fill_params(t);
        self.queue.write_buffer(&self.params, 0, &self.params_cpu);
        self.queue
            .write_buffer(&self.act.a, 0, bytemuck::cast_slice(x));
        let bytes = u64::from(t) * u64::from(self.cfg.d) * 4;
        self.ensure_staging(bytes)?;
        let scopes = super::push_scopes(&self.device);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("trit-encoder"),
            });
        let queries = self.profile.then(|| {
            self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("trit-encoder-ts"),
                ty: wgpu::QueryType::Timestamp,
                count: STAMPS,
            })
        });
        let mut marks = Marks {
            queries: queries.as_ref(),
            slot: 0,
            names: Vec::new(),
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("trit-encoder"),
                timestamp_writes: None,
            });
            self.record(&mut pass, t, &mut marks)?;
        }
        let stamp_bytes = u64::from(marks.slot) * 8;
        let (resolved, stamp_read) = if stamp_bytes > 0 {
            let resolved = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trit-encoder-ts-resolve"),
                size: stamp_bytes,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let stamp_read = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trit-encoder-ts-read"),
                size: stamp_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if let Some(queries) = &queries {
                encoder.resolve_query_set(queries, 0..marks.slot, &resolved, 0);
            }
            encoder.copy_buffer_to_buffer(&resolved, 0, &stamp_read, 0, stamp_bytes);
            (Some(resolved), Some(stamp_read))
        } else {
            (None, None)
        };
        let out = self.output().clone();
        encoder.copy_buffer_to_buffer(&out, 0, &self.act.staging, 0, bytes);
        self.queue.submit([encoder.finish()]);
        let out = read_buf(&self.act.staging, bytes, x.len());
        if out.is_err() {
            // The map of this buffer can still be pending, and a second map
            // fails. The next encode makes a new buffer.
            self.act.staging_bytes = 0;
        }
        let stamped = stamp_read
            .as_ref()
            .map(|buffer| read_stamps(buffer, stamp_bytes));
        super::pop_scopes(scopes)?;
        if let Some(stamped) = stamped {
            match stamped {
                Ok(ticks) => report_times(self.queue.get_timestamp_period(), &marks.names, &ticks),
                Err(error) => crate::log(&format!("gpu profile read failed ({error})")),
            }
        }
        drop(resolved);
        out
    }

    fn output(&self) -> &wgpu::Buffer {
        if self.layers.len().is_multiple_of(2) {
            &self.act.a
        } else {
            &self.act.b
        }
    }

    fn check_limits(&self, t: u32) -> Result<(), String> {
        let limit = self.limit;
        let wide = self.cfg.f.max(self.cfg.d.saturating_mul(3));
        let groups = [
            t,
            self.cfg.heads.saturating_mul(t),
            t.div_ceil(super::TILE),
            wide.div_ceil(super::TILE),
            (t.saturating_mul(self.cfg.f.max(self.cfg.d))).div_ceil(LANE),
        ];
        if groups.iter().any(|group| *group > limit) {
            return Err(format!(
                "encoder dispatch for {t} frames exceeds the GPU workgroup limit"
            ));
        }
        Ok(())
    }

    /// One conformer block, in the order of `Block::forward`.
    fn record(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        t: u32,
        marks: &mut Marks<'_>,
    ) -> Result<(), String> {
        let pipes = &self.pipes;
        let d = self.cfg.d;
        let f = self.cfg.f;
        let heads = self.cfg.heads;
        let bound = self
            .bound
            .as_ref()
            .ok_or_else(|| "encoder bindings are not ready".to_string())?;
        let ops = pipes.ops;
        if let Some(scale) = &bound.scale {
            marks.at(pass, "scale");
            dispatch_elem(pass, &ops.scale.1, scale, t.saturating_mul(d));
        }
        for layer in &bound.layers {
            marks.at(pass, "ln");
            dispatch_ln(pass, &ops.ln.1, &layer.lns[0], t);
            dispatch_gemm_marked(pass, pipes, &layer.gemms[0], t, marks);
            marks.at(pass, "silu");
            dispatch_elem(pass, &ops.silu.1, &bound.silu_f, t.saturating_mul(f));
            dispatch_gemm_marked(pass, pipes, &layer.gemms[1], t, marks);
            marks.at(pass, "res");
            dispatch_elem(pass, &ops.residual.1, &layer.res_half, t.saturating_mul(d));
            marks.at(pass, "ln");
            dispatch_ln(pass, &ops.ln.1, &layer.lns[1], t);
            dispatch_gemm_marked(pass, pipes, &layer.gemms[2], t, marks);
            marks.at(pass, "split");
            dispatch_elem(pass, &ops.split_qkv.1, &bound.split, t.saturating_mul(d));
            marks.at(pass, "rel");
            pass.set_pipeline(&ops.rel.1);
            pass.set_bind_group(0, &layer.rel, &[]);
            pass.dispatch_workgroups(t.div_ceil(64), t.div_ceil(32), heads);
            marks.at(pass, "softmax");
            pass.set_pipeline(&ops.softmax.1);
            pass.set_bind_group(0, &bound.softmax, &[]);
            pass.dispatch_workgroups(heads.saturating_mul(t), 1, 1);
            marks.at(pass, "attn");
            pass.set_pipeline(&ops.attn.1);
            pass.set_bind_group(0, &bound.attn, &[]);
            pass.dispatch_workgroups((d / heads).div_ceil(64), t.div_ceil(32), heads);
            dispatch_gemm_marked(pass, pipes, &layer.gemms[3], t, marks);
            marks.at(pass, "res");
            dispatch_elem(pass, &ops.residual.1, &layer.res_one, t.saturating_mul(d));
            marks.at(pass, "ln");
            dispatch_ln(pass, &ops.ln.1, &layer.lns[2], t);
            dispatch_gemm_marked(pass, pipes, &layer.gemms[4], t, marks);
            marks.at(pass, "glu");
            dispatch_elem(pass, &ops.glu.1, &bound.glu, t.saturating_mul(d));
            marks.at(pass, "dw");
            dispatch_elem(pass, &ops.dw.1, &layer.dw, t.saturating_mul(d));
            marks.at(pass, "silu");
            dispatch_elem(pass, &ops.silu.1, &bound.silu_d, t.saturating_mul(d));
            dispatch_gemm_marked(pass, pipes, &layer.gemms[5], t, marks);
            // Pointwise 2 wrote the norm buffer. Add that, not the depthwise row.
            marks.at(pass, "res");
            dispatch_elem(pass, &ops.residual.1, &layer.res_conv, t.saturating_mul(d));
            marks.at(pass, "ln");
            dispatch_ln(pass, &ops.ln.1, &layer.lns[3], t);
            dispatch_gemm_marked(pass, pipes, &layer.gemms[6], t, marks);
            marks.at(pass, "silu");
            dispatch_elem(pass, &ops.silu.1, &bound.silu_f, t.saturating_mul(f));
            dispatch_gemm_marked(pass, pipes, &layer.gemms[7], t, marks);
            marks.at(pass, "res");
            dispatch_elem(pass, &ops.residual.1, &layer.res_half, t.saturating_mul(d));
            marks.at(pass, "ln");
            dispatch_ln(pass, &ops.ln.1, &layer.lns[4], t);
        }
        marks.at(pass, "end");
        Ok(())
    }
}

pub(crate) struct Marks<'a> {
    queries: Option<&'a wgpu::QuerySet>,
    slot: u32,
    names: Vec<&'static str>,
}

impl<'a> Marks<'a> {
    pub(crate) fn new(queries: Option<&'a wgpu::QuerySet>) -> Self {
        Self {
            queries,
            slot: 0,
            names: Vec::new(),
        }
    }

    pub(crate) fn slot(&self) -> u32 {
        self.slot
    }

    pub(crate) fn names(&self) -> &[&'static str] {
        &self.names
    }

    pub(crate) fn at(&mut self, pass: &mut wgpu::ComputePass<'_>, name: &'static str) {
        let Some(queries) = self.queries else {
            return;
        };
        if self.slot >= STAMPS {
            return;
        }
        pass.write_timestamp(queries, self.slot);
        self.slot += 1;
        self.names.push(name);
    }
}

pub(crate) fn make_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    entries: &[wgpu::BindGroupEntry<'_>],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries,
    })
}

struct ProductGpu<'a> {
    device: &'a wgpu::Device,
    dummy: &'a wgpu::Buffer,
    params: &'a wgpu::Buffer,
    pipes: &'a Pipes,
}

fn bind_product(
    gpu: &ProductGpu<'_>,
    mat: &Mat,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    slot: usize,
) -> wgpu::BindGroup {
    let bias = mat.bias().unwrap_or(gpu.dummy);
    match mat.kind() {
        MatKind::Ternary | MatKind::Int8 => {
            let scales = mat.scales().unwrap_or(gpu.dummy);
            let label = if mat.kind() == MatKind::Ternary {
                "trit-ternary"
            } else {
                "trit-int8"
            };
            make_group(
                gpu.device,
                &gpu.pipes.ternary_layout,
                label,
                &[
                    storage(0, x),
                    storage(1, mat.weight()),
                    storage(2, scales),
                    storage(3, y),
                    storage(4, bias),
                    uniform(5, gpu.params, slot),
                ],
            )
        }
        MatKind::F32 | MatKind::F16 => make_group(
            gpu.device,
            &gpu.pipes.gemm_layout,
            "trit-gemm",
            &[
                storage(0, x),
                storage(1, mat.weight()),
                storage(2, y),
                storage(3, bias),
                uniform(4, gpu.params, slot),
            ],
        ),
    }
}

fn product_pipe(pipes: &Pipes, mat: &Mat) -> (ProductPipe, (u32, u32)) {
    let k_vec4 = mat.k.is_multiple_of(4);
    match mat.kind() {
        MatKind::F32 if k_vec4 && pipes.gemm_f32_vec4.is_some() => {
            (ProductPipe::F32Vec4, super::VEC4_TILE)
        }
        MatKind::F32 => (ProductPipe::F32, pipes.f32_tile),
        MatKind::F16 if k_vec4 && pipes.gemm_f16_vec4.is_some() => {
            (ProductPipe::F16Vec4, super::VEC4_TILE)
        }
        MatKind::F16 => (ProductPipe::F16, pipes.f16_tile),
        MatKind::Int8 => (ProductPipe::Int8, super::VEC4_TILE),
        MatKind::Ternary => (ProductPipe::Ternary, pipes.ternary_tile),
    }
}

pub(crate) fn dispatch_elem(
    pass: &mut wgpu::ComputePass<'_>,
    pipe: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
    n: u32,
) {
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(n.div_ceil(LANE), 1, 1);
}

pub(crate) fn dispatch_ln(
    pass: &mut wgpu::ComputePass<'_>,
    pipe: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
    t: u32,
) {
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(t, 1, 1);
}

fn dispatch_gemm_marked(
    pass: &mut wgpu::ComputePass<'_>,
    pipes: &Pipes,
    gemm: &GemmBind,
    t: u32,
    marks: &mut Marks<'_>,
) {
    if let (Some(q_pipe), Some((q_group, groups))) = (&pipes.quantize, &gemm.quantize) {
        marks.at(pass, "quant");
        pass.set_pipeline(q_pipe);
        pass.set_bind_group(0, q_group, &[]);
        pass.dispatch_workgroups(*groups, t, 1);
    }
    marks.at(pass, "gemm");
    let (tile_m, tile_n) = gemm.tile;
    pass.set_pipeline(pipes.product_pipeline(gemm.pipe));
    pass.set_bind_group(0, &gemm.group, &[]);
    pass.dispatch_workgroups(gemm.n.div_ceil(tile_n), t.div_ceil(tile_m), 1);
}

fn dispatch_product(
    pass: &mut wgpu::ComputePass<'_>,
    pipes: &Pipes,
    mat: &Mat,
    group: &wgpu::BindGroup,
    rows: u32,
) {
    let (pipe, (tile_m, tile_n)) = product_pipe(pipes, mat);
    pass.set_pipeline(pipes.product_pipeline(pipe));
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(mat.n.div_ceil(tile_n), rows.div_ceil(tile_m), 1);
}

fn mat_slot(layer: usize, which: usize) -> usize {
    S_BASE + layer * 9 + which
}

fn mul(a: u32, b: u32) -> Result<u32, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("encoder shape {a} by {b} overflows"))
}

pub(crate) fn put<T: bytemuck::Pod>(buf: &mut [u8], slot: usize, value: &T) {
    let start = slot * STRIDE;
    let bytes = bytemuck::bytes_of(value);
    buf[start..start + bytes.len()].copy_from_slice(bytes);
}

pub(crate) fn storage<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

pub(crate) fn uniform<'a>(
    binding: u32,
    buffer: &'a wgpu::Buffer,
    slot: usize,
) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: (slot * STRIDE) as u64,
            size: NonZeroU64::new(STRIDE as u64),
        }),
    }
}

fn build_pipes(gpu: &'static WgpuGpu, uploads: &[LayerUpload<'_>]) -> Result<Pipes, String> {
    let ops = gpu.encoder_ops()?;
    let (mut need_f32, mut need_f16, mut need_int8, mut need_ternary) =
        (false, false, false, false);
    for layer in uploads {
        for mat in layer.mats.iter().chain(std::iter::once(&layer.rel_k)) {
            match mat.kind() {
                MatKind::F32 => need_f32 = true,
                MatKind::F16 => need_f16 = true,
                MatKind::Int8 => need_int8 = true,
                MatKind::Ternary => need_ternary = true,
            }
        }
    }
    let (gemm_f32, f32_tile, gemm_f32_vec4) = if need_f32 {
        let (p, t) = gpu.gemm_f32_entry()?;
        (Some(p.clone()), *t, gpu.gemm_f32_vec4_pipeline().cloned())
    } else {
        (None, (super::TILE, super::TILE), None)
    };
    let (gemm_f16, f16_tile, gemm_f16_vec4) = if need_f16 {
        let (p, t) = gpu.gemm_f16_entry()?;
        (Some(p.clone()), *t, gpu.gemm_f16_vec4_pipeline().cloned())
    } else {
        (None, (super::TILE, super::TILE), None)
    };
    let gemm_int8 = need_int8
        .then(|| gpu.int8_tiled_pipeline().cloned())
        .flatten();
    let (ternary, ternary_tile, quantize) = if need_ternary {
        match gpu.ternary_tiled_pipeline() {
            Some(tiled) => (
                Some(tiled.clone()),
                super::VEC4_TILE,
                gpu.quantize_pipeline().cloned(),
            ),
            None => (
                Some(gpu.ternary_pipeline()?.clone()),
                (super::TILE, super::TILE),
                gpu.quantize_pipeline().cloned(),
            ),
        }
    } else {
        (None, (super::TILE, super::TILE), None)
    };
    Ok(Pipes {
        ops,
        gemm_f32,
        gemm_f32_vec4,
        gemm_f16,
        gemm_f16_vec4,
        gemm_int8,
        ternary,
        quantize,
        f32_tile,
        f16_tile,
        ternary_tile,
        gemm_layout: gpu.gemm_layout().clone(),
        ternary_layout: gpu.ternary_layout().clone(),
        quantize_layout: gpu.quantize_layout().clone(),
    })
}

pub(crate) fn layout(
    device: &wgpu::Device,
    kinds: &[SlotKind],
    label: &str,
) -> wgpu::BindGroupLayout {
    let entries: Vec<wgpu::BindGroupLayoutEntry> = kinds
        .iter()
        .enumerate()
        .map(|(index, kind)| {
            let ty = match kind {
                SlotKind::Uniform => wgpu::BufferBindingType::Uniform,
                SlotKind::Read => wgpu::BufferBindingType::Storage { read_only: true },
                SlotKind::Write => wgpu::BufferBindingType::Storage { read_only: false },
            };
            wgpu::BindGroupLayoutEntry {
                binding: index as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

pub(crate) fn read_stamps(staging: &wgpu::Buffer, bytes: u64) -> Result<Vec<u64>, String> {
    super::read_mapped(staging, bytes, "gpu timestamp read", |view| {
        Ok(view
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| u64::from_le_bytes(*chunk))
            .collect())
    })
}

/// The timestamps of one submission, for `TRIT_GPU_PROFILE=1`.
pub(crate) struct Stamps {
    queries: Option<wgpu::QuerySet>,
}

impl Stamps {
    pub(crate) fn new(device: &wgpu::Device, on: bool) -> Self {
        let queries = on.then(|| {
            device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("trit-stamps"),
                ty: wgpu::QueryType::Timestamp,
                count: STAMPS,
            })
        });
        Self { queries }
    }

    pub(crate) fn marks(&self) -> Marks<'_> {
        Marks::new(self.queries.as_ref())
    }

    /// Submits `encoder`. With stamps, waits for it and logs the time of each
    /// name in `names`.
    pub(crate) fn submit(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
        names: &[&'static str],
    ) {
        let bytes = 8 * names.len() as u64;
        let Some(queries) = self.queries.as_ref().filter(|_| bytes > 0) else {
            queue.submit([encoder.finish()]);
            return;
        };
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trit-stamps"),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let resolved = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        encoder.resolve_query_set(queries, 0..names.len() as u32, &resolved, 0);
        encoder.copy_buffer_to_buffer(&resolved, 0, &read, 0, bytes);
        queue.submit([encoder.finish()]);
        match read_stamps(&read, bytes) {
            Ok(ticks) => report_times(queue.get_timestamp_period(), names, &ticks),
            Err(error) => crate::log(&format!("gpu profile read failed ({error})")),
        }
    }
}

pub(crate) fn report_times(period_ns: f32, names: &[&str], ticks: &[u64]) {
    if names.len() != ticks.len() || ticks.len() < 2 {
        crate::log(&format!("gpu profile has {} stamps", ticks.len()));
        return;
    }
    let mut totals: Vec<(&str, f64)> = Vec::new();
    for index in 0..ticks.len() - 1 {
        let ms =
            ticks[index + 1].saturating_sub(ticks[index]) as f64 * f64::from(period_ns) / 1.0e6;
        if let Some(slot) = totals.iter_mut().find(|item| item.0 == names[index]) {
            slot.1 += ms;
        } else {
            totals.push((names[index], ms));
        }
    }
    totals.sort_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let sum: f64 = totals.iter().map(|item| item.1).sum();
    crate::log(&format!("gpu profile {sum:.1} ms"));
    for (name, ms) in totals {
        crate::log(&format!("gpu profile {name} {ms:.1} ms"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_reductions_match_cpu_across_workgroup_lanes() {
        use wgpu::util::DeviceExt;

        let Some(gpu) = crate::gpu::test_gpu(false) else {
            return;
        };
        let device = gpu.device();
        let pipes = build_pipes(gpu, &[]).unwrap();
        let cols = 513;
        let rows = 8;
        let epsilon = 1e-5_f32;
        let values: Vec<f32> = (0..rows * cols)
            .map(|index| (index % 53) as f32 * 0.125 - 2.0 + (index / cols) as f32)
            .collect();
        let upload = |data: &[f32]| {
            gpu.upload("reduction-test-input", bytemuck::cast_slice(data))
                .unwrap()
        };
        let input = upload(&values);
        let weight = upload(&vec![1.0; cols]);
        let bias = upload(&vec![0.0; cols]);
        let cells = values.len();
        let bytes = cells as u64 * 4;
        let softmax = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&values),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let norm = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let staging = || buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let norm_read = staging();
        let softmax_read = staging();
        let param = |extra| {
            let mut params = [0u32; STRIDE / size_of::<u32>()];
            params[..3].copy_from_slice(&[rows as u32, cols as u32, extra]);
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let norm_param = param(epsilon.to_bits());
        let softmax_param = param(0);
        let norm_bind = make_group(
            device,
            &pipes.ops.ln.0,
            "norm-test",
            &[
                storage(0, &input),
                storage(1, &weight),
                storage(2, &bias),
                storage(3, &norm),
                uniform(4, &norm_param, 0),
            ],
        );
        let softmax_bind = make_group(
            device,
            &pipes.ops.softmax.0,
            "softmax-test",
            &[storage(0, &softmax), uniform(1, &softmax_param, 0)],
        );
        let mut commands =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = commands.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            dispatch_ln(&mut pass, &pipes.ops.ln.1, &norm_bind, rows as u32);
            dispatch_ln(&mut pass, &pipes.ops.softmax.1, &softmax_bind, rows as u32);
        }
        commands.copy_buffer_to_buffer(&norm, 0, &norm_read, 0, bytes);
        commands.copy_buffer_to_buffer(&softmax, 0, &softmax_read, 0, bytes);
        gpu.queue().submit([commands.finish()]);
        let normed = read_buf(&norm_read, bytes, cells).unwrap();
        let probabilities = read_buf(&softmax_read, bytes, cells).unwrap();
        for (row, input) in values.chunks_exact(cols).enumerate() {
            let mean = input.iter().sum::<f32>() / cols as f32;
            let variance = input
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f32>()
                / cols as f32;
            let peak = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum = input.iter().map(|value| (value - peak).exp()).sum::<f32>();
            for (column, value) in input.iter().enumerate() {
                let index = row * cols + column;
                let want_norm = (value - mean) / (variance + epsilon).sqrt();
                let want_probability = (value - peak).exp() / sum;
                assert!(
                    (normed[index] - want_norm).abs() < 1e-5,
                    "layer norm at {index}"
                );
                assert!(
                    (probabilities[index] - want_probability).abs() < 1e-6,
                    "softmax at {index}"
                );
            }
        }
    }
}
