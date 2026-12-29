//! The Parakeet conformer on the GPU. One submission runs every layer, and with
//! them the subsampler and the greedy TDT or RNNT decoder where the model has
//! float weights for these. Weights stay on the device.

mod batch;

use super::int8_dot;
use super::ops::{self, readback, storage, Groups, Marks, Op, Params, Stamps, Step, LANE};
use super::product::{Product, Quantized};
use super::transducer::{Decoder, Subsampler, Tokens};
use super::wgpu_imp::WgpuGpu;
use super::{read_buf, Gpu, Layer, Weights};
use crate::cpu::buf::Buf;
use parking_lot::Mutex;

/// Keep batched score storage and dispatch sizes bounded.
pub(crate) const MAX_BATCH_ROWS: usize = 3072;
pub(crate) const MAX_BATCH_TILES: usize = 56;

const S_LN: usize = 0;
const S_SILU_F: usize = 1;
const S_HALF: usize = 2;
const S_ONE: usize = 3;
const S_REL: usize = 4;
const S_SOFTMAX: usize = 5;
const S_ATTN: usize = 6;
const S_GLU: usize = 7;
const S_DW: usize = 8;
const S_SCALE: usize = 9;
const S_HEADS: usize = 10;
const S_BASE: usize = 11;
const MATS: usize = 8;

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

pub(crate) struct Ops {
    norm: Op,
    residual_norm: Op,
    scale: Op,
    silu: Op,
    glu: Op,
    depthwise: Op,
    softmax: Op,
    scores: Op,
    attention: Op,
    split_heads: Op,
}

impl Ops {
    pub(super) fn shader_specs() -> &'static [(&'static str, &'static str, &'static str)] {
        &[
            (
                "wrrw",
                include_str!("shaders/encoder/residual_norm.wgsl"),
                "residual_norm",
            ),
            (
                "w",
                include_str!("shaders/encoder/scale.wgsl"),
                "apply_scale",
            ),
            ("w", include_str!("shaders/encoder/silu.wgsl"), "silu"),
            ("rw", include_str!("shaders/encoder/glu.wgsl"), "glu"),
            (
                "rrrrwr",
                include_str!("shaders/encoder/depthwise_conv1d_bn.wgsl"),
                "depthwise_conv1d_bn",
            ),
            (
                "wr",
                include_str!("shaders/encoder/softmax_rows.wgsl"),
                "softmax_rows",
            ),
            (
                "rrrrw",
                include_str!("shaders/encoder/rel_pos_scores.wgsl"),
                "rel_pos_scores",
            ),
            (
                "rrw",
                include_str!("shaders/encoder/attn_weighted_sum.wgsl"),
                "attn_weighted_sum",
            ),
            (
                "rw",
                include_str!("shaders/encoder/split_heads.wgsl"),
                "split_heads",
            ),
        ]
    }

    pub(super) fn build(gpu: &WgpuGpu) -> Result<Self, String> {
        let mut ops = Op::new_many(gpu, Self::shader_specs())?.into_iter();
        let mut next = || ops.next().unwrap();
        Ok(Self {
            norm: gpu.shared_ln()?.clone(),
            residual_norm: next(),
            scale: next(),
            silu: next(),
            glu: next(),
            depthwise: next(),
            softmax: next(),
            scores: next(),
            attention: next(),
            split_heads: next(),
        })
    }
}

/// The buffers of a window, for up to `rows` rows.
struct Act {
    rows: u32,
    /// The rows between the layers, and those after a norm. They take turns.
    a: wgpu::Buffer,
    b: wgpu::Buffer,
    hidden: wgpu::Buffer,
    quantized: wgpu::Buffer,
    int8: Option<int8_dot::Input>,
    qkv: wgpu::Buffer,
    scores: wgpu::Buffer,
    score_cols: u32,
    context: wgpu::Buffer,
    /// Per-frame clip bounds for softmax and depthwise convolution.
    clips: wgpu::Buffer,
}

impl Act {
    fn new(gpu: &WgpuGpu, cfg: &Cfg, int8: bool, rows: u32, longest: u32) -> Result<Self, String> {
        let rows = rows.max(64).next_power_of_two();
        let [t, d, f, heads] = [rows, cfg.d, cfg.f, cfg.heads].map(|n| n as usize);
        let floats = |label, width: usize| storage(gpu.device(), label, 4 * t * width);
        Ok(Self {
            rows,
            a: floats("trit-a", d)?,
            b: floats("trit-b", d)?,
            hidden: floats("trit-hidden", f)?,
            quantized: floats("trit-quantized", d.max(f))?,
            // Without room for it, the products take floats.
            int8: (int8.then(|| int8_dot::Input::new(gpu.device(), t * d.max(f))))
                .and_then(Result::ok),
            qkv: floats("trit-qkv", 3 * d)?,
            scores: floats("trit-scores", heads * longest.next_power_of_two() as usize)?,
            score_cols: longest.next_power_of_two(),
            context: floats("trit-context", d)?,
            clips: floats("trit-clips", 2)?,
        })
    }
}

struct Block {
    norms: Vec<[wgpu::Buffer; 2]>,
    mats: Vec<Mat>,
    rel_k: Mat,
    bias_u: wgpu::Buffer,
    bias_v: wgpu::Buffer,
    taps: wgpu::Buffer,
    bn_scale: wgpu::Buffer,
    bn_shift: wgpu::Buffer,
}

/// The keys of the relative positions, by head, for each layer.
struct Positions {
    /// The farthest position that they have, forward and backward.
    reach: u32,
    keys: Vec<wgpu::Buffer>,
}

struct Inner {
    gpu: &'static WgpuGpu,
    ops: &'static Ops,
    /// For int8 weights, where the GPU is fast with int8 inputs.
    int8: Option<&'static int8_dot::Ops>,
    cfg: Cfg,
    matrices: Option<super::xmx::Matrices>,
    layers: Vec<Block>,
    params: Params,
    act: Act,
    /// `None` until all of them are there, so no window reads empty ones.
    positions: Option<Positions>,
    /// All layers, bound to `act` and `positions`.
    steps: Vec<Step>,
    sub: Option<Subsampler>,
    tdt: Option<Decoder>,
    readback: Option<wgpu::Buffer>,
}

/// A greedy TDT or RNNT decoder for an encoder on the GPU (`Encoder::attach_tdt`).
pub(crate) struct TdtUpload {
    pub enc_proj: Mat,
    pub embed_f32: Vec<f32>,
    /// Of each layer: the four gates over `[input, state]` as f16, and bias.
    pub lstm: Vec<(Vec<u16>, Vec<f32>)>,
    pub dec_proj: (Vec<u16>, Vec<f32>),
    pub joint: (Vec<u16>, Vec<f32>),
    pub dh: usize,
    pub vocab: usize,
    pub blank: usize,
    pub durations: Vec<usize>,
    pub max_symbols: usize,
    pub start_zero: bool,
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

/// The weights and bias of each convolution, by tap and then channel, and of
/// each product after them.
pub(crate) struct SubsamplingUpload {
    pub pad: usize,
    pub mels: usize,
    pub conv: [(Vec<f32>, Vec<f32>); 3],
    pub dense: [(Vec<f32>, Vec<f32>); 3],
}

impl Encoder {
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
        // rel_pos_scores stages Q+u, Q+v, K and relative positions as padded vec4 rows.
        const SCORE_BYTES: u32 = (32 + 32 + 64 + 95) * 5 * 16;
        let available = gpu.device().limits().max_compute_workgroup_storage_size;
        if available < SCORE_BYTES {
            return Err(format!(
                "Parakeet attention needs {SCORE_BYTES} bytes of workgroup storage, GPU has {available}"
            ));
        }
        let ops = gpu.encoder_ops()?;
        let mats = |layer: &LayerUpload<'_>| layer.mats.iter().any(|m| m.kind() == MatKind::Int8);
        let int8 = uploads.iter().any(mats).then(|| gpu.int8_dot_ops());
        let int8 = int8.flatten();
        let d = cfg.d as usize;
        let floats = |values: &[f32]| gpu.upload("trit-encoder", bytemuck::cast_slice(values));
        let mut layers = Vec::with_capacity(uploads.len());
        for u in uploads {
            let of_width = [u.bn_scale, u.bn_shift, u.bias_u, u.bias_v];
            let norms = u.norms.iter().flat_map(|(w, b)| [w.len(), b.len()]);
            if u.mats.len() != MATS
                || u.dw.len() != cfg.kernel as usize * d
                || of_width.iter().any(|values| values.len() != d)
                || norms.into_iter().any(|len| len != d)
            {
                return Err("encoder weights do not match the config".into());
            }
            layers.push(Block {
                norms: (u.norms.iter())
                    .map(|(w, b)| Ok([floats(w)?, floats(b)?]))
                    .collect::<Result<_, String>>()?,
                mats: u.mats,
                rel_k: u.rel_k,
                bias_u: floats(u.bias_u)?,
                bias_v: floats(u.bias_v)?,
                taps: floats(u.dw)?,
                bn_scale: floats(u.bn_scale)?,
                bn_shift: floats(u.bn_shift)?,
            });
        }
        let mut inner = Inner {
            params: Params::new(gpu, mat_slot(layers.len(), 0))?,
            // 256 rows are about 20 s. Longer windows make room for more.
            act: Act::new(gpu, &cfg, int8.is_some(), 256, 256)?,
            gpu,
            ops,
            int8,
            matrices: super::xmx::Matrices::build(gpu, int8, &cfg),
            cfg,
            layers,
            positions: None,
            steps: Vec::new(),
            sub: None,
            tdt: None,
            readback: None,
        };
        inner.set_positions(reach as usize, sine)?;
        inner.steps = inner.bind()?;
        Ok(Self {
            inner: EncoderInner::Wgpu(Box::new(Mutex::new(inner))),
        })
    }

    /// Whether the GPU can run `attach_tdt`'s decoder.
    pub(crate) fn has_decoders() -> bool {
        #[cfg(all(target_pointer_width = "64", any(windows, unix)))]
        if super::is_cuda_active() {
            let gpu = super::cuda::CudaGpu::get();
            return gpu.is_ok_and(|gpu| gpu.supports_cooperative_launch());
        }
        true
    }

    pub(crate) fn attach_subsampling(&mut self, u: SubsamplingUpload) -> Result<(), String> {
        match &mut self.inner {
            #[cfg(all(target_pointer_width = "64", any(windows, unix)))]
            EncoderInner::Cuda(encoder) => encoder.attach(u),
            EncoderInner::Wgpu(inner) => {
                let inner = inner.get_mut();
                inner.sub = Some(Subsampler::new(inner.gpu, inner.cfg.d, u)?);
                Ok(())
            }
        }
    }

    pub(crate) fn attach_tdt(&mut self, u: TdtUpload) -> Result<(), String> {
        match &mut self.inner {
            #[cfg(all(target_pointer_width = "64", any(windows, unix)))]
            EncoderInner::Cuda(encoder) => encoder.attach_tdt(u),
            EncoderInner::Wgpu(inner) => {
                let inner = inner.get_mut();
                inner.tdt = Some(Decoder::new(inner.gpu, inner.cfg.d, u)?);
                Ok(())
            }
        }
    }

    pub(crate) fn has_wgpu_tdt(&self) -> bool {
        match &self.inner {
            EncoderInner::Wgpu(inner) => {
                let g = inner.lock();
                g.sub.is_some() && g.tdt.is_some()
            }
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            EncoderInner::Cuda(_) => false,
        }
    }

    pub(crate) fn has_wgpu_subsampling(&self) -> bool {
        match &self.inner {
            EncoderInner::Wgpu(inner) => inner.lock().sub.is_some(),
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            EncoderInner::Cuda(_) => false,
        }
    }

    pub(crate) fn wgpu_output_frames(&self, h: usize) -> Option<usize> {
        let EncoderInner::Wgpu(inner) = &self.inner else {
            return None;
        };
        let rows = |sub: &Subsampler| sub.rows(h);
        inner.lock().sub.as_ref().map(rows)
    }

    pub(crate) fn encode_features_wgpu(
        &self,
        features: &[f32],
        h: usize,
        mels: usize,
        sine: impl Fn(usize) -> Vec<f32>,
    ) -> Result<(Buf, usize), String> {
        let EncoderInner::Wgpu(inner) = &self.inner else {
            return Err("expected wgpu encoder".into());
        };
        inner.lock().encode_features(features, h, mels, sine)
    }

    pub(crate) fn encode_and_decode_tdt_wgpu<R>(
        &self,
        features: &[f32],
        h: usize,
        mels: usize,
        sine: impl Fn(usize) -> Vec<f32>,
        banned: &[usize],
        while_running: impl FnOnce() -> R,
    ) -> Result<(Tokens, R), String> {
        let EncoderInner::Wgpu(inner) = &self.inner else {
            return Err("expected wgpu encoder".into());
        };
        let mut inner = inner.lock();
        inner.decode_features(features, (h, mels), sine, banned, while_running)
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
        let t = inner.prepare(frames, sine)?;
        let queue = inner.gpu.queue();
        queue.write_buffer(&inner.act.a, 0, bytemuck::cast_slice(&x[..cells]));
        inner.run(t, |_, _, _| ())
    }
}

/// Makes each table of positions fail after its buffers are replaced, as when the
/// memory of the GPU is full.
#[cfg(test)]
pub(crate) static FAIL_TABLES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

impl Inner {
    fn prepare(&mut self, frames: usize, sine: impl Fn(usize) -> Vec<f32>) -> Result<u32, String> {
        let t = u32::try_from(frames).map_err(|_| format!("encoder has {frames} frames"))?;
        self.prepare_rows(t, t, 0, sine)
    }

    /// Pack clip rows without padding. Only the attention score matrix has a
    /// fixed stride, equal to the longest clip. Each 32-query tile starts at
    /// a clip-local multiple of 32 and never spans two recordings.
    fn prepare_batch(
        &mut self,
        lengths: &[u32],
        sine: impl Fn(usize) -> Vec<f32>,
    ) -> Result<u32, String> {
        let clips = ClipLayout::new(lengths)?;
        let total = clips.bounds.len() as u32;
        let longest = lengths.iter().copied().max().expect("positive total");
        clips.write_tiles(&mut self.params, S_REL, S_ATTN);
        self.prepare_rows(total, longest, clips.tiles.len() as u32 * 4, sine)?;
        self.gpu
            .queue()
            .write_buffer(&self.act.clips, 0, bytemuck::cast_slice(&clips.bounds));
        Ok(total)
    }

    fn prepare_rows(
        &mut self,
        t: u32,
        longest: u32,
        tiles: u32,
        sine: impl Fn(usize) -> Vec<f32>,
    ) -> Result<u32, String> {
        // Feature extraction or subsampling just used the CPU team.
        // Let idle workers park during the resident GPU pass.
        crate::cpu::team::rest();
        let frames = longest as usize;
        let had = self.positions.as_ref().map_or(0, |had| had.reach as usize);
        if had == 0 || frames > had + 1 {
            let reach = (frames - 1).max(self.cfg.min_reach as usize).max(2 * had);
            self.set_positions(reach, &sine(reach))?;
        }
        if t > self.act.rows {
            self.steps.clear();
            self.act = Act::new(
                self.gpu,
                &self.cfg,
                self.int8.is_some(),
                t,
                longest.max(self.act.score_cols),
            )?;
        } else if longest > self.act.score_cols {
            // The subsampler retains bindings to the input and QKV buffers.
            // Only replace scores when the row capacity stays unchanged.
            let cols = longest.next_power_of_two();
            let bytes = 4 * self.act.rows as usize * self.cfg.heads as usize * cols as usize;
            let scores = storage(self.gpu.device(), "trit-scores", bytes)?;
            self.steps.clear();
            self.act.scores = scores;
            self.act.score_cols = cols;
        }
        if self.steps.is_empty() {
            self.steps = self.bind()?;
        }
        self.set_rows(t, longest, tiles)?;
        Ok(t)
    }

    fn set_positions(&mut self, reach: usize, sine: &[f32]) -> Result<(), String> {
        // Computing the new sine table can wake the team again.
        crate::cpu::team::rest();
        self.positions = None;
        self.steps.clear();
        self.positions = Some(self.positions(reach, sine)?);
        Ok(())
    }

    fn positions(&mut self, reach: usize, sine: &[f32]) -> Result<Positions, String> {
        let (d, heads) = (self.cfg.d, self.cfg.heads);
        let rows = 2 * reach + 1;
        let values = rows * d as usize;
        let limit = self.limit() as usize;
        let ternary = |layer: &Block| layer.rel_k.kind() == MatKind::Ternary;
        if sine.len() < values || (rows > limit && self.layers.iter().any(ternary)) {
            return Err(format!("no table of positions with {rows} rows"));
        }
        let gpu = self.gpu;
        let floats = |label| storage(gpu.device(), label, 4 * values);
        let input = floats("trit-sine")?;
        let projected = floats("trit-projected")?;
        let quantized = floats("trit-quantized-sine")?;
        let rows = rows as u32;
        self.params.set(S_HEADS, [rows, heads, d / heads, 0]);
        let mut keys = Vec::with_capacity(self.layers.len());
        let mut steps = Vec::with_capacity(2 * self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            let (mat, slot) = (&layer.rel_k, mat_slot(i, MATS));
            self.params.set(slot, [rows, mat.n, mat.k, mat.flags()]);
            let at = |slot| (&self.params.buffer, slot);
            let quantized = Quantized {
                ternary: Some(&quantized),
                ..Quantized::default()
            };
            let of_layer = floats("trit-positions")?;
            let split = [&projected, &of_layer];
            steps.extend([
                Step::Product(
                    Product::new(gpu, mat, (&input, &projected), at(slot), quantized)?,
                    1,
                ),
                (self.ops.split_heads).step(gpu, split, at(S_HEADS), Groups::Values(d)),
            ]);
            keys.push(of_layer);
        }
        #[cfg(test)]
        if FAIL_TABLES.load(std::sync::atomic::Ordering::SeqCst) {
            return Err("a failure for a test".into());
        }
        let queue = gpu.queue();
        let scopes = super::push_scopes(gpu.device());
        queue.write_buffer(&input, 0, bytemuck::cast_slice(&sine[..values]));
        self.params.write(queue);
        let mut encoder = gpu.device().create_command_encoder(&Default::default());
        {
            let pass = &mut encoder.begin_compute_pass(&Default::default());
            ops::run(&steps, pass, rows, &mut Marks::none());
        }
        self.gpu.flush_uploads();
        queue.submit([encoder.finish()]);
        // The queue runs this before the next window. A bad shader fails here.
        gpu.instance().poll_all(true);
        super::pop_scopes(scopes)?;
        let reach = reach as u32;
        Ok(Positions { reach, keys })
    }

    fn limit(&self) -> u32 {
        let limits = self.gpu.device().limits();
        limits.max_compute_workgroups_per_dimension
    }

    /// Both down projections have a private input. Fuse only when every
    /// row count covered by this binding fits the INT8 path. A dense fallback
    /// would need a separate SiLU dispatch before reading the hidden buffer.
    fn fuse_silu(&self, mat: &Mat) -> bool {
        let limit = self.limit();
        self.matrices.is_some()
            && self.act.int8.is_some()
            && self.int8.is_some_and(|ops| ops.takes(mat))
            && self.act.rows.div_ceil(32).max(mat.n.div_ceil(32)) <= limit
            && self
                .act
                .rows
                .checked_mul(mat.k >> 5)
                .is_some_and(|g| g.div_ceil(16) <= limit)
    }

    /// The constants for `t` rows.
    fn set_rows(&mut self, t: u32, longest: u32, tiles: u32) -> Result<(), String> {
        let Cfg { d, f, heads, .. } = self.cfg;
        let groups = [
            heads.saturating_mul(t),
            f.max(3 * d).div_ceil(super::TILE),
            t.saturating_mul(f.max(d)).div_ceil(LANE),
        ];
        if groups.iter().any(|groups| *groups > self.limit()) {
            return Err(format!(
                "encoder dispatch for {t} frames exceeds the GPU workgroup limit"
            ));
        }
        let hd = d / heads;
        let reach = self.positions.as_ref().map_or(0, |had| had.reach);
        let scale = (1.0 / (hd as f32).sqrt()).to_bits();
        // Reuse the same pipeline and bindings across calls. For batches,
        // flatten head and query-tile into y and look up the first query on
        // the GPU. Restore ordinary grids on the next single recording.
        let stride = if tiles == 0 { 0 } else { longest };
        for step in &mut self.steps {
            if let Step::Run { name, groups, .. } = step {
                *groups = match (*name, tiles) {
                    ("rel_pos_scores", 0) => Groups::Square(64, 32, heads),
                    ("attn_weighted_sum", 0) => Groups::Columns(hd.div_ceil(64), 32, heads),
                    ("rel_pos_scores", _) => Groups::Fixed(longest.div_ceil(64), tiles * heads),
                    ("attn_weighted_sum", _) => Groups::Fixed(hd.div_ceil(64), tiles * heads),
                    _ => continue,
                };
            }
        }
        for (i, layer) in self.layers.iter().enumerate() {
            for (which, mat) in layer.mats.iter().enumerate() {
                let mut flags = mat.flags();
                if matches!(which, 1 | 7) && self.fuse_silu(mat) {
                    flags |= 256;
                }
                self.params
                    .set(mat_slot(i, which), [t, mat.n, mat.k, flags]);
            }
        }
        let (cfg, p) = (&self.cfg, &mut self.params);
        p.set(S_LN, [t, d, cfg.norm_eps.to_bits(), 0]);
        p.set(S_SILU_F, [t * f, 0, 0, 0]);
        p.set(S_HALF, [t, d, cfg.norm_eps.to_bits(), cfg.ff_w1.to_bits()]);
        p.set(S_ONE, [t, d, cfg.norm_eps.to_bits(), cfg.conv_w1.to_bits()]);
        p.set(S_REL, [t, hd, heads, reach, scale, stride, 0, 0]);
        p.set(
            S_SOFTMAX,
            [heads * t, longest, if tiles == 0 { 0 } else { t }, 0],
        );
        p.set(S_ATTN, [t, hd, heads, stride]);
        p.set(S_GLU, [t, d, 0, 0]);
        p.set(S_DW, [t, d, cfg.kernel, stride]);
        p.set(S_SCALE, [t * d, cfg.input_scale.to_bits(), 0, 0]);
        p.write(self.gpu.queue());
        Ok(())
    }

    /// The conformer blocks, in the order of `Block::forward`.
    fn bind(&self) -> Result<Vec<Step>, String> {
        let (gpu, ops, act) = (self.gpu, self.ops, &self.act);
        let Cfg { d, f, heads, .. } = self.cfg;
        let positions = self.positions.as_ref().ok_or("no positions")?;
        let run = |op: &Op, buffers: &[&wgpu::Buffer], slot, groups| {
            let at = (&self.params.buffer, slot);
            op.step(gpu, buffers.iter().copied(), at, groups)
        };
        let (narrow, wide) = (Groups::Values(d), Groups::Values(f));
        let mut steps = Vec::new();
        if self.cfg.input_scale != 1.0 {
            steps.push(run(&ops.scale, &[&act.a], S_SCALE, narrow));
        }
        for (i, layer) in self.layers.iter().enumerate() {
            // The rows between the layers, and the input of the next product.
            let (x, normed) = match i.is_multiple_of(2) {
                true => (&act.a, &act.b),
                false => (&act.b, &act.a),
            };
            // Each branch writes into the normalization destination. The
            // fused step adds it to x before reusing it for the next input.
            let norm = |which: usize, slot| {
                let [w, b] = &layer.norms[which];
                let op = if slot == S_LN {
                    &ops.norm
                } else {
                    &ops.residual_norm
                };
                run(op, &[x, w, b, normed], slot, Groups::Times(1, 1))
            };
            let product = |which: usize, x, y| {
                let quantized = Quantized {
                    int8: self.int8.zip(act.int8.as_ref()),
                    ready: false,
                    ternary: Some(&act.quantized),
                };
                let at = (&self.params.buffer, mat_slot(i, which));
                let mat = &layer.mats[which];
                let mut product = Product::new(gpu, mat, (x, y), at, quantized)?;
                if let Some(matrices) = &self.matrices {
                    product.use_matrices(matrices, mat, which);
                }
                Ok::<_, String>(Step::Product(product, 1))
            };
            let scores = [
                &act.qkv,
                &positions.keys[i],
                &layer.bias_u,
                &layer.bias_v,
                &act.scores,
            ];
            // Attention is done. The 2d-wide projection fits in QKV and
            // consumes normed before GLU overwrites it. Depthwise writes
            // context before the next projection writes normed again.
            let (conv_wide, gated, activated) = (&act.qkv, normed, &act.context);
            let depthwise = [
                gated,
                &layer.taps,
                &layer.bn_scale,
                &layer.bn_shift,
                activated,
                &act.clips,
            ];
            let values = [&act.scores, &act.qkv, &act.context];
            let by_head = Groups::Columns((d / heads).div_ceil(64), 32, heads);
            steps.extend([norm(0, S_LN), product(0, normed, &act.hidden)?]);
            if !self.fuse_silu(&layer.mats[1]) {
                steps.push(run(&ops.silu, &[&act.hidden], S_SILU_F, wide));
            }
            steps.extend([
                product(1, &act.hidden, normed)?,
                norm(1, S_HALF),
                product(2, normed, &act.qkv)?,
                run(&ops.scores, &scores, S_REL, Groups::Square(64, 32, heads)),
                run(
                    &ops.softmax,
                    &[&act.scores, &act.clips],
                    S_SOFTMAX,
                    Groups::Times(heads, 1),
                ),
                run(&ops.attention, &values, S_ATTN, by_head),
                product(3, &act.context, normed)?,
                norm(2, S_ONE),
                product(4, normed, conv_wide)?,
                run(&ops.glu, &[conv_wide, gated], S_GLU, narrow),
                run(&ops.depthwise, &depthwise, S_DW, narrow),
                product(5, activated, normed)?,
                norm(3, S_ONE),
                product(6, normed, &act.hidden)?,
            ]);
            if !self.fuse_silu(&layer.mats[7]) {
                steps.push(run(&ops.silu, &[&act.hidden], S_SILU_F, wide));
            }
            steps.extend([product(7, &act.hidden, normed)?, norm(4, S_HALF)]);
        }
        Ok(steps)
    }

    /// The buffer with the rows after the last layer.
    fn output(&self) -> &wgpu::Buffer {
        match self.layers.len().is_multiple_of(2) {
            true => &self.act.a,
            false => &self.act.b,
        }
    }

    /// Runs `before` and then the layers over `t` rows, and reads the output.
    fn run(
        &mut self,
        t: u32,
        before: impl FnOnce(&Self, &mut wgpu::ComputePass<'_>, &mut Marks<'_>),
    ) -> Result<Buf, String> {
        let gpu = self.gpu;
        let (device, cells) = (gpu.device(), t as usize * self.cfg.d as usize);
        let bytes = 4 * cells as u64;
        let had = self.readback.take().filter(|had| had.size() >= bytes);
        let read = had.unwrap_or_else(|| readback(device, bytes.next_power_of_two()));
        let scopes = super::push_scopes(device);
        let mut encoder = device.create_command_encoder(&Default::default());
        let stamps = Stamps::new(device, gpu.timestamps());
        let mut marks = stamps.marks();
        {
            let pass = &mut encoder.begin_compute_pass(&Default::default());
            before(self, pass, &mut marks);
            ops::run(&self.steps, pass, t, &mut marks);
            marks.at(pass, "end");
        }
        encoder.copy_buffer_to_buffer(self.output(), 0, &read, 0, bytes);
        stamps.submit(device, gpu.queue(), encoder, &marks.into_names());
        let out = read_buf(&read, bytes, cells);
        super::pop_scopes(scopes)?;
        // After an error the map of the buffer can still be pending, and a
        // second one fails. The next window makes a new buffer.
        self.readback = out.is_ok().then_some(read);
        out
    }

    /// Gets ready for `frames` frames of `features`, and gives their rows.
    fn prepare_features(
        &mut self,
        features: &[f32],
        frames: usize,
        mels: usize,
        sine: impl Fn(usize) -> Vec<f32>,
    ) -> Result<u32, String> {
        let sub = self.sub.as_ref().ok_or("the subsampler is on the CPU")?;
        if !sub.takes(features, frames, mels) || u32::try_from(features.len()).is_err() {
            return Err("the features are not whole frames of this model".into());
        }
        let rows = sub.rows(frames);
        if rows == 0 {
            return Ok(0);
        }
        let t = self.prepare(rows, sine)?;
        let input = (&self.act.a, self.act.rows);
        let sub = self.sub.as_mut().expect("checked above");
        sub.prepare(self.gpu, features, t, input)?;
        Ok(t)
    }

    fn encode_features(
        &mut self,
        features: &[f32],
        frames: usize,
        mels: usize,
        sine: impl Fn(usize) -> Vec<f32>,
    ) -> Result<(Buf, usize), String> {
        let t = self.prepare_features(features, frames, mels, sine)?;
        if t == 0 {
            return Ok((Buf::scratch(0), 0));
        }
        let out = self.run(t, |inner, pass, marks| {
            let sub = inner.sub.as_ref().expect("prepared");
            sub.record(pass, frames as u32, t, marks);
        })?;
        Ok((out, t as usize))
    }

    /// The tokens of `features` and their rows, and what `while_running` gives
    /// while the GPU works.
    fn decode_features<R>(
        &mut self,
        features: &[f32],
        (frames, mels): (usize, usize),
        sine: impl Fn(usize) -> Vec<f32>,
        banned: &[usize],
        while_running: impl FnOnce() -> R,
    ) -> Result<(Tokens, R), String> {
        let t = self.prepare_features(features, frames, mels, sine)?;
        if t == 0 {
            return Ok((Tokens::default(), while_running()));
        }
        let gpu = self.gpu;
        let rows = (&self.output().clone(), self.act.rows);
        let tdt = self.tdt.as_mut().ok_or("the decoder is on the CPU")?;
        tdt.prepare(gpu, rows, t, banned)?;
        let (first, next, most) = tdt.plan(t);
        let (device, queue) = (gpu.device(), gpu.queue());

        let scopes = super::push_scopes(device);
        let mut encoder = device.create_command_encoder(&Default::default());
        let stamps = Stamps::new(device, gpu.timestamps());
        let mut marks = stamps.marks();
        {
            let pass = &mut encoder.begin_compute_pass(&Default::default());
            let sub = self.sub.as_ref().expect("prepared");
            sub.record(pass, frames as u32, t, &mut marks);
            ops::run(&self.steps, pass, t, &mut marks);
        }
        tdt.record(&mut encoder, Some(t), first, &mut marks);
        stamps.submit(device, queue, encoder, &marks.into_names());
        // `while_running` waits for the team of the CPU. A load can have it, and
        // its tasks wait for the lock of these scopes to upload weights.
        super::pop_scopes(scopes)?;
        let while_running = while_running();
        // The callback may have used the team for the next window.
        crate::cpu::team::rest();
        let scopes = super::push_scopes(device);
        let mut tokens = tdt.read(gpu)?;
        super::pop_scopes(scopes)?;
        let mut done = first;
        loop {
            if let Some(tokens) = tokens {
                return Ok((tokens, while_running));
            }
            if done >= most {
                return Err("Parakeet's decoder did not end".into());
            }
            let scopes = super::push_scopes(device);
            let mut encoder = device.create_command_encoder(&Default::default());
            tdt.record(&mut encoder, None, next, &mut Marks::none());
            self.gpu.flush_uploads();
            queue.submit([encoder.finish()]);
            tokens = tdt.read(gpu)?;
            super::pop_scopes(scopes)?;
            done += next;
        }
    }
}

/// Each attention workgroup gets its query range from uniform memory.
/// This lets whole groups skip out-of-clip keys before the first barrier.
struct ClipLayout {
    bounds: Vec<[u32; 2]>,
    tiles: Vec<u32>,
}

impl ClipLayout {
    fn new(lengths: &[u32]) -> Result<Self, String> {
        let total = lengths.iter().try_fold(0u32, |sum, &n| sum.checked_add(n));
        let total = total.ok_or("encoder batch length overflow")?;
        if total == 0 || total as usize > MAX_BATCH_ROWS || lengths.contains(&0) {
            return Err("encoder batch needs nonempty clips and at most 3072 rows".into());
        }
        let mut bounds = Vec::with_capacity(total as usize);
        let mut tiles = Vec::new();
        let mut start = 0;
        for &len in lengths {
            let end = start + len;
            bounds.resize(end as usize, [start, end]);
            // Two 12-bit endpoints plus the clip-local tile index.
            for query in (start..end).step_by(128) {
                tiles.push(start | ((end - 1) << 12) | (((query - start) / 128) << 24));
            }
            start = end;
        }
        // The larger header uses eight words of a 256-byte uniform slot.
        if tiles.len() > MAX_BATCH_TILES {
            return Err("too many query tiles for encoder batch".into());
        }
        Ok(Self { bounds, tiles })
    }

    fn write_tiles(&self, params: &mut Params, scores: usize, values: usize) {
        for (i, &tile) in self.tiles.iter().enumerate() {
            params.set_after(scores, 8 + i, [tile]);
            params.set_after(values, 4 + i, [tile]);
        }
    }
}

fn mat_slot(layer: usize, which: usize) -> usize {
    S_BASE + layer * (MATS + 1) + which
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ragged_tiles_start_at_clip_boundaries() {
        let clips = ClipLayout::new(&[3, 65, 1]).unwrap();
        assert_eq!(
            clips
                .tiles
                .iter()
                .map(|v| (v & 4095) + (v >> 24) * 128)
                .collect::<Vec<_>>(),
            [0, 3, 68]
        );
        assert_eq!(clips.bounds[2], [0, 3]);
        assert_eq!(clips.bounds[3], [3, 68]);
        assert_eq!(clips.bounds[68], [68, 69]);
        let full = ClipLayout::new(&[2944, 128]).unwrap();
        assert_eq!(full.tiles[22] >> 24, 22);
        assert_eq!(full.tiles.last(), Some(&(2944 | (3071 << 12))));
        assert!(ClipLayout::new(&[]).is_err());
        assert!(ClipLayout::new(&[1, 0]).is_err());
        assert!(ClipLayout::new(&[3072, 1]).is_err());
        assert!(ClipLayout::new(&[u32::MAX, 1]).is_err());
        assert!(ClipLayout::new(&[1; 57]).is_err());
    }

    #[test]
    fn ragged_attention_and_convolution_do_not_mix_recordings() {
        let _guard = crate::gpu::test_lock();
        let Some(gpu) = crate::gpu::test_gpu(false) else {
            return;
        };
        let (device, queue) = (gpu.device(), gpu.queue());
        let ops = gpu.encoder_ops().unwrap();
        // Odd clip boundaries, two key tiles, three query tiles in the
        // middle recording, and a one-frame recording at the end.
        let layout = ClipLayout::new(&[3, 65, 1]).unwrap();
        let tiles = layout.tiles.len() as u32 * 4;
        let clips = gpu
            .upload("batch-test", bytemuck::cast_slice(&layout.bounds))
            .unwrap();
        let upload = |data: &[f32]| {
            let buffer = storage(device, "batch-test", 4 * data.len()).unwrap();
            queue.write_buffer(&buffer, 0, bytemuck::cast_slice(data));
            buffer
        };
        let mut data = Vec::new();
        for (i, row) in layout.bounds.iter().enumerate() {
            // Equal logits give the clip-local mean on each channel.
            let v = (i as u32 - row[0]) as f32 + 1.0;
            data.extend([0.0, 0.0, 0.0, 0.0, v, v * 0.5]);
        }
        let packed = upload(&data);
        let rel = upload(&[0.0; 2 * 129]);
        let bias = upload(&[0.0; 2]);
        let taps = upload(&[1.0; 6]);
        let scale = upload(&[1.0; 2]);
        // Stale padding must never contribute to a shorter clip.
        let scores = upload(&[100.0; 2 * 69 * 65]);
        let context = upload(&[0.0; 2 * 69]);
        let out = upload(&[0.0; 2 * 69]);
        let mut params = Params::new(gpu, 4).unwrap();
        params.set(0, [69, 1, 2, 64, 1f32.to_bits(), 65, 0, 0]);
        params.set(1, [138, 65, 69, 0]);
        params.set(2, [69, 1, 2, 65]);
        params.set(3, [69, 2, 3, 65]);
        layout.write_tiles(&mut params, 0, 2);
        params.write(queue);
        let at = |slot| (&params.buffer, slot);
        let steps = [
            ops.scores.step(
                gpu,
                [&packed, &rel, &bias, &bias, &scores],
                at(0),
                Groups::Fixed(2, 2 * tiles),
            ),
            ops.softmax
                .step(gpu, [&scores, &clips], at(1), Groups::Times(2, 1)),
            ops.attention.step(
                gpu,
                [&scores, &packed, &context],
                at(2),
                Groups::Fixed(1, 2 * tiles),
            ),
            ops.depthwise.step(
                gpu,
                [&context, &taps, &scale, &bias, &out, &clips],
                at(3),
                Groups::Values(2),
            ),
        ];
        let mut commands = device.create_command_encoder(&Default::default());
        {
            let pass = &mut commands.begin_compute_pass(&Default::default());
            ops::run(&steps, pass, 69, &mut Marks::none());
        }
        let read = readback(device, 4 * 138);
        commands.copy_buffer_to_buffer(&out, 0, &read, 0, 4 * 138);
        gpu.flush_uploads();
        queue.submit([commands.finish()]);
        let got = read_buf(&read, 4 * 138, 138).unwrap();
        for (i, &[start, end, ..]) in layout.bounds.iter().enumerate() {
            let neighbors = 1 + u32::from(i as u32 > start) + u32::from(i as u32 + 1 < end);
            let mean = (end - start + 1) as f32 * 0.5;
            for channel in 0..2 {
                let v = mean * neighbors as f32 / (channel + 1) as f32;
                let expected = v / (1.0 + (-v).exp());
                assert!(
                    (got[2 * i + channel] - expected).abs() < 1e-4,
                    "frame {i}, channel {channel}"
                );
            }
        }
    }

    #[test]
    fn packed_attention_matches_cpu_with_partial_heads() {
        let _guard = crate::gpu::test_lock();
        let Some(gpu) = crate::gpu::test_gpu(false) else {
            return;
        };
        let (device, queue) = (gpu.device(), gpu.queue());
        let ops = gpu.encoder_ops().unwrap();
        // Two heads, five channels each. Use integer data for exact comparisons
        // and feed raw scores directly to the weighted sum to exercise both offsets.
        let data: Vec<_> = (0..90).map(|i| (i % 13) as f32 - 6.0).collect();
        let upload = |x: &[f32]| {
            let buffer = storage(device, "packed-test", 4 * x.len()).unwrap();
            queue.write_buffer(&buffer, 0, bytemuck::cast_slice(x));
            buffer
        };
        let packed = upload(&data);
        let rel = upload(&[0.0; 50]);
        let bias = upload(&[0.0; 10]);
        let scores = upload(&[0.0; 18]);
        let out = upload(&[0.0; 30]);
        let mut params = Params::new(gpu, 2).unwrap();
        params.set(0, [3, 5, 2, 2, 1f32.to_bits(), 0, 0, 0]);
        params.set(1, [3, 5, 2, 0]);
        params.write(queue);
        let steps = [
            ops.scores.step(
                gpu,
                [&packed, &rel, &bias, &bias, &scores],
                (&params.buffer, 0),
                Groups::Square(64, 32, 2),
            ),
            ops.attention.step(
                gpu,
                [&scores, &packed, &out],
                (&params.buffer, 1),
                Groups::Columns(1, 32, 2),
            ),
        ];
        let mut commands = device.create_command_encoder(&Default::default());
        {
            let pass = &mut commands.begin_compute_pass(&Default::default());
            ops::run(&steps, pass, 3, &mut Marks::none());
        }
        let read = readback(device, 120);
        commands.copy_buffer_to_buffer(&out, 0, &read, 0, 120);
        gpu.flush_uploads();
        queue.submit([commands.finish()]);
        let got = read_buf(&read, 120, 30).unwrap();
        for (i, &actual) in got.iter().enumerate() {
            let head = i % 10 / 5 * 5;
            let mut expected = 0.0;
            for j in 0..3 {
                let dot = (head..head + 5)
                    .map(|c| data[i / 10 * 30 + c] * data[j * 30 + 10 + c])
                    .sum::<f32>();
                expected += dot * data[j * 30 + 20 + i % 10];
            }
            assert_eq!(actual, expected, "attention output {i}");
        }
    }

    #[test]
    fn row_reductions_match_cpu_across_workgroup_lanes() {
        let _guard = crate::gpu::test_lock();
        let Some(gpu) = crate::gpu::test_gpu(false) else {
            return;
        };
        let (device, queue) = (gpu.device(), gpu.queue());
        let ops = gpu.encoder_ops().unwrap();
        let cols = 513;
        let rows = 8;
        let epsilon = 1e-5_f32;
        let values: Vec<f32> = (0..rows * cols)
            .map(|index| (index % 53) as f32 * 0.125 - 2.0 + (index / cols) as f32)
            .collect();
        let upload = |data: &[f32]| {
            let buffer = storage(device, "reduction-test", 4 * data.len()).unwrap();
            queue.write_buffer(&buffer, 0, bytemuck::cast_slice(data));
            buffer
        };
        let input = upload(&values);
        let weight = upload(&vec![1.0; cols]);
        let bias = upload(&vec![0.0; cols]);
        let softmax = upload(&values);
        let norm = upload(&vec![0.0; values.len()]);
        let cells = values.len();
        let bytes = cells as u64 * 4;
        let residual = upload(&values.iter().map(|x| x * 0.5).collect::<Vec<_>>());
        let branch = upload(&values);
        let mut params = Params::new(gpu, 3).unwrap();
        params.set(0, [rows as u32, cols as u32, epsilon.to_bits(), 0]);
        params.set(1, [rows as u32, cols as u32, 0, 0]);
        params.set(
            2,
            [
                rows as u32,
                cols as u32,
                epsilon.to_bits(),
                0.5f32.to_bits(),
            ],
        );
        params.write(queue);
        let buffers = [&input, &weight, &bias, &norm];
        let each = Groups::Times(1, 1);
        let steps = [
            ops.norm.step(gpu, buffers, (&params.buffer, 0), each),
            ops.softmax
                .step(gpu, [&softmax, &bias], (&params.buffer, 1), each),
            ops.residual_norm.step(
                gpu,
                [&residual, &weight, &bias, &branch],
                (&params.buffer, 2),
                each,
            ),
        ];
        let mut commands = device.create_command_encoder(&Default::default());
        {
            let pass = &mut commands.begin_compute_pass(&Default::default());
            ops::run(&steps, pass, rows as u32, &mut Marks::none());
        }
        let (norm_read, softmax_read) = (readback(device, bytes), readback(device, bytes));
        let residual_read = readback(device, bytes);
        let branch_read = readback(device, bytes);
        commands.copy_buffer_to_buffer(&residual, 0, &residual_read, 0, bytes);
        commands.copy_buffer_to_buffer(&branch, 0, &branch_read, 0, bytes);
        commands.copy_buffer_to_buffer(&norm, 0, &norm_read, 0, bytes);
        commands.copy_buffer_to_buffer(&softmax, 0, &softmax_read, 0, bytes);
        gpu.flush_uploads();
        queue.submit([commands.finish()]);
        let updated = read_buf(&residual_read, bytes, cells).unwrap();
        let fused = read_buf(&branch_read, bytes, cells).unwrap();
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
                assert_eq!(updated[index], *value);
                assert!(
                    (fused[index] - want_norm).abs() < 1e-5,
                    "fused norm at {index}"
                );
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
