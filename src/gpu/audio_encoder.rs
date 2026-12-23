//! The full Whisper / Distil-Whisper / Breeze-ASR / Voxtral / MOSS audio encoder
//! on the GPU (`conv1 + GELU + conv2 + GELU + embed_positions + L pre-norm
//! self-attention/FFN layers + final norm`). Runs in one command buffer and one
//! queue submission from raw mel `[2 * positions, mels]` to `[positions, d]`.
//!
//! `flash_attn.wgsl` uses 16,384 bytes of workgroup shared memory
//! (the WebGPU minimum) and uniform barriers; `conv_columns.wgsl`,
//! `layer_norm.wgsl`, and `residual_scale.wgsl` compile directly across backends,
//! while `gelu_exact.wgsl` comes from the adapter-gated `Gpu::gelu_pipeline()`.

use super::encoder::{
    dispatch_elem, dispatch_ln, layout, make_group, put, read_stamps, report_times, storage,
    uniform, Marks, Mat, MatKind, Quad, ScaleParams, SlotKind, Stamps, LANE, STAMPS, STRIDE,
};
use super::int8_dot;
use super::wgpu_imp::WgpuGpu;
use super::{pipeline, read_buf, Gpu};
use crate::models::parts::audio_encoder::Encoded;
use crate::models::parts::silence::{Counts, Thinned};
use parking_lot::Mutex;

const HEAD_DIM: u32 = 64;
const FLASH_BR: u32 = 256;
const FLASH_SHARED_BYTES: u64 = 16384;
const MAX_CROSS_KV_FAILURES: u32 = super::MAX_FAILURES;

const S_CONV1_COLS: usize = 0;
const S_CONV1_GEMM: usize = 1;
const S_CONV1_GELU: usize = 2;
const S_CONV2_COLS: usize = 3;
const S_CONV2_GEMM: usize = 4;
const S_CONV2_GELU: usize = 5;
const S_RES: usize = 6;
const S_FLASH: usize = 7;
const S_GELU: usize = 8;
const S_PLACE: usize = 9;
/// From here on, the first value of each slot is the rows of the layers.
const S_LN_FINAL: usize = 10;
const S_BASE: usize = 11;
const LAYER_SLOTS: usize = 6;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ConvColumnsParams {
    frames: u32,
    channels: u32,
    out_frames: u32,
    stride: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FlashAttnParams {
    t: u32,
    d: u32,
    heads: u32,
    scale: f32,
    counts: CountParams,
}

/// `Counts` as the shaders read them; all zero without them.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct CountParams {
    first: u32,
    end: u32,
    log: f32,
    _pad: u32,
}

impl From<Option<Counts>> for CountParams {
    fn from(counts: Option<Counts>) -> Self {
        counts.map_or_else(Self::default, |counts| Self {
            first: counts.first as u32,
            end: counts.end as u32,
            log: counts.log,
            _pad: 0,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GeluParams {
    n: u32,
    stride: u32,
    zero: u32,
    _pad: u32,
}

/// Dimensions of one Whisper-style audio encoder.
pub(crate) struct Cfg {
    pub mels: u32,
    pub d: u32,
    pub heads: u32,
    pub ffn: u32,
    pub positions: u32,
    /// 1 of this many positions of silence runs, 1 for all (`parts/silence.rs`).
    pub keep: u32,
}

/// Weights and layer norms of one encoder layer. Matrix buffers are borrowed via [`Mat`].
pub(crate) struct LayerUpload<'a> {
    /// `(weight, bias, eps)` for `norm_attn`.
    pub norm_attn: (&'a [f32], &'a [f32], f32),
    /// `(weight, bias, eps)` for `norm_ffn`.
    pub norm_ffn: (&'a [f32], &'a [f32], f32),
    pub qkv: Mat,
    pub out: Mat,
    pub fc1: Mat,
    pub fc2: Mat,
}

pub(crate) struct OpPipes {
    conv_cols: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    place: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    ln: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    residual: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
    flash: (wgpu::BindGroupLayout, wgpu::ComputePipeline),
}

impl OpPipes {
    pub(super) fn build(gpu: &WgpuGpu) -> Result<Self, String> {
        use SlotKind::{Read as R, Uniform as U, Write as W};
        let device = gpu.device();
        let op = |kinds: &[SlotKind], src: &str, entry: &str, llabel: &str, plabel: &str| {
            let l = layout(device, kinds, llabel);
            let p = pipeline(device, &l, src, entry, plabel)?;
            Ok::<_, String>((l, p))
        };
        Ok(Self {
            conv_cols: op(
                &[R, W, U],
                include_str!("shaders/encoder/conv_columns.wgsl"),
                "conv_columns",
                "trit-ae-conv-cols",
                "ae-conv-cols",
            )?,
            place: op(
                &[R, R, R, W, U],
                include_str!("shaders/encoder/place_rows.wgsl"),
                "place_rows",
                "trit-ae-place",
                "ae-place-rows",
            )?,
            ln: gpu.shared_ln()?.clone(),
            residual: gpu.shared_res()?.clone(),
            flash: op(
                &[R, W, U],
                include_str!("shaders/encoder/flash_attn.wgsl"),
                "flash_attn",
                "trit-ae-flash",
                "ae-flash-attn",
            )?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn bind_gemm(
    gpu: &WgpuGpu,
    mat: &Mat,
    sel: SelectedGemm,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    params: &wgpu::Buffer,
    slot: usize,
    label_prefix: &str,
    dot: Option<Dot<'_>>,
) -> GemmBind {
    let dummy = gpu.dummy();
    let bias = mat.bias().unwrap_or(dummy);
    let group = match mat.kind() {
        MatKind::Int8 => make_group(
            gpu.device(),
            gpu.ternary_layout(),
            &format!("{label_prefix}-int8"),
            &[
                storage(0, x),
                storage(1, mat.weight()),
                storage(2, mat.scales().unwrap_or(dummy)),
                storage(3, y),
                storage(4, bias),
                uniform(5, params, slot),
            ],
        ),
        MatKind::F32 | MatKind::F16 | MatKind::Ternary => make_group(
            gpu.device(),
            gpu.gemm_layout(),
            &format!("{label_prefix}-gemm"),
            &[
                storage(0, x),
                storage(1, mat.weight()),
                storage(2, y),
                storage(3, bias),
                uniform(4, params, slot),
            ],
        ),
    };
    let dot = dot.filter(|dot| dot.ops.takes(mat)).map(|dot| {
        let at = (params, slot);
        let product = int8_dot::Product::new(gpu, dot.ops, mat, dot.input, (x, y), at, dot.new_x);
        (dot.ops, product)
    });
    GemmBind {
        pipe: sel.pipe,
        group,
        groups_x: sel.groups_x,
        tile_m: sel.tile_m,
        dot,
    }
}

/// What a product needs to run with int8 activations.
#[derive(Clone, Copy)]
struct Dot<'a> {
    ops: &'static int8_dot::Ops,
    input: &'a int8_dot::Input,
    /// False when the product before it had the same activations.
    new_x: bool,
}

struct SelectedGemm {
    pipe: wgpu::ComputePipeline,
    groups_x: u32,
    tile_m: u32,
}

fn select_gemm(
    gpu: &WgpuGpu,
    mat: &Mat,
    rows: u32,
    limit: u32,
    who: &str,
) -> Result<SelectedGemm, String> {
    let k_vec4 = mat.k().is_multiple_of(4);
    let (pipe, (tile_m, tile_n)) = match mat.kind() {
        MatKind::F32 => match gpu.gemm_f32_vec4_pipeline() {
            Some(pipe) if k_vec4 => (pipe.clone(), super::VEC4_TILE),
            _ => {
                let (pipe, tile) = gpu.gemm_f32_entry()?;
                (pipe.clone(), *tile)
            }
        },
        MatKind::F16 => match gpu.gemm_f16_vec4_pipeline() {
            Some(pipe) if k_vec4 => (pipe.clone(), super::VEC4_TILE),
            _ => {
                let (pipe, tile) = gpu.gemm_f16_entry()?;
                (pipe.clone(), *tile)
            }
        },
        MatKind::Int8 => {
            let pipe = gpu.int8_tiled_pipeline().ok_or_else(|| {
                format!("audio encoder {who}: GPU int8 tiled pipeline is unavailable")
            })?;
            if !mat.k().is_multiple_of(32) || mat.scales().is_none() {
                return Err(format!(
                    "audio encoder {who} int8 weight {}x{} does not match int8 layout",
                    mat.n(),
                    mat.k()
                ));
            }
            (pipe.clone(), super::VEC4_TILE)
        }
        MatKind::Ternary => {
            return Err(format!(
                "audio encoder {who} does not support ternary weights"
            ));
        }
    };
    let gx = mat.n().div_ceil(tile_n);
    let gy = rows.div_ceil(tile_m);
    if gx > limit || gy > limit {
        return Err(format!(
            "audio encoder {who} gemm dispatch {gx}x{gy} exceeds GPU workgroup limit {limit}"
        ));
    }
    Ok(SelectedGemm {
        pipe,
        groups_x: gx,
        tile_m,
    })
}

struct GemmBind {
    pipe: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    groups_x: u32,
    /// Rows of one workgroup.
    tile_m: u32,
    /// The same product with int8 activations.
    dot: Option<(&'static int8_dot::Ops, int8_dot::Product)>,
}

impl GemmBind {
    fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, rows: u32) {
        if let Some((ops, product)) = &self.dot {
            product.dispatch(ops, pass, rows);
            return;
        }
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(self.groups_x, rows.div_ceil(self.tile_m), 1);
    }
}

struct LayerBind {
    ln_attn: wgpu::BindGroup,
    qkv: GemmBind,
    out: GemmBind,
    ln_ffn: wgpu::BindGroup,
    fc1: GemmBind,
    fc2: GemmBind,
}

struct CrossKv {
    /// Of all layers, for a window that runs whole.
    total_bytes: u64,
    params: wgpu::Buffer,
    params_cpu: Vec<u8>,
    layers: Vec<GemmBind>,
    staging: Option<wgpu::Buffer>,
}

/// What the buffers and constants of one window are set for.
#[derive(Clone, Copy, PartialEq)]
struct Window {
    /// Feature frames of the convolutions, and rows of the layers.
    frames: u32,
    t: u32,
    counts: Option<Counts>,
}

/// Workgroups of 256 for `elems` values, over two dimensions.
fn grid_2d(elems: u32, limit: u32) -> (u32, u32) {
    let groups = elems.div_ceil(256).max(1);
    let x = groups.min(limit);
    (x, groups.div_ceil(x))
}

impl Cfg {
    /// Sets the constants that depend on the window. The others stay.
    fn fit(&self, params: &mut [u8], window: Window, limit: u32) {
        let Window { frames, t, counts } = window;
        let (mels, d) = (self.mels, self.d);
        let first = |params: &mut [u8], slot: usize, value: u32| {
            params[slot * STRIDE..][..4].copy_from_slice(&value.to_ne_bytes());
        };
        let columns = |channels, out_frames, stride| ConvColumnsParams {
            frames,
            channels,
            out_frames,
            stride,
            grid_x: grid_2d(out_frames * channels, limit).0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let gelu = |n: u32| GeluParams {
            n,
            stride: grid_2d(n, limit).0,
            zero: 0,
            _pad: 0,
        };
        put(params, S_CONV1_COLS, &columns(mels, frames, 1));
        put(params, S_CONV2_COLS, &columns(d, frames / 2, 2));
        put(params, S_CONV1_GELU, &gelu(frames * d));
        put(params, S_CONV2_GELU, &gelu(frames / 2 * d));
        put(params, S_GELU, &gelu(t * self.ffn));
        first(params, S_CONV1_GEMM, frames);
        first(params, S_CONV2_GEMM, frames / 2);
        first(params, S_RES, t * d);
        let place = Quad {
            a: t,
            b: d,
            c: 0,
            d: 0,
        };
        put(params, S_PLACE, &place);
        let flash = FlashAttnParams {
            t,
            d,
            heads: self.heads,
            scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            counts: counts.into(),
        };
        put(params, S_FLASH, &flash);
        for slot in S_LN_FINAL..params.len() / STRIDE {
            first(params, slot, t);
        }
    }
}

struct Inner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    cfg: Cfg,
    /// The most workgroups in one dimension.
    limit: u32,
    window: Window,
    params: wgpu::Buffer,
    params_cpu: Vec<u8>,
    /// The row and the position of each input of the first layer.
    places: wgpu::Buffer,
    mel_buf: wgpu::Buffer,
    buf1: wgpu::Buffer,
    wide: wgpu::Buffer,
    /// The int8 activations of the product that runs.
    int8_x: Option<(&'static int8_dot::Ops, int8_dot::Input)>,
    staging: Option<wgpu::Buffer>,
    ops: &'static OpPipes,
    gelu_pipe: wgpu::ComputePipeline,
    conv1_cols: wgpu::BindGroup,
    conv1_gemm: GemmBind,
    gelu_conv1: wgpu::BindGroup,
    conv2_cols: wgpu::BindGroup,
    conv2_gemm: GemmBind,
    gelu_conv2: wgpu::BindGroup,
    place: wgpu::BindGroup,
    res_buf1: wgpu::BindGroup,
    flash_bind: wgpu::BindGroup,
    gelu_bind: wgpu::BindGroup,
    ln_final: wgpu::BindGroup,
    layers: Vec<LayerBind>,
    cross_kv: Option<CrossKv>,
    cross_kv_failures: u32,
    cross_kv_disabled: bool,
    #[cfg(test)]
    fail_next_cross_kv: bool,
    profile: bool,
}

enum AudioEncoderInner {
    #[cfg(all(
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    Cuda(super::cuda::audio_encoder::CudaAudioEncoder),
    Wgpu(Mutex<Inner>),
}

/// Resident single-submit GPU encoder for Whisper, Voxtral, and MOSS.
pub(crate) struct AudioEncoder {
    inner: AudioEncoderInner,
}

impl AudioEncoder {
    /// Uploads `embed_positions` and all layer norms once, reuses `conv1`, `conv2`,
    /// and layer `Mat` weight buffers, allocates disjoint activation buffers +
    /// staging, and pre-builds all uniform parameters and bind groups for raw mel
    /// `[2 * positions, mels]`.
    pub(crate) fn build(
        cfg: Cfg,
        conv1: Mat,
        conv2: Mat,
        embed_positions: &[f32],
        uploads: Vec<LayerUpload<'_>>,
        final_norm: (&[f32], &[f32], f32),
    ) -> Result<Self, String> {
        #[cfg(all(
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if Gpu::get()?.is_cuda() {
            return super::cuda::audio_encoder::CudaAudioEncoder::build(
                cfg,
                conv1,
                conv2,
                embed_positions,
                uploads,
                final_norm,
            )
            .map(|enc| Self {
                inner: AudioEncoderInner::Cuda(enc),
            });
        }
        let mels = cfg.mels;
        let t = cfg.positions;
        let d = cfg.d;
        let heads = cfg.heads;
        let ffn = cfg.ffn;
        if mels == 0
            || t == 0
            || d == 0
            || heads == 0
            || !d.is_multiple_of(heads)
            || d / heads != HEAD_DIM
        {
            return Err(format!(
                "audio encoder invalid shape: mels={mels}, positions={t}, d={d}, heads={heads}"
            ));
        }
        if !uploads.is_empty() && ffn == 0 {
            return Err("audio encoder ffn width is zero".into());
        }
        let frames = t
            .checked_mul(2)
            .ok_or_else(|| format!("audio encoder frames 2x{t} overflows"))?;
        let td = t
            .checked_mul(d)
            .ok_or_else(|| format!("audio encoder shape {t}x{d} overflows"))?;
        let td_usize =
            usize::try_from(td).map_err(|_| "audio encoder shape overflows usize".to_string())?;
        let mel_elems = frames
            .checked_mul(mels)
            .ok_or_else(|| format!("audio encoder mel shape {frames}x{mels} overflows"))?;
        let conv_h_elems = frames
            .checked_mul(d)
            .ok_or_else(|| format!("audio encoder conv1 output {frames}x{d} overflows"))?;
        let d_usize = d as usize;
        let three_mels = 3u32
            .checked_mul(mels)
            .ok_or_else(|| format!("audio encoder conv1 width 3x{mels} overflows"))?;
        let three_d = 3u32
            .checked_mul(d)
            .ok_or_else(|| format!("audio encoder qkv width 3x{d} overflows"))?;
        let conv1_wide_elems = frames
            .checked_mul(three_mels)
            .ok_or_else(|| format!("audio encoder conv1 cols {frames}x{three_mels} overflows"))?;
        let wide_cols = three_d.max(ffn);
        let t_wide_elems = t
            .checked_mul(wide_cols)
            .ok_or_else(|| format!("audio encoder wide shape {t}x{wide_cols} overflows"))?;
        let wide_elems = conv1_wide_elems.max(t_wide_elems);
        let gelu_elems = t
            .checked_mul(ffn)
            .ok_or_else(|| format!("audio encoder ffn shape {t}x{ffn} overflows"))?;

        let check_mat = |who: &str, mat: &Mat, want_n: u32, want_k: u32| -> Result<(), String> {
            if mat.kind() == MatKind::Ternary {
                return Err(format!(
                    "audio encoder {who} ternary weights are unsupported"
                ));
            }
            if mat.kind() == MatKind::Int8
                && (!mat.k().is_multiple_of(32) || mat.scales().is_none())
            {
                return Err(format!(
                    "audio encoder {who} int8 weight {}x{} does not match int8 layout",
                    mat.n(),
                    mat.k()
                ));
            }
            if mat.n() != want_n || mat.k() != want_k {
                return Err(format!(
                    "audio encoder {who} shape {}x{}, expected {want_n}x{want_k}",
                    mat.n(),
                    mat.k()
                ));
            }
            Ok(())
        };
        check_mat("conv1", &conv1, d, three_mels)?;
        check_mat("conv2", &conv2, d, three_d)?;

        if embed_positions.len() != td_usize {
            return Err(format!(
                "audio encoder embed_positions has {} values, expected {td_usize}",
                embed_positions.len()
            ));
        }
        if final_norm.0.len() != d_usize || final_norm.1.len() != d_usize {
            return Err("audio encoder final norm does not match hidden size".into());
        }
        for (i, layer) in uploads.iter().enumerate() {
            if layer.norm_attn.0.len() != d_usize
                || layer.norm_attn.1.len() != d_usize
                || layer.norm_ffn.0.len() != d_usize
                || layer.norm_ffn.1.len() != d_usize
            {
                return Err(format!(
                    "audio encoder layer {i} norm does not match hidden size"
                ));
            }
            check_mat(&format!("layer {i} qkv"), &layer.qkv, three_d, d)?;
            check_mat(&format!("layer {i} out"), &layer.out, d, d)?;
            check_mat(&format!("layer {i} fc1"), &layer.fc1, ffn, d)?;
            check_mat(&format!("layer {i} fc2"), &layer.fc2, d, ffn)?;
        }

        let gpu = Gpu::get()?.wgpu();
        let device = gpu.device();
        let limits = device.limits();
        let align = limits.min_uniform_buffer_offset_alignment as usize;
        if align > STRIDE {
            return Err(format!("GPU uniform alignment is {align}, above {STRIDE}"));
        }
        if limits.max_uniform_buffer_binding_size < STRIDE as u64 {
            return Err("GPU uniform binding limit below 256 bytes".into());
        }
        if u64::from(limits.max_compute_workgroup_storage_size) < FLASH_SHARED_BYTES {
            return Err(format!(
                "GPU workgroup shared memory {} below required {FLASH_SHARED_BYTES}",
                limits.max_compute_workgroup_storage_size
            ));
        }

        let mel_bytes = u64::from(mel_elems) * 4;
        let conv_h_bytes = u64::from(conv_h_elems) * 4;
        let act_bytes = u64::from(td) * 4;
        let wide_bytes = u64::from(wide_elems) * 4;
        let norm_bytes = u64::from(d) * 4;
        let slots = S_BASE
            .checked_add(
                uploads
                    .len()
                    .checked_mul(LAYER_SLOTS)
                    .ok_or_else(|| "audio encoder layer count overflows".to_string())?,
            )
            .ok_or_else(|| "audio encoder uniform slots overflow".to_string())?;
        let uniform_bytes = u64::try_from(
            slots
                .checked_mul(STRIDE)
                .ok_or_else(|| "audio encoder uniform size overflows".to_string())?,
        )
        .map_err(|_| "audio encoder uniform size overflows u64".to_string())?;

        let check_storage = |bytes: u64, what: &str| -> Result<(), String> {
            if bytes > limits.max_buffer_size || bytes > limits.max_storage_buffer_binding_size {
                Err(format!(
                    "audio encoder {what} is {bytes} bytes, above the GPU buffer limit"
                ))
            } else {
                Ok(())
            }
        };
        check_storage(mel_bytes, "mel buffer")?;
        check_storage(conv_h_bytes, "conv_h buffer")?;
        check_storage(wide_bytes, "wide buffer")?;
        check_storage(act_bytes, "activation buffer")?;
        check_storage(norm_bytes, "norm buffer")?;
        if uniform_bytes > limits.max_buffer_size {
            return Err(format!(
                "audio encoder uniform buffer is {uniform_bytes} bytes, above the GPU buffer limit"
            ));
        }

        let limit = limits.max_compute_workgroups_per_dimension;
        let res_groups = td.div_ceil(LANE);
        let flash_x = t.div_ceil(FLASH_BR);
        let flash_y = heads;
        for elems in [mel_elems, conv_h_elems, td, gelu_elems] {
            let (x, y) = grid_2d(elems, limit);
            if y > limit {
                return Err(format!(
                    "audio encoder dispatch {x}x{y} exceeds GPU workgroup limit {limit}"
                ));
            }
        }
        if t > limit || res_groups > limit || flash_x > limit || flash_y > limit {
            return Err(format!(
                "audio encoder dispatch for positions={t} exceeds GPU workgroup limit {limit}"
            ));
        }

        // Pre-select GEMM pipelines from Gpu (never recompiled) and check their dispatch limits.
        let s_conv1 = select_gemm(gpu, &conv1, frames, limit, "conv1")?;
        let s_conv2 = select_gemm(gpu, &conv2, t, limit, "conv2")?;
        let mut layer_pipes = Vec::with_capacity(uploads.len());
        for (i, layer) in uploads.iter().enumerate() {
            layer_pipes.push((
                select_gemm(gpu, &layer.qkv, t, limit, &format!("layer {i} qkv"))?,
                select_gemm(gpu, &layer.out, t, limit, &format!("layer {i} out"))?,
                select_gemm(gpu, &layer.fc1, t, limit, &format!("layer {i} fc1"))?,
                select_gemm(gpu, &layer.fc2, t, limit, &format!("layer {i} fc2"))?,
            ));
        }

        let gelu_pipe = gpu
            .gelu_pipeline()
            .cloned()
            .ok_or_else(|| "GPU exact GELU pipeline is unavailable on this adapter".to_string())?;

        // Reuse process-wide cached non-GEMM layouts and pipelines from Gpu.
        let ops = gpu.audio_encoder_ops()?;
        let (conv_cols_layout, ln_layout, residual_layout, flash_layout) =
            (&ops.conv_cols.0, &ops.ln.0, &ops.residual.0, &ops.flash.0);

        // This compiles shaders, so it must happen outside SCOPE_LOCK, as the uploads.
        let int8_ops = gpu.int8_dot_ops();
        // Upload static embed_positions and norms (must happen outside SCOPE_LOCK).
        let embed_buf = gpu.upload("trit-ae-embed", bytemuck::cast_slice(embed_positions))?;
        let final_w = gpu.upload("trit-ae-final-w", bytemuck::cast_slice(final_norm.0))?;
        let final_b = gpu.upload("trit-ae-final-b", bytemuck::cast_slice(final_norm.1))?;
        let mut norm_bufs = Vec::with_capacity(uploads.len());
        for (i, layer) in uploads.iter().enumerate() {
            norm_bufs.push((
                gpu.upload(
                    &format!("trit-ae-ln-attn-w-{i}"),
                    bytemuck::cast_slice(layer.norm_attn.0),
                )?,
                gpu.upload(
                    &format!("trit-ae-ln-attn-b-{i}"),
                    bytemuck::cast_slice(layer.norm_attn.1),
                )?,
                gpu.upload(
                    &format!("trit-ae-ln-ffn-w-{i}"),
                    bytemuck::cast_slice(layer.norm_ffn.0),
                )?,
                gpu.upload(
                    &format!("trit-ae-ln-ffn-b-{i}"),
                    bytemuck::cast_slice(layer.norm_ffn.1),
                )?,
            ));
        }

        // Fill static uniform buffer.
        let mut params_cpu = vec![0u8; slots * STRIDE];
        for (slot, mat) in [(S_CONV1_GEMM, &conv1), (S_CONV2_GEMM, &conv2)] {
            let shape = Quad {
                a: 0,
                b: mat.n(),
                c: mat.k(),
                d: mat.flags(),
            };
            put(&mut params_cpu, slot, &shape);
        }
        put(
            &mut params_cpu,
            S_RES,
            &ScaleParams {
                n: 0,
                scale: 1.0,
                pad0: 0,
                pad1: 0,
            },
        );
        put(
            &mut params_cpu,
            S_LN_FINAL,
            &Quad {
                a: t,
                b: d,
                c: final_norm.2.to_bits(),
                d: 0,
            },
        );
        for (i, layer) in uploads.iter().enumerate() {
            let base = S_BASE + i * LAYER_SLOTS;
            put(
                &mut params_cpu,
                base,
                &Quad {
                    a: t,
                    b: d,
                    c: layer.norm_attn.2.to_bits(),
                    d: 0,
                },
            );
            put(
                &mut params_cpu,
                base + 1,
                &Quad {
                    a: t,
                    b: d,
                    c: layer.norm_ffn.2.to_bits(),
                    d: 0,
                },
            );
            let mats = [&layer.qkv, &layer.out, &layer.fc1, &layer.fc2];
            for (offset, mat) in mats.into_iter().enumerate() {
                put(
                    &mut params_cpu,
                    base + 2 + offset,
                    &Quad {
                        a: t,
                        b: mat.n(),
                        c: mat.k(),
                        d: mat.flags(),
                    },
                );
            }
        }

        let window = Window {
            frames,
            t,
            counts: None,
        };
        cfg.fit(&mut params_cpu, window, limit);

        let scopes = super::push_scopes(device);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-ae-params"),
            size: uniform_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue().write_buffer(&params, 0, &params_cpu);

        let work_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let storage_buf = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: work_usage,
                mapped_at_creation: false,
            })
        };
        let mel_buf = storage_buf("trit-ae-mel", mel_bytes);
        let places = storage_buf("trit-ae-places", u64::from(t) * 8);
        let whole: Vec<[u32; 2]> = (0..t).map(|i| [i, i]).collect();
        gpu.queue()
            .write_buffer(&places, 0, bytemuck::cast_slice(&whole));
        let conv_h = storage_buf("trit-ae-conv-h", conv_h_bytes);
        let stream = storage_buf("trit-ae-stream", act_bytes);
        let buf1 = storage_buf("trit-ae-buf1", act_bytes);
        let buf2 = storage_buf("trit-ae-buf2", act_bytes);
        let wide = storage_buf("trit-ae-wide", wide_bytes);
        let staging = make_staging(device, act_bytes);
        // The widest input of a product: of the convolutions or of a layer.
        let int8_x = int8_ops.map(|ops| (ops, int8_dot::Input::new(device, wide_elems)));

        let bind_gemm =
            |mat: &Mat, sel: SelectedGemm, x: &wgpu::Buffer, y: &wgpu::Buffer, slot: usize| {
                let dot = int8_x.as_ref().map(|(ops, input)| Dot {
                    ops,
                    input,
                    new_x: true,
                });
                bind_gemm(gpu, mat, sel, x, y, &params, slot, "trit-ae", dot)
            };

        let conv1_cols = make_group(
            device,
            conv_cols_layout,
            "trit-ae-conv1-cols",
            &[
                storage(0, &mel_buf),
                storage(1, &wide),
                uniform(2, &params, S_CONV1_COLS),
            ],
        );
        let conv1_gemm = bind_gemm(&conv1, s_conv1, &wide, &conv_h, S_CONV1_GEMM);
        let gelu_conv1 = make_group(
            device,
            gpu.gelu_layout(),
            "trit-ae-conv1-gelu",
            &[storage(0, &conv_h), uniform(1, &params, S_CONV1_GELU)],
        );
        let conv2_cols = make_group(
            device,
            conv_cols_layout,
            "trit-ae-conv2-cols",
            &[
                storage(0, &conv_h),
                storage(1, &wide),
                uniform(2, &params, S_CONV2_COLS),
            ],
        );
        let conv2_gemm = bind_gemm(&conv2, s_conv2, &wide, &buf1, S_CONV2_GEMM);
        let gelu_conv2 = make_group(
            device,
            gpu.gelu_layout(),
            "trit-ae-conv2-gelu",
            &[storage(0, &buf1), uniform(1, &params, S_CONV2_GELU)],
        );

        let place = make_group(
            device,
            &ops.place.0,
            "trit-ae-place",
            &[
                storage(0, &buf1),
                storage(1, &embed_buf),
                storage(2, &places),
                storage(3, &stream),
                uniform(4, &params, S_PLACE),
            ],
        );
        let res_buf1 = make_group(
            device,
            residual_layout,
            "trit-ae-res-buf1",
            &[
                storage(0, &stream),
                storage(1, &buf1),
                uniform(2, &params, S_RES),
            ],
        );
        let flash_bind = make_group(
            device,
            flash_layout,
            "trit-ae-flash",
            &[
                storage(0, &wide),
                storage(1, &buf2),
                uniform(2, &params, S_FLASH),
            ],
        );
        let gelu_bind = make_group(
            device,
            gpu.gelu_layout(),
            "trit-ae-gelu",
            &[storage(0, &wide), uniform(1, &params, S_GELU)],
        );
        let ln_final = make_group(
            device,
            ln_layout,
            "trit-ae-ln-final",
            &[
                storage(0, &stream),
                storage(1, &final_w),
                storage(2, &final_b),
                storage(3, &buf1),
                uniform(4, &params, S_LN_FINAL),
            ],
        );

        let mut layers = Vec::with_capacity(uploads.len());
        for (i, ((layer, (aw, ab, fw, fb)), (sqkv, sout, sfc1, sfc2))) in uploads
            .into_iter()
            .zip(norm_bufs)
            .zip(layer_pipes)
            .enumerate()
        {
            let base = S_BASE + i * LAYER_SLOTS;
            let ln_attn = make_group(
                device,
                ln_layout,
                "trit-ae-ln-attn",
                &[
                    storage(0, &stream),
                    storage(1, &aw),
                    storage(2, &ab),
                    storage(3, &buf1),
                    uniform(4, &params, base),
                ],
            );
            let ln_ffn = make_group(
                device,
                ln_layout,
                "trit-ae-ln-ffn",
                &[
                    storage(0, &stream),
                    storage(1, &fw),
                    storage(2, &fb),
                    storage(3, &buf1),
                    uniform(4, &params, base + 1),
                ],
            );
            layers.push(LayerBind {
                ln_attn,
                qkv: bind_gemm(&layer.qkv, sqkv, &buf1, &wide, base + 2),
                out: bind_gemm(&layer.out, sout, &buf2, &buf1, base + 3),
                ln_ffn,
                fc1: bind_gemm(&layer.fc1, sfc1, &buf1, &wide, base + 4),
                fc2: bind_gemm(&layer.fc2, sfc2, &wide, &buf1, base + 5),
            });
        }
        super::pop_scopes(scopes)?;

        Ok(Self {
            inner: AudioEncoderInner::Wgpu(Mutex::new(Inner {
                device: device.clone(),
                queue: gpu.queue().clone(),
                cfg,
                limit,
                window,
                params,
                params_cpu,
                places,
                mel_buf,
                buf1,
                wide,
                int8_x,
                staging: Some(staging),
                ops,
                gelu_pipe,
                conv1_cols,
                conv1_gemm,
                gelu_conv1,
                conv2_cols,
                conv2_gemm,
                gelu_conv2,
                place,
                res_buf1,
                flash_bind,
                gelu_bind,
                ln_final,
                layers,
                cross_kv: None,
                cross_kv_failures: 0,
                cross_kv_disabled: false,
                #[cfg(test)]
                fail_next_cross_kv: false,
                profile: gpu.timestamps(),
            })),
        })
    }

    #[cfg(test)]
    fn cross_kv_available(&self) -> bool {
        match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => enc.cross_kv_available(),
            AudioEncoderInner::Wgpu(inner) => {
                let inner = inner.lock();
                inner.cross_kv.is_some() && !inner.cross_kv_disabled
            }
        }
    }

    #[cfg(test)]
    fn has_cross_kv(&self) -> bool {
        match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => enc.has_cross_kv(),
            AudioEncoderInner::Wgpu(inner) => inner.lock().cross_kv.is_some(),
        }
    }

    #[cfg(test)]
    fn has_cross_kv_staging(&self) -> bool {
        match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => enc.has_cross_kv_staging(),
            AudioEncoderInner::Wgpu(inner) => inner
                .lock()
                .cross_kv
                .as_ref()
                .is_some_and(|cross| cross.staging.is_some()),
        }
    }

    #[cfg(test)]
    fn fail_next_cross_kv(&self) {
        match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => enc.fail_next_cross_kv(),
            AudioEncoderInner::Wgpu(inner) => inner.lock().fail_next_cross_kv = true,
        }
    }

    /// Attaches decoder `cross_kv` projections (`[2 * d, d]` weights) to run right
    /// after `ln_final` on `buf1`, writing through `wide` into one cross staging buffer.
    pub(crate) fn attach_cross_kv(&self, mats: Vec<Mat>) -> Result<(), String> {
        let mut inner = match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => return enc.attach_cross_kv(mats),
            AudioEncoderInner::Wgpu(inner) => inner.lock(),
        };
        if mats.is_empty() {
            inner.cross_kv = None;
            inner.cross_kv_failures = 0;
            inner.cross_kv_disabled = false;
            #[cfg(test)]
            {
                inner.fail_next_cross_kv = false;
            }
            return Ok(());
        }
        let (t, d) = (inner.cfg.positions, inner.cfg.d);
        let two_d = 2u32
            .checked_mul(d)
            .ok_or_else(|| format!("audio encoder cross_kv width 2x{d} overflows"))?;
        let kv_elems = t
            .checked_mul(two_d)
            .ok_or_else(|| format!("audio encoder cross_kv shape {t}x{two_d} overflows"))?;
        let kv_bytes = u64::from(kv_elems)
            .checked_mul(4)
            .ok_or_else(|| "audio encoder cross_kv bytes overflow".to_string())?;
        let total_bytes = kv_bytes
            .checked_mul(mats.len() as u64)
            .ok_or_else(|| "audio encoder cross_kv total bytes overflow".to_string())?;
        let params_bytes = u64::try_from(
            mats.len()
                .checked_mul(STRIDE)
                .ok_or_else(|| "audio encoder cross_kv params overflow".to_string())?,
        )
        .map_err(|_| "audio encoder cross_kv params overflow u64".to_string())?;

        let gpu = Gpu::get()?.wgpu();
        let limits = inner.device.limits();
        if total_bytes > limits.max_buffer_size {
            return Err(format!(
                "audio encoder cross_kv staging is {total_bytes} bytes, above the GPU buffer limit"
            ));
        }
        if kv_bytes > limits.max_buffer_size || kv_bytes > limits.max_storage_buffer_binding_size {
            return Err(format!(
                "audio encoder cross_kv slice is {kv_bytes} bytes, above the GPU buffer limit"
            ));
        }
        if params_bytes > limits.max_buffer_size {
            return Err(format!(
                "audio encoder cross_kv params is {params_bytes} bytes, above the GPU buffer limit"
            ));
        }

        let limit = limits.max_compute_workgroups_per_dimension;
        let mut selected = Vec::with_capacity(mats.len());
        let mut params_cpu = vec![0u8; mats.len() * STRIDE];
        for (i, mat) in mats.iter().enumerate() {
            if mat.kind() == MatKind::Ternary {
                return Err(format!(
                    "audio encoder cross_kv layer {i} ternary weights are unsupported"
                ));
            }
            if mat.n() != two_d || mat.k() != d {
                return Err(format!(
                    "audio encoder cross_kv layer {i} shape {}x{}, expected {two_d}x{d}",
                    mat.n(),
                    mat.k()
                ));
            }
            selected.push(select_gemm(gpu, mat, t, limit, &format!("cross_kv {i}"))?);
            put(
                &mut params_cpu,
                i,
                &Quad {
                    a: t,
                    b: two_d,
                    c: d,
                    d: mat.flags(),
                },
            );
        }

        let scopes = super::push_scopes(&inner.device);
        let params = inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-ae-cross-params"),
            size: params_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        inner.queue.write_buffer(&params, 0, &params_cpu);
        let staging = make_staging_labeled(&inner.device, total_bytes, "trit-ae-cross-staging");

        // All of them have the encoder's output as their input.
        let input = &inner.int8_x;
        let same = mats
            .iter()
            .all(|mat| mat.flags() >> 2 == mats[0].flags() >> 2);
        let dot = |first: bool| {
            let (ops, input) = input.as_ref()?;
            let new_x = first || !same;
            Some(Dot { ops, input, new_x })
        };
        let layers = mats
            .iter()
            .zip(selected)
            .enumerate()
            .map(|(i, (mat, sel))| {
                bind_gemm(
                    gpu,
                    mat,
                    sel,
                    &inner.buf1,
                    &inner.wide,
                    &params,
                    i,
                    "trit-ae-cross",
                    dot(i == 0),
                )
            })
            .collect();
        super::pop_scopes(scopes)?;
        // The next window has to set its own rows here too.
        inner.window.t = 0;
        inner.cross_kv = Some(CrossKv {
            total_bytes,
            params,
            params_cpu,
            layers,
            staging: Some(staging),
        });
        inner.cross_kv_failures = 0;
        inner.cross_kv_disabled = false;
        #[cfg(test)]
        {
            inner.fail_next_cross_kv = false;
        }
        Ok(())
    }

    /// Runs `conv1 -> GELU -> conv2 -> GELU -> embed_positions + all layers + final norm`
    /// on raw `mel` (`[2 * positions, mels]`) in one command buffer and one queue
    /// submission.
    pub(crate) fn encode(&self, mel: &[f32]) -> Result<Encoded, String> {
        match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => enc.encode(mel).map(Encoded::whole),
            AudioEncoderInner::Wgpu(inner) => inner.lock().run_internal(mel, false),
        }
    }

    /// Runs the encoder followed by all attached decoder `cross_kv` projections in
    /// one command buffer and one queue submission, returning `L_dec` concatenated
    /// `[t, 2 * d]` slices for the `t` positions that ran, or `None` when
    /// `cross_kv` is unattached, disabled, or GPU execution fails.
    pub(crate) fn try_encode_cross_kv(&self, mel: &[f32]) -> Option<Encoded> {
        let mut inner = match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => {
                return enc.try_encode_cross_kv(mel).map(Encoded::whole);
            }
            AudioEncoderInner::Wgpu(inner) => inner.lock(),
        };
        if inner.cross_kv_disabled || inner.cross_kv.is_none() {
            return None;
        }
        crate::gpu::try_run(|| inner.run_cross_kv_checked(mel))
    }

    /// The buffer that holds the keys and values of one decoder layer while
    /// `encode_resident` calls its `after`.
    pub(crate) fn cross_source(&self) -> Option<wgpu::Buffer> {
        match &self.inner {
            AudioEncoderInner::Wgpu(inner) => {
                let inner = inner.lock();
                inner.cross_kv.as_ref().map(|_| inner.wide.clone())
            }
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// A decoder on the GPU reads the keys and values there: this buffer for
    /// the way to the CPU takes 295 MB in Whisper medium. A fallback makes it
    /// again.
    pub(crate) fn drop_cross_staging(&self) {
        if let AudioEncoderInner::Wgpu(inner) = &self.inner {
            if let Some(cross) = inner.lock().cross_kv.as_mut() {
                cross.staging = None;
            }
        }
    }

    /// The encoder and the `cross_kv` projections in one submission with no
    /// readback: `before(t, counts)` gets the positions that run, and
    /// `after(pass, layer)` takes the keys and values of each layer.
    /// It does not wait for the GPU.
    pub(crate) fn encode_resident(
        &self,
        mel: &[f32],
        before: impl FnOnce(u32, Option<Counts>),
        after: impl FnMut(&mut wgpu::ComputePass<'_>, usize),
    ) -> Result<(), String> {
        match &self.inner {
            AudioEncoderInner::Wgpu(inner) => inner.lock().run_resident(mel, before, after),
            #[allow(unreachable_patterns)]
            _ => Err("the audio encoder runs on CUDA".into()),
        }
    }

    /// Runs the encoder followed by all attached decoder `cross_kv` projections in
    /// one command buffer and one queue submission, returning `L_dec` concatenated
    /// `[positions, 2 * d]` slices (`L_dec * positions * 2 * d` floats).
    #[cfg(test)]
    fn encode_cross_kv(&self, mel: &[f32]) -> Result<Encoded, String> {
        match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => enc.encode_cross_kv(mel).map(Encoded::whole),
            AudioEncoderInner::Wgpu(inner) => inner.lock().run_cross_kv_checked(mel),
        }
    }
}

fn make_staging(device: &wgpu::Device, bytes: u64) -> wgpu::Buffer {
    make_staging_labeled(device, bytes, "trit-ae-staging")
}

fn make_staging_labeled(device: &wgpu::Device, bytes: u64, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Inner {
    /// Uploads the features of a window, and the constants and places when they
    /// are not those of the window before it.
    fn set_window(&mut self, mel: &[f32]) -> Result<(), String> {
        let cfg = &self.cfg;
        let (mels, positions) = (cfg.mels as usize, cfg.positions as usize);
        if mel.len() != 2 * positions * mels {
            return Err(format!(
                "audio encoder mel has {} values, expected {}",
                mel.len(),
                2 * positions * mels
            ));
        }
        let thin = Thinned::of(mel, mels, positions, cfg.keep as usize);
        let short = thin.as_ref().map(|thin| thin.features(mel, mels));
        let mel = short.as_deref().unwrap_or(mel);
        self.queue
            .write_buffer(&self.mel_buf, 0, bytemuck::cast_slice(mel));
        let window = Window {
            frames: (mel.len() / mels) as u32,
            t: thin.as_ref().map_or(positions, |thin| thin.positions.len()) as u32,
            counts: thin.as_ref().map(|thin| thin.counts),
        };
        if window == self.window {
            return Ok(());
        }
        cfg.fit(&mut self.params_cpu, window, self.limit);
        self.queue.write_buffer(&self.params, 0, &self.params_cpu);
        if let Some(cross) = &mut self.cross_kv {
            for slot in cross.params_cpu.chunks_mut(STRIDE) {
                slot[..4].copy_from_slice(&window.t.to_ne_bytes());
            }
            self.queue.write_buffer(&cross.params, 0, &cross.params_cpu);
        }
        let place = |i: usize| match &thin {
            Some(thin) => [thin.row(i) as u32, thin.positions[i] as u32],
            None => [i as u32; 2],
        };
        let places: Vec<[u32; 2]> = (0..window.t as usize).map(place).collect();
        self.queue
            .write_buffer(&self.places, 0, bytemuck::cast_slice(&places));
        self.window = window;
        Ok(())
    }

    fn record_encoder_pass(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        marks: &mut Marks<'_>,
        mark_end: bool,
    ) {
        let ops = self.ops;
        let Window { frames, t, .. } = self.window;
        let (mels, d) = (self.cfg.mels, self.cfg.d);
        let run = |pass: &mut wgpu::ComputePass<'_>,
                   pipe: &wgpu::ComputePipeline,
                   group: &wgpu::BindGroup,
                   (x, y): (u32, u32)| {
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        };
        let grid = |elems| grid_2d(elems, self.limit);
        marks.at(pass, "conv_cols");
        run(
            pass,
            &ops.conv_cols.1,
            &self.conv1_cols,
            grid(frames * mels),
        );
        dispatch_gemm_marked(pass, &self.conv1_gemm, frames, marks);
        marks.at(pass, "gelu");
        run(pass, &self.gelu_pipe, &self.gelu_conv1, grid(frames * d));
        marks.at(pass, "conv_cols");
        let rows = frames / 2;
        run(pass, &ops.conv_cols.1, &self.conv2_cols, grid(rows * d));
        dispatch_gemm_marked(pass, &self.conv2_gemm, rows, marks);
        marks.at(pass, "gelu");
        run(pass, &self.gelu_pipe, &self.gelu_conv2, grid(rows * d));

        marks.at(pass, "res");
        run(pass, &ops.place.1, &self.place, (t, 1));
        for layer in &self.layers {
            marks.at(pass, "ln");
            dispatch_ln(pass, &ops.ln.1, &layer.ln_attn, t);
            dispatch_gemm_marked(pass, &layer.qkv, t, marks);
            marks.at(pass, "flash_attn");
            let flash = (t.div_ceil(FLASH_BR), self.cfg.heads);
            run(pass, &ops.flash.1, &self.flash_bind, flash);
            dispatch_gemm_marked(pass, &layer.out, t, marks);
            marks.at(pass, "res");
            dispatch_elem(pass, &ops.residual.1, &self.res_buf1, t * d);
            marks.at(pass, "ln");
            dispatch_ln(pass, &ops.ln.1, &layer.ln_ffn, t);
            dispatch_gemm_marked(pass, &layer.fc1, t, marks);
            marks.at(pass, "gelu");
            let values = grid(t * self.cfg.ffn);
            run(pass, &self.gelu_pipe, &self.gelu_bind, values);
            dispatch_gemm_marked(pass, &layer.fc2, t, marks);
            marks.at(pass, "res");
            dispatch_elem(pass, &ops.residual.1, &self.res_buf1, t * d);
        }
        marks.at(pass, "ln");
        dispatch_ln(pass, &ops.ln.1, &self.ln_final, t);
        if mark_end {
            marks.at(pass, "end");
        }
    }

    fn record_cross_kv_failure(&mut self, error: &str) {
        self.cross_kv_failures = self.cross_kv_failures.saturating_add(1);
        if self.cross_kv_failures >= MAX_CROSS_KV_FAILURES && !self.cross_kv_disabled {
            self.cross_kv_disabled = true;
            if let Some(cross) = self.cross_kv.as_mut() {
                cross.staging = None;
            }
            super::log_fallback(&format!(
                "audio encoder cross_kv failed {MAX_CROSS_KV_FAILURES} times ({error}); disabling fused cross_kv"
            ));
        }
    }

    fn run_cross_kv_checked(&mut self, mel: &[f32]) -> Result<Encoded, String> {
        if self.cross_kv.is_none() {
            return Err("audio encoder cross_kv is not attached".into());
        }
        if self.cross_kv_disabled {
            return Err("audio encoder cross_kv is disabled".into());
        }
        #[cfg(test)]
        if self.fail_next_cross_kv {
            self.fail_next_cross_kv = false;
            let error = "simulated audio encoder cross_kv failure".to_string();
            self.record_cross_kv_failure(&error);
            return Err(error);
        }
        match self.run_internal(mel, true) {
            Ok(buf) => {
                self.cross_kv_failures = 0;
                Ok(buf)
            }
            Err(error) => {
                self.record_cross_kv_failure(&error);
                Err(error)
            }
        }
    }

    fn run_resident(
        &mut self,
        mel: &[f32],
        before: impl FnOnce(u32, Option<Counts>),
        mut after: impl FnMut(&mut wgpu::ComputePass<'_>, usize),
    ) -> Result<(), String> {
        let scopes = super::push_scopes(&self.device);
        if let Err(error) = self.set_window(mel) {
            return super::pop_scopes(scopes).and(Err(error));
        }
        before(self.window.t, self.window.counts);
        let cross = self.cross_kv.as_ref().ok_or("cross_kv is not attached")?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let stamps = Stamps::new(&self.device, self.profile);
        let mut marks = stamps.marks();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.record_encoder_pass(&mut pass, &mut marks, false);
            for (layer, gemm) in cross.layers.iter().enumerate() {
                marks.at(&mut pass, "cross_kv");
                gemm.dispatch(&mut pass, self.window.t);
                marks.at(&mut pass, "pack");
                after(&mut pass, layer);
            }
            marks.at(&mut pass, "end");
        }
        let names = marks.names().to_vec();
        stamps.submit(&self.device, &self.queue, encoder, &names);
        super::pop_scopes(scopes)
    }

    fn run_internal(&mut self, mel: &[f32], want_cross_kv: bool) -> Result<Encoded, String> {
        if want_cross_kv && self.cross_kv_disabled {
            return Err("audio encoder cross_kv is disabled".into());
        }
        if want_cross_kv && self.cross_kv.is_none() {
            return Err("audio encoder cross_kv is not attached".into());
        }
        let scopes = super::push_scopes(&self.device);
        if let Err(error) = self.set_window(mel) {
            return super::pop_scopes(scopes).and(Err(error));
        }
        let cells = self.window.t as usize * self.cfg.d as usize;
        let (kv_bytes, most, read_elems) = match &self.cross_kv {
            Some(cross) if want_cross_kv => (
                8 * cells as u64,
                cross.total_bytes,
                2 * cells * cross.layers.len(),
            ),
            _ => {
                let whole = u64::from(self.cfg.positions) * u64::from(self.cfg.d) * 4;
                (0, whole, cells)
            }
        };
        let read_bytes = 4 * read_elems as u64;
        let staging = if want_cross_kv {
            self.cross_kv
                .as_mut()
                .and_then(|cross| cross.staging.take())
                .unwrap_or_else(|| {
                    make_staging_labeled(&self.device, most, "trit-ae-cross-staging")
                })
        } else {
            self.staging
                .take()
                .unwrap_or_else(|| make_staging_labeled(&self.device, most, "trit-ae-staging"))
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("trit-audio-encoder"),
            });
        let queries = self.profile.then(|| {
            self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("trit-ae-ts"),
                ty: wgpu::QueryType::Timestamp,
                count: STAMPS,
            })
        });
        let mut marks = Marks::new(queries.as_ref());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("trit-audio-encoder"),
                timestamp_writes: None,
            });
            self.record_encoder_pass(&mut pass, &mut marks, !want_cross_kv);
        }

        if want_cross_kv {
            let cross = self
                .cross_kv
                .as_ref()
                .expect("checked attached before recording");
            for (idx, gemm) in cross.layers.iter().enumerate() {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("trit-audio-encoder-cross-kv"),
                        timestamp_writes: None,
                    });
                    marks.at(&mut pass, "cross_kv");
                    gemm.dispatch(&mut pass, self.window.t);
                    if idx + 1 == cross.layers.len() {
                        marks.at(&mut pass, "end");
                    }
                }
                encoder.copy_buffer_to_buffer(
                    &self.wide,
                    0,
                    &staging,
                    idx as u64 * kv_bytes,
                    kv_bytes,
                );
            }
        } else {
            encoder.copy_buffer_to_buffer(&self.buf1, 0, &staging, 0, read_bytes);
        }

        let stamp_bytes = u64::from(marks.slot()) * 8;
        let (resolved, stamp_read) = if stamp_bytes > 0 {
            let resolved = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trit-ae-ts-resolve"),
                size: stamp_bytes,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let stamp_read = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trit-ae-ts-read"),
                size: stamp_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if let Some(queries) = &queries {
                encoder.resolve_query_set(queries, 0..marks.slot(), &resolved, 0);
            }
            encoder.copy_buffer_to_buffer(&resolved, 0, &stamp_read, 0, stamp_bytes);
            (Some(resolved), Some(stamp_read))
        } else {
            (None, None)
        };

        self.queue.submit([encoder.finish()]);

        let out = read_buf(&staging, read_bytes, read_elems);
        let stamped = stamp_read
            .as_ref()
            .map(|buffer| read_stamps(buffer, stamp_bytes));
        let scope_res = super::pop_scopes(scopes);
        if out.is_ok() && scope_res.is_ok() {
            if want_cross_kv {
                if let Some(cross) = self.cross_kv.as_mut() {
                    cross.staging = Some(staging);
                }
            } else {
                self.staging = Some(staging);
            }
        }
        if let Some(stamped) = stamped {
            match stamped {
                Ok(ticks) => {
                    report_times(self.queue.get_timestamp_period(), marks.names(), &ticks);
                }
                Err(error) => crate::log(&format!("gpu profile read failed ({error})")),
            }
        }
        drop(resolved);
        scope_res?;
        Ok(Encoded {
            values: out?,
            counts: self.window.counts,
        })
    }
}

fn dispatch_gemm_marked(
    pass: &mut wgpu::ComputePass<'_>,
    gemm: &GemmBind,
    rows: u32,
    marks: &mut Marks<'_>,
) {
    marks.at(pass, "gemm");
    gemm.dispatch(pass, rows);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::buf::Buf;
    use crate::cpu::fgemm;
    use crate::gpu::{gpu_required, test_gpu, Layer, Upload};
    use crate::layers::{add_into, attention, conv_columns, Gelu, Norm};

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        bits * 2.0 - 1.0
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
        assert_eq!(got.len(), want.len(), "{tag}: length mismatch");
        let mut worst = 0.0f32;
        let mut worst_at = 0usize;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(!g.is_nan() && g.is_finite(), "{tag}: bad output {g} at {i}");
            let diff = (g - w).abs();
            if diff > worst {
                worst = diff;
                worst_at = i;
            }
        }
        assert!(
            worst <= tol,
            "{tag}: max abs diff {worst} > {tol} at {worst_at} (got={}, want={})",
            got[worst_at],
            want[worst_at]
        );
    }

    fn rand_vec(seed: &mut u64, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| lcg(seed) * scale).collect()
    }

    fn rand_norm(seed: &mut u64, d: usize, eps: f32) -> Norm {
        let w = (0..d).map(|_| 0.8 + lcg(seed) * 0.3).collect();
        let b = rand_vec(seed, d, 0.1);
        Norm::new(w, b, eps)
    }

    fn run_single_shader<P: bytemuck::Pod>(
        gpu: &WgpuGpu,
        src: &str,
        entry: &str,
        x: &[f32],
        out_cells: usize,
        params: &P,
        grid: (u32, u32),
    ) -> Result<Buf, String> {
        let device = gpu.device();
        let lay = layout(
            device,
            &[SlotKind::Read, SlotKind::Write, SlotKind::Uniform],
            "trit-ae-test",
        );
        let pipe = pipeline(device, &lay, src, entry, entry)?;
        let x_buf = gpu.upload("ae-test-x", bytemuck::cast_slice(x))?;
        let out_bytes = out_cells as u64 * 4;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ae-test-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = make_staging(device, out_bytes);
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ae-test-params"),
            size: STRIDE as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue()
            .write_buffer(&params_buf, 0, bytemuck::bytes_of(params));
        let group = make_group(
            device,
            &lay,
            "ae-test-group",
            &[
                storage(0, &x_buf),
                storage(1, &out_buf),
                uniform(2, &params_buf, 0),
            ],
        );
        let scopes = super::super::push_scopes(device);
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(entry) });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(entry),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(grid.0, grid.1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
        gpu.queue().submit([encoder.finish()]);
        let result = read_buf(&staging, out_bytes, out_cells);
        super::super::pop_scopes(scopes)?;
        result
    }

    struct CpuLayer {
        norm_attn: Norm,
        qkv_w: Vec<f32>,
        qkv_b: Option<Vec<f32>>,
        out_w: Vec<f32>,
        out_b: Option<Vec<f32>>,
        norm_ffn: Norm,
        fc1_w: Vec<f32>,
        fc1_b: Option<Vec<f32>>,
        fc2_w: Vec<f32>,
        fc2_b: Option<Vec<f32>>,
    }

    fn cpu_conv_stem(
        mel: &[f32],
        frames: usize,
        mels: usize,
        t: usize,
        d: usize,
        c1: (&[f32], Option<&[f32]>),
        c2: (&[f32], Option<&[f32]>),
    ) -> Buf {
        let mut h = {
            let cols = conv_columns(mel, (frames, mels), (3, 1, 1), frames);
            fgemm::matmul_then(&cols, frames, 3 * mels, c1.0, d, c1.1, false)
        };
        Gelu::Exact.apply(&mut h, d);
        let cols = conv_columns(&h, (frames, d), (3, 2, 1), t);
        let mut out = fgemm::matmul_then(&cols, t, 3 * d, c2.0, d, c2.1, false);
        Gelu::Exact.apply(&mut out, d);
        out
    }

    fn cpu_layers_ref(
        stem: &mut [f32],
        embed_positions: &[f32],
        layers: &[CpuLayer],
        final_norm: &Norm,
        (t, d, heads, ffn): (usize, usize, usize, usize),
    ) -> Buf {
        let mut normed = layers[0].norm_attn.residual(stem, embed_positions, 1.0);
        for (i, layer) in layers.iter().enumerate() {
            let qkv = fgemm::matmul_then(
                &normed,
                t,
                d,
                &layer.qkv_w,
                3 * d,
                layer.qkv_b.as_deref(),
                false,
            );
            let att = attention(
                (&qkv, 3 * d),
                (&qkv[d..], 3 * d),
                (&qkv[2 * d..], 3 * d),
                (t, t),
                (d, heads, heads),
                false,
            );
            let att_out =
                fgemm::matmul_then(&att, t, d, &layer.out_w, d, layer.out_b.as_deref(), false);
            let normed_ffn = layer.norm_ffn.residual(stem, &att_out, 1.0);
            let mut hidden = fgemm::matmul_then(
                &normed_ffn,
                t,
                d,
                &layer.fc1_w,
                ffn,
                layer.fc1_b.as_deref(),
                false,
            );
            Gelu::Exact.apply(&mut hidden, ffn);
            let ffn_out = fgemm::matmul_then(
                &hidden,
                t,
                ffn,
                &layer.fc2_w,
                d,
                layer.fc2_b.as_deref(),
                false,
            );
            normed = match layers.get(i + 1) {
                Some(next) => next.norm_attn.residual(stem, &ffn_out, 1.0),
                None => final_norm.residual(stem, &ffn_out, 1.0),
            };
        }
        normed
    }

    fn make_f32_layer(seed: &mut u64, d: usize, ffn: usize, eps: f32) -> (CpuLayer, [Layer; 4]) {
        let qkv_w = rand_vec(seed, 3 * d * d, 0.15);
        let qkv_b = rand_vec(seed, 3 * d, 0.05);
        let out_w = rand_vec(seed, d * d, 0.15);
        let out_b = rand_vec(seed, d, 0.05);
        let fc1_w = rand_vec(seed, ffn * d, 0.12);
        let fc1_b = rand_vec(seed, ffn, 0.05);
        let fc2_w = rand_vec(seed, d * ffn, 0.12);
        let fc2_b = rand_vec(seed, d, 0.05);
        let gpu = [
            Layer::f32(3 * d, d, &qkv_w, Some(&qkv_b), Upload::AtLoad).unwrap(),
            Layer::f32(d, d, &out_w, Some(&out_b), Upload::AtLoad).unwrap(),
            Layer::f32(ffn, d, &fc1_w, Some(&fc1_b), Upload::AtLoad).unwrap(),
            Layer::f32(d, ffn, &fc2_w, Some(&fc2_b), Upload::AtLoad).unwrap(),
        ];
        let cpu = CpuLayer {
            norm_attn: rand_norm(seed, d, eps),
            qkv_w,
            qkv_b: Some(qkv_b),
            out_w,
            out_b: Some(out_b),
            norm_ffn: rand_norm(seed, d, eps),
            fc1_w,
            fc1_b: Some(fc1_b),
            fc2_w,
            fc2_b: Some(fc2_b),
        };
        (cpu, gpu)
    }

    fn require_gelu(tag: &str) -> Option<&'static WgpuGpu> {
        let gpu = test_gpu(false)?;
        if gpu.gelu_pipeline().is_none() {
            assert!(
                !gpu_required(),
                "expected exact GELU pipeline on {} for {tag}",
                gpu.path()
            );
            return None;
        }
        super::super::FAILURES.store(0, std::sync::atomic::Ordering::SeqCst);
        Some(gpu)
    }

    #[test]
    fn flash_attn_matches_cpu_with_non_multiple_tail() {
        let _guard = super::super::test_lock();
        let Some(gpu) = test_gpu(false) else { return };
        super::super::FAILURES.store(0, std::sync::atomic::Ordering::SeqCst);
        let mut seed = 0xa11c_e001_5eed_1234u64;
        for (t, heads, scale_in) in [
            (1500usize, 6usize, 2.5f32),
            (37, 3, 6.0),
            (33, 2, 5.0),
            (1, 2, 4.0),
        ] {
            let d = heads * HEAD_DIM as usize;
            let qkv = rand_vec(&mut seed, t * 3 * d, scale_in);
            let params = FlashAttnParams {
                counts: CountParams::default(),
                t: t as u32,
                d: d as u32,
                heads: heads as u32,
                scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            };
            let got = super::super::try_run(|| {
                run_single_shader(
                    gpu,
                    include_str!("shaders/encoder/flash_attn.wgsl"),
                    "flash_attn",
                    &qkv,
                    t * d,
                    &params,
                    ((t as u32).div_ceil(FLASH_BR), heads as u32),
                )
            })
            .expect("flash_attn GPU execution failed");
            let want = attention(
                (&qkv, 3 * d),
                (&qkv[d..], 3 * d),
                (&qkv[2 * d..], 3 * d),
                (t, t),
                (d, heads, heads),
                false,
            );
            assert_close(
                &got,
                &want,
                1e-4,
                &format!("flash_attn t={t} heads={heads}"),
            );
        }
        assert_eq!(
            super::super::FAILURES.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn conv_columns_matches_cpu() {
        let _guard = super::super::test_lock();
        let Some(gpu) = test_gpu(false) else { return };
        super::super::FAILURES.store(0, std::sync::atomic::Ordering::SeqCst);
        let limit = gpu.device().limits().max_compute_workgroups_per_dimension;
        let mut seed = 0xc011_ca11_5eed_4321u64;
        for (frames, channels, out_frames, stride, grid_x) in [
            (3000usize, 80usize, 3000usize, 1usize, None),
            (3000, 192, 1500, 2, None),
            (37, 80, 19, 2, Some(3u32)),
        ] {
            let x = rand_vec(&mut seed, frames * channels, 2.0);
            let groups = ((out_frames * channels) as u32).div_ceil(256).max(1);
            let gx = grid_x.unwrap_or_else(|| groups.min(limit)).max(1);
            let params = ConvColumnsParams {
                frames: frames as u32,
                channels: channels as u32,
                out_frames: out_frames as u32,
                stride: stride as u32,
                grid_x: gx,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let got = super::super::try_run(|| {
                run_single_shader(
                    gpu,
                    include_str!("shaders/encoder/conv_columns.wgsl"),
                    "conv_columns",
                    &x,
                    out_frames * channels * 3,
                    &params,
                    (gx, groups.div_ceil(gx)),
                )
            })
            .expect("conv_columns GPU execution failed");
            let want = conv_columns(&x, (frames, channels), (3, stride, 1), out_frames);
            assert_close(
                &got,
                &want,
                0.0,
                &format!("conv_columns frames={frames} channels={channels} stride={stride}"),
            );
        }
        assert_eq!(
            super::super::FAILURES.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn resident_audio_encoder_matches_cpu() {
        let _guard = super::super::test_lock();
        if require_gelu("audio_encoder test").is_none() {
            return;
        }
        let (mels, t, d, heads, ffn, eps) = (80, 1500, 192, 3, 768, 1e-5f32);
        let frames = 2 * t;
        let mut seed = 0xdead_beef_cafe_7777u64;
        let mel = rand_vec(&mut seed, frames * mels, 0.5);
        let (conv1_w, conv1_b) = (
            rand_vec(&mut seed, d * 3 * mels, 0.1),
            rand_vec(&mut seed, d, 0.05),
        );
        let (conv2_w, conv2_b) = (
            rand_vec(&mut seed, d * 3 * d, 0.08),
            rand_vec(&mut seed, d, 0.05),
        );
        let embed_positions = rand_vec(&mut seed, t * d, 0.25);
        let final_norm = rand_norm(&mut seed, d, eps);
        let conv1_gpu = Layer::f32(d, 3 * mels, &conv1_w, Some(&conv1_b), Upload::AtLoad).unwrap();
        let conv2_gpu = Layer::f32(d, 3 * d, &conv2_w, Some(&conv2_b), Upload::AtLoad).unwrap();
        let built: Vec<_> = (0..2)
            .map(|_| make_f32_layer(&mut seed, d, ffn, eps))
            .collect();
        let uploads = built
            .iter()
            .map(|(c, g)| LayerUpload {
                norm_attn: (c.norm_attn.weight(), c.norm_attn.bias(), c.norm_attn.eps()),
                norm_ffn: (c.norm_ffn.weight(), c.norm_ffn.bias(), c.norm_ffn.eps()),
                qkv: Mat::from_layer(&g[0]),
                out: Mat::from_layer(&g[1]),
                fc1: Mat::from_layer(&g[2]),
                fc2: Mat::from_layer(&g[3]),
            })
            .collect();
        let cfg = Cfg {
            mels: mels as u32,
            d: d as u32,
            heads: heads as u32,
            ffn: ffn as u32,
            positions: t as u32,
            keep: 1,
        };
        let fn_t = (final_norm.weight(), final_norm.bias(), final_norm.eps());
        let encoder = AudioEncoder::build(
            Cfg { ..cfg },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            uploads,
            fn_t,
        )
        .expect("build resident audio encoder");

        let got = encoder
            .encode(&mel)
            .expect("encode resident audio encoder")
            .values;
        let mut want = cpu_conv_stem(
            &mel,
            frames,
            mels,
            t,
            d,
            (&conv1_w, Some(&conv1_b)),
            (&conv2_w, Some(&conv2_b)),
        );
        let stem_out = want.to_vec();
        let owned_layers: Vec<CpuLayer> = built.into_iter().map(|(c, _)| c).collect();
        let normed = cpu_layers_ref(
            &mut want,
            &embed_positions,
            &owned_layers,
            &final_norm,
            (t, d, heads, ffn),
        );
        assert_close(&got, &normed, 1e-3, "resident_audio_encoder_2layer");

        let empty = AudioEncoder::build(
            Cfg { ..cfg },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            Vec::new(),
            fn_t,
        )
        .expect("build empty audio encoder");
        let got_empty = empty
            .encode(&mel)
            .expect("encode empty audio encoder")
            .values;
        let mut want_empty = stem_out;
        add_into(&mut want_empty, &embed_positions);
        assert_close(
            &got_empty,
            &final_norm.apply(&want_empty, d),
            1e-4,
            "resident_audio_encoder_0layer",
        );
        assert!(empty.encode(&mel[..mel.len() - 1]).is_err());

        let bad_c1 = Layer::f32(
            128,
            3 * mels,
            &vec![0.0; 128 * 3 * mels],
            None,
            Upload::AtLoad,
        )
        .unwrap();
        let bad_c2 = Layer::f32(
            128,
            3 * 128,
            &vec![0.0; 128 * 3 * 128],
            None,
            Upload::AtLoad,
        )
        .unwrap();
        assert!(AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: 128,
                heads: 4,
                ffn: 512,
                positions: 16,
                keep: 1,
            },
            Mat::from_layer(&bad_c1),
            Mat::from_layer(&bad_c2),
            &vec![0.0; 16 * 128],
            Vec::new(),
            (&vec![1.0; 128], &vec![0.0; 128], eps),
        )
        .is_err());
        assert!(AudioEncoder::build(
            Cfg { mels: 0, ..cfg },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            Vec::new(),
            fn_t,
        )
        .is_err());
        assert!(AudioEncoder::build(
            Cfg { ..cfg },
            Mat::from_layer(&conv2_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            Vec::new(),
            fn_t,
        )
        .is_err());
        assert_eq!(
            super::super::FAILURES.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn resident_audio_encoder_cross_kv_matches_separate_encode() {
        let _guard = super::super::test_lock();
        if require_gelu("audio_encoder cross_kv test").is_none() {
            return;
        }
        let (mels, t, d, heads, ffn, eps) = (80, 65, 128, 2, 512, 1e-5f32);
        let frames = 2 * t;
        let mut seed = 0xfeed_face_cafe_2026u64;
        let mel = rand_vec(&mut seed, frames * mels, 0.5);
        let (conv1_w, conv1_b) = (
            rand_vec(&mut seed, d * 3 * mels, 0.1),
            rand_vec(&mut seed, d, 0.05),
        );
        let (conv2_w, conv2_b) = (
            rand_vec(&mut seed, d * 3 * d, 0.08),
            rand_vec(&mut seed, d, 0.05),
        );
        let embed_positions = rand_vec(&mut seed, t * d, 0.25);
        let final_norm = rand_norm(&mut seed, d, eps);
        let conv1_gpu = Layer::f32(d, 3 * mels, &conv1_w, Some(&conv1_b), Upload::AtLoad).unwrap();
        let conv2_gpu = Layer::f32(d, 3 * d, &conv2_w, Some(&conv2_b), Upload::AtLoad).unwrap();
        let (c0, g0) = make_f32_layer(&mut seed, d, ffn, eps);
        let encoder = AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: d as u32,
                heads: heads as u32,
                ffn: ffn as u32,
                positions: t as u32,
                keep: 1,
            },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            vec![LayerUpload {
                norm_attn: (
                    c0.norm_attn.weight(),
                    c0.norm_attn.bias(),
                    c0.norm_attn.eps(),
                ),
                norm_ffn: (c0.norm_ffn.weight(), c0.norm_ffn.bias(), c0.norm_ffn.eps()),
                qkv: Mat::from_layer(&g0[0]),
                out: Mat::from_layer(&g0[1]),
                fc1: Mat::from_layer(&g0[2]),
                fc2: Mat::from_layer(&g0[3]),
            }],
            (final_norm.weight(), final_norm.bias(), final_norm.eps()),
        )
        .expect("build audio encoder");
        assert!(!encoder.has_cross_kv());
        assert!(encoder.encode_cross_kv(&mel).is_err());

        let (ck0_w, ck0_b) = (
            rand_vec(&mut seed, 2 * d * d, 0.14),
            rand_vec(&mut seed, 2 * d, 0.05),
        );
        let f16_pair = |seed: &mut u64| {
            let bits: Vec<u16> = rand_vec(seed, 2 * d * d, 0.14)
                .into_iter()
                .map(crate::cpu::tensors::f32_to_f16)
                .collect();
            let f32s: Vec<f32> = bits
                .iter()
                .map(|&h| crate::cpu::tensors::f16_to_f32(h))
                .collect();
            (bits, f32s)
        };
        let (ck1_bits, ck1_w) = f16_pair(&mut seed);
        let (ck2_bits, ck2_w) = f16_pair(&mut seed);
        let ck2_b = rand_vec(&mut seed, 2 * d, 0.05);
        let ck0 = Layer::f32(2 * d, d, &ck0_w, Some(&ck0_b), Upload::AtLoad).unwrap();
        let ck1 = Layer::f16_bits(2 * d, d, &ck1_bits, None, Upload::AtLoad).unwrap();
        let ck2 = Layer::f16_bits(2 * d, d, &ck2_bits, Some(&ck2_b), Upload::AtLoad).unwrap();

        let wrong_n = Layer::f32(d, d, &vec![0.0; d * d], None, Upload::AtLoad).unwrap();
        let wrong_k = Layer::f32(
            2 * d,
            d + 4,
            &vec![0.0; 2 * d * (d + 4)],
            None,
            Upload::AtLoad,
        )
        .unwrap();
        for bad in [&wrong_n, &wrong_k] {
            assert!(encoder.attach_cross_kv(vec![Mat::from_layer(bad)]).is_err());
            assert!(!encoder.has_cross_kv());
        }
        if let Ok(tl) = Layer::ternary(
            2 * d,
            d,
            &vec![0x5555_5555u32; 2 * d * (d / 16)],
            &vec![1.0f32; 2 * d * (d / 128)],
            None,
        ) {
            assert!(encoder.attach_cross_kv(vec![Mat::from_layer(&tl)]).is_err());
            assert!(!encoder.has_cross_kv());
        }

        let sep_enc = encoder.encode(&mel).expect("separate encode").values;
        encoder
            .attach_cross_kv(vec![
                Mat::from_layer(&ck0),
                Mat::from_layer(&ck1),
                Mat::from_layer(&ck2),
            ])
            .expect("attach cross_kv");
        assert!(encoder.has_cross_kv());
        assert!(encoder
            .attach_cross_kv(vec![Mat::from_layer(&wrong_n)])
            .is_err());
        assert!(encoder.has_cross_kv());
        assert!(encoder.encode_cross_kv(&mel[..mel.len() - 1]).is_err());

        let fused = encoder
            .encode_cross_kv(&mel)
            .expect("encode_cross_kv")
            .values;
        let kv_len = t * 2 * d;
        assert_eq!(fused.len(), 3 * kv_len);
        for (i, ck) in [&ck0, &ck1, &ck2].into_iter().enumerate() {
            let sep = ck.forward(&sep_enc, t, false).expect("sep ck");
            assert_close(
                &fused[i * kv_len..(i + 1) * kv_len],
                &sep,
                1e-4,
                &format!("cross_kv_gpu_layer{i}"),
            );
        }

        let mut stem = cpu_conv_stem(
            &mel,
            frames,
            mels,
            t,
            d,
            (&conv1_w, Some(&conv1_b)),
            (&conv2_w, Some(&conv2_b)),
        );
        let cpu_enc = cpu_layers_ref(
            &mut stem,
            &embed_positions,
            &[c0],
            &final_norm,
            (t, d, heads, ffn),
        );
        for (i, (w, b)) in [
            (&ck0_w, Some(ck0_b.as_slice())),
            (&ck1_w, None),
            (&ck2_w, Some(ck2_b.as_slice())),
        ]
        .into_iter()
        .enumerate()
        {
            let cpu = fgemm::matmul_then(&cpu_enc, t, d, w, 2 * d, b, false);
            assert_close(
                &fused[i * kv_len..(i + 1) * kv_len],
                &cpu,
                2e-3,
                &format!("cross_kv_cpu_layer{i}"),
            );
        }

        assert_close(
            &encoder.encode(&mel).unwrap().values,
            &sep_enc,
            1e-6,
            "encode_while_attached",
        );
        encoder
            .attach_cross_kv(Vec::new())
            .expect("detach cross_kv");
        assert!(!encoder.has_cross_kv());
        assert!(encoder.encode_cross_kv(&mel).is_err());
        assert_close(
            &encoder.encode(&mel).unwrap().values,
            &sep_enc,
            1e-6,
            "encode_after_detach",
        );
        assert_eq!(
            super::super::FAILURES.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn resident_audio_encoder_cross_kv_disables_after_three_failures() {
        use std::sync::atomic::Ordering;
        let _guard = super::super::test_lock();
        if require_gelu("audio_encoder cross_kv failure-latch test").is_none() {
            return;
        }
        let (mels, t, d, heads, ffn, eps) = (80, 16, 64, 1, 256, 1e-5f32);
        let mut seed = 0x9988_7766_5544_3322u64;
        let mel = rand_vec(&mut seed, 2 * t * mels, 0.5);
        let conv1_gpu = Layer::f32(
            d,
            3 * mels,
            &rand_vec(&mut seed, d * 3 * mels, 0.1),
            None,
            Upload::AtLoad,
        )
        .unwrap();
        let conv2_gpu = Layer::f32(
            d,
            3 * d,
            &rand_vec(&mut seed, d * 3 * d, 0.1),
            None,
            Upload::AtLoad,
        )
        .unwrap();
        let embed_positions = rand_vec(&mut seed, t * d, 0.2);
        let final_norm = Norm::new(vec![1.0; d], vec![0.0; d], eps);
        let encoder = AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: d as u32,
                heads: heads as u32,
                ffn: ffn as u32,
                positions: t as u32,
                keep: 1,
            },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            Vec::new(),
            (final_norm.weight(), final_norm.bias(), final_norm.eps()),
        )
        .expect("build audio encoder");

        super::super::FAILURES.store(1, Ordering::SeqCst);
        assert!(encoder.try_encode_cross_kv(&mel).is_none());
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 1);
        super::super::FAILURES.store(0, Ordering::SeqCst);

        let ck0 = Layer::f32(
            2 * d,
            d,
            &rand_vec(&mut seed, 2 * d * d, 0.1),
            None,
            Upload::AtLoad,
        )
        .unwrap();
        encoder
            .attach_cross_kv(vec![Mat::from_layer(&ck0)])
            .expect("attach cross_kv");
        assert!(encoder.cross_kv_available() && encoder.has_cross_kv_staging());

        for step in 0..MAX_CROSS_KV_FAILURES {
            encoder.fail_next_cross_kv();
            assert!(encoder.try_encode_cross_kv(&mel).is_none());
            assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 1);
            let expect_available = step + 1 < MAX_CROSS_KV_FAILURES;
            assert_eq!(encoder.cross_kv_available(), expect_available);
            if !expect_available {
                assert!(!encoder.has_cross_kv_staging());
                assert!(encoder.try_encode_cross_kv(&mel).is_none());
                assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 1);
            }
            let _fallback = super::super::try_run(|| encoder.encode(&mel))
                .expect("fallback encode")
                .values;
            assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 0);
            assert_eq!(encoder.cross_kv_available(), expect_available);
        }

        assert!(!encoder.cross_kv_available());
        assert!(encoder.encode_cross_kv(&mel).is_err());
        assert!(encoder.try_encode_cross_kv(&mel).is_none());
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 0);
        super::super::FAILURES.store(1, Ordering::SeqCst);
        assert!(encoder.try_encode_cross_kv(&mel).is_none());
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 1);
        super::super::FAILURES.store(0, Ordering::SeqCst);

        let enc_out = encoder.encode(&mel).expect("encode after disable").values;
        assert!(!encoder.cross_kv_available());
        encoder
            .attach_cross_kv(vec![Mat::from_layer(&ck0)])
            .expect("reattach cross_kv");
        assert!(encoder.cross_kv_available() && encoder.has_cross_kv_staging());
        let fused = encoder
            .try_encode_cross_kv(&mel)
            .expect("try_encode_cross_kv after reattach")
            .values;
        assert_close(
            &fused,
            &ck0.forward(&enc_out, t, false).unwrap(),
            1e-4,
            "reattached_cross_kv",
        );
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn resident_audio_encoder_int8_and_cross_kv_match_cpu() {
        use crate::cpu::int8::Int8;
        use std::sync::atomic::Ordering;
        let _guard = super::super::test_lock();
        let Some(gpu) = require_gelu("audio_encoder int8 test") else {
            return;
        };
        assert!(
            gpu.int8_tiled_pipeline().is_some(),
            "tiled_int8 unavailable on {}",
            gpu.path()
        );
        let round_f16 = |w: Vec<f32>| -> Vec<f32> {
            if gpu.int8_tiled_is_f16() {
                w.into_iter()
                    .map(|v| crate::cpu::tensors::f16_to_f32(crate::cpu::tensors::f32_to_f16(v)))
                    .collect()
            } else {
                w
            }
        };
        let make_i8_bytes = |seed: &mut u64,
                             n: usize,
                             k: usize,
                             lo: i32,
                             bias: Option<&[f32]>|
         -> (Vec<f32>, Layer) {
            let codes: Vec<i8> = (0..n * k)
                .map(|_| ((lcg(seed) * 127.0).round() as i32).clamp(lo, 127) as i8)
                .collect();
            let scales: Vec<f32> = (0..n * (k / 32))
                .map(|_| lcg(seed).abs() * 0.02 + 1e-4)
                .collect();
            let w = round_f16(
                (0..n * k)
                    .map(|i| f32::from(codes[i]) * scales[(i / k) * (k / 32) + (i % k) / 32])
                    .collect(),
            );
            (
                w,
                Layer::int8_bytes(n, k, 32, &codes, &scales, bias, Upload::AtLoad).unwrap(),
            )
        };
        let make_i8_quant = |seed: &mut u64,
                             n: usize,
                             k: usize,
                             scale: f32,
                             bias: Option<&[f32]>|
         -> (Vec<f32>, Layer) {
            let raw = rand_vec(seed, n * k, scale);
            let q = Int8::quantize(n, k, |r, dst| dst.copy_from_slice(&raw[r * k..(r + 1) * k]));
            let (words, scales) = q.unpack_row_major_i8();
            (
                round_f16(q.dequant_f32()),
                Layer::int8_words(n, k, q.group(), &words, &scales, bias, Upload::AtLoad).unwrap(),
            )
        };

        let (mels, t, d, heads, ffn, eps) = (80, 37, 128, 2, 512, 1e-5f32);
        let frames = 2 * t;
        let mut seed = 0x1a87_cafe_babe_3210u64;
        let mel = rand_vec(&mut seed, frames * mels, 0.5);
        let (conv1_w, conv1_b) = (
            rand_vec(&mut seed, d * 3 * mels, 0.1),
            rand_vec(&mut seed, d, 0.05),
        );
        let conv1_gpu = Layer::f32(d, 3 * mels, &conv1_w, Some(&conv1_b), Upload::AtLoad).unwrap();
        let conv2_b = rand_vec(&mut seed, d, 0.05);
        let (conv2_w, conv2_gpu) = make_i8_bytes(&mut seed, d, 3 * d, -127, Some(&conv2_b));
        let embed_positions = rand_vec(&mut seed, t * d, 0.25);
        let (final_norm, norm_attn, norm_ffn) = (
            rand_norm(&mut seed, d, eps),
            rand_norm(&mut seed, d, eps),
            rand_norm(&mut seed, d, eps),
        );
        let qkv_b = rand_vec(&mut seed, 3 * d, 0.05);
        let (qkv_w, qkv_gpu) = make_i8_quant(&mut seed, 3 * d, d, 0.15, Some(&qkv_b));
        let out_b = rand_vec(&mut seed, d, 0.05);
        let (out_w, out_gpu) = make_i8_bytes(&mut seed, d, d, -128, Some(&out_b));
        let (fc1_w, fc1_gpu) = make_i8_quant(&mut seed, ffn, d, 0.12, None);
        let fc2_codes: Vec<i8> = (0..d * ffn)
            .map(|_| ((lcg(&mut seed) * 127.0).round() as i32).clamp(-127, 127) as i8)
            .collect();
        let fc2_scales_raw: Vec<f32> = (0..d * (ffn / 32))
            .map(|_| lcg(&mut seed).abs() * 0.02 + 1e-4)
            .collect();
        let fc2_b = rand_vec(&mut seed, d, 0.05);
        let fc2_i8 = Int8::from_q8_0(d, ffn, &fc2_codes, &fc2_scales_raw);
        let (fc2_words, fc2_scales) = fc2_i8.unpack_row_major_i8();
        let fc2_w = round_f16(fc2_i8.dequant_f32());
        let fc2_gpu = Layer::int8_words(
            d,
            ffn,
            fc2_i8.group(),
            &fc2_words,
            &fc2_scales,
            Some(&fc2_b),
            Upload::AtLoad,
        )
        .unwrap();

        let encoder = AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: d as u32,
                heads: heads as u32,
                ffn: ffn as u32,
                positions: t as u32,
                keep: 1,
            },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            vec![LayerUpload {
                norm_attn: (norm_attn.weight(), norm_attn.bias(), norm_attn.eps()),
                norm_ffn: (norm_ffn.weight(), norm_ffn.bias(), norm_ffn.eps()),
                qkv: Mat::from_layer(&qkv_gpu),
                out: Mat::from_layer(&out_gpu),
                fc1: Mat::from_layer(&fc1_gpu),
                fc2: Mat::from_layer(&fc2_gpu),
            }],
            (final_norm.weight(), final_norm.bias(), final_norm.eps()),
        )
        .expect("build int8 audio encoder");

        let ck0_b = rand_vec(&mut seed, 2 * d, 0.05);
        let (ck0_w, ck0_gpu) = make_i8_quant(&mut seed, 2 * d, d, 0.14, Some(&ck0_b));
        let (ck1_w, ck1_gpu) = make_i8_bytes(&mut seed, 2 * d, d, -128, None);
        encoder
            .attach_cross_kv(vec![Mat::from_layer(&ck0_gpu), Mat::from_layer(&ck1_gpu)])
            .expect("attach int8 cross_kv");

        let gpu_enc = encoder.encode(&mel).expect("encode int8").values;
        let gpu_fused = encoder
            .encode_cross_kv(&mel)
            .expect("encode_cross_kv int8")
            .values;
        let kv_len = t * 2 * d;
        assert_eq!(gpu_fused.len(), 2 * kv_len);

        let mut stem = cpu_conv_stem(
            &mel,
            frames,
            mels,
            t,
            d,
            (&conv1_w, Some(&conv1_b)),
            (&conv2_w, Some(&conv2_b)),
        );
        let layer = CpuLayer {
            norm_attn,
            qkv_w,
            qkv_b: Some(qkv_b),
            out_w,
            out_b: Some(out_b),
            norm_ffn,
            fc1_w,
            fc1_b: None,
            fc2_w,
            fc2_b: Some(fc2_b),
        };
        let cpu_enc = cpu_layers_ref(
            &mut stem,
            &embed_positions,
            &[layer],
            &final_norm,
            (t, d, heads, ffn),
        );
        // The reference has f32 activations. `int8_dot` quantizes them, and has
        // its own test with the CPU's quantized product.
        let int8_x = Gpu::get().is_ok_and(|g| !g.is_cuda() && g.wgpu().int8_dot_ops().is_some());
        let near = if int8_x { 0.2 } else { 4e-4 };
        assert_close(&gpu_enc, &cpu_enc, 5.0 * near, "int8_audio_encoder");
        assert_close(
            &gpu_fused[..kv_len],
            &fgemm::matmul_then(&cpu_enc, t, d, &ck0_w, 2 * d, Some(&ck0_b), false),
            5.0 * near,
            "int8_cross_kv_0",
        );
        assert_close(
            &gpu_fused[kv_len..],
            &fgemm::matmul_then(&cpu_enc, t, d, &ck1_w, 2 * d, None, false),
            5.0 * near,
            "int8_cross_kv_1",
        );
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 0);
    }
}
