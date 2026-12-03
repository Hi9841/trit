//! The full Whisper / Distil-Whisper / Breeze-ASR / Voxtral / MOSS audio encoder
//! on the GPU (`conv1 + GELU + conv2 + GELU + embed_positions + L pre-norm
//! self-attention/FFN layers + final norm`). Runs in one command buffer and one
//! queue submission from raw mel `[2 * positions, mels]` to `[positions, d]`.
//!
//! `flash_attn.wgsl` uses 15.75 KB (16,128 bytes) of workgroup shared memory
//! (`< 16 KB` WebGPU minimum) and uniform barriers; `conv_columns.wgsl`,
//! `layer_norm.wgsl`, and `residual_scale.wgsl` compile directly across backends,
//! while `gelu_exact.wgsl` comes from the adapter-gated `Gpu::gelu_pipeline()`.

use super::encoder::{
    dispatch_elem, dispatch_ln, layout, make_group, put, read_stamps, report_times, storage,
    uniform, Marks, Mat, MatKind, Quad, ScaleParams, SlotKind, LANE, STAMPS, STRIDE,
};
use super::{pipeline, read_buf, Gpu};
use crate::cpu::buf::Buf;
use parking_lot::Mutex;

const HEAD_DIM: u32 = 64;
const FLASH_BR: u32 = 16;
const FLASH_SHARED_BYTES: u64 = 16128; // 15.75 KB (< 16 KB)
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
const S_LN_FINAL: usize = 9;
const S_BASE: usize = 10;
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

struct SelectedGemm {
    pipe: wgpu::ComputePipeline,
    groups: (u32, u32),
}

fn select_gemm(
    gpu: &Gpu,
    mat: &Mat,
    rows: u32,
    limit: u32,
    who: &str,
) -> Result<SelectedGemm, String> {
    let k_vec4 = mat.k().is_multiple_of(4);
    let (pipe, (tile_m, tile_n)) = match mat.kind() {
        MatKind::F32 => match gpu.gemm_f32_vec4_pipeline() {
            Some(pipe) if k_vec4 => (pipe.clone(), super::VEC4_TILE),
            _ => (gpu.gemm_f32_pipeline().clone(), gpu.gemm_f32_tile()),
        },
        MatKind::F16 => match gpu.gemm_f16_vec4_pipeline() {
            Some(pipe) if k_vec4 => (pipe.clone(), super::VEC4_TILE),
            _ => (gpu.gemm_f16_pipeline().clone(), gpu.gemm_f16_tile()),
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
        groups: (gx, gy),
    })
}

struct GemmBind {
    pipe: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    groups: (u32, u32),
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
    kv_bytes: u64,
    total_elems: usize,
    total_bytes: u64,
    _params: wgpu::Buffer,
    layers: Vec<GemmBind>,
    staging: Option<wgpu::Buffer>,
}

struct Inner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    t: u32,
    d: u32,
    td: u32,
    mel_cells: usize,
    cells: usize,
    out_bytes: u64,
    conv1_cols_groups: (u32, u32),
    conv1_gelu_groups: (u32, u32),
    conv2_cols_groups: (u32, u32),
    conv2_gelu_groups: (u32, u32),
    flash_groups: (u32, u32),
    gelu_groups: (u32, u32),
    mel_buf: wgpu::Buffer,
    buf1: wgpu::Buffer,
    wide: wgpu::Buffer,
    staging: Option<wgpu::Buffer>,
    conv_cols_pipe: wgpu::ComputePipeline,
    ln_pipe: wgpu::ComputePipeline,
    res_pipe: wgpu::ComputePipeline,
    gelu_pipe: wgpu::ComputePipeline,
    flash_pipe: wgpu::ComputePipeline,
    conv1_cols: wgpu::BindGroup,
    conv1_gemm: GemmBind,
    gelu_conv1: wgpu::BindGroup,
    conv2_cols: wgpu::BindGroup,
    conv2_gemm: GemmBind,
    gelu_conv2: wgpu::BindGroup,
    res_embed: wgpu::BindGroup,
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

/// Resident single-submit GPU encoder for Whisper, Voxtral, and MOSS.
pub(crate) struct AudioEncoder {
    inner: Mutex<Inner>,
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
        let mel_cells = usize::try_from(mel_elems)
            .map_err(|_| "audio encoder mel shape overflows usize".to_string())?;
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

        let gpu = Gpu::get()?;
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
        let grid_2d = |elems: u32, what: &str| -> Result<(u32, u32), String> {
            let groups = elems.div_ceil(256);
            if groups == 0 {
                return Ok((1, 1));
            }
            let gx = groups.min(limit);
            let gy = groups.div_ceil(gx);
            if gx > limit || gy > limit {
                return Err(format!(
                    "audio encoder {what} dispatch {gx}x{gy} exceeds GPU workgroup limit {limit}"
                ));
            }
            Ok((gx, gy))
        };
        let res_groups = td.div_ceil(LANE);
        let flash_x = t.div_ceil(FLASH_BR);
        let flash_y = heads;
        let conv1_cols_groups = grid_2d(mel_elems, "conv1_cols")?;
        let conv1_gelu_groups = grid_2d(conv_h_elems, "conv1_gelu")?;
        let conv2_cols_groups = grid_2d(td, "conv2_cols")?;
        let conv2_gelu_groups = grid_2d(td, "conv2_gelu")?;
        let gelu_groups = if uploads.is_empty() {
            (1, 1)
        } else {
            grid_2d(gelu_elems, "gelu")?
        };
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

        // Build non-GEMM layouts and remaining shader pipelines.
        let conv_cols_layout = layout(
            device,
            &[SlotKind::Read, SlotKind::Write, SlotKind::Uniform],
            "trit-ae-conv-cols",
        );
        let ln_layout = layout(
            device,
            &[
                SlotKind::Read,
                SlotKind::Read,
                SlotKind::Read,
                SlotKind::Write,
                SlotKind::Uniform,
            ],
            "trit-ae-ln",
        );
        let residual_layout = layout(
            device,
            &[SlotKind::Write, SlotKind::Read, SlotKind::Uniform],
            "trit-ae-res",
        );
        let flash_layout = layout(
            device,
            &[SlotKind::Read, SlotKind::Write, SlotKind::Uniform],
            "trit-ae-flash",
        );
        let conv_cols_pipe = pipeline(
            device,
            &conv_cols_layout,
            include_str!("shaders/encoder/conv_columns.wgsl"),
            "conv_columns",
            "ae-conv-cols",
        )?;
        let ln_pipe = pipeline(
            device,
            &ln_layout,
            include_str!("shaders/encoder/layer_norm.wgsl"),
            "layer_norm",
            "ae-ln",
        )?;
        let res_pipe = pipeline(
            device,
            &residual_layout,
            include_str!("shaders/encoder/residual_scale.wgsl"),
            "residual_scale",
            "ae-res",
        )?;
        let flash_pipe = pipeline(
            device,
            &flash_layout,
            include_str!("shaders/encoder/flash_attn.wgsl"),
            "flash_attn",
            "ae-flash-attn",
        )?;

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
        put(
            &mut params_cpu,
            S_CONV1_COLS,
            &ConvColumnsParams {
                frames,
                channels: mels,
                out_frames: frames,
                stride: 1,
                grid_x: conv1_cols_groups.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        put(
            &mut params_cpu,
            S_CONV1_GEMM,
            &Quad {
                a: frames,
                b: conv1.n(),
                c: conv1.k(),
                d: conv1.flags(),
            },
        );
        put(
            &mut params_cpu,
            S_CONV1_GELU,
            &GeluParams {
                n: conv_h_elems,
                stride: conv1_gelu_groups.0,
                zero: 0,
                _pad: 0,
            },
        );
        put(
            &mut params_cpu,
            S_CONV2_COLS,
            &ConvColumnsParams {
                frames,
                channels: d,
                out_frames: t,
                stride: 2,
                grid_x: conv2_cols_groups.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        );
        put(
            &mut params_cpu,
            S_CONV2_GEMM,
            &Quad {
                a: t,
                b: conv2.n(),
                c: conv2.k(),
                d: conv2.flags(),
            },
        );
        put(
            &mut params_cpu,
            S_CONV2_GELU,
            &GeluParams {
                n: td,
                stride: conv2_gelu_groups.0,
                zero: 0,
                _pad: 0,
            },
        );
        put(
            &mut params_cpu,
            S_RES,
            &ScaleParams {
                n: td,
                scale: 1.0,
                pad0: 0,
                pad1: 0,
            },
        );
        put(
            &mut params_cpu,
            S_FLASH,
            &FlashAttnParams {
                t,
                d,
                heads,
                scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            },
        );
        put(
            &mut params_cpu,
            S_GELU,
            &GeluParams {
                n: gelu_elems,
                stride: gelu_groups.0,
                zero: 0,
                _pad: 0,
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
        let mel_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-ae-mel"),
            size: mel_bytes,
            usage: work_usage,
            mapped_at_creation: false,
        });
        let conv_h = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-ae-conv-h"),
            size: conv_h_bytes,
            usage: work_usage,
            mapped_at_creation: false,
        });
        let stream = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-ae-stream"),
            size: act_bytes,
            usage: work_usage,
            mapped_at_creation: false,
        });
        let buf1 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-ae-buf1"),
            size: act_bytes,
            usage: work_usage,
            mapped_at_creation: false,
        });
        let buf2 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-ae-buf2"),
            size: act_bytes,
            usage: work_usage,
            mapped_at_creation: false,
        });
        let wide = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trit-ae-wide"),
            size: wide_bytes,
            usage: work_usage,
            mapped_at_creation: false,
        });
        let staging = make_staging(device, act_bytes);

        let dummy = gpu.dummy();
        let gemm_layout = gpu.gemm_layout();
        let ternary_layout = gpu.ternary_layout();
        let bind_gemm =
            |mat: &Mat, sel: SelectedGemm, x: &wgpu::Buffer, y: &wgpu::Buffer, slot: usize| {
                let bias = mat.bias().unwrap_or(dummy);
                let group = match mat.kind() {
                    MatKind::Int8 => make_group(
                        device,
                        ternary_layout,
                        "trit-ae-int8",
                        &[
                            storage(0, x),
                            storage(1, mat.weight()),
                            storage(2, mat.scales().unwrap_or(dummy)),
                            storage(3, y),
                            storage(4, bias),
                            uniform(5, &params, slot),
                        ],
                    ),
                    MatKind::F32 | MatKind::F16 | MatKind::Ternary => make_group(
                        device,
                        gemm_layout,
                        "trit-ae-gemm",
                        &[
                            storage(0, x),
                            storage(1, mat.weight()),
                            storage(2, y),
                            storage(3, bias),
                            uniform(4, &params, slot),
                        ],
                    ),
                };
                GemmBind {
                    pipe: sel.pipe,
                    group,
                    groups: sel.groups,
                }
            };

        let conv1_cols = make_group(
            device,
            &conv_cols_layout,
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
            &conv_cols_layout,
            "trit-ae-conv2-cols",
            &[
                storage(0, &conv_h),
                storage(1, &wide),
                uniform(2, &params, S_CONV2_COLS),
            ],
        );
        let conv2_gemm = bind_gemm(&conv2, s_conv2, &wide, &stream, S_CONV2_GEMM);
        let gelu_conv2 = make_group(
            device,
            gpu.gelu_layout(),
            "trit-ae-conv2-gelu",
            &[storage(0, &stream), uniform(1, &params, S_CONV2_GELU)],
        );

        let res_embed = make_group(
            device,
            &residual_layout,
            "trit-ae-res-embed",
            &[
                storage(0, &stream),
                storage(1, &embed_buf),
                uniform(2, &params, S_RES),
            ],
        );
        let res_buf1 = make_group(
            device,
            &residual_layout,
            "trit-ae-res-buf1",
            &[
                storage(0, &stream),
                storage(1, &buf1),
                uniform(2, &params, S_RES),
            ],
        );
        let flash_bind = make_group(
            device,
            &flash_layout,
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
            &ln_layout,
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
                &ln_layout,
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
                &ln_layout,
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
            inner: Mutex::new(Inner {
                device: device.clone(),
                queue: gpu.queue().clone(),
                t,
                d,
                td,
                mel_cells,
                cells: td_usize,
                out_bytes: act_bytes,
                conv1_cols_groups,
                conv1_gelu_groups,
                conv2_cols_groups,
                conv2_gelu_groups,
                flash_groups: (flash_x, flash_y),
                gelu_groups,
                mel_buf,
                buf1,
                wide,
                staging: Some(staging),
                conv_cols_pipe,
                ln_pipe,
                res_pipe,
                gelu_pipe,
                flash_pipe,
                conv1_cols,
                conv1_gemm,
                gelu_conv1,
                conv2_cols,
                conv2_gemm,
                gelu_conv2,
                res_embed,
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
            }),
        })
    }

    #[cfg(test)]
    fn cross_kv_available(&self) -> bool {
        let inner = self.inner.lock();
        inner.cross_kv.is_some() && !inner.cross_kv_disabled
    }

    #[cfg(test)]
    fn has_cross_kv(&self) -> bool {
        self.inner.lock().cross_kv.is_some()
    }

    #[cfg(test)]
    fn has_cross_kv_staging(&self) -> bool {
        self.inner
            .lock()
            .cross_kv
            .as_ref()
            .is_some_and(|cross| cross.staging.is_some())
    }

    #[cfg(test)]
    fn fail_next_cross_kv(&self) {
        self.inner.lock().fail_next_cross_kv = true;
    }

    /// Attaches decoder `cross_kv` projections (`[2 * d, d]` weights) to run right
    /// after `ln_final` on `buf1`, writing through `wide` into one cross staging buffer.
    pub(crate) fn attach_cross_kv(&self, mats: Vec<Mat>) -> Result<(), String> {
        let mut inner = self.inner.lock();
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
        let t = inner.t;
        let d = inner.d;
        let two_d = 2u32
            .checked_mul(d)
            .ok_or_else(|| format!("audio encoder cross_kv width 2x{d} overflows"))?;
        let kv_elems = t
            .checked_mul(two_d)
            .ok_or_else(|| format!("audio encoder cross_kv shape {t}x{two_d} overflows"))?;
        let kv_bytes = u64::from(kv_elems)
            .checked_mul(4)
            .ok_or_else(|| "audio encoder cross_kv bytes overflow".to_string())?;
        let kv_elems_usize = usize::try_from(kv_elems)
            .map_err(|_| "audio encoder cross_kv shape overflows usize".to_string())?;
        let total_elems = kv_elems_usize
            .checked_mul(mats.len())
            .ok_or_else(|| "audio encoder cross_kv total elements overflow".to_string())?;
        let total_bytes = kv_bytes
            .checked_mul(mats.len() as u64)
            .ok_or_else(|| "audio encoder cross_kv total bytes overflow".to_string())?;
        let params_bytes = u64::try_from(
            mats.len()
                .checked_mul(STRIDE)
                .ok_or_else(|| "audio encoder cross_kv params overflow".to_string())?,
        )
        .map_err(|_| "audio encoder cross_kv params overflow u64".to_string())?;

        let gpu = Gpu::get()?;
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

        let dummy = gpu.dummy();
        let gemm_layout = gpu.gemm_layout();
        let ternary_layout = gpu.ternary_layout();
        let mut layers = Vec::with_capacity(mats.len());
        for (i, (mat, sel)) in mats.iter().zip(selected).enumerate() {
            let bias = mat.bias().unwrap_or(dummy);
            let group = match mat.kind() {
                MatKind::Int8 => make_group(
                    &inner.device,
                    ternary_layout,
                    "trit-ae-cross-int8",
                    &[
                        storage(0, &inner.buf1),
                        storage(1, mat.weight()),
                        storage(2, mat.scales().unwrap_or(dummy)),
                        storage(3, &inner.wide),
                        storage(4, bias),
                        uniform(5, &params, i),
                    ],
                ),
                MatKind::F32 | MatKind::F16 | MatKind::Ternary => make_group(
                    &inner.device,
                    gemm_layout,
                    "trit-ae-cross-gemm",
                    &[
                        storage(0, &inner.buf1),
                        storage(1, mat.weight()),
                        storage(2, &inner.wide),
                        storage(3, bias),
                        uniform(4, &params, i),
                    ],
                ),
            };
            layers.push(GemmBind {
                pipe: sel.pipe,
                group,
                groups: sel.groups,
            });
        }
        super::pop_scopes(scopes)?;
        inner.cross_kv = Some(CrossKv {
            kv_bytes,
            total_elems,
            total_bytes,
            _params: params,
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
    /// submission, returning `[positions, d]`.
    pub(crate) fn encode(&self, mel: &[f32]) -> Result<Buf, String> {
        self.inner.lock().run_internal(mel, false)
    }

    /// Runs the encoder followed by all attached decoder `cross_kv` projections in
    /// one command buffer and one queue submission, returning `L_dec` concatenated
    /// `[positions, 2 * d]` slices (`L_dec * positions * 2 * d` floats), or `None`
    /// when `cross_kv` is unattached, disabled, or GPU execution fails.
    pub(crate) fn try_encode_cross_kv(&self, mel: &[f32]) -> Option<Buf> {
        let mut inner = self.inner.lock();
        if inner.cross_kv_disabled || inner.cross_kv.is_none() {
            return None;
        }
        crate::gpu::try_run(|| inner.run_cross_kv_checked(mel))
    }

    /// Runs the encoder followed by all attached decoder `cross_kv` projections in
    /// one command buffer and one queue submission, returning `L_dec` concatenated
    /// `[positions, 2 * d]` slices (`L_dec * positions * 2 * d` floats).
    #[cfg(test)]
    fn encode_cross_kv(&self, mel: &[f32]) -> Result<Buf, String> {
        self.inner.lock().run_cross_kv_checked(mel)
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
    fn record_encoder_pass(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        marks: &mut Marks<'_>,
        mark_end: bool,
    ) {
        marks.at(pass, "conv_cols");
        pass.set_pipeline(&self.conv_cols_pipe);
        pass.set_bind_group(0, &self.conv1_cols, &[]);
        pass.dispatch_workgroups(self.conv1_cols_groups.0, self.conv1_cols_groups.1, 1);

        dispatch_gemm_marked(pass, &self.conv1_gemm, marks);

        marks.at(pass, "gelu");
        pass.set_pipeline(&self.gelu_pipe);
        pass.set_bind_group(0, &self.gelu_conv1, &[]);
        pass.dispatch_workgroups(self.conv1_gelu_groups.0, self.conv1_gelu_groups.1, 1);

        marks.at(pass, "conv_cols");
        pass.set_pipeline(&self.conv_cols_pipe);
        pass.set_bind_group(0, &self.conv2_cols, &[]);
        pass.dispatch_workgroups(self.conv2_cols_groups.0, self.conv2_cols_groups.1, 1);

        dispatch_gemm_marked(pass, &self.conv2_gemm, marks);

        marks.at(pass, "gelu");
        pass.set_pipeline(&self.gelu_pipe);
        pass.set_bind_group(0, &self.gelu_conv2, &[]);
        pass.dispatch_workgroups(self.conv2_gelu_groups.0, self.conv2_gelu_groups.1, 1);

        marks.at(pass, "res");
        dispatch_elem(pass, &self.res_pipe, &self.res_embed, self.td);
        for layer in &self.layers {
            marks.at(pass, "ln");
            dispatch_ln(pass, &self.ln_pipe, &layer.ln_attn, self.t);
            dispatch_gemm_marked(pass, &layer.qkv, marks);
            marks.at(pass, "flash_attn");
            pass.set_pipeline(&self.flash_pipe);
            pass.set_bind_group(0, &self.flash_bind, &[]);
            pass.dispatch_workgroups(self.flash_groups.0, self.flash_groups.1, 1);
            dispatch_gemm_marked(pass, &layer.out, marks);
            marks.at(pass, "res");
            dispatch_elem(pass, &self.res_pipe, &self.res_buf1, self.td);
            marks.at(pass, "ln");
            dispatch_ln(pass, &self.ln_pipe, &layer.ln_ffn, self.t);
            dispatch_gemm_marked(pass, &layer.fc1, marks);
            marks.at(pass, "gelu");
            pass.set_pipeline(&self.gelu_pipe);
            pass.set_bind_group(0, &self.gelu_bind, &[]);
            pass.dispatch_workgroups(self.gelu_groups.0, self.gelu_groups.1, 1);
            dispatch_gemm_marked(pass, &layer.fc2, marks);
            marks.at(pass, "res");
            dispatch_elem(pass, &self.res_pipe, &self.res_buf1, self.td);
        }
        marks.at(pass, "ln");
        dispatch_ln(pass, &self.ln_pipe, &self.ln_final, self.t);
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

    fn run_cross_kv_checked(&mut self, mel: &[f32]) -> Result<Buf, String> {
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

    fn run_internal(&mut self, mel: &[f32], want_cross_kv: bool) -> Result<Buf, String> {
        if mel.len() != self.mel_cells {
            return Err(format!(
                "audio encoder mel has {} values, expected {}",
                mel.len(),
                self.mel_cells
            ));
        }
        let (read_bytes, read_elems) = if want_cross_kv {
            if self.cross_kv_disabled {
                return Err("audio encoder cross_kv is disabled".into());
            }
            let Some(cross) = &self.cross_kv else {
                return Err("audio encoder cross_kv is not attached".into());
            };
            (cross.total_bytes, cross.total_elems)
        } else {
            (self.out_bytes, self.cells)
        };

        let scopes = super::push_scopes(&self.device);
        let staging = if want_cross_kv {
            self.cross_kv
                .as_mut()
                .and_then(|cross| cross.staging.take())
                .unwrap_or_else(|| {
                    make_staging_labeled(&self.device, read_bytes, "trit-ae-cross-staging")
                })
        } else {
            self.staging.take().unwrap_or_else(|| {
                make_staging_labeled(&self.device, read_bytes, "trit-ae-staging")
            })
        };
        self.queue
            .write_buffer(&self.mel_buf, 0, bytemuck::cast_slice(mel));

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
                    pass.set_pipeline(&gemm.pipe);
                    pass.set_bind_group(0, &gemm.group, &[]);
                    pass.dispatch_workgroups(gemm.groups.0, gemm.groups.1, 1);
                    if idx + 1 == cross.layers.len() {
                        marks.at(&mut pass, "end");
                    }
                }
                encoder.copy_buffer_to_buffer(
                    &self.wide,
                    0,
                    &staging,
                    idx as u64 * cross.kv_bytes,
                    cross.kv_bytes,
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
        out
    }
}

fn dispatch_gemm_marked(pass: &mut wgpu::ComputePass<'_>, gemm: &GemmBind, marks: &mut Marks<'_>) {
    marks.at(pass, "gemm");
    pass.set_pipeline(&gemm.pipe);
    pass.set_bind_group(0, &gemm.group, &[]);
    pass.dispatch_workgroups(gemm.groups.0, gemm.groups.1, 1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::fgemm;
    use crate::gpu::{Layer, Upload};
    use crate::layers::{add_into, attention, conv_columns, Gelu, Norm};

    fn gpu_required() -> bool {
        std::env::var("TRIT_TEST_REQUIRE_GPU").as_deref() == Ok("1")
    }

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

    fn run_flash_attn_gpu(gpu: &Gpu, qkv: &[f32], t: u32, heads: u32) -> Result<Buf, String> {
        let device = gpu.device();
        let d = heads * HEAD_DIM;
        let flash_layout = layout(
            device,
            &[SlotKind::Read, SlotKind::Write, SlotKind::Uniform],
            "trit-flash-test",
        );
        let flash_pipe = pipeline(
            device,
            &flash_layout,
            include_str!("shaders/encoder/flash_attn.wgsl"),
            "flash_attn",
            "ae-flash-test",
        )?;
        let qkv_buf = gpu.upload("flash-test-qkv", bytemuck::cast_slice(qkv))?;
        let out_cells = t as usize * d as usize;
        let out_bytes = out_cells as u64 * 4;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flash-test-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = make_staging(device, out_bytes);
        let params_bytes = FlashAttnParams {
            t,
            d,
            heads,
            scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        };
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flash-test-params"),
            size: STRIDE as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue()
            .write_buffer(&params_buf, 0, bytemuck::bytes_of(&params_bytes));
        let group = make_group(
            device,
            &flash_layout,
            "flash-test-group",
            &[
                storage(0, &qkv_buf),
                storage(1, &out_buf),
                uniform(2, &params_buf, 0),
            ],
        );
        let scopes = super::super::push_scopes(device);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("flash-test"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("flash-test"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&flash_pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(t.div_ceil(FLASH_BR), heads, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
        gpu.queue().submit([encoder.finish()]);
        let result = read_buf(&staging, out_bytes, out_cells);
        super::super::pop_scopes(scopes)?;
        result
    }

    #[test]
    fn flash_attn_matches_cpu_with_non_multiple_tail() {
        let _guard = super::super::test_lock();
        let Ok(gpu) = Gpu::get() else {
            assert!(!gpu_required(), "expected a live GPU for flash_attn test");
            return;
        };
        super::super::FAILURES.store(0, std::sync::atomic::Ordering::SeqCst);

        let mut seed = 0xa11c_e001_5eed_1234u64;
        for (t, heads, scale_in) in [
            (1500usize, 6usize, 2.5f32),
            (37usize, 3usize, 6.0f32),
            (33usize, 2usize, 5.0f32),
            (1usize, 2usize, 4.0f32),
        ] {
            let d = heads * HEAD_DIM as usize;
            let qkv: Vec<f32> = (0..t * 3 * d).map(|_| lcg(&mut seed) * scale_in).collect();
            let got =
                super::super::try_run(|| run_flash_attn_gpu(gpu, &qkv, t as u32, heads as u32))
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
            0,
            "flash_attn recorded unexpected GPU failures"
        );
    }

    fn run_conv_columns_gpu(
        gpu: &Gpu,
        x: &[f32],
        frames: u32,
        channels: u32,
        out_frames: u32,
        stride: u32,
        grid_x: Option<u32>,
    ) -> Result<Buf, String> {
        let device = gpu.device();
        let cols_layout = layout(
            device,
            &[SlotKind::Read, SlotKind::Write, SlotKind::Uniform],
            "trit-conv-cols-test",
        );
        let cols_pipe = pipeline(
            device,
            &cols_layout,
            include_str!("shaders/encoder/conv_columns.wgsl"),
            "conv_columns",
            "ae-conv-cols-test",
        )?;
        let x_buf = gpu.upload("conv-cols-test-x", bytemuck::cast_slice(x))?;
        let out_cells = out_frames as usize * channels as usize * 3;
        let out_bytes = out_cells as u64 * 4;
        let y_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("conv-cols-test-y"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = make_staging(device, out_bytes);
        let limit = device.limits().max_compute_workgroups_per_dimension;
        let total = out_frames * channels;
        let groups = total.div_ceil(256).max(1);
        let gx = grid_x.unwrap_or_else(|| groups.min(limit)).max(1);
        let gy = groups.div_ceil(gx);
        let params_bytes = ConvColumnsParams {
            frames,
            channels,
            out_frames,
            stride,
            grid_x: gx,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("conv-cols-test-params"),
            size: STRIDE as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue()
            .write_buffer(&params_buf, 0, bytemuck::bytes_of(&params_bytes));
        let group = make_group(
            device,
            &cols_layout,
            "conv-cols-test-group",
            &[
                storage(0, &x_buf),
                storage(1, &y_buf),
                uniform(2, &params_buf, 0),
            ],
        );
        let scopes = super::super::push_scopes(device);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("conv-cols-test"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("conv-cols-test"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cols_pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        encoder.copy_buffer_to_buffer(&y_buf, 0, &staging, 0, out_bytes);
        gpu.queue().submit([encoder.finish()]);
        let result = read_buf(&staging, out_bytes, out_cells);
        super::super::pop_scopes(scopes)?;
        result
    }

    #[test]
    fn conv_columns_matches_cpu() {
        let _guard = super::super::test_lock();
        let Ok(gpu) = Gpu::get() else {
            assert!(!gpu_required(), "expected a live GPU for conv_columns test");
            return;
        };
        super::super::FAILURES.store(0, std::sync::atomic::Ordering::SeqCst);

        let mut seed = 0xc011_ca11_5eed_4321u64;
        for (frames, channels, out_frames, stride, grid_x) in [
            (3000usize, 80usize, 3000usize, 1usize, None),
            (3000, 192, 1500, 2, None),
            (37, 80, 19, 2, Some(3u32)),
        ] {
            let x: Vec<f32> = (0..frames * channels)
                .map(|_| lcg(&mut seed) * 2.0)
                .collect();
            let got = super::super::try_run(|| {
                run_conv_columns_gpu(
                    gpu,
                    &x,
                    frames as u32,
                    channels as u32,
                    out_frames as u32,
                    stride as u32,
                    grid_x,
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
            0,
            "conv_columns recorded unexpected GPU failures"
        );
    }

    #[test]
    fn resident_audio_encoder_matches_cpu() {
        let _guard = super::super::test_lock();
        let Ok(gpu) = Gpu::get() else {
            assert!(
                !gpu_required(),
                "expected a live GPU for audio_encoder test"
            );
            return;
        };
        if gpu.gelu_pipeline().is_none() {
            assert!(
                !gpu_required(),
                "expected exact GELU pipeline on {} for audio_encoder test",
                gpu.path()
            );
            return;
        }
        super::super::FAILURES.store(0, std::sync::atomic::Ordering::SeqCst);

        let mels = 80usize;
        let t = 1500usize;
        let frames = 2 * t;
        let d = 192usize;
        let heads = 3usize;
        let ffn = 768usize;
        let eps = 1e-5f32;
        let mut seed = 0xdead_beef_cafe_7777u64;

        let mel: Vec<f32> = (0..frames * mels).map(|_| lcg(&mut seed) * 0.5).collect();
        let conv1_w: Vec<f32> = (0..d * 3 * mels).map(|_| lcg(&mut seed) * 0.1).collect();
        let conv1_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.05).collect();
        let conv2_w: Vec<f32> = (0..d * 3 * d).map(|_| lcg(&mut seed) * 0.08).collect();
        let conv2_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.05).collect();
        let embed_positions: Vec<f32> = (0..t * d).map(|_| lcg(&mut seed) * 0.25).collect();
        let final_w: Vec<f32> = (0..d).map(|_| 0.8 + lcg(&mut seed) * 0.3).collect();
        let final_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.1).collect();

        let conv1_gpu = Layer::f32(d, 3 * mels, &conv1_w, Some(&conv1_b), Upload::AtLoad).unwrap();
        let conv2_gpu = Layer::f32(d, 3 * d, &conv2_w, Some(&conv2_b), Upload::AtLoad).unwrap();

        struct CpuLayer {
            norm_attn: Norm,
            qkv_w: Vec<f32>,
            qkv_b: Vec<f32>,
            out_w: Vec<f32>,
            out_b: Vec<f32>,
            norm_ffn: Norm,
            fc1_w: Vec<f32>,
            fc1_b: Vec<f32>,
            fc2_w: Vec<f32>,
            fc2_b: Vec<f32>,
        }

        let mut cpu_layers = Vec::new();
        let mut gpu_uploads = Vec::new();
        for _ in 0..2 {
            let aw: Vec<f32> = (0..d).map(|_| 0.8 + lcg(&mut seed) * 0.3).collect();
            let ab: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.1).collect();
            let qkv_w: Vec<f32> = (0..3 * d * d).map(|_| lcg(&mut seed) * 0.15).collect();
            let qkv_b: Vec<f32> = (0..3 * d).map(|_| lcg(&mut seed) * 0.05).collect();
            let out_w: Vec<f32> = (0..d * d).map(|_| lcg(&mut seed) * 0.15).collect();
            let out_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.05).collect();
            let fw: Vec<f32> = (0..d).map(|_| 0.8 + lcg(&mut seed) * 0.3).collect();
            let fb: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.1).collect();
            let fc1_w: Vec<f32> = (0..ffn * d).map(|_| lcg(&mut seed) * 0.12).collect();
            let fc1_b: Vec<f32> = (0..ffn).map(|_| lcg(&mut seed) * 0.05).collect();
            let fc2_w: Vec<f32> = (0..d * ffn).map(|_| lcg(&mut seed) * 0.12).collect();
            let fc2_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.05).collect();

            let qkv_gpu = Layer::f32(3 * d, d, &qkv_w, Some(&qkv_b), Upload::AtLoad).unwrap();
            let out_gpu = Layer::f32(d, d, &out_w, Some(&out_b), Upload::AtLoad).unwrap();
            let fc1_gpu = Layer::f32(ffn, d, &fc1_w, Some(&fc1_b), Upload::AtLoad).unwrap();
            let fc2_gpu = Layer::f32(d, ffn, &fc2_w, Some(&fc2_b), Upload::AtLoad).unwrap();

            let cl = CpuLayer {
                norm_attn: Norm::new(aw, ab, eps),
                qkv_w,
                qkv_b,
                out_w,
                out_b,
                norm_ffn: Norm::new(fw, fb, eps),
                fc1_w,
                fc1_b,
                fc2_w,
                fc2_b,
            };
            cpu_layers.push(cl);
            gpu_uploads.push((qkv_gpu, out_gpu, fc1_gpu, fc2_gpu));
        }

        let uploads: Vec<LayerUpload<'_>> = cpu_layers
            .iter()
            .zip(&gpu_uploads)
            .map(|(c, (qkv, out, fc1, fc2))| LayerUpload {
                norm_attn: (c.norm_attn.weight(), c.norm_attn.bias(), c.norm_attn.eps()),
                norm_ffn: (c.norm_ffn.weight(), c.norm_ffn.bias(), c.norm_ffn.eps()),
                qkv: Mat::from_layer(qkv),
                out: Mat::from_layer(out),
                fc1: Mat::from_layer(fc1),
                fc2: Mat::from_layer(fc2),
            })
            .collect();

        let final_norm = Norm::new(final_w, final_b, eps);
        let encoder = AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: d as u32,
                heads: heads as u32,
                ffn: ffn as u32,
                positions: t as u32,
            },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            uploads,
            (final_norm.weight(), final_norm.bias(), final_norm.eps()),
        )
        .expect("build resident audio encoder");

        let got = encoder.encode(&mel).expect("encode resident audio encoder");

        let mut want = {
            let mut h = {
                let cols = conv_columns(&mel, (frames, mels), (3, 1, 1), frames);
                fgemm::matmul_then(&cols, frames, 3 * mels, &conv1_w, d, Some(&conv1_b), false)
            };
            Gelu::Exact.apply(&mut h, d);
            let cols = conv_columns(&h, (frames, d), (3, 2, 1), t);
            fgemm::matmul_then(&cols, t, 3 * d, &conv2_w, d, Some(&conv2_b), false)
        };
        Gelu::Exact.apply(&mut want, d);

        let stem_out = want.to_vec();
        let mut normed = cpu_layers[0]
            .norm_attn
            .residual(&mut want, &embed_positions, 1.0);
        for (i, layer) in cpu_layers.iter().enumerate() {
            let qkv = fgemm::matmul_then(
                &normed,
                t,
                d,
                &layer.qkv_w,
                3 * d,
                Some(&layer.qkv_b),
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
                fgemm::matmul_then(&att, t, d, &layer.out_w, d, Some(&layer.out_b), false);
            let normed_ffn = layer.norm_ffn.residual(&mut want, &att_out, 1.0);
            let mut hidden = fgemm::matmul_then(
                &normed_ffn,
                t,
                d,
                &layer.fc1_w,
                ffn,
                Some(&layer.fc1_b),
                false,
            );
            Gelu::Exact.apply(&mut hidden, ffn);
            let ffn_out =
                fgemm::matmul_then(&hidden, t, ffn, &layer.fc2_w, d, Some(&layer.fc2_b), false);
            normed = match cpu_layers.get(i + 1) {
                Some(next) => next.norm_attn.residual(&mut want, &ffn_out, 1.0),
                None => final_norm.residual(&mut want, &ffn_out, 1.0),
            };
        }
        assert_close(&got, &normed, 1e-3, "resident_audio_encoder_2layer");

        // Also verify 0-layer path matches conv stem + add_into + final norm, and invalid shapes are rejected.
        let empty = AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: d as u32,
                heads: heads as u32,
                ffn: ffn as u32,
                positions: t as u32,
            },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            Vec::new(),
            (final_norm.weight(), final_norm.bias(), final_norm.eps()),
        )
        .expect("build empty audio encoder");
        let got_empty = empty.encode(&mel).expect("encode empty audio encoder");
        let mut want_empty = stem_out;
        add_into(&mut want_empty, &embed_positions);
        let want_empty = final_norm.apply(&want_empty, d);
        assert_close(
            &got_empty,
            &want_empty,
            1e-4,
            "resident_audio_encoder_0layer",
        );

        assert!(empty.encode(&mel[..mel.len() - 1]).is_err());

        let bad_conv1 = Layer::f32(
            128,
            3 * mels,
            &vec![0.0; 128 * 3 * mels],
            None,
            Upload::AtLoad,
        )
        .unwrap();
        let bad_conv2 = Layer::f32(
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
            },
            Mat::from_layer(&bad_conv1),
            Mat::from_layer(&bad_conv2),
            &vec![0.0; 16 * 128],
            Vec::new(),
            (&vec![1.0; 128], &vec![0.0; 128], eps),
        )
        .is_err());

        assert!(AudioEncoder::build(
            Cfg {
                mels: 0,
                d: d as u32,
                heads: heads as u32,
                ffn: ffn as u32,
                positions: t as u32,
            },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            Vec::new(),
            (final_norm.weight(), final_norm.bias(), final_norm.eps()),
        )
        .is_err());

        assert!(AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: d as u32,
                heads: heads as u32,
                ffn: ffn as u32,
                positions: t as u32,
            },
            Mat::from_layer(&conv2_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            Vec::new(),
            (final_norm.weight(), final_norm.bias(), final_norm.eps()),
        )
        .is_err());

        assert_eq!(
            super::super::FAILURES.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "resident_audio_encoder recorded unexpected GPU failures"
        );
    }

    #[test]
    fn resident_audio_encoder_cross_kv_matches_separate_encode() {
        let _guard = super::super::test_lock();
        let Ok(gpu) = Gpu::get() else {
            assert!(
                !gpu_required(),
                "expected a live GPU for audio_encoder cross_kv test"
            );
            return;
        };
        if gpu.gelu_pipeline().is_none() {
            assert!(
                !gpu_required(),
                "expected exact GELU pipeline on {} for audio_encoder cross_kv test",
                gpu.path()
            );
            return;
        }
        super::super::FAILURES.store(0, std::sync::atomic::Ordering::SeqCst);

        let mels = 80usize;
        let t = 65usize;
        let frames = 2 * t;
        let d = 128usize;
        let heads = 2usize;
        let ffn = 512usize;
        let eps = 1e-5f32;
        let mut seed = 0xfeed_face_cafe_2026u64;

        let mel: Vec<f32> = (0..frames * mels).map(|_| lcg(&mut seed) * 0.5).collect();
        let conv1_w: Vec<f32> = (0..d * 3 * mels).map(|_| lcg(&mut seed) * 0.1).collect();
        let conv1_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.05).collect();
        let conv2_w: Vec<f32> = (0..d * 3 * d).map(|_| lcg(&mut seed) * 0.08).collect();
        let conv2_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.05).collect();
        let embed_positions: Vec<f32> = (0..t * d).map(|_| lcg(&mut seed) * 0.25).collect();
        let final_w: Vec<f32> = (0..d).map(|_| 0.8 + lcg(&mut seed) * 0.3).collect();
        let final_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.1).collect();

        let conv1_gpu = Layer::f32(d, 3 * mels, &conv1_w, Some(&conv1_b), Upload::AtLoad).unwrap();
        let conv2_gpu = Layer::f32(d, 3 * d, &conv2_w, Some(&conv2_b), Upload::AtLoad).unwrap();

        let aw: Vec<f32> = (0..d).map(|_| 0.8 + lcg(&mut seed) * 0.3).collect();
        let ab: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.1).collect();
        let qkv_w: Vec<f32> = (0..3 * d * d).map(|_| lcg(&mut seed) * 0.15).collect();
        let qkv_b: Vec<f32> = (0..3 * d).map(|_| lcg(&mut seed) * 0.05).collect();
        let out_w: Vec<f32> = (0..d * d).map(|_| lcg(&mut seed) * 0.15).collect();
        let out_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.05).collect();
        let fw: Vec<f32> = (0..d).map(|_| 0.8 + lcg(&mut seed) * 0.3).collect();
        let fb: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.1).collect();
        let fc1_w: Vec<f32> = (0..ffn * d).map(|_| lcg(&mut seed) * 0.12).collect();
        let fc1_b: Vec<f32> = (0..ffn).map(|_| lcg(&mut seed) * 0.05).collect();
        let fc2_w: Vec<f32> = (0..d * ffn).map(|_| lcg(&mut seed) * 0.12).collect();
        let fc2_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.05).collect();

        let qkv_gpu = Layer::f32(3 * d, d, &qkv_w, Some(&qkv_b), Upload::AtLoad).unwrap();
        let out_gpu = Layer::f32(d, d, &out_w, Some(&out_b), Upload::AtLoad).unwrap();
        let fc1_gpu = Layer::f32(ffn, d, &fc1_w, Some(&fc1_b), Upload::AtLoad).unwrap();
        let fc2_gpu = Layer::f32(d, ffn, &fc2_w, Some(&fc2_b), Upload::AtLoad).unwrap();

        let norm_attn = Norm::new(aw, ab, eps);
        let norm_ffn = Norm::new(fw, fb, eps);
        let final_norm = Norm::new(final_w, final_b, eps);

        let encoder = AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: d as u32,
                heads: heads as u32,
                ffn: ffn as u32,
                positions: t as u32,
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
        .expect("build audio encoder");

        assert!(!encoder.has_cross_kv());
        assert!(encoder.encode_cross_kv(&mel).is_err());

        // Mix F32 with bias, F16 without bias, and F16 with bias across 3 decoder layers.
        let ck0_w: Vec<f32> = (0..2 * d * d).map(|_| lcg(&mut seed) * 0.14).collect();
        let ck0_b: Vec<f32> = (0..2 * d).map(|_| lcg(&mut seed) * 0.05).collect();
        let ck1_w_raw: Vec<f32> = (0..2 * d * d).map(|_| lcg(&mut seed) * 0.14).collect();
        let ck1_bits: Vec<u16> = ck1_w_raw
            .iter()
            .map(|&v| crate::cpu::tensors::f32_to_f16(v))
            .collect();
        let ck1_w: Vec<f32> = ck1_bits
            .iter()
            .map(|&h| crate::cpu::tensors::f16_to_f32(h))
            .collect();
        let ck2_w_raw: Vec<f32> = (0..2 * d * d).map(|_| lcg(&mut seed) * 0.14).collect();
        let ck2_bits: Vec<u16> = ck2_w_raw
            .iter()
            .map(|&v| crate::cpu::tensors::f32_to_f16(v))
            .collect();
        let ck2_w: Vec<f32> = ck2_bits
            .iter()
            .map(|&h| crate::cpu::tensors::f16_to_f32(h))
            .collect();
        let ck2_b: Vec<f32> = (0..2 * d).map(|_| lcg(&mut seed) * 0.05).collect();

        let ck0 = Layer::f32(2 * d, d, &ck0_w, Some(&ck0_b), Upload::AtLoad).unwrap();
        let ck1 = Layer::f16_bits(2 * d, d, &ck1_bits, None, Upload::AtLoad).unwrap();
        let ck2 = Layer::f16_bits(2 * d, d, &ck2_bits, Some(&ck2_b), Upload::AtLoad).unwrap();

        // Reject shape mismatches and ternary weights cleanly without corrupting state.
        let wrong_n = Layer::f32(d, d, &vec![0.0; d * d], None, Upload::AtLoad).unwrap();
        let wrong_k = Layer::f32(
            2 * d,
            d + 4,
            &vec![0.0; 2 * d * (d + 4)],
            None,
            Upload::AtLoad,
        )
        .unwrap();
        assert!(encoder
            .attach_cross_kv(vec![Mat::from_layer(&wrong_n)])
            .is_err());
        assert!(!encoder.has_cross_kv());
        assert!(encoder
            .attach_cross_kv(vec![Mat::from_layer(&wrong_k)])
            .is_err());
        assert!(!encoder.has_cross_kv());

        let codes = vec![0x5555_5555u32; 2 * d * (d / 16)];
        let scales = vec![1.0f32; 2 * d * (d / 128)];
        if let Ok(ternary_layer) = Layer::ternary(2 * d, d, &codes, &scales, None) {
            assert!(encoder
                .attach_cross_kv(vec![Mat::from_layer(&ternary_layer)])
                .is_err());
            assert!(!encoder.has_cross_kv());
        }

        let sep_enc = encoder.encode(&mel).expect("separate encode");

        encoder
            .attach_cross_kv(vec![
                Mat::from_layer(&ck0),
                Mat::from_layer(&ck1),
                Mat::from_layer(&ck2),
            ])
            .expect("attach cross_kv");
        assert!(encoder.has_cross_kv());

        // Failed re-attach must preserve the existing valid attachment.
        assert!(encoder
            .attach_cross_kv(vec![Mat::from_layer(&wrong_n)])
            .is_err());
        assert!(encoder.has_cross_kv());

        // Invalid mel length must return Err without poisoning subsequent calls.
        assert!(encoder.encode_cross_kv(&mel[..mel.len() - 1]).is_err());

        let fused = encoder.encode_cross_kv(&mel).expect("encode_cross_kv");
        let kv_len = t * 2 * d;
        assert_eq!(fused.len(), 3 * kv_len);

        let sep0 = ck0.forward(&sep_enc, t, false).expect("sep ck0");
        let sep1 = ck1.forward(&sep_enc, t, false).expect("sep ck1");
        let sep2 = ck2.forward(&sep_enc, t, false).expect("sep ck2");
        assert_close(&fused[..kv_len], &sep0, 1e-4, "cross_kv_gpu_layer0");
        assert_close(
            &fused[kv_len..2 * kv_len],
            &sep1,
            1e-4,
            "cross_kv_gpu_layer1",
        );
        assert_close(&fused[2 * kv_len..], &sep2, 1e-4, "cross_kv_gpu_layer2");

        // Compare against pure CPU encoder + cross_kv reference.
        let mut cpu_x = {
            let mut h = {
                let cols = conv_columns(&mel, (frames, mels), (3, 1, 1), frames);
                fgemm::matmul_then(&cols, frames, 3 * mels, &conv1_w, d, Some(&conv1_b), false)
            };
            Gelu::Exact.apply(&mut h, d);
            let cols = conv_columns(&h, (frames, d), (3, 2, 1), t);
            fgemm::matmul_then(&cols, t, 3 * d, &conv2_w, d, Some(&conv2_b), false)
        };
        Gelu::Exact.apply(&mut cpu_x, d);
        let normed = norm_attn.residual(&mut cpu_x, &embed_positions, 1.0);
        let qkv = fgemm::matmul_then(&normed, t, d, &qkv_w, 3 * d, Some(&qkv_b), false);
        let att = attention(
            (&qkv, 3 * d),
            (&qkv[d..], 3 * d),
            (&qkv[2 * d..], 3 * d),
            (t, t),
            (d, heads, heads),
            false,
        );
        let att_out = fgemm::matmul_then(&att, t, d, &out_w, d, Some(&out_b), false);
        let normed_ffn = norm_ffn.residual(&mut cpu_x, &att_out, 1.0);
        let mut hidden = fgemm::matmul_then(&normed_ffn, t, d, &fc1_w, ffn, Some(&fc1_b), false);
        Gelu::Exact.apply(&mut hidden, ffn);
        let ffn_out = fgemm::matmul_then(&hidden, t, ffn, &fc2_w, d, Some(&fc2_b), false);
        let cpu_enc = final_norm.residual(&mut cpu_x, &ffn_out, 1.0);

        let cpu0 = fgemm::matmul_then(&cpu_enc, t, d, &ck0_w, 2 * d, Some(&ck0_b), false);
        let cpu1 = fgemm::matmul_then(&cpu_enc, t, d, &ck1_w, 2 * d, None, false);
        let cpu2 = fgemm::matmul_then(&cpu_enc, t, d, &ck2_w, 2 * d, Some(&ck2_b), false);
        assert_close(&fused[..kv_len], &cpu0, 2e-3, "cross_kv_cpu_layer0");
        assert_close(
            &fused[kv_len..2 * kv_len],
            &cpu1,
            2e-3,
            "cross_kv_cpu_layer1",
        );
        assert_close(&fused[2 * kv_len..], &cpu2, 2e-3, "cross_kv_cpu_layer2");

        // Regular `encode` stays untouched for Voxtral / MOSS and after detach.
        let enc_after = encoder.encode(&mel).expect("encode while attached");
        assert_close(&enc_after, &sep_enc, 1e-6, "encode_while_attached");

        encoder
            .attach_cross_kv(Vec::new())
            .expect("detach cross_kv");
        assert!(!encoder.has_cross_kv());
        assert!(encoder.encode_cross_kv(&mel).is_err());
        let enc_detached = encoder.encode(&mel).expect("encode after detach");
        assert_close(&enc_detached, &sep_enc, 1e-6, "encode_after_detach");

        assert_eq!(
            super::super::FAILURES.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "resident_audio_encoder_cross_kv recorded unexpected GPU failures"
        );
    }

    #[test]
    fn resident_audio_encoder_cross_kv_disables_after_three_failures() {
        use std::sync::atomic::Ordering;
        let _guard = super::super::test_lock();
        let Ok(gpu) = Gpu::get() else {
            assert!(
                !gpu_required(),
                "expected a live GPU for audio_encoder cross_kv failure-latch test"
            );
            return;
        };
        if gpu.gelu_pipeline().is_none() {
            assert!(
                !gpu_required(),
                "expected exact GELU pipeline on {} for audio_encoder cross_kv failure-latch test",
                gpu.path()
            );
            return;
        }
        super::super::FAILURES.store(0, Ordering::SeqCst);

        let mels = 80usize;
        let t = 16usize;
        let frames = 2 * t;
        let d = 64usize;
        let heads = 1usize;
        let ffn = 256usize;
        let eps = 1e-5f32;
        let mut seed = 0x9988_7766_5544_3322u64;

        let mel: Vec<f32> = (0..frames * mels).map(|_| lcg(&mut seed) * 0.5).collect();
        let conv1_gpu = Layer::f32(
            d,
            3 * mels,
            &(0..d * 3 * mels)
                .map(|_| lcg(&mut seed) * 0.1)
                .collect::<Vec<_>>(),
            None,
            Upload::AtLoad,
        )
        .unwrap();
        let conv2_gpu = Layer::f32(
            d,
            3 * d,
            &(0..d * 3 * d)
                .map(|_| lcg(&mut seed) * 0.1)
                .collect::<Vec<_>>(),
            None,
            Upload::AtLoad,
        )
        .unwrap();
        let embed_positions: Vec<f32> = (0..t * d).map(|_| lcg(&mut seed) * 0.2).collect();
        let final_norm = Norm::new(vec![1.0; d], vec![0.0; d], eps);

        let encoder = AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: d as u32,
                heads: heads as u32,
                ffn: ffn as u32,
                positions: t as u32,
            },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            Vec::new(),
            (final_norm.weight(), final_norm.bias(), final_norm.eps()),
        )
        .expect("build audio encoder");

        // Unattached `try_encode_cross_kv` returns `None` without incrementing or resetting `FAILURES`.
        super::super::FAILURES.store(1, Ordering::SeqCst);
        assert!(encoder.try_encode_cross_kv(&mel).is_none());
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 1);
        super::super::FAILURES.store(0, Ordering::SeqCst);

        let ck0_w: Vec<f32> = (0..2 * d * d).map(|_| lcg(&mut seed) * 0.1).collect();
        let ck0 = Layer::f32(2 * d, d, &ck0_w, None, Upload::AtLoad).unwrap();
        encoder
            .attach_cross_kv(vec![Mat::from_layer(&ck0)])
            .expect("attach cross_kv");
        assert!(encoder.cross_kv_available());
        assert!(encoder.has_cross_kv_staging());

        for step in 0..MAX_CROSS_KV_FAILURES {
            encoder.fail_next_cross_kv();
            assert!(
                encoder.try_encode_cross_kv(&mel).is_none(),
                "simulated failure {step} should fail try_encode_cross_kv"
            );
            assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 1);

            let expect_available = step + 1 < MAX_CROSS_KV_FAILURES;
            assert_eq!(encoder.cross_kv_available(), expect_available);
            if !expect_available {
                assert!(!encoder.has_cross_kv_staging());
                // Calling `try_encode_cross_kv` after the breaker trips must neither increment nor reset `FAILURES`.
                assert!(encoder.try_encode_cross_kv(&mel).is_none());
                assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 1);
            }

            // Fallback `encode` resets global `FAILURES`, and must NOT reset cross_kv latch.
            let _fallback =
                super::super::try_run(|| encoder.encode(&mel)).expect("fallback encode");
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

        // Subsequent fallback encodes continue working while `cross_kv_available()` stays false.
        let enc_out = encoder.encode(&mel).expect("encode after disable");
        assert!(!encoder.cross_kv_available());
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 0);

        // Fresh `attach_cross_kv` clears failure state and re-enables fused `cross_kv`.
        encoder
            .attach_cross_kv(vec![Mat::from_layer(&ck0)])
            .expect("reattach cross_kv");
        assert!(encoder.cross_kv_available());
        assert!(encoder.has_cross_kv_staging());
        let fused = encoder
            .try_encode_cross_kv(&mel)
            .expect("try_encode_cross_kv after reattach");
        let want = ck0.forward(&enc_out, t, false).expect("separate ck0");
        assert_close(&fused, &want, 1e-4, "reattached_cross_kv");
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn resident_audio_encoder_int8_and_cross_kv_match_cpu() {
        use crate::cpu::int8::Int8;
        use std::sync::atomic::Ordering;

        let _guard = super::super::test_lock();
        let Ok(gpu) = Gpu::get() else {
            assert!(
                !gpu_required(),
                "expected a live GPU for audio_encoder int8 test"
            );
            return;
        };
        if gpu.gelu_pipeline().is_none() {
            assert!(
                !gpu_required(),
                "expected exact GELU pipeline on {} for audio_encoder int8 test",
                gpu.path()
            );
            return;
        }
        assert!(
            gpu.int8_tiled_pipeline().is_some(),
            "tiled_int8 pipeline should be available on {}",
            gpu.path()
        );
        super::super::FAILURES.store(0, Ordering::SeqCst);

        let round_f16 = |w: Vec<f32>| -> Vec<f32> {
            if gpu.int8_tiled_is_f16() {
                w.into_iter()
                    .map(|v| crate::cpu::tensors::f16_to_f32(crate::cpu::tensors::f32_to_f16(v)))
                    .collect()
            } else {
                w
            }
        };

        let mels = 80usize;
        let t = 37usize;
        let frames = 2 * t;
        let d = 128usize;
        let heads = 2usize;
        let ffn = 512usize;
        let eps = 1e-5f32;
        let mut seed = 0x1a87_cafe_babe_3210u64;

        let mel: Vec<f32> = (0..frames * mels).map(|_| lcg(&mut seed) * 0.5).collect();
        let conv1_w: Vec<f32> = (0..d * 3 * mels).map(|_| lcg(&mut seed) * 0.1).collect();
        let conv1_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.05).collect();
        let conv1_gpu = Layer::f32(d, 3 * mels, &conv1_w, Some(&conv1_b), Upload::AtLoad).unwrap();

        let conv2_k = 3 * d;
        let conv2_codes: Vec<i8> = (0..d * conv2_k)
            .map(|_| ((lcg(&mut seed) * 127.0).round() as i32).clamp(-127, 127) as i8)
            .collect();
        let conv2_scales: Vec<f32> = (0..d * (conv2_k / 32))
            .map(|_| lcg(&mut seed).abs() * 0.02 + 1e-4)
            .collect();
        let conv2_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.05).collect();
        let conv2_w = round_f16(
            (0..d * conv2_k)
                .map(|idx| {
                    let row = idx / conv2_k;
                    let col = idx % conv2_k;
                    f32::from(conv2_codes[idx]) * conv2_scales[row * (conv2_k / 32) + col / 32]
                })
                .collect(),
        );
        let conv2_gpu = Layer::int8_bytes(
            d,
            conv2_k,
            32,
            &conv2_codes,
            &conv2_scales,
            Some(&conv2_b),
            Upload::AtLoad,
        )
        .unwrap();

        let embed_positions: Vec<f32> = (0..t * d).map(|_| lcg(&mut seed) * 0.25).collect();
        let final_w: Vec<f32> = (0..d).map(|_| 0.8 + lcg(&mut seed) * 0.3).collect();
        let final_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.1).collect();
        let final_norm = Norm::new(final_w, final_b, eps);

        let aw: Vec<f32> = (0..d).map(|_| 0.8 + lcg(&mut seed) * 0.3).collect();
        let ab: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.1).collect();
        let fw: Vec<f32> = (0..d).map(|_| 0.8 + lcg(&mut seed) * 0.3).collect();
        let fb: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.1).collect();
        let norm_attn = Norm::new(aw, ab, eps);
        let norm_ffn = Norm::new(fw, fb, eps);

        // qkv: group=128 via Int8::quantize + unpack_row_major_i8, with bias
        let qkv_raw: Vec<f32> = (0..3 * d * d).map(|_| lcg(&mut seed) * 0.15).collect();
        let qkv_b: Vec<f32> = (0..3 * d).map(|_| lcg(&mut seed) * 0.05).collect();
        let qkv_i8 = Int8::quantize(3 * d, d, |r, dst| {
            dst.copy_from_slice(&qkv_raw[r * d..(r + 1) * d]);
        });
        let (qkv_words, qkv_scales) = qkv_i8.unpack_row_major_i8();
        let qkv_w = round_f16(qkv_i8.dequant_f32());
        let qkv_gpu = Layer::int8_words(
            3 * d,
            d,
            qkv_i8.group(),
            &qkv_words,
            &qkv_scales,
            Some(&qkv_b),
            Upload::AtLoad,
        )
        .unwrap();

        // out: group=32 via Layer::int8_bytes, with bias
        let out_codes: Vec<i8> = (0..d * d)
            .map(|_| ((lcg(&mut seed) * 127.0).round() as i32).clamp(-128, 127) as i8)
            .collect();
        let out_scales: Vec<f32> = (0..d * (d / 32))
            .map(|_| lcg(&mut seed).abs() * 0.02 + 1e-4)
            .collect();
        let out_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.05).collect();
        let out_w = round_f16(
            (0..d * d)
                .map(|idx| {
                    let row = idx / d;
                    let col = idx % d;
                    f32::from(out_codes[idx]) * out_scales[row * (d / 32) + col / 32]
                })
                .collect(),
        );
        let out_gpu = Layer::int8_bytes(
            d,
            d,
            32,
            &out_codes,
            &out_scales,
            Some(&out_b),
            Upload::AtLoad,
        )
        .unwrap();

        // fc1: group=128 via Int8::quantize + unpack_row_major_i8, without bias
        let fc1_raw: Vec<f32> = (0..ffn * d).map(|_| lcg(&mut seed) * 0.12).collect();
        let fc1_i8 = Int8::quantize(ffn, d, |r, dst| {
            dst.copy_from_slice(&fc1_raw[r * d..(r + 1) * d]);
        });
        let (fc1_words, fc1_scales) = fc1_i8.unpack_row_major_i8();
        let fc1_w = round_f16(fc1_i8.dequant_f32());
        let fc1_gpu = Layer::int8_words(
            ffn,
            d,
            fc1_i8.group(),
            &fc1_words,
            &fc1_scales,
            None,
            Upload::AtLoad,
        )
        .unwrap();

        // fc2: group=32 via Int8::from_q8_0 + unpack_row_major_i8, with bias
        let fc2_codes: Vec<i8> = (0..d * ffn)
            .map(|_| ((lcg(&mut seed) * 127.0).round() as i32).clamp(-127, 127) as i8)
            .collect();
        let fc2_scales_raw: Vec<f32> = (0..d * (ffn / 32))
            .map(|_| lcg(&mut seed).abs() * 0.02 + 1e-4)
            .collect();
        let fc2_b: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.05).collect();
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

        // cross_kv layers: ck0 (group=128 with bias), ck1 (group=32 without bias)
        let ck0_raw: Vec<f32> = (0..2 * d * d).map(|_| lcg(&mut seed) * 0.14).collect();
        let ck0_b: Vec<f32> = (0..2 * d).map(|_| lcg(&mut seed) * 0.05).collect();
        let ck0_i8 = Int8::quantize(2 * d, d, |r, dst| {
            dst.copy_from_slice(&ck0_raw[r * d..(r + 1) * d]);
        });
        let (ck0_words, ck0_scales) = ck0_i8.unpack_row_major_i8();
        let ck0_w = round_f16(ck0_i8.dequant_f32());
        let ck0_gpu = Layer::int8_words(
            2 * d,
            d,
            ck0_i8.group(),
            &ck0_words,
            &ck0_scales,
            Some(&ck0_b),
            Upload::AtLoad,
        )
        .unwrap();

        let ck1_codes: Vec<i8> = (0..2 * d * d)
            .map(|_| ((lcg(&mut seed) * 127.0).round() as i32).clamp(-128, 127) as i8)
            .collect();
        let ck1_scales: Vec<f32> = (0..2 * d * (d / 32))
            .map(|_| lcg(&mut seed).abs() * 0.02 + 1e-4)
            .collect();
        let ck1_w = round_f16(
            (0..2 * d * d)
                .map(|idx| {
                    let row = idx / d;
                    let col = idx % d;
                    f32::from(ck1_codes[idx]) * ck1_scales[row * (d / 32) + col / 32]
                })
                .collect(),
        );
        let ck1_gpu =
            Layer::int8_bytes(2 * d, d, 32, &ck1_codes, &ck1_scales, None, Upload::AtLoad).unwrap();

        encoder
            .attach_cross_kv(vec![Mat::from_layer(&ck0_gpu), Mat::from_layer(&ck1_gpu)])
            .expect("attach int8 cross_kv");

        let gpu_enc = encoder.encode(&mel).expect("encode int8");
        let gpu_fused = encoder.encode_cross_kv(&mel).expect("encode_cross_kv int8");
        let kv_len = t * 2 * d;
        assert_eq!(gpu_fused.len(), 2 * kv_len);

        let mut cpu_x = {
            let mut h = {
                let cols = conv_columns(&mel, (frames, mels), (3, 1, 1), frames);
                fgemm::matmul_then(&cols, frames, 3 * mels, &conv1_w, d, Some(&conv1_b), false)
            };
            Gelu::Exact.apply(&mut h, d);
            let cols = conv_columns(&h, (frames, d), (3, 2, 1), t);
            fgemm::matmul_then(&cols, t, 3 * d, &conv2_w, d, Some(&conv2_b), false)
        };
        Gelu::Exact.apply(&mut cpu_x, d);
        let normed = norm_attn.residual(&mut cpu_x, &embed_positions, 1.0);
        let qkv = fgemm::matmul_then(&normed, t, d, &qkv_w, 3 * d, Some(&qkv_b), false);
        let att = attention(
            (&qkv, 3 * d),
            (&qkv[d..], 3 * d),
            (&qkv[2 * d..], 3 * d),
            (t, t),
            (d, heads, heads),
            false,
        );
        let att_out = fgemm::matmul_then(&att, t, d, &out_w, d, Some(&out_b), false);
        let normed_ffn = norm_ffn.residual(&mut cpu_x, &att_out, 1.0);
        let mut hidden = fgemm::matmul_then(&normed_ffn, t, d, &fc1_w, ffn, None, false);
        Gelu::Exact.apply(&mut hidden, ffn);
        let ffn_out = fgemm::matmul_then(&hidden, t, ffn, &fc2_w, d, Some(&fc2_b), false);
        let cpu_enc = final_norm.residual(&mut cpu_x, &ffn_out, 1.0);
        assert_close(&gpu_enc, &cpu_enc, 2e-3, "int8_audio_encoder");

        let cpu_ck0 = fgemm::matmul_then(&cpu_enc, t, d, &ck0_w, 2 * d, Some(&ck0_b), false);
        let cpu_ck1 = fgemm::matmul_then(&cpu_enc, t, d, &ck1_w, 2 * d, None, false);
        assert_close(&gpu_fused[..kv_len], &cpu_ck0, 2e-3, "int8_cross_kv_0");
        assert_close(&gpu_fused[kv_len..], &cpu_ck1, 2e-3, "int8_cross_kv_1");
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 0);
    }
}
