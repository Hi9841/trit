//! Resident single-submit Metal encoder for Parakeet and Canary FastConformer models.

use super::{
    dispatch_tg, profile_enabled, set_buf, set_bytes, Epi, GemmParams, Layer, LayerWeights,
    MetalBuf, MetalGpu,
};
use crate::cpu::buf::Buf;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLComputeCommandEncoder};
use parking_lot::Mutex;
use std::ops::Deref;
use std::sync::Arc;

const MATS: usize = 8;

/// Each of the 16 by 16 threads computes two rows and two columns, 16 apart.
pub(super) const ATTENTION_TILE: usize = 32;

/// Cover a short attention row with whole SIMD groups. Longer rows
/// retain the 256-thread stride and reduction order.
pub(super) fn softmax_threads(frames: usize) -> usize {
    frames.min(256).next_multiple_of(32)
}

/// FastConformer dimensions and residual scales, uploaded once per model load.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cfg {
    pub d: u32,
    pub f: u32,
    pub heads: u32,
    pub kernel: u32,
    pub input_scale: f32,
    pub min_reach: u32,
    pub ff_w1: f32,
    pub conv_w1: f32,
    pub norm_eps: f32,
}

/// Shared handle to a resident Metal weight matrix (f16, int8, or 2-bit ternary).
#[derive(Clone, Debug)]
pub(crate) struct Mat {
    weights: LayerWeights,
    bias: Option<Arc<MetalBuf>>,
    n: usize,
    k: usize,
}

impl Mat {
    pub(crate) fn from_metal(layer: &Layer) -> Self {
        Self {
            weights: layer.weights().clone(),
            bias: layer.bias().cloned(),
            n: layer.rows(),
            k: layer.cols(),
        }
    }

    pub(crate) fn from_layer(layer: &crate::gpu::Layer) -> Self {
        Self::from_metal(layer.inner())
    }

    pub(crate) fn n(&self) -> usize {
        self.n
    }

    pub(crate) fn k(&self) -> usize {
        self.k
    }

    pub(crate) fn weights(&self) -> &LayerWeights {
        &self.weights
    }

    pub(crate) fn bias(&self) -> Option<&Arc<MetalBuf>> {
        self.bias.as_ref()
    }

    pub(crate) fn is_ternary(&self) -> bool {
        matches!(self.weights, LayerWeights::Ternary { .. })
    }
}

/// Weights and norms for one FastConformer block, uploaded once at load.
#[derive(Debug)]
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
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SplitHeadsParams {
    rows: u32,
    heads: u32,
    hd: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RelPosParams {
    t: u32,
    d: u32,
    heads: u32,
    hd: u32,
    reach: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SoftmaxParams {
    rows: u32,
    cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WeightedSumParams {
    t: u32,
    d: u32,
    heads: u32,
    hd: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DwConvParams {
    t: u32,
    d: u32,
    ksize: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VecScalarParams {
    count: u32,
    scale: f32,
}

struct LayerSpec {
    mats: [Mat; MATS],
    rel_k: Mat,
    norm_w: [usize; 5],
    norm_b: [usize; 5],
    bias_u: usize,
    bias_v: usize,
    dw: usize,
    bn_scale: usize,
    bn_shift: usize,
}

#[derive(Default)]
struct Work {
    /// The sinusoid table of the load and its reach, until the first take is recorded.
    first: Option<(u32, Vec<f32>)>,
    reach: u32,
    rel_stride: usize,
    rel_heads: Option<MetalBuf>,
    sine_f32: Option<MetalBuf>,
    sine_f16: Option<MetalBuf>,
    xq_sine: Option<MetalBuf>,
    rel_flat: Option<MetalBuf>,
    t_cap: usize,
    x_f32: Option<MetalBuf>,
    out_f32: Option<MetalBuf>,
    xn_f16: Option<MetalBuf>,
    xq_f16: Option<MetalBuf>,
    buf_a: Option<MetalBuf>,
    buf_b: Option<MetalBuf>,
    scores_f32: Option<MetalBuf>,
}

impl Work {
    fn ensure(slot: &mut Option<MetalBuf>, gpu: &MetalGpu, bytes: usize) -> Result<(), String> {
        let need = bytes.max(16);
        if slot.as_ref().is_none_or(|b| b.len() < need) {
            *slot = Some(gpu.alloc_shared(need, false)?);
        }
        Ok(())
    }
}

/// Lengths in frames that need all kernels of `pick_tile_m3` and `pick_tile_m4`, the
/// usual ones of dictation first.
const WARM: [usize; 4] = [100, 1, 200, 256];

/// Resident FastConformer encoder running all layers in one Metal command submission.
#[derive(Debug)]
pub(crate) struct Encoder(Arc<Blocks>);

impl Deref for Encoder {
    type Target = Blocks;
    fn deref(&self) -> &Blocks {
        &self.0
    }
}

pub(crate) struct Blocks {
    cfg: Cfg,
    hd: usize,
    static_buf: MetalBuf,
    layers: Vec<LayerSpec>,
    any_ternary: bool,
    any_ternary_rel: bool,
    work: Mutex<Work>,
}

impl std::fmt::Debug for Blocks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Blocks")
            .field("cfg", &self.cfg)
            .field("layers", &self.layers.len())
            .finish()
    }
}

fn align_up(v: usize, align: usize) -> Result<usize, String> {
    let rem = v % align;
    if rem == 0 {
        Ok(v)
    } else {
        v.checked_add(align - rem)
            .ok_or_else(|| "Metal static weight offset overflows".to_string())
    }
}

fn check_mat_shape(name: &str, mat: &Mat, want_n: usize, want_k: usize) -> Result<(), String> {
    if mat.n() != want_n || mat.k() != want_k {
        return Err(format!(
            "encoder weight `{name}` is {}x{}, expected {want_n}x{want_k}",
            mat.n(),
            mat.k()
        ));
    }
    Ok(())
}

impl Encoder {
    pub(crate) fn build(
        cfg: Cfg,
        uploads: Vec<LayerUpload<'_>>,
        sine: &[f32],
        reach: u32,
    ) -> Result<Self, String> {
        let d = cfg.d as usize;
        let f = cfg.f as usize;
        let heads = cfg.heads as usize;
        let kernel = cfg.kernel as usize;
        if d == 0 || f == 0 || heads == 0 || kernel == 0 {
            return Err("encoder config has zero dimension".into());
        }
        if !d.is_multiple_of(heads) {
            return Err("encoder heads do not divide the hidden size".into());
        }
        let hd = d / heads;
        let _ = i32::try_from(d).map_err(|_| "encoder d overflows i32".to_string())?;
        let _ = i32::try_from(f).map_err(|_| "encoder f overflows i32".to_string())?;

        let gpu = MetalGpu::get()?;
        let dw_elems = kernel
            .checked_mul(d)
            .ok_or_else(|| "encoder conv kernel overflows".to_string())?;

        let mut total_static = 0usize;
        for upload in &uploads {
            if upload.mats.len() != MATS {
                return Err("encoder layer is missing a weight".into());
            }
            for (weight, bias) in upload.norms {
                if weight.len() != d || bias.len() != d {
                    return Err("encoder norm does not match the hidden size".into());
                }
                total_static = align_up(total_static, 16)?
                    .checked_add(d * 4)
                    .ok_or_else(|| "encoder norm bytes overflow".to_string())?;
                total_static = align_up(total_static, 16)?
                    .checked_add(d * 4)
                    .ok_or_else(|| "encoder norm bytes overflow".to_string())?;
            }
            if upload.bias_u.len() != d
                || upload.bias_v.len() != d
                || upload.dw.len() != dw_elems
                || upload.bn_scale.len() != d
                || upload.bn_shift.len() != d
            {
                return Err("encoder conv or attention biases do not match the config".into());
            }
            for (len, _) in [(d, 0), (d, 1), (dw_elems, 2), (d, 3), (d, 4)] {
                total_static = align_up(total_static, 16)?
                    .checked_add(len * 4)
                    .ok_or_else(|| "encoder layer static bytes overflow".to_string())?;
            }
        }

        let mut static_buf = gpu.alloc_shared(total_static.max(16), true)?;
        let mut cursor = 0usize;
        let mut push_f32 = |data: &[f32]| -> Result<usize, String> {
            cursor = align_up(cursor, 16)?;
            let off = cursor;
            static_buf.write_pod(off, data);
            cursor = off
                .checked_add(data.len() * 4)
                .ok_or_else(|| "encoder static cursor overflows".to_string())?;
            Ok(off)
        };

        let mut layers = Vec::with_capacity(uploads.len());
        let mut any_ternary = false;
        let mut any_ternary_rel = false;
        let two_d = d
            .checked_mul(2)
            .ok_or_else(|| "encoder 2*d overflows".to_string())?;
        let three_d = d
            .checked_mul(3)
            .ok_or_else(|| "encoder 3*d overflows".to_string())?;

        for upload in uploads {
            check_mat_shape("ff1_up", &upload.mats[0], f, d)?;
            check_mat_shape("ff1_down", &upload.mats[1], d, f)?;
            check_mat_shape("qkv", &upload.mats[2], three_d, d)?;
            check_mat_shape("o", &upload.mats[3], d, d)?;
            check_mat_shape("pw1", &upload.mats[4], two_d, d)?;
            check_mat_shape("pw2", &upload.mats[5], d, d)?;
            check_mat_shape("ff2_up", &upload.mats[6], f, d)?;
            check_mat_shape("ff2_down", &upload.mats[7], d, f)?;
            check_mat_shape("rel_k", &upload.rel_k, d, d)?;

            any_ternary |= upload.mats.iter().any(Mat::is_ternary);
            any_ternary_rel |= upload.rel_k.is_ternary();

            let mut norm_w = [0usize; 5];
            let mut norm_b = [0usize; 5];
            for (idx, (w, b)) in upload.norms.into_iter().enumerate() {
                norm_w[idx] = push_f32(w)?;
                norm_b[idx] = push_f32(b)?;
            }
            let bias_u = push_f32(upload.bias_u)?;
            let bias_v = push_f32(upload.bias_v)?;
            let dw = push_f32(upload.dw)?;
            let bn_scale = push_f32(upload.bn_scale)?;
            let bn_shift = push_f32(upload.bn_shift)?;
            let mats: [Mat; MATS] = upload
                .mats
                .try_into()
                .map_err(|_| "encoder layer mat count mismatch".to_string())?;
            layers.push(LayerSpec {
                mats,
                rel_k: upload.rel_k,
                norm_w,
                norm_b,
                bias_u,
                bias_v,
                dw,
                bn_scale,
                bn_shift,
            });
        }

        let enc = Blocks {
            cfg,
            hd,
            static_buf,
            layers,
            any_ternary,
            any_ternary_rel,
            work: Mutex::new(Work::default()),
        };
        enc.work.lock().first = Some((reach, sine.to_vec()));
        let enc = Self(Arc::new(enc));
        enc.compile_behind();
        Ok(enc)
    }

    /// Makes the positions and compiles the kernels beside the rest of the load: the first
    /// call waited for ten of them. Metal compiles them when a take is recorded, and these
    /// takes never run.
    fn compile_behind(&self) {
        let blocks = Arc::downgrade(&self.0);
        let compile = move || {
            for frames in WARM {
                let (Some(blocks), Ok(gpu)) = (blocks.upgrade(), MetalGpu::get()) else {
                    return;
                };
                let mut work = blocks.work.lock();
                // No take here is longer than the positions of the load. An error shows in
                // a call.
                // Dropping an unsubmitted command buffer can autorelease
                // its device on this background thread.
                autoreleasepool(|_| {
                    let _ = blocks.record(gpu, &mut work, frames, |_| Vec::new());
                });
                // A call that waits goes first.
                parking_lot::MutexGuard::unlock_fair(work);
            }
        };
        // Without the thread, the first call compiles.
        let _ = std::thread::Builder::new().spawn(compile);
    }
}

impl Blocks {
    fn update_reach(
        &self,
        gpu: &MetalGpu,
        work: &mut Work,
        reach: u32,
        sine: &[f32],
        active_enc: Option<&ProtocolObject<dyn MTLComputeCommandEncoder>>,
    ) -> Result<(u32, usize), String> {
        if self.layers.is_empty() {
            if active_enc.is_none() {
                work.reach = reach;
                work.rel_stride = 0;
            }
            return Ok((reach, 0));
        }
        let d = self.cfg.d as usize;
        let rows_u32 = reach
            .checked_mul(2)
            .and_then(|r| r.checked_add(1))
            .ok_or_else(|| format!("position reach {reach} overflows"))?;
        let rows = rows_u32 as usize;
        let elems = rows
            .checked_mul(d)
            .ok_or_else(|| "position table size overflows".to_string())?;
        if sine.len() < elems {
            return Err(format!(
                "position table has {} values, needs {elems}",
                sine.len()
            ));
        }

        let sine_f32_bytes = elems
            .checked_mul(4)
            .ok_or_else(|| "sine f32 byte size overflows".to_string())?;
        let layer_rel_bytes = elems
            .checked_mul(2)
            .ok_or_else(|| "rel f16 byte size overflows".to_string())?;
        let all_rel_bytes = layer_rel_bytes
            .checked_mul(self.layers.len())
            .ok_or_else(|| "all rel_heads byte size overflows".to_string())?;

        if active_enc.is_some() {
            // Invalidate cached reach before reallocating/overwriting `rel_heads`;
            // `encode()` commits the new `(reach, layer_rel_bytes)` only after `.wait()?`.
            work.reach = 0;
            work.rel_stride = 0;
        }
        Work::ensure(&mut work.sine_f32, gpu, sine_f32_bytes)?;
        Work::ensure(&mut work.sine_f16, gpu, layer_rel_bytes)?;
        if self.any_ternary_rel {
            Work::ensure(&mut work.xq_sine, gpu, layer_rel_bytes)?;
        }
        Work::ensure(&mut work.rel_flat, gpu, layer_rel_bytes)?;
        Work::ensure(&mut work.rel_heads, gpu, all_rel_bytes)?;

        work.sine_f32
            .as_mut()
            .expect("allocated")
            .write_pod(0, &sine[..elems]);

        let mut own_cb = None;
        let mut own_enc = None;
        let enc_ref: &ProtocolObject<dyn MTLComputeCommandEncoder> = match active_enc {
            Some(enc) => enc,
            None => {
                let cb = gpu.command_buffer()?;
                let enc = MetalGpu::compute_encoder(&cb)?;
                own_cb = Some(cb);
                own_enc = Some(enc);
                own_enc.as_deref().expect("encoder created")
            }
        };

        let sine_f32 = work.sine_f32.as_ref().expect("allocated");
        let sine_f16 = work.sine_f16.as_ref().expect("allocated");
        let xq_sine = work.xq_sine.as_ref();
        let rel_flat = work.rel_flat.as_ref().expect("allocated");
        let rel_heads = work.rel_heads.as_ref().expect("allocated");

        gpu.encode_f32_to_f16(enc_ref, (sine_f32, 0), (sine_f16, 0), elems)?;
        if self.any_ternary_rel {
            let xq = xq_sine.expect("allocated");
            gpu.encode_quantize_g128_half(enc_ref, (sine_f16, 0), (xq, 0), rows, d)?;
        }

        let split_pipe = gpu.encoder_pipeline("split_heads_half", &[], &[])?;
        let split_params = SplitHeadsParams {
            rows: rows_u32,
            heads: self.cfg.heads,
            hd: self.hd as u32,
            pad: 0,
        };
        let rows_i32 = i32::try_from(rows).map_err(|_| "reach rows overflow i32".to_string())?;
        let d_i32 = i32::try_from(d).map_err(|_| "d overflows i32".to_string())?;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let x_in = if layer.rel_k.is_ternary() {
                xq_sine.expect("allocated")
            } else {
                sine_f16
            };
            let params = GemmParams {
                m: rows_i32,
                n: d_i32,
                k: d_i32,
                valid_rows: rows_i32,
                scale: 1.0,
                pad: [0; 3],
            };
            let bias = layer.rel_k.bias().map(|b| (b.as_ref(), 0));
            match layer.rel_k.weights() {
                LayerWeights::F16(w) => {
                    gpu.encode_gemm(
                        enc_ref,
                        (x_in, 0),
                        (w, 0),
                        bias,
                        (rel_flat, 0),
                        params,
                        Epi::Store,
                        false,
                    )?;
                }
                LayerWeights::Int8 {
                    codes,
                    scales,
                    layout,
                } => {
                    gpu.encode_gemm_int8(
                        enc_ref,
                        (x_in, 0),
                        (codes, 0),
                        (scales, 0),
                        *layout,
                        bias,
                        (rel_flat, 0),
                        params,
                        Epi::Store,
                        false,
                    )?;
                }
                LayerWeights::Ternary { codes, scales } => {
                    gpu.encode_gemm_ternary_raw(
                        enc_ref,
                        (x_in, 0),
                        (codes, 0),
                        (scales, 0),
                        bias,
                        (rel_flat, 0),
                        params,
                        Epi::Store,
                        false,
                    )?;
                }
            }

            let dst_off = l_idx * layer_rel_bytes;
            enc_ref.setComputePipelineState(&split_pipe);
            set_buf(enc_ref, rel_flat, 0, 0);
            set_buf(enc_ref, rel_heads, dst_off, 1);
            set_bytes(enc_ref, &split_params, 2);
            dispatch_tg(enc_ref, (elems.div_ceil(256), 1, 1), (256, 1, 1));
        }

        if let (Some(cb), Some(enc)) = (own_cb, own_enc) {
            enc.finish();
            let _ = MetalGpu::commit(cb).wait()?;
            work.reach = reach;
            work.rel_stride = layer_rel_bytes;
        }
        Ok((reach, layer_rel_bytes))
    }

    pub(crate) fn encode(
        &self,
        x: &[f32],
        frames: usize,
        sine: impl Fn(usize) -> Vec<f32>,
    ) -> Result<Buf, String> {
        let gpu = MetalGpu::get()?;
        if frames == 0 {
            return Ok(Buf::scratch(0));
        }
        let x_elems = frames
            .checked_mul(self.cfg.d as usize)
            .ok_or_else(|| "encoder input elements overflow".to_string())?;
        if x.len() < x_elems {
            return Err(format!(
                "encoder input has {} elements, needs {x_elems}",
                x.len()
            ));
        }

        let mut work = self.work.lock();
        let (cb, (reach, rel_stride)) = self.record(gpu, &mut work, frames, sine)?;
        work.x_f32
            .as_mut()
            .expect("allocated")
            .write_pod(0, &x[..x_elems]);
        let gpu_sec = MetalGpu::commit(cb).wait()?;
        if profile_enabled() {
            crate::log(&format!(
                "metal fastconformer t={frames} layers={} gpu={:.2}ms",
                self.layers.len(),
                gpu_sec * 1000.0
            ));
        }

        // Each block swaps the two.
        let out_slot = match self.layers.len() % 2 {
            0 => &work.x_f32,
            _ => &work.out_f32,
        };
        let mut out = Buf::scratch(x_elems);
        out_slot.as_ref().expect("allocated").read_pod(0, &mut out);
        work.reach = reach;
        work.rel_stride = rel_stride;
        Ok(out)
    }

    /// The commands for a take whose input will be in `work.x_f32`, and the reach and
    /// stride of the positions once they have run.
    #[allow(clippy::type_complexity)]
    fn record(
        &self,
        gpu: &MetalGpu,
        work: &mut Work,
        frames: usize,
        sine: impl Fn(usize) -> Vec<f32>,
    ) -> Result<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, (u32, usize)), String> {
        if let Some((reach, sine)) = work.first.take() {
            self.update_reach(gpu, work, reach, &sine, None)?;
        }
        let d = self.cfg.d as usize;
        let f = self.cfg.f as usize;
        let heads = self.cfg.heads as usize;
        let t_u32 = u32::try_from(frames).map_err(|_| format!("encoder has {frames} frames"))?;
        let x_elems = frames
            .checked_mul(d)
            .ok_or_else(|| "encoder input elements overflow".to_string())?;
        if frames > work.t_cap {
            let max_wide = d.saturating_mul(3).max(f);
            let x_f32_bytes = x_elems
                .checked_mul(4)
                .ok_or_else(|| "encoder x_f32 overflows".to_string())?;
            let xn_f16_bytes = x_elems
                .checked_mul(2)
                .ok_or_else(|| "encoder xn_f16 overflows".to_string())?;
            let wide_f16_bytes = frames
                .checked_mul(max_wide)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| "encoder wide buffer overflows".to_string())?;
            let scores_bytes = heads
                .checked_mul(frames)
                .and_then(|v| v.checked_mul(frames))
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| "encoder attention scores overflow".to_string())?;

            Work::ensure(&mut work.x_f32, gpu, x_f32_bytes)?;
            Work::ensure(&mut work.out_f32, gpu, x_f32_bytes)?;
            Work::ensure(&mut work.xn_f16, gpu, xn_f16_bytes)?;
            if self.any_ternary {
                let q_bytes = frames
                    .checked_mul(d.max(f))
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| "encoder quantize scratch overflows".to_string())?;
                Work::ensure(&mut work.xq_f16, gpu, q_bytes)?;
            }
            Work::ensure(&mut work.buf_a, gpu, wide_f16_bytes)?;
            Work::ensure(&mut work.buf_b, gpu, xn_f16_bytes)?;
            Work::ensure(&mut work.scores_f32, gpu, scores_bytes)?;
            work.t_cap = frames;
        }

        let cb = gpu.command_buffer()?;
        let enc = MetalGpu::compute_encoder(&cb)?;

        let (active_reach, rel_stride) = if (!self.layers.is_empty() && work.rel_stride == 0)
            || frames > work.reach as usize + 1
        {
            let new_reach = (frames - 1)
                .max(self.cfg.min_reach as usize)
                .max((work.reach as usize).saturating_mul(2));
            let new_reach_u32 =
                u32::try_from(new_reach).map_err(|_| format!("position reach {new_reach}"))?;
            let table = sine(new_reach);
            self.update_reach(gpu, work, new_reach_u32, &table, Some(&enc))?
        } else {
            (work.reach, work.rel_stride)
        };

        let mut x_slot = work.x_f32.as_ref().expect("allocated");
        let mut out_slot = work.out_f32.as_ref().expect("allocated");
        let xn_f16 = work.xn_f16.as_ref().expect("allocated");
        let xq_f16 = work.xq_f16.as_ref().map(|b| (b, 0));
        let buf_a = work.buf_a.as_ref().expect("allocated");
        let buf_b = work.buf_b.as_ref().expect("allocated");
        let scores_f32 = work.scores_f32.as_ref().expect("allocated");
        let rel_heads = work.rel_heads.as_ref();

        if (self.cfg.input_scale - 1.0).abs() > 1e-6 {
            let count = u32::try_from(x_elems)
                .map_err(|_| "encoder input count overflows u32".to_string())?;
            let pipe = gpu.encoder_pipeline("scale_f32_inplace", &[], &[])?;
            enc.setComputePipelineState(&pipe);
            set_buf(&enc, x_slot, 0, 0);
            set_bytes(
                &enc,
                &VecScalarParams {
                    count,
                    scale: self.cfg.input_scale,
                },
                1,
            );
            dispatch_tg(&enc, (x_elems.div_ceil(256), 1, 1), (256, 1, 1));
        }

        let t_i32 = i32::try_from(frames).map_err(|_| "frames overflow i32".to_string())?;
        let d_i32 = i32::try_from(d).map_err(|_| "d overflows i32".to_string())?;
        let f_i32 = i32::try_from(f).map_err(|_| "f overflows i32".to_string())?;
        let three_d_i32 = i32::try_from(d * 3).map_err(|_| "3*d overflows i32".to_string())?;

        let rel_pipe = gpu.encoder_pipeline("rel_pos_scores_half", &[], &[])?;
        let sm_pipe = gpu.encoder_pipeline("softmax_rows_f32", &[], &[])?;
        let wsum_pipe = gpu.encoder_pipeline("attn_weighted_sum_half", &[], &[])?;
        let dw_pipe = gpu.encoder_pipeline("dwconv_bn_silu_half", &[], &[])?;

        let rel_params = RelPosParams {
            t: t_u32,
            d: self.cfg.d,
            heads: self.cfg.heads,
            hd: self.hd as u32,
            reach: active_reach,
            scale: 1.0 / (self.hd as f32).sqrt(),
        };
        let sm_params = SoftmaxParams {
            rows: self.cfg.heads * t_u32,
            cols: t_u32,
        };
        let wsum_params = WeightedSumParams {
            t: t_u32,
            d: self.cfg.d,
            heads: self.cfg.heads,
            hd: self.hd as u32,
        };
        let dw_params = DwConvParams {
            t: t_u32,
            d: self.cfg.d,
            ksize: self.cfg.kernel,
            pad: 0,
        };

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let static_b = &self.static_buf;
            let gemm_step = |x_in: (&MetalBuf, usize),
                             mat: &Mat,
                             n_i32: i32,
                             k_i32: i32,
                             dst: (&MetalBuf, usize),
                             epi: Epi,
                             scale: f32|
             -> Result<(), String> {
                gpu.encode_mat(
                    &enc,
                    mat.weights(),
                    mat.bias().map(|b| (b.as_ref(), 0)),
                    x_in,
                    xq_f16,
                    dst,
                    GemmParams {
                        m: t_i32,
                        n: n_i32,
                        k: k_i32,
                        valid_rows: t_i32,
                        scale,
                        pad: [0; 3],
                    },
                    epi,
                    false,
                )
            };

            // 1. FFN1
            gpu.encode_layernorm(
                &enc,
                (x_slot, 0),
                (static_b, layer.norm_w[0]),
                Some((static_b, layer.norm_b[0])),
                (xn_f16, 0),
                frames,
                d,
                self.cfg.norm_eps,
                false,
            )?;
            gemm_step(
                (xn_f16, 0),
                &layer.mats[0],
                f_i32,
                d_i32,
                (buf_a, 0),
                Epi::Silu,
                1.0,
            )?;
            gemm_step(
                (buf_a, 0),
                &layer.mats[1],
                d_i32,
                f_i32,
                (x_slot, 0),
                Epi::Residual,
                self.cfg.ff_w1,
            )?;

            // 2. Relative-position multi-head attention
            gpu.encode_layernorm(
                &enc,
                (x_slot, 0),
                (static_b, layer.norm_w[1]),
                Some((static_b, layer.norm_b[1])),
                (xn_f16, 0),
                frames,
                d,
                self.cfg.norm_eps,
                false,
            )?;
            gemm_step(
                (xn_f16, 0),
                &layer.mats[2],
                three_d_i32,
                d_i32,
                (buf_a, 0),
                Epi::Store,
                1.0,
            )?;

            let rel_buf = rel_heads.expect("allocated");
            let rel_off = l_idx * rel_stride;
            enc.setComputePipelineState(&rel_pipe);
            set_buf(&enc, buf_a, 0, 0);
            set_buf(&enc, rel_buf, rel_off, 1);
            set_buf(&enc, static_b, layer.bias_u, 2);
            set_buf(&enc, static_b, layer.bias_v, 3);
            set_buf(&enc, scores_f32, 0, 4);
            set_bytes(&enc, &rel_params, 5);
            dispatch_tg(
                &enc,
                (
                    frames.div_ceil(ATTENTION_TILE),
                    frames.div_ceil(ATTENTION_TILE),
                    heads,
                ),
                (16, 16, 1),
            );

            enc.setComputePipelineState(&sm_pipe);
            set_buf(&enc, scores_f32, 0, 0);
            set_bytes(&enc, &sm_params, 1);
            dispatch_tg(
                &enc,
                (heads * frames, 1, 1),
                (softmax_threads(frames), 1, 1),
            );

            enc.setComputePipelineState(&wsum_pipe);
            set_buf(&enc, scores_f32, 0, 0);
            set_buf(&enc, buf_a, 0, 1);
            set_buf(&enc, buf_b, 0, 2);
            set_bytes(&enc, &wsum_params, 3);
            dispatch_tg(
                &enc,
                (
                    self.hd.div_ceil(ATTENTION_TILE),
                    frames.div_ceil(ATTENTION_TILE),
                    heads,
                ),
                (16, 16, 1),
            );

            gemm_step(
                (buf_b, 0),
                &layer.mats[3],
                d_i32,
                d_i32,
                (x_slot, 0),
                Epi::Residual,
                1.0,
            )?;

            // 3. Convolution module (pw1 paired GLU + depthwise BN + SiLU + pw2 residual)
            gpu.encode_layernorm(
                &enc,
                (x_slot, 0),
                (static_b, layer.norm_w[2]),
                Some((static_b, layer.norm_b[2])),
                (xn_f16, 0),
                frames,
                d,
                self.cfg.norm_eps,
                false,
            )?;
            gemm_step(
                (xn_f16, 0),
                &layer.mats[4],
                d_i32,
                d_i32,
                (buf_a, 0),
                Epi::Glu,
                1.0,
            )?;

            enc.setComputePipelineState(&dw_pipe);
            set_buf(&enc, buf_a, 0, 0);
            set_buf(&enc, static_b, layer.dw, 1);
            set_buf(&enc, static_b, layer.bn_scale, 2);
            set_buf(&enc, static_b, layer.bn_shift, 3);
            set_buf(&enc, buf_b, 0, 4);
            set_bytes(&enc, &dw_params, 5);
            dispatch_tg(&enc, (d.div_ceil(16), frames.div_ceil(16), 1), (16, 16, 1));

            gemm_step(
                (buf_b, 0),
                &layer.mats[5],
                d_i32,
                d_i32,
                (x_slot, 0),
                Epi::Residual,
                self.cfg.conv_w1,
            )?;

            // 4. FFN2
            gpu.encode_layernorm(
                &enc,
                (x_slot, 0),
                (static_b, layer.norm_w[3]),
                Some((static_b, layer.norm_b[3])),
                (xn_f16, 0),
                frames,
                d,
                self.cfg.norm_eps,
                false,
            )?;
            gemm_step(
                (xn_f16, 0),
                &layer.mats[6],
                f_i32,
                d_i32,
                (buf_a, 0),
                Epi::Silu,
                1.0,
            )?;
            gemm_step(
                (buf_a, 0),
                &layer.mats[7],
                d_i32,
                f_i32,
                (x_slot, 0),
                Epi::Residual,
                self.cfg.ff_w1,
            )?;

            // 5. Block output LayerNorm (f32 -> f32) and swap residual buffers
            gpu.encode_layernorm(
                &enc,
                (x_slot, 0),
                (static_b, layer.norm_w[4]),
                Some((static_b, layer.norm_b[4])),
                (out_slot, 0),
                frames,
                d,
                self.cfg.norm_eps,
                true,
            )?;
            std::mem::swap(&mut x_slot, &mut out_slot);
        }

        enc.finish();
        Ok((cb, (active_reach, rel_stride)))
    }
}
