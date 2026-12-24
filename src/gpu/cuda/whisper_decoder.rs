//! Resident single-submit NVIDIA CUDA batched beam decoder for Whisper.
//!
//! Reads the encoder's `[layers, positions, 2 * d]` `f16` cross-KV buffer straight
//! from VRAM with zero DtoH readback and keeps ping-pong beam self-KV caches on
//! device (`[2, MAX_SLOTS, n_layers, heads, max_tokens, 64]`).

use super::{CudaBuf, CudaEvent, CudaGpu, CudaKind, CudaLayer, CudaStream, PinnedBuf};
use crate::cpu::buf::Buf;
use crate::gpu::encoder::Mat;
use crate::models::parts::silence::Counts;
use parking_lot::Mutex;

use std::ffi::c_void;
use std::sync::Arc;

const HEAD_DIM: usize = 64;
/// The most beams.
pub(crate) const MAX_SLOTS: usize = 8;
const CTRL_WORDS: usize = 32;
const CTRL_HEADER_BYTES: usize = CTRL_WORDS * size_of::<u32>();
const CONTROL_BYTES: usize = CTRL_HEADER_BYTES + size_of::<WdMegaArgs>();

const MEGA_CROSS_SPLITS: i32 = 32;
const WD_BAR_STRIDE_U32: usize = 32;

const WD_MAT_BIAS: i32 = 1;
const WD_MAT_INT8: i32 = 2;
const WD_MAT_F16_SCALE: i32 = 4;
const WD_SMEM_HDR_BYTES: usize = 576;
const WD_BEAM_MAX_W: usize = 5;
const WD_BEAM_MAX_T: usize = 448;
const MEGA_MAX_TOPK: usize = 16;
const MEGA_MAX_GRID: usize = 1024;
const WD_THREADS: u32 = 512;
const WD_BARS_WORDS: usize = 2 * WD_BAR_STRIDE_U32;

#[repr(C)]
#[derive(Clone, Copy)]
struct WdBeamState {
    width: i32,
    limit: i32,
    eos: i32,
    prompt_len: i32,
    step: i32,
    n_live: i32,
    n_ended: i32,
    done: i32,
    buf_idx: i32,
    out_len: i32,
    out_log_prob: f32,
    _pad: i32,
    live_score: [f32; WD_BEAM_MAX_W],
    cur_tokens: [u32; WD_BEAM_MAX_W],
    next_n_live: i32,
    next_parent: [i32; WD_BEAM_MAX_W],
    next_tok: [u32; WD_BEAM_MAX_W],
    next_score: [f32; WD_BEAM_MAX_W],
    new_ended_count: i32,
    new_ended_dst: [i32; WD_BEAM_MAX_W],
    new_ended_parent: [i32; WD_BEAM_MAX_W],
    new_ended_extra_tok: [u32; WD_BEAM_MAX_W],
    ended_sum: [f32; 2 * WD_BEAM_MAX_W],
    ended_rank: [f32; 2 * WD_BEAM_MAX_W],
    ended_len: [u32; 2 * WD_BEAM_MAX_W],
    ended_order: [i32; 2 * WD_BEAM_MAX_W],
    live_tokens: [[[u32; WD_BEAM_MAX_T]; WD_BEAM_MAX_W]; 2],
    kv_slot: [[[u8; WD_BEAM_MAX_T]; WD_BEAM_MAX_W]; 2],
    ended_tokens: [[u32; WD_BEAM_MAX_T]; 2 * WD_BEAM_MAX_W],
    out_tokens: [u32; WD_BEAM_MAX_T],
}

// Compile-time check that WdBeamState has zero implicit padding and matches kernels.cu byte-for-byte.
const _: () = assert!(size_of::<WdBeamState>() == 42488);

impl WdBeamState {
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: `WdBeamState` is `#[repr(C)]` with verified zero padding bytes.
        unsafe { std::slice::from_raw_parts((self as *const Self).cast::<u8>(), size_of::<Self>()) }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WdBeamRec {
    max_v: f32,
    sum_v: f32,
    top_v: [f32; MEGA_MAX_TOPK],
    top_id: [u32; MEGA_MAX_TOPK],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WdMatDesc {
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
struct WdLayerDesc {
    norm_self_w: u64,
    norm_self_b: u64,
    norm_cross_w: u64,
    norm_cross_b: u64,
    norm_ffn_w: u64,
    norm_ffn_b: u64,
    norm_self_eps: f32,
    norm_cross_eps: f32,
    norm_ffn_eps: f32,
    _pad: i32,
    self_qkv: WdMatDesc,
    self_out: WdMatDesc,
    cross_q: WdMatDesc,
    cross_out: WdMatDesc,
    fc1: WdMatDesc,
    fc2: WdMatDesc,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WdMegaArgs {
    layers_ptr: u64,
    embed_f16: u64,
    dec_pos_f32: u64,
    final_norm_w: u64,
    final_norm_b: u64,
    cross_kv_f16: u64,
    k_src: u64,
    v_src: u64,
    k_dst: u64,
    v_dst: u64,
    x_f32: u64,
    ln_f16: u64,
    qkv_f16: u64,
    att_f16: u64,
    ffn_f16: u64,
    x_q8: u64,
    x_qs: u64,
    cross_partial: u64,
    logits_f32: u64,
    suppress_mask: u64,
    beam_scratch: u64,
    beam_out: u64,
    control: u64,
    bars: u64,
    beam_state: u64,
    lm_head: WdMatDesc,
    final_norm_eps: f32,
    n_layers: i32,
    d: i32,
    heads: i32,
    ffn: i32,
    vocab: i32,
    positions: i32,
    max_tokens: i32,
    m: i32,
    causal_slot: i32,
    need_gather: i32,
    compute_logits: i32,
    cross_splits: i32,
    topk_k: i32,
    sm_pool_bytes: i32,
    cross_bias_first: i32,
    cross_bias_end: i32,
    cross_bias_log2: f32,
}

const _: () = assert!(size_of::<WdMegaArgs>() == 312);

#[derive(Clone, Copy)]
struct MegaPlan {
    grid_x: u32,
    smem_bytes: u32,
    sm_pool_bytes: i32,
    cross_splits: i32,
}

fn mat_desc(
    gpu: &CudaGpu,
    layer: &CudaLayer,
    stream: *mut c_void,
    rm_scales: &mut Vec<CudaBuf>,
) -> Result<WdMatDesc, String> {
    let mut flags = if layer.bias.is_some() { WD_MAT_BIAS } else { 0 };
    let bias_ptr = layer
        .bias
        .as_ref()
        .map_or_else(|| gpu.dummy_bias_ptr(), |b| b.ptr());
    let (w_ptr, s_ptr, gshift) = match &layer.kind {
        CudaKind::F16(w) => (w.ptr(), 0u64, 0i32),
        CudaKind::Int8 {
            codes,
            scales,
            group_shift,
        } => {
            flags |= WD_MAT_INT8;
            let groups = (layer.k >> *group_shift) as usize;
            let n = layer.n as usize;
            let total = n
                .checked_mul(groups)
                .ok_or_else(|| "whisper scale count overflows".to_string())?;
            let f16_scale = *group_shift == 5;
            let bytes = (total * if f16_scale { 2 } else { 4 }).max(16);
            let dst = gpu.alloc_weight(bytes)?;
            let mut a_src = scales.ptr();
            let mut a_dst = dst.ptr();
            let mut a_g = groups as i32;
            let mut a_n = n as i32;
            let mut kargs: [*mut c_void; 4] = [
                (&raw mut a_src).cast(),
                (&raw mut a_dst).cast(),
                (&raw mut a_g).cast(),
                (&raw mut a_n).cast(),
            ];
            let fns = gpu.fns();
            let func = if f16_scale {
                flags |= WD_MAT_F16_SCALE;
                fns.wd_transpose_scales_f16
            } else {
                fns.wd_transpose_scales_f32
            };
            let grid_x = (total as u32).div_ceil(256).max(1);
            gpu.launch_kernel(func, (grid_x, 1, 1), (256, 1, 1), stream, &mut kargs)?;
            let ptr = dst.ptr();
            rm_scales.push(dst);
            (codes.ptr(), ptr, *group_shift as i32)
        }
        CudaKind::Ternary { .. } => return Err("whisper cuda decoder ternary unsupported".into()),
    };
    Ok(WdMatDesc {
        w_ptr,
        s_ptr,
        bias_ptr,
        n: layer.n as i32,
        k: layer.k as i32,
        flags,
        gshift,
    })
}

fn mega_cta_mult_env() -> Option<u32> {
    std::env::var("TRIT_WD_CTA_MULT")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&v| v > 0)
}

fn mega_topk_disabled_by_env() -> bool {
    std::env::var("TRIT_WD_TOPK")
        .ok()
        .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
}

/// Token embedding / tied LM head weight payload.
pub(crate) enum EmbedUpload<'a> {
    F16(&'a [u16]),
    #[allow(dead_code)]
    Q8_0 {
        codes: &'a [i8],
        scales: &'a [f32],
    },
    Q8_0F16 {
        codes: &'a [i8],
        scales_f16: &'a [u16],
    },
}

enum CudaEmbed {
    F16(Arc<CudaBuf>),
    Q8_0 {
        codes: Arc<CudaBuf>,
        scales: Arc<CudaBuf>,
    },
}

/// Static Whisper decoder dimensions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cfg {
    pub d: u32,
    pub heads: u32,
    pub ffn: u32,
    pub vocab: u32,
    pub positions: u32,
    pub max_tokens: u32,
}

/// Layer norm slices and borrowed CUDA weight matrices for one decoder block.
pub(crate) struct LayerUpload<'a> {
    pub norm_self: (&'a [f32], &'a [f32], f32),
    pub self_qkv: Mat,
    pub self_out: Mat,
    pub norm_cross: (&'a [f32], &'a [f32], f32),
    pub cross_q: Mat,
    pub cross_out: Mat,
    pub norm_ffn: (&'a [f32], &'a [f32], f32),
    pub fc1: Mat,
    pub fc2: Mat,
}

/// Result of a GPU decode request.
pub(crate) enum DecodeStep {
    Ok(Buf),
    Fallback,
}

struct NormCuda {
    w: Arc<CudaBuf>,
    b: Arc<CudaBuf>,
    eps: f32,
}

struct LayerCuda {
    norm_self: NormCuda,
    self_qkv: CudaLayer,
    self_out: CudaLayer,
    norm_cross: NormCuda,
    cross_q: CudaLayer,
    cross_out: CudaLayer,
    norm_ffn: NormCuda,
    fc1: CudaLayer,
    fc2: CudaLayer,
}

struct Work {
    stream: CudaStream,
    wait_ev: CudaEvent,
    cross_kv_ptr: u64,
    window_positions: u32,
    cross_bias_first: i32,
    cross_bias_end: i32,
    cross_bias_log2: f32,
    cache_k0: CudaBuf,
    cache_v0: CudaBuf,
    /// Bank 1 is allocated lazily only when `step_beams` runs a legacy gather
    /// copy (`need_gather = true`); autonomous `beam_search` never needs it.
    cache_k1: Option<CudaBuf>,
    cache_v1: Option<CudaBuf>,
    bank_bytes: usize,
    x_f32: CudaBuf,
    ln_f16: CudaBuf,
    qkv_f16: CudaBuf,
    att_f16: CudaBuf,
    ffn_f16: CudaBuf,
    x_q8: CudaBuf,
    x_qs: CudaBuf,
    cross_partial: CudaBuf,
    logits_f32: CudaBuf,
    suppress_mask: Option<CudaBuf>,
    beam_scratch: CudaBuf,
    beam_out: CudaBuf,
    control: CudaBuf,
    bars: CudaBuf,
    beam_state: CudaBuf,
    pinned_ctrl: PinnedBuf,
    pinned_logits: PinnedBuf,
    pinned_beam: PinnedBuf,
    pinned_beam_state: PinnedBuf,
    active_gen: u64,
    active_bank: usize,
    slot_len: [usize; MAX_SLOTS],
    mega_plans: [Option<MegaPlan>; MAX_SLOTS + 1],
    beam_plan: Option<MegaPlan>,
    func_smem_cap: [u32; 4],
    #[cfg(test)]
    fail_next_beam: bool,
}

pub(crate) struct WhisperCudaDecoder {
    gpu: &'static CudaGpu,
    cfg: Cfg,
    embed: CudaEmbed,
    dec_pos_f32: Arc<CudaBuf>,
    final_norm: NormCuda,
    layers: Vec<LayerCuda>,
    _rm_scales: Vec<CudaBuf>,
    layers_desc: Arc<CudaBuf>,

    work: Mutex<Work>,
}

fn check_layer_mat(name: &str, mat: &Mat, want_n: u32, want_k: u32) -> Result<CudaLayer, String> {
    if mat.n() != want_n || mat.k() != want_k {
        return Err(format!(
            "whisper cuda decoder {name} shape {}x{}, expected {want_n}x{want_k}",
            mat.n(),
            mat.k()
        ));
    }
    let layer = mat.as_cuda()?.clone();
    match &layer.kind {
        CudaKind::F16(_) => Ok(layer),
        CudaKind::Int8 { group_shift, .. }
            if matches!(*group_shift, 5 | 7) && want_k.is_multiple_of(1u32 << *group_shift) =>
        {
            Ok(layer)
        }
        _ => Err(format!(
            "whisper cuda decoder {name} weight layout unsupported"
        )),
    }
}

fn upload_norm(gpu: &CudaGpu, norm: (&[f32], &[f32], f32), d: usize) -> Result<NormCuda, String> {
    if norm.0.len() != d || norm.1.len() != d {
        return Err("whisper cuda decoder layer norm does not match d_model".into());
    }
    Ok(NormCuda {
        w: gpu.upload_weight_bytes(bytemuck::cast_slice(norm.0))?,
        b: gpu.upload_weight_bytes(bytemuck::cast_slice(norm.1))?,
        eps: norm.2,
    })
}

impl WhisperCudaDecoder {
    pub(crate) fn check_budget(cfg: Cfg, n_layers: usize) -> Result<usize, String> {
        let gpu = CudaGpu::get()?;
        gpu.check_alive()?;
        let d = cfg.d as usize;
        let heads = cfg.heads as usize;
        let ffn = cfg.ffn as usize;
        let vocab = cfg.vocab as usize;
        let positions = cfg.positions as usize;
        let max_tokens = cfg.max_tokens as usize;
        if d == 0 || heads == 0 || vocab == 0 || positions == 0 || max_tokens == 0 {
            return Err("whisper cuda decoder config has zero dimension".into());
        }
        if !d.is_multiple_of(heads) || d / heads != HEAD_DIM {
            return Err(format!(
                "whisper cuda decoder expects head_dim {HEAD_DIM} (d={d}, heads={heads})"
            ));
        }
        if n_layers > 0 && ffn == 0 {
            return Err("whisper cuda decoder ffn width is zero".into());
        }
        let three_d = d
            .checked_mul(3)
            .ok_or_else(|| "whisper cuda decoder 3*d overflows".to_string())?;
        let embed_elems = vocab
            .checked_mul(d)
            .ok_or_else(|| "whisper cuda decoder embed overflows".to_string())?;
        let _ = max_tokens
            .checked_mul(d)
            .ok_or_else(|| "whisper cuda decoder embed_positions overflows".to_string())?;
        let _ = i32::try_from(d).map_err(|_| "whisper d overflows i32".to_string())?;
        let _ = i32::try_from(three_d).map_err(|_| "whisper 3*d overflows i32".to_string())?;
        let _ = i32::try_from(ffn).map_err(|_| "whisper ffn overflows i32".to_string())?;
        let _ = i32::try_from(vocab).map_err(|_| "whisper vocab overflows i32".to_string())?;
        let _ =
            i32::try_from(positions).map_err(|_| "whisper positions overflows i32".to_string())?;
        let _ = i32::try_from(max_tokens)
            .map_err(|_| "whisper max_tokens overflows i32".to_string())?;
        let _ = MAX_SLOTS
            .checked_mul(n_layers.max(1))
            .and_then(|v| v.checked_mul(heads))
            .and_then(|v| v.checked_mul(max_tokens))
            .and_then(|v| v.checked_mul(HEAD_DIM))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "whisper cuda self_kv cache overflows".to_string())?;
        Ok(embed_elems)
    }

    pub(crate) fn build(
        cfg: Cfg,
        embed_upload: EmbedUpload<'_>,
        decoder_positions: &[f32],
        decoder_norm: (&[f32], &[f32], f32),
        uploads: Vec<LayerUpload<'_>>,
    ) -> Result<Self, String> {
        let n_layers = uploads.len();
        let embed_elems = Self::check_budget(cfg, n_layers)?;
        let gpu = CudaGpu::get()?;
        if !gpu.supports_cooperative_launch() || !cfg.ffn.is_multiple_of(8) {
            return Err("unsupported cooperative Whisper decoder".into());
        }
        let d = cfg.d as usize;
        let heads = cfg.heads as usize;
        let ffn = cfg.ffn as usize;
        let vocab = cfg.vocab as usize;
        let max_tokens = cfg.max_tokens as usize;
        if decoder_positions.len() != max_tokens * d {
            return Err("whisper cuda decoder embed_positions length mismatch".into());
        }

        gpu.set_current()?;
        let embed = match embed_upload {
            EmbedUpload::F16(bits) => {
                if bits.len() != embed_elems {
                    return Err("whisper cuda decoder embed length mismatch".into());
                }
                CudaEmbed::F16(gpu.upload_weight_bytes(bytemuck::cast_slice(bits))?)
            }
            EmbedUpload::Q8_0 { codes, scales } => {
                if !d.is_multiple_of(32) || codes.len() != embed_elems {
                    return Err("whisper cuda decoder Q8_0 embed length mismatch".into());
                }
                let groups = d / 32;
                if scales.len() != vocab * groups {
                    return Err("whisper cuda decoder Q8_0 embed scales length mismatch".into());
                }
                // Keep row-major `[vocab, groups]` layout in native f16 (1 sector/warp, bit-exact for Q8_0).
                let mut scales_f16 = vec![0u16; scales.len()];
                crate::cpu::half::narrow(scales, &mut scales_f16);
                CudaEmbed::Q8_0 {
                    codes: gpu.upload_weight_bytes(bytemuck::cast_slice(codes))?,
                    scales: gpu.upload_weight_bytes(bytemuck::cast_slice(&scales_f16))?,
                }
            }
            EmbedUpload::Q8_0F16 { codes, scales_f16 } => {
                if !d.is_multiple_of(32) || codes.len() != embed_elems {
                    return Err("whisper cuda decoder Q8_0 embed length mismatch".into());
                }
                let groups = d / 32;
                if scales_f16.len() != vocab * groups {
                    return Err("whisper cuda decoder Q8_0 embed scales length mismatch".into());
                }
                CudaEmbed::Q8_0 {
                    codes: gpu.upload_weight_bytes(bytemuck::cast_slice(codes))?,
                    scales: gpu.upload_weight_bytes(bytemuck::cast_slice(scales_f16))?,
                }
            }
        };
        let dec_pos_f32 = gpu.upload_weight_bytes(bytemuck::cast_slice(decoder_positions))?;
        let final_norm = upload_norm(gpu, decoder_norm, d)?;
        let three_d = cfg.d * 3;
        let stream = gpu.create_stream()?;
        let wait_ev = gpu.create_event(false)?;
        let mut layers = Vec::with_capacity(n_layers);
        let mut layer_descs = Vec::with_capacity(n_layers);
        let mut rm_scales = Vec::with_capacity(n_layers * 6);
        for u in uploads {
            let layer = LayerCuda {
                norm_self: upload_norm(gpu, u.norm_self, d)?,
                self_qkv: check_layer_mat("self_qkv", &u.self_qkv, three_d, cfg.d)?,
                self_out: check_layer_mat("self_out", &u.self_out, cfg.d, cfg.d)?,
                norm_cross: upload_norm(gpu, u.norm_cross, d)?,
                cross_q: check_layer_mat("cross_q", &u.cross_q, cfg.d, cfg.d)?,
                cross_out: check_layer_mat("cross_out", &u.cross_out, cfg.d, cfg.d)?,
                norm_ffn: upload_norm(gpu, u.norm_ffn, d)?,
                fc1: check_layer_mat("fc1", &u.fc1, cfg.ffn, cfg.d)?,
                fc2: check_layer_mat("fc2", &u.fc2, cfg.d, cfg.ffn)?,
            };
            layer_descs.push(WdLayerDesc {
                norm_self_w: layer.norm_self.w.ptr(),
                norm_self_b: layer.norm_self.b.ptr(),
                norm_cross_w: layer.norm_cross.w.ptr(),
                norm_cross_b: layer.norm_cross.b.ptr(),
                norm_ffn_w: layer.norm_ffn.w.ptr(),
                norm_ffn_b: layer.norm_ffn.b.ptr(),
                norm_self_eps: layer.norm_self.eps,
                norm_cross_eps: layer.norm_cross.eps,
                norm_ffn_eps: layer.norm_ffn.eps,
                _pad: 0,
                self_qkv: mat_desc(gpu, &layer.self_qkv, stream.raw(), &mut rm_scales)?,
                self_out: mat_desc(gpu, &layer.self_out, stream.raw(), &mut rm_scales)?,
                cross_q: mat_desc(gpu, &layer.cross_q, stream.raw(), &mut rm_scales)?,
                cross_out: mat_desc(gpu, &layer.cross_out, stream.raw(), &mut rm_scales)?,
                fc1: mat_desc(gpu, &layer.fc1, stream.raw(), &mut rm_scales)?,
                fc2: mat_desc(gpu, &layer.fc2, stream.raw(), &mut rm_scales)?,
            });
            layers.push(layer);
        }
        if !rm_scales.is_empty() {
            gpu.wait_stream(stream.raw(), wait_ev.raw(), "whisper decoder scale pack")?;
        }
        let layers_desc = if layer_descs.is_empty() {
            gpu.upload_weight_bytes(&[0u8; 16])?
        } else {
            gpu.upload_weight_bytes(bytemuck::cast_slice(&layer_descs))?
        };
        let bars_bytes = (WD_BARS_WORDS * size_of::<u32>()).max(16);

        let bank_bytes = (MAX_SLOTS * n_layers.max(1) * heads * max_tokens * HEAD_DIM * 2).max(16);
        let partial_splits = MEGA_CROSS_SPLITS as usize;
        let partial_bytes = (heads * MAX_SLOTS * partial_splits * 68 * 4).max(16);
        let logits_bytes = (MAX_SLOTS * vocab * 4).max(16);
        let beam_scratch_bytes = (MEGA_MAX_GRID * MAX_SLOTS * size_of::<WdBeamRec>()).max(16);
        let beam_out_bytes = (MAX_SLOTS * size_of::<WdBeamRec>()).max(16);
        let beam_state_bytes = size_of::<WdBeamState>().max(16);
        let max_q_k = d.max(ffn).max(32);
        let x_q8_bytes = (MAX_SLOTS * max_q_k).max(16);
        let x_qs_bytes = (MAX_SLOTS * max_q_k.div_ceil(32) * 4).max(16);
        let work = Work {
            stream,
            wait_ev,
            cross_kv_ptr: 0,
            window_positions: 0,
            cross_bias_first: 0,
            cross_bias_end: 0,
            cross_bias_log2: 0.0,
            cache_k0: gpu.alloc_dev(bank_bytes)?,
            cache_v0: gpu.alloc_dev(bank_bytes)?,
            cache_k1: None,
            cache_v1: None,
            bank_bytes,
            x_f32: gpu.alloc_dev((MAX_SLOTS * d * 4).max(16))?,
            ln_f16: gpu.alloc_dev((MAX_SLOTS * d * 2).max(16))?,
            qkv_f16: gpu.alloc_dev((MAX_SLOTS * d * 3 * 2).max(16))?,
            att_f16: gpu.alloc_dev((MAX_SLOTS * d * 2).max(16))?,
            ffn_f16: gpu.alloc_dev((MAX_SLOTS * ffn.max(1) * 2).max(16))?,
            x_q8: gpu.alloc_dev(x_q8_bytes)?,
            x_qs: gpu.alloc_dev(x_qs_bytes)?,
            cross_partial: gpu.alloc_dev(partial_bytes)?,
            logits_f32: gpu.alloc_dev(logits_bytes)?,
            suppress_mask: None,
            beam_scratch: gpu.alloc_dev(beam_scratch_bytes)?,
            beam_out: gpu.alloc_dev(beam_out_bytes)?,
            control: gpu.alloc_dev(CONTROL_BYTES)?,
            bars: gpu.alloc_dev_zeroed(bars_bytes)?,
            beam_state: gpu.alloc_dev(beam_state_bytes)?,
            pinned_ctrl: gpu.alloc_pinned(CONTROL_BYTES)?,
            pinned_logits: gpu.alloc_pinned(logits_bytes)?,
            pinned_beam: gpu.alloc_pinned(beam_out_bytes)?,
            pinned_beam_state: gpu.alloc_pinned(beam_state_bytes)?,
            active_gen: 0,
            active_bank: 0,
            slot_len: [0; MAX_SLOTS],
            mega_plans: [None; MAX_SLOTS + 1],
            beam_plan: None,
            func_smem_cap: [0; 4],
            #[cfg(test)]
            fail_next_beam: false,
        };
        Ok(Self {
            gpu,
            cfg,
            embed,
            dec_pos_f32,
            final_norm,
            layers,
            _rm_scales: rm_scales,
            layers_desc,

            work: Mutex::new(work),
        })
    }

    fn invalidate(work: &mut Work) {
        work.active_gen = 0;
        work.cross_kv_ptr = 0;
        work.window_positions = 0;
        work.cross_bias_first = 0;
        work.cross_bias_end = 0;
        work.cross_bias_log2 = 0.0;
        work.active_bank = 0;
        work.slot_len = [0; MAX_SLOTS];
    }

    fn bank_ptrs(work: &Work, bank: usize) -> Result<(u64, u64), String> {
        if bank == 0 {
            Ok((work.cache_k0.ptr(), work.cache_v0.ptr()))
        } else {
            let k = work
                .cache_k1
                .as_ref()
                .ok_or_else(|| "whisper cuda KV bank 1 unallocated".to_string())?;
            let v = work
                .cache_v1
                .as_ref()
                .ok_or_else(|| "whisper cuda KV bank 1 unallocated".to_string())?;
            Ok((k.ptr(), v.ptr()))
        }
    }

    #[cfg(test)]
    pub(crate) fn inject_next_beam_error(&self) {
        self.work.lock().fail_next_beam = true;
    }

    #[cfg(test)]
    pub(crate) fn has_bank1_allocated(&self) -> bool {
        let w = self.work.lock();
        w.cache_k1.is_some() || w.cache_v1.is_some()
    }

    pub(crate) fn begin_window(
        &self,
        counts: Option<Counts>,
        encode: impl FnOnce() -> Option<(u64, u32, u32, usize, Option<*mut c_void>)>,
    ) -> Option<u64> {
        let mut work = self.work.lock();
        let (ptr, positions, d, n_layers, ready_ev) = encode()?;
        if ptr == 0
            || positions == 0
            || positions > self.cfg.positions
            || d != self.cfg.d
            || n_layers != self.layers.len()
        {
            return None;
        }
        let (bias_first, bias_end, bias_log2) = match counts {
            Some(c) => {
                if c.first > c.end || c.end > positions as usize {
                    return None;
                }
                (
                    c.first as i32,
                    c.end as i32,
                    c.log * std::f32::consts::LOG2_E,
                )
            }
            None => (0, 0, 0.0),
        };
        if let Some(ev) = ready_ev {
            crate::gpu::try_run(|| {
                self.gpu.set_current()?;
                self.gpu.stream_wait_event(work.stream.raw(), ev)
            })?;
        }
        work.cross_kv_ptr = ptr;
        work.window_positions = positions;
        work.cross_bias_first = bias_first;
        work.cross_bias_end = bias_end;
        work.cross_bias_log2 = bias_log2;
        work.active_gen = work.active_gen.wrapping_add(1).max(1);
        work.active_bank = 0;
        work.slot_len = [0; MAX_SLOTS];
        Some(work.active_gen)
    }

    /// Uploads the static post-first-token suppress bitset (`id > eos || id in suppress`)
    /// so `step_beams` can fuse `log_sum_exp + mask + top-K` inside the megakernel.
    pub(crate) fn set_suppress_mask(&self, eos: usize, suppress: &[usize]) {
        let vocab = self.cfg.vocab as usize;
        let words = vocab.div_ceil(32).max(1);
        let mut bits = vec![0u32; words];
        for id in eos.saturating_add(1)..vocab {
            bits[id >> 5] |= 1u32 << (id & 31);
        }
        for &id in suppress {
            if id < vocab {
                bits[id >> 5] |= 1u32 << (id & 31);
            }
        }
        if self.gpu.set_current().is_err() {
            return;
        }
        let bytes = words * size_of::<u32>();
        let Ok(buf) = self.gpu.alloc_dev(bytes.max(16)) else {
            return;
        };
        if self
            .gpu
            .upload_htod(&buf, bytemuck::cast_slice(&bits))
            .is_ok()
        {
            self.work.lock().suppress_mask = Some(buf);
        }
    }

    pub(crate) fn feed(
        &self,
        gen: u64,
        slot: u32,
        prefix: &[usize],
        tokens: &[usize],
        first_and_last: bool,
    ) -> DecodeStep {
        if tokens.is_empty() || (slot as usize) >= MAX_SLOTS {
            return DecodeStep::Fallback;
        }
        let total = prefix.len().saturating_add(tokens.len());
        if total > self.cfg.max_tokens as usize {
            return DecodeStep::Fallback;
        }
        let mut work = self.work.lock();
        if work.active_gen != gen || work.cross_kv_ptr == 0 {
            return DecodeStep::Fallback;
        }
        let s = slot as usize;
        if work.slot_len[s] != prefix.len() {
            if work.slot_len[s] > prefix.len() {
                work.slot_len[s] = prefix.len();
            } else {
                return DecodeStep::Fallback;
            }
        }
        let vocab = self.cfg.vocab as usize;
        let mut first_logits = if first_and_last {
            Some(Buf::scratch(vocab))
        } else {
            None
        };
        let mut last_logits = Buf::scratch(vocab);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = (tokens.len() - offset).min(MAX_SLOTS);
            let start_pos = prefix.len() + offset;
            let want_first = first_and_last && offset == 0;
            let want_last = offset + chunk == tokens.len();
            match crate::gpu::try_run(|| {
                self.run_chunk(
                    &mut work,
                    &tokens[offset..offset + chunk],
                    start_pos,
                    slot as i32,
                    false,
                    &[],
                    &[],
                    want_first || want_last,
                    0,
                )
            }) {
                Some(n_rows) => {
                    work.slot_len[s] = start_pos + chunk;
                    if want_first || want_last {
                        let host = work.pinned_logits.as_f32_slice(n_rows * vocab);
                        if let Some(dst) = first_logits.as_mut() {
                            if want_first {
                                dst.copy_from_slice(&host[..vocab]);
                            }
                        }
                        if want_last {
                            let row = (n_rows - 1) * vocab;
                            last_logits.copy_from_slice(&host[row..row + vocab]);
                        }
                    }
                }
                None => {
                    Self::invalidate(&mut work);
                    return DecodeStep::Fallback;
                }
            }
            offset += chunk;
        }
        if let Some(first) = first_logits {
            let mut both = Buf::scratch(2 * vocab);
            both[..vocab].copy_from_slice(&first);
            both[vocab..].copy_from_slice(&last_logits);
            DecodeStep::Ok(both)
        } else {
            DecodeStep::Ok(last_logits)
        }
    }

    /// Return scored candidates when the mask and beam rules allow it.
    /// Otherwise copy full logits for the host beam search.
    pub(crate) fn step_beams(
        &self,
        gen: u64,
        src_slots: &[u32],
        beam_prefixes: &[&[usize]],
        tokens: &[usize],
        offered: usize,
    ) -> Option<crate::models::parts::beam::StepOut> {
        use crate::models::parts::beam::StepOut;
        let m = tokens.len();
        if m == 0 || m > MAX_SLOTS || src_slots.len() != m || beam_prefixes.len() != m {
            return None;
        }
        let max_tok = self.cfg.max_tokens as usize;
        let mut prefix_lens = [0u32; MAX_SLOTS];
        let mut work = self.work.lock();
        if work.active_gen != gen || work.cross_kv_ptr == 0 {
            return None;
        }
        let mut need_gather = false;
        for i in 0..m {
            let src = src_slots[i] as usize;
            let plen = beam_prefixes[i].len();
            if src >= MAX_SLOTS || plen >= max_tok || work.slot_len[src] != plen {
                return None;
            }
            prefix_lens[i] = plen as u32;
            if src != i && plen > 0 {
                need_gather = true;
            }
        }
        let offered = if offered <= MEGA_MAX_TOPK
            && work.suppress_mask.is_some()
            && !mega_topk_disabled_by_env()
        {
            offered
        } else {
            0
        };
        if crate::gpu::try_run(|| {
            self.run_chunk(
                &mut work,
                tokens,
                0,
                if m == 1 && src_slots[0] == 0 { 0 } else { -1 },
                need_gather,
                src_slots,
                &prefix_lens[..m],
                true,
                offered as i32,
            )
        })
        .is_none()
        {
            Self::invalidate(&mut work);
            return None;
        }
        if need_gather {
            work.active_bank ^= 1;
        }
        for (i, &plen) in prefix_lens[..m].iter().enumerate() {
            work.slot_len[i] = plen as usize + 1;
        }
        if offered == 0 {
            let len = m * self.cfg.vocab as usize;
            let mut logits = Buf::scratch(len);
            logits.copy_from_slice(work.pinned_logits.as_f32_slice(len));
            return Some(StepOut::Logits(logits));
        }
        let rec_bytes = m * size_of::<WdBeamRec>();
        let raw = &work.pinned_beam.as_mut_bytes(rec_bytes);
        let recs: &[WdBeamRec] = bytemuck::cast_slice(raw);
        let mut out = Vec::with_capacity(m);
        for rec in recs {
            let mut offers = Vec::with_capacity(offered);
            for j in 0..offered {
                let id = rec.top_id[j];
                if id == u32::MAX {
                    break;
                }
                let lp = (rec.top_v[j] - rec.max_v) - rec.sum_v;
                offers.push((id as usize, lp));
            }
            out.push(offers);
        }
        Some(StepOut::Offers(out))
    }

    fn mega_func_slot(&self, m: usize) -> (*mut c_void, usize) {
        let fns = self.gpu.fns();
        match m {
            1 => (fns.wd_megakernel_m1, 0),
            5 => (fns.wd_megakernel_m5, 1),
            _ => (fns.wd_megakernel_m8, 2),
        }
    }

    fn compute_plan(
        &self,
        work: &mut Work,
        func: *mut c_void,
        slot: usize,
        max_m: usize,
    ) -> Option<MegaPlan> {
        let d = self.cfg.d as usize;
        let ffn = self.cfg.ffn as usize;
        let max_k = d.max(ffn);
        let q_bytes = ((max_m * max_k + 15) & !15) + ((max_m * max_k.div_ceil(32) * 4 + 15) & !15);
        let f16_d_bytes = (max_m * d * 2 + 15) & !15;
        let lm_act_bytes = match &self.embed {
            CudaEmbed::F16(_) => f16_d_bytes,
            CudaEmbed::Q8_0 { .. } => {
                ((max_m * d + 15) & !15) + ((max_m * d.div_ceil(32) * 4 + 15) & !15)
            }
        };
        let lm_topk_slots = match &self.embed {
            CudaEmbed::F16(_) => 16,
            CudaEmbed::Q8_0 { .. } => 32,
        };
        let lm_topk_bytes = lm_act_bytes + lm_topk_slots * max_m * 34 * 4;
        let cross_bytes = max_m * 16 * 66 * 4;
        let self_attn_bytes = 16 * 66 * 4 + WD_BEAM_MAX_T;
        let pool_bytes = q_bytes
            .max(f16_d_bytes)
            .max(lm_topk_bytes)
            .max(cross_bytes)
            .max(self_attn_bytes);
        let smem_raw = WD_SMEM_HDR_BYTES + pool_bytes;
        let smem_bytes = u32::try_from((smem_raw + 15) & !15).ok()?;
        let max_optin = self.gpu.max_optin_smem();
        if smem_bytes > max_optin {
            return None;
        }
        if smem_bytes > work.func_smem_cap[slot] {
            self.gpu.set_max_dynamic_smem(func, smem_bytes).ok()?;
            work.func_smem_cap[slot] = smem_bytes;
        }
        let occ = self
            .gpu
            .max_active_blocks_per_sm(func, WD_THREADS, smem_bytes)
            .ok()?;
        if occ == 0 {
            return None;
        }
        let sm = self.gpu.sm_count();
        let mult = mega_cta_mult_env().map_or(1, |v| v.min(occ));
        let grid_x = (sm * mult).min(MEGA_MAX_GRID as u32);
        if grid_x < max_m as u32 {
            return None;
        }
        let cross_splits = ((grid_x as i32) / (self.cfg.heads as i32)).clamp(1, MEGA_CROSS_SPLITS);
        Some(MegaPlan {
            grid_x,
            smem_bytes,
            sm_pool_bytes: (smem_bytes as usize - WD_SMEM_HDR_BYTES) as i32,
            cross_splits,
        })
    }

    fn resolve_mega_plan(&self, work: &mut Work, m: usize) -> Option<MegaPlan> {
        if let Some(plan) = work.mega_plans[m] {
            return Some(plan);
        }
        let (func, slot) = self.mega_func_slot(m);
        let max_m = match m {
            1 => 1usize,
            5 => 5usize,
            _ => MAX_SLOTS,
        };
        let plan = self.compute_plan(work, func, slot, max_m)?;
        work.mega_plans[m] = Some(plan);
        Some(plan)
    }

    fn resolve_beam_plan(&self, work: &mut Work) -> Option<MegaPlan> {
        if let Some(plan) = work.beam_plan {
            return Some(plan);
        }
        let func = self.gpu.fns().wd_beam_megakernel_m5;
        let plan = self.compute_plan(work, func, 3, WD_BEAM_MAX_W)?;
        work.beam_plan = Some(plan);
        Some(plan)
    }

    fn lm_head_desc(&self) -> (u64, WdMatDesc) {
        match &self.embed {
            CudaEmbed::F16(buf) => (
                buf.ptr(),
                WdMatDesc {
                    w_ptr: buf.ptr(),
                    s_ptr: 0,
                    bias_ptr: self.gpu.dummy_bias_ptr(),
                    n: self.cfg.vocab as i32,
                    k: self.cfg.d as i32,
                    flags: 0,
                    gshift: 0,
                },
            ),
            CudaEmbed::Q8_0 { codes, scales } => (
                0u64,
                WdMatDesc {
                    w_ptr: codes.ptr(),
                    s_ptr: scales.ptr(),
                    bias_ptr: self.gpu.dummy_bias_ptr(),
                    n: self.cfg.vocab as i32,
                    k: self.cfg.d as i32,
                    flags: WD_MAT_INT8 | WD_MAT_F16_SCALE,
                    gshift: 5,
                },
            ),
        }
    }

    /// Autonomous single-launch GPU beam search (`Rules::Transformers`, `2 <= width <= 5`).
    /// Runs step 0 (`begin_suppress`) on host from `first_logits`, then executes all
    /// subsequent steps (`1..limit`) inside one cooperative GPU launch with zero host syncs
    /// and zero KV cache copies. Leaves prompt KV (`0..prompt_len`) in slot 0 untouched.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn beam_search(
        &self,
        gen: u64,
        slot: u32,
        prompt_len: usize,
        first_logits: &[f32],
        width: usize,
        limit: usize,
        eos: usize,
        mask_first: impl FnOnce(&mut [f32]),
    ) -> Option<crate::models::parts::beam::Best> {
        use crate::models::parts::beam::{log_sum_exp, top, Best};
        let vocab = self.cfg.vocab as usize;
        if !(2..=WD_BEAM_MAX_W).contains(&width)
            || slot != 0
            || limit == 0
            || prompt_len + limit > self.cfg.max_tokens as usize
            || self.cfg.max_tokens as usize > WD_BEAM_MAX_T
            || first_logits.len() != vocab
            || mega_topk_disabled_by_env()
        {
            return None;
        }
        let mut work = self.work.lock();
        if work.active_gen != gen
            || work.cross_kv_ptr == 0
            || work.suppress_mask.is_none()
            || work.slot_len[0] != prompt_len
        {
            return None;
        }
        self.gpu.check_alive().ok()?;
        self.gpu.set_current().ok()?;
        let plan = self.resolve_beam_plan(&mut work)?;

        // Step 0 (`generated = 0`): score `first_logits` on host with `begin_suppress`.
        let offered = width + 1;
        let (max_v, log_sum) = log_sum_exp(first_logits);
        let mut masked = Buf::scratch(vocab);
        masked.copy_from_slice(first_logits);
        mask_first(&mut masked);
        let mut offers = Vec::with_capacity(offered + 1);
        top(&masked, offered, &mut offers);
        drop(masked);
        let mut candidates: Vec<(f32, usize)> = offers
            .into_iter()
            .map(|(tok, logit)| ((logit - max_v) - log_sum, tok))
            .collect();
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

        let last0 = limit == 1;
        let mut ended: Vec<(Vec<usize>, f32, f32)> = Vec::with_capacity(width * 2);
        let mut kept: Vec<(usize, f32)> = Vec::with_capacity(width);
        for (place, &(score, token)) in candidates.iter().take(2 * width).enumerate() {
            let ends = token == eos || last0;
            if ends && place < width {
                let mut toks = Vec::new();
                if token != eos {
                    toks.push(token);
                }
                ended.push((toks, score, score));
            }
            if !ends && kept.len() < width {
                kept.push((token, score));
            }
        }
        ended.sort_by(|a, b| b.2.total_cmp(&a.2));
        ended.truncate(width);
        let done0 = ended.len() >= width
            && kept
                .first()
                .is_none_or(|&(_, score)| score <= ended[width - 1].2);
        if kept.is_empty() || done0 || last0 {
            if ended.is_empty() {
                ended = kept
                    .into_iter()
                    .map(|(tok, score)| (vec![tok], score, score))
                    .collect();
            }
            return Some(
                ended
                    .into_iter()
                    .max_by(|a, b| a.2.total_cmp(&b.2))
                    .map(|(tokens, sum, _)| Best {
                        log_probability: sum / (tokens.len() + 1) as f32,
                        tokens,
                    })
                    .unwrap_or(Best {
                        tokens: Vec::new(),
                        log_probability: 0.0,
                    }),
            );
        }

        // Prepare initial `WdBeamState` for steps `1..limit` on GPU.
        // SAFETY: `WdBeamState` is all-zero valid (`#[repr(C)]` primitives/arrays).
        let mut st: WdBeamState = unsafe { std::mem::zeroed() };
        st.width = width as i32;
        st.limit = limit as i32;
        st.eos = eos as i32;
        st.prompt_len = prompt_len as i32;
        st.step = 1;
        st.n_live = kept.len() as i32;
        st.n_ended = ended.len() as i32;
        st.done = 0;
        st.buf_idx = 0;
        for (b, &(tok, score)) in kept.iter().enumerate() {
            st.live_score[b] = score;
            st.cur_tokens[b] = tok as u32;
            st.live_tokens[0][b][0] = tok as u32;
        }
        for (e, (toks, sum, rank)) in ended.iter().enumerate() {
            st.ended_sum[e] = *sum;
            st.ended_rank[e] = *rank;
            st.ended_len[e] = toks.len() as u32;
            st.ended_order[e] = e as i32;
            for (i, &tk) in toks.iter().enumerate() {
                st.ended_tokens[e][i] = tk as u32;
            }
        }

        let mut ctrl = [0u32; CTRL_WORDS];
        for (b, &(tok, _)) in kept.iter().enumerate() {
            ctrl[b] = tok as u32;
            ctrl[8 + b] = prompt_len as u32;
        }
        let (k_bank_ptr, v_bank_ptr) = Self::bank_ptrs(&work, work.active_bank).ok()?;
        let mask_ptr = work.suppress_mask.as_ref()?.ptr();
        let (embed_f16_ptr, lm_head) = self.lm_head_desc();
        let args_struct = WdMegaArgs {
            layers_ptr: self.layers_desc.ptr(),
            embed_f16: embed_f16_ptr,
            dec_pos_f32: self.dec_pos_f32.ptr(),
            final_norm_w: self.final_norm.w.ptr(),
            final_norm_b: self.final_norm.b.ptr(),
            cross_kv_f16: work.cross_kv_ptr,
            k_src: k_bank_ptr,
            v_src: v_bank_ptr,
            k_dst: k_bank_ptr,
            v_dst: v_bank_ptr,
            x_f32: work.x_f32.ptr(),
            ln_f16: work.ln_f16.ptr(),
            qkv_f16: work.qkv_f16.ptr(),
            att_f16: work.att_f16.ptr(),
            ffn_f16: work.ffn_f16.ptr(),
            x_q8: work.x_q8.ptr(),
            x_qs: work.x_qs.ptr(),
            cross_partial: work.cross_partial.ptr(),
            logits_f32: work.logits_f32.ptr(),
            suppress_mask: mask_ptr,
            beam_scratch: work.beam_scratch.ptr(),
            beam_out: work.beam_out.ptr(),
            control: work.control.ptr(),
            bars: work.bars.ptr(),
            beam_state: work.beam_state.ptr(),
            lm_head,
            final_norm_eps: self.final_norm.eps,
            n_layers: self.layers.len() as i32,
            d: self.cfg.d as i32,
            heads: self.cfg.heads as i32,
            ffn: self.cfg.ffn as i32,
            vocab: self.cfg.vocab as i32,
            positions: work.window_positions as i32,
            max_tokens: self.cfg.max_tokens as i32,
            m: kept.len() as i32,
            causal_slot: -1,
            need_gather: 0,
            compute_logits: 1,
            cross_splits: plan.cross_splits,
            topk_k: offered as i32,
            sm_pool_bytes: plan.sm_pool_bytes,
            cross_bias_first: work.cross_bias_first,
            cross_bias_end: work.cross_bias_end,
            cross_bias_log2: work.cross_bias_log2,
        };

        let host_ctrl = work.pinned_ctrl.as_mut_bytes(CONTROL_BYTES);
        host_ctrl[..CTRL_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&ctrl));
        host_ctrl[CTRL_HEADER_BYTES..CONTROL_BYTES]
            .copy_from_slice(bytemuck::bytes_of(&args_struct));
        let host_st = work
            .pinned_beam_state
            .as_mut_bytes(size_of::<WdBeamState>());
        host_st.copy_from_slice(st.as_bytes());

        let stream = work.stream.raw();
        let func = self.gpu.fns().wd_beam_megakernel_m5;
        let args_dev_ptr = work.control.ptr() + CTRL_HEADER_BYTES as u64;
        let ctrl_dev_ptr = work.control.ptr();
        let ctrl_host_ptr = work.pinned_ctrl.as_ptr();
        let st_dev_ptr = work.beam_state.ptr();
        let st_host_ptr = work.pinned_beam_state.as_ptr();
        let out_off = std::mem::offset_of!(WdBeamState, out_len);
        let out_tok_off = std::mem::offset_of!(WdBeamState, out_tokens);
        let out_tok_bytes = WD_BEAM_MAX_T * size_of::<u32>();

        let run_res = crate::gpu::try_run(|| {
            #[cfg(test)]
            if std::mem::take(&mut work.fail_next_beam) {
                return Err("injected mid-window CUDA beam error".into());
            }
            self.gpu
                .memset_d32_async(work.bars.ptr(), 0, WD_BARS_WORDS, stream)?;
            self.gpu
                .upload_htod_async(ctrl_dev_ptr, ctrl_host_ptr, CONTROL_BYTES, stream)?;
            self.gpu.upload_htod_async(
                st_dev_ptr,
                st_host_ptr,
                size_of::<WdBeamState>(),
                stream,
            )?;
            let mut a_args = args_dev_ptr;
            let mut kargs: [*mut c_void; 1] = [(&raw mut a_args).cast()];
            self.gpu.launch_cooperative_kernel(
                func,
                (plan.grid_x, 1, 1),
                (WD_THREADS, 1, 1),
                plan.smem_bytes,
                stream,
                &mut kargs,
            )?;
            // Download ONLY out_len + out_log_prob (8 bytes) and out_tokens (1,792 bytes)
            // into `pinned_beam_state` (sized `size_of::<WdBeamState>() == 42,488` bytes,
            // already consumed by the preceding `upload_htod_async` on the same stream).
            let host_out_meta = work.pinned_beam_state.as_mut_ptr();
            // SAFETY: `pinned_beam_state` holds `size_of::<WdBeamState>() >= 16 + out_tok_bytes`.
            let host_out_toks = unsafe { host_out_meta.add(16) };
            self.gpu
                .download_dtoh_async(host_out_meta, st_dev_ptr + out_off as u64, 8, stream)?;
            self.gpu.download_dtoh_async(
                host_out_toks,
                st_dev_ptr + out_tok_off as u64,
                out_tok_bytes,
                stream,
            )?;
            self.gpu
                .wait_stream(stream, work.wait_ev.raw(), "cuda whisper beam megakernel")
        });
        if run_res.is_none() {
            Self::invalidate(&mut work);
            return None;
        }

        let raw = work.pinned_beam_state.as_mut_bytes(16 + out_tok_bytes);
        let out_len =
            i32::from_ne_bytes(raw[0..4].try_into().ok()?).clamp(0, limit as i32) as usize;
        let out_lp = f32::from_ne_bytes(raw[4..8].try_into().ok()?);
        let tok_u32: &[u32] = bytemuck::cast_slice(&raw[16..16 + out_len * 4]);
        let tokens = tok_u32.iter().map(|&t| t as usize).collect();
        Some(Best {
            tokens,
            log_probability: out_lp,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk(
        &self,
        work: &mut Work,
        tokens: &[usize],
        start_pos: usize,
        causal_slot: i32,
        need_gather: bool,
        src_slots: &[u32],
        prefix_lens: &[u32],
        compute_logits: bool,
        topk_k: i32,
    ) -> Result<usize, String> {
        let m = tokens.len();
        let vocab = self.cfg.vocab as usize;
        self.gpu.check_alive()?;
        self.gpu.set_current()?;
        let plan = self
            .resolve_mega_plan(work, m)
            .ok_or("CUDA cooperative decoder unavailable")?;
        let stream = work.stream.raw();
        let use_topk = compute_logits && topk_k > 0;

        let mut ctrl = [0u32; CTRL_WORDS];
        for i in 0..m {
            let tok = tokens[i];
            if tok >= vocab {
                return Err(format!("whisper token {tok} >= vocab {vocab}"));
            }
            ctrl[i] = tok as u32;
            ctrl[8 + i] = if prefix_lens.is_empty() {
                (start_pos + i) as u32
            } else {
                prefix_lens[i]
            };
        }
        if need_gather {
            ctrl[16..16 + m].copy_from_slice(&src_slots[..m]);
        }

        let src_bank = work.active_bank;
        let dst_bank = if need_gather { src_bank ^ 1 } else { src_bank };
        if (src_bank == 1 || dst_bank == 1) && work.cache_k1.is_none() {
            let k1 = self.gpu.alloc_dev(work.bank_bytes)?;
            let v1 = self.gpu.alloc_dev(work.bank_bytes)?;
            work.cache_k1 = Some(k1);
            work.cache_v1 = Some(v1);
        }
        let (k_src, v_src) = Self::bank_ptrs(work, src_bank)?;
        let (k_dst, v_dst) = Self::bank_ptrs(work, dst_bank)?;
        let mask_ptr = work.suppress_mask.as_ref().map_or(0, CudaBuf::ptr);
        let (embed_f16_ptr, lm_head) = self.lm_head_desc();
        let args_struct = WdMegaArgs {
            layers_ptr: self.layers_desc.ptr(),
            embed_f16: embed_f16_ptr,
            dec_pos_f32: self.dec_pos_f32.ptr(),
            final_norm_w: self.final_norm.w.ptr(),
            final_norm_b: self.final_norm.b.ptr(),
            cross_kv_f16: work.cross_kv_ptr,
            k_src,
            v_src,
            k_dst,
            v_dst,
            x_f32: work.x_f32.ptr(),
            ln_f16: work.ln_f16.ptr(),
            qkv_f16: work.qkv_f16.ptr(),
            att_f16: work.att_f16.ptr(),
            ffn_f16: work.ffn_f16.ptr(),
            x_q8: work.x_q8.ptr(),
            x_qs: work.x_qs.ptr(),
            cross_partial: work.cross_partial.ptr(),
            logits_f32: work.logits_f32.ptr(),
            suppress_mask: mask_ptr,
            beam_scratch: work.beam_scratch.ptr(),
            beam_out: work.beam_out.ptr(),
            control: work.control.ptr(),
            bars: work.bars.ptr(),
            beam_state: 0,
            lm_head,
            final_norm_eps: self.final_norm.eps,
            n_layers: self.layers.len() as i32,
            d: self.cfg.d as i32,
            heads: self.cfg.heads as i32,
            ffn: self.cfg.ffn as i32,
            vocab: self.cfg.vocab as i32,
            positions: work.window_positions as i32,
            max_tokens: self.cfg.max_tokens as i32,
            m: m as i32,
            causal_slot,
            need_gather: i32::from(need_gather),
            compute_logits: i32::from(compute_logits),
            cross_splits: plan.cross_splits,
            topk_k: if use_topk { topk_k } else { 0 },
            sm_pool_bytes: plan.sm_pool_bytes,
            cross_bias_first: work.cross_bias_first,
            cross_bias_end: work.cross_bias_end,
            cross_bias_log2: work.cross_bias_log2,
        };

        let host_ctrl = work.pinned_ctrl.as_mut_bytes(CONTROL_BYTES);
        host_ctrl[..CTRL_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&ctrl));
        host_ctrl[CTRL_HEADER_BYTES..CONTROL_BYTES]
            .copy_from_slice(bytemuck::bytes_of(&args_struct));

        let (func, _) = self.mega_func_slot(m);
        let args_dev_ptr = work.control.ptr() + CTRL_HEADER_BYTES as u64;
        let ctrl_dev_ptr = work.control.ptr();
        let ctrl_host_ptr = work.pinned_ctrl.as_ptr();
        let logits_dev_ptr = work.logits_f32.ptr();
        let logits_host_ptr = work.pinned_logits.as_mut_ptr();
        let logits_bytes = m * vocab * 4;
        let beam_dev_ptr = work.beam_out.ptr();
        let beam_host_ptr = work.pinned_beam.as_mut_ptr();
        let beam_bytes = m * size_of::<WdBeamRec>();
        self.gpu
            .memset_d32_async(work.bars.ptr(), 0, WD_BARS_WORDS, stream)?;
        self.gpu
            .upload_htod_async(ctrl_dev_ptr, ctrl_host_ptr, CONTROL_BYTES, stream)?;
        let mut a_args = args_dev_ptr;
        let mut kargs: [*mut c_void; 1] = [(&raw mut a_args).cast()];
        self.gpu.launch_cooperative_kernel(
            func,
            (plan.grid_x, 1, 1),
            (WD_THREADS, 1, 1),
            plan.smem_bytes,
            stream,
            &mut kargs,
        )?;
        if use_topk {
            self.gpu
                .download_dtoh_async(beam_host_ptr, beam_dev_ptr, beam_bytes, stream)?;
        } else if compute_logits {
            self.gpu
                .download_dtoh_async(logits_host_ptr, logits_dev_ptr, logits_bytes, stream)?;
        }
        self.gpu
            .wait_stream(stream, work.wait_ev.raw(), "cuda whisper megakernel")?;
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whisper_cuda_decoder_budget_rejects_invalid_and_overflow_shapes() {
        if CudaGpu::get().is_err() {
            return;
        }
        let bad_head = Cfg {
            d: 64,
            heads: 2, // head_dim = 32 != 64
            ffn: 128,
            vocab: 32,
            positions: 16,
            max_tokens: 16,
        };
        assert!(WhisperCudaDecoder::check_budget(bad_head, 1).is_err());

        let overflow_kv = Cfg {
            d: 64,
            heads: 1,
            ffn: 128,
            vocab: 32,
            positions: 16,
            max_tokens: u32::MAX,
        };
        assert!(WhisperCudaDecoder::check_budget(overflow_kv, 64).is_err());
    }
}
