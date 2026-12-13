//! Resident single-submit NVIDIA CUDA batched beam decoder for Whisper.
//!
//! Reads the encoder's `[layers, positions, 2 * d]` `f16` cross-KV buffer straight
//! from VRAM with zero DtoH readback and keeps ping-pong beam self-KV caches on
//! device (`[2, MAX_SLOTS, n_layers, heads, max_tokens, 64]`).

use super::{
    CudaBuf, CudaEvent, CudaGpu, CudaGraphExec, CudaKind, CudaLayer, CudaStream, PinnedBuf,
};
use crate::cpu::buf::Buf;
use crate::gpu::encoder::Mat;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

const HEAD_DIM: usize = 64;
const MAX_SLOTS: usize = 8;
const CTRL_WORDS: usize = 32;
const CTRL_HEADER_BYTES: usize = CTRL_WORDS * size_of::<u32>();
const CONTROL_BYTES: usize = CTRL_HEADER_BYTES + size_of::<WdMegaArgs>();
const CROSS_SPLITS: i32 = 16;
const MEGA_CROSS_SPLITS: i32 = 32;
const WD_BAR_STRIDE_U32: usize = 32;

const WD_FLAG_BIAS: i32 = 1;
const WD_FLAG_RESID: i32 = 2;
const WD_FLAG_GELU: i32 = 4;
const WD_FLAG_F16: i32 = 8;

const WD_MAT_BIAS: i32 = 1;
const WD_MAT_INT8: i32 = 2;
const MEGA_CROSS_SCRATCH_PER_BEAM: usize = 1056;
const MEGA_BAR_RESET_THRESHOLD: u32 = 0x7FFF_0000;
const MEGA_MAX_TOPK: usize = 16;
const MEGA_MAX_GRID: usize = 1024;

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
    cross_partial: u64,
    logits_f32: u64,
    suppress_mask: u64,
    beam_scratch: u64,
    beam_out: u64,
    control: u64,
    bars: u64,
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
}

#[derive(Clone, Copy)]
struct MegaPlan {
    grid_x: u32,
    smem_bytes: u32,
}

fn mat_desc(gpu: &CudaGpu, layer: &CudaLayer) -> Result<WdMatDesc, String> {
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
            (codes.ptr(), scales.ptr(), *group_shift as i32)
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

fn mega_disabled_by_env() -> bool {
    std::env::var("TRIT_WD_MEGA")
        .ok()
        .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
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

/// Result of a fused GPU beam step returning per-beam `(token_id, log_prob)` offers.
pub(crate) enum DecodeOffers {
    Ok(Vec<Vec<(usize, f32)>>),
    Fallback,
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
    cache_k: [CudaBuf; 2],
    cache_v: [CudaBuf; 2],
    x_f32: CudaBuf,
    ln_f16: CudaBuf,
    qkv_f16: CudaBuf,
    att_f16: CudaBuf,
    ffn_f16: CudaBuf,
    cross_partial: CudaBuf,
    logits_f32: CudaBuf,
    suppress_mask: Option<CudaBuf>,
    beam_scratch: CudaBuf,
    beam_out: CudaBuf,
    control: CudaBuf,
    bars: CudaBuf,
    num_bar_words: usize,
    bar_g_acc: u32,
    bar_topk_acc: u32,
    bars_dirty: bool,
    pinned_ctrl: PinnedBuf,
    pinned_logits: PinnedBuf,
    pinned_beam: PinnedBuf,
    active_gen: u64,
    active_bank: usize,
    slot_len: [usize; MAX_SLOTS],
    graphs: HashMap<(usize, usize, bool, i32, bool), CudaGraphExec>,
    mega_graphs: HashMap<(usize, bool, u32, u32), CudaGraphExec>,
    mega_plans: [Option<MegaPlan>; MAX_SLOTS + 1],
    func_smem_cap: [u32; 3],
}

pub(crate) struct WhisperCudaDecoder {
    gpu: &'static CudaGpu,
    cfg: Cfg,
    embed_f16: Arc<CudaBuf>,
    dec_pos_f32: Arc<CudaBuf>,
    final_norm: NormCuda,
    layers: Vec<LayerCuda>,
    layers_desc: Arc<CudaBuf>,
    mega_eligible: bool,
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
            if want_k.is_multiple_of(16) && matches!(*group_shift, 5 | 7) =>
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
        embed_bits: &[u16],
        decoder_positions: &[f32],
        decoder_norm: (&[f32], &[f32], f32),
        uploads: Vec<LayerUpload<'_>>,
    ) -> Result<Self, String> {
        let n_layers = uploads.len();
        let embed_elems = Self::check_budget(cfg, n_layers)?;
        if embed_bits.len() != embed_elems {
            return Err("whisper cuda decoder embed length mismatch".into());
        }
        let d = cfg.d as usize;
        let heads = cfg.heads as usize;
        let ffn = cfg.ffn as usize;
        let vocab = cfg.vocab as usize;
        let max_tokens = cfg.max_tokens as usize;
        if decoder_positions.len() != max_tokens * d {
            return Err("whisper cuda decoder embed_positions length mismatch".into());
        }

        let gpu = CudaGpu::get()?;
        gpu.set_current()?;
        let embed_f16 = gpu.upload_weight_bytes(bytemuck::cast_slice(embed_bits))?;
        let dec_pos_f32 = gpu.upload_weight_bytes(bytemuck::cast_slice(decoder_positions))?;
        let final_norm = upload_norm(gpu, decoder_norm, d)?;
        let three_d = cfg.d * 3;
        let mut layers = Vec::with_capacity(n_layers);
        let mut layer_descs = Vec::with_capacity(n_layers);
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
                self_qkv: mat_desc(gpu, &layer.self_qkv)?,
                self_out: mat_desc(gpu, &layer.self_out)?,
                cross_q: mat_desc(gpu, &layer.cross_q)?,
                cross_out: mat_desc(gpu, &layer.cross_out)?,
                fc1: mat_desc(gpu, &layer.fc1)?,
                fc2: mat_desc(gpu, &layer.fc2)?,
            });
            layers.push(layer);
        }
        let layers_desc = if layer_descs.is_empty() {
            gpu.upload_weight_bytes(&[0u8; 16])?
        } else {
            gpu.upload_weight_bytes(bytemuck::cast_slice(&layer_descs))?
        };
        let mega_eligible = gpu.supports_cooperative_launch()
            && (n_layers == 0 || cfg.ffn.is_multiple_of(8))
            && cfg.d.is_multiple_of(64);
        let num_bar_words = (3 + n_layers * 12) * WD_BAR_STRIDE_U32;
        let bars_bytes = (num_bar_words * size_of::<u32>()).max(16);

        let bank_bytes = (MAX_SLOTS * n_layers.max(1) * heads * max_tokens * HEAD_DIM * 2).max(16);
        let partial_splits = (CROSS_SPLITS.max(MEGA_CROSS_SPLITS)) as usize;
        let partial_bytes = (heads * MAX_SLOTS * partial_splits * 68 * 4).max(16);
        let logits_bytes = (MAX_SLOTS * vocab * 4).max(16);
        let beam_scratch_bytes = (MEGA_MAX_GRID * MAX_SLOTS * size_of::<WdBeamRec>()).max(16);
        let beam_out_bytes = (MAX_SLOTS * size_of::<WdBeamRec>()).max(16);
        let work = Work {
            stream: gpu.create_stream()?,
            wait_ev: gpu.create_event(false)?,
            cross_kv_ptr: 0,
            cache_k: [gpu.alloc_dev(bank_bytes)?, gpu.alloc_dev(bank_bytes)?],
            cache_v: [gpu.alloc_dev(bank_bytes)?, gpu.alloc_dev(bank_bytes)?],
            x_f32: gpu.alloc_dev((MAX_SLOTS * d * 4).max(16))?,
            ln_f16: gpu.alloc_dev((MAX_SLOTS * d * 2).max(16))?,
            qkv_f16: gpu.alloc_dev((MAX_SLOTS * d * 3 * 2).max(16))?,
            att_f16: gpu.alloc_dev((MAX_SLOTS * d * 2).max(16))?,
            ffn_f16: gpu.alloc_dev((MAX_SLOTS * ffn.max(1) * 2).max(16))?,
            cross_partial: gpu.alloc_dev(partial_bytes)?,
            logits_f32: gpu.alloc_dev(logits_bytes)?,
            suppress_mask: None,
            beam_scratch: gpu.alloc_dev(beam_scratch_bytes)?,
            beam_out: gpu.alloc_dev(beam_out_bytes)?,
            control: gpu.alloc_dev(CONTROL_BYTES)?,
            bars: gpu.alloc_dev_zeroed(bars_bytes)?,
            num_bar_words,
            bar_g_acc: 0,
            bar_topk_acc: 0,
            bars_dirty: false,
            pinned_ctrl: gpu.alloc_pinned(CONTROL_BYTES)?,
            pinned_logits: gpu.alloc_pinned(logits_bytes)?,
            pinned_beam: gpu.alloc_pinned(beam_out_bytes)?,
            active_gen: 0,
            active_bank: 0,
            slot_len: [0; MAX_SLOTS],
            graphs: HashMap::new(),
            mega_graphs: HashMap::new(),
            mega_plans: [None; MAX_SLOTS + 1],
            func_smem_cap: [0; 3],
        };
        Ok(Self {
            gpu,
            cfg,
            embed_f16,
            dec_pos_f32,
            final_norm,
            layers,
            layers_desc,
            mega_eligible,
            work: Mutex::new(work),
        })
    }

    pub(crate) fn begin_window(
        &self,
        encode: impl FnOnce() -> Option<(u64, u32, u32, usize)>,
    ) -> Option<u64> {
        let mut work = self.work.lock();
        let (ptr, positions, d, n_layers) = encode()?;
        if ptr == 0
            || positions != self.cfg.positions
            || d != self.cfg.d
            || n_layers != self.layers.len()
        {
            return None;
        }
        if work.cross_kv_ptr != ptr {
            work.graphs.clear();
            work.cross_kv_ptr = ptr;
        }
        work.active_gen = work.active_gen.wrapping_add(1).max(1);
        work.active_bank = 0;
        work.slot_len = [0; MAX_SLOTS];
        Some(work.active_gen)
    }

    /// Uploads the static post-first-token suppress bitset (`id > eos || id in suppress`)
    /// so `step_beams_offers` can fuse `log_sum_exp + mask + top-K` inside the megakernel.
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
            match self.run_chunk_gpu(
                &mut work,
                &tokens[offset..offset + chunk],
                start_pos,
                slot as i32,
                false,
                &[],
                &[],
                want_first || want_last,
            ) {
                Ok(n_rows) => {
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
                Err(_) => return DecodeStep::Fallback,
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

    pub(crate) fn step_beams(
        &self,
        gen: u64,
        src_slots: &[u32],
        beam_prefixes: &[&[usize]],
        tokens: &[usize],
    ) -> DecodeStep {
        let m = tokens.len();
        if m == 0 || m > MAX_SLOTS || src_slots.len() != m || beam_prefixes.len() != m {
            return DecodeStep::Fallback;
        }
        let max_tok = self.cfg.max_tokens as usize;
        let mut prefix_lens = [0u32; MAX_SLOTS];
        let mut work = self.work.lock();
        if work.active_gen != gen || work.cross_kv_ptr == 0 {
            return DecodeStep::Fallback;
        }
        let mut need_gather = false;
        for i in 0..m {
            let src = src_slots[i] as usize;
            let plen = beam_prefixes[i].len();
            if src >= MAX_SLOTS || plen >= max_tok || work.slot_len[src] != plen {
                return DecodeStep::Fallback;
            }
            prefix_lens[i] = plen as u32;
            if src != i && plen > 0 {
                need_gather = true;
            }
        }
        match self.run_chunk_gpu(
            &mut work,
            tokens,
            0,
            if m == 1 && src_slots[0] == 0 { 0 } else { -1 },
            need_gather,
            src_slots,
            &prefix_lens[..m],
            true,
        ) {
            Ok(_) => {
                if need_gather {
                    work.active_bank ^= 1;
                }
                for (i, &plen) in prefix_lens[..m].iter().enumerate() {
                    let dst = if m == 1 && src_slots[0] == 0 { 0 } else { i };
                    work.slot_len[dst] = plen as usize + 1;
                }
                let vocab = self.cfg.vocab as usize;
                let mut out = Buf::scratch(m * vocab);
                out.copy_from_slice(work.pinned_logits.as_f32_slice(m * vocab));
                DecodeStep::Ok(out)
            }
            Err(_) => DecodeStep::Fallback,
        }
    }

    /// Fused beam step returning only the top `offered` `(token_id, log_prob)` candidates
    /// per beam (`Rules::Transformers`), avoiding the 1.04 MB logits DtoH and CPU `BeamScores`.
    pub(crate) fn step_beams_offers(
        &self,
        gen: u64,
        src_slots: &[u32],
        beam_prefixes: &[&[usize]],
        tokens: &[usize],
        offered: usize,
    ) -> DecodeOffers {
        let m = tokens.len();
        if !self.mega_eligible
            || mega_disabled_by_env()
            || mega_topk_disabled_by_env()
            || m == 0
            || m > MAX_SLOTS
            || offered == 0
            || offered > MEGA_MAX_TOPK
            || src_slots.len() != m
            || beam_prefixes.len() != m
        {
            return DecodeOffers::Fallback;
        }
        let max_tok = self.cfg.max_tokens as usize;
        let mut prefix_lens = [0u32; MAX_SLOTS];
        let mut work = self.work.lock();
        if work.active_gen != gen || work.cross_kv_ptr == 0 || work.suppress_mask.is_none() {
            return DecodeOffers::Fallback;
        }
        let mut need_gather = false;
        for i in 0..m {
            let src = src_slots[i] as usize;
            let plen = beam_prefixes[i].len();
            if src >= MAX_SLOTS || plen >= max_tok || work.slot_len[src] != plen {
                return DecodeOffers::Fallback;
            }
            prefix_lens[i] = plen as u32;
            if src != i && plen > 0 {
                need_gather = true;
            }
        }
        if self.gpu.check_alive().is_err() || self.gpu.set_current().is_err() {
            return DecodeOffers::Fallback;
        }
        let Some(plan) = self.resolve_mega_plan(&mut work, m) else {
            return DecodeOffers::Fallback;
        };
        if (plan.grid_x as usize) > MEGA_MAX_GRID {
            return DecodeOffers::Fallback;
        }
        match self.run_chunk_megakernel(
            &mut work,
            plan,
            tokens,
            0,
            if m == 1 && src_slots[0] == 0 { 0 } else { -1 },
            need_gather,
            src_slots,
            &prefix_lens[..m],
            true,
            offered as i32,
        ) {
            Ok(_) => {
                if need_gather {
                    work.active_bank ^= 1;
                }
                for (i, &plen) in prefix_lens[..m].iter().enumerate() {
                    let dst = if m == 1 && src_slots[0] == 0 { 0 } else { i };
                    work.slot_len[dst] = plen as usize + 1;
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
                DecodeOffers::Ok(out)
            }
            Err(_) => DecodeOffers::Fallback,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_ln(
        &self,
        stream: *mut c_void,
        x_ptr: u64,
        norm: &NormCuda,
        out_f16: u64,
        m: i32,
    ) -> Result<(), String> {
        let mut a_x = x_ptr;
        let mut a_w = norm.w.ptr();
        let mut a_b = norm.b.ptr();
        let mut a_o = out_f16;
        let mut a_m = m;
        let mut a_d = self.cfg.d as i32;
        let mut a_eps = norm.eps;
        let mut args: [*mut c_void; 7] = [
            (&raw mut a_x).cast(),
            (&raw mut a_w).cast(),
            (&raw mut a_b).cast(),
            (&raw mut a_o).cast(),
            (&raw mut a_m).cast(),
            (&raw mut a_d).cast(),
            (&raw mut a_eps).cast(),
        ];
        self.gpu.launch_kernel(
            self.gpu.fns().wd_ln_f32_to_f16,
            (m as u32, 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gemv_f16(
        &self,
        stream: *mut c_void,
        x_f16: u64,
        w_f16: u64,
        bias_ptr: u64,
        y_f32: u64,
        y_f16: u64,
        m: i32,
        n: i32,
        k: i32,
        flags: i32,
    ) -> Result<(), String> {
        let fns = self.gpu.fns();
        let func = match m {
            1 => fns.wd_gemv_f16_m1,
            5 => fns.wd_gemv_f16_m5,
            _ => fns.wd_gemv_f16_m8,
        };
        let mut a_x = x_f16;
        let mut a_w = w_f16;
        let mut a_b = bias_ptr;
        let mut a_yf = y_f32;
        let mut a_yh = y_f16;
        let mut a_m = m;
        let mut a_n = n;
        let mut a_k = k;
        let mut a_fl = flags;
        let mut args: [*mut c_void; 9] = [
            (&raw mut a_x).cast(),
            (&raw mut a_w).cast(),
            (&raw mut a_b).cast(),
            (&raw mut a_yf).cast(),
            (&raw mut a_yh).cast(),
            (&raw mut a_m).cast(),
            (&raw mut a_n).cast(),
            (&raw mut a_k).cast(),
            (&raw mut a_fl).cast(),
        ];
        self.gpu.launch_kernel(
            func,
            ((n as u32).div_ceil(4), 1, 1),
            (128, 1, 1),
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gemv(
        &self,
        stream: *mut c_void,
        layer: &CudaLayer,
        x_f16: u64,
        y_f32: u64,
        y_f16: u64,
        m: i32,
        extra_flags: i32,
    ) -> Result<(), String> {
        let flags = extra_flags
            | if layer.bias.is_some() {
                WD_FLAG_BIAS
            } else {
                0
            };
        let bias_ptr = layer
            .bias
            .as_ref()
            .map_or_else(|| self.gpu.dummy_bias_ptr(), |b| b.ptr());
        let n = layer.n as i32;
        let k = layer.k as i32;
        match &layer.kind {
            CudaKind::F16(w) => self.launch_gemv_f16(
                stream,
                x_f16,
                w.ptr(),
                bias_ptr,
                y_f32,
                y_f16,
                m,
                n,
                k,
                flags,
            ),
            CudaKind::Int8 {
                codes,
                scales,
                group_shift,
            } => {
                let fns = self.gpu.fns();
                let func = match m {
                    1 => fns.wd_gemv_int8_m1,
                    5 => fns.wd_gemv_int8_m5,
                    _ => fns.wd_gemv_int8_m8,
                };
                let mut a_x = x_f16;
                let mut a_w = codes.ptr();
                let mut a_s = scales.ptr();
                let mut a_b = bias_ptr;
                let mut a_yf = y_f32;
                let mut a_yh = y_f16;
                let mut a_m = m;
                let mut a_n = n;
                let mut a_k = k;
                let mut a_fl = flags;
                let mut a_gs = *group_shift as i32;
                let mut args: [*mut c_void; 11] = [
                    (&raw mut a_x).cast(),
                    (&raw mut a_w).cast(),
                    (&raw mut a_s).cast(),
                    (&raw mut a_b).cast(),
                    (&raw mut a_yf).cast(),
                    (&raw mut a_yh).cast(),
                    (&raw mut a_m).cast(),
                    (&raw mut a_n).cast(),
                    (&raw mut a_k).cast(),
                    (&raw mut a_fl).cast(),
                    (&raw mut a_gs).cast(),
                ];
                self.gpu.launch_kernel(
                    func,
                    ((n as u32).div_ceil(4), 1, 1),
                    (128, 1, 1),
                    stream,
                    &mut args,
                )
            }
            CudaKind::Ternary { .. } => Err("whisper cuda decoder ternary unsupported".into()),
        }
    }

    fn mega_func_slot(&self, m: usize) -> (*mut c_void, usize) {
        let fns = self.gpu.fns();
        match m {
            1 => (fns.wd_megakernel_m1, 0),
            5 => (fns.wd_megakernel_m5, 1),
            _ => (fns.wd_megakernel_m8, 2),
        }
    }

    fn resolve_mega_plan(&self, work: &mut Work, m: usize) -> Option<MegaPlan> {
        if let Some(plan) = work.mega_plans[m] {
            return Some(plan);
        }
        let (func, slot) = self.mega_func_slot(m);
        let max_optin = self.gpu.max_optin_smem();
        let max_m_for_kernel = match m {
            1 => 1usize,
            5 => 5usize,
            _ => MAX_SLOTS,
        };
        let smem_raw = 16 + max_m_for_kernel * MEGA_CROSS_SCRATCH_PER_BEAM;
        let smem_bytes = u32::try_from((smem_raw + 15) & !15).ok()?;
        if smem_bytes > max_optin {
            return None;
        }
        if smem_bytes > work.func_smem_cap[slot] {
            self.gpu.set_max_dynamic_smem(func, smem_bytes).ok()?;
            work.func_smem_cap[slot] = smem_bytes;
        }
        let occ = self
            .gpu
            .max_active_blocks_per_sm(func, 128, smem_bytes)
            .ok()?;
        if occ == 0 {
            return None;
        }
        // 2 CTAs/SM balances high MLP (8 warps/SM) against low grid-barrier latency (~0.58 us).
        let default_mult = occ.min(2);
        let mult = mega_cta_mult_env().map_or(default_mult, |v| v.min(occ));
        let grid_x = (self.gpu.sm_count() * mult).min(MEGA_MAX_GRID as u32);
        if grid_x < m as u32 {
            return None;
        }
        let plan = MegaPlan { grid_x, smem_bytes };
        work.mega_plans[m] = Some(plan);
        Some(plan)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk_megakernel(
        &self,
        work: &mut Work,
        plan: MegaPlan,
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
        let stream = work.stream.raw();

        if work.bars_dirty
            || work.bar_g_acc > MEGA_BAR_RESET_THRESHOLD
            || work.bar_topk_acc > MEGA_BAR_RESET_THRESHOLD
        {
            self.gpu
                .memset_d32_async(work.bars.ptr(), 0, work.num_bar_words, stream)?;
            work.bar_g_acc = 0;
            work.bar_topk_acc = 0;
            work.bars_dirty = false;
        }

        let next_g_target = work.bar_g_acc + plan.grid_x;
        let use_topk = compute_logits && topk_k > 0;
        let next_topk_target = if use_topk {
            work.bar_topk_acc + plan.grid_x
        } else {
            work.bar_topk_acc
        };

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
        ctrl[24] = next_g_target;
        ctrl[25] = next_topk_target;

        let src_bank = work.active_bank;
        let dst_bank = if need_gather { src_bank ^ 1 } else { src_bank };
        let mask_ptr = work.suppress_mask.as_ref().map_or(0, CudaBuf::ptr);
        let args_struct = WdMegaArgs {
            layers_ptr: self.layers_desc.ptr(),
            embed_f16: self.embed_f16.ptr(),
            dec_pos_f32: self.dec_pos_f32.ptr(),
            final_norm_w: self.final_norm.w.ptr(),
            final_norm_b: self.final_norm.b.ptr(),
            cross_kv_f16: work.cross_kv_ptr,
            k_src: work.cache_k[src_bank].ptr(),
            v_src: work.cache_v[src_bank].ptr(),
            k_dst: work.cache_k[dst_bank].ptr(),
            v_dst: work.cache_v[dst_bank].ptr(),
            x_f32: work.x_f32.ptr(),
            ln_f16: work.ln_f16.ptr(),
            qkv_f16: work.qkv_f16.ptr(),
            att_f16: work.att_f16.ptr(),
            ffn_f16: work.ffn_f16.ptr(),
            cross_partial: work.cross_partial.ptr(),
            logits_f32: work.logits_f32.ptr(),
            suppress_mask: mask_ptr,
            beam_scratch: work.beam_scratch.ptr(),
            beam_out: work.beam_out.ptr(),
            control: work.control.ptr(),
            bars: work.bars.ptr(),
            lm_head: WdMatDesc {
                w_ptr: self.embed_f16.ptr(),
                s_ptr: 0,
                bias_ptr: self.gpu.dummy_bias_ptr(),
                n: self.cfg.vocab as i32,
                k: self.cfg.d as i32,
                flags: 0,
                gshift: 0,
            },
            final_norm_eps: self.final_norm.eps,
            n_layers: self.layers.len() as i32,
            d: self.cfg.d as i32,
            heads: self.cfg.heads as i32,
            ffn: self.cfg.ffn as i32,
            vocab: self.cfg.vocab as i32,
            positions: self.cfg.positions as i32,
            max_tokens: self.cfg.max_tokens as i32,
            m: m as i32,
            causal_slot,
            need_gather: i32::from(need_gather),
            compute_logits: i32::from(compute_logits),
            cross_splits: MEGA_CROSS_SPLITS,
            topk_k: if use_topk { topk_k } else { 0 },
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
        let use_graph = std::env::var("TRIT_WD_MEGA_GRAPH")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let graph_key = (m, compute_logits, plan.grid_x, plan.smem_bytes);

        let record_body = || -> Result<(), String> {
            self.gpu
                .upload_htod_async(ctrl_dev_ptr, ctrl_host_ptr, CONTROL_BYTES, stream)?;
            let mut a_args = args_dev_ptr;
            let mut kargs: [*mut c_void; 1] = [(&raw mut a_args).cast()];
            self.gpu.launch_cooperative_kernel(
                func,
                (plan.grid_x, 1, 1),
                (128, 1, 1),
                plan.smem_bytes,
                stream,
                &mut kargs,
            )?;
            if use_topk {
                self.gpu
                    .download_dtoh_async(beam_host_ptr, beam_dev_ptr, beam_bytes, stream)?;
            } else if compute_logits {
                self.gpu.download_dtoh_async(
                    logits_host_ptr,
                    logits_dev_ptr,
                    logits_bytes,
                    stream,
                )?;
            }
            Ok(())
        };

        // Mark bars dirty until stream synchronization confirms clean completion.
        work.bars_dirty = true;
        if use_graph && !use_topk {
            if let Some(exec) = work.mega_graphs.get(&graph_key) {
                self.gpu.launch_graph(exec, stream)?;
            } else {
                match self.gpu.capture_graph(stream, record_body) {
                    Ok(Some(exec)) => {
                        self.gpu.launch_graph(&exec, stream)?;
                        work.mega_graphs.insert(graph_key, exec);
                    }
                    Ok(None) | Err(_) => record_body()?,
                }
            }
        } else {
            record_body()?;
        }

        self.gpu
            .wait_stream(stream, work.wait_ev.raw(), "cuda whisper megakernel")?;
        work.bar_g_acc = next_g_target;
        work.bar_topk_acc = next_topk_target;
        work.bars_dirty = false;
        Ok(m)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk_gpu(
        &self,
        work: &mut Work,
        tokens: &[usize],
        start_pos: usize,
        causal_slot: i32,
        need_gather: bool,
        src_slots: &[u32],
        prefix_lens: &[u32],
        compute_logits: bool,
    ) -> Result<usize, String> {
        self.gpu.check_alive()?;
        self.gpu.set_current()?;
        let m = tokens.len();

        if self.mega_eligible && !mega_disabled_by_env() {
            if let Some(plan) = self.resolve_mega_plan(work, m) {
                return self.run_chunk_megakernel(
                    work,
                    plan,
                    tokens,
                    start_pos,
                    causal_slot,
                    need_gather,
                    src_slots,
                    prefix_lens,
                    compute_logits,
                    0,
                );
            }
        }

        let m_i32 = m as i32;
        let d = self.cfg.d as i32;
        let heads = self.cfg.heads as i32;
        let positions = self.cfg.positions as i32;
        let max_tokens = self.cfg.max_tokens as i32;
        let vocab = self.cfg.vocab as usize;
        let n_layers = self.layers.len() as i32;
        let stream = work.stream.raw();

        let mut control = [[0u32; MAX_SLOTS]; 3];
        for i in 0..m {
            let tok = tokens[i];
            if tok >= vocab {
                return Err(format!("whisper token {tok} >= vocab {vocab}"));
            }
            control[0][i] = tok as u32;
            control[1][i] = if prefix_lens.is_empty() {
                (start_pos + i) as u32
            } else {
                prefix_lens[i]
            };
        }
        if need_gather {
            control[2][..m].copy_from_slice(&src_slots[..m]);
        }
        let legacy_ctrl_bytes = size_of_val(&control);
        work.pinned_ctrl
            .as_mut_bytes(legacy_ctrl_bytes)
            .copy_from_slice(bytemuck::bytes_of(&control));
        let token_ptr = work.control.ptr();
        let position_ptr = token_ptr + size_of_val(&control[0]) as u64;
        let slot_ptr = position_ptr + size_of_val(&control[1]) as u64;

        let src_bank = work.active_bank;
        let dst_bank = if need_gather { src_bank ^ 1 } else { src_bank };
        let graph_key = (m, src_bank, need_gather, causal_slot, compute_logits);
        if let Some(exec) = work.graphs.get(&graph_key) {
            self.gpu.launch_graph(exec, stream)?;
        } else {
            let logits_host = work.pinned_logits.as_mut_ptr();
            let record_body = || -> Result<(), String> {
                self.gpu.upload_htod_async(
                    token_ptr,
                    work.pinned_ctrl.as_ptr(),
                    legacy_ctrl_bytes,
                    stream,
                )?;
                if need_gather && n_layers > 0 {
                    let mut a_ks = work.cache_k[src_bank].ptr();
                    let mut a_vs = work.cache_v[src_bank].ptr();
                    let mut a_kd = work.cache_k[dst_bank].ptr();
                    let mut a_vd = work.cache_v[dst_bank].ptr();
                    let mut a_ss = slot_ptr;
                    let mut a_pl = position_ptr;
                    let mut a_nl = n_layers;
                    let mut a_h = heads;
                    let mut a_mt = max_tokens;
                    let mut a_m = m_i32;
                    let mut args: [*mut c_void; 10] = [
                        (&raw mut a_ks).cast(),
                        (&raw mut a_vs).cast(),
                        (&raw mut a_kd).cast(),
                        (&raw mut a_vd).cast(),
                        (&raw mut a_ss).cast(),
                        (&raw mut a_pl).cast(),
                        (&raw mut a_nl).cast(),
                        (&raw mut a_h).cast(),
                        (&raw mut a_mt).cast(),
                        (&raw mut a_m).cast(),
                    ];
                    self.gpu.launch_kernel(
                        self.gpu.fns().wd_kv_gather,
                        ((n_layers * heads) as u32, m as u32, 1),
                        (32, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }

                {
                    let mut a_e = self.embed_f16.ptr();
                    let mut a_p = self.dec_pos_f32.ptr();
                    let mut a_t = token_ptr;
                    let mut a_pos = position_ptr;
                    let mut a_x = work.x_f32.ptr();
                    let mut a_m = m_i32;
                    let mut a_d = d;
                    let mut args: [*mut c_void; 7] = [
                        (&raw mut a_e).cast(),
                        (&raw mut a_p).cast(),
                        (&raw mut a_t).cast(),
                        (&raw mut a_pos).cast(),
                        (&raw mut a_x).cast(),
                        (&raw mut a_m).cast(),
                        (&raw mut a_d).cast(),
                    ];
                    self.gpu.launch_kernel(
                        self.gpu.fns().wd_embed_pos,
                        ((self.cfg.d).div_ceil(256), m as u32, 1),
                        (256, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }

                let kd_ptr = work.cache_k[dst_bank].ptr();
                let vd_ptr = work.cache_v[dst_bank].ptr();
                let fns = self.gpu.fns();
                let cross_fn = match m_i32 {
                    1 => fns.wd_cross_attn_splitk_m1,
                    5 => fns.wd_cross_attn_splitk_m5,
                    _ => fns.wd_cross_attn_splitk_m8,
                };
                let dummy = self.gpu.dummy_bias_ptr();

                for (li, layer) in self.layers.iter().enumerate() {
                    let l_i32 = li as i32;
                    self.launch_ln(
                        stream,
                        work.x_f32.ptr(),
                        &layer.norm_self,
                        work.ln_f16.ptr(),
                        m_i32,
                    )?;
                    self.launch_gemv(
                        stream,
                        &layer.self_qkv,
                        work.ln_f16.ptr(),
                        dummy,
                        work.qkv_f16.ptr(),
                        m_i32,
                        WD_FLAG_F16,
                    )?;
                    {
                        let mut a_qkv = work.qkv_f16.ptr();
                        let mut a_pos = position_ptr;
                        let mut a_kd = kd_ptr;
                        let mut a_vd = vd_ptr;
                        let mut a_l = l_i32;
                        let mut a_nl = n_layers;
                        let mut a_h = heads;
                        let mut a_d = d;
                        let mut a_mt = max_tokens;
                        let mut a_m = m_i32;
                        let mut a_cs = causal_slot;
                        let mut args: [*mut c_void; 11] = [
                            (&raw mut a_qkv).cast(),
                            (&raw mut a_pos).cast(),
                            (&raw mut a_kd).cast(),
                            (&raw mut a_vd).cast(),
                            (&raw mut a_l).cast(),
                            (&raw mut a_nl).cast(),
                            (&raw mut a_h).cast(),
                            (&raw mut a_d).cast(),
                            (&raw mut a_mt).cast(),
                            (&raw mut a_m).cast(),
                            (&raw mut a_cs).cast(),
                        ];
                        self.gpu.launch_kernel(
                            fns.wd_kv_scatter,
                            (self.cfg.heads, m as u32, 1),
                            (64, 1, 1),
                            stream,
                            &mut args,
                        )?;
                    }
                    {
                        let mut a_qkv = work.qkv_f16.ptr();
                        let mut a_kc = kd_ptr;
                        let mut a_vc = vd_ptr;
                        let mut a_pos = position_ptr;
                        let mut a_out = work.att_f16.ptr();
                        let mut a_l = l_i32;
                        let mut a_nl = n_layers;
                        let mut a_h = heads;
                        let mut a_d = d;
                        let mut a_mt = max_tokens;
                        let mut a_m = m_i32;
                        let mut a_cs = causal_slot;
                        let mut args: [*mut c_void; 12] = [
                            (&raw mut a_qkv).cast(),
                            (&raw mut a_kc).cast(),
                            (&raw mut a_vc).cast(),
                            (&raw mut a_pos).cast(),
                            (&raw mut a_out).cast(),
                            (&raw mut a_l).cast(),
                            (&raw mut a_nl).cast(),
                            (&raw mut a_h).cast(),
                            (&raw mut a_d).cast(),
                            (&raw mut a_mt).cast(),
                            (&raw mut a_m).cast(),
                            (&raw mut a_cs).cast(),
                        ];
                        self.gpu.launch_kernel(
                            fns.wd_self_attn,
                            (self.cfg.heads, m as u32, 1),
                            (32, 1, 1),
                            stream,
                            &mut args,
                        )?;
                    }
                    self.launch_gemv(
                        stream,
                        &layer.self_out,
                        work.att_f16.ptr(),
                        work.x_f32.ptr(),
                        dummy,
                        m_i32,
                        WD_FLAG_RESID,
                    )?;

                    self.launch_ln(
                        stream,
                        work.x_f32.ptr(),
                        &layer.norm_cross,
                        work.ln_f16.ptr(),
                        m_i32,
                    )?;
                    self.launch_gemv(
                        stream,
                        &layer.cross_q,
                        work.ln_f16.ptr(),
                        dummy,
                        work.qkv_f16.ptr(),
                        m_i32,
                        WD_FLAG_F16,
                    )?;
                    {
                        let mut a_q = work.qkv_f16.ptr();
                        let mut a_ckv = work.cross_kv_ptr;
                        let mut a_part = work.cross_partial.ptr();
                        let mut a_l = l_i32;
                        let mut a_t = positions;
                        let mut a_h = heads;
                        let mut a_d = d;
                        let mut a_m = m_i32;
                        let mut a_sp = CROSS_SPLITS;
                        let mut args: [*mut c_void; 9] = [
                            (&raw mut a_q).cast(),
                            (&raw mut a_ckv).cast(),
                            (&raw mut a_part).cast(),
                            (&raw mut a_l).cast(),
                            (&raw mut a_t).cast(),
                            (&raw mut a_h).cast(),
                            (&raw mut a_d).cast(),
                            (&raw mut a_m).cast(),
                            (&raw mut a_sp).cast(),
                        ];
                        self.gpu.launch_kernel(
                            cross_fn,
                            (self.cfg.heads, CROSS_SPLITS as u32, 1),
                            (128, 1, 1),
                            stream,
                            &mut args,
                        )?;
                    }
                    {
                        let mut a_part = work.cross_partial.ptr();
                        let mut a_out = work.att_f16.ptr();
                        let mut a_h = heads;
                        let mut a_d = d;
                        let mut a_m = m_i32;
                        let mut a_sp = CROSS_SPLITS;
                        let mut args: [*mut c_void; 6] = [
                            (&raw mut a_part).cast(),
                            (&raw mut a_out).cast(),
                            (&raw mut a_h).cast(),
                            (&raw mut a_d).cast(),
                            (&raw mut a_m).cast(),
                            (&raw mut a_sp).cast(),
                        ];
                        self.gpu.launch_kernel(
                            fns.wd_cross_attn_reduce,
                            (self.cfg.heads, m as u32, 1),
                            (32, 1, 1),
                            stream,
                            &mut args,
                        )?;
                    }
                    self.launch_gemv(
                        stream,
                        &layer.cross_out,
                        work.att_f16.ptr(),
                        work.x_f32.ptr(),
                        dummy,
                        m_i32,
                        WD_FLAG_RESID,
                    )?;

                    self.launch_ln(
                        stream,
                        work.x_f32.ptr(),
                        &layer.norm_ffn,
                        work.ln_f16.ptr(),
                        m_i32,
                    )?;
                    self.launch_gemv(
                        stream,
                        &layer.fc1,
                        work.ln_f16.ptr(),
                        dummy,
                        work.ffn_f16.ptr(),
                        m_i32,
                        WD_FLAG_GELU | WD_FLAG_F16,
                    )?;
                    self.launch_gemv(
                        stream,
                        &layer.fc2,
                        work.ffn_f16.ptr(),
                        work.x_f32.ptr(),
                        dummy,
                        m_i32,
                        WD_FLAG_RESID,
                    )?;
                }

                if compute_logits {
                    self.launch_ln(
                        stream,
                        work.x_f32.ptr(),
                        &self.final_norm,
                        work.ln_f16.ptr(),
                        m_i32,
                    )?;
                    self.launch_gemv_f16(
                        stream,
                        work.ln_f16.ptr(),
                        self.embed_f16.ptr(),
                        dummy,
                        work.logits_f32.ptr(),
                        dummy,
                        m_i32,
                        vocab as i32,
                        d,
                        0,
                    )?;
                    self.gpu.download_dtoh_async(
                        logits_host,
                        work.logits_f32.ptr(),
                        m * vocab * 4,
                        stream,
                    )?;
                }
                Ok(())
            };
            match self.gpu.capture_graph(stream, record_body) {
                Ok(Some(exec)) => {
                    self.gpu.launch_graph(&exec, stream)?;
                    work.graphs.insert(graph_key, exec);
                }
                Ok(None) | Err(_) => record_body()?,
            }
        }
        self.gpu
            .wait_stream(stream, work.wait_ev.raw(), "cuda whisper decoder")?;
        Ok(m)
    }
}
