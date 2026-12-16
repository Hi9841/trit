//! Resident persistent cooperative CUDA megakernel for `CausalLm`
//! (`Qwen3ForCausalLM` / S1-mini, `LlamaForCausalLM`, `MistralForCausalLM`,
//! `GraniteForCausalLM`).
//!
//! Fuses all transformer layers, per-head Q/K RMSNorm, split-half RoPE,
//! head-major KV cache writes, causal GQA FlashAttention, fused Gate/Up + SiLU,
//! final RMSNorm, and the full-vocabulary LM head + per-row argmax into ONE
//! persistent cooperative kernel launch per decode or speculative verify step.

use super::{CudaBuf, CudaEvent, CudaGpu, CudaStream, PinnedBuf};
use parking_lot::{Mutex, MutexGuard};
use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;

pub(crate) const CLM_MAX_M: usize = 32;
const CTRL_WORDS: usize = 48;
const CTRL_HEADER_BYTES: usize = CTRL_WORDS * size_of::<u32>();
const CONTROL_BYTES: usize = CTRL_HEADER_BYTES + size_of::<ClmMegaArgs>();
const BAR_STRIDE_U32: usize = 32;
const BAR_RESET_THRESHOLD: u32 = 0x7FFF_0000;
const CLM_MAX_GRID: usize = 1024;
const INIT_MAX_SEQ: usize = 2048;

const CLM_KIND_BF16: i32 = 0;
const CLM_KIND_F16: i32 = 1;
const CLM_KIND_I8_G32: i32 = 2;
const CLM_KIND_I8_G128: i32 = 3;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ClmMat {
    data: u64,
    scales: u64,
    kind: i32,
    _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ClmLayerDesc {
    norm_attn_w: u64,
    norm_mlp_w: u64,
    q_norm_w: u64,
    k_norm_w: u64,
    ffn_scale: u64,
    qkv: ClmMat,
    out: ClmMat,
    gate_up: ClmMat,
    down: ClmMat,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ClmArgmaxRec {
    val: f32,
    id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ClmMegaArgs {
    layers_ptr: u64,
    embed: ClmMat,
    head: ClmMat,
    final_norm_w: u64,
    cos_sin_f32: u64,
    k_cache: u64,
    v_cache: u64,
    prefix_k: u64,
    prefix_v: u64,
    x_f32: u64,
    norm_f32: u64,
    qkv_f32: u64,
    att_f32: u64,
    ffn_f32: u64,
    argmax_scratch: u64,
    out_tokens: u64,
    control: u64,
    bars: u64,
    norm_eps: f32,
    emb_mult: f32,
    q_scale: f32,
    res_mult: f32,
    logits_inv_scale: f32,
    n_layers: i32,
    d: i32,
    ffn: i32,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    vocab: i32,
    max_seq: i32,
    has_qk_norm: i32,
    has_ffn_scales: i32,
    _pad: i32,
}

/// Static dimensions and scaling factors for a CUDA `CausalLm`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClmCfg {
    pub n_layers: usize,
    pub d: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub norm_eps: f32,
    pub emb_mult: f32,
    pub q_scale: f32,
    pub res_mult: f32,
    pub logits_inv_scale: f32,
    pub has_qk_norm: bool,
}

/// Weight matrix payload for CUDA `CausalLm` upload (supports BF16, F16, Q8 g=32, Int8 g=128).
pub(crate) enum ClmMatUpload<'a> {
    Bf16(&'a [u16]),
    F16(&'a [u16]),
    I8Borrowed {
        data: &'a [u8],
        scales: &'a [f32],
        group: usize,
    },
    I8Owned {
        data: Vec<u32>,
        scales: Vec<f32>,
        group: usize,
    },
}

/// Borrowed/owned host payloads for one CausalLm layer during GPU upload.
pub(crate) struct ClmLayerUpload<'a> {
    pub norm_attn_w: &'a [f32],
    pub norm_mlp_w: &'a [f32],
    pub q_norm_w: Option<&'a [f32]>,
    pub k_norm_w: Option<&'a [f32]>,
    pub qkv: ClmMatUpload<'a>,
    pub out: ClmMatUpload<'a>,
    pub gate_up: ClmMatUpload<'a>,
    pub down: ClmMatUpload<'a>,
}

/// Cached system-prompt KV state resident in VRAM (`[n_layers][kv_heads][len][head_dim]`).
pub(crate) struct CudaPrefix {
    k_buf: Arc<CudaBuf>,
    v_buf: Arc<CudaBuf>,
    len: usize,
}

impl fmt::Debug for CudaPrefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaPrefix")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
struct UploadedMat {
    data: Arc<CudaBuf>,
    scales: Option<Arc<CudaBuf>>,
    kind: i32,
}

impl UploadedMat {
    fn desc(&self) -> ClmMat {
        ClmMat {
            data: self.data.ptr(),
            scales: self.scales.as_ref().map_or(0, |s| s.ptr()),
            kind: self.kind,
            _pad: 0,
        }
    }
}

fn upload_clm_mat(
    gpu: &CudaGpu,
    mat: ClmMatUpload<'_>,
    cols: usize,
) -> Result<UploadedMat, String> {
    match mat {
        ClmMatUpload::Bf16(bits) => {
            if !cols.is_multiple_of(8) {
                return Err("clm bf16 cols not multiple of 8".into());
            }
            Ok(UploadedMat {
                data: gpu.upload_weight_bytes(bytemuck::cast_slice(bits))?,
                scales: None,
                kind: CLM_KIND_BF16,
            })
        }
        ClmMatUpload::F16(bits) => {
            if !cols.is_multiple_of(8) {
                return Err("clm f16 cols not multiple of 8".into());
            }
            Ok(UploadedMat {
                data: gpu.upload_weight_bytes(bytemuck::cast_slice(bits))?,
                scales: None,
                kind: CLM_KIND_F16,
            })
        }
        ClmMatUpload::I8Borrowed {
            data,
            scales,
            group,
        } => {
            let kind = match group {
                32 => CLM_KIND_I8_G32,
                128 => CLM_KIND_I8_G128,
                _ => return Err(format!("clm unsupported i8 group {group}")),
            };
            if !cols.is_multiple_of(group) {
                return Err(format!("clm i8 cols {cols} not multiple of {group}"));
            }
            Ok(UploadedMat {
                data: gpu.upload_weight_bytes(data)?,
                scales: Some(gpu.upload_weight_bytes(bytemuck::cast_slice(scales))?),
                kind,
            })
        }
        ClmMatUpload::I8Owned {
            data,
            scales,
            group,
        } => {
            let kind = match group {
                32 => CLM_KIND_I8_G32,
                128 => CLM_KIND_I8_G128,
                _ => return Err(format!("clm unsupported i8 group {group}")),
            };
            if !cols.is_multiple_of(group) {
                return Err(format!("clm i8 cols {cols} not multiple of {group}"));
            }
            Ok(UploadedMat {
                data: gpu.upload_weight_bytes(bytemuck::cast_slice(&data))?,
                scales: Some(gpu.upload_weight_bytes(bytemuck::cast_slice(&scales))?),
                kind,
            })
        }
    }
}

struct LayerBufs {
    _norm_attn_w: Arc<CudaBuf>,
    _norm_mlp_w: Arc<CudaBuf>,
    _q_norm_w: Option<Arc<CudaBuf>>,
    _k_norm_w: Option<Arc<CudaBuf>>,
    _qkv: UploadedMat,
    _out: UploadedMat,
    _gate_up: UploadedMat,
    _down: UploadedMat,
}

#[derive(Clone, Copy)]
struct ClmPlan {
    grid_x: u32,
    smem_bytes: u32,
}

struct Work {
    stream: CudaStream,
    wait_ev: CudaEvent,
    max_seq: usize,
    cos_sin_f32: CudaBuf,
    k_cache: CudaBuf,
    v_cache: CudaBuf,
    x_f32: CudaBuf,
    norm_f32: CudaBuf,
    qkv_f32: CudaBuf,
    att_f32: CudaBuf,
    ffn_f32: CudaBuf,
    argmax_scratch: CudaBuf,
    out_tokens: CudaBuf,
    control: CudaBuf,
    bars: CudaBuf,
    num_bar_words: usize,
    bar_g_acc: u32,
    bar_argmax_acc: u32,
    bars_dirty: bool,
    pinned_ctrl: PinnedBuf,
    pinned_out: PinnedBuf,
    plans: [Option<ClmPlan>; 4],
}

pub(crate) struct CudaCausalLm {
    gpu: &'static CudaGpu,
    cfg: ClmCfg,
    inv_freq: Vec<f32>,
    embed: UploadedMat,
    head: UploadedMat,
    final_norm_w: Arc<CudaBuf>,
    _layers: Vec<LayerBufs>,
    layers_desc: Arc<CudaBuf>,
    work: Mutex<Work>,
}

impl fmt::Debug for CudaCausalLm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaCausalLm")
            .field("cfg", &self.cfg)
            .finish_non_exhaustive()
    }
}

fn clm_mega_disabled_by_env() -> bool {
    std::env::var("TRIT_CLM_MEGA")
        .ok()
        .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
}

fn clm_cta_mult_env() -> Option<u32> {
    std::env::var("TRIT_CLM_CTA_MULT")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&v| v > 0)
}

fn build_cos_sin_table(inv_freq: &[f32], max_seq: usize, head_dim: usize) -> Vec<f32> {
    let mut table = vec![0.0f32; max_seq * head_dim];
    let half = head_dim / 2;
    debug_assert_eq!(inv_freq.len(), half);
    for pos in 0..max_seq {
        let p = pos as f32;
        let row = &mut table[pos * head_dim..(pos + 1) * head_dim];
        for (i, &freq) in inv_freq.iter().enumerate() {
            let (s, c) = (p * freq).sin_cos();
            row[2 * i] = s;
            row[2 * i + 1] = c;
        }
    }
    table
}

/// Exclusive GPU session handle for one `generate` call.
pub(crate) struct CudaClmSession<'a> {
    lm: &'a CudaCausalLm,
    work: MutexGuard<'a, Work>,
}

enum Input<'a> {
    Tokens(&'a [usize]),
    Rows(&'a [f32]),
}

impl CudaCausalLm {
    pub(crate) fn build(
        cfg: ClmCfg,
        inv_freq: &[f32],
        embed: ClmMatUpload<'_>,
        head: Option<ClmMatUpload<'_>>,
        final_norm_w: &[f32],
        uploads: Vec<ClmLayerUpload<'_>>,
    ) -> Result<Self, String> {
        if clm_mega_disabled_by_env() {
            return Err("TRIT_CLM_MEGA=0".into());
        }
        let gpu = CudaGpu::get()?;
        gpu.check_alive()?;
        if !gpu.supports_cooperative_launch() {
            return Err("CUDA cooperative launch unavailable".into());
        }
        let qd = cfg.heads * cfg.head_dim;
        if !matches!(cfg.head_dim, 64 | 128)
            || !cfg.d.is_multiple_of(64)
            || !cfg.ffn.is_multiple_of(32)
            || !qd.is_multiple_of(32)
            || inv_freq.len() != cfg.head_dim / 2
            || uploads.len() != cfg.n_layers
        {
            return Err("unsupported CausalLm dimensions for CUDA megakernel".into());
        }

        gpu.set_current()?;
        let embed_mat = upload_clm_mat(gpu, embed, cfg.d)?;
        let head_mat = match head {
            Some(hw) => upload_clm_mat(gpu, hw, cfg.d)?,
            None => embed_mat.clone(),
        };
        let final_norm_buf = gpu.upload_weight_bytes(bytemuck::cast_slice(final_norm_w))?;

        let mut layer_bufs = Vec::with_capacity(cfg.n_layers);
        let mut descs = Vec::with_capacity(cfg.n_layers);
        for u in uploads {
            let norm_attn = gpu.upload_weight_bytes(bytemuck::cast_slice(u.norm_attn_w))?;
            let norm_mlp = gpu.upload_weight_bytes(bytemuck::cast_slice(u.norm_mlp_w))?;
            let q_norm = match u.q_norm_w {
                Some(w) => Some(gpu.upload_weight_bytes(bytemuck::cast_slice(w))?),
                None => None,
            };
            let k_norm = match u.k_norm_w {
                Some(w) => Some(gpu.upload_weight_bytes(bytemuck::cast_slice(w))?),
                None => None,
            };
            let qkv = upload_clm_mat(gpu, u.qkv, cfg.d)?;
            let out = upload_clm_mat(gpu, u.out, qd)?;
            let gate_up = upload_clm_mat(gpu, u.gate_up, cfg.d)?;
            let down = upload_clm_mat(gpu, u.down, cfg.ffn)?;
            descs.push(ClmLayerDesc {
                norm_attn_w: norm_attn.ptr(),
                norm_mlp_w: norm_mlp.ptr(),
                q_norm_w: q_norm.as_ref().map_or(0, |b| b.ptr()),
                k_norm_w: k_norm.as_ref().map_or(0, |b| b.ptr()),
                ffn_scale: 0,
                qkv: qkv.desc(),
                out: out.desc(),
                gate_up: gate_up.desc(),
                down: down.desc(),
            });
            layer_bufs.push(LayerBufs {
                _norm_attn_w: norm_attn,
                _norm_mlp_w: norm_mlp,
                _q_norm_w: q_norm,
                _k_norm_w: k_norm,
                _qkv: qkv,
                _out: out,
                _gate_up: gate_up,
                _down: down,
            });
        }
        let layers_desc = if descs.is_empty() {
            gpu.upload_weight_bytes(&[0u8; 16])?
        } else {
            gpu.upload_weight_bytes(bytemuck::cast_slice(&descs))?
        };

        let max_seq = INIT_MAX_SEQ;
        let cs_host = build_cos_sin_table(inv_freq, max_seq, cfg.head_dim);
        let cos_sin_f32 = gpu.alloc_dev(cs_host.len() * 4)?;
        gpu.upload_htod(&cos_sin_f32, bytemuck::cast_slice(&cs_host))?;

        let kv_elems = cfg.n_layers.max(1) * cfg.kv_heads * max_seq * cfg.head_dim;
        let kv_bytes = (kv_elems * 4).max(16);
        let qd = cfg.heads * cfg.head_dim;
        let kv = cfg.kv_heads * cfg.head_dim;
        let num_bar_words = (3 + cfg.n_layers * 8) * BAR_STRIDE_U32;
        let bars_bytes = (num_bar_words * size_of::<u32>()).max(16);
        let scratch_bytes = (CLM_MAX_GRID * CLM_MAX_M * size_of::<ClmArgmaxRec>()).max(16);
        let out_bytes = (CLM_MAX_M * size_of::<u32>()).max(16);

        let work = Work {
            stream: gpu.create_stream()?,
            wait_ev: gpu.create_event(false)?,
            max_seq,
            cos_sin_f32,
            k_cache: gpu.alloc_dev(kv_bytes)?,
            v_cache: gpu.alloc_dev(kv_bytes)?,
            x_f32: gpu.alloc_dev((CLM_MAX_M * cfg.d * 4).max(16))?,
            norm_f32: gpu.alloc_dev((CLM_MAX_M * cfg.d * 4).max(16))?,
            qkv_f32: gpu.alloc_dev((CLM_MAX_M * (qd + 2 * kv) * 4).max(16))?,
            att_f32: gpu.alloc_dev((CLM_MAX_M * qd * 4).max(16))?,
            ffn_f32: gpu.alloc_dev((CLM_MAX_M * cfg.ffn * 4).max(16))?,
            argmax_scratch: gpu.alloc_dev(scratch_bytes)?,
            out_tokens: gpu.alloc_dev(out_bytes)?,
            control: gpu.alloc_dev(CONTROL_BYTES)?,
            bars: gpu.alloc_dev_zeroed(bars_bytes)?,
            num_bar_words,
            bar_g_acc: 0,
            bar_argmax_acc: 0,
            bars_dirty: false,
            pinned_ctrl: gpu.alloc_pinned(CONTROL_BYTES + CLM_MAX_M * cfg.d * 4)?,
            pinned_out: gpu.alloc_pinned(out_bytes)?,
            plans: [None; 4],
        };

        Ok(Self {
            gpu,
            cfg,
            inv_freq: inv_freq.to_vec(),
            embed: embed_mat,
            head: head_mat,
            final_norm_w: final_norm_buf,
            _layers: layer_bufs,
            layers_desc,
            work: Mutex::new(work),
        })
    }

    fn func_and_slot(&self, m: usize) -> (*mut c_void, usize, u32) {
        let fns = self.gpu.fns();
        if m == 1 {
            let sm = ((16 + (8 + 4 * self.cfg.head_dim) * 4 + 15) & !15) as u32;
            (fns.clm_megakernel_m1, 0, sm)
        } else if m <= 6 {
            let sm = ((16 + ((8 + 4 * self.cfg.head_dim) * 4).max(4 * 6 * 8) + 15) & !15) as u32;
            (fns.clm_megakernel_m6, 1, sm)
        } else if m <= 16 {
            (fns.clm_megakernel_tc16, 2, 16 + 10_240)
        } else {
            (fns.clm_megakernel_tc32, 3, 16 + 16_384)
        }
    }

    fn resolve_plan(&self, work: &mut Work, m: usize) -> Result<ClmPlan, String> {
        let (func, slot, smem_bytes) = self.func_and_slot(m);
        if let Some(plan) = work.plans[slot] {
            return Ok(plan);
        }
        if smem_bytes > self.gpu.max_optin_smem() {
            return Err("clm megakernel smem exceeds device limit".into());
        }
        self.gpu.set_max_dynamic_smem(func, smem_bytes)?;
        let occ = self.gpu.max_active_blocks_per_sm(func, 128, smem_bytes)?;
        if occ == 0 {
            return Err("clm megakernel zero cooperative occupancy".into());
        }
        let default_mult = occ.min(2);
        let mult = clm_cta_mult_env().map_or(default_mult, |v| v.min(occ));
        let grid_x = (self.gpu.sm_count() * mult).min(CLM_MAX_GRID as u32);
        let min_grid = match slot {
            0 => 1u32,
            1 => 6,
            2 => 16,
            _ => CLM_MAX_M as u32,
        };
        if grid_x < min_grid {
            return Err(format!(
                "clm megakernel grid_x {grid_x} < required {min_grid} rows"
            ));
        }
        let plan = ClmPlan { grid_x, smem_bytes };
        work.plans[slot] = Some(plan);
        Ok(plan)
    }

    fn ensure_seq_cap(&self, work: &mut Work, needed: usize) -> Result<(), String> {
        if needed <= work.max_seq {
            return Ok(());
        }
        let new_max = needed.next_power_of_two().max(work.max_seq * 2);
        let cs_host = build_cos_sin_table(&self.inv_freq, new_max, self.cfg.head_dim);
        let cos_sin = self.gpu.alloc_dev(cs_host.len() * 4)?;
        self.gpu
            .upload_htod(&cos_sin, bytemuck::cast_slice(&cs_host))?;
        let kv_bytes =
            (self.cfg.n_layers.max(1) * self.cfg.kv_heads * new_max * self.cfg.head_dim * 4)
                .max(16);
        let k_cache = self.gpu.alloc_dev(kv_bytes)?;
        let v_cache = self.gpu.alloc_dev(kv_bytes)?;
        work.cos_sin_f32 = cos_sin;
        work.k_cache = k_cache;
        work.v_cache = v_cache;
        work.max_seq = new_max;
        Ok(())
    }

    /// Precomputes a resident VRAM KV cache for a shared system prefix.
    pub(crate) fn build_prefix(&self, tokens: &[usize]) -> Result<CudaPrefix, String> {
        self.gpu.check_alive()?;
        self.gpu.set_current()?;
        let len = tokens.len();
        let kv_bytes =
            (self.cfg.n_layers.max(1) * self.cfg.kv_heads * len.max(1) * self.cfg.head_dim * 4)
                .max(16);
        let k_buf = self.gpu.alloc_dev(kv_bytes)?;
        let v_buf = self.gpu.alloc_dev(kv_bytes)?;
        if len > 0 {
            let mut work = self.work.lock();
            self.ensure_seq_cap(&mut work, len)?;
            let mut offset = 0usize;
            while offset < len {
                let chunk = (len - offset).min(CLM_MAX_M);
                self.run_step_raw(
                    &mut work,
                    Input::Tokens(&tokens[offset..offset + chunk]),
                    offset,
                    0,
                    k_buf.ptr(),
                    v_buf.ptr(),
                    len,
                    None,
                )?;
                offset += chunk;
            }
        }
        Ok(CudaPrefix {
            k_buf: Arc::new(k_buf),
            v_buf: Arc::new(v_buf),
            len,
        })
    }

    /// Prefill a mixed audio/text prompt, then decode from the token table.
    pub(crate) fn generate_rows(
        &self,
        rows: &[f32],
        max_new: usize,
        stop: &[usize],
    ) -> Result<Vec<usize>, String> {
        if max_new == 0 {
            return Ok(Vec::new());
        }
        let d = self.cfg.d;
        if rows.is_empty() || !rows.len().is_multiple_of(d) {
            return Err("invalid CUDA embedding rows".into());
        }
        let len = rows.len() / d;
        let mut session =
            self.begin_session(len.checked_add(max_new).ok_or("sequence length overflow")?)?;
        let work = &mut session.work;
        let (k, v, cap) = (work.k_cache.ptr(), work.v_cache.ptr(), work.max_seq);
        let mut pos = 0;
        for chunk in rows.chunks(CLM_MAX_M * d) {
            let end = pos + chunk.len() / d;
            self.run_step_raw(
                work,
                Input::Rows(chunk),
                pos,
                i32::from(end == len),
                k,
                v,
                cap,
                None,
            )?;
            pos = end;
        }
        let mut out = Vec::new();
        loop {
            let next =
                bytemuck::pod_read_unaligned::<u32>(work.pinned_out.as_mut_bytes(4)) as usize;
            if stop.contains(&next) {
                break;
            }
            out.push(next);
            if out.len() == max_new {
                break;
            }
            self.run_step_raw(work, Input::Tokens(&[next]), pos, 1, k, v, cap, None)?;
            pos += 1;
        }
        Ok(out)
    }

    /// Starts an exclusive GPU generation session.
    pub(crate) fn begin_session(
        &self,
        max_needed_seq: usize,
    ) -> Result<CudaClmSession<'_>, String> {
        self.gpu.check_alive()?;
        self.gpu.set_current()?;
        let mut work = self.work.lock();
        self.ensure_seq_cap(&mut work, max_needed_seq)?;
        Ok(CudaClmSession { lm: self, work })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_step_raw(
        &self,
        work: &mut Work,
        input: Input<'_>,
        first_pos: usize,
        mode: i32,
        k_cache_ptr: u64,
        v_cache_ptr: u64,
        kv_max_seq: usize,
        prefix_copy: Option<&CudaPrefix>,
    ) -> Result<usize, String> {
        let (m, tokens, rows) = match input {
            Input::Tokens(ids) => (ids.len(), ids, None),
            Input::Rows(rows) => (rows.len() / self.cfg.d, &[][..], Some(rows)),
        };
        if m == 0 || m > CLM_MAX_M {
            return Err(format!("clm megakernel invalid batch m={m}"));
        }
        let plan = self.resolve_plan(work, m)?;
        let stream = work.stream.raw();

        if work.bars_dirty
            || work.bar_g_acc > BAR_RESET_THRESHOLD
            || work.bar_argmax_acc > BAR_RESET_THRESHOLD
        {
            self.gpu
                .memset_d32_async(work.bars.ptr(), 0, work.num_bar_words, stream)?;
            work.bar_g_acc = 0;
            work.bar_argmax_acc = 0;
            work.bars_dirty = false;
        }

        let next_g_target = work.bar_g_acc + plan.grid_x;
        let next_argmax_target = if mode > 0 {
            work.bar_argmax_acc + plan.grid_x
        } else {
            work.bar_argmax_acc
        };

        let mut ctrl = [0u32; CTRL_WORDS];
        for (i, &tok) in tokens.iter().enumerate() {
            if tok >= self.cfg.vocab {
                return Err(format!("clm token {tok} >= vocab {}", self.cfg.vocab));
            }
            ctrl[i] = tok as u32;
        }
        ctrl[32] = next_g_target;
        ctrl[33] = first_pos as u32;
        ctrl[34] = m as u32;
        ctrl[35] = mode as u32;
        ctrl[36] = u32::from(prefix_copy.is_some());
        ctrl[37] = prefix_copy.map_or(0, |p| p.len as u32);
        ctrl[38] = next_argmax_target;
        ctrl[39] = u32::from(rows.is_some());

        let args_struct = ClmMegaArgs {
            layers_ptr: self.layers_desc.ptr(),
            embed: self.embed.desc(),
            head: self.head.desc(),
            final_norm_w: self.final_norm_w.ptr(),
            cos_sin_f32: work.cos_sin_f32.ptr(),
            k_cache: k_cache_ptr,
            v_cache: v_cache_ptr,
            prefix_k: prefix_copy.map_or(0, |p| p.k_buf.ptr()),
            prefix_v: prefix_copy.map_or(0, |p| p.v_buf.ptr()),
            x_f32: work.x_f32.ptr(),
            norm_f32: work.norm_f32.ptr(),
            qkv_f32: work.qkv_f32.ptr(),
            att_f32: work.att_f32.ptr(),
            ffn_f32: work.ffn_f32.ptr(),
            argmax_scratch: work.argmax_scratch.ptr(),
            out_tokens: work.out_tokens.ptr(),
            control: work.control.ptr(),
            bars: work.bars.ptr(),
            norm_eps: self.cfg.norm_eps,
            emb_mult: self.cfg.emb_mult,
            q_scale: self.cfg.q_scale,
            res_mult: self.cfg.res_mult,
            logits_inv_scale: self.cfg.logits_inv_scale,
            n_layers: self.cfg.n_layers as i32,
            d: self.cfg.d as i32,
            ffn: self.cfg.ffn as i32,
            heads: self.cfg.heads as i32,
            kv_heads: self.cfg.kv_heads as i32,
            head_dim: self.cfg.head_dim as i32,
            vocab: self.cfg.vocab as i32,
            max_seq: kv_max_seq as i32,
            has_qk_norm: i32::from(self.cfg.has_qk_norm),
            has_ffn_scales: 0,
            _pad: 0,
        };

        if let Some(rows) = rows {
            let bytes = size_of_val(rows);
            work.pinned_ctrl.as_mut_bytes(CONTROL_BYTES + bytes)[CONTROL_BYTES..]
                .copy_from_slice(bytemuck::cast_slice(rows));
            self.gpu.upload_htod_async(
                work.x_f32.ptr(),
                work.pinned_ctrl.as_ptr().wrapping_add(CONTROL_BYTES),
                bytes,
                stream,
            )?;
        }
        let host_ctrl = work.pinned_ctrl.as_mut_bytes(CONTROL_BYTES);
        host_ctrl[..CTRL_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&ctrl));
        host_ctrl[CTRL_HEADER_BYTES..CONTROL_BYTES]
            .copy_from_slice(bytemuck::bytes_of(&args_struct));

        let (func, _, _) = self.func_and_slot(m);
        let args_dev_ptr = work.control.ptr() + CTRL_HEADER_BYTES as u64;
        let out_rows = match mode {
            1 => 1usize,
            2 => m,
            _ => 0usize,
        };

        work.bars_dirty = true;
        self.gpu.upload_htod_async(
            work.control.ptr(),
            work.pinned_ctrl.as_ptr(),
            CONTROL_BYTES,
            stream,
        )?;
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
        if out_rows > 0 {
            self.gpu.download_dtoh_async(
                work.pinned_out.as_mut_ptr(),
                work.out_tokens.ptr(),
                out_rows * size_of::<u32>(),
                stream,
            )?;
        }
        self.gpu
            .wait_stream(stream, work.wait_ev.raw(), "cuda causal_lm megakernel")?;
        work.bar_g_acc = next_g_target;
        work.bar_argmax_acc = next_argmax_target;
        work.bars_dirty = false;
        Ok(out_rows)
    }
}

impl CudaClmSession<'_> {
    /// Prefills `tokens` starting at `first_pos` (optionally copying `prefix` KV
    /// in Stage 0 of the first chunk) and returns the argmax token after the last prompt token.
    pub(crate) fn prefill_and_first(
        &mut self,
        tokens: &[usize],
        first_pos: usize,
        prefix: Option<&CudaPrefix>,
    ) -> Result<usize, String> {
        if tokens.is_empty() {
            return Err("clm prefill empty".into());
        }
        let k_ptr = self.work.k_cache.ptr();
        let v_ptr = self.work.v_cache.ptr();
        let max_seq = self.work.max_seq;
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = (tokens.len() - offset).min(CLM_MAX_M);
            let is_last = offset + chunk == tokens.len();
            let pref = if offset == 0 { prefix } else { None };
            self.lm.run_step_raw(
                &mut self.work,
                Input::Tokens(&tokens[offset..offset + chunk]),
                first_pos + offset,
                if is_last { 1 } else { 0 },
                k_ptr,
                v_ptr,
                max_seq,
                pref,
            )?;
            offset += chunk;
        }
        let raw = self.work.pinned_out.as_mut_bytes(size_of::<u32>());
        let id = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        Ok(id as usize)
    }

    /// Runs `tokens` (`1..=18`) causally from `first_pos` and returns per-row argmax token IDs.
    pub(crate) fn step_argmax_all(
        &mut self,
        tokens: &[usize],
        first_pos: usize,
        out: &mut Vec<usize>,
    ) -> Result<(), String> {
        let k_ptr = self.work.k_cache.ptr();
        let v_ptr = self.work.v_cache.ptr();
        let max_seq = self.work.max_seq;
        let n = self.lm.run_step_raw(
            &mut self.work,
            Input::Tokens(tokens),
            first_pos,
            2,
            k_ptr,
            v_ptr,
            max_seq,
            None,
        )?;
        let raw = self.work.pinned_out.as_mut_bytes(n * size_of::<u32>());
        let ids: &[u32] = bytemuck::cast_slice(raw);
        out.clear();
        out.extend(ids.iter().map(|&id| id as usize));
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn embedding_rows_match_cpu() {
    use crate::{
        config::Json,
        cpu::{buf::Buf, tensors::Tensors},
        models::parts::causal_lm::CausalLm,
        Device, Precision,
    };
    use serde_json::json;
    if !crate::gpu::is_cuda_active() {
        return;
    }
    // A single GQA layer with a tied head and non-unit embedding multiplier.
    let cfg = Json::from_value(
        json!({"model_type":"granite","hidden_size":128,"num_attention_heads":2,
        "num_key_value_heads":1,"num_hidden_layers":1,"intermediate_size":256,"vocab_size":128,
        "embedding_multiplier":1.5,"tie_word_embeddings":true}),
    );
    let mut header = json!({});
    let mut data = Vec::new();
    let mut seed = 42u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as f32 / u32::MAX as f32 - 0.5
    };
    for (name, n, k) in [
        ("embed_tokens", 128, 128),
        ("norm", 128, 1),
        ("layers.0.input_layernorm", 128, 1),
        ("layers.0.post_attention_layernorm", 128, 1),
        ("layers.0.self_attn.q_proj", 128, 128),
        ("layers.0.self_attn.k_proj", 64, 128),
        ("layers.0.self_attn.v_proj", 64, 128),
        ("layers.0.self_attn.o_proj", 128, 128),
        ("layers.0.mlp.gate_proj", 256, 128),
        ("layers.0.mlp.up_proj", 256, 128),
        ("layers.0.mlp.down_proj", 128, 256),
    ] {
        let start = data.len();
        for _ in 0..n * k {
            let v = if k == 1 { 1.0 } else { random() * 0.12 };
            data.extend(v.to_le_bytes());
        }
        header[format!("model.{name}.weight")] =
            json!({"dtype":"F32","shape":[n,k],"data_offsets":[start,data.len()]});
    }
    let header = header.to_string();
    let dir = std::env::temp_dir().join(format!("trit-clm-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("model.safetensors");
    std::fs::write(
        &path,
        [
            &(header.len() as u64).to_le_bytes()[..],
            header.as_bytes(),
            &data,
        ]
        .concat(),
    )
    .unwrap();
    let load = |device| {
        let t = Tensors::open_dir(&dir, Precision::F16, device).unwrap();
        CausalLm::from_tensors(&t, &cfg, ("", "")).unwrap()
    };
    let cpu = load(Device::Cpu);
    let gpu = load(Device::Gpu);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(dir).unwrap();
    assert!(cpu.cuda_for_test().is_none());
    let cuda = gpu.cuda_for_test().expect("CUDA LM attached");
    for len in [1, CLM_MAX_M, CLM_MAX_M + 1, CLM_MAX_M * 2 + 7] {
        let mut rows = Buf::scratch(len * 128);
        rows.iter_mut().for_each(|x| *x = random());
        let actual = cuda.generate_rows(&rows, 5, &[]).unwrap();
        assert!(cuda
            .generate_rows(&rows, 5, &actual[..1])
            .unwrap()
            .is_empty());
        assert_eq!(actual, cpu.generate_rows(rows, 5, &[]), "rows={len}");
    }
}
