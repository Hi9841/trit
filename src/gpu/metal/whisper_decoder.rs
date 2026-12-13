//! Resident single-submit Metal decoder for Whisper with ping-pong batched beam KV cache.

use super::fastconformer::Mat;
use super::{
    dispatch_tg, profile_enabled, set_buf, set_bytes, Epi, LayerWeights, MetalBuf, MetalGpu,
};
use crate::cpu::buf::Buf;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputeCommandEncoder;
use parking_lot::Mutex;
use std::sync::Arc;

const MAX_SLOTS: usize = 8;
const HEAD_DIM: usize = 64;
#[cfg(target_os = "ios")]
const IOS_MEM_CAP: usize = 256 << 20;

/// Whisper decoder architecture dimensions uploaded once per model load.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cfg {
    pub d: u32,
    pub heads: u32,
    pub ffn: u32,
    pub vocab: u32,
    pub positions: u32,
    pub max_tokens: u32,
}

/// Weights and norms for one Whisper decoder block, uploaded once at load.
#[derive(Debug)]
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

/// Outcome of a Metal Whisper decoder call.
#[derive(Debug)]
pub(crate) enum DecodeStep {
    /// Decoder completed on Metal; contains host-visible output logits `[rows * vocab]`.
    Ok(Buf),
    /// Session was evicted or outside GPU kernel bounds; caller replays on CPU without
    /// counting a GPU failure.
    Fallback,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecEmbedPosParams {
    m: u32,
    d: u32,
    max_tokens: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecLnParams {
    d: u32,
    select_rows: u32,
    row0: u32,
    row1: u32,
    eps: f32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecGemvParams {
    n: i32,
    k: i32,
    m: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecKvGatherParams {
    layers: u32,
    heads: u32,
    max_tokens: u32,
    max_slots: u32,
    src_bank: u32,
    dst_bank: u32,
    m: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecKvScatterParams {
    d: u32,
    heads: u32,
    max_tokens: u32,
    max_slots: u32,
    layers: u32,
    bank: u32,
    slot: u32,
    layer: u32,
    pos0: u32,
    m: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecSelfAttnParams {
    d: u32,
    heads: u32,
    max_tokens: u32,
    max_slots: u32,
    layers: u32,
    bank: u32,
    layer: u32,
    m: u32,
    causal_pos0: u32,
    pad0: u32,
    scale: f32,
    pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecCrossAttnParams {
    t: u32,
    d: u32,
    heads: u32,
    m: u32,
    scale: f32,
    pad: [u32; 3],
}

#[derive(Clone, Copy, Debug)]
struct NormSpec {
    w: usize,
    b: usize,
    eps: f32,
}

struct LayerSpec {
    norm_self: NormSpec,
    self_qkv: Mat,
    self_out: Mat,
    norm_cross: NormSpec,
    cross_q: Mat,
    cross_out: Mat,
    norm_ffn: NormSpec,
    fc1: Mat,
    fc2: Mat,
}

struct DecWork {
    cross_kv_half: MetalBuf,
    cache_kv: MetalBuf,
    x_f32: MetalBuf,
    ln_f16: MetalBuf,
    pair_ln_f16: MetalBuf,
    qkv_f16: MetalBuf,
    att_f16: MetalBuf,
    ffn_f16: MetalBuf,
    logits_f32: MetalBuf,
    tokens_u32: MetalBuf,
    positions_u32: MetalBuf,
    src_slots_u32: MetalBuf,
    dst_slots_u32: MetalBuf,
    prefix_lens_u32: MetalBuf,
    active_gen: u64,
    active_bank: usize,
    slot_tokens: [Vec<usize>; MAX_SLOTS],
}

/// Resident Metal batched beam decoder for Whisper.
pub(crate) struct WhisperMetalDecoder {
    cfg: Cfg,
    embed_f16: Arc<MetalBuf>,
    head: Mat,
    static_buf: MetalBuf,
    dec_pos_off: usize,
    final_norm: NormSpec,
    layers: Vec<LayerSpec>,
    work: Mutex<DecWork>,
}

impl std::fmt::Debug for WhisperMetalDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperMetalDecoder")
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
            .ok_or_else(|| "whisper decoder static offset overflows".to_string())
    }
}

fn check_mat(name: &str, mat: &Mat, want_n: usize, want_k: usize) -> Result<(), String> {
    if mat.n() != want_n || mat.k() != want_k {
        return Err(format!(
            "whisper decoder weight `{name}` is {}x{}, expected {want_n}x{want_k}",
            mat.n(),
            mat.k()
        ));
    }
    if matches!(mat.weights(), LayerWeights::Ternary { .. }) {
        return Err(format!(
            "whisper decoder weight `{name}` uses ternary storage (CPU fallback)"
        ));
    }
    Ok(())
}

impl WhisperMetalDecoder {
    pub(crate) fn check_budget(cfg: Cfg, n_layers: usize) -> Result<usize, String> {
        let d = cfg.d as usize;
        let heads = cfg.heads as usize;
        let ffn = cfg.ffn as usize;
        let vocab = cfg.vocab as usize;
        let positions = cfg.positions as usize;
        let max_tokens = cfg.max_tokens as usize;

        if d == 0 || heads == 0 || vocab == 0 || positions == 0 || max_tokens == 0 {
            return Err("whisper decoder config has zero dimension".into());
        }
        if !d.is_multiple_of(heads) || d / heads != HEAD_DIM {
            return Err(format!(
                "whisper Metal decoder expects head_dim {HEAD_DIM} (d={d}, heads={heads})"
            ));
        }
        if n_layers > 0 && ffn == 0 {
            return Err("whisper decoder ffn width is zero".into());
        }
        let three_d = d
            .checked_mul(3)
            .ok_or_else(|| "whisper decoder 3*d overflows".to_string())?;
        let embed_elems = vocab
            .checked_mul(d)
            .ok_or_else(|| "whisper decoder embed shape overflows".to_string())?;
        let _ = max_tokens
            .checked_mul(d)
            .ok_or_else(|| "whisper decoder embed_positions overflows".to_string())?;
        let _ = i32::try_from(d).map_err(|_| "whisper d overflows i32".to_string())?;
        let _ = i32::try_from(three_d).map_err(|_| "whisper 3*d overflows i32".to_string())?;
        let _ = i32::try_from(ffn).map_err(|_| "whisper ffn overflows i32".to_string())?;
        let _ = i32::try_from(vocab).map_err(|_| "whisper vocab overflows i32".to_string())?;
        let cross_kv_bytes = n_layers
            .checked_mul(positions)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(d))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "whisper cross_kv buffer size overflows".to_string())?;
        let cache_kv_bytes = 2usize
            .checked_mul(MAX_SLOTS)
            .and_then(|v| v.checked_mul(n_layers))
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(heads))
            .and_then(|v| v.checked_mul(max_tokens))
            .and_then(|v| v.checked_mul(HEAD_DIM))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "whisper self_kv cache buffer size overflows".to_string())?;
        let gpu = MetalGpu::get()?;
        if cross_kv_bytes > gpu.max_buffer_len() || cache_kv_bytes > gpu.max_buffer_len() {
            return Err("whisper decoder KV cache exceeds Metal max buffer length".into());
        }
        #[cfg(target_os = "ios")]
        if cross_kv_bytes.saturating_add(cache_kv_bytes) > IOS_MEM_CAP {
            return Err("whisper decoder KV cache exceeds iOS resident memory budget".into());
        }
        Ok(embed_elems)
    }

    pub(crate) fn build(
        cfg: Cfg,
        embed_bits: &[u16],
        decoder_positions: &[f32],
        decoder_norm: (&[f32], &[f32], f32),
        uploads: Vec<LayerUpload<'_>>,
    ) -> Result<Self, String> {
        let d = cfg.d as usize;
        let heads = cfg.heads as usize;
        let ffn = cfg.ffn as usize;
        let vocab = cfg.vocab as usize;
        let positions = cfg.positions as usize;
        let max_tokens = cfg.max_tokens as usize;
        let n_layers = uploads.len();

        if d == 0 || heads == 0 || vocab == 0 || positions == 0 || max_tokens == 0 {
            return Err("whisper decoder config has zero dimension".into());
        }
        if !d.is_multiple_of(heads) || d / heads != HEAD_DIM {
            return Err(format!(
                "whisper Metal decoder expects head_dim {HEAD_DIM} (d={d}, heads={heads})"
            ));
        }
        if n_layers > 0 && ffn == 0 {
            return Err("whisper decoder ffn width is zero".into());
        }
        let three_d = d
            .checked_mul(3)
            .ok_or_else(|| "whisper decoder 3*d overflows".to_string())?;
        let embed_elems = vocab
            .checked_mul(d)
            .ok_or_else(|| "whisper decoder embed shape overflows".to_string())?;
        if embed_bits.len() != embed_elems {
            return Err(format!(
                "whisper decoder embed has {} elements, expected {embed_elems}",
                embed_bits.len()
            ));
        }
        let pos_elems = max_tokens
            .checked_mul(d)
            .ok_or_else(|| "whisper decoder embed_positions overflows".to_string())?;
        if decoder_positions.len() != pos_elems {
            return Err(format!(
                "whisper decoder embed_positions has {} values, expected {pos_elems}",
                decoder_positions.len()
            ));
        }
        if decoder_norm.0.len() != d || decoder_norm.1.len() != d {
            return Err("whisper decoder layer norm does not match d_model".into());
        }

        let _ = i32::try_from(d).map_err(|_| "whisper d overflows i32".to_string())?;
        let _ = i32::try_from(three_d).map_err(|_| "whisper 3*d overflows i32".to_string())?;
        let _ = i32::try_from(ffn).map_err(|_| "whisper ffn overflows i32".to_string())?;
        let _ = i32::try_from(vocab).map_err(|_| "whisper vocab overflows i32".to_string())?;

        let mut total_static = align_up(0, 16)?
            .checked_add(pos_elems * 4)
            .and_then(|v| align_up(v, 16).ok())
            .and_then(|v| v.checked_add(d * 4))
            .and_then(|v| align_up(v, 16).ok())
            .and_then(|v| v.checked_add(d * 4))
            .ok_or_else(|| "whisper decoder static size overflows".to_string())?;

        for (i, u) in uploads.iter().enumerate() {
            for (kind, (w, b, _)) in [
                ("norm_self", u.norm_self),
                ("norm_cross", u.norm_cross),
                ("norm_ffn", u.norm_ffn),
            ] {
                if w.len() != d || b.len() != d {
                    return Err(format!("whisper layer {i} {kind} does not match d_model"));
                }
                for _ in 0..2 {
                    total_static = align_up(total_static, 16)?
                        .checked_add(d * 4)
                        .ok_or_else(|| "whisper decoder static size overflows".to_string())?;
                }
            }
            check_mat("self_qkv", &u.self_qkv, three_d, d)?;
            check_mat("self_out", &u.self_out, d, d)?;
            check_mat("cross_q", &u.cross_q, d, d)?;
            check_mat("cross_out", &u.cross_out, d, d)?;
            check_mat("fc1", &u.fc1, ffn, d)?;
            check_mat("fc2", &u.fc2, d, ffn)?;
        }

        let cross_kv_bytes = n_layers
            .checked_mul(positions)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(d))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "whisper cross_kv buffer size overflows".to_string())?;
        let cache_kv_bytes = 2usize
            .checked_mul(MAX_SLOTS)
            .and_then(|v| v.checked_mul(n_layers))
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(heads))
            .and_then(|v| v.checked_mul(max_tokens))
            .and_then(|v| v.checked_mul(HEAD_DIM))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "whisper self_kv cache buffer size overflows".to_string())?;

        let gpu = MetalGpu::get()?;
        if cross_kv_bytes > gpu.max_buffer_len() || cache_kv_bytes > gpu.max_buffer_len() {
            return Err("whisper decoder KV cache exceeds Metal max buffer length".into());
        }
        #[cfg(target_os = "ios")]
        if cross_kv_bytes.saturating_add(cache_kv_bytes) > IOS_MEM_CAP {
            return Err("whisper decoder KV cache exceeds iOS resident memory budget".into());
        }

        let embed_f16 = Arc::new(gpu.upload_pod(embed_bits, true)?);
        let head = Mat::from_weights(LayerWeights::F16(Arc::clone(&embed_f16)), None, vocab, d);

        let mut static_buf = gpu.alloc_shared(total_static.max(16), true)?;
        let mut cursor = 0usize;
        let mut push_f32 = |data: &[f32]| -> Result<usize, String> {
            cursor = align_up(cursor, 16)?;
            let off = cursor;
            static_buf.write_pod(off, data);
            cursor = off
                .checked_add(data.len() * 4)
                .ok_or_else(|| "whisper decoder static cursor overflows".to_string())?;
            Ok(off)
        };
        let dec_pos_off = push_f32(decoder_positions)?;
        let final_norm = NormSpec {
            w: push_f32(decoder_norm.0)?,
            b: push_f32(decoder_norm.1)?,
            eps: decoder_norm.2,
        };
        let mut layers = Vec::with_capacity(n_layers);
        for u in uploads {
            let norm_self = NormSpec {
                w: push_f32(u.norm_self.0)?,
                b: push_f32(u.norm_self.1)?,
                eps: u.norm_self.2,
            };
            let norm_cross = NormSpec {
                w: push_f32(u.norm_cross.0)?,
                b: push_f32(u.norm_cross.1)?,
                eps: u.norm_cross.2,
            };
            let norm_ffn = NormSpec {
                w: push_f32(u.norm_ffn.0)?,
                b: push_f32(u.norm_ffn.1)?,
                eps: u.norm_ffn.2,
            };
            layers.push(LayerSpec {
                norm_self,
                self_qkv: u.self_qkv,
                self_out: u.self_out,
                norm_cross,
                cross_q: u.cross_q,
                cross_out: u.cross_out,
                norm_ffn,
                fc1: u.fc1,
                fc2: u.fc2,
            });
        }

        let work = DecWork {
            cross_kv_half: gpu.alloc_shared(cross_kv_bytes.max(16), false)?,
            cache_kv: gpu.alloc_shared(cache_kv_bytes.max(16), false)?,
            x_f32: gpu.alloc_shared((MAX_SLOTS * d * 4).max(16), false)?,
            ln_f16: gpu.alloc_shared((MAX_SLOTS * d * 2).max(16), false)?,
            pair_ln_f16: gpu.alloc_shared((2 * d * 2).max(16), false)?,
            qkv_f16: gpu.alloc_shared((MAX_SLOTS * three_d * 2).max(16), false)?,
            att_f16: gpu.alloc_shared((MAX_SLOTS * d * 2).max(16), false)?,
            ffn_f16: gpu.alloc_shared((MAX_SLOTS * ffn.max(1) * 2).max(16), false)?,
            logits_f32: gpu.alloc_shared((MAX_SLOTS * vocab * 4).max(16), false)?,
            tokens_u32: gpu.alloc_shared((max_tokens.max(MAX_SLOTS) * 4).max(16), false)?,
            positions_u32: gpu.alloc_shared((max_tokens.max(MAX_SLOTS) * 4).max(16), false)?,
            src_slots_u32: gpu.alloc_shared(MAX_SLOTS * 4, false)?,
            dst_slots_u32: gpu.alloc_shared(MAX_SLOTS * 4, false)?,
            prefix_lens_u32: gpu.alloc_shared(MAX_SLOTS * 4, false)?,
            active_gen: 0,
            active_bank: 0,
            slot_tokens: std::array::from_fn(|_| Vec::with_capacity(max_tokens)),
        };

        Ok(Self {
            cfg,
            embed_f16,
            head,
            static_buf,
            dec_pos_off,
            final_norm,
            layers,
            work: Mutex::new(work),
        })
    }

    pub(crate) fn begin_window(
        &self,
        run_cross_kv: impl FnOnce(&MetalBuf) -> Option<()>,
    ) -> Option<u64> {
        let mut work = self.work.lock();
        work.active_gen = work.active_gen.wrapping_add(1).max(1);
        work.active_bank = 0;
        for slot in &mut work.slot_tokens {
            slot.clear();
        }
        run_cross_kv(&work.cross_kv_half)?;
        Some(work.active_gen)
    }

    /// Runs `tokens[i]` on each beam (`1..=8`), handling beam splits via ping-pong KV gather.
    pub(crate) fn step_beams(
        &self,
        gen: u64,
        src_slots: &[u32],
        beam_prefixes: &[&[usize]],
        tokens: &[usize],
    ) -> DecodeStep {
        let m = tokens.len();
        if m == 0
            || m > MAX_SLOTS
            || src_slots.len() != m
            || beam_prefixes.len() != m
            || self.cfg.max_tokens == 0
        {
            return DecodeStep::Fallback;
        }
        let max_tokens = self.cfg.max_tokens as usize;
        if beam_prefixes.iter().any(|p| p.len() >= max_tokens)
            || tokens.iter().any(|&t| t >= self.cfg.vocab as usize)
        {
            return DecodeStep::Fallback;
        }

        let mut work = self.work.lock();
        if work.active_gen != gen {
            return DecodeStep::Fallback;
        }
        for (&slot, &prefix) in src_slots.iter().zip(beam_prefixes) {
            let s = slot as usize;
            if s >= MAX_SLOTS || !work.slot_tokens[s].starts_with(prefix) {
                return DecodeStep::Fallback;
            }
        }

        let need_gather = m > 1 || src_slots[0] != 0;
        let dst_bank = if need_gather {
            1 - work.active_bank
        } else {
            work.active_bank
        };

        let run = crate::gpu::try_run(|| {
            self.run_step_beams_gpu(
                &mut work,
                src_slots,
                beam_prefixes,
                tokens,
                need_gather,
                dst_bank,
            )
        });
        match run {
            Some(buf) => {
                if need_gather {
                    let mut next_slots: [Vec<usize>; MAX_SLOTS] =
                        std::array::from_fn(|_| Vec::new());
                    for b in 0..m {
                        let mut h = beam_prefixes[b].to_vec();
                        h.push(tokens[b]);
                        next_slots[b] = h;
                    }
                    work.slot_tokens = next_slots;
                    work.active_bank = dst_bank;
                } else {
                    let mut h = beam_prefixes[0].to_vec();
                    h.push(tokens[0]);
                    work.slot_tokens[0] = h;
                }
                DecodeStep::Ok(buf)
            }
            None => {
                Self::invalidate_work(&mut work);
                DecodeStep::Fallback
            }
        }
    }

    /// Runs `tokens` causally on one session slot and returns logits for the last token (`1 x vocab`),
    /// or first + last (`2 x vocab`) when `first_and_last` is true.
    pub(crate) fn feed(
        &self,
        gen: u64,
        slot: u32,
        prefix: &[usize],
        tokens: &[usize],
        first_and_last: bool,
    ) -> DecodeStep {
        if tokens.is_empty()
            || (first_and_last && tokens.len() < 2)
            || slot as usize >= MAX_SLOTS
            || self.cfg.max_tokens == 0
        {
            return DecodeStep::Fallback;
        }
        let max_tokens = self.cfg.max_tokens as usize;
        if prefix.len() + tokens.len() > max_tokens
            || tokens.iter().any(|&t| t >= self.cfg.vocab as usize)
        {
            return DecodeStep::Fallback;
        }

        let mut work = self.work.lock();
        if work.active_gen != gen {
            return DecodeStep::Fallback;
        }
        let s = slot as usize;
        if !work.slot_tokens[s].starts_with(prefix) {
            return DecodeStep::Fallback;
        }

        let run = crate::gpu::try_run(|| {
            self.run_feed_gpu(&mut work, slot, prefix.len(), tokens, first_and_last)
        });
        match run {
            Some(buf) => {
                let mut next = prefix.to_vec();
                next.extend_from_slice(tokens);
                work.slot_tokens[s] = next;
                DecodeStep::Ok(buf)
            }
            None => {
                Self::invalidate_work(&mut work);
                DecodeStep::Fallback
            }
        }
    }

    fn invalidate_work(work: &mut DecWork) {
        work.active_gen = work.active_gen.wrapping_add(1).max(1);
        for slot in &mut work.slot_tokens {
            slot.clear();
        }
    }

    fn run_step_beams_gpu(
        &self,
        work: &mut DecWork,
        src_slots: &[u32],
        beam_prefixes: &[&[usize]],
        tokens: &[usize],
        need_gather: bool,
        dst_bank: usize,
    ) -> Result<Buf, String> {
        let gpu = MetalGpu::get()?;
        gpu.check_alive()?;

        let m = tokens.len();
        let vocab = self.cfg.vocab as usize;

        let mut tok_u32 = [0u32; MAX_SLOTS];
        let mut pos_u32 = [0u32; MAX_SLOTS];
        let mut dst_slots = [0u32; MAX_SLOTS];
        for i in 0..m {
            tok_u32[i] = tokens[i] as u32;
            pos_u32[i] = beam_prefixes[i].len() as u32;
            dst_slots[i] = i as u32;
        }

        work.tokens_u32.write_pod(0, &tok_u32[..m]);
        work.positions_u32.write_pod(0, &pos_u32[..m]);
        work.src_slots_u32.write_pod(0, src_slots);
        if need_gather {
            work.dst_slots_u32.write_pod(0, &dst_slots[..m]);
            work.prefix_lens_u32.write_pod(0, &pos_u32[..m]);
        }

        let cb = gpu.command_buffer()?;
        let enc = MetalGpu::compute_encoder(&cb)?;

        self.encode_embed_pos(gpu, &enc, work, 0, m)?;
        if need_gather && !self.layers.is_empty() {
            self.encode_kv_gather(gpu, &enc, work, work.active_bank, dst_bank, m)?;
        }
        let step_slots = if need_gather {
            &work.dst_slots_u32
        } else {
            &work.src_slots_u32
        };
        for l_idx in 0..self.layers.len() {
            self.encode_layer_step(gpu, &enc, work, l_idx, dst_bank, step_slots, m)?;
        }

        self.encode_ln(
            gpu,
            &enc,
            &work.x_f32,
            self.final_norm,
            (&work.ln_f16, 0),
            m,
            0,
            0,
            0,
        )?;
        self.encode_gemv(
            gpu,
            &enc,
            &work.ln_f16,
            &self.head,
            &work.logits_f32,
            m,
            Epi::Float,
        )?;

        enc.finish();
        let gpu_sec = MetalGpu::commit(cb).wait()?;
        if profile_enabled() {
            crate::log(&format!(
                "metal whisper_dec step_beams m={m} layers={} gpu={:.2}ms",
                self.layers.len(),
                gpu_sec * 1000.0
            ));
        }

        let mut out = Buf::scratch(m * vocab);
        work.logits_f32.read_pod(0, &mut out);
        Ok(out)
    }

    fn run_feed_gpu(
        &self,
        work: &mut DecWork,
        slot: u32,
        pos0: usize,
        tokens: &[usize],
        first_and_last: bool,
    ) -> Result<Buf, String> {
        let gpu = MetalGpu::get()?;
        gpu.check_alive()?;

        let total = tokens.len();
        let d = self.cfg.d as usize;
        let vocab = self.cfg.vocab as usize;

        let tok_u32: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        let pos_u32: Vec<u32> = (0..total).map(|i| (pos0 + i) as u32).collect();
        work.tokens_u32.write_pod(0, &tok_u32);
        work.positions_u32.write_pod(0, &pos_u32);
        work.src_slots_u32.write_pod(0, &[slot]);

        let cb = gpu.command_buffer()?;
        let enc = MetalGpu::compute_encoder(&cb)?;
        let bank = work.active_bank;

        if !first_and_last && total == 1 {
            self.encode_embed_pos(gpu, &enc, work, 0, 1)?;
            for l_idx in 0..self.layers.len() {
                self.encode_layer_step(gpu, &enc, work, l_idx, bank, &work.src_slots_u32, 1)?;
            }
            self.encode_ln(
                gpu,
                &enc,
                &work.x_f32,
                self.final_norm,
                (&work.ln_f16, 0),
                1,
                0,
                0,
                0,
            )?;
            self.encode_gemv(
                gpu,
                &enc,
                &work.ln_f16,
                &self.head,
                &work.logits_f32,
                1,
                Epi::Float,
            )?;
        } else {
            let n_chunks = total.div_ceil(MAX_SLOTS);
            for (c_idx, chunk_start) in (0..total).step_by(MAX_SLOTS).enumerate() {
                let c_len = (total - chunk_start).min(MAX_SLOTS);
                let c_pos0 = pos0 + chunk_start;
                self.encode_embed_pos(gpu, &enc, work, chunk_start, c_len)?;
                for l_idx in 0..self.layers.len() {
                    self.encode_layer_causal(gpu, &enc, work, l_idx, bank, slot, c_pos0, c_len)?;
                }
                if first_and_last && n_chunks > 1 && c_idx == 0 {
                    self.encode_ln(
                        gpu,
                        &enc,
                        &work.x_f32,
                        self.final_norm,
                        (&work.pair_ln_f16, 0),
                        1,
                        1,
                        0,
                        0,
                    )?;
                }
                if c_idx + 1 == n_chunks {
                    let last_row = (c_len - 1) as u32;
                    if first_and_last {
                        if n_chunks == 1 {
                            self.encode_ln(
                                gpu,
                                &enc,
                                &work.x_f32,
                                self.final_norm,
                                (&work.ln_f16, 0),
                                2,
                                1,
                                0,
                                last_row,
                            )?;
                        } else {
                            self.encode_ln(
                                gpu,
                                &enc,
                                &work.x_f32,
                                self.final_norm,
                                (&work.pair_ln_f16, d * 2),
                                1,
                                1,
                                last_row,
                                last_row,
                            )?;
                        }
                    } else {
                        self.encode_ln(
                            gpu,
                            &enc,
                            &work.x_f32,
                            self.final_norm,
                            (&work.ln_f16, 0),
                            1,
                            1,
                            last_row,
                            last_row,
                        )?;
                    }
                }
            }
            let out_rows = if first_and_last { 2 } else { 1 };
            let head_in = if first_and_last && n_chunks > 1 {
                &work.pair_ln_f16
            } else {
                &work.ln_f16
            };
            self.encode_gemv(
                gpu,
                &enc,
                head_in,
                &self.head,
                &work.logits_f32,
                out_rows,
                Epi::Float,
            )?;
        }

        enc.finish();
        let gpu_sec = MetalGpu::commit(cb).wait()?;
        if profile_enabled() {
            crate::log(&format!(
                "metal whisper_dec feed total={total} first_last={first_and_last} gpu={:.2}ms",
                gpu_sec * 1000.0
            ));
        }

        let out_rows = if first_and_last { 2 } else { 1 };
        let mut out = Buf::scratch(out_rows * vocab);
        work.logits_f32.read_pod(0, &mut out);
        Ok(out)
    }

    fn encode_embed_pos(
        &self,
        gpu: &MetalGpu,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        work: &DecWork,
        tok_offset: usize,
        m: usize,
    ) -> Result<(), String> {
        let pipe = gpu.whisper_dec_pipeline("whisper_embed_pos", &[], &[])?;
        let d = self.cfg.d as usize;
        let p = DecEmbedPosParams {
            m: m as u32,
            d: self.cfg.d,
            max_tokens: self.cfg.max_tokens,
            pad: 0,
        };
        enc.setComputePipelineState(&pipe);
        set_buf(enc, &self.embed_f16, 0, 0);
        set_buf(enc, &self.static_buf, self.dec_pos_off, 1);
        set_buf(enc, &work.tokens_u32, tok_offset * 4, 2);
        set_buf(enc, &work.positions_u32, tok_offset * 4, 3);
        set_buf(enc, &work.x_f32, 0, 4);
        set_bytes(enc, &p, 5);
        dispatch_tg(enc, ((m * d).div_ceil(128), 1, 1), (128, 1, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ln(
        &self,
        gpu: &MetalGpu,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_f32: &MetalBuf,
        norm: NormSpec,
        y_half: (&MetalBuf, usize),
        rows: usize,
        select_rows: u32,
        row0: u32,
        row1: u32,
    ) -> Result<(), String> {
        let d = self.cfg.d as usize;
        let pipe = gpu.whisper_dec_pipeline("whisper_ln_f32_to_half", &[], &[(1, true)])?;
        let p = DecLnParams {
            d: self.cfg.d,
            select_rows,
            row0,
            row1,
            eps: norm.eps,
            pad: [0; 3],
        };
        enc.setComputePipelineState(&pipe);
        set_buf(enc, x_f32, 0, 0);
        set_buf(enc, &self.static_buf, norm.w, 1);
        set_buf(enc, &self.static_buf, norm.b, 2);
        set_buf(enc, y_half.0, y_half.1, 3);
        set_bytes(enc, &p, 4);
        let tpg = d.clamp(32, 256).next_power_of_two().min(256);
        dispatch_tg(enc, (rows, 1, 1), (tpg, 1, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv(
        &self,
        gpu: &MetalGpu,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_half: &MetalBuf,
        mat: &Mat,
        out: &MetalBuf,
        m: usize,
        epi: Epi,
    ) -> Result<(), String> {
        let n = mat.n();
        let k = mat.k();
        let n_i32 = i32::try_from(n).map_err(|_| "whisper GEMV N overflows i32".to_string())?;
        let k_i32 = i32::try_from(k).map_err(|_| "whisper GEMV K overflows i32".to_string())?;
        let m_i32 = i32::try_from(m).map_err(|_| "whisper GEMV M overflows i32".to_string())?;
        let p = DecGemvParams {
            n: n_i32,
            k: k_i32,
            m: m_i32,
            pad: 0,
        };
        let r2 = n >= 1024;
        let rows_per_tg = if r2 { 8 } else { 4 };
        let has_bias = mat.bias().is_some();

        match mat.weights() {
            LayerWeights::F16(w) => {
                let name = match (r2, m == 1) {
                    (false, true) => "whisper_gemv_f16_r1_m1",
                    (false, false) => "whisper_gemv_f16_r1_m8",
                    (true, true) => "whisper_gemv_f16_r2_m1",
                    (true, false) => "whisper_gemv_f16_r2_m8",
                };
                let pipe = gpu.whisper_dec_pipeline(name, &[(0, epi as i32)], &[(1, has_bias)])?;
                enc.setComputePipelineState(&pipe);
                set_buf(enc, x_half, 0, 0);
                set_buf(enc, w, 0, 1);
                match mat.bias() {
                    Some(b) => set_buf(enc, b, 0, 2),
                    None => set_buf(enc, gpu.dummy(), 0, 2),
                }
                set_buf(enc, out, 0, 3);
                set_bytes(enc, &p, 4);
            }
            LayerWeights::Int8 {
                codes,
                scales,
                group_shift,
            } => {
                let name = match (r2, m == 1) {
                    (false, true) => "whisper_gemv_int8_r1_m1",
                    (false, false) => "whisper_gemv_int8_r1_m8",
                    (true, true) => "whisper_gemv_int8_r2_m1",
                    (true, false) => "whisper_gemv_int8_r2_m8",
                };
                let pipe = gpu.whisper_dec_pipeline(
                    name,
                    &[(0, epi as i32), (6, *group_shift as i32)],
                    &[(1, has_bias)],
                )?;
                enc.setComputePipelineState(&pipe);
                set_buf(enc, x_half, 0, 0);
                set_buf(enc, codes, 0, 1);
                set_buf(enc, scales, 0, 2);
                match mat.bias() {
                    Some(b) => set_buf(enc, b, 0, 3),
                    None => set_buf(enc, gpu.dummy(), 0, 3),
                }
                set_buf(enc, out, 0, 4);
                set_bytes(enc, &p, 5);
            }
            LayerWeights::Ternary { .. } => {
                return Err("whisper decoder does not support ternary weights".into());
            }
        }
        dispatch_tg(enc, (n.div_ceil(rows_per_tg), 1, 1), (128, 1, 1));
        Ok(())
    }

    fn encode_kv_gather(
        &self,
        gpu: &MetalGpu,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        work: &DecWork,
        src_bank: usize,
        dst_bank: usize,
        m: usize,
    ) -> Result<(), String> {
        let pipe = gpu.whisper_dec_pipeline("whisper_kv_gather", &[], &[])?;
        let p = DecKvGatherParams {
            layers: self.layers.len() as u32,
            heads: self.cfg.heads,
            max_tokens: self.cfg.max_tokens,
            max_slots: MAX_SLOTS as u32,
            src_bank: src_bank as u32,
            dst_bank: dst_bank as u32,
            m: m as u32,
            pad: 0,
        };
        enc.setComputePipelineState(&pipe);
        set_buf(enc, &work.cache_kv, 0, 0);
        set_buf(enc, &work.src_slots_u32, 0, 1);
        set_buf(enc, &work.dst_slots_u32, 0, 2);
        set_buf(enc, &work.prefix_lens_u32, 0, 3);
        set_bytes(enc, &p, 4);
        let lkh = self.layers.len() * 2 * self.cfg.heads as usize;
        dispatch_tg(enc, (lkh, m, 1), (128, 1, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_step(
        &self,
        gpu: &MetalGpu,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        work: &DecWork,
        layer_idx: usize,
        bank: usize,
        slots_u32: &MetalBuf,
        m: usize,
    ) -> Result<(), String> {
        let layer = &self.layers[layer_idx];
        let heads = self.cfg.heads as usize;
        let d = self.cfg.d as usize;
        let positions = self.cfg.positions as usize;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();

        // 1. Self-attention
        self.encode_ln(
            gpu,
            enc,
            &work.x_f32,
            layer.norm_self,
            (&work.ln_f16, 0),
            m,
            0,
            0,
            0,
        )?;
        self.encode_gemv(
            gpu,
            enc,
            &work.ln_f16,
            &layer.self_qkv,
            &work.qkv_f16,
            m,
            Epi::Store,
        )?;

        let self_pipe = gpu.whisper_dec_pipeline("whisper_self_attn_step", &[], &[])?;
        let sp = DecSelfAttnParams {
            d: self.cfg.d,
            heads: self.cfg.heads,
            max_tokens: self.cfg.max_tokens,
            max_slots: MAX_SLOTS as u32,
            layers: self.layers.len() as u32,
            bank: bank as u32,
            layer: layer_idx as u32,
            m: m as u32,
            causal_pos0: 0,
            pad0: 0,
            scale,
            pad1: 0.0,
        };
        enc.setComputePipelineState(&self_pipe);
        set_buf(enc, &work.qkv_f16, 0, 0);
        set_buf(enc, &work.cache_kv, 0, 1);
        set_buf(enc, slots_u32, 0, 2);
        set_buf(enc, &work.positions_u32, 0, 3);
        set_buf(enc, &work.att_f16, 0, 4);
        set_bytes(enc, &sp, 5);
        dispatch_tg(enc, (heads, m, 1), (128, 1, 1));

        self.encode_gemv(
            gpu,
            enc,
            &work.att_f16,
            &layer.self_out,
            &work.x_f32,
            m,
            Epi::Residual,
        )?;

        // 2. Cross-attention + FFN
        self.encode_cross_and_ffn(gpu, enc, work, layer_idx, m, positions, d, heads, scale)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_causal(
        &self,
        gpu: &MetalGpu,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        work: &DecWork,
        layer_idx: usize,
        bank: usize,
        slot: u32,
        pos0: usize,
        m: usize,
    ) -> Result<(), String> {
        let layer = &self.layers[layer_idx];
        let heads = self.cfg.heads as usize;
        let d = self.cfg.d as usize;
        let positions = self.cfg.positions as usize;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();

        // 1. Self-attention: scatter K/V for all chunk rows, then causal softmax.
        self.encode_ln(
            gpu,
            enc,
            &work.x_f32,
            layer.norm_self,
            (&work.ln_f16, 0),
            m,
            0,
            0,
            0,
        )?;
        self.encode_gemv(
            gpu,
            enc,
            &work.ln_f16,
            &layer.self_qkv,
            &work.qkv_f16,
            m,
            Epi::Store,
        )?;

        let scatter_pipe = gpu.whisper_dec_pipeline("whisper_kv_scatter", &[], &[])?;
        let scp = DecKvScatterParams {
            d: self.cfg.d,
            heads: self.cfg.heads,
            max_tokens: self.cfg.max_tokens,
            max_slots: MAX_SLOTS as u32,
            layers: self.layers.len() as u32,
            bank: bank as u32,
            slot,
            layer: layer_idx as u32,
            pos0: pos0 as u32,
            m: m as u32,
            pad0: 0,
            pad1: 0,
        };
        enc.setComputePipelineState(&scatter_pipe);
        set_buf(enc, &work.qkv_f16, 0, 0);
        set_buf(enc, &work.cache_kv, 0, 1);
        set_bytes(enc, &scp, 2);
        dispatch_tg(enc, (m, heads, 1), (64, 1, 1));

        let self_pipe = gpu.whisper_dec_pipeline("whisper_self_attn_causal", &[], &[])?;
        let sp = DecSelfAttnParams {
            d: self.cfg.d,
            heads: self.cfg.heads,
            max_tokens: self.cfg.max_tokens,
            max_slots: MAX_SLOTS as u32,
            layers: self.layers.len() as u32,
            bank: bank as u32,
            layer: layer_idx as u32,
            m: m as u32,
            causal_pos0: pos0 as u32,
            pad0: 0,
            scale,
            pad1: 0.0,
        };
        enc.setComputePipelineState(&self_pipe);
        set_buf(enc, &work.qkv_f16, 0, 0);
        set_buf(enc, &work.cache_kv, 0, 1);
        set_buf(enc, &work.src_slots_u32, 0, 2);
        set_buf(enc, &work.positions_u32, 0, 3);
        set_buf(enc, &work.att_f16, 0, 4);
        set_bytes(enc, &sp, 5);
        dispatch_tg(enc, (heads, m, 1), (128, 1, 1));

        self.encode_gemv(
            gpu,
            enc,
            &work.att_f16,
            &layer.self_out,
            &work.x_f32,
            m,
            Epi::Residual,
        )?;

        // 2. Cross-attention + FFN
        self.encode_cross_and_ffn(gpu, enc, work, layer_idx, m, positions, d, heads, scale)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_cross_and_ffn(
        &self,
        gpu: &MetalGpu,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        work: &DecWork,
        layer_idx: usize,
        m: usize,
        positions: usize,
        d: usize,
        heads: usize,
        scale: f32,
    ) -> Result<(), String> {
        let layer = &self.layers[layer_idx];
        self.encode_ln(
            gpu,
            enc,
            &work.x_f32,
            layer.norm_cross,
            (&work.ln_f16, 0),
            m,
            0,
            0,
            0,
        )?;
        self.encode_gemv(
            gpu,
            enc,
            &work.ln_f16,
            &layer.cross_q,
            &work.att_f16,
            m,
            Epi::Store,
        )?;

        let cross_name = if m == 1 {
            "whisper_cross_attn_m1"
        } else {
            "whisper_cross_attn_m8"
        };
        let nv = if m == 1 { 1 } else { 8 };
        let cross_pipe = gpu.whisper_dec_pipeline(cross_name, &[], &[])?;
        let cp = DecCrossAttnParams {
            t: self.cfg.positions,
            d: self.cfg.d,
            heads: self.cfg.heads,
            m: m as u32,
            scale,
            pad: [0; 3],
        };
        let layer_kv_off = layer_idx * positions * 2 * d * 2;
        enc.setComputePipelineState(&cross_pipe);
        set_buf(enc, &work.att_f16, 0, 0);
        set_buf(enc, &work.cross_kv_half, layer_kv_off, 1);
        set_buf(enc, &work.qkv_f16, 0, 2);
        set_bytes(enc, &cp, 3);
        dispatch_tg(enc, (heads, m.div_ceil(nv), 1), (128, 1, 1));

        self.encode_gemv(
            gpu,
            enc,
            &work.qkv_f16,
            &layer.cross_out,
            &work.x_f32,
            m,
            Epi::Residual,
        )?;

        self.encode_ln(
            gpu,
            enc,
            &work.x_f32,
            layer.norm_ffn,
            (&work.ln_f16, 0),
            m,
            0,
            0,
            0,
        )?;
        self.encode_gemv(
            gpu,
            enc,
            &work.ln_f16,
            &layer.fc1,
            &work.ffn_f16,
            m,
            Epi::GeluExactHalf,
        )?;
        self.encode_gemv(
            gpu,
            enc,
            &work.ffn_f16,
            &layer.fc2,
            &work.x_f32,
            m,
            Epi::Residual,
        )
    }
}
