//! End-to-end GPU-resident Cohere Transcribe 2 and 2 Nano engine on Metal.
//!
//! Runs the full pipeline on Apple Silicon unified memory using the shared
//! kernels in `src/gpu/metal/shaders/{common,gemm_m4}.metal`:
//! 1. 512-point real FFT log-mel spectrogram + coalesced per-bin stats (`mel_frames`, `mel_stats`).
//! 2. Tiled channel-last depthwise-separable stride-2 subsampler (`sub_conv0`, `sub_dw`,
//!    fused SiLU + `t_valid` masked pointwise GEMM, reordered `sub.out`).
//! 3. Pre-resolved matrix-unit Conformer encoder: Metal 4 `mpp::tensor_ops::matmul2d`
//!    (native per-row `int8` or `fp16` with Split-K on macOS 26+, Metal 3 `simdgroup_half8x8`
//!    fallback on macOS 13-15), `fp32` residual stream, single-read `rmsnorm_rows`,
//!    register QK-norm + packed RoPE, `exp2` flash attention (`attn_enc`), and 4-step
//!    BatchNorm-folded `dwconv_silu` over private aliased scratch pools.
//! 4. Merged single-GEMM cross-attention KV (folding unbiased `enc_dec_proj` into `cross_k`
//!    and `cross_v` at load time) + fused `cross_kv_norm_transpose` into head-first interleaved
//!    `[L][H][t_valid][2][HD]`.
//! 5. Lookahead async autoregressive GPU decoder using 4-bit weights by default (native GGML
//!    `Q4_0` or on-GPU quantized `Q4Affine` in `StorageModePrivate`, with `TRIT_METAL_DECODER=q8`
//!    opt-in for 8-bit), per-role sub-simdgroup `LANES` and `TG_CACHE`, `BoundState` slot
//!    deduplication, fused `EPI_ARGMAX` lm_head, and hardware-zeroed indirect dispatch after EOS.
//!
//! Reads directly from Trit's `Tensors` (HF safetensors or GGUF) without altering files on disk.
//! Modeled on `cohere-metal` (MIT, Bradley Farquharson).

use super::{
    dispatch_indirect, dispatch_tg, pick_splitk_m4, pick_tile_m3, pick_tile_m4, profile_enabled,
    set_buf, set_bytes, set_tg_mem, BoundState, DecState, Epi, GemmParams, GemvFormat, GemvParams,
    GpuProfile, MetalBuf, MetalGpu, NormParams, PendingCb, Pipe,
};
use crate::audio::mel::{self, MelFrontend};
use crate::cpu::fgemm;
use crate::cpu::ggml_quants::Q8_0_BYTES;
use crate::cpu::tensors::{f16_to_f32, f32_to_f16, Tensors};
use crate::Options;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::fmt;
use std::time::Instant;

const ALIGN: usize = 256;
const MAX_PROMPT_CHUNK: usize = 8;
const SUB_TILE_ROWS: usize = 192;
const Q4_0_BYTES: usize = 18;
const NUM_INDIRECT_SLOTS: usize = 10;

const _: () = assert!(mel::N_FFT == 512 && mel::WIN_LENGTH == 400 && mel::HOP == 160);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NormRopeParams {
    row_stride: i32,
    q_heads: i32,
    k_heads: i32,
    q_off: i32,
    k_off: i32,
    q_rows: i32,
    k_rows: i32,
    pos0: i32,
    rope: i32,
    eps: f32,
    pad: [i32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnEncParams {
    t_q: i32,
    t_k: i32,
    d: i32,
    qkv_stride: i32,
    k_off: i32,
    v_off: i32,
    pad: [i32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DwConvParams {
    t_full: i32,
    t_valid: i32,
    c: i32,
    ks: i32,
    pad: i32,
    unused: [i32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MelParams {
    samples: i32,
    frames: i32,
    mels: i32,
    pad: i32,
    preemphasis: f32,
    log_guard: f32,
    pad_f: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MelStatsParams {
    frames: i32,
    mels: i32,
    eps: f32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SubConvParams {
    t_in: i32,
    t_in_valid: i32,
    t_out: i32,
    t_out_valid: i32,
    f_in: i32,
    f_out: i32,
    ch: i32,
    first_row: i32,
    pad_t: i32,
    pad: [i32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CrossKVParams {
    t3: i32,
    stride_t3: i32,
    l: i32,
    h: i32,
    eps: f32,
    pad: [i32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecEmbedParams {
    m: i32,
    d: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecAttnParams {
    m: i32,
    q_heads: i32,
    kv_heads: i32,
    qkv_stride: i32,
    k_off: i32,
    v_off: i32,
    s: i32,
    kv_stride: i32,
    eps: f32,
    pad: [i32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecNextParams {
    num_pairs: i32,
    d: i32,
    num_indirect: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DispatchIndirectArgs {
    x: u32,
    y: u32,
    z: u32,
}

/// Configuration passed from `families::cohere_v2`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Spec {
    pub(crate) mels: usize,
    pub(crate) enc_d: usize,
    pub(crate) enc_layers: usize,
    pub(crate) enc_heads: usize,
    pub(crate) enc_hd: usize,
    pub(crate) enc_ffn: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) sub_channels: usize,
    pub(crate) sub_stages: usize,
    pub(crate) enc_rms_eps: f32,
    pub(crate) conv_bn_eps: f32,
    pub(crate) enc_rope_theta: f32,
    pub(crate) ffn_scale: f32,
    pub(crate) dec_d: usize,
    pub(crate) dec_layers: usize,
    pub(crate) dec_heads: usize,
    pub(crate) dec_kv_heads: usize,
    pub(crate) dec_hd: usize,
    pub(crate) dec_ffn: usize,
    pub(crate) vocab: usize,
    pub(crate) max_length: usize,
    pub(crate) eos: usize,
    pub(crate) dec_rms_eps: f32,
    pub(crate) dec_rope_theta: f32,
    pub(crate) max_audio_clip_s: f64,
}

#[derive(Default)]
struct ArenaBuilder {
    len: usize,
    chunks: Vec<(usize, Vec<u8>)>,
}

impl ArenaBuilder {
    fn reserve(&mut self, len: usize) -> Result<usize, String> {
        let off = align_up(self.len)?;
        self.len = off
            .checked_add(len)
            .ok_or_else(|| format!("CohereV2Metal: arena size overflow at {off} + {len}"))?;
        Ok(off)
    }

    fn push_owned(&mut self, data: Vec<u8>) -> Result<usize, String> {
        let off = self.reserve(data.len())?;
        if !data.is_empty() {
            self.chunks.push((off, data));
        }
        Ok(off)
    }

    fn push_bytes(&mut self, data: &[u8]) -> Result<usize, String> {
        self.push_owned(data.to_vec())
    }

    fn push_f32(&mut self, data: &[f32]) -> Result<usize, String> {
        self.push_bytes(bytemuck::cast_slice(data))
    }

    fn push_f16(&mut self, data: &[u16]) -> Result<usize, String> {
        self.push_bytes(bytemuck::cast_slice(data))
    }

    fn finish(self, gpu: &MetalGpu, is_weight: bool) -> Result<MetalBuf, String> {
        let mut buf = gpu.alloc_shared(self.len, is_weight)?;
        for (off, data) in self.chunks {
            buf.write_bytes(off, &data);
            drop(data);
        }
        Ok(buf)
    }

    /// Allocates GPU-private storage when nothing needs CPU writes (on-GPU quantized arenas),
    /// falling back to shared storage when host-copied chunks are present.
    fn finish_auto_private(self, gpu: &MetalGpu, is_weight: bool) -> Result<MetalBuf, String> {
        if self.chunks.is_empty() {
            gpu.alloc_private(self.len, is_weight)
        } else {
            self.finish(gpu, is_weight)
        }
    }
}

fn checked_prod(factors: &[usize], label: &str) -> Result<usize, String> {
    let mut acc = 1usize;
    for &f in factors {
        acc = acc
            .checked_mul(f)
            .ok_or_else(|| format!("CohereV2Metal: `{label}` size overflows usize"))?;
    }
    Ok(acc)
}

fn align_up(len: usize) -> Result<usize, String> {
    len.checked_add(ALIGN - 1)
        .map(|n| n & !(ALIGN - 1))
        .ok_or_else(|| format!("CohereV2Metal: arena offset overflow aligning {len}"))
}

fn to_i32(val: usize, label: &str) -> Result<i32, String> {
    i32::try_from(val).map_err(|_| format!("CohereV2Metal: `{label}` ({val}) exceeds i32::MAX"))
}

#[derive(Clone, Copy, Debug)]
struct ValidatedDims {
    max_samples: usize,
    max_t_mel: usize,
    max_t_enc: usize,
    sub_final_freq: usize,
    sub_in: usize,
    qd: usize,
    kvd: usize,
    qkv_stride: usize,
    cache_stride: usize,
    audio_bytes: usize,
    mel_bytes: usize,
    mel_stats_bytes: usize,
    pool_a_bytes: usize,
    pool_b_bytes: usize,
    pool_c_bytes: usize,
    pool_d_bytes: usize,
    xd_bytes: usize,
    dqkv_bytes: usize,
    dah_bytes: usize,
    dq_bytes: usize,
    dh_bytes: usize,
    tokens_bytes: usize,
}

fn validate_spec(spec: Spec) -> Result<ValidatedDims, String> {
    if !spec.max_audio_clip_s.is_finite()
        || spec.max_audio_clip_s <= 0.0
        || spec.max_audio_clip_s > 600.0
    {
        return Err(format!(
            "CohereV2Metal: invalid max_audio_clip_s {}",
            spec.max_audio_clip_s
        ));
    }
    if spec.max_length < 2 || spec.max_length > 65_536 {
        return Err(format!(
            "CohereV2Metal: unsupported max_length {}",
            spec.max_length
        ));
    }
    if spec.enc_layers == 0 || spec.dec_layers == 0 || spec.vocab == 0 {
        return Err("CohereV2Metal: layer counts and vocab must be non-zero".into());
    }
    if spec.sub_stages == 0
        || spec.mels == 0
        || spec.mels > 256
        || spec.sub_channels == 0
        || spec.conv_kernel == 0
        || spec.enc_d == 0
        || spec.enc_hd == 0
        || spec.enc_ffn == 0
        || spec.dec_d == 0
        || spec.dec_ffn == 0
    {
        return Err("CohereV2Metal: unsupported zero or out-of-range dimensions".into());
    }
    if spec.enc_heads == 0 || spec.enc_heads.checked_mul(spec.enc_hd) != Some(spec.enc_d) {
        return Err("CohereV2Metal: invalid encoder head dimensions".into());
    }
    if spec.dec_heads == 0
        || spec.dec_heads > 32
        || spec.dec_kv_heads == 0
        || !spec.dec_heads.is_multiple_of(spec.dec_kv_heads)
    {
        return Err("CohereV2Metal: invalid decoder head counts".into());
    }
    if !spec.dec_d.is_multiple_of(32) || !spec.dec_ffn.is_multiple_of(32) {
        return Err("CohereV2Metal: dec_d and dec_ffn must be multiples of 32".into());
    }
    let qd = spec
        .dec_heads
        .checked_mul(spec.dec_hd)
        .filter(|&v| v > 0 && v.is_multiple_of(32))
        .ok_or_else(|| "CohereV2Metal: invalid decoder query dimension".to_string())?;
    let kvd = spec
        .dec_kv_heads
        .checked_mul(spec.dec_hd)
        .filter(|&v| v > 0)
        .ok_or_else(|| "CohereV2Metal: invalid decoder kv dimension".to_string())?;

    let base_samples = (spec.max_audio_clip_s.max(1.0) * crate::SAMPLE_RATE as f64).ceil() as usize;
    let max_samples = base_samples
        .checked_add(16_000)
        .ok_or_else(|| "CohereV2Metal: max_samples overflows usize".to_string())?;
    let max_n_valid = max_samples / mel::HOP;
    let max_t_mel = max_n_valid
        .checked_add(1)
        .ok_or_else(|| "CohereV2Metal: max_t_mel overflows usize".to_string())?;
    let mut max_t_enc = max_t_mel;
    let mut sub_final_freq = spec.mels;
    for _ in 0..spec.sub_stages {
        max_t_enc = sub_len(max_t_enc);
        sub_final_freq = sub_len(sub_final_freq);
        if max_t_enc <= 1 && sub_final_freq <= 1 {
            break;
        }
    }
    if max_t_enc == 0 || sub_final_freq == 0 {
        return Err("CohereV2Metal: subsampling collapsed dimension to 0".into());
    }

    let t1 = sub_len(max_t_mel);
    let f1 = sub_len(spec.mels);
    let t2 = if spec.sub_stages >= 2 {
        sub_len(t1)
    } else {
        t1
    };
    let f2 = if spec.sub_stages >= 2 {
        sub_len(f1)
    } else {
        f1
    };
    let t3 = if spec.sub_stages >= 3 {
        sub_len(t2)
    } else {
        t2
    };
    let f3 = if spec.sub_stages >= 3 {
        sub_len(f2)
    } else {
        f2
    };

    let sub_tile_bytes = if spec.sub_stages >= 2 {
        checked_prod(
            &[SUB_TILE_ROWS * 2 + 1, f1, spec.sub_channels, 2],
            "sub_tile",
        )?
    } else {
        0
    };
    let sub0_full_bytes = if spec.sub_stages == 1 {
        checked_prod(&[t1, f1, spec.sub_channels, 2], "sub0")?
    } else {
        0
    };
    let sub1_bytes = if spec.sub_stages >= 2 {
        checked_prod(&[t2, f2, spec.sub_channels, 2], "sub1")?
    } else {
        0
    };
    let sub2_bytes = if spec.sub_stages >= 3 {
        checked_prod(&[t3, f3, spec.sub_channels, 2], "sub2")?
    } else {
        0
    };
    let sub_in = checked_prod(&[spec.sub_channels, sub_final_freq], "sub_in")?;
    let enc_3d = checked_prod(&[3, spec.enc_d], "3*enc_d")?;
    let qkv_stride = checked_prod(&[2, kvd], "2*kvd")?
        .checked_add(qd)
        .ok_or_else(|| "CohereV2Metal: `qkv_stride` overflows usize".to_string())?;
    let cache_stride = checked_prod(
        &[spec.dec_kv_heads, spec.max_length, spec.dec_hd, 2],
        "cache_stride",
    )?;
    let cross_stride = checked_prod(&[max_t_enc, 2, qd, 2], "cross_stride")?;
    let cross_kv_bytes = checked_prod(&[spec.dec_layers, cross_stride], "cross_kv")?;
    let cache_kv_bytes = checked_prod(&[spec.dec_layers, cache_stride], "cache_kv")?;
    let x_bytes = checked_prod(&[max_t_enc, spec.enc_d, 4], "x")?;
    let xn_bytes = checked_prod(&[max_t_enc, spec.enc_d, 2], "xn")?;
    let h_qkv_bytes = checked_prod(&[max_t_enc, spec.enc_ffn.max(enc_3d), 2], "h_qkv")?;
    let enc_proj_bytes = checked_prod(&[max_t_enc, spec.dec_d, 2], "enc_proj")?;

    // Worst-case Split-K partial buffer over M <= 450 (paired SK=4 up to M<=110, unpaired SK=4 up to M<=450).
    let sk_unpaired = checked_prod(&[4, max_t_enc.min(450), spec.enc_d, 4], "splitk_unpaired")?;
    let sk_paired = checked_prod(
        &[8, max_t_enc.min(110), spec.enc_ffn.max(spec.enc_d), 4],
        "splitk_paired",
    )?;
    let sk_qkv = checked_prod(&[4, max_t_enc.min(50), enc_3d, 4], "splitk_qkv")?;
    let splitk_bytes = sk_unpaired.max(sk_paired).max(sk_qkv);

    let _ = to_i32(max_samples, "max_samples")?;
    let _ = to_i32(max_t_mel, "max_t_mel")?;
    let _ = to_i32(max_t_enc, "max_t_enc")?;
    let _ = to_i32(enc_3d, "3*enc_d")?;
    let _ = to_i32(
        checked_prod(&[spec.dec_layers, 2, qd], "dec_layers*2*qd")?,
        "dec_layers*2*qd",
    )?;
    let _ = to_i32(qkv_stride, "qkv_stride")?;
    let _ = to_i32(spec.vocab, "vocab")?;
    let _ = to_i32(spec.max_length, "max_length")?;
    let _ = to_i32(spec.enc_ffn, "enc_ffn")?;
    let _ = to_i32(spec.dec_ffn, "dec_ffn")?;
    let _ = to_i32(checked_prod(&[2, spec.dec_ffn], "2*dec_ffn")?, "2*dec_ffn")?;
    let _ = to_i32(
        checked_prod(&[t1, f1], "sub_first_elems")?,
        "sub_first_elems",
    )?;
    let _ = to_i32(sub_in, "sub_in")?;
    let _ = to_i32(spec.conv_kernel, "conv_kernel")?;
    let _ = to_i32(spec.mels, "mels")?;
    let _ = to_i32(
        checked_prod(&[MAX_PROMPT_CHUNK, spec.dec_d], "prompt_chunk*dec_d")?,
        "prompt_chunk*dec_d",
    )?;
    let _ = to_i32(spec.eos, "eos")?;

    let pool_a_bytes = sub_tile_bytes
        .max(sub1_bytes)
        .max(cross_kv_bytes)
        .max(cache_kv_bytes)
        .max(splitk_bytes);
    let pool_b_bytes = sub1_bytes.max(sub2_bytes).max(x_bytes).max(cross_kv_bytes);
    let pool_c_bytes = sub0_full_bytes
        .max(if spec.sub_stages == 2 { sub1_bytes } else { 0 })
        .max(sub2_bytes)
        .max(h_qkv_bytes)
        .max(enc_proj_bytes)
        .max(cache_kv_bytes);

    Ok(ValidatedDims {
        max_samples,
        max_t_mel,
        max_t_enc,
        sub_final_freq,
        sub_in,
        qd,
        kvd,
        qkv_stride,
        cache_stride,
        audio_bytes: checked_prod(&[max_samples, 4], "audio")?,
        mel_bytes: checked_prod(&[max_t_mel, spec.mels, 4], "mel")?,
        mel_stats_bytes: checked_prod(&[spec.mels, 8], "mel_stats")?,
        pool_a_bytes,
        pool_b_bytes,
        pool_c_bytes,
        pool_d_bytes: xn_bytes,
        xd_bytes: checked_prod(&[MAX_PROMPT_CHUNK, spec.dec_d, 4], "xd")?,
        dqkv_bytes: checked_prod(&[MAX_PROMPT_CHUNK, qkv_stride, 2], "dqkv")?,
        dah_bytes: checked_prod(&[MAX_PROMPT_CHUNK, qd, 2], "dah")?,
        dq_bytes: checked_prod(&[MAX_PROMPT_CHUNK, qd, 2], "dq")?,
        dh_bytes: checked_prod(&[MAX_PROMPT_CHUNK, spec.dec_ffn, 2], "dh")?,
        tokens_bytes: checked_prod(&[spec.max_length, 4], "tokens")?,
    })
}

#[derive(Clone, Copy)]
struct LinearOff {
    w: usize,
    b: Option<usize>,
    /// Per-row `f32` scales when stored as native Metal 4 `int8` (`None` for `f16`).
    s: Option<usize>,
}

#[derive(Clone)]
struct SingleGemmOp {
    pipe: Pipe,
    tm: usize,
    tn: usize,
    sgs: usize,
}

#[derive(Clone)]
enum EncGemmOp {
    Single(SingleGemmOp),
    SplitK {
        split: Pipe,
        reduce: Pipe,
        tm: usize,
        tn: usize,
        sgs: usize,
        sk: usize,
        fallback: SingleGemmOp,
    },
}

/// Pre-resolved encoder GEMM across the 6 sequence-length tile buckets (zero per-call lookups).
struct EncGemmMat {
    lin: LinearOff,
    paired: bool,
    full_m5: bool,
    ops: [EncGemmOp; 6],
}

impl EncGemmMat {
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        gpu: &MetalGpu,
        lin: LinearOff,
        full_m5: bool,
        n: usize,
        k: usize,
        epi: Epi,
        mask_valid: bool,
        allow_splitk: bool,
    ) -> Result<Self, String> {
        let is_q8 = lin.s.is_some();
        let has_bias = lin.b.is_some();
        let paired = epi.paired();
        let samples: [i32; 6] = if full_m5 {
            [38, 61, 75, 93, 120, 400]
        } else {
            [38, 75, 138, 213, 400, 4600]
        };
        let ints = [(0usize, epi as i32)];
        let bools = [(1usize, has_bias), (5usize, mask_valid)];
        let n_i32 = n as i32;
        let k_i32 = k as i32;
        let profile = gpu.profile();

        let mut ops = Vec::with_capacity(6);
        for m in samples {
            let single = if gpu.has_metal4() {
                let (tm, tn, sgs, name) = pick_tile_m4(profile, is_q8, m, n_i32, k_i32, epi);
                match gpu.pipeline_m4(name, &ints, &bools) {
                    Ok(pipe) => SingleGemmOp { pipe, tm, tn, sgs },
                    Err(err) if !is_q8 => {
                        crate::log(&format!(
                            "Metal 4 kernel `{name}` failed ({err}); falling back to Metal 3"
                        ));
                        let (tm3, tn3, sgs3, m3_name) = pick_tile_m3(m, n_i32, paired);
                        SingleGemmOp {
                            pipe: gpu.pipeline(m3_name, &ints, &bools)?,
                            tm: tm3,
                            tn: tn3,
                            sgs: sgs3,
                        }
                    }
                    Err(err) => return Err(err),
                }
            } else {
                let (tm, tn, sgs, name) = pick_tile_m3(m, n_i32, paired);
                SingleGemmOp {
                    pipe: gpu.pipeline(name, &ints, &bools)?,
                    tm,
                    tn,
                    sgs,
                }
            };

            let op = if allow_splitk && gpu.has_metal4() && !mask_valid {
                if let Some((tm, tn, sgs, sk, split_name, reduce_name)) =
                    pick_splitk_m4(profile, is_q8, m, n_i32, k_i32, epi)
                {
                    let reduce_bools = [(1usize, has_bias), (5usize, mask_valid), (8usize, is_q8)];
                    match (
                        gpu.pipeline_m4(split_name, &ints, &[]),
                        gpu.pipeline_m4(reduce_name, &ints, &reduce_bools),
                    ) {
                        (Ok(split), Ok(reduce)) => EncGemmOp::SplitK {
                            split,
                            reduce,
                            tm,
                            tn,
                            sgs,
                            sk,
                            fallback: single,
                        },
                        _ => EncGemmOp::Single(single),
                    }
                } else {
                    EncGemmOp::Single(single)
                }
            } else {
                EncGemmOp::Single(single)
            };
            ops.push(op);
        }
        let ops: [EncGemmOp; 6] = ops.try_into().ok().expect("6 tile buckets");
        Ok(Self {
            lin,
            paired,
            full_m5,
            ops,
        })
    }

    fn pick(&self, m: usize) -> &EncGemmOp {
        let idx = if self.full_m5 {
            if m <= 48 {
                0
            } else if m <= 64 {
                1
            } else if m <= 80 {
                2
            } else if m <= 96 {
                3
            } else if m <= 128 {
                4
            } else {
                5
            }
        } else if m <= 50 {
            0
        } else if m <= 110 {
            1
        } else if m <= 190 {
            2
        } else if m <= 250 {
            3
        } else if m <= 2000 {
            4
        } else {
            5
        };
        &self.ops[idx]
    }
}

struct SubStageOff {
    dw_w: usize,
    dw_b: usize,
    pw: EncGemmMat,
    pw_masked: EncGemmMat,
}

struct EncLayerOff {
    norm_ff1: usize,
    ff1_gu: LinearOff,
    ff1_down: LinearOff,
    norm_attn: usize,
    attn_qkv: LinearOff,
    attn_qn: usize,
    attn_kn: usize,
    attn_out: LinearOff,
    norm_conv: usize,
    conv_pw1: LinearOff,
    conv_dw_w: usize,
    conv_dw_b: usize,
    conv_pw2: LinearOff,
    norm_ff2: usize,
    ff2_gu: LinearOff,
    ff2_down: LinearOff,
}

struct EncLayer {
    norm_ff1: usize,
    ff1_gu: EncGemmMat,
    ff1_down: EncGemmMat,
    norm_attn: usize,
    attn_qkv: EncGemmMat,
    attn_qn: usize,
    attn_kn: usize,
    attn_out: EncGemmMat,
    norm_conv: usize,
    conv_pw1: EncGemmMat,
    conv_dw_w: usize,
    conv_dw_b: usize,
    conv_pw2: EncGemmMat,
    norm_ff2: usize,
    ff2_gu: EncGemmMat,
    ff2_down: EncGemmMat,
}

struct DecMat {
    q: usize,
    s: usize,
    bias: Option<usize>,
    is_q4: bool,
    per_tg_one: usize,
    threads_one: usize,
    tg_bytes: usize,
    pipe_one: Pipe,
    per_tg_multi: usize,
    threads_multi: usize,
    pipe_multi: Pipe,
}

struct DecLayerOff {
    norm_self: usize,
    self_qkv: DecMat,
    self_qn: usize,
    self_kn: usize,
    self_out: DecMat,
    norm_cross: usize,
    cross_q: DecMat,
    cross_qn: usize,
    cross_out: DecMat,
    norm_ff: usize,
    ff_gu: DecMat,
    ff_down: DecMat,
    cache_off: usize,
}

/// Scratch memory with 4 private aliased encoder/decoder pools (`pool_a..d`):
/// - `pool_a`: subsampler tile / sub1p / Split-K partials / raw cross-KV GEMM / decoder `cache_k`
/// - `pool_b`: sub1 / sub2 / residual `x` / transposed `cross_kv` (stays read-only during decode)
/// - `pool_c`: sub2p / `h` / `qkv` / `g` / optional `enc_proj` / decoder `cache_v`
/// - `pool_d`: `xn` / `ah` / `g2` / `enc`
struct Workspace {
    max_samples: usize,
    max_t_mel: usize,
    max_t_enc: usize,
    audio: MetalBuf,
    mel: MetalBuf,
    mel_stats: MetalBuf,
    pool_a: MetalBuf,
    pool_b: MetalBuf,
    pool_c: MetalBuf,
    pool_d: MetalBuf,
    xd: MetalBuf,
    dqkv: MetalBuf,
    dah: MetalBuf,
    dq: MetalBuf,
    dh: MetalBuf,
    logits: MetalBuf,
    tokens: MetalBuf,
    state: MetalBuf,
    indirect_args: MetalBuf,
}

struct Pipes {
    mel_frames: Pipe,
    mel_stats: Pipe,
    sub_conv0: Pipe,
    sub_dw: Pipe,
    rmsnorm: Pipe,
    enc_norm_rope: Pipe,
    attn_enc: Pipe,
    dwconv_silu: Pipe,
    cross_kv_norm_transpose: Pipe,
    dec_embed: Pipe,
    dec_prep: Pipe,
    dec_self_attn: Pipe,
    dec_self_attn_one: Pipe,
    dec_cross_attn: Pipe,
    dec_next: Pipe,
}

#[derive(Clone, Copy)]
enum DecRole {
    Qkv,
    SelfOut,
    CrossQ,
    CrossOut,
    GateUp,
    Down,
    Head,
}

#[derive(Clone, Copy)]
enum DecPref {
    /// Native `Q4_0`/`Q8_0` for pre-quantized GGUFs; 4-bit affine for float checkpoints.
    Auto4Bit,
    /// Force 4-bit affine on float and `Q8_0` checkpoints (native `Q4_0` kept as `Q4_0`).
    ForceQ4,
    /// Native `Q8_0` for `Q8_0` GGUFs; per-row `int8` for float/`Q4_0` checkpoints.
    ForceQ8,
}

enum RawDecSource {
    Q4_0 { qs: Vec<u8>, scales: Vec<u16> },
    Q8_0 { codes: Vec<u8>, scales: Vec<u16> },
    F16 { bits: Vec<u16>, target: GemvFormat },
}

/// GPU-resident Cohere Transcribe 2 / 2 Nano Metal engine.
pub(crate) struct CohereV2Metal {
    gpu: &'static MetalGpu,
    spec: Spec,
    enc_q8: bool,
    rmsnorm_tpg: usize,
    uniform_dec_grids: bool,
    weights: MetalBuf,
    packed_dec: MetalBuf,
    mel_window: usize,
    mel_tw: usize,
    mel_filters: usize,
    mel_bin_range: usize,
    enc_cos_sin: usize,
    dec_cos_sin: usize,
    sub_conv0_w: usize,
    sub_conv0_b: usize,
    sub_stages: Vec<SubStageOff>,
    sub_out: EncGemmMat,
    sub_final_freq: usize,
    enc_layers: Vec<EncLayer>,
    enc_final_norm: usize,
    /// `None` when `enc_dec_proj` was algebraically folded into `cross_kv_all`.
    enc_dec_proj: Option<EncGemmMat>,
    cross_kv_all: EncGemmMat,
    cross_kn_all: usize,
    embed_f16: usize,
    dec_layers: Vec<DecLayerOff>,
    dec_final_norm: usize,
    head: DecMat,
    pipes: Pipes,
    work: Mutex<Workspace>,
}

impl fmt::Debug for CohereV2Metal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CohereV2Metal")
            .field("enc_layers", &self.spec.enc_layers)
            .field("enc_d", &self.spec.enc_d)
            .field("dec_layers", &self.spec.dec_layers)
            .field("dec_d", &self.spec.dec_d)
            .field("metal4", &self.gpu.has_metal4())
            .field("enc_q8", &self.enc_q8)
            .field("folded_bridge", &self.enc_dec_proj.is_none())
            .finish()
    }
}

fn sub_len(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        (n - 1) / 2 + 1
    }
}

fn qk_norm_kernel(hd: usize) -> Result<&'static str, String> {
    match hd {
        64 => Ok("qk_norm_rope64"),
        96 => Ok("qk_norm_rope96"),
        128 => Ok("qk_norm_rope128"),
        160 => Ok("qk_norm_rope160"),
        other => Err(format!(
            "Metal qk_norm_rope does not support head_dim {other}"
        )),
    }
}

fn attn_enc_kernel(hd: usize) -> Result<&'static str, String> {
    match hd {
        64 => Ok("attn_enc64"),
        96 => Ok("attn_enc96"),
        128 => Ok("attn_enc128"),
        160 => Ok("attn_enc160"),
        other => Err(format!("Metal attn_enc does not support head_dim {other}")),
    }
}

fn cross_kv_kernel(hd: usize) -> Result<&'static str, String> {
    match hd {
        64 => Ok("cross_kv_norm_transpose64"),
        96 => Ok("cross_kv_norm_transpose96"),
        128 => Ok("cross_kv_norm_transpose128"),
        160 => Ok("cross_kv_norm_transpose160"),
        other => Err(format!(
            "Metal cross_kv_norm_transpose does not support head_dim {other}"
        )),
    }
}

fn dec_attn_kernels(
    hd: usize,
) -> Result<(&'static str, &'static str, &'static str, &'static str), String> {
    match hd {
        64 => Ok((
            "dec_prep64",
            "dec_self_attn64",
            "dec_self_attn_one64",
            "dec_cross_attn64",
        )),
        96 => Ok((
            "dec_prep96",
            "dec_self_attn96",
            "dec_self_attn_one96",
            "dec_cross_attn96",
        )),
        128 => Ok((
            "dec_prep128",
            "dec_self_attn128",
            "dec_self_attn_one128",
            "dec_cross_attn128",
        )),
        160 => Ok((
            "dec_prep160",
            "dec_self_attn160",
            "dec_self_attn_one160",
            "dec_cross_attn160",
        )),
        other => Err(format!(
            "Metal decoder attention does not support head_dim {other}"
        )),
    }
}

fn reserve_bias(
    t: &Tensors,
    arena: &mut ArenaBuilder,
    parts: &[(&str, usize)],
) -> Result<Option<usize>, String> {
    let mut any = false;
    let mut total = 0usize;
    for &(name, rows) in parts {
        if t.has(&format!("{name}.bias")) {
            any = true;
        }
        total = total
            .checked_add(rows)
            .ok_or_else(|| "CohereV2Metal: bias rows overflow".to_string())?;
    }
    if !any {
        return Ok(None);
    }
    let bytes = checked_prod(&[total, 4], "bias")?;
    Ok(Some(arena.reserve(bytes)?))
}

fn reserve_enc_stacked(
    t: &Tensors,
    arena: &mut ArenaBuilder,
    parts: &[(&str, usize)],
    cols: usize,
    enc_q8: bool,
) -> Result<LinearOff, String> {
    let mut total_rows = 0usize;
    for &(_, rows) in parts {
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| "CohereV2Metal: stacked rows overflow".to_string())?;
    }
    let elem_bytes = if enc_q8 { 1 } else { 2 };
    let w = arena.reserve(checked_prod(
        &[total_rows, cols, elem_bytes],
        "enc_stacked",
    )?)?;
    let s = if enc_q8 {
        Some(arena.reserve(checked_prod(&[total_rows, 4], "enc_q8_scales")?)?)
    } else {
        None
    };
    let b = reserve_bias(t, arena, parts)?;
    Ok(LinearOff { w, b, s })
}

fn write_slice(dst: &mut [u8], base: usize, off: usize, src: &[u8]) {
    let rel = off - base;
    dst[rel..rel + src.len()].copy_from_slice(src);
}

fn write_f32_slice(dst: &mut [u8], base: usize, off: usize, src: &[f32]) {
    write_slice(dst, base, off, bytemuck::cast_slice(src));
}

fn fill_tensor_f16_bytes(
    t: &Tensors,
    key: &str,
    count: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    let expect_bytes = checked_prod(&[count, 2], key)?;
    if dst.len() != expect_bytes {
        return Err(format!(
            "CohereV2Metal: `{key}` dst len {} != {expect_bytes}",
            dst.len()
        ));
    }
    if t.dtype_of(key) == Some("Q8_0") && count.is_multiple_of(32) {
        let raw = t.raw_bytes(key)?;
        let expect = (count / 32) * Q8_0_BYTES;
        if raw.len() != expect {
            return Err(format!(
                "tensor {key} has {} bytes, expected {expect}",
                raw.len()
            ));
        }
        for (blk, out_blk) in raw
            .as_chunks::<Q8_0_BYTES>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<64>().0)
        {
            let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for (i, &code) in blk[2..34].iter().enumerate() {
                let bits = f32_to_f16(scale * f32::from(code as i8));
                let [lo, hi] = bits.to_le_bytes();
                out_blk[i * 2] = lo;
                out_blk[i * 2 + 1] = hi;
            }
        }
        return Ok(());
    }
    let bits = t.f16_bits(key, count)?;
    dst.copy_from_slice(bytemuck::cast_slice(&bits));
    Ok(())
}

fn quantize_row_i8(src: &[f32], dst_q: &mut [u8]) -> f32 {
    let mut mx = 0.0f32;
    for &v in src {
        mx = mx.max(v.abs());
    }
    let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
    for (&v, out) in src.iter().zip(dst_q.iter_mut()) {
        let q = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        *out = q as u8;
    }
    mx / 127.0
}

fn fill_tensor_q8_row_bytes(
    t: &Tensors,
    key: &str,
    rows: usize,
    cols: usize,
    dst_q: &mut [u8],
    dst_s: &mut [u8],
) -> Result<(), String> {
    let count = checked_prod(&[rows, cols], key)?;
    if t.dtype_of(key) == Some("Q8_0") && cols.is_multiple_of(32) {
        let raw = t.raw_bytes(key)?;
        let expect = (count / 32) * Q8_0_BYTES;
        if raw.len() != expect {
            return Err(format!(
                "tensor {key} has {} bytes, expected {expect}",
                raw.len()
            ));
        }
        let blocks_per_row = cols / 32;
        let row_bytes = blocks_per_row * Q8_0_BYTES;
        let mut row_f32 = vec![0.0f32; cols];
        for r in 0..rows {
            let row_raw = &raw[r * row_bytes..(r + 1) * row_bytes];
            for (b, blk) in row_raw.as_chunks::<Q8_0_BYTES>().0.iter().enumerate() {
                let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let out = &mut row_f32[b * 32..(b + 1) * 32];
                for (i, &code) in blk[2..34].iter().enumerate() {
                    out[i] = scale * f32::from(code as i8);
                }
            }
            let sc = quantize_row_i8(&row_f32, &mut dst_q[r * cols..(r + 1) * cols]);
            dst_s[r * 4..(r + 1) * 4].copy_from_slice(&sc.to_le_bytes());
        }
        return Ok(());
    }
    let vals = t.f32_len(key, count)?;
    for r in 0..rows {
        let sc = quantize_row_i8(
            &vals[r * cols..(r + 1) * cols],
            &mut dst_q[r * cols..(r + 1) * cols],
        );
        dst_s[r * 4..(r + 1) * 4].copy_from_slice(&sc.to_le_bytes());
    }
    Ok(())
}

fn fill_enc_stacked(
    t: &Tensors,
    dst: &mut [u8],
    base: usize,
    lin: LinearOff,
    parts: &[(&str, usize)],
    cols: usize,
) -> Result<(), String> {
    if let Some(mut s_off) = lin.s {
        let mut w_off = lin.w;
        for &(name, rows) in parts {
            let q_len = checked_prod(&[rows, cols], name)?;
            let s_len = checked_prod(&[rows, 4], name)?;
            let w_rel = w_off - base;
            let s_rel = s_off - base;
            // `w` and `s` are disjoint aligned spans in `dst`.
            let (q_slice, s_slice) = if w_rel < s_rel {
                let (left, right) = dst.split_at_mut(s_rel);
                (&mut left[w_rel..w_rel + q_len], &mut right[..s_len])
            } else {
                let (left, right) = dst.split_at_mut(w_rel);
                (&mut right[..q_len], &mut left[s_rel..s_rel + s_len])
            };
            fill_tensor_q8_row_bytes(t, &format!("{name}.weight"), rows, cols, q_slice, s_slice)?;
            w_off += q_len;
            s_off += s_len;
        }
    } else {
        let mut w_off = lin.w;
        for &(name, rows) in parts {
            let count = checked_prod(&[rows, cols], name)?;
            let bytes_len = checked_prod(&[count, 2], name)?;
            let rel = w_off - base;
            fill_tensor_f16_bytes(
                t,
                &format!("{name}.weight"),
                count,
                &mut dst[rel..rel + bytes_len],
            )?;
            w_off += bytes_len;
        }
    }
    if let Some(mut b_off) = lin.b {
        for &(name, rows) in parts {
            let key = format!("{name}.bias");
            if t.has(&key) {
                let b = t.f32_len(&key, rows)?;
                let bytes: &[u8] = bytemuck::cast_slice(&b);
                write_slice(dst, base, b_off, bytes);
                b_off += bytes.len();
            } else {
                let bytes = rows * 4;
                let rel = b_off - base;
                dst[rel..rel + bytes].fill(0);
                b_off += bytes;
            }
        }
    }
    Ok(())
}

fn fill_enc_layer(
    t: &Tensors,
    spec: Spec,
    idx: usize,
    base: usize,
    off: &EncLayerOff,
    dst: &mut [u8],
) -> Result<(), String> {
    let p = format!("enc.blocks.{idx}");
    let (d, ff, hd, kc) = (spec.enc_d, spec.enc_ffn, spec.enc_hd, spec.conv_kernel);

    // Fold BatchNorm into depthwise conv weights and transpose [C][KS] -> [KS][C] for coalescing.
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
    let mut folded_w = vec![0.0f32; kc * d];
    let mut folded_b = vec![0.0f32; d];
    for c in 0..d {
        let sc = bn_w[c] / (bn_rv[c] + spec.conv_bn_eps).sqrt();
        folded_b[c] = bn_b[c] + (dw_b[c] - bn_rm[c]) * sc;
        for k in 0..kc {
            folded_w[k * d + c] = dw_w[c * kc + k] * sc;
        }
    }
    write_f32_slice(dst, base, off.conv_dw_w, &folded_w);
    write_f32_slice(dst, base, off.conv_dw_b, &folded_b);
    drop((dw_w, dw_b, bn_w, bn_b, bn_rm, bn_rv, folded_w, folded_b));

    write_f32_slice(
        dst,
        base,
        off.norm_ff1,
        &t.f32_len(&format!("{p}.norm_ff1.weight"), d)?,
    );
    fill_enc_stacked(
        t,
        dst,
        base,
        off.ff1_gu,
        &[
            (&format!("{p}.ff1.gate_proj"), ff),
            (&format!("{p}.ff1.up_proj"), ff),
        ],
        d,
    )?;
    fill_enc_stacked(
        t,
        dst,
        base,
        off.ff1_down,
        &[(&format!("{p}.ff1.down_proj"), d)],
        ff,
    )?;

    write_f32_slice(
        dst,
        base,
        off.norm_attn,
        &t.f32_len(&format!("{p}.norm_attn.weight"), d)?,
    );
    fill_enc_stacked(
        t,
        dst,
        base,
        off.attn_qkv,
        &[
            (&format!("{p}.attn.linear_q"), d),
            (&format!("{p}.attn.linear_k"), d),
            (&format!("{p}.attn.linear_v"), d),
        ],
        d,
    )?;
    write_f32_slice(
        dst,
        base,
        off.attn_qn,
        &t.f32_len(&format!("{p}.attn.q_norm.weight"), hd)?,
    );
    write_f32_slice(
        dst,
        base,
        off.attn_kn,
        &t.f32_len(&format!("{p}.attn.k_norm.weight"), hd)?,
    );
    fill_enc_stacked(
        t,
        dst,
        base,
        off.attn_out,
        &[(&format!("{p}.attn.linear_out"), d)],
        d,
    )?;

    write_f32_slice(
        dst,
        base,
        off.norm_conv,
        &t.f32_len(&format!("{p}.norm_conv.weight"), d)?,
    );
    fill_enc_stacked(
        t,
        dst,
        base,
        off.conv_pw1,
        &[(&format!("{p}.conv.pointwise1"), 2 * d)],
        d,
    )?;
    fill_enc_stacked(
        t,
        dst,
        base,
        off.conv_pw2,
        &[(&format!("{p}.conv.pointwise2"), d)],
        d,
    )?;

    write_f32_slice(
        dst,
        base,
        off.norm_ff2,
        &t.f32_len(&format!("{p}.norm_ff2.weight"), d)?,
    );
    fill_enc_stacked(
        t,
        dst,
        base,
        off.ff2_gu,
        &[
            (&format!("{p}.ff2.gate_proj"), ff),
            (&format!("{p}.ff2.up_proj"), ff),
        ],
        d,
    )?;
    fill_enc_stacked(
        t,
        dst,
        base,
        off.ff2_down,
        &[(&format!("{p}.ff2.down_proj"), d)],
        ff,
    )?;

    Ok(())
}

fn fill_encoder_layers_parallel(
    t: &Tensors,
    spec: Spec,
    weights_len: usize,
    enc_region: &mut [u8],
    enc_spans: &[(usize, usize)],
    enc_layers: &[EncLayerOff],
) -> Result<(), String> {
    struct EncLayerWork<'a> {
        idx: usize,
        base: usize,
        off: &'a EncLayerOff,
        dst: &'a mut [u8],
    }

    let mut work_items = Vec::with_capacity(enc_layers.len());
    let mut rest = enc_region;
    for (idx, (&(base, layer_len), off)) in enc_spans.iter().zip(enc_layers).enumerate() {
        let (head, tail) = rest.split_at_mut(layer_len);
        work_items.push(EncLayerWork {
            idx,
            base,
            off,
            dst: head,
        });
        rest = tail;
    }
    work_items.reverse();
    let queue = Mutex::new(work_items);
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    let cap = if cfg!(target_os = "ios") {
        2
    } else if weights_len >= (1usize << 30) {
        4
    } else {
        8
    };
    let workers = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(cap)
        .min(enc_layers.len())
        .max(1);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                if first_err.lock().is_some() {
                    break;
                }
                let Some(item) = queue.lock().pop() else {
                    break;
                };
                if let Err(err) = fill_enc_layer(t, spec, item.idx, item.base, item.off, item.dst) {
                    let mut guard = first_err.lock();
                    if guard.is_none() {
                        *guard = Some(err);
                    }
                    break;
                }
            });
        }
    });
    if let Some(err) = first_err.into_inner() {
        return Err(err);
    }
    Ok(())
}

fn load_bias(
    t: &Tensors,
    arena: &mut ArenaBuilder,
    parts: &[(&str, usize)],
) -> Result<Option<usize>, String> {
    let mut any = false;
    let mut total = 0usize;
    for &(_, rows) in parts {
        total = total
            .checked_add(rows)
            .ok_or_else(|| "CohereV2Metal: bias rows overflow".to_string())?;
    }
    let mut out = Vec::with_capacity(total);
    for &(name, rows) in parts {
        let key = format!("{name}.bias");
        if t.has(&key) {
            out.extend(t.f32_len(&key, rows)?);
            any = true;
        } else {
            out.extend(std::iter::repeat_n(0.0f32, rows));
        }
    }
    any.then(|| arena.push_f32(&out)).transpose()
}

fn load_f16_stacked(
    t: &Tensors,
    arena: &mut ArenaBuilder,
    parts: &[(&str, usize)],
    cols: usize,
) -> Result<LinearOff, String> {
    let mut total_rows = 0usize;
    for &(_, rows) in parts {
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| "CohereV2Metal: stacked rows overflow".to_string())?;
    }
    let total = total_rows
        .checked_mul(cols)
        .ok_or_else(|| format!("Metal weight {total_rows}x{cols} overflows"))?;
    let total_bytes = checked_prod(&[total, 2], "f16_stacked")?;
    let mut bytes = vec![0u8; total_bytes];
    let mut pos = 0usize;
    for &(name, rows) in parts {
        let count = checked_prod(&[rows, cols], name)?;
        let len = checked_prod(&[count, 2], name)?;
        fill_tensor_f16_bytes(
            t,
            &format!("{name}.weight"),
            count,
            &mut bytes[pos..pos + len],
        )?;
        pos += len;
    }
    let w = arena.push_owned(bytes)?;
    let b = load_bias(t, arena, parts)?;
    Ok(LinearOff { w, b, s: None })
}

fn transpose_conv3x3(src: &[f32], ch: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; 9 * ch];
    for c in 0..ch {
        for k in 0..9 {
            dst[k * ch + c] = src[c * 9 + k];
        }
    }
    dst
}

fn load_dec_source(
    t: &Tensors,
    parts: &[(&str, usize)],
    cols: usize,
    pref: DecPref,
) -> Result<RawDecSource, String> {
    let mut total_rows = 0usize;
    for &(_, rows) in parts {
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| "Metal decoder weight rows overflow".to_string())?;
    }
    let total = total_rows
        .checked_mul(cols)
        .ok_or_else(|| format!("Metal decoder weight {total_rows}x{cols} overflows"))?;
    let all_q4_0 = cols.is_multiple_of(32)
        && parts
            .iter()
            .all(|(name, _)| t.dtype_of(&format!("{name}.weight")) == Some("Q4_0"));
    let all_q8_0 = cols.is_multiple_of(32)
        && parts
            .iter()
            .all(|(name, _)| t.dtype_of(&format!("{name}.weight")) == Some("Q8_0"));

    if !matches!(pref, DecPref::ForceQ8) && all_q4_0 {
        let groups = total / 32;
        let mut qs = Vec::with_capacity(groups * 16);
        let mut scales = Vec::with_capacity(groups);
        for &(name, rows) in parts {
            let key = format!("{name}.weight");
            let raw = t.raw_bytes(&key)?;
            let expect = (rows * cols / 32) * Q4_0_BYTES;
            if raw.len() != expect {
                return Err(format!(
                    "tensor {key} has {} bytes, expected {expect}",
                    raw.len()
                ));
            }
            for blk in raw.as_chunks::<Q4_0_BYTES>().0 {
                scales.push(u16::from_le_bytes([blk[0], blk[1]]));
                qs.extend_from_slice(&blk[2..18]);
            }
        }
        return Ok(RawDecSource::Q4_0 { qs, scales });
    }
    if !matches!(pref, DecPref::ForceQ4) && all_q8_0 {
        let groups = total / 32;
        let mut codes = Vec::with_capacity(total);
        let mut scales = Vec::with_capacity(groups);
        for &(name, rows) in parts {
            let key = format!("{name}.weight");
            let raw = t.raw_bytes(&key)?;
            let expect = (rows * cols / 32) * Q8_0_BYTES;
            if raw.len() != expect {
                return Err(format!(
                    "tensor {key} has {} bytes, expected {expect}",
                    raw.len()
                ));
            }
            for blk in raw.as_chunks::<Q8_0_BYTES>().0 {
                scales.push(u16::from_le_bytes([blk[0], blk[1]]));
                codes.extend_from_slice(&blk[2..34]);
            }
        }
        return Ok(RawDecSource::Q8_0 { codes, scales });
    }
    let mut bits = Vec::with_capacity(total);
    for &(name, rows) in parts {
        bits.extend(t.f16_bits(&format!("{name}.weight"), rows * cols)?);
    }
    let target = match pref {
        DecPref::ForceQ8 => GemvFormat::Q8Row,
        DecPref::Auto4Bit | DecPref::ForceQ4 => GemvFormat::Q4Affine,
    };
    Ok(RawDecSource::F16 { bits, target })
}

fn dec_role_spec(role: DecRole) -> (Epi, bool) {
    match role {
        DecRole::Qkv | DecRole::CrossQ => (Epi::Store, true),
        DecRole::SelfOut | DecRole::CrossOut | DecRole::Down => (Epi::Residual, false),
        DecRole::GateUp => (Epi::SwiGlu, true),
        DecRole::Head => (Epi::Argmax, true),
    }
}

/// Per-role 4-bit GEMV launch parameters: `(lanes, rows_per_sub, threads, tg_cache)`.
fn q4_role_choice(role: DecRole) -> (usize, usize, usize, bool) {
    match role {
        DecRole::Qkv => (8, 1, 128, true),
        DecRole::SelfOut => (32, 1, 64, false),
        DecRole::CrossQ => (32, 1, 256, true),
        DecRole::CrossOut => (16, 1, 256, false),
        DecRole::GateUp => (32, 1, 256, true),
        DecRole::Down => (32, 1, 256, false),
        DecRole::Head => (32, 2, 256, true),
    }
}

fn gemv_kernel_name(fmt: GemvFormat, lanes: usize, rows: usize) -> &'static str {
    match (fmt, lanes, rows) {
        (GemvFormat::Q4Affine, 32, 2) => "gemv_q4_affine_r2",
        (GemvFormat::Q4Affine, 16, _) => "gemv_q4_affine_l16_r1",
        (GemvFormat::Q4Affine, 8, _) => "gemv_q4_affine_l8_r1",
        (GemvFormat::Q4Affine, _, _) => "gemv_q4_affine_r1",
        (GemvFormat::Q4_0, 32, 2) => "gemv_q4_0_r2",
        (GemvFormat::Q4_0, 16, _) => "gemv_q4_0_l16_r1",
        (GemvFormat::Q4_0, 8, _) => "gemv_q4_0_l8_r1",
        (GemvFormat::Q4_0, _, _) => "gemv_q4_0_r1",
        (GemvFormat::Q8_0, _, 2) => "gemv_q8_0_r2",
        (GemvFormat::Q8_0, _, _) => "gemv_q8_0_r4",
        (GemvFormat::Q8Row, _, 2) => "gemv_q8_row_r2",
        (GemvFormat::Q8Row, _, _) => "gemv_q8_row_r4",
    }
}

fn gemv_multi_kernel_name(fmt: GemvFormat) -> &'static str {
    match fmt {
        GemvFormat::Q4Affine => "gemv_q4_affine_r1_rows",
        GemvFormat::Q4_0 => "gemv_q4_0_r1_rows",
        GemvFormat::Q8_0 => "gemv_q8_0_r1_rows",
        GemvFormat::Q8Row => "gemv_q8_row_r1_rows",
    }
}

/// Computes packed `(cos, sin)` tables matching `crate::layers::Rotary::halves` in `f32`.
fn rope_tables_packed(positions: usize, head_dim: usize, theta: f32) -> Vec<[f32; 2]> {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| theta.powf(-((2 * i) as f32) / head_dim as f32))
        .collect();
    let mut out = vec![[0.0f32; 2]; positions * half];
    for p in 0..positions {
        let pos = p as f32;
        for i in 0..half {
            let (s, c) = (pos * inv_freq[i]).sin_cos();
            out[p * half + i] = [c, s];
        }
    }
    out
}

/// Folds `W_cross [out, dec_d] @ W_bridge [dec_d, enc_d] -> [out, enc_d]` as `f16` bits.
fn fold_projection(
    w_cross: &[f32],
    w_bridge: &[f32],
    out: usize,
    dec_d: usize,
    enc_d: usize,
) -> Vec<u16> {
    let mut bridge_t = vec![0.0f32; enc_d * dec_d];
    for r in 0..dec_d {
        let row = &w_bridge[r * enc_d..(r + 1) * enc_d];
        for c in 0..enc_d {
            bridge_t[c * dec_d + r] = row[c];
        }
    }
    let prod = fgemm::matmul_then(w_cross, out, dec_d, &bridge_t, enc_d, None, false);
    prod.iter().copied().map(f32_to_f16).collect()
}

struct PendingQuant {
    src_off: usize,
    q_off: usize,
    s_off: usize,
    rows: usize,
    cols: usize,
    fmt: GemvFormat,
}

#[allow(clippy::too_many_arguments)]
fn register_dec_mat(
    gpu: &MetalGpu,
    dec_arena: &mut ArenaBuilder,
    stage_f16: &mut ArenaBuilder,
    pending: &mut Vec<PendingQuant>,
    src: RawDecSource,
    rows: usize,
    cols: usize,
    role: DecRole,
    bias: Option<usize>,
) -> Result<DecMat, String> {
    let total = checked_prod(&[rows, cols], "dec_mat")?;
    let (fmt, q_off, s_off) = match src {
        RawDecSource::Q4_0 { qs, scales } => (
            GemvFormat::Q4_0,
            dec_arena.push_owned(qs)?,
            dec_arena.push_f16(&scales)?,
        ),
        RawDecSource::Q8_0 { codes, scales } => (
            GemvFormat::Q8_0,
            dec_arena.push_owned(codes)?,
            dec_arena.push_f16(&scales)?,
        ),
        RawDecSource::F16 { bits, target } => {
            let src_off = stage_f16.push_f16(&bits)?;
            drop(bits);
            let (q_len, s_len) = match target {
                GemvFormat::Q4Affine => {
                    let g = total / 32;
                    (total / 2, checked_prod(&[g, 4], "q4_scales")?)
                }
                GemvFormat::Q8Row => (total, checked_prod(&[rows, 4], "q8_scales")?),
                _ => unreachable!(),
            };
            let q_off = dec_arena.reserve(q_len)?;
            let s_off = dec_arena.reserve(s_len)?;
            pending.push(PendingQuant {
                src_off,
                q_off,
                s_off,
                rows,
                cols,
                fmt: target,
            });
            (target, q_off, s_off)
        }
    };
    let (epi, norm) = dec_role_spec(role);
    let skip_inv = matches!(role, DecRole::Head) && bias.is_none();
    let is_q4 = fmt.is_4bit();
    if is_q4 {
        let (lanes, r, threads, want_tg) = q4_role_choice(role);
        let g = cols / 32;
        let tg_need = (17 * g + 24) * 4;
        let tg_cache = want_tg && tg_need <= 24_576;
        let tg_bytes = if tg_cache { tg_need } else { 16 };
        let ints = [(0usize, epi as i32), (8usize, g as i32)];
        let bools_one = [
            (1usize, bias.is_some()),
            (2usize, true),
            (4usize, norm),
            (6usize, tg_cache),
            (7usize, skip_inv),
        ];
        let pipe_one = gpu.pipeline(gemv_kernel_name(fmt, lanes, r), &ints, &bools_one)?;
        let pipe_multi = if matches!(role, DecRole::Head) {
            pipe_one.clone()
        } else {
            let bools_multi = [
                (1usize, bias.is_some()),
                (2usize, true),
                (4usize, norm),
                (6usize, false),
                (7usize, false),
            ];
            gpu.pipeline(gemv_multi_kernel_name(fmt), &ints, &bools_multi)?
        };
        let per_tg_one = (threads / 32) * (32 / lanes) * r;
        Ok(DecMat {
            q: q_off,
            s: s_off,
            bias,
            is_q4: true,
            per_tg_one,
            threads_one: threads,
            tg_bytes,
            pipe_one,
            per_tg_multi: 8,
            threads_multi: 256,
            pipe_multi,
        })
    } else {
        let r = if matches!(role, DecRole::GateUp) {
            2
        } else {
            4
        };
        let ints = [(0usize, epi as i32)];
        let bools_one = [
            (1usize, bias.is_some()),
            (2usize, true),
            (4usize, norm),
            (7usize, skip_inv),
        ];
        let pipe_one = gpu.pipeline(gemv_kernel_name(fmt, 32, r), &ints, &bools_one)?;
        let pipe_multi = if matches!(role, DecRole::Head) {
            pipe_one.clone()
        } else {
            let bools_multi = [
                (1usize, bias.is_some()),
                (2usize, true),
                (4usize, norm),
                (7usize, false),
            ];
            gpu.pipeline(gemv_multi_kernel_name(fmt), &ints, &bools_multi)?
        };
        Ok(DecMat {
            q: q_off,
            s: s_off,
            bias,
            is_q4: false,
            per_tg_one: 8 * r,
            threads_one: 256,
            tg_bytes: 0,
            pipe_one,
            per_tg_multi: 8,
            threads_multi: 256,
            pipe_multi,
        })
    }
}

impl CohereV2Metal {
    pub(crate) fn load(t: &Tensors, frontend: &MelFrontend, spec: Spec) -> Result<Self, String> {
        let dims = validate_spec(spec)?;
        let gpu = MetalGpu::get()?;
        let enc_nr_name = qk_norm_kernel(spec.enc_hd)?;
        let attn_enc_name = attn_enc_kernel(spec.enc_hd)?;
        let cross_kv_name = cross_kv_kernel(spec.dec_hd)?;
        let (prep_name, self_name, self_one_name, cross_name) = dec_attn_kernels(spec.dec_hd)?;
        let (rmsnorm_name, rmsnorm_tpg) = match spec.enc_d {
            768 => ("rmsnorm_rows", 64),
            1280 => ("rmsnorm_rows1280", 64),
            _ => ("rmsnorm_rows", 256),
        };
        let full_m5 = spec.enc_d == 1280 && gpu.profile() == GpuProfile::Apple10Compact;

        let enc_q8 = if !gpu.has_metal4() {
            false
        } else {
            let env = std::env::var("TRIT_METAL_ENCODER")
                .ok()
                .map(|s| s.trim().to_ascii_lowercase());
            match env.as_deref() {
                Some("f16" | "fp16") => false,
                _ => gpu
                    .pipeline_m4(
                        "gemm_m4_q8_32x32_4",
                        &[(0usize, Epi::Store as i32)],
                        &[(1usize, false), (5usize, false)],
                    )
                    .is_ok(),
            }
        };
        let dec_pref = match std::env::var("TRIT_METAL_DECODER")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("q8" | "int8") => DecPref::ForceQ8,
            Some("q4" | "int4") => DecPref::ForceQ4,
            _ => DecPref::Auto4Bit,
        };

        let mut arena = ArenaBuilder::default();

        // 1. 512-point real FFT tables + sparse mel filter ranges matching `MelFrontend`.
        let mel_window = {
            let full = frontend.hann_window();
            let left = (mel::N_FFT - mel::WIN_LENGTH) / 2;
            let win: Vec<f32> = full[left..left + mel::WIN_LENGTH]
                .iter()
                .map(|&v| v as f32)
                .collect();
            arena.push_f32(&win)?
        };
        let mel_tw = {
            let half = mel::N_FFT / 2;
            let mut tw = vec![[0.0f32; 2]; half];
            for (k, slot) in tw.iter_mut().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (k as f64) / mel::N_FFT as f64;
                *slot = [a.cos() as f32, a.sin() as f32];
            }
            arena.push_bytes(bytemuck::cast_slice(&tw))?
        };
        let (mel_filters, mel_bin_range) = {
            let dense_filters = frontend.dense_filters();
            let nb = mel::N_FFT / 2 + 1;
            let mut ranges = vec![[0i32; 2]; spec.mels];
            for (b, slot) in ranges.iter_mut().enumerate() {
                let row = &dense_filters[b * nb..(b + 1) * nb];
                let mut lo = nb;
                let mut hi = 0usize;
                for (k, &v) in row.iter().enumerate() {
                    if v != 0.0 {
                        lo = lo.min(k);
                        hi = k + 1;
                    }
                }
                *slot = if lo < hi {
                    [lo as i32, hi as i32]
                } else {
                    [0, 0]
                };
            }
            (
                arena.push_f32(&dense_filters)?,
                arena.push_bytes(bytemuck::cast_slice(&ranges))?,
            )
        };

        // 2. Packed (cos, sin) rotary tables.
        let enc_cos_sin = arena.push_bytes(bytemuck::cast_slice(&rope_tables_packed(
            dims.max_t_enc + 8,
            spec.enc_hd,
            spec.enc_rope_theta,
        )))?;
        let dec_cos_sin = arena.push_bytes(bytemuck::cast_slice(&rope_tables_packed(
            spec.max_length + 8,
            spec.dec_hd,
            spec.dec_rope_theta,
        )))?;

        // 3. Subsampler (coalesced [9][ch] conv weights, fp16 pointwise + reordered sub.out).
        let ch = spec.sub_channels;
        let conv_w_len = checked_prod(&[ch, 9], "sub_conv_w")?;
        let sub_conv0_w = arena.push_f32(&transpose_conv3x3(
            &t.f32_len("enc.pre_encode.conv.0.weight", conv_w_len)?,
            ch,
        ))?;
        let sub_conv0_b = arena.push_f32(&t.f32_len("enc.pre_encode.conv.0.bias", ch)?)?;
        let mut sub_stages = Vec::with_capacity((spec.sub_stages - 1).min(32));
        for s in 0..spec.sub_stages - 1 {
            let idw = 3 * (s + 1) - 1;
            let ipw = 3 * (s + 1);
            let dw_w = arena.push_f32(&transpose_conv3x3(
                &t.f32_len(&format!("enc.pre_encode.conv.{idw}.weight"), conv_w_len)?,
                ch,
            ))?;
            let dw_b =
                arena.push_f32(&t.f32_len(&format!("enc.pre_encode.conv.{idw}.bias"), ch)?)?;
            let pw_lin = load_f16_stacked(
                t,
                &mut arena,
                &[(&format!("enc.pre_encode.conv.{ipw}"), ch)],
                ch,
            )?;
            let pw = EncGemmMat::resolve(gpu, pw_lin, full_m5, ch, ch, Epi::Silu, false, false)?;
            let pw_masked =
                EncGemmMat::resolve(gpu, pw_lin, full_m5, ch, ch, Epi::Silu, true, false)?;
            sub_stages.push(SubStageOff {
                dw_w,
                dw_b,
                pw,
                pw_masked,
            });
        }
        let sub_final_freq = dims.sub_final_freq;
        let sub_in = dims.sub_in;
        let sub_out_elems = checked_prod(&[spec.enc_d, sub_in], "enc.pre_encode.out")?;
        let sub_out_w = {
            let raw_sub_out = t.f16_bits("enc.pre_encode.out.weight", sub_out_elems)?;
            let mut reordered = vec![0u16; sub_out_elems];
            for r in 0..spec.enc_d {
                let src = &raw_sub_out[r * sub_in..(r + 1) * sub_in];
                let dst = &mut reordered[r * sub_in..(r + 1) * sub_in];
                for f in 0..sub_final_freq {
                    for c in 0..ch {
                        dst[f * ch + c] = src[c * sub_final_freq + f];
                    }
                }
            }
            drop(raw_sub_out);
            arena.push_f16(&reordered)?
        };
        let sub_out_lin = LinearOff {
            w: sub_out_w,
            b: load_bias(t, &mut arena, &[("enc.pre_encode.out", spec.enc_d)])?,
            s: None,
        };
        let sub_out = EncGemmMat::resolve(
            gpu,
            sub_out_lin,
            full_m5,
            spec.enc_d,
            sub_in,
            Epi::Float,
            false,
            true,
        )?;

        // 4. Reserve encoder layer spans in `arena` (filled in parallel straight into `weights`).
        let (d, ff, hd, kc) = (spec.enc_d, spec.enc_ffn, spec.enc_hd, spec.conv_kernel);
        let norm_d_bytes = checked_prod(&[d, 4], "enc_norm_d")?;
        let norm_hd_bytes = checked_prod(&[hd, 4], "enc_norm_hd")?;
        let dw_w_bytes = checked_prod(&[d, kc, 4], "enc_dw_w")?;
        let enc_region_start = arena.reserve(0)?;
        let mut enc_spans = Vec::with_capacity(spec.enc_layers);
        let mut enc_layer_offs = Vec::with_capacity(spec.enc_layers);
        for i in 0..spec.enc_layers {
            let p = format!("enc.blocks.{i}");
            let base = arena.reserve(0)?;
            let layer = EncLayerOff {
                norm_ff1: arena.reserve(norm_d_bytes)?,
                ff1_gu: reserve_enc_stacked(
                    t,
                    &mut arena,
                    &[
                        (&format!("{p}.ff1.gate_proj"), ff),
                        (&format!("{p}.ff1.up_proj"), ff),
                    ],
                    d,
                    enc_q8,
                )?,
                ff1_down: reserve_enc_stacked(
                    t,
                    &mut arena,
                    &[(&format!("{p}.ff1.down_proj"), d)],
                    ff,
                    enc_q8,
                )?,
                norm_attn: arena.reserve(norm_d_bytes)?,
                attn_qkv: reserve_enc_stacked(
                    t,
                    &mut arena,
                    &[
                        (&format!("{p}.attn.linear_q"), d),
                        (&format!("{p}.attn.linear_k"), d),
                        (&format!("{p}.attn.linear_v"), d),
                    ],
                    d,
                    enc_q8,
                )?,
                attn_qn: arena.reserve(norm_hd_bytes)?,
                attn_kn: arena.reserve(norm_hd_bytes)?,
                attn_out: reserve_enc_stacked(
                    t,
                    &mut arena,
                    &[(&format!("{p}.attn.linear_out"), d)],
                    d,
                    enc_q8,
                )?,
                norm_conv: arena.reserve(norm_d_bytes)?,
                conv_pw1: reserve_enc_stacked(
                    t,
                    &mut arena,
                    &[(&format!("{p}.conv.pointwise1"), 2 * d)],
                    d,
                    enc_q8,
                )?,
                conv_dw_w: arena.reserve(dw_w_bytes)?,
                conv_dw_b: arena.reserve(norm_d_bytes)?,
                conv_pw2: reserve_enc_stacked(
                    t,
                    &mut arena,
                    &[(&format!("{p}.conv.pointwise2"), d)],
                    d,
                    enc_q8,
                )?,
                norm_ff2: arena.reserve(norm_d_bytes)?,
                ff2_gu: reserve_enc_stacked(
                    t,
                    &mut arena,
                    &[
                        (&format!("{p}.ff2.gate_proj"), ff),
                        (&format!("{p}.ff2.up_proj"), ff),
                    ],
                    d,
                    enc_q8,
                )?,
                ff2_down: reserve_enc_stacked(
                    t,
                    &mut arena,
                    &[(&format!("{p}.ff2.down_proj"), d)],
                    ff,
                    enc_q8,
                )?,
            };
            let end = arena.reserve(0)?;
            enc_spans.push((base, end - base));
            enc_layer_offs.push(layer);
        }
        let enc_region_end = arena.reserve(0)?;
        let enc_final_norm = arena.push_f32(&t.f32_len("enc.final_norm.weight", d)?)?;

        let mut enc_layers = Vec::with_capacity(spec.enc_layers);
        for off in &enc_layer_offs {
            enc_layers.push(EncLayer {
                norm_ff1: off.norm_ff1,
                ff1_gu: EncGemmMat::resolve(
                    gpu,
                    off.ff1_gu,
                    full_m5,
                    ff,
                    d,
                    Epi::SwiGlu,
                    false,
                    true,
                )?,
                ff1_down: EncGemmMat::resolve(
                    gpu,
                    off.ff1_down,
                    full_m5,
                    d,
                    ff,
                    Epi::Residual,
                    false,
                    true,
                )?,
                norm_attn: off.norm_attn,
                attn_qkv: EncGemmMat::resolve(
                    gpu,
                    off.attn_qkv,
                    full_m5,
                    3 * d,
                    d,
                    Epi::Store,
                    false,
                    true,
                )?,
                attn_qn: off.attn_qn,
                attn_kn: off.attn_kn,
                attn_out: EncGemmMat::resolve(
                    gpu,
                    off.attn_out,
                    full_m5,
                    d,
                    d,
                    Epi::Residual,
                    false,
                    true,
                )?,
                norm_conv: off.norm_conv,
                conv_pw1: EncGemmMat::resolve(
                    gpu,
                    off.conv_pw1,
                    full_m5,
                    d,
                    d,
                    Epi::Glu,
                    false,
                    true,
                )?,
                conv_dw_w: off.conv_dw_w,
                conv_dw_b: off.conv_dw_b,
                conv_pw2: EncGemmMat::resolve(
                    gpu,
                    off.conv_pw2,
                    full_m5,
                    d,
                    d,
                    Epi::Residual,
                    false,
                    true,
                )?,
                norm_ff2: off.norm_ff2,
                ff2_gu: EncGemmMat::resolve(
                    gpu,
                    off.ff2_gu,
                    full_m5,
                    ff,
                    d,
                    Epi::SwiGlu,
                    false,
                    true,
                )?,
                ff2_down: EncGemmMat::resolve(
                    gpu,
                    off.ff2_down,
                    full_m5,
                    d,
                    ff,
                    Epi::Residual,
                    false,
                    true,
                )?,
            });
        }

        // 5. Fold `enc_dec_proj` into merged cross-attention K/V when unbiased.
        let can_fold_bridge = !t.has("enc_dec_proj.bias")
            && (0..spec.dec_layers).all(|i| {
                !t.has(&format!("dec.blocks.{i}.cross_attn.k.bias"))
                    && !t.has(&format!("dec.blocks.{i}.cross_attn.v.bias"))
            });
        let (bridge_f32, enc_dec_proj) = if can_fold_bridge {
            let bridge_elems = checked_prod(&[spec.dec_d, d], "enc_dec_proj")?;
            (Some(t.f32_len("enc_dec_proj.weight", bridge_elems)?), None)
        } else {
            let lin = load_f16_stacked(t, &mut arena, &[("enc_dec_proj", spec.dec_d)], d)?;
            let mat =
                EncGemmMat::resolve(gpu, lin, full_m5, spec.dec_d, d, Epi::Store, false, false)?;
            (None, Some(mat))
        };

        // 6. Decoder layers, merged cross-KV & cross-KN, embedding, and packed quantized decoder arena.
        let dec_final_norm = arena.push_f32(&t.f32_len("dec.final_norm.weight", spec.dec_d)?)?;

        let mut dec_arena = ArenaBuilder::default();
        let mut stage_f16 = ArenaBuilder::default();
        let mut pending: Vec<PendingQuant> = Vec::new();

        let (dd, dff, dhd) = (spec.dec_d, spec.dec_ffn, spec.dec_hd);
        let qd = dims.qd;
        let kvd = dims.kvd;
        let cross_kv_elems = checked_prod(&[qd, dd], "cross_attn.kv")?;
        let cross_in_k = if can_fold_bridge { d } else { dd };
        let mut cross_kn_stacked =
            Vec::with_capacity(checked_prod(&[spec.dec_layers, dhd], "cross_kn")?);
        let mut cross_kv_folded: Vec<u16> = if can_fold_bridge {
            Vec::with_capacity(checked_prod(&[spec.dec_layers, 2, qd, d], "cross_kv_all")?)
        } else {
            Vec::new()
        };
        let mut cross_kv_parts: Vec<(String, usize)> = if can_fold_bridge {
            Vec::new()
        } else {
            Vec::with_capacity(spec.dec_layers * 2)
        };

        let mut dec_layers = Vec::with_capacity(spec.dec_layers);
        for i in 0..spec.dec_layers {
            let p = format!("dec.blocks.{i}");
            let norm_self = arena.push_f32(&t.f32_len(&format!("{p}.norm_self.weight"), dd)?)?;
            let qkv_parts = [
                (format!("{p}.self_attn.q"), qd),
                (format!("{p}.self_attn.k"), kvd),
                (format!("{p}.self_attn.v"), kvd),
            ];
            let qkv_refs: Vec<(&str, usize)> =
                qkv_parts.iter().map(|(s, r)| (s.as_str(), *r)).collect();
            let qkv_b = load_bias(t, &mut arena, &qkv_refs)?;
            let qkv_src = load_dec_source(t, &qkv_refs, dd, dec_pref)?;
            let self_qkv = register_dec_mat(
                gpu,
                &mut dec_arena,
                &mut stage_f16,
                &mut pending,
                qkv_src,
                dims.qkv_stride,
                dd,
                DecRole::Qkv,
                qkv_b,
            )?;
            let self_qn =
                arena.push_f32(&t.f32_len(&format!("{p}.self_attn.q_norm.weight"), dhd)?)?;
            let self_kn =
                arena.push_f32(&t.f32_len(&format!("{p}.self_attn.k_norm.weight"), dhd)?)?;
            let so_name = format!("{p}.self_attn.out");
            let so_b = load_bias(t, &mut arena, &[(&so_name, dd)])?;
            let so_src = load_dec_source(t, &[(&so_name, dd)], qd, dec_pref)?;
            let self_out = register_dec_mat(
                gpu,
                &mut dec_arena,
                &mut stage_f16,
                &mut pending,
                so_src,
                dd,
                qd,
                DecRole::SelfOut,
                so_b,
            )?;

            let norm_cross = arena.push_f32(&t.f32_len(&format!("{p}.norm_cross.weight"), dd)?)?;
            let cq_name = format!("{p}.cross_attn.q");
            let cq_b = load_bias(t, &mut arena, &[(&cq_name, qd)])?;
            let cq_src = load_dec_source(t, &[(&cq_name, qd)], dd, dec_pref)?;
            let cross_q = register_dec_mat(
                gpu,
                &mut dec_arena,
                &mut stage_f16,
                &mut pending,
                cq_src,
                qd,
                dd,
                DecRole::CrossQ,
                cq_b,
            )?;
            let cross_qn =
                arena.push_f32(&t.f32_len(&format!("{p}.cross_attn.q_norm.weight"), dhd)?)?;
            cross_kn_stacked.extend(t.f32_len(&format!("{p}.cross_attn.k_norm.weight"), dhd)?);
            if let Some(bridge) = bridge_f32.as_deref() {
                let wk = t.f32_len(&format!("{p}.cross_attn.k.weight"), cross_kv_elems)?;
                cross_kv_folded.extend(fold_projection(&wk, bridge, qd, dd, d));
                drop(wk);
                let wv = t.f32_len(&format!("{p}.cross_attn.v.weight"), cross_kv_elems)?;
                cross_kv_folded.extend(fold_projection(&wv, bridge, qd, dd, d));
                drop(wv);
            } else {
                cross_kv_parts.push((format!("{p}.cross_attn.k"), qd));
                cross_kv_parts.push((format!("{p}.cross_attn.v"), qd));
            }
            let co_name = format!("{p}.cross_attn.out");
            let co_b = load_bias(t, &mut arena, &[(&co_name, dd)])?;
            let co_src = load_dec_source(t, &[(&co_name, dd)], qd, dec_pref)?;
            let cross_out = register_dec_mat(
                gpu,
                &mut dec_arena,
                &mut stage_f16,
                &mut pending,
                co_src,
                dd,
                qd,
                DecRole::CrossOut,
                co_b,
            )?;

            let norm_ff = arena.push_f32(&t.f32_len(&format!("{p}.norm_ff.weight"), dd)?)?;
            let g_name = format!("{p}.ffn.gate_proj");
            let u_name = format!("{p}.ffn.up_proj");
            let gu_refs = [(g_name.as_str(), dff), (u_name.as_str(), dff)];
            let gu_b = load_bias(t, &mut arena, &gu_refs)?;
            let gu_src = load_dec_source(t, &gu_refs, dd, dec_pref)?;
            let ff_gu = register_dec_mat(
                gpu,
                &mut dec_arena,
                &mut stage_f16,
                &mut pending,
                gu_src,
                2 * dff,
                dd,
                DecRole::GateUp,
                gu_b,
            )?;
            let fd_name = format!("{p}.ffn.down_proj");
            let fd_b = load_bias(t, &mut arena, &[(&fd_name, dd)])?;
            let fd_src = load_dec_source(t, &[(&fd_name, dd)], dff, dec_pref)?;
            let ff_down = register_dec_mat(
                gpu,
                &mut dec_arena,
                &mut stage_f16,
                &mut pending,
                fd_src,
                dd,
                dff,
                DecRole::Down,
                fd_b,
            )?;

            dec_layers.push(DecLayerOff {
                norm_self,
                self_qkv,
                self_qn,
                self_kn,
                self_out,
                norm_cross,
                cross_q,
                cross_qn,
                cross_out,
                norm_ff,
                ff_gu,
                ff_down,
                cache_off: i * dims.cache_stride,
            });
        }
        drop(bridge_f32);

        let cross_kn_all = arena.push_f32(&cross_kn_stacked)?;
        drop(cross_kn_stacked);
        let cross_kv_lin = if can_fold_bridge {
            let w = arena.push_f16(&cross_kv_folded)?;
            drop(cross_kv_folded);
            LinearOff {
                w,
                b: None,
                s: None,
            }
        } else {
            let refs: Vec<(&str, usize)> = cross_kv_parts
                .iter()
                .map(|(s, r)| (s.as_str(), *r))
                .collect();
            load_f16_stacked(t, &mut arena, &refs, dd)?
        };
        let cross_kv_all = EncGemmMat::resolve(
            gpu,
            cross_kv_lin,
            full_m5,
            spec.dec_layers * 2 * qd,
            cross_in_k,
            Epi::Store,
            false,
            false,
        )?;

        let embed_elems = checked_prod(&[spec.vocab, dd], "dec.embed.token")?;
        let head_key = "dec.embed.token.weight";
        let head_native_q4 =
            !matches!(dec_pref, DecPref::ForceQ8) && t.dtype_of(head_key) == Some("Q4_0");
        let head_native_q8 =
            !matches!(dec_pref, DecPref::ForceQ4) && t.dtype_of(head_key) == Some("Q8_0");
        let (embed_f16, head_src) = if head_native_q4 || head_native_q8 {
            let mut embed_bytes = vec![0u8; checked_prod(&[embed_elems, 2], "dec.embed.token")?];
            fill_tensor_f16_bytes(t, head_key, embed_elems, &mut embed_bytes)?;
            let embed_f16 = arena.push_owned(embed_bytes)?;
            let head_src = load_dec_source(t, &[("dec.embed.token", spec.vocab)], dd, dec_pref)?;
            (embed_f16, head_src)
        } else {
            let embed_bits = t.f16_bits(head_key, embed_elems)?;
            let embed_f16 = arena.push_f16(&embed_bits)?;
            let head_src = RawDecSource::F16 {
                bits: embed_bits,
                target: match dec_pref {
                    DecPref::ForceQ8 => GemvFormat::Q8Row,
                    DecPref::Auto4Bit | DecPref::ForceQ4 => GemvFormat::Q4Affine,
                },
            };
            (embed_f16, head_src)
        };
        let head = register_dec_mat(
            gpu,
            &mut dec_arena,
            &mut stage_f16,
            &mut pending,
            head_src,
            spec.vocab,
            dd,
            DecRole::Head,
            None,
        )?;

        let mut weights = arena.finish(gpu, true)?;
        let weights_len = weights.len();
        fill_encoder_layers_parallel(
            t,
            spec,
            weights_len,
            &mut weights.as_mut_slice()[enc_region_start..enc_region_end],
            &enc_spans,
            &enc_layer_offs,
        )?;
        let packed_dec = dec_arena.finish_auto_private(gpu, true)?;

        // Run any on-GPU load-time decoder quantization (for fp16/bf16/f32 checkpoints).
        if !pending.is_empty() {
            let staging = stage_f16.finish(gpu, false)?;
            let q4_pipe = gpu.pipeline("quantize_rows_q4_affine", &[], &[])?;
            let q8_pipe = gpu.pipeline("quantize_rows_q8_row", &[], &[])?;
            let cb = gpu.command_buffer()?;
            let enc = MetalGpu::compute_encoder(&cb)?;
            for job in &pending {
                set_buf(&enc, &staging, job.src_off, 0);
                set_buf(&enc, &packed_dec, job.q_off, 1);
                set_buf(&enc, &packed_dec, job.s_off, 2);
                match job.fmt {
                    GemvFormat::Q4Affine => {
                        let nk = [
                            to_i32(job.rows, "quant_rows")?,
                            to_i32(job.cols, "quant_cols")?,
                        ];
                        set_bytes(&enc, &nk, 3);
                        enc.setComputePipelineState(&q4_pipe);
                        let g = job.cols / 32;
                        dispatch_tg(&enc, (g.div_ceil(32), job.rows.div_ceil(8), 1), (32, 8, 1));
                    }
                    GemvFormat::Q8Row => {
                        let k = to_i32(job.cols, "quant_cols")?;
                        set_bytes(&enc, &k, 3);
                        enc.setComputePipelineState(&q8_pipe);
                        dispatch_tg(&enc, (job.rows, 1, 1), (256, 1, 1));
                    }
                    _ => unreachable!(),
                }
            }
            enc.finish();
            let _ = MetalGpu::commit(cb).wait()?;
            drop(staging);
        }

        let pipes = Pipes {
            mel_frames: gpu.pipeline("mel_frames", &[], &[])?,
            mel_stats: gpu.pipeline("mel_stats", &[], &[])?,
            sub_conv0: gpu.pipeline("sub_conv0", &[], &[])?,
            sub_dw: gpu.pipeline("sub_dw", &[], &[])?,
            rmsnorm: gpu.pipeline(rmsnorm_name, &[], &[])?,
            enc_norm_rope: gpu.pipeline(enc_nr_name, &[], &[])?,
            attn_enc: gpu.pipeline(attn_enc_name, &[], &[])?,
            dwconv_silu: gpu.pipeline("dwconv_silu", &[], &[])?,
            cross_kv_norm_transpose: gpu.pipeline(cross_kv_name, &[], &[])?,
            dec_embed: gpu.pipeline("dec_embed", &[], &[])?,
            dec_prep: gpu.pipeline(prep_name, &[], &[])?,
            dec_self_attn: gpu.pipeline(self_name, &[], &[])?,
            dec_self_attn_one: gpu.pipeline(self_one_name, &[], &[])?,
            dec_cross_attn: gpu.pipeline(cross_name, &[], &[])?,
            dec_next: gpu.pipeline("dec_next", &[], &[])?,
        };
        for (label, pipe, need) in [
            ("mel_stats", &pipes.mel_stats, 256),
            ("dwconv_silu", &pipes.dwconv_silu, 256),
            (
                cross_kv_name,
                &pipes.cross_kv_norm_transpose,
                32 * spec.dec_heads,
            ),
            (self_name, &pipes.dec_self_attn, 128),
            (self_one_name, &pipes.dec_self_attn_one, 256),
            (cross_name, &pipes.dec_cross_attn, 256),
            ("dec_next", &pipes.dec_next, 256),
        ] {
            let limit = pipe.maxTotalThreadsPerThreadgroup();
            if limit < need {
                return Err(format!(
                    "Metal kernel `{label}` allows at most {limit} threads/threadgroup (need {need})"
                ));
            }
        }

        let uniform_dec_grids = dec_layers.iter().skip(1).all(|l| {
            let l0 = &dec_layers[0];
            l.self_qkv.per_tg_one == l0.self_qkv.per_tg_one
                && l.self_out.per_tg_one == l0.self_out.per_tg_one
                && l.cross_q.per_tg_one == l0.cross_q.per_tg_one
                && l.cross_out.per_tg_one == l0.cross_out.per_tg_one
                && l.ff_gu.per_tg_one == l0.ff_gu.per_tg_one
                && l.ff_down.per_tg_one == l0.ff_down.per_tg_one
        });
        let num_head_pairs = spec.vocab.div_ceil(head.per_tg_one).max(1);
        let logits_bytes = checked_prod(&[num_head_pairs, 8], "logits_pairs")?;

        let work = Workspace {
            max_samples: dims.max_samples,
            max_t_mel: dims.max_t_mel,
            max_t_enc: dims.max_t_enc,
            audio: gpu.alloc_shared(dims.audio_bytes, false)?,
            mel: gpu.alloc_private(dims.mel_bytes, false)?,
            mel_stats: gpu.alloc_private(dims.mel_stats_bytes, false)?,
            pool_a: gpu.alloc_private(dims.pool_a_bytes, false)?,
            pool_b: gpu.alloc_private(dims.pool_b_bytes, false)?,
            pool_c: gpu.alloc_private(dims.pool_c_bytes, false)?,
            pool_d: gpu.alloc_private(dims.pool_d_bytes, false)?,
            xd: gpu.alloc_private(dims.xd_bytes, false)?,
            dqkv: gpu.alloc_private(dims.dqkv_bytes, false)?,
            dah: gpu.alloc_private(dims.dah_bytes, false)?,
            dq: gpu.alloc_private(dims.dq_bytes, false)?,
            dh: gpu.alloc_private(dims.dh_bytes, false)?,
            logits: gpu.alloc_private(logits_bytes, false)?,
            tokens: gpu.alloc_shared(dims.tokens_bytes, false)?,
            state: gpu.alloc_shared(std::mem::size_of::<DecState>(), false)?,
            indirect_args: gpu.alloc_shared(
                NUM_INDIRECT_SLOTS * std::mem::size_of::<DispatchIndirectArgs>(),
                false,
            )?,
        };

        Ok(Self {
            gpu,
            spec,
            enc_q8,
            rmsnorm_tpg,
            uniform_dec_grids,
            weights,
            packed_dec,
            mel_window,
            mel_tw,
            mel_filters,
            mel_bin_range,
            enc_cos_sin,
            dec_cos_sin,
            sub_conv0_w,
            sub_conv0_b,
            sub_stages,
            sub_out,
            sub_final_freq,
            enc_layers,
            enc_final_norm,
            enc_dec_proj,
            cross_kv_all,
            cross_kn_all,
            embed_f16,
            dec_layers,
            dec_final_norm,
            head,
            pipes,
            work: Mutex::new(work),
        })
    }

    fn init_indirect_args(&self, work: &mut Workspace) {
        let s = &self.spec;
        let qd = s.dec_heads * s.dec_hd;
        let kvd = s.dec_kv_heads * s.dec_hd;
        let qkv_n = qd + 2 * kvd;
        let l0 = &self.dec_layers[0];
        let widths = [
            qkv_n.div_ceil(l0.self_qkv.per_tg_one) as u32,
            s.dec_heads as u32,
            s.dec_d.div_ceil(l0.self_out.per_tg_one) as u32,
            qd.div_ceil(l0.cross_q.per_tg_one) as u32,
            s.dec_heads as u32,
            s.dec_d.div_ceil(l0.cross_out.per_tg_one) as u32,
            s.dec_ffn.div_ceil(l0.ff_gu.per_tg_one) as u32,
            s.dec_d.div_ceil(l0.ff_down.per_tg_one) as u32,
            s.vocab.div_ceil(self.head.per_tg_one) as u32,
            1u32,
        ];
        let args: [DispatchIndirectArgs; NUM_INDIRECT_SLOTS] =
            widths.map(|x| DispatchIndirectArgs { x, y: 1, z: 1 });
        work.indirect_args.write_pod(0, &args);
    }

    /// Transcribes one audio chunk on the Metal GPU, returning generated token IDs.
    pub(crate) fn decode_piece(
        &self,
        samples: &[f32],
        prompt: &[usize],
        options: &Options,
    ) -> Result<Vec<usize>, String> {
        self.gpu.check_alive()?;
        let n_valid = samples.len() / mel::HOP;
        if n_valid < 8 || prompt.is_empty() {
            return Ok(Vec::new());
        }
        if prompt.len() >= self.spec.max_length {
            return Ok(Vec::new());
        }
        if prompt.iter().any(|&id| id >= self.spec.vocab) {
            return Err("CohereV2Metal: prompt token id out of range".into());
        }
        let t_mel = n_valid + 1;
        let mut work = self.work.lock();
        if samples.len() > work.max_samples || t_mel > work.max_t_mel {
            return Err(format!(
                "CohereV2Metal: clip of {} samples exceeds workspace capacity {}",
                samples.len(),
                work.max_samples
            ));
        }
        work.audio.write_pod(0, samples);

        let prompt_i32: Vec<i32> = prompt.iter().map(|&id| id as i32).collect();
        work.tokens.write_pod(0, &prompt_i32);

        let wall0 = Instant::now();
        let cb_enc = self.gpu.command_buffer()?;
        let enc = MetalGpu::compute_encoder(&cb_enc)?;
        let t_valid = self.encode_encoder(&enc, &work, samples.len(), t_mel, n_valid);
        if t_valid == 0 {
            enc.finish();
            return Ok(Vec::new());
        }

        // Prefill prompt in chunks of up to MAX_PROMPT_CHUNK (single chunk for standard prompts).
        let first_chunk = prompt.len().min(MAX_PROMPT_CHUNK);
        let init_state = DecState {
            pos: (first_chunk - 1) as i32,
            done: 0,
            prompt_len: prompt.len() as i32,
            max_len: self.spec.max_length as i32,
            eos: self.spec.eos as i32,
            pad: [0; 3],
        };
        work.state.write_pod(0, &[init_state]);
        self.init_indirect_args(&mut work);
        self.encode_embed(&enc, &work, first_chunk);

        if prompt.len() > MAX_PROMPT_CHUNK {
            let mut bound = BoundState::new();
            self.encode_decoder_layers(&enc, &work, t_valid, first_chunk, &mut bound);
            enc.finish();
            let enc_gpu_s = MetalGpu::commit(cb_enc).wait()?;
            let mut offset = first_chunk;
            while offset + MAX_PROMPT_CHUNK < prompt.len() {
                if options.cancelled() {
                    return Ok(Vec::new());
                }
                let chunk = MAX_PROMPT_CHUNK;
                let st = DecState {
                    pos: (offset + chunk - 1) as i32,
                    ..init_state
                };
                work.state.write_pod(0, &[st]);
                let cb_p = self.gpu.command_buffer()?;
                let ep = MetalGpu::compute_encoder(&cb_p)?;
                self.encode_embed(&ep, &work, chunk);
                let mut bound_p = BoundState::new();
                self.encode_decoder_layers(&ep, &work, t_valid, chunk, &mut bound_p);
                ep.finish();
                let _ = MetalGpu::commit(cb_p).wait()?;
                offset += chunk;
            }
            if options.cancelled() {
                return Ok(Vec::new());
            }
            let rem = prompt.len() - offset;
            let st = DecState {
                pos: (prompt.len() - 1) as i32,
                ..init_state
            };
            work.state.write_pod(0, &[st]);
            let cb_tail = self.gpu.command_buffer()?;
            let et = MetalGpu::compute_encoder(&cb_tail)?;
            self.encode_embed(&et, &work, rem);
            et.finish();
            return self.run_lookahead(
                &work,
                MetalGpu::commit(cb_tail),
                t_valid,
                rem,
                samples.len(),
                prompt.len(),
                Some(enc_gpu_s),
                options,
                wall0,
            );
        }

        enc.finish();
        self.run_lookahead(
            &work,
            MetalGpu::commit(cb_enc),
            t_valid,
            first_chunk,
            samples.len(),
            prompt.len(),
            None,
            options,
            wall0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_lookahead(
        &self,
        work: &Workspace,
        first_cb: PendingCb,
        t_valid: usize,
        first_rows: usize,
        samples_len: usize,
        prompt_len: usize,
        prior_enc_gpu_s: Option<f64>,
        options: &Options,
        wall0: Instant,
    ) -> Result<Vec<usize>, String> {
        let max_steps = self.spec.max_length - prompt_len;
        let mut encoded = 0usize;
        let mut inflight: VecDeque<PendingCb> = VecDeque::with_capacity(2);
        inflight.push_back(first_cb);
        let mut enc_gpu_s = prior_enc_gpu_s.unwrap_or(0.0);
        let mut first_done = prior_enc_gpu_s.is_some();
        let mut cancelled = false;
        let mut first_err: Option<String> = None;

        while encoded < max_steps && work.state.read_i32_atomic(4) == 0 {
            if options.cancelled() {
                cancelled = true;
                break;
            }
            while inflight.len() >= 2 {
                if let Some(cb) = inflight.pop_front() {
                    match cb.wait() {
                        Ok(dt) if !first_done => {
                            enc_gpu_s = dt;
                            first_done = true;
                        }
                        Ok(_) => {}
                        Err(err) => {
                            first_err = Some(err);
                            break;
                        }
                    }
                }
            }
            if first_err.is_some() || work.state.read_i32_atomic(4) != 0 {
                break;
            }
            let batch = 8.min(max_steps - encoded);
            let cb_step = match self.gpu.command_buffer() {
                Ok(cb) => cb,
                Err(err) => {
                    first_err = Some(err);
                    break;
                }
            };
            let ep = match MetalGpu::compute_encoder(&cb_step) {
                Ok(ep) => ep,
                Err(err) => {
                    first_err = Some(err);
                    break;
                }
            };
            let step_first_rows = if encoded == 0 { first_rows } else { 1 };
            self.encode_steps(&ep, work, batch, t_valid, step_first_rows);
            ep.finish();
            inflight.push_back(MetalGpu::commit(cb_step));
            encoded += batch;
        }

        while let Some(cb) = inflight.pop_front() {
            match cb.wait() {
                Ok(dt) if !first_done => {
                    enc_gpu_s = dt;
                    first_done = true;
                }
                Ok(_) => {}
                Err(err) if first_err.is_none() => first_err = Some(err),
                Err(_) => {}
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        if cancelled {
            return Ok(Vec::new());
        }

        let final_pos = work.state.read_i32_atomic(0).max(0) as usize;
        let count = (final_pos + 2).min(self.spec.max_length);
        let mut raw_tokens = vec![0i32; count];
        work.tokens.read_pod(0, &mut raw_tokens);
        let start = prompt_len.min(count);
        let mut out = Vec::with_capacity(count.saturating_sub(start));
        for &tok in &raw_tokens[start..count] {
            if tok < 0 || tok as usize == self.spec.eos {
                break;
            }
            out.push(tok as usize);
        }
        if profile_enabled() {
            let audio_s = samples_len as f64 / crate::SAMPLE_RATE as f64;
            let total_ms = wall0.elapsed().as_secs_f64() * 1000.0;
            crate::log(&format!(
                "metal cohere_v2: {:.2} s audio -> {:.2} ms total (enc_gpu {:.2} ms, {} tokens, {} queued steps, {}{})",
                audio_s,
                total_ms,
                enc_gpu_s * 1000.0,
                out.len(),
                encoded,
                if self.gpu.has_metal4() { "m4" } else { "m3" },
                if self.enc_q8 { "/q8" } else { "/f16" }
            ));
        }
        Ok(out)
    }

    fn encode_encoder(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &Workspace,
        samples: usize,
        t_mel: usize,
        n_valid: usize,
    ) -> usize {
        let s = &self.spec;
        // 1. 512-point real FFT log-mel + coalesced per-bin stats over `n_valid` valid frames.
        enc.setComputePipelineState(&self.pipes.mel_frames);
        set_buf(enc, &w.audio, 0, 0);
        set_buf(enc, &self.weights, self.mel_window, 1);
        set_buf(enc, &self.weights, self.mel_tw, 2);
        set_buf(enc, &self.weights, self.mel_filters, 3);
        set_buf(enc, &self.weights, self.mel_bin_range, 4);
        set_buf(enc, &w.mel, 0, 5);
        let mp = MelParams {
            samples: samples as i32,
            frames: n_valid as i32,
            mels: s.mels as i32,
            pad: 0,
            preemphasis: mel::PREEMPHASIS,
            log_guard: 5.960_464_5e-8,
            pad_f: [0.0; 2],
        };
        set_bytes(enc, &mp, 6);
        dispatch_tg(enc, (n_valid.div_ceil(4), 1, 1), (128, 1, 1));

        enc.setComputePipelineState(&self.pipes.mel_stats);
        set_buf(enc, &w.mel, 0, 0);
        set_buf(enc, &w.mel_stats, 0, 1);
        let msp = MelStatsParams {
            frames: n_valid as i32,
            mels: s.mels as i32,
            eps: 1e-5,
            pad: 0,
        };
        set_bytes(enc, &msp, 2);
        dispatch_tg(enc, (s.mels.div_ceil(32), 1, 1), (256, 1, 1));

        // 2. Depthwise-separable stride-2 subsampler (tiled conv0 + dw0 into pool_b -> final output in pool_c).
        let ch = s.sub_channels;
        let tg_x = ch.clamp(1, 256);
        let (mut h, mut f) = (sub_len(t_mel), sub_len(s.mels));
        let mut hv = sub_len(n_valid);

        if let Some((stage0, rest_stages)) = self.sub_stages.split_first() {
            let (t2, f2, t2v) = (sub_len(h), sub_len(f), sub_len(hv));
            let mut start = 0usize;
            while start < t2 {
                let end = (start + SUB_TILE_ROWS).min(t2);
                let first = (2 * start).saturating_sub(1);
                let count = h.min(2 * end) - first;
                let tile_in_valid = hv.saturating_sub(first).min(count);

                enc.setComputePipelineState(&self.pipes.sub_conv0);
                set_buf(enc, &w.mel, 0, 0);
                set_buf(enc, &self.weights, self.sub_conv0_w, 1);
                set_buf(enc, &self.weights, self.sub_conv0_b, 2);
                set_buf(enc, &w.pool_a, 0, 3);
                let sc0 = SubConvParams {
                    t_in: t_mel as i32,
                    t_in_valid: n_valid as i32,
                    t_out: count as i32,
                    t_out_valid: hv as i32,
                    f_in: s.mels as i32,
                    f_out: f as i32,
                    ch: ch as i32,
                    first_row: first as i32,
                    pad_t: 1,
                    pad: [0; 3],
                };
                set_bytes(enc, &sc0, 4);
                set_buf(enc, &w.mel_stats, 0, 5);
                dispatch_tg(enc, (ch.div_ceil(tg_x), f.div_ceil(4), count), (tg_x, 1, 1));

                enc.setComputePipelineState(&self.pipes.sub_dw);
                set_buf(enc, &w.pool_a, 0, 0);
                set_buf(enc, &self.weights, stage0.dw_w, 1);
                set_buf(enc, &self.weights, stage0.dw_b, 2);
                set_buf(enc, &w.pool_b, start * f2 * ch * 2, 3);
                let scp = SubConvParams {
                    t_in: count as i32,
                    t_in_valid: tile_in_valid as i32,
                    t_out: (end - start) as i32,
                    t_out_valid: t2v as i32,
                    f_in: f as i32,
                    f_out: f2 as i32,
                    ch: ch as i32,
                    first_row: start as i32,
                    pad_t: i32::from(start == 0),
                    pad: [0; 3],
                };
                set_bytes(enc, &scp, 4);
                dispatch_tg(
                    enc,
                    (ch.div_ceil(tg_x), f2.div_ceil(4), end - start),
                    (tg_x, 1, 1),
                );
                start = end;
            }
            let pw0_dst = if rest_stages.is_empty() {
                &w.pool_c
            } else {
                &w.pool_a
            };
            let pw0_mat = if t2v < t2 {
                &stage0.pw_masked
            } else {
                &stage0.pw
            };
            self.encode_enc_gemm(
                enc,
                w,
                (&w.pool_b, 0),
                pw0_mat,
                (pw0_dst, 0),
                t2 * f2,
                ch,
                ch,
                t2v * f2,
                1.0,
            );
            h = t2;
            f = f2;
            hv = t2v;

            for (idx, stage) in rest_stages.iter().enumerate() {
                let is_last = idx + 1 == rest_stages.len();
                let (nh, nf, nhv) = (sub_len(h), sub_len(f), sub_len(hv));
                enc.setComputePipelineState(&self.pipes.sub_dw);
                set_buf(enc, &w.pool_a, 0, 0);
                set_buf(enc, &self.weights, stage.dw_w, 1);
                set_buf(enc, &self.weights, stage.dw_b, 2);
                set_buf(enc, &w.pool_b, 0, 3);
                let scp = SubConvParams {
                    t_in: h as i32,
                    t_in_valid: hv as i32,
                    t_out: nh as i32,
                    t_out_valid: nhv as i32,
                    f_in: f as i32,
                    f_out: nf as i32,
                    ch: ch as i32,
                    first_row: 0,
                    pad_t: 1,
                    pad: [0; 3],
                };
                set_bytes(enc, &scp, 4);
                dispatch_tg(enc, (ch.div_ceil(tg_x), nf.div_ceil(4), nh), (tg_x, 1, 1));

                let pw_dst = if is_last { &w.pool_c } else { &w.pool_a };
                let pw_mat = if nhv < nh {
                    &stage.pw_masked
                } else {
                    &stage.pw
                };
                self.encode_enc_gemm(
                    enc,
                    w,
                    (&w.pool_b, 0),
                    pw_mat,
                    (pw_dst, 0),
                    nh * nf,
                    ch,
                    ch,
                    nhv * nf,
                    1.0,
                );
                h = nh;
                f = nf;
                hv = nhv;
            }
        } else {
            enc.setComputePipelineState(&self.pipes.sub_conv0);
            set_buf(enc, &w.mel, 0, 0);
            set_buf(enc, &self.weights, self.sub_conv0_w, 1);
            set_buf(enc, &self.weights, self.sub_conv0_b, 2);
            set_buf(enc, &w.pool_c, 0, 3);
            let sc0 = SubConvParams {
                t_in: t_mel as i32,
                t_in_valid: n_valid as i32,
                t_out: h as i32,
                t_out_valid: hv as i32,
                f_in: s.mels as i32,
                f_out: f as i32,
                ch: ch as i32,
                first_row: 0,
                pad_t: 1,
                pad: [0; 3],
            };
            set_bytes(enc, &sc0, 4);
            set_buf(enc, &w.mel_stats, 0, 5);
            dispatch_tg(enc, (ch.div_ceil(tg_x), f.div_ceil(4), h), (tg_x, 1, 1));
        }

        if hv == 0 {
            return 0;
        }
        let (t_full, t_valid) = (h, hv);
        debug_assert!(t_full <= w.max_t_enc);

        // `sub_out`: pool_c -> pool_b (`x`), leaving pool_a free for Split-K.
        self.encode_enc_gemm(
            enc,
            w,
            (&w.pool_c, 0),
            &self.sub_out,
            (&w.pool_b, 0),
            t_full,
            s.enc_d,
            ch * self.sub_final_freq,
            t_full,
            1.0,
        );

        // 3. Conformer encoder blocks (`x` in pool_b, `xn/ah/g2` in pool_d, `h/qkv/g` in pool_c, Split-K in pool_a).
        let (d, ff) = (s.enc_d, s.enc_ffn);
        let dw_pad = (s.conv_kernel - 1) / 2;
        for layer in &self.enc_layers {
            // FFN 1
            self.encode_rmsnorm(
                enc,
                &w.pool_b,
                layer.norm_ff1,
                &w.pool_d,
                t_full,
                d,
                s.enc_rms_eps,
            );
            self.encode_enc_gemm(
                enc,
                w,
                (&w.pool_d, 0),
                &layer.ff1_gu,
                (&w.pool_c, 0),
                t_full,
                ff,
                d,
                t_full,
                1.0,
            );
            self.encode_enc_gemm(
                enc,
                w,
                (&w.pool_c, 0),
                &layer.ff1_down,
                (&w.pool_b, 0),
                t_full,
                d,
                ff,
                t_full,
                s.ffn_scale,
            );

            // Self-attention
            self.encode_rmsnorm(
                enc,
                &w.pool_b,
                layer.norm_attn,
                &w.pool_d,
                t_full,
                d,
                s.enc_rms_eps,
            );
            self.encode_enc_gemm(
                enc,
                w,
                (&w.pool_d, 0),
                &layer.attn_qkv,
                (&w.pool_c, 0),
                t_full,
                3 * d,
                d,
                t_full,
                1.0,
            );
            enc.setComputePipelineState(&self.pipes.enc_norm_rope);
            set_buf(enc, &w.pool_c, 0, 0);
            set_buf(enc, &self.weights, layer.attn_qn, 1);
            set_buf(enc, &self.weights, layer.attn_kn, 2);
            set_buf(enc, &self.weights, self.enc_cos_sin, 3);
            let nrp = NormRopeParams {
                row_stride: (3 * d) as i32,
                q_heads: s.enc_heads as i32,
                k_heads: s.enc_heads as i32,
                q_off: 0,
                k_off: d as i32,
                q_rows: t_full as i32,
                k_rows: t_valid as i32,
                pos0: 0,
                rope: 1,
                eps: s.enc_rms_eps,
                pad: [0; 2],
            };
            set_bytes(enc, &nrp, 4);
            dispatch_tg(enc, (t_full, (2 * s.enc_heads).div_ceil(4), 1), (128, 1, 1));

            enc.setComputePipelineState(&self.pipes.attn_enc);
            set_buf(enc, &w.pool_c, 0, 0);
            set_buf(enc, &w.pool_d, 0, 1);
            let aep = AttnEncParams {
                t_q: t_full as i32,
                t_k: t_valid as i32,
                d: d as i32,
                qkv_stride: (3 * d) as i32,
                k_off: d as i32,
                v_off: (2 * d) as i32,
                pad: [0; 2],
            };
            set_bytes(enc, &aep, 2);
            dispatch_tg(enc, (t_full.div_ceil(32), s.enc_heads, 1), (128, 1, 1));
            self.encode_enc_gemm(
                enc,
                w,
                (&w.pool_d, 0),
                &layer.attn_out,
                (&w.pool_b, 0),
                t_full,
                d,
                d,
                t_full,
                1.0,
            );

            // Convolution module
            self.encode_rmsnorm(
                enc,
                &w.pool_b,
                layer.norm_conv,
                &w.pool_d,
                t_full,
                d,
                s.enc_rms_eps,
            );
            self.encode_enc_gemm(
                enc,
                w,
                (&w.pool_d, 0),
                &layer.conv_pw1,
                (&w.pool_c, 0),
                t_full,
                d,
                d,
                t_full,
                1.0,
            );
            enc.setComputePipelineState(&self.pipes.dwconv_silu);
            set_buf(enc, &w.pool_c, 0, 0);
            set_buf(enc, &self.weights, layer.conv_dw_w, 1);
            set_buf(enc, &self.weights, layer.conv_dw_b, 2);
            set_buf(enc, &w.pool_d, 0, 3);
            let dwp = DwConvParams {
                t_full: t_full as i32,
                t_valid: t_valid as i32,
                c: d as i32,
                ks: s.conv_kernel as i32,
                pad: dw_pad as i32,
                unused: [0; 3],
            };
            set_bytes(enc, &dwp, 4);
            dispatch_tg(enc, (d.div_ceil(256), t_full.div_ceil(4), 1), (256, 1, 1));
            self.encode_enc_gemm(
                enc,
                w,
                (&w.pool_d, 0),
                &layer.conv_pw2,
                (&w.pool_b, 0),
                t_full,
                d,
                d,
                t_full,
                1.0,
            );

            // FFN 2
            self.encode_rmsnorm(
                enc,
                &w.pool_b,
                layer.norm_ff2,
                &w.pool_d,
                t_full,
                d,
                s.enc_rms_eps,
            );
            self.encode_enc_gemm(
                enc,
                w,
                (&w.pool_d, 0),
                &layer.ff2_gu,
                (&w.pool_c, 0),
                t_full,
                ff,
                d,
                t_full,
                1.0,
            );
            self.encode_enc_gemm(
                enc,
                w,
                (&w.pool_c, 0),
                &layer.ff2_down,
                (&w.pool_b, 0),
                t_full,
                d,
                ff,
                t_full,
                s.ffn_scale,
            );
        }

        // 4. Final encoder RMSNorm (`x` pool_b -> `enc` pool_d) + merged cross-KV into pool_b.
        self.encode_rmsnorm(
            enc,
            &w.pool_b,
            self.enc_final_norm,
            &w.pool_d,
            t_valid,
            d,
            s.enc_rms_eps,
        );
        let (cross_src, cross_in_k) = if let Some(proj) = self.enc_dec_proj.as_ref() {
            self.encode_enc_gemm(
                enc,
                w,
                (&w.pool_d, 0),
                proj,
                (&w.pool_c, 0),
                t_valid,
                s.dec_d,
                d,
                t_valid,
                1.0,
            );
            (&w.pool_c, s.dec_d)
        } else {
            (&w.pool_d, d)
        };
        let qd = s.dec_heads * s.dec_hd;
        self.encode_enc_gemm(
            enc,
            w,
            (cross_src, 0),
            &self.cross_kv_all,
            (&w.pool_a, 0),
            t_valid,
            s.dec_layers * 2 * qd,
            cross_in_k,
            t_valid,
            1.0,
        );
        enc.setComputePipelineState(&self.pipes.cross_kv_norm_transpose);
        set_buf(enc, &w.pool_a, 0, 0);
        set_buf(enc, &self.weights, self.cross_kn_all, 1);
        set_buf(enc, &w.pool_b, 0, 2);
        let ckvp = CrossKVParams {
            t3: t_valid as i32,
            stride_t3: t_valid as i32,
            l: s.dec_layers as i32,
            h: s.dec_heads as i32,
            eps: s.dec_rms_eps,
            pad: [0; 3],
        };
        set_bytes(enc, &ckvp, 3);
        dispatch_tg(enc, (t_valid, s.dec_layers, 1), (32 * s.dec_heads, 1, 1));
        t_valid
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_enc_gemm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &Workspace,
        x: (&MetalBuf, usize),
        mat: &EncGemmMat,
        out: (&MetalBuf, usize),
        m: usize,
        n: usize,
        k: usize,
        valid_rows: usize,
        scale: f32,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        let params = GemmParams {
            m: m as i32,
            n: n as i32,
            k: k as i32,
            valid_rows: valid_rows as i32,
            scale,
            pad: [0; 3],
        };
        let dispatch_single = |op: &SingleGemmOp| {
            enc.setComputePipelineState(&op.pipe);
            set_buf(enc, x.0, x.1, 0);
            set_buf(enc, &self.weights, mat.lin.w, 1);
            match mat.lin.b {
                Some(off) => set_buf(enc, &self.weights, off, 2),
                None => set_buf(enc, self.gpu.dummy(), 0, 2),
            }
            set_buf(enc, out.0, out.1, 3);
            set_bytes(enc, &params, 4);
            if let Some(s_off) = mat.lin.s {
                set_buf(enc, &self.weights, s_off, 5);
            }
            dispatch_tg(
                enc,
                (n.div_ceil(op.tn), m.div_ceil(op.tm), 1),
                (32 * op.sgs, 1, 1),
            );
        };
        match mat.pick(m) {
            EncGemmOp::Single(op) => dispatch_single(op),
            EncGemmOp::SplitK {
                split,
                reduce,
                tm,
                tn,
                sgs,
                sk,
                fallback,
            } => {
                let slices = if mat.paired { 2 * sk } else { *sk };
                let need = slices.saturating_mul(m).saturating_mul(n).saturating_mul(4);
                if m > 450 || need > w.pool_a.len() {
                    dispatch_single(fallback);
                    return;
                }
                enc.setComputePipelineState(split);
                set_buf(enc, x.0, x.1, 0);
                set_buf(enc, &self.weights, mat.lin.w, 1);
                set_buf(enc, &w.pool_a, 0, 2);
                set_bytes(enc, &params, 3);
                dispatch_tg(
                    enc,
                    (n.div_ceil(*tn), m.div_ceil(*tm), *sk),
                    (32 * *sgs, 1, 1),
                );
                enc.setComputePipelineState(reduce);
                set_buf(enc, &w.pool_a, 0, 0);
                match mat.lin.b {
                    Some(off) => set_buf(enc, &self.weights, off, 1),
                    None => set_buf(enc, self.gpu.dummy(), 0, 1),
                }
                set_buf(enc, out.0, out.1, 2);
                set_bytes(enc, &params, 3);
                match mat.lin.s {
                    Some(off) => set_buf(enc, &self.weights, off, 4),
                    None => set_buf(enc, self.gpu.dummy(), 0, 4),
                }
                dispatch_tg(enc, ((n / 4).div_ceil(16), m.div_ceil(16), 1), (16, 16, 1));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rmsnorm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuf,
        w_off: usize,
        y: &MetalBuf,
        rows: usize,
        d: usize,
        eps: f32,
    ) {
        enc.setComputePipelineState(&self.pipes.rmsnorm);
        set_buf(enc, x, 0, 0);
        set_buf(enc, &self.weights, w_off, 1);
        set_buf(enc, y, 0, 2);
        let np = NormParams { d: d as i32, eps };
        set_bytes(enc, &np, 3);
        dispatch_tg(enc, (rows, 1, 1), (self.rmsnorm_tpg, 1, 1));
    }

    fn encode_embed(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &Workspace,
        rows: usize,
    ) {
        enc.setComputePipelineState(&self.pipes.dec_embed);
        set_buf(enc, &self.weights, self.embed_f16, 0);
        set_buf(enc, &w.tokens, 0, 1);
        set_buf(enc, &w.xd, 0, 2);
        set_buf(enc, &w.state, 0, 3);
        let ep = DecEmbedParams {
            m: rows as i32,
            d: self.spec.dec_d as i32,
        };
        set_bytes(enc, &ep, 4);
        dispatch_tg(
            enc,
            ((rows * self.spec.dec_d).div_ceil(256), 1, 1),
            (256, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &Workspace,
        mat: &DecMat,
        x: &MetalBuf,
        x_off: usize,
        out: &MetalBuf,
        n: usize,
        k: usize,
        rows: usize,
        norm_off: usize,
        indirect_slot: Option<usize>,
        bound: &mut BoundState,
    ) {
        let multi = rows > 1;
        enc.setComputePipelineState(if multi {
            &mat.pipe_multi
        } else {
            &mat.pipe_one
        });
        bound.bind(enc, &self.packed_dec, mat.q, 0);
        bound.bind(enc, x, x_off, 1);
        bound.bind(enc, &self.packed_dec, mat.s, 2);
        bound.bind(enc, out, 0, 3);
        let gp = GemvParams {
            n: n as i32,
            k: k as i32,
            m: rows as i32,
            scale: 1.0,
            eps: self.spec.dec_rms_eps,
            pad: [0; 3],
        };
        bound.bytes(enc, &gp, 4);
        bound.bind(enc, &w.state, 0, 5);
        bound.bind(enc, &self.weights, norm_off, 6);
        match mat.bias {
            Some(off) => bound.bind(enc, &self.weights, off, 7),
            None => bound.bind(enc, self.gpu.dummy(), 0, 7),
        }
        if mat.is_q4 {
            set_tg_mem(enc, if multi { 16 } else { mat.tg_bytes }, 0);
        }
        let threads = if multi {
            mat.threads_multi
        } else {
            mat.threads_one
        };
        if let Some(slot) = indirect_slot {
            debug_assert!(!multi);
            dispatch_indirect(enc, &w.indirect_args, slot * 12, (threads, 1, 1));
        } else {
            let per_tg = if multi {
                mat.per_tg_multi
            } else {
                mat.per_tg_one
            };
            dispatch_tg(enc, (n.div_ceil(per_tg), 1, 1), (threads, 1, 1));
        }
    }

    fn encode_decoder_layers(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &Workspace,
        t_valid: usize,
        rows: usize,
        bound: &mut BoundState,
    ) {
        let s = &self.spec;
        let dd = s.dec_d;
        let qd = s.dec_heads * s.dec_hd;
        let kvd = s.dec_kv_heads * s.dec_hd;
        let qkv_n = qd + 2 * kvd;
        let cross_layer_stride = s.dec_heads * t_valid * 2 * s.dec_hd * 2;
        let use_indirect = rows == 1 && self.uniform_dec_grids;
        let slot = |idx: usize| use_indirect.then_some(idx);
        let dap = DecAttnParams {
            m: rows as i32,
            q_heads: s.dec_heads as i32,
            kv_heads: s.dec_kv_heads as i32,
            qkv_stride: qkv_n as i32,
            k_off: qd as i32,
            v_off: (qd + kvd) as i32,
            s: t_valid as i32,
            kv_stride: t_valid as i32,
            eps: s.dec_rms_eps,
            pad: [0; 3],
        };
        for (li, l) in self.dec_layers.iter().enumerate() {
            self.encode_gemv(
                enc,
                w,
                &l.self_qkv,
                &w.xd,
                0,
                &w.dqkv,
                qkv_n,
                dd,
                rows,
                l.norm_self,
                slot(0),
                bound,
            );
            if rows == 1 {
                enc.setComputePipelineState(&self.pipes.dec_self_attn_one);
                bound.bind(enc, &w.dqkv, 0, 0);
                bound.bind(enc, &self.weights, l.self_qn, 1);
                bound.bind(enc, &self.weights, l.self_kn, 2);
                bound.bind(enc, &self.weights, self.dec_cos_sin, 3);
                bound.bind(enc, &w.pool_a, l.cache_off, 4);
                bound.bind(enc, &w.pool_c, l.cache_off, 5);
                bound.bind(enc, &w.state, 0, 6);
                bound.bytes(enc, &dap, 7);
                bound.bind(enc, &w.dah, 0, 8);
                if use_indirect {
                    dispatch_indirect(enc, &w.indirect_args, 12, (256, 1, 1));
                } else {
                    dispatch_tg(enc, (s.dec_heads, 1, 1), (256, 1, 1));
                }
            } else {
                enc.setComputePipelineState(&self.pipes.dec_prep);
                bound.bind(enc, &w.dqkv, 0, 0);
                bound.bind(enc, &self.weights, l.self_qn, 1);
                bound.bind(enc, &self.weights, l.self_kn, 2);
                bound.bind(enc, &self.weights, self.dec_cos_sin, 3);
                bound.bind(enc, &w.pool_a, l.cache_off, 4);
                bound.bind(enc, &w.pool_c, l.cache_off, 5);
                bound.bind(enc, &w.state, 0, 6);
                bound.bytes(enc, &dap, 7);
                dispatch_tg(enc, (s.dec_heads + s.dec_kv_heads, rows, 1), (32, 1, 1));

                enc.setComputePipelineState(&self.pipes.dec_self_attn);
                bound.bind(enc, &w.dqkv, 0, 0);
                bound.bind(enc, &w.pool_a, l.cache_off, 1);
                bound.bind(enc, &w.pool_c, l.cache_off, 2);
                bound.bind(enc, &w.dah, 0, 3);
                bound.bind(enc, &w.state, 0, 4);
                bound.bytes(enc, &dap, 5);
                dispatch_tg(enc, (s.dec_heads, rows, 1), (128, 1, 1));
            }
            self.encode_gemv(
                enc,
                w,
                &l.self_out,
                &w.dah,
                0,
                &w.xd,
                dd,
                qd,
                rows,
                0,
                slot(2),
                bound,
            );
            self.encode_gemv(
                enc,
                w,
                &l.cross_q,
                &w.xd,
                0,
                &w.dq,
                qd,
                dd,
                rows,
                l.norm_cross,
                slot(3),
                bound,
            );

            enc.setComputePipelineState(&self.pipes.dec_cross_attn);
            bound.bind(enc, &w.dq, 0, 0);
            bound.bind(enc, &self.weights, l.cross_qn, 1);
            bound.bind(enc, &w.pool_b, li * cross_layer_stride, 2);
            bound.bind(enc, &w.dah, 0, 3);
            bound.bind(enc, &w.state, 0, 4);
            bound.bytes(enc, &dap, 5);
            if use_indirect {
                dispatch_indirect(enc, &w.indirect_args, 4 * 12, (256, 1, 1));
            } else {
                dispatch_tg(enc, (s.dec_heads, rows, 1), (256, 1, 1));
            }

            self.encode_gemv(
                enc,
                w,
                &l.cross_out,
                &w.dah,
                0,
                &w.xd,
                dd,
                qd,
                rows,
                0,
                slot(5),
                bound,
            );
            self.encode_gemv(
                enc,
                w,
                &l.ff_gu,
                &w.xd,
                0,
                &w.dh,
                s.dec_ffn,
                dd,
                rows,
                l.norm_ff,
                slot(6),
                bound,
            );
            self.encode_gemv(
                enc,
                w,
                &l.ff_down,
                &w.dh,
                0,
                &w.xd,
                dd,
                s.dec_ffn,
                rows,
                0,
                slot(7),
                bound,
            );
        }
    }

    fn encode_steps(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &Workspace,
        count: usize,
        t_valid: usize,
        first_rows: usize,
    ) {
        let dd = self.spec.dec_d;
        let num_pairs = self.spec.vocab.div_ceil(self.head.per_tg_one) as i32;
        let dnp = DecNextParams {
            num_pairs,
            d: dd as i32,
            num_indirect: if self.uniform_dec_grids {
                NUM_INDIRECT_SLOTS as i32
            } else {
                0
            },
            pad: 0,
        };
        let mut bound = BoundState::new();
        for step in 0..count {
            let rows = if step == 0 { first_rows } else { 1 };
            let use_indirect = rows == 1 && self.uniform_dec_grids;
            self.encode_decoder_layers(enc, w, t_valid, rows, &mut bound);
            self.encode_gemv(
                enc,
                w,
                &self.head,
                &w.xd,
                (rows - 1) * dd * 4,
                &w.logits,
                self.spec.vocab,
                dd,
                1,
                self.dec_final_norm,
                use_indirect.then_some(8),
                &mut bound,
            );
            enc.setComputePipelineState(&self.pipes.dec_next);
            bound.bind(enc, &w.logits, 0, 0);
            bound.bind(enc, &w.tokens, 0, 1);
            bound.bind(enc, &w.state, 0, 2);
            bound.bytes(enc, &dnp, 3);
            bound.bind(enc, &self.weights, self.embed_f16, 4);
            bound.bind(enc, &w.xd, 0, 5);
            bound.bind(enc, &w.indirect_args, 0, 6);
            if use_indirect {
                dispatch_indirect(enc, &w.indirect_args, 9 * 12, (256, 1, 1));
            } else {
                dispatch_tg(enc, (1, 1, 1), (256, 1, 1));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_test_spec() -> Spec {
        Spec {
            mels: 128,
            enc_d: 768,
            enc_layers: 16,
            enc_heads: 12,
            enc_hd: 64,
            enc_ffn: 2048,
            conv_kernel: 9,
            sub_channels: 256,
            sub_stages: 3,
            enc_rms_eps: 1e-5,
            conv_bn_eps: 1e-5,
            enc_rope_theta: 10000.0,
            ffn_scale: 0.5,
            dec_d: 1024,
            dec_layers: 4,
            dec_heads: 8,
            dec_kv_heads: 4,
            dec_hd: 128,
            dec_ffn: 3072,
            vocab: 16384,
            max_length: 512,
            eos: 2,
            dec_rms_eps: 1e-5,
            dec_rope_theta: 10000.0,
            max_audio_clip_s: 35.0,
        }
    }

    #[test]
    fn cohere_param_struct_sizes_match_msl() {
        assert_eq!(std::mem::size_of::<NormParams>(), 8);
        assert_eq!(std::mem::size_of::<NormRopeParams>(), 48);
        assert_eq!(std::mem::size_of::<AttnEncParams>(), 32);
        assert_eq!(std::mem::size_of::<DwConvParams>(), 32);
        assert_eq!(std::mem::size_of::<MelParams>(), 32);
        assert_eq!(std::mem::size_of::<MelStatsParams>(), 16);
        assert_eq!(std::mem::size_of::<SubConvParams>(), 48);
        assert_eq!(std::mem::size_of::<CrossKVParams>(), 32);
        assert_eq!(std::mem::size_of::<DecEmbedParams>(), 8);
        assert_eq!(std::mem::size_of::<DecAttnParams>(), 48);
        assert_eq!(std::mem::size_of::<DecNextParams>(), 16);
        assert_eq!(std::mem::size_of::<DispatchIndirectArgs>(), 12);
    }

    #[test]
    fn validate_spec_rejects_hostile_configs() {
        let base = valid_test_spec();
        assert!(validate_spec(base).is_ok());

        for bad_clip in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            0.0,
            1000.0,
        ] {
            let mut s = base;
            s.max_audio_clip_s = bad_clip;
            assert!(
                validate_spec(s).is_err(),
                "expected reject for max_audio_clip_s={bad_clip}"
            );
        }

        for bad_len in [0, 1, 100_000] {
            let mut s = base;
            s.max_length = bad_len;
            assert!(
                validate_spec(s).is_err(),
                "expected reject for max_length={bad_len}"
            );
        }

        {
            let mut s = base;
            s.enc_layers = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_layers = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.vocab = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.sub_stages = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.mels = 0;
            assert!(validate_spec(s).is_err());
            s.mels = 257;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.sub_channels = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.conv_kernel = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.enc_heads = 10;
            assert!(validate_spec(s).is_err());
            s.enc_heads = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_heads = 0;
            assert!(validate_spec(s).is_err());
            s.dec_heads = 36;
            s.dec_kv_heads = 4;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_kv_heads = 0;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_heads = 7;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_d = 1000;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_ffn = 3000;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_hd = 16;
            s.dec_heads = 1;
            s.dec_kv_heads = 1;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_hd = usize::MAX / 2;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.dec_layers = usize::MAX / 2;
            assert!(validate_spec(s).is_err());
        }
        {
            let mut s = base;
            s.enc_ffn = i32::MAX as usize + 1;
            assert!(validate_spec(s).is_err());
        }
    }

    #[test]
    fn checked_math_and_arena_overflow_guards() {
        assert!(checked_prod(&[usize::MAX, 2], "overflow").is_err());
        assert_eq!(checked_prod(&[3, 4, 5], "ok").unwrap(), 60);
        assert!(align_up(usize::MAX).is_err());
        assert_eq!(align_up(0).unwrap(), 0);
        assert_eq!(align_up(1).unwrap(), ALIGN);
        assert_eq!(align_up(ALIGN).unwrap(), ALIGN);
        assert!(to_i32(i32::MAX as usize + 1, "big").is_err());

        let mut arena = ArenaBuilder::default();
        assert_eq!(arena.reserve(10).unwrap(), 0);
        assert_eq!(arena.reserve(4).unwrap(), ALIGN);
        assert!(arena.reserve(usize::MAX).is_err());
    }
}
