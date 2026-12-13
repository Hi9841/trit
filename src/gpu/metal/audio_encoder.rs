//! Resident single-submit Metal audio encoder for Whisper, Voxtral, and MOSS,
//! including fused decoder `cross_kv` projections when attached.

use super::fastconformer::Mat;
use super::{
    dispatch_tg, profile_enabled, set_buf, set_bytes, Epi, GemmParams, LayerWeights, MetalBuf,
    MetalGpu,
};
use crate::cpu::buf::Buf;
use objc2_metal::MTLComputeCommandEncoder;
use parking_lot::Mutex;

const MAX_CROSS_KV_FAILURES: u32 = crate::gpu::MAX_FAILURES;

/// Audio encoder dimensions, uploaded once per model load.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cfg {
    pub mels: u32,
    pub d: u32,
    pub heads: u32,
    pub ffn: u32,
    pub positions: u32,
}

/// Weights and layer norms of one encoder layer. Matrix buffers are borrowed via [`Mat`].
#[derive(Debug)]
pub(crate) struct LayerUpload<'a> {
    pub norm_attn: (&'a [f32], &'a [f32], f32),
    pub norm_ffn: (&'a [f32], &'a [f32], f32),
    pub qkv: Mat,
    pub out: Mat,
    pub fc1: Mat,
    pub fc2: Mat,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ConvColsParams {
    in_len: u32,
    in_ch: u32,
    out_len: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FlashAttnParams {
    t: u32,
    d: u32,
    heads: u32,
    scale: f32,
}

struct LayerSpec {
    norm_attn_w: usize,
    norm_attn_b: usize,
    norm_attn_eps: f32,
    norm_ffn_w: usize,
    norm_ffn_b: usize,
    norm_ffn_eps: f32,
    qkv: Mat,
    out: Mat,
    fc1: Mat,
    fc2: Mat,
}

#[derive(Default)]
struct Work {
    mel_f32: Option<MetalBuf>,
    cols_f16: Option<MetalBuf>,
    conv1_f16: Option<MetalBuf>,
    stream_f32: Option<MetalBuf>,
    ln_f16: Option<MetalBuf>,
    wide_f16: Option<MetalBuf>,
    attn_f16: Option<MetalBuf>,
    xq_f16: Option<MetalBuf>,
    out_f32: Option<MetalBuf>,
    cross_kv: Option<Vec<Mat>>,
    cross_out: Option<MetalBuf>,
    cross_kv_elems: usize,
    cross_kv_failures: u32,
    cross_kv_disabled: bool,
    any_cross_ternary: bool,
    #[cfg(test)]
    fail_next_cross_kv: bool,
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

/// Resident audio encoder running stem convolutions, transformer blocks, final norm,
/// and optional decoder `cross_kv` projections inside one Metal command submission.
pub(crate) struct AudioEncoder {
    cfg: Cfg,
    conv1: Mat,
    conv2: Mat,
    embed_off: usize,
    final_norm_w: usize,
    final_norm_b: usize,
    final_norm_eps: f32,
    static_buf: MetalBuf,
    layers: Vec<LayerSpec>,
    any_ternary: bool,
    work: Mutex<Work>,
}

impl std::fmt::Debug for AudioEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioEncoder")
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
            .ok_or_else(|| "audio encoder static weight offset overflows".to_string())
    }
}

fn check_mat_shape(name: &str, mat: &Mat, want_n: usize, want_k: usize) -> Result<(), String> {
    if mat.n() != want_n || mat.k() != want_k {
        return Err(format!(
            "audio encoder weight `{name}` is {}x{}, expected {want_n}x{want_k}",
            mat.n(),
            mat.k()
        ));
    }
    Ok(())
}

impl AudioEncoder {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        cfg: Cfg,
        conv1: Mat,
        conv2: Mat,
        embed_positions: &[f32],
        uploads: Vec<LayerUpload<'_>>,
        final_norm: (&[f32], &[f32], f32),
    ) -> Result<Self, String> {
        let mels = cfg.mels as usize;
        let d = cfg.d as usize;
        let heads = cfg.heads as usize;
        let ffn = cfg.ffn as usize;
        let positions = cfg.positions as usize;
        if mels == 0 || d == 0 || heads == 0 || ffn == 0 || positions == 0 {
            return Err("audio encoder config has zero dimension".into());
        }
        if !d.is_multiple_of(heads) || d / heads != 64 {
            return Err(format!(
                "audio encoder expects head_dim 64 (d={d}, heads={heads})"
            ));
        }
        let in_len = positions
            .checked_mul(2)
            .ok_or_else(|| "audio encoder input frames overflow".to_string())?;
        let embed_elems = positions
            .checked_mul(d)
            .ok_or_else(|| "audio encoder embed_positions overflows".to_string())?;
        if embed_positions.len() != embed_elems {
            return Err(format!(
                "audio encoder embed_positions has {} values, expected {embed_elems}",
                embed_positions.len()
            ));
        }
        let three_mels = mels
            .checked_mul(3)
            .ok_or_else(|| "audio encoder 3*mels overflows".to_string())?;
        let three_d = d
            .checked_mul(3)
            .ok_or_else(|| "audio encoder 3*d overflows".to_string())?;
        let _ =
            i32::try_from(in_len).map_err(|_| "audio encoder in_len overflows i32".to_string())?;
        let _ = i32::try_from(d).map_err(|_| "audio encoder d overflows i32".to_string())?;
        let _ = i32::try_from(ffn).map_err(|_| "audio encoder ffn overflows i32".to_string())?;

        check_mat_shape("conv1", &conv1, d, three_mels)?;
        check_mat_shape("conv2", &conv2, d, three_d)?;
        if final_norm.0.len() != d || final_norm.1.len() != d {
            return Err("audio encoder final norm does not match hidden size".into());
        }

        let mut total_static = align_up(0, 16)?
            .checked_add(embed_elems * 4)
            .and_then(|v| align_up(v, 16).ok())
            .and_then(|v| v.checked_add(d * 4))
            .and_then(|v| align_up(v, 16).ok())
            .and_then(|v| v.checked_add(d * 4))
            .ok_or_else(|| "audio encoder static buffer size overflows".to_string())?;

        for u in &uploads {
            if u.norm_attn.0.len() != d
                || u.norm_attn.1.len() != d
                || u.norm_ffn.0.len() != d
                || u.norm_ffn.1.len() != d
            {
                return Err("audio encoder layer norm does not match hidden size".into());
            }
            for _ in 0..4 {
                total_static = align_up(total_static, 16)?
                    .checked_add(d * 4)
                    .ok_or_else(|| "audio encoder static buffer size overflows".to_string())?;
            }
            check_mat_shape("qkv", &u.qkv, three_d, d)?;
            check_mat_shape("out", &u.out, d, d)?;
            check_mat_shape("fc1", &u.fc1, ffn, d)?;
            check_mat_shape("fc2", &u.fc2, d, ffn)?;
        }

        let gpu = MetalGpu::get()?;
        let mut static_buf = gpu.alloc_shared(total_static.max(16), true)?;
        let mut cursor = 0usize;
        let mut push_f32 = |data: &[f32]| -> Result<usize, String> {
            cursor = align_up(cursor, 16)?;
            let off = cursor;
            static_buf.write_pod(off, data);
            cursor = off
                .checked_add(data.len() * 4)
                .ok_or_else(|| "audio encoder static cursor overflows".to_string())?;
            Ok(off)
        };

        let embed_off = push_f32(embed_positions)?;
        let final_norm_w = push_f32(final_norm.0)?;
        let final_norm_b = push_f32(final_norm.1)?;

        let mut any_ternary = conv1.is_ternary() || conv2.is_ternary();
        let mut layers = Vec::with_capacity(uploads.len());
        for u in uploads {
            any_ternary |= u.qkv.is_ternary()
                || u.out.is_ternary()
                || u.fc1.is_ternary()
                || u.fc2.is_ternary();
            layers.push(LayerSpec {
                norm_attn_w: push_f32(u.norm_attn.0)?,
                norm_attn_b: push_f32(u.norm_attn.1)?,
                norm_attn_eps: u.norm_attn.2,
                norm_ffn_w: push_f32(u.norm_ffn.0)?,
                norm_ffn_b: push_f32(u.norm_ffn.1)?,
                norm_ffn_eps: u.norm_ffn.2,
                qkv: u.qkv,
                out: u.out,
                fc1: u.fc1,
                fc2: u.fc2,
            });
        }

        Ok(Self {
            cfg,
            conv1,
            conv2,
            embed_off,
            final_norm_w,
            final_norm_b,
            final_norm_eps: final_norm.2,
            static_buf,
            layers,
            any_ternary,
            work: Mutex::new(Work::default()),
        })
    }

    pub(crate) fn attach_cross_kv(&self, mats: Vec<Mat>) -> Result<(), String> {
        let mut work = self.work.lock();
        if mats.is_empty() {
            work.cross_kv = None;
            work.cross_out = None;
            work.cross_kv_elems = 0;
            work.cross_kv_failures = 0;
            work.cross_kv_disabled = false;
            work.any_cross_ternary = false;
            #[cfg(test)]
            {
                work.fail_next_cross_kv = false;
            }
            return Ok(());
        }
        let t = self.cfg.positions as usize;
        let d = self.cfg.d as usize;
        let two_d = d
            .checked_mul(2)
            .ok_or_else(|| format!("audio encoder cross_kv width 2x{d} overflows"))?;
        let kv_elems = t
            .checked_mul(two_d)
            .ok_or_else(|| format!("audio encoder cross_kv shape {t}x{two_d} overflows"))?;
        let total_elems = kv_elems
            .checked_mul(mats.len())
            .ok_or_else(|| "audio encoder cross_kv total elements overflow".to_string())?;
        let _total_bytes = total_elems
            .checked_mul(4)
            .ok_or_else(|| "audio encoder cross_kv total bytes overflow".to_string())?;
        let mut any_cross_ternary = false;
        for (i, mat) in mats.iter().enumerate() {
            check_mat_shape(&format!("cross_kv.{i}"), mat, two_d, d)?;
            any_cross_ternary |= mat.is_ternary();
        }
        let _ = MetalGpu::get()?;
        work.cross_out = None;
        work.cross_kv = Some(mats);
        work.cross_kv_elems = total_elems;
        work.cross_kv_failures = 0;
        work.cross_kv_disabled = false;
        work.any_cross_ternary = any_cross_ternary;
        #[cfg(test)]
        {
            work.fail_next_cross_kv = false;
        }
        Ok(())
    }

    pub(crate) fn has_cross_kv(&self) -> bool {
        let work = self.work.lock();
        work.cross_kv.is_some() && !work.cross_kv_disabled
    }

    pub(crate) fn encode(&self, mel: &[f32]) -> Result<Buf, String> {
        let mut work = self.work.lock();
        self.run_internal(&mut work, mel, CrossOut::EncoderOnly)
            .map(|buf| buf.expect("encoder output present"))
    }

    pub(crate) fn try_encode_cross_kv(&self, mel: &[f32]) -> Option<Buf> {
        let mut work = self.work.lock();
        if work.cross_kv_disabled || work.cross_kv.is_none() {
            return None;
        }
        crate::gpu::try_run(|| {
            self.run_cross_kv_checked(&mut work, mel, CrossOut::StagingF32)
                .map(|buf| buf.expect("staging output present"))
        })
    }

    pub(crate) fn try_encode_cross_kv_device(&self, mel: &[f32], dst_f16: &MetalBuf) -> Option<()> {
        let mut work = self.work.lock();
        if work.cross_kv_disabled || work.cross_kv.is_none() {
            return None;
        }
        crate::gpu::try_run(|| {
            self.run_cross_kv_checked(&mut work, mel, CrossOut::DeviceF16(dst_f16))
                .map(drop)
        })
    }

    fn run_cross_kv_checked(
        &self,
        work: &mut Work,
        mel: &[f32],
        mode: CrossOut<'_>,
    ) -> Result<Option<Buf>, String> {
        if work.cross_kv.is_none() {
            return Err("audio encoder cross_kv is not attached".into());
        }
        if work.cross_kv_disabled {
            return Err("audio encoder cross_kv is disabled".into());
        }
        #[cfg(test)]
        if work.fail_next_cross_kv {
            work.fail_next_cross_kv = false;
            let err = "simulated audio encoder cross_kv failure".to_string();
            Self::record_cross_kv_failure(work, &err);
            return Err(err);
        }
        match self.run_internal(work, mel, mode) {
            Ok(buf) => {
                work.cross_kv_failures = 0;
                Ok(buf)
            }
            Err(err) => {
                Self::record_cross_kv_failure(work, &err);
                Err(err)
            }
        }
    }

    fn record_cross_kv_failure(work: &mut Work, error: &str) {
        work.cross_kv_failures = work.cross_kv_failures.saturating_add(1);
        if work.cross_kv_failures >= MAX_CROSS_KV_FAILURES {
            work.cross_kv_disabled = true;
            work.cross_out = None;
            crate::gpu::log_fallback(&format!(
                "disabling GPU audio encoder cross_kv after {MAX_CROSS_KV_FAILURES} consecutive failures ({error})"
            ));
        }
    }

    #[cfg(test)]
    pub(crate) fn cross_kv_available(&self) -> bool {
        let work = self.work.lock();
        work.cross_kv.is_some() && !work.cross_kv_disabled
    }

    #[cfg(test)]
    pub(crate) fn has_cross_kv_staging(&self) -> bool {
        self.work.lock().cross_out.is_some()
    }

    #[cfg(test)]
    pub(crate) fn fail_next_cross_kv(&self) {
        self.work.lock().fail_next_cross_kv = true;
    }

    #[cfg(test)]
    pub(crate) fn encode_cross_kv(&self, mel: &[f32]) -> Result<Buf, String> {
        let mut work = self.work.lock();
        if work.cross_kv.is_none() {
            return Err("audio encoder cross_kv is not attached".into());
        }
        if work.cross_kv_disabled {
            return Err("audio encoder cross_kv is disabled".into());
        }
        self.run_internal(&mut work, mel, CrossOut::StagingF32)
            .map(|buf| buf.expect("staging output present"))
    }

    #[cfg(test)]
    pub(crate) fn encode_cross_kv_device(
        &self,
        mel: &[f32],
        dst_f16: &MetalBuf,
    ) -> Result<(), String> {
        let mut work = self.work.lock();
        if work.cross_kv.is_none() {
            return Err("audio encoder cross_kv is not attached".into());
        }
        if work.cross_kv_disabled {
            return Err("audio encoder cross_kv is disabled".into());
        }
        self.run_internal(&mut work, mel, CrossOut::DeviceF16(dst_f16))
            .map(drop)
    }

    fn run_internal(
        &self,
        work: &mut Work,
        mel: &[f32],
        cross_mode: CrossOut<'_>,
    ) -> Result<Option<Buf>, String> {
        let gpu = MetalGpu::get()?;
        let t = self.cfg.positions as usize;
        let in_len = t
            .checked_mul(2)
            .ok_or_else(|| "audio encoder frames overflow".to_string())?;
        let mels = self.cfg.mels as usize;
        let d = self.cfg.d as usize;
        let ffn = self.cfg.ffn as usize;
        let mel_elems = in_len
            .checked_mul(mels)
            .ok_or_else(|| "audio encoder mel size overflows".to_string())?;
        if mel.len() != mel_elems {
            return Err(format!(
                "audio encoder mel has {} values, expected {mel_elems}",
                mel.len()
            ));
        }

        let in_d_elems = in_len
            .checked_mul(d)
            .ok_or_else(|| "audio encoder conv1 output overflows".to_string())?;
        let t_d_elems = t
            .checked_mul(d)
            .ok_or_else(|| "audio encoder hidden output overflows".to_string())?;
        let three_mels = mels * 3;
        let three_d = d * 3;
        let cols_max_elems = in_len
            .checked_mul(three_mels)
            .ok_or_else(|| "audio encoder cols1 overflows".to_string())?
            .max(
                t.checked_mul(three_d)
                    .ok_or_else(|| "audio encoder cols2 overflows".to_string())?,
            );
        let wide_max_elems = t
            .checked_mul(three_d.max(ffn))
            .ok_or_else(|| "audio encoder wide buffer overflows".to_string())?;

        Work::ensure(&mut work.mel_f32, gpu, mel_elems * 4)?;
        Work::ensure(&mut work.cols_f16, gpu, cols_max_elems * 2)?;
        Work::ensure(&mut work.conv1_f16, gpu, in_d_elems * 2)?;
        Work::ensure(&mut work.stream_f32, gpu, t_d_elems * 4)?;
        Work::ensure(&mut work.ln_f16, gpu, t_d_elems * 2)?;
        Work::ensure(&mut work.wide_f16, gpu, wide_max_elems * 2)?;
        Work::ensure(&mut work.attn_f16, gpu, t_d_elems * 2)?;
        let want_cross_kv = cross_mode.want_cross_kv();
        let need_q_scratch = self.any_ternary || (want_cross_kv && work.any_cross_ternary);
        if need_q_scratch {
            let max_q_elems = cols_max_elems.max(wide_max_elems).max(t_d_elems);
            Work::ensure(&mut work.xq_f16, gpu, max_q_elems * 2)?;
        }
        match cross_mode {
            CrossOut::EncoderOnly => Work::ensure(&mut work.out_f32, gpu, t_d_elems * 4)?,
            CrossOut::StagingF32 => {
                let want_bytes = work
                    .cross_kv_elems
                    .checked_mul(4)
                    .ok_or_else(|| "audio encoder cross_kv total bytes overflow".to_string())?;
                Work::ensure(&mut work.cross_out, gpu, want_bytes)?;
            }
            CrossOut::DeviceF16(dst) => {
                let want_bytes = work
                    .cross_kv_elems
                    .checked_mul(2)
                    .ok_or_else(|| "audio encoder cross_kv half bytes overflow".to_string())?;
                if dst.len() < want_bytes {
                    return Err(format!(
                        "audio encoder cross_kv half buffer {} < {want_bytes}",
                        dst.len()
                    ));
                }
            }
        }

        work.mel_f32.as_mut().expect("allocated").write_pod(0, mel);

        let mel_f32 = work.mel_f32.as_ref().expect("allocated");
        let cols_f16 = work.cols_f16.as_ref().expect("allocated");
        let conv1_f16 = work.conv1_f16.as_ref().expect("allocated");
        let stream_f32 = work.stream_f32.as_ref().expect("allocated");
        let ln_f16 = work.ln_f16.as_ref().expect("allocated");
        let wide_f16 = work.wide_f16.as_ref().expect("allocated");
        let attn_f16 = work.attn_f16.as_ref().expect("allocated");
        let xq_f16 = work.xq_f16.as_ref().map(|b| (b, 0));

        let cb = gpu.command_buffer()?;
        let enc = MetalGpu::compute_encoder(&cb)?;

        let c1_pipe = gpu.encoder_pipeline("conv_columns_f32_to_half", &[], &[])?;
        let c2_pipe = gpu.encoder_pipeline("conv_columns_half", &[], &[])?;
        let add_pipe = gpu.encoder_pipeline("add_f32_inplace", &[], &[])?;
        let flash_pipe = gpu.encoder_pipeline("flash_attn_whisper_half", &[], &[])?;

        let c1_params = ConvColsParams {
            in_len: in_len as u32,
            in_ch: self.cfg.mels,
            out_len: in_len as u32,
            stride: 1,
        };
        let c1_total = in_len * three_mels;
        enc.setComputePipelineState(&c1_pipe);
        set_buf(&enc, mel_f32, 0, 0);
        set_buf(&enc, cols_f16, 0, 1);
        set_bytes(&enc, &c1_params, 2);
        dispatch_tg(&enc, (c1_total.div_ceil(256), 1, 1), (256, 1, 1));

        let in_len_i32 = in_len as i32;
        let t_i32 = t as i32;
        let d_i32 = d as i32;
        let ffn_i32 = ffn as i32;
        let three_mels_i32 = three_mels as i32;
        let three_d_i32 = three_d as i32;

        gpu.encode_mat(
            &enc,
            self.conv1.weights(),
            self.conv1.bias().map(|b| (b.as_ref(), 0)),
            (cols_f16, 0),
            xq_f16,
            (conv1_f16, 0),
            GemmParams {
                m: in_len_i32,
                n: d_i32,
                k: three_mels_i32,
                valid_rows: in_len_i32,
                scale: 1.0,
                pad: [0; 3],
            },
            Epi::GeluExactHalf,
            false,
        )?;

        let c2_params = ConvColsParams {
            in_len: in_len as u32,
            in_ch: self.cfg.d,
            out_len: self.cfg.positions,
            stride: 2,
        };
        let c2_total = t * three_d;
        enc.setComputePipelineState(&c2_pipe);
        set_buf(&enc, conv1_f16, 0, 0);
        set_buf(&enc, cols_f16, 0, 1);
        set_bytes(&enc, &c2_params, 2);
        dispatch_tg(&enc, (c2_total.div_ceil(256), 1, 1), (256, 1, 1));

        gpu.encode_mat(
            &enc,
            self.conv2.weights(),
            self.conv2.bias().map(|b| (b.as_ref(), 0)),
            (cols_f16, 0),
            xq_f16,
            (stream_f32, 0),
            GemmParams {
                m: t_i32,
                n: d_i32,
                k: three_d_i32,
                valid_rows: t_i32,
                scale: 1.0,
                pad: [0; 3],
            },
            Epi::GeluExactFloat,
            false,
        )?;

        let td_u32 = u32::try_from(t_d_elems)
            .map_err(|_| "audio encoder stream elements overflow u32".to_string())?;
        enc.setComputePipelineState(&add_pipe);
        set_buf(&enc, &self.static_buf, self.embed_off, 0);
        set_buf(&enc, stream_f32, 0, 1);
        set_bytes(&enc, &td_u32, 2);
        dispatch_tg(&enc, (t_d_elems.div_ceil(256), 1, 1), (256, 1, 1));

        let flash_params = FlashAttnParams {
            t: self.cfg.positions,
            d: self.cfg.d,
            heads: self.cfg.heads,
            scale: 1.0 / 64.0f32.sqrt(),
        };

        for layer in &self.layers {
            let static_b = &self.static_buf;
            let gemm_step = |x_in: (&MetalBuf, usize),
                             mat: &Mat,
                             n_i32: i32,
                             k_i32: i32,
                             dst: (&MetalBuf, usize),
                             epi: Epi|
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
                        scale: 1.0,
                        pad: [0; 3],
                    },
                    epi,
                    false,
                )
            };

            gpu.encode_layernorm(
                &enc,
                (stream_f32, 0),
                (static_b, layer.norm_attn_w),
                Some((static_b, layer.norm_attn_b)),
                (ln_f16, 0),
                t,
                d,
                layer.norm_attn_eps,
                false,
            )?;
            gemm_step(
                (ln_f16, 0),
                &layer.qkv,
                three_d_i32,
                d_i32,
                (wide_f16, 0),
                Epi::Store,
            )?;

            enc.setComputePipelineState(&flash_pipe);
            set_buf(&enc, wide_f16, 0, 0);
            set_buf(&enc, attn_f16, 0, 1);
            set_bytes(&enc, &flash_params, 2);
            dispatch_tg(
                &enc,
                (t.div_ceil(32), self.cfg.heads as usize, 1),
                (128, 1, 1),
            );

            gemm_step(
                (attn_f16, 0),
                &layer.out,
                d_i32,
                d_i32,
                (stream_f32, 0),
                Epi::Residual,
            )?;

            gpu.encode_layernorm(
                &enc,
                (stream_f32, 0),
                (static_b, layer.norm_ffn_w),
                Some((static_b, layer.norm_ffn_b)),
                (ln_f16, 0),
                t,
                d,
                layer.norm_ffn_eps,
                false,
            )?;
            gemm_step(
                (ln_f16, 0),
                &layer.fc1,
                ffn_i32,
                d_i32,
                (wide_f16, 0),
                Epi::GeluExactHalf,
            )?;
            gemm_step(
                (wide_f16, 0),
                &layer.fc2,
                d_i32,
                ffn_i32,
                (stream_f32, 0),
                Epi::Residual,
            )?;
        }

        let static_b = &self.static_buf;
        match cross_mode {
            CrossOut::EncoderOnly => {
                let out_f32 = work.out_f32.as_ref().expect("allocated");
                gpu.encode_layernorm(
                    &enc,
                    (stream_f32, 0),
                    (static_b, self.final_norm_w),
                    Some((static_b, self.final_norm_b)),
                    (out_f32, 0),
                    t,
                    d,
                    self.final_norm_eps,
                    true,
                )?;
            }
            CrossOut::StagingF32 | CrossOut::DeviceF16(_) => {
                gpu.encode_layernorm(
                    &enc,
                    (stream_f32, 0),
                    (static_b, self.final_norm_w),
                    Some((static_b, self.final_norm_b)),
                    (ln_f16, 0),
                    t,
                    d,
                    self.final_norm_eps,
                    false,
                )?;
                if work.any_cross_ternary {
                    let xq = xq_f16.expect("allocated").0;
                    gpu.encode_quantize_g128_half(&enc, (ln_f16, 0), (xq, 0), t, d)?;
                }
                let cross_mats = work.cross_kv.as_ref().expect("checked");
                let (cross_target, elem_bytes, epi) = match cross_mode {
                    CrossOut::DeviceF16(dst) => (dst, 2usize, Epi::Store),
                    CrossOut::StagingF32 => (
                        work.cross_out.as_ref().expect("allocated"),
                        4usize,
                        Epi::Float,
                    ),
                    CrossOut::EncoderOnly => unreachable!(),
                };
                let two_d = d * 2;
                let two_d_i32 =
                    i32::try_from(two_d).map_err(|_| "cross_kv 2*d overflows i32".to_string())?;
                let layer_bytes = t * two_d * elem_bytes;
                let params = GemmParams {
                    m: t_i32,
                    n: two_d_i32,
                    k: d_i32,
                    valid_rows: t_i32,
                    scale: 1.0,
                    pad: [0; 3],
                };
                for (i, mat) in cross_mats.iter().enumerate() {
                    let dst_off = i * layer_bytes;
                    let bias = mat.bias().map(|b| (b.as_ref(), 0));
                    match mat.weights() {
                        LayerWeights::F16(w) => {
                            gpu.encode_gemm(
                                &enc,
                                (ln_f16, 0),
                                (w, 0),
                                bias,
                                (cross_target, dst_off),
                                params,
                                epi,
                                false,
                            )?;
                        }
                        LayerWeights::Int8 {
                            codes,
                            scales,
                            group_shift,
                        } => {
                            gpu.encode_gemm_int8(
                                &enc,
                                (ln_f16, 0),
                                (codes, 0),
                                (scales, 0),
                                *group_shift,
                                bias,
                                (cross_target, dst_off),
                                params,
                                epi,
                                false,
                            )?;
                        }
                        LayerWeights::Ternary { codes, scales } => {
                            let x_in = xq_f16.expect("allocated");
                            gpu.encode_gemm_ternary_raw(
                                &enc,
                                x_in,
                                (codes, 0),
                                (scales, 0),
                                bias,
                                (cross_target, dst_off),
                                params,
                                epi,
                                false,
                            )?;
                        }
                    }
                }
            }
        }

        enc.finish();
        let gpu_sec = MetalGpu::commit(cb).wait()?;
        if profile_enabled() {
            crate::log(&format!(
                "metal audio_encoder t={t} layers={} cross_kv={} gpu={:.2}ms",
                self.layers.len(),
                want_cross_kv,
                gpu_sec * 1000.0
            ));
        }

        match cross_mode {
            CrossOut::EncoderOnly => {
                let out_f32 = work.out_f32.as_ref().expect("allocated");
                let mut out = Buf::scratch(t_d_elems);
                out_f32.read_pod(0, &mut out);
                Ok(Some(out))
            }
            CrossOut::StagingF32 => {
                let cross_out = work.cross_out.as_ref().expect("allocated");
                let mut out = Buf::scratch(work.cross_kv_elems);
                cross_out.read_pod(0, &mut out);
                Ok(Some(out))
            }
            CrossOut::DeviceF16(_) => Ok(None),
        }
    }
}

#[derive(Clone, Copy)]
enum CrossOut<'a> {
    EncoderOnly,
    StagingF32,
    DeviceF16(&'a MetalBuf),
}

impl CrossOut<'_> {
    const fn want_cross_kv(self) -> bool {
        !matches!(self, Self::EncoderOnly)
    }
}
