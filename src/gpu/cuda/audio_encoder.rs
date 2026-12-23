//! Native NVIDIA CUDA Tensor Core AudioEncoder (Whisper / Voxtral / MOSS).

use super::{
    profile_enabled, CudaBuf, CudaEvent, CudaGpu, CudaGraphExec, CudaKind, CudaLayer, CudaProfiler,
    CudaStream, PinnedBuf, FLAG_GELU, FLAG_QKV,
};
use crate::cpu::buf::Buf;
use crate::gpu::audio_encoder::{Cfg, LayerUpload};
use crate::gpu::encoder::Mat;
use crate::models::parts::silence::Thinned;
use parking_lot::Mutex;
use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;

const HEAD_DIM: u32 = 64;
const MAX_CROSS_KV_FAILURES: u32 = 3;

struct NormBuf {
    w: Arc<CudaBuf>,
    b: Arc<CudaBuf>,
    eps: f32,
}

struct LayerCuda {
    norm_attn: NormBuf,
    norm_ffn: NormBuf,
    qkv: CudaLayer,
    out: CudaLayer,
    fc1: CudaLayer,
    fc2: CudaLayer,
}

struct CrossKvCuda {
    layers: Vec<CudaLayer>,
    kv_bytes: usize,
    total_elems: usize,
    total_bytes: usize,
    f16_slice_bytes: usize,
    staging: Option<PinnedBuf>,
    resident_f16: Option<CudaBuf>,
}

struct Act {
    mel: CudaBuf,
    conv_h: CudaBuf,
    stream: CudaBuf,
    buf1: CudaBuf,
    buf2: CudaBuf,
    wide: CudaBuf,
    xq: CudaBuf,
    xs: CudaBuf,
    /// Packed `[row_map (t u32), pos_map (t u32)]` for thinned silence.
    thin_meta: CudaBuf,
}

#[derive(Clone, Copy)]
struct EncPlan {
    in_frames: u32,
    conv2_rows: u32,
    t: u32,
    thin_rows_ptr: u64,
    thin_pos_ptr: u64,
    bias_first: i32,
    bias_end: i32,
    bias_log: f32,
}

struct State {
    stream: CudaStream,
    wait_ev: CudaEvent,
    ready_ev: CudaEvent,
    pinned_mel: PinnedBuf,
    pinned_out: PinnedBuf,
    pinned_thin: PinnedBuf,
    encode_graph: Option<CudaGraphExec>,
    cross_f16_graph: Option<CudaGraphExec>,
    cross_kv: Option<CrossKvCuda>,
    cross_kv_failures: u32,
    cross_kv_disabled: bool,
    #[cfg(test)]
    fail_next_cross_kv: bool,
}

/// Resident native CUDA Whisper-style audio encoder.
pub(crate) struct CudaAudioEncoder {
    gpu: &'static CudaGpu,
    cfg: Cfg,
    frames: u32,
    mel_cells: usize,
    mel_bytes: usize,
    conv1: CudaLayer,
    conv2: CudaLayer,
    embed: Arc<CudaBuf>,
    layers: Vec<LayerCuda>,
    final_norm: NormBuf,
    act: Act,
    state: Mutex<State>,
}

impl fmt::Debug for CudaAudioEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaAudioEncoder")
            .field("mels", &self.cfg.mels)
            .field("positions", &self.cfg.positions)
            .field("d", &self.cfg.d)
            .field("heads", &self.cfg.heads)
            .field("ffn", &self.cfg.ffn)
            .field("layers", &self.layers.len())
            .finish_non_exhaustive()
    }
}

fn check_mat(who: &str, mat: &Mat, want_n: u32, want_k: u32) -> Result<CudaLayer, String> {
    if mat.n() != want_n || mat.k() != want_k {
        return Err(format!(
            "audio encoder {who} shape {}x{}, expected {want_n}x{want_k}",
            mat.n(),
            mat.k()
        ));
    }
    let layer = mat.as_cuda()?.clone();
    if matches!(layer.kind, CudaKind::Ternary { .. }) {
        return Err(format!(
            "audio encoder {who} ternary weights are unsupported"
        ));
    }
    if layer.rows() != want_n || layer.cols() != want_k {
        return Err(format!(
            "audio encoder {who} cuda shape {}x{} != {want_n}x{want_k}",
            layer.rows(),
            layer.cols()
        ));
    }
    Ok(layer)
}

impl CudaAudioEncoder {
    pub(crate) fn build(
        cfg: Cfg,
        conv1: Mat,
        conv2: Mat,
        embed_positions: &[f32],
        uploads: Vec<LayerUpload<'_>>,
        final_norm: (&[f32], &[f32], f32),
    ) -> Result<Self, String> {
        let gpu = CudaGpu::get()?;
        gpu.check_alive()?;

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
        let cells =
            usize::try_from(td).map_err(|_| "audio encoder shape overflows usize".to_string())?;
        let mel_elems = frames
            .checked_mul(mels)
            .ok_or_else(|| format!("audio encoder mel shape {frames}x{mels} overflows"))?;
        let mel_cells = usize::try_from(mel_elems)
            .map_err(|_| "audio encoder mel shape overflows usize".to_string())?;
        let d_usize = d as usize;
        let three_mels = 3u32
            .checked_mul(mels)
            .ok_or_else(|| format!("audio encoder conv1 width 3x{mels} overflows"))?;
        let three_d = 3u32
            .checked_mul(d)
            .ok_or_else(|| format!("audio encoder qkv width 3x{d} overflows"))?;

        let conv1_c = check_mat("conv1", &conv1, d, three_mels)?;
        let conv2_c = check_mat("conv2", &conv2, d, three_d)?;

        if embed_positions.len() != cells {
            return Err(format!(
                "audio encoder embed_positions has {} values, expected {cells}",
                embed_positions.len()
            ));
        }
        if final_norm.0.len() != d_usize || final_norm.1.len() != d_usize {
            return Err("audio encoder final norm does not match hidden size".into());
        }

        let mut layers = Vec::with_capacity(uploads.len());
        for (i, layer) in uploads.into_iter().enumerate() {
            if layer.norm_attn.0.len() != d_usize
                || layer.norm_attn.1.len() != d_usize
                || layer.norm_ffn.0.len() != d_usize
                || layer.norm_ffn.1.len() != d_usize
            {
                return Err(format!(
                    "audio encoder layer {i} norm does not match hidden size"
                ));
            }
            layers.push(LayerCuda {
                norm_attn: NormBuf {
                    w: gpu.upload_weight_bytes(bytemuck::cast_slice(layer.norm_attn.0))?,
                    b: gpu.upload_weight_bytes(bytemuck::cast_slice(layer.norm_attn.1))?,
                    eps: layer.norm_attn.2,
                },
                norm_ffn: NormBuf {
                    w: gpu.upload_weight_bytes(bytemuck::cast_slice(layer.norm_ffn.0))?,
                    b: gpu.upload_weight_bytes(bytemuck::cast_slice(layer.norm_ffn.1))?,
                    eps: layer.norm_ffn.2,
                },
                qkv: check_mat(&format!("layer {i} qkv"), &layer.qkv, three_d, d)?,
                out: check_mat(&format!("layer {i} out"), &layer.out, d, d)?,
                fc1: check_mat(&format!("layer {i} fc1"), &layer.fc1, ffn, d)?,
                fc2: check_mat(&format!("layer {i} fc2"), &layer.fc2, d, ffn)?,
            });
        }

        let embed = gpu.upload_weight_bytes(bytemuck::cast_slice(embed_positions))?;
        let final_norm = NormBuf {
            w: gpu.upload_weight_bytes(bytemuck::cast_slice(final_norm.0))?,
            b: gpu.upload_weight_bytes(bytemuck::cast_slice(final_norm.1))?,
            eps: final_norm.2,
        };

        let conv_h_elems = frames
            .checked_mul(d)
            .ok_or_else(|| "audio encoder conv_h overflows".to_string())?;
        let wide_cols = three_d.max(ffn).max(2 * d);
        let conv1_wide = frames
            .checked_mul(three_mels)
            .ok_or_else(|| "audio encoder conv1_cols overflows".to_string())?;
        let conv2_wide = t
            .checked_mul(three_d)
            .ok_or_else(|| "audio encoder conv2_cols overflows".to_string())?;
        let t_wide = t
            .checked_mul(wide_cols)
            .ok_or_else(|| "audio encoder wide overflows".to_string())?;
        let wide_elems = conv1_wide.max(conv2_wide).max(t_wide);

        let xq_elems = wide_elems.max(td);
        let xs_conv1 = frames
            .checked_mul(three_mels.div_ceil(32))
            .ok_or_else(|| "audio encoder xs_conv1 overflows".to_string())?;
        let xs_t = t
            .checked_mul(wide_cols.div_ceil(32))
            .ok_or_else(|| "audio encoder xs_t overflows".to_string())?;
        let xs_elems = xs_conv1.max(xs_t);

        let f32_bytes = |elems: u32, what: &str| -> Result<usize, String> {
            usize::try_from(elems)
                .ok()
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| format!("audio encoder {what} bytes overflow"))
        };
        let mel_bytes = f32_bytes(mel_elems, "mel")?;
        let out_bytes = f32_bytes(td, "out")?;

        let thin_meta_bytes = (t as usize)
            .checked_mul(8)
            .ok_or_else(|| "audio encoder thin_meta bytes overflow".to_string())?;
        let act = Act {
            mel: gpu.alloc_dev(mel_bytes)?,
            conv_h: gpu.alloc_dev(f32_bytes(conv_h_elems, "conv_h")?)?,
            stream: gpu.alloc_dev(out_bytes)?,
            buf1: gpu.alloc_dev(out_bytes)?,
            buf2: gpu.alloc_dev(out_bytes)?,
            wide: gpu.alloc_dev(f32_bytes(wide_elems, "wide")?)?,
            xq: gpu.alloc_dev(
                usize::try_from(xq_elems)
                    .map_err(|_| "audio encoder xq bytes overflow".to_string())?,
            )?,
            xs: gpu.alloc_dev(f32_bytes(xs_elems, "xs")?)?,
            thin_meta: gpu.alloc_dev(thin_meta_bytes.max(16))?,
        };

        let stream = gpu.create_stream()?;
        let wait_ev = gpu.create_event(false)?;
        let ready_ev = gpu.create_event(false)?;
        let pinned_mel = gpu.alloc_pinned(mel_bytes.max(256))?;
        let pinned_out = gpu.alloc_pinned(out_bytes.max(256))?;
        let pinned_thin = gpu.alloc_pinned(thin_meta_bytes.max(256))?;

        Ok(Self {
            gpu,
            cfg,
            frames,
            mel_cells,
            mel_bytes,
            conv1: conv1_c,
            conv2: conv2_c,
            embed,
            layers,
            final_norm,
            act,
            state: Mutex::new(State {
                stream,
                wait_ev,
                ready_ev,
                pinned_mel,
                pinned_out,
                pinned_thin,
                encode_graph: None,
                cross_f16_graph: None,
                cross_kv: None,
                cross_kv_failures: 0,
                cross_kv_disabled: false,
                #[cfg(test)]
                fail_next_cross_kv: false,
            }),
        })
    }

    pub(crate) fn attach_cross_kv(&self, mats: Vec<Mat>) -> Result<(), String> {
        let mut state = self.state.lock();
        state.cross_f16_graph = None;
        if mats.is_empty() {
            state.cross_kv = None;
            state.cross_kv_failures = 0;
            state.cross_kv_disabled = false;
            #[cfg(test)]
            {
                state.fail_next_cross_kv = false;
            }
            return Ok(());
        }
        let t = self.cfg.positions;
        let d = self.cfg.d;
        let two_d = 2u32
            .checked_mul(d)
            .ok_or_else(|| format!("audio encoder cross_kv width 2x{d} overflows"))?;
        let kv_elems_u32 = t
            .checked_mul(two_d)
            .ok_or_else(|| format!("audio encoder cross_kv shape {t}x{two_d} overflows"))?;
        let kv_elems = usize::try_from(kv_elems_u32)
            .map_err(|_| "audio encoder cross_kv shape overflows usize".to_string())?;
        let kv_bytes = kv_elems
            .checked_mul(4)
            .ok_or_else(|| "audio encoder cross_kv bytes overflow".to_string())?;
        let f16_slice_bytes = kv_elems
            .checked_mul(2)
            .ok_or_else(|| "audio encoder cross_kv f16 bytes overflow".to_string())?;
        let total_elems = kv_elems
            .checked_mul(mats.len())
            .ok_or_else(|| "audio encoder cross_kv total elems overflow".to_string())?;
        let total_bytes = kv_bytes
            .checked_mul(mats.len())
            .ok_or_else(|| "audio encoder cross_kv total bytes overflow".to_string())?;

        let mut layers = Vec::with_capacity(mats.len());
        for (i, mat) in mats.iter().enumerate() {
            layers.push(check_mat(&format!("cross_kv {i}"), mat, two_d, d)?);
        }

        self.gpu.set_current()?;
        let resident_f16 = f16_slice_bytes
            .checked_mul(layers.len())
            .and_then(|bytes| self.gpu.alloc_dev(bytes.max(16)).ok());
        state.cross_kv = Some(CrossKvCuda {
            layers,
            kv_bytes,
            total_elems,
            total_bytes,
            f16_slice_bytes,
            staging: None,
            resident_f16,
        });
        state.cross_kv_failures = 0;
        state.cross_kv_disabled = false;
        #[cfg(test)]
        {
            state.fail_next_cross_kv = false;
        }
        Ok(())
    }

    pub(crate) fn encode(&self, mel: &[f32]) -> Result<Buf, String> {
        let mut state = self.state.lock();
        self.run_encode(&mut state, mel, None)
    }

    #[cfg(test)]
    pub(crate) fn encode_thinned(
        &self,
        mel: &[f32],
        thin: Option<&Thinned>,
    ) -> Result<Buf, String> {
        let mut state = self.state.lock();
        self.run_encode(&mut state, mel, thin)
    }

    pub(crate) fn try_encode_cross_kv(&self, mel: &[f32]) -> Option<Buf> {
        let mut state = self.state.lock();
        if !cross_kv_available(&state) {
            return None;
        }
        self.run_cross_kv_checked(&mut state, mel).ok()
    }

    /// Runs encoder + cross-KV projections and keeps `[layers, t, 2*d]` `f16`
    /// results resident on CUDA VRAM (`(device_ptr, t, d, decoder_layers, ready_ev)`).
    /// When `thin` is `Some`, runs only the thinned silence positions (`t < positions`)
    /// with per-key `ln(count)` attention biases.
    #[allow(clippy::type_complexity)]
    pub(crate) fn encode_cross_kv_resident_f16(
        &self,
        mel: &[f32],
        thin: Option<&Thinned>,
    ) -> Result<(u64, u32, u32, usize, Option<*mut c_void>), String> {
        self.gpu.check_alive()?;
        if mel.len() != self.mel_cells {
            return Err(format!(
                "audio encoder mel has {} values, expected {}",
                mel.len(),
                self.mel_cells
            ));
        }
        self.gpu.set_current()?;
        let mut state = self.state.lock();
        if state.cross_kv_disabled {
            return Err("audio encoder cross_kv is disabled".into());
        }
        let num_layers = state
            .cross_kv
            .as_ref()
            .ok_or_else(|| "audio encoder cross_kv is not attached".to_string())?
            .layers
            .len();

        #[cfg(test)]
        if state.fail_next_cross_kv {
            state.fail_next_cross_kv = false;
            let err = "simulated audio encoder cross_kv failure".to_string();
            record_cross_kv_failure(&mut state, &err);
            return Err(err);
        }

        let total_f16_bytes = {
            let cross = state.cross_kv.as_mut().expect("cross_kv present");
            if cross.resident_f16.is_none() {
                let bytes = cross
                    .f16_slice_bytes
                    .checked_mul(cross.layers.len())
                    .ok_or_else(|| "audio encoder cross_kv f16 total bytes overflow".to_string())?;
                cross.resident_f16 = Some(self.gpu.alloc_dev(bytes)?);
            }
            cross.resident_f16.as_ref().expect("allocated").ptr()
        };

        let result = self.run_cross_kv_f16_inner(&mut state, mel, thin, total_f16_bytes);
        match result {
            Ok((ready_ev, t)) => {
                state.cross_kv_failures = 0;
                Ok((total_f16_bytes, t, self.cfg.d, num_layers, ready_ev))
            }
            Err(err) => {
                record_cross_kv_failure(&mut state, &err);
                Err(err)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn has_cross_kv(&self) -> bool {
        self.state.lock().cross_kv.is_some()
    }

    #[cfg(test)]
    pub(crate) fn cross_kv_available(&self) -> bool {
        let state = self.state.lock();
        cross_kv_available(&state)
    }

    #[cfg(test)]
    pub(crate) fn has_cross_kv_staging(&self) -> bool {
        self.state
            .lock()
            .cross_kv
            .as_ref()
            .is_some_and(|cross| cross.staging.is_some())
    }

    #[cfg(test)]
    pub(crate) fn fail_next_cross_kv(&self) {
        let mut state = self.state.lock();
        state.fail_next_cross_kv = true;
    }

    #[cfg(test)]
    pub(crate) fn encode_cross_kv(&self, mel: &[f32]) -> Result<Buf, String> {
        let mut state = self.state.lock();
        self.run_cross_kv_checked(&mut state, mel)
    }

    fn prepare_inputs(
        &self,
        state: &mut State,
        mel: &[f32],
        thin: Option<&Thinned>,
    ) -> Result<EncPlan, String> {
        self.gpu.check_alive()?;
        if mel.len() != self.mel_cells {
            return Err(format!(
                "audio encoder mel has {} values, expected {}",
                mel.len(),
                self.mel_cells
            ));
        }
        self.gpu.set_current()?;
        let stream = state.stream.raw();
        let Some(thin) = thin else {
            state
                .pinned_mel
                .as_mut_bytes(self.mel_bytes)
                .copy_from_slice(bytemuck::cast_slice(mel));
            let in_ptr = state.pinned_mel.as_ptr();
            self.gpu
                .upload_htod_async(self.act.mel.ptr(), in_ptr, self.mel_bytes, stream)?;
            return Ok(EncPlan {
                in_frames: self.frames,
                conv2_rows: self.cfg.positions,
                t: self.cfg.positions,
                thin_rows_ptr: 0,
                thin_pos_ptr: 0,
                bias_first: 0,
                bias_end: 0,
                bias_log: 0.0,
            });
        };

        let mels = self.cfg.mels as usize;
        let short = thin.features(mel, mels);
        let in_frames_usize = short.len() / mels;
        if short.len() != in_frames_usize * mels
            || in_frames_usize == 0
            || in_frames_usize > self.frames as usize
            || !in_frames_usize.is_multiple_of(2)
        {
            return Err(format!(
                "audio encoder thinned mel frames {in_frames_usize} invalid for max {}",
                self.frames
            ));
        }
        let in_frames = in_frames_usize as u32;
        let conv2_rows = in_frames / 2;
        let t_usize = thin.positions.len();
        if t_usize == 0 || t_usize > self.cfg.positions as usize {
            return Err(format!(
                "audio encoder thinned positions {t_usize} invalid for max {}",
                self.cfg.positions
            ));
        }
        let counts = thin.counts;
        if counts.first > counts.end || counts.end > t_usize {
            return Err("audio encoder thinned counts range invalid".into());
        }

        let short_bytes = short.len() * 4;
        state
            .pinned_mel
            .as_mut_bytes(short_bytes)
            .copy_from_slice(bytemuck::cast_slice(&short));
        let in_ptr = state.pinned_mel.as_ptr();
        self.gpu
            .upload_htod_async(self.act.mel.ptr(), in_ptr, short_bytes, stream)?;

        let row_bytes = t_usize * 4;
        let total_thin_bytes = row_bytes * 2;
        {
            let dst = state.pinned_thin.as_mut_bytes(total_thin_bytes);
            let (rows_b, pos_b) = dst.split_at_mut(row_bytes);
            let rows_u32: &mut [u32] = bytemuck::cast_slice_mut(rows_b);
            let pos_u32: &mut [u32] = bytemuck::cast_slice_mut(pos_b);
            for (i, &pos) in thin.positions.iter().enumerate() {
                let r = thin.row(i);
                if r >= conv2_rows as usize || pos >= self.cfg.positions as usize {
                    return Err("audio encoder thinned index out of range".into());
                }
                rows_u32[i] = r as u32;
                pos_u32[i] = pos as u32;
            }
        }
        let thin_host_ptr = state.pinned_thin.as_ptr();
        let thin_dev_ptr = self.act.thin_meta.ptr();
        self.gpu
            .upload_htod_async(thin_dev_ptr, thin_host_ptr, total_thin_bytes, stream)?;

        Ok(EncPlan {
            in_frames,
            conv2_rows,
            t: t_usize as u32,
            thin_rows_ptr: thin_dev_ptr,
            thin_pos_ptr: thin_dev_ptr + row_bytes as u64,
            bias_first: counts.first as i32,
            bias_end: counts.end as i32,
            bias_log: counts.log,
        })
    }

    fn launch_encoder_body(
        &self,
        state: &mut State,
        plan: &EncPlan,
        prof: &mut CudaProfiler,
    ) -> Result<(), String> {
        let stream = state.stream.raw();
        if profile_enabled() || plan.thin_rows_ptr != 0 {
            return self.record_encoder_pass(stream, plan, prof);
        }
        if let Some(exec) = &state.encode_graph {
            return self.gpu.launch_graph(exec, stream);
        }
        let mut no_prof = CudaProfiler::new();
        match self.gpu.capture_graph(stream, || {
            self.record_encoder_pass(stream, plan, &mut no_prof)
        }) {
            Ok(Some(exec)) => {
                self.gpu.launch_graph(&exec, stream)?;
                state.encode_graph = Some(exec);
                Ok(())
            }
            Ok(None) | Err(_) => self.record_encoder_pass(stream, plan, &mut no_prof),
        }
    }

    fn run_encode(
        &self,
        state: &mut State,
        mel: &[f32],
        thin: Option<&Thinned>,
    ) -> Result<Buf, String> {
        let plan = self.prepare_inputs(state, mel, thin)?;
        let mut prof = CudaProfiler::new();
        self.launch_encoder_body(state, &plan, &mut prof)?;
        if profile_enabled() {
            prof.mark(self.gpu, state.stream.raw(), "end");
        }

        let stream = state.stream.raw();
        let wait_ev = state.wait_ev.raw();
        let out_ptr = state.pinned_out.as_mut_ptr();
        let out_elems = (plan.t as usize) * (self.cfg.d as usize);
        let out_bytes = out_elems * 4;
        self.gpu
            .download_dtoh_async(out_ptr, self.act.buf1.ptr(), out_bytes, stream)?;
        self.gpu
            .wait_stream(stream, wait_ev, "cuda audio encoder")?;
        if profile_enabled() {
            prof.report(self.gpu);
        }

        let mut out = Buf::scratch(out_elems);
        out.copy_from_slice(state.pinned_out.as_f32_slice(out_elems));
        Ok(out)
    }

    fn run_cross_kv_checked(&self, state: &mut State, mel: &[f32]) -> Result<Buf, String> {
        if state.cross_kv.is_none() {
            return Err("audio encoder cross_kv is not attached".into());
        }
        if state.cross_kv_disabled {
            return Err("audio encoder cross_kv is disabled".into());
        }
        #[cfg(test)]
        if state.fail_next_cross_kv {
            state.fail_next_cross_kv = false;
            let err = "simulated audio encoder cross_kv failure".to_string();
            record_cross_kv_failure(state, &err);
            return Err(err);
        }
        match self.run_cross_kv_inner(state, mel) {
            Ok(buf) => {
                state.cross_kv_failures = 0;
                Ok(buf)
            }
            Err(err) => {
                record_cross_kv_failure(state, &err);
                Err(err)
            }
        }
    }

    fn run_cross_kv_inner(&self, state: &mut State, mel: &[f32]) -> Result<Buf, String> {
        let cross = state
            .cross_kv
            .as_mut()
            .ok_or("audio encoder cross_kv is not attached")?;
        if cross.staging.is_none() {
            cross.staging = Some(self.gpu.alloc_pinned(cross.total_bytes.max(256))?);
        }
        let plan = self.prepare_inputs(state, mel, None)?;
        let mut prof = CudaProfiler::new();
        self.launch_encoder_body(state, &plan, &mut prof)?;

        let stream = state.stream.raw();
        let wait_ev = state.wait_ev.raw();
        let t = self.cfg.positions;

        // Re-split borrow cleanly across cross_kv staging and layers.
        {
            let cross = state
                .cross_kv
                .as_mut()
                .ok_or_else(|| "audio encoder cross_kv is not attached".to_string())?;
            let host_base = cross.staging.as_mut().expect("allocated").as_mut_ptr();
            let mut quantized_gshift: Option<u32> = None;
            for (idx, mat) in cross.layers.iter().enumerate() {
                prof.mark(self.gpu, stream, "cross_kv");
                match &mat.kind {
                    CudaKind::Int8 { group_shift, .. } => {
                        if quantized_gshift != Some(*group_shift) {
                            self.gpu.launch_quantize_i8(
                                stream,
                                self.act.buf1.ptr(),
                                self.act.xq.ptr(),
                                self.act.xs.ptr(),
                                t,
                                mat.k,
                                *group_shift,
                                false,
                            )?;
                            quantized_gshift = Some(*group_shift);
                        }
                        self.gpu.encode_prequant_gemm(
                            stream,
                            mat,
                            self.act.xq.ptr(),
                            self.act.xs.ptr(),
                            self.act.wide.ptr(),
                            t,
                            0,
                        )?;
                    }
                    _ => {
                        self.gpu.encode_layer_gemm(
                            stream,
                            mat,
                            self.act.buf1.ptr(),
                            self.act.xq.ptr(),
                            self.act.xs.ptr(),
                            self.act.wide.ptr(),
                            t,
                            0,
                        )?;
                    }
                }
                // SAFETY: `host_base` has `cross.total_bytes >= (idx + 1) * cross.kv_bytes`.
                let dst = unsafe { host_base.add(idx * cross.kv_bytes) };
                self.gpu
                    .download_dtoh_async(dst, self.act.wide.ptr(), cross.kv_bytes, stream)?;
            }
            if profile_enabled() {
                prof.mark(self.gpu, stream, "end");
            }
        }
        self.gpu
            .wait_stream(stream, wait_ev, "cuda audio encoder cross_kv")?;
        if profile_enabled() {
            prof.report(self.gpu);
        }

        let cross = state.cross_kv.as_ref().expect("cross_kv present");
        let mut out = Buf::scratch(cross.total_elems);
        let staging = cross.staging.as_ref().expect("allocated");
        out.copy_from_slice(staging.as_f32_slice(cross.total_elems));
        Ok(out)
    }

    fn run_cross_kv_f16_inner(
        &self,
        state: &mut State,
        mel: &[f32],
        thin: Option<&Thinned>,
        base_f16_ptr: u64,
    ) -> Result<(Option<*mut c_void>, u32), String> {
        let plan = self.prepare_inputs(state, mel, thin)?;
        let stream = state.stream.raw();
        let wait_ev = state.wait_ev.raw();
        let ready_ev = state.ready_ev.raw();
        let t = plan.t;
        let t_f16_slice_bytes = (t as usize) * (2 * self.cfg.d as usize) * 2;

        let record_all = |prof: &mut CudaProfiler| -> Result<(), String> {
            self.record_encoder_pass(stream, &plan, prof)?;
            let cross = state
                .cross_kv
                .as_ref()
                .ok_or_else(|| "audio encoder cross_kv is not attached".to_string())?;
            let mut quantized_gshift: Option<u32> = None;
            for (idx, mat) in cross.layers.iter().enumerate() {
                prof.mark(self.gpu, stream, "cross_kv_f16");
                let slice_ptr = base_f16_ptr
                    .checked_add((idx * t_f16_slice_bytes) as u64)
                    .ok_or_else(|| "cross_kv f16 pointer overflow".to_string())?;
                match &mat.kind {
                    CudaKind::Int8 { group_shift, .. } => {
                        if quantized_gshift != Some(*group_shift) {
                            self.gpu.launch_quantize_i8(
                                stream,
                                self.act.buf1.ptr(),
                                self.act.xq.ptr(),
                                self.act.xs.ptr(),
                                t,
                                mat.k,
                                *group_shift,
                                false,
                            )?;
                            quantized_gshift = Some(*group_shift);
                        }
                        self.gpu.encode_prequant_gemm_f16out(
                            stream,
                            mat,
                            self.act.xq.ptr(),
                            self.act.xs.ptr(),
                            slice_ptr,
                            self.act.wide.ptr(),
                            t,
                            0,
                        )?;
                    }
                    _ => {
                        self.gpu.encode_layer_gemm_f16out(
                            stream,
                            mat,
                            self.act.buf1.ptr(),
                            self.act.xq.ptr(),
                            self.act.xs.ptr(),
                            slice_ptr,
                            self.act.wide.ptr(),
                            t,
                            0,
                        )?;
                    }
                }
            }
            Ok(())
        };

        let mut prof = CudaProfiler::new();
        if profile_enabled() || plan.thin_rows_ptr != 0 {
            record_all(&mut prof)?;
            if profile_enabled() {
                prof.mark(self.gpu, stream, "end");
            }
        } else if let Some(exec) = &state.cross_f16_graph {
            self.gpu.launch_graph(exec, stream)?;
        } else {
            let mut no_prof = CudaProfiler::new();
            match self.gpu.capture_graph(stream, || record_all(&mut no_prof)) {
                Ok(Some(exec)) => {
                    self.gpu.launch_graph(&exec, stream)?;
                    state.cross_f16_graph = Some(exec);
                }
                Ok(None) | Err(_) => record_all(&mut no_prof)?,
            }
        }

        if !profile_enabled() && self.gpu.supports_stream_wait_event() {
            self.gpu.record_event(ready_ev, stream)?;
            Ok((Some(ready_ev), t))
        } else {
            self.gpu
                .wait_stream(stream, wait_ev, "cuda audio encoder cross_kv f16")?;
            if profile_enabled() {
                prof.report(self.gpu);
            }
            Ok((None, t))
        }
    }

    fn record_encoder_pass(
        &self,
        stream: *mut c_void,
        plan: &EncPlan,
        prof: &mut CudaProfiler,
    ) -> Result<(), String> {
        let fns = self.gpu.fns();
        let t = plan.t;
        let d = self.cfg.d;
        let heads = self.cfg.heads;
        let mels = self.cfg.mels;

        // Conv1: conv_columns(mel -> wide) + gemm(conv1, FLAG_GELU) -> conv_h
        prof.mark(self.gpu, stream, "conv1_cols");
        launch_conv_columns(
            self.gpu,
            stream,
            self.act.mel.ptr(),
            self.act.wide.ptr(),
            plan.in_frames,
            mels,
            plan.in_frames,
            1,
        )?;
        prof.mark(self.gpu, stream, "conv1_gemm");
        self.gpu.encode_layer_gemm(
            stream,
            &self.conv1,
            self.act.wide.ptr(),
            self.act.xq.ptr(),
            self.act.xs.ptr(),
            self.act.conv_h.ptr(),
            plan.in_frames,
            FLAG_GELU,
        )?;

        // Conv2: conv_columns(conv_h -> wide, stride=2) + gemm(conv2, FLAG_GELU) -> stream (or buf2 when thinned)
        prof.mark(self.gpu, stream, "conv2_cols");
        launch_conv_columns(
            self.gpu,
            stream,
            self.act.conv_h.ptr(),
            self.act.wide.ptr(),
            plan.in_frames,
            d,
            plan.conv2_rows,
            2,
        )?;
        prof.mark(self.gpu, stream, "conv2_gemm");
        let conv2_dst = if plan.thin_rows_ptr != 0 {
            self.act.buf2.ptr()
        } else {
            self.act.stream.ptr()
        };
        self.gpu.encode_layer_gemm(
            stream,
            &self.conv2,
            self.act.wide.ptr(),
            self.act.xq.ptr(),
            self.act.xs.ptr(),
            conv2_dst,
            plan.conv2_rows,
            FLAG_GELU,
        )?;

        if let Some(first) = self.layers.first() {
            if plan.thin_rows_ptr != 0 {
                // Fused gather(buf2) + embed_positions[pos_map] + layer0.norm_attn (+ quantize)
                record_gather_embed_ln_gemm(
                    self.gpu,
                    stream,
                    &self.act,
                    self.embed.ptr(),
                    plan.thin_rows_ptr,
                    plan.thin_pos_ptr,
                    &first.norm_attn,
                    &first.qkv,
                    self.act.wide.ptr(),
                    t,
                    d,
                    prof,
                )?;
            } else {
                // Fused residual(embed_positions) + layer0.norm_attn (+ quantize when needed)
                record_add_embed_ln_gemm(
                    self.gpu,
                    stream,
                    &self.act,
                    self.embed.ptr(),
                    &first.norm_attn,
                    &first.qkv,
                    self.act.wide.ptr(),
                    t,
                    d,
                    prof,
                )?;
            }
            self.record_layer_body(stream, first, plan, prof)?;
            for layer in &self.layers[1..] {
                record_ln_gemm(
                    self.gpu,
                    stream,
                    &self.act,
                    self.act.stream.ptr(),
                    self.act.buf1.ptr(),
                    &layer.norm_attn,
                    &layer.qkv,
                    self.act.wide.ptr(),
                    t,
                    d,
                    prof,
                )?;
                self.record_layer_body(stream, layer, plan, prof)?;
            }
        } else if plan.thin_rows_ptr != 0 {
            // 0-layer thinned edge case: gather conv2 + embed_positions into stream before ln_final.
            prof.mark(self.gpu, stream, "gather_embed");
            let td = t * d;
            let mut a_c = self.act.buf2.ptr();
            let mut a_e = self.embed.ptr();
            let mut a_rm = plan.thin_rows_ptr;
            let mut a_pm = plan.thin_pos_ptr;
            let mut a_s = self.act.stream.ptr();
            let mut a_r = t as i32;
            let mut a_d = d as i32;
            let mut args = [
                (&raw mut a_c).cast(),
                (&raw mut a_e).cast(),
                (&raw mut a_rm).cast(),
                (&raw mut a_pm).cast(),
                (&raw mut a_s).cast(),
                (&raw mut a_r).cast(),
                (&raw mut a_d).cast(),
            ];
            self.gpu.launch_kernel(
                fns.gather_add_embed_f32,
                (td.div_ceil(256), 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
        } else {
            // 0-layer edge case: still add embed_positions to stream before ln_final.
            prof.mark(self.gpu, stream, "add_embed");
            let td = t * d;
            let mut a_x = self.act.stream.ptr();
            let mut a_y = self.embed.ptr();
            let mut a_n = td as i32;
            let mut args = [
                (&raw mut a_x).cast(),
                (&raw mut a_y).cast(),
                (&raw mut a_n).cast(),
            ];
            self.gpu.launch_kernel(
                fns.add_f32_inplace,
                (td.div_ceil(256), 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
        }

        // ln_final: stream -> buf1
        prof.mark(self.gpu, stream, "ln_final");
        let mut a_x = self.act.stream.ptr();
        let mut a_w = self.final_norm.w.ptr();
        let mut a_b = self.final_norm.b.ptr();
        let mut a_y = self.act.buf1.ptr();
        let mut a_r = t as i32;
        let mut a_d = d as i32;
        let mut a_eps = self.final_norm.eps;
        let mut args = [
            (&raw mut a_x).cast(),
            (&raw mut a_w).cast(),
            (&raw mut a_b).cast(),
            (&raw mut a_y).cast(),
            (&raw mut a_r).cast(),
            (&raw mut a_d).cast(),
            (&raw mut a_eps).cast(),
        ];
        let _ = heads;
        self.gpu.launch_kernel(
            fns.layer_norm_f32,
            (t, 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )
    }

    fn record_layer_body(
        &self,
        stream: *mut c_void,
        layer: &LayerCuda,
        plan: &EncPlan,
        prof: &mut CudaProfiler,
    ) -> Result<(), String> {
        let fns = self.gpu.fns();
        let t = plan.t;
        let d = self.cfg.d;
        let heads = self.cfg.heads;

        // FlashAttention: wide (qkv) -> buf2
        prof.mark(self.gpu, stream, "flash_attn");
        {
            let mut a_qkv = self.act.wide.ptr();
            let mut a_out = self.act.buf2.ptr();
            let mut a_t = t as i32;
            let mut a_d = d as i32;
            let mut a_h = heads as i32;
            let mut a_bf = plan.bias_first;
            let mut a_be = plan.bias_end;
            let mut a_bl = plan.bias_log;
            let mut args = [
                (&raw mut a_qkv).cast(),
                (&raw mut a_out).cast(),
                (&raw mut a_t).cast(),
                (&raw mut a_d).cast(),
                (&raw mut a_h).cast(),
                (&raw mut a_bf).cast(),
                (&raw mut a_be).cast(),
                (&raw mut a_bl).cast(),
            ];
            self.gpu.launch_kernel(
                fns.flash_attn_f16_tc,
                (t.div_ceil(64), heads, 1),
                (128, 1, 1),
                stream,
                &mut args,
            )?;
        }

        // Out projection: buf2 -> buf1
        prof.mark(self.gpu, stream, "out_gemm");
        self.gpu.encode_layer_gemm(
            stream,
            &layer.out,
            self.act.buf2.ptr(),
            self.act.xq.ptr(),
            self.act.xs.ptr(),
            self.act.buf1.ptr(),
            t,
            0,
        )?;

        // Fused residual_add(stream += buf1) + norm_ffn (+ quantize when needed) -> fc1 (FLAG_GELU)
        record_res_ln_gemm(
            self.gpu,
            stream,
            &self.act,
            &layer.norm_ffn,
            &layer.fc1,
            self.act.wide.ptr(),
            t,
            d,
            FLAG_GELU,
            prof,
        )?;

        // fc2: wide -> buf1
        prof.mark(self.gpu, stream, "fc2_gemm");
        self.gpu.encode_layer_gemm(
            stream,
            &layer.fc2,
            self.act.wide.ptr(),
            self.act.xq.ptr(),
            self.act.xs.ptr(),
            self.act.buf1.ptr(),
            t,
            0,
        )?;

        // stream += buf1
        prof.mark(self.gpu, stream, "res");
        let td = t * d;
        let mut a_x = self.act.stream.ptr();
        let mut a_y = self.act.buf1.ptr();
        let mut a_n = td as i32;
        let mut args = [
            (&raw mut a_x).cast(),
            (&raw mut a_y).cast(),
            (&raw mut a_n).cast(),
        ];
        self.gpu.launch_kernel(
            fns.add_f32_inplace,
            (td.div_ceil(256), 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )
    }
}

fn cross_kv_available(state: &State) -> bool {
    state.cross_kv.is_some() && !state.cross_kv_disabled
}

fn record_cross_kv_failure(state: &mut State, error: &str) {
    state.cross_kv_failures = state.cross_kv_failures.saturating_add(1);
    if state.cross_kv_failures >= MAX_CROSS_KV_FAILURES && !state.cross_kv_disabled {
        state.cross_kv_disabled = true;
        state.cross_f16_graph = None;
        if let Some(cross) = state.cross_kv.as_mut() {
            cross.resident_f16 = None;
            cross.staging = None;
        }
        crate::gpu::log_fallback(&format!(
            "audio encoder cross_kv failed {MAX_CROSS_KV_FAILURES} times ({error}); disabling fused cross_kv"
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_conv_columns(
    gpu: &CudaGpu,
    stream: *mut c_void,
    src: u64,
    dst: u64,
    frames: u32,
    channels: u32,
    out_frames: u32,
    stride: u32,
) -> Result<(), String> {
    let total = out_frames
        .checked_mul(channels)
        .ok_or_else(|| "conv_columns total overflows".to_string())?;
    let mut a_x = src;
    let mut a_y = dst;
    let mut a_f = frames as i32;
    let mut a_c = channels as i32;
    let mut a_of = out_frames as i32;
    let mut a_st = stride as i32;
    let mut args = [
        (&raw mut a_x).cast(),
        (&raw mut a_y).cast(),
        (&raw mut a_f).cast(),
        (&raw mut a_c).cast(),
        (&raw mut a_of).cast(),
        (&raw mut a_st).cast(),
    ];
    gpu.launch_kernel(
        gpu.fns().conv_columns_f32,
        (total.div_ceil(256), 1, 1),
        (256, 1, 1),
        stream,
        &mut args,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_gather_embed_ln_gemm(
    gpu: &CudaGpu,
    stream: *mut c_void,
    act: &Act,
    embed_ptr: u64,
    row_map_ptr: u64,
    pos_map_ptr: u64,
    norm: &NormBuf,
    mat: &CudaLayer,
    out_ptr: u64,
    t: u32,
    d: u32,
    prof: &mut CudaProfiler,
) -> Result<(), String> {
    if let Some(gs) = mat.group_shift() {
        prof.mark(gpu, stream, "gather_embed_ln_quant");
        let mut a_c = act.buf2.ptr();
        let mut a_e = embed_ptr;
        let mut a_rm = row_map_ptr;
        let mut a_pm = pos_map_ptr;
        let mut a_s = act.stream.ptr();
        let mut a_w = norm.w.ptr();
        let mut a_b = norm.b.ptr();
        let mut a_yq = act.xq.ptr();
        let mut a_ys = act.xs.ptr();
        let mut a_r = t as i32;
        let mut a_d = d as i32;
        let mut a_eps = norm.eps;
        let mut a_gs = gs as i32;
        let mut args = [
            (&raw mut a_c).cast(),
            (&raw mut a_e).cast(),
            (&raw mut a_rm).cast(),
            (&raw mut a_pm).cast(),
            (&raw mut a_s).cast(),
            (&raw mut a_w).cast(),
            (&raw mut a_b).cast(),
            (&raw mut a_yq).cast(),
            (&raw mut a_ys).cast(),
            (&raw mut a_r).cast(),
            (&raw mut a_d).cast(),
            (&raw mut a_eps).cast(),
            (&raw mut a_gs).cast(),
        ];
        gpu.launch_kernel(
            gpu.fns().gather_embed_ln_quant_i8,
            (t, 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )?;
        prof.mark(gpu, stream, "qkv_gemm");
        gpu.launch_prequant_gemm_f16out(
            stream,
            mat,
            act.xq.ptr(),
            act.xs.ptr(),
            out_ptr,
            t,
            FLAG_QKV,
        )
    } else {
        prof.mark(gpu, stream, "gather_embed_ln");
        let mut a_c = act.buf2.ptr();
        let mut a_e = embed_ptr;
        let mut a_rm = row_map_ptr;
        let mut a_pm = pos_map_ptr;
        let mut a_s = act.stream.ptr();
        let mut a_w = norm.w.ptr();
        let mut a_b = norm.b.ptr();
        let mut a_y = act.buf1.ptr();
        let mut a_r = t as i32;
        let mut a_d = d as i32;
        let mut a_eps = norm.eps;
        let mut args = [
            (&raw mut a_c).cast(),
            (&raw mut a_e).cast(),
            (&raw mut a_rm).cast(),
            (&raw mut a_pm).cast(),
            (&raw mut a_s).cast(),
            (&raw mut a_w).cast(),
            (&raw mut a_b).cast(),
            (&raw mut a_y).cast(),
            (&raw mut a_r).cast(),
            (&raw mut a_d).cast(),
            (&raw mut a_eps).cast(),
        ];
        gpu.launch_kernel(
            gpu.fns().gather_embed_ln_f32,
            (t, 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )?;
        prof.mark(gpu, stream, "qkv_gemm");
        gpu.encode_layer_gemm_f16out(
            stream,
            mat,
            act.buf1.ptr(),
            act.xq.ptr(),
            act.xs.ptr(),
            out_ptr,
            out_ptr,
            t,
            FLAG_QKV,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn record_add_embed_ln_gemm(
    gpu: &CudaGpu,
    stream: *mut c_void,
    act: &Act,
    embed_ptr: u64,
    norm: &NormBuf,
    mat: &CudaLayer,
    out_ptr: u64,
    t: u32,
    d: u32,
    prof: &mut CudaProfiler,
) -> Result<(), String> {
    if let Some(gs) = mat.group_shift() {
        prof.mark(gpu, stream, "embed_ln_quant");
        let mut a_s = act.stream.ptr();
        let mut a_e = embed_ptr;
        let mut a_w = norm.w.ptr();
        let mut a_b = norm.b.ptr();
        let mut a_yq = act.xq.ptr();
        let mut a_ys = act.xs.ptr();
        let mut a_r = t as i32;
        let mut a_d = d as i32;
        let mut a_eps = norm.eps;
        let mut a_gs = gs as i32;
        let mut args = [
            (&raw mut a_s).cast(),
            (&raw mut a_e).cast(),
            (&raw mut a_w).cast(),
            (&raw mut a_b).cast(),
            (&raw mut a_yq).cast(),
            (&raw mut a_ys).cast(),
            (&raw mut a_r).cast(),
            (&raw mut a_d).cast(),
            (&raw mut a_eps).cast(),
            (&raw mut a_gs).cast(),
        ];
        gpu.launch_kernel(
            gpu.fns().add_embed_positions_ln_quant_i8,
            (t, 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )?;
        prof.mark(gpu, stream, "qkv_gemm");
        gpu.launch_prequant_gemm_f16out(
            stream,
            mat,
            act.xq.ptr(),
            act.xs.ptr(),
            out_ptr,
            t,
            FLAG_QKV,
        )
    } else {
        prof.mark(gpu, stream, "embed_ln");
        let mut a_s = act.stream.ptr();
        let mut a_e = embed_ptr;
        let mut a_w = norm.w.ptr();
        let mut a_b = norm.b.ptr();
        let mut a_y = act.buf1.ptr();
        let mut a_r = t as i32;
        let mut a_d = d as i32;
        let mut a_eps = norm.eps;
        let mut args = [
            (&raw mut a_s).cast(),
            (&raw mut a_e).cast(),
            (&raw mut a_w).cast(),
            (&raw mut a_b).cast(),
            (&raw mut a_y).cast(),
            (&raw mut a_r).cast(),
            (&raw mut a_d).cast(),
            (&raw mut a_eps).cast(),
        ];
        gpu.launch_kernel(
            gpu.fns().add_embed_positions_ln_f32,
            (t, 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )?;
        prof.mark(gpu, stream, "qkv_gemm");
        gpu.encode_layer_gemm_f16out(
            stream,
            mat,
            act.buf1.ptr(),
            act.xq.ptr(),
            act.xs.ptr(),
            out_ptr,
            out_ptr,
            t,
            FLAG_QKV,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn record_ln_gemm(
    gpu: &CudaGpu,
    stream: *mut c_void,
    act: &Act,
    stream_ptr: u64,
    buf1_ptr: u64,
    norm: &NormBuf,
    mat: &CudaLayer,
    out_ptr: u64,
    t: u32,
    d: u32,
    prof: &mut CudaProfiler,
) -> Result<(), String> {
    if let Some(gs) = mat.group_shift() {
        prof.mark(gpu, stream, "ln_quant");
        let mut a_x = stream_ptr;
        let mut a_w = norm.w.ptr();
        let mut a_b = norm.b.ptr();
        let mut a_yq = act.xq.ptr();
        let mut a_ys = act.xs.ptr();
        let mut a_r = t as i32;
        let mut a_d = d as i32;
        let mut a_eps = norm.eps;
        let mut a_gs = gs as i32;
        let mut args = [
            (&raw mut a_x).cast(),
            (&raw mut a_w).cast(),
            (&raw mut a_b).cast(),
            (&raw mut a_yq).cast(),
            (&raw mut a_ys).cast(),
            (&raw mut a_r).cast(),
            (&raw mut a_d).cast(),
            (&raw mut a_eps).cast(),
            (&raw mut a_gs).cast(),
        ];
        gpu.launch_kernel(
            gpu.fns().ln_quant_i8,
            (t, 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )?;
        prof.mark(gpu, stream, "qkv_gemm");
        gpu.launch_prequant_gemm_f16out(
            stream,
            mat,
            act.xq.ptr(),
            act.xs.ptr(),
            out_ptr,
            t,
            FLAG_QKV,
        )
    } else {
        prof.mark(gpu, stream, "ln");
        let mut a_x = stream_ptr;
        let mut a_w = norm.w.ptr();
        let mut a_b = norm.b.ptr();
        let mut a_y = buf1_ptr;
        let mut a_r = t as i32;
        let mut a_d = d as i32;
        let mut a_eps = norm.eps;
        let mut args = [
            (&raw mut a_x).cast(),
            (&raw mut a_w).cast(),
            (&raw mut a_b).cast(),
            (&raw mut a_y).cast(),
            (&raw mut a_r).cast(),
            (&raw mut a_d).cast(),
            (&raw mut a_eps).cast(),
        ];
        gpu.launch_kernel(
            gpu.fns().layer_norm_f32,
            (t, 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )?;
        prof.mark(gpu, stream, "qkv_gemm");
        gpu.encode_layer_gemm_f16out(
            stream,
            mat,
            buf1_ptr,
            act.xq.ptr(),
            act.xs.ptr(),
            out_ptr,
            out_ptr,
            t,
            FLAG_QKV,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn record_res_ln_gemm(
    gpu: &CudaGpu,
    stream: *mut c_void,
    act: &Act,
    norm: &NormBuf,
    mat: &CudaLayer,
    out_ptr: u64,
    t: u32,
    d: u32,
    flags: i32,
    prof: &mut CudaProfiler,
) -> Result<(), String> {
    if let Some(gs) = mat.group_shift() {
        prof.mark(gpu, stream, "res_ln_quant");
        let mut a_x = act.stream.ptr();
        let mut a_br = act.buf1.ptr();
        let mut a_sc = 1.0f32;
        let mut a_w = norm.w.ptr();
        let mut a_b = norm.b.ptr();
        let mut a_yq = act.xq.ptr();
        let mut a_ys = act.xs.ptr();
        let mut a_r = t as i32;
        let mut a_d = d as i32;
        let mut a_eps = norm.eps;
        let mut a_gs = gs as i32;
        let mut args = [
            (&raw mut a_x).cast(),
            (&raw mut a_br).cast(),
            (&raw mut a_sc).cast(),
            (&raw mut a_w).cast(),
            (&raw mut a_b).cast(),
            (&raw mut a_yq).cast(),
            (&raw mut a_ys).cast(),
            (&raw mut a_r).cast(),
            (&raw mut a_d).cast(),
            (&raw mut a_eps).cast(),
            (&raw mut a_gs).cast(),
        ];
        gpu.launch_kernel(
            gpu.fns().residual_scale_ln_quant_i8,
            (t, 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )?;
        prof.mark(gpu, stream, "fc1_gemm");
        gpu.launch_prequant_gemm(stream, mat, act.xq.ptr(), act.xs.ptr(), out_ptr, t, flags)
    } else {
        prof.mark(gpu, stream, "res_ln");
        let mut a_x = act.stream.ptr();
        let mut a_br = act.buf1.ptr();
        let mut a_sc = 1.0f32;
        let mut a_w = norm.w.ptr();
        let mut a_b = norm.b.ptr();
        let mut a_y = act.buf1.ptr();
        let mut a_r = t as i32;
        let mut a_d = d as i32;
        let mut a_eps = norm.eps;
        let mut args = [
            (&raw mut a_x).cast(),
            (&raw mut a_br).cast(),
            (&raw mut a_sc).cast(),
            (&raw mut a_w).cast(),
            (&raw mut a_b).cast(),
            (&raw mut a_y).cast(),
            (&raw mut a_r).cast(),
            (&raw mut a_d).cast(),
            (&raw mut a_eps).cast(),
        ];
        gpu.launch_kernel(
            gpu.fns().residual_scale_ln_f32,
            (t, 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )?;
        prof.mark(gpu, stream, "fc1_gemm");
        gpu.encode_layer_gemm(
            stream,
            mat,
            act.buf1.ptr(),
            act.xq.ptr(),
            act.xs.ptr(),
            out_ptr,
            t,
            flags,
        )
    }
}
