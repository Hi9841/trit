//! Native NVIDIA CUDA Tensor Core FastConformer encoder.

use super::{
    profile_enabled, CudaBuf, CudaEvent, CudaGpu, CudaGraphExec, CudaKind, CudaLayer, CudaProfiler,
    CudaStream, PinnedBuf,
};
use crate::cpu::buf::Buf;
use crate::gpu::encoder::{Cfg, LayerUpload, Mat};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;

const GRAPH_CACHE_CAP: usize = 16;
const FRAME_TILE: u32 = 32;
const MEGA_FRAME_TILE: u32 = 16;
/// Above 128 frames (~10.2 s), the CUDA Graph path's BM=64 double-buffered
/// `cp.async` Tensor Core GEMM overtakes the 16-frame cooperative megakernel tile.
const FC_MEGA_MAX_FRAMES: usize = 128;
const HEADER_BYTES: usize = 16;
const FC_BAR_STRIDE_U32: usize = 32;
const FC_BAR_RESET_THRESHOLD: u32 = 0x7FFF_0000;
const FC_MEGA_SMEM_BYTES: u32 = 32 + 24_576;
const FC_CTRL_HEADER_BYTES: usize = 64;
const FC_CTRL_BYTES: usize = FC_CTRL_HEADER_BYTES + size_of::<FcMegaArgs>();
const FC_MAT_TERNARY: i32 = 0;
const FC_MAT_INT8_G128: i32 = 1;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FcMat {
    data: u64,
    scales: u64,
    bias: u64,
    kind: i32,
    has_bias: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FcLayerDesc {
    norm_w: [u64; 5],
    norm_b: [u64; 5],
    mats: [FcMat; 8],
    rel_pos: u64,
    bias_u: u64,
    bias_v: u64,
    dw: u64,
    bn_scale: u64,
    bn_shift: u64,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FcMegaArgs {
    layers_ptr: u64,
    stream_a: u64,
    stream_b: u64,
    branch: u64,
    hidden: u64,
    qkv: u64,
    wide: u64,
    gated: u64,
    xq: u64,
    xs: u64,
    lengths: u64,
    control: u64,
    bars: u64,
    input_scale: f32,
    ff_w1: f32,
    conv_w1: f32,
    norm_eps: f32,
    n_layers: i32,
    d: i32,
    f: i32,
    heads: i32,
    kernel: i32,
    _pad: i32,
}

struct FcMegaState {
    is_ternary: bool,
    grid_x: u32,
    max_frames: usize,
    layers_desc: CudaBuf,
    control: CudaBuf,
    bars: CudaBuf,
    num_bar_words: usize,
    bar_g_acc: u32,
    bars_dirty: bool,
    pinned_ctrl: PinnedBuf,
}

fn fc_mega_disabled_by_env() -> bool {
    std::env::var("TRIT_FC_MEGA")
        .ok()
        .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
}

fn build_fc_layer_descs(
    layers: &[LayerCuda],
    rel_pos: &[CudaBuf],
) -> Option<(bool, Vec<FcLayerDesc>)> {
    if layers.is_empty() || layers.len() != rel_pos.len() {
        return None;
    }
    let is_ternary = match &layers[0].mats[0].kind {
        CudaKind::Ternary { .. } => true,
        CudaKind::Int8 { group_shift: 7, .. } => false,
        _ => return None,
    };
    let mut descs = Vec::with_capacity(layers.len());
    for (layer, pos_buf) in layers.iter().zip(rel_pos.iter()) {
        let mut norm_w = [0u64; 5];
        let mut norm_b = [0u64; 5];
        for i in 0..5 {
            norm_w[i] = layer.norms[i].w.ptr();
            norm_b[i] = layer.norms[i].b.ptr();
        }
        let mut mats = [FcMat {
            data: 0,
            scales: 0,
            bias: 0,
            kind: 0,
            has_bias: 0,
        }; 8];
        for i in 0..8 {
            let m = &layer.mats[i];
            let (data, scales, kind) = match &m.kind {
                CudaKind::Ternary { codes, scales } if is_ternary => {
                    (codes.ptr(), scales.ptr(), FC_MAT_TERNARY)
                }
                CudaKind::Int8 {
                    codes,
                    scales,
                    group_shift: 7,
                } if !is_ternary => (codes.ptr(), scales.ptr(), FC_MAT_INT8_G128),
                _ => return None,
            };
            mats[i] = FcMat {
                data,
                scales,
                bias: m.bias.as_ref().map_or(0, |b| b.ptr()),
                kind,
                has_bias: i32::from(m.bias.is_some()),
            };
        }
        descs.push(FcLayerDesc {
            norm_w,
            norm_b,
            mats,
            rel_pos: pos_buf.ptr(),
            bias_u: layer.bias_u.ptr(),
            bias_v: layer.bias_v.ptr(),
            dw: layer.dw.ptr(),
            bn_scale: layer.bn_scale.ptr(),
            bn_shift: layer.bn_shift.ptr(),
        });
    }
    Some((is_ternary, descs))
}

impl FcMegaState {
    fn try_build(
        gpu: &CudaGpu,
        cfg: &Cfg,
        layers: &[LayerCuda],
        rel_pos: &[CudaBuf],
    ) -> Option<Self> {
        if fc_mega_disabled_by_env() || !gpu.supports_cooperative_launch() {
            return None;
        }
        let hd = cfg.d / cfg.heads;
        if hd != 128
            || !cfg.d.is_multiple_of(128)
            || !cfg.f.is_multiple_of(128)
            || FC_MEGA_SMEM_BYTES > gpu.max_optin_smem()
        {
            return None;
        }
        let (is_ternary, descs) = build_fc_layer_descs(layers, rel_pos)?;
        let func = if is_ternary {
            gpu.fns().fc_megakernel_ternary_hd128
        } else {
            gpu.fns().fc_megakernel_int8_hd128
        };
        gpu.set_max_dynamic_smem(func, FC_MEGA_SMEM_BYTES).ok()?;
        let occ = gpu
            .max_active_blocks_per_sm(func, 128, FC_MEGA_SMEM_BYTES)
            .ok()?;
        if occ == 0 {
            return None;
        }
        let grid_x = (gpu.sm_count() * occ.min(2)).min(1024);
        if grid_x == 0 {
            return None;
        }
        let desc_bytes = bytemuck::cast_slice(&descs);
        let layers_desc = gpu.alloc_dev(desc_bytes.len().max(16)).ok()?;
        gpu.upload_htod(&layers_desc, desc_bytes).ok()?;
        let num_bar_words = (2 + layers.len() * 17) * FC_BAR_STRIDE_U32;
        let bars = gpu
            .alloc_dev_zeroed((num_bar_words * size_of::<u32>()).max(16))
            .ok()?;
        let control = gpu.alloc_dev(FC_CTRL_BYTES).ok()?;
        let pinned_ctrl = gpu.alloc_pinned(FC_CTRL_BYTES).ok()?;
        Some(Self {
            is_ternary,
            grid_x,
            max_frames: FC_MEGA_MAX_FRAMES,
            layers_desc,
            control,
            bars,
            num_bar_words,
            bar_g_acc: 0,
            bars_dirty: false,
            pinned_ctrl,
        })
    }

    fn refresh_descs(
        &self,
        gpu: &CudaGpu,
        layers: &[LayerCuda],
        rel_pos: &[CudaBuf],
    ) -> Result<(), String> {
        let (_, descs) = build_fc_layer_descs(layers, rel_pos)
            .ok_or_else(|| "fc megakernel descriptor refresh failed".to_string())?;
        gpu.upload_htod(&self.layers_desc, bytemuck::cast_slice(&descs))
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &mut self,
        gpu: &CudaGpu,
        cfg: &Cfg,
        n_layers: usize,
        act: &Act,
        reach: u32,
        stream: *mut c_void,
    ) -> Result<u32, String> {
        if self.bars_dirty || self.bar_g_acc > FC_BAR_RESET_THRESHOLD {
            gpu.memset_d32_async(self.bars.ptr(), 0, self.num_bar_words, stream)?;
            self.bar_g_acc = 0;
            self.bars_dirty = false;
        }
        let next_g_target = self.bar_g_acc + self.grid_x;
        let mut hdr = [0u32; FC_CTRL_HEADER_BYTES / 4];
        hdr[0] = next_g_target;
        hdr[1] = reach;

        let args = FcMegaArgs {
            layers_ptr: self.layers_desc.ptr(),
            stream_a: act.input(),
            stream_b: act.b.ptr(),
            branch: act.branch.ptr(),
            hidden: act.hidden.ptr(),
            qkv: act.qkv.ptr(),
            wide: act.wide.ptr(),
            gated: act.gated.ptr(),
            xq: act.xq.ptr(),
            xs: act.xs.ptr(),
            lengths: act.a.ptr(),
            control: self.control.ptr(),
            bars: self.bars.ptr(),
            input_scale: cfg.input_scale,
            ff_w1: cfg.ff_w1,
            conv_w1: cfg.conv_w1,
            norm_eps: cfg.norm_eps,
            n_layers: n_layers as i32,
            d: cfg.d as i32,
            f: cfg.f as i32,
            heads: cfg.heads as i32,
            kernel: cfg.kernel as i32,
            _pad: 0,
        };
        let host_ctrl = self.pinned_ctrl.as_mut_bytes(FC_CTRL_BYTES);
        host_ctrl[..FC_CTRL_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
        host_ctrl[FC_CTRL_HEADER_BYTES..FC_CTRL_BYTES].copy_from_slice(bytemuck::bytes_of(&args));

        let func = if self.is_ternary {
            gpu.fns().fc_megakernel_ternary_hd128
        } else {
            gpu.fns().fc_megakernel_int8_hd128
        };
        self.bars_dirty = true;
        gpu.upload_htod_async(
            self.control.ptr(),
            self.pinned_ctrl.as_ptr(),
            FC_CTRL_BYTES,
            stream,
        )?;
        let mut a_args = self.control.ptr() + FC_CTRL_HEADER_BYTES as u64;
        let mut kargs: [*mut c_void; 1] = [(&raw mut a_args).cast()];
        gpu.launch_cooperative_kernel(
            func,
            (self.grid_x, 1, 1),
            (128, 1, 1),
            FC_MEGA_SMEM_BYTES,
            stream,
            &mut kargs,
        )?;
        Ok(next_g_target)
    }

    fn finish_launch(&mut self, committed_target: u32) {
        self.bar_g_acc = committed_target;
        self.bars_dirty = false;
    }
}

struct NormBuf {
    w: Arc<CudaBuf>,
    b: Arc<CudaBuf>,
}

struct LayerCuda {
    norms: [NormBuf; 5],
    mats: [CudaLayer; 8],
    rel_k: CudaLayer,
    bias_u: Arc<CudaBuf>,
    bias_v: Arc<CudaBuf>,
    dw: Arc<CudaBuf>,
    bn_scale: Arc<CudaBuf>,
    bn_shift: Arc<CudaBuf>,
}

struct Act {
    cap: u32,
    a: CudaBuf,
    b: CudaBuf,
    branch: CudaBuf,
    hidden: CudaBuf,
    qkv: CudaBuf,
    ctx: CudaBuf,
    wide: CudaBuf,
    gated: CudaBuf,
    xq: CudaBuf,
    xs: CudaBuf,
}

impl Act {
    fn alloc(gpu: &CudaGpu, cfg: &Cfg, cap: u32) -> Result<Self, String> {
        let cap_usize = cap as usize;
        let d = cfg.d as usize;
        let f = cfg.f as usize;
        let bytes = |rows: usize, cols: usize, elem: usize, what: &str| -> Result<usize, String> {
            rows.checked_mul(cols)
                .and_then(|c| c.checked_mul(elem))
                .ok_or_else(|| format!("cuda encoder {what} overflows"))
        };
        let td = bytes(cap_usize, d, 4, "stream")?;
        let tf = bytes(cap_usize, f, 4, "hidden")?;
        let t3d = bytes(cap_usize, d * 3, 4, "qkv")?;
        let t2d = bytes(cap_usize, d * 2, 4, "wide")?;
        let xq_cols = f.max(d);
        let t_xq = bytes(cap_usize, xq_cols, 1, "xq")?;
        let t_xs = bytes(cap_usize, xq_cols.div_ceil(32), 4, "xs")?;

        Ok(Self {
            cap,
            a: gpu.alloc_dev(
                td.checked_add(HEADER_BYTES)
                    .ok_or("encoder input overflow")?,
            )?,
            b: gpu.alloc_dev(td)?,
            branch: gpu.alloc_dev(td)?,
            hidden: gpu.alloc_dev(tf)?,
            qkv: gpu.alloc_dev(t3d)?,
            ctx: gpu.alloc_dev(td)?,
            wide: gpu.alloc_dev(t2d)?,
            gated: gpu.alloc_dev(td)?,
            xq: gpu.alloc_dev(t_xq)?,
            xs: gpu.alloc_dev(t_xs)?,
        })
    }

    fn input(&self) -> u64 {
        self.a.ptr() + HEADER_BYTES as u64
    }
}

struct State {
    stream: CudaStream,
    wait_ev: CudaEvent,
    act: Act,
    reach: u32,
    d_sine: Option<CudaBuf>,
    d_rel_xq: Option<CudaBuf>,
    d_rel_xs: Option<CudaBuf>,
    rel_pos: Vec<CudaBuf>,
    pinned_in: Option<PinnedBuf>,
    pinned_out: Option<PinnedBuf>,
    graphs: VecDeque<(u32, CudaGraphExec)>,
    mega: Option<FcMegaState>,
}

/// Resident native CUDA FastConformer encoder.
pub(crate) struct CudaEncoder {
    gpu: &'static CudaGpu,
    cfg: Cfg,
    layers: Vec<LayerCuda>,
    state: Mutex<State>,
}

impl fmt::Debug for CudaEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaEncoder")
            .field("d", &self.cfg.d)
            .field("f", &self.cfg.f)
            .field("heads", &self.cfg.heads)
            .field("layers", &self.layers.len())
            .finish_non_exhaustive()
    }
}

fn check_mat_dims(who: &str, mat: &Mat, want_n: u32, want_k: u32) -> Result<(), String> {
    if mat.n() != want_n || mat.k() != want_k {
        return Err(format!(
            "cuda encoder {who} shape {}x{}, expected {want_n}x{want_k}",
            mat.n(),
            mat.k()
        ));
    }
    Ok(())
}

impl CudaEncoder {
    pub(crate) fn build(
        cfg: Cfg,
        uploads: Vec<LayerUpload<'_>>,
        sine: &[f32],
        reach: u32,
    ) -> Result<Self, String> {
        let gpu = CudaGpu::get()?;
        gpu.check_alive()?;
        if cfg.d == 0 || cfg.heads == 0 || !cfg.d.is_multiple_of(cfg.heads) {
            return Err("encoder heads do not divide the hidden size".into());
        }
        let hd = cfg.d / cfg.heads;
        if hd > 512 {
            return Err(format!(
                "cuda encoder head dim {hd} exceeds supported limit 512"
            ));
        }
        if cfg.kernel == 0 || cfg.f == 0 {
            return Err("cuda encoder kernel or ffn size is zero".into());
        }

        let d_usize = cfg.d as usize;
        let f_usize = cfg.f as usize;
        let three_d = cfg
            .d
            .checked_mul(3)
            .ok_or_else(|| "cuda encoder 3*d overflows".to_string())?;
        let two_d = cfg
            .d
            .checked_mul(2)
            .ok_or_else(|| "cuda encoder 2*d overflows".to_string())?;
        let expect_dw = (cfg.kernel as usize)
            .checked_mul(d_usize)
            .ok_or_else(|| "cuda encoder dw shape overflows".to_string())?;

        let mut layers = Vec::with_capacity(uploads.len());
        for (li, upload) in uploads.into_iter().enumerate() {
            if upload.mats.len() != 8 {
                return Err("encoder layer is missing a weight".into());
            }
            if upload.dw.len() != expect_dw
                || upload.bn_scale.len() != d_usize
                || upload.bn_shift.len() != d_usize
                || upload.bias_u.len() != d_usize
                || upload.bias_v.len() != d_usize
            {
                return Err("encoder conv weights do not match the config".into());
            }

            let expected_shapes = [
                ("ff1_up", cfg.f, cfg.d),
                ("ff1_down", cfg.d, cfg.f),
                ("qkv", three_d, cfg.d),
                ("o", cfg.d, cfg.d),
                ("conv_pw1", two_d, cfg.d),
                ("conv_pw2", cfg.d, cfg.d),
                ("ff2_up", cfg.f, cfg.d),
                ("ff2_down", cfg.d, cfg.f),
            ];
            let mut cuda_mats = Vec::with_capacity(8);
            for (mat, (who, wn, wk)) in upload.mats.iter().zip(expected_shapes) {
                check_mat_dims(&format!("layer {li} {who}"), mat, wn, wk)?;
                let cl = mat.as_cuda()?.clone();
                if cl.rows() != wn || cl.cols() != wk {
                    return Err(format!(
                        "cuda encoder layer {li} {who} mismatch {}x{} != {wn}x{wk}",
                        cl.rows(),
                        cl.cols()
                    ));
                }
                cuda_mats.push(cl);
            }
            let mats: [CudaLayer; 8] = cuda_mats
                .try_into()
                .map_err(|_| "encoder layer mat count mismatch".to_string())?;

            check_mat_dims(&format!("layer {li} rel_k"), &upload.rel_k, cfg.d, cfg.d)?;
            let rel_k = upload.rel_k.as_cuda()?.clone();

            let mut norm_vec = Vec::with_capacity(5);
            for (ni, (w, b)) in upload.norms.into_iter().enumerate() {
                if w.len() != d_usize || b.len() != d_usize {
                    return Err(format!(
                        "encoder layer {li} norm {ni} does not match the hidden size"
                    ));
                }
                norm_vec.push(NormBuf {
                    w: gpu.upload_weight_bytes(bytemuck::cast_slice(w))?,
                    b: gpu.upload_weight_bytes(bytemuck::cast_slice(b))?,
                });
            }
            let norms: [NormBuf; 5] = norm_vec
                .try_into()
                .map_err(|_| "encoder layer norm count mismatch".to_string())?;

            layers.push(LayerCuda {
                norms,
                mats,
                rel_k,
                bias_u: gpu.upload_weight_bytes(bytemuck::cast_slice(upload.bias_u))?,
                bias_v: gpu.upload_weight_bytes(bytemuck::cast_slice(upload.bias_v))?,
                dw: gpu.upload_weight_bytes(bytemuck::cast_slice(upload.dw))?,
                bn_scale: gpu.upload_weight_bytes(bytemuck::cast_slice(upload.bn_scale))?,
                bn_shift: gpu.upload_weight_bytes(bytemuck::cast_slice(upload.bn_shift))?,
            });
        }

        // Validate FFN/hidden alignments before launching fused quant kernels.
        let _ = f_usize;
        let stream = gpu.create_stream()?;
        let wait_ev = gpu.create_event(false)?;
        let cap = 256u32;
        let act = Act::alloc(gpu, &cfg, cap)?;

        let mut state = State {
            stream,
            wait_ev,
            act,
            reach: 0,
            d_sine: None,
            d_rel_xq: None,
            d_rel_xs: None,
            rel_pos: Vec::new(),
            pinned_in: None,
            pinned_out: None,
            graphs: VecDeque::new(),
            mega: None,
        };
        project_rel(gpu, &cfg, &layers, &mut state, reach, sine)?;
        state.mega = FcMegaState::try_build(gpu, &cfg, &layers, &state.rel_pos);

        Ok(Self {
            gpu,
            cfg,
            layers,
            state: Mutex::new(state),
        })
    }

    pub(crate) fn encode(
        &self,
        x: &[f32],
        frames: usize,
        sine: impl Fn(usize) -> Vec<f32>,
    ) -> Result<Buf, String> {
        self.gpu.check_alive()?;
        if frames == 0 {
            return Ok(Buf::scratch(0));
        }
        let active = u32::try_from(frames).map_err(|_| format!("encoder has {frames} frames"))?;
        let tile = if !profile_enabled()
            && self
                .state
                .lock()
                .mega
                .as_ref()
                .is_some_and(|m| frames <= m.max_frames)
        {
            MEGA_FRAME_TILE
        } else {
            FRAME_TILE
        };
        let rows = active
            .checked_next_multiple_of(tile)
            .ok_or("encoder frame count overflow")?;
        self.encode_rows(x, active, rows, sine)
    }

    fn encode_rows(
        &self,
        x: &[f32],
        active: u32,
        t: u32,
        sine: impl Fn(usize) -> Vec<f32>,
    ) -> Result<Buf, String> {
        if active == 0 || active > t || t > i32::MAX as u32 {
            return Err("invalid encoder frame count".into());
        }
        let frames = active as usize;
        let d = self.cfg.d as usize;
        let cells = frames
            .checked_mul(d)
            .ok_or_else(|| format!("encoder input {frames}x{d} overflows"))?;
        if x.len() < cells {
            return Err(format!(
                "encoder input has {} values, needs {cells}",
                x.len()
            ));
        }
        let io_bytes = cells
            .checked_mul(4)
            .ok_or_else(|| "encoder i/o bytes overflow".to_string())?;
        let upload_bytes = (t as usize)
            .checked_mul(d)
            .and_then(|cells| cells.checked_mul(4))
            .and_then(|bytes| bytes.checked_add(HEADER_BYTES))
            .ok_or("encoder padded input overflow")?;

        self.gpu.set_current()?;
        let mut state = self.state.lock();

        if frames > state.reach as usize + 1 {
            let reach = (frames - 1)
                .max(self.cfg.min_reach as usize)
                .max((state.reach as usize).saturating_mul(2));
            let reach = u32::try_from(reach).map_err(|_| format!("position reach {reach}"))?;
            let table = sine(reach as usize);
            project_rel(self.gpu, &self.cfg, &self.layers, &mut state, reach, &table)?;
            if let Some(mega) = &state.mega {
                mega.refresh_descs(self.gpu, &self.layers, &state.rel_pos)?;
            }
        }

        if t > state.act.cap {
            let next_cap = t.max(state.act.cap.saturating_mul(2));
            state.act = Act::alloc(self.gpu, &self.cfg, next_cap)?;
            state.graphs.clear();
        }

        ensure_pinned(self.gpu, &mut state.pinned_in, upload_bytes)?;
        ensure_pinned(self.gpu, &mut state.pinned_out, io_bytes)?;

        let in_ptr = {
            let pin = state.pinned_in.as_mut().expect("pinned_in allocated");
            let (header, data) = pin.as_mut_bytes(upload_bytes).split_at_mut(HEADER_BYTES);
            header.copy_from_slice(bytemuck::cast_slice(&[active, t, 0, 0]));
            data[..io_bytes].copy_from_slice(bytemuck::cast_slice(&x[..cells]));
            data[io_bytes..].fill(0);
            pin.as_ptr()
        };

        let stream = state.stream.raw();
        let wait_ev = state.wait_ev.raw();
        self.gpu
            .upload_htod_async(state.act.a.ptr(), in_ptr, upload_bytes, stream)?;

        let mut prof = CudaProfiler::new();
        let use_mega =
            !profile_enabled() && state.mega.as_ref().is_some_and(|m| frames <= m.max_frames);
        let mut mega_target = None;
        if use_mega {
            let State {
                act, reach, mega, ..
            } = &mut *state;
            let mega = mega.as_mut().expect("mega checked");
            mega_target =
                Some(mega.launch(self.gpu, &self.cfg, self.layers.len(), act, *reach, stream)?);
        } else if profile_enabled() {
            record_compute(
                self.gpu,
                &self.cfg,
                &self.layers,
                &state.act,
                &state.rel_pos,
                state.reach,
                stream,
                t,
                &mut prof,
            )?;
        } else if let Some(pos) = state.graphs.iter().position(|(gt, _)| *gt == t) {
            let entry = state.graphs.remove(pos).expect("graph index valid");
            let rc_res = self.gpu.launch_graph(&entry.1, stream);
            state.graphs.push_back(entry);
            rc_res?;
        } else {
            let mut no_prof = CudaProfiler::new();
            match self.gpu.capture_graph(stream, || {
                record_compute(
                    self.gpu,
                    &self.cfg,
                    &self.layers,
                    &state.act,
                    &state.rel_pos,
                    state.reach,
                    stream,
                    t,
                    &mut no_prof,
                )
            }) {
                Ok(Some(exec)) => {
                    self.gpu.launch_graph(&exec, stream)?;
                    if state.graphs.len() >= GRAPH_CACHE_CAP {
                        state.graphs.pop_front();
                    }
                    state.graphs.push_back((t, exec));
                }
                Ok(None) | Err(_) => {
                    record_compute(
                        self.gpu,
                        &self.cfg,
                        &self.layers,
                        &state.act,
                        &state.rel_pos,
                        state.reach,
                        stream,
                        t,
                        &mut no_prof,
                    )?;
                }
            }
        }

        let out_ptr = if self.layers.len().is_multiple_of(2) {
            state.act.input()
        } else {
            state.act.b.ptr()
        };
        let out_host = state
            .pinned_out
            .as_mut()
            .expect("pinned_out allocated")
            .as_mut_ptr();
        self.gpu
            .download_dtoh_async(out_host, out_ptr, io_bytes, stream)?;
        self.gpu
            .wait_stream(stream, wait_ev, "cuda fastconformer")?;
        if let (Some(target), Some(mega)) = (mega_target, state.mega.as_mut()) {
            mega.finish_launch(target);
        }

        if profile_enabled() {
            prof.report(self.gpu);
        }

        let mut out = Buf::scratch(cells);
        out.copy_from_slice(
            state
                .pinned_out
                .as_ref()
                .expect("pinned_out allocated")
                .as_f32_slice(cells),
        );
        Ok(out)
    }
}

fn ensure_pinned(gpu: &CudaGpu, slot: &mut Option<PinnedBuf>, bytes: usize) -> Result<(), String> {
    let need = bytes.max(256);
    if slot.as_ref().is_none_or(|b| b.cap() < need) {
        *slot = Some(gpu.alloc_pinned(need.next_power_of_two())?);
    }
    Ok(())
}

fn project_rel(
    gpu: &CudaGpu,
    cfg: &Cfg,
    layers: &[LayerCuda],
    state: &mut State,
    reach: u32,
    sine: &[f32],
) -> Result<(), String> {
    let rows = reach
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| format!("position reach {reach} overflows"))?;
    let rows_usize = rows as usize;
    let d_usize = cfg.d as usize;
    let expect = rows_usize
        .checked_mul(d_usize)
        .ok_or_else(|| format!("position table {rows}x{d_usize} overflows"))?;
    if sine.len() != expect {
        return Err(format!(
            "position table has {} values, expected {expect}",
            sine.len()
        ));
    }
    let bytes = expect
        .checked_mul(4)
        .ok_or_else(|| "position table bytes overflow".to_string())?;

    if state.d_sine.as_ref().is_none_or(|b| b.bytes() < bytes) {
        state.d_sine = Some(gpu.alloc_dev(bytes)?);
    }
    let need_rel_quant = layers.iter().any(|l| l.rel_k.group_shift().is_some());
    if need_rel_quant {
        let xq_bytes = expect;
        let xs_bytes = rows_usize
            .checked_mul(d_usize.div_ceil(32))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "rel_k quant scratch overflows".to_string())?;
        if state.d_rel_xq.as_ref().is_none_or(|b| b.bytes() < xq_bytes) {
            state.d_rel_xq = Some(gpu.alloc_dev(xq_bytes)?);
        }
        if state.d_rel_xs.as_ref().is_none_or(|b| b.bytes() < xs_bytes) {
            state.d_rel_xs = Some(gpu.alloc_dev(xs_bytes)?);
        }
    }
    state.graphs.clear();
    state.reach = 0;
    if state.rel_pos.len() != layers.len() || state.rel_pos.iter().any(|b| b.bytes() < bytes) {
        let mut bufs = Vec::with_capacity(layers.len());
        for _ in 0..layers.len() {
            bufs.push(gpu.alloc_dev(bytes)?);
        }
        state.rel_pos = bufs;
    }

    gpu.set_current()?;
    gpu.upload_htod(
        state.d_sine.as_ref().expect("d_sine allocated"),
        bytemuck::cast_slice(sine),
    )?;
    gpu.wait_stream(
        std::ptr::null_mut(),
        state.wait_ev.raw(),
        "cuda position table upload",
    )?;
    let stream = state.stream.raw();
    let d_sine = state.d_sine.as_ref().expect("d_sine allocated").ptr();
    let d_xq = state.d_rel_xq.as_ref().map_or(0, CudaBuf::ptr);
    let d_xs = state.d_rel_xs.as_ref().map_or(0, CudaBuf::ptr);
    for (layer, out_buf) in layers.iter().zip(state.rel_pos.iter()) {
        gpu.encode_layer_gemm(
            stream,
            &layer.rel_k,
            d_sine,
            d_xq,
            d_xs,
            out_buf.ptr(),
            rows,
            0,
        )?;
    }
    gpu.wait_stream(stream, state.wait_ev.raw(), "cuda rel_k project")?;
    state.reach = reach;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_ln_gemm(
    gpu: &CudaGpu,
    stream: *mut c_void,
    act: &Act,
    stream_ptr: u64,
    norm_ptr: u64,
    norm_wb: &NormBuf,
    mat: &CudaLayer,
    out_ptr: u64,
    t: u32,
    d: u32,
    eps: f32,
    prof: &mut CudaProfiler,
) -> Result<(), String> {
    if let Some(gs) = mat.group_shift() {
        prof.mark(gpu, stream, "ln_quant");
        let mut a_x = stream_ptr;
        let mut a_w = norm_wb.w.ptr();
        let mut a_b = norm_wb.b.ptr();
        let mut a_yq = act.xq.ptr();
        let mut a_ys = act.xs.ptr();
        let mut a_r = t as i32;
        let mut a_d = d as i32;
        let mut a_eps = eps;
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
        prof.mark(gpu, stream, "gemm");
        gpu.launch_prequant_gemm(stream, mat, act.xq.ptr(), act.xs.ptr(), out_ptr, t, 0)
    } else {
        prof.mark(gpu, stream, "ln");
        let mut a_x = stream_ptr;
        let mut a_w = norm_wb.w.ptr();
        let mut a_b = norm_wb.b.ptr();
        let mut a_y = norm_ptr;
        let mut a_r = t as i32;
        let mut a_d = d as i32;
        let mut a_eps = eps;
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
        prof.mark(gpu, stream, "gemm");
        gpu.encode_layer_gemm(
            stream,
            mat,
            norm_ptr,
            act.xq.ptr(),
            act.xs.ptr(),
            out_ptr,
            t,
            0,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn record_res_ln_f32(
    gpu: &CudaGpu,
    stream: *mut c_void,
    stream_ptr: u64,
    branch_ptr: u64,
    scale: f32,
    norm_wb: &NormBuf,
    norm_ptr: u64,
    t: u32,
    d: u32,
    eps: f32,
    prof: &mut CudaProfiler,
) -> Result<(), String> {
    prof.mark(gpu, stream, "res_ln");
    let mut a_x = stream_ptr;
    let mut a_br = branch_ptr;
    let mut a_sc = scale;
    let mut a_w = norm_wb.w.ptr();
    let mut a_b = norm_wb.b.ptr();
    let mut a_y = norm_ptr;
    let mut a_r = t as i32;
    let mut a_d = d as i32;
    let mut a_eps = eps;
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
    )
}

#[allow(clippy::too_many_arguments)]
fn record_res_ln_gemm(
    gpu: &CudaGpu,
    stream: *mut c_void,
    act: &Act,
    stream_ptr: u64,
    branch_ptr: u64,
    scale: f32,
    norm_wb: &NormBuf,
    norm_ptr: u64,
    mat: &CudaLayer,
    out_ptr: u64,
    t: u32,
    d: u32,
    eps: f32,
    prof: &mut CudaProfiler,
) -> Result<(), String> {
    if let Some(gs) = mat.group_shift() {
        prof.mark(gpu, stream, "res_ln_quant");
        let mut a_x = stream_ptr;
        let mut a_br = branch_ptr;
        let mut a_sc = scale;
        let mut a_w = norm_wb.w.ptr();
        let mut a_b = norm_wb.b.ptr();
        let mut a_yq = act.xq.ptr();
        let mut a_ys = act.xs.ptr();
        let mut a_r = t as i32;
        let mut a_d = d as i32;
        let mut a_eps = eps;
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
        prof.mark(gpu, stream, "gemm");
        gpu.launch_prequant_gemm(stream, mat, act.xq.ptr(), act.xs.ptr(), out_ptr, t, 0)
    } else {
        record_res_ln_f32(
            gpu, stream, stream_ptr, branch_ptr, scale, norm_wb, norm_ptr, t, d, eps, prof,
        )?;
        prof.mark(gpu, stream, "gemm");
        gpu.encode_layer_gemm(
            stream,
            mat,
            norm_ptr,
            act.xq.ptr(),
            act.xs.ptr(),
            out_ptr,
            t,
            0,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn record_silu_gemm(
    gpu: &CudaGpu,
    stream: *mut c_void,
    act: &Act,
    hidden_ptr: u64,
    mat: &CudaLayer,
    out_ptr: u64,
    t: u32,
    f: u32,
    prof: &mut CudaProfiler,
) -> Result<(), String> {
    if let Some(gs) = mat.group_shift() {
        prof.mark(gpu, stream, "silu_quant");
        let groups = t
            .checked_mul(f >> gs)
            .ok_or_else(|| "silu_quant grid overflows".to_string())?;
        let mut a_x = hidden_ptr;
        let mut a_xq = act.xq.ptr();
        let mut a_xs = act.xs.ptr();
        let mut a_m = t as i32;
        let mut a_k = f as i32;
        let mut a_gs = gs as i32;
        let mut args = [
            (&raw mut a_x).cast(),
            (&raw mut a_xq).cast(),
            (&raw mut a_xs).cast(),
            (&raw mut a_m).cast(),
            (&raw mut a_k).cast(),
            (&raw mut a_gs).cast(),
        ];
        gpu.launch_kernel(
            gpu.fns().silu_quant_i8,
            (groups.div_ceil(4), 1, 1),
            (128, 1, 1),
            stream,
            &mut args,
        )?;
        prof.mark(gpu, stream, "gemm");
        gpu.launch_prequant_gemm(stream, mat, act.xq.ptr(), act.xs.ptr(), out_ptr, t, 0)
    } else {
        prof.mark(gpu, stream, "silu");
        let tf = t
            .checked_mul(f)
            .ok_or_else(|| "silu elems overflow".to_string())?;
        let mut a_x = hidden_ptr;
        let mut a_n = tf as i32;
        let mut args = [(&raw mut a_x).cast(), (&raw mut a_n).cast()];
        gpu.launch_kernel(
            gpu.fns().silu_f32,
            (tf.div_ceil(256), 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )?;
        prof.mark(gpu, stream, "gemm");
        gpu.encode_layer_gemm(
            stream,
            mat,
            hidden_ptr,
            act.xq.ptr(),
            act.xs.ptr(),
            out_ptr,
            t,
            0,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn record_compute(
    gpu: &CudaGpu,
    cfg: &Cfg,
    layers: &[LayerCuda],
    act: &Act,
    rel_pos: &[CudaBuf],
    reach: u32,
    stream: *mut c_void,
    t: u32,
    prof: &mut CudaProfiler,
) -> Result<(), String> {
    let d = cfg.d;
    let f = cfg.f;
    let heads = cfg.heads;
    let hd = d / heads;
    let eps = cfg.norm_eps;
    let fns = gpu.fns();

    if cfg.input_scale != 1.0 {
        prof.mark(gpu, stream, "scale");
        let td = t
            .checked_mul(d)
            .ok_or_else(|| "scale elems overflow".to_string())?;
        let mut a_x = act.input();
        let mut a_n = td as i32;
        let mut a_s = cfg.input_scale;
        let mut args = [
            (&raw mut a_x).cast(),
            (&raw mut a_n).cast(),
            (&raw mut a_s).cast(),
        ];
        gpu.launch_kernel(
            fns.apply_scale_f32,
            (td.div_ceil(256), 1, 1),
            (256, 1, 1),
            stream,
            &mut args,
        )?;
    }

    let attn_scale = 1.0f32 / (hd as f32).sqrt();
    let (attn_fn, attn_grid, attn_block) = match hd {
        64 => (
            fns.rel_pos_flash_attn_hd64,
            (t.div_ceil(32), heads, 1),
            (64, 1, 1),
        ),
        128 => (
            fns.rel_pos_flash_attn_hd128,
            (t.div_ceil(32), heads, 1),
            (64, 1, 1),
        ),
        _ => (
            fns.rel_pos_flash_attn_gen,
            (t.div_ceil(4), heads, 1),
            (128, 1, 1),
        ),
    };

    for (index, (layer, pos_buf)) in layers.iter().zip(rel_pos.iter()).enumerate() {
        let (stream_ptr, norm_ptr) = if index.is_multiple_of(2) {
            (act.input(), act.b.ptr())
        } else {
            (act.b.ptr(), act.input())
        };

        // 1. FF1: LN -> up -> SiLU -> down
        record_ln_gemm(
            gpu,
            stream,
            act,
            stream_ptr,
            norm_ptr,
            &layer.norms[0],
            &layer.mats[0],
            act.hidden.ptr(),
            t,
            d,
            eps,
            prof,
        )?;
        record_silu_gemm(
            gpu,
            stream,
            act,
            act.hidden.ptr(),
            &layer.mats[1],
            act.branch.ptr(),
            t,
            f,
            prof,
        )?;

        // 2. Attn: res(ff_w1) + LN -> QKV -> rel_pos_flash_attn -> O
        record_res_ln_gemm(
            gpu,
            stream,
            act,
            stream_ptr,
            act.branch.ptr(),
            cfg.ff_w1,
            &layer.norms[1],
            norm_ptr,
            &layer.mats[2],
            act.qkv.ptr(),
            t,
            d,
            eps,
            prof,
        )?;
        prof.mark(gpu, stream, "rel_attn");
        {
            let mut a_qkv = act.qkv.ptr();
            let mut a_pos = pos_buf.ptr();
            let mut a_bu = layer.bias_u.ptr();
            let mut a_bv = layer.bias_v.ptr();
            let mut a_out = act.ctx.ptr();
            let mut lengths = act.a.ptr();
            let mut a_hd = hd as i32;
            let mut a_h = heads as i32;
            let mut a_r = reach as i32;
            let mut a_sc = attn_scale;
            let mut args = [
                (&raw mut a_qkv).cast(),
                (&raw mut a_pos).cast(),
                (&raw mut a_bu).cast(),
                (&raw mut a_bv).cast(),
                (&raw mut a_out).cast(),
                (&raw mut lengths).cast(),
                (&raw mut a_hd).cast(),
                (&raw mut a_h).cast(),
                (&raw mut a_r).cast(),
                (&raw mut a_sc).cast(),
            ];
            gpu.launch_kernel(attn_fn, attn_grid, attn_block, stream, &mut args)?;
        }
        prof.mark(gpu, stream, "gemm");
        gpu.encode_layer_gemm(
            stream,
            &layer.mats[3],
            act.ctx.ptr(),
            act.xq.ptr(),
            act.xs.ptr(),
            act.branch.ptr(),
            t,
            0,
        )?;

        // 3. Conv: res(conv_w1) + LN -> pw1 -> GLU -> DW+BN+SiLU -> pw2
        record_res_ln_gemm(
            gpu,
            stream,
            act,
            stream_ptr,
            act.branch.ptr(),
            cfg.conv_w1,
            &layer.norms[2],
            norm_ptr,
            &layer.mats[4],
            act.wide.ptr(),
            t,
            d,
            eps,
            prof,
        )?;
        prof.mark(gpu, stream, "glu");
        {
            let td = t
                .checked_mul(d)
                .ok_or_else(|| "glu elems overflow".to_string())?;
            let mut a_w = act.wide.ptr();
            let mut a_g = act.gated.ptr();
            let mut a_r = t as i32;
            let mut a_d = d as i32;
            let mut args = [
                (&raw mut a_w).cast(),
                (&raw mut a_g).cast(),
                (&raw mut a_r).cast(),
                (&raw mut a_d).cast(),
            ];
            gpu.launch_kernel(
                fns.glu_f32,
                (td.div_ceil(256), 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
        }
        if let Some(gs) = layer.mats[5].group_shift() {
            prof.mark(gpu, stream, "dw_quant");
            let groups = t
                .checked_mul(d >> gs)
                .ok_or_else(|| "dw_quant grid overflows".to_string())?;
            let mut a_x = act.gated.ptr();
            let mut a_w = layer.dw.ptr();
            let mut a_bs = layer.bn_scale.ptr();
            let mut a_bf = layer.bn_shift.ptr();
            let mut a_yq = act.xq.ptr();
            let mut a_ys = act.xs.ptr();
            let mut lengths = act.a.ptr();
            let mut a_d = d as i32;
            let mut a_k = cfg.kernel as i32;
            let mut a_gs = gs as i32;
            let mut args = [
                (&raw mut a_x).cast(),
                (&raw mut a_w).cast(),
                (&raw mut a_bs).cast(),
                (&raw mut a_bf).cast(),
                (&raw mut a_yq).cast(),
                (&raw mut a_ys).cast(),
                (&raw mut lengths).cast(),
                (&raw mut a_d).cast(),
                (&raw mut a_k).cast(),
                (&raw mut a_gs).cast(),
            ];
            gpu.launch_kernel(
                fns.dw_conv1d_bn_silu_quant_i8,
                (groups.div_ceil(4), 1, 1),
                (128, 1, 1),
                stream,
                &mut args,
            )?;
            prof.mark(gpu, stream, "gemm");
            gpu.launch_prequant_gemm(
                stream,
                &layer.mats[5],
                act.xq.ptr(),
                act.xs.ptr(),
                norm_ptr,
                t,
                0,
            )?;
        } else {
            prof.mark(gpu, stream, "dw");
            let mut a_x = act.gated.ptr();
            let mut a_w = layer.dw.ptr();
            let mut a_bs = layer.bn_scale.ptr();
            let mut a_bf = layer.bn_shift.ptr();
            let mut a_y = act.branch.ptr();
            let mut lengths = act.a.ptr();
            let mut a_d = d as i32;
            let mut a_k = cfg.kernel as i32;
            let mut args = [
                (&raw mut a_x).cast(),
                (&raw mut a_w).cast(),
                (&raw mut a_bs).cast(),
                (&raw mut a_bf).cast(),
                (&raw mut a_y).cast(),
                (&raw mut lengths).cast(),
                (&raw mut a_d).cast(),
                (&raw mut a_k).cast(),
            ];
            gpu.launch_kernel(
                fns.dw_conv1d_bn_silu_f32,
                (d.div_ceil(256), t, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
            prof.mark(gpu, stream, "gemm");
            gpu.encode_layer_gemm(
                stream,
                &layer.mats[5],
                act.branch.ptr(),
                act.xq.ptr(),
                act.xs.ptr(),
                norm_ptr,
                t,
                0,
            )?;
        }

        // 4. FF2: res(conv_w1 with pw2 in norm_ptr) + LN -> up -> SiLU -> down -> res(ff_w1) + norm_out
        record_res_ln_gemm(
            gpu,
            stream,
            act,
            stream_ptr,
            norm_ptr,
            cfg.conv_w1,
            &layer.norms[3],
            norm_ptr,
            &layer.mats[6],
            act.hidden.ptr(),
            t,
            d,
            eps,
            prof,
        )?;
        record_silu_gemm(
            gpu,
            stream,
            act,
            act.hidden.ptr(),
            &layer.mats[7],
            act.branch.ptr(),
            t,
            f,
            prof,
        )?;
        record_res_ln_f32(
            gpu,
            stream,
            stream_ptr,
            act.branch.ptr(),
            cfg.ff_w1,
            &layer.norms[4],
            norm_ptr,
            t,
            d,
            eps,
            prof,
        )?;
    }

    prof.mark(gpu, stream, "end");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{Gpu, Layer, Upload};

    #[test]
    fn replay_uses_current_frame_count() {
        if !Gpu::get().is_ok_and(Gpu::is_cuda) {
            return;
        }
        let width = 64;
        let data = |len| {
            (0..len)
                .map(|index| ((index * 37 % 101) as f32 - 50.0) / 512.0)
                .collect::<Vec<_>>()
        };
        let matrix = |rows| {
            let layer = Layer::f32(rows, width, &data(rows * width), None, Upload::AtLoad).unwrap();
            Mat::from_layer(&layer)
        };
        let ones = vec![1.0; width];
        let bias = data(width);
        let weights = data(3 * width);
        let cfg = Cfg {
            d: 64,
            f: 64,
            heads: 1,
            kernel: 3,
            input_scale: 2.0,
            min_reach: 64,
            ff_w1: 0.5,
            conv_w1: 1.0,
            norm_eps: 1e-5,
        };
        let upload = LayerUpload {
            norms: [(&ones, &bias); 5],
            mats: [1, 1, 3, 1, 2, 1, 1, 1]
                .map(|factor| matrix(factor * width))
                .into(),
            rel_k: matrix(width),
            bias_u: &bias,
            bias_v: &bias,
            dw: &weights,
            bn_scale: &ones,
            bn_shift: &bias,
        };
        let sine = |reach| data((2 * reach + 1) * width);
        let encoder = CudaEncoder::build(cfg, vec![upload], &sine(64), 64).unwrap();
        let input = data(64 * width);
        for frames in [32, 17, 31, 33, 64, 47, 16, 31] {
            let padded = encoder.encode(&input, frames, sine).unwrap();
            let exact = encoder
                .encode_rows(&input, frames as u32, frames as u32, sine)
                .unwrap();
            assert_eq!(padded.len(), frames * width);
            assert_eq!(&*padded, &*exact, "{frames} frames");
        }
    }

    #[test]
    fn megakernel_matches_graph_hd128() {
        if !Gpu::get().is_ok_and(Gpu::is_cuda) {
            return;
        }
        let d = 1024usize;
        let f = 4096usize;
        let heads = 8u32;
        let data = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    (((i.wrapping_mul(37).wrapping_add(seed * 13)) % 101) as f32 - 50.0) / 512.0
                })
                .collect()
        };
        let make_i8 = |rows: usize, cols: usize, seed: usize| -> Mat {
            let vals: Vec<i8> = (0..rows * cols)
                .map(|i| (((i * 29 + seed * 17) % 199) as i32 - 99) as i8)
                .collect();
            let scales = vec![0.01f32; rows * (cols / 128)];
            let bias = data(rows, seed + 1);
            let layer =
                Layer::int8_bytes(rows, cols, 128, &vals, &scales, Some(&bias), Upload::AtLoad)
                    .unwrap();
            Mat::from_layer(&layer)
        };
        let ones = vec![1.0f32; d];
        let bias = data(d, 7);
        let dw = data(9 * d, 11);
        let mk_cfg = || Cfg {
            d: d as u32,
            f: f as u32,
            heads,
            kernel: 9,
            input_scale: 1.0,
            min_reach: 128,
            ff_w1: 0.5,
            conv_w1: 1.0,
            norm_eps: 1e-5,
        };
        let mk_upload = |seed: usize| LayerUpload {
            norms: [(&ones, &bias); 5],
            mats: vec![
                make_i8(f, d, seed + 1),
                make_i8(d, f, seed + 2),
                make_i8(3 * d, d, seed + 3),
                make_i8(d, d, seed + 4),
                make_i8(2 * d, d, seed + 5),
                make_i8(d, d, seed + 6),
                make_i8(f, d, seed + 7),
                make_i8(d, f, seed + 8),
            ],
            rel_k: make_i8(d, d, seed + 9),
            bias_u: &bias,
            bias_v: &bias,
            dw: &dw,
            bn_scale: &ones,
            bn_shift: &bias,
        };
        let sine = |reach: usize| data((2 * reach + 1) * d, 3);
        let enc_mega =
            CudaEncoder::build(mk_cfg(), vec![mk_upload(0), mk_upload(10)], &sine(128), 128)
                .unwrap();
        assert!(
            enc_mega.state.lock().mega.is_some(),
            "mega should activate for hd=128 int8"
        );
        enc_mega.state.lock().mega.as_mut().unwrap().max_frames = usize::MAX;
        let enc_graph =
            CudaEncoder::build(mk_cfg(), vec![mk_upload(0), mk_upload(10)], &sine(128), 128)
                .unwrap();
        enc_graph.state.lock().mega = None;
        for frames in [16, 32, 38, 48, 64, 140, 200, 38, 140, 262, 48] {
            let input = data(frames * d, frames);
            let out_m = enc_mega.encode(&input, frames, sine).unwrap();
            let out_g = enc_graph.encode(&input, frames, sine).unwrap();
            let max_diff = out_m
                .iter()
                .zip(out_g.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(max_diff, 0.0, "frames={frames} max_diff={max_diff}");
        }
    }
}
