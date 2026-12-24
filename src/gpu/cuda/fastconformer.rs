//! Native NVIDIA CUDA Tensor Core FastConformer encoder.

use super::{
    profile_enabled, CudaBuf, CudaEvent, CudaGpu, CudaGraphExec, CudaLayer, CudaProfiler,
    CudaStream, PinnedBuf,
};
use crate::cpu::buf::Buf;
use crate::gpu::encoder::{Cfg, LayerUpload, Mat, SubsamplingUpload, TdtUpload};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;

const GRAPH_CACHE_CAP: usize = 16;
const HEADER_BYTES: usize = 16;
const TDT_MAX_LAYERS: usize = 4;
const TDT_MAX_DURATIONS: usize = 16;
const TDT_MAX_GRID: usize = 1024;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TdtBestRec {
    tok_val: f32,
    tok_id: u32,
    dur_val: f32,
    dur_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TdtMegaArgs {
    enc_proj: u64,
    embed_f32: u64,
    lstm_w: [u64; TDT_MAX_LAYERS],
    lstm_b: [u64; TDT_MAX_LAYERS],
    dec_proj_w: u64,
    dec_proj_b: u64,
    joint_w: u64,
    joint_b: u64,
    banned_mask: u64,
    h_state: u64,
    c_state: u64,
    gates: u64,
    dec: u64,
    partials: u64,
    state_ctrl: u64,
    bars: u64,
    out_buf: u64,
    durations: [i32; TDT_MAX_DURATIONS],
    t: i32,
    dh: i32,
    n_layers: i32,
    vocab: i32,
    blank: i32,
    n_dur: i32,
    max_symbols: i32,
    start_zero: i32,
    max_out: i32,
    _pad: i32,
}

struct TdtCuda {
    enc_proj: CudaLayer,
    embed_f32: Arc<CudaBuf>,
    lstm_w: Vec<Arc<CudaBuf>>,
    lstm_b: Vec<Arc<CudaBuf>>,
    dec_proj_w: Arc<CudaBuf>,
    dec_proj_b: Arc<CudaBuf>,
    joint_w: Arc<CudaBuf>,
    joint_b: Arc<CudaBuf>,
    dh: u32,
    vocab: u32,
    blank: u32,
    durations: [i32; TDT_MAX_DURATIONS],
    n_dur: u32,
    max_symbols: u32,
    start_zero: bool,
    grid_x: u32,
}

struct TdtScratch {
    enc_proj_out: Option<CudaBuf>,
    h_state: CudaBuf,
    c_state: CudaBuf,
    gates: CudaBuf,
    dec: CudaBuf,
    partials: CudaBuf,
    state_ctrl: CudaBuf,
    bars: CudaBuf,
    args_dev: CudaBuf,
    pinned_args: PinnedBuf,
    out_buf: Option<CudaBuf>,
    pinned_out: Option<PinnedBuf>,
    banned_buf: Option<CudaBuf>,
    last_banned: Vec<usize>,
}

impl TdtCuda {
    fn upload(gpu: &CudaGpu, d: u32, u: TdtUpload) -> Result<(Self, TdtScratch), String> {
        if !gpu.supports_cooperative_launch() {
            return Err("CUDA cooperative launch unavailable for TDT decoder".into());
        }
        if u.dh == 0
            || u.dh > 1024
            || !u.dh.is_multiple_of(8)
            || u.lstm.len() > TDT_MAX_LAYERS
            || u.durations.len() > TDT_MAX_DURATIONS
            || u.vocab == 0
            || u.blank >= u.vocab
            || u.enc_proj.n() != u.dh as u32
            || u.enc_proj.k() != d
        {
            return Err("TDT CUDA decoder dimensions unsupported".into());
        }
        let dh = u.dh;
        let joint_n = u.vocab + u.durations.len();
        if u.embed_f32.len() != u.vocab * dh
            || u.dec_proj.0.len() != dh * dh
            || u.dec_proj.1.len() != dh
            || u.joint.0.len() != joint_n * dh
            || u.joint.1.len() != joint_n
        {
            return Err("TDT CUDA decoder tensor length mismatch".into());
        }
        for (w, b) in &u.lstm {
            if w.len() != (4 * dh) * (2 * dh) || b.len() != 4 * dh {
                return Err("TDT CUDA decoder LSTM weight length mismatch".into());
            }
        }
        gpu.set_current()?;
        let occ = gpu.max_active_blocks_per_sm(gpu.fns().tdt_greedy_megakernel, 512, 0)?;
        if occ == 0 {
            return Err("TDT CUDA megakernel occupancy is zero".into());
        }
        let grid_x = gpu.sm_count().min(TDT_MAX_GRID as u32);
        if grid_x == 0 {
            return Err("TDT CUDA megakernel grid is zero".into());
        }

        let embed_f32 = gpu.upload_weight_bytes(bytemuck::cast_slice(&u.embed_f32))?;
        let mut lstm_w = Vec::with_capacity(u.lstm.len());
        let mut lstm_b = Vec::with_capacity(u.lstm.len());
        for (w, b) in &u.lstm {
            lstm_w.push(gpu.upload_weight_bytes(bytemuck::cast_slice(w))?);
            lstm_b.push(gpu.upload_weight_bytes(bytemuck::cast_slice(b))?);
        }
        let dec_proj_w = gpu.upload_weight_bytes(bytemuck::cast_slice(&u.dec_proj.0))?;
        let dec_proj_b = gpu.upload_weight_bytes(bytemuck::cast_slice(&u.dec_proj.1))?;
        let joint_w = gpu.upload_weight_bytes(bytemuck::cast_slice(&u.joint.0))?;
        let joint_b = gpu.upload_weight_bytes(bytemuck::cast_slice(&u.joint.1))?;

        let mut durations = [0i32; TDT_MAX_DURATIONS];
        for (slot, &dur) in durations.iter_mut().zip(&u.durations) {
            *slot = i32::try_from(dur).map_err(|_| "TDT duration overflows i32")?;
        }

        let init_t = 256usize;
        let init_enc_proj_bytes = (init_t * dh * 4).next_power_of_two();
        let init_max_out = (init_t * u.max_symbols.max(1)).max(256);
        let init_out_bytes = ((1 + 2 * init_max_out) * 4).next_power_of_two();
        // Double-buffered LSTM state (`2 * n_layers * dh`) enables race-free in-CTA
        // fused LSTM cell updates into SMEM with zero extra grid barriers.
        let state_bytes = (2 * lstm_w.len().max(1) * dh * 4).max(16);
        let scratch = TdtScratch {
            enc_proj_out: gpu.alloc_dev(init_enc_proj_bytes).ok(),
            h_state: gpu.alloc_dev(state_bytes)?,
            c_state: gpu.alloc_dev(state_bytes)?,
            gates: gpu.alloc_dev((lstm_w.len() * 4 * dh * 4).max(16))?,
            dec: gpu.alloc_dev((dh * 4).max(16))?,
            partials: gpu.alloc_dev((grid_x as usize * size_of::<TdtBestRec>()).max(16))?,
            state_ctrl: gpu.alloc_dev(32)?,
            bars: gpu.alloc_dev_zeroed(64 * 4)?,
            args_dev: gpu.alloc_dev(size_of::<TdtMegaArgs>())?,
            pinned_args: gpu.alloc_pinned(size_of::<TdtMegaArgs>().max(256))?,
            out_buf: gpu.alloc_dev(init_out_bytes).ok(),
            pinned_out: gpu.alloc_pinned(init_out_bytes.max(256)).ok(),
            banned_buf: None,
            last_banned: Vec::new(),
        };

        Ok((
            Self {
                enc_proj: u.enc_proj.as_cuda()?.clone(),
                embed_f32,
                lstm_w,
                lstm_b,
                dec_proj_w,
                dec_proj_b,
                joint_w,
                joint_b,
                dh: dh as u32,
                vocab: u.vocab as u32,
                blank: u.blank as u32,
                durations,
                n_dur: u.durations.len() as u32,
                max_symbols: u.max_symbols.max(1) as u32,
                start_zero: u.start_zero,
                grid_x,
            },
            scratch,
        ))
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
    dw_bias: Option<Arc<CudaBuf>>,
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

use crate::models::parts::fastconformer::out_len;

struct SubWeights {
    w: Arc<CudaBuf>,
    b: Arc<CudaBuf>,
}

struct Subsampling {
    pad: usize,
    mels: usize,
    ch: usize,
    d: usize,
    conv: [SubWeights; 3],
    dense: [SubWeights; 3],
}

impl Subsampling {
    fn upload(gpu: &CudaGpu, u: SubsamplingUpload, d: usize) -> Result<Self, String> {
        let ch = u.conv[0].1.len();
        let pad = u.pad;
        let mels = u.mels;
        let bins = out_len(out_len(out_len(mels, pad), pad), pad);
        let upload = |(w, b): &(Vec<f32>, Vec<f32>), n: usize, k: usize| -> Result<_, String> {
            if n == 0
                || k == 0
                || n.checked_mul(k) != Some(w.len())
                || b.len() != n
                || w.len() > i32::MAX as usize
            {
                return Err("invalid subsampling weights".into());
            }
            Ok(SubWeights {
                w: gpu.upload_weight_bytes(bytemuck::cast_slice(w))?,
                b: gpu.upload_weight_bytes(bytemuck::cast_slice(b))?,
            })
        };
        Ok(Self {
            pad,
            mels,
            ch,
            d,
            conv: [
                upload(&u.conv[0], ch, 9)?,
                upload(&u.conv[1], ch, 9)?,
                upload(&u.conv[2], ch, 9)?,
            ],
            dense: [
                upload(&u.dense[0], ch, ch)?,
                upload(&u.dense[1], ch, ch)?,
                upload(&u.dense[2], d, ch * bins)?,
            ],
        })
    }

    fn frames(&self, h: usize) -> usize {
        out_len(out_len(out_len(h, self.pad), self.pad), self.pad)
    }

    fn run(
        &self,
        gpu: &CudaGpu,
        stream: *mut c_void,
        scratch: &mut Option<CudaBuf>,
        src: *const u8,
        frames: usize,
        dst: u64,
    ) -> Result<(), String> {
        let ch = self.ch;
        let next = |v| out_len(v, self.pad);
        let (h1, w1) = (next(frames), next(self.mels));
        let (h2, w2) = (next(h1), next(w1));
        let (h3, w3) = (next(h2), next(w2));
        // Alternate buffers. The raw input can share storage with dw1 and dw2.
        let size = |h: usize, w: usize, c: usize| {
            h.checked_mul(w)
                .and_then(|x| x.checked_mul(c))
                .filter(|&n| n <= i32::MAX as usize)
                .ok_or("subsampling shape overflow")
        };
        let len = size(frames, self.mels, 1)?;
        let a_len = size(h1, w1, ch)?;
        let b_len = size(h2, w2, ch)?.max(len);
        size(h3, self.d, 1)?;
        let bytes = 4 * (a_len + b_len);
        if scratch.as_ref().is_none_or(|s| s.bytes() < bytes) {
            let cap = if bytes <= (64 << 20) {
                bytes.next_power_of_two()
            } else {
                bytes.div_ceil(64 << 20) * (64 << 20)
            };
            *scratch = Some(gpu.alloc_dev(cap)?);
        }
        let a = scratch.as_ref().unwrap().ptr();
        let b = a + (4 * a_len) as u64;
        gpu.upload_htod_async(b, src, len * 4, stream)?;
        let launch = |func, grid, x: u64, y: u64, weights: &SubWeights, params: [usize; 5]| {
            let mut ptrs = [x, weights.w.ptr(), weights.b.ptr(), y];
            let mut dims = params.map(|v| v as u32);
            let mut args = [std::ptr::null_mut(); 9];
            for (arg, p) in args.iter_mut().zip(&mut ptrs) {
                *arg = std::ptr::from_mut(p).cast();
            }
            for (arg, p) in args[4..].iter_mut().zip(&mut dims) {
                *arg = std::ptr::from_mut(p).cast();
            }
            gpu.launch_kernel(func, grid, (256, 1, 1), stream, &mut args)
        };
        let f = gpu.fns();
        let conv = |i: usize, x, y, h, w| {
            let tiles = next(h) * next(w).div_ceil(4);
            launch(
                if i == 0 {
                    f.sub_conv0_relu_f32
                } else {
                    f.sub_dw_conv2d_f32
                },
                (tiles as u32, ch.div_ceil(256) as u32, 1),
                x,
                y,
                &self.conv[i],
                [h, w, ch, self.pad, next(w)],
            )
        };
        let gemm = |i: usize, x, y, m: usize, n: usize, k, bins| {
            launch(
                f.sub_gemm_f32,
                (m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1),
                x,
                y,
                &self.dense[i],
                [m, n, k, usize::from(i != 2), bins],
            )
        };
        conv(0, b, a, frames, self.mels)?;
        conv(1, a, b, h1, w1)?;
        gemm(0, b, a, h2 * w2, ch, ch, 0)?;
        conv(2, a, b, h2, w2)?;
        gemm(1, b, a, h3 * w3, ch, ch, w3)?;
        gemm(2, a, dst, h3, self.d, ch * w3, 0)
    }
}

struct State {
    sub_scratch: Option<CudaBuf>,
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
    tdt_scratch: Option<TdtScratch>,
}

/// Optional host predicate run on subsampled `[frames, d]` features before the encoder blocks.
pub(crate) type SubsampleCheck<'a> = &'a dyn Fn(&[f32], usize) -> bool;

/// Resident native CUDA FastConformer encoder.
pub(crate) struct CudaEncoder {
    gpu: &'static CudaGpu,
    cfg: Cfg,
    layers: Vec<LayerCuda>,
    sub: Option<Subsampling>,
    tdt: Option<TdtCuda>,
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
                dw_bias: upload
                    .conv_dw_bias
                    .map(|b| gpu.upload_weight_bytes(bytemuck::cast_slice(b)))
                    .transpose()?,
            });
        }

        // Validate FFN/hidden alignments before launching fused quant kernels.
        let _ = f_usize;
        let stream = gpu.create_stream()?;
        let wait_ev = gpu.create_event(false)?;
        let cap = 256u32;
        let act = Act::alloc(gpu, &cfg, cap)?;

        let mut state = State {
            sub_scratch: None,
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
            tdt_scratch: None,
        };
        project_rel(gpu, &cfg, &layers, &mut state, reach, sine)?;

        Ok(Self {
            gpu,
            cfg,
            layers,
            sub: None,
            tdt: None,
            state: Mutex::new(state),
        })
    }

    pub(crate) fn attach(&mut self, u: SubsamplingUpload) -> Result<(), String> {
        self.gpu.set_current()?;
        let sub = Subsampling::upload(self.gpu, u, self.cfg.d as usize)?;
        // Pre-allocate subsampling scratch & pinned mel input for ~10s clips so clip 1
        // avoids a ~3 ms lazy cuMemAlloc + cuMemHostAlloc stall (soft: skips if VRAM is tight).
        let init_frames = 1024usize;
        let h1 = out_len(init_frames, sub.pad);
        let w1 = out_len(sub.mels, sub.pad);
        let h2 = out_len(h1, sub.pad);
        let w2 = out_len(w1, sub.pad);
        let sub_bytes = 4 * (h1 * w1 * sub.ch + (h2 * w2 * sub.ch).max(init_frames * sub.mels));
        let sub_cap = if sub_bytes <= (64 << 20) {
            sub_bytes.next_power_of_two()
        } else {
            sub_bytes.div_ceil(64 << 20) * (64 << 20)
        };
        let state = self.state.get_mut();
        if state
            .sub_scratch
            .as_ref()
            .is_none_or(|b| b.bytes() < sub_cap)
        {
            if let Ok(buf) = self.gpu.alloc_dev(sub_cap) {
                state.sub_scratch = Some(buf);
            }
        }
        let pin_bytes = HEADER_BYTES + init_frames * sub.mels * 4;
        let _ = ensure_pinned(self.gpu, &mut state.pinned_in, pin_bytes);
        self.sub = Some(sub);
        Ok(())
    }

    pub(crate) fn attach_tdt(&mut self, u: TdtUpload) -> Result<(), String> {
        let (tdt, scratch) = TdtCuda::upload(self.gpu, self.cfg.d, u)?;
        self.tdt = Some(tdt);
        self.state.get_mut().tdt_scratch = Some(scratch);
        Ok(())
    }

    pub(crate) fn has_tdt(&self) -> bool {
        self.tdt.is_some()
    }

    /// Maximum concurrent windows that fit in VRAM for batched TDT decoding.
    /// Returns 1 until batched FastConformer/TDT CUDA execution is enabled.
    pub(crate) fn tdt_batch_capacity(&self) -> usize {
        1
    }

    /// Encodes and decodes one or more TDT feature windows in one GPU pass,
    /// running `while_running` on the CPU while the GPU works. One-window
    /// fallback until batched CUDA execution is enabled.
    #[allow(clippy::type_complexity)]
    pub(crate) fn encode_and_decode_tdt_batch_with<R>(
        &self,
        windows: &[crate::models::batch::TdtWindow<'_>],
        mels: usize,
        sine: impl Fn(usize) -> Vec<f32>,
        check: Option<SubsampleCheck<'_>>,
        while_running: impl FnOnce() -> R,
    ) -> Result<(Vec<Option<(Vec<usize>, Vec<usize>)>>, Option<R>), String> {
        let mut out = Vec::with_capacity(windows.len());
        let mut overlap = Some(while_running);
        let mut captured = None;
        for (idx, w) in windows.iter().enumerate() {
            let last = idx + 1 == windows.len();
            let this_check = if windows.len() == 1 { check } else { None };
            let (res, cap) = if last {
                let f = overlap.take().expect("last window runs once");
                self.encode_and_decode_tdt_one(
                    w.features, w.frames, mels, &sine, this_check, w.banned, f,
                )?
            } else {
                let (r, _) = self.encode_and_decode_tdt_one(
                    w.features,
                    w.frames,
                    mels,
                    &sine,
                    this_check,
                    w.banned,
                    || (),
                )?;
                (r, None)
            };
            if cap.is_some() {
                captured = cap;
            }
            out.push(res);
        }
        Ok((out, captured))
    }

    pub(crate) fn output_frames(&self, h: usize) -> Option<usize> {
        self.sub.as_ref().map(|s| s.frames(h))
    }

    /// Runs GPU subsampling, Conformer encoder, `encoder_projector`, and the
    /// cooperative GPU TDT greedy decoder for one window in one continuous
    /// CUDA stream with zero encoder DtoH copy.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn encode_and_decode_tdt_one<R>(
        &self,
        x: &[f32],
        h: usize,
        mels: usize,
        sine: impl Fn(usize) -> Vec<f32>,
        check: Option<SubsampleCheck<'_>>,
        banned: &[usize],
        while_running: impl FnOnce() -> R,
    ) -> Result<(Option<(Vec<usize>, Vec<usize>)>, Option<R>), String> {
        let sub = self.sub.as_ref().ok_or("missing subsampling")?;
        let tdt = self.tdt.as_ref().ok_or("missing CUDA TDT decoder")?;
        if mels != sub.mels || h.checked_mul(mels) != Some(x.len()) {
            return Err("invalid feature shape".into());
        }
        let frames = sub.frames(h);
        if frames == 0 {
            return Ok((
                if check.is_some() {
                    None
                } else {
                    Some((Vec::new(), Vec::new()))
                },
                None,
            ));
        }
        let active = u32::try_from(frames).map_err(|_| format!("encoder has {frames} frames"))?;
        let tile = if active <= 64 { 16 } else { 32 };
        let t = active
            .checked_next_multiple_of(tile)
            .ok_or("encoder frame count overflow")?;

        self.gpu.check_alive()?;
        self.gpu.set_current()?;
        let mut state = self.state.lock();
        let Some((enc_out_ptr, mut prof)) =
            self.run_encoder_on_stream(&mut state, x, active, t, Some(h), sine, check)?
        else {
            return Ok((None, None));
        };

        let stream = state.stream.raw();
        let wait_ev = state.wait_ev.raw();
        let xq_ptr = state.act.xq.ptr();
        let xs_ptr = state.act.xs.ptr();
        let scratch = state
            .tdt_scratch
            .as_mut()
            .ok_or("missing CUDA TDT scratch")?;

        let enc_proj_bytes = (active as usize)
            .checked_mul(tdt.dh as usize)
            .and_then(|v| v.checked_mul(4))
            .ok_or("TDT enc_proj output overflow")?;
        if scratch
            .enc_proj_out
            .as_ref()
            .is_none_or(|b| b.bytes() < enc_proj_bytes)
        {
            scratch.enc_proj_out = Some(self.gpu.alloc_dev(enc_proj_bytes.next_power_of_two())?);
        }
        let enc_proj_ptr = scratch.enc_proj_out.as_ref().expect("allocated").ptr();

        // Update cached banned bitset only when `banned` actually changes.
        let banned_ptr = if banned.is_empty() {
            0u64
        } else {
            if scratch.banned_buf.is_none() || scratch.last_banned != banned {
                let words = (tdt.vocab as usize).div_ceil(32).max(1);
                let mut bits = vec![0u32; words];
                for &id in banned {
                    if id < tdt.vocab as usize {
                        bits[id >> 5] |= 1u32 << (id & 31);
                    }
                }
                let bytes = (words * 4).max(16);
                if scratch
                    .banned_buf
                    .as_ref()
                    .is_none_or(|b| b.bytes() < bytes)
                {
                    scratch.banned_buf = Some(self.gpu.alloc_dev(bytes)?);
                }
                self.gpu.upload_htod(
                    scratch.banned_buf.as_ref().expect("allocated"),
                    bytemuck::cast_slice(&bits),
                )?;
                scratch.last_banned.clear();
                scratch.last_banned.extend_from_slice(banned);
            }
            scratch.banned_buf.as_ref().expect("allocated").ptr()
        };

        let max_out = (active as usize)
            .saturating_mul(tdt.max_symbols as usize)
            .max(256);
        let out_words = 1 + 2 * max_out;
        let out_bytes = out_words * 4;
        if scratch
            .out_buf
            .as_ref()
            .is_none_or(|b| b.bytes() < out_bytes)
        {
            scratch.out_buf = Some(self.gpu.alloc_dev(out_bytes.next_power_of_two())?);
        }
        ensure_pinned(self.gpu, &mut scratch.pinned_out, out_bytes)?;
        let out_dev_ptr = scratch.out_buf.as_ref().expect("allocated").ptr();

        let mut lstm_w_ptrs = [0u64; TDT_MAX_LAYERS];
        let mut lstm_b_ptrs = [0u64; TDT_MAX_LAYERS];
        for i in 0..tdt.lstm_w.len() {
            lstm_w_ptrs[i] = tdt.lstm_w[i].ptr();
            lstm_b_ptrs[i] = tdt.lstm_b[i].ptr();
        }
        let mega_args = TdtMegaArgs {
            enc_proj: enc_proj_ptr,
            embed_f32: tdt.embed_f32.ptr(),
            lstm_w: lstm_w_ptrs,
            lstm_b: lstm_b_ptrs,
            dec_proj_w: tdt.dec_proj_w.ptr(),
            dec_proj_b: tdt.dec_proj_b.ptr(),
            joint_w: tdt.joint_w.ptr(),
            joint_b: tdt.joint_b.ptr(),
            banned_mask: banned_ptr,
            h_state: scratch.h_state.ptr(),
            c_state: scratch.c_state.ptr(),
            gates: scratch.gates.ptr(),
            dec: scratch.dec.ptr(),
            partials: scratch.partials.ptr(),
            state_ctrl: scratch.state_ctrl.ptr(),
            bars: scratch.bars.ptr(),
            out_buf: out_dev_ptr,
            durations: tdt.durations,
            t: active as i32,
            dh: tdt.dh as i32,
            n_layers: tdt.lstm_w.len() as i32,
            vocab: tdt.vocab as i32,
            blank: tdt.blank as i32,
            n_dur: tdt.n_dur as i32,
            max_symbols: tdt.max_symbols as i32,
            start_zero: i32::from(tdt.start_zero),
            max_out: max_out as i32,
            _pad: 0,
        };
        let args_bytes = size_of::<TdtMegaArgs>();
        scratch
            .pinned_args
            .as_mut_bytes(args_bytes)
            .copy_from_slice(bytemuck::bytes_of(&mega_args));

        // 1. Project resident encoder output `[active, d]` -> `[active, dh]` on GPU.
        prof.mark(self.gpu, stream, "tdt_enc_proj");
        self.gpu.encode_layer_gemm(
            stream,
            &tdt.enc_proj,
            enc_out_ptr,
            xq_ptr,
            xs_ptr,
            enc_proj_ptr,
            active,
            0,
        )?;

        // 2. Reset the 2 monotonic barrier words, upload TdtMegaArgs, launch cooperative greedy TDT.
        prof.mark(self.gpu, stream, "tdt_greedy");
        self.gpu
            .memset_d32_async(scratch.bars.ptr(), 0, 64, stream)?;
        self.gpu.upload_htod_async(
            scratch.args_dev.ptr(),
            scratch.pinned_args.as_ptr(),
            args_bytes,
            stream,
        )?;
        let mut a_args = scratch.args_dev.ptr();
        let mut kargs: [*mut c_void; 1] = [(&raw mut a_args).cast()];
        self.gpu.launch_cooperative_kernel(
            self.gpu.fns().tdt_greedy_megakernel,
            (tdt.grid_x, 1, 1),
            (512, 1, 1),
            0,
            stream,
            &mut kargs,
        )?;
        prof.mark(self.gpu, stream, "end");

        let host_out_ptr = scratch.pinned_out.as_mut().expect("allocated").as_mut_ptr();
        self.gpu
            .download_dtoh_async(host_out_ptr, out_dev_ptr, out_bytes, stream)?;
        let overlap = while_running();
        self.gpu
            .wait_stream(stream, wait_ev, "cuda fastconformer + tdt")?;
        if profile_enabled() {
            prof.report(self.gpu);
        }

        let raw_bytes = scratch
            .pinned_out
            .as_mut()
            .expect("allocated")
            .as_mut_bytes(out_bytes);
        let words: &[u32] = bytemuck::cast_slice(raw_bytes);
        let count = words[0];
        if count == u32::MAX || (count as usize) > max_out {
            return Err("CUDA TDT decoder output buffer overflow".into());
        }
        let n = count as usize;
        let tokens = words[1..1 + n].iter().map(|&v| v as usize).collect();
        let frames = words[1 + max_out..1 + max_out + n]
            .iter()
            .map(|&v| v as usize)
            .collect();
        Ok((Some((tokens, frames)), Some(overlap)))
    }

    pub(crate) fn encode_features_with<R>(
        &self,
        x: &[f32],
        h: usize,
        mels: usize,
        sine: impl Fn(usize) -> Vec<f32>,
        consume: impl FnOnce(*mut c_void, u64, usize) -> Result<R, String>,
    ) -> Result<Option<R>, String> {
        self.gpu.check_alive()?;
        let sub = self.sub.as_ref().ok_or("missing subsampling")?;
        if mels != sub.mels || h.checked_mul(mels) != Some(x.len()) {
            return Err("invalid feature shape".into());
        }
        let frames = sub.frames(h);
        if frames == 0 {
            return Ok(None);
        }
        let active = u32::try_from(frames).map_err(|_| format!("encoder has {frames} frames"))?;
        let tile = if active <= 64 { 16 } else { 32 };
        let t = active
            .checked_next_multiple_of(tile)
            .ok_or("encoder frame count overflow")?;
        self.gpu.set_current()?;
        let mut state = self.state.lock();
        let Some((out_ptr, prof)) =
            self.run_encoder_on_stream(&mut state, x, active, t, Some(h), sine, None)?
        else {
            return Ok(None);
        };
        let res = consume(state.stream.raw(), out_ptr, frames)?;
        if profile_enabled() {
            prof.report(self.gpu);
        }
        Ok(Some(res))
    }

    pub(crate) fn encode_features(
        &self,
        x: &[f32],
        h: usize,
        mels: usize,
        sine: impl Fn(usize) -> Vec<f32>,
        check: Option<SubsampleCheck<'_>>,
    ) -> Result<Option<Buf>, String> {
        let sub = self.sub.as_ref().ok_or("missing subsampling")?;
        if mels != sub.mels || h.checked_mul(mels) != Some(x.len()) {
            return Err("invalid feature shape".into());
        }
        self.encode_input(x, sub.frames(h), Some(h), sine, check)
    }

    pub(crate) fn encode(
        &self,
        x: &[f32],
        frames: usize,
        sine: impl Fn(usize) -> Vec<f32>,
    ) -> Result<Buf, String> {
        Ok(self
            .encode_input(x, frames, None, sine, None)?
            .unwrap_or_else(|| Buf::scratch(0)))
    }

    fn encode_input(
        &self,
        x: &[f32],
        frames: usize,
        raw: Option<usize>,
        sine: impl Fn(usize) -> Vec<f32>,
        check: Option<SubsampleCheck<'_>>,
    ) -> Result<Option<Buf>, String> {
        self.gpu.check_alive()?;
        if frames == 0 {
            return Ok(if check.is_some() {
                None
            } else {
                Some(Buf::scratch(0))
            });
        }
        let active = u32::try_from(frames).map_err(|_| format!("encoder has {frames} frames"))?;
        let tile = if active <= 64 { 16 } else { 32 };
        let rows = active
            .checked_next_multiple_of(tile)
            .ok_or("encoder frame count overflow")?;
        self.encode_rows(x, active, rows, raw, sine, check)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_encoder_on_stream(
        &self,
        state: &mut State,
        x: &[f32],
        active: u32,
        t: u32,
        raw: Option<usize>,
        sine: impl Fn(usize) -> Vec<f32>,
        check: Option<SubsampleCheck<'_>>,
    ) -> Result<Option<(u64, CudaProfiler)>, String> {
        if active == 0 || active > t || t > i32::MAX as u32 {
            return Err("invalid encoder frame count".into());
        }
        let frames = active as usize;
        let d = self.cfg.d as usize;
        let cells = frames
            .checked_mul(d)
            .ok_or_else(|| format!("encoder input {frames}x{d} overflows"))?;
        if raw.is_none() && x.len() < cells {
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

        if state.reach == 0 || frames > state.reach as usize + 1 {
            let reach = (frames - 1)
                .max(self.cfg.min_reach as usize)
                .max((state.reach as usize).saturating_mul(2));
            let reach = u32::try_from(reach).map_err(|_| format!("position reach {reach}"))?;
            let table = sine(reach as usize);
            project_rel(self.gpu, &self.cfg, &self.layers, state, reach, &table)?;
        }

        if t > state.act.cap {
            let next_cap = t.max(state.act.cap.saturating_mul(2));
            state.act = Act::alloc(self.gpu, &self.cfg, next_cap)?;
            state.graphs.clear();
        }

        let upload_bytes = if raw.is_some() {
            HEADER_BYTES + size_of_val(x)
        } else {
            upload_bytes
        };
        ensure_pinned(self.gpu, &mut state.pinned_in, upload_bytes)?;
        if check.is_some() {
            ensure_pinned(self.gpu, &mut state.pinned_out, io_bytes)?;
        }

        let in_ptr = {
            let pin = state.pinned_in.as_mut().expect("pinned_in allocated");
            let (header, data) = pin.as_mut_bytes(upload_bytes).split_at_mut(HEADER_BYTES);
            header.copy_from_slice(bytemuck::cast_slice(&[active, t, 0, 0]));
            let count = if raw.is_some() { x.len() } else { cells };
            data[..count * 4].copy_from_slice(bytemuck::cast_slice(&x[..count]));
            data[count * 4..].fill(0);
            pin.as_ptr()
        };

        let stream = state.stream.raw();
        let wait_ev = state.wait_ev.raw();
        let mut prof = CudaProfiler::new();
        if let Some(h) = raw {
            let dst = state.act.input();
            self.gpu
                .upload_htod_async(state.act.a.ptr(), in_ptr, HEADER_BYTES, stream)?;
            self.gpu.memset_d32_async(
                dst + io_bytes as u64,
                0,
                (t as usize - frames) * d,
                stream,
            )?;
            prof.mark(self.gpu, stream, "subsampling");
            self.sub.as_ref().unwrap().run(
                self.gpu,
                stream,
                &mut state.sub_scratch,
                in_ptr.wrapping_add(HEADER_BYTES),
                h,
                dst,
            )?;
            if let Some(check) = check {
                let out_host = state
                    .pinned_out
                    .as_mut()
                    .expect("pinned_out allocated")
                    .as_mut_ptr();
                self.gpu
                    .download_dtoh_async(out_host, dst, io_bytes, stream)?;
                self.gpu
                    .wait_stream(stream, wait_ev, "cuda subsampling vad")?;
                let subsampled = state
                    .pinned_out
                    .as_ref()
                    .expect("pinned_out allocated")
                    .as_f32_slice(cells);
                if !check(subsampled, frames) {
                    return Ok(None);
                }
            }
        } else {
            self.gpu
                .upload_htod_async(state.act.a.ptr(), in_ptr, upload_bytes, stream)?;
        }

        if profile_enabled() {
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
        Ok(Some((out_ptr, prof)))
    }

    fn encode_rows(
        &self,
        x: &[f32],
        active: u32,
        t: u32,
        raw: Option<usize>,
        sine: impl Fn(usize) -> Vec<f32>,
        check: Option<SubsampleCheck<'_>>,
    ) -> Result<Option<Buf>, String> {
        let frames = active as usize;
        let d = self.cfg.d as usize;
        let cells = frames
            .checked_mul(d)
            .ok_or_else(|| format!("encoder input {frames}x{d} overflows"))?;
        let io_bytes = cells
            .checked_mul(4)
            .ok_or_else(|| "encoder i/o bytes overflow".to_string())?;

        self.gpu.set_current()?;
        let mut state = self.state.lock();
        let Some((out_ptr, prof)) =
            self.run_encoder_on_stream(&mut state, x, active, t, raw, sine, check)?
        else {
            return Ok(None);
        };

        ensure_pinned(self.gpu, &mut state.pinned_out, io_bytes)?;
        let stream = state.stream.raw();
        let wait_ev = state.wait_ev.raw();
        let out_host = state
            .pinned_out
            .as_mut()
            .expect("pinned_out allocated")
            .as_mut_ptr();
        self.gpu
            .download_dtoh_async(out_host, out_ptr, io_bytes, stream)?;
        self.gpu
            .wait_stream(stream, wait_ev, "cuda fastconformer")?;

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
        Ok(Some(out))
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
    previous: Option<(&NormBuf, f32)>,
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
        let (prev, mut scale) = previous.unwrap_or((norm_wb, 0.0));
        let mut residual = norm_ptr;
        let mut branch = act.branch.ptr();
        let mut w = prev.w.ptr();
        let mut b = prev.b.ptr();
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
            (&raw mut residual).cast(),
            (&raw mut branch).cast(),
            (&raw mut scale).cast(),
            (&raw mut w).cast(),
            (&raw mut b).cast(),
        ];
        gpu.launch_kernel(
            if previous.is_some() {
                gpu.fns().residual_ln_then_ln_quant_i8
            } else {
                gpu.fns().ln_quant_i8
            },
            (t, 1, 1),
            (256, 1, 1),
            stream,
            if previous.is_some() {
                &mut args
            } else {
                &mut args[..9]
            },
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
            (t.div_ceil(4), heads, 1),
            (128, 1, 1),
        ),
        128 => (
            fns.rel_pos_flash_attn_hd128,
            (t.div_ceil(16), heads, 1),
            (256, 1, 1),
        ),
        _ => (
            fns.rel_pos_flash_attn_gen,
            (t.div_ceil(4), heads, 1),
            (128, 1, 1),
        ),
    };

    let mut previous = None;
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
            previous.take(),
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
            let mut a_chunk = cfg.attn_chunk as i32;
            let mut a_left = cfg.attn_left_chunks as i32;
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
                (&raw mut a_chunk).cast(),
                (&raw mut a_left).cast(),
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
        if let Some(dw_bias) = &layer.dw_bias {
            // LayerNorm conv: raw depthwise conv + bias, then LayerNorm + SiLU.
            prof.mark(gpu, stream, "dw");
            let mut a_x = act.gated.ptr();
            let mut a_w = layer.dw.ptr();
            let mut a_bs = 0u64;
            let mut a_bf = dw_bias.ptr();
            let mut a_y = act.branch.ptr();
            let mut lengths = act.a.ptr();
            let mut a_d = d as i32;
            let mut a_k = cfg.kernel as i32;
            let mut a_pad = cfg.conv_pad as i32;
            let mut args = [
                (&raw mut a_x).cast(),
                (&raw mut a_w).cast(),
                (&raw mut a_bs).cast(),
                (&raw mut a_bf).cast(),
                (&raw mut a_y).cast(),
                (&raw mut lengths).cast(),
                (&raw mut a_d).cast(),
                (&raw mut a_k).cast(),
                (&raw mut a_pad).cast(),
            ];
            gpu.launch_kernel(
                fns.dw_conv1d_bn_silu_f32,
                (d.div_ceil(256), t, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
            if let Some(gs) = layer.mats[5].group_shift() {
                prof.mark(gpu, stream, "ln_quant");
                let mut a_x = act.branch.ptr();
                let mut a_w = layer.bn_scale.ptr();
                let mut a_b = layer.bn_shift.ptr();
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
                    fns.ln_silu_quant_i8,
                    (t, 1, 1),
                    (256, 1, 1),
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
                let td = t
                    .checked_mul(d)
                    .ok_or_else(|| "conv norm elems overflow".to_string())?;
                let mut a_x = act.branch.ptr();
                let mut a_w = layer.bn_scale.ptr();
                let mut a_b = layer.bn_shift.ptr();
                let mut a_y = act.branch.ptr();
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
                    fns.layer_norm_f32,
                    (t, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
                let mut a_x = act.branch.ptr();
                let mut a_n = td as i32;
                let mut args = [(&raw mut a_x).cast(), (&raw mut a_n).cast()];
                gpu.launch_kernel(
                    fns.silu_f32,
                    (td.div_ceil(256), 1, 1),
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
        } else if let Some(gs) = layer.mats[5].group_shift() {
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
            let mut a_pad = cfg.conv_pad as i32;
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
                (&raw mut a_pad).cast(),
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
            let mut a_pad = cfg.conv_pad as i32;
            let mut args = [
                (&raw mut a_x).cast(),
                (&raw mut a_w).cast(),
                (&raw mut a_bs).cast(),
                (&raw mut a_bf).cast(),
                (&raw mut a_y).cast(),
                (&raw mut lengths).cast(),
                (&raw mut a_d).cast(),
                (&raw mut a_k).cast(),
                (&raw mut a_pad).cast(),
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
        // The stream and norm buffers swap roles at each layer boundary.
        if d <= 2048
            && layers
                .get(index + 1)
                .is_some_and(|next| next.mats[0].group_shift().is_some())
        {
            previous = Some((&layer.norms[4], cfg.ff_w1));
        } else {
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
    }

    prof.mark(gpu, stream, "end");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{Gpu, Layer, Upload};

    #[test]
    fn subsampling_matches_cpu() {
        if !Gpu::get().is_ok_and(Gpu::is_cuda) {
            return;
        }
        let gpu = CudaGpu::get().unwrap();
        gpu.set_current().unwrap();
        let stream = gpu.create_stream().unwrap();
        let event = gpu.create_event(false).unwrap();
        let (frames, mels, ch, d) = (253, 128, 256, 128);
        let mut seed = 323u32;
        let mut data = |n: usize, scale: f32| {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as f32 / u32::MAX as f32 - 0.5) * scale
                })
                .collect::<Vec<_>>()
        };
        let x = data(frames * mels, 4.);
        let mut input = gpu.alloc_pinned(x.len() * 4).unwrap();
        input
            .as_mut_bytes(x.len() * 4)
            .copy_from_slice(bytemuck::cast_slice(&x));
        for pad in [1, 2] {
            let mut weights = |n, k: usize| (data(n * k, 2. / (k as f32).sqrt()), data(n, 0.1));
            let bins = out_len(out_len(out_len(mels, pad), pad), pad);
            let conv = [weights(ch, 9), weights(ch, 9), weights(ch, 9)];
            let u = SubsamplingUpload {
                pad,
                mels,
                conv,
                dense: [weights(ch, ch), weights(ch, ch), weights(d, ch * bins)],
            };
            let expected = crate::models::parts::fastconformer::reference_subsampling(&u, &x);
            let sub = Subsampling::upload(gpu, u, d).unwrap();
            assert_eq!(sub.frames(frames) * d, expected.len());
            let bytes = expected.len() * 4;
            let out = gpu.alloc_dev(bytes).unwrap();
            let mut host = gpu.alloc_pinned(bytes).unwrap();
            let mut scratch = None;
            sub.run(
                gpu,
                stream.raw(),
                &mut scratch,
                input.as_ptr(),
                frames,
                out.ptr(),
            )
            .unwrap();
            gpu.download_dtoh_async(host.as_mut_ptr(), out.ptr(), bytes, stream.raw())
                .unwrap();
            gpu.wait_stream(stream.raw(), event.raw(), "subsampling test")
                .unwrap();
            let error = host
                .as_f32_slice(expected.len())
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .max_by(f32::total_cmp)
                .unwrap();
            assert!(error < 1e-5, "pad={pad} max_abs_err={error}");
        }
    }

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
            attn_chunk: 0,
            attn_left_chunks: 0,
            conv_pad: 1,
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
            conv_dw_bias: None,
        };
        let sine = |reach| data((2 * reach + 1) * width);
        let encoder = CudaEncoder::build(cfg, vec![upload], &sine(64), 64).unwrap();
        let input = data(64 * width);
        for frames in [32, 17, 31, 33, 64, 47, 16, 31] {
            let padded = encoder.encode(&input, frames, sine).unwrap();
            let exact = encoder
                .encode_rows(&input, frames as u32, frames as u32, None, sine, None)
                .unwrap()
                .unwrap();
            assert_eq!(padded.len(), frames * width);
            assert_eq!(&*padded, &*exact, "{frames} frames");
        }
    }

    #[test]
    fn relative_attention_and_layers_match_cpu() {
        if !Gpu::get().is_ok_and(Gpu::is_cuda) {
            return;
        }
        const D: usize = 128;
        const T: usize = 37;
        let data = |n| {
            (0..n)
                .map(|i| ((i * 137 + i * i * 11) % 1009) as f32 / 421.0 - 1.0)
                .collect::<Vec<_>>()
        };
        let ones = vec![1.; D];
        let zeros = vec![0.; D];
        let bias = data(D);
        // Identity Q, K, V, position and output projections. Zero FF and
        // convolution branches isolate attention and the inter-layer norms.
        let matrix = |rows, identity| {
            let mut w = vec![0i8; rows * D];
            if identity {
                for i in 0..rows {
                    w[i * D + i % D] = 1;
                }
            }
            Mat::from_layer(
                &Layer::int8_bytes(rows, D, 128, &w, &vec![1.; rows], None, Upload::AtLoad)
                    .unwrap(),
            )
        };
        let upload = || LayerUpload {
            norms: [(&ones, &zeros); 5],
            mats: [1, 1, 3, 1, 2, 1, 1, 1]
                .into_iter()
                .enumerate()
                .map(|(i, n)| matrix(n * D, i == 2 || i == 3))
                .collect(),
            rel_k: matrix(D, true),
            bias_u: &bias,
            bias_v: &zeros,
            dw: &zeros,
            bn_scale: &ones,
            bn_shift: &zeros,
            conv_dw_bias: None,
        };
        let norm = |x: &mut [f32]| {
            let mean = x.iter().sum::<f32>() / D as f32;
            let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / D as f32;
            for v in x {
                *v = (*v - mean) / (var + 1e-5).sqrt();
            }
        };
        let quant = |x: &mut [f32]| {
            let scale = x.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
            for v in x {
                *v = (*v * scale.recip()).round_ties_even() * scale;
            }
        };
        let check = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            let max = a
                .iter()
                .zip(b)
                .map(|(x, y)| {
                    assert!(x.is_finite() && y.is_finite());
                    (x - y).abs()
                })
                .fold(0., f32::max);
            assert!(max < 1e-4, "max error {max}");
        };
        for heads in [1, 2] {
            let cfg = Cfg {
                d: D as u32,
                f: D as u32,
                heads,
                kernel: 1,
                input_scale: 1.,
                min_reach: T as u32,
                ff_w1: 0.5,
                conv_w1: 1.,
                norm_eps: 1e-5,
                attn_chunk: 0,
                attn_left_chunks: 0,
                conv_pad: 0,
            };
            let mut pos = data((2 * T + 1) * D);
            let enc = CudaEncoder::build(cfg, vec![upload(), upload()], &pos, T as u32).unwrap();
            let mut x = data(T * D);
            let out = enc.encode(&x, T, |_| unreachable!()).unwrap();
            for row in pos.as_chunks_mut::<D>().0 {
                quant(row);
            }
            let hd = D / heads as usize;
            let mut ctx = vec![0.; T * D];
            for _ in 0..2 {
                let mut qkv = x.clone();
                for row in qkv.as_chunks_mut::<D>().0 {
                    norm(row);
                    quant(row);
                }
                for i in 0..T {
                    for h in (0..D).step_by(hd) {
                        let mut scores = (0..T)
                            .map(|j| {
                                (h..h + hd)
                                    .map(|e| {
                                        let q = qkv[i * D + e];
                                        (q + bias[e]) * qkv[j * D + e]
                                            + q * pos[(T + j - i) * D + e]
                                    })
                                    .sum::<f32>()
                                    / (hd as f32).sqrt()
                            })
                            .collect::<Vec<_>>();
                        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        for s in &mut scores {
                            *s = (*s - max).exp();
                        }
                        let sum = scores.iter().sum::<f32>();
                        for e in h..h + hd {
                            ctx[i * D + e] = scores
                                .iter()
                                .enumerate()
                                .map(|(j, s)| s * qkv[j * D + e])
                                .sum::<f32>()
                                / sum;
                        }
                    }
                }
                for (row, c) in x
                    .as_chunks_mut::<D>()
                    .0
                    .iter_mut()
                    .zip(ctx.as_chunks::<D>().0)
                {
                    let mut branch = c.to_vec();
                    quant(&mut branch);
                    for (v, b) in row.iter_mut().zip(branch) {
                        *v += b;
                    }
                    norm(row);
                }
            }
            let state = enc.state.lock();
            let stream = state.stream.raw();
            let mut host = enc.gpu.alloc_pinned(ctx.len() * 4).unwrap();
            enc.gpu
                .download_dtoh_async(
                    host.as_mut_ptr(),
                    state.act.ctx.ptr(),
                    ctx.len() * 4,
                    stream,
                )
                .unwrap();
            enc.gpu
                .wait_stream(stream, state.wait_ev.raw(), "attention test")
                .unwrap();
            check(host.as_f32_slice(ctx.len()), &ctx);
            check(&out, &x);
        }
    }
}
