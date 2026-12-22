//! Resident NVIDIA CUDA greedy decoder for Canary (`canary`).
//!
//! Consumes the FastConformer encoder output directly from VRAM (zero DtoH copy),
//! computes all layer `cross_kv` projections in F16 via Tensor Core GEMMs, and
//! executes prompt prefill plus all autoregressive tokens in one cooperative
//! megakernel launch reusing Cohere 2's `C2MatDesc` and GEMV helpers.

use super::{CudaBuf, CudaEvent, CudaGpu, CudaLayer, PinnedBuf};
use crate::cpu::gemm::Precision;
use crate::cpu::tensors::Tensors;
use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;

const C2_MAT_BIAS: i32 = 1;
const C2_MAT_INT8: i32 = 2;
const DEC_MAX_PROMPT: usize = 32;
const DEC_MAX_GRID: usize = 1024;
const HD: usize = 128;
const LAYER_NORM_EPS: f32 = 1e-5;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MatDesc {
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
struct LayerDesc {
    norm_self_w: u64,
    norm_self_b: u64,
    norm_cross_w: u64,
    norm_cross_b: u64,
    norm_mlp_w: u64,
    norm_mlp_b: u64,
    self_qkv: MatDesc,
    self_out: MatDesc,
    cross_q: MatDesc,
    cross_out: MatDesc,
    fc1: MatDesc,
    fc2: MatDesc,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BestRec {
    val: f32,
    id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CanaryDecArgs {
    layers_ptr: u64,
    embed_norm_w: u64,
    embed_norm_b: u64,
    final_norm_w: u64,
    final_norm_b: u64,
    pos_enc: u64,
    cross_kv_f16: u64,
    k_cache_f16: u64,
    v_cache_f16: u64,
    x_f32: u64,
    norm_f32: u64,
    qkv_f32: u64,
    att_f32: u64,
    ffn_f32: u64,
    cross_partial: u64,
    x_q8: u64,
    x_qs: u64,
    partials: u64,
    state_ctrl: u64,
    bars: u64,
    out_buf: u64,
    embed: MatDesc,
    head: MatDesc,
    prompt: [u32; DEC_MAX_PROMPT],
    eps: f32,
    n_layers: i32,
    d: i32,
    heads: i32,
    ffn: i32,
    vocab: i32,
    frames: i32,
    prompt_len: i32,
    max_length: i32,
    eos: i32,
    max_out: i32,
    _pad: i32,
}

struct DecMat {
    _w: Arc<CudaBuf>,
    _s: Option<Arc<CudaBuf>>,
    _b: Option<Arc<CudaBuf>>,
    desc: MatDesc,
}

struct LayerBufs {
    _keep: Vec<Arc<CudaBuf>>,
    _mats: Vec<DecMat>,
    cross_kv: CudaLayer,
}

struct Scratch {
    cross_cap: usize,
    cross_kv_f16: CudaBuf,
    cross_tmp: CudaBuf,
    xq_enc: CudaBuf,
    xs_enc: CudaBuf,
    k_cache_f16: CudaBuf,
    v_cache_f16: CudaBuf,
    x_f32: CudaBuf,
    norm_f32: CudaBuf,
    qkv_f32: CudaBuf,
    att_f32: CudaBuf,
    ffn_f32: CudaBuf,
    cross_partial: CudaBuf,
    x_q8: CudaBuf,
    x_qs: CudaBuf,
    partials: CudaBuf,
    state_ctrl: CudaBuf,
    bars: CudaBuf,
    out_buf: CudaBuf,
    args_dev: CudaBuf,
    wait_ev: CudaEvent,
    pinned_args: PinnedBuf,
    pinned_out: PinnedBuf,
}

pub(crate) struct CanaryCuda {
    gpu: &'static CudaGpu,
    d: usize,
    heads: usize,
    ffn: usize,
    vocab: usize,
    max_tokens: usize,
    eos: usize,
    grid_x: u32,
    _embed: DecMat,
    embed_desc: MatDesc,
    _head: DecMat,
    head_desc: MatDesc,
    embed_norm: (Arc<CudaBuf>, Arc<CudaBuf>),
    final_norm: (Arc<CudaBuf>, Arc<CudaBuf>),
    pos_enc: Arc<CudaBuf>,
    layers: Vec<LayerBufs>,
    layers_desc: Arc<CudaBuf>,
    scratch: parking_lot::Mutex<Scratch>,
}

impl fmt::Debug for CanaryCuda {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CanaryCuda")
            .field("d", &self.d)
            .field("layers", &self.layers.len())
            .finish_non_exhaustive()
    }
}

fn upload_f32(gpu: &CudaGpu, data: &[f32]) -> Result<Arc<CudaBuf>, String> {
    gpu.upload_weight_bytes(bytemuck::cast_slice(data))
}

fn load_dec_mat(
    gpu: &CudaGpu,
    t: &Tensors,
    parts: &[(&str, usize)],
    k: usize,
) -> Result<DecMat, String> {
    let n: usize = parts.iter().map(|(_, rows)| *rows).sum();
    let all_q8 = k.is_multiple_of(32)
        && parts
            .iter()
            .all(|(name, _)| t.precision_of(&format!("{name}.weight")) == Precision::Q8_0);
    let any_bias = parts.iter().any(|(name, _)| t.has(&format!("{name}.bias")));
    let bias = if any_bias {
        let mut b = Vec::with_capacity(n);
        for &(name, rows) in parts {
            let bname = format!("{name}.bias");
            if t.has(&bname) {
                b.extend_from_slice(&t.f32_len(&bname, rows)?);
            } else {
                b.resize(b.len() + rows, 0.0);
            }
        }
        Some(upload_f32(gpu, &b)?)
    } else {
        None
    };
    let bias_ptr = bias
        .as_ref()
        .map_or_else(|| gpu.dummy_bias_ptr(), |b| b.ptr());
    let bias_flag = if bias.is_some() { C2_MAT_BIAS } else { 0 };
    if all_q8 {
        let groups = k / 32;
        let mut codes = Vec::with_capacity(n * k);
        let mut scales = Vec::with_capacity(n * groups);
        for &(name, rows) in parts {
            let q = t.q8_0(&format!("{name}.weight"), rows * k)?;
            codes.extend_from_slice(&q.codes);
            for &s in &q.scales {
                scales.push(crate::cpu::tensors::f32_to_f16(s));
            }
        }
        let w = gpu.upload_weight_bytes(bytemuck::cast_slice(&codes))?;
        let s = gpu.upload_weight_bytes(bytemuck::cast_slice(&scales))?;
        let desc = MatDesc {
            w_ptr: w.ptr(),
            s_ptr: s.ptr(),
            bias_ptr,
            n: n as i32,
            k: k as i32,
            flags: C2_MAT_INT8 | bias_flag,
            gshift: 5,
        };
        Ok(DecMat {
            _w: w,
            _s: Some(s),
            _b: bias,
            desc,
        })
    } else {
        let mut bits = Vec::with_capacity(n * k);
        for &(name, rows) in parts {
            bits.extend_from_slice(&t.f16_bits(&format!("{name}.weight"), rows * k)?);
        }
        let w = gpu.upload_weight_bytes(bytemuck::cast_slice(&bits))?;
        let desc = MatDesc {
            w_ptr: w.ptr(),
            s_ptr: 0,
            bias_ptr,
            n: n as i32,
            k: k as i32,
            flags: bias_flag,
            gshift: 0,
        };
        Ok(DecMat {
            _w: w,
            _s: None,
            _b: bias,
            desc,
        })
    }
}

fn load_cuda_stacked(t: &Tensors, parts: &[(&str, usize)], k: usize) -> Result<CudaLayer, String> {
    let n: usize = parts.iter().map(|(_, rows)| *rows).sum();
    let all_q8 = k.is_multiple_of(32)
        && parts
            .iter()
            .all(|(name, _)| t.precision_of(&format!("{name}.weight")) == Precision::Q8_0);
    let any_bias = parts.iter().any(|(name, _)| t.has(&format!("{name}.bias")));
    let bias = if any_bias {
        let mut b = Vec::with_capacity(n);
        for &(name, rows) in parts {
            let bname = format!("{name}.bias");
            if t.has(&bname) {
                b.extend_from_slice(&t.f32_len(&bname, rows)?);
            } else {
                b.resize(b.len() + rows, 0.0);
            }
        }
        Some(b)
    } else {
        None
    };
    if all_q8 {
        let groups = k / 32;
        let mut codes = Vec::with_capacity(n * k);
        let mut scales = Vec::with_capacity(n * groups);
        for &(name, rows) in parts {
            let q = t.q8_0(&format!("{name}.weight"), rows * k)?;
            codes.extend_from_slice(&q.codes);
            scales.extend_from_slice(&q.scales);
        }
        CudaLayer::int8_bytes(n, k, 32, &codes, &scales, bias.as_deref())
    } else {
        let mut bits = Vec::with_capacity(n * k);
        for &(name, rows) in parts {
            bits.extend_from_slice(&t.f16_bits(&format!("{name}.weight"), rows * k)?);
        }
        CudaLayer::f16_bits(n, k, &bits, bias.as_deref())
    }
}

impl CanaryCuda {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load(
        t: &Tensors,
        d: usize,
        heads: usize,
        ffn: usize,
        n_layers: usize,
        vocab: usize,
        max_tokens: usize,
        eos: usize,
        positions: &[f32],
    ) -> Result<Self, String> {
        let gpu = CudaGpu::get()?;
        gpu.check_alive()?;
        if !gpu.supports_cooperative_launch()
            || d == 0
            || d > 2048
            || heads == 0
            || !d.is_multiple_of(heads)
            || d / heads != HD
            || !d.is_multiple_of(32)
            || !ffn.is_multiple_of(32)
            || vocab == 0
            || max_tokens == 0
            || positions.len() != max_tokens * d
        {
            return Err("Canary CUDA decoder shape unsupported".into());
        }
        gpu.set_current()?;
        let occ = gpu.max_active_blocks_per_sm(gpu.fns().canary_dec_megakernel, 512, 0)?;
        if occ == 0 {
            return Err("Canary CUDA decoder occupancy is zero".into());
        }
        let grid_x = gpu
            .sm_count()
            .max(heads as u32)
            .min((gpu.sm_count() * occ).min(DEC_MAX_GRID as u32));

        let embed = load_dec_mat(gpu, t, &[("model.decoder.embed_tokens", vocab)], d)?;
        let embed_desc = embed.desc;
        let head = if t.has("proj_out.weight") {
            load_dec_mat(gpu, t, &[("proj_out", vocab)], d)?
        } else {
            load_dec_mat(gpu, t, &[("model.decoder.embed_tokens", vocab)], d)?
        };
        let head_desc = head.desc;
        let norm_pair = |name: &str| -> Result<(Arc<CudaBuf>, Arc<CudaBuf>), String> {
            Ok((
                upload_f32(gpu, &t.f32_len(&format!("{name}.weight"), d)?)?,
                upload_f32(gpu, &t.f32_len(&format!("{name}.bias"), d)?)?,
            ))
        };
        let embed_norm = norm_pair("model.decoder.embedding_layernorm")?;
        let final_norm = norm_pair("model.decoder.norm")?;
        let pos_enc = upload_f32(gpu, positions)?;

        let mut layers = Vec::with_capacity(n_layers);
        let mut descs = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("model.decoder.layers.{i}");
            let s_q = format!("{p}.self_attn.q_proj");
            let s_k = format!("{p}.self_attn.k_proj");
            let s_v = format!("{p}.self_attn.v_proj");
            let s_o = format!("{p}.self_attn.o_proj");
            let c_q = format!("{p}.encoder_attn.q_proj");
            let c_k = format!("{p}.encoder_attn.k_proj");
            let c_v = format!("{p}.encoder_attn.v_proj");
            let c_o = format!("{p}.encoder_attn.o_proj");
            let fc1_n = format!("{p}.mlp.fc1");
            let fc2_n = format!("{p}.mlp.fc2");

            let ns = norm_pair(&format!("{p}.input_layernorm"))?;
            let nc = norm_pair(&format!("{p}.post_attention_layernorm"))?;
            let nm = norm_pair(&format!("{p}.final_layernorm"))?;
            let self_qkv = load_dec_mat(gpu, t, &[(&s_q, d), (&s_k, d), (&s_v, d)], d)?;
            let self_out = load_dec_mat(gpu, t, &[(&s_o, d)], d)?;
            let cross_q = load_dec_mat(gpu, t, &[(&c_q, d)], d)?;
            let cross_kv = load_cuda_stacked(t, &[(&c_k, d), (&c_v, d)], d)?;
            let cross_out = load_dec_mat(gpu, t, &[(&c_o, d)], d)?;
            let fc1 = load_dec_mat(gpu, t, &[(&fc1_n, ffn)], d)?;
            let fc2 = load_dec_mat(gpu, t, &[(&fc2_n, d)], ffn)?;

            descs.push(LayerDesc {
                norm_self_w: ns.0.ptr(),
                norm_self_b: ns.1.ptr(),
                norm_cross_w: nc.0.ptr(),
                norm_cross_b: nc.1.ptr(),
                norm_mlp_w: nm.0.ptr(),
                norm_mlp_b: nm.1.ptr(),
                self_qkv: self_qkv.desc,
                self_out: self_out.desc,
                cross_q: cross_q.desc,
                cross_out: cross_out.desc,
                fc1: fc1.desc,
                fc2: fc2.desc,
            });
            layers.push(LayerBufs {
                _keep: vec![ns.0, ns.1, nc.0, nc.1, nm.0, nm.1],
                _mats: vec![self_qkv, self_out, cross_q, cross_out, fc1, fc2],
                cross_kv,
            });
        }
        let layers_desc = gpu.upload_weight_bytes(bytemuck::cast_slice(&descs))?;

        let init_cross = 512usize;
        let kv_bytes = (n_layers.max(1) * heads * max_tokens * HD * 2).max(16);
        let max_k = d.max(ffn).max(32);
        let out_words = 1 + max_tokens;
        let scratch = Scratch {
            cross_cap: init_cross,
            cross_kv_f16: gpu.alloc_dev((n_layers.max(1) * init_cross * 2 * d * 2).max(16))?,
            cross_tmp: gpu.alloc_dev((init_cross * 2 * d * 4).max(16))?,
            xq_enc: gpu.alloc_dev((init_cross * d).max(16))?,
            xs_enc: gpu.alloc_dev((init_cross * d.div_ceil(32) * 4).max(16))?,
            k_cache_f16: gpu.alloc_dev(kv_bytes)?,
            v_cache_f16: gpu.alloc_dev(kv_bytes)?,
            x_f32: gpu.alloc_dev((9 * d * 4).max(16))?,
            norm_f32: gpu.alloc_dev((9 * d * 4).max(16))?,
            qkv_f32: gpu.alloc_dev((9 * 3 * d * 4).max(16))?,
            att_f32: gpu.alloc_dev((9 * d * 4).max(16))?,
            ffn_f32: gpu.alloc_dev((9 * ffn * 4).max(16))?,
            cross_partial: gpu.alloc_dev((heads * 16 * 132 * 4).max(16))?,
            x_q8: gpu.alloc_dev(max_k.max(16))?,
            x_qs: gpu.alloc_dev((max_k.div_ceil(32) * 4).max(16))?,
            partials: gpu.alloc_dev((grid_x as usize * size_of::<BestRec>()).max(16))?,
            state_ctrl: gpu.alloc_dev(32)?,
            bars: gpu.alloc_dev_zeroed(64 * 4)?,
            out_buf: gpu.alloc_dev((out_words * 4).max(16))?,
            args_dev: gpu.alloc_dev(size_of::<CanaryDecArgs>())?,
            wait_ev: gpu.create_event(false)?,
            pinned_args: gpu.alloc_pinned(size_of::<CanaryDecArgs>().max(256))?,
            pinned_out: gpu.alloc_pinned((out_words * 4).max(256))?,
        };
        Ok(Self {
            gpu,
            d,
            heads,
            ffn,
            vocab,
            max_tokens,
            eos,
            grid_x,
            _embed: embed,
            embed_desc,
            _head: head,
            head_desc,
            embed_norm,
            final_norm,
            pos_enc,
            layers,
            layers_desc,
            scratch: parking_lot::Mutex::new(scratch),
        })
    }

    pub(crate) fn decode_on_stream(
        &self,
        stream: *mut c_void,
        enc_ptr: u64,
        frames: usize,
        prompt: &[usize],
    ) -> Result<Vec<usize>, String> {
        if prompt.is_empty()
            || prompt.len() > DEC_MAX_PROMPT
            || prompt.len() > self.max_tokens
            || frames == 0
        {
            return Err("Canary CUDA unsupported prompt or empty frames".into());
        }
        self.gpu.check_alive()?;
        self.gpu.set_current()?;
        let mut sc = self.scratch.lock();
        if frames > sc.cross_cap {
            let cap = frames.next_power_of_two();
            sc.cross_kv_f16 = self
                .gpu
                .alloc_dev((self.layers.len().max(1) * cap * 2 * self.d * 2).max(16))?;
            sc.cross_tmp = self.gpu.alloc_dev((cap * 2 * self.d * 4).max(16))?;
            sc.xq_enc = self.gpu.alloc_dev((cap * self.d).max(16))?;
            sc.xs_enc = self
                .gpu
                .alloc_dev((cap * self.d.div_ceil(32) * 4).max(16))?;
            sc.cross_cap = cap;
        }
        let layer_kv_bytes = frames * 2 * self.d * 2;
        for (l, lb) in self.layers.iter().enumerate() {
            let dst = sc.cross_kv_f16.ptr() + (l * layer_kv_bytes) as u64;
            self.gpu.encode_layer_gemm_f16out(
                stream,
                &lb.cross_kv,
                enc_ptr,
                sc.xq_enc.ptr(),
                sc.xs_enc.ptr(),
                dst,
                sc.cross_tmp.ptr(),
                frames as u32,
                0,
            )?;
        }

        let mut prompt_arr = [0u32; DEC_MAX_PROMPT];
        for (dst, &tok) in prompt_arr.iter_mut().zip(prompt) {
            if tok >= self.vocab {
                return Err(format!("Canary prompt token {tok} >= vocab"));
            }
            *dst = tok as u32;
        }
        let max_out = self.max_tokens.saturating_sub(prompt.len());
        let args = CanaryDecArgs {
            layers_ptr: self.layers_desc.ptr(),
            embed_norm_w: self.embed_norm.0.ptr(),
            embed_norm_b: self.embed_norm.1.ptr(),
            final_norm_w: self.final_norm.0.ptr(),
            final_norm_b: self.final_norm.1.ptr(),
            pos_enc: self.pos_enc.ptr(),
            cross_kv_f16: sc.cross_kv_f16.ptr(),
            k_cache_f16: sc.k_cache_f16.ptr(),
            v_cache_f16: sc.v_cache_f16.ptr(),
            x_f32: sc.x_f32.ptr(),
            norm_f32: sc.norm_f32.ptr(),
            qkv_f32: sc.qkv_f32.ptr(),
            att_f32: sc.att_f32.ptr(),
            ffn_f32: sc.ffn_f32.ptr(),
            cross_partial: sc.cross_partial.ptr(),
            x_q8: sc.x_q8.ptr(),
            x_qs: sc.x_qs.ptr(),
            partials: sc.partials.ptr(),
            state_ctrl: sc.state_ctrl.ptr(),
            bars: sc.bars.ptr(),
            out_buf: sc.out_buf.ptr(),
            embed: self.embed_desc,
            head: self.head_desc,
            prompt: prompt_arr,
            eps: LAYER_NORM_EPS,
            n_layers: self.layers.len() as i32,
            d: self.d as i32,
            heads: self.heads as i32,
            ffn: self.ffn as i32,
            vocab: self.vocab as i32,
            frames: frames as i32,
            prompt_len: prompt.len() as i32,
            max_length: self.max_tokens as i32,
            eos: self.eos as i32,
            max_out: max_out as i32,
            _pad: 0,
        };
        let args_bytes = size_of::<CanaryDecArgs>();
        sc.pinned_args
            .as_mut_bytes(args_bytes)
            .copy_from_slice(bytemuck::bytes_of(&args));
        self.gpu.memset_d32_async(sc.bars.ptr(), 0, 64, stream)?;
        self.gpu.upload_htod_async(
            sc.args_dev.ptr(),
            sc.pinned_args.as_ptr(),
            args_bytes,
            stream,
        )?;
        let mut a_args = sc.args_dev.ptr();
        let mut kargs: [*mut c_void; 1] = [(&raw mut a_args).cast()];
        self.gpu.launch_cooperative_kernel(
            self.gpu.fns().canary_dec_megakernel,
            (self.grid_x, 1, 1),
            (512, 1, 1),
            0,
            stream,
            &mut kargs,
        )?;
        let out_bytes = (1 + max_out) * 4;
        let host_out = sc.pinned_out.as_mut_ptr();
        self.gpu
            .download_dtoh_async(host_out, sc.out_buf.ptr(), out_bytes, stream)?;
        self.gpu
            .wait_stream(stream, sc.wait_ev.raw(), "cuda canary decoder")?;
        let words: &[u32] = bytemuck::cast_slice(sc.pinned_out.as_mut_bytes(out_bytes));
        let count = (words[0] as usize).min(max_out);
        Ok(words[1..1 + count].iter().map(|&id| id as usize).collect())
    }
}
