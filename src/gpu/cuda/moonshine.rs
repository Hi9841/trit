//! Resident NVIDIA CUDA engine for Moonshine (`moonshine-tiny`, `moonshine-base`).
//!
//! Runs the conv stem, encoder Transformer, `cross_kv` projections, and either
//! greedy decoding (one cooperative loop) or batched beam decoding (fused
//! `log_sum_exp + top-K` returning only `m * sizeof(WdBeamRec)` bytes per step)
//! end-to-end on CUDA with zero intermediate DtoH copies.

use super::{CudaBuf, CudaEvent, CudaGpu, CudaLayer, CudaStream, PinnedBuf};
use crate::cpu::buf::Buf;
use crate::cpu::tensors::Tensors;
use crate::models::parts::beam::StepOut;
use parking_lot::Mutex;
use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;

const MAX_SLOTS: usize = 8;
const MAX_TOPK: usize = 16;
const MAX_GRID: usize = 1024;
const MAX_CROSS_SPLITS: usize = 64;
const LN_EPS: f32 = 1e-5;
const CTRL_WORDS: usize = 32; // tokens[8], positions[8], src_slots[8], misc[8]

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BeamRec {
    max_v: f32,
    sum_v: f32,
    top_v: [f32; MAX_TOPK],
    top_id: [u32; MAX_TOPK],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecLayerDesc {
    norm_self_w: u64,
    self_qkv_w: u64,
    self_out_w: u64,
    norm_cross_w: u64,
    cross_q_w: u64,
    cross_out_w: u64,
    norm_mlp_w: u64,
    fc1_w: u64,
    fc1_b: u64,
    fc2_w: u64,
    fc2_b: u64,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MsDecArgs {
    layers_ptr: u64,
    embed_w: u64,
    head_w: u64,
    final_norm_w: u64,
    rope_cs: u64,
    cross_kv_f16: u64,
    cross_part: u64,
    k_src: u64,
    v_src: u64,
    k_dst: u64,
    v_dst: u64,
    x_f32: u64,
    ln_f32: u64,
    qkv_f32: u64,
    att_f32: u64,
    ffn_f32: u64,
    logits_f32: u64,
    beam_scratch: u64,
    beam_out: u64,
    control: u64,
    bars: u64,
    out_buf: u64,
    eps: f32,
    n_layers: i32,
    d: i32,
    heads: i32,
    hd: i32,
    rot: i32,
    ffn: i32,
    vocab: i32,
    frames: i32,
    max_tokens: i32,
    m: i32,
    need_gather: i32,
    topk_k: i32,
    greedy_eos: i32,
    greedy_limit: i32,
    cross_splits: i32,
    tok: [u32; MAX_SLOTS],
    pos: [u32; MAX_SLOTS],
    src: [u32; MAX_SLOTS],
}

struct EncLayer {
    norm_attn_w: Arc<CudaBuf>,
    qkv: CudaLayer,
    out: CudaLayer,
    norm_mlp_w: Arc<CudaBuf>,
    fc1: CudaLayer,
    fc2: CudaLayer,
}

struct DecLayer {
    _keep: Vec<Arc<CudaBuf>>,
    cross_kv: CudaLayer,
}

struct State {
    stream: CudaStream,
    wait_ev: CudaEvent,
    sample_cap: usize,
    frame_cap: usize,
    col_cap: usize,
    samples_dev: CudaBuf,
    gn_stats: CudaBuf,
    enc_a: CudaBuf,
    enc_b: CudaBuf,
    enc_norm: CudaBuf,
    enc_qkv: CudaBuf,
    enc_att: CudaBuf,
    enc_ffn: CudaBuf,
    enc_cols: CudaBuf,
    xq: CudaBuf,
    xs: CudaBuf,
    cross_kv_f16: CudaBuf,
    cross_part: CudaBuf,
    cross_tmp: CudaBuf,
    k_cache: [CudaBuf; 2],
    v_cache: [CudaBuf; 2],
    x_f32: CudaBuf,
    ln_f32: CudaBuf,
    qkv_f32: CudaBuf,
    att_f32: CudaBuf,
    ffn_f32: CudaBuf,
    logits_f32: CudaBuf,
    beam_scratch: CudaBuf,
    beam_out: CudaBuf,
    control: CudaBuf,
    bars: CudaBuf,
    out_buf: CudaBuf,
    pinned_in: Option<PinnedBuf>,
    pinned_logits: PinnedBuf,
    pinned_beam: PinnedBuf,
    pinned_out: PinnedBuf,
    active_gen: u64,
    active_frames: usize,
    active_bank: usize,
    slot_len: [usize; MAX_SLOTS],
}

pub(crate) struct MoonshineCuda {
    gpu: &'static CudaGpu,
    d: usize,
    heads: usize,
    hd: usize,
    rot: usize,
    ffn: usize,
    vocab: usize,
    max_tokens: usize,
    bos: usize,
    eos: usize,
    grid_x: u32,
    conv1_w: Arc<CudaBuf>,
    gn_w: Arc<CudaBuf>,
    gn_b: Arc<CudaBuf>,
    conv2: CudaLayer,
    conv3: CudaLayer,
    zero_enc_b: Arc<CudaBuf>,
    enc_layers: Vec<EncLayer>,
    enc_norm_w: Arc<CudaBuf>,
    enc_rope_cap: usize,
    enc_rope_cs: Mutex<Arc<CudaBuf>>,
    dec_rope_cs: Arc<CudaBuf>,
    embed_w: Arc<CudaBuf>,
    head_w: Arc<CudaBuf>,
    dec_norm_w: Arc<CudaBuf>,
    dec_layers: Vec<DecLayer>,
    dec_layers_desc: Arc<CudaBuf>,
    state: Mutex<State>,
}

impl fmt::Debug for MoonshineCuda {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MoonshineCuda")
            .field("d", &self.d)
            .field("enc", &self.enc_layers.len())
            .field("dec", &self.dec_layers.len())
            .finish_non_exhaustive()
    }
}

fn build_rope_cs(max_pos: usize, rot: usize, base: f32) -> Vec<f32> {
    let half = rot / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| base.powf(-((2 * i) as f32) / rot as f32))
        .collect();
    let mut out = vec![0.0f32; max_pos * rot];
    for pos in 0..max_pos {
        let p = pos as f32;
        for (i, &f) in inv.iter().enumerate() {
            let (s, c) = (p * f).sin_cos();
            out[pos * rot + i] = c;
            out[pos * rot + half + i] = s;
        }
    }
    out
}

fn upload_f32(gpu: &CudaGpu, data: &[f32]) -> Result<Arc<CudaBuf>, String> {
    gpu.upload_weight_bytes(bytemuck::cast_slice(data))
}

fn upload_f16_mat(
    gpu: &CudaGpu,
    t: &Tensors,
    name: &str,
    n: usize,
    k: usize,
) -> Result<Arc<CudaBuf>, String> {
    let bits = t.f16_bits(name, n * k)?;
    gpu.upload_weight_bytes(bytemuck::cast_slice(&bits))
}

fn upload_f16_stacked(
    gpu: &CudaGpu,
    t: &Tensors,
    names: &[&str],
    n_each: usize,
    k: usize,
) -> Result<Arc<CudaBuf>, String> {
    let mut bits = Vec::with_capacity(names.len() * n_each * k);
    for name in names {
        bits.extend_from_slice(&t.f16_bits(name, n_each * k)?);
    }
    gpu.upload_weight_bytes(bytemuck::cast_slice(&bits))
}

fn upload_opt_bias(
    gpu: &CudaGpu,
    t: &Tensors,
    bias_name: &str,
    n: usize,
) -> Result<Option<Arc<CudaBuf>>, String> {
    if t.has(bias_name) {
        Ok(Some(upload_f32(gpu, &t.f32_len(bias_name, n)?)?))
    } else {
        Ok(None)
    }
}

fn load_f16_layer(
    t: &Tensors,
    names: &[&str],
    bias_name: Option<&str>,
    n_each: usize,
    k: usize,
) -> Result<CudaLayer, String> {
    let total_n = names.len() * n_each;
    let mut bits = Vec::with_capacity(total_n * k);
    for name in names {
        bits.extend_from_slice(&t.f16_bits(name, n_each * k)?);
    }
    let bias = match bias_name {
        Some(bn) if t.has(bn) => Some(t.f32_len(bn, total_n)?),
        _ => None,
    };
    CudaLayer::f16_bits(total_n, k, &bits, bias.as_deref())
}

impl MoonshineCuda {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load(
        t: &Tensors,
        d: usize,
        heads: usize,
        ffn: usize,
        enc_n: usize,
        dec_n: usize,
        vocab: usize,
        max_tokens: usize,
        bos: usize,
        eos: usize,
        rot: usize,
        rope_base: f32,
        tied: bool,
    ) -> Result<Self, String> {
        let gpu = CudaGpu::get()?;
        gpu.check_alive()?;
        let hd = d / heads;
        if !gpu.supports_cooperative_launch()
            || d == 0
            || d > 512
            || !d.is_multiple_of(32)
            || !ffn.is_multiple_of(32)
            || heads == 0
            || heads > 16
            || !d.is_multiple_of(heads)
            || hd > 64
            || !hd.is_multiple_of(2)
            || rot > hd
            || !rot.is_multiple_of(2)
            || enc_n == 0
            || dec_n == 0
            || vocab == 0
            || max_tokens == 0
        {
            return Err("Moonshine CUDA shape unsupported".into());
        }
        gpu.set_current()?;
        let occ = gpu.max_active_blocks_per_sm(gpu.fns().ms_dec_megakernel, 128, 0)?;
        if occ == 0 {
            return Err("Moonshine CUDA decoder occupancy is zero".into());
        }
        let grid_x = gpu.sm_count().max(heads as u32).min(MAX_GRID as u32);

        let conv1_w = upload_f32(gpu, &t.f32_len("model.encoder.conv1.weight", d * 127)?)?;
        let gn_w = upload_f32(gpu, &t.f32_len("model.encoder.groupnorm.weight", d)?)?;
        let gn_b = upload_f32(gpu, &t.f32_len("model.encoder.groupnorm.bias", d)?)?;
        let conv2 = load_f16_layer(
            t,
            &["model.encoder.conv2.weight"],
            Some("model.encoder.conv2.bias"),
            2 * d,
            7 * d,
        )?;
        let conv3 = load_f16_layer(
            t,
            &["model.encoder.conv3.weight"],
            Some("model.encoder.conv3.bias"),
            d,
            6 * d,
        )?;
        let zero_enc_b = upload_f32(gpu, &vec![0.0f32; d])?;
        let enc_norm_w = upload_f32(gpu, &t.f32_len("model.encoder.layer_norm.weight", d)?)?;

        let mut enc_layers = Vec::with_capacity(enc_n);
        for i in 0..enc_n {
            let p = format!("model.encoder.layers.{i}");
            let q = format!("{p}.self_attn.q_proj.weight");
            let k = format!("{p}.self_attn.k_proj.weight");
            let v = format!("{p}.self_attn.v_proj.weight");
            enc_layers.push(EncLayer {
                norm_attn_w: upload_f32(
                    gpu,
                    &t.f32_len(&format!("{p}.input_layernorm.weight"), d)?,
                )?,
                qkv: load_f16_layer(t, &[&q, &k, &v], None, d, d)?,
                out: load_f16_layer(t, &[&format!("{p}.self_attn.o_proj.weight")], None, d, d)?,
                norm_mlp_w: upload_f32(
                    gpu,
                    &t.f32_len(&format!("{p}.post_attention_layernorm.weight"), d)?,
                )?,
                fc1: load_f16_layer(
                    t,
                    &[&format!("{p}.mlp.fc1.weight")],
                    Some(&format!("{p}.mlp.fc1.bias")),
                    ffn,
                    d,
                )?,
                fc2: load_f16_layer(
                    t,
                    &[&format!("{p}.mlp.fc2.weight")],
                    Some(&format!("{p}.mlp.fc2.bias")),
                    d,
                    ffn,
                )?,
            });
        }

        let embed_w = upload_f16_mat(gpu, t, "model.decoder.embed_tokens.weight", vocab, d)?;
        let head_w = if tied {
            Arc::clone(&embed_w)
        } else {
            upload_f16_mat(gpu, t, "proj_out.weight", vocab, d)?
        };
        let dec_norm_w = upload_f32(gpu, &t.f32_len("model.decoder.norm.weight", d)?)?;

        let mut dec_layers = Vec::with_capacity(dec_n);
        let mut descs = Vec::with_capacity(dec_n);
        for i in 0..dec_n {
            let p = format!("model.decoder.layers.{i}");
            let ns = upload_f32(gpu, &t.f32_len(&format!("{p}.input_layernorm.weight"), d)?)?;
            let sq = format!("{p}.self_attn.q_proj.weight");
            let sk = format!("{p}.self_attn.k_proj.weight");
            let sv = format!("{p}.self_attn.v_proj.weight");
            let self_qkv = upload_f16_stacked(gpu, t, &[&sq, &sk, &sv], d, d)?;
            let self_out = upload_f16_mat(gpu, t, &format!("{p}.self_attn.o_proj.weight"), d, d)?;
            let nc = upload_f32(
                gpu,
                &t.f32_len(&format!("{p}.post_attention_layernorm.weight"), d)?,
            )?;
            let cross_q = upload_f16_mat(gpu, t, &format!("{p}.encoder_attn.q_proj.weight"), d, d)?;
            let ck = format!("{p}.encoder_attn.k_proj.weight");
            let cv = format!("{p}.encoder_attn.v_proj.weight");
            let cross_kv = load_f16_layer(t, &[&ck, &cv], None, d, d)?;
            let cross_out =
                upload_f16_mat(gpu, t, &format!("{p}.encoder_attn.o_proj.weight"), d, d)?;
            let nm = upload_f32(gpu, &t.f32_len(&format!("{p}.final_layernorm.weight"), d)?)?;
            let fc1 = upload_f16_mat(gpu, t, &format!("{p}.mlp.fc1.weight"), 2 * ffn, d)?;
            let fc1_b = upload_opt_bias(gpu, t, &format!("{p}.mlp.fc1.bias"), 2 * ffn)?;
            let fc2 = upload_f16_mat(gpu, t, &format!("{p}.mlp.fc2.weight"), d, ffn)?;
            let fc2_b = upload_opt_bias(gpu, t, &format!("{p}.mlp.fc2.bias"), d)?;

            descs.push(DecLayerDesc {
                norm_self_w: ns.ptr(),
                self_qkv_w: self_qkv.ptr(),
                self_out_w: self_out.ptr(),
                norm_cross_w: nc.ptr(),
                cross_q_w: cross_q.ptr(),
                cross_out_w: cross_out.ptr(),
                norm_mlp_w: nm.ptr(),
                fc1_w: fc1.ptr(),
                fc1_b: fc1_b.as_ref().map_or(0, |b| b.ptr()),
                fc2_w: fc2.ptr(),
                fc2_b: fc2_b.as_ref().map_or(0, |b| b.ptr()),
            });
            let mut keep = vec![ns, self_qkv, self_out, nc, cross_q, cross_out, nm, fc1, fc2];
            if let Some(b) = fc1_b {
                keep.push(b);
            }
            if let Some(b) = fc2_b {
                keep.push(b);
            }
            dec_layers.push(DecLayer {
                _keep: keep,
                cross_kv,
            });
        }
        let dec_layers_desc = gpu.upload_weight_bytes(bytemuck::cast_slice(&descs))?;

        let init_enc_rope = 1536usize;
        let enc_rope_cs = upload_f32(gpu, &build_rope_cs(init_enc_rope, rot, rope_base))?;
        let dec_rope_cs = upload_f32(gpu, &build_rope_cs(max_tokens, rot, rope_base))?;

        let sample_cap = 160_000usize;
        let frame_cap = 512usize;
        let l1_cap = 2600usize;
        let col_cap = 1024usize * 7 * d;
        let kv_bytes = (MAX_SLOTS * dec_n * heads * max_tokens * hd * 2).max(16);
        let logits_bytes = (MAX_SLOTS * vocab * 4).max(16);
        let beam_scratch_bytes = (grid_x as usize * MAX_SLOTS * size_of::<BeamRec>()).max(16);
        let beam_out_bytes = (MAX_SLOTS * size_of::<BeamRec>()).max(16);
        let out_bytes = (1 + max_tokens) * 4;

        let state = State {
            stream: gpu.create_stream()?,
            wait_ev: gpu.create_event(false)?,
            sample_cap,
            frame_cap,
            col_cap,
            samples_dev: gpu.alloc_dev(sample_cap * 4)?,
            gn_stats: gpu.alloc_dev(64)?,
            enc_a: gpu.alloc_dev((l1_cap * d * 4).max(16))?,
            enc_b: gpu.alloc_dev((l1_cap * 2 * d * 4).max(16))?,
            enc_norm: gpu.alloc_dev((frame_cap * d * 4).max(16))?,
            enc_qkv: gpu.alloc_dev((frame_cap * 3 * d * 4).max(16))?,
            enc_att: gpu.alloc_dev((frame_cap * d * 4).max(16))?,
            enc_ffn: gpu.alloc_dev((frame_cap * ffn * 4).max(16))?,
            enc_cols: gpu.alloc_dev((col_cap * 4).max(16))?,
            xq: gpu.alloc_dev(16)?,
            xs: gpu.alloc_dev(16)?,
            cross_kv_f16: gpu.alloc_dev((dec_n * frame_cap * 2 * d * 2).max(16))?,
            cross_part: gpu.alloc_dev((MAX_SLOTS * heads * MAX_CROSS_SPLITS * 66 * 4).max(16))?,
            cross_tmp: gpu.alloc_dev((frame_cap * 2 * d * 4).max(16))?,
            k_cache: [gpu.alloc_dev(kv_bytes)?, gpu.alloc_dev(kv_bytes)?],
            v_cache: [gpu.alloc_dev(kv_bytes)?, gpu.alloc_dev(kv_bytes)?],
            x_f32: gpu.alloc_dev((MAX_SLOTS * d * 4).max(16))?,
            ln_f32: gpu.alloc_dev((MAX_SLOTS * d * 4).max(16))?,
            qkv_f32: gpu.alloc_dev((MAX_SLOTS * 3 * d * 4).max(16))?,
            att_f32: gpu.alloc_dev((MAX_SLOTS * d * 4).max(16))?,
            ffn_f32: gpu.alloc_dev((MAX_SLOTS * ffn * 4).max(16))?,
            logits_f32: gpu.alloc_dev(logits_bytes)?,
            beam_scratch: gpu.alloc_dev(beam_scratch_bytes)?,
            beam_out: gpu.alloc_dev(beam_out_bytes)?,
            control: gpu.alloc_dev(CTRL_WORDS * 4)?,
            bars: gpu.alloc_dev_zeroed(64 * 4)?,
            out_buf: gpu.alloc_dev(out_bytes.max(16))?,
            pinned_in: None,
            pinned_logits: gpu.alloc_pinned(logits_bytes.max(256))?,
            pinned_beam: gpu.alloc_pinned(beam_out_bytes.max(256))?,
            pinned_out: gpu.alloc_pinned(out_bytes.max(256))?,
            active_gen: 0,
            active_frames: 0,
            active_bank: 0,
            slot_len: [0; MAX_SLOTS],
        };

        Ok(Self {
            gpu,
            d,
            heads,
            hd,
            rot,
            ffn,
            vocab,
            max_tokens,
            bos,
            eos,
            grid_x,
            conv1_w,
            gn_w,
            gn_b,
            conv2,
            conv3,
            zero_enc_b,
            enc_layers,
            enc_norm_w,
            enc_rope_cap: init_enc_rope,
            enc_rope_cs: Mutex::new(enc_rope_cs),
            dec_rope_cs,
            embed_w,
            head_w,
            dec_norm_w,
            dec_layers,
            dec_layers_desc,
            state: Mutex::new(state),
        })
    }

    fn encode_window_locked(
        &self,
        st: &mut State,
        samples: &[f32],
        rope_base: f32,
    ) -> Result<usize, String> {
        // This window takes the caches from a beam search that runs, whose next
        // step must fail. A greedy call did not say so, and the search went on
        // with the audio of that call.
        st.active_gen = st.active_gen.wrapping_add(1).max(1);
        let l1 = (samples.len() - 127) / 64 + 1;
        let l2 = (l1 - 7) / 3 + 1;
        let frames = (l2 - 3) / 2 + 1;
        let d = self.d;

        if samples.len() > st.sample_cap {
            let cap = samples.len().next_power_of_two();
            st.samples_dev = self.gpu.alloc_dev(cap * 4)?;
            st.sample_cap = cap;
        }
        if l1 * d * 4 > st.enc_a.bytes() {
            st.enc_a = self.gpu.alloc_dev((l1 * d * 4).next_power_of_two())?;
        }
        if l2 * 2 * d * 4 > st.enc_b.bytes() {
            st.enc_b = self.gpu.alloc_dev((l2 * 2 * d * 4).next_power_of_two())?;
        }
        if frames > st.frame_cap {
            let cap = frames.next_power_of_two();
            st.enc_norm = self.gpu.alloc_dev(cap * d * 4)?;
            st.enc_qkv = self.gpu.alloc_dev(cap * 3 * d * 4)?;
            st.enc_att = self.gpu.alloc_dev(cap * d * 4)?;
            st.enc_ffn = self.gpu.alloc_dev(cap * self.ffn * 4)?;
            st.cross_kv_f16 = self
                .gpu
                .alloc_dev(self.dec_layers.len() * cap * 2 * d * 2)?;
            st.cross_tmp = self.gpu.alloc_dev(cap * 2 * d * 4)?;
            st.frame_cap = cap;
        }
        let need_cols = (l2 * 7 * d).max(frames * 6 * d);
        if need_cols > st.col_cap {
            let cap = need_cols.next_power_of_two();
            st.enc_cols = self.gpu.alloc_dev(cap * 4)?;
            st.col_cap = cap;
        }
        let rope_ptr = {
            let mut tbl = self.enc_rope_cs.lock();
            if frames > self.enc_rope_cap && tbl.bytes() < frames * self.rot * 4 {
                *tbl = upload_f32(
                    self.gpu,
                    &build_rope_cs(frames.next_power_of_two(), self.rot, rope_base),
                )?;
            }
            tbl.ptr()
        };

        let s_bytes = samples.len() * 4;
        if st.pinned_in.as_ref().is_none_or(|p| p.cap() < s_bytes) {
            st.pinned_in = Some(
                self.gpu
                    .alloc_pinned(s_bytes.next_power_of_two().max(4096))?,
            );
        }
        let pin = st.pinned_in.as_mut().expect("allocated");
        pin.as_mut_bytes(s_bytes)
            .copy_from_slice(bytemuck::cast_slice(samples));
        let stream = st.stream.raw();
        let fns = self.gpu.fns();
        self.gpu
            .upload_htod_async(st.samples_dev.ptr(), pin.as_ptr(), s_bytes, stream)?;

        // conv1(127, s=64) -> tanh into enc_a [l1, d]
        {
            let total = l1 * d;
            let mut a_x = st.samples_dev.ptr();
            let mut a_w = self.conv1_w.ptr();
            let mut a_y = st.enc_a.ptr();
            let mut a_l1 = l1 as i32;
            let mut a_d = d as i32;
            let mut args = [
                (&raw mut a_x).cast(),
                (&raw mut a_w).cast(),
                (&raw mut a_y).cast(),
                (&raw mut a_l1).cast(),
                (&raw mut a_d).cast(),
            ];
            self.gpu.launch_kernel(
                fns.ms_conv1_tanh_f32,
                (total.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )?;
        }
        // group_norm(1 group) over all l1 * d elements in enc_a
        {
            let n = (l1 * d) as i32;
            let mut a_x = st.enc_a.ptr();
            let mut a_st = st.gn_stats.ptr();
            let mut a_n = n;
            let mut a_mode0 = 0i32;
            let mut args0 = [
                (&raw mut a_x).cast(),
                (&raw mut a_st).cast(),
                (&raw mut a_n).cast(),
                (&raw mut a_mode0).cast(),
            ];
            self.gpu.launch_kernel(
                fns.ms_gn1_stats_f32,
                (1, 1, 1),
                (256, 1, 1),
                stream,
                &mut args0,
            )?;
            let mut a_mode1 = 1i32;
            let mut args1 = [
                (&raw mut a_x).cast(),
                (&raw mut a_st).cast(),
                (&raw mut a_n).cast(),
                (&raw mut a_mode1).cast(),
            ];
            self.gpu.launch_kernel(
                fns.ms_gn1_stats_f32,
                (1, 1, 1),
                (256, 1, 1),
                stream,
                &mut args1,
            )?;
            let mut a_w = self.gn_w.ptr();
            let mut a_b = self.gn_b.ptr();
            let mut a_d = d as i32;
            let mut a_eps = LN_EPS;
            let mut args2 = [
                (&raw mut a_x).cast(),
                (&raw mut a_w).cast(),
                (&raw mut a_b).cast(),
                (&raw mut a_st).cast(),
                (&raw mut a_n).cast(),
                (&raw mut a_d).cast(),
                (&raw mut a_eps).cast(),
            ];
            self.gpu.launch_kernel(
                fns.ms_gn1_apply_f32,
                ((l1 * d).div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut args2,
            )?;
        }
        // conv2 (k=7, s=3, p=0) -> gelu into enc_b [l2, 2*d]
        let launch_im2col = |x: u64,
                             y: u64,
                             in_f: usize,
                             ch: usize,
                             out_f: usize,
                             k: usize,
                             s: usize,
                             pad: usize|
         -> Result<(), String> {
            let total = out_f * ch * k;
            let mut ax = x;
            let mut ay = y;
            let mut ai = in_f as i32;
            let mut ac = ch as i32;
            let mut ao = out_f as i32;
            let mut ak = k as i32;
            let mut as_ = s as i32;
            let mut ap = pad as i32;
            let mut args = [
                (&raw mut ax).cast(),
                (&raw mut ay).cast(),
                (&raw mut ai).cast(),
                (&raw mut ac).cast(),
                (&raw mut ao).cast(),
                (&raw mut ak).cast(),
                (&raw mut as_).cast(),
                (&raw mut ap).cast(),
            ];
            self.gpu.launch_kernel(
                fns.im2col_1d_f32,
                (total.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )
        };
        launch_im2col(st.enc_a.ptr(), st.enc_cols.ptr(), l1, d, l2, 7, 3, 0)?;
        self.gpu.encode_layer_gemm(
            stream,
            &self.conv2,
            st.enc_cols.ptr(),
            st.xq.ptr(),
            st.xs.ptr(),
            st.enc_b.ptr(),
            l2 as u32,
            super::FLAG_GELU,
        )?;
        // conv3 (k=3, s=2, p=0) -> gelu into enc_a [frames, d]
        launch_im2col(
            st.enc_b.ptr(),
            st.enc_cols.ptr(),
            l2,
            2 * d,
            frames,
            3,
            2,
            0,
        )?;
        self.gpu.encode_layer_gemm(
            stream,
            &self.conv3,
            st.enc_cols.ptr(),
            st.xq.ptr(),
            st.xs.ptr(),
            st.enc_a.ptr(),
            frames as u32,
            super::FLAG_GELU,
        )?;

        let launch_ln = |x: u64, w: u64, y: u64| -> Result<(), String> {
            let mut ax = x;
            let mut aw = w;
            let mut ab = self.zero_enc_b.ptr();
            let mut ay = y;
            let mut ar = frames as i32;
            let mut ad = d as i32;
            let mut ae = LN_EPS;
            let mut args = [
                (&raw mut ax).cast(),
                (&raw mut aw).cast(),
                (&raw mut ab).cast(),
                (&raw mut ay).cast(),
                (&raw mut ar).cast(),
                (&raw mut ad).cast(),
                (&raw mut ae).cast(),
            ];
            self.gpu.launch_kernel(
                fns.layer_norm_f32,
                (frames as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )
        };
        let launch_add = |x: u64, y: u64| -> Result<(), String> {
            let mut ax = x;
            let mut ay = y;
            let mut an = (frames * d) as i32;
            let mut args = [
                (&raw mut ax).cast(),
                (&raw mut ay).cast(),
                (&raw mut an).cast(),
            ];
            self.gpu.launch_kernel(
                fns.add_f32_inplace,
                ((frames * d).div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                stream,
                &mut args,
            )
        };
        let scale_log2 = std::f32::consts::LOG2_E / (self.hd as f32).sqrt();

        for layer in &self.enc_layers {
            launch_ln(st.enc_a.ptr(), layer.norm_attn_w.ptr(), st.enc_norm.ptr())?;
            self.gpu.encode_layer_gemm(
                stream,
                &layer.qkv,
                st.enc_norm.ptr(),
                st.xq.ptr(),
                st.xs.ptr(),
                st.enc_qkv.ptr(),
                frames as u32,
                0,
            )?;
            {
                let mut aq = st.enc_qkv.ptr();
                let mut ar = rope_ptr;
                let mut af = frames as i32;
                let mut ad = d as i32;
                let mut ah = self.heads as i32;
                let mut ahd = self.hd as i32;
                let mut arot = self.rot as i32;
                let mut args = [
                    (&raw mut aq).cast(),
                    (&raw mut ar).cast(),
                    (&raw mut af).cast(),
                    (&raw mut ad).cast(),
                    (&raw mut ah).cast(),
                    (&raw mut ahd).cast(),
                    (&raw mut arot).cast(),
                ];
                let pairs = frames * self.heads * (self.rot / 2);
                self.gpu.launch_kernel(
                    fns.ms_rope_qk_f32,
                    (pairs.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
            {
                let mut aq = st.enc_qkv.ptr();
                let mut ao = st.enc_att.ptr();
                let mut af = frames as i32;
                let mut ad = d as i32;
                let mut ah = self.heads as i32;
                let mut ahd = self.hd as i32;
                let mut asc = scale_log2;
                let mut args = [
                    (&raw mut aq).cast(),
                    (&raw mut ao).cast(),
                    (&raw mut af).cast(),
                    (&raw mut ad).cast(),
                    (&raw mut ah).cast(),
                    (&raw mut ahd).cast(),
                    (&raw mut asc).cast(),
                ];
                self.gpu.launch_kernel(
                    fns.ms_full_attn_f32,
                    ((frames as u32).div_ceil(4), self.heads as u32, 1),
                    (128, 1, 1),
                    stream,
                    &mut args,
                )?;
            }
            self.gpu.encode_layer_gemm(
                stream,
                &layer.out,
                st.enc_att.ptr(),
                st.xq.ptr(),
                st.xs.ptr(),
                st.enc_norm.ptr(),
                frames as u32,
                0,
            )?;
            launch_add(st.enc_a.ptr(), st.enc_norm.ptr())?;

            launch_ln(st.enc_a.ptr(), layer.norm_mlp_w.ptr(), st.enc_norm.ptr())?;
            self.gpu.encode_layer_gemm(
                stream,
                &layer.fc1,
                st.enc_norm.ptr(),
                st.xq.ptr(),
                st.xs.ptr(),
                st.enc_ffn.ptr(),
                frames as u32,
                super::FLAG_GELU,
            )?;
            self.gpu.encode_layer_gemm(
                stream,
                &layer.fc2,
                st.enc_ffn.ptr(),
                st.xq.ptr(),
                st.xs.ptr(),
                st.enc_norm.ptr(),
                frames as u32,
                0,
            )?;
            launch_add(st.enc_a.ptr(), st.enc_norm.ptr())?;
        }
        launch_ln(st.enc_a.ptr(), self.enc_norm_w.ptr(), st.enc_norm.ptr())?;

        let layer_kv_bytes = frames * 2 * d * 2;
        for (l, dl) in self.dec_layers.iter().enumerate() {
            let dst = st.cross_kv_f16.ptr() + (l * layer_kv_bytes) as u64;
            self.gpu.encode_layer_gemm_f16out(
                stream,
                &dl.cross_kv,
                st.enc_norm.ptr(),
                st.xq.ptr(),
                st.xs.ptr(),
                dst,
                st.cross_tmp.ptr(),
                frames as u32,
                0,
            )?;
        }
        Ok(frames)
    }

    pub(crate) fn transcribe_greedy(
        &self,
        samples: &[f32],
        limit: usize,
        rope_base: f32,
    ) -> Result<Vec<usize>, String> {
        let limit = limit.min(self.max_tokens);
        if limit == 0 {
            return Ok(Vec::new());
        }
        self.gpu.check_alive()?;
        self.gpu.set_current()?;
        let mut st = self.state.lock();
        let frames = self.encode_window_locked(&mut st, samples, rope_base)?;
        let stream = st.stream.raw();
        let mut tok = [0u32; MAX_SLOTS];
        tok[0] = self.bos as u32;
        self.gpu.memset_d32_async(st.bars.ptr(), 0, 64, stream)?;
        self.launch_dec(
            &mut st,
            frames,
            1,
            false,
            0,
            self.eos as i32,
            limit as i32,
            tok,
            [0; MAX_SLOTS],
            [0; MAX_SLOTS],
        )?;
        let out_bytes = (1 + limit) * 4;
        let host_out = st.pinned_out.as_mut_ptr();
        self.gpu
            .download_dtoh_async(host_out, st.out_buf.ptr(), out_bytes, stream)?;
        self.gpu
            .wait_stream(stream, st.wait_ev.raw(), "cuda moonshine greedy")?;
        let words: &[u32] = bytemuck::cast_slice(st.pinned_out.as_mut_bytes(out_bytes));
        let count = (words[0] as usize).min(limit);
        Ok(words[1..1 + count].iter().map(|&id| id as usize).collect())
    }

    pub(crate) fn begin_beams(
        &self,
        samples: &[f32],
        rope_base: f32,
    ) -> Result<(u64, Buf), String> {
        self.gpu.check_alive()?;
        self.gpu.set_current()?;
        let mut st = self.state.lock();
        let frames = self.encode_window_locked(&mut st, samples, rope_base)?;
        st.active_frames = frames;
        st.active_bank = 0;
        st.slot_len = [0; MAX_SLOTS];
        let gen = st.active_gen;

        let stream = st.stream.raw();
        let mut tok = [0u32; MAX_SLOTS];
        tok[0] = self.bos as u32;
        self.gpu.memset_d32_async(st.bars.ptr(), 0, 64, stream)?;
        self.launch_dec(
            &mut st,
            frames,
            1,
            false,
            0,
            -1,
            0,
            tok,
            [0; MAX_SLOTS],
            [0; MAX_SLOTS],
        )?;
        let bytes = self.vocab * 4;
        let dst = st.pinned_logits.as_mut_ptr();
        self.gpu
            .download_dtoh_async(dst, st.logits_f32.ptr(), bytes, stream)?;
        self.gpu
            .wait_stream(stream, st.wait_ev.raw(), "cuda moonshine step0")?;
        st.slot_len[0] = 1;
        let mut logits = Buf::scratch(self.vocab);
        logits.copy_from_slice(st.pinned_logits.as_f32_slice(self.vocab));
        Ok((gen, logits))
    }

    pub(crate) fn step_beams(
        &self,
        gen: u64,
        src_slots: &[u32],
        tokens: &[usize],
        offered: usize,
    ) -> Option<StepOut> {
        let m = tokens.len();
        if m == 0 || m > MAX_SLOTS || src_slots.len() != m {
            return None;
        }
        self.gpu.check_alive().ok()?;
        self.gpu.set_current().ok()?;
        let mut st = self.state.lock();
        if st.active_gen != gen || st.active_frames == 0 {
            return None;
        }
        let mut tok = [0u32; MAX_SLOTS];
        let mut pos_a = [0u32; MAX_SLOTS];
        let mut src_a = [0u32; MAX_SLOTS];
        let mut need_gather = false;
        let mut plens = [0usize; MAX_SLOTS];
        for i in 0..m {
            let src = src_slots[i] as usize;
            if src >= MAX_SLOTS || st.slot_len[src] >= self.max_tokens || tokens[i] >= self.vocab {
                return None;
            }
            let pos = st.slot_len[src];
            tok[i] = tokens[i] as u32;
            pos_a[i] = pos as u32;
            src_a[i] = src as u32;
            plens[i] = pos;
            if src != i && pos > 0 {
                need_gather = true;
            }
        }
        let topk = if offered > 0 && offered <= MAX_TOPK {
            offered as i32
        } else {
            0
        };
        let stream = st.stream.raw();
        self.gpu
            .memset_d32_async(st.bars.ptr(), 0, 64, stream)
            .ok()?;
        let frames = st.active_frames;
        self.launch_dec(
            &mut st,
            frames,
            m,
            need_gather,
            topk,
            -1,
            0,
            tok,
            pos_a,
            src_a,
        )
        .ok()?;
        if topk > 0 {
            let rec_bytes = m * size_of::<BeamRec>();
            let dst = st.pinned_beam.as_mut_ptr();
            self.gpu
                .download_dtoh_async(dst, st.beam_out.ptr(), rec_bytes, stream)
                .ok()?;
            self.gpu
                .wait_stream(stream, st.wait_ev.raw(), "cuda moonshine beams")
                .ok()?;
            if need_gather {
                st.active_bank ^= 1;
            }
            for i in 0..m {
                st.slot_len[i] = plens[i] + 1;
            }
            let recs: &[BeamRec] = bytemuck::cast_slice(st.pinned_beam.as_mut_bytes(rec_bytes));
            let mut out = Vec::with_capacity(m);
            for rec in recs {
                let mut offers = Vec::with_capacity(offered);
                for j in 0..offered {
                    let id = rec.top_id[j];
                    if id == u32::MAX {
                        break;
                    }
                    offers.push((id as usize, (rec.top_v[j] - rec.max_v) - rec.sum_v));
                }
                out.push(offers);
            }
            Some(StepOut::Offers(out))
        } else {
            let bytes = m * self.vocab * 4;
            let dst = st.pinned_logits.as_mut_ptr();
            self.gpu
                .download_dtoh_async(dst, st.logits_f32.ptr(), bytes, stream)
                .ok()?;
            self.gpu
                .wait_stream(stream, st.wait_ev.raw(), "cuda moonshine beams")
                .ok()?;
            if need_gather {
                st.active_bank ^= 1;
            }
            for i in 0..m {
                st.slot_len[i] = plens[i] + 1;
            }
            let mut logits = Buf::scratch(m * self.vocab);
            logits.copy_from_slice(st.pinned_logits.as_f32_slice(m * self.vocab));
            Some(StepOut::Logits(logits))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dec(
        &self,
        st: &mut State,
        frames: usize,
        m: usize,
        need_gather: bool,
        topk_k: i32,
        greedy_eos: i32,
        greedy_limit: i32,
        tok: [u32; MAX_SLOTS],
        pos: [u32; MAX_SLOTS],
        src: [u32; MAX_SLOTS],
    ) -> Result<(), String> {
        let src_bank = st.active_bank;
        let dst_bank = if need_gather { src_bank ^ 1 } else { src_bank };
        let total_warps = (self.grid_x as usize) * 4;
        let max_splits = (total_warps / self.heads).clamp(1, MAX_CROSS_SPLITS);
        let cross_splits = if frames >= 32 {
            frames.div_ceil(16).min(max_splits).max(1)
        } else {
            1
        };
        let mut args = MsDecArgs {
            layers_ptr: self.dec_layers_desc.ptr(),
            embed_w: self.embed_w.ptr(),
            head_w: self.head_w.ptr(),
            final_norm_w: self.dec_norm_w.ptr(),
            rope_cs: self.dec_rope_cs.ptr(),
            cross_kv_f16: st.cross_kv_f16.ptr(),
            cross_part: st.cross_part.ptr(),
            k_src: st.k_cache[src_bank].ptr(),
            v_src: st.v_cache[src_bank].ptr(),
            k_dst: st.k_cache[dst_bank].ptr(),
            v_dst: st.v_cache[dst_bank].ptr(),
            x_f32: st.x_f32.ptr(),
            ln_f32: st.ln_f32.ptr(),
            qkv_f32: st.qkv_f32.ptr(),
            att_f32: st.att_f32.ptr(),
            ffn_f32: st.ffn_f32.ptr(),
            logits_f32: st.logits_f32.ptr(),
            beam_scratch: st.beam_scratch.ptr(),
            beam_out: st.beam_out.ptr(),
            control: st.control.ptr(),
            bars: st.bars.ptr(),
            out_buf: st.out_buf.ptr(),
            eps: LN_EPS,
            n_layers: self.dec_layers.len() as i32,
            d: self.d as i32,
            heads: self.heads as i32,
            hd: self.hd as i32,
            rot: self.rot as i32,
            ffn: self.ffn as i32,
            vocab: self.vocab as i32,
            frames: frames as i32,
            max_tokens: self.max_tokens as i32,
            m: m as i32,
            need_gather: i32::from(need_gather),
            topk_k,
            greedy_eos,
            greedy_limit,
            cross_splits: cross_splits as i32,
            tok,
            pos,
            src,
        };
        let stream = st.stream.raw();
        let mut kargs: [*mut c_void; 1] = [(&raw mut args).cast()];
        self.gpu.launch_cooperative_kernel(
            self.gpu.fns().ms_dec_megakernel,
            (self.grid_x, 1, 1),
            (128, 1, 1),
            0,
            stream,
            &mut kargs,
        )
    }
}
