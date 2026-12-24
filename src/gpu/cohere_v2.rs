//! Cohere Transcribe 2 and 2 Nano on Vulkan and DirectX 12. Supports both
//! single-window and batched multi-window encoder + decoder passes so encoder
//! and decoder weights are read once per wave. The shaders need no extension
//! and at most 16 KB of workgroup memory.

use super::cohere_weights::{self as weights, DecoderBlock, EncoderBlock};
use super::encoder::{Mat, MatKind};
use super::host::{HostMat, Values};
use super::int8_dot;
use super::ops::{self, readback, storage, Groups, Marks, Op, Params, Stamps, Step};
use super::product::{Product, Quantized};
use super::wgpu_imp::WgpuGpu;
use super::{pop_scopes, push_scopes, read_mapped, Gpu};
use crate::cpu::tensors::Tensors;
use crate::models::batch::FeatureWindow;
use crate::models::families::cohere_v2::{sub_len, GpuSpec as Spec};
use crate::Options;
use parking_lot::Mutex;

const MAX_WINDOWS: usize = 12;
/// Worst-case VRAM budget for batched encoder activations and decoder KV caches.
const BATCH_BUDGET_BYTES: u64 = 2 << 30;
const MAX_PROMPT: usize = 32;
/// Tokens of the first submission after the prompt, and of each one after it.
const FIRST_TOKENS: usize = 24;
const NEXT_TOKENS: usize = 32;
/// Groups of four table rows that one workgroup of `dec_gemv` scores.
const HEAD_GROUPS: u32 = 4;
/// Groups of 16 table rows that one workgroup of `dec_gemv_batch` scores.
const BATCH_HEAD_GROUPS: u32 = 2;
/// Words of each window's decoder state: pos, done, tokens, end, longest,
/// prompt, heard, cross_stride_all, cross_start, out_stride, prompt_stride, kv_win.
const STATE: usize = 12;
/// Words per window in encoder `win_meta`: (row_start, rows, heard, 0).
const ENC_WIN_WORDS: usize = 4;

/// What `dec_gemv.wgsl` and `dec_gemv_batch.wgsl` do besides the product.
mod flag {
    pub const NORM: u32 = 1;
    pub const BIAS: u32 = 2;
    pub const ADD: u32 = 1 << 2;
    pub const SWIGLU: u32 = 2 << 2;
    pub const ARGMAX: u32 = 3 << 2;
    pub const Q8: u32 = 16;
    pub const SKIP_PROMPT: u32 = 32;
}

/// Slots of the constants: these, then three for each stage of the subsampler,
/// eight for each block of the encoder, and ten for each block of the decoder.
#[derive(Clone, Copy)]
enum Slot {
    Conv0,
    Flatten,
    SubOut,
    NormFirst,
    NormHalf,
    NormWhole,
    NormLast,
    SwiGlu,
    Rope,
    Attention,
    Glu,
    Depthwise,
    Project,
    Embed,
    Head,
    Next,
    Blocks,
}

pub(crate) struct Ops {
    conv0: Op,
    depthwise2: Op,
    silu: Op,
    flatten: Op,
    norm: Op,
    swiglu: Op,
    rope: Op,
    attention: Op,
    glu: Op,
    depthwise: Op,
    cross_kv: Op,
    embed: Op,
    gemv: Op,
    gemv_batch: Op,
    own: Op,
    cross: Op,
    next: Op,
}

impl Ops {
    #[cfg(feature = "dxil-gen")]
    pub(super) fn dxil_sources() -> Vec<(&'static str, String)> {
        macro_rules! wgsl {
            ($name:literal) => {
                include_str!(concat!("shaders/cohere_v2/", $name, ".wgsl"))
            };
        }
        let conv = include_str!("shaders/cohere_v2/sub_conv.wgsl");
        let first = conv
            .replace("fn sub_conv(", "fn sub_conv0(")
            .replace("CHANNELS", "1u")
            .replace("CHANNEL", "0u")
            .replace("ACTIVATION(acc)", "acc / (1.0 + exp(-acc))");
        let later = conv
            .replace("CHANNELS", "p.ch")
            .replace("CHANNEL", "c")
            .replace("ACTIVATION(acc)", "acc");
        let mut out = vec![
            ("sub_conv0", first),
            ("sub_conv", later),
            ("silu_mask", wgsl!("silu_mask").to_string()),
            (
                "sub_flatten",
                include_str!("shaders/encoder/sub_flatten.wgsl").to_string(),
            ),
            ("rmsnorm_res", wgsl!("rmsnorm_res").to_string()),
            ("swiglu", wgsl!("swiglu").to_string()),
            ("glu_mask", wgsl!("glu_mask").to_string()),
            ("dwconv1d_bn_silu", wgsl!("dwconv1d_bn_silu").to_string()),
            ("dec_embed_init", wgsl!("dec_embed_init").to_string()),
            ("dec_gemv", wgsl!("dec_gemv").to_string()),
            ("dec_gemv_batch", wgsl!("dec_gemv_batch").to_string()),
            ("dec_next", wgsl!("dec_next").to_string()),
        ];
        for enc_hd in [64usize, 96, 128, 160] {
            let hd = format!("{enc_hd}u");
            out.push(("qk_norm_rope", wgsl!("qk_norm_rope").replace("p.hd", &hd)));
            out.push(("flash_attn", wgsl!("flash_attn").replace("p.hd", &hd)));
        }
        let shared = wgsl!("dec_attn");
        for dec_hd in [64usize, 128] {
            let hd = format!("{dec_hd}u");
            out.push((
                "cross_kv_knorm",
                wgsl!("cross_kv_knorm").replace("p.hd", &hd),
            ));
            out.push((
                "dec_self_attn",
                (shared.to_string() + wgsl!("dec_self_attn")).replace("p.hd", &hd),
            ));
            out.push((
                "dec_cross_attn",
                (shared.to_string() + wgsl!("dec_cross_attn")).replace("p.hd", &hd),
            ));
        }
        out
    }

    fn build(gpu: &WgpuGpu, s: &Spec) -> Result<Self, String> {
        macro_rules! wgsl {
            ($name:literal) => {
                include_str!(concat!("shaders/cohere_v2/", $name, ".wgsl"))
            };
        }
        // With the size of a head as a number, no shader tests for the parts that a
        // smaller one does not have. On DirectX 12 the attentions took 13 and 19 %
        // longer with it in `p`.
        let enc_hd = format!("{}u", s.enc_hd);
        let dec_hd = format!("{}u", s.dec_hd);
        let rope_src = wgsl!("qk_norm_rope").replace("p.hd", &enc_hd);
        let attn_src = wgsl!("flash_attn").replace("p.hd", &enc_hd);
        let cross_kv_src = wgsl!("cross_kv_knorm").replace("p.hd", &dec_hd);
        let shared = wgsl!("dec_attn");
        let own_src = (shared.to_string() + wgsl!("dec_self_attn")).replace("p.hd", &dec_hd);
        let cross_src = (shared.to_string() + wgsl!("dec_cross_attn")).replace("p.hd", &dec_hd);
        let conv = include_str!("shaders/cohere_v2/sub_conv.wgsl");
        let first = conv
            .replace("fn sub_conv(", "fn sub_conv0(")
            .replace("CHANNELS", "1u")
            .replace("CHANNEL", "0u")
            .replace("ACTIVATION(acc)", "acc / (1.0 + exp(-acc))");
        let later = conv
            .replace("CHANNELS", "p.ch")
            .replace("CHANNEL", "c")
            .replace("ACTIVATION(acc)", "acc");
        let flatten = include_str!("shaders/encoder/sub_flatten.wgsl");
        let mut ops = Op::new_many(
            gpu,
            &[
                ("rrrw", &first, "sub_conv0"),
                ("rrrw", &later, "sub_conv"),
                ("w", wgsl!("silu_mask"), "silu_mask"),
                ("rw", flatten, "sub_flatten"),
                ("wrrw", wgsl!("rmsnorm_res"), "rmsnorm_res"),
                ("rw", wgsl!("swiglu"), "swiglu"),
                ("wrrrr", &rope_src, "qk_norm_rope"),
                ("rrw", &attn_src, "flash_attn"),
                ("rrw", wgsl!("glu_mask"), "glu_mask"),
                ("rrrrrw", wgsl!("dwconv1d_bn_silu"), "dwconv1d_bn_silu"),
                ("rrrw", &cross_kv_src, "cross_kv_knorm"),
                ("rrrwr", wgsl!("dec_embed_init"), "dec_embed_init"),
                ("rrrrrwr", wgsl!("dec_gemv"), "dec_gemv"),
                ("rrrrrwr", wgsl!("dec_gemv_batch"), "dec_gemv_batch"),
                ("rrrrwwwr", &own_src, "dec_self_attn"),
                ("rrrwr", &cross_src, "dec_cross_attn"),
                ("rrwwrrw", wgsl!("dec_next"), "dec_next"),
            ],
        )?
        .into_iter();
        let mut next = || ops.next().unwrap();
        Ok(Self {
            conv0: next(),
            depthwise2: next(),
            silu: next(),
            flatten: next(),
            norm: next(),
            swiglu: next(),
            rope: next(),
            attention: next(),
            glu: next(),
            depthwise: next(),
            cross_kv: next(),
            embed: next(),
            gemv: next(),
            gemv_batch: next(),
            own: next(),
            cross: next(),
            next: next(),
        })
    }
}

/// A matrix of the decoder, as Q8_0 or f16.
struct DecoderMat {
    n: u32,
    k: u32,
    weight: wgpu::Buffer,
    scales: Option<wgpu::Buffer>,
    bias: Option<wgpu::Buffer>,
}

impl DecoderMat {
    fn new(gpu: &WgpuGpu, mat: HostMat) -> Result<Self, String> {
        let upload = |bytes: &[u8]| gpu.upload("trit-c2-decoder", bytes);
        let floats = |values: &[f32]| upload(bytemuck::cast_slice(values));
        let (weight, scales) = match &mat.values {
            Values::Int8 { codes, scales, .. } => {
                (upload(bytemuck::cast_slice(codes))?, Some(floats(scales)?))
            }
            Values::F16(bits) => (upload(bytemuck::cast_slice(bits))?, None),
            Values::F32(_) => return Err("the decoder takes no f32 weights".into()),
        };
        Ok(Self {
            n: mat.n as u32,
            k: mat.k as u32,
            weight,
            scales,
            bias: mat.bias.as_deref().map(floats).transpose()?,
        })
    }

    fn flags(&self) -> u32 {
        let q8 = self.scales.as_ref().map_or(0, |_| flag::Q8);
        q8 | self.bias.as_ref().map_or(0, |_| flag::BIAS)
    }
}

type Weights = weights::Weights<wgpu::Buffer, Mat, DecoderMat>;

/// The products of an encoder block, in the order that they run and that their
/// constants have.
fn products(b: &EncoderBlock<wgpu::Buffer, Mat>) -> [&Mat; 8] {
    [
        &b.ff1_gate_up,
        &b.ff1_down,
        &b.attn_qkv,
        &b.attn_out,
        &b.conv_pw1,
        &b.conv_pw2,
        &b.ff2_gate_up,
        &b.ff2_down,
    ]
}

/// The buffers that grow with a recording or batch wave.
struct Act {
    /// Max single-window mel frames, max single-window encoder rows, and total
    /// packed encoder rows across all windows in the wave.
    frames: usize,
    single_rows: usize,
    rows: usize,
    sub_a: wgpu::Buffer,
    sub_b: wgpu::Buffer,
    sub_out: wgpu::Buffer,
    stream: wgpu::Buffer,
    branch: wgpu::Buffer,
    norm: wgpu::Buffer,
    wide: wgpu::Buffer,
    qkv: wgpu::Buffer,
    att: wgpu::Buffer,
    gated: wgpu::Buffer,
    out: wgpu::Buffer,
    cross_wide: wgpu::Buffer,
    cross_kv: wgpu::Buffer,
    win_meta: wgpu::Buffer,
    rope: wgpu::Buffer,
    /// The quantized input of a product, on a GPU that is fast with int8.
    int8: Option<int8_dot::Input>,
}

/// The buffers of the decoder, sized for `windows` concurrent windows.
struct Decoder {
    windows: usize,
    x: wgpu::Buffer,
    qkv: wgpu::Buffer,
    query: wgpu::Buffer,
    att: wgpu::Buffer,
    ffn: wgpu::Buffer,
    best: wgpu::Buffer,
    keys: wgpu::Buffer,
    values: wgpu::Buffer,
    prompt: wgpu::Buffer,
    state: wgpu::Buffer,
    tokens: wgpu::Buffer,
    rope: wgpu::Buffer,
}

/// A step in the batched encoder that dispatches `(x, y, z)` per window.
enum EncStep {
    Flat(Step),
    Rope(Step),
    Attn(Step),
    Glu(Step),
    Dw(Step),
    CrossKv(Step),
}

/// The steps of a submission, bound to the buffers of an `Act` and `Decoder`.
struct Plan {
    /// For each convolution of the subsampler, over the frames that it gives.
    sub: Vec<Vec<Step>>,
    /// Over all packed rows of the encoder (batched across `nw` windows).
    encoder: Vec<EncStep>,
    /// Final norm, projection, and batched cross-KV preparation.
    cross: Vec<EncStep>,
    embed: Step,
    /// `[single, batched]` step lists for one decoder token.
    token: [Vec<Step>; 2],
}

struct State {
    act: Act,
    decoder: Decoder,
    plan: Plan,
    params: Params,
    readback: wgpu::Buffer,
}

/// Cohere Transcribe 2 or 2 Nano in the memory of the GPU.
pub(crate) struct CohereV2Wgpu {
    gpu: &'static WgpuGpu,
    spec: Spec,
    ops: Ops,
    int8: Option<&'static int8_dot::Ops>,
    weights: Weights,
    dec_rope: wgpu::Buffer,
    state: Mutex<State>,
}

impl std::fmt::Debug for CohereV2Wgpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CohereV2Wgpu").finish_non_exhaustive()
    }
}

/// Values that the two buffers of the subsampler hold for `frames` frames: the
/// output of the first convolution, and the features or what the later ones
/// give, a quarter of it.
fn sub_values(spec: &Spec, frames: usize) -> (usize, usize) {
    let ch = spec.sub_channels;
    let (mut h, mut w) = (sub_len(frames), sub_len(spec.mels));
    let first = h * w * ch;
    let mut rest = frames * spec.mels;
    for _ in 1..spec.sub_stages {
        (h, w) = (sub_len(h), sub_len(w));
        rest = rest.max(h * w * ch);
    }
    (first, rest)
}

impl Act {
    fn new(
        gpu: &WgpuGpu,
        s: &Spec,
        weights: &Weights,
        int8: bool,
        (frames, single_rows, rows): (usize, usize, usize),
    ) -> Result<Self, String> {
        let device = gpu.device();
        let floats = |label, values: usize| storage(device, label, 4 * values);
        let (d, q) = (s.enc_d, s.dec_heads * s.dec_hd);
        let (first, rest) = sub_values(s, frames);
        let sub_out = &weights.sub.out;
        let mut quantized = rows * d.max(s.enc_ffn).max(s.dec_d);
        if sub_out.kind() == MatKind::Int8 {
            quantized = quantized.max(single_rows * sub_out.k() as usize);
        }
        if weights
            .sub
            .stages
            .iter()
            .any(|(_, m)| m.kind() == MatKind::Int8)
        {
            quantized = quantized.max(rest);
        }
        let rope = weights::rope(single_rows, s.enc_hd, s.enc_rope_theta);
        Ok(Self {
            frames,
            single_rows,
            rows,
            sub_a: floats("trit-c2-sub-a", first)?,
            sub_b: floats("trit-c2-sub-b", rest)?,
            sub_out: floats("trit-c2-sub-out", single_rows * d)?,
            stream: floats("trit-c2-stream", rows * d)?,
            branch: floats("trit-c2-branch", rows * d)?,
            norm: floats("trit-c2-norm", rows * d)?,
            wide: floats("trit-c2-wide", rows * 2 * s.enc_ffn.max(d))?,
            qkv: floats("trit-c2-qkv", rows * (3 * d).max(s.enc_ffn))?,
            att: floats("trit-c2-att", rows * d)?,
            gated: floats("trit-c2-gated", rows * d)?,
            out: floats("trit-c2-out", rows * s.dec_d)?,
            cross_wide: floats("trit-c2-cross-wide", rows * 2 * q)?,
            cross_kv: floats("trit-c2-cross-kv", s.dec_layers * rows * q)?,
            win_meta: storage(device, "trit-c2-win-meta", 4 * MAX_WINDOWS * ENC_WIN_WORDS)?,
            rope: gpu.upload("trit-c2-rope", bytemuck::cast_slice(&rope))?,
            // Without room for it, the products take floats.
            int8: (int8.then(|| int8_dot::Input::new(device, quantized))).and_then(Result::ok),
        })
    }
}

impl Decoder {
    fn new(
        gpu: &WgpuGpu,
        s: &Spec,
        rope: wgpu::Buffer,
        windows: usize,
    ) -> Result<Self, String> {
        let words = |label, count: usize| storage(gpu.device(), label, 4 * count);
        let (q, kv) = (s.dec_heads * s.dec_hd, s.dec_kv_heads * s.dec_hd);
        let halves = (s.dec_layers * kv * s.max_length).div_ceil(2);
        Ok(Self {
            windows,
            x: words("trit-c2-dec-x", windows * s.dec_d)?,
            qkv: words("trit-c2-dec-qkv", windows * (q + 2 * kv))?,
            query: words("trit-c2-dec-query", windows * q)?,
            att: words("trit-c2-dec-att", windows * q)?,
            ffn: words("trit-c2-dec-ffn", windows * s.dec_ffn)?,
            best: words("trit-c2-dec-best", windows * 2 * head_groups(s) as usize)?,
            keys: words("trit-c2-dec-keys", windows * halves)?,
            values: words("trit-c2-dec-values", windows * halves)?,
            prompt: words("trit-c2-dec-prompt", windows * MAX_PROMPT)?,
            state: words("trit-c2-dec-state", windows * STATE)?,
            tokens: words("trit-c2-dec-tokens", windows * s.max_length)?,
            rope,
        })
    }
}

fn head_groups(s: &Spec) -> u32 {
    (s.vocab as u32).div_ceil(4 * HEAD_GROUPS)
}

fn batch_head_groups(s: &Spec) -> u32 {
    (s.vocab as u32).div_ceil(16 * BATCH_HEAD_GROUPS)
}

fn takes(s: &Spec) -> bool {
    matches!(s.enc_hd, 64 | 96 | 128 | 160)
        && matches!(s.dec_hd, 64 | 128)
        && [s.enc_d, s.enc_ffn, s.dec_d, s.dec_ffn]
            .iter()
            .all(|width| width.is_multiple_of(32))
        && s.dec_d <= 3072
        && s.dec_ffn <= 3072
        && s.sub_stages > 0
        && s.max_length > 0
        && s.dec_kv_heads > 0
        && s.dec_heads > 0
        && s.dec_heads.is_multiple_of(s.dec_kv_heads)
}

impl CohereV2Wgpu {
    pub(crate) fn load(t: &Tensors, spec: Spec) -> Result<Self, String> {
        let gpu = Gpu::get()?;
        if gpu.is_cuda() {
            return Err("CUDA has its own engine for Cohere".into());
        }
        let gpu = gpu.wgpu();
        if !takes(&spec) {
            return Err("this shape of Cohere Transcribe 2 runs on the CPU".into());
        }
        let ops = Ops::build(gpu, &spec)?;
        let weights = Weights::load(
            t,
            &spec,
            &weights::Upload {
                floats: |v: Vec<f32>| gpu.upload("trit-c2-floats", bytemuck::cast_slice(&v)),
                matrix: HostMat::upload,
                decoder_matrix: |mat| DecoderMat::new(gpu, mat),
                wide_subsampler: true,
            },
        )?;
        let sub = weights.sub.stages.iter().map(|(_, mat)| mat);
        let cross = weights.decoder.iter().map(|b| &b.cross_kv);
        let int8 = (weights.encoder.iter().flat_map(products))
            .chain(sub.chain([&weights.sub.out, &weights.project]))
            .chain(cross)
            .any(|mat| mat.kind() == MatKind::Int8);
        let int8 = int8.then(|| gpu.int8_dot_ops()).flatten();
        let rope_data = weights::rope(spec.max_length, spec.dec_hd, spec.dec_rope_theta);
        let dec_rope = gpu.upload("trit-c2-dec-rope", bytemuck::cast_slice(&rope_data))?;
        // The weights leave the host before the buffers of a call are made.
        gpu.flush_uploads();
        gpu.queue().submit([]);
        gpu.instance().poll_all(true);

        let decoder = Decoder::new(gpu, &spec, dec_rope.clone(), 1)?;
        let slots = Slot::Blocks as usize
            + 3 * weights.sub.stages.len()
            + 8 * weights.encoder.len()
            + 10 * weights.decoder.len();
        let mut params = Params::new(gpu, slots)?;
        let act = Act::new(gpu, &spec, &weights, int8.is_some(), (2048, 256, 256))?;
        let parts = (gpu, &ops, int8, &spec, &weights);
        let plan = Plan::new(parts, &act, &decoder, &mut params)?;
        let readback = readback(gpu.device(), 4 * (STATE + spec.max_length) as u64);
        Ok(Self {
            gpu,
            spec,
            ops,
            int8,
            weights,
            dec_rope,
            state: Mutex::new(State {
                act,
                decoder,
                plan,
                params,
                readback,
            }),
        })
    }

    /// Maximum concurrent windows that fit within device storage-binding limits
    /// and `BATCH_BUDGET_BYTES` for a standard 30 s window.
    pub(crate) fn batch_capacity(&self) -> usize {
        let s = &self.spec;
        let limits = self.gpu.device().limits();
        let most = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let rows = 400u64;
        let q = (s.dec_heads * s.dec_hd) as u64;
        let kv = (s.dec_kv_heads * s.dec_hd) as u64;
        let wide = 4 * rows * 2 * s.enc_ffn.max(s.enc_d) as u64;
        let qkv = 4 * rows * (3 * s.enc_d).max(s.enc_ffn) as u64;
        let stream = 4 * rows * s.enc_d as u64;
        let cross_wide = 4 * rows * 2 * q;
        let cross_kv = 4 * s.dec_layers as u64 * rows * q;
        let kv_halves = 4 * ((s.dec_layers as u64 * kv * s.max_length as u64).div_ceil(2));
        let dec_tokens = 4 * s.max_length as u64;
        let per_buf = wide
            .max(qkv)
            .max(stream)
            .max(cross_wide)
            .max(cross_kv)
            .max(kv_halves)
            .max(dec_tokens);
        let per_win_total =
            wide + qkv + 3 * stream + cross_wide + cross_kv + 2 * kv_halves + dec_tokens;
        let by_buf = most / per_buf.max(1);
        let by_mem = BATCH_BUDGET_BYTES / per_win_total.max(1);
        by_buf.min(by_mem).min(MAX_WINDOWS as u64).max(1) as usize
    }

    /// Makes room for `windows`, `frames` (max per window), `single_rows` (max
    /// per window), and `rows` (total packed rows across the wave).
    fn grow(
        &self,
        state: &mut State,
        windows: usize,
        frames: usize,
        single_rows: usize,
        rows: usize,
    ) -> Result<(), String> {
        let need_act = frames > state.act.frames
            || single_rows > state.act.single_rows
            || rows > state.act.rows;
        let need_dec = windows > state.decoder.windows;
        if !need_act && !need_dec {
            return Ok(());
        }
        let room = |new: usize, had: usize| had.max(new.next_power_of_two());
        let new_frames = room(frames, state.act.frames);
        let new_single = room(single_rows, state.act.single_rows);
        let new_rows = room(rows, state.act.rows);
        let new_win = windows.max(state.decoder.windows);
        let int8 = self.int8.is_some();
        let act = if need_act {
            Act::new(
                self.gpu,
                &self.spec,
                &self.weights,
                int8,
                (new_frames, new_single, new_rows),
            )?
        } else {
            // Re-borrow existing act? Rebuild only when needed by moving out.
            return self.grow_dec_only(state, new_win);
        };
        let decoder = if need_dec {
            Decoder::new(self.gpu, &self.spec, self.dec_rope.clone(), new_win)?
        } else {
            // Keep existing decoder buffers when only activations grew.
            let parts = (self.gpu, &self.ops, self.int8, &self.spec, &self.weights);
            state.plan = Plan::new(parts, &act, &state.decoder, &mut state.params)?;
            state.act = act;
            return Ok(());
        };
        let parts = (self.gpu, &self.ops, self.int8, &self.spec, &self.weights);
        state.plan = Plan::new(parts, &act, &decoder, &mut state.params)?;
        state.readback = readback(
            self.gpu.device(),
            4 * (new_win * (STATE + self.spec.max_length)) as u64,
        );
        state.act = act;
        state.decoder = decoder;
        Ok(())
    }

    fn grow_dec_only(&self, state: &mut State, new_win: usize) -> Result<(), String> {
        let decoder = Decoder::new(self.gpu, &self.spec, self.dec_rope.clone(), new_win)?;
        let parts = (self.gpu, &self.ops, self.int8, &self.spec, &self.weights);
        state.plan = Plan::new(parts, &state.act, &decoder, &mut state.params)?;
        state.readback = readback(
            self.gpu.device(),
            4 * (new_win * (STATE + self.spec.max_length)) as u64,
        );
        state.decoder = decoder;
        Ok(())
    }
}

type Parts<'a> = (
    &'a WgpuGpu,
    &'a Ops,
    Option<&'static int8_dot::Ops>,
    &'a Spec,
    &'a Weights,
);

/// The first slot of a block of the encoder, and of one of the decoder.
fn encoder_slot(w: &Weights, block: usize) -> usize {
    Slot::Blocks as usize + 3 * w.sub.stages.len() + 8 * block
}

fn decoder_slot(w: &Weights, block: usize) -> usize {
    encoder_slot(w, w.encoder.len()) + 10 * block
}

impl Plan {
    /// Binds the steps, and gives `params` the constants that no recording
    /// changes.
    fn new(
        (gpu, ops, int8, s, w): Parts<'_>,
        act: &Act,
        dec: &Decoder,
        params: &mut Params,
    ) -> Result<Self, String> {
        let at = params.buffer.clone();
        let int8_input = int8.zip(act.int8.as_ref());
        let run = |op: &Op, buffers: &[&wgpu::Buffer], slot: usize, groups| {
            op.step(gpu, buffers.iter().copied(), (&at, slot), groups)
        };
        let product = |mat: &Mat, x, y, slot, each| -> Result<Step, String> {
            let quantized = Quantized {
                int8: int8_input,
                ..Quantized::default()
            };
            let product = Product::new(gpu, mat, (x, y), (&at, slot), quantized)?;
            Ok(Step::Product(product, each))
        };

        let channels = w.sub.channels as u32;
        let conv = |op, x, conv: &weights::Conv<_>, y, slot, width: usize| {
            let groups = Groups::Times(width.div_ceil(4) as u32, channels.div_ceil(256));
            run(op, &[x, &conv.w, &conv.b, y], slot, groups)
        };
        let mut width = sub_len(s.mels);
        let (a, b) = (&act.sub_a, &act.sub_b);
        let mut sub = vec![vec![conv(
            &ops.conv0,
            b,
            &w.sub.conv0,
            a,
            Slot::Conv0 as usize,
            width,
        )]];
        for (i, (depthwise, pointwise)) in w.sub.stages.iter().enumerate() {
            width = sub_len(width);
            let slot = Slot::Blocks as usize + 3 * i;
            let values = Groups::Values(width as u32 * channels);
            sub.push(vec![
                conv(&ops.depthwise2, a, depthwise, b, slot, width),
                product(pointwise, b, a, slot + 1, width as u32)?,
                run(&ops.silu, &[a], slot + 2, values),
            ]);
        }
        let flat = Groups::Values(width as u32 * channels);
        sub.last_mut().expect("the first convolution").extend([
            run(&ops.flatten, &[a, b], Slot::Flatten as usize, flat),
            product(&w.sub.out, b, &act.sub_out, Slot::SubOut as usize, 1)?,
        ]);

        let (d, ffn) = (s.enc_d as u32, s.enc_ffn as u32);
        let heads = s.enc_heads as u32;
        let norm = |weight, slot: Slot| {
            let buffers = [&act.stream, &act.branch, weight, &act.norm];
            run(&ops.norm, &buffers, slot as usize, Groups::Times(1, 1))
        };
        let swiglu = || {
            let buffers = [&act.wide, &act.qkv];
            run(
                &ops.swiglu,
                &buffers,
                Slot::SwiGlu as usize,
                Groups::Values(ffn),
            )
        };
        let mut encoder = Vec::new();
        for (l, b) in w.encoder.iter().enumerate() {
            let slot = encoder_slot(w, l);
            let first = if l == 0 {
                Slot::NormFirst
            } else {
                Slot::NormHalf
            };
            let rope = [
                &act.qkv,
                &b.attn_q_norm,
                &b.attn_k_norm,
                &act.rope,
                &act.win_meta,
            ];
            let depthwise = [
                &act.gated,
                &b.conv_dw_taps,
                &b.conv_bn_scale,
                &b.conv_bn_shift,
                &act.win_meta,
                &act.att,
            ];
            encoder.extend([
                EncStep::Flat(norm(&b.norm_ff1, first)),
                EncStep::Flat(product(&b.ff1_gate_up, &act.norm, &act.wide, slot, 1)?),
                EncStep::Flat(swiglu()),
                EncStep::Flat(product(&b.ff1_down, &act.qkv, &act.branch, slot + 1, 1)?),
                EncStep::Flat(norm(&b.norm_attn, Slot::NormHalf)),
                EncStep::Flat(product(&b.attn_qkv, &act.norm, &act.qkv, slot + 2, 1)?),
                EncStep::Rope(run(
                    &ops.rope,
                    &rope,
                    Slot::Rope as usize,
                    Groups::Times(1, heads),
                )),
                EncStep::Attn(run(
                    &ops.attention,
                    &[&act.qkv, &act.win_meta, &act.att],
                    Slot::Attention as usize,
                    Groups::Rows(8, heads),
                )),
                EncStep::Flat(product(&b.attn_out, &act.att, &act.branch, slot + 3, 1)?),
                EncStep::Flat(norm(&b.norm_conv, Slot::NormWhole)),
                EncStep::Flat(product(&b.conv_pw1, &act.norm, &act.wide, slot + 4, 1)?),
                EncStep::Glu(run(
                    &ops.glu,
                    &[&act.wide, &act.win_meta, &act.gated],
                    Slot::Glu as usize,
                    Groups::Values(d),
                )),
                EncStep::Dw(run(
                    &ops.depthwise,
                    &depthwise,
                    Slot::Depthwise as usize,
                    Groups::Across(d.div_ceil(256)),
                )),
                EncStep::Flat(product(&b.conv_pw2, &act.att, &act.branch, slot + 5, 1)?),
                EncStep::Flat(norm(&b.norm_ff2, Slot::NormWhole)),
                EncStep::Flat(product(&b.ff2_gate_up, &act.norm, &act.wide, slot + 6, 1)?),
                EncStep::Flat(swiglu()),
                EncStep::Flat(product(&b.ff2_down, &act.qkv, &act.branch, slot + 7, 1)?),
            ]);
        }

        let mut cross = vec![
            EncStep::Flat(norm(&w.encoder_norm, Slot::NormLast)),
            EncStep::Flat(product(
                &w.project,
                &act.norm,
                &act.out,
                Slot::Project as usize,
                1,
            )?),
        ];
        // The keys of all blocks take the same rows. When their weights have
        // groups of one size, the first leaves the quantized rows for the others.
        let shift = |b: &DecoderBlock<_, Mat, _>| b.cross_kv.flags() >> 2;
        let same = w.decoder.iter().all(|b| {
            int8.is_some_and(|ops| ops.takes(&b.cross_kv)) && shift(b) == shift(&w.decoder[0])
        });
        for (l, b) in w.decoder.iter().enumerate() {
            let slot = decoder_slot(w, l);
            let quantized = Quantized {
                int8: int8_input,
                ready: l > 0 && same,
                ternary: None,
            };
            let ends = (&act.out, &act.cross_wide);
            let wide = Product::new(gpu, &b.cross_kv, ends, (&at, slot), quantized)?;
            cross.extend([
                EncStep::Flat(Step::Product(wide, 1)),
                EncStep::CrossKv(run(
                    &ops.cross_kv,
                    &[&act.cross_wide, &b.cross_k_norm, &act.win_meta, &act.cross_kv],
                    slot + 1,
                    Groups::Times(1, s.dec_heads as u32),
                )),
            ]);
        }

        let (token, embed) = Self::token((gpu, ops, int8, s, w), act, dec, params);
        Ok(Self {
            sub,
            encoder,
            cross,
            embed,
            token,
        })
    }

    /// The steps of one token (`[single, batched]`), and the one that embeds the first.
    fn token(
        (gpu, ops, _, s, w): Parts<'_>,
        act: &Act,
        dec: &Decoder,
        params: &mut Params,
    ) -> ([Vec<Step>; 2], Step) {
        let none = gpu.dummy();
        let (heads, hd, eps) = (s.dec_heads as u32, s.dec_hd as u32, s.dec_rms_eps.to_bits());
        let kv_heads = s.dec_kv_heads as u32;
        let at = params.buffer.clone();
        let mut gemv_pair =
            |x, norm: Option<&wgpu::Buffer>, mat: &DecoderMat, y, more: u32, slot| {
                let norm_flag = norm.map_or(0, |_| flag::NORM);
                let head = more & flag::ARGMAX == flag::ARGMAX;
                let turns = if head { HEAD_GROUPS } else { 1 };
                let bturns = if head { BATCH_HEAD_GROUPS } else { 1 };
                let gated = more & flag::ARGMAX == flag::SWIGLU;
                let rows = if gated { mat.n / 2 } else { mat.n };
                let flags = norm_flag | mat.flags() | more;
                params.set(
                    slot,
                    [rows, mat.k, flags, turns, eps, 1, head_groups(s), 0],
                );
                let buffers = [
                    x,
                    norm.unwrap_or(none),
                    &mat.weight,
                    mat.scales.as_ref().unwrap_or(none),
                    mat.bias.as_ref().unwrap_or(none),
                    y,
                    &dec.state,
                ];
                let g1 = Groups::Fixed(rows.div_ceil(4 * turns), 1);
                let g2 = Groups::Fixed(rows.div_ceil(16 * bturns), 1);
                [
                    ops.gemv.step(gpu, buffers, (&at, slot), g1),
                    ops.gemv_batch.step(gpu, buffers, (&at, slot), g2),
                ]
            };
        let mut single = Vec::new();
        let mut batched = Vec::new();
        for (l, b) in w.decoder.iter().enumerate() {
            let slot = decoder_slot(w, l);
            let own = [
                &dec.qkv,
                &b.self_q_norm,
                &b.self_k_norm,
                &dec.rope,
                &dec.keys,
                &dec.values,
                &dec.att,
                &dec.state,
            ];
            let cross = [
                &dec.query,
                &b.cross_q_norm,
                &act.cross_kv,
                &dec.att,
                &dec.state,
            ];
            let across = Groups::Fixed(heads, 1);
            let p0 = gemv_pair(
                &dec.x,
                Some(&b.norm_self),
                &b.self_qkv,
                &dec.qkv,
                0,
                slot + 2,
            );
            let s_own = ops.own.step(gpu, own, (&at, slot + 3), across);
            let p1 = gemv_pair(&dec.att, None, &b.self_out, &dec.x, flag::ADD, slot + 4);
            let p2 = gemv_pair(
                &dec.x,
                Some(&b.norm_cross),
                &b.cross_q,
                &dec.query,
                0,
                slot + 5,
            );
            let s_cross = ops.cross.step(gpu, cross, (&at, slot + 6), across);
            let p3 = gemv_pair(&dec.att, None, &b.cross_out, &dec.x, flag::ADD, slot + 7);
            let p4 = gemv_pair(
                &dec.x,
                Some(&b.norm_ff),
                &b.ff_gate_up,
                &dec.ffn,
                flag::SWIGLU,
                slot + 8,
            );
            let p5 = gemv_pair(&dec.ffn, None, &b.ff_down, &dec.x, flag::ADD, slot + 9);
            let [a0, b0] = p0;
            let [a1, b1] = p1;
            let [a2, b2] = p2;
            let [a3, b3] = p3;
            let [a4, b4] = p4;
            let [a5, b5] = p5;
            let clone_run = |st: &Step| match st {
                Step::Run {
                    name,
                    pipe,
                    group,
                    groups,
                } => Step::Run {
                    name,
                    pipe: pipe.clone(),
                    group: group.clone(),
                    groups: *groups,
                },
                Step::Product(..) => unreachable!(),
            };
            let s_own_b = clone_run(&s_own);
            let s_cross_b = clone_run(&s_cross);
            single.extend([a0, s_own, a1, a2, s_cross, a3, a4, a5]);
            batched.extend([b0, s_own_b, b1, b2, s_cross_b, b3, b4, b5]);
        }
        let head = flag::ARGMAX | flag::SKIP_PROMPT;
        let last = Some(&w.decoder_norm);
        let [h0, h1] = gemv_pair(&dec.x, last, &w.embed, &dec.best, head, Slot::Head as usize);
        let table = (&w.embed.weight, w.embed.scales.as_ref().unwrap_or(none));
        let next = [
            &dec.best,
            &dec.prompt,
            &dec.tokens,
            &dec.state,
            table.0,
            table.1,
            &dec.x,
        ];
        let slot = Slot::Next as usize;
        let n0 = ops.next.step(gpu, next, (&at, slot), Groups::Fixed(1, 1));
        let n1 = ops.next.step(gpu, next, (&at, slot), Groups::Fixed(1, 1));
        single.extend([h0, n0]);
        batched.extend([h1, n1]);

        let embed = [table.0, table.1, &dec.prompt, &dec.x, &dec.state];
        let width = s.dec_d as u32;
        let groups = Groups::Fixed(width.div_ceil(256), 1);
        let embed = ops
            .embed
            .step(gpu, embed, (&at, Slot::Embed as usize), groups);

        let q8 = u32::from(w.embed.scales.is_some());
        params.set(
            Slot::Embed as usize,
            [width, q8, MAX_PROMPT as u32, STATE as u32],
        );
        params.set(
            Slot::Next as usize,
            [head_groups(s), width, q8, MAX_PROMPT as u32],
        );
        let (most, q, kv) = (s.max_length as u32, heads * hd, kv_heads * hd);
        for l in 0..w.decoder.len() {
            let slot = decoder_slot(w, l);
            let l = l as u32;
            params.set(slot + 3, [l, heads, kv_heads, hd, most, q, kv, eps]);
            params.set(slot + 6, [l, heads, hd, eps]);
        }
        ([single, batched], embed)
    }
}

fn run_enc(
    steps: &[EncStep],
    pass: &mut wgpu::ComputePass<'_>,
    total_rows: u32,
    max_rows: u32,
    max_heard: u32,
    nw: u32,
    (enc_d, enc_heads, dec_heads): (u32, u32, u32),
    marks: &mut Marks<'_>,
) {
    let run_xyz = |step: &Step, pass: &mut wgpu::ComputePass<'_>, x, y, z, marks: &mut Marks<'_>| {
        if let Step::Run {
            name, pipe, group, ..
        } = step
        {
            marks.at(pass, name);
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(x, y, z);
        }
    };
    for step in steps {
        match step {
            EncStep::Flat(s) => ops::run(std::slice::from_ref(s), pass, total_rows, marks),
            EncStep::Rope(s) => run_xyz(s, pass, max_rows, enc_heads, nw, marks),
            EncStep::Attn(s) => run_xyz(s, pass, max_rows.div_ceil(8), enc_heads, nw, marks),
            EncStep::Glu(s) => run_xyz(s, pass, (max_rows * enc_d).div_ceil(256), nw, 1, marks),
            EncStep::Dw(s) => run_xyz(s, pass, enc_d.div_ceil(256), max_rows, nw, marks),
            EncStep::CrossKv(s) => run_xyz(s, pass, max_heard, dec_heads, nw, marks),
        }
    }
}

fn run_dec_steps(
    steps: &[Step],
    pass: &mut wgpu::ComputePass<'_>,
    nw: u32,
    marks: &mut Marks<'_>,
) {
    for step in steps {
        if let Step::Run {
            name,
            pipe,
            group,
            groups,
        } = step
        {
            marks.at(pass, name);
            let [mut x, mut y, z] = groups.of(1);
            match *name {
                "dec_embed_init" | "dec_self_attn" | "dec_cross_attn" => y = nw,
                "dec_next" => x = nw,
                _ => {}
            }
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(x, y, z);
        }
    }
}

impl CohereV2Wgpu {
    fn set_sub_params(&self, params: &mut Params, frames: usize, frames_heard: usize, rows: u32) {
        let (s, w) = (&self.spec, &self.weights);
        let ch = w.sub.channels as u32;
        let mat = |rows: u32, mat: &Mat| [rows, mat.n(), mat.k(), mat.flags()];
        let (mut h, mut width, mut heard) = (frames, s.mels, frames_heard);
        for i in 0..s.sub_stages {
            let next = (sub_len(h), sub_len(width), sub_len(heard));
            let words = [h, width, ch as usize, next.0, next.2, next.1, 0, 0];
            let first = Slot::Blocks as usize + 3 * i.saturating_sub(1);
            let slot = if i == 0 { Slot::Conv0 as usize } else { first };
            params.set(slot, words.map(|word| word as u32));
            (h, width, heard) = next;
            if i > 0 {
                let line = width as u32;
                let r = h as u32 * line;
                params.set(slot + 1, mat(r, &w.sub.stages[i - 1].1));
                params.set(slot + 2, [r * ch, heard as u32 * line * ch, 0, 0]);
            }
        }
        params.set(Slot::Flatten as usize, [h as u32, width as u32, ch, 0]);
        params.set(Slot::SubOut as usize, mat(rows, &w.sub.out));
    }

    fn set_wave_params(
        &self,
        params: &mut Params,
        total_rows: u32,
        max_rows: u32,
        nw: u32,
    ) {
        let (s, w) = (&self.spec, &self.weights);
        let mat = |rows: u32, mat: &Mat| [rows, mat.n(), mat.k(), mat.flags()];
        let (d, heads, hd) = (s.enc_d as u32, s.enc_heads as u32, s.enc_hd as u32);
        let eps = s.enc_rms_eps.to_bits();
        let mut norm = |slot: Slot, add: f32| {
            params.set(slot as usize, [total_rows, d, eps, add.to_bits()]);
        };
        norm(Slot::NormFirst, 0.0);
        norm(Slot::NormHalf, s.ffn_scale);
        norm(Slot::NormWhole, 1.0);
        let last = if w.encoder.is_empty() {
            0.0
        } else {
            s.ffn_scale
        };
        norm(Slot::NormLast, last);
        let scale = (1.0 / (s.enc_hd as f32).sqrt()).to_bits();
        let taps = s.conv_kernel as u32;
        params.set(Slot::SwiGlu as usize, [total_rows, s.enc_ffn as u32, 0, 0]);
        params.set(
            Slot::Rope as usize,
            [total_rows, max_rows, d, heads, hd, eps, 0, 0],
        );
        params.set(
            Slot::Attention as usize,
            [total_rows, max_rows, d, heads, hd, scale, 0, 0],
        );
        params.set(Slot::Glu as usize, [total_rows, max_rows, d, 0]);
        params.set(
            Slot::Depthwise as usize,
            [total_rows, max_rows, d, taps, (taps - 1) / 2, 0, 0, 0],
        );
        for (l, block) in w.encoder.iter().enumerate() {
            for (i, product) in products(block).into_iter().enumerate() {
                params.set(encoder_slot(w, l) + i, mat(total_rows, product));
            }
        }
        params.set(Slot::Project as usize, mat(total_rows, &w.project));
        let (heads, hd, eps) = (s.dec_heads as u32, s.dec_hd as u32, s.dec_rms_eps.to_bits());
        let batched = nw > 1;
        let ng = if batched {
            batch_head_groups(s)
        } else {
            head_groups(s)
        };
        let head_turns = if batched {
            BATCH_HEAD_GROUPS
        } else {
            HEAD_GROUPS
        };
        for (l, block) in w.decoder.iter().enumerate() {
            let slot = decoder_slot(w, l);
            params.set(slot, mat(total_rows, &block.cross_kv));
            params.set(slot + 1, [total_rows, l as u32, heads, hd, eps, 0, 0, 0]);
            for off in [2usize, 4, 5, 7, 8, 9] {
                params.set_after(slot + off, 5, [nw, ng, 0]);
            }
        }
        params.set_after(Slot::Head as usize, 3, [head_turns]);
        params.set_after(Slot::Head as usize, 5, [nw, ng, 0]);
        params.set_after(Slot::Next as usize, 0, [ng]);
    }

    /// Reads state and tokens for all `nw` windows; returns `Some` once every
    /// window has stopped.
    fn read_wave(&self, state: &mut State, nw: usize) -> Result<Option<Vec<Vec<usize>>>, String> {
        let most = self.spec.max_length;
        let st_bytes = 4 * (nw * STATE) as u64;
        let tok_bytes = 4 * (nw * most) as u64;
        let bytes = st_bytes + tok_bytes;
        let out = read_mapped(&state.readback, bytes, "Cohere's tokens", |view| {
            let words: &[u32] = bytemuck::try_cast_slice(view).map_err(|e| e.to_string())?;
            let all_done = (0..nw).all(|w| words[w * STATE + 1] != 0);
            if !all_done {
                return Ok(None);
            }
            let tok_base = nw * STATE;
            let mut results = Vec::with_capacity(nw);
            for w in 0..nw {
                let cnt = (words[w * STATE + 2] as usize).min(most);
                let toks = words[tok_base + w * most..][..cnt]
                    .iter()
                    .map(|&t| t as usize)
                    .collect();
                results.push(toks);
            }
            Ok(Some(results))
        });
        if out.is_err() {
            state.readback = readback(self.gpu.device(), bytes);
        }
        out
    }

    /// Encodes and greedily decodes one or more feature windows in one GPU wave.
    pub(crate) fn decode_features_batch(
        &self,
        windows: &[FeatureWindow<'_>],
        options: &Options,
    ) -> Result<Vec<Vec<usize>>, String> {
        if windows.is_empty() || options.cancelled() {
            return Ok(vec![Vec::new(); windows.len()]);
        }
        let s = &self.spec;
        let nw = windows.len();
        if nw > MAX_WINDOWS {
            return Err("more windows than Cohere's batched decoder holds".into());
        }
        let room = MAX_PROMPT.min(s.max_length);
        let rows_of = |frames| (0..s.sub_stages).fold(frames, |n, _| sub_len(n));
        let (device, queue) = (self.gpu.device(), self.gpu.queue());
        let most_wg = device.limits().max_compute_workgroups_per_dimension as usize;

        let mut meta = Vec::with_capacity(nw);
        let mut max_frames = 0usize;
        let mut max_rows = 0usize;
        let mut max_heard = 0usize;
        let mut total_rows = 0usize;
        let mut max_prompt = 0usize;
        for win in windows {
            if win.prompt.is_empty()
                || win.prompt.len() > room
                || win.prompt.iter().any(|t| *t >= s.vocab)
            {
                return Err("this prompt does not fit the decoder on the GPU".into());
            }
            if win.features.len() != win.t_mel * s.mels {
                return Err("the features are not whole frames".into());
            }
            let r = rows_of(win.t_mel);
            let h = rows_of(win.n_valid);
            if r == 0 || h == 0 {
                return Ok(vec![Vec::new(); nw]);
            }
            let first = sub_len(win.t_mel) * sub_len(s.mels).div_ceil(4);
            if first > most_wg {
                return Err("the recording is too long for one pass on this GPU".into());
            }
            meta.push((total_rows, r, h));
            total_rows += r;
            max_frames = max_frames.max(win.t_mel);
            max_rows = max_rows.max(r);
            max_heard = max_heard.max(h);
            max_prompt = max_prompt.max(win.prompt.len());
        }
        let widest = (total_rows * s.enc_ffn).div_ceil(256);
        if [total_rows, widest, head_groups(s) as usize]
            .iter()
            .any(|g| *g > most_wg)
        {
            return Err("the recording is too long for one pass on this GPU".into());
        }

        let state = &mut *self.state.lock();
        self.grow(state, nw, max_frames, max_rows, total_rows)?;

        // Run each window's tiny subsampler into `stream[row_start..]`.
        // Submitting async per window keeps `sub_b` valid with zero host waits.
        let enc_row_bytes = 4 * s.enc_d as u64;
        for (win, &(row_start, r, _)) in windows.iter().zip(&meta) {
            self.set_sub_params(&mut state.params, win.t_mel, win.n_valid, r as u32);
            state.params.write(queue);
            queue.write_buffer(&state.act.sub_b, 0, bytemuck::cast_slice(win.features));
            let scopes = push_scopes(device);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let pass = &mut encoder.begin_compute_pass(&Default::default());
                let mut h = win.t_mel;
                let mut marks = Marks::none();
                for steps in &state.plan.sub {
                    h = sub_len(h);
                    ops::run(steps, pass, h as u32, &mut marks);
                }
            }
            encoder.copy_buffer_to_buffer(
                &state.act.sub_out,
                0,
                &state.act.stream,
                row_start as u64 * enc_row_bytes,
                r as u64 * enc_row_bytes,
            );
            self.gpu.flush_uploads();
            queue.submit([encoder.finish()]);
            pop_scopes(scopes)?;
        }

        let mut win_meta = vec![0u32; MAX_WINDOWS * ENC_WIN_WORDS];
        let mut prompts = vec![0u32; nw * MAX_PROMPT];
        let mut starts = vec![0u32; nw * STATE];
        let kv = s.dec_kv_heads * s.dec_hd;
        let kv_win = (s.dec_layers * kv * s.max_length).div_ceil(2) as u32;
        let (eos, longest) = (s.eos as u32, s.max_length as u32);
        for (w, (win, &(row_start, r, h))) in windows.iter().zip(&meta).enumerate() {
            let wm = w * ENC_WIN_WORDS;
            win_meta[wm] = row_start as u32;
            win_meta[wm + 1] = r as u32;
            win_meta[wm + 2] = h as u32;
            for (dst, &tok) in prompts[w * MAX_PROMPT..][..MAX_PROMPT]
                .iter_mut()
                .zip(win.prompt)
            {
                *dst = tok as u32;
            }
            let sb = w * STATE;
            starts[sb + 3] = eos;
            starts[sb + 4] = longest;
            starts[sb + 5] = win.prompt.len() as u32;
            starts[sb + 6] = h as u32;
            starts[sb + 7] = total_rows as u32;
            starts[sb + 8] = row_start as u32;
            starts[sb + 9] = longest;
            starts[sb + 10] = MAX_PROMPT as u32;
            starts[sb + 11] = kv_win;
        }

        self.set_wave_params(&mut state.params, total_rows as u32, max_rows as u32, nw as u32);
        state.params.write(queue);
        queue.write_buffer(&state.act.win_meta, 0, bytemuck::cast_slice(&win_meta));
        queue.write_buffer(&state.decoder.prompt, 0, bytemuck::cast_slice(&prompts));
        queue.write_buffer(&state.decoder.state, 0, bytemuck::cast_slice(&starts));

        let dec_idx = usize::from(nw > 1);
        let enc_dims = (s.enc_d as u32, s.enc_heads as u32, s.dec_heads as u32);
        let all = s.max_length + max_prompt + 2;
        let mut done = 0;
        while done < all {
            if options.cancelled() {
                return Ok(vec![Vec::new(); nw]);
            }
            let count = match done {
                0 => (max_prompt + FIRST_TOKENS).min(s.max_length + 1),
                _ => NEXT_TOKENS.min(all - done),
            };
            let scopes = push_scopes(device);
            let mut encoder = device.create_command_encoder(&Default::default());
            let stamps = Stamps::new(device, self.gpu.timestamps());
            let mut marks = stamps.marks();
            {
                let pass = &mut encoder.begin_compute_pass(&Default::default());
                let plan = &state.plan;
                if done == 0 {
                    run_enc(
                        &plan.encoder,
                        pass,
                        total_rows as u32,
                        max_rows as u32,
                        max_heard as u32,
                        nw as u32,
                        enc_dims,
                        &mut marks,
                    );
                    run_enc(
                        &plan.cross,
                        pass,
                        total_rows as u32,
                        max_rows as u32,
                        max_heard as u32,
                        nw as u32,
                        enc_dims,
                        &mut marks,
                    );
                    run_dec_steps(
                        std::slice::from_ref(&plan.embed),
                        pass,
                        nw as u32,
                        &mut marks,
                    );
                }
                for _ in 0..count {
                    run_dec_steps(&plan.token[dec_idx], pass, nw as u32, &mut marks);
                }
                marks.at(pass, "end");
            }
            let st_bytes = 4 * (nw * STATE) as u64;
            let tok_bytes = 4 * (nw * s.max_length) as u64;
            encoder.copy_buffer_to_buffer(&state.decoder.state, 0, &state.readback, 0, st_bytes);
            encoder.copy_buffer_to_buffer(
                &state.decoder.tokens,
                0,
                &state.readback,
                st_bytes,
                tok_bytes,
            );
            let names = marks.into_names();
            stamps.submit(device, queue, encoder, &names);
            let tokens = self.read_wave(state, nw)?;
            pop_scopes(scopes)?;
            done += count;
            if let Some(tokens) = tokens {
                return Ok(if options.cancelled() {
                    vec![Vec::new(); nw]
                } else {
                    tokens
                });
            }
        }
        Err("Cohere's decoder did not end".into())
    }
}
