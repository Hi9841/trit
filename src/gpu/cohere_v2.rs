//! Cohere Transcribe 2 and 2 Nano on Vulkan and DirectX 12. One submission runs
//! the subsampler, the encoder, the keys and values of the cross-attention, the
//! prompt, and the first tokens; each one after it runs more tokens. The
//! shaders need no extension and at most 16 KB of workgroup memory.

use super::cohere_weights::{self as weights, DecoderBlock, EncoderBlock};
use super::encoder::{Mat, MatKind};
use super::host::{HostMat, Values};
use super::int8_dot;
use super::ops::{self, readback, storage, Groups, Op, Params, Stamps, Step};
use super::product::{Product, Quantized};
use super::wgpu_imp::WgpuGpu;
use super::{pop_scopes, push_scopes, read_mapped, Gpu};
use crate::cpu::tensors::Tensors;
use crate::models::families::cohere_v2::{sub_len, GpuSpec as Spec};
use crate::Options;
use parking_lot::Mutex;

const MAX_PROMPT: usize = 32;
/// Tokens of the first submission after the prompt, and of each one after it.
const FIRST_TOKENS: usize = 24;
const NEXT_TOKENS: usize = 32;
/// Groups of four table rows that one workgroup of the last product scores.
const HEAD_GROUPS: u32 = 4;
/// Words of the decoder's state: position, done, tokens, end, longest, prompt,
/// and twice the rows of the encoder.
// Last two words hold the dictionary flag and current trie node.
const STATE: usize = 10;
const DICT_WORDS: usize = 1 << 20;

/// What `dec_gemv.wgsl` does besides the product.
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
    own: Op,
    cross: Op,
    next: Op,
}

impl Ops {
    /// Single source of truth for Cohere shader sources, access strings, and entry points.
    pub(super) fn shader_specs(
        enc_hd: usize,
        dec_hd: usize,
    ) -> Vec<(&'static str, String, &'static str)> {
        macro_rules! wgsl {
            ($name:literal) => {
                include_str!(concat!("shaders/cohere_v2/", $name, ".wgsl"))
            };
        }
        // With the size of a head as a number, no shader tests for the parts that a
        // smaller one does not have. On DirectX 12 the attentions took 13 and 19 %
        // longer with it in `p`.
        let enc_hd = format!("{enc_hd}u");
        let dec_hd = format!("{dec_hd}u");
        let shared = wgsl!("dec_attn");
        let conv = wgsl!("sub_conv");
        let first = conv
            .replace("fn sub_conv(", "fn sub_conv0(")
            .replace("CHANNELS", "1u")
            .replace("CHANNEL", "0u")
            .replace("ACTIVATION(acc)", "acc / (1.0 + exp(-acc))");
        let later = conv
            .replace("CHANNELS", "p.ch")
            .replace("CHANNEL", "c")
            .replace("ACTIVATION(acc)", "acc");
        vec![
            ("rrrw", first, "sub_conv0"),
            ("rrrw", later, "sub_conv"),
            ("w", wgsl!("silu_mask").to_string(), "silu_mask"),
            (
                "rw",
                include_str!("shaders/encoder/sub_flatten.wgsl").to_string(),
                "sub_flatten",
            ),
            ("wrrw", wgsl!("rmsnorm_res").to_string(), "rmsnorm_res"),
            ("rw", wgsl!("swiglu").to_string(), "swiglu"),
            (
                "wrrr",
                wgsl!("qk_norm_rope").replace("p.hd", &enc_hd),
                "qk_norm_rope",
            ),
            (
                "rw",
                wgsl!("flash_attn").replace("p.hd", &enc_hd),
                "flash_attn",
            ),
            ("rw", wgsl!("glu_mask").to_string(), "glu_mask"),
            (
                "rrrrw",
                wgsl!("dwconv1d_bn_silu").to_string(),
                "dwconv1d_bn_silu",
            ),
            (
                "rrw",
                wgsl!("cross_kv_knorm").replace("p.hd", &dec_hd),
                "cross_kv_knorm",
            ),
            (
                "rrrwr",
                wgsl!("dec_embed_init").to_string(),
                "dec_embed_init",
            ),
            ("rrrrrwr", wgsl!("dec_gemv").to_string(), "dec_gemv"),
            (
                "rrrrwwwr",
                (shared.to_string() + wgsl!("dec_self_attn")).replace("p.hd", &dec_hd),
                "dec_self_attn",
            ),
            (
                "rrrwr",
                (shared.to_string() + wgsl!("dec_cross_attn")).replace("p.hd", &dec_hd),
                "dec_cross_attn",
            ),
            ("rrwwrrw", wgsl!("dec_next").to_string(), "dec_next"),
        ]
    }

    #[cfg(feature = "dxil-gen")]
    pub(super) fn dxil_sources() -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        for enc_hd in [64usize, 96, 128, 160] {
            for dec_hd in [64usize, 128] {
                for (_, src, entry) in Self::shader_specs(enc_hd, dec_hd) {
                    out.push((entry, src));
                }
            }
        }
        out
    }

    fn build(gpu: &WgpuGpu, s: &Spec) -> Result<Self, String> {
        let specs = Self::shader_specs(s.enc_hd, s.dec_hd);
        let refs: Vec<(&str, &str, &'static str)> = specs
            .iter()
            .map(|(access, src, entry)| (*access, src.as_str(), *entry))
            .collect();
        let mut ops = Op::new_many(gpu, &refs)?.into_iter();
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

/// The buffers that grow with a recording.
struct Act {
    /// Frames of features, and rows of the encoder, that there is room for.
    frames: usize,
    rows: usize,
    sub_a: wgpu::Buffer,
    sub_b: wgpu::Buffer,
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
    rope: wgpu::Buffer,
    /// The quantized input of a product, on a GPU that is fast with int8.
    int8: Option<int8_dot::Input>,
}

/// The buffers of the decoder, which have room for the longest text.
struct Decoder {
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

/// The steps of a submission, bound to the buffers of an `Act`.
struct Plan {
    /// For each convolution of the subsampler, over the frames that it gives.
    sub: Vec<Vec<Step>>,
    /// Over all rows of the encoder.
    encoder: Vec<Step>,
    /// Over the rows with audio.
    cross: Vec<Step>,
    embed: Step,
    /// One token.
    token: Vec<Step>,
}

struct State {
    act: Act,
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
    decoder: Decoder,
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
        (frames, rows): (usize, usize),
    ) -> Result<Self, String> {
        let device = gpu.device();
        let floats = |label, values: usize| storage(device, label, 4 * values);
        let (d, q) = (s.enc_d, s.dec_heads * s.dec_hd);
        let (first, rest) = sub_values(s, frames);
        let sub_out = &weights.sub.out;
        let mut quantized = rows * d.max(s.enc_ffn).max(s.dec_d);
        if sub_out.kind() == MatKind::Int8 {
            quantized = quantized.max(rows * sub_out.k() as usize);
        }
        if weights
            .sub
            .stages
            .iter()
            .any(|(_, m)| m.kind() == MatKind::Int8)
        {
            quantized = quantized.max(rest);
        }
        let rope = weights::rope(rows, s.enc_hd, s.enc_rope_theta);
        Ok(Self {
            frames,
            rows,
            sub_a: floats("trit-c2-sub-a", first)?,
            sub_b: floats("trit-c2-sub-b", rest)?,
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
            rope: gpu.upload("trit-c2-rope", bytemuck::cast_slice(&rope))?,
            // Without room for it, the products take floats.
            int8: (int8.then(|| int8_dot::Input::new(device, quantized))).and_then(Result::ok),
        })
    }
}

impl Decoder {
    fn new(gpu: &WgpuGpu, s: &Spec) -> Result<Self, String> {
        let words = |label, count: usize| storage(gpu.device(), label, 4 * count);
        let (q, kv) = (s.dec_heads * s.dec_hd, s.dec_kv_heads * s.dec_hd);
        let halves = (s.dec_layers * kv * s.max_length).div_ceil(2);
        let rope = weights::rope(s.max_length, s.dec_hd, s.dec_rope_theta);
        Ok(Self {
            x: words("trit-c2-dec-x", s.dec_d)?,
            qkv: words("trit-c2-dec-qkv", q + 2 * kv)?,
            query: words("trit-c2-dec-query", q)?,
            att: words("trit-c2-dec-att", q)?,
            ffn: words("trit-c2-dec-ffn", s.dec_ffn)?,
            best: words("trit-c2-dec-best", 2 * head_groups(s) as usize + s.vocab)?,
            keys: words("trit-c2-dec-keys", halves)?,
            values: words("trit-c2-dec-values", halves)?,
            prompt: words("trit-c2-dec-prompt", MAX_PROMPT + DICT_WORDS)?,
            state: words("trit-c2-dec-state", STATE)?,
            tokens: words("trit-c2-dec-tokens", s.max_length)?,
            rope: gpu.upload("trit-c2-dec-rope", bytemuck::cast_slice(&rope))?,
        })
    }
}

fn head_groups(s: &Spec) -> u32 {
    (s.vocab as u32).div_ceil(4 * HEAD_GROUPS)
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
    pub(crate) fn supports_dictionary(&self, words: usize) -> bool {
        // DX12 produced different token winners on repeated Nano clips with
        // logit bias. Keep its regular decoder for calls without terms.
        !self.gpu.is_dx12() && words <= DICT_WORDS
    }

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
                on_workers: false,
            },
        )?;
        let sub = weights.sub.stages.iter().map(|(_, mat)| mat);
        let cross = weights.decoder.iter().map(|b| &b.cross_kv);
        let int8 = (weights.encoder.iter().flat_map(products))
            .chain(sub.chain([&weights.sub.out, &weights.project]))
            .chain(cross)
            .any(|mat| mat.kind() == MatKind::Int8);
        let int8 = int8.then(|| gpu.int8_dot_ops()).flatten();
        // The weights leave the host before the buffers of a call are made.
        gpu.flush_uploads();
        gpu.queue().submit([]);
        gpu.instance().poll_all(true);

        let decoder = Decoder::new(gpu, &spec)?;
        let slots = Slot::Blocks as usize
            + 3 * weights.sub.stages.len()
            + 8 * weights.encoder.len()
            + 10 * weights.decoder.len();
        let mut params = Params::new(gpu, slots)?;
        let act = Act::new(gpu, &spec, &weights, int8.is_some(), (2048, 256))?;
        let parts = (gpu, &ops, int8, &spec, &weights);
        let plan = Plan::new(parts, &act, &decoder, &mut params)?;
        let readback = readback(gpu.device(), 4 * (STATE + spec.max_length) as u64);
        Ok(Self {
            gpu,
            spec,
            ops,
            int8,
            weights,
            decoder,
            state: Mutex::new(State {
                act,
                plan,
                params,
                readback,
            }),
        })
    }

    /// Makes room for `frames` frames of features and `rows` rows of the encoder.
    fn grow(&self, state: &mut State, frames: usize, rows: usize) -> Result<(), String> {
        let (had, new) = ((state.act.frames, state.act.rows), (frames, rows));
        if new.0 <= had.0 && new.1 <= had.1 {
            return Ok(());
        }
        let room = |new: usize, had: usize| had.max(new.next_power_of_two());
        let room = (room(new.0, had.0), room(new.1, had.1));
        let int8 = self.int8.is_some();
        let act = Act::new(self.gpu, &self.spec, &self.weights, int8, room)?;
        let parts = (self.gpu, &self.ops, self.int8, &self.spec, &self.weights);
        state.plan = Plan::new(parts, &act, &self.decoder, &mut state.params)?;
        state.act = act;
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
            product(&w.sub.out, b, &act.stream, Slot::SubOut as usize, 1)?,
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
            let rope = [&act.qkv, &b.attn_q_norm, &b.attn_k_norm, &act.rope];
            let depthwise = [
                &act.gated,
                &b.conv_dw_taps,
                &b.conv_bn_scale,
                &b.conv_bn_shift,
                &act.att,
            ];
            encoder.extend([
                norm(&b.norm_ff1, first),
                product(&b.ff1_gate_up, &act.norm, &act.wide, slot, 1)?,
                swiglu(),
                product(&b.ff1_down, &act.qkv, &act.branch, slot + 1, 1)?,
                norm(&b.norm_attn, Slot::NormHalf),
                product(&b.attn_qkv, &act.norm, &act.qkv, slot + 2, 1)?,
                run(
                    &ops.rope,
                    &rope,
                    Slot::Rope as usize,
                    Groups::Times(1, heads),
                ),
                run(
                    &ops.attention,
                    &[&act.qkv, &act.att],
                    Slot::Attention as usize,
                    Groups::Rows(8, heads),
                ),
                product(&b.attn_out, &act.att, &act.branch, slot + 3, 1)?,
                norm(&b.norm_conv, Slot::NormWhole),
                product(&b.conv_pw1, &act.norm, &act.wide, slot + 4, 1)?,
                run(
                    &ops.glu,
                    &[&act.wide, &act.gated],
                    Slot::Glu as usize,
                    Groups::Values(d),
                ),
                run(
                    &ops.depthwise,
                    &depthwise,
                    Slot::Depthwise as usize,
                    Groups::Across(d.div_ceil(256)),
                ),
                product(&b.conv_pw2, &act.att, &act.branch, slot + 5, 1)?,
                norm(&b.norm_ff2, Slot::NormWhole),
                product(&b.ff2_gate_up, &act.norm, &act.wide, slot + 6, 1)?,
                swiglu(),
                product(&b.ff2_down, &act.qkv, &act.branch, slot + 7, 1)?,
            ]);
        }

        let mut cross = vec![
            norm(&w.encoder_norm, Slot::NormLast),
            product(&w.project, &act.norm, &act.out, Slot::Project as usize, 1)?,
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
                Step::Product(wide, 1),
                run(
                    &ops.cross_kv,
                    &[&act.cross_wide, &b.cross_k_norm, &act.cross_kv],
                    slot + 1,
                    Groups::Times(1, s.dec_heads as u32),
                ),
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

    /// The steps of one token, and the one that embeds the first.
    fn token(
        (gpu, ops, _, s, w): Parts<'_>,
        act: &Act,
        dec: &Decoder,
        params: &mut Params,
    ) -> (Vec<Step>, Step) {
        let none = gpu.dummy();
        let (heads, hd, eps) = (s.dec_heads as u32, s.dec_hd as u32, s.dec_rms_eps.to_bits());
        let kv_heads = s.dec_kv_heads as u32;
        let at = params.buffer.clone();
        // `y = x * mat`, of the values of `x` after `norm`.
        let mut gemv = |x, norm: Option<&wgpu::Buffer>, mat: &DecoderMat, y, more: u32, slot| {
            let norm_flag = norm.map_or(0, |_| flag::NORM);
            let head = more & flag::ARGMAX == flag::ARGMAX;
            let turns = if head { HEAD_GROUPS } else { 1 };
            // Of the gate and the values it opens, one row for each pair.
            let gated = more & flag::ARGMAX == flag::SWIGLU;
            let rows = if gated { mat.n / 2 } else { mat.n };
            let flags = norm_flag | mat.flags() | more;
            params.set(slot, [rows, mat.k, flags, turns, eps, 0, 0, 0]);
            let buffers = [
                x,
                norm.unwrap_or(none),
                &mat.weight,
                mat.scales.as_ref().unwrap_or(none),
                mat.bias.as_ref().unwrap_or(none),
                y,
                &dec.state,
            ];
            let groups = Groups::Fixed(rows.div_ceil(4 * turns), 1);
            ops.gemv.step(gpu, buffers, (&at, slot), groups)
        };
        let mut steps = Vec::new();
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
            steps.extend([
                gemv(
                    &dec.x,
                    Some(&b.norm_self),
                    &b.self_qkv,
                    &dec.qkv,
                    0,
                    slot + 2,
                ),
                ops.own.step(gpu, own, (&at, slot + 3), across),
                gemv(&dec.att, None, &b.self_out, &dec.x, flag::ADD, slot + 4),
                gemv(
                    &dec.x,
                    Some(&b.norm_cross),
                    &b.cross_q,
                    &dec.query,
                    0,
                    slot + 5,
                ),
                ops.cross.step(gpu, cross, (&at, slot + 6), across),
                gemv(&dec.att, None, &b.cross_out, &dec.x, flag::ADD, slot + 7),
                gemv(
                    &dec.x,
                    Some(&b.norm_ff),
                    &b.ff_gate_up,
                    &dec.ffn,
                    flag::SWIGLU,
                    slot + 8,
                ),
                gemv(&dec.ffn, None, &b.ff_down, &dec.x, flag::ADD, slot + 9),
            ]);
        }
        let head = flag::ARGMAX | flag::SKIP_PROMPT;
        let last = Some(&w.decoder_norm);
        steps.push(gemv(
            &dec.x,
            last,
            &w.embed,
            &dec.best,
            head,
            Slot::Head as usize,
        ));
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
        steps.push(ops.next.step(gpu, next, (&at, slot), Groups::Fixed(1, 1)));
        let embed = [table.0, table.1, &dec.prompt, &dec.x, &dec.state];
        let width = s.dec_d as u32;
        let groups = Groups::Fixed(width.div_ceil(256), 1);
        let slot = Slot::Embed as usize;
        let embed = ops.embed.step(gpu, embed, (&at, slot), groups);

        let q8 = u32::from(w.embed.scales.is_some());
        params.set(Slot::Embed as usize, [width, q8, 0, 0]);
        params.set(
            Slot::Next as usize,
            [head_groups(s), width, q8, s.vocab as u32],
        );
        let (most, q, kv) = (s.max_length as u32, heads * hd, kv_heads * hd);
        for l in 0..w.decoder.len() {
            let slot = decoder_slot(w, l);
            let l = l as u32;
            params.set(slot + 3, [l, heads, kv_heads, hd, most, q, kv, eps]);
            params.set(slot + 6, [l, heads, hd, eps]);
        }
        (steps, embed)
    }
}

/// The lengths of one recording: frames of features and rows of the encoder,
/// all of them and those with audio.
#[derive(Clone, Copy)]
struct Clip {
    frames: usize,
    frames_heard: usize,
    rows: u32,
    heard: u32,
}

impl CohereV2Wgpu {
    /// The constants for `clip`.
    fn set_clip(&self, params: &mut Params, clip: Clip) {
        let (s, w) = (&self.spec, &self.weights);
        let ch = w.sub.channels as u32;
        let mat = |rows: u32, mat: &Mat| [rows, mat.n(), mat.k(), mat.flags()];
        let (mut h, mut width, mut heard) = (clip.frames, s.mels, clip.frames_heard);
        for i in 0..s.sub_stages {
            let next = (sub_len(h), sub_len(width), sub_len(heard));
            let words = [h, width, ch as usize, next.0, next.2, next.1, 0, 0];
            let first = Slot::Blocks as usize + 3 * i.saturating_sub(1);
            let slot = if i == 0 { Slot::Conv0 as usize } else { first };
            params.set(slot, words.map(|word| word as u32));
            (h, width, heard) = next;
            if i > 0 {
                let line = width as u32;
                let rows = h as u32 * line;
                params.set(slot + 1, mat(rows, &w.sub.stages[i - 1].1));
                params.set(slot + 2, [rows * ch, heard as u32 * line * ch, 0, 0]);
            }
        }
        params.set(Slot::Flatten as usize, [h as u32, width as u32, ch, 0]);
        params.set(Slot::SubOut as usize, mat(clip.rows, &w.sub.out));

        let (rows, heard) = (clip.rows, clip.heard);
        let (d, heads, hd) = (s.enc_d as u32, s.enc_heads as u32, s.enc_hd as u32);
        let eps = s.enc_rms_eps.to_bits();
        // The norm of a step also adds the branch before it, times this.
        let mut norm = |slot: Slot, rows, add: f32| {
            params.set(slot as usize, [rows, d, eps, add.to_bits()]);
        };
        norm(Slot::NormFirst, rows, 0.0);
        norm(Slot::NormHalf, rows, s.ffn_scale);
        norm(Slot::NormWhole, rows, 1.0);
        let last = if w.encoder.is_empty() {
            0.0
        } else {
            s.ffn_scale
        };
        norm(Slot::NormLast, heard, last);
        let scale = (1.0 / (s.enc_hd as f32).sqrt()).to_bits();
        let taps = s.conv_kernel as u32;
        params.set(Slot::SwiGlu as usize, [rows, s.enc_ffn as u32, 0, 0]);
        params.set(Slot::Rope as usize, [rows, heard, d, heads, hd, eps, 0, 0]);
        let attention = [rows, heard, d, heads, hd, scale, 0, 0];
        params.set(Slot::Attention as usize, attention);
        params.set(Slot::Glu as usize, [rows, heard, d, 0]);
        let depthwise = [rows, heard, d, taps, (taps - 1) / 2, 0, 0, 0];
        params.set(Slot::Depthwise as usize, depthwise);
        for (l, block) in w.encoder.iter().enumerate() {
            for (i, product) in products(block).into_iter().enumerate() {
                params.set(encoder_slot(w, l) + i, mat(rows, product));
            }
        }
        params.set(Slot::Project as usize, mat(heard, &w.project));
        let (heads, hd, eps) = (s.dec_heads as u32, s.dec_hd as u32, s.dec_rms_eps.to_bits());
        for (l, block) in w.decoder.iter().enumerate() {
            let slot = decoder_slot(w, l);
            params.set(slot, mat(heard, &block.cross_kv));
            params.set(slot + 1, [heard, heard, l as u32, heads, hd, eps, 0, 0]);
        }
    }

    /// The tokens so far, when the decoder has ended.
    fn read(&self, state: &mut State) -> Result<Option<Vec<usize>>, String> {
        let most = self.spec.max_length;
        let bytes = 4 * (STATE + most) as u64;
        let out = read_mapped(&state.readback, bytes, "Cohere's tokens", |view| {
            let words: &[u32] = bytemuck::try_cast_slice(view).map_err(|e| e.to_string())?;
            let tokens = words[STATE..].iter().take(words[2] as usize);
            Ok((words[1] != 0).then(|| tokens.map(|&token| token as usize).collect()))
        });
        if out.is_err() {
            // The map of the buffer can still be pending, and a second one fails.
            state.readback = readback(self.gpu.device(), bytes);
        }
        out
    }

    /// The tokens for `frames` rows of features, of which `heard` have audio.
    pub(crate) fn decode_features(
        &self,
        features: &[f32],
        frames: usize,
        frames_heard: usize,
        prompt: &[usize],
        options: &Options,
        dictionary: Option<&std::sync::Arc<[u32]>>,
    ) -> Result<Vec<usize>, String> {
        if options.cancelled() {
            return Ok(Vec::new());
        }
        let s = &self.spec;
        let room = MAX_PROMPT.min(s.max_length);
        if prompt.is_empty() || prompt.len() > room || prompt.iter().any(|t| *t >= s.vocab) {
            return Err("this prompt does not fit the decoder on the GPU".into());
        }
        if features.len() != frames * s.mels {
            return Err("the features are not whole frames".into());
        }
        let rows = |frames| (0..s.sub_stages).fold(frames, |n, _| sub_len(n));
        let (rows, heard) = (rows(frames), rows(frames_heard));
        if rows == 0 || heard == 0 {
            return Ok(Vec::new());
        }
        let (device, queue) = (self.gpu.device(), self.gpu.queue());
        let most = device.limits().max_compute_workgroups_per_dimension as usize;
        let first = sub_len(frames) * sub_len(s.mels).div_ceil(4);
        let widest = (rows * s.enc_ffn).div_ceil(256);
        if [rows, first, widest, head_groups(s) as usize]
            .iter()
            .any(|groups| *groups > most)
        {
            return Err("the recording is too long for one pass on this GPU".into());
        }

        let state = &mut *self.state.lock();
        self.grow(state, frames, rows)?;
        let (rows, heard) = (rows as u32, heard as u32);
        self.set_clip(
            &mut state.params,
            Clip {
                frames,
                frames_heard,
                rows,
                heard,
            },
        );
        state.params.write(queue);
        let mut tokens = [0u32; MAX_PROMPT];
        for (word, token) in tokens.iter_mut().zip(prompt) {
            *word = *token as u32;
        }
        let (eos, longest, asked) = (s.eos as u32, s.max_length as u32, prompt.len() as u32);
        let start: [u32; STATE] = [
            0,
            0,
            0,
            eos,
            longest,
            asked,
            heard,
            heard,
            u32::from(dictionary.is_some()),
            0,
        ];
        let dec = &self.decoder;
        queue.write_buffer(&state.act.sub_b, 0, bytemuck::cast_slice(features));
        queue.write_buffer(&dec.prompt, 0, bytemuck::cast_slice(&tokens));
        if let Some(words) = dictionary {
            queue.write_buffer(
                &dec.prompt,
                (4 * MAX_PROMPT) as u64,
                bytemuck::cast_slice(words.as_ref()),
            );
        }
        queue.write_buffer(&dec.state, 0, bytemuck::cast_slice(&start));

        let all = s.max_length + prompt.len() + 2;
        let mut done = 0;
        while done < all {
            if options.cancelled() {
                return Ok(Vec::new());
            }
            let count = match done {
                0 => (prompt.len() + FIRST_TOKENS).min(s.max_length + 1),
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
                    let mut h = frames;
                    for steps in &plan.sub {
                        h = sub_len(h);
                        ops::run(steps, pass, h as u32, &mut marks);
                    }
                    ops::run(&plan.encoder, pass, rows, &mut marks);
                    ops::run(&plan.cross, pass, heard, &mut marks);
                    ops::run(std::slice::from_ref(&plan.embed), pass, 1, &mut marks);
                }
                for _ in 0..count {
                    ops::run(&plan.token, pass, 1, &mut marks);
                }
                marks.at(pass, "end");
            }
            let (head, texts) = (4 * STATE as u64, 4 * s.max_length as u64);
            encoder.copy_buffer_to_buffer(&dec.state, 0, &state.readback, 0, head);
            encoder.copy_buffer_to_buffer(&dec.tokens, 0, &state.readback, head, texts);
            let names = marks.into_names();
            stamps.submit(device, queue, encoder, &names);
            let tokens = self.read(state)?;
            pop_scopes(scopes)?;
            done += count;
            if let Some(tokens) = tokens {
                return Ok(if options.cancelled() {
                    Vec::new()
                } else {
                    tokens
                });
            }
        }
        Err("Cohere's decoder did not end".into())
    }
}
