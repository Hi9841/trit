//! Whisper's decoder on CUDA. One cooperative kernel (`wd_step_*`) runs a step
//! for the rows of 1 to 16 windows, where a row is a beam or a token of a prompt.
//! `program` writes the step as a list of parts, which the kernel goes through.
//!
//! The encoder writes the cross-attention keys of a window straight into its
//! buffer. A step writes the keys and values of a row into the place of its beam
//! and never moves them: each row brings a table with the place of every token
//! before it.

use super::{CudaBuf, CudaEvent, CudaGpu, CudaKind, CudaStream, PinnedBuf};
use crate::cpu::buf::Buf;
use crate::cpu::tensors::f32_to_f16;
use crate::gpu::encoder::Mat;
use crate::gpu::host::{HostMat, Values};
use crate::models::parts::beam::StepOut;
use crate::models::parts::silence::Counts;
use parking_lot::Mutex;
use std::ffi::c_void;
use std::sync::Arc;

const HEAD_DIM: usize = 64;
/// The most beams of a window, and tokens of its prompt in one step.
pub(crate) const MAX_BEAMS: usize = 8;
const MAX_WINDOWS: usize = 16;
const MAX_ROWS: usize = 80;
/// The most tokens that a step can offer for a beam.
const MAX_OFFERED: usize = MAX_BEAMS + 1;
/// Tokens in one piece of a cache. A window takes the pieces that it needs.
const PIECE: usize = 64;
/// The most shares of the positions of a window for the cross-attention.
const MAX_SPLITS: usize = 16;
const THREADS: u32 = 512;

/// The flags of `WdShape`.
const BIAS: i32 = 1;
const INT8: i32 = 2;
const F16_SCALES: i32 = 4;

/// Bytes of the arguments at the start of the control buffer, and of the two counters
/// of the barrier behind them. Each step sends the counters as zeros.
const ARGS: usize = 224;
const BARS: usize = 256;
/// Shared memory before the pool: `WD_SM_POOL` in `kernels.cu`.
const FIXED: usize = 720 + ARGS + MAX_ROWS * 16 + MAX_WINDOWS * 96 + MATS * 64;
/// The matrices of a layer, and the token table.
const MATS: usize = 7;
const TABLE: usize = 6;
/// A product without a norm before it.
const NO_NORM: u8 = u8::MAX;

macro_rules! shared_with_the_kernel {
    ($($(#[$doc:meta])* struct $name:ident: $size:literal { $($(#[$about:meta])* $field:ident: $ty:ty,)* })*) => {$(
        $(#[$doc])*
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct $name { $($(#[$about])* $field: $ty,)* }
        const _: () = assert!(size_of::<$name>() == $size);
    )*};
}

shared_with_the_kernel! {
    struct WdMat: 24 {
        weights: u64,
        scales: u64,
        bias: u64,
    }
    struct WdLayer: 208 {
        /// `self_qkv`, `self_out`, `cross_q`, `cross_out`, `fc1`, `fc2`.
        mats: [WdMat; 6],
        /// Weight and bias, before the self-attention, the cross-attention, and the
        /// feed-forward part.
        norms: [u64; 6],
        eps: [f32; 4],
    }
    /// What is the same for a matrix in all layers.
    struct WdShape: 64 {
        n: i32,
        bytes: i32,
        input_scales: i32,
        flags: i32,
        gshift: i32,
        lanes: i32,
        lanes_log2: i32,
        units: i32,
        scale_shift: i32,
        scale_row: i32,
        slots: i32,
        _pad: [i32; 5],
    }
    struct WdPart: 8 {
        kind: u8,
        layer: u8,
        mat: u8,
        norm: u8,
        to: u8,
        from_wide: u8,
        next: u16,
    }
    struct WdRow: 16 {
        token: u32,
        pos: u32,
        window: u32,
        place: u32,
    }
    struct WdWindow: 96 {
        cross: u64,
        cache: [u64; 7],
        places: i32,
        positions: i32,
        first_row: i32,
        rows: i32,
        bias_first: i32,
        bias_end: i32,
        bias_log2: f32,
        _pad: i32,
    }
    struct WdArgs: 224 {
        layers: u64,
        shapes: u64,
        program: u64,
        positions: u64,
        rows: u64,
        windows: u64,
        before: u64,
        x: u64,
        q: u64,
        heads_out: u64,
        wide: u64,
        xq: u64,
        xs: u64,
        shares: u64,
        logits: u64,
        blocked: u64,
        found: u64,
        best: u64,
        bars: u64,
        m: i32,
        w: i32,
        parts: i32,
        n_layers: i32,
        d: i32,
        heads: i32,
        vocab: i32,
        max_tokens: i32,
        splits: i32,
        k: i32,
        /// The places of the program and the layers in shared memory.
        sm_program: i32,
        sm_layers: i32,
        _pad: [i32; 6],
    }
    /// The best tokens of a row, and the parts of the logarithm of its softmax.
    struct WdBeamRec: 136 {
        max: f32,
        log_sum: f32,
        values: [f32; 16],
        tokens: [u32; 16],
    }
}

/// The tokens of a prompt for a window that has begun, after those in `history`.
pub(crate) struct CudaPromptReq<'a> {
    pub batch_slot: usize,
    pub gen: u64,
    /// Where the window keeps these tokens.
    pub place: u32,
    /// The place of each token before them.
    pub history: &'a [u8],
    pub tokens: &'a [usize],
    /// The logits after the first token too, and not only after the last.
    pub both: bool,
}

/// The next token of each beam of a window. Beam `i` goes to place `i`.
pub(crate) struct CudaStepReq<'a> {
    pub batch_slot: usize,
    pub gen: u64,
    pub histories: &'a [&'a [u8]],
    pub tokens: &'a [usize],
    pub offered: usize,
}

/// Dimensions of the decoder.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cfg {
    pub d: u32,
    pub heads: u32,
    pub ffn: u32,
    pub vocab: u32,
    pub positions: u32,
    pub max_tokens: u32,
}

/// The weights of one layer.
pub(crate) struct LayerUpload<'a> {
    /// Before the self-attention, the cross-attention, and the feed-forward part.
    pub norms: [(&'a [f32], &'a [f32], f32); 3],
    /// `self_qkv`, `self_out`, `cross_q`, `cross_out`, `fc1`, `fc2`.
    pub mats: [Mat; 6],
}

/// What the encoder has started: the positions of the window, and the event of its end.
pub(crate) type Encoded = (u32, Option<*mut c_void>);

#[derive(Default)]
struct Window {
    gen: u64,
    /// `[layers, positions, 2 * d]` f16.
    cross: Option<CudaBuf>,
    positions: u32,
    counts: Option<Counts>,
    /// Each `[PIECE, places, layers, heads, 2, HEAD_DIM]` f16.
    cache: Vec<CudaBuf>,
    places: usize,
}

#[cfg(test)]
impl Window {
    fn bytes(&self) -> usize {
        self.cross
            .iter()
            .chain(&self.cache)
            .map(CudaBuf::bytes)
            .sum()
    }
}

/// Buffers for up to `rows` rows.
struct Scratch {
    rows: usize,
    x: CudaBuf,
    q: CudaBuf,
    heads_out: CudaBuf,
    wide: CudaBuf,
    xq: CudaBuf,
    xs: CudaBuf,
    shares: CudaBuf,
    logits: CudaBuf,
    found: CudaBuf,
    best: CudaBuf,
    host_logits: PinnedBuf,
    host_best: PinnedBuf,
}

struct Work {
    stream: CudaStream,
    wait_ev: CudaEvent,
    windows: Vec<Window>,
    last_gen: u64,
    /// The slot whose keys the encoder may still write, and the event of its end.
    encoding: Option<(usize, *mut c_void)>,
    /// A bit for each token that no step offers.
    blocked: Option<CudaBuf>,
    scratch: Scratch,
    control: CudaBuf,
    host_control: PinnedBuf,
    #[cfg(test)]
    fail_next: bool,
}

/// The parts of a step, with the bits that `kernels.cu` has for them.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Product = 1,
    Norm = 2,
    Input = 4,
    SelfAttention = 8,
    CrossAttention = 16,
    Join = 32,
    Best = 64,
}

/// Where the values of a product go.
#[derive(Clone, Copy)]
enum To {
    Qkv,
    X,
    Q,
    Wide,
    Logits,
    Found,
}

/// What a step gives for its rows.
#[derive(Clone, Copy, PartialEq)]
enum Give {
    /// Only the caches grow: the middle of a long prompt.
    Nothing,
    Logits,
    Best,
}
const GIVE: [Give; 3] = [Give::Nothing, Give::Logits, Give::Best];

/// The step of a decoder with `layers` layers. The final norm and the token table are one more.
fn program(layers: usize, shapes: &[WdShape; MATS], give: Give) -> Vec<WdPart> {
    use {Kind::*, To::*};
    let mut parts: Vec<WdPart> = Vec::new();
    let mut add = |kind: Kind, layer: usize, mat: usize, norm: Option<usize>, to: To| {
        let part = |kind: Kind| WdPart {
            kind: kind as u8,
            layer: layer as u8,
            mat: mat as u8,
            norm: norm.map_or(NO_NORM, |norm| norm as u8),
            to: to as u8,
            from_wide: u8::from(mat == 5),
            next: u16::MAX,
        };
        // The input of a matrix is a norm of x, or what the attention or `fc1` has written.
        // The attention writes int8 in groups of 32 itself.
        let shape = &shapes[mat];
        if kind == Product && norm.is_some() {
            parts.push(part(Norm));
        } else if kind == Product && shape.flags & INT8 != 0 && (mat == 5 || shape.gshift != 5) {
            parts.push(part(Input));
        }
        parts.push(part(kind));
    };
    for l in 0..layers {
        add(Product, l, 0, Some(0), Qkv);
        add(SelfAttention, l, 1, None, X);
        add(Product, l, 1, None, X);
        add(Product, l, 2, Some(1), Q);
        add(CrossAttention, l, 3, None, X);
        add(Join, l, 3, None, X);
        add(Product, l, 3, None, X);
        add(Product, l, 4, Some(2), Wide);
        add(Product, l, 5, None, X);
    }
    match give {
        Give::Nothing => {}
        Give::Logits => add(Product, layers, TABLE, Some(0), Logits),
        Give::Best => {
            add(Product, layers, TABLE, Some(0), Found);
            add(Best, layers, TABLE, Some(0), Found);
        }
    }
    // The weights of a product come during the parts before it.
    let mut next = u16::MAX;
    for (i, part) in parts.iter_mut().enumerate().rev() {
        part.next = next;
        if part.kind == Product as u8 {
            next = i as u16;
        }
    }
    parts
}

/// The sizes of a kernel, as `WdSizes` in `kernels.cu` has them.
struct Sizes {
    /// Rows in one pass of a product.
    pass: usize,
    /// Shared memory for the input of a product and for the attention.
    pool: usize,
    /// Bytes of each of the two slots through which the weights come.
    slot: usize,
}
const ONE: Sizes = Sizes {
    pass: 1,
    pool: 17_408,
    slot: 27_648,
};
const FIVE: Sizes = Sizes {
    pass: 5,
    pool: 28_800,
    slot: 27_648,
};
const MANY: Sizes = Sizes {
    pass: 8,
    pool: 46_080,
    slot: 18_432,
};
const FIVE_HALF: Sizes = Sizes {
    pass: 5,
    pool: 51_200,
    slot: 9_216,
};
const MANY_HALF: Sizes = Sizes {
    pass: 4,
    pool: 40_960,
    slot: 18_432,
};

/// A kernel for a step.
struct Step {
    func: *mut c_void,
    /// Its shared memory, and the places of the program and the layers there.
    bytes: u32,
    program: i32,
    layers: i32,
    /// `[MATS]` of `WdShape`.
    shapes: u64,
}

pub(crate) struct WhisperCudaDecoder {
    gpu: &'static CudaGpu,
    cfg: Cfg,
    n_layers: usize,
    /// For one row, for up to 5 beams of one window, and for any rows.
    steps: [Step; 3],
    /// Where the program for each of `GIVE` is, and its parts.
    programs: [(u64, usize); 3],
    /// `n_layers + 1` of them.
    layers: u64,
    positions: u64,
    _weights: Vec<Arc<CudaBuf>>,
    work: Mutex<Work>,
}

// SAFETY: the kernels in `steps` belong to the module of `gpu`, which lives as long as the process.
unsafe impl Send for WhisperCudaDecoder {}
// SAFETY: all that changes is behind the lock of `work`.
unsafe impl Sync for WhisperCudaDecoder {}

/// A row of the next step, and the places of the tokens before it.
struct Row<'a> {
    token: usize,
    place: u32,
    history: &'a [u8],
    /// Tokens of the same prompt in this step before it, in the same place.
    earlier: usize,
}

impl Cfg {
    pub(crate) fn check(&self, n_layers: usize) -> Result<(), String> {
        let sizes = [
            self.d,
            self.heads,
            self.ffn,
            self.vocab,
            self.positions,
            self.max_tokens,
        ];
        // The kernel counts in i32: rows times the widest layer, and the token table.
        let widest = u64::from(self.ffn.max(3 * self.d.min(4096))) * MAX_ROWS as u64;
        let fits = sizes.iter().all(|&size| size > 0 && size < 1 << 24) && widest < 1 << 31;
        if n_layers == 0
            || !fits
            || self.d as usize != self.heads as usize * HEAD_DIM
            || self.d > 2048
            || !self.ffn.is_multiple_of(32)
            || self.max_tokens as usize > 7 * PIECE
        {
            return Err(format!(
                "this decoder of Whisper does not run on CUDA: {self:?}"
            ));
        }
        Ok(())
    }

    /// Bytes of one piece of the cache of a window.
    fn piece(&self, n_layers: usize, places: usize) -> usize {
        PIECE * places * n_layers * self.heads as usize * 2 * HEAD_DIM * 2
    }

    fn cross(&self, n_layers: usize) -> usize {
        n_layers * self.positions as usize * 2 * self.d as usize * 2
    }
}

impl Scratch {
    fn new(gpu: &CudaGpu, cfg: Cfg, rows: usize) -> Result<Self, String> {
        let (d, ffn, vocab) = (cfg.d as usize, cfg.ffn as usize, cfg.vocab as usize);
        let rec = size_of::<WdBeamRec>();
        let wide = d.max(ffn);
        Ok(Self {
            rows,
            x: gpu.alloc_dev(rows * d * 4)?,
            q: gpu.alloc_dev(rows * d * 2)?,
            heads_out: gpu.alloc_dev(rows * d * 2)?,
            wide: gpu.alloc_dev(rows * ffn * 2)?,
            // Also the rows of a layer norm as f16.
            xq: gpu.alloc_dev(rows * wide.max(2 * d))?,
            xs: gpu.alloc_dev(rows * wide / 8)?,
            shares: gpu.alloc_dev(rows * cfg.heads as usize * MAX_SPLITS * 68 * 4)?,
            logits: gpu.alloc_dev(rows * vocab * 4)?,
            found: gpu.alloc_dev(rows * gpu.sm_count() as usize * rec)?,
            best: gpu.alloc_dev(rows * rec)?,
            host_logits: gpu.alloc_pinned(rows * vocab * 4)?,
            host_best: gpu.alloc_pinned(rows * rec)?,
        })
    }
}

/// The type of the weights of a matrix.
#[derive(Clone, Copy, Default, PartialEq)]
struct Form {
    flags: i32,
    /// Of the groups of the input: 32 or 128 values have one scale.
    gshift: i32,
}

/// A matrix `n` x `k` of this form for a kernel with slots of `slot` bytes on `blocks` blocks.
fn shape(form: Form, mat: usize, n: u32, k: u32, slot: usize, blocks: u32) -> WdShape {
    let int8 = form.flags & INT8 != 0;
    // Half a warp has a row of int8 weights, or two warps when there are too few rows for all
    // half warps. A warp has a row of f16 weights.
    let lanes: u32 = match int8 {
        false => 32,
        true if n <= 8 * blocks && k >= 768 && mat != TABLE => 64,
        true => 16,
    };
    let units = THREADS / lanes;
    let bytes = if int8 { k } else { 2 * k };
    let chunk = match lanes {
        16 => slot / 36,
        64 => slot / 9,
        _ => slot / 16 / 512 * 512,
    };
    let half = form.flags & F16_SCALES != 0;
    WdShape {
        n: n as i32,
        bytes: bytes as i32,
        input_scales: if int8 {
            (k >> form.gshift) as i32 * 4
        } else {
            0
        },
        flags: form.flags,
        gshift: form.gshift,
        lanes: lanes as i32,
        lanes_log2: lanes.ilog2() as i32,
        units: units as i32,
        scale_shift: if half { 4 } else { 3 },
        scale_row: scale_row(k as usize, if half { 2 } else { 4 }) as i32,
        slots: (bytes.div_ceil(chunk as u32) * n.div_ceil(blocks * units)) as i32,
        _pad: [0; 5],
    }
}

/// Bytes of the scales of a row with `k` columns: one of `bytes` for each 32.
fn scale_row(k: usize, bytes: usize) -> usize {
    (k / 32 * bytes).next_multiple_of(16)
}

/// Weights on their way to the GPU.
struct Weights {
    gpu: &'static CudaGpu,
    kept: Vec<Arc<CudaBuf>>,
}

impl Weights {
    fn put(&mut self, bytes: &[u8]) -> Result<u64, String> {
        let buf = self.gpu.upload_weight_bytes(bytes)?;
        Ok(self.keep(&buf))
    }

    fn keep(&mut self, buf: &Arc<CudaBuf>) -> u64 {
        self.kept.push(Arc::clone(buf));
        buf.ptr()
    }

    fn norm(&mut self, (w, b, _): (&[f32], &[f32], f32), d: u32) -> Result<[u64; 2], String> {
        if w.len() != d as usize || b.len() != d as usize {
            return Err("a layer norm of Whisper's decoder has another size".into());
        }
        Ok([
            self.put(bytemuck::cast_slice(w))?,
            self.put(bytemuck::cast_slice(b))?,
        ])
    }

    fn table(&mut self, table: &HostMat) -> Result<(WdMat, Form), String> {
        let (weights, scales, form) = match &table.values {
            Values::F16(bits) => (self.put(bytemuck::cast_slice(bits))?, 0, Form::default()),
            Values::Int8 {
                group: group @ (32 | 128),
                codes,
                scales,
            } => {
                let row = scale_row(table.k, 2) / 2;
                let mut rows = vec![0u16; table.n * row];
                for (to, from) in rows
                    .chunks_exact_mut(row)
                    .zip(scales.chunks(table.k / group))
                {
                    for (i, to) in to[..table.k / 32].iter_mut().enumerate() {
                        *to = f32_to_f16(from[i * 32 / group]);
                    }
                }
                let codes = self.put(bytemuck::cast_slice(codes))?;
                let scales = self.put(bytemuck::cast_slice(&rows))?;
                let gshift = group.ilog2() as i32;
                let flags = INT8 | F16_SCALES;
                (codes, scales, Form { flags, gshift })
            }
            _ => return Err("no kernel for the weights of the token table".into()),
        };
        let bias = 0;
        Ok((
            WdMat {
                weights,
                scales,
                bias,
            },
            form,
        ))
    }

    /// A matrix whose scales the kernel reads row by row: the encoder's products
    /// have them column by column. `mat` has to live until `stream` is done.
    fn mat(
        &mut self,
        mat: &Mat,
        n: u32,
        k: u32,
        stream: *mut c_void,
    ) -> Result<(WdMat, Form), String> {
        let layer = mat.as_cuda()?;
        if (layer.n, layer.k) != (n, k) {
            return Err(format!(
                "a matrix of Whisper's decoder is {}x{} and not {n}x{k}",
                layer.n, layer.k
            ));
        }
        let mut out = <WdMat as bytemuck::Zeroable>::zeroed();
        let mut form = Form::default();
        if let Some(bias) = &layer.bias {
            out.bias = self.keep(bias);
            form.flags |= BIAS;
        }
        match &layer.kind {
            CudaKind::F16(w) => out.weights = self.keep(w),
            CudaKind::Int8 {
                codes,
                scales,
                group_shift: shift @ (5 | 7),
            } if k.is_multiple_of(1 << shift) => {
                let half = *shift == 5;
                let row = scale_row(k as usize, if half { 2 } else { 4 });
                let to = Arc::new(self.gpu.alloc_weight(n as usize * row)?);
                launch_cuda!(
                    self.gpu,
                    self.gpu.fns().wd_row_scales,
                    ((n * (k / 32)).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    stream,
                    src = scales.ptr(),
                    dst = to.ptr(),
                    n = n as i32,
                    k = k as i32,
                    g = *shift as i32,
                )?;
                out.weights = self.keep(codes);
                out.scales = self.keep(&to);
                form.flags |= INT8 | if half { F16_SCALES } else { 0 };
                form.gshift = *shift as i32;
            }
            _ => return Err("no kernel for the weights of Whisper's decoder".into()),
        }
        Ok((out, form))
    }
}

impl WhisperCudaDecoder {
    pub(crate) fn build(
        cfg: Cfg,
        table: HostMat,
        positions: &[f32],
        norm: (&[f32], &[f32], f32),
        uploads: Vec<LayerUpload<'_>>,
    ) -> Result<Self, String> {
        let n_layers = uploads.len();
        cfg.check(n_layers)?;
        let gpu = CudaGpu::get()?;
        if !gpu.supports_cooperative_launch() {
            return Err("this GPU has no cooperative kernels".into());
        }
        let (d, ffn) = (cfg.d, cfg.ffn);
        if positions.len() != (cfg.max_tokens * d) as usize
            || (table.n, table.k) != (cfg.vocab as usize, d as usize)
        {
            return Err("the tables of Whisper's decoder have other sizes".into());
        }
        gpu.set_current()?;
        let stream = gpu.create_stream()?;
        let wait_ev = gpu.create_event(false)?;
        let kept = Vec::new();
        let mut weights = Weights { gpu, kept };
        let sizes = [
            (3 * d, d),
            (d, d),
            (d, d),
            (d, d),
            (ffn, d),
            (d, ffn),
            (cfg.vocab, d),
        ];
        let mut forms = [Form::default(); MATS];
        let mut layers = Vec::with_capacity(n_layers + 1);
        for layer in &uploads {
            let mut out = <WdLayer as bytemuck::Zeroable>::zeroed();
            for (i, &norm) in layer.norms.iter().enumerate() {
                out.norms[2 * i..2 * i + 2].copy_from_slice(&weights.norm(norm, d)?);
                out.eps[i] = norm.2;
            }
            for (i, mat) in layer.mats.iter().enumerate() {
                let (n, k) = sizes[i];
                let (mat, form) = weights.mat(mat, n, k, stream.raw())?;
                if !layers.is_empty() && form != forms[i] {
                    return Err("the layers of Whisper's decoder have different weights".into());
                }
                (out.mats[i], forms[i]) = (mat, form);
            }
            layers.push(out);
        }
        // The final norm and the token table are one more layer.
        let mut end = <WdLayer as bytemuck::Zeroable>::zeroed();
        end.norms[..2].copy_from_slice(&weights.norm(norm, d)?);
        end.eps[0] = norm.2;
        (end.mats[0], forms[TABLE]) = weights.table(&table)?;
        layers.push(end);
        let positions = weights.put(bytemuck::cast_slice(positions))?;
        gpu.wait_stream(stream.raw(), wait_ev.raw(), "whisper decoder weights")?;
        drop(uploads);

        let (fns, blocks) = (gpu.fns(), gpu.sm_count());
        let shapes = |slot: usize| -> [WdShape; MATS] {
            std::array::from_fn(|i| shape(forms[i], i, sizes[i].0, sizes[i].1, slot, blocks))
        };
        let mut programs = [(0, 0); 3];
        for (to, give) in programs.iter_mut().zip(GIVE) {
            let mut parts = program(n_layers, &shapes(ONE.slot), give);
            let count = parts.len();
            // The kernel reads 16 bytes at a time.
            parts.resize(count.next_multiple_of(2), bytemuck::Zeroable::zeroed());
            *to = (weights.put(bytemuck::cast_slice(&parts))?, count);
        }
        let longest = programs[Give::Best as usize].1.next_multiple_of(2) * size_of::<WdPart>();
        let mut step = |func, sizes: Sizes| -> Result<Step, String> {
            let shapes = shapes(sizes.slot);
            let widest = shapes.iter().map(|s| s.bytes + s.input_scales).max();
            let program = FIXED + sizes.pool + 2 * sizes.slot;
            let bytes = program + longest + size_of_val(&layers[..]);
            if widest.is_none_or(|row| row as usize * sizes.pass > sizes.pool) {
                return Err("the rows of this Whisper decoder are too wide for its kernel".into());
            }
            // The limit is of the kernel, which all models of a process share, so it is the most
            // that the GPU has. The driver counts the blocks that fit by it, so this comes first.
            gpu.set_max_dynamic_smem(func, gpu.max_optin_smem())?;
            if gpu.max_active_blocks_per_sm(func, THREADS, bytes as u32)? == 0 {
                return Err("Whisper's decoder needs more shared memory than this GPU has".into());
            }
            Ok(Step {
                func,
                bytes: bytes as u32,
                program: program as i32,
                layers: (program + longest) as i32,
                shapes: weights.put(bytemuck::cast_slice(&shapes))?,
            })
        };
        // The rows of f16 weights and of their input are twice as wide.
        let steps = if forms[5].flags & INT8 != 0 {
            [
                step(fns.wd_step_1, ONE)?,
                step(fns.wd_step_5, FIVE)?,
                step(fns.wd_step_n, MANY)?,
            ]
        } else {
            [
                step(fns.wd_step_1, ONE)?,
                step(fns.wd_step_5_half, FIVE_HALF)?,
                step(fns.wd_step_n_half, MANY_HALF)?,
            ]
        };
        let layers = weights.put(bytemuck::cast_slice(&layers))?;
        let control = ARGS
            + BARS
            + MAX_ROWS * (size_of::<WdRow>() + cfg.max_tokens as usize)
            + MAX_WINDOWS * size_of::<WdWindow>();
        let work = Work {
            stream,
            wait_ev,
            windows: Vec::new(),
            last_gen: 0,
            encoding: None,
            blocked: None,
            scratch: Scratch::new(gpu, cfg, MAX_BEAMS)?,
            control: gpu.alloc_dev(control)?,
            host_control: gpu.alloc_pinned(control)?,
            #[cfg(test)]
            fail_next: false,
        };
        Ok(Self {
            gpu,
            cfg,
            n_layers,
            steps,
            programs,
            layers,
            positions,
            _weights: weights.kept,
            work: Mutex::new(work),
        })
    }

    #[cfg(test)]
    pub(crate) fn fail_next_step(&self) {
        self.work.lock().fail_next = true;
    }

    /// The windows of `beams` beams that fit in the free memory of the GPU.
    #[cfg(test)]
    pub(crate) fn batch_capacity(&self, beams: usize) -> usize {
        let Some((free, _)) = self.gpu.free_mem_bytes() else {
            return 1;
        };
        let work = self.work.lock();
        let own: usize = work.windows.iter().map(Window::bytes).sum();
        let free = free + own;
        // A quarter stays free, 256 tokens for a window, and 64 MB for the rows.
        let usable = free.saturating_sub((free / 4).max(512 << 20) + (64 << 20));
        let window = self.cfg.cross(self.n_layers) + 4 * self.cfg.piece(self.n_layers, beams);
        (usable / window).clamp(1, MAX_WINDOWS.min(MAX_ROWS / beams.max(1)))
    }

    /// Starts a window with up to `beams` beams in `slot`. `encode` tells the GPU to write
    /// the keys of the window to an address, and `while_running` runs on the CPU meanwhile.
    /// `None` when the window has to run on the CPU.
    pub(crate) fn begin<R>(
        &self,
        slot: usize,
        beams: usize,
        counts: Option<Counts>,
        encode: impl FnOnce(u64) -> Result<Encoded, String>,
        while_running: impl FnOnce() -> R,
    ) -> (Option<u64>, R) {
        let mut work = self.work.lock();
        let gen = crate::gpu::try_run(|| {
            self.gpu.set_current()?;
            let work = &mut *work;
            // The encoder has one buffer for the features of a window.
            if let Some((_, end)) = work.encoding.take() {
                let (stream, event) = (work.stream.raw(), work.wait_ev.raw());
                self.gpu.stream_wait_event(stream, end)?;
                self.gpu.wait_stream(stream, event, "whisper encoder")?;
            }
            if work.windows.len() <= slot {
                work.windows.resize_with(slot + 1, Window::default);
            }
            let window = &mut work.windows[slot];
            window.gen = 0;
            if window.places != beams {
                window.cache.clear();
                window.places = beams;
            }
            if window.cross.is_none() {
                window.cross = Some(self.gpu.alloc_dev(self.cfg.cross(self.n_layers))?);
            }
            let to = window.cross.as_ref().expect("allocated").ptr();
            let (positions, ready) = encode(to)?;
            work.encoding = ready.map(|end| (slot, end));
            work.last_gen += 1;
            (window.gen, window.positions, window.counts) = (work.last_gen, positions, counts);
            Ok(window.gen)
        });
        (gen, while_running())
    }

    /// Feeds the prompts of windows that have begun. For each, the logits after its last
    /// token, and before them those after the first when `both` is set.
    pub(crate) fn feed_batch(&self, reqs: &[CudaPromptReq<'_>]) -> Option<Vec<Buf>> {
        let vocab = self.cfg.vocab as usize;
        let mut out: Vec<Buf> = reqs
            .iter()
            .map(|r| Buf::scratch(vocab * (1 + usize::from(r.both))))
            .collect();
        let mut fed = vec![0; reqs.len()];
        let mut work = self.work.lock();
        self.or_forget(&mut work, |work| {
            loop {
                // A few tokens of each prompt, as many as one step takes.
                let (mut rows, mut windows, mut asked) = (Vec::new(), Vec::new(), Vec::new());
                for (i, r) in reqs.iter().enumerate() {
                    let left = r.tokens.len() - fed[i];
                    let now = left.min(MAX_BEAMS).min(MAX_ROWS - rows.len());
                    if now == 0 || windows.len() == MAX_WINDOWS {
                        continue;
                    }
                    let first = rows.len();
                    rows.extend((fed[i]..fed[i] + now).map(|at| Row {
                        token: r.tokens[at],
                        place: r.place,
                        history: r.history,
                        earlier: at,
                    }));
                    if r.both && fed[i] == 0 {
                        asked.push((first, i, 0));
                    }
                    if now == left {
                        asked.push((rows.len() - 1, i, vocab * usize::from(r.both)));
                    }
                    windows.push((r.batch_slot, r.gen, now));
                    fed[i] += now;
                }
                if rows.is_empty() {
                    return Ok(out);
                }
                let asks: Vec<usize> = asked.iter().map(|&(row, ..)| row).collect();
                self.run(work, &windows, &rows, 0, &asks)?;
                for (row, i, at) in asked {
                    let logits = work.scratch.host_logits.as_f32_slice((row + 1) * vocab);
                    out[i][at..at + vocab].copy_from_slice(&logits[row * vocab..]);
                }
            }
        })
    }

    /// One step for all beams of the windows in `reqs`.
    pub(crate) fn step_batch(&self, reqs: &[CudaStepReq<'_>]) -> Option<Vec<StepOut>> {
        let mut rows = Vec::with_capacity(MAX_ROWS);
        let mut windows = Vec::with_capacity(reqs.len());
        for r in reqs {
            windows.push((r.batch_slot, r.gen, r.tokens.len()));
            let beams = r.tokens.iter().zip(r.histories).enumerate();
            rows.extend(beams.map(|(place, (&token, &history))| Row {
                token,
                place: place as u32,
                history,
                earlier: 0,
            }));
        }
        let mut work = self.work.lock();
        // A window that samples takes all logits, and then all windows get them.
        let offered = reqs.iter().map(|r| r.offered);
        let offers =
            work.blocked.is_some() && offered.clone().all(|k| (1..=MAX_OFFERED).contains(&k));
        let k = if offers {
            offered.max().unwrap_or(0)
        } else {
            0
        };
        let asked: Vec<usize> = (0..if k == 0 { rows.len() } else { 0 }).collect();
        self.or_forget(&mut work, |work| {
            self.run(work, &windows, &rows, k, &asked)?;
            let vocab = self.cfg.vocab as usize;
            let mut first = 0;
            let mut results = Vec::with_capacity(reqs.len());
            for r in reqs {
                let beams = first..first + r.tokens.len();
                first = beams.end;
                if k == 0 {
                    let all = work.scratch.host_logits.as_f32_slice(beams.end * vocab);
                    let mut logits = Buf::scratch(beams.len() * vocab);
                    logits.copy_from_slice(&all[beams.start * vocab..]);
                    results.push(StepOut::Logits(logits));
                    continue;
                }
                let bytes = work
                    .scratch
                    .host_best
                    .as_mut_bytes(beams.end * size_of::<WdBeamRec>());
                let best: &[WdBeamRec] = bytemuck::cast_slice(bytes);
                let offers = best[beams].iter().map(|best| {
                    let found = best.tokens.iter().zip(&best.values).take(r.offered);
                    found
                        .take_while(|(&token, _)| token != u32::MAX)
                        .map(|(&token, value)| (token as usize, (value - best.max) - best.log_sum))
                        .collect()
                });
                results.push(StepOut::Offers(offers.collect()));
            }
            Ok(results)
        })
    }

    /// Runs `work_on`. After an error no window goes on here: the CPU takes them over.
    fn or_forget<T>(
        &self,
        work: &mut Work,
        work_on: impl FnOnce(&mut Work) -> Result<T, String>,
    ) -> Option<T> {
        let out = crate::gpu::try_run(|| work_on(work));
        if out.is_none() {
            work.windows.iter_mut().for_each(|window| window.gen = 0);
        }
        out
    }

    /// One step. `windows` has the slot, the generation, and the number of rows of each
    /// window. `k` is the number of best tokens for each row, or 0 for the logits of the
    /// rows in `asked`.
    fn run(
        &self,
        work: &mut Work,
        windows: &[(usize, u64, usize)],
        rows: &[Row<'_>],
        k: usize,
        asked: &[usize],
    ) -> Result<(), String> {
        self.gpu.check_alive()?;
        self.gpu.set_current()?;
        #[cfg(test)]
        if std::mem::take(&mut work.fail_next) {
            return Err("a failure for a test".into());
        }
        let (cfg, m) = (&self.cfg, rows.len());
        let (vocab, max_tokens) = (cfg.vocab as usize, cfg.max_tokens as usize);
        if m == 0 || m > MAX_ROWS || windows.len() > MAX_WINDOWS {
            return Err(format!("a step of {m} rows"));
        }
        if m > work.scratch.rows {
            work.scratch = Scratch::new(self.gpu, *cfg, MAX_ROWS)?;
        }
        let one = windows.len() == 1;
        let step = &self.steps[match m {
            1 => 0,
            2..=5 if one => 1,
            _ => 2,
        }];
        let give = match k {
            0 if asked.is_empty() => Give::Nothing,
            0 => Give::Logits,
            _ => Give::Best,
        };
        let (program, parts) = self.programs[give as usize];

        // The control buffer: arguments, the counters of the barrier, rows, windows, places.
        let rows_at = ARGS + BARS;
        let windows_at = rows_at + m * size_of::<WdRow>();
        let before_at = windows_at + windows.len() * size_of::<WdWindow>();
        let bytes = before_at + m * max_tokens;
        let host = work.host_control.as_mut_bytes(bytes);
        host[..rows_at].fill(0);
        let (head, before) = host.split_at_mut(before_at);
        let (head, to_windows) = head.split_at_mut(windows_at);
        let to_rows: &mut [WdRow] = bytemuck::cast_slice_mut(&mut head[rows_at..]);
        let to_windows: &mut [WdWindow] = bytemuck::cast_slice_mut(to_windows);
        let mut first = 0;
        for (w, &(slot, gen, count)) in windows.iter().enumerate() {
            let window = work
                .windows
                .get_mut(slot)
                .filter(|window| window.gen == gen);
            let window = window.ok_or("another window took the place of this one")?;
            for r in first..first + count {
                let row = &rows[r];
                let known = row.history.len();
                let pos = known + row.earlier;
                if row.token >= vocab || pos >= max_tokens || row.place as usize >= window.places {
                    return Err(format!("token {} at {pos}, place {}", row.token, row.place));
                }
                to_rows[r] = WdRow {
                    token: row.token as u32,
                    pos: pos as u32,
                    window: w as u32,
                    place: row.place,
                };
                before[r * max_tokens..][..known].copy_from_slice(row.history);
                before[r * max_tokens..][known..pos].fill(row.place as u8);
                while window.cache.len() <= pos / PIECE {
                    let piece = cfg.piece(self.n_layers, window.places);
                    window.cache.push(self.gpu.alloc_dev(piece)?);
                }
            }
            let mut cache = [0; 7];
            for (to, piece) in cache.iter_mut().zip(&window.cache) {
                *to = piece.ptr();
            }
            let counts = window.counts;
            to_windows[w] = WdWindow {
                cross: window.cross.as_ref().map_or(0, CudaBuf::ptr),
                cache,
                places: window.places as i32,
                positions: window.positions as i32,
                first_row: first as i32,
                rows: count as i32,
                bias_first: counts.map_or(0, |c| c.first as i32),
                bias_end: counts.map_or(0, |c| c.end as i32),
                bias_log2: counts.map_or(0.0, |c| c.log * std::f32::consts::LOG2_E),
                _pad: 0,
            };
            first += count;
        }
        let (control, s) = (work.control.ptr(), &mut work.scratch);
        let at = |offset: usize| control + offset as u64;
        head[..size_of::<WdArgs>()].copy_from_slice(bytemuck::bytes_of(&WdArgs {
            layers: self.layers,
            shapes: step.shapes,
            program,
            positions: self.positions,
            rows: at(rows_at),
            windows: at(windows_at),
            before: at(before_at),
            x: s.x.ptr(),
            q: s.q.ptr(),
            heads_out: s.heads_out.ptr(),
            wide: s.wide.ptr(),
            xq: s.xq.ptr(),
            xs: s.xs.ptr(),
            shares: s.shares.ptr(),
            logits: s.logits.ptr(),
            blocked: work.blocked.as_ref().map_or(0, CudaBuf::ptr),
            found: s.found.ptr(),
            best: s.best.ptr(),
            bars: at(ARGS),
            m: m as i32,
            w: windows.len() as i32,
            parts: parts as i32,
            n_layers: self.n_layers as i32,
            d: cfg.d as i32,
            heads: cfg.heads as i32,
            vocab: cfg.vocab as i32,
            max_tokens: cfg.max_tokens as i32,
            splits: (128 / cfg.heads as i32).clamp(1, MAX_SPLITS as i32),
            k: k as i32,
            sm_program: step.program,
            sm_layers: step.layers,
            _pad: [0; 6],
        }));

        let (gpu, stream) = (self.gpu, work.stream.raw());
        // Steps of other windows go on while the encoder runs.
        let in_step = |slot: usize| windows.iter().any(|w| w.0 == slot);
        if let Some((_, end)) = work.encoding.take_if(|&mut (slot, _)| in_step(slot)) {
            gpu.stream_wait_event(stream, end)?;
        }
        gpu.upload_htod_async(control, work.host_control.as_ptr(), bytes, stream)?;
        let mut args = control;
        gpu.launch_cooperative_kernel(
            step.func,
            (gpu.sm_count(), 1, 1),
            (THREADS, 1, 1),
            step.bytes,
            stream,
            &mut [(&raw mut args).cast()],
        )?;
        if k > 0 {
            let bytes = m * size_of::<WdBeamRec>();
            gpu.download_dtoh_async(s.host_best.as_mut_ptr(), s.best.ptr(), bytes, stream)?;
        }
        for &row in asked {
            let at = row * vocab * 4;
            // SAFETY: `asked` has rows of this step, and the buffer has room for them.
            let to = unsafe { s.host_logits.as_mut_ptr().add(at) };
            gpu.download_dtoh_async(to, s.logits.ptr() + at as u64, vocab * 4, stream)?;
        }
        gpu.wait_stream(stream, work.wait_ev.raw(), "whisper decoder")
    }

    /// No step offers a token above `eos`, or one of `blocked`.
    pub(crate) fn block(&self, eos: usize, blocked: &[usize]) {
        let vocab = self.cfg.vocab as usize;
        let mut bits = vec![0u32; vocab.div_ceil(32)];
        for id in (eos + 1..vocab).chain(blocked.iter().copied().filter(|&id| id < vocab)) {
            bits[id / 32] |= 1 << (id % 32);
        }
        let upload = || {
            self.gpu.set_current()?;
            let buf = self.gpu.alloc_dev(bits.len() * 4)?;
            self.gpu.upload_htod(&buf, bytemuck::cast_slice(&bits))?;
            Ok(buf)
        };
        // Without it a step gives all logits.
        self.work.lock().blocked = crate::gpu::try_run(upload);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: Cfg = Cfg {
        d: 128,
        heads: 2,
        ffn: 512,
        vocab: 100,
        positions: 16,
        max_tokens: 16,
    };

    #[test]
    fn a_shape_without_a_kernel_is_refused() {
        assert!(SMALL.check(1).is_ok());
        assert!(SMALL.check(0).is_err());
        assert!(Cfg { heads: 4, ..SMALL }.check(1).is_err());
        assert!(Cfg { vocab: 0, ..SMALL }.check(1).is_err());
        assert!(Cfg {
            max_tokens: 449,
            ..SMALL
        }
        .check(1)
        .is_err());
        assert!(Cfg {
            ffn: u32::MAX,
            ..SMALL
        }
        .check(1)
        .is_err());
    }

    /// Registers that do not fit go to memory, and the step takes twice the time.
    #[test]
    fn a_step_keeps_its_registers() {
        let _lock = crate::gpu::test_lock();
        let Ok(gpu) = CudaGpu::get() else { return };
        let fns = gpu.fns();
        for (name, func) in [
            ("wd_step_1", fns.wd_step_1),
            ("wd_step_5", fns.wd_step_5),
            ("wd_step_n", fns.wd_step_n),
            ("wd_step_5_half", fns.wd_step_5_half),
            ("wd_step_n_half", fns.wd_step_n_half),
        ] {
            assert_eq!(gpu.local_memory(func), Ok(0), "{name}");
        }
    }
}
