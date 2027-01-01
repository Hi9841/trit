//! The full Whisper / Distil-Whisper / Breeze-ASR / Voxtral / MOSS audio encoder
//! on the GPU (`conv1 + GELU + conv2 + GELU + embed_positions + L pre-norm
//! self-attention/FFN layers + final norm`). Runs in one command buffer and one
//! queue submission from raw mel `[2 * positions, mels]` to `[positions, d]`.
//!
//! `flash_attn.wgsl` uses 16,384 bytes of workgroup shared memory
//! (the WebGPU minimum) and uniform barriers; `conv_columns.wgsl`,
//! `layer_norm.wgsl`, and `residual_scale.wgsl` compile directly across backends,
//! while `gelu_exact.wgsl` comes from the adapter-gated `Gpu::gelu_pipeline()`.

use super::encoder::{Mat, MatKind};
use super::int8_dot;
use super::ops::{self, readback, storage, Groups, Marks, Op, Params, Stamps, Step};
use super::product::{Product, Quantized, Tiles};
use super::wgpu_imp::WgpuGpu;
use super::{read_buf, Gpu};
use crate::models::parts::audio_encoder::Encoded;
use crate::models::parts::silence::{Counts, Thinned};
use parking_lot::Mutex;

const HEAD_DIM: u32 = 64;
const FLASH_BR: u32 = 256;
const FLASH_SHARED_BYTES: u64 = 16384;
const MAX_CROSS_KV_FAILURES: u32 = super::MAX_FAILURES;

const S_CONV1_COLS: usize = 0;
const S_CONV1_GEMM: usize = 1;
const S_CONV1_GELU: usize = 2;
const S_CONV2_COLS: usize = 3;
const S_CONV2_GEMM: usize = 4;
const S_CONV2_GELU: usize = 5;
const S_RES: usize = 6;
const S_FLASH: usize = 7;
const S_GELU: usize = 8;
const S_PLACE: usize = 9;
/// From here on, the first value of each slot is the rows of the layers.
const S_LN_FINAL: usize = 10;
const S_BASE: usize = 11;
const LAYER_SLOTS: usize = 6;

/// `Counts` as the shaders read them; all zero without them.
pub(super) fn count_words(counts: Option<Counts>) -> [u32; 4] {
    counts.map_or([0; 4], |counts| {
        let (first, end) = (counts.first as u32, counts.end as u32);
        [first, end, counts.log.to_bits(), 0]
    })
}

/// Dimensions of one Whisper-style audio encoder.
pub(crate) struct Cfg {
    pub mels: u32,
    pub d: u32,
    pub heads: u32,
    pub ffn: u32,
    pub positions: u32,
    /// 1 of this many positions of silence runs, 1 for all (`parts/silence.rs`).
    pub keep: u32,
}

/// Weights and layer norms of one encoder layer. Matrix buffers are borrowed via [`Mat`].
pub(crate) struct LayerUpload<'a> {
    /// `(weight, bias, eps)` for `norm_attn`.
    pub norm_attn: (&'a [f32], &'a [f32], f32),
    /// `(weight, bias, eps)` for `norm_ffn`.
    pub norm_ffn: (&'a [f32], &'a [f32], f32),
    pub qkv: Mat,
    pub out: Mat,
    pub fc1: Mat,
    pub fc2: Mat,
}

pub(crate) struct Ops {
    columns: Op,
    place: Op,
    norm: Op,
    add: Op,
    attention: Op,
    gelu: Op,
}

impl Ops {
    pub(super) fn build(gpu: &WgpuGpu) -> Result<Self, String> {
        let columns = include_str!("shaders/encoder/conv_columns.wgsl");
        let place = include_str!("shaders/encoder/place_rows.wgsl");
        let attention = include_str!("shaders/encoder/flash_attn.wgsl");
        Ok(Self {
            columns: Op::new(gpu, "rw", columns, "conv_columns")?,
            place: Op::new(gpu, "rrrw", place, "place_rows")?,
            norm: gpu.shared_ln()?.clone(),
            add: gpu.shared_res()?.clone(),
            attention: Op::new(gpu, "rw", attention, "flash_attn")?,
            gelu: gpu.shared_gelu()?,
        })
    }
}

struct CrossKv {
    /// Of all layers, for a window that runs whole.
    total_bytes: u64,
    params: Params,
    layers: Vec<Product>,
    staging: Option<wgpu::Buffer>,
}

/// What the buffers and constants of one window are set for.
#[derive(Clone, Copy, PartialEq)]
struct Window {
    /// Feature frames of the convolutions, and rows of the layers.
    frames: u32,
    t: u32,
    counts: Option<Counts>,
}

impl Cfg {
    /// Sets the constants that depend on the window. The others stay.
    fn fit(&self, params: &mut Params, window: Window, limit: u32) {
        let Window { frames, t, counts } = window;
        let (mels, d) = (self.mels, self.d);
        let across = |values: u32| Groups::Grid(values, limit).of(1)[0];
        let columns = |channels, rows, stride| {
            let across = across(rows * channels);
            [frames, channels, rows, stride, across, 0, 0, 0]
        };
        let gelu = |values| [values, across(values), 0, 0];
        params.set(S_CONV1_COLS, columns(mels, frames, 1));
        params.set(S_CONV2_COLS, columns(d, frames / 2, 2));
        params.set(S_CONV1_GELU, gelu(frames * d));
        params.set(S_CONV2_GELU, gelu(frames / 2 * d));
        params.set(S_GELU, gelu(t * self.ffn));
        params.set(S_CONV1_GEMM, [frames]);
        params.set(S_CONV2_GEMM, [frames / 2]);
        params.set(S_RES, [t * d]);
        params.set(S_PLACE, [t, d, 0, 0]);
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        params.set(S_FLASH, [t, d, self.heads, scale.to_bits()]);
        params.set_after(S_FLASH, 4, count_words(counts));
        for slot in S_LN_FINAL..params.slots() {
            params.set(slot, [t]);
        }
    }
}

struct Inner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    cfg: Cfg,
    /// The most workgroups in one dimension.
    limit: u32,
    window: Window,
    params: Params,
    /// The row and the position of each input of the first layer.
    places: wgpu::Buffer,
    mel_buf: wgpu::Buffer,
    buf1: wgpu::Buffer,
    wide: wgpu::Buffer,
    /// The int8 activations of the product that runs.
    int8_x: Option<(&'static int8_dot::Ops, int8_dot::Input)>,
    staging: Option<wgpu::Buffer>,
    /// The first convolution over the frames, the second over half of them, and
    /// the layers over the rows that are left.
    steps: [Vec<Step>; 3],
    cross_kv: Option<CrossKv>,
    cross_kv_failures: u32,
    cross_kv_disabled: bool,
    #[cfg(test)]
    fail_next_cross_kv: bool,
    profile: bool,
}

fn kind_and_width(mat: &Mat) -> (MatKind, u32) {
    (mat.kind(), mat.k())
}

enum AudioEncoderInner {
    #[cfg(all(
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    Cuda(super::cuda::audio_encoder::CudaAudioEncoder),
    Wgpu(Mutex<Inner>),
}

/// Resident single-submit GPU encoder for Whisper, Voxtral, and MOSS.
pub(crate) struct AudioEncoder {
    inner: AudioEncoderInner,
}

impl AudioEncoder {
    /// Uploads `embed_positions` and all layer norms once, reuses `conv1`, `conv2`,
    /// and layer `Mat` weight buffers, allocates disjoint activation buffers +
    /// staging, and pre-builds all uniform parameters and bind groups for raw mel
    /// `[2 * positions, mels]`.
    pub(crate) fn build(
        cfg: Cfg,
        conv1: Mat,
        conv2: Mat,
        embed_positions: &[f32],
        uploads: Vec<LayerUpload<'_>>,
        final_norm: (&[f32], &[f32], f32),
    ) -> Result<Self, String> {
        #[cfg(all(
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if Gpu::get()?.is_cuda() {
            return super::cuda::audio_encoder::CudaAudioEncoder::build(
                cfg,
                conv1,
                conv2,
                embed_positions,
                uploads,
                final_norm,
            )
            .map(|enc| Self {
                inner: AudioEncoderInner::Cuda(enc),
            });
        }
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
        let check = |who: &str, mat: &Mat, n: usize, k: usize| {
            let (rows, columns) = (mat.n() as usize, mat.k() as usize);
            let known = match mat.kind() {
                MatKind::Int8 => columns.is_multiple_of(32) && mat.scales().is_some(),
                kind => kind != MatKind::Ternary,
            };
            if !known || (rows, columns) != (n, k) {
                let kind = mat.kind();
                return Err(format!(
                    "audio encoder {who} has {kind:?} weights of {rows}x{columns}, not {n}x{k}"
                ));
            }
            Ok(())
        };
        let [mels, t, d, ffn] = [mels, t, d, ffn].map(|n| n as usize);
        check("conv1", &conv1, d, 3 * mels)?;
        check("conv2", &conv2, d, 3 * d)?;
        let norms = uploads.iter().flat_map(|l| [l.norm_attn, l.norm_ffn]);
        let sizes = |(w, b, _): (&[f32], &[f32], f32)| w.len() == d && b.len() == d;
        if embed_positions.len() != t * d || !norms.chain([final_norm]).all(sizes) {
            return Err("audio encoder positions or norms do not match its width".into());
        }
        for (i, layer) in uploads.iter().enumerate() {
            check(&format!("layer {i} qkv"), &layer.qkv, 3 * d, d)?;
            check(&format!("layer {i} out"), &layer.out, d, d)?;
            check(&format!("layer {i} fc1"), &layer.fc1, ffn, d)?;
            check(&format!("layer {i} fc2"), &layer.fc2, d, ffn)?;
        }

        let gpu = Gpu::get()?.wgpu();
        let device = gpu.device();
        let limits = device.limits();
        if u64::from(limits.max_compute_workgroup_storage_size) < FLASH_SHARED_BYTES {
            return Err(format!(
                "GPU workgroup shared memory {} below required {FLASH_SHARED_BYTES}",
                limits.max_compute_workgroup_storage_size
            ));
        }
        let limit = limits.max_compute_workgroups_per_dimension;
        if t.max((t * d).div_ceil(256)) > limit as usize {
            return Err(format!(
                "audio encoder with {t} positions exceeds the GPU workgroup limit {limit}"
            ));
        }
        let ops = gpu.audio_encoder_ops()?;

        // These compile shaders and upload, which must not be between
        // `push_scopes` and `pop_scopes`.
        let int8_ops = gpu.int8_dot_ops();
        let of_layer = |l: &LayerUpload<'_>| [&l.qkv, &l.out, &l.fc1, &l.fc2].map(kind_and_width);
        let mats = uploads.iter().flat_map(of_layer);
        for (kind, k) in mats.chain([&conv1, &conv2].map(kind_and_width)) {
            Tiles::of(gpu, kind, k)?;
        }
        let floats = |values: &[f32]| gpu.upload("trit-ae-floats", bytemuck::cast_slice(values));
        let embed = floats(embed_positions)?;
        let upload = |(w, b, _): (&[f32], &[f32], f32)| Ok::<_, String>([floats(w)?, floats(b)?]);
        let final_bufs = upload(final_norm)?;
        let norm_bufs = uploads
            .iter()
            .map(|layer| Ok([upload(layer.norm_attn)?, upload(layer.norm_ffn)?]))
            .collect::<Result<Vec<_>, String>>()?;

        let frames = 2 * t;
        // The widest input of a product: of the convolutions or of a layer.
        let wide_values = (frames * 3 * mels).max(t * ffn.max(3 * d));
        let buffer = |label, values: usize| storage(device, label, 4 * values);
        let mel_buf = buffer("trit-ae-mel", frames * mels)?;
        let places = buffer("trit-ae-places", 2 * t)?;
        let conv_h = buffer("trit-ae-conv-h", frames * d)?;
        let stream = buffer("trit-ae-stream", t * d)?;
        let buf1 = buffer("trit-ae-buf1", t * d)?;
        let buf2 = buffer("trit-ae-buf2", t * d)?;
        let wide = buffer("trit-ae-wide", wide_values)?;
        let int8_x = int8_ops
            .map(|ops| int8_dot::Input::new(device, wide_values).map(|input| (ops, input)))
            .transpose()?;

        let mut params = Params::new(gpu, S_BASE + uploads.len() * LAYER_SLOTS)?;
        let (rows, width, one) = (t as u32, d as u32, 1.0f32.to_bits());
        let mat = |mat: &Mat| [0, mat.n(), mat.k(), mat.flags()];
        params.set(S_CONV1_GEMM, mat(&conv1));
        params.set(S_CONV2_GEMM, mat(&conv2));
        params.set(S_RES, [0, one, 0, 0]);
        params.set(S_LN_FINAL, [0, width, final_norm.2.to_bits(), 0]);
        for (i, layer) in uploads.iter().enumerate() {
            let slot = S_BASE + i * LAYER_SLOTS;
            params.set(slot, [0, width, layer.norm_attn.2.to_bits(), 0]);
            params.set(slot + 1, [0, width, layer.norm_ffn.2.to_bits(), 0]);
            for (n, m) in [&layer.qkv, &layer.out, &layer.fc1, &layer.fc2]
                .into_iter()
                .enumerate()
            {
                params.set(slot + 2 + n, mat(m));
            }
        }
        let window = Window {
            frames: 2 * rows,
            t: rows,
            counts: None,
        };
        cfg.fit(&mut params, window, limit);

        let scopes = super::push_scopes(device);
        params.write(gpu.queue());
        let whole: Vec<[u32; 2]> = (0..rows).map(|i| [i, i]).collect();
        gpu.queue()
            .write_buffer(&places, 0, bytemuck::cast_slice(&whole));

        let at = params.buffer.clone();
        let run = |op: &Op, buffers: &[&wgpu::Buffer], slot, groups| {
            op.step(gpu, buffers.iter().copied(), (&at, slot), groups)
        };
        let product = |mat: &Mat, x, y, slot| -> Result<Step, String> {
            let quantized = Quantized {
                int8: int8_x.as_ref().map(|(ops, input)| (*ops, input)),
                ..Quantized::default()
            };
            let product = Product::new(gpu, mat, (x, y), (&at, slot), quantized)?;
            Ok(Step::Product(product, 1))
        };
        let values = |width: usize| Groups::Grid(width as u32, limit);
        let conv1 = vec![
            run(&ops.columns, &[&mel_buf, &wide], S_CONV1_COLS, values(mels)),
            product(&conv1, &wide, &conv_h, S_CONV1_GEMM)?,
            run(&ops.gelu, &[&conv_h], S_CONV1_GELU, values(d)),
        ];
        let conv2 = vec![
            run(&ops.columns, &[&conv_h, &wide], S_CONV2_COLS, values(d)),
            product(&conv2, &wide, &buf1, S_CONV2_GEMM)?,
            run(&ops.gelu, &[&buf1], S_CONV2_GELU, values(d)),
        ];
        let norm = |[w, b]: &[wgpu::Buffer; 2], slot| {
            let each = Groups::Times(1, 1);
            run(&ops.norm, &[&stream, w, b, &buf1], slot, each)
        };
        let add = || run(&ops.add, &[&stream, &buf1], S_RES, Groups::Values(width));
        let place = [&buf1, &embed, &places, &stream];
        let mut layers = vec![run(&ops.place, &place, S_PLACE, Groups::Times(1, 1))];
        for (i, (layer, bufs)) in uploads.iter().zip(&norm_bufs).enumerate() {
            let slot = S_BASE + i * LAYER_SLOTS;
            let heads = Groups::Rows(FLASH_BR, heads);
            layers.extend([
                norm(&bufs[0], slot),
                product(&layer.qkv, &buf1, &wide, slot + 2)?,
                run(&ops.attention, &[&wide, &buf2], S_FLASH, heads),
                product(&layer.out, &buf2, &buf1, slot + 3)?,
                add(),
                norm(&bufs[1], slot + 1),
                product(&layer.fc1, &buf1, &wide, slot + 4)?,
                run(&ops.gelu, &[&wide], S_GELU, values(ffn)),
                product(&layer.fc2, &wide, &buf1, slot + 5)?,
                add(),
            ]);
        }
        layers.push(norm(&final_bufs, S_LN_FINAL));
        let staging = readback(device, 4 * (t * d) as u64);
        super::pop_scopes(scopes)?;

        Ok(Self {
            inner: AudioEncoderInner::Wgpu(Mutex::new(Inner {
                device: device.clone(),
                queue: gpu.queue().clone(),
                cfg,
                limit,
                window,
                params,
                places,
                mel_buf,
                buf1,
                wide,
                int8_x,
                staging: Some(staging),
                steps: [conv1, conv2, layers],
                cross_kv: None,
                cross_kv_failures: 0,
                cross_kv_disabled: false,
                #[cfg(test)]
                fail_next_cross_kv: false,
                profile: gpu.timestamps(),
            })),
        })
    }

    #[cfg(test)]
    fn cross_kv_available(&self) -> bool {
        match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => enc.cross_kv_available(),
            AudioEncoderInner::Wgpu(inner) => {
                let inner = inner.lock();
                inner.cross_kv.is_some() && !inner.cross_kv_disabled
            }
        }
    }

    #[cfg(test)]
    fn has_cross_kv(&self) -> bool {
        match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => enc.has_cross_kv(),
            AudioEncoderInner::Wgpu(inner) => inner.lock().cross_kv.is_some(),
        }
    }

    #[cfg(test)]
    fn has_cross_kv_staging(&self) -> bool {
        match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => enc.has_cross_kv_staging(),
            AudioEncoderInner::Wgpu(inner) => inner
                .lock()
                .cross_kv
                .as_ref()
                .is_some_and(|cross| cross.staging.is_some()),
        }
    }

    #[cfg(test)]
    fn fail_next_cross_kv(&self) {
        match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => enc.fail_next_cross_kv(),
            AudioEncoderInner::Wgpu(inner) => inner.lock().fail_next_cross_kv = true,
        }
    }

    /// Attaches decoder `cross_kv` projections (`[2 * d, d]` weights) to run right
    /// after `ln_final` on `buf1`, writing through `wide` into one cross staging buffer.
    pub(crate) fn attach_cross_kv(&self, mats: Vec<Mat>) -> Result<(), String> {
        let mut inner = match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => return enc.attach_cross_kv(mats),
            AudioEncoderInner::Wgpu(inner) => inner.lock(),
        };
        if mats.is_empty() {
            inner.cross_kv = None;
            inner.cross_kv_failures = 0;
            inner.cross_kv_disabled = false;
            #[cfg(test)]
            {
                inner.fail_next_cross_kv = false;
            }
            return Ok(());
        }
        let (t, d) = (inner.cfg.positions, inner.cfg.d);
        let gpu = Gpu::get()?.wgpu();
        // `wide` has room for one layer: it holds three times the width.
        let total_bytes = 8 * u64::from(t) * u64::from(d) * mats.len() as u64;
        if total_bytes > inner.device.limits().max_buffer_size {
            return Err(format!(
                "audio encoder cross_kv staging is {total_bytes} bytes, above the GPU buffer limit"
            ));
        }
        let mut params = Params::new(gpu, mats.len())?;
        for (i, mat) in mats.iter().enumerate() {
            let shape = (mat.n(), mat.k());
            if mat.kind() == MatKind::Ternary || shape != (2 * d, d) {
                let kind = mat.kind();
                return Err(format!(
                    "audio encoder cross_kv layer {i} has {kind:?} weights of {}x{}",
                    shape.0, shape.1
                ));
            }
            Tiles::of(gpu, mat.kind(), d)?;
            params.set(i, [t, 2 * d, d, mat.flags()]);
        }

        let scopes = super::push_scopes(&inner.device);
        params.write(&inner.queue);
        let staging = readback(&inner.device, total_bytes);
        // All of them have the encoder's output as their input.
        let input = &inner.int8_x;
        let same = mats
            .iter()
            .all(|mat| mat.flags() >> 2 == mats[0].flags() >> 2);
        let layers = mats.iter().enumerate().map(|(i, mat)| {
            let quantized = Quantized {
                int8: input.as_ref().map(|(ops, input)| (*ops, input)),
                ready: i > 0 && same,
                ternary: None,
            };
            let buffers = (&inner.buf1, &inner.wide);
            Product::new(gpu, mat, buffers, (&params.buffer, i), quantized)
        });
        let layers = layers.collect::<Result<_, _>>()?;
        super::pop_scopes(scopes)?;
        // The next window has to set its own rows here too.
        inner.window.t = 0;
        inner.cross_kv = Some(CrossKv {
            total_bytes,
            params,
            layers,
            staging: Some(staging),
        });
        inner.cross_kv_failures = 0;
        inner.cross_kv_disabled = false;
        #[cfg(test)]
        {
            inner.fail_next_cross_kv = false;
        }
        Ok(())
    }

    /// Runs `conv1 -> GELU -> conv2 -> GELU -> embed_positions + all layers + final norm`
    /// on raw `mel` (`[2 * positions, mels]`) in one command buffer and one queue
    /// submission.
    pub(crate) fn encode(&self, mel: &[f32]) -> Result<Encoded, String> {
        match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => enc.encode(mel).map(Encoded::whole),
            AudioEncoderInner::Wgpu(inner) => inner.lock().run_internal(mel, false),
        }
    }

    /// Runs the encoder followed by all attached decoder `cross_kv` projections in
    /// one command buffer and one queue submission, returning `L_dec` concatenated
    /// `[t, 2 * d]` slices for the `t` positions that ran, or `None` when
    /// `cross_kv` is unattached, disabled, or GPU execution fails.
    pub(crate) fn try_encode_cross_kv(&self, mel: &[f32]) -> Option<Encoded> {
        let mut inner = match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => {
                return enc.try_encode_cross_kv(mel).map(Encoded::whole);
            }
            AudioEncoderInner::Wgpu(inner) => inner.lock(),
        };
        if inner.cross_kv_disabled || inner.cross_kv.is_none() {
            return None;
        }
        crate::gpu::try_run(|| inner.run_cross_kv_checked(mel))
    }

    /// The buffer that holds the keys and values of one decoder layer while
    /// `encode_resident` calls its `after`.
    pub(crate) fn cross_source(&self) -> Option<wgpu::Buffer> {
        match &self.inner {
            AudioEncoderInner::Wgpu(inner) => {
                let inner = inner.lock();
                inner.cross_kv.as_ref().map(|_| inner.wide.clone())
            }
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// A decoder on the GPU reads the keys and values there: this buffer for
    /// the way to the CPU takes 295 MB in Whisper medium. A fallback makes it
    /// again.
    pub(crate) fn drop_cross_staging(&self) {
        if let AudioEncoderInner::Wgpu(inner) = &self.inner {
            if let Some(cross) = inner.lock().cross_kv.as_mut() {
                cross.staging = None;
            }
        }
    }

    /// The encoder and the `cross_kv` projections in one submission with no
    /// readback: `before(t, counts)` gets the positions that run, and
    /// `after(pass, layer)` takes the keys and values of each layer.
    /// It does not wait for the GPU.
    pub(crate) fn encode_resident(
        &self,
        mel: &[f32],
        before: impl FnOnce(u32, Option<Counts>),
        after: impl FnMut(&mut wgpu::ComputePass<'_>, usize),
    ) -> Result<(), String> {
        match &self.inner {
            AudioEncoderInner::Wgpu(inner) => inner.lock().run_resident(mel, before, after),
            #[allow(unreachable_patterns)]
            _ => Err("the audio encoder runs on CUDA".into()),
        }
    }

    /// Runs the encoder followed by all attached decoder `cross_kv` projections in
    /// one command buffer and one queue submission, returning `L_dec` concatenated
    /// `[positions, 2 * d]` slices (`L_dec * positions * 2 * d` floats).
    #[cfg(test)]
    fn encode_cross_kv(&self, mel: &[f32]) -> Result<Encoded, String> {
        match &self.inner {
            #[cfg(all(
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            AudioEncoderInner::Cuda(enc) => enc.encode_cross_kv(mel).map(Encoded::whole),
            AudioEncoderInner::Wgpu(inner) => inner.lock().run_cross_kv_checked(mel),
        }
    }
}

impl Inner {
    /// Uploads the features of a window, and the constants and places when they
    /// are not those of the window before it.
    fn set_window(&mut self, mel: &[f32]) -> Result<(), String> {
        let cfg = &self.cfg;
        let (mels, positions) = (cfg.mels as usize, cfg.positions as usize);
        if mel.len() != 2 * positions * mels {
            return Err(format!(
                "audio encoder mel has {} values, expected {}",
                mel.len(),
                2 * positions * mels
            ));
        }
        let thin = Thinned::of(mel, mels, positions, cfg.keep as usize);
        let short = thin.as_ref().map(|thin| thin.features(mel, mels));
        let mel = short.as_deref().unwrap_or(mel);
        self.queue
            .write_buffer(&self.mel_buf, 0, bytemuck::cast_slice(mel));
        let window = Window {
            frames: (mel.len() / mels) as u32,
            t: thin.as_ref().map_or(positions, |thin| thin.positions.len()) as u32,
            counts: thin.as_ref().map(|thin| thin.counts),
        };
        if window == self.window {
            return Ok(());
        }
        cfg.fit(&mut self.params, window, self.limit);
        self.params.write(&self.queue);
        if let Some(cross) = &mut self.cross_kv {
            for layer in 0..cross.layers.len() {
                cross.params.set(layer, [window.t]);
            }
            cross.params.write(&self.queue);
        }
        let place = |i: usize| match &thin {
            Some(thin) => [thin.row(i) as u32, thin.positions[i] as u32],
            None => [i as u32; 2],
        };
        let places: Vec<[u32; 2]> = (0..window.t as usize).map(place).collect();
        self.queue
            .write_buffer(&self.places, 0, bytemuck::cast_slice(&places));
        self.window = window;
        Ok(())
    }

    fn record_encoder_pass(&self, pass: &mut wgpu::ComputePass<'_>, marks: &mut Marks<'_>) {
        let Window { frames, t, .. } = self.window;
        for (steps, rows) in self.steps.iter().zip([frames, frames / 2, t]) {
            ops::run(steps, pass, rows, marks);
        }
    }

    fn record_cross_kv_failure(&mut self, error: &str) {
        self.cross_kv_failures = self.cross_kv_failures.saturating_add(1);
        if self.cross_kv_failures >= MAX_CROSS_KV_FAILURES && !self.cross_kv_disabled {
            self.cross_kv_disabled = true;
            if let Some(cross) = self.cross_kv.as_mut() {
                cross.staging = None;
            }
            super::log_fallback(&format!(
                "audio encoder cross_kv failed {MAX_CROSS_KV_FAILURES} times ({error}); disabling fused cross_kv"
            ));
        }
    }

    fn run_cross_kv_checked(&mut self, mel: &[f32]) -> Result<Encoded, String> {
        if self.cross_kv.is_none() {
            return Err("audio encoder cross_kv is not attached".into());
        }
        if self.cross_kv_disabled {
            return Err("audio encoder cross_kv is disabled".into());
        }
        #[cfg(test)]
        if self.fail_next_cross_kv {
            self.fail_next_cross_kv = false;
            let error = "simulated audio encoder cross_kv failure".to_string();
            self.record_cross_kv_failure(&error);
            return Err(error);
        }
        match self.run_internal(mel, true) {
            Ok(buf) => {
                self.cross_kv_failures = 0;
                Ok(buf)
            }
            Err(error) => {
                self.record_cross_kv_failure(&error);
                Err(error)
            }
        }
    }

    fn run_resident(
        &mut self,
        mel: &[f32],
        before: impl FnOnce(u32, Option<Counts>),
        mut after: impl FnMut(&mut wgpu::ComputePass<'_>, usize),
    ) -> Result<(), String> {
        let scopes = super::push_scopes(&self.device);
        if let Err(error) = self.set_window(mel) {
            return super::pop_scopes(scopes).and(Err(error));
        }
        before(self.window.t, self.window.counts);
        let cross = self.cross_kv.as_ref().ok_or("cross_kv is not attached")?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let stamps = Stamps::new(&self.device, self.profile);
        let mut marks = stamps.marks();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.record_encoder_pass(&mut pass, &mut marks);
            for (layer, gemm) in cross.layers.iter().enumerate() {
                gemm.dispatch(&mut pass, self.window.t, &mut marks);
                marks.at(&mut pass, "pack");
                after(&mut pass, layer);
            }
            marks.at(&mut pass, "end");
        }
        let names = marks.into_names();
        stamps.submit(&self.device, &self.queue, encoder, &names);
        super::pop_scopes(scopes)
    }

    fn run_internal(&mut self, mel: &[f32], want_cross_kv: bool) -> Result<Encoded, String> {
        if want_cross_kv && self.cross_kv_disabled {
            return Err("audio encoder cross_kv is disabled".into());
        }
        if want_cross_kv && self.cross_kv.is_none() {
            return Err("audio encoder cross_kv is not attached".into());
        }
        let scopes = super::push_scopes(&self.device);
        if let Err(error) = self.set_window(mel) {
            return super::pop_scopes(scopes).and(Err(error));
        }
        let cells = self.window.t as usize * self.cfg.d as usize;
        let (kv_bytes, most, read_elems) = match &self.cross_kv {
            Some(cross) if want_cross_kv => (
                8 * cells as u64,
                cross.total_bytes,
                2 * cells * cross.layers.len(),
            ),
            _ => {
                let whole = u64::from(self.cfg.positions) * u64::from(self.cfg.d) * 4;
                (0, whole, cells)
            }
        };
        let read_bytes = 4 * read_elems as u64;
        let kept = match &mut self.cross_kv {
            Some(cross) if want_cross_kv => cross.staging.take(),
            _ => self.staging.take(),
        };
        let staging = kept.unwrap_or_else(|| readback(&self.device, most));

        let mut encoder = self.device.create_command_encoder(&Default::default());
        let stamps = Stamps::new(&self.device, self.profile);
        let mut marks = stamps.marks();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.record_encoder_pass(&mut pass, &mut marks);
        }
        let cross = self.cross_kv.as_ref().filter(|_| want_cross_kv);
        for (i, product) in cross.iter().flat_map(|cross| &cross.layers).enumerate() {
            product.dispatch(
                &mut encoder.begin_compute_pass(&Default::default()),
                self.window.t,
                &mut marks,
            );
            let to = i as u64 * kv_bytes;
            encoder.copy_buffer_to_buffer(&self.wide, 0, &staging, to, kv_bytes);
        }
        if cross.is_none() {
            encoder.copy_buffer_to_buffer(&self.buf1, 0, &staging, 0, read_bytes);
        }
        marks.at(&mut encoder.begin_compute_pass(&Default::default()), "end");
        let names = marks.into_names();
        stamps.submit(&self.device, &self.queue, encoder, &names);
        let out = read_buf(&staging, read_bytes, read_elems);
        let scope_res = super::pop_scopes(scopes);
        if out.is_ok() && scope_res.is_ok() {
            if want_cross_kv {
                if let Some(cross) = self.cross_kv.as_mut() {
                    cross.staging = Some(staging);
                }
            } else {
                self.staging = Some(staging);
            }
        }
        scope_res?;
        Ok(Encoded {
            values: out?,
            counts: self.window.counts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::buf::Buf;
    use crate::cpu::fgemm;
    use crate::gpu::{gpu_required, test_gpu, Layer, Upload};
    use crate::layers::{add_into, attention, conv_columns, Gelu, Norm};

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        bits * 2.0 - 1.0
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
        assert_eq!(got.len(), want.len(), "{tag}: length mismatch");
        let mut worst = 0.0f32;
        let mut worst_at = 0usize;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(!g.is_nan() && g.is_finite(), "{tag}: bad output {g} at {i}");
            let diff = (g - w).abs();
            if diff > worst {
                worst = diff;
                worst_at = i;
            }
        }
        assert!(
            worst <= tol,
            "{tag}: max abs diff {worst} > {tol} at {worst_at} (got={}, want={})",
            got[worst_at],
            want[worst_at]
        );
    }

    fn rand_vec(seed: &mut u64, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| lcg(seed) * scale).collect()
    }

    fn rand_norm(seed: &mut u64, d: usize, eps: f32) -> Norm {
        let w = (0..d).map(|_| 0.8 + lcg(seed) * 0.3).collect();
        let b = rand_vec(seed, d, 0.1);
        Norm::new(w, b, eps)
    }

    fn run_single_shader(
        gpu: &WgpuGpu,
        src: &str,
        entry: &'static str,
        x: &[f32],
        out_cells: usize,
        params: [u32; 8],
        grid: (u32, u32),
    ) -> Result<Buf, String> {
        let device = gpu.device();
        let op = Op::new(gpu, "rw", src, entry)?;
        let x_buf = gpu.upload("ae-test-x", bytemuck::cast_slice(x))?;
        let out_bytes = out_cells as u64 * 4;
        let out_buf = storage(device, "ae-test-out", 4 * out_cells)?;
        let staging = readback(device, out_bytes);
        let mut constants = Params::new(gpu, 1)?;
        constants.set(0, params);
        constants.write(gpu.queue());
        let group = op.bind(gpu, [&x_buf, &out_buf], (&constants.buffer, 0));
        let scopes = super::super::push_scopes(device);
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(entry) });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(entry),
                timestamp_writes: None,
            });
            op.run(&mut pass, &group, grid);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
        gpu.flush_uploads();
        gpu.queue().submit([encoder.finish()]);
        let result = read_buf(&staging, out_bytes, out_cells);
        super::super::pop_scopes(scopes)?;
        result
    }

    struct CpuLayer {
        norm_attn: Norm,
        qkv_w: Vec<f32>,
        qkv_b: Option<Vec<f32>>,
        out_w: Vec<f32>,
        out_b: Option<Vec<f32>>,
        norm_ffn: Norm,
        fc1_w: Vec<f32>,
        fc1_b: Option<Vec<f32>>,
        fc2_w: Vec<f32>,
        fc2_b: Option<Vec<f32>>,
    }

    fn cpu_conv_stem(
        mel: &[f32],
        frames: usize,
        mels: usize,
        t: usize,
        d: usize,
        c1: (&[f32], Option<&[f32]>),
        c2: (&[f32], Option<&[f32]>),
    ) -> Buf {
        let mut h = {
            let cols = conv_columns(mel, (frames, mels), (3, 1, 1), frames);
            fgemm::matmul_then(&cols, frames, 3 * mels, c1.0, d, c1.1, false)
        };
        Gelu::Exact.apply(&mut h, d);
        let cols = conv_columns(&h, (frames, d), (3, 2, 1), t);
        let mut out = fgemm::matmul_then(&cols, t, 3 * d, c2.0, d, c2.1, false);
        Gelu::Exact.apply(&mut out, d);
        out
    }

    fn cpu_layers_ref(
        stem: &mut [f32],
        embed_positions: &[f32],
        layers: &[CpuLayer],
        final_norm: &Norm,
        (t, d, heads, ffn): (usize, usize, usize, usize),
    ) -> Buf {
        let mut normed = layers[0].norm_attn.residual(stem, embed_positions, 1.0);
        for (i, layer) in layers.iter().enumerate() {
            let qkv = fgemm::matmul_then(
                &normed,
                t,
                d,
                &layer.qkv_w,
                3 * d,
                layer.qkv_b.as_deref(),
                false,
            );
            let att = attention(
                (&qkv, 3 * d),
                (&qkv[d..], 3 * d),
                (&qkv[2 * d..], 3 * d),
                (t, t),
                (d, heads, heads),
                false,
            );
            let att_out =
                fgemm::matmul_then(&att, t, d, &layer.out_w, d, layer.out_b.as_deref(), false);
            let normed_ffn = layer.norm_ffn.residual(stem, &att_out, 1.0);
            let mut hidden = fgemm::matmul_then(
                &normed_ffn,
                t,
                d,
                &layer.fc1_w,
                ffn,
                layer.fc1_b.as_deref(),
                false,
            );
            Gelu::Exact.apply(&mut hidden, ffn);
            let ffn_out = fgemm::matmul_then(
                &hidden,
                t,
                ffn,
                &layer.fc2_w,
                d,
                layer.fc2_b.as_deref(),
                false,
            );
            normed = match layers.get(i + 1) {
                Some(next) => next.norm_attn.residual(stem, &ffn_out, 1.0),
                None => final_norm.residual(stem, &ffn_out, 1.0),
            };
        }
        normed
    }

    fn make_f32_layer(seed: &mut u64, d: usize, ffn: usize, eps: f32) -> (CpuLayer, [Layer; 4]) {
        let qkv_w = rand_vec(seed, 3 * d * d, 0.15);
        let qkv_b = rand_vec(seed, 3 * d, 0.05);
        let out_w = rand_vec(seed, d * d, 0.15);
        let out_b = rand_vec(seed, d, 0.05);
        let fc1_w = rand_vec(seed, ffn * d, 0.12);
        let fc1_b = rand_vec(seed, ffn, 0.05);
        let fc2_w = rand_vec(seed, d * ffn, 0.12);
        let fc2_b = rand_vec(seed, d, 0.05);
        let gpu = [
            Layer::f32(3 * d, d, &qkv_w, Some(&qkv_b), Upload::AtLoad).unwrap(),
            Layer::f32(d, d, &out_w, Some(&out_b), Upload::AtLoad).unwrap(),
            Layer::f32(ffn, d, &fc1_w, Some(&fc1_b), Upload::AtLoad).unwrap(),
            Layer::f32(d, ffn, &fc2_w, Some(&fc2_b), Upload::AtLoad).unwrap(),
        ];
        let cpu = CpuLayer {
            norm_attn: rand_norm(seed, d, eps),
            qkv_w,
            qkv_b: Some(qkv_b),
            out_w,
            out_b: Some(out_b),
            norm_ffn: rand_norm(seed, d, eps),
            fc1_w,
            fc1_b: Some(fc1_b),
            fc2_w,
            fc2_b: Some(fc2_b),
        };
        (cpu, gpu)
    }

    fn require_gelu(tag: &str) -> Option<&'static WgpuGpu> {
        let gpu = test_gpu(false)?;
        if gpu.gelu_pipeline().is_none() {
            assert!(
                !gpu_required(),
                "expected exact GELU pipeline on {} for {tag}",
                gpu.path()
            );
            return None;
        }
        super::super::FAILURES.store(0, std::sync::atomic::Ordering::SeqCst);
        Some(gpu)
    }

    #[test]
    fn flash_attn_matches_cpu_with_non_multiple_tail() {
        let _guard = super::super::test_lock();
        let Some(gpu) = test_gpu(false) else { return };
        super::super::FAILURES.store(0, std::sync::atomic::Ordering::SeqCst);
        let mut seed = 0xa11c_e001_5eed_1234u64;
        for (t, heads, scale_in) in [
            (1500usize, 6usize, 2.5f32),
            (37, 3, 6.0),
            (33, 2, 5.0),
            (1, 2, 4.0),
        ] {
            let d = heads * HEAD_DIM as usize;
            let qkv = rand_vec(&mut seed, t * 3 * d, scale_in);
            let scale = 1.0 / (HEAD_DIM as f32).sqrt();
            let shape = [t, d, heads].map(|n| n as u32);
            let params = [shape[0], shape[1], shape[2], scale.to_bits(), 0, 0, 0, 0];
            let got = super::super::try_run(|| {
                run_single_shader(
                    gpu,
                    include_str!("shaders/encoder/flash_attn.wgsl"),
                    "flash_attn",
                    &qkv,
                    t * d,
                    params,
                    ((t as u32).div_ceil(FLASH_BR), heads as u32),
                )
            })
            .expect("flash_attn GPU execution failed");
            let want = attention(
                (&qkv, 3 * d),
                (&qkv[d..], 3 * d),
                (&qkv[2 * d..], 3 * d),
                (t, t),
                (d, heads, heads),
                false,
            );
            assert_close(
                &got,
                &want,
                1e-4,
                &format!("flash_attn t={t} heads={heads}"),
            );
        }
        assert_eq!(
            super::super::FAILURES.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn conv_columns_matches_cpu() {
        let _guard = super::super::test_lock();
        let Some(gpu) = test_gpu(false) else { return };
        super::super::FAILURES.store(0, std::sync::atomic::Ordering::SeqCst);
        let limit = gpu.device().limits().max_compute_workgroups_per_dimension;
        let mut seed = 0xc011_ca11_5eed_4321u64;
        for (frames, channels, out_frames, stride, grid_x) in [
            (3000usize, 80usize, 3000usize, 1usize, None),
            (3000, 192, 1500, 2, None),
            (37, 80, 19, 2, Some(3u32)),
        ] {
            let x = rand_vec(&mut seed, frames * channels, 2.0);
            let groups = ((out_frames * channels) as u32).div_ceil(256).max(1);
            let gx = grid_x.unwrap_or_else(|| groups.min(limit)).max(1);
            let shape = [frames, channels, out_frames, stride].map(|n| n as u32);
            let params = [shape[0], shape[1], shape[2], shape[3], gx, 0, 0, 0];
            let got = super::super::try_run(|| {
                run_single_shader(
                    gpu,
                    include_str!("shaders/encoder/conv_columns.wgsl"),
                    "conv_columns",
                    &x,
                    out_frames * channels * 3,
                    params,
                    (gx, groups.div_ceil(gx)),
                )
            })
            .expect("conv_columns GPU execution failed");
            let want = conv_columns(&x, (frames, channels), (3, stride, 1), out_frames);
            assert_close(
                &got,
                &want,
                0.0,
                &format!("conv_columns frames={frames} channels={channels} stride={stride}"),
            );
        }
        assert_eq!(
            super::super::FAILURES.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn resident_audio_encoder_matches_cpu() {
        let _guard = super::super::test_lock();
        if require_gelu("audio_encoder test").is_none() {
            return;
        }
        let (mels, t, d, heads, ffn, eps) = (80, 1500, 192, 3, 768, 1e-5f32);
        let frames = 2 * t;
        let mut seed = 0xdead_beef_cafe_7777u64;
        let mel = rand_vec(&mut seed, frames * mels, 0.5);
        let (conv1_w, conv1_b) = (
            rand_vec(&mut seed, d * 3 * mels, 0.1),
            rand_vec(&mut seed, d, 0.05),
        );
        let (conv2_w, conv2_b) = (
            rand_vec(&mut seed, d * 3 * d, 0.08),
            rand_vec(&mut seed, d, 0.05),
        );
        let embed_positions = rand_vec(&mut seed, t * d, 0.25);
        let final_norm = rand_norm(&mut seed, d, eps);
        let conv1_gpu = Layer::f32(d, 3 * mels, &conv1_w, Some(&conv1_b), Upload::AtLoad).unwrap();
        let conv2_gpu = Layer::f32(d, 3 * d, &conv2_w, Some(&conv2_b), Upload::AtLoad).unwrap();
        let built: Vec<_> = (0..2)
            .map(|_| make_f32_layer(&mut seed, d, ffn, eps))
            .collect();
        let uploads = built
            .iter()
            .map(|(c, g)| LayerUpload {
                norm_attn: (c.norm_attn.weight(), c.norm_attn.bias(), c.norm_attn.eps()),
                norm_ffn: (c.norm_ffn.weight(), c.norm_ffn.bias(), c.norm_ffn.eps()),
                qkv: Mat::from_layer(&g[0]),
                out: Mat::from_layer(&g[1]),
                fc1: Mat::from_layer(&g[2]),
                fc2: Mat::from_layer(&g[3]),
            })
            .collect();
        let cfg = Cfg {
            mels: mels as u32,
            d: d as u32,
            heads: heads as u32,
            ffn: ffn as u32,
            positions: t as u32,
            keep: 1,
        };
        let fn_t = (final_norm.weight(), final_norm.bias(), final_norm.eps());
        let encoder = AudioEncoder::build(
            Cfg { ..cfg },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            uploads,
            fn_t,
        )
        .expect("build resident audio encoder");

        let got = encoder
            .encode(&mel)
            .expect("encode resident audio encoder")
            .values;
        let mut want = cpu_conv_stem(
            &mel,
            frames,
            mels,
            t,
            d,
            (&conv1_w, Some(&conv1_b)),
            (&conv2_w, Some(&conv2_b)),
        );
        let stem_out = want.to_vec();
        let owned_layers: Vec<CpuLayer> = built.into_iter().map(|(c, _)| c).collect();
        let normed = cpu_layers_ref(
            &mut want,
            &embed_positions,
            &owned_layers,
            &final_norm,
            (t, d, heads, ffn),
        );
        assert_close(&got, &normed, 1e-3, "resident_audio_encoder_2layer");

        let empty = AudioEncoder::build(
            Cfg { ..cfg },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            Vec::new(),
            fn_t,
        )
        .expect("build empty audio encoder");
        let got_empty = empty
            .encode(&mel)
            .expect("encode empty audio encoder")
            .values;
        let mut want_empty = stem_out;
        add_into(&mut want_empty, &embed_positions);
        assert_close(
            &got_empty,
            &final_norm.apply(&want_empty, d),
            1e-4,
            "resident_audio_encoder_0layer",
        );
        assert!(empty.encode(&mel[..mel.len() - 1]).is_err());

        let bad_c1 = Layer::f32(
            128,
            3 * mels,
            &vec![0.0; 128 * 3 * mels],
            None,
            Upload::AtLoad,
        )
        .unwrap();
        let bad_c2 = Layer::f32(
            128,
            3 * 128,
            &vec![0.0; 128 * 3 * 128],
            None,
            Upload::AtLoad,
        )
        .unwrap();
        assert!(AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: 128,
                heads: 4,
                ffn: 512,
                positions: 16,
                keep: 1,
            },
            Mat::from_layer(&bad_c1),
            Mat::from_layer(&bad_c2),
            &vec![0.0; 16 * 128],
            Vec::new(),
            (&vec![1.0; 128], &vec![0.0; 128], eps),
        )
        .is_err());
        assert!(AudioEncoder::build(
            Cfg { mels: 0, ..cfg },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            Vec::new(),
            fn_t,
        )
        .is_err());
        assert!(AudioEncoder::build(
            Cfg { ..cfg },
            Mat::from_layer(&conv2_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            Vec::new(),
            fn_t,
        )
        .is_err());
        assert_eq!(
            super::super::FAILURES.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn resident_audio_encoder_cross_kv_matches_separate_encode() {
        let _guard = super::super::test_lock();
        if require_gelu("audio_encoder cross_kv test").is_none() {
            return;
        }
        let (mels, t, d, heads, ffn, eps) = (80, 65, 128, 2, 512, 1e-5f32);
        let frames = 2 * t;
        let mut seed = 0xfeed_face_cafe_2026u64;
        let mel = rand_vec(&mut seed, frames * mels, 0.5);
        let (conv1_w, conv1_b) = (
            rand_vec(&mut seed, d * 3 * mels, 0.1),
            rand_vec(&mut seed, d, 0.05),
        );
        let (conv2_w, conv2_b) = (
            rand_vec(&mut seed, d * 3 * d, 0.08),
            rand_vec(&mut seed, d, 0.05),
        );
        let embed_positions = rand_vec(&mut seed, t * d, 0.25);
        let final_norm = rand_norm(&mut seed, d, eps);
        let conv1_gpu = Layer::f32(d, 3 * mels, &conv1_w, Some(&conv1_b), Upload::AtLoad).unwrap();
        let conv2_gpu = Layer::f32(d, 3 * d, &conv2_w, Some(&conv2_b), Upload::AtLoad).unwrap();
        let (c0, g0) = make_f32_layer(&mut seed, d, ffn, eps);
        let encoder = AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: d as u32,
                heads: heads as u32,
                ffn: ffn as u32,
                positions: t as u32,
                keep: 1,
            },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            vec![LayerUpload {
                norm_attn: (
                    c0.norm_attn.weight(),
                    c0.norm_attn.bias(),
                    c0.norm_attn.eps(),
                ),
                norm_ffn: (c0.norm_ffn.weight(), c0.norm_ffn.bias(), c0.norm_ffn.eps()),
                qkv: Mat::from_layer(&g0[0]),
                out: Mat::from_layer(&g0[1]),
                fc1: Mat::from_layer(&g0[2]),
                fc2: Mat::from_layer(&g0[3]),
            }],
            (final_norm.weight(), final_norm.bias(), final_norm.eps()),
        )
        .expect("build audio encoder");
        assert!(!encoder.has_cross_kv());
        assert!(encoder.encode_cross_kv(&mel).is_err());

        let (ck0_w, ck0_b) = (
            rand_vec(&mut seed, 2 * d * d, 0.14),
            rand_vec(&mut seed, 2 * d, 0.05),
        );
        let f16_pair = |seed: &mut u64| {
            let bits: Vec<u16> = rand_vec(seed, 2 * d * d, 0.14)
                .into_iter()
                .map(crate::cpu::tensors::f32_to_f16)
                .collect();
            let f32s: Vec<f32> = bits
                .iter()
                .map(|&h| crate::cpu::tensors::f16_to_f32(h))
                .collect();
            (bits, f32s)
        };
        let (ck1_bits, ck1_w) = f16_pair(&mut seed);
        let (ck2_bits, ck2_w) = f16_pair(&mut seed);
        let ck2_b = rand_vec(&mut seed, 2 * d, 0.05);
        let ck0 = Layer::f32(2 * d, d, &ck0_w, Some(&ck0_b), Upload::AtLoad).unwrap();
        let ck1 = Layer::f16_bits(2 * d, d, &ck1_bits, None, Upload::AtLoad).unwrap();
        let ck2 = Layer::f16_bits(2 * d, d, &ck2_bits, Some(&ck2_b), Upload::AtLoad).unwrap();

        let wrong_n = Layer::f32(d, d, &vec![0.0; d * d], None, Upload::AtLoad).unwrap();
        let wrong_k = Layer::f32(
            2 * d,
            d + 4,
            &vec![0.0; 2 * d * (d + 4)],
            None,
            Upload::AtLoad,
        )
        .unwrap();
        for bad in [&wrong_n, &wrong_k] {
            assert!(encoder.attach_cross_kv(vec![Mat::from_layer(bad)]).is_err());
            assert!(!encoder.has_cross_kv());
        }
        if let Ok(tl) = Layer::ternary(
            2 * d,
            d,
            &vec![0x5555_5555u32; 2 * d * (d / 16)],
            &vec![1.0f32; 2 * d * (d / 128)],
            None,
        ) {
            assert!(encoder.attach_cross_kv(vec![Mat::from_layer(&tl)]).is_err());
            assert!(!encoder.has_cross_kv());
        }

        let sep_enc = encoder.encode(&mel).expect("separate encode").values;
        encoder
            .attach_cross_kv(vec![
                Mat::from_layer(&ck0),
                Mat::from_layer(&ck1),
                Mat::from_layer(&ck2),
            ])
            .expect("attach cross_kv");
        assert!(encoder.has_cross_kv());
        assert!(encoder
            .attach_cross_kv(vec![Mat::from_layer(&wrong_n)])
            .is_err());
        assert!(encoder.has_cross_kv());
        assert!(encoder.encode_cross_kv(&mel[..mel.len() - 1]).is_err());

        let fused = encoder
            .encode_cross_kv(&mel)
            .expect("encode_cross_kv")
            .values;
        let kv_len = t * 2 * d;
        assert_eq!(fused.len(), 3 * kv_len);
        for (i, ck) in [&ck0, &ck1, &ck2].into_iter().enumerate() {
            let sep = ck.forward(&sep_enc, t, false).expect("sep ck");
            assert_close(
                &fused[i * kv_len..(i + 1) * kv_len],
                &sep,
                1e-4,
                &format!("cross_kv_gpu_layer{i}"),
            );
        }

        let mut stem = cpu_conv_stem(
            &mel,
            frames,
            mels,
            t,
            d,
            (&conv1_w, Some(&conv1_b)),
            (&conv2_w, Some(&conv2_b)),
        );
        let cpu_enc = cpu_layers_ref(
            &mut stem,
            &embed_positions,
            &[c0],
            &final_norm,
            (t, d, heads, ffn),
        );
        for (i, (w, b)) in [
            (&ck0_w, Some(ck0_b.as_slice())),
            (&ck1_w, None),
            (&ck2_w, Some(ck2_b.as_slice())),
        ]
        .into_iter()
        .enumerate()
        {
            let cpu = fgemm::matmul_then(&cpu_enc, t, d, w, 2 * d, b, false);
            assert_close(
                &fused[i * kv_len..(i + 1) * kv_len],
                &cpu,
                2e-3,
                &format!("cross_kv_cpu_layer{i}"),
            );
        }

        assert_close(
            &encoder.encode(&mel).unwrap().values,
            &sep_enc,
            1e-6,
            "encode_while_attached",
        );
        encoder
            .attach_cross_kv(Vec::new())
            .expect("detach cross_kv");
        assert!(!encoder.has_cross_kv());
        assert!(encoder.encode_cross_kv(&mel).is_err());
        assert_close(
            &encoder.encode(&mel).unwrap().values,
            &sep_enc,
            1e-6,
            "encode_after_detach",
        );
        assert_eq!(
            super::super::FAILURES.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn resident_audio_encoder_cross_kv_disables_after_three_failures() {
        use std::sync::atomic::Ordering;
        let _guard = super::super::test_lock();
        if require_gelu("audio_encoder cross_kv failure-latch test").is_none() {
            return;
        }
        let (mels, t, d, heads, ffn, eps) = (80, 16, 64, 1, 256, 1e-5f32);
        let mut seed = 0x9988_7766_5544_3322u64;
        let mel = rand_vec(&mut seed, 2 * t * mels, 0.5);
        let conv1_gpu = Layer::f32(
            d,
            3 * mels,
            &rand_vec(&mut seed, d * 3 * mels, 0.1),
            None,
            Upload::AtLoad,
        )
        .unwrap();
        let conv2_gpu = Layer::f32(
            d,
            3 * d,
            &rand_vec(&mut seed, d * 3 * d, 0.1),
            None,
            Upload::AtLoad,
        )
        .unwrap();
        let embed_positions = rand_vec(&mut seed, t * d, 0.2);
        let final_norm = Norm::new(vec![1.0; d], vec![0.0; d], eps);
        let encoder = AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: d as u32,
                heads: heads as u32,
                ffn: ffn as u32,
                positions: t as u32,
                keep: 1,
            },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            Vec::new(),
            (final_norm.weight(), final_norm.bias(), final_norm.eps()),
        )
        .expect("build audio encoder");

        super::super::FAILURES.store(1, Ordering::SeqCst);
        assert!(encoder.try_encode_cross_kv(&mel).is_none());
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 1);
        super::super::FAILURES.store(0, Ordering::SeqCst);

        let ck0 = Layer::f32(
            2 * d,
            d,
            &rand_vec(&mut seed, 2 * d * d, 0.1),
            None,
            Upload::AtLoad,
        )
        .unwrap();
        encoder
            .attach_cross_kv(vec![Mat::from_layer(&ck0)])
            .expect("attach cross_kv");
        assert!(encoder.cross_kv_available() && encoder.has_cross_kv_staging());

        for step in 0..MAX_CROSS_KV_FAILURES {
            encoder.fail_next_cross_kv();
            assert!(encoder.try_encode_cross_kv(&mel).is_none());
            assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 1);
            let expect_available = step + 1 < MAX_CROSS_KV_FAILURES;
            assert_eq!(encoder.cross_kv_available(), expect_available);
            if !expect_available {
                assert!(!encoder.has_cross_kv_staging());
                assert!(encoder.try_encode_cross_kv(&mel).is_none());
                assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 1);
            }
            let _fallback = super::super::try_run(|| encoder.encode(&mel))
                .expect("fallback encode")
                .values;
            assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 0);
            assert_eq!(encoder.cross_kv_available(), expect_available);
        }

        assert!(!encoder.cross_kv_available());
        assert!(encoder.encode_cross_kv(&mel).is_err());
        assert!(encoder.try_encode_cross_kv(&mel).is_none());
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 0);
        super::super::FAILURES.store(1, Ordering::SeqCst);
        assert!(encoder.try_encode_cross_kv(&mel).is_none());
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 1);
        super::super::FAILURES.store(0, Ordering::SeqCst);

        let enc_out = encoder.encode(&mel).expect("encode after disable").values;
        assert!(!encoder.cross_kv_available());
        encoder
            .attach_cross_kv(vec![Mat::from_layer(&ck0)])
            .expect("reattach cross_kv");
        assert!(encoder.cross_kv_available() && encoder.has_cross_kv_staging());
        let fused = encoder
            .try_encode_cross_kv(&mel)
            .expect("try_encode_cross_kv after reattach")
            .values;
        assert_close(
            &fused,
            &ck0.forward(&enc_out, t, false).unwrap(),
            1e-4,
            "reattached_cross_kv",
        );
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn resident_audio_encoder_int8_and_cross_kv_match_cpu() {
        use crate::cpu::int8::Int8;
        use std::sync::atomic::Ordering;
        let _guard = super::super::test_lock();
        let Some(gpu) = require_gelu("audio_encoder int8 test") else {
            return;
        };
        assert!(
            gpu.tiled(MatKind::Int8, 64).is_some(),
            "tiled_int8 unavailable on {}",
            gpu.path()
        );
        let round_f16 = |w: Vec<f32>| -> Vec<f32> {
            if gpu.tiled(MatKind::Int8, 64).is_some_and(|tiled| tiled.half) {
                w.into_iter()
                    .map(|v| crate::cpu::tensors::f16_to_f32(crate::cpu::tensors::f32_to_f16(v)))
                    .collect()
            } else {
                w
            }
        };
        let make_i8_bytes = |seed: &mut u64,
                             n: usize,
                             k: usize,
                             lo: i32,
                             bias: Option<&[f32]>|
         -> (Vec<f32>, Layer) {
            let codes: Vec<i8> = (0..n * k)
                .map(|_| ((lcg(seed) * 127.0).round() as i32).clamp(lo, 127) as i8)
                .collect();
            let scales: Vec<f32> = (0..n * (k / 32))
                .map(|_| lcg(seed).abs() * 0.02 + 1e-4)
                .collect();
            let w = round_f16(
                (0..n * k)
                    .map(|i| f32::from(codes[i]) * scales[(i / k) * (k / 32) + (i % k) / 32])
                    .collect(),
            );
            (
                w,
                Layer::int8_bytes(n, k, 32, &codes, &scales, bias, Upload::AtLoad).unwrap(),
            )
        };
        let make_i8_quant = |seed: &mut u64,
                             n: usize,
                             k: usize,
                             scale: f32,
                             bias: Option<&[f32]>|
         -> (Vec<f32>, Layer) {
            let raw = rand_vec(seed, n * k, scale);
            let q = crate::cpu::store::in_turn(|| {
                Int8::quantize(n, k, |r, dst| dst.copy_from_slice(&raw[r * k..(r + 1) * k]))
            });
            let (words, scales) = q.unpack_row_major_i8();
            (
                round_f16(q.dequant_f32()),
                Layer::int8_words(n, k, q.group(), &words, &scales, bias, Upload::AtLoad).unwrap(),
            )
        };

        let (mels, t, d, heads, ffn, eps) = (80, 37, 128, 2, 512, 1e-5f32);
        let frames = 2 * t;
        let mut seed = 0x1a87_cafe_babe_3210u64;
        let mel = rand_vec(&mut seed, frames * mels, 0.5);
        let (conv1_w, conv1_b) = (
            rand_vec(&mut seed, d * 3 * mels, 0.1),
            rand_vec(&mut seed, d, 0.05),
        );
        let conv1_gpu = Layer::f32(d, 3 * mels, &conv1_w, Some(&conv1_b), Upload::AtLoad).unwrap();
        let conv2_b = rand_vec(&mut seed, d, 0.05);
        let (conv2_w, conv2_gpu) = make_i8_bytes(&mut seed, d, 3 * d, -127, Some(&conv2_b));
        let embed_positions = rand_vec(&mut seed, t * d, 0.25);
        let (final_norm, norm_attn, norm_ffn) = (
            rand_norm(&mut seed, d, eps),
            rand_norm(&mut seed, d, eps),
            rand_norm(&mut seed, d, eps),
        );
        let qkv_b = rand_vec(&mut seed, 3 * d, 0.05);
        let (qkv_w, qkv_gpu) = make_i8_quant(&mut seed, 3 * d, d, 0.15, Some(&qkv_b));
        let out_b = rand_vec(&mut seed, d, 0.05);
        let (out_w, out_gpu) = make_i8_bytes(&mut seed, d, d, -128, Some(&out_b));
        let (fc1_w, fc1_gpu) = make_i8_quant(&mut seed, ffn, d, 0.12, None);
        let fc2_codes: Vec<i8> = (0..d * ffn)
            .map(|_| ((lcg(&mut seed) * 127.0).round() as i32).clamp(-127, 127) as i8)
            .collect();
        let fc2_scales_raw: Vec<f32> = (0..d * (ffn / 32))
            .map(|_| lcg(&mut seed).abs() * 0.02 + 1e-4)
            .collect();
        let fc2_b = rand_vec(&mut seed, d, 0.05);
        let fc2_i8 =
            crate::cpu::store::in_turn(|| Int8::from_q8_0(d, ffn, &fc2_codes, &fc2_scales_raw));
        let (fc2_words, fc2_scales) = fc2_i8.unpack_row_major_i8();
        let fc2_w = round_f16(fc2_i8.dequant_f32());
        let fc2_gpu = Layer::int8_words(
            d,
            ffn,
            fc2_i8.group(),
            &fc2_words,
            &fc2_scales,
            Some(&fc2_b),
            Upload::AtLoad,
        )
        .unwrap();

        let encoder = AudioEncoder::build(
            Cfg {
                mels: mels as u32,
                d: d as u32,
                heads: heads as u32,
                ffn: ffn as u32,
                positions: t as u32,
                keep: 1,
            },
            Mat::from_layer(&conv1_gpu),
            Mat::from_layer(&conv2_gpu),
            &embed_positions,
            vec![LayerUpload {
                norm_attn: (norm_attn.weight(), norm_attn.bias(), norm_attn.eps()),
                norm_ffn: (norm_ffn.weight(), norm_ffn.bias(), norm_ffn.eps()),
                qkv: Mat::from_layer(&qkv_gpu),
                out: Mat::from_layer(&out_gpu),
                fc1: Mat::from_layer(&fc1_gpu),
                fc2: Mat::from_layer(&fc2_gpu),
            }],
            (final_norm.weight(), final_norm.bias(), final_norm.eps()),
        )
        .expect("build int8 audio encoder");

        let ck0_b = rand_vec(&mut seed, 2 * d, 0.05);
        let (ck0_w, ck0_gpu) = make_i8_quant(&mut seed, 2 * d, d, 0.14, Some(&ck0_b));
        let (ck1_w, ck1_gpu) = make_i8_bytes(&mut seed, 2 * d, d, -128, None);
        encoder
            .attach_cross_kv(vec![Mat::from_layer(&ck0_gpu), Mat::from_layer(&ck1_gpu)])
            .expect("attach int8 cross_kv");

        let gpu_enc = encoder.encode(&mel).expect("encode int8").values;
        let gpu_fused = encoder
            .encode_cross_kv(&mel)
            .expect("encode_cross_kv int8")
            .values;
        let kv_len = t * 2 * d;
        assert_eq!(gpu_fused.len(), 2 * kv_len);

        let mut stem = cpu_conv_stem(
            &mel,
            frames,
            mels,
            t,
            d,
            (&conv1_w, Some(&conv1_b)),
            (&conv2_w, Some(&conv2_b)),
        );
        let layer = CpuLayer {
            norm_attn,
            qkv_w,
            qkv_b: Some(qkv_b),
            out_w,
            out_b: Some(out_b),
            norm_ffn,
            fc1_w,
            fc1_b: None,
            fc2_w,
            fc2_b: Some(fc2_b),
        };
        let cpu_enc = cpu_layers_ref(
            &mut stem,
            &embed_positions,
            &[layer],
            &final_norm,
            (t, d, heads, ffn),
        );
        // The reference has f32 activations. `int8_dot` quantizes them, and has
        // its own test with the CPU's quantized product.
        let int8_x = Gpu::get().is_ok_and(|g| !g.is_cuda() && g.wgpu().int8_dot_ops().is_some());
        let near = if int8_x { 0.2 } else { 4e-4 };
        assert_close(&gpu_enc, &cpu_enc, 5.0 * near, "int8_audio_encoder");
        assert_close(
            &gpu_fused[..kv_len],
            &fgemm::matmul_then(&cpu_enc, t, d, &ck0_w, 2 * d, Some(&ck0_b), false),
            5.0 * near,
            "int8_cross_kv_0",
        );
        assert_close(
            &gpu_fused[kv_len..],
            &fgemm::matmul_then(&cpu_enc, t, d, &ck1_w, 2 * d, None, false),
            5.0 * near,
            "int8_cross_kv_1",
        );
        assert_eq!(super::super::FAILURES.load(Ordering::SeqCst), 0);
    }
}
