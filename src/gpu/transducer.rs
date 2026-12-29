//! What runs before and after the layers of Parakeet on Vulkan and DirectX 12:
//! the subsampler, and the greedy TDT or RNNT decoder.

use super::encoder::{Mat, SubsamplingUpload, TdtUpload};
use super::host::{HostMat, Values};
use super::ops::{self, readback, storage, Groups, Marks, Op, Params, Part, Step};
use super::product::{Product, Quantized};
use super::wgpu_imp::WgpuGpu;
use super::{read_mapped, FLAG_RELU};
use crate::models::parts::fastconformer::out_len;

/// Encoder rows that one pass of the subsampler gives: 10 s of audio. The first
/// convolution of a window of 60 s takes 200 MB, more than some GPUs bind.
const ROWS: u32 = 128;
/// Encoder rows before those of a pass, for the convolutions at its edge: each
/// one needs up to 14 frames of features before its own 8.
const BEFORE: u32 = 2;
const SLOTS: usize = 7;

/// One pass of the subsampler.
struct Pass {
    /// Its first frame of features, and how many it reads.
    frame: u32,
    frames: u32,
    /// The first encoder row that it gives, how many, and the rows before
    /// them that only fill the edge.
    row: u32,
    rows: u32,
    before: u32,
}

/// The passes for `rows` encoder rows of `frames` frames.
fn passes(frames: u32, rows: u32) -> impl Iterator<Item = Pass> {
    (0..rows).step_by(ROWS as usize).map(move |row| {
        let before = row.min(BEFORE);
        let frame = 8 * (row - before);
        let last = row + ROWS >= rows;
        Pass {
            frame,
            frames: if last { frames } else { 8 * (row + ROWS) } - frame,
            row,
            rows: ROWS.min(rows - row),
            before,
        }
    })
}

/// The steps of a pass: over the rows of each convolution, and over its output.
type Steps = [Vec<Step>; 4];

pub(super) struct Subsampler {
    pad: usize,
    mels: u32,
    channels: u32,
    first: Op,
    depthwise: Op,
    flatten: Op,
    /// Weights and bias of each convolution.
    conv: [[wgpu::Buffer; 2]; 3],
    /// Two pointwise products, and the one to the width of the encoder.
    dense: [Mat; 3],
    /// What the convolutions of a pass give.
    a: wgpu::Buffer,
    b: wgpu::Buffer,
    // Slot zero always writes the single encoder input. Each batch slot
    // needs its own feature and uniform buffers until the shared submission.
    rooms: Vec<Option<Room>>,
}

/// What depends on the frames and rows that there is room for.
struct Room {
    frames: u32,
    rows: u32,
    features: wgpu::Buffer,
    params: Params,
    passes: Vec<Steps>,
}

pub(super) fn sub_specs() -> &'static [(&'static str, &'static str, &'static str)] {
    &[
        (
            "rrrw",
            include_str!("shaders/encoder/sub_conv0_relu.wgsl"),
            "sub_conv0_relu",
        ),
        (
            "rrrw",
            include_str!("shaders/encoder/sub_dw2d.wgsl"),
            "sub_dw2d",
        ),
        (
            "rw",
            include_str!("shaders/encoder/sub_flatten.wgsl"),
            "sub_flatten",
        ),
    ]
}

pub(super) fn decoder_specs(
    batched: bool,
) -> &'static [(&'static str, &'static str, &'static str)] {
    if batched {
        &[
            (
                "rrrrrrw",
                include_str!("shaders/encoder/rnnt_joint_batch.wgsl"),
                "rnnt_joint_batch",
            ),
            (
                "rrrrwww",
                include_str!("shaders/encoder/step_update.wgsl"),
                "step_update",
            ),
            (
                "rwwww",
                include_str!("shaders/encoder/tdt_init.wgsl"),
                "tdt_init",
            ),
            (
                "rrrrwww",
                include_str!("shaders/encoder/tdt_lstm_fused.wgsl"),
                "tdt_lstm_fused",
            ),
            (
                "rrrrw",
                include_str!("shaders/encoder/tdt_f16_gemv.wgsl"),
                "tdt_f16_gemv",
            ),
        ]
    } else {
        &[
            (
                "rrrrrrw",
                include_str!("shaders/encoder/tdt_joint_argmax.wgsl"),
                "tdt_joint_argmax",
            ),
            (
                "rrrrwww",
                include_str!("shaders/encoder/step_update.wgsl"),
                "step_update",
            ),
            (
                "rwwww",
                include_str!("shaders/encoder/tdt_init.wgsl"),
                "tdt_init",
            ),
            (
                "rrrrwww",
                include_str!("shaders/encoder/tdt_lstm_fused.wgsl"),
                "tdt_lstm_fused",
            ),
            (
                "rrrrw",
                include_str!("shaders/encoder/tdt_f16_gemv.wgsl"),
                "tdt_f16_gemv",
            ),
        ]
    }
}

impl Subsampler {
    pub fn new(gpu: &WgpuGpu, width: u32, u: SubsamplingUpload) -> Result<Self, String> {
        let (pad, mels, channels) = (u.pad, u.mels, u.conv[0].1.len());
        let next = |n: usize| out_len(n, pad);
        let bins = next(next(next(mels)));
        let fits = |(w, b): &(Vec<f32>, Vec<f32>), n: usize, k: usize| {
            n.checked_mul(k) == Some(w.len()) && b.len() == n
        };
        let shapes = [
            (channels, channels),
            (channels, channels),
            (width as usize, channels * bins),
        ];
        if channels == 0
            || bins == 0
            || !(1..=2).contains(&pad)
            || !u.conv.iter().all(|conv| fits(conv, channels, 9))
            || !u
                .dense
                .iter()
                .zip(shapes)
                .all(|(mat, (n, k))| fits(mat, n, k))
        {
            return Err("the subsampler has weights of another shape".into());
        }
        // The rows of a pass start at an offset of a binding.
        let limits = gpu.device().limits();
        let edge = (BEFORE as usize * channels * bins * 4) as u32;
        let aligned = edge.is_multiple_of(limits.min_storage_buffer_offset_alignment);
        let (h1, w1) = (next(8 * (ROWS + BEFORE) as usize), next(mels));
        let (h2, w2) = (next(h1), next(w1));
        let most = (h1 * w1.div_ceil(4)).max(h2 * w2);
        if !aligned
            || !mels.is_multiple_of(8)
            || most > limits.max_compute_workgroups_per_dimension as usize
        {
            return Err("the subsampler does not divide into passes on this GPU".into());
        }
        let floats = |values: &[f32]| gpu.upload("trit-sub", bytemuck::cast_slice(values));
        let conv = |i: usize| Ok::<_, String>([floats(&u.conv[i].0)?, floats(&u.conv[i].1)?]);
        let conv = [conv(0)?, conv(1)?, conv(2)?];
        let mut mats = Vec::with_capacity(3);
        for ((weight, bias), (n, k)) in u.dense.into_iter().zip(shapes) {
            let values = Values::F32(weight);
            let bias = Some(bias);
            mats.push(HostMat { n, k, values, bias }.upload()?);
        }
        let mut ops = Op::new_many(gpu, sub_specs())?.into_iter();
        let mut next = || ops.next().unwrap();
        Ok(Self {
            pad,
            mels: mels as u32,
            channels: channels as u32,
            first: next(),
            depthwise: next(),
            flatten: next(),
            conv,
            dense: mats.try_into().ok().expect("three products"),
            a: storage(gpu.device(), "trit-sub-a", 4 * h1 * w1 * channels)?,
            b: storage(gpu.device(), "trit-sub-b", 4 * h2 * w2 * channels)?,
            rooms: Vec::new(),
        })
    }

    /// The encoder rows of `frames` frames.
    pub fn rows(&self, frames: usize) -> usize {
        (0..3).fold(frames, |n, _| out_len(n, self.pad))
    }

    pub fn takes(&self, features: &[f32], frames: usize, mels: usize) -> bool {
        mels == self.mels as usize && frames.checked_mul(mels) == Some(features.len())
    }

    /// Frames and frequencies of the features of a pass, and after each of its
    /// convolutions.
    fn shape(&self, at: &Pass) -> [(u32, u32); 4] {
        let next = |n: u32| out_len(n as usize, self.pad) as u32;
        let mut shape = [(at.frames, self.mels); 4];
        for i in 1..4 {
            shape[i] = (next(shape[i - 1].0), next(shape[i - 1].1));
        }
        shape
    }

    /// Gets ready for `features`, which give `rows` rows. `out` is the input of
    /// the encoder, with room for `room` rows.
    pub fn prepare(
        &mut self,
        gpu: &WgpuGpu,
        features: &[f32],
        rows: u32,
        (out, room): (&wgpu::Buffer, u32),
    ) -> Result<(), String> {
        self.prepare_slot(gpu, features, rows, (out, room), 0)
    }

    pub(super) fn prepare_slot(
        &mut self,
        gpu: &WgpuGpu,
        features: &[f32],
        rows: u32,
        (out, room): (&wgpu::Buffer, u32),
        slot: usize,
    ) -> Result<(), String> {
        if self.rooms.len() <= slot {
            self.rooms.resize_with(slot + 1, || None);
        }
        let frames = features.len() as u32 / self.mels;
        let had = self.rooms[slot].as_ref();
        if !had.is_some_and(|had| had.frames >= frames && had.rows == room) {
            let frames = had
                .map_or(1024, |had| had.frames)
                .max(frames.next_power_of_two());
            self.rooms[slot] = Some(self.room(gpu, frames, (out, room))?);
        }
        let mut words = Vec::new();
        for at in passes(frames, rows) {
            let [(h0, w0), (h1, w1), (h2, w2), (h3, w3)] = self.shape(&at);
            let (ch, pad) = (self.channels, self.pad as u32);
            let conv = |h, w, next| [h, w, ch, pad, next, 0, 0, 0];
            let product =
                |rows, mat: &Mat, more| [rows, mat.n(), mat.k(), mat.flags() | more, 0, 0, 0, 0];
            let [first, second, last] = &self.dense;
            words.push([
                conv(h0, w0, w1),
                conv(h1, w1, w2),
                product(h2 * w2, first, FLAG_RELU),
                conv(h2, w2, w3),
                product(h3 * w3, second, FLAG_RELU),
                [h3, w3, ch, 0, 0, 0, 0, 0],
                product(at.rows, last, 0),
            ]);
        }
        let room = self.rooms[slot].as_mut().expect("made above");
        for (slot, words) in words.into_iter().flatten().enumerate() {
            room.params.set(slot, words);
        }
        room.params.write(gpu.queue());
        (gpu.queue()).write_buffer(&room.features, 0, bytemuck::cast_slice(features));
        Ok(())
    }

    fn room(
        &self,
        gpu: &WgpuGpu,
        frames: u32,
        (out, rows): (&wgpu::Buffer, u32),
    ) -> Result<Room, String> {
        let values = frames as usize * self.mels as usize;
        let features = storage(gpu.device(), "trit-sub-features", 4 * values)?;
        // One row more than an eighth: a causal subsampler rounds up.
        let rows_of_frames = frames / 8 + 1;
        let slots = SLOTS * rows_of_frames.div_ceil(ROWS) as usize;
        let params = Params::new(gpu, slots)?;
        let at = &params.buffer;
        let (a, b) = (&self.a, &self.b);
        let part = |buffer, row: u32, width: u32| Part(buffer, 4 * u64::from(row * width));
        let across = self.channels.div_ceil(256);
        let mut all = Vec::new();
        for (i, pass) in passes(frames, rows_of_frames.min(rows)).enumerate() {
            let [_, (_, w1), (_, w2), (_, w3)] = self.shape(&pass);
            let slot = i * SLOTS;
            let conv = |op: &Op, x: Part<'_>, stage: usize, y, slot, width: u32| {
                let [w, bias] = &self.conv[stage];
                let groups = Groups::Times(width.div_ceil(4), across);
                op.step(gpu, [x, w.into(), bias.into(), y], (at, slot), groups)
            };
            let product = |x: Part<'_>, mat, y: Part<'_>, slot, each| -> Result<Step, String> {
                let product = Product::new(gpu, mat, (x, y), (at, slot), Quantized::default())?;
                Ok(Step::Product(product, each))
            };
            let (whole_a, whole_b) = (Part(a, 0), Part(b, 0));
            let input = part(&features, pass.frame, self.mels);
            let flat = Groups::Values(self.channels * w3);
            let last = &self.dense[2];
            all.push([
                vec![conv(&self.first, input, 0, whole_a, slot, w1)],
                vec![
                    conv(&self.depthwise, whole_a, 1, whole_b, slot + 1, w2),
                    product(whole_b, &self.dense[0], whole_a, slot + 2, w2)?,
                ],
                vec![
                    conv(&self.depthwise, whole_a, 2, whole_b, slot + 3, w3),
                    product(whole_b, &self.dense[1], whole_a, slot + 4, w3)?,
                    (self.flatten).step(gpu, [a, b], (at, slot + 5), flat),
                ],
                vec![product(
                    part(b, pass.before, last.k()),
                    last,
                    part(out, pass.row, last.n()),
                    slot + 6,
                    1,
                )?],
            ]);
        }
        Ok(Room {
            frames,
            rows,
            features,
            passes: all,
            params,
        })
    }

    pub fn record(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        frames: u32,
        rows: u32,
        marks: &mut Marks<'_>,
    ) {
        self.record_slot(pass, frames, rows, marks, 0);
    }

    pub(super) fn record_slot(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        frames: u32,
        rows: u32,
        marks: &mut Marks<'_>,
        slot: usize,
    ) {
        let room = self.rooms[slot].as_ref().expect("`prepare_slot` ran");
        for (at, steps) in passes(frames, rows).zip(&room.passes) {
            let [_, (h1, _), (h2, _), (h3, _)] = self.shape(&at);
            for (steps, rows) in steps.iter().zip([h1, h2, h3, at.rows]) {
                ops::run(steps, pass, rows, marks);
            }
        }
    }
}

/// Words of the decoder's state before its tokens: whether it has ended, how
/// many tokens it has, and whether they did not fit are the words 0, 3, and 6.
const STATE: usize = 8;

/// The tokens and the encoder row of each.
pub(super) type Tokens = (Vec<usize>, Vec<usize>);

pub(super) struct Decoder {
    joint: Op,
    update: Op,
    init: Op,
    lstm: Op,
    project: Op,
    /// From the width of the encoder to that of the decoder.
    encoder_mat: Mat,
    embed: wgpu::Buffer,
    durations: wgpu::Buffer,
    lstm_mats: Vec<[wgpu::Buffer; 2]>,
    project_mat: [wgpu::Buffer; 2],
    joint_mat: [wgpu::Buffer; 2],
    width: u32,
    vocab: u32,
    blank: u32,
    duration_count: u32,
    max_symbols: u32,
    start_zero: u32,
    joint_groups: u32,
    banned: wgpu::Buffer,
    banned_ids: Vec<usize>,
    params: Params,
    bound: Option<Bound>,
}

/// What depends on the length of a window.
struct Bound {
    streams: u32,
    state: wgpu::Buffer,
    encoder: wgpu::Buffer,
    /// Rows that `encoder`, the buffer that these steps read, has.
    encoder_rows: u32,
    rows: u32,
    tokens_room: u32,
    tokens: wgpu::Buffer,
    readback: wgpu::Buffer,
    start: Vec<Step>,
    step: Vec<Step>,
}

impl Decoder {
    pub fn new(gpu: &WgpuGpu, encoder_width: u32, u: TdtUpload) -> Result<Self, String> {
        let (width, layers) = (u.dh, u.lstm.len());
        let outputs = u.vocab + u.durations.len();
        let lstm =
            |(w, b): &(Vec<u16>, Vec<f32>)| w.len() == 8 * width * width && b.len() == 4 * width;
        if !(8..=1024).contains(&width)
            || !width.is_multiple_of(8)
            || !(1..=4).contains(&layers)
            || u.durations.len() > 16
            || u.blank >= u.vocab
            || (u.enc_proj.n(), u.enc_proj.k()) != (width as u32, encoder_width)
            || u.embed_f32.len() != u.vocab * width
            || (u.dec_proj.0.len(), u.dec_proj.1.len()) != (width * width, width)
            || (u.joint.0.len(), u.joint.1.len()) != (outputs * width, outputs)
            || !u.lstm.iter().all(lstm)
        {
            return Err("this shape of the TDT decoder runs on the CPU".into());
        }
        // Four frames at a time, since most of them are blank: 18 % less time.
        let batched = u.durations.is_empty() && width <= 768;
        let each = if batched { 8 } else { 16 };
        let joint_groups = (if batched { u.vocab } else { outputs } as u32).div_ceil(each);
        let device = gpu.device();
        if joint_groups > device.limits().max_compute_workgroups_per_dimension {
            return Err("the joint network exceeds the GPU workgroup limit".into());
        }
        let mut ops = Op::new_many(gpu, decoder_specs(batched))?.into_iter();
        let mut next = || ops.next().unwrap();
        let joint = next();
        let upload = |bytes: &[u8]| gpu.upload("trit-tdt", bytes);
        let floats = |values: &[f32]| upload(bytemuck::cast_slice(values));
        let mat = |(w, b): &(Vec<u16>, Vec<f32>)| {
            Ok::<_, String>([upload(bytemuck::cast_slice(w))?, floats(b)?])
        };
        let mut durations = [0u32; 16];
        for (word, duration) in durations.iter_mut().zip(&u.durations) {
            *word = u32::try_from(*duration).map_err(|_| "a duration does not fit in u32")?;
        }
        let mut params = Params::new(gpu, 5 + layers)?;
        params.set(2, [width as u32, width as u32, 0, 0]);
        for layer in 0..layers {
            params.set(5 + layer, [width as u32, layer as u32, layers as u32, 0]);
        }
        Ok(Self {
            joint,
            update: next(),
            init: next(),
            lstm: next(),
            project: next(),
            embed: floats(&u.embed_f32)?,
            durations: upload(bytemuck::cast_slice(&durations))?,
            lstm_mats: u.lstm.iter().map(mat).collect::<Result<_, _>>()?,
            project_mat: mat(&u.dec_proj)?,
            joint_mat: mat(&u.joint)?,
            encoder_mat: u.enc_proj,
            width: width as u32,
            vocab: u.vocab as u32,
            blank: u.blank as u32,
            duration_count: u.durations.len() as u32,
            max_symbols: u.max_symbols.max(1) as u32,
            start_zero: u32::from(u.start_zero),
            joint_groups,
            banned: upload(bytemuck::cast_slice(&vec![0u32; u.vocab.div_ceil(32)]))?,
            banned_ids: Vec::new(),
            params,
            bound: None,
        })
    }

    fn batched(&self) -> bool {
        self.duration_count == 0 && self.width <= 768
    }

    /// Gets ready for `rows` rows of `encoder`, which has room for `room`. The
    /// decoder never gives the tokens `banned`.
    pub fn prepare(
        &mut self,
        gpu: &WgpuGpu,
        (encoder, room): (&wgpu::Buffer, u32),
        rows: u32,
        banned: &[usize],
    ) -> Result<(), String> {
        self.prepare_grid(gpu, (encoder, room), rows, rows, 1, banned)
    }

    fn prepare_grid(
        &mut self,
        gpu: &WgpuGpu,
        (encoder, room): (&wgpu::Buffer, u32),
        rows: u32,
        longest: u32,
        streams: u32,
        banned: &[usize],
    ) -> Result<(), String> {
        let tokens = longest
            .checked_mul(self.max_symbols)
            .ok_or("too many tokens")?
            .max(256);
        let fits = |had: &Bound| {
            had.encoder == *encoder
                && had.encoder_rows == room
                && had.rows >= rows
                && had.tokens_room >= tokens
                && had.streams == streams
        };
        if !self.bound.as_ref().is_some_and(fits) {
            let rows = rows
                .checked_next_power_of_two()
                .ok_or("decoder rows overflow")?
                .max(256);
            let tokens = tokens
                .checked_next_power_of_two()
                .ok_or("too many tokens")?;
            self.bound = Some(self.bind(gpu, (encoder, room), rows, tokens, streams)?);
        }
        if !banned.is_empty() && self.banned_ids != banned {
            let mut bits = vec![0u32; (self.vocab as usize).div_ceil(32)];
            for &id in banned.iter().filter(|id| **id < self.vocab as usize) {
                bits[id / 32] |= 1 << (id % 32);
            }
            gpu.queue()
                .write_buffer(&self.banned, 0, bytemuck::cast_slice(&bits));
            self.banned_ids = banned.to_vec();
        }
        let bound = self.bound.as_ref().expect("made above");
        let (width, blank, zero) = (self.width, self.blank, self.start_zero);
        let mat = &self.encoder_mat;
        let layers = self.lstm_mats.len() as u32;
        // The batched joint network looks ahead as far as there are rows.
        let (last, frames) = if self.batched() {
            (rows, 4)
        } else {
            (self.vocab + self.duration_count, 1)
        };
        let (p, groups, durations) = (&mut self.params, self.joint_groups, self.duration_count);
        p.set(0, [rows, mat.n(), mat.k(), mat.flags()]);
        p.set(1, [rows, width, layers, blank, zero, streams, 0, 0]);
        p.set(3, [width, self.vocab, last, u32::from(!banned.is_empty())]);
        let symbols = self.max_symbols;
        let step = [
            groups,
            rows,
            width,
            blank,
            durations,
            symbols,
            zero,
            bound.tokens_room,
            frames,
            layers,
            0,
            0,
        ];
        p.set(4, step);
        p.write(gpu.queue());
        Ok(())
    }

    fn bind(
        &self,
        gpu: &WgpuGpu,
        (encoder, encoder_rows): (&wgpu::Buffer, u32),
        rows: u32,
        tokens_room: u32,
        streams: u32,
    ) -> Result<Bound, String> {
        let device = gpu.device();
        let values = rows as usize * self.width as usize;
        let projected = storage(device, "trit-tdt-rows", 4 * values)?;
        // Each workgroup row owns one clip. Only the weights and the
        // projection of all packed encoder frames are shared by streams.
        let words = |label, count: usize| {
            let bytes = count
                .checked_mul(4 * streams as usize)
                .ok_or("decoder size overflow")?;
            storage(device, label, bytes)
        };
        let width = self.width as usize;
        let states = self.lstm_mats.len() * width;
        let hidden = words("trit-tdt-hidden", states)?;
        let cell = words("trit-tdt-cell", states)?;
        let a = &words("trit-tdt-a", 2 * width)?;
        let b = &words("trit-tdt-b", 2 * width)?;
        let out = words("trit-tdt-out", width)?;
        let best = words("trit-tdt-best", 8 * self.joint_groups as usize)?;
        let state = &words("trit-tdt-state", STATE)?;
        let tokens = words("trit-tdt-tokens", 2 * tokens_room as usize)?;
        let at = &self.params.buffer;
        // One token through the layers of the network.
        let network = || {
            let groups = Groups::Fixed(self.width.div_ceil(8), streams);
            let ends = |layer: usize| {
                if layer.is_multiple_of(2) {
                    (a, b)
                } else {
                    (b, a)
                }
            };
            let layer = |(i, [w, bias]): (usize, &[wgpu::Buffer; 2])| {
                let (x, y) = ends(i);
                let buffers = [x, w, bias, state, &hidden, &cell, y];
                self.lstm.step(gpu, buffers, (at, 5 + i), groups)
            };
            let mut steps: Vec<_> = self.lstm_mats.iter().enumerate().map(layer).collect();
            let [w, bias] = &self.project_mat;
            let last = [ends(self.lstm_mats.len()).0, w, bias, state, &out];
            steps.push(self.project.step(gpu, last, (at, 2), groups));
            steps
        };
        let ends = (encoder, &projected);
        let product = Product::new(gpu, &self.encoder_mat, ends, (at, 0), Quantized::default())?;
        let one = Groups::Fixed(1, streams);
        let init = [&self.embed, &hidden, &cell, a, state];
        let mut start = vec![
            Step::Product(product, 1),
            self.init.step(gpu, init, (at, 1), one),
        ];
        start.extend(network());
        let [w, bias] = &self.joint_mat;
        let joint = [&projected, &out, w, bias, &self.banned, state, &best];
        let update = [
            &best,
            &self.durations,
            &self.embed,
            &hidden,
            state,
            &tokens,
            a,
        ];
        let groups = Groups::Fixed(self.joint_groups, streams);
        let mut step = vec![
            self.joint.step(gpu, joint, (at, 3), groups),
            self.update.step(gpu, update, (at, 4), one),
        ];
        step.extend(network());
        Ok(Bound {
            streams,
            state: state.clone(),
            encoder: encoder.clone(),
            encoder_rows,
            rows,
            tokens_room,
            tokens,
            readback: readback(device, Self::bytes(tokens_room, streams)),
            start,
            step,
        })
    }

    fn bytes(tokens: u32, streams: u32) -> u64 {
        4 * u64::from(streams) * (STATE as u64 + 2 * u64::from(tokens))
    }

    /// Steps of the first submission, of each one after it, and of the longest
    /// text, for `rows` rows.
    pub fn plan(&self, rows: u32) -> (u32, u32, u32) {
        let (first, next) = if self.batched() {
            ((rows * 2 / 5 + 16).clamp(24, 96), 48)
        } else if self.duration_count > 0 {
            ((rows * 3 / 5).clamp(24, 96), 64)
        } else {
            ((rows + rows / 2).clamp(32, 160), 128)
        };
        let most = rows
            .saturating_mul(self.max_symbols)
            .saturating_add(rows + 16);
        (first, next, most)
    }

    /// Records `count` steps, and before them the start when there is one.
    pub fn record(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        start: Option<u32>,
        count: u32,
        marks: &mut Marks<'_>,
    ) {
        let bound = self.bound.as_ref().expect("`prepare` ran");
        {
            let pass = &mut encoder.begin_compute_pass(&Default::default());
            if let Some(rows) = start {
                ops::run(&bound.start, pass, rows, marks);
            }
            for _ in 0..count {
                ops::run(&bound.step, pass, 1, marks);
            }
            marks.at(pass, "end");
        }
        let (head, bytes) = (
            4 * STATE as u64 * u64::from(bound.streams),
            Self::bytes(bound.tokens_room, bound.streams),
        );
        encoder.copy_buffer_to_buffer(&bound.state, 0, &bound.readback, 0, head);
        encoder.copy_buffer_to_buffer(&bound.tokens, 0, &bound.readback, head, bytes - head);
    }

    /// The tokens, when the decoder has ended.
    pub fn read(&mut self, gpu: &WgpuGpu) -> Result<Option<Tokens>, String> {
        Ok(self
            .read_streams(gpu, &[0])?
            .map(|mut streams| streams.remove(0)))
    }

    fn read_streams(
        &mut self,
        gpu: &WgpuGpu,
        starts: &[u32],
    ) -> Result<Option<Vec<Tokens>>, String> {
        let bound = self.bound.as_mut().expect("prepared");
        let bytes = Self::bytes(bound.tokens_room, bound.streams);
        let room = bound.tokens_room as usize;
        let out = read_mapped(&bound.readback, bytes, "the tokens of Parakeet", |view| {
            let words: &[u32] = bytemuck::cast_slice(view);
            let (states, tokens) = words.split_at(STATE * starts.len());
            let (states, _) = states.as_chunks::<STATE>();
            if states.iter().any(|state| state[0] == 0) {
                return Ok(None);
            }
            let mut result = Vec::with_capacity(starts.len());
            for ((state, words), &start) in
                states.iter().zip(tokens.chunks_exact(2 * room)).zip(starts)
            {
                let count = state[3] as usize;
                if state[6] != 0 || count > room {
                    return Err("the decoder gave more tokens than there is room for".into());
                }
                let ids = words[..count].iter().map(|&id| id as usize).collect();
                let frames = &words[room..room + count];
                if frames
                    .iter()
                    .any(|&frame| frame < start || frame >= state[7])
                {
                    return Err("decoder token outside its clip".into());
                }
                result.push((ids, frames.iter().map(|&f| (f - start) as usize).collect()));
            }
            Ok(Some(result))
        });
        if out.is_err() {
            bound.readback = readback(gpu.device(), bytes);
        }
        out
    }

    /// Project all rows at once, then run independent greedy searches in Y.
    /// Each state stores an absolute cursor and its exclusive end in words 1 and 7.
    pub(super) fn decode_batch(
        &mut self,
        gpu: &WgpuGpu,
        encoder: &wgpu::Buffer,
        lengths: &[u32],
        banned: &[usize],
    ) -> Result<Vec<Tokens>, String> {
        let streams = u32::try_from(lengths.len()).map_err(|_| "too many clips")?;
        if streams == 0
            || streams > gpu.device().limits().max_compute_workgroups_per_dimension
            || lengths.contains(&0)
        {
            return Err("invalid decoder batch".into());
        }
        let mut rows = 0u32;
        let mut starts = Vec::with_capacity(lengths.len());
        let mut states = vec![[0u32; STATE]; lengths.len()];
        for (state, &len) in states.iter_mut().zip(lengths) {
            starts.push(rows);
            state[1] = rows;
            rows = rows.checked_add(len).ok_or("too many encoder rows")?;
            state[7] = rows;
        }
        let longest = lengths.iter().copied().max().unwrap();
        let room = (encoder.size() / (4 * u64::from(self.encoder_mat.k()))) as u32;
        if rows > room {
            return Err("batch exceeds encoder buffer".into());
        }
        self.prepare_grid(gpu, (encoder, room), rows, longest, streams, banned)?;
        let bound = self.bound.as_ref().expect("prepared");
        gpu.queue()
            .write_buffer(&bound.state, 0, bytemuck::cast_slice(&states));
        let (first, next, most) = self.plan(longest);
        let mut done = 0;
        while done < most {
            let scopes = super::push_scopes(gpu.device());
            let mut commands = gpu.device().create_command_encoder(&Default::default());
            let count = if done == 0 { first } else { next };
            let stamps = ops::Stamps::new(gpu.device(), gpu.timestamps());
            let mut marks = stamps.marks();
            self.record(
                &mut commands,
                (done == 0).then_some(rows),
                count,
                &mut marks,
            );
            stamps.submit(gpu.device(), gpu.queue(), commands, &marks.into_names());
            let result = self.read_streams(gpu, &starts);
            super::pop_scopes(scopes)?;
            if let Some(tokens) = result? {
                return Ok(tokens);
            }
            done += count;
        }
        Err("Parakeet batch decoder did not end".into())
    }
}
