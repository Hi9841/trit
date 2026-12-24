//! The decoder of Whisper on Vulkan and DirectX 12: one submission for each
//! token of all beams. Any adapter runs it: int8 weights in storage buffers,
//! no subgroups, no `shader-f16`, and less than 16 KB of workgroup memory.
//!
//! The keys and values of a token stay where its step wrote them. A beam is a
//! list of these places (`Work::rows`), so a beam that splits copies nothing.

use super::audio_encoder::{count_words, AudioEncoder};
use super::encoder::{Mat, MatKind};
use super::ops::{self, readback, storage, Groups, Op, Params, Stamps, Step};
use super::wgpu_imp::WgpuGpu;
use super::{read_mapped, Gpu};
use crate::cpu::buf::Buf;
use crate::models::parts::beam::StepOut;
use crate::models::parts::silence::Counts;
use parking_lot::Mutex;
use std::cell::Cell;

/// The rows of a step: beams, or tokens of a prompt.
pub(crate) const ROWS: usize = 5;
const HEAD: u32 = 64;
const MAX_TOKENS: u32 = 448;
const MAX_POSITIONS: u32 = 1536;
/// Positions of the first cache. Most windows have fewer tokens, and the
/// cache of all 448 takes 440 MB in Whisper medium.
const FIRST_TOKENS: u32 = 96;
const FLAG_ADD: u32 = 256;
/// `state`: the position of each row, then the cache rows of each row.
const STATE_ROWS: usize = 8;
/// Bytes that `top_tokens` gives for a row.
const TOP_BYTES: u64 = 64;
const MOST_OFFERS: usize = 6;

const S_LN: usize = 0;
const S_SHAPE: usize = 1;
const S_CROSS: usize = 2;
const S_GELU: usize = 3;
const S_PACK: usize = 4;
const S_TOP: usize = 5;
const S_HEAD: usize = 6;
const S_LAYERS: usize = 7;
const LAYER_SLOTS: usize = 9;

#[derive(Clone, Copy)]
pub(crate) struct Cfg {
    pub d: u32,
    pub heads: u32,
    pub ffn: u32,
    pub vocab: u32,
    pub positions: u32,
    pub max_tokens: u32,
}

type NormRef<'a> = (&'a [f32], &'a [f32], f32);

pub(crate) struct LayerUpload<'a> {
    pub norms: [NormRef<'a>; 3],
    pub qkv: Mat,
    pub out: Mat,
    pub cross_q: Mat,
    pub cross_out: Mat,
    pub fc1: Mat,
    pub fc2: Mat,
}

pub(crate) struct Ops {
    norm: Op,
    gemv: Op,
    store: Op,
    own: Op,
    cross: Op,
    pack: Op,
    top: Op,
    gelu: Op,
}

impl Ops {
    pub(super) fn build(gpu: &WgpuGpu) -> Result<Self, String> {
        let mut ops = Op::new_many(
            gpu,
            &[
                (
                    "rrrwr",
                    include_str!("shaders/decoder/gemv_int8.wgsl"),
                    "gemv",
                ),
                (
                    "rwr",
                    include_str!("shaders/decoder/store_kv.wgsl"),
                    "store_kv",
                ),
                (
                    "rrrw",
                    include_str!("shaders/decoder/self_attention.wgsl"),
                    "self_attention",
                ),
                (
                    "rrw",
                    include_str!("shaders/decoder/cross_attention.wgsl"),
                    "cross_attention",
                ),
                (
                    "rw",
                    include_str!("shaders/decoder/pack_f16.wgsl"),
                    "pack_f16",
                ),
                (
                    "rrw",
                    include_str!("shaders/decoder/top_tokens.wgsl"),
                    "top_tokens",
                ),
            ],
        )?
        .into_iter();
        let mut next = || ops.next().unwrap();
        Ok(Self {
            norm: gpu.shared_ln()?.clone(),
            gemv: next(),
            store: next(),
            own: next(),
            cross: next(),
            pack: next(),
            top: next(),
            gelu: gpu.shared_gelu()?,
        })
    }
}

/// The steps of a layer, before and after those that bind its cache.
struct Layer {
    before: Vec<Step>,
    after: Vec<Step>,
    /// The window's keys and values, from the encoder's output.
    pack: wgpu::BindGroup,
}

struct Work {
    gen: u64,
    /// The positions that the caches have room for.
    room: u32,
    caches: Vec<wgpu::Buffer>,
    /// The steps of each layer that write a token to its cache and read it.
    own: Vec<[Step; 2]>,
    params: Params,
    /// For each slot, the cache row of each of its tokens.
    rows: [Vec<u32>; ROWS],
    state: Vec<u32>,
    blocked: Vec<u32>,
    #[cfg(test)]
    fail_next: bool,
}

pub(crate) struct WhisperDecoder {
    device: wgpu::Device,
    queue: wgpu::Queue,
    cfg: Cfg,
    gpu: &'static WgpuGpu,
    ops: &'static Ops,
    layers: Vec<Layer>,
    /// The last norm and the product with the token table.
    logits_steps: Vec<Step>,
    top: Step,
    x: wgpu::Buffer,
    qkv: wgpu::Buffer,
    att: wgpu::Buffer,
    logits: wgpu::Buffer,
    best: wgpu::Buffer,
    state: wgpu::Buffer,
    blocked: wgpu::Buffer,
    staging: wgpu::Buffer,
    profile: bool,
    work: Mutex<Work>,
}

impl std::fmt::Debug for WhisperDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperDecoder")
            .field("layers", &self.layers.len())
            .finish_non_exhaustive()
    }
}

impl WhisperDecoder {
    /// `encoder` has the cross-attention projections attached; `head` is the
    /// token table.
    pub(crate) fn build(
        cfg: Cfg,
        encoder: &AudioEncoder,
        head: Mat,
        final_norm: NormRef<'_>,
        uploads: Vec<LayerUpload<'_>>,
    ) -> Result<Self, String> {
        let gpu = Gpu::get()?;
        if gpu.is_cuda() {
            return Err("CUDA has its own decoder".into());
        }
        let gpu = gpu.wgpu();
        let device = gpu.device();
        let d = cfg.d;
        if cfg.heads == 0
            || d != cfg.heads * HEAD
            || cfg.max_tokens > MAX_TOKENS
            || cfg.positions > MAX_POSITIONS
            || uploads.is_empty()
        {
            return Err("this shape of Whisper's decoder runs on the CPU".into());
        }
        let wide = encoder
            .cross_source()
            .ok_or("the audio encoder has no cross-attention projections")?;
        let ops = gpu.whisper_decoder_ops()?;
        let limits = device.limits();
        let products = |l: &LayerUpload| -> bool {
            let shapes = [
                (&l.qkv, 3 * d, d),
                (&l.out, d, d),
                (&l.cross_q, d, d),
                (&l.cross_out, d, d),
                (&l.fc1, cfg.ffn, d),
                (&l.fc2, d, cfg.ffn),
            ];
            shapes
                .iter()
                .all(|(m, n, k)| m.kind() == MatKind::Int8 && m.n() == *n && m.k() == *k)
        };
        if !uploads.iter().all(products)
            || head.kind() != MatKind::Int8
            || (head.n(), head.k()) != (cfg.vocab, d)
        {
            return Err("Whisper's decoder on this GPU needs int8 weights".into());
        }
        let positions = cfg.positions as usize;
        let [width, ffn, vocab] = [d, cfg.ffn, cfg.vocab].map(|n| n as usize);
        let most = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if Self::cache_bytes(cfg, cfg.max_tokens) as u64 > most {
            return Err("Whisper's decoder is above the buffer limit of this GPU".into());
        }

        let mut params = Params::new(gpu, S_LAYERS + uploads.len() * LAYER_SLOTS)?;
        let rows = ROWS as u32;
        let eps = |norm: &NormRef| [rows, d, norm.2.to_bits(), 0];
        let gelu_groups = (rows * cfg.ffn).div_ceil(256);
        params.set(S_LN, eps(&final_norm));
        params.set(S_SHAPE, [d, cfg.heads, cfg.max_tokens, 0]);
        params.set(S_CROSS, [d, cfg.heads, cfg.positions, 0]);
        params.set(S_GELU, [rows * cfg.ffn, gelu_groups, 0, 0]);
        params.set(S_PACK, [cfg.positions * 2 * d, 0, 0, 0]);
        params.set(S_TOP, [cfg.vocab, MOST_OFFERS as u32, 0, 0]);
        let shape = |m: &Mat, add: u32| [rows, m.n(), m.k(), m.flags() | add];
        params.set(S_HEAD, shape(&head, 0));
        for (i, l) in uploads.iter().enumerate() {
            let slot = S_LAYERS + i * LAYER_SLOTS;
            for (n, norm) in l.norms.iter().enumerate() {
                params.set(slot + n, eps(norm));
            }
            let mats = [
                (&l.qkv, 0),
                (&l.out, FLAG_ADD),
                (&l.cross_q, 0),
                (&l.cross_out, FLAG_ADD),
                (&l.fc1, 0),
                (&l.fc2, FLAG_ADD),
            ];
            for (n, (m, add)) in mats.into_iter().enumerate() {
                params.set(slot + 3 + n, shape(m, add));
            }
        }

        let floats = |values: &[f32]| gpu.upload("trit-wd-norm", bytemuck::cast_slice(values));
        let upload = |norm: &NormRef| Ok::<_, String>([floats(norm.0)?, floats(norm.1)?]);
        let final_bufs = upload(&final_norm)?;
        let norms = uploads
            .iter()
            .map(|l| l.norms.iter().map(upload).collect::<Result<Vec<_>, _>>())
            .collect::<Result<Vec<_>, _>>()?;

        let scopes = super::push_scopes(device);
        params.write(gpu.queue());
        let of_rows = |label, width: usize| storage(device, label, 4 * ROWS * width);
        let x = of_rows("trit-wd-x", width)?;
        let normed = of_rows("trit-wd-normed", width)?;
        let qkv = of_rows("trit-wd-qkv", 3 * width)?;
        let query = of_rows("trit-wd-query", width)?;
        let att = of_rows("trit-wd-att", width)?;
        let hidden = of_rows("trit-wd-hidden", ffn)?;
        let logits = of_rows("trit-wd-logits", vocab)?;
        let best = of_rows("trit-wd-best", TOP_BYTES as usize / 4)?;
        let state_len = STATE_ROWS + ROWS * cfg.max_tokens as usize;
        let state = storage(device, "trit-wd-state", 4 * state_len)?;
        let blocked = storage(device, "trit-wd-blocked", 4 * vocab.div_ceil(32))?;
        let staging = readback(device, 4 * (ROWS * vocab) as u64);

        let at = params.buffer.clone();
        let run = |op: &Op, buffers: &[&wgpu::Buffer], slot, groups| {
            op.step(gpu, buffers.iter().copied(), (&at, slot), groups)
        };
        let product = |m: &Mat, x, y, slot| {
            let scales = m.scales().expect("int8 weights have scales");
            let buffers = [x, m.weight(), scales, y, m.bias().unwrap_or(gpu.dummy())];
            run(
                &ops.gemv,
                &buffers,
                slot,
                Groups::Fixed(m.n().div_ceil(8), 1),
            )
        };
        let norm = |[w, b]: &[wgpu::Buffer; 2], slot| {
            run(&ops.norm, &[&x, w, b, &normed], slot, Groups::Times(1, 1))
        };
        let gelu = Groups::Fixed(gelu_groups, 1);
        let mut layers = Vec::with_capacity(uploads.len());
        for (i, (l, norms)) in uploads.iter().zip(&norms).enumerate() {
            let slot = S_LAYERS + i * LAYER_SLOTS;
            // Keys and values as f16.
            let cross = storage(device, "trit-wd-cross", 4 * positions * width)?;
            layers.push(Layer {
                before: vec![
                    norm(&norms[0], slot),
                    product(&l.qkv, &normed, &qkv, slot + 3),
                ],
                after: vec![
                    product(&l.out, &att, &x, slot + 4),
                    norm(&norms[1], slot + 1),
                    product(&l.cross_q, &normed, &query, slot + 5),
                    run(
                        &ops.cross,
                        &[&query, &cross, &att],
                        S_CROSS,
                        Groups::Across(cfg.heads),
                    ),
                    product(&l.cross_out, &att, &x, slot + 6),
                    norm(&norms[2], slot + 2),
                    product(&l.fc1, &normed, &hidden, slot + 7),
                    run(&ops.gelu, &[&hidden], S_GELU, gelu),
                    product(&l.fc2, &hidden, &x, slot + 8),
                ],
                pack: ops.pack.bind(gpu, [&wide, &cross], (&at, S_PACK)),
            });
        }
        let logits_steps = vec![
            norm(&final_bufs, S_LN),
            product(&head, &normed, &logits, S_HEAD),
        ];
        let top = [&logits, &blocked, &best];
        let top = run(&ops.top, &top, S_TOP, Groups::Times(1, 1));
        super::pop_scopes(scopes)?;
        let decoder = Self {
            device: device.clone(),
            queue: gpu.queue().clone(),
            cfg,
            gpu,
            ops,
            layers,
            logits_steps,
            top,
            x,
            qkv,
            att,
            logits,
            best,
            state,
            blocked,
            staging,
            profile: gpu.timestamps(),
            work: Mutex::new(Work {
                gen: 0,
                room: 0,
                caches: Vec::new(),
                own: Vec::new(),
                params,
                rows: Default::default(),
                state: vec![0; state_len],
                blocked: Vec::new(),
                #[cfg(test)]
                fail_next: false,
            }),
        };
        decoder.grow(&mut decoder.work.lock(), FIRST_TOKENS)?;
        encoder.drop_cross_staging();
        Ok(decoder)
    }

    fn cache_bytes(cfg: Cfg, tokens: u32) -> usize {
        4 * tokens as usize * ROWS * 2 * cfg.d as usize
    }

    /// Gives the caches room for `tokens` positions and keeps what they hold.
    fn grow(&self, work: &mut Work, tokens: u32) -> Result<(), String> {
        let room = tokens
            .next_multiple_of(FIRST_TOKENS)
            .min(self.cfg.max_tokens);
        if tokens > self.cfg.max_tokens {
            return Err("more tokens than the decoder has positions".into());
        }
        let scopes = super::push_scopes(&self.device);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut caches = Vec::with_capacity(self.layers.len());
        for i in 0..self.layers.len() {
            let bytes = Self::cache_bytes(self.cfg, room);
            let cache = storage(&self.device, "trit-wd-cache", bytes)?;
            if let Some(old) = work.caches.get(i) {
                encoder.copy_buffer_to_buffer(old, 0, &cache, 0, old.size());
            }
            caches.push(cache);
        }
        self.queue.submit([encoder.finish()]);
        let kv_groups = (self.cfg.d / 2).div_ceil(64);
        let at = (&work.params.buffer, S_SHAPE);
        let own = caches.iter().map(|cache| {
            let store = [&self.qkv, cache, &self.state];
            let own = [&self.qkv, cache, &self.state, &self.att];
            [
                (self.ops.store).step(self.gpu, store, at, Groups::Across(kv_groups)),
                (self.ops.own).step(self.gpu, own, at, Groups::Across(self.cfg.heads)),
            ]
        });
        let own = own.collect();
        super::pop_scopes(scopes)?;
        (work.caches, work.own, work.room) = (caches, own, room);
        Ok(())
    }

    /// Encodes `mel` and keeps the window's keys and values on the GPU. Gives
    /// the number of the window.
    pub(crate) fn begin_window(&self, encoder: &AudioEncoder, mel: &[f32]) -> Result<u64, String> {
        let mut work = self.work.lock();
        work.gen += 1;
        let (d, heads) = (self.cfg.d, self.cfg.heads);
        let groups = Cell::new(0);
        let before = |t: u32, counts: Option<Counts>| {
            let values = t * 2 * d;
            work.params.set(S_CROSS, [d, heads, t, 0]);
            work.params.set_after(S_CROSS, 4, count_words(counts));
            work.params.set(S_PACK, [values]);
            work.params.write(&self.queue);
            groups.set((values / 8).div_ceil(256));
        };
        encoder.encode_resident(mel, before, |pass, layer| {
            let pack = &self.layers[layer].pack;
            self.ops.pack.run(pass, pack, (groups.get(), 1));
        })?;
        Ok(work.gen)
    }

    /// The tokens that `step` never offers: `blocked`, and all above `eos`.
    pub(crate) fn set_blocked(&self, eos: usize, blocked: &[usize]) {
        let vocab = self.cfg.vocab as usize;
        let mut bits = vec![0u32; vocab.div_ceil(32)];
        for id in (eos + 1..vocab).chain(blocked.iter().copied().filter(|id| *id < vocab)) {
            bits[id / 32] |= 1 << (id % 32);
        }
        let mut work = self.work.lock();
        if work.blocked != bits {
            self.queue
                .write_buffer(&self.blocked, 0, bytemuck::cast_slice(&bits));
            work.blocked = bits;
        }
    }

    /// Feeds a prompt after the `seen` tokens of `slot`; `x` has a row for each
    /// token. Gives the logits after the first (with `both`) and the last.
    pub(crate) fn feed(
        &self,
        gen: u64,
        slot: u32,
        seen: usize,
        x: &[f32],
        both: bool,
    ) -> Result<Buf, String> {
        let (d, vocab) = (self.cfg.d as usize, self.cfg.vocab as usize);
        let mut work = self.work.lock();
        self.check(&work, gen, x)?;
        let slot = slot as usize;
        if slot >= ROWS || work.rows[slot].len() < seen {
            return Err("the slot does not hold the prompt".into());
        }
        let mut history = std::mem::take(&mut work.rows[slot]);
        history.truncate(seen);
        let mut out = Buf::scratch(vocab * (1 + usize::from(both)));
        let parts = x.chunks(ROWS * d).count();
        for (i, part) in x.chunks(ROWS * d).enumerate() {
            let rows = part.len() / d;
            let start = history.len();
            // Row r is the token at `start + r` and sees the rows before it.
            history.extend((0..rows).map(|r| ((start + r) * ROWS + r) as u32));
            let histories: Vec<&[u32]> = (0..rows).map(|r| &history[..=start + r]).collect();
            let (first, last) = (both && i == 0, i + 1 == parts);
            let reads: Vec<usize> = first
                .then_some(0)
                .into_iter()
                .chain(last.then(|| rows - 1))
                .collect();
            let logits = self.run(&mut work, part, &histories, Read::Logits(&reads))?;
            if first {
                out[..vocab].copy_from_slice(&logits[..vocab]);
            }
            if last {
                let (from, to) = (logits.len() - vocab, out.len() - vocab);
                out[to..].copy_from_slice(&logits[from..]);
            }
        }
        // A window starts with one sequence: every slot holds its prompt.
        for rows in &mut work.rows {
            rows.clone_from(&history);
        }
        Ok(out)
    }

    /// Feeds row `i` of `x` after the `seen[i]` tokens of slot `from[i]`, which
    /// is then slot `i`. `offered` 0 gives the logits.
    pub(crate) fn step(
        &self,
        gen: u64,
        from: &[u32],
        seen: &[usize],
        x: &[f32],
        offered: usize,
    ) -> Result<StepOut, String> {
        let mut work = self.work.lock();
        self.check(&work, gen, x)?;
        #[cfg(test)]
        if std::mem::take(&mut work.fail_next) {
            return Err("a failure for a test".into());
        }
        let m = from.len();
        if m == 0 || m > ROWS || seen.len() != m || offered > MOST_OFFERS {
            return Err("more beams than the decoder has rows".into());
        }
        let mut rows: [Vec<u32>; ROWS] = Default::default();
        for (i, (from, seen)) in from.iter().zip(seen).enumerate() {
            let source = work.rows.get(*from as usize).ok_or("no such slot")?;
            let source = source.get(..*seen).ok_or("the slot has fewer tokens")?;
            rows[i] = Vec::with_capacity(seen + 1);
            rows[i].extend_from_slice(source);
            rows[i].push((seen * ROWS + i) as u32);
        }
        let histories: Vec<&[u32]> = rows[..m].iter().map(Vec::as_slice).collect();
        let out = if offered == 0 {
            let all: Vec<usize> = (0..m).collect();
            StepOut::Logits(self.run(&mut work, x, &histories, Read::Logits(&all))?)
        } else {
            let words = self.run(&mut work, x, &histories, Read::Top(m))?;
            let offers = words.as_chunks::<16>().0.iter().map(|row| {
                let (top, log_sum) = (row[0], row[1].ln());
                let pairs = row[2..].as_chunks::<2>().0.iter().take(offered);
                let named = pairs.filter(|pair| pair[0].to_bits() != u32::MAX);
                named
                    .map(|p| (p[0].to_bits() as usize, (p[1] - top) - log_sum))
                    .collect()
            });
            StepOut::Offers(offers.collect())
        };
        work.rows = rows;
        Ok(out)
    }

    #[cfg(test)]
    pub(crate) fn fail_next_step(&self) {
        self.work.lock().fail_next = true;
    }

    fn check(&self, work: &Work, gen: u64, x: &[f32]) -> Result<(), String> {
        if work.gen != gen {
            return Err("another window took the decoder".into());
        }
        if x.is_empty() || !x.len().is_multiple_of(self.cfg.d as usize) {
            return Err("the input is not whole rows".into());
        }
        Ok(())
    }

    /// One pass over the layers for the rows of `x`, whose histories are
    /// `histories`, the row's own place last.
    fn run(
        &self,
        work: &mut Work,
        x: &[f32],
        histories: &[&[u32]],
        read: Read<'_>,
    ) -> Result<Buf, String> {
        let rows = histories.len() as u32;
        let tokens = histories.iter().map(|h| h.len()).max().unwrap_or(0) as u32;
        if tokens > work.room {
            self.grow(work, tokens)?;
        }
        let stride = self.cfg.max_tokens as usize;
        for (b, history) in histories.iter().enumerate() {
            work.state[b] = history.len() as u32 - 1;
            work.state[STATE_ROWS + b * stride..][..history.len()].copy_from_slice(history);
        }
        let used = STATE_ROWS + (histories.len() - 1) * stride + tokens as usize;
        let scopes = super::push_scopes(&self.device);
        self.queue.write_buffer(&self.x, 0, bytemuck::cast_slice(x));
        self.queue
            .write_buffer(&self.state, 0, bytemuck::cast_slice(&work.state[..used]));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let stamps = Stamps::new(&self.device, self.profile);
        let mut marks = stamps.marks();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            let mut run = |steps: &[Step]| ops::run(steps, &mut pass, rows, &mut marks);
            for (layer, own) in self.layers.iter().zip(&work.own) {
                run(&layer.before);
                run(own);
                run(&layer.after);
            }
            run(&self.logits_steps);
            if let Read::Top(_) = read {
                run(std::slice::from_ref(&self.top));
            }
            marks.at(&mut pass, "end");
        }
        let row_bytes = 4 * u64::from(self.cfg.vocab);
        let bytes = match read {
            Read::Top(m) => {
                let bytes = m as u64 * TOP_BYTES;
                encoder.copy_buffer_to_buffer(&self.best, 0, &self.staging, 0, bytes);
                bytes
            }
            Read::Logits(rows) => {
                for (i, row) in rows.iter().enumerate() {
                    let (from, to) = (*row as u64 * row_bytes, i as u64 * row_bytes);
                    encoder.copy_buffer_to_buffer(&self.logits, from, &self.staging, to, row_bytes);
                }
                rows.len() as u64 * row_bytes
            }
        };
        let names = marks.into_names();
        stamps.submit(&self.device, &self.queue, encoder, &names);
        let out = if bytes == 0 {
            Ok(Buf::scratch(0))
        } else {
            read_mapped(&self.staging, bytes, "whisper decoder step", |view| {
                let values: &[f32] = bytemuck::try_cast_slice(view).map_err(|e| e.to_string())?;
                let mut out = Buf::scratch(values.len());
                out.copy_from_slice(values);
                Ok(out)
            })
        };
        super::pop_scopes(scopes)?;
        out
    }
}

/// What a step gives back.
enum Read<'a> {
    /// The logits of these rows.
    Logits(&'a [usize]),
    /// The best tokens of the first rows.
    Top(usize),
}
