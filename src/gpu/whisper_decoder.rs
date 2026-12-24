//! The decoder of Whisper on Vulkan and DirectX 12: one submission for each
//! token of all beams. Any adapter runs it: int8 weights in storage buffers,
//! no subgroups, no `shader-f16`, and less than 16 KB of workgroup memory.
//!
//! The keys and values of a token stay where its step wrote them. A beam is a
//! list of these places (`Work::rows`), so a beam that splits copies nothing.

use super::audio_encoder::{AudioEncoder, CountParams};
use super::encoder::{
    layout, make_group, put, storage, uniform, Mat, MatKind, Quad, SlotKind, Stamps, STRIDE,
};
use super::wgpu_imp::WgpuGpu;
use super::{pipeline, read_mapped, Gpu};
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

type Op = (wgpu::BindGroupLayout, wgpu::ComputePipeline);

pub(crate) struct OpPipes {
    ln: Op,
    gemv: Op,
    store: Op,
    own: Op,
    cross: Op,
    pack: Op,
    top: Op,
    gelu: Op,
}

impl OpPipes {
    pub(super) fn build(gpu: &WgpuGpu) -> Result<Self, String> {
        use SlotKind::{Read as R, Uniform as U, Write as W};
        let op = |kinds: &[SlotKind], source: &str, entry: &str| -> Result<Op, String> {
            let layout = layout(gpu.device(), kinds, &format!("trit-wd-{entry}"));
            let pipe = pipeline(gpu.device(), &layout, source, entry, entry)?;
            Ok((layout, pipe))
        };
        let gelu = gpu
            .gelu_pipeline()
            .cloned()
            .ok_or("GPU exact GELU pipeline is unavailable on this adapter")?;
        Ok(Self {
            ln: gpu.shared_ln()?.clone(),
            gemv: op(
                &[R, R, R, W, R, U],
                include_str!("shaders/decoder/gemv_int8.wgsl"),
                "gemv",
            )?,
            store: op(
                &[R, W, R, U],
                include_str!("shaders/decoder/store_kv.wgsl"),
                "store_kv",
            )?,
            own: op(
                &[R, R, R, W, U],
                include_str!("shaders/decoder/self_attention.wgsl"),
                "self_attention",
            )?,
            cross: op(
                &[R, R, W, U],
                include_str!("shaders/decoder/cross_attention.wgsl"),
                "cross_attention",
            )?,
            pack: op(
                &[R, W, U],
                include_str!("shaders/decoder/pack_f16.wgsl"),
                "pack_f16",
            )?,
            top: op(
                &[R, R, W, U],
                include_str!("shaders/decoder/top_tokens.wgsl"),
                "top_tokens",
            )?,
            gelu: (gpu.gelu_layout().clone(), gelu),
        })
    }
}

struct Product {
    group: wgpu::BindGroup,
    groups: u32,
}

struct LayerBind {
    norms: [wgpu::BindGroup; 3],
    qkv: Product,
    out: Product,
    cross_q: Product,
    cross: wgpu::BindGroup,
    cross_out: Product,
    fc1: Product,
    fc2: Product,
    /// The window's keys and values, from the encoder's output.
    pack: wgpu::BindGroup,
}

/// The self-attention cache of a layer, bound again when it grows.
struct CacheBind {
    store: wgpu::BindGroup,
    own: wgpu::BindGroup,
}

struct Work {
    gen: u64,
    /// The positions that the caches have room for.
    room: u32,
    caches: Vec<wgpu::Buffer>,
    binds: Vec<CacheBind>,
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
    ops: &'static OpPipes,
    layers: Vec<LayerBind>,
    final_norm: wgpu::BindGroup,
    head: Product,
    gelu: wgpu::BindGroup,
    top: wgpu::BindGroup,
    params: wgpu::Buffer,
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
        let bytes = |values: u64| 4 * values;
        let rows = ROWS as u64;
        let logits_bytes = bytes(rows * u64::from(cfg.vocab));
        let cross_bytes = 2 * u64::from(cfg.positions) * 2 * u64::from(d);
        let most = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if cross_bytes
            .max(logits_bytes)
            .max(Self::cache_bytes(cfg, cfg.max_tokens))
            > most
        {
            return Err("Whisper's decoder is above the buffer limit of this GPU".into());
        }

        let mut params_cpu = vec![0u8; (S_LAYERS + uploads.len() * LAYER_SLOTS) * STRIDE];
        let quad = |a, b, c, d| Quad { a, b, c, d };
        let eps = |norm: &NormRef| quad(ROWS as u32, d, norm.2.to_bits(), 0);
        put(&mut params_cpu, S_LN, &eps(&final_norm));
        let shape = quad(d, cfg.heads, cfg.max_tokens, 0);
        put(&mut params_cpu, S_SHAPE, &shape);
        put(
            &mut params_cpu,
            S_CROSS,
            &quad(d, cfg.heads, cfg.positions, 0),
        );
        let gelu_groups = (ROWS as u32 * cfg.ffn).div_ceil(256);
        put(
            &mut params_cpu,
            S_GELU,
            &quad(ROWS as u32 * cfg.ffn, gelu_groups, 0, 0),
        );
        put(
            &mut params_cpu,
            S_PACK,
            &quad(cfg.positions * 2 * d, 0, 0, 0),
        );
        put(
            &mut params_cpu,
            S_TOP,
            &quad(cfg.vocab, MOST_OFFERS as u32, 0, 0),
        );
        let product_params = |m: &Mat, add: u32| quad(ROWS as u32, m.n(), m.k(), m.flags() | add);
        put(&mut params_cpu, S_HEAD, &product_params(&head, 0));
        for (i, l) in uploads.iter().enumerate() {
            let base = S_LAYERS + i * LAYER_SLOTS;
            for (slot, norm) in l.norms.iter().enumerate() {
                put(&mut params_cpu, base + slot, &eps(norm));
            }
            let mats = [
                (&l.qkv, 0),
                (&l.out, FLAG_ADD),
                (&l.cross_q, 0),
                (&l.cross_out, FLAG_ADD),
                (&l.fc1, 0),
                (&l.fc2, FLAG_ADD),
            ];
            for (slot, (m, add)) in mats.into_iter().enumerate() {
                put(&mut params_cpu, base + 3 + slot, &product_params(m, add));
            }
        }

        let mut norms = Vec::with_capacity(uploads.len());
        for l in &uploads {
            let mut bufs = Vec::with_capacity(3);
            for norm in &l.norms {
                bufs.push((
                    gpu.upload("trit-wd-norm-w", bytemuck::cast_slice(norm.0))?,
                    gpu.upload("trit-wd-norm-b", bytemuck::cast_slice(norm.1))?,
                ));
            }
            norms.push(bufs);
        }
        let final_w = gpu.upload("trit-wd-final-w", bytemuck::cast_slice(final_norm.0))?;
        let final_b = gpu.upload("trit-wd-final-b", bytemuck::cast_slice(final_norm.1))?;

        let scopes = super::push_scopes(device);
        let buffer = |label: &str, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.next_multiple_of(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let params = buffer(
            "trit-wd-params",
            params_cpu.len() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        gpu.queue().write_buffer(&params, 0, &params_cpu);
        let row_bytes = |n: u32| bytes(rows * u64::from(n));
        let x = buffer("trit-wd-x", row_bytes(d), usage);
        let normed = buffer("trit-wd-normed", row_bytes(d), usage);
        let qkv = buffer("trit-wd-qkv", row_bytes(3 * d), usage);
        let query = buffer("trit-wd-query", row_bytes(d), usage);
        let att = buffer("trit-wd-att", row_bytes(d), usage);
        let hidden = buffer("trit-wd-hidden", row_bytes(cfg.ffn), usage);
        let logits = buffer("trit-wd-logits", logits_bytes, usage);
        let best = buffer("trit-wd-best", rows * TOP_BYTES, usage);
        let state_len = STATE_ROWS + ROWS * cfg.max_tokens as usize;
        let state = buffer("trit-wd-state", bytes(state_len as u64), usage);
        let blocked = buffer(
            "trit-wd-blocked",
            bytes(u64::from(cfg.vocab.div_ceil(32))),
            usage,
        );
        let staging = buffer(
            "trit-wd-staging",
            logits_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );

        let product = |m: &Mat, x: &wgpu::Buffer, y: &wgpu::Buffer, slot: usize| Product {
            group: make_group(
                device,
                &ops.gemv.0,
                "trit-wd-gemv",
                &[
                    storage(0, x),
                    storage(1, m.weight()),
                    storage(2, m.scales().expect("int8 weights have scales")),
                    storage(3, y),
                    storage(4, m.bias().unwrap_or(gpu.dummy())),
                    uniform(5, &params, slot),
                ],
            ),
            groups: m.n().div_ceil(16),
        };
        let norm = |w: &wgpu::Buffer, b: &wgpu::Buffer, slot: usize| {
            make_group(
                device,
                &ops.ln.0,
                "trit-wd-ln",
                &[
                    storage(0, &x),
                    storage(1, w),
                    storage(2, b),
                    storage(3, &normed),
                    uniform(4, &params, slot),
                ],
            )
        };
        let layers = uploads
            .iter()
            .zip(&norms)
            .enumerate()
            .map(|(i, (l, bufs))| {
                let base = S_LAYERS + i * LAYER_SLOTS;
                let cross = buffer("trit-wd-cross", cross_bytes, usage);
                LayerBind {
                    norms: std::array::from_fn(|n| norm(&bufs[n].0, &bufs[n].1, base + n)),
                    qkv: product(&l.qkv, &normed, &qkv, base + 3),
                    out: product(&l.out, &att, &x, base + 4),
                    cross_q: product(&l.cross_q, &normed, &query, base + 5),
                    cross: make_group(
                        device,
                        &ops.cross.0,
                        "trit-wd-cross",
                        &[
                            storage(0, &query),
                            storage(1, &cross),
                            storage(2, &att),
                            uniform(3, &params, S_CROSS),
                        ],
                    ),
                    cross_out: product(&l.cross_out, &att, &x, base + 6),
                    fc1: product(&l.fc1, &normed, &hidden, base + 7),
                    fc2: product(&l.fc2, &hidden, &x, base + 8),
                    pack: make_group(
                        device,
                        &ops.pack.0,
                        "trit-wd-pack",
                        &[
                            storage(0, &wide),
                            storage(1, &cross),
                            uniform(2, &params, S_PACK),
                        ],
                    ),
                }
            })
            .collect();
        let final_norm = norm(&final_w, &final_b, S_LN);
        let head = product(&head, &normed, &logits, S_HEAD);
        let gelu = make_group(
            device,
            &ops.gelu.0,
            "trit-wd-gelu",
            &[storage(0, &hidden), uniform(1, &params, S_GELU)],
        );
        let top = make_group(
            device,
            &ops.top.0,
            "trit-wd-top",
            &[
                storage(0, &logits),
                storage(1, &blocked),
                storage(2, &best),
                uniform(3, &params, S_TOP),
            ],
        );
        super::pop_scopes(scopes)?;
        let decoder = Self {
            device: device.clone(),
            queue: gpu.queue().clone(),
            cfg,
            ops,
            layers,
            final_norm,
            head,
            gelu,
            top,
            params,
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
                binds: Vec::new(),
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

    fn cache_bytes(cfg: Cfg, tokens: u32) -> u64 {
        4 * u64::from(tokens) * ROWS as u64 * 2 * u64::from(cfg.d)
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
        let caches: Vec<wgpu::Buffer> = (0..self.layers.len())
            .map(|i| {
                let cache = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("trit-wd-cache"),
                    size: Self::cache_bytes(self.cfg, room),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                if let Some(old) = work.caches.get(i) {
                    encoder.copy_buffer_to_buffer(old, 0, &cache, 0, old.size());
                }
                cache
            })
            .collect();
        self.queue.submit([encoder.finish()]);
        let binds = caches
            .iter()
            .map(|cache| CacheBind {
                store: make_group(
                    &self.device,
                    &self.ops.store.0,
                    "trit-wd-store",
                    &[
                        storage(0, &self.qkv),
                        storage(1, cache),
                        storage(2, &self.state),
                        uniform(3, &self.params, S_SHAPE),
                    ],
                ),
                own: make_group(
                    &self.device,
                    &self.ops.own.0,
                    "trit-wd-self",
                    &[
                        storage(0, &self.qkv),
                        storage(1, cache),
                        storage(2, &self.state),
                        storage(3, &self.att),
                        uniform(4, &self.params, S_SHAPE),
                    ],
                ),
            })
            .collect();
        super::pop_scopes(scopes)?;
        (work.caches, work.binds, work.room) = (caches, binds, room);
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
            let mut cross = [0u8; 32];
            let shape = [d, heads, t, 0];
            cross[..16].copy_from_slice(bytemuck::bytes_of(&shape));
            cross[16..].copy_from_slice(bytemuck::bytes_of(&CountParams::from(counts)));
            let at = |slot: usize| (slot * STRIDE) as u64;
            self.queue.write_buffer(&self.params, at(S_CROSS), &cross);
            let values = t * 2 * d;
            let pack = values.to_ne_bytes();
            self.queue.write_buffer(&self.params, at(S_PACK), &pack);
            groups.set((values / 8).div_ceil(256));
        };
        encoder.encode_resident(mel, before, |pass, layer| {
            pass.set_pipeline(&self.ops.pack.1);
            pass.set_bind_group(0, &self.layers[layer].pack, &[]);
            pass.dispatch_workgroups(groups.get(), 1, 1);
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
            let mut run = |name, op: &Op, group: &wgpu::BindGroup, x: u32, y: u32| {
                marks.at(&mut pass, name);
                pass.set_pipeline(&op.1);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(x, y, 1);
            };
            let ops = self.ops;
            let heads = self.cfg.heads;
            let kv_groups = (self.cfg.d / 2).div_ceil(64);
            let gelu_groups = (ROWS as u32 * self.cfg.ffn).div_ceil(256);
            for (l, cache) in self.layers.iter().zip(&work.binds) {
                run("ln", &ops.ln, &l.norms[0], rows, 1);
                run("qkv", &ops.gemv, &l.qkv.group, l.qkv.groups, 1);
                run("store", &ops.store, &cache.store, kv_groups, rows);
                run("self", &ops.own, &cache.own, heads, rows);
                run("out", &ops.gemv, &l.out.group, l.out.groups, 1);
                run("ln", &ops.ln, &l.norms[1], rows, 1);
                run("cross_q", &ops.gemv, &l.cross_q.group, l.cross_q.groups, 1);
                run("cross", &ops.cross, &l.cross, heads, rows);
                run(
                    "cross_out",
                    &ops.gemv,
                    &l.cross_out.group,
                    l.cross_out.groups,
                    1,
                );
                run("ln", &ops.ln, &l.norms[2], rows, 1);
                run("fc1", &ops.gemv, &l.fc1.group, l.fc1.groups, 1);
                run("gelu", &ops.gelu, &self.gelu, gelu_groups, 1);
                run("fc2", &ops.gemv, &l.fc2.group, l.fc2.groups, 1);
            }
            run("ln", &ops.ln, &self.final_norm, rows, 1);
            run("head", &ops.gemv, &self.head.group, self.head.groups, 1);
            if let Read::Top(m) = read {
                run("top", &ops.top, &self.top, m as u32, 1);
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
        let names = marks.names().to_vec();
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
