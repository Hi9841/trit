//! The decoder of Whisper on Vulkan and DirectX 12: one submission for each
//! token of all beams across up to `MAX_WINDOWS` active windows. Any adapter
//! runs it: int8 weights in storage buffers, no subgroups, no `shader-f16`,
//! and less than 16 KB of workgroup memory.
//!
//! The keys and values of a token stay packed as f16 where its step wrote them
//! within its window slot. A beam is a list of these places (`Work::slot_rows`),
//! so a beam that splits copies nothing.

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

/// The rows of one window: beams, or tokens of a prompt chunk.
pub(crate) const ROWS: usize = 5;
const MAX_WINDOWS: usize = 16;
/// Worst-case (full `max_tokens`) KV + cross-KV budget across all layers.
#[cfg(test)]
const KV_BUDGET_BYTES: u64 = 3 << 30;
const HEAD: u32 = 64;
const MAX_TOKENS: u32 = 448;
const MAX_POSITIONS: u32 = 1536;
/// Positions of the first cache. Most windows have fewer tokens, and the
/// cache of all 448 takes 220 MB per window in Whisper medium even in f16.
const FIRST_TOKENS: u32 = 96;
const FLAG_ADD: u32 = 256;
/// Words per active row in `state`: (batch_slot, beam_slot, pos, hist_off).
const ROW_META_WORDS: usize = 4;
/// Words per active window in `win_meta`.
const WIN_META_WORDS: usize = 8;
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

/// Prompt request for one window slot in `feed_batch`.
pub(crate) struct WgpuPromptReq<'a> {
    pub batch_slot: usize,
    pub gen: u64,
    pub seen: usize,
    pub x: &'a [f32],
    pub both: bool,
}

/// Beam step request for one window slot in `step_batch`.
pub(crate) struct WgpuStepReq<'a> {
    pub batch_slot: usize,
    pub gen: u64,
    pub from: &'a [u32],
    pub seen: &'a [usize],
    pub x: &'a [f32],
    pub offered: usize,
}

pub(crate) struct Ops {
    norm: Op,
    gemv: Op,
    gemv_batch: Op,
    store: Op,
    own: Op,
    cross: Op,
    pack: Op,
    top: Op,
    gelu: Op,
}

impl Ops {
    pub(super) fn shader_specs() -> &'static [(&'static str, &'static str, &'static str)] {
        &[
            (
                "rrrwr",
                include_str!("shaders/decoder/gemv_int8.wgsl"),
                "gemv",
            ),
            (
                "rrrwr",
                include_str!("shaders/decoder/gemv_int8_batch.wgsl"),
                "gemv_batch",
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
                "rrrw",
                include_str!("shaders/decoder/cross_attention_batch.wgsl"),
                "cross_attention_batch",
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
        ]
    }

    pub(super) fn build(gpu: &WgpuGpu) -> Result<Self, String> {
        let mut ops = Op::new_many(gpu, Self::shader_specs())?.into_iter();
        let mut next = || ops.next().unwrap();
        Ok(Self {
            norm: gpu.shared_ln()?.clone(),
            gemv: next(),
            gemv_batch: next(),
            store: next(),
            own: next(),
            cross: next(),
            pack: next(),
            top: next(),
            gelu: gpu.shared_gelu()?,
        })
    }
}

/// Weights and norms of one decoder layer, kept so activation and KV buffers
/// can grow lazily for multi-window batches without reloading the model.
struct LayerWeights {
    norms: [[wgpu::Buffer; 2]; 3],
    norm_eps: [f32; 3],
    qkv: Mat,
    out: Mat,
    cross_q: Mat,
    cross_out: Mat,
    fc1: Mat,
    fc2: Mat,
}

/// Per-layer compiled steps bound to the current `Acts` and KV buffers.
struct LayerPlan {
    norm0: Step,
    qkv: [Step; 2],
    store: Step,
    own: Step,
    out: [Step; 2],
    norm1: Step,
    cross_q: [Step; 2],
    cross: Step,
    cross_out: [Step; 2],
    norm2: Step,
    fc1: [Step; 2],
    gelu: Step,
    fc2: [Step; 2],
    pack: wgpu::BindGroup,
}

struct Acts {
    max_rows: usize,
    x: wgpu::Buffer,
    normed: wgpu::Buffer,
    qkv: wgpu::Buffer,
    query: wgpu::Buffer,
    att: wgpu::Buffer,
    hidden: wgpu::Buffer,
    logits: wgpu::Buffer,
    best: wgpu::Buffer,
    state: wgpu::Buffer,
    win_meta: wgpu::Buffer,
    staging: wgpu::Buffer,
}

struct Plan {
    layers: Vec<LayerPlan>,
    final_norm: Step,
    head: [Step; 2],
    top: Step,
}

struct Work {
    gen: u64,
    /// Number of windows currently backed by `cross` and `caches`.
    alloc_windows: usize,
    /// Positions per window that `caches` hold.
    room: u32,
    /// Row count currently written into `params` for norms, gemv, and gelu.
    last_rows: u32,
    cross: Vec<wgpu::Buffer>,
    caches: Vec<wgpu::Buffer>,
    acts: Acts,
    plan: Plan,
    params: Params,
    slot_gen: Vec<u64>,
    slot_cross: Vec<(u32, Option<Counts>)>,
    slot_rows: Vec<[Vec<u32>; ROWS]>,
    state: Vec<u32>,
    win_meta: Vec<u32>,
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
    wide: wgpu::Buffer,
    layers: Vec<LayerWeights>,
    head: Mat,
    final_norm: [wgpu::Buffer; 2],
    blocked: wgpu::Buffer,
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
        let most = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if Self::cache_bytes(cfg, cfg.max_tokens, 1) > most
            || Self::cross_bytes(cfg, 1) > most
            || 4 * ROWS as u64 * cfg.vocab as u64 > most
        {
            return Err("Whisper's decoder is above the buffer limit of this GPU".into());
        }

        let floats = |values: &[f32]| gpu.upload("trit-wd-norm", bytemuck::cast_slice(values));
        let upload = |norm: &NormRef| Ok::<_, String>([floats(norm.0)?, floats(norm.1)?]);
        let final_bufs = upload(&final_norm)?;
        let mut layers = Vec::with_capacity(uploads.len());
        for l in uploads {
            layers.push(LayerWeights {
                norms: [
                    upload(&l.norms[0])?,
                    upload(&l.norms[1])?,
                    upload(&l.norms[2])?,
                ],
                norm_eps: [l.norms[0].2, l.norms[1].2, l.norms[2].2],
                qkv: l.qkv,
                out: l.out,
                cross_q: l.cross_q,
                cross_out: l.cross_out,
                fc1: l.fc1,
                fc2: l.fc2,
            });
        }

        let mut params = Params::new(gpu, S_LAYERS + layers.len() * LAYER_SLOTS)?;
        let rows = ROWS as u32;
        let eps = |e: f32| [rows, d, e.to_bits(), 0];
        let gelu_groups = (rows * cfg.ffn).div_ceil(256);
        params.set(S_LN, eps(final_norm.2));
        params.set(S_SHAPE, [d, cfg.heads, FIRST_TOKENS, 0]);
        params.set(S_CROSS, [d, cfg.heads, cfg.positions, 0]);
        params.set(S_GELU, [rows * cfg.ffn, gelu_groups, 0, 0]);
        params.set(S_PACK, [cfg.positions * 2 * d, 0, 0, 0]);
        params.set(S_TOP, [cfg.vocab, MOST_OFFERS as u32, 0, 0]);
        let shape = |m: &Mat, add: u32| [rows, m.n(), m.k(), m.flags() | add];
        params.set(S_HEAD, shape(&head, 0));
        for (i, l) in layers.iter().enumerate() {
            let slot = S_LAYERS + i * LAYER_SLOTS;
            for (n, &e) in l.norm_eps.iter().enumerate() {
                params.set(slot + n, eps(e));
            }
            for (n, (m, add)) in [
                (&l.qkv, 0),
                (&l.out, FLAG_ADD),
                (&l.cross_q, 0),
                (&l.cross_out, FLAG_ADD),
                (&l.fc1, 0),
                (&l.fc2, FLAG_ADD),
            ]
            .into_iter()
            .enumerate()
            {
                params.set(slot + 3 + n, shape(m, add));
            }
        }

        let scopes = super::push_scopes(device);
        params.write(gpu.queue());
        let vocab = cfg.vocab as usize;
        let blocked = storage(device, "trit-wd-blocked", 4 * vocab.div_ceil(32))?;
        let cross: Vec<wgpu::Buffer> = (0..layers.len())
            .map(|_| storage(device, "trit-wd-cross", Self::cross_bytes(cfg, 1) as usize))
            .collect::<Result<_, _>>()?;
        let caches: Vec<wgpu::Buffer> = (0..layers.len())
            .map(|_| {
                storage(
                    device,
                    "trit-wd-cache",
                    Self::cache_bytes(cfg, FIRST_TOKENS, 1) as usize,
                )
            })
            .collect::<Result<_, _>>()?;
        let acts = Self::alloc_acts(device, cfg, 1)?;
        let plan = Self::build_plan(
            gpu,
            ops,
            cfg,
            &wide,
            &layers,
            &head,
            &final_bufs,
            &blocked,
            &cross,
            &caches,
            &acts,
            &params,
        );
        super::pop_scopes(scopes)?;

        let state_len = Self::state_words(cfg, 1);
        let decoder = Self {
            device: device.clone(),
            queue: gpu.queue().clone(),
            cfg,
            gpu,
            ops,
            wide,
            layers,
            head,
            final_norm: final_bufs,
            blocked,
            profile: gpu.timestamps(),
            work: Mutex::new(Work {
                gen: 0,
                alloc_windows: 1,
                room: FIRST_TOKENS,
                last_rows: rows,
                cross,
                caches,
                acts,
                plan,
                params,
                slot_gen: vec![0],
                slot_cross: vec![(cfg.positions, None)],
                slot_rows: vec![Default::default()],
                state: vec![0; state_len],
                win_meta: vec![0; WIN_META_WORDS],
                blocked: Vec::new(),
                #[cfg(test)]
                fail_next: false,
            }),
        };
        encoder.drop_cross_staging();
        Ok(decoder)
    }

    /// Maximum concurrent windows that fit within device binding limits and
    /// `KV_BUDGET_BYTES` for `beams` beams.
    #[cfg(test)]
    pub(crate) fn batch_capacity(&self, beams: usize) -> usize {
        if beams == 0 || beams > ROWS {
            return 1;
        }
        let limits = self.device.limits();
        let most = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let cfg = self.cfg;
        let n_layers = self.layers.len() as u64;
        let per_win_cross = Self::cross_bytes(cfg, 1);
        let per_win_cache_max = Self::cache_bytes(cfg, cfg.max_tokens, 1);
        let per_win_logits = 4 * ROWS as u64 * cfg.vocab as u64;
        let per_win_hidden = 4 * ROWS as u64 * cfg.ffn.max(3 * cfg.d) as u64;
        let per_win_state = 4 * (ROWS * (ROW_META_WORDS + cfg.max_tokens as usize)) as u64;
        let per_win_total = n_layers * (per_win_cross + per_win_cache_max);
        let by_buf = (most / per_win_cross.max(1))
            .min(most / per_win_cache_max.max(1))
            .min(most / per_win_logits.max(1))
            .min(most / per_win_hidden.max(1))
            .min(most / per_win_state.max(1));
        let by_mem = KV_BUDGET_BYTES / per_win_total.max(1);
        by_buf.min(by_mem).min(MAX_WINDOWS as u64).max(1) as usize
    }

    /// Bytes per layer for `windows` windows of packed f16 cross-KV.
    fn cross_bytes(cfg: Cfg, windows: usize) -> u64 {
        4 * windows as u64 * cfg.positions as u64 * cfg.d as u64
    }

    /// Bytes per layer for `windows` windows of `tokens` positions of packed f16 self-KV.
    fn cache_bytes(cfg: Cfg, tokens: u32, windows: usize) -> u64 {
        4 * windows as u64 * tokens as u64 * ROWS as u64 * cfg.d as u64
    }

    fn state_words(cfg: Cfg, windows: usize) -> usize {
        windows * ROWS * (ROW_META_WORDS + cfg.max_tokens as usize)
    }

    fn alloc_acts(device: &wgpu::Device, cfg: Cfg, windows: usize) -> Result<Acts, String> {
        let max_rows = windows * ROWS;
        let [width, ffn, vocab] = [cfg.d, cfg.ffn, cfg.vocab].map(|n| n as usize);
        let of_rows = |label, cols: usize| storage(device, label, 4 * max_rows * cols);
        let state_len = Self::state_words(cfg, windows);
        let staging_bytes = (4 * max_rows * vocab) as u64;
        Ok(Acts {
            max_rows,
            x: of_rows("trit-wd-x", width)?,
            normed: of_rows("trit-wd-normed", width)?,
            qkv: of_rows("trit-wd-qkv", 3 * width)?,
            query: of_rows("trit-wd-query", width)?,
            att: of_rows("trit-wd-att", width)?,
            hidden: of_rows("trit-wd-hidden", ffn)?,
            logits: of_rows("trit-wd-logits", vocab)?,
            best: of_rows("trit-wd-best", TOP_BYTES as usize / 4)?,
            state: storage(device, "trit-wd-state", 4 * state_len)?,
            win_meta: storage(device, "trit-wd-win-meta", 4 * windows * WIN_META_WORDS)?,
            staging: readback(device, staging_bytes),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_plan(
        gpu: &WgpuGpu,
        ops: &Ops,
        cfg: Cfg,
        wide: &wgpu::Buffer,
        layers: &[LayerWeights],
        head: &Mat,
        final_norm: &[wgpu::Buffer; 2],
        blocked: &wgpu::Buffer,
        cross: &[wgpu::Buffer],
        caches: &[wgpu::Buffer],
        acts: &Acts,
        params: &Params,
    ) -> Plan {
        let at = params.buffer.clone();
        let run = |op: &Op, buffers: &[&wgpu::Buffer], slot, groups| {
            op.step(gpu, buffers.iter().copied(), (&at, slot), groups)
        };
        let product = |m: &Mat, x, y, slot| {
            let scales = m.scales().expect("int8 weights have scales");
            let buffers = [x, m.weight(), scales, y, m.bias().unwrap_or(gpu.dummy())];
            [
                run(
                    &ops.gemv,
                    &buffers,
                    slot,
                    Groups::Fixed(m.n().div_ceil(8), 1),
                ),
                run(
                    &ops.gemv_batch,
                    &buffers,
                    slot,
                    Groups::Columns(m.n().div_ceil(16), 8, 1),
                ),
            ]
        };
        let norm = |[w, b]: &[wgpu::Buffer; 2], slot| {
            run(
                &ops.norm,
                &[&acts.x, w, b, &acts.normed],
                slot,
                Groups::Times(1, 1),
            )
        };
        // Each f16 vec4<u32> holds 8 values, so K+V (2 * d floats) is d / 4 vec4<u32>.
        let kv_groups = (cfg.d / 4).div_ceil(64);
        let layer_plans = layers
            .iter()
            .zip(cross)
            .zip(caches)
            .enumerate()
            .map(|(i, ((l, cross_buf), cache_buf))| {
                let slot = S_LAYERS + i * LAYER_SLOTS;
                LayerPlan {
                    norm0: norm(&l.norms[0], slot),
                    qkv: product(&l.qkv, &acts.normed, &acts.qkv, slot + 3),
                    store: run(
                        &ops.store,
                        &[&acts.qkv, cache_buf, &acts.state],
                        S_SHAPE,
                        Groups::Across(kv_groups),
                    ),
                    own: run(
                        &ops.own,
                        &[&acts.qkv, cache_buf, &acts.state, &acts.att],
                        S_SHAPE,
                        Groups::Across(cfg.heads),
                    ),
                    out: product(&l.out, &acts.att, &acts.x, slot + 4),
                    norm1: norm(&l.norms[1], slot + 1),
                    cross_q: product(&l.cross_q, &acts.normed, &acts.query, slot + 5),
                    cross: run(
                        &ops.cross,
                        &[&acts.query, cross_buf, &acts.win_meta, &acts.att],
                        S_CROSS,
                        Groups::Fixed(cfg.heads, 1),
                    ),
                    cross_out: product(&l.cross_out, &acts.att, &acts.x, slot + 6),
                    norm2: norm(&l.norms[2], slot + 2),
                    fc1: product(&l.fc1, &acts.normed, &acts.hidden, slot + 7),
                    gelu: run(&ops.gelu, &[&acts.hidden], S_GELU, Groups::Values(cfg.ffn)),
                    fc2: product(&l.fc2, &acts.hidden, &acts.x, slot + 8),
                    pack: ops.pack.bind(gpu, [wide, cross_buf], (&at, S_PACK)),
                }
            })
            .collect();
        Plan {
            layers: layer_plans,
            final_norm: norm(final_norm, S_LN),
            head: product(head, &acts.normed, &acts.logits, S_HEAD),
            top: run(
                &ops.top,
                &[&acts.logits, blocked, &acts.best],
                S_TOP,
                Groups::Times(1, 1),
            ),
        }
    }

    /// Ensures `cross`, `caches`, and `acts` hold at least `need_windows` windows
    /// and `need_room` token positions, copying existing window data.
    fn ensure_capacity(
        &self,
        work: &mut Work,
        need_windows: usize,
        need_room: u32,
    ) -> Result<(), String> {
        let new_win = need_windows.max(work.alloc_windows);
        let new_room = if need_room > work.room {
            if need_room > self.cfg.max_tokens {
                return Err("more tokens than the decoder has positions".into());
            }
            need_room
                .next_multiple_of(FIRST_TOKENS)
                .min(self.cfg.max_tokens)
        } else {
            work.room
        };
        if new_win == work.alloc_windows && new_room == work.room {
            return Ok(());
        }
        let grow_win = new_win > work.alloc_windows;
        let grow_room = new_room > work.room;
        let old_win = work.alloc_windows;
        let old_room = work.room;

        let scopes = super::push_scopes(&self.device);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let cross = if grow_win {
            let bytes = Self::cross_bytes(self.cfg, new_win);
            let old_bytes = Self::cross_bytes(self.cfg, old_win);
            let mut next = Vec::with_capacity(self.layers.len());
            for old in &work.cross {
                let buf = storage(&self.device, "trit-wd-cross", bytes as usize)?;
                encoder.copy_buffer_to_buffer(old, 0, &buf, 0, old_bytes);
                next.push(buf);
            }
            Some(next)
        } else {
            None
        };
        let cache_bytes = Self::cache_bytes(self.cfg, new_room, new_win);
        let old_win_cache = Self::cache_bytes(self.cfg, old_room, 1);
        let new_win_cache = Self::cache_bytes(self.cfg, new_room, 1);
        let mut caches = Vec::with_capacity(self.layers.len());
        for old in &work.caches {
            let buf = storage(&self.device, "trit-wd-cache", cache_bytes as usize)?;
            if grow_room {
                for s in 0..old_win as u64 {
                    encoder.copy_buffer_to_buffer(
                        old,
                        s * old_win_cache,
                        &buf,
                        s * new_win_cache,
                        old_win_cache,
                    );
                }
            } else {
                encoder.copy_buffer_to_buffer(old, 0, &buf, 0, old_win as u64 * old_win_cache);
            }
            caches.push(buf);
        }
        self.queue.submit([encoder.finish()]);

        if let Some(cross) = cross {
            work.cross = cross;
        }
        work.caches = caches;
        if grow_win {
            work.acts = Self::alloc_acts(&self.device, self.cfg, new_win)?;
            work.slot_gen.resize(new_win, 0);
            work.slot_cross.resize(new_win, (self.cfg.positions, None));
            work.slot_rows.resize_with(new_win, Default::default);
            work.state.resize(Self::state_words(self.cfg, new_win), 0);
            work.win_meta.resize(new_win * WIN_META_WORDS, 0);
        }
        work.room = new_room;
        work.alloc_windows = new_win;
        work.params
            .set(S_SHAPE, [self.cfg.d, self.cfg.heads, new_room, 0]);
        work.params.write(&self.queue);
        work.plan = Self::build_plan(
            self.gpu,
            self.ops,
            self.cfg,
            &self.wide,
            &self.layers,
            &self.head,
            &self.final_norm,
            &self.blocked,
            &work.cross,
            &work.caches,
            &work.acts,
            &work.params,
        );
        super::pop_scopes(scopes)?;
        Ok(())
    }

    /// Updates `params` row counts when the active batch row count changes.
    fn sync_rows(&self, work: &mut Work, rows: u32) {
        if work.last_rows == rows {
            return;
        }
        work.last_rows = rows;
        let gelu_n = rows * self.cfg.ffn;
        work.params.set_after(S_LN, 0, [rows]);
        work.params
            .set(S_GELU, [gelu_n, gelu_n.div_ceil(256), 0, 0]);
        work.params.set_after(S_HEAD, 0, [rows]);
        for i in 0..self.layers.len() {
            let slot = S_LAYERS + i * LAYER_SLOTS;
            for off in 0..LAYER_SLOTS {
                work.params.set_after(slot + off, 0, [rows]);
            }
        }
    }

    /// Encodes `mel` into window slot `batch_slot` and keeps its keys and
    /// values on the GPU. Returns the generation number of this window.
    pub(crate) fn begin_window(
        &self,
        batch_slot: usize,
        encoder: &AudioEncoder,
        mel: &[f32],
    ) -> Result<u64, String> {
        if batch_slot >= MAX_WINDOWS {
            return Err("window slot above decoder limit".into());
        }
        let mut work = self.work.lock();
        let room = work.room;
        self.ensure_capacity(&mut work, batch_slot + 1, room)?;
        work.gen += 1;
        let gen = work.gen;
        let (d, positions) = (self.cfg.d, self.cfg.positions);
        let out_off = batch_slot as u32 * positions * (d / 4);
        let groups = Cell::new(0);
        let work = &mut *work;
        let (slot_cross, params, plan) = (&mut work.slot_cross, &mut work.params, &work.plan);
        let before = |t: u32, counts: Option<Counts>| {
            let values = t * 2 * d;
            slot_cross[batch_slot] = (t, counts);
            params.set(S_PACK, [values, out_off, 0, 0]);
            params.write(&self.queue);
            groups.set((values / 8).div_ceil(256));
        };
        encoder.encode_resident(mel, before, |pass, layer| {
            let pack = &plan.layers[layer].pack;
            self.ops.pack.run(pass, pack, (groups.get(), 1));
        })?;
        work.slot_gen[batch_slot] = gen;
        for rows in &mut work.slot_rows[batch_slot] {
            rows.clear();
        }
        Ok(gen)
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

    /// Feeds prompt tokens for one or more window slots together, running up to
    /// `ROWS` prompt tokens per window per pass.
    pub(crate) fn feed_batch(&self, reqs: &[WgpuPromptReq<'_>]) -> Result<Vec<Buf>, String> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let (d, vocab) = (self.cfg.d as usize, self.cfg.vocab as usize);
        let mut work = self.work.lock();
        let mut histories: Vec<Vec<u32>> = Vec::with_capacity(reqs.len());
        let mut total_rows_per_req: Vec<usize> = Vec::with_capacity(reqs.len());
        let mut outs: Vec<Buf> = Vec::with_capacity(reqs.len());
        for req in reqs {
            self.check_slot(&work, req.batch_slot, req.gen, req.x)?;
            if req.seen != 0 && work.slot_rows[req.batch_slot][0].len() < req.seen {
                return Err("the slot does not hold the prompt".into());
            }
            let mut h = work.slot_rows[req.batch_slot][0].clone();
            h.truncate(req.seen);
            histories.push(h);
            total_rows_per_req.push(req.x.len() / d);
            outs.push(Buf::scratch(vocab * (1 + usize::from(req.both))));
        }

        let max_chunks = total_rows_per_req
            .iter()
            .map(|n| n.div_ceil(ROWS))
            .max()
            .unwrap_or(0);
        let mut x_pack = Vec::new();
        for chunk in 0..max_chunks {
            x_pack.clear();
            let mut win_entries = Vec::new();
            let mut row_entries: Vec<(usize, usize, usize)> = Vec::new(); // (batch_slot, beam_slot, req_idx)
            let mut hist_slices: Vec<(usize, usize)> = Vec::new(); // (req_idx, len)
            let mut read_rows = Vec::new();
            let mut read_targets: Vec<(usize, bool)> = Vec::new(); // (req_idx, is_first)
            let mut cur_row = 0usize;

            for (ri, req) in reqs.iter().enumerate() {
                let start_tok = chunk * ROWS;
                let total = total_rows_per_req[ri];
                if start_tok >= total {
                    continue;
                }
                let take = (total - start_tok).min(ROWS);
                let base_len = histories[ri].len();
                let slice = &req.x[start_tok * d..(start_tok + take) * d];
                x_pack.extend_from_slice(slice);
                for r in 0..take {
                    histories[ri].push(((base_len + r) * ROWS + r) as u32);
                    row_entries.push((req.batch_slot, r, ri));
                    hist_slices.push((ri, base_len + r + 1));
                }
                win_entries.push((req.batch_slot, cur_row, take));
                if req.both && chunk == 0 {
                    read_rows.push(cur_row);
                    read_targets.push((ri, true));
                }
                if start_tok + take == total {
                    read_rows.push(cur_row + take - 1);
                    read_targets.push((ri, false));
                }
                cur_row += take;
            }

            let meta_views: Vec<(usize, usize, &[u32])> = row_entries
                .iter()
                .zip(&hist_slices)
                .map(|(&(bs, beam, _), &(ri, hlen))| (bs, beam, &histories[ri][..hlen]))
                .collect();
            let got = self.run_batch(
                &mut work,
                &x_pack,
                &win_entries,
                &meta_views,
                BatchRead::Logits(&read_rows),
            )?;
            for (i, &(ri, is_first)) in read_targets.iter().enumerate() {
                let dst = if is_first {
                    &mut outs[ri][..vocab]
                } else {
                    let len = outs[ri].len();
                    &mut outs[ri][len - vocab..]
                };
                dst.copy_from_slice(&got[i * vocab..(i + 1) * vocab]);
            }
        }
        for (ri, req) in reqs.iter().enumerate() {
            for slot in &mut work.slot_rows[req.batch_slot] {
                slot.clone_from(&histories[ri]);
            }
        }
        Ok(outs)
    }

    /// Runs one batched decoder step across all active windows in `reqs`.
    pub(crate) fn step_batch(&self, reqs: &[WgpuStepReq<'_>]) -> Result<Vec<StepOut>, String> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let mut work = self.work.lock();
        #[cfg(test)]
        if std::mem::take(&mut work.fail_next) {
            return Err("a failure for a test".into());
        }
        let d = self.cfg.d as usize;
        let vocab = self.cfg.vocab as usize;
        let mut next_rows: Vec<[Vec<u32>; ROWS]> = Vec::with_capacity(reqs.len());
        let mut x_pack = Vec::new();
        let mut win_entries = Vec::with_capacity(reqs.len());
        let mut meta_refs: Vec<(usize, usize, usize, usize)> = Vec::new(); // (bs, beam, ri, i)
        let mut any_top = false;
        let mut logit_rows = Vec::new();
        let mut cur_row = 0usize;

        for (ri, req) in reqs.iter().enumerate() {
            self.check_slot(&work, req.batch_slot, req.gen, req.x)?;
            let m = req.from.len();
            if m == 0
                || m > ROWS
                || req.seen.len() != m
                || req.x.len() != m * d
                || req.offered > MOST_OFFERS
            {
                return Err("more beams than the decoder has rows".into());
            }
            let mut rows: [Vec<u32>; ROWS] = Default::default();
            for (i, (&from, &seen)) in req.from.iter().zip(req.seen).enumerate() {
                let source = work.slot_rows[req.batch_slot]
                    .get(from as usize)
                    .ok_or("no such slot")?;
                let source = source.get(..seen).ok_or("the slot has fewer tokens")?;
                rows[i] = Vec::with_capacity(seen + 1);
                rows[i].extend_from_slice(source);
                rows[i].push((seen * ROWS + i) as u32);
                meta_refs.push((req.batch_slot, i, ri, i));
            }
            win_entries.push((req.batch_slot, cur_row, m));
            if req.offered == 0 {
                logit_rows.extend(cur_row..cur_row + m);
            } else {
                any_top = true;
            }
            x_pack.extend_from_slice(req.x);
            next_rows.push(rows);
            cur_row += m;
        }

        let meta_views: Vec<(usize, usize, &[u32])> = meta_refs
            .iter()
            .map(|&(bs, beam, ri, i)| (bs, beam, next_rows[ri][i].as_slice()))
            .collect();
        let read = if any_top && logit_rows.is_empty() {
            BatchRead::Top(cur_row)
        } else if !any_top {
            BatchRead::Logits(&logit_rows)
        } else {
            BatchRead::Mixed
        };
        let mut outs = Vec::with_capacity(reqs.len());
        match read {
            BatchRead::Top(_) => {
                let words = self.run_batch(&mut work, &x_pack, &win_entries, &meta_views, read)?;
                let mut offset = 0usize;
                for req in reqs {
                    let m = req.from.len();
                    outs.push(decode_offers(&words[offset..offset + m * 16], req.offered));
                    offset += m * 16;
                }
            }
            BatchRead::Logits(_) => {
                let vals = self.run_batch(&mut work, &x_pack, &win_entries, &meta_views, read)?;
                let mut offset = 0usize;
                for req in reqs {
                    let n = req.from.len() * vocab;
                    let mut buf = Buf::scratch(n);
                    buf.copy_from_slice(&vals[offset..offset + n]);
                    outs.push(StepOut::Logits(buf));
                    offset += n;
                }
            }
            BatchRead::Mixed => {
                // Rare mixed case: read logits for all rows requesting them,
                // and top offers separately for simplicity.
                let vals = self.run_batch(
                    &mut work,
                    &x_pack,
                    &win_entries,
                    &meta_views,
                    BatchRead::Logits(&logit_rows),
                )?;
                let words = self.run_batch(
                    &mut work,
                    &x_pack,
                    &win_entries,
                    &meta_views,
                    BatchRead::Top(cur_row),
                )?;
                let mut l_off = 0usize;
                let mut row_off = 0usize;
                for req in reqs {
                    let m = req.from.len();
                    if req.offered == 0 {
                        let n = m * vocab;
                        let mut buf = Buf::scratch(n);
                        buf.copy_from_slice(&vals[l_off..l_off + n]);
                        outs.push(StepOut::Logits(buf));
                        l_off += n;
                    } else {
                        outs.push(decode_offers(
                            &words[row_off * 16..(row_off + m) * 16],
                            req.offered,
                        ));
                    }
                    row_off += m;
                }
            }
        }
        for (req, rows) in reqs.iter().zip(next_rows) {
            work.slot_rows[req.batch_slot] = rows;
        }
        Ok(outs)
    }

    #[cfg(test)]
    pub(crate) fn fail_next_step(&self) {
        self.work.lock().fail_next = true;
    }

    fn check_slot(
        &self,
        work: &Work,
        batch_slot: usize,
        gen: u64,
        x: &[f32],
    ) -> Result<(), String> {
        if batch_slot >= work.alloc_windows || work.slot_gen[batch_slot] != gen {
            return Err("another window took the decoder".into());
        }
        if x.is_empty() || !x.len().is_multiple_of(self.cfg.d as usize) {
            return Err("the input is not whole rows".into());
        }
        Ok(())
    }

    fn run_batch(
        &self,
        work: &mut Work,
        x: &[f32],
        win_entries: &[(usize, usize, usize)], // (batch_slot, row_start, row_count)
        meta_views: &[(usize, usize, &[u32])], // (batch_slot, beam_slot, history)
        read: BatchRead<'_>,
    ) -> Result<Buf, String> {
        let rows = meta_views.len() as u32;
        let max_tok = meta_views
            .iter()
            .map(|(_, _, h)| h.len())
            .max()
            .unwrap_or(0) as u32;
        let alloc_win = work.alloc_windows;
        if max_tok > work.room {
            self.ensure_capacity(work, alloc_win, max_tok)?;
        }
        if rows as usize > work.acts.max_rows {
            let need_win = (rows as usize).div_ceil(ROWS);
            let room = work.room;
            self.ensure_capacity(work, need_win, room)?;
        }
        self.sync_rows(work, rows);

        let hist_base = meta_views.len() * ROW_META_WORDS;
        let mut cursor = hist_base;
        for (r, &(bs, beam, hist)) in meta_views.iter().enumerate() {
            let base = r * ROW_META_WORDS;
            work.state[base] = bs as u32;
            work.state[base + 1] = beam as u32;
            work.state[base + 2] = hist.len() as u32 - 1;
            work.state[base + 3] = cursor as u32;
            work.state[cursor..cursor + hist.len()].copy_from_slice(hist);
            cursor += hist.len();
        }
        for (w, &(bs, row_start, row_count)) in win_entries.iter().enumerate() {
            let (t, counts) = work.slot_cross[bs];
            let cw = count_words(counts);
            let mbase = w * WIN_META_WORDS;
            work.win_meta[mbase] = bs as u32;
            work.win_meta[mbase + 1] = row_start as u32;
            work.win_meta[mbase + 2] = row_count as u32;
            work.win_meta[mbase + 3] = t;
            work.win_meta[mbase + 4] = cw[0];
            work.win_meta[mbase + 5] = cw[1];
            work.win_meta[mbase + 6] = cw[2];
            work.win_meta[mbase + 7] = cw[3];
        }
        let active_windows = win_entries.len() as u32;
        let batched_gemv = usize::from(rows > ROWS as u32);

        let scopes = super::push_scopes(&self.device);
        work.params.write(&self.queue);
        self.queue
            .write_buffer(&work.acts.x, 0, bytemuck::cast_slice(x));
        self.queue.write_buffer(
            &work.acts.state,
            0,
            bytemuck::cast_slice(&work.state[..cursor]),
        );
        self.queue.write_buffer(
            &work.acts.win_meta,
            0,
            bytemuck::cast_slice(&work.win_meta[..win_entries.len() * WIN_META_WORDS]),
        );

        let mut encoder = self.device.create_command_encoder(&Default::default());
        let stamps = Stamps::new(&self.device, self.profile);
        let mut marks = stamps.marks();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            let run1 =
                |pass: &mut wgpu::ComputePass<'_>, marks: &mut ops::Marks<'_>, step: &Step| {
                    ops::run(std::slice::from_ref(step), pass, rows, marks);
                };
            for lp in &work.plan.layers {
                run1(&mut pass, &mut marks, &lp.norm0);
                run1(&mut pass, &mut marks, &lp.qkv[batched_gemv]);
                run1(&mut pass, &mut marks, &lp.store);
                run1(&mut pass, &mut marks, &lp.own);
                run1(&mut pass, &mut marks, &lp.out[batched_gemv]);
                run1(&mut pass, &mut marks, &lp.norm1);
                run1(&mut pass, &mut marks, &lp.cross_q[batched_gemv]);
                if let Step::Run {
                    name, pipe, group, ..
                } = &lp.cross
                {
                    marks.at(&mut pass, name);
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, group, &[]);
                    pass.dispatch_workgroups(self.cfg.heads, active_windows, 1);
                }
                run1(&mut pass, &mut marks, &lp.cross_out[batched_gemv]);
                run1(&mut pass, &mut marks, &lp.norm2);
                run1(&mut pass, &mut marks, &lp.fc1[batched_gemv]);
                run1(&mut pass, &mut marks, &lp.gelu);
                run1(&mut pass, &mut marks, &lp.fc2[batched_gemv]);
            }
            run1(&mut pass, &mut marks, &work.plan.final_norm);
            run1(&mut pass, &mut marks, &work.plan.head[batched_gemv]);
            if matches!(read, BatchRead::Top(_)) {
                run1(&mut pass, &mut marks, &work.plan.top);
            }
            marks.at(&mut pass, "end");
        }
        let row_bytes = 4 * u64::from(self.cfg.vocab);
        let bytes = match read {
            BatchRead::Top(m) => {
                let bytes = m as u64 * TOP_BYTES;
                encoder.copy_buffer_to_buffer(&work.acts.best, 0, &work.acts.staging, 0, bytes);
                bytes
            }
            BatchRead::Logits(rows) => {
                for (i, row) in rows.iter().enumerate() {
                    let (from, to) = (*row as u64 * row_bytes, i as u64 * row_bytes);
                    encoder.copy_buffer_to_buffer(
                        &work.acts.logits,
                        from,
                        &work.acts.staging,
                        to,
                        row_bytes,
                    );
                }
                rows.len() as u64 * row_bytes
            }
            BatchRead::Mixed => unreachable!("handled by caller"),
        };
        let names = marks.into_names();
        stamps.submit(&self.device, &self.queue, encoder, &names);
        let out = if bytes == 0 {
            Ok(Buf::scratch(0))
        } else {
            read_mapped(&work.acts.staging, bytes, "whisper decoder step", |view| {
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

fn decode_offers(words: &[f32], offered: usize) -> StepOut {
    let offers = words.as_chunks::<16>().0.iter().map(|row| {
        let (top, log_sum) = (row[0], row[1].ln());
        let pairs = row[2..].as_chunks::<2>().0.iter().take(offered);
        let named = pairs.filter(|pair| pair[0].to_bits() != u32::MAX);
        named
            .map(|p| (p[0].to_bits() as usize, (p[1] - top) - log_sum))
            .collect()
    });
    StepOut::Offers(offers.collect())
}

enum BatchRead<'a> {
    Logits(&'a [usize]),
    Top(usize),
    Mixed,
}
