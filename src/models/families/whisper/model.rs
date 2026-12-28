//! The Whisper network (OpenAI Whisper, Distil-Whisper, large-v3-turbo):
//! conv stem and pre-norm transformer encoder over 1500 positions, and a
//! transformer decoder with self- and cross-attention. Tensor names follow
//! the Hugging Face `WhisperForConditionalGeneration` files.

use crate::config::Json;
use crate::cpu::kernels::{QuantSpec, Quantized};
use crate::cpu::pace::Pace;
use crate::cpu::{buf::Buf, gemm::Dense, team, tensors::Tensors};
use crate::layers::{
    add_into, attention, attention_step_kv_group, attention_steps, attention_with,
    attention_with_head, stacked, HeadMajor, Norm,
};
use crate::models::files::Files;
use crate::models::on_cpu::OnCpu;
use crate::models::parts::audio_encoder::{Encoded, Encoder, EncoderShape, QLayer, GELU};
use parking_lot::MutexGuard;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(all(
    feature = "gpu",
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
mod gpu;
#[cfg(not(all(
    feature = "gpu",
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
)))]
#[path = "model/no_gpu.rs"]
mod gpu;

#[derive(Clone)]
pub struct Config {
    pub d: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub encoder_heads: usize,
    pub decoder_heads: usize,
    pub encoder_ffn: usize,
    pub decoder_ffn: usize,
    pub mels: usize,
    pub vocab: usize,
    /// Encoder positions: 1500 for a 30 s window.
    pub positions: usize,
    /// 1 of this many positions of the silence after the audio runs.
    pub keep: usize,
    /// Decoder positions: prompt plus text, 448.
    pub max_tokens: usize,
}

/// The bytes of cross-attention keys and values, as f32, from which a decoder
/// keeps them as f16. Below it they stay in the L3 cache between two tokens.
const HALVE_FROM: usize = 48 << 20;

impl Config {
    /// 1 of this many positions of the silence after the audio runs (`silence`
    /// has the measurements). The encoder of large-v3 uses that silence more
    /// than the smaller ones do, and the one of tiny too much for any gap.
    fn silence_kept(d: usize) -> usize {
        match d {
            512 | 768 | 1024 => 4,
            1280 => 3,
            _ => 1,
        }
    }

    /// Whether the decoder keeps its cross-attention keys and values as f16.
    fn halves(&self) -> bool {
        self.decoder_layers * self.positions * 2 * self.d * size_of::<f32>() >= HALVE_FROM
    }

    /// The keys and values of one decoder layer, in the form that its steps read.
    fn kept(&self, cross: HeadMajor) -> HeadMajor {
        match self.halves() {
            true => cross.halved(),
            false => cross,
        }
    }

    pub fn parse(json: &Json) -> Result<Self, String> {
        let num = |key: &str| json.num(key);
        let config = Self {
            d: num("d_model")?,
            encoder_layers: num("encoder_layers")?,
            decoder_layers: num("decoder_layers")?,
            encoder_heads: num("encoder_attention_heads")?,
            decoder_heads: num("decoder_attention_heads")?,
            encoder_ffn: num("encoder_ffn_dim")?,
            decoder_ffn: num("decoder_ffn_dim")?,
            mels: num("num_mel_bins")?,
            vocab: num("vocab_size")?,
            positions: num("max_source_positions")?,
            keep: Self::silence_kept(num("d_model")?),
            max_tokens: num("max_target_positions")?,
        };
        if config.d == 0
            || config.encoder_heads == 0
            || config.decoder_heads == 0
            || config.vocab == 0
            || config.max_tokens == 0
            || !config.d.is_multiple_of(config.encoder_heads)
            || !config.d.is_multiple_of(config.decoder_heads)
            || json.flag("scale_embedding") == Some(true)
        {
            return Err("config.json describes a Whisper shape this engine does not run".into());
        }
        Ok(config)
    }
}

struct DecoderLayer {
    norm_self: Norm,
    self_qkv: Dense,
    self_out: Dense,
    norm_cross: Norm,
    cross_q: Dense,
    /// Cross-attention k and v, applied once per window to the encoder output.
    cross_kv: Dense,
    cross_out: Dense,
    norm_ffn: Norm,
    fc1: Dense,
    fc2: Dense,
}

struct CpuWhisper {
    encoder: Encoder,
    /// Token embeddings; also the output projection (tied).
    embed: Dense,
    decoder_positions: Vec<f32>,
    decoder: Vec<DecoderLayer>,
    decoder_norm: Norm,
    /// How the threads share a beam step.
    pace: Pace,
}

pub struct Whisper {
    pub config: Config,
    cpu: OnCpu<CpuWhisper>,
    gpu: Option<gpu::Engine>,
}

thread_local! {
    /// Whole strips of cross-attention keys.
    static TILE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// A normed row, or a tile of the feed-forward, of a beam step.
    static STEP_ROW: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn release_scratch() {
    crate::cpu::buf::discard(&STEP_ROW);
    crate::cpu::buf::discard(&TILE);
}

/// The turn of a call on the decoder of the GPU.
pub struct Turn<'a> {
    now: MutexGuard<'a, ()>,
    since: Instant,
    /// One recording at a time has every place for a window but the first.
    recording: Option<MutexGuard<'a, ()>>,
}

impl<'a> Turn<'a> {
    #[cfg_attr(any(not(feature = "gpu"), target_vendor = "apple"), allow(dead_code))]
    fn new(now: MutexGuard<'a, ()>, recording: Option<MutexGuard<'a, ()>>) -> Self {
        let since = Instant::now();
        Self {
            now,
            since,
            recording,
        }
    }

    /// Lets the calls that wait go first when a recording has had its slice. Its
    /// windows stay at their places on the GPU, and the others use the first one.
    /// Next to 30 minutes, a short call waited for all windows that ran together.
    pub fn pass(&mut self) {
        const SLICE: Duration = Duration::from_millis(20);
        if self.recording.is_some() && self.since.elapsed() >= SLICE {
            MutexGuard::bump(&mut self.now);
            self.since = Instant::now();
        }
    }
}

/// One window slot and prompt tokens for `Whisper::feed_batch`.
pub struct PromptReq<'a> {
    pub session: &'a mut Session,
    pub tokens: &'a [usize],
    pub both: bool,
}

/// One active window's live beams and next tokens for `Whisper::step_batch`.
pub struct StepReq<'a> {
    pub sessions: &'a mut [Session],
    pub tokens: &'a [usize],
    /// Pre-scored top-K offers to return per beam, or 0 for full logits.
    #[cfg_attr(any(not(feature = "gpu"), target_vendor = "apple"), allow(dead_code))]
    pub offered: usize,
}

/// A clone shares the cross-attention
/// keys and copies the self-attention caches (a beam that splits).
pub struct Session {
    cross: Arc<Vec<HeadMajor>>,
    /// Per layer: self-attention keys and values so far, `tokens x d` each.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    pub position: usize,
    /// Where the GPU has this session. The caches above are empty then.
    place: Option<gpu::Place>,
}

impl Clone for Session {
    fn clone(&self) -> Self {
        Self {
            keys: self.keys.clone(),
            values: self.values.clone(),
            position: self.position,
            cross: self.cross.clone(),
            place: self.place.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.keys.clone_from(&source.keys);
        self.values.clone_from(&source.values);
        self.position.clone_from(&source.position);
        self.cross.clone_from(&source.cross);
        self.place.clone_from(&source.place);
    }
}

impl Session {
    pub fn rewind(&mut self, position: usize, d: usize) {
        for cache in self.keys.iter_mut().chain(&mut self.values) {
            cache.truncate(position * d);
        }
        self.position = position;
        if let Some(place) = &mut self.place {
            place.rewind(position);
        }
    }
}

impl CpuWhisper {
    fn load(t: &Tensors, c: &Config) -> Result<Self, String> {
        let d = c.d;
        let encoder = Encoder::load(
            t,
            "model.encoder",
            EncoderShape {
                d,
                layers: c.encoder_layers,
                heads: c.encoder_heads,
                ffn: c.encoder_ffn,
                mels: c.mels,
                positions: c.positions,
                keep: c.keep,
            },
        )?;
        let decoder = (0..c.decoder_layers)
            .map(|i| -> Result<DecoderLayer, String> {
                let p = format!("model.decoder.layers.{i}");
                let own = |n: &str| format!("{p}.self_attn.{n}");
                let cross = |n: &str| format!("{p}.encoder_attn.{n}");
                let step = |name: &str, out, input| Dense::load_deferred(t, &[(name, out)], input);
                Ok(DecoderLayer {
                    norm_self: Norm::load(t, &format!("{p}.self_attn_layer_norm"), d)?,
                    self_qkv: Dense::load_deferred(
                        t,
                        &[
                            (&own("q_proj"), d),
                            (&own("k_proj"), d),
                            (&own("v_proj"), d),
                        ],
                        d,
                    )?,
                    self_out: step(&own("out_proj"), d, d)?,
                    norm_cross: Norm::load(t, &format!("{p}.encoder_attn_layer_norm"), d)?,
                    cross_q: step(&cross("q_proj"), d, d)?,
                    cross_kv: stacked(t, &[&cross("k_proj"), &cross("v_proj")], d, d)?,
                    cross_out: step(&cross("out_proj"), d, d)?,
                    norm_ffn: Norm::load(t, &format!("{p}.final_layer_norm"), d)?,
                    fc1: step(&format!("{p}.fc1"), c.decoder_ffn, d)?,
                    fc2: step(&format!("{p}.fc2"), d, c.decoder_ffn)?,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let decoder_positions =
            t.f32_len("model.decoder.embed_positions.weight", c.max_tokens * d)?;
        let decoder_norm = Norm::load(t, "model.decoder.layer_norm", d)?;

        #[cfg(feature = "gpu")]
        if t.device() == crate::Device::Gpu && encoder.has_gpu() && !decoder.is_empty() {
            let mats: Option<Vec<crate::gpu::encoder::Mat>> = decoder
                .iter()
                .map(|layer| layer.cross_kv.gpu_mat())
                .collect();
            if let Some(mats) = mats {
                if let Err(error) = encoder.attach_cross_kv(mats) {
                    crate::gpu::log_fallback(&error);
                }
            }
        }

        Ok(Self {
            encoder,
            embed: Dense::table(t, "model.decoder.embed_tokens.weight", c.vocab, d)?,
            decoder_positions,
            decoder,
            decoder_norm,
            pace: Pace::default(),
        })
    }

    fn encode(&self, mel: &[f32]) -> Encoded {
        self.encoder.encode(mel)
    }

    /// The input of the decoder: the row of each token plus that of its
    /// position, `at(i)` for token `i`.
    fn rows(&self, c: &Config, tokens: &[usize], at: impl Fn(usize) -> usize) -> Buf {
        let d = c.d;
        let mut x = Buf::scratch(tokens.len() * d);
        for (i, (row, &token)) in x.chunks_exact_mut(d).zip(tokens).enumerate() {
            self.embed.row(token, row);
            let position = &self.decoder_positions[at(i).min(c.max_tokens - 1) * d..][..d];
            row.iter_mut().zip(position).for_each(|(a, b)| *a += b);
        }
        x
    }

    /// The keys and values of the cross-attention.
    fn cross(&self, c: &Config, encoded: &Encoded) -> Vec<HeadMajor> {
        let (encoded, counts) = (&encoded.values[..], encoded.counts);
        let (hd, positions) = (c.d / c.decoder_heads, encoded.len() / c.d);
        // Quantize `encoded` once when decoder cross_kv layers share an Int8/Q8_0 spec.
        let shared_spec = self
            .decoder
            .first()
            .and_then(|l| l.cross_kv.quant_spec())
            .filter(|spec| {
                self.decoder
                    .iter()
                    .all(|l| l.cross_kv.quant_spec() == Some(*spec))
            });
        let shared_q = shared_spec.map(|spec| {
            Quantized::grouped(
                spec.isa,
                encoded,
                positions,
                c.d,
                spec.group,
                spec.half_scales,
            )
        });
        let tiled = shared_q
            .as_ref()
            .and_then(|q| self.cross_in_tiles(c, q, positions));
        if let Some(cross) = tiled {
            let counted = |kv: HeadMajor| kv.counted(counts);
            return cross.into_iter().map(counted).collect();
        }
        self.decoder
            .iter()
            .map(|layer| {
                let kv = match (&shared_q, layer.cross_kv.as_int8()) {
                    (Some(q), Some((w, bias))) => w.forward_biased_quantized(q, positions, bias),
                    _ => layer.cross_kv.forward(encoded, positions),
                };
                c.kept(HeadMajor::new(
                    (&kv, 2 * c.d),
                    (&kv[c.d..], 2 * c.d),
                    positions,
                    (hd, c.decoder_heads),
                ))
                .counted(counts)
            })
            .collect()
    }

    /// The keys and values of all layers in one job: a task multiplies a tile
    /// and puts it at its place, so the floats do not go through memory. One
    /// product, one copy by head, and one rounding to f16 for each layer took
    /// 46 ms in medium. `None` for a shape that does not divide into tiles.
    fn cross_in_tiles(
        &self,
        c: &Config,
        q: &Quantized,
        positions: usize,
    ) -> Option<Vec<HeadMajor>> {
        /// Whole strips of keys.
        const ROWS: usize = 96;
        const MOST: usize = 128;
        let hd = c.d / c.decoder_heads;
        let layers: Option<Vec<_>> = self.decoder.iter().map(|l| l.cross_kv.as_int8()).collect();
        let layers = layers?;
        let unit = layers.first()?.0.unit_rows();
        let fits = unit <= MOST
            && hd.is_multiple_of(unit)
            && layers
                .iter()
                .all(|(w, _)| w.unit_rows() == unit && w.units() * unit == 2 * c.d);
        if !fits {
            return None;
        }
        let mut cross: Vec<HeadMajor> = layers
            .iter()
            .map(|_| HeadMajor::blank(positions, (hd, c.decoder_heads), c.halves()))
            .collect();
        let tiles: Vec<_> = cross.iter_mut().map(HeadMajor::tiles).collect();
        let (q, units) = (q.as_ref(), 2 * c.d / unit);
        team::for_each(layers.len() * units, |task| {
            let (l, u) = (task / units, task % units);
            let (w, bias) = layers[l];
            TILE.with(|tile| {
                let mut tile = tile.borrow_mut();
                if tile.len() < ROWS * unit {
                    tile.resize(ROWS * unit, 0.0);
                }
                for first in (0..positions).step_by(ROWS) {
                    let rows = first..(first + ROWS).min(positions);
                    let tile = &mut tile[..rows.len() * unit];
                    let col = u * unit;
                    // SAFETY: the task owns these columns of layer `l`, and the
                    // tile holds its rows.
                    unsafe {
                        w.forward_q_units_tiled(
                            q,
                            u..u + 1,
                            rows,
                            bias,
                            tile.as_mut_ptr(),
                            unit,
                            first,
                            col,
                        );
                        match col.checked_sub(c.d) {
                            None => tiles[l].put_keys(tile, unit, first, col),
                            Some(col) => tiles[l].put_values(tile, unit, first, col),
                        }
                    }
                }
            });
        });
        drop(tiles);
        Some(cross)
    }

    #[cfg(feature = "gpu")]
    fn cross_from_all_kv(&self, c: &Config, all_kv: &Encoded) -> Vec<HeadMajor> {
        let (all_kv, counts) = (&all_kv.values[..], all_kv.counts);
        let kv_len = all_kv.len() / self.decoder.len().max(1);
        let positions = kv_len / (2 * c.d);
        let hd = c.d / c.decoder_heads;
        (0..self.decoder.len())
            .map(|l| {
                let kv = &all_kv[l * kv_len..(l + 1) * kv_len];
                c.kept(HeadMajor::new(
                    (kv, 2 * c.d),
                    (&kv[c.d..], 2 * c.d),
                    positions,
                    (hd, c.decoder_heads),
                ))
                .counted(counts)
            })
            .collect()
    }

    /// The layers of one beam step over `x`, the embedded tokens, in one
    /// `team::persistent_run`, then the logits. A step had ten jobs for each
    /// layer, and each took weights of another thread. `None` for layers that
    /// are not int8, or whose shape does not divide into scale groups.
    fn beams_in_session(
        &self,
        c: &Config,
        sessions: &mut [Session],
        cross: &[HeadMajor],
        x: &mut Buf,
        m: usize,
    ) -> Option<Buf> {
        struct Layer<'a> {
            qkv: QLayer<'a>,
            out: QLayer<'a>,
            cross_q: QLayer<'a>,
            cross_out: QLayer<'a>,
            fc1: QLayer<'a>,
            fc2: QLayer<'a>,
        }
        const MOST_BEAMS: usize = 8;
        const MOST_GROUP: usize = 128;
        let (d, heads, ffn) = (c.d, c.decoder_heads, c.decoder_ffn);
        let hd = d / heads;
        if m > MOST_BEAMS || self.decoder.is_empty() || !team::persistent_enabled() {
            return None;
        }
        let layers: Option<Vec<Layer<'_>>> = self
            .decoder
            .iter()
            .map(|l| {
                Some(Layer {
                    qkv: QLayer::of(&l.self_qkv)?,
                    out: QLayer::of(&l.self_out)?,
                    cross_q: QLayer::of(&l.cross_q)?,
                    cross_out: QLayer::of(&l.cross_out)?,
                    fc1: QLayer::of(&l.fc1)?,
                    fc2: QLayer::of(&l.fc2)?,
                })
            })
            .collect();
        let layers = layers?;
        let fits = layers.iter().all(|l| {
            let group = l.fc2.spec.group;
            hd.is_multiple_of(l.out.spec.group)
                && hd.is_multiple_of(l.cross_out.spec.group)
                && ffn.is_multiple_of(group)
                && group.is_multiple_of(l.fc1.w.unit_rows())
        });
        if !fits {
            return None;
        }
        // A single row runs another kernel, after the session.
        let table = self.embed.packed_table().filter(|_| m > 1);
        let table = table.and_then(|w| Some((w, w.quant_spec()?)));
        let table =
            table.filter(|(w, spec)| spec.group <= MOST_GROUP && w.unit_rows() <= MOST_GROUP);
        let (mut d_group, mut ff_group) = (d, ffn);
        if let Some((_, spec)) = table {
            d_group = d_group.min(spec.group);
        }
        let mut logits = Buf::scratch(if table.is_some() { m * c.vocab } else { 0 });
        let out = team::SendPtr::new(&mut logits);
        for l in &layers {
            for layer in [l.qkv, l.out, l.cross_q, l.cross_out, l.fc1] {
                d_group = d_group.min(layer.spec.group);
            }
            ff_group = ff_group.min(l.fc2.spec.group);
        }
        let mut qkv = Buf::scratch(m * 3 * d);
        let mut queries = Buf::scratch(m * d);
        // The attention of a layer, and at the end the normed output.
        let mut att = Buf::scratch(m * d);
        let mut q_d = Quantized::workspace(m, d, d / d_group);
        let mut q_ff = Quantized::workspace(m, ffn, ffn / ff_group);
        let (q_d, q_ff) = (q_d.slab(), q_ff.slab());
        let x = team::SendPtr::new(x);
        let (qkv, queries) = (
            team::SendPtr::new(&mut qkv),
            team::SendPtr::new(&mut queries),
        );
        let att_ptr = team::SendPtr::new(&mut att);
        // Room for this token on the calling thread: workers allocate nothing.
        for session in sessions.iter_mut() {
            for cache in session.keys.iter_mut().chain(&mut session.values) {
                cache.reserve(d);
            }
        }
        let beams = team::SendPtr::new(sessions);
        team::persistent_step(&self.pace, |w| {
            macro_rules! barrier {
                () => {
                    if !w.barrier() {
                        return;
                    }
                };
            }
            STEP_ROW.with(|row| {
                let mut row = row.borrow_mut();
                let need = d.max(MOST_BEAMS * MOST_GROUP);
                if row.len() < need {
                    row.resize(need, 0.0);
                }
                // SAFETY: every participant runs these phases in this order, with
                // a barrier after each. A phase writes the rows, columns, or heads
                // of its own range and reads what the phases before it wrote.
                unsafe {
                    let quantize = |norm: &Norm, spec: QuantSpec, row: &mut [f32]| {
                        for b in w.range(m) {
                            norm.apply_row(x.slice(b * d, d), &mut row[..d]);
                            q_d.put(spec, &row[..d], b, d, 0);
                        }
                    };
                    for (l, (layer, q)) in self.decoder.iter().zip(&layers).enumerate() {
                        quantize(&layer.norm_self, q.qkv.spec, &mut row);
                        barrier!();
                        let input = q_d.view(m, d, q.qkv.spec.group);
                        let units = w.range(q.qkv.w.units());
                        q.qkv
                            .w
                            .forward_q_units(input, units, q.qkv.bias, qkv.as_mut_ptr(), 3 * d);
                        barrier!();
                        for b in w.range(m) {
                            let row = qkv.slice(b * 3 * d, 3 * d);
                            let session = &mut beams.slice_mut(b, 1)[0];
                            session.keys[l].extend_from_slice(&row[d..2 * d]);
                            session.values[l].extend_from_slice(&row[2 * d..]);
                        }
                        barrier!();
                        for task in w.range(m * heads) {
                            let (b, h) = (task / heads, task % heads);
                            let session = &beams.slice(b, 1)[0];
                            attention_step_kv_group(
                                qkv.slice(b * 3 * d, d),
                                &session.keys[l],
                                &session.values[l],
                                (heads, heads, hd),
                                h,
                                |h, values| q_d.put(q.out.spec, values, b, d, h * hd),
                            );
                        }
                        barrier!();
                        q.out
                            .add_own(w, q_d.view(m, d, q.out.spec.group), x.as_mut_ptr(), d);
                        barrier!();
                        quantize(&layer.norm_cross, q.cross_q.spec, &mut row);
                        barrier!();
                        let input = q_d.view(m, d, q.cross_q.spec.group);
                        let units = w.range(q.cross_q.w.units());
                        q.cross_q.w.forward_q_units(
                            input,
                            units,
                            q.cross_q.bias,
                            queries.as_mut_ptr(),
                            d,
                        );
                        barrier!();
                        for h in w.range(heads) {
                            attention_with_head(
                                (queries.slice(0, m * d), d),
                                &cross[l],
                                h,
                                m,
                                (d, heads),
                                false,
                                att_ptr.as_mut_ptr(),
                            );
                            for b in 0..m {
                                let values = att_ptr.slice(b * d + h * hd, hd);
                                q_d.put(q.cross_out.spec, values, b, d, h * hd);
                            }
                        }
                        barrier!();
                        q.cross_out.add_own(
                            w,
                            q_d.view(m, d, q.cross_out.spec.group),
                            x.as_mut_ptr(),
                            d,
                        );
                        barrier!();
                        quantize(&layer.norm_ffn, q.fc1.spec, &mut row);
                        barrier!();
                        let input = q_d.view(m, d, q.fc1.spec.group);
                        let group = q.fc2.spec.group;
                        let units = group / q.fc1.w.unit_rows();
                        for g in w.range(ffn / group) {
                            let tile = &mut row[..m * group];
                            q.fc1.w.forward_q_units_tiled(
                                input,
                                g * units..(g + 1) * units,
                                0..m,
                                q.fc1.bias,
                                tile.as_mut_ptr(),
                                group,
                                0,
                                g * group,
                            );
                            crate::cpu::activation::gelu(tile);
                            for (b, values) in tile.chunks_exact(group).enumerate() {
                                q_ff.put_group(q.fc2.spec, values, b, ffn / group, g);
                            }
                        }
                        barrier!();
                        q.fc2
                            .add_own(w, q_ff.view(m, ffn, group), x.as_mut_ptr(), d);
                        barrier!();
                    }
                    let Some((table, spec)) = table else {
                        for b in w.range(m) {
                            self.decoder_norm
                                .apply_row(x.slice(b * d, d), att_ptr.slice_mut(b * d, d));
                        }
                        return;
                    };
                    quantize(&self.decoder_norm, spec, &mut row);
                    barrier!();
                    let input = q_d.view(m, d, spec.group);
                    let (unit, units) = (table.unit_rows(), w.range(table.units()));
                    let whole = c.vocab / unit;
                    let direct = units.start.min(whole)..units.end.min(whole);
                    table.forward_q_units(input, direct, None, out.as_mut_ptr(), c.vocab);
                    // The last unit has outputs that are not in the vocabulary.
                    for u in units.start.max(whole)..units.end {
                        let (tile, first) = (&mut row[..m * unit], u * unit);
                        table.forward_q_units_tiled(
                            input,
                            u..u + 1,
                            0..m,
                            None,
                            tile.as_mut_ptr(),
                            unit,
                            0,
                            first,
                        );
                        let len = c.vocab.saturating_sub(first).min(unit);
                        for (b, values) in tile.chunks_exact(unit).enumerate().filter(|_| len > 0) {
                            out.slice_mut(b * c.vocab + first, len)
                                .copy_from_slice(&values[..len]);
                        }
                    }
                }
            });
        });
        sessions.iter_mut().for_each(|s| s.position += 1);
        Some(match table {
            Some(_) => logits,
            None => self.embed.forward(&att, m),
        })
    }

    /// Feeds `tokens[i]` to `sessions[i]` (beams of one window, which share
    /// its cross-attention keys) as one batch, so each layer's weights are
    /// read once for all beams. Returns their next logits as `beams x vocab`.
    fn step_beams(&self, c: &Config, sessions: &mut [Session], tokens: &[usize]) -> Buf {
        let (d, m) = (c.d, tokens.len());
        if m == 0 {
            return Buf::scratch(0);
        }
        let cross = Arc::clone(&sessions[0].cross);
        debug_assert!(sessions.iter().all(|s| Arc::ptr_eq(&s.cross, &cross)));
        let mut x = self.rows(c, tokens, |beam| sessions[beam].position);
        if let Some(logits) = self.beams_in_session(c, sessions, &cross, &mut x, m) {
            return logits;
        }
        let normed = if self.decoder.is_empty() {
            self.decoder_norm.apply(&x, d)
        } else {
            let mut normed = self.decoder[0].norm_self.apply(&x, d);
            for (l, layer) in self.decoder.iter().enumerate() {
                let qkv = layer.self_qkv.forward(&normed, m);
                let mut att = Buf::scratch(m * d);
                for (row, session) in qkv.chunks_exact(3 * d).zip(sessions.iter_mut()) {
                    session.keys[l].extend_from_slice(&row[d..2 * d]);
                    session.values[l].extend_from_slice(&row[2 * d..]);
                }
                let caches = &*sessions;
                attention_steps(
                    (&qkv, 3 * d),
                    |beam| (&caches[beam].keys[l][..], &caches[beam].values[l][..]),
                    m,
                    (d, c.decoder_heads, c.decoder_heads),
                    &mut att,
                );
                let normed_cross =
                    layer
                        .norm_cross
                        .residual(&mut x, &layer.self_out.forward(&att, m), 1.0);
                let q = layer.cross_q.forward(&normed_cross, m);
                // Every query sees the same window, so all beams go as one.
                let att = attention_with((&q, d), &cross[l], m, (d, c.decoder_heads), false);
                let normed_ffn =
                    layer
                        .norm_ffn
                        .residual(&mut x, &layer.cross_out.forward(&att, m), 1.0);
                let mut hidden = layer.fc1.forward(&normed_ffn, m);
                GELU.apply(&mut hidden, c.decoder_ffn);
                let ffn_out = layer.fc2.forward(&hidden, m);
                normed = match self.decoder.get(l + 1) {
                    Some(next) => next.norm_self.residual(&mut x, &ffn_out, 1.0),
                    None => self.decoder_norm.residual(&mut x, &ffn_out, 1.0),
                };
            }
            normed
        };
        sessions.iter_mut().for_each(|s| s.position += 1);
        self.embed.forward(&normed, m)
    }

    fn run_batch(&self, c: &Config, session: &mut Session, tokens: &[usize]) -> Buf {
        let (d, m) = (c.d, tokens.len());
        let first = session.position;
        let mut x = self.rows(c, tokens, |i| first + i);
        if !self.decoder.is_empty() {
            let mut normed = self.decoder[0].norm_self.apply(&x, d);
            for (l, layer) in self.decoder.iter().enumerate() {
                let qkv = layer.self_qkv.forward(&normed, m);
                for row in qkv.chunks_exact(3 * d) {
                    session.keys[l].extend_from_slice(&row[d..2 * d]);
                    session.values[l].extend_from_slice(&row[2 * d..]);
                }
                let seen = session.keys[l].len() / d;
                let att = attention(
                    (&qkv, 3 * d),
                    (&session.keys[l], d),
                    (&session.values[l], d),
                    (m, seen),
                    (d, c.decoder_heads, c.decoder_heads),
                    true,
                );
                let normed_cross =
                    layer
                        .norm_cross
                        .residual(&mut x, &layer.self_out.forward(&att, m), 1.0);
                let q = layer.cross_q.forward(&normed_cross, m);
                let att =
                    attention_with((&q, d), &session.cross[l], m, (d, c.decoder_heads), false);
                let normed_ffn =
                    layer
                        .norm_ffn
                        .residual(&mut x, &layer.cross_out.forward(&att, m), 1.0);
                let mut hidden = layer.fc1.forward(&normed_ffn, m);
                GELU.apply(&mut hidden, c.decoder_ffn);
                let ffn_out = layer.fc2.forward(&hidden, m);
                if let Some(next) = self.decoder.get(l + 1) {
                    normed = next.norm_self.residual(&mut x, &ffn_out, 1.0);
                } else {
                    add_into(&mut x, &ffn_out);
                }
            }
        }
        session.position += m;
        x
    }
}

impl Whisper {
    pub fn load_from_files(
        files: &Files,
        config: Config,
        precision: crate::Precision,
        device: crate::Device,
    ) -> Result<Self, String> {
        let cuda = gpu::Engine::cuda(files, precision, &config, device);
        let cpu = match &cuda {
            // It has all the weights. The CPU reads them when a call fails.
            Some(_) => OnCpu::later(files, precision),
            None => {
                let tensors = files.tensors(precision, device)?;
                OnCpu::ready(CpuWhisper::load(&tensors, &config)?)
            }
        };
        let wgpu = || {
            let cpu = cpu.loaded().filter(|_| device == crate::Device::Gpu)?;
            gpu::Engine::wgpu(cpu, &config)
        };
        let gpu = cuda.or_else(wgpu);
        Ok(Self { config, cpu, gpu })
    }

    fn cpu(&self) -> &CpuWhisper {
        self.cpu.get(|files, precision| {
            let tensors = files.tensors(precision, crate::Device::Cpu)?;
            CpuWhisper::load(&tensors, &self.config)
        })
    }

    /// The decoder on the GPU, for one window or for those of a `recording`. With
    /// eight callers, the slowest call of small.en took 2.2 s when they took the
    /// decoder from each other, and now takes 0.4 s.
    pub fn turn(&self, recording: bool) -> Option<Turn<'_>> {
        self.gpu.as_ref().map(|gpu| gpu.turn(recording))
    }

    /// The tokens that no beam on the GPU takes: `suppress`, and all above `eos`.
    pub fn set_suppress_mask(&self, eos: usize, suppress: &[usize]) {
        if let Some(gpu) = &self.gpu {
            gpu.block(eos, suppress);
        }
    }

    /// Maximum number of windows the GPU decoder can decode in one batched pass
    /// for `beams` beams. Returns 1 when running on CPU or a single-window backend.
    pub fn batch_capacity(&self, beams: usize) -> usize {
        self.gpu
            .as_ref()
            .map_or(1, |gpu| gpu.batch_capacity(beams))
            .max(1)
    }

    /// Encodes `mel` into GPU window slot `batch_slot` while running
    /// `while_running` on the CPU. Falls back to a CPU session if the GPU
    /// cannot accept the window.
    pub fn begin_slot<R>(
        &self,
        batch_slot: usize,
        mel: &[f32],
        beams: usize,
        while_running: impl FnOnce() -> R,
    ) -> (Session, Option<R>) {
        if let Some(gpu) = &self.gpu {
            let (place, overlap) = gpu.begin_slot(self, batch_slot, mel, beams, while_running);
            if let Some(place) = place {
                return (
                    Session {
                        cross: Arc::default(),
                        keys: Vec::new(),
                        values: Vec::new(),
                        position: 0,
                        place: Some(place),
                    },
                    overlap,
                );
            }
            return (self.session(self.cross(mel)), overlap);
        }
        let session = self.session(self.cross(mel));
        (session, Some(while_running()))
    }

    /// Feeds prompts for one or more window slots in one pass. On GPU failure,
    /// moves every session in `reqs` to the CPU and finishes their prompts there.
    pub fn feed_batch(&self, reqs: &mut [PromptReq<'_>]) -> Vec<Buf> {
        let all_gpu = !reqs.is_empty() && reqs.iter().all(|r| r.session.place.is_some());
        if all_gpu {
            if let Some(gpu) = &self.gpu {
                if let Some(out) = gpu.feed_batch(self, reqs) {
                    return out;
                }
            }
        }
        reqs.iter_mut()
            .map(|req| {
                self.move_to_cpu(std::slice::from_mut(req.session));
                self.cpu_feed(req.session, req.tokens, req.both)
            })
            .collect()
    }

    /// Runs one batched decoder step across all active windows in `reqs`. On
    /// GPU failure, moves all sessions in `reqs` to the CPU and finishes the step.
    pub fn step_batch(&self, reqs: &mut [StepReq<'_>]) -> Vec<crate::models::parts::beam::StepOut> {
        let all_gpu = !reqs.is_empty()
            && reqs
                .iter()
                .all(|r| r.sessions.iter().all(|s| s.place.is_some()));
        if all_gpu {
            if let Some(gpu) = &self.gpu {
                if let Some(out) = gpu.step_batch(self, reqs) {
                    return out;
                }
            }
        }
        reqs.iter_mut()
            .map(|req| {
                self.move_to_cpu(req.sessions);
                // One row goes the way of a prompt, as before the windows shared a step:
                // `step_beams` adds up in another order, and greedy texts changed.
                let logits = match &mut *req.sessions {
                    [session] => self.cpu_feed(session, req.tokens, false),
                    sessions => self.cpu().step_beams(&self.config, sessions, req.tokens),
                };
                crate::models::parts::beam::StepOut::Logits(logits)
            })
            .collect()
    }

    fn cpu_feed(&self, session: &mut Session, tokens: &[usize], both: bool) -> Buf {
        let cpu = self.cpu();
        let d = self.config.d;
        let x = cpu.run_batch(&self.config, session, tokens);
        if both {
            assert!(tokens.len() >= 2);
            let mut pair = Buf::scratch(2 * d);
            pair[..d].copy_from_slice(&x[..d]);
            pair[d..].copy_from_slice(&x[(tokens.len() - 1) * d..]);
            let normed = cpu.decoder_norm.apply(&pair, d);
            cpu.embed.forward(&normed, 2)
        } else {
            let normed = cpu.decoder_norm.apply(&x[(tokens.len() - 1) * d..], d);
            cpu.embed.forward(&normed, 1)
        }
    }

    /// The keys and values of `mel` for a decoder on the CPU.
    fn cross(&self, mel: &[f32]) -> Arc<Vec<HeadMajor>> {
        let (cpu, c) = (self.cpu(), &self.config);
        #[cfg(feature = "gpu")]
        if let Some(all_kv) = cpu.encoder.encode_cross_kv(mel) {
            return Arc::new(cpu.cross_from_all_kv(c, &all_kv));
        }
        Arc::new(cpu.cross(c, &cpu.encode(mel)))
    }

    fn session(&self, cross: Arc<Vec<HeadMajor>>) -> Session {
        let c = &self.config;
        let cache = || vec![Vec::with_capacity(c.max_tokens * c.d); c.decoder_layers];
        Session {
            cross,
            keys: cache(),
            values: cache(),
            position: 0,
            place: None,
        }
    }

    /// Moves the sessions of a window that the GPU lost to the CPU, which reads
    /// their tokens again.
    fn move_to_cpu(&self, sessions: &mut [Session]) {
        let place = |s: &Session| s.place.as_ref().map(|place| place.mel().clone());
        let Some(mel) = sessions.iter().find_map(place) else {
            return;
        };
        let cross = self.cross(&mel);
        for session in sessions {
            if let Some(place) = session.place.take() {
                *session = self.session(cross.clone());
                let (_, tokens) = place.into_parts();
                if !tokens.is_empty() {
                    self.cpu().run_batch(&self.config, session, &tokens);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
