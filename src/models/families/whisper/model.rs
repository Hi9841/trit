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

#[cfg(all(
    feature = "gpu",
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
struct CudaWhisper {
    encoder: crate::gpu::cuda::audio_encoder::CudaAudioEncoder,
    decoder: crate::gpu::cuda::whisper_decoder::WhisperCudaDecoder,
    /// Held while a window is on the GPU (`window`).
    on_gpu: parking_lot::Mutex<()>,
}

#[cfg(all(
    feature = "gpu",
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
/// The decoder on Vulkan or DirectX 12. The encoder is that of `CpuWhisper`.
struct WgpuWhisper {
    decoder: crate::gpu::whisper_decoder::WhisperDecoder,
    /// Held while a window is on the GPU (`window`).
    on_gpu: parking_lot::Mutex<()>,
}

#[cfg(all(
    feature = "gpu",
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
impl WgpuWhisper {
    fn load(cpu: &CpuWhisper, c: &Config) -> Result<Self, String> {
        use crate::gpu::whisper_decoder::{Cfg, LayerUpload, WhisperDecoder};
        let encoder = cpu
            .encoder
            .on_gpu()
            .ok_or("the audio encoder is not on the GPU")?;
        let mat = |layer: &Dense| layer.gpu_mat().ok_or("a decoder layer has no GPU weights");
        let uploads = cpu
            .decoder
            .iter()
            .map(|l| {
                Ok(LayerUpload {
                    norms: [&l.norm_self, &l.norm_cross, &l.norm_ffn]
                        .map(|n| (n.weight(), n.bias(), n.eps())),
                    qkv: mat(&l.self_qkv)?,
                    out: mat(&l.self_out)?,
                    cross_q: mat(&l.cross_q)?,
                    cross_out: mat(&l.cross_out)?,
                    fc1: mat(&l.fc1)?,
                    fc2: mat(&l.fc2)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let size = |v: usize| u32::try_from(v).map_err(|_| "a size does not fit in u32");
        let cfg = Cfg {
            d: size(c.d)?,
            heads: size(c.decoder_heads)?,
            ffn: size(c.decoder_ffn)?,
            vocab: size(c.vocab)?,
            positions: size(c.positions)?,
            max_tokens: size(c.max_tokens)?,
        };
        let last = &cpu.decoder_norm;
        let last = (last.weight(), last.bias(), last.eps());
        let head = cpu.embed.gpu_table()?;
        Ok(Self {
            decoder: WhisperDecoder::build(cfg, encoder, head, last, uploads)?,
            on_gpu: parking_lot::Mutex::new(()),
        })
    }
}

pub struct Whisper {
    pub config: Config,
    cpu: OnCpu<CpuWhisper>,
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    cuda: Option<CudaWhisper>,
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    wgpu: Option<WgpuWhisper>,
}

#[cfg(all(
    feature = "gpu",
    not(target_vendor = "apple"),
    target_pointer_width = "64",
    any(windows, unix)
))]
#[derive(Clone)]
struct CudaSession {
    slot: u32,
    gen: u64,
    mel: std::sync::Arc<[f32]>,
    tokens: Vec<usize>,
}

thread_local! {
    /// A normed row, or a tile of the feed-forward, of a beam step.
    static STEP_ROW: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A clone shares the cross-attention
/// keys and copies the self-attention caches (a beam that splits).
pub struct Session {
    cross: std::sync::Arc<Vec<HeadMajor>>,
    /// Per layer: self-attention keys and values so far, `tokens x d` each.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    pub position: usize,
    #[cfg(all(
        feature = "gpu",
        not(target_vendor = "apple"),
        target_pointer_width = "64",
        any(windows, unix)
    ))]
    cuda: Option<CudaSession>,
}

impl Clone for Session {
    fn clone(&self) -> Self {
        Self {
            keys: self.keys.clone(),
            values: self.values.clone(),
            position: self.position,
            cross: self.cross.clone(),
            #[cfg(all(
                feature = "gpu",
                not(target_vendor = "apple"),
                target_pointer_width = "64",
                any(windows, unix)
            ))]
            cuda: self.cuda.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.keys.clone_from(&source.keys);
        self.values.clone_from(&source.values);
        self.position.clone_from(&source.position);
        self.cross.clone_from(&source.cross);
        #[cfg(all(
            feature = "gpu",
            not(target_vendor = "apple"),
            target_pointer_width = "64",
            any(windows, unix)
        ))]
        self.cuda.clone_from(&source.cuda);
    }
}

impl Session {
    pub fn rewind(&mut self, position: usize, d: usize) {
        for cache in self.keys.iter_mut().chain(&mut self.values) {
            cache.truncate(position * d);
        }
        self.position = position;
        #[cfg(all(
            feature = "gpu",
            not(target_vendor = "apple"),
            target_pointer_width = "64",
            any(windows, unix)
        ))]
        if let Some(cuda) = &mut self.cuda {
            cuda.tokens.truncate(position);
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
    #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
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

    fn session(&self, c: &Config, encoded: &Encoded) -> Session {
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
            return Whisper::session_from_cross(c, cross.into_iter().map(counted).collect());
        }
        let cross = self
            .decoder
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
            .collect();
        Whisper::session_from_cross(c, cross)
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
        thread_local! {
            static TILE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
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
        let cross = std::sync::Arc::clone(&sessions[0].cross);
        debug_assert!(sessions
            .iter()
            .all(|s| std::sync::Arc::ptr_eq(&s.cross, &cross)));
        let mut x = Buf::scratch(m * d);
        for ((row, &token), session) in x.chunks_exact_mut(d).zip(tokens).zip(sessions.iter()) {
            let pos = session.position.min(c.max_tokens - 1);
            self.embed.row(token, row);
            for (a, b) in row
                .iter_mut()
                .zip(&self.decoder_positions[pos * d..(pos + 1) * d])
            {
                *a += b;
            }
        }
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
        let mut x = Buf::scratch(m * d);
        for (r, (row, &token)) in x.chunks_exact_mut(d).zip(tokens).enumerate() {
            let pos = (session.position + r).min(c.max_tokens - 1);
            self.embed.row(token, row);
            for (a, b) in row
                .iter_mut()
                .zip(&self.decoder_positions[pos * d..(pos + 1) * d])
            {
                *a += b;
            }
        }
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

#[cfg(all(
    feature = "gpu",
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
impl CudaWhisper {
    fn load(t: &Tensors, c: &Config) -> Result<Self, String> {
        use crate::cpu::gemm::Precision;
        use crate::cpu::team;
        use crate::gpu::audio_encoder::{Cfg as EncCfg, LayerUpload as EncLayerUpload};
        use crate::gpu::cuda::audio_encoder::CudaAudioEncoder;
        use crate::gpu::cuda::whisper_decoder::{
            Cfg as DecCfg, EmbedUpload, LayerUpload as DecLayerUpload, WhisperCudaDecoder,
        };
        use crate::gpu::cuda::{CudaGpu, CudaLayer, HostCudaMat};
        use crate::gpu::encoder::Mat;

        if c.decoder_layers == 0 {
            return Err("whisper cuda decoder requires at least one decoder layer".into());
        }
        let gpu = CudaGpu::get()?;
        if !gpu.supports_cooperative_launch() || !c.decoder_ffn.is_multiple_of(8) {
            return Err("unsupported cooperative Whisper decoder".into());
        }
        let dim = |value: usize, name: &str| {
            u32::try_from(value).map_err(|_| format!("whisper {name} does not fit in u32"))
        };
        let enc_cfg = EncCfg {
            mels: dim(c.mels, "mels")?,
            d: dim(c.d, "d")?,
            heads: dim(c.encoder_heads, "encoder_heads")?,
            ffn: dim(c.encoder_ffn, "encoder_ffn")?,
            positions: dim(c.positions, "positions")?,
            keep: 1,
        };
        let dec_cfg = DecCfg {
            d: dim(c.d, "d")?,
            heads: dim(c.decoder_heads, "decoder_heads")?,
            ffn: dim(c.decoder_ffn, "decoder_ffn")?,
            vocab: dim(c.vocab, "vocab")?,
            positions: dim(c.positions, "positions")?,
            max_tokens: dim(c.max_tokens, "max_tokens")?,
        };
        let embed_elems = WhisperCudaDecoder::check_budget(dec_cfg, c.decoder_layers)?;

        let d = c.d;
        let conv1 = Mat::from_cuda(CudaLayer::load_from_tensors(
            t,
            &[("model.encoder.conv1", d)],
            3 * c.mels,
        )?);
        let conv2 = Mat::from_cuda(CudaLayer::load_from_tensors(
            t,
            &[("model.encoder.conv2", d)],
            3 * d,
        )?);

        // Stream encoder layers in 4-layer chunks, parallelizing across all 4*4=16
        // matrices simultaneously so all CPU cores stay busy with tiny peak host RAM.
        const ENC_CHUNK: usize = 4;
        struct EncNorms {
            attn: Norm,
            ffn: Norm,
        }
        let mut enc_norms = Vec::with_capacity(c.encoder_layers);
        let mut enc_mats: Vec<[Mat; 4]> = Vec::with_capacity(c.encoder_layers);
        for base in (0..c.encoder_layers).step_by(ENC_CHUNK) {
            let count = (c.encoder_layers - base).min(ENC_CHUNK);
            for j in 0..count {
                let p = format!("model.encoder.layers.{}", base + j);
                enc_norms.push(EncNorms {
                    attn: Norm::load(t, &format!("{p}.self_attn_layer_norm"), d)?,
                    ffn: Norm::load(t, &format!("{p}.final_layer_norm"), d)?,
                });
            }
            let loaded = team::map(count * 4, |task| {
                let i = base + task / 4;
                let p = format!("model.encoder.layers.{i}");
                let attn = |n: &str| format!("{p}.self_attn.{n}");
                match task % 4 {
                    0 => HostCudaMat::load(
                        t,
                        &[
                            (&attn("q_proj"), d),
                            (&attn("k_proj"), d),
                            (&attn("v_proj"), d),
                        ],
                        d,
                    ),
                    1 => HostCudaMat::load(t, &[(&attn("out_proj"), d)], d),
                    2 => HostCudaMat::load(t, &[(&format!("{p}.fc1"), c.encoder_ffn)], d),
                    _ => HostCudaMat::load(t, &[(&format!("{p}.fc2"), d)], c.encoder_ffn),
                }
            });
            let mut iter = loaded.into_iter();
            for _ in 0..count {
                let qkv = iter.next().unwrap()?;
                let out = iter.next().unwrap()?;
                let fc1 = iter.next().unwrap()?;
                let fc2 = iter.next().unwrap()?;
                enc_mats.push([
                    Mat::from_cuda(qkv.upload()?),
                    Mat::from_cuda(out.upload()?),
                    Mat::from_cuda(fc1.upload()?),
                    Mat::from_cuda(fc2.upload()?),
                ]);
            }
        }
        let enc_embed_pos = t.f32_len("model.encoder.embed_positions.weight", c.positions * d)?;
        let enc_norm = Norm::load(t, "model.encoder.layer_norm", d)?;
        let enc_uploads = enc_norms
            .iter()
            .zip(enc_mats)
            .map(|(n, [qkv, out, fc1, fc2])| EncLayerUpload {
                norm_attn: (n.attn.weight(), n.attn.bias(), n.attn.eps()),
                norm_ffn: (n.ffn.weight(), n.ffn.bias(), n.ffn.eps()),
                qkv,
                out,
                fc1,
                fc2,
            })
            .collect();
        let encoder = CudaAudioEncoder::build(
            enc_cfg,
            conv1,
            conv2,
            &enc_embed_pos,
            enc_uploads,
            (enc_norm.weight(), enc_norm.bias(), enc_norm.eps()),
        )?;
        drop(enc_norms);
        drop(enc_embed_pos);

        // Attach cross-KV projections and build resident decoder directly from tensors,
        // flattening 4 layers x 7 matrices = 28 parallel tasks so all cores stay busy.
        const DEC_CHUNK: usize = 4;
        struct DecNorms {
            self_n: Norm,
            cross_n: Norm,
            ffn_n: Norm,
        }
        let mut cross_mats = Vec::with_capacity(c.decoder_layers);
        let mut dec_norms = Vec::with_capacity(c.decoder_layers);
        let mut dec_mats: Vec<[Mat; 6]> = Vec::with_capacity(c.decoder_layers);
        for base in (0..c.decoder_layers).step_by(DEC_CHUNK) {
            let count = (c.decoder_layers - base).min(DEC_CHUNK);
            for j in 0..count {
                let p = format!("model.decoder.layers.{}", base + j);
                dec_norms.push(DecNorms {
                    self_n: Norm::load(t, &format!("{p}.self_attn_layer_norm"), d)?,
                    cross_n: Norm::load(t, &format!("{p}.encoder_attn_layer_norm"), d)?,
                    ffn_n: Norm::load(t, &format!("{p}.final_layer_norm"), d)?,
                });
            }
            let loaded = team::map(count * 7, |task| {
                let i = base + task / 7;
                let p = format!("model.decoder.layers.{i}");
                let own = |n: &str| format!("{p}.self_attn.{n}");
                let cross = |n: &str| format!("{p}.encoder_attn.{n}");
                match task % 7 {
                    0 => HostCudaMat::load(t, &[(&cross("k_proj"), d), (&cross("v_proj"), d)], d),
                    1 => HostCudaMat::load(
                        t,
                        &[
                            (&own("q_proj"), d),
                            (&own("k_proj"), d),
                            (&own("v_proj"), d),
                        ],
                        d,
                    ),
                    2 => HostCudaMat::load(t, &[(&own("out_proj"), d)], d),
                    3 => HostCudaMat::load(t, &[(&cross("q_proj"), d)], d),
                    4 => HostCudaMat::load(t, &[(&cross("out_proj"), d)], d),
                    5 => HostCudaMat::load(t, &[(&format!("{p}.fc1"), c.decoder_ffn)], d),
                    _ => HostCudaMat::load(t, &[(&format!("{p}.fc2"), d)], c.decoder_ffn),
                }
            });
            let mut iter = loaded.into_iter();
            for _ in 0..count {
                let cross_kv = iter.next().unwrap()?;
                let self_qkv = iter.next().unwrap()?;
                let self_out = iter.next().unwrap()?;
                let cross_q = iter.next().unwrap()?;
                let cross_out = iter.next().unwrap()?;
                let fc1 = iter.next().unwrap()?;
                let fc2 = iter.next().unwrap()?;
                cross_mats.push(Mat::from_cuda(cross_kv.upload()?));
                dec_mats.push([
                    Mat::from_cuda(self_qkv.upload()?),
                    Mat::from_cuda(self_out.upload()?),
                    Mat::from_cuda(cross_q.upload()?),
                    Mat::from_cuda(cross_out.upload()?),
                    Mat::from_cuda(fc1.upload()?),
                    Mat::from_cuda(fc2.upload()?),
                ]);
            }
        }
        encoder.attach_cross_kv(cross_mats)?;

        let decoder_positions =
            t.f32_len("model.decoder.embed_positions.weight", c.max_tokens * d)?;
        let decoder_norm = Norm::load(t, "model.decoder.layer_norm", d)?;
        let dec_uploads = dec_norms
            .iter()
            .zip(dec_mats)
            .map(
                |(n, [self_qkv, self_out, cross_q, cross_out, fc1, fc2])| DecLayerUpload {
                    norm_self: (n.self_n.weight(), n.self_n.bias(), n.self_n.eps()),
                    self_qkv,
                    self_out,
                    norm_cross: (n.cross_n.weight(), n.cross_n.bias(), n.cross_n.eps()),
                    cross_q,
                    cross_out,
                    norm_ffn: (n.ffn_n.weight(), n.ffn_n.bias(), n.ffn_n.eps()),
                    fc1,
                    fc2,
                },
            )
            .collect();
        let norm_tuple = (
            decoder_norm.weight(),
            decoder_norm.bias(),
            decoder_norm.eps(),
        );
        let decoder = if t.precision_of("model.decoder.embed_tokens.weight") == Precision::Q8_0
            && d.is_multiple_of(32)
        {
            let mut codes = Vec::with_capacity(embed_elems);
            let mut scales_f16 = Vec::with_capacity(embed_elems / 32);
            t.read_q8_0_into(
                "model.decoder.embed_tokens.weight",
                embed_elems,
                &mut codes,
                Some(&mut scales_f16),
                None,
            )?;
            WhisperCudaDecoder::build(
                dec_cfg,
                EmbedUpload::Q8_0F16 {
                    codes: &codes,
                    scales_f16: &scales_f16,
                },
                &decoder_positions,
                norm_tuple,
                dec_uploads,
            )?
        } else {
            let embed_bits = t.f16_bits("model.decoder.embed_tokens.weight", embed_elems)?;
            WhisperCudaDecoder::build(
                dec_cfg,
                EmbedUpload::F16(&embed_bits),
                &decoder_positions,
                norm_tuple,
                dec_uploads,
            )?
        };
        Ok(Self {
            encoder,
            decoder,
            on_gpu: parking_lot::Mutex::new(()),
        })
    }
}

impl Whisper {
    pub fn load_from_files(
        files: &Files,
        config: Config,
        precision: crate::Precision,
        device: crate::Device,
    ) -> Result<Self, String> {
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        let cuda = if device == crate::Device::Gpu && crate::gpu::is_cuda_active() {
            let ct = files.tensors(precision, crate::Device::Cpu)?;
            match CudaWhisper::load(&ct, &config) {
                Ok(engine) => Some(engine),
                Err(error) => {
                    crate::gpu::log_fallback(&error);
                    None
                }
            }
        } else {
            None
        };
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        let load_cpu_now = cuda.is_none();
        #[cfg(not(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        )))]
        let load_cpu_now = true;
        let cpu = match load_cpu_now {
            true => OnCpu::ready(CpuWhisper::load(
                &files.tensors(precision, device)?,
                &config,
            )?),
            #[cfg(feature = "gpu")]
            false => OnCpu::later(files, precision),
            #[cfg(not(feature = "gpu"))]
            false => unreachable!("only a GPU engine leaves the CPU weights out"),
        };
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        let wgpu = match cpu.loaded() {
            Some(loaded) if device == crate::Device::Gpu && loaded.encoder.has_gpu() => {
                WgpuWhisper::load(loaded, &config)
                    .inspect_err(|error| crate::gpu::log_fallback(error))
                    .ok()
            }
            _ => None,
        };
        Ok(Self {
            config,
            cpu,
            #[cfg(all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            cuda,
            #[cfg(all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            wgpu,
        })
    }

    fn cpu(&self) -> &CpuWhisper {
        self.cpu.get(|files, precision| {
            let tensors = files.tensors(precision, crate::Device::Cpu)?;
            CpuWhisper::load(&tensors, &self.config)
        })
    }

    /// The CUDA decoder, for one window. It holds the state of one window: when
    /// calls ran together, one lost its state to the next and began again on
    /// the CPU, where it could give another text. With eight callers, the
    /// slowest call of small.en took 2.2 s and now takes 0.4 s.
    pub fn window(&self) -> Option<parking_lot::MutexGuard<'_, ()>> {
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let Some(cuda) = &self.cuda {
            return Some(cuda.on_gpu.lock());
        }
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let Some(wgpu) = &self.wgpu {
            return Some(wgpu.on_gpu.lock());
        }
        None
    }

    /// Encodes `mel` and prepares decoder cross-attention keys and values in a
    /// single GPU submission when attached, falling back to `encode` + `session`.
    pub fn encode_session(&self, mel: &[f32]) -> Session {
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let Some(cuda) = &self.cuda {
            let thin = crate::models::parts::silence::Thinned::of(
                mel,
                self.config.mels,
                self.config.positions,
                self.config.keep,
            );
            let counts = thin.as_ref().map(|t| t.counts);
            if let Some(gen) = cuda.decoder.begin_window(counts, || {
                crate::gpu::try_run(|| {
                    cuda.encoder
                        .encode_cross_kv_resident_f16(mel, thin.as_ref())
                })
            }) {
                return Session {
                    cross: std::sync::Arc::new(Vec::new()),
                    keys: Vec::new(),
                    values: Vec::new(),
                    position: 0,
                    cuda: Some(CudaSession {
                        slot: 0,
                        gen,
                        mel: std::sync::Arc::from(mel),
                        tokens: Vec::new(),
                    }),
                };
            }
        }
        let cpu = self.cpu();
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let Some((wgpu, encoder)) = self.wgpu.as_ref().zip(cpu.encoder.on_gpu()) {
            if let Some(gen) = crate::gpu::try_run(|| wgpu.decoder.begin_window(encoder, mel)) {
                let mut session = Self::session_from_cross(&self.config, Vec::new());
                (session.keys, session.values) = (Vec::new(), Vec::new());
                session.cuda = Some(CudaSession {
                    slot: 0,
                    gen,
                    mel: std::sync::Arc::from(mel),
                    tokens: Vec::new(),
                });
                return session;
            }
        }
        #[cfg(feature = "gpu")]
        if let Some(all_kv) = cpu.encoder.encode_cross_kv(mel) {
            return Self::session_from_cross(
                &self.config,
                cpu.cross_from_all_kv(&self.config, &all_kv),
            );
        }
        let encoded = cpu.encode(mel);
        cpu.session(&self.config, &encoded)
    }

    #[cfg(all(
        feature = "gpu",
        not(target_vendor = "apple"),
        target_pointer_width = "64",
        any(windows, unix)
    ))]
    fn cpu_cross_from_mel(&self, mel: &[f32]) -> std::sync::Arc<Vec<HeadMajor>> {
        let cpu = self.cpu();
        if let Some(all_kv) = cpu.encoder.encode_cross_kv(mel) {
            return std::sync::Arc::new(cpu.cross_from_all_kv(&self.config, &all_kv));
        }
        let encoded = cpu.encode(mel);
        cpu.session(&self.config, &encoded).cross
    }

    #[cfg(all(
        feature = "gpu",
        not(target_vendor = "apple"),
        target_pointer_width = "64",
        any(windows, unix)
    ))]
    fn fallback_session_to_cpu(&self, session: &mut Session) {
        let Some(cuda) = session.cuda.take() else {
            return;
        };
        let cross = self.cpu_cross_from_mel(&cuda.mel);
        self.replay_session_cpu(session, cross, cuda.tokens);
    }

    #[cfg(all(
        feature = "gpu",
        not(target_vendor = "apple"),
        target_pointer_width = "64",
        any(windows, unix)
    ))]
    fn fallback_beams_to_cpu(&self, sessions: &mut [Session]) {
        let existing_cross = sessions
            .iter()
            .find(|s| s.cuda.is_none())
            .map(|s| std::sync::Arc::clone(&s.cross));
        let mel_opt = sessions
            .iter()
            .find_map(|s| s.cuda.as_ref().map(|m| std::sync::Arc::clone(&m.mel)));
        let Some(cross) = existing_cross.or_else(|| mel_opt.map(|m| self.cpu_cross_from_mel(&m)))
        else {
            return;
        };
        for session in sessions {
            if let Some(cuda) = session.cuda.take() {
                self.replay_session_cpu(session, std::sync::Arc::clone(&cross), cuda.tokens);
            }
        }
    }

    #[cfg(all(
        feature = "gpu",
        not(target_vendor = "apple"),
        target_pointer_width = "64",
        any(windows, unix)
    ))]
    fn replay_session_cpu(
        &self,
        session: &mut Session,
        cross: std::sync::Arc<Vec<HeadMajor>>,
        tokens: Vec<usize>,
    ) {
        let c = &self.config;
        session.cross = cross;
        session.keys = vec![Vec::with_capacity(c.max_tokens * c.d); c.decoder_layers];
        session.values = vec![Vec::with_capacity(c.max_tokens * c.d); c.decoder_layers];
        session.position = 0;
        if !tokens.is_empty() {
            let _ = self.cpu().run_batch(c, session, &tokens);
        }
    }

    fn session_from_cross(c: &Config, cross: Vec<HeadMajor>) -> Session {
        Session {
            cross: std::sync::Arc::new(cross),
            keys: vec![Vec::with_capacity(c.max_tokens * c.d); c.decoder_layers],
            values: vec![Vec::with_capacity(c.max_tokens * c.d); c.decoder_layers],
            position: 0,
            #[cfg(all(
                feature = "gpu",
                not(target_vendor = "apple"),
                target_pointer_width = "64",
                any(windows, unix)
            ))]
            cuda: None,
        }
    }

    pub fn step(&self, session: &mut Session, token: usize) -> Buf {
        self.feed(session, &[token])
    }

    fn step_beams_cpu(&self, sessions: &mut [Session], tokens: &[usize]) -> Buf {
        self.cpu().step_beams(&self.config, sessions, tokens)
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub fn set_suppress_mask(&self, eos: usize, suppress: &[usize]) {
        if let Some(cuda) = &self.cuda {
            cuda.decoder.set_suppress_mask(eos, suppress);
        }
        if let Some(wgpu) = &self.wgpu {
            wgpu.decoder.set_blocked(eos, suppress);
        }
    }

    /// Autonomous single-launch GPU beam search (`Rules::Transformers`, `2 <= width <= 5`).
    #[allow(unused_variables)]
    pub fn beam_search_cuda(
        &self,
        session: &Session,
        first_logits: &[f32],
        width: usize,
        limit: usize,
        eos: usize,
        mask_first: impl FnOnce(&mut [f32]),
    ) -> Option<crate::models::parts::beam::Best> {
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let (Some(c), Some(cuda)) = (&self.cuda, &session.cuda) {
            return c.decoder.beam_search(
                cuda.gen,
                cuda.slot,
                cuda.tokens.len(),
                first_logits,
                width,
                limit,
                eos,
                mask_first,
            );
        }
        None
    }

    /// Runs `step_beams` with fused on-GPU `log_sum_exp + mask + top-K` when supported
    /// (`Rules::Transformers`, CUDA megakernel active), falling back to full logits otherwise.
    #[allow(unused_variables)]
    pub fn step_beams_fused(
        &self,
        sessions: &mut [Session],
        tokens: &[usize],
        offered: usize,
        transformers_rules: bool,
    ) -> crate::models::parts::beam::StepOut {
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if sessions.iter().any(|s| s.cuda.is_some()) {
            let count = if transformers_rules { offered } else { 0 };
            if let Some(result) = self.step_cuda(sessions, tokens, count) {
                return result;
            }
            self.fallback_beams_to_cpu(sessions);
        }
        crate::models::parts::beam::StepOut::Logits(self.step_beams_cpu(sessions, tokens))
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    fn step_cuda(
        &self,
        sessions: &mut [Session],
        tokens: &[usize],
        offered: usize,
    ) -> Option<crate::models::parts::beam::StepOut> {
        let gen = sessions.first()?.cuda.as_ref()?.gen;
        let m = sessions.len();
        let mut slots = [0; 8];
        let mut prefixes: [&[usize]; 8] = [&[]; 8];
        if m > slots.len() || m != tokens.len() {
            return None;
        }
        for (i, s) in sessions.iter().enumerate() {
            let state = s.cuda.as_ref()?;
            if state.gen != gen {
                return None;
            }
            slots[i] = state.slot;
            prefixes[i] = &state.tokens;
        }
        let result = if let Some(cuda) = &self.cuda {
            cuda.decoder
                .step_beams(gen, &slots[..m], &prefixes[..m], tokens, offered)?
        } else {
            let wgpu = self.wgpu.as_ref()?;
            let seen: Vec<usize> = prefixes[..m].iter().map(|p| p.len()).collect();
            let x = self.cpu().rows(&self.config, tokens, |i| seen[i]);
            crate::gpu::try_run(|| wgpu.decoder.step(gen, &slots[..m], &seen, &x, offered))?
        };
        for (i, (s, &token)) in sessions.iter_mut().zip(tokens).enumerate() {
            let state = s.cuda.as_mut().expect("validated beam");
            state.slot = i as u32;
            state.tokens.push(token);
            s.position += 1;
        }
        Some(result)
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    fn feed_gpu(&self, session: &mut Session, tokens: &[usize], both: bool) -> Option<Buf> {
        use crate::gpu::cuda::whisper_decoder::DecodeStep;
        let state = session.cuda.as_mut()?;
        let logits = if let Some(cuda) = &self.cuda {
            let decoder = &cuda.decoder;
            match decoder.feed(state.gen, state.slot, &state.tokens, tokens, both) {
                DecodeStep::Ok(logits) => logits,
                DecodeStep::Fallback => return None,
            }
        } else {
            let wgpu = self.wgpu.as_ref()?;
            let seen = state.tokens.len();
            let x = self.cpu().rows(&self.config, tokens, |i| seen + i);
            crate::gpu::try_run(|| wgpu.decoder.feed(state.gen, state.slot, seen, &x, both))?
        };
        state.tokens.extend_from_slice(tokens);
        session.position += tokens.len();
        Some(logits)
    }

    /// Feeds `tokens` as one batch (a prompt) and returns the logits after
    /// the last one.
    pub fn feed(&self, session: &mut Session, tokens: &[usize]) -> Buf {
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if session.cuda.is_some() {
            if let Some(logits) = self.feed_gpu(session, tokens, false) {
                return logits;
            }
            self.fallback_session_to_cpu(session);
        }
        let cpu = self.cpu();
        let x = cpu.run_batch(&self.config, session, tokens);
        let d = self.config.d;
        let normed = cpu.decoder_norm.apply(&x[(tokens.len() - 1) * d..], d);
        cpu.embed.forward(&normed, 1)
    }

    /// Feeds `tokens` (at least two) as one causal batch and returns the
    /// logits after the first token followed by the logits after the last,
    /// reading the token table once for both (`2 x vocab`).
    pub fn feed_first_and_last(&self, session: &mut Session, tokens: &[usize]) -> Buf {
        assert!(tokens.len() >= 2);
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if session.cuda.is_some() {
            if let Some(logits) = self.feed_gpu(session, tokens, true) {
                return logits;
            }
            self.fallback_session_to_cpu(session);
        }
        let cpu = self.cpu();
        let d = self.config.d;
        let x = cpu.run_batch(&self.config, session, tokens);
        let mut pair = Buf::scratch(2 * d);
        pair[..d].copy_from_slice(&x[..d]);
        pair[d..].copy_from_slice(&x[(tokens.len() - 1) * d..]);
        let normed = cpu.decoder_norm.apply(&pair, d);
        cpu.embed.forward(&normed, 2)
    }

    #[cfg(all(
        test,
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub(crate) fn inject_next_beam_error(&self) {
        if let Some(c) = &self.cuda {
            c.decoder.inject_next_beam_error();
        }
    }

    #[cfg(all(
        test,
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub(crate) fn has_kv_bank1(&self) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|c| c.decoder.has_bank1_allocated())
    }

    #[cfg(all(
        test,
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub(crate) fn has_cpu_loaded(&self) -> bool {
        self.cpu.loaded().is_some()
    }
}

#[cfg(all(
    test,
    feature = "gpu",
    target_pointer_width = "64",
    any(windows, unix),
    not(target_vendor = "apple")
))]
mod tests {
    use super::*;

    fn write_tiny_whisper_safetensors(dir: &std::path::Path, c: &Config) {
        let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut push = |entries: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
                        name: String,
                        shape: Vec<usize>,
                        bias: bool| {
            let n: usize = shape.iter().product();
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                vals.push(if bias {
                    0.02 * u + (i % 7) as f32 * 0.005
                } else {
                    0.08 * u
                });
            }
            entries.push((name, shape, vals));
        };
        let push_norm = |entries: &mut Vec<(String, Vec<usize>, Vec<f32>)>, prefix: &str| {
            entries.push((format!("{prefix}.weight"), vec![c.d], vec![1.0; c.d]));
            entries.push((format!("{prefix}.bias"), vec![c.d], vec![0.0; c.d]));
        };

        let d = c.d;
        push(
            &mut entries,
            "model.encoder.conv1.weight".into(),
            vec![d, c.mels, 3],
            false,
        );
        push(
            &mut entries,
            "model.encoder.conv1.bias".into(),
            vec![d],
            true,
        );
        push(
            &mut entries,
            "model.encoder.conv2.weight".into(),
            vec![d, d, 3],
            false,
        );
        push(
            &mut entries,
            "model.encoder.conv2.bias".into(),
            vec![d],
            true,
        );
        push(
            &mut entries,
            "model.encoder.embed_positions.weight".into(),
            vec![c.positions, d],
            false,
        );
        for i in 0..c.encoder_layers {
            let p = format!("model.encoder.layers.{i}");
            push_norm(&mut entries, &format!("{p}.self_attn_layer_norm"));
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                push(
                    &mut entries,
                    format!("{p}.self_attn.{proj}.weight"),
                    vec![d, d],
                    false,
                );
                if proj != "k_proj" {
                    push(
                        &mut entries,
                        format!("{p}.self_attn.{proj}.bias"),
                        vec![d],
                        true,
                    );
                }
            }
            push_norm(&mut entries, &format!("{p}.final_layer_norm"));
            push(
                &mut entries,
                format!("{p}.fc1.weight"),
                vec![c.encoder_ffn, d],
                false,
            );
            push(
                &mut entries,
                format!("{p}.fc1.bias"),
                vec![c.encoder_ffn],
                true,
            );
            push(
                &mut entries,
                format!("{p}.fc2.weight"),
                vec![d, c.encoder_ffn],
                false,
            );
            push(&mut entries, format!("{p}.fc2.bias"), vec![d], true);
        }
        push_norm(&mut entries, "model.encoder.layer_norm");

        push(
            &mut entries,
            "model.decoder.embed_tokens.weight".into(),
            vec![c.vocab, d],
            false,
        );
        push(
            &mut entries,
            "model.decoder.embed_positions.weight".into(),
            vec![c.max_tokens, d],
            false,
        );
        for i in 0..c.decoder_layers {
            let p = format!("model.decoder.layers.{i}");
            push_norm(&mut entries, &format!("{p}.self_attn_layer_norm"));
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                push(
                    &mut entries,
                    format!("{p}.self_attn.{proj}.weight"),
                    vec![d, d],
                    false,
                );
                if proj != "k_proj" {
                    push(
                        &mut entries,
                        format!("{p}.self_attn.{proj}.bias"),
                        vec![d],
                        true,
                    );
                }
            }
            push_norm(&mut entries, &format!("{p}.encoder_attn_layer_norm"));
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                push(
                    &mut entries,
                    format!("{p}.encoder_attn.{proj}.weight"),
                    vec![d, d],
                    false,
                );
                if proj != "k_proj" {
                    push(
                        &mut entries,
                        format!("{p}.encoder_attn.{proj}.bias"),
                        vec![d],
                        true,
                    );
                }
            }
            push_norm(&mut entries, &format!("{p}.final_layer_norm"));
            push(
                &mut entries,
                format!("{p}.fc1.weight"),
                vec![c.decoder_ffn, d],
                false,
            );
            push(
                &mut entries,
                format!("{p}.fc1.bias"),
                vec![c.decoder_ffn],
                true,
            );
            push(
                &mut entries,
                format!("{p}.fc2.weight"),
                vec![d, c.decoder_ffn],
                false,
            );
            push(&mut entries, format!("{p}.fc2.bias"), vec![d], true);
        }
        push_norm(&mut entries, "model.decoder.layer_norm");

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, vals) in entries {
            let start = data.len();
            for v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            header.insert(
                name,
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), &file_bytes).unwrap();
    }

    #[test]
    fn cuda_whisper_lazy_cpu_lazy_bank1_and_mid_window_beam_error_recovery() {
        let _lock = crate::gpu::test_lock();
        if !crate::gpu::is_cuda_active() {
            return;
        }
        crate::gpu::reset_failures_for_test();

        let cfg = Config {
            d: 64,
            encoder_layers: 1,
            decoder_layers: 1,
            encoder_heads: 1,
            decoder_heads: 1,
            encoder_ffn: 64,
            decoder_ffn: 64,
            mels: 80,
            vocab: 32,
            positions: 16,
            keep: 1,
            max_tokens: 16,
        };
        let dir =
            std::env::temp_dir().join(format!("trit_whisper_mid_err_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_tiny_whisper_safetensors(&dir, &cfg);

        let files = Files::open(&dir).unwrap();
        let model = Whisper::load_from_files(
            &files,
            cfg.clone(),
            crate::Precision::F16,
            crate::Device::Gpu,
        )
        .unwrap();
        // Win #4 invariants: zero CPU weights loaded and bank-1 KV cache unallocated.
        assert!(
            !model.has_cpu_loaded(),
            "CUDA load should not eagerly load CPU weights"
        );
        assert!(
            !model.has_kv_bank1(),
            "KV bank 1 should stay unallocated on default beam-5"
        );

        let eos = 20usize;
        model.set_suppress_mask(eos, &[0]);
        let mel: Vec<f32> = (0..2 * cfg.positions * cfg.mels)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let prompt = [21usize, 22usize];

        // 1. Healthy GPU beam-5 run.
        let gpu_best = {
            let _w = model.window();
            let mut sess = model.encode_session(&mel);
            let logits = model.feed(&mut sess, &prompt);
            model
                .beam_search_cuda(&sess, &logits, 5, 6, eos, |l| {
                    l[0] = f32::NEG_INFINITY;
                    for slot in &mut l[eos + 1..] {
                        *slot = f32::NEG_INFINITY;
                    }
                })
                .expect("healthy GPU beam search should succeed")
        };
        assert!(
            !model.has_cpu_loaded(),
            "healthy GPU run should not trigger lazy CPU load"
        );
        assert!(
            !model.has_kv_bank1(),
            "autonomous GPU beam search should not allocate bank 1"
        );
        assert_eq!(crate::gpu::failures_for_test(), 0);

        // 2. Inject a mid-window GPU failure inside beam_search_cuda after feed() succeeded.
        model.inject_next_beam_error();
        let recovered_best = {
            let _w = model.window();
            let mut sess = model.encode_session(&mel);
            let logits = model.feed(&mut sess, &prompt);
            let gpu_try = model.beam_search_cuda(&sess, &logits, 5, 6, eos, |l| {
                l[0] = f32::NEG_INFINITY;
                for slot in &mut l[eos + 1..] {
                    *slot = f32::NEG_INFINITY;
                }
            });
            assert!(gpu_try.is_none(), "injected beam error must return None");
            assert_eq!(crate::gpu::failures_for_test(), 1);
            crate::models::parts::beam::search_fused(
                (5, crate::models::parts::beam::Rules::Transformers),
                (sess.clone(), logits),
                (6, eos),
                |l, _| {
                    l[0] = f32::NEG_INFINITY;
                    for slot in &mut l[eos + 1..] {
                        *slot = f32::NEG_INFINITY;
                    }
                },
                |sessions, tokens, offered| model.step_beams_fused(sessions, tokens, offered, true),
            )
        };
        assert!(
            model.has_cpu_loaded(),
            "mid-window GPU failure must lazily load CPU Whisper for replay"
        );
        assert_eq!(
            recovered_best.tokens, gpu_best.tokens,
            "CPU replay after mid-window GPU failure must match healthy GPU beam tokens"
        );

        // 3. Subsequent window recovers on GPU and resets FAILURES back to 0.
        let next_best = {
            let _w = model.window();
            let mut sess = model.encode_session(&mel);
            let logits = model.feed(&mut sess, &prompt);
            model
                .beam_search_cuda(&sess, &logits, 5, 6, eos, |l| {
                    l[0] = f32::NEG_INFINITY;
                    for slot in &mut l[eos + 1..] {
                        *slot = f32::NEG_INFINITY;
                    }
                })
                .expect("GPU should recover cleanly on next window after single error")
        };
        assert_eq!(next_best.tokens, gpu_best.tokens);
        assert_eq!(crate::gpu::failures_for_test(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The weights for the CPU are read when the GPU fails. When their folder is
    /// gone by then, the logits were all zeros and the text was made up.
    #[test]
    fn a_fallback_without_its_files_is_an_error_and_not_a_text() {
        let _lock = crate::gpu::test_lock();
        if !crate::gpu::is_cuda_active() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let cfg = Config {
            d: 64,
            encoder_layers: 1,
            decoder_layers: 1,
            encoder_heads: 1,
            decoder_heads: 1,
            encoder_ffn: 64,
            decoder_ffn: 64,
            mels: 80,
            vocab: 32,
            positions: 16,
            keep: 1,
            max_tokens: 16,
        };
        let dir = std::env::temp_dir().join(format!("trit_whisper_gone_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_tiny_whisper_safetensors(&dir, &cfg);
        let files = Files::open(&dir).unwrap();
        let model =
            Whisper::load_from_files(&files, cfg, crate::Precision::F16, crate::Device::Gpu)
                .unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        let eos = 20;
        model.set_suppress_mask(eos, &[]);
        let _window = model.window();
        let mut session = model.encode_session(&vec![0.1; 2 * 16 * 80]);
        let logits = model.feed(&mut session, &[21, 22]);
        model.inject_next_beam_error();
        assert!(model
            .beam_search_cuda(&session, &logits, 5, 6, eos, |_| {})
            .is_none());
        let search = std::panic::AssertUnwindSafe(|| {
            crate::models::parts::beam::search_fused(
                (5, crate::models::parts::beam::Rules::Transformers),
                (session, logits),
                (6, eos),
                |_, _| {},
                |sessions, tokens, offered| model.step_beams_fused(sessions, tokens, offered, true),
            )
        });
        let result = std::panic::catch_unwind(search).map(|best| best.tokens);
        crate::gpu::reset_failures_for_test();
        assert!(result.is_err(), "the tokens {result:?} came from no model");
    }

    /// Runs with `TRIT_GPU_BACKEND=wgpu`: a process has one GPU backend.
    #[test]
    fn beams_on_wgpu_give_the_tokens_of_the_cpu_also_after_an_error() {
        let _lock = crate::gpu::test_lock();
        if crate::gpu::is_cuda_active() || crate::gpu::Gpu::get().is_err() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        // Rows, heads, and a vocabulary that do not fill the last workgroup.
        let cfg = Config {
            d: 192,
            encoder_layers: 1,
            decoder_layers: 2,
            encoder_heads: 3,
            decoder_heads: 3,
            encoder_ffn: 384,
            decoder_ffn: 384,
            mels: 80,
            vocab: 301,
            positions: 120,
            keep: 4,
            max_tokens: 128,
        };
        let dir = std::env::temp_dir().join(format!("trit_whisper_wgpu_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_tiny_whisper_safetensors(&dir, &cfg);
        let files = Files::open(&dir).unwrap();
        let load = |device| {
            Whisper::load_from_files(&files, cfg.clone(), crate::Precision::Q8_0, device).unwrap()
        };
        let (cpu, gpu) = (load(crate::Device::Cpu), load(crate::Device::Gpu));
        assert!(gpu.wgpu.is_some(), "the decoder did not load on the GPU");
        let eos = 290;
        // Sound for a part of the window, then silence: of that, some positions
        // stand for four.
        let window = |sound: usize| -> Vec<f32> {
            (0..2 * cfg.positions * cfg.mels)
                .map(|i| match i / cfg.mels < sound {
                    true => ((i % 29) as f32 - 14.0) * 0.05,
                    false => -0.6,
                })
                .collect()
        };
        // More tokens than one pass takes, and than the first cache holds.
        let prompt: Vec<usize> = (0..12).map(|i| 291 + i % 9).collect();
        gpu.set_suppress_mask(eos, &[7, 8]);
        let blocked = |l: &mut [f32]| {
            l[7..9].fill(f32::NEG_INFINITY);
            l[eos + 1..].fill(f32::NEG_INFINITY);
        };
        let search = |model: &Whisper, mel: &[f32], fail: bool| {
            let _window = model.window();
            let mut session = model.encode_session(mel);
            let logits = model.feed_first_and_last(&mut session, &prompt);
            let (first, last) = logits.split_at(cfg.vocab);
            let (first, last_row) = (first.to_vec(), last.to_vec());
            let mut start = Buf::scratch(cfg.vocab);
            start.copy_from_slice(last);
            let (mut steps, mut on_cpu) = (0, false);
            let best = crate::models::parts::beam::search_fused(
                (5, crate::models::parts::beam::Rules::Transformers),
                (session.clone(), start),
                (100, eos),
                |l, _| blocked(l),
                |sessions, tokens, offered| {
                    steps += 1;
                    if fail && steps == 4 {
                        let wgpu = model.wgpu.as_ref().expect("on the GPU");
                        wgpu.decoder.fail_next_step();
                    }
                    let out = model.step_beams_fused(sessions, tokens, offered, true);
                    on_cpu = sessions.iter().all(|s| s.cuda.is_none());
                    out
                },
            );
            (first, last_row, best, on_cpu)
        };
        let mut longest = 0;
        // The size of the window changes from one to the next, and not.
        for (sound, fail) in [(60, false), (240, false), (100, true), (100, false)] {
            let mel = window(sound);
            let want = search(&cpu, &mel, false);
            longest = longest.max(want.2.tokens.len());
            let got = search(&gpu, &mel, fail);
            for (a, b) in [(&got.0, &want.0), (&got.1, &want.1)] {
                let most = a
                    .iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(most < 0.05, "logits differ by {most}");
            }
            assert_eq!(got.2.tokens, want.2.tokens, "with an error: {fail}");
            assert!((got.2.log_probability - want.2.log_probability).abs() < 0.01);
            assert_eq!(
                got.3, fail,
                "the search ends on the CPU only after an error"
            );
        }
        assert!(longest > 90, "a search must need a larger cache");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cuda_whisper_thinned_silence_matches_cpu_and_recovers_mid_window() {
        let _lock = crate::gpu::test_lock();
        if !crate::gpu::is_cuda_active() {
            return;
        }
        crate::gpu::reset_failures_for_test();
        let cfg = Config {
            d: 512,
            encoder_layers: 2,
            decoder_layers: 2,
            encoder_heads: 8,
            decoder_heads: 8,
            encoder_ffn: 1024,
            decoder_ffn: 1024,
            mels: 80,
            vocab: 301,
            positions: 160,
            keep: 4,
            max_tokens: 64,
        };
        let dir =
            std::env::temp_dir().join(format!("trit_whisper_cuda_thinned_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_tiny_whisper_safetensors(&dir, &cfg);

        let files = Files::open(&dir).unwrap();
        let cpu = Whisper::load_from_files(
            &files,
            cfg.clone(),
            crate::Precision::Q8_0,
            crate::Device::Cpu,
        )
        .expect("CPU whisper load");
        let gpu = Whisper::load_from_files(
            &files,
            cfg.clone(),
            crate::Precision::Q8_0,
            crate::Device::Gpu,
        )
        .expect("GPU whisper load");
        assert!(gpu.cuda.is_some(), "expected CUDA whisper engine");

        let eos = 290usize;
        gpu.set_suppress_mask(eos, &[0, 7]);
        let prompt = [21usize, 22usize, 23usize];
        let mask_fn = |l: &mut [f32]| {
            l[0] = f32::NEG_INFINITY;
            l[7] = f32::NEG_INFINITY;
            for slot in &mut l[eos + 1..] {
                *slot = f32::NEG_INFINITY;
            }
        };

        // 40 frames of audio followed by 280 frames of constant silence -> thinned!
        let mut mel_thin = vec![-0.75f32; 2 * cfg.positions * cfg.mels];
        for frame in 0..40 {
            for m in 0..cfg.mels {
                mel_thin[frame * cfg.mels + m] = (((frame * 13 + m * 7) % 29) as f32 - 14.0) * 0.05;
            }
        }
        let thin = crate::models::parts::silence::Thinned::of(
            &mel_thin,
            cfg.mels,
            cfg.positions,
            cfg.keep,
        )
        .expect("trailing silence must thin");
        assert!(thin.positions.len() < cfg.positions);
        assert!(thin.counts.first < thin.counts.end);

        // 1. Direct thinned encoder parity: CUDA vs CPU.
        let cpu_enc = cpu.cpu().encoder.encode(&mel_thin);
        assert_eq!(cpu_enc.counts, Some(thin.counts));
        let gpu_enc = gpu
            .cuda
            .as_ref()
            .unwrap()
            .encoder
            .encode_thinned(&mel_thin, Some(&thin))
            .expect("CUDA thinned encode");
        assert_eq!(gpu_enc.len(), cpu_enc.values.len());
        let enc_diff = gpu_enc
            .iter()
            .zip(cpu_enc.values.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mel_full: Vec<f32> = (0..2 * cfg.positions * cfg.mels)
            .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.05)
            .collect();
        let cpu_full_enc = cpu.cpu().encoder.encode(&mel_full);
        let gpu_full_enc = gpu
            .cuda
            .as_ref()
            .unwrap()
            .encoder
            .encode(&mel_full)
            .expect("CUDA full encode");
        let full_enc_diff = gpu_full_enc
            .iter()
            .zip(cpu_full_enc.values.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            enc_diff < 0.08 && enc_diff <= full_enc_diff + 0.02,
            "thinned encoder diff {enc_diff} vs full encoder diff {full_enc_diff}"
        );

        // 2. Full thinned window: prompt logits + beam search CUDA vs CPU.
        let cpu_run = |mel: &[f32]| {
            let mut s = cpu.encode_session(mel);
            let logits = cpu.feed(&mut s, &prompt);
            let logits_vec = logits.to_vec();
            let best = crate::models::parts::beam::search_fused(
                (5, crate::models::parts::beam::Rules::Transformers),
                (s, logits),
                (8, eos),
                |l, _| mask_fn(l),
                |sessions, tokens, offered| cpu.step_beams_fused(sessions, tokens, offered, true),
            );
            (logits_vec, best)
        };
        let (cpu_thin_logits, cpu_thin_best) = cpu_run(&mel_thin);
        let (gpu_thin_logits, gpu_thin_best) = {
            let _w = gpu.window();
            let mut s = gpu.encode_session(&mel_thin);
            let logits = gpu.feed(&mut s, &prompt);
            let best = gpu
                .beam_search_cuda(&s, &logits, 5, 8, eos, mask_fn)
                .expect("CUDA thinned beam search");
            (logits.to_vec(), best)
        };
        let thin_logit_diff = gpu_thin_logits
            .iter()
            .zip(cpu_thin_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            thin_logit_diff < 0.1,
            "thinned prompt logits diff {thin_logit_diff}"
        );
        assert_eq!(gpu_thin_best.tokens, cpu_thin_best.tokens);
        assert!((gpu_thin_best.log_probability - cpu_thin_best.log_probability).abs() < 0.02);

        // 3. Mid-window CUDA error during thinned beam search -> seamless CPU thinned replay.
        gpu.inject_next_beam_error();
        let recovered = {
            let _w = gpu.window();
            let mut s = gpu.encode_session(&mel_thin);
            let logits = gpu.feed(&mut s, &prompt);
            assert!(gpu
                .beam_search_cuda(&s, &logits, 5, 8, eos, mask_fn)
                .is_none());
            crate::models::parts::beam::search_fused(
                (5, crate::models::parts::beam::Rules::Transformers),
                (s, logits),
                (8, eos),
                |l, _| mask_fn(l),
                |sessions, tokens, offered| gpu.step_beams_fused(sessions, tokens, offered, true),
            )
        };
        assert_eq!(recovered.tokens, gpu_thin_best.tokens);

        // 4. Full unthinned window immediately after thinned window (graph path).
        assert!(crate::models::parts::silence::Thinned::of(
            &mel_full,
            cfg.mels,
            cfg.positions,
            cfg.keep,
        )
        .is_none());
        let (cpu_full_logits, cpu_full_best) = cpu_run(&mel_full);
        let (gpu_full_logits, gpu_full_best) = {
            let _w = gpu.window();
            let mut s = gpu.encode_session(&mel_full);
            let logits = gpu.feed(&mut s, &prompt);
            let best = gpu
                .beam_search_cuda(&s, &logits, 5, 8, eos, mask_fn)
                .expect("CUDA unthinned beam search");
            (logits.to_vec(), best)
        };
        let full_logit_diff = gpu_full_logits
            .iter()
            .zip(cpu_full_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            full_logit_diff < 0.1,
            "full window prompt logits diff {full_logit_diff}"
        );
        assert_eq!(gpu_full_best.tokens, cpu_full_best.tokens);
        assert_eq!(crate::gpu::failures_for_test(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
