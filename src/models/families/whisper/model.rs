//! The Whisper network (OpenAI Whisper, Distil-Whisper, large-v3-turbo):
//! conv stem and pre-norm transformer encoder over 1500 positions, and a
//! transformer decoder with self- and cross-attention. Tensor names follow
//! the Hugging Face `WhisperForConditionalGeneration` files.

use crate::config::Json;
use crate::cpu::kernels::{QuantSpec, Quantized};
use crate::cpu::{buf::Buf, gemm::Dense, team, tensors::Tensors};
use crate::layers::{
    add_into, attention, attention_step_kv_group, attention_steps, attention_with,
    attention_with_head, stacked, HeadMajor, Norm,
};
use crate::models::parts::audio_encoder::{Encoder, EncoderShape, QLayer, GELU};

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
    /// Decoder positions: prompt plus text, 448.
    pub max_tokens: usize,
}

/// The bytes of cross-attention keys and values, as f32, from which a decoder
/// keeps them as f16. Below it they stay in the L3 cache between two tokens.
const HALVE_FROM: usize = 48 << 20;

impl Config {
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

pub struct Whisper {
    pub config: Config,
    encoder: Encoder,
    /// Token embeddings; also the output projection (tied).
    embed: Dense,
    decoder_positions: Vec<f32>,
    decoder: Vec<DecoderLayer>,
    decoder_norm: Norm,
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    cuda_decoder: Option<crate::gpu::cuda::whisper_decoder::WhisperCudaDecoder>,
    /// Held while a window is on the GPU (`window`).
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    on_gpu: parking_lot::Mutex<()>,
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

impl Whisper {
    pub fn load(t: &Tensors, config: Config) -> Result<Self, String> {
        let c = &config;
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

        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        let cuda_decoder = Self::try_build_cuda_decoder(
            t,
            c,
            &encoder,
            &decoder,
            &decoder_positions,
            &decoder_norm,
        );

        Ok(Self {
            encoder,
            embed: Dense::table(t, "model.decoder.embed_tokens.weight", c.vocab, d)?,
            decoder_positions,
            decoder,
            decoder_norm,
            #[cfg(all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            cuda_decoder,
            #[cfg(all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            on_gpu: parking_lot::Mutex::new(()),
            config,
        })
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    fn try_build_cuda_decoder(
        t: &Tensors,
        c: &Config,
        encoder: &crate::models::parts::audio_encoder::Encoder,
        decoder: &[DecoderLayer],
        decoder_positions: &[f32],
        decoder_norm: &Norm,
    ) -> Option<crate::gpu::cuda::whisper_decoder::WhisperCudaDecoder> {
        use crate::cpu::gemm::Precision;
        use crate::gpu::cuda::whisper_decoder::{
            Cfg, EmbedUpload, LayerUpload, WhisperCudaDecoder,
        };
        if t.device() != crate::Device::Gpu || !encoder.has_cuda_cross_kv() || decoder.is_empty() {
            return None;
        }
        let cfg = Cfg {
            d: u32::try_from(c.d).ok()?,
            heads: u32::try_from(c.decoder_heads).ok()?,
            ffn: u32::try_from(c.decoder_ffn).ok()?,
            vocab: u32::try_from(c.vocab).ok()?,
            positions: u32::try_from(c.positions).ok()?,
            max_tokens: u32::try_from(c.max_tokens).ok()?,
        };
        let embed_elems = match WhisperCudaDecoder::check_budget(cfg, decoder.len()) {
            Ok(elems) => elems,
            Err(error) => {
                crate::gpu::log_fallback(&error);
                return None;
            }
        };
        let uploads: Option<Vec<LayerUpload<'_>>> = decoder
            .iter()
            .map(|l| {
                Some(LayerUpload {
                    norm_self: (l.norm_self.weight(), l.norm_self.bias(), l.norm_self.eps()),
                    self_qkv: l.self_qkv.gpu_mat()?,
                    self_out: l.self_out.gpu_mat()?,
                    norm_cross: (
                        l.norm_cross.weight(),
                        l.norm_cross.bias(),
                        l.norm_cross.eps(),
                    ),
                    cross_q: l.cross_q.gpu_mat()?,
                    cross_out: l.cross_out.gpu_mat()?,
                    norm_ffn: (l.norm_ffn.weight(), l.norm_ffn.bias(), l.norm_ffn.eps()),
                    fc1: l.fc1.gpu_mat()?,
                    fc2: l.fc2.gpu_mat()?,
                })
            })
            .collect();
        let uploads = uploads?;
        let norm_tuple = (
            decoder_norm.weight(),
            decoder_norm.bias(),
            decoder_norm.eps(),
        );
        let built = if t.precision_of("model.decoder.embed_tokens.weight") == Precision::Q8_0
            && c.d.is_multiple_of(32)
        {
            let q8 = match t.q8_0("model.decoder.embed_tokens.weight", embed_elems) {
                Ok(q) => q,
                Err(error) => {
                    crate::gpu::log_fallback(&error);
                    return None;
                }
            };
            WhisperCudaDecoder::build(
                cfg,
                EmbedUpload::Q8_0 {
                    codes: &q8.codes,
                    scales: &q8.scales,
                },
                decoder_positions,
                norm_tuple,
                uploads,
            )
        } else {
            let embed_bits = match t.f16_bits("model.decoder.embed_tokens.weight", embed_elems) {
                Ok(bits) => bits,
                Err(error) => {
                    crate::gpu::log_fallback(&error);
                    return None;
                }
            };
            WhisperCudaDecoder::build(
                cfg,
                EmbedUpload::F16(&embed_bits),
                decoder_positions,
                norm_tuple,
                uploads,
            )
        };
        match built {
            Ok(dec) => Some(dec),
            Err(error) => {
                crate::gpu::log_fallback(&error);
                None
            }
        }
    }

    /// Encoder output `positions x d` for one window of `2 * positions x mels` features.
    pub fn encode(&self, mel: &[f32]) -> Buf {
        self.encoder.encode(mel)
    }

    pub fn session(&self, encoded: &[f32]) -> Session {
        let c = &self.config;
        let hd = c.d / c.decoder_heads;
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
                c.positions,
                c.d,
                spec.group,
                spec.half_scales,
            )
        });
        if let Some(cross) = shared_q.as_ref().and_then(|q| self.cross_in_tiles(q)) {
            return Self::session_from_cross(c, cross);
        }
        let cross = self
            .decoder
            .iter()
            .map(|layer| {
                let kv = match (&shared_q, layer.cross_kv.as_int8()) {
                    (Some(q), Some((w, bias))) => w.forward_biased_quantized(q, c.positions, bias),
                    _ => layer.cross_kv.forward(encoded, c.positions),
                };
                c.kept(HeadMajor::new(
                    (&kv, 2 * c.d),
                    (&kv[c.d..], 2 * c.d),
                    c.positions,
                    (hd, c.decoder_heads),
                ))
            })
            .collect();
        Self::session_from_cross(c, cross)
    }

    /// The keys and values of all layers in one job: a task multiplies a tile
    /// and puts it at its place, so the floats do not go through memory. One
    /// product, one copy by head, and one rounding to f16 for each layer took
    /// 46 ms in medium. `None` for a shape that does not divide into tiles.
    fn cross_in_tiles(&self, q: &Quantized) -> Option<Vec<HeadMajor>> {
        /// Whole strips of keys.
        const ROWS: usize = 96;
        const MOST: usize = 128;
        thread_local! {
            static TILE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let c = &self.config;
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
            .map(|_| HeadMajor::blank(c.positions, (hd, c.decoder_heads), c.halves()))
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
                for first in (0..c.positions).step_by(ROWS) {
                    let rows = first..(first + ROWS).min(c.positions);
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
        if self.cuda_decoder.is_some() {
            return Some(self.on_gpu.lock());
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
        if let Some(cdec) = &self.cuda_decoder {
            if let Some(gen) = cdec.begin_window(|| self.encoder.encode_cuda_cross_kv_f16(mel)) {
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
        #[cfg(feature = "gpu")]
        if let Some(all_kv) = self.encoder.encode_cross_kv(mel) {
            return Self::session_from_cross(&self.config, self.cross_from_all_kv(&all_kv));
        }
        let encoded = self.encode(mel);
        self.session(&encoded)
    }

    #[cfg(feature = "gpu")]
    fn cross_from_all_kv(&self, all_kv: &[f32]) -> Vec<HeadMajor> {
        let c = &self.config;
        let kv_len = c.positions * 2 * c.d;
        let hd = c.d / c.decoder_heads;
        (0..self.decoder.len())
            .map(|l| {
                let kv = &all_kv[l * kv_len..(l + 1) * kv_len];
                c.kept(HeadMajor::new(
                    (kv, 2 * c.d),
                    (&kv[c.d..], 2 * c.d),
                    c.positions,
                    (hd, c.decoder_heads),
                ))
            })
            .collect()
    }

    #[cfg(all(
        feature = "gpu",
        not(target_vendor = "apple"),
        target_pointer_width = "64",
        any(windows, unix)
    ))]
    fn cpu_cross_from_mel(&self, mel: &[f32]) -> std::sync::Arc<Vec<HeadMajor>> {
        if let Some(all_kv) = self.encoder.encode_cross_kv(mel) {
            return std::sync::Arc::new(self.cross_from_all_kv(&all_kv));
        }
        let encoded = self.encode(mel);
        self.session(&encoded).cross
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
            let _ = self.run_batch(session, &tokens);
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

    /// The layers of one beam step over `x`, the embedded tokens, in one
    /// `team::persistent_run`, then the logits. A step had ten jobs for each
    /// layer, and each took weights of another thread. `None` for layers that
    /// are not int8, or whose shape does not divide into scale groups.
    fn beams_in_session(
        &self,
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
        let c = &self.config;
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
        // The bytes that a step reads: the int8 weights, and the keys and values
        // of the window.
        let kept = if c.halves() { 2 } else { 4 };
        let layer = d * (6 * d + 2 * ffn) + 2 * c.positions * d * kept;
        let pass = layers.len() * layer + c.vocab * d;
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
        team::persistent_run(|w| {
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
                        let units = w.own(q.qkv.w.units(), pass);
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
                            .add_own(w, q_d.view(m, d, q.out.spec.group), x.as_mut_ptr(), d, pass);
                        barrier!();
                        quantize(&layer.norm_cross, q.cross_q.spec, &mut row);
                        barrier!();
                        let input = q_d.view(m, d, q.cross_q.spec.group);
                        let units = w.own(q.cross_q.w.units(), pass);
                        q.cross_q.w.forward_q_units(
                            input,
                            units,
                            q.cross_q.bias,
                            queries.as_mut_ptr(),
                            d,
                        );
                        barrier!();
                        for h in w.own(heads, pass) {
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
                            pass,
                        );
                        barrier!();
                        quantize(&layer.norm_ffn, q.fc1.spec, &mut row);
                        barrier!();
                        let input = q_d.view(m, d, q.fc1.spec.group);
                        let group = q.fc2.spec.group;
                        let units = group / q.fc1.w.unit_rows();
                        for g in w.own(ffn / group, pass) {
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
                            .add_own(w, q_ff.view(m, ffn, group), x.as_mut_ptr(), d, pass);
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
                    let (unit, units) = (table.unit_rows(), w.own(table.units(), pass));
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
    fn step_beams_cpu(&self, sessions: &mut [Session], tokens: &[usize]) -> Buf {
        let c = &self.config;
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
        if let Some(logits) = self.beams_in_session(sessions, &cross, &mut x, m) {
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

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    pub fn set_suppress_mask(&self, eos: usize, suppress: &[usize]) {
        if let Some(cdec) = &self.cuda_decoder {
            cdec.set_suppress_mask(eos, suppress);
        }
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
        let decoder = self.cuda_decoder.as_ref()?;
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
        let result = decoder.step_beams(gen, &slots[..m], &prefixes[..m], tokens, offered)?;
        for (i, (s, &token)) in sessions.iter_mut().zip(tokens).enumerate() {
            let state = s.cuda.as_mut().expect("validated beam");
            state.slot = i as u32;
            state.tokens.push(token);
            s.position += 1;
        }
        Some(result)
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
        if let (Some(cdec), Some(cuda)) = (&self.cuda_decoder, &mut session.cuda) {
            if let crate::gpu::cuda::whisper_decoder::DecodeStep::Ok(logits) =
                cdec.feed(cuda.gen, cuda.slot, &cuda.tokens, tokens, false)
            {
                cuda.tokens.extend_from_slice(tokens);
                session.position += tokens.len();
                return logits;
            }
            self.fallback_session_to_cpu(session);
        }
        let x = self.run_batch(session, tokens);
        let d = self.config.d;
        let normed = self.decoder_norm.apply(&x[(tokens.len() - 1) * d..], d);
        self.embed.forward(&normed, 1)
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
        if let (Some(cdec), Some(cuda)) = (&self.cuda_decoder, &mut session.cuda) {
            if let crate::gpu::cuda::whisper_decoder::DecodeStep::Ok(logits) =
                cdec.feed(cuda.gen, cuda.slot, &cuda.tokens, tokens, true)
            {
                cuda.tokens.extend_from_slice(tokens);
                session.position += tokens.len();
                return logits;
            }
            self.fallback_session_to_cpu(session);
        }
        let d = self.config.d;
        let x = self.run_batch(session, tokens);
        let mut pair = Buf::scratch(2 * d);
        pair[..d].copy_from_slice(&x[..d]);
        pair[d..].copy_from_slice(&x[(tokens.len() - 1) * d..]);
        let normed = self.decoder_norm.apply(&pair, d);
        self.embed.forward(&normed, 2)
    }

    /// Runs the decoder layers over `tokens` causally and updates `session`.
    fn run_batch(&self, session: &mut Session, tokens: &[usize]) -> Buf {
        let c = &self.config;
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
