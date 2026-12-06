//! The Whisper network (OpenAI Whisper, Distil-Whisper, large-v3-turbo):
//! conv stem and pre-norm transformer encoder over 1500 positions, and a
//! transformer decoder with self- and cross-attention. Tensor names follow
//! the Hugging Face `WhisperForConditionalGeneration` files.

use crate::config::Json;
use crate::cpu::{buf::Buf, gemm::Dense, tensors::Tensors};
use crate::layers::{
    add_into, attention, attention_steps, attention_with, stacked, HeadMajor, Norm,
};
use crate::models::parts::audio_encoder::{Encoder, EncoderShape, GELU};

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

impl Config {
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
}

/// A clone shares the cross-attention
/// keys and copies the self-attention caches (a beam that splits).
#[derive(Clone)]
pub struct Session {
    cross: std::sync::Arc<Vec<HeadMajor>>,
    /// Per layer: self-attention keys and values so far, `tokens x d` each.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    pub position: usize,
}

impl Session {
    pub fn rewind(&mut self, position: usize, d: usize) {
        for cache in self.keys.iter_mut().chain(&mut self.values) {
            cache.truncate(position * d);
        }
        self.position = position;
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
        #[cfg(feature = "gpu")]
        if t.device() == crate::Device::Gpu && encoder.has_gpu() && !decoder.is_empty() {
            let mats: Option<Vec<crate::gpu::encoder::Mat>> = decoder
                .iter()
                .map(|layer| {
                    layer
                        .cross_kv
                        .gpu_layer()
                        .map(crate::gpu::encoder::Mat::from_layer)
                })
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
            decoder_positions: t
                .f32_len("model.decoder.embed_positions.weight", c.max_tokens * d)?,
            decoder,
            decoder_norm: Norm::load(t, "model.decoder.layer_norm", d)?,
            config,
        })
    }

    /// Encoder output `positions x d` for one window of `2 * positions x mels` features.
    pub fn encode(&self, mel: &[f32]) -> Buf {
        self.encoder.encode(mel)
    }

    pub fn session(&self, encoded: &[f32]) -> Session {
        let c = &self.config;
        let cross = self
            .decoder
            .iter()
            .map(|layer| {
                let kv = layer.cross_kv.forward(encoded, c.positions);
                let hd = c.d / c.decoder_heads;
                HeadMajor::new(
                    (&kv, 2 * c.d),
                    (&kv[c.d..], 2 * c.d),
                    c.positions,
                    (hd, c.decoder_heads),
                )
            })
            .collect();
        Self::session_from_cross(c, cross)
    }

    /// Encodes `mel` and prepares decoder cross-attention keys and values in a
    /// single GPU submission when attached, falling back to `encode` + `session`.
    pub fn encode_session(&self, mel: &[f32]) -> Session {
        #[cfg(feature = "gpu")]
        if let Some(all_kv) = self.encoder.encode_cross_kv(mel) {
            let c = &self.config;
            let kv_len = c.positions * 2 * c.d;
            let hd = c.d / c.decoder_heads;
            let cross = (0..self.decoder.len())
                .map(|l| {
                    let kv = &all_kv[l * kv_len..(l + 1) * kv_len];
                    HeadMajor::new(
                        (kv, 2 * c.d),
                        (&kv[c.d..], 2 * c.d),
                        c.positions,
                        (hd, c.decoder_heads),
                    )
                })
                .collect();
            return Self::session_from_cross(c, cross);
        }
        let encoded = self.encode(mel);
        self.session(&encoded)
    }

    fn session_from_cross(c: &Config, cross: Vec<HeadMajor>) -> Session {
        Session {
            cross: std::sync::Arc::new(cross),
            keys: vec![Vec::with_capacity(c.max_tokens * c.d); c.decoder_layers],
            values: vec![Vec::with_capacity(c.max_tokens * c.d); c.decoder_layers],
            position: 0,
        }
    }

    pub fn step(&self, session: &mut Session, token: usize) -> Buf {
        self.feed(session, &[token])
    }

    /// Feeds `tokens[i]` to `sessions[i]` (beams of one window, which share
    /// its cross-attention keys) as one batch, so each layer's weights are
    /// read once for all beams. Returns their next logits as `beams x vocab`.
    pub fn step_beams(&self, sessions: &mut [Session], tokens: &[usize]) -> Buf {
        let c = &self.config;
        let (d, m) = (c.d, tokens.len());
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

    /// Feeds `tokens` as one batch (a prompt) and returns the logits after
    /// the last one.
    pub fn feed(&self, session: &mut Session, tokens: &[usize]) -> Buf {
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
