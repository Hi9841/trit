//! The Whisper network (OpenAI Whisper, Distil-Whisper, large-v3-turbo):
//! conv stem and pre-norm transformer encoder over 1500 positions, and a
//! transformer decoder with self- and cross-attention. Tensor names follow
//! the Hugging Face `WhisperForConditionalGeneration` files.

use crate::config::Json;
use crate::cpu::activation;
use crate::cpu::fgemm::{merge_beam_offers, BeamOffersPartial};
use crate::cpu::kernels::{quantize_group_into, quantize_row_into, QuantRef, Quantized};
use crate::cpu::{buf::Buf, gemm::Dense, team, tensors::Tensors};
use crate::layers::{
    add_into, attention, attention_step_kv_group, attention_steps, attention_with,
    attention_with_head_rows, stacked, HeadMajor, Norm,
};
use crate::models::parts::audio_encoder::{Encoder, EncoderShape, GELU};
use parking_lot::{Mutex, RwLock};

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
    /// Reusable CPU workspace for persistent beam-step decoding (avoids per-token
    /// heap allocations and pool mutexes). Concurrent callers fall back to a temporary workspace.
    cpu_ws: Mutex<Option<WhisperCpuWorkspace>>,
    /// Post-first-token suppress mask (`vocab` bytes, non-zero = suppressed) for
    /// fused CPU `embed + log_sum_exp + mask + top-K` beam decoding.
    cpu_suppress: RwLock<Option<Vec<u8>>>,
    #[cfg(all(feature = "gpu", target_vendor = "apple"))]
    metal_decoder: Option<crate::gpu::metal::whisper_decoder::WhisperMetalDecoder>,
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    cuda_decoder: Option<crate::gpu::cuda::whisper_decoder::WhisperCudaDecoder>,
}

#[cfg(all(
    feature = "gpu",
    any(
        target_vendor = "apple",
        all(target_pointer_width = "64", any(windows, unix))
    )
))]
#[derive(Clone)]
struct MetalSession {
    slot: u32,
    gen: u64,
    mel: std::sync::Arc<[f32]>,
    tokens: Vec<usize>,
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
    #[cfg(all(
        feature = "gpu",
        any(
            target_vendor = "apple",
            all(target_pointer_width = "64", any(windows, unix))
        )
    ))]
    metal: Option<MetalSession>,
}

impl Session {
    pub fn rewind(&mut self, position: usize, d: usize) {
        for cache in self.keys.iter_mut().chain(&mut self.values) {
            cache.truncate(position * d);
        }
        self.position = position;
        #[cfg(all(
            feature = "gpu",
            any(
                target_vendor = "apple",
                all(target_pointer_width = "64", any(windows, unix))
            )
        ))]
        if let Some(metal) = &mut self.metal {
            metal.tokens.truncate(position);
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

        #[cfg(all(feature = "gpu", target_vendor = "apple"))]
        let metal_decoder = Self::try_build_metal_decoder(
            t,
            c,
            &encoder,
            &decoder,
            &decoder_positions,
            &decoder_norm,
        );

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
            cpu_ws: Mutex::new(None),
            cpu_suppress: RwLock::new(None),
            #[cfg(all(feature = "gpu", target_vendor = "apple"))]
            metal_decoder,
            #[cfg(all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            cuda_decoder,
            config,
        })
    }

    #[cfg(all(feature = "gpu", target_vendor = "apple"))]
    fn try_build_metal_decoder(
        t: &Tensors,
        c: &Config,
        encoder: &Encoder,
        decoder: &[DecoderLayer],
        decoder_positions: &[f32],
        decoder_norm: &Norm,
    ) -> Option<crate::gpu::metal::whisper_decoder::WhisperMetalDecoder> {
        use crate::gpu::metal::whisper_decoder::{Cfg, LayerUpload, WhisperMetalDecoder};
        if t.device() != crate::Device::Gpu || !encoder.has_cross_kv() || decoder.is_empty() {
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
        let embed_elems = match WhisperMetalDecoder::check_budget(cfg, decoder.len()) {
            Ok(elems) => elems,
            Err(error) => {
                crate::gpu::log_fallback(&error);
                return None;
            }
        };
        let embed_bits = match t.f16_bits("model.decoder.embed_tokens.weight", embed_elems) {
            Ok(bits) => bits,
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
        match WhisperMetalDecoder::build(
            cfg,
            &embed_bits,
            decoder_positions,
            (
                decoder_norm.weight(),
                decoder_norm.bias(),
                decoder_norm.eps(),
            ),
            uploads,
        ) {
            Ok(dec) => Some(dec),
            Err(error) => {
                crate::gpu::log_fallback(&error);
                None
            }
        }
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
        use crate::gpu::cuda::whisper_decoder::{Cfg, LayerUpload, WhisperCudaDecoder};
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
        let embed_bits = match t.f16_bits("model.decoder.embed_tokens.weight", embed_elems) {
            Ok(bits) => bits,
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
        match WhisperCudaDecoder::build(
            cfg,
            &embed_bits,
            decoder_positions,
            (
                decoder_norm.weight(),
                decoder_norm.bias(),
                decoder_norm.eps(),
            ),
            uploads?,
        ) {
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
        #[cfg(all(feature = "gpu", target_vendor = "apple"))]
        if let Some(mdec) = &self.metal_decoder {
            if let Some(gen) =
                mdec.begin_window(|dst| self.encoder.encode_cross_kv_device(mel, dst))
            {
                return Session {
                    cross: std::sync::Arc::new(Vec::new()),
                    keys: Vec::new(),
                    values: Vec::new(),
                    position: 0,
                    metal: Some(MetalSession {
                        slot: 0,
                        gen,
                        mel: std::sync::Arc::from(mel),
                        tokens: Vec::new(),
                    }),
                };
            }
        }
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
                    metal: Some(MetalSession {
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
                HeadMajor::new(
                    (kv, 2 * c.d),
                    (&kv[c.d..], 2 * c.d),
                    c.positions,
                    (hd, c.decoder_heads),
                )
            })
            .collect()
    }

    #[cfg(all(
        feature = "gpu",
        any(
            target_vendor = "apple",
            all(target_pointer_width = "64", any(windows, unix))
        )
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
        any(
            target_vendor = "apple",
            all(target_pointer_width = "64", any(windows, unix))
        )
    ))]
    fn fallback_session_to_cpu(&self, session: &mut Session) {
        let Some(metal) = session.metal.take() else {
            return;
        };
        let cross = self.cpu_cross_from_mel(&metal.mel);
        self.replay_session_cpu(session, cross, metal.tokens);
    }

    #[cfg(all(
        feature = "gpu",
        any(
            target_vendor = "apple",
            all(target_pointer_width = "64", any(windows, unix))
        )
    ))]
    fn fallback_beams_to_cpu(&self, sessions: &mut [Session]) {
        let existing_cross = sessions
            .iter()
            .find(|s| s.metal.is_none())
            .map(|s| std::sync::Arc::clone(&s.cross));
        let mel_opt = sessions
            .iter()
            .find_map(|s| s.metal.as_ref().map(|m| std::sync::Arc::clone(&m.mel)));
        let Some(cross) = existing_cross.or_else(|| mel_opt.map(|m| self.cpu_cross_from_mel(&m)))
        else {
            return;
        };
        for session in sessions {
            if let Some(metal) = session.metal.take() {
                self.replay_session_cpu(session, std::sync::Arc::clone(&cross), metal.tokens);
            }
        }
    }

    #[cfg(all(
        feature = "gpu",
        any(
            target_vendor = "apple",
            all(target_pointer_width = "64", any(windows, unix))
        )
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
                any(
                    target_vendor = "apple",
                    all(target_pointer_width = "64", any(windows, unix))
                )
            ))]
            metal: None,
        }
    }

    pub fn step(&self, session: &mut Session, token: usize) -> Buf {
        self.feed(session, &[token])
    }

    /// Feeds `tokens[i]` to `sessions[i]` (beams of one window, which share
    /// its cross-attention keys) as one batch, so each layer's weights are
    /// read once for all beams. Returns their next logits as `beams x vocab`.
    pub fn step_beams(&self, sessions: &mut [Session], tokens: &[usize]) -> Buf {
        #[cfg(all(feature = "gpu", target_vendor = "apple"))]
        {
            if !sessions.is_empty() && sessions.len() == tokens.len() {
                if let Some(mdec) = &self.metal_decoder {
                    let g0 = sessions[0].metal.as_ref().map(|m| m.gen);
                    if let Some(gen) = g0 {
                        if sessions
                            .iter()
                            .all(|s| s.metal.as_ref().is_some_and(|m| m.gen == gen))
                        {
                            let m = tokens.len();
                            if m <= 8 {
                                let mut src_slots = [0u32; 8];
                                let mut beam_prefixes: [&[usize]; 8] = [&[]; 8];
                                for (i, s) in sessions.iter().enumerate() {
                                    let metal = s.metal.as_ref().expect("checked");
                                    src_slots[i] = metal.slot;
                                    beam_prefixes[i] = metal.tokens.as_slice();
                                }
                                if let crate::gpu::metal::whisper_decoder::DecodeStep::Ok(logits) =
                                    mdec.step_beams(
                                        gen,
                                        &src_slots[..m],
                                        &beam_prefixes[..m],
                                        tokens,
                                    )
                                {
                                    for (i, (s, &tok)) in
                                        sessions.iter_mut().zip(tokens).enumerate()
                                    {
                                        let metal = s.metal.as_mut().expect("checked");
                                        if m > 1 || metal.slot != 0 {
                                            metal.slot = i as u32;
                                        }
                                        metal.tokens.push(tok);
                                        s.position += 1;
                                    }
                                    return logits;
                                }
                            }
                        }
                    }
                }
                self.fallback_beams_to_cpu(sessions);
            }
        }
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        {
            let m = sessions.len();
            if m > 0 && m <= 8 && m == tokens.len() {
                if let Some(cdec) = &self.cuda_decoder {
                    if let Some(gen) = sessions[0].metal.as_ref().map(|s| s.gen) {
                        if sessions
                            .iter()
                            .all(|s| s.metal.as_ref().is_some_and(|st| st.gen == gen))
                        {
                            let mut src_slots = [0u32; 8];
                            let mut beam_prefixes: [&[usize]; 8] = [&[]; 8];
                            for (i, s) in sessions.iter().enumerate() {
                                let st = s.metal.as_ref().expect("checked");
                                src_slots[i] = st.slot;
                                beam_prefixes[i] = st.tokens.as_slice();
                            }
                            if let crate::gpu::cuda::whisper_decoder::DecodeStep::Ok(logits) =
                                cdec.step_beams(gen, &src_slots[..m], &beam_prefixes[..m], tokens)
                            {
                                for (i, (s, &tok)) in sessions.iter_mut().zip(tokens).enumerate() {
                                    let st = s.metal.as_mut().expect("checked");
                                    if m > 1 || st.slot != 0 {
                                        st.slot = i as u32;
                                    }
                                    st.tokens.push(tok);
                                    s.position += 1;
                                }
                                return logits;
                            }
                        }
                    }
                }
                self.fallback_beams_to_cpu(sessions);
            } else if m > 8 {
                self.fallback_beams_to_cpu(sessions);
            }
        }
        let c = &self.config;
        let (d, m) = (c.d, tokens.len());
        if m == 0 {
            return Buf::scratch(0);
        }
        let cross = std::sync::Arc::clone(&sessions[0].cross);
        debug_assert!(sessions
            .iter()
            .all(|s| std::sync::Arc::ptr_eq(&s.cross, &cross)));
        if self.can_run_persistent_cpu() {
            if let Some(mut guard) = self.cpu_ws.try_lock() {
                let ws = guard.get_or_insert_with(|| WhisperCpuWorkspace::new(c, m));
                return self.step_beams_persistent(sessions, tokens, &cross, ws);
            }
            let mut ws = WhisperCpuWorkspace::new(c, m);
            return self.step_beams_persistent(sessions, tokens, &cross, &mut ws);
        }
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

    /// Stores the static post-first-token suppress mask for fused CPU and CUDA
    /// megakernel beam decoding.
    pub fn set_suppress_mask(&self, eos: usize, suppress: &[usize]) {
        let mut mask = vec![0u8; self.config.vocab];
        if eos + 1 < mask.len() {
            mask[eos + 1..].fill(1);
        }
        for &id in suppress {
            if let Some(slot) = mask.get_mut(id) {
                *slot = 1;
            }
        }
        *self.cpu_suppress.write() = Some(mask);
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let Some(cdec) = &self.cuda_decoder {
            cdec.set_suppress_mask(eos, suppress);
        }
    }

    /// Runs `step_beams` with fused on-GPU `log_sum_exp + mask + top-K` when supported
    /// (`Rules::Transformers`, CUDA megakernel active), falling back to full logits otherwise.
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
        if transformers_rules {
            let m = sessions.len();
            if m > 0 && m <= 8 && m == tokens.len() {
                if let Some(cdec) = &self.cuda_decoder {
                    if let Some(gen) = sessions[0].metal.as_ref().map(|s| s.gen) {
                        if sessions
                            .iter()
                            .all(|s| s.metal.as_ref().is_some_and(|st| st.gen == gen))
                        {
                            let mut src_slots = [0u32; 8];
                            let mut beam_prefixes: [&[usize]; 8] = [&[]; 8];
                            for (i, s) in sessions.iter().enumerate() {
                                let st = s.metal.as_ref().expect("checked");
                                src_slots[i] = st.slot;
                                beam_prefixes[i] = st.tokens.as_slice();
                            }
                            if let crate::gpu::cuda::whisper_decoder::DecodeOffers::Ok(offers) =
                                cdec.step_beams_offers(
                                    gen,
                                    &src_slots[..m],
                                    &beam_prefixes[..m],
                                    tokens,
                                    offered,
                                )
                            {
                                for (i, (s, &tok)) in sessions.iter_mut().zip(tokens).enumerate() {
                                    let st = s.metal.as_mut().expect("checked");
                                    if m > 1 || st.slot != 0 {
                                        st.slot = i as u32;
                                    }
                                    st.tokens.push(tok);
                                    s.position += 1;
                                }
                                return crate::models::parts::beam::StepOut::Offers(offers);
                            }
                        }
                    }
                }
            }
        }
        #[cfg(all(
            feature = "gpu",
            any(
                target_vendor = "apple",
                all(target_pointer_width = "64", any(windows, unix))
            )
        ))]
        let cpu_only = sessions.iter().all(|s| s.metal.is_none());
        #[cfg(not(all(
            feature = "gpu",
            any(
                target_vendor = "apple",
                all(target_pointer_width = "64", any(windows, unix))
            )
        )))]
        let cpu_only = true;
        if transformers_rules
            && cpu_only
            && !sessions.is_empty()
            && sessions.len() == tokens.len()
            && self.can_run_persistent_cpu()
            && self.embed.supports_beam_offers()
        {
            let sup_guard = self.cpu_suppress.read();
            if let Some(suppress) = sup_guard.as_deref() {
                let c = &self.config;
                let cross = std::sync::Arc::clone(&sessions[0].cross);
                let offers = if let Some(mut guard) = self.cpu_ws.try_lock() {
                    let ws = guard.get_or_insert_with(|| WhisperCpuWorkspace::new(c, tokens.len()));
                    self.step_beams_persistent_offers(
                        sessions, tokens, &cross, ws, suppress, offered,
                    )
                } else {
                    let mut ws = WhisperCpuWorkspace::new(c, tokens.len());
                    self.step_beams_persistent_offers(
                        sessions, tokens, &cross, &mut ws, suppress, offered,
                    )
                };
                return crate::models::parts::beam::StepOut::Offers(offers);
            }
        }
        crate::models::parts::beam::StepOut::Logits(self.step_beams(sessions, tokens))
    }

    /// Feeds `tokens` as one batch (a prompt) and returns the logits after
    /// the last one.
    pub fn feed(&self, session: &mut Session, tokens: &[usize]) -> Buf {
        #[cfg(all(feature = "gpu", target_vendor = "apple"))]
        if let (Some(mdec), Some(metal)) = (&self.metal_decoder, &mut session.metal) {
            if let crate::gpu::metal::whisper_decoder::DecodeStep::Ok(logits) =
                mdec.feed(metal.gen, metal.slot, &metal.tokens, tokens, false)
            {
                metal.tokens.extend_from_slice(tokens);
                session.position += tokens.len();
                return logits;
            }
            self.fallback_session_to_cpu(session);
        }
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let (Some(cdec), Some(metal)) = (&self.cuda_decoder, &mut session.metal) {
            if let crate::gpu::cuda::whisper_decoder::DecodeStep::Ok(logits) =
                cdec.feed(metal.gen, metal.slot, &metal.tokens, tokens, false)
            {
                metal.tokens.extend_from_slice(tokens);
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
        #[cfg(all(feature = "gpu", target_vendor = "apple"))]
        if let (Some(mdec), Some(metal)) = (&self.metal_decoder, &mut session.metal) {
            if let crate::gpu::metal::whisper_decoder::DecodeStep::Ok(logits) =
                mdec.feed(metal.gen, metal.slot, &metal.tokens, tokens, true)
            {
                metal.tokens.extend_from_slice(tokens);
                session.position += tokens.len();
                return logits;
            }
            self.fallback_session_to_cpu(session);
        }
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let (Some(cdec), Some(metal)) = (&self.cuda_decoder, &mut session.metal) {
            if let crate::gpu::cuda::whisper_decoder::DecodeStep::Ok(logits) =
                cdec.feed(metal.gen, metal.slot, &metal.tokens, tokens, true)
            {
                metal.tokens.extend_from_slice(tokens);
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

    fn can_run_persistent_cpu(&self) -> bool {
        if std::env::var("TRIT_CPU_MEGA")
            .ok()
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
        {
            return false;
        }
        let c = &self.config;
        !self.decoder.is_empty()
            && c.d > 0
            && c.decoder_heads > 0
            && c.d.is_multiple_of(c.decoder_heads)
            && self.embed.supports_persistent_cpu()
            && self.decoder.iter().all(|l| {
                l.self_qkv.supports_persistent_cpu()
                    && l.self_out.supports_persistent_cpu()
                    && l.cross_q.supports_persistent_cpu()
                    && l.cross_out.supports_persistent_cpu()
                    && l.fc1.supports_persistent_cpu()
                    && l.fc2.supports_persistent_cpu()
            })
    }

    /// Persistent multi-layer CPU megakernel for Whisper beam decoding:
    /// runs ALL decoder layers, final LayerNorm, and the tied vocabulary
    /// projection inside ONE `team::persistent_run` with a reusable L2-resident
    /// workspace — eliminating ~80 `team::for_each` dispatches per token and
    /// fusing `LayerNorm -> quant`, `self_attn -> quant`, `fc1 -> exact GELU -> quant`,
    /// `self_out / cross_out / fc2 + residual`, and the final `51864 x d` LM head.
    fn step_beams_persistent(
        &self,
        sessions: &mut [Session],
        tokens: &[usize],
        cross: &[HeadMajor],
        ws: &mut WhisperCpuWorkspace,
    ) -> Buf {
        let mut logits = Buf::scratch(tokens.len() * self.config.vocab);
        let logits_ptr = team::SendPtr::new(&mut logits);
        self.step_beams_persistent_core(sessions, tokens, cross, ws, HeadOut::Logits(logits_ptr));
        logits
    }

    /// Persistent CPU beam-step megakernel with fused Phase 12 (`embed` +
    /// `log_sum_exp` + suppress-mask + `top-K`) across all workers in L1d tiles,
    /// eliminating the `m x vocab` logits buffer and the separate `BeamScores` pass.
    fn step_beams_persistent_offers(
        &self,
        sessions: &mut [Session],
        tokens: &[usize],
        cross: &[HeadMajor],
        ws: &mut WhisperCpuWorkspace,
        suppress: &[u8],
        offered: usize,
    ) -> Vec<Vec<(usize, f32)>> {
        let m = tokens.len();
        let threads = team::max_threads();
        let mut partials: Vec<Option<BeamOffersPartial>> = (0..threads).map(|_| None).collect();
        let partials_ptr = team::SendPtr::new(&mut partials);
        self.step_beams_persistent_core(
            sessions,
            tokens,
            cross,
            ws,
            HeadOut::Offers {
                suppress,
                offered,
                partials: partials_ptr,
            },
        );
        merge_beam_offers(partials, m, offered)
    }

    fn step_beams_persistent_core(
        &self,
        sessions: &mut [Session],
        tokens: &[usize],
        cross: &[HeadMajor],
        ws: &mut WhisperCpuWorkspace,
        head_out: HeadOut<'_>,
    ) {
        let c = &self.config;
        let (d, ffn, heads, m) = (c.d, c.decoder_ffn, c.decoder_heads, tokens.len());
        let hd = d / heads;
        let n_layers = self.decoder.len();
        ws.ensure(c, m);

        // Embed tokens + decoder positions into `ws.x[..m * d]`.
        for ((row, &token), session) in ws.x[..m * d]
            .chunks_exact_mut(d)
            .zip(tokens)
            .zip(sessions.iter())
        {
            let pos = session.position.min(c.max_tokens - 1);
            self.embed.row(token, row);
            for (a, b) in row
                .iter_mut()
                .zip(&self.decoder_positions[pos * d..(pos + 1) * d])
            {
                *a += b;
            }
        }

        // Pre-extend every beam's KV caches for every layer before entering
        // `persistent_run` so workers write directly without reallocating.
        ws.k_ptrs.clear();
        ws.v_ptrs.clear();
        ws.kv_write_off.clear();
        ws.kv_total_len.clear();
        for session in sessions.iter_mut() {
            for l in 0..n_layers {
                let old_len = session.keys[l].len();
                let new_len = old_len + d;
                session.keys[l].resize(new_len, 0.0);
                session.values[l].resize(new_len, 0.0);
                ws.k_ptrs.push(team::SendPtr::new(&mut session.keys[l]));
                ws.v_ptrs.push(team::SendPtr::new(&mut session.values[l]));
                ws.kv_write_off.push(old_len);
                ws.kv_total_len.push(new_len);
            }
        }

        let x_ptr = team::SendPtr::new(&mut ws.x);
        let normed_ptr = team::SendPtr::new(&mut ws.normed);
        let qkv_ptr = team::SendPtr::new(&mut ws.qkv);
        let att_ptr = team::SendPtr::new(&mut ws.att);
        let hidden_ptr = team::SendPtr::new(&mut ws.hidden);
        let (qv1, qs1, qm1) = ws.q_buf.raw_ptrs();
        let (qv2, qs2, qm2) = ws.q_buf2.raw_ptrs();
        let k_ptrs = &ws.k_ptrs;
        let v_ptrs = &ws.v_ptrs;
        let kv_write_off = &ws.kv_write_off;
        let kv_total_len = &ws.kv_total_len;

        const STRIP: usize = 16;

        team::persistent_run(|w| {
            let mut group_tile = std::mem::MaybeUninit::<[f32; STRIP * 128]>::uninit();
            let group_tile_ptr = group_tile.as_mut_ptr().cast::<f32>();

            // Phase 0: Layer 0 norm_self (+ fused quantize for self_qkv)
            {
                let spec0 = self.decoder[0].self_qkv.quant_spec();
                let rows = w.range(m);
                // SAFETY: `x` is read-only; each rank writes disjoint rows of `normed` & `q1`.
                unsafe {
                    for r in rows {
                        let xr = x_ptr.slice(r * d, d);
                        let nr = normed_ptr.slice_mut(r * d, d);
                        self.decoder[0].norm_self.apply_row(xr, nr);
                        if let Some(spec) = spec0 {
                            let groups = d / spec.group;
                            quantize_row_into(
                                spec,
                                nr,
                                qv1.slice_mut(r * d, d),
                                qs1.slice_mut(r * groups, groups),
                                qm1.slice_mut(r * groups, groups),
                            );
                        }
                    }
                }
            }
            if !w.barrier() {
                return;
            }

            for (l, layer) in self.decoder.iter().enumerate() {
                // Phase 1: self_qkv -> `qkv_ptr` (`m x 3d`)
                let sqkv_spec = layer.self_qkv.quant_spec();
                // SAFETY: `normed_ptr` and `q1` are read-only; each rank writes disjoint columns of `qkv_ptr`.
                unsafe {
                    let normed = normed_ptr.slice(0, m * d);
                    let q_opt = sqkv_spec.map(|s| {
                        let groups = d / s.group;
                        QuantRef {
                            m,
                            values: qv1.slice(0, m * d),
                            scales: qs1.slice(0, m * groups),
                            sums: qm1.slice(0, m * groups),
                        }
                    });
                    layer
                        .self_qkv
                        .forward_worker_into(normed, q_opt, m, qkv_ptr.as_mut_ptr(), w);
                }
                if !w.barrier() {
                    return;
                }

                // Phase 2a: Direct KV write into each beam's cache slot (disjoint per beam `b`).
                {
                    let rows = w.range(m);
                    // SAFETY: `qkv_ptr` is read-only; each rank writes disjoint beams' KV caches.
                    unsafe {
                        for b in rows {
                            let row = qkv_ptr.slice(b * 3 * d, 3 * d);
                            let idx = b * n_layers + l;
                            let off = kv_write_off[idx];
                            k_ptrs[idx]
                                .slice_mut(off, d)
                                .copy_from_slice(&row[d..2 * d]);
                            v_ptrs[idx].slice_mut(off, d).copy_from_slice(&row[2 * d..]);
                        }
                    }
                }
                if !w.barrier() {
                    return;
                }

                // Phase 2b: Self-attention (+ direct L1d group quant for self_out when aligned!)
                let so_spec = layer.self_out.quant_spec();
                let fused_self_quant = so_spec.filter(|s| {
                    s.group <= 128
                        && s.group.is_multiple_of(hd)
                        && heads.is_multiple_of(s.group / hd)
                });
                if let Some(spec) = fused_self_quant {
                    let hpg = spec.group / hd;
                    let n_groups = d / spec.group;
                    let jobs = w.range(m * n_groups);
                    let mut grp_buf = [0.0f32; 128];
                    // SAFETY: `qkv_ptr` and KV caches are read-only; each `(b, g_out)` writes disjoint `q1` slices.
                    unsafe {
                        let qkv_ro = qkv_ptr.slice(0, m * 3 * d);
                        for job in jobs {
                            let b = job / n_groups;
                            let g_out = job % n_groups;
                            let idx = b * n_layers + l;
                            let total = kv_total_len[idx];
                            let k_slice = k_ptrs[idx].slice(0, total);
                            let v_slice = v_ptrs[idx].slice(0, total);
                            let q_row = &qkv_ro[b * 3 * d..b * 3 * d + d];
                            for kh in 0..hpg {
                                let h = g_out * hpg + kh;
                                attention_step_kv_group(
                                    q_row,
                                    k_slice,
                                    v_slice,
                                    (heads, heads, hd),
                                    h,
                                    |_, head_out| {
                                        grp_buf[kh * hd..(kh + 1) * hd].copy_from_slice(head_out);
                                    },
                                );
                            }
                            let dst_v = qv1.slice_mut(b * d + g_out * spec.group, spec.group);
                            let (sc, sum) =
                                quantize_group_into(spec, &grp_buf[..spec.group], dst_v);
                            qs1.slice_mut(b * n_groups + g_out, 1)[0] = sc;
                            qm1.slice_mut(b * n_groups + g_out, 1)[0] = sum;
                        }
                    }
                    if !w.barrier() {
                        return;
                    }
                } else {
                    let jobs = w.range(m * heads);
                    // SAFETY: `qkv_ptr` and KV caches are read-only; each `(b, h)` writes disjoint `att_ptr` slices.
                    unsafe {
                        let qkv_ro = qkv_ptr.slice(0, m * 3 * d);
                        for job in jobs {
                            let b = job / heads;
                            let h = job % heads;
                            let idx = b * n_layers + l;
                            let total = kv_total_len[idx];
                            let k_slice = k_ptrs[idx].slice(0, total);
                            let v_slice = v_ptrs[idx].slice(0, total);
                            let q_row = &qkv_ro[b * 3 * d..b * 3 * d + d];
                            attention_step_kv_group(
                                q_row,
                                k_slice,
                                v_slice,
                                (heads, heads, hd),
                                h,
                                |_, head_out| {
                                    att_ptr
                                        .slice_mut(b * d + h * hd, hd)
                                        .copy_from_slice(head_out);
                                },
                            );
                        }
                    }
                    if !w.barrier() {
                        return;
                    }
                    if let Some(spec) = so_spec {
                        let groups = d / spec.group;
                        let rows = w.range(m);
                        // SAFETY: `att_ptr` is read-only; each rank writes disjoint rows of `q1`.
                        unsafe {
                            for r in rows {
                                quantize_row_into(
                                    spec,
                                    att_ptr.slice(r * d, d),
                                    qv1.slice_mut(r * d, d),
                                    qs1.slice_mut(r * groups, groups),
                                    qm1.slice_mut(r * groups, groups),
                                );
                            }
                        }
                        if !w.barrier() {
                            return;
                        }
                    }
                }

                // Phase 3: Fused self_out + residual (`x += self_out`)
                // SAFETY: `att_ptr` and `q1` are read-only; each rank updates disjoint columns of `x_ptr`.
                unsafe {
                    let att_ro = att_ptr.slice(0, m * d);
                    let q_opt = so_spec.map(|s| {
                        let groups = d / s.group;
                        QuantRef {
                            m,
                            values: qv1.slice(0, m * d),
                            scales: qs1.slice(0, m * groups),
                            sums: qm1.slice(0, m * groups),
                        }
                    });
                    layer.self_out.forward_worker_residual(
                        att_ro,
                        q_opt,
                        m,
                        1.0,
                        x_ptr.as_mut_ptr(),
                        w,
                    );
                }
                if !w.barrier() {
                    return;
                }

                // Phase 4: norm_cross (+ fused quantize for cross_q)
                let cq_spec = layer.cross_q.quant_spec();
                {
                    let rows = w.range(m);
                    // SAFETY: `x_ptr` is read-only; each rank writes disjoint rows of `normed_ptr` & `q1`.
                    unsafe {
                        for r in rows {
                            let xr = x_ptr.slice(r * d, d);
                            let nr = normed_ptr.slice_mut(r * d, d);
                            layer.norm_cross.apply_row(xr, nr);
                            if let Some(spec) = cq_spec {
                                let groups = d / spec.group;
                                quantize_row_into(
                                    spec,
                                    nr,
                                    qv1.slice_mut(r * d, d),
                                    qs1.slice_mut(r * groups, groups),
                                    qm1.slice_mut(r * groups, groups),
                                );
                            }
                        }
                    }
                }
                if !w.barrier() {
                    return;
                }

                // Phase 5: cross_q -> `qkv_ptr[0..m*d]`
                // SAFETY: `normed_ptr` and `q1` are read-only; each rank writes disjoint columns of `qkv_ptr`.
                unsafe {
                    let normed = normed_ptr.slice(0, m * d);
                    let q_opt = cq_spec.map(|s| {
                        let groups = d / s.group;
                        QuantRef {
                            m,
                            values: qv1.slice(0, m * d),
                            scales: qs1.slice(0, m * groups),
                            sums: qm1.slice(0, m * groups),
                        }
                    });
                    layer
                        .cross_q
                        .forward_worker_into(normed, q_opt, m, qkv_ptr.as_mut_ptr(), w);
                }
                if !w.barrier() {
                    return;
                }

                // Phase 6: Cross-attention over all beams -> `att_ptr` (+ optional quantize)
                let co_spec = layer.cross_out.quant_spec();
                {
                    let splits = w.count().div_ceil(heads).clamp(1, m);
                    let my_jobs = w.range(heads * splits);
                    // SAFETY: `qkv_ptr` is read-only; each `(h, row_chunk)` writes disjoint `att_ptr` slices.
                    unsafe {
                        let q_ro = qkv_ptr.slice(0, m * d);
                        for job in my_jobs {
                            let h = job / splits;
                            let s = job % splits;
                            let r0 = s * m / splits;
                            let r1 = (s + 1) * m / splits;
                            attention_with_head_rows(
                                (q_ro, d),
                                &cross[l],
                                r0..r1,
                                (d, heads),
                                h,
                                |r, head_out| {
                                    att_ptr
                                        .slice_mut(r * d + h * hd, hd)
                                        .copy_from_slice(head_out);
                                },
                            );
                        }
                    }
                }
                if !w.barrier() {
                    return;
                }
                if let Some(spec) = co_spec {
                    let groups = d / spec.group;
                    let rows = w.range(m);
                    // SAFETY: `att_ptr` is read-only; each rank writes disjoint rows of `q1`.
                    unsafe {
                        for r in rows {
                            quantize_row_into(
                                spec,
                                att_ptr.slice(r * d, d),
                                qv1.slice_mut(r * d, d),
                                qs1.slice_mut(r * groups, groups),
                                qm1.slice_mut(r * groups, groups),
                            );
                        }
                    }
                    if !w.barrier() {
                        return;
                    }
                }

                // Phase 7: Fused cross_out + residual (`x += cross_out`)
                // SAFETY: `att_ptr` and `q1` are read-only; each rank updates disjoint columns of `x_ptr`.
                unsafe {
                    let att_ro = att_ptr.slice(0, m * d);
                    let q_opt = co_spec.map(|s| {
                        let groups = d / s.group;
                        QuantRef {
                            m,
                            values: qv1.slice(0, m * d),
                            scales: qs1.slice(0, m * groups),
                            sums: qm1.slice(0, m * groups),
                        }
                    });
                    layer.cross_out.forward_worker_residual(
                        att_ro,
                        q_opt,
                        m,
                        1.0,
                        x_ptr.as_mut_ptr(),
                        w,
                    );
                }
                if !w.barrier() {
                    return;
                }

                // Phase 8: norm_ffn (+ fused quantize for fc1)
                let fc1_spec = layer.fc1.quant_spec();
                {
                    let rows = w.range(m);
                    // SAFETY: `x_ptr` is read-only; each rank writes disjoint rows of `normed_ptr` & `q1`.
                    unsafe {
                        for r in rows {
                            let xr = x_ptr.slice(r * d, d);
                            let nr = normed_ptr.slice_mut(r * d, d);
                            layer.norm_ffn.apply_row(xr, nr);
                            if let Some(spec) = fc1_spec {
                                let groups = d / spec.group;
                                quantize_row_into(
                                    spec,
                                    nr,
                                    qv1.slice_mut(r * d, d),
                                    qs1.slice_mut(r * groups, groups),
                                    qm1.slice_mut(r * groups, groups),
                                );
                            }
                        }
                    }
                }
                if !w.barrier() {
                    return;
                }

                // Phase 9: Fused fc1 -> exact GELU -> quant(fc2) in L1d tiles!
                let fc2_spec = layer.fc2.quant_spec();
                let fused_fc = match (layer.fc1.as_int8(), fc2_spec) {
                    (Some((fc1_i8, fc1_bias)), Some(s2))
                        if ffn.is_multiple_of(s2.group)
                            && s2.group.is_multiple_of(fc1_i8.unit_rows())
                            && s2.group <= 128 =>
                    {
                        Some((fc1_i8, fc1_bias, s2))
                    }
                    _ => None,
                };
                if let Some((fc1_i8, fc1_bias, s2)) = fused_fc {
                    let in_groups = d / fc1_spec.expect("int8 fc1 has spec").group;
                    let g_size = s2.group;
                    let total_groups = ffn / g_size;
                    let u = fc1_i8.unit_rows();
                    let upg = g_size / u;
                    let my_groups = w.range(total_groups);
                    // SAFETY: `q1` is read-only; each rank writes disjoint `g`-groups of `q2` via private `group_tile`.
                    unsafe {
                        let q_in = QuantRef {
                            m,
                            values: qv1.slice(0, m * d),
                            scales: qs1.slice(0, m * in_groups),
                            sums: qm1.slice(0, m * in_groups),
                        };
                        for g in my_groups {
                            let unit0 = g * upg;
                            let col0 = unit0 * u;
                            let mut f0 = 0;
                            while f0 < m {
                                let f1 = (f0 + STRIP).min(m);
                                let len = f1 - f0;
                                fc1_i8.forward_q_units_tiled(
                                    q_in,
                                    unit0..unit0 + upg,
                                    f0..f1,
                                    fc1_bias,
                                    group_tile_ptr,
                                    g_size,
                                    f0,
                                    col0,
                                );
                                let tile_slice =
                                    std::slice::from_raw_parts_mut(group_tile_ptr, len * g_size);
                                activation::gelu(tile_slice);
                                for local in 0..len {
                                    let r = f0 + local;
                                    let row = &tile_slice[local * g_size..(local + 1) * g_size];
                                    let dst_v = qv2.slice_mut(r * ffn + g * g_size, g_size);
                                    let (sc, sum) = quantize_group_into(s2, row, dst_v);
                                    qs2.slice_mut(r * total_groups + g, 1)[0] = sc;
                                    qm2.slice_mut(r * total_groups + g, 1)[0] = sum;
                                }
                                f0 = f1;
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }
                } else {
                    // SAFETY: `normed_ptr` and `q1` are read-only; each rank writes disjoint columns of `hidden_ptr`.
                    unsafe {
                        let normed = normed_ptr.slice(0, m * d);
                        let q_opt = fc1_spec.map(|s| {
                            let groups = d / s.group;
                            QuantRef {
                                m,
                                values: qv1.slice(0, m * d),
                                scales: qs1.slice(0, m * groups),
                                sums: qm1.slice(0, m * groups),
                            }
                        });
                        layer
                            .fc1
                            .forward_worker_into(normed, q_opt, m, hidden_ptr.as_mut_ptr(), w);
                    }
                    if !w.barrier() {
                        return;
                    }
                    {
                        let rows = w.range(m);
                        // SAFETY: each rank mutates disjoint rows of `hidden_ptr` and writes disjoint rows of `q2`.
                        unsafe {
                            for r in rows {
                                let hr = hidden_ptr.slice_mut(r * ffn, ffn);
                                activation::gelu(hr);
                                if let Some(s2) = fc2_spec {
                                    let groups = ffn / s2.group;
                                    quantize_row_into(
                                        s2,
                                        hr,
                                        qv2.slice_mut(r * ffn, ffn),
                                        qs2.slice_mut(r * groups, groups),
                                        qm2.slice_mut(r * groups, groups),
                                    );
                                }
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }
                }

                // Phase 10: Fused fc2 + residual (`x += fc2`)
                // SAFETY: `hidden_ptr` and `q2` are read-only; each rank updates disjoint columns of `x_ptr`.
                unsafe {
                    let hidden_ro = hidden_ptr.slice(0, m * ffn);
                    let q_opt = fc2_spec.map(|s| {
                        let groups = ffn / s.group;
                        QuantRef {
                            m,
                            values: qv2.slice(0, m * ffn),
                            scales: qs2.slice(0, m * groups),
                            sums: qm2.slice(0, m * groups),
                        }
                    });
                    layer.fc2.forward_worker_residual(
                        hidden_ro,
                        q_opt,
                        m,
                        1.0,
                        x_ptr.as_mut_ptr(),
                        w,
                    );
                }
                if !w.barrier() {
                    return;
                }

                // Phase 11: Fused next layer norm_self (+ quant) OR final decoder_norm (+ quant for embed)
                {
                    let next = self.decoder.get(l + 1);
                    let next_spec = match next {
                        Some(nl) => nl.self_qkv.quant_spec(),
                        None => self.embed.quant_spec(),
                    };
                    let rows = w.range(m);
                    // SAFETY: `x_ptr` is read-only; each rank writes disjoint rows of `normed_ptr` & `q1`.
                    unsafe {
                        for r in rows {
                            let xr = x_ptr.slice(r * d, d);
                            let nr = normed_ptr.slice_mut(r * d, d);
                            match next {
                                Some(nl) => nl.norm_self.apply_row(xr, nr),
                                None => self.decoder_norm.apply_row(xr, nr),
                            }
                            if let Some(spec) = next_spec {
                                let groups = d / spec.group;
                                quantize_row_into(
                                    spec,
                                    nr,
                                    qv1.slice_mut(r * d, d),
                                    qs1.slice_mut(r * groups, groups),
                                    qm1.slice_mut(r * groups, groups),
                                );
                            }
                        }
                    }
                }
                if !w.barrier() {
                    return;
                }
            }

            // Phase 12: Tied vocabulary projection (`m x vocab`) into `logits` or fused top-K offers
            match head_out {
                HeadOut::Logits(logits_ptr) => {
                    let embed_spec = self.embed.quant_spec();
                    // SAFETY: `normed_ptr` and `q1` are read-only; each rank writes disjoint columns of `logits_ptr`.
                    unsafe {
                        let normed = normed_ptr.slice(0, m * d);
                        let q_opt = embed_spec.map(|s| {
                            let groups = d / s.group;
                            QuantRef {
                                m,
                                values: qv1.slice(0, m * d),
                                scales: qs1.slice(0, m * groups),
                                sums: qm1.slice(0, m * groups),
                            }
                        });
                        self.embed.forward_worker_into(
                            normed,
                            q_opt,
                            m,
                            logits_ptr.as_mut_ptr(),
                            w,
                        );
                    }
                }
                HeadOut::Offers {
                    suppress,
                    offered,
                    partials,
                } => {
                    // SAFETY: `normed_ptr` is read-only after barrier; each rank writes its unique `partials` slot.
                    unsafe {
                        let normed = normed_ptr.slice(0, m * d);
                        let part = self
                            .embed
                            .beam_offers_worker(normed, m, suppress, offered, w);
                        partials.slice_mut(w.rank(), 1)[0] = part;
                    }
                }
            }
        });

        sessions.iter_mut().for_each(|s| s.position += 1);
    }
}

#[derive(Clone, Copy)]
enum HeadOut<'a> {
    Logits(team::SendPtr<f32>),
    Offers {
        suppress: &'a [u8],
        offered: usize,
        partials: team::SendPtr<Option<BeamOffersPartial>>,
    },
}

struct WhisperCpuWorkspace {
    x: Vec<f32>,
    normed: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    hidden: Vec<f32>,
    q_buf: Quantized,
    q_buf2: Quantized,
    k_ptrs: Vec<team::SendPtr<f32>>,
    v_ptrs: Vec<team::SendPtr<f32>>,
    kv_write_off: Vec<usize>,
    kv_total_len: Vec<usize>,
}

impl WhisperCpuWorkspace {
    fn new(c: &Config, m: usize) -> Self {
        let m = m.max(8);
        let max_g = c.d.div_ceil(32);
        let ffn_g = c.decoder_ffn.div_ceil(32);
        let kv_cap = m * c.decoder_layers;
        Self {
            x: vec![0.0; m * c.d],
            normed: vec![0.0; m * c.d],
            qkv: vec![0.0; m * 3 * c.d],
            att: vec![0.0; m * c.d],
            hidden: vec![0.0; m * c.decoder_ffn],
            q_buf: Quantized::workspace(m, c.d, max_g),
            q_buf2: Quantized::workspace(m, c.decoder_ffn, ffn_g),
            k_ptrs: Vec::with_capacity(kv_cap),
            v_ptrs: Vec::with_capacity(kv_cap),
            kv_write_off: Vec::with_capacity(kv_cap),
            kv_total_len: Vec::with_capacity(kv_cap),
        }
    }

    fn ensure(&mut self, c: &Config, m: usize) {
        if self.x.len() < m * c.d {
            self.x.resize(m * c.d, 0.0);
        }
        if self.normed.len() < m * c.d {
            self.normed.resize(m * c.d, 0.0);
        }
        if self.qkv.len() < m * 3 * c.d {
            self.qkv.resize(m * 3 * c.d, 0.0);
        }
        if self.att.len() < m * c.d {
            self.att.resize(m * c.d, 0.0);
        }
        if self.hidden.len() < m * c.decoder_ffn {
            self.hidden.resize(m * c.decoder_ffn, 0.0);
        }
        self.q_buf.ensure_capacity(m, c.d, c.d.div_ceil(32));
        self.q_buf2
            .ensure_capacity(m, c.decoder_ffn, c.decoder_ffn.div_ceil(32));
    }
}
