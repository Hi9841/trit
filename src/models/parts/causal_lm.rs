//! Decoder-only language models of the Llama plan (Hugging Face
//! `Qwen3ForCausalLM`, `LlamaForCausalLM`, `MistralForCausalLM`,
//! `GraniteForCausalLM`): RMS norms, grouped-query attention with rotary
//! positions (halves), and a SwiGLU MLP. Qwen3 adds per-head q and k norms;
//! Granite scales the embeddings, the attention scores, the residuals, and
//! the logits. Trit uses it for text models that work on a transcript, such
//! as Superwhisper S1-mini, and as the text decoder of the audio-LLM families.

use crate::config::Json;
use crate::cpu::{
    activation,
    buf::Buf,
    gemm::Dense,
    kernels::{quantize_group_into, quantize_row_into, QuantRef, Quantized},
    team,
    tensors::Tensors,
};
use crate::layers::{
    add_into, add_scaled_into, attention, attention_step_kv_group, attention_steps, linear,
    scale_all, stacked, RmsNorm, Rotary,
};
use crate::models::files::Files;
use crate::{Device, Precision};

struct Config {
    /// Per-head RMS norms on q and k (Qwen3).
    qk_norm: bool,
    /// Granite's multipliers: on the input embeddings, the attention scores
    /// (instead of `1 / sqrt(head_dim)`), each residual branch, and (as a
    /// divisor) the logits. 1 (and `None`) elsewhere.
    embedding_multiplier: f32,
    attention_multiplier: Option<f32>,
    residual_multiplier: f32,
    logits_scaling: f32,
    d: usize,
    ffn: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    eps: f32,
    rope_base: f32,
    tied: bool,
}

impl Config {
    /// The keys under `at` (`""`, or `thinker_config.text_config.` in Qwen3-ASR).
    fn parse(json: &Json, at: &str) -> Result<Self, String> {
        let key = |name: &str| format!("{at}{name}");
        let num = |name: &str| json.num(&key(name));
        let float = |name: &str| json.float(&key(name)).map(|v| v as f32);
        let heads = num("num_attention_heads")?;
        let kv_heads = num("num_key_value_heads")?;
        let qk_norm = match json.str(&key("model_type")) {
            Some("qwen3") => true,
            Some("llama" | "mistral" | "granite") => false,
            _ => {
                return Err(
                    "config.json does not describe a language model this engine runs".into(),
                )
            }
        };
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err("config.json: the query heads do not share the key heads evenly".into());
        }
        let d = num("hidden_size")?;
        Ok(Self {
            qk_norm,
            embedding_multiplier: float("embedding_multiplier").unwrap_or(1.0),
            attention_multiplier: float("attention_multiplier"),
            residual_multiplier: float("residual_multiplier").unwrap_or(1.0),
            logits_scaling: float("logits_scaling").unwrap_or(1.0),
            d,
            ffn: num("intermediate_size")?,
            layers: num("num_hidden_layers")?,
            heads,
            kv_heads,
            head_dim: num("head_dim").unwrap_or(d / heads),
            vocab: num("vocab_size")?,
            eps: json.float(&key("rms_norm_eps")).unwrap_or(1e-6) as f32,
            rope_base: json.float(&key("rope_theta")).unwrap_or(1_000_000.0) as f32,
            tied: json.flag(&key("tie_word_embeddings")).unwrap_or(false),
        })
    }
}

struct Layer {
    norm_attn: RmsNorm,
    /// q (heads), k and v (kv heads) stacked: one product.
    qkv: Dense,
    /// Qwen3's per-head norms on q and k.
    qk_norm: Option<(RmsNorm, RmsNorm)>,
    out: Dense,
    norm_mlp: RmsNorm,
    /// gate and up stacked: `2 * ffn` outputs.
    gate_up: Dense,
    down: Dense,
}

pub struct CausalLm {
    config: Config,
    layers: Vec<Layer>,
    norm: RmsNorm,
    embed: Dense,
    /// The output projection when it is not tied to `embed`.
    head: Option<Dense>,
    rotary: Rotary,
    /// Per layer, a scale on the normed input of the MLP (Voxtral Realtime's
    /// delay-conditioned `1 + ada(t)`); none elsewhere.
    ffn_scales: Option<Vec<Vec<f32>>>,
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    cuda: Option<crate::gpu::cuda::causal_lm::CudaCausalLm>,
}

pub struct TokenBudget {
    pub least: usize,
    pub per_second: usize,
}

impl TokenBudget {
    pub fn tokens(&self, samples: usize) -> usize {
        let seconds = samples / crate::SAMPLE_RATE as usize;
        self.least.max(seconds * self.per_second)
    }
}

pub struct Prefix {
    tokens: Vec<usize>,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    cuda: Option<crate::gpu::cuda::causal_lm::CudaPrefix>,
}

impl CausalLm {
    pub fn load(files: &Files, precision: Precision, device: Device) -> Result<Self, String> {
        let device = crate::active_device(device, false)?;
        let config = Json::parse(&files.read("config.json")?)?;
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        let use_cuda = device == Device::Gpu && crate::gpu::cuda::CudaGpu::get().is_ok();
        #[cfg(not(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        )))]
        let use_cuda = false;
        let load_device = if use_cuda { Device::Cpu } else { device };
        let t = files.tensors(precision, load_device)?;
        #[allow(unused_mut)]
        let mut lm = Self::from_tensors(&t, &config, ("", ""))?;
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if use_cuda && lm.cuda.is_none() {
            lm.try_attach_cuda();
        }
        Ok(lm)
    }

    /// `{prefix}model.{rest}`. `prefix` is `""`, `llm.`, `language_model.`, or
    /// `thinker.`. `lm_head` stays beside `model`, not under it.
    pub fn model_tensor(prefix: &str, rest: &str) -> String {
        format!("{prefix}model.{rest}")
    }

    /// The model whose config is under `config_at` and whose tensor names
    /// start with `prefix` (`thinker.` in Qwen3-ASR).
    pub fn from_tensors(
        t: &Tensors,
        json: &Json,
        (config_at, prefix): (&str, &str),
    ) -> Result<Self, String> {
        let c = Config::parse(json, config_at)?;
        let (d, hd) = (c.d, c.head_dim);
        let layers = team::map(c.layers, |i| -> Result<Layer, String> {
            let p = Self::model_tensor(prefix, &format!("layers.{i}"));
            let a = |n: &str| format!("{p}.self_attn.{n}");
            let m = |n: &str| format!("{p}.mlp.{n}");
            Ok(Layer {
                norm_attn: RmsNorm::load(t, &format!("{p}.input_layernorm"), d, c.eps)?,
                qkv: Dense::load(
                    t,
                    &[
                        (&a("q_proj"), c.heads * hd),
                        (&a("k_proj"), c.kv_heads * hd),
                        (&a("v_proj"), c.kv_heads * hd),
                    ],
                    d,
                )?,
                qk_norm: match c.qk_norm {
                    true => Some((
                        RmsNorm::load(t, &a("q_norm"), hd, c.eps)?,
                        RmsNorm::load(t, &a("k_norm"), hd, c.eps)?,
                    )),
                    false => None,
                },
                out: linear(t, &a("o_proj"), d, c.heads * hd)?,
                norm_mlp: RmsNorm::load(t, &format!("{p}.post_attention_layernorm"), d, c.eps)?,
                gate_up: stacked(t, &[&m("gate_proj"), &m("up_proj")], c.ffn, d)?,
                down: linear(t, &m("down_proj"), d, c.ffn)?,
            })
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
        let head_name = format!("{prefix}lm_head.weight");
        let head = if c.tied || !t.has(&head_name) {
            None
        } else {
            Some(Dense::table(t, &head_name, c.vocab, d)?)
        };
        #[allow(unused_mut)]
        let mut lm = Self {
            layers,
            norm: RmsNorm::load(t, &Self::model_tensor(prefix, "norm"), d, c.eps)?,
            embed: Dense::table(
                t,
                &Self::model_tensor(prefix, "embed_tokens.weight"),
                c.vocab,
                d,
            )?,
            head,
            rotary: Rotary::halves(hd, c.rope_base),
            ffn_scales: None,
            #[cfg(all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            cuda: None,
            config: c,
        };
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if t.device() == Device::Gpu {
            lm.try_attach_cuda();
        }
        Ok(lm)
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    fn try_attach_cuda(&mut self) {
        use crate::gpu::cuda::causal_lm::{ClmCfg, ClmLayerUpload, CudaCausalLm};
        if self.ffn_scales.is_some() || self.rotary.is_interleaved() {
            return;
        }
        let Some(embed) = self.embed.clm_mat_upload() else {
            return;
        };
        let head = match &self.head {
            Some(h) => {
                let Some(w) = h.clm_mat_upload() else {
                    return;
                };
                Some(w)
            }
            None => None,
        };
        let mut uploads = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (Some(qkv), Some(out), Some(gate_up), Some(down)) = (
                layer.qkv.clm_mat_upload(),
                layer.out.clm_mat_upload(),
                layer.gate_up.clm_mat_upload(),
                layer.down.clm_mat_upload(),
            ) else {
                return;
            };
            let (q_norm_w, k_norm_w) = match &layer.qk_norm {
                Some((qn, kn)) => (Some(qn.weight()), Some(kn.weight())),
                None => (None, None),
            };
            uploads.push(ClmLayerUpload {
                norm_attn_w: layer.norm_attn.weight(),
                norm_mlp_w: layer.norm_mlp.weight(),
                q_norm_w,
                k_norm_w,
                qkv,
                out,
                gate_up,
                down,
            });
        }
        let c = &self.config;
        let q_scale = c
            .attention_multiplier
            .map_or(1.0, |multiplier| multiplier * (c.head_dim as f32).sqrt());
        let cfg = ClmCfg {
            n_layers: c.layers,
            d: c.d,
            ffn: c.ffn,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            vocab: c.vocab,
            norm_eps: c.eps,
            emb_mult: c.embedding_multiplier,
            q_scale,
            res_mult: c.residual_multiplier,
            logits_inv_scale: 1.0 / c.logits_scaling,
            has_qk_norm: c.qk_norm,
        };
        match CudaCausalLm::build(
            cfg,
            self.rotary.inv_freq(),
            embed,
            head,
            self.norm.weight(),
            uploads,
        ) {
            Ok(cuda) => self.cuda = Some(cuda),
            Err(error) => crate::gpu::log_fallback(&error),
        }
    }

    /// Runs a prompt start that many calls share (a system prompt) once; a
    /// `generate` whose prompt begins with it starts from its caches.
    pub fn prefix(&self, tokens: &[usize]) -> Prefix {
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let Some(cuda) = &self.cuda {
            if let Some(cuda_prefix) = crate::gpu::try_run(|| cuda.build_prefix(tokens)) {
                return Prefix {
                    tokens: tokens.to_vec(),
                    keys: Vec::new(),
                    values: Vec::new(),
                    cuda: Some(cuda_prefix),
                };
            }
        }
        let c = &self.config;
        let kv = c.kv_heads * c.head_dim;
        let mut keys = vec![Vec::with_capacity(tokens.len() * kv); c.layers];
        let mut values = vec![Vec::with_capacity(tokens.len() * kv); c.layers];
        if !tokens.is_empty() {
            let _ = self.hidden(self.embed(tokens), 0, (&mut keys, &mut values), true);
        }
        Prefix {
            tokens: tokens.to_vec(),
            keys,
            values,
            #[cfg(all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            cuda: None,
        }
    }

    /// Greedy decoding with prompt-lookup speculative decoding over `lookup`,
    /// using precomputed normalized keys `lookup_norm` and `norm_of` so casing
    /// and leading-space changes still draft verbatim continuations from `lookup`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_normalized_lookup(
        &self,
        prompt: &[usize],
        prefix: Option<&Prefix>,
        max_new: usize,
        stop: &[usize],
        lookup: &[usize],
        lookup_norm: &[u64],
        norm_of: impl Fn(usize) -> u64,
    ) -> Vec<usize> {
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        if let Some(cuda) = &self.cuda {
            if let Some(out) = crate::gpu::try_run(|| {
                self.generate_cuda_lookup(
                    cuda,
                    prompt,
                    prefix,
                    max_new,
                    stop,
                    lookup,
                    lookup_norm,
                    &norm_of,
                )
            }) {
                return out;
            }
        }
        let c = &self.config;
        let kv = c.kv_heads * c.head_dim;
        let capacity = (prompt.len() + max_new + MAX_DRAFT) * kv;
        let cache = |from: Option<&Vec<f32>>| {
            let mut cache = Vec::with_capacity(capacity);
            cache.extend_from_slice(from.map_or(&[][..], Vec::as_slice));
            cache
        };
        let prefix = prefix.filter(|p| {
            p.keys.len() == c.layers
                && prompt.len() > p.tokens.len()
                && prompt.starts_with(&p.tokens)
        });
        let done = prefix.map_or(0, |p| p.tokens.len());
        let mut keys: Vec<Vec<f32>> = (0..c.layers)
            .map(|l| cache(prefix.map(|p| &p.keys[l])))
            .collect();
        let mut values: Vec<Vec<f32>> = (0..c.layers)
            .map(|l| cache(prefix.map(|p| &p.values[l])))
            .collect();
        let mut ws = self.can_run_persistent_cpu().then(|| CpuWorkspace::new(c));
        let first = if let Some(ws) = ws.as_mut() {
            self.step_persistent_tokens(&prompt[done..], done, (&mut keys, &mut values), false, ws)
                [0]
        } else {
            self.forward_argmax(&prompt[done..], done, &mut keys, &mut values)
        };
        if lookup.is_empty() {
            self.greedy_from_first_with_ws(
                first,
                prompt.len(),
                (&mut keys, &mut values),
                max_new,
                stop,
                ws,
            )
        } else {
            self.greedy_lookup_from_first(
                first,
                prompt.len(),
                (&mut keys, &mut values),
                max_new,
                stop,
                lookup,
                lookup_norm,
                norm_of,
                ws,
            )
        }
    }

    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    #[allow(clippy::too_many_arguments)]
    fn generate_cuda_lookup(
        &self,
        cuda: &crate::gpu::cuda::causal_lm::CudaCausalLm,
        prompt: &[usize],
        prefix: Option<&Prefix>,
        max_new: usize,
        stop: &[usize],
        lookup: &[usize],
        lookup_norm: &[u64],
        norm_of: &impl Fn(usize) -> u64,
    ) -> Result<Vec<usize>, String> {
        let mut out = Vec::new();
        if max_new == 0 {
            return Ok(out);
        }
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }
        let matching = prefix.filter(|p| {
            p.cuda.is_some() && prompt.len() > p.tokens.len() && prompt.starts_with(&p.tokens)
        });
        let done = matching.map_or(0, |p| p.tokens.len());
        let cuda_prefix = matching.and_then(|p| p.cuda.as_ref());

        const GPU_MAX_DRAFT: usize = crate::gpu::cuda::causal_lm::CLM_MAX_M - 1;
        let mut session = cuda.begin_session(prompt.len() + max_new + GPU_MAX_DRAFT + 1)?;
        let first = session.prefill_and_first(&prompt[done..], done, cuda_prefix)?;
        if stop.contains(&first) {
            return Ok(out);
        }
        let mut pos = prompt.len();
        if lookup.is_empty() {
            out.push(first);
            let mut last = first;
            let mut pred = Vec::with_capacity(1);
            while out.len() < max_new {
                session.step_argmax_all(&[last], pos, &mut pred)?;
                let next = pred[0];
                if stop.contains(&next) {
                    break;
                }
                out.push(next);
                last = next;
                pos += 1;
            }
            return Ok(out);
        }

        let use_norm = !lookup_norm.is_empty() && lookup_norm.len() == lookup.len();
        let mut out_norm = if use_norm {
            Vec::with_capacity(max_new)
        } else {
            Vec::new()
        };
        let push_out = |out: &mut Vec<usize>, out_norm: &mut Vec<u64>, token: usize| {
            out.push(token);
            if use_norm {
                out_norm.push(norm_of(token));
            }
        };
        push_out(&mut out, &mut out_norm, first);
        let mut last = first;
        let mut batch = Vec::with_capacity(1 + GPU_MAX_DRAFT);
        let mut preds = Vec::with_capacity(1 + GPU_MAX_DRAFT);
        let mut cursor = 0usize;
        while out.len() < max_new {
            let remaining = max_new - out.len();
            let draft_cap = GPU_MAX_DRAFT.min(remaining.saturating_sub(1));
            batch.clear();
            batch.push(last);
            let draft_start = draft_from_lookup(
                &out,
                &out_norm,
                lookup,
                lookup_norm,
                cursor,
                draft_cap,
                stop,
            )
            .map(|(start, len)| {
                batch.extend_from_slice(&lookup[start..start + len]);
                start
            });
            let draft_len = batch.len() - 1;
            session.step_argmax_all(&batch, pos, &mut preds)?;
            if draft_len == 0 {
                let next = preds[0];
                if stop.contains(&next) {
                    break;
                }
                push_out(&mut out, &mut out_norm, next);
                last = next;
                pos += 1;
                continue;
            }
            let mut accepted = 0usize;
            let mut next_token = None;
            for i in 0..draft_len {
                let predicted = preds[i];
                if predicted == batch[i + 1] {
                    push_out(&mut out, &mut out_norm, predicted);
                    accepted += 1;
                    if out.len() == max_new {
                        return Ok(out);
                    }
                } else {
                    next_token = Some(predicted);
                    break;
                }
            }
            if let Some(start) = draft_start {
                cursor = start + accepted;
            }
            if let Some(predicted) = next_token {
                if stop.contains(&predicted) {
                    break;
                }
                push_out(&mut out, &mut out_norm, predicted);
                last = predicted;
                pos += 1 + accepted;
            } else {
                let bonus = preds[draft_len];
                if stop.contains(&bonus) {
                    break;
                }
                push_out(&mut out, &mut out_norm, bonus);
                last = bonus;
                pos += 1 + draft_len;
            }
        }
        Ok(out)
    }

    /// Greedy tokens after a prompt given as embeddings (`rows x width`,
    /// some rows from another model, such as audio frames), until a `stop`
    /// token or `max_new` tokens.
    pub fn generate_rows(&self, rows: Buf, max_new: usize, stop: &[usize]) -> Vec<usize> {
        let c = &self.config;
        let length = rows.len() / c.d;
        let capacity = (length + max_new) * c.kv_heads * c.head_dim;
        let mut keys = vec![Vec::with_capacity(capacity); c.layers];
        let mut values = vec![Vec::with_capacity(capacity); c.layers];
        let first = self.forward_rows_argmax(rows, 0, &mut keys, &mut values);
        self.greedy_from_first(first, length, (&mut keys, &mut values), max_new, stop)
    }

    /// `generate_rows` after the prompt `head`, the rows `audio`, and the
    /// prompt `tail`.
    pub fn answer(
        &self,
        head: &[usize],
        audio: &[f32],
        tail: &[usize],
        max_new: usize,
        stop: &[usize],
    ) -> Vec<usize> {
        let d = self.config.d;
        let audio_start = head.len() * d;
        let tail_start = audio_start + audio.len();
        let mut rows = Buf::scratch(tail_start + tail.len() * d);
        rows[..audio_start].copy_from_slice(&self.embed(head));
        rows[audio_start..tail_start].copy_from_slice(audio);
        rows[tail_start..].copy_from_slice(&self.embed(tail));
        self.generate_rows(rows, max_new, stop)
    }

    fn greedy_from_first(
        &self,
        token: usize,
        position: usize,
        caches: (&mut [Vec<f32>], &mut [Vec<f32>]),
        max_new: usize,
        stop: &[usize],
    ) -> Vec<usize> {
        let ws = self
            .can_run_persistent_cpu()
            .then(|| CpuWorkspace::new(&self.config));
        self.greedy_from_first_with_ws(token, position, caches, max_new, stop, ws)
    }

    fn greedy_from_first_with_ws(
        &self,
        mut token: usize,
        position: usize,
        (keys, values): (&mut [Vec<f32>], &mut [Vec<f32>]),
        max_new: usize,
        stop: &[usize],
        mut ws: Option<CpuWorkspace>,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        while out.len() < max_new {
            if stop.contains(&token) {
                break;
            }
            out.push(token);
            if out.len() == max_new {
                break;
            }
            let pos = position + out.len() - 1;
            token = if let Some(ws) = ws.as_mut() {
                self.step_persistent_tokens(&[token], pos, (keys, values), false, ws)[0]
            } else {
                self.forward_argmax(&[token], pos, keys, values)
            };
        }
        out
    }

    /// Greedy decoding with prompt-lookup drafting from `lookup`. Each step
    /// drafts up to `MAX_DRAFT` tokens matching the generated suffix in `lookup`
    /// and verifies `[last_token, draft...]` in one causal pass.
    #[allow(clippy::too_many_arguments)]
    fn greedy_lookup_from_first(
        &self,
        first: usize,
        mut pos: usize,
        (keys, values): (&mut [Vec<f32>], &mut [Vec<f32>]),
        max_new: usize,
        stop: &[usize],
        lookup: &[usize],
        lookup_norm: &[u64],
        norm_of: impl Fn(usize) -> u64,
        mut ws: Option<CpuWorkspace>,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        if max_new == 0 {
            return out;
        }
        let use_norm = !lookup_norm.is_empty() && lookup_norm.len() == lookup.len();
        let mut out_norm = if use_norm {
            Vec::with_capacity(max_new)
        } else {
            Vec::new()
        };
        let push_out = |out: &mut Vec<usize>, out_norm: &mut Vec<u64>, token: usize| {
            out.push(token);
            if use_norm {
                out_norm.push(norm_of(token));
            }
        };
        if stop.contains(&first) {
            return out;
        }
        push_out(&mut out, &mut out_norm, first);
        let mut last = first;
        let c = &self.config;
        let kv = c.kv_heads * c.head_dim;
        let mut batch = Vec::with_capacity(1 + MAX_DRAFT);
        let mut cursor = 0usize;
        while out.len() < max_new {
            let remaining = max_new - out.len();
            // Leaving 1 token for the bonus row avoids evaluating a dead extra row
            // when `remaining <= MAX_DRAFT` (and skips `forward_all` when `remaining == 1`).
            let draft_cap = MAX_DRAFT.min(remaining.saturating_sub(1));
            batch.clear();
            batch.push(last);
            let draft_start = draft_from_lookup(
                &out,
                &out_norm,
                lookup,
                lookup_norm,
                cursor,
                draft_cap,
                stop,
            )
            .map(|(start, len)| {
                batch.extend_from_slice(&lookup[start..start + len]);
                start
            });
            let draft_len = batch.len() - 1;
            if draft_len == 0 {
                let next = if let Some(ws) = ws.as_mut() {
                    self.step_persistent_tokens(&batch, pos, (keys, values), false, ws)[0]
                } else {
                    self.forward_argmax(&batch, pos, keys, values)
                };
                if stop.contains(&next) {
                    break;
                }
                push_out(&mut out, &mut out_norm, next);
                last = next;
                pos += 1;
                continue;
            }
            let preds = if let Some(ws) = ws.as_mut() {
                self.step_persistent_tokens(&batch, pos, (keys, values), true, ws)
            } else {
                self.forward_all_argmax(&batch, pos, keys, values)
            };
            let mut accepted = 0usize;
            let mut next_token = None;
            for i in 0..draft_len {
                let predicted = preds[i];
                if predicted == batch[i + 1] {
                    push_out(&mut out, &mut out_norm, predicted);
                    accepted += 1;
                    if out.len() == max_new {
                        return out;
                    }
                } else {
                    next_token = Some(predicted);
                    break;
                }
            }
            if let Some(start) = draft_start {
                cursor = start + accepted;
            }
            if let Some(predicted) = next_token {
                let keep = (pos + 1 + accepted) * kv;
                for cache in keys.iter_mut().chain(values.iter_mut()) {
                    cache.truncate(keep);
                }
                if stop.contains(&predicted) {
                    break;
                }
                push_out(&mut out, &mut out_norm, predicted);
                last = predicted;
                pos += 1 + accepted;
            } else {
                // All draft tokens accepted: also take the bonus token from the final row.
                let bonus = preds[draft_len];
                if stop.contains(&bonus) {
                    break;
                }
                push_out(&mut out, &mut out_norm, bonus);
                last = bonus;
                pos += 1 + draft_len;
            }
        }
        out
    }

    /// Sets a scale on the normed MLP input of each layer, `layers x width`.
    pub fn set_ffn_scales(&mut self, scales: Vec<Vec<f32>>) {
        self.ffn_scales = Some(scales);
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        {
            self.cuda = None;
        }
    }

    pub fn layers(&self) -> usize {
        self.config.layers
    }

    /// Greedy tokens with audio added to every input (Voxtral Realtime): the
    /// prompt's embeddings plus `audio` rows `0..prompt.len()`, then each new
    /// token's embedding plus the next row, until a `stop` token or the rows
    /// end. `audio` is `rows x width`.
    pub fn generate_additive(&self, prompt: &[usize], audio: &[f32], stop: &[usize]) -> Vec<usize> {
        let c = &self.config;
        let d = c.d;
        let rows = audio.len() / d;
        let n = prompt.len();
        if n == 0 || rows < n {
            return Vec::new();
        }
        let capacity = (rows + 1) * c.kv_heads * c.head_dim;
        let mut keys = vec![Vec::with_capacity(capacity); c.layers];
        let mut values = vec![Vec::with_capacity(capacity); c.layers];
        let mut x = self.embed(prompt);
        add_into(&mut x, &audio[..n * d]);
        let mut token = self.forward_rows_argmax(x, 0, &mut keys, &mut values);
        let mut out = Vec::new();
        for position in n..rows {
            if stop.contains(&token) {
                return out;
            }
            out.push(token);
            let mut x = self.embed(&[token]);
            add_into(&mut x, &audio[position * d..(position + 1) * d]);
            token = self.forward_rows_argmax(x, position, &mut keys, &mut values);
        }
        if !stop.contains(&token) {
            out.push(token);
        }
        out
    }

    pub fn width(&self) -> usize {
        self.config.d
    }

    /// The embeddings of `tokens`, one row each.
    pub fn embed(&self, tokens: &[usize]) -> Buf {
        let d = self.config.d;
        let mut x = Buf::scratch(tokens.len() * d);
        for (row, &token) in x.chunks_exact_mut(d).zip(tokens) {
            self.embed.row(token, row);
        }
        x
    }

    /// Runs `tokens` at positions `first..`, extends the caches, and returns
    /// the argmax token after the last row without allocating a full vocab buffer.
    fn forward_argmax(
        &self,
        tokens: &[usize],
        first: usize,
        keys: &mut [Vec<f32>],
        values: &mut [Vec<f32>],
    ) -> usize {
        if !tokens.is_empty() && self.can_run_persistent_cpu() {
            let mut ws = CpuWorkspace::new(&self.config);
            return self.step_persistent_tokens(tokens, first, (keys, values), false, &mut ws)[0];
        }
        self.forward_rows_argmax(self.embed(tokens), first, keys, values)
    }

    /// `forward_argmax` returning the argmax token for every row (`tokens.len()`).
    fn forward_all_argmax(
        &self,
        tokens: &[usize],
        first: usize,
        keys: &mut [Vec<f32>],
        values: &mut [Vec<f32>],
    ) -> Vec<usize> {
        let c = &self.config;
        let m = tokens.len();
        let x = self.hidden(self.embed(tokens), first, (keys, values), true);
        let normed = self.norm.apply(&x);
        drop(x);
        self.head
            .as_ref()
            .unwrap_or(&self.embed)
            .forward_argmax_all(&normed, m, 1.0 / c.logits_scaling)
    }

    /// `forward_argmax` from embeddings, `rows x width`.
    fn forward_rows_argmax(
        &self,
        x: Buf,
        first: usize,
        keys: &mut [Vec<f32>],
        values: &mut [Vec<f32>],
    ) -> usize {
        let c = &self.config;
        let d = c.d;
        let m = x.len() / d;
        let x = self.hidden(x, first, (keys, values), true);
        let last = self.norm.apply(&x[(m - 1) * d..]);
        self.head
            .as_ref()
            .unwrap_or(&self.embed)
            .forward_argmax_all(&last, 1, 1.0 / c.logits_scaling)[0]
    }

    /// The best token of each row from `from` on after one pass over all
    /// `rows` with no causal mask (Granite Speech NAR's editor).
    pub fn bidirectional_tokens(&self, rows: Buf, from: usize) -> Vec<usize> {
        let c = &self.config;
        let d = c.d;
        let m = rows.len() / d;
        let mut keys = vec![Vec::with_capacity(m * c.kv_heads * c.head_dim); c.layers];
        let mut values = vec![Vec::with_capacity(m * c.kv_heads * c.head_dim); c.layers];
        let x = self.hidden(rows, 0, (&mut keys, &mut values), false);
        let normed = self.norm.apply(&x[from * d..]);
        self.head
            .as_ref()
            .unwrap_or(&self.embed)
            .forward_argmax_all(&normed, m - from, 1.0)
    }

    fn can_run_persistent_cpu(&self) -> bool {
        if std::env::var("TRIT_CPU_MEGA")
            .ok()
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
        {
            return false;
        }
        let head = self.head.as_ref().unwrap_or(&self.embed);
        head.supports_persistent_argmax()
            && self.layers.iter().all(|l| {
                l.qkv.supports_persistent_cpu()
                    && l.out.supports_persistent_cpu()
                    && l.gate_up.supports_persistent_cpu()
                    && l.down.supports_persistent_cpu()
            })
    }

    /// Persistent multi-layer CPU megakernel: runs ALL transformer layers,
    /// final RMSNorm, and fused 152K-vocab LM-head argmax inside ONE
    /// `team::persistent_run` session with a reusable workspace, fusing
    /// `RMSNorm -> quant`, `Q/K norm + RoPE + KV write`, `GQA Attn -> quant`,
    /// `O + residual`, `gate_up + SiLU * up -> quant` (L1d tiles), `down + residual`,
    /// and `LM head -> argmax` (zero 10.9 MiB logits allocation).
    fn step_persistent_tokens(
        &self,
        tokens: &[usize],
        first: usize,
        (keys, values): (&mut [Vec<f32>], &mut [Vec<f32>]),
        all_rows: bool,
        ws: &mut CpuWorkspace,
    ) -> Vec<usize> {
        let c = &self.config;
        let m = tokens.len();
        if m == 0 {
            return Vec::new();
        }
        let (d, ffn, hd) = (c.d, c.ffn, c.head_dim);
        let (qd, kv) = (c.heads * hd, c.kv_heads * hd);
        let qkv_stride = qd + 2 * kv;
        let head_m = if all_rows { m } else { 1 };
        let head = self.head.as_ref().unwrap_or(&self.embed);
        let head_q_spec = head.prepare_for_persistent_argmax(head_m);
        let inv_scale = 1.0 / c.logits_scaling;
        let q_scale = c
            .attention_multiplier
            .map_or(1.0, |multiplier| multiplier * (hd as f32).sqrt());

        ws.ensure(c, m);
        // Embed tokens into `ws.x` and apply optional Granite embedding multiplier.
        for (row, &tok) in ws.x[..m * d].chunks_exact_mut(d).zip(tokens) {
            self.embed.row(tok, row);
        }
        if c.embedding_multiplier != 1.0 {
            let mult = c.embedding_multiplier;
            for v in &mut ws.x[..m * d] {
                *v *= mult;
            }
        }

        // Pre-extend every layer's KV cache before entering the persistent session
        // so workers write directly into `[first .. first + m]` with no reallocation.
        let new_len = (first + m) * kv;
        let mut k_ptrs = Vec::with_capacity(c.layers);
        let mut v_ptrs = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            debug_assert_eq!(keys[l].len(), first * kv);
            debug_assert_eq!(values[l].len(), first * kv);
            keys[l].resize(new_len, 0.0);
            values[l].resize(new_len, 0.0);
            k_ptrs.push(team::SendPtr::new(&mut keys[l]));
            v_ptrs.push(team::SendPtr::new(&mut values[l]));
        }

        let mut partials: Vec<Option<(Vec<f32>, Vec<usize>)>> =
            (0..team::max_threads()).map(|_| None).collect();
        let partials_ptr = team::SendPtr::new(&mut partials);
        let x_ptr = team::SendPtr::new(&mut ws.x);
        let normed_ptr = team::SendPtr::new(&mut ws.normed);
        let qkv_ptr = team::SendPtr::new(&mut ws.qkv);
        let att_ptr = team::SendPtr::new(&mut ws.att);
        let wide_ptr = team::SendPtr::new(&mut ws.wide);
        let hidden_ptr = team::SendPtr::new(&mut ws.hidden);
        let (qv1, qs1, qm1) = ws.q_buf.raw_ptrs();
        let (qv2, qs2, qm2) = ws.q_buf2.raw_ptrs();
        let (qvh, qsh, qmh) = ws.q_head1.raw_ptrs();
        let max_k = d.max(qd).max(ffn);
        let max_g = max_k.div_ceil(32);
        let head_g = d.div_ceil(32);

        team::persistent_run(|w| {
            for (l, layer) in self.layers.iter().enumerate() {
                // Phase 1: Attention RMSNorm (+ fused Quantize for Int8 QKV)
                let qkv_spec = layer.qkv.quant_spec();
                {
                    let rows = w.range(m);
                    // SAFETY: `x_ptr` is read-only; each rank writes disjoint rows of `normed` & `q1`.
                    unsafe {
                        for r in rows {
                            let xr = x_ptr.slice(r * d, d);
                            let nr = normed_ptr.slice_mut(r * d, d);
                            layer.norm_attn.apply_row(xr, nr);
                            if let Some(spec) = qkv_spec {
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

                // Phase 2: QKV projection -> `qkv_ptr`
                // SAFETY: `normed_ptr` and `q1` are read-only; each rank writes disjoint columns of `qkv_ptr`.
                unsafe {
                    let normed = normed_ptr.slice(0, m * d);
                    let q_opt = qkv_spec.map(|_| QuantRef {
                        m,
                        values: qv1.slice(0, m * max_k),
                        scales: qs1.slice(0, m * max_g),
                        sums: qm1.slice(0, m * max_g),
                    });
                    layer
                        .qkv
                        .forward_worker_into(normed, q_opt, m, qkv_ptr.as_mut_ptr(), w);
                }
                if !w.barrier() {
                    return;
                }

                // Phase 3: Fused Q/K RMSNorm + Split-Half RoPE + q_scale + Direct KV Cache Write
                {
                    let rows = w.range(m);
                    // SAFETY: each rank mutates disjoint rows of `qkv_ptr` and disjoint slots of `k_ptrs[l]`/`v_ptrs[l]`.
                    unsafe {
                        for r in rows {
                            let row = qkv_ptr.slice_mut(r * qkv_stride, qkv_stride);
                            if let Some((q_norm, k_norm)) = &layer.qk_norm {
                                q_norm.apply_in_place(&mut row[..qd]);
                                k_norm.apply_in_place(&mut row[qd..qd + kv]);
                            }
                            let (q_slice, rest) = row.split_at_mut(qd);
                            let (k_slice, v_slice) = rest.split_at_mut(kv);
                            self.rotary.apply_qk_row(
                                q_slice,
                                k_slice,
                                c.heads,
                                c.kv_heads,
                                hd,
                                first + r,
                            );
                            if q_scale != 1.0 {
                                for v in q_slice.iter_mut() {
                                    *v *= q_scale;
                                }
                            }
                            k_ptrs[l]
                                .slice_mut((first + r) * kv, kv)
                                .copy_from_slice(k_slice);
                            v_ptrs[l]
                                .slice_mut((first + r) * kv, kv)
                                .copy_from_slice(v_slice);
                        }
                    }
                }
                if !w.barrier() {
                    return;
                }

                // Phase 4: GQA Causal Attention (+ direct L1d head quantization for Int8 O-proj!)
                let o_spec = layer.out.quant_spec();
                let direct_o_quant = o_spec.filter(|s| hd.is_multiple_of(s.group));
                {
                    let jobs = w.range(m * c.kv_heads);
                    // SAFETY: `qkv_ptr` and KV caches are read-only; each `(b, g)` writes disjoint head slices.
                    unsafe {
                        let qkv_ro = qkv_ptr.slice(0, m * qkv_stride);
                        for job in jobs {
                            let b = job / c.kv_heads;
                            let g = job % c.kv_heads;
                            let n_kv = (first + b + 1) * kv;
                            let k_slice = k_ptrs[l].slice(0, n_kv);
                            let v_slice = v_ptrs[l].slice(0, n_kv);
                            let q_row = &qkv_ro[b * qkv_stride..b * qkv_stride + qd];
                            attention_step_kv_group(
                                q_row,
                                k_slice,
                                v_slice,
                                (c.heads, c.kv_heads, hd),
                                g,
                                |h, head_out| {
                                    if let Some(spec) = direct_o_quant {
                                        let gph = hd / spec.group;
                                        let total_g = qd / spec.group;
                                        quantize_row_into(
                                            spec,
                                            head_out,
                                            qv1.slice_mut(b * qd + h * hd, hd),
                                            qs1.slice_mut(b * total_g + h * gph, gph),
                                            qm1.slice_mut(b * total_g + h * gph, gph),
                                        );
                                    } else {
                                        att_ptr
                                            .slice_mut(b * qd + h * hd, hd)
                                            .copy_from_slice(head_out);
                                    }
                                },
                            );
                        }
                    }
                }
                if !w.barrier() {
                    return;
                }
                if let (Some(spec), None) = (o_spec, direct_o_quant) {
                    let rows = w.range(m);
                    // SAFETY: `att_ptr` is read-only; each rank writes disjoint rows of `q1`.
                    unsafe {
                        let groups = qd / spec.group;
                        for r in rows {
                            let ar = att_ptr.slice(r * qd, qd);
                            quantize_row_into(
                                spec,
                                ar,
                                qv1.slice_mut(r * qd, qd),
                                qs1.slice_mut(r * groups, groups),
                                qm1.slice_mut(r * groups, groups),
                            );
                        }
                    }
                    if !w.barrier() {
                        return;
                    }
                }

                // Phase 5: O-proj + Fused Residual Add (`x += res_mult * y`, zero intermediate!)
                // SAFETY: `att_ptr` and `q1` are read-only; each rank updates disjoint columns of `x_ptr`.
                unsafe {
                    let att_ro = att_ptr.slice(0, m * qd);
                    let q_opt = o_spec.map(|_| QuantRef {
                        m,
                        values: qv1.slice(0, m * max_k),
                        scales: qs1.slice(0, m * max_g),
                        sums: qm1.slice(0, m * max_g),
                    });
                    layer.out.forward_worker_residual(
                        att_ro,
                        q_opt,
                        m,
                        c.residual_multiplier,
                        x_ptr.as_mut_ptr(),
                        w,
                    );
                }
                if !w.barrier() {
                    return;
                }

                // Phase 6: MLP RMSNorm (+ optional ffn_scales + fused Quantize for Int8 gate_up)
                let gu_spec = layer.gate_up.quant_spec();
                {
                    let rows = w.range(m);
                    let ffn_scale = self.ffn_scales.as_ref().map(|s| s[l].as_slice());
                    // SAFETY: `x_ptr` is read-only; each rank writes disjoint rows of `normed_ptr` & `q1`.
                    unsafe {
                        for r in rows {
                            let xr = x_ptr.slice(r * d, d);
                            let nr = normed_ptr.slice_mut(r * d, d);
                            layer.norm_mlp.apply_row(xr, nr);
                            if let Some(scale) = ffn_scale {
                                for (v, &s) in nr.iter_mut().zip(scale) {
                                    *v *= s;
                                }
                            }
                            if let Some(spec) = gu_spec {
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

                // Phase 7: Fused gate_up + SiLU * up (+ direct L1d Quantize for Int8 down!)
                let down_spec = layer.down.quant_spec();
                let fused_int8_mlp = match (layer.gate_up.as_int8(), down_spec) {
                    (Some((gu_i8, gu_bias)), Some(ds))
                        if ffn.is_multiple_of(ds.group)
                            && ds.group.is_multiple_of(gu_i8.unit_rows())
                            && ds.group <= 128 =>
                    {
                        Some((gu_i8, gu_bias, ds))
                    }
                    _ => None,
                };
                if let Some((gu_i8, gu_bias, ds)) = fused_int8_mlp {
                    let g_size = ds.group;
                    let total_groups = ffn / g_size;
                    let u = gu_i8.unit_rows();
                    let upg = g_size / u;
                    let up_unit_off = ffn / u;
                    let n_workers = w.count();
                    if m == 1 && !total_groups.is_multiple_of(n_workers) {
                        // Balance across all `ffn / u` output units (e.g. 96 / 16 = 6 each
                        // instead of 24 / 16 = 2 vs 1), storing only `1 * ffn` in L1d/L2.
                        let my_units = w.range(up_unit_off);
                        let mut g_u = [0.0f32; 32];
                        let mut u_u = [0.0f32; 32];
                        // SAFETY: `q1` is read-only; each rank writes disjoint `u`-wide slices of `hidden_ptr`.
                        unsafe {
                            let q_in = QuantRef {
                                m: 1,
                                values: qv1.slice(0, max_k),
                                scales: qs1.slice(0, max_g),
                                sums: qm1.slice(0, max_g),
                            };
                            for unit in my_units {
                                gu_i8.forward_q_unit_tile(q_in, unit, 0..1, gu_bias, &mut g_u);
                                gu_i8.forward_q_unit_tile(
                                    q_in,
                                    up_unit_off + unit,
                                    0..1,
                                    gu_bias,
                                    &mut u_u,
                                );
                                activation::silu(&mut g_u[..u]);
                                for j in 0..u {
                                    g_u[j] *= u_u[j];
                                }
                                hidden_ptr.slice_mut(unit * u, u).copy_from_slice(&g_u[..u]);
                            }
                        }
                        if !w.barrier() {
                            return;
                        }
                        let my_groups = w.range(total_groups);
                        // SAFETY: `hidden_ptr` is read-only; each rank writes disjoint `g`-groups of `q2`.
                        unsafe {
                            for g in my_groups {
                                let hr = hidden_ptr.slice(g * g_size, g_size);
                                let dst_v = qv2.slice_mut(g * g_size, g_size);
                                let (sc, sum) = quantize_group_into(ds, hr, dst_v);
                                qs2.slice_mut(g, 1)[0] = sc;
                                qm2.slice_mut(g, 1)[0] = sum;
                            }
                        }
                    } else {
                        const STRIP: usize = 18;
                        let can_split = if cfg!(target_arch = "aarch64") {
                            m >= 4
                        } else {
                            m >= 2
                        };
                        let r_splits = if can_split
                            && !total_groups.is_multiple_of(n_workers)
                            && total_groups < 2 * n_workers
                        {
                            2
                        } else {
                            1
                        };
                        let mid = if cfg!(target_arch = "aarch64") {
                            (m / 2) & !1
                        } else {
                            m / 2
                        };
                        let my_jobs = w.range(total_groups * r_splits);
                        let mut gate_g = [0.0f32; STRIP * 128];
                        let mut up_g = [0.0f32; STRIP * 128];
                        let mut u_tile = [0.0f32; STRIP * 32];
                        // SAFETY: `q1` is read-only; each `(g, rs)` job writes disjoint `(r, g)` entries of `q2`.
                        unsafe {
                            let q_in = QuantRef {
                                m,
                                values: qv1.slice(0, m * max_k),
                                scales: qs1.slice(0, m * max_g),
                                sums: qm1.slice(0, m * max_g),
                            };
                            for job in my_jobs {
                                let g = job / r_splits;
                                let rs = job % r_splits;
                                let (r_start, r_end) = if r_splits == 1 {
                                    (0, m)
                                } else if rs == 0 {
                                    (0, mid)
                                } else {
                                    (mid, m)
                                };
                                let unit0 = g * upg;
                                let mut f0 = r_start;
                                while f0 < r_end {
                                    let f1 = (f0 + STRIP).min(r_end);
                                    let len = f1 - f0;
                                    for ku in 0..upg {
                                        gu_i8.forward_q_unit_tile(
                                            q_in,
                                            unit0 + ku,
                                            f0..f1,
                                            gu_bias,
                                            &mut u_tile,
                                        );
                                        for local in 0..len {
                                            gate_g[local * g_size + ku * u..][..u].copy_from_slice(
                                                &u_tile[local * u..(local + 1) * u],
                                            );
                                        }
                                        gu_i8.forward_q_unit_tile(
                                            q_in,
                                            up_unit_off + unit0 + ku,
                                            f0..f1,
                                            gu_bias,
                                            &mut u_tile,
                                        );
                                        for local in 0..len {
                                            up_g[local * g_size + ku * u..][..u].copy_from_slice(
                                                &u_tile[local * u..(local + 1) * u],
                                            );
                                        }
                                    }
                                    for local in 0..len {
                                        let r = f0 + local;
                                        let gr = &mut gate_g[local * g_size..(local + 1) * g_size];
                                        activation::silu(gr);
                                        for (a, &b) in gr
                                            .iter_mut()
                                            .zip(&up_g[local * g_size..(local + 1) * g_size])
                                        {
                                            *a *= b;
                                        }
                                        let dst_v = qv2.slice_mut(r * ffn + g * g_size, g_size);
                                        let (sc, sum) = quantize_group_into(ds, gr, dst_v);
                                        qs2.slice_mut(r * total_groups + g, 1)[0] = sc;
                                        qm2.slice_mut(r * total_groups + g, 1)[0] = sum;
                                    }
                                    f0 = f1;
                                }
                            }
                        }
                    }
                    if !w.barrier() {
                        return;
                    }
                    // Phase 8 (fused Int8 down + residual reading q2 directly!)
                    // SAFETY: `q2` is read-only; each rank updates disjoint columns of `x_ptr`.
                    unsafe {
                        let hidden_ro = hidden_ptr.slice(0, m * ffn);
                        let q2_ref = QuantRef {
                            m,
                            values: qv2.slice(0, m * max_k),
                            scales: qs2.slice(0, m * max_g),
                            sums: qm2.slice(0, m * max_g),
                        };
                        layer.down.forward_worker_residual(
                            hidden_ro,
                            Some(q2_ref),
                            m,
                            c.residual_multiplier,
                            x_ptr.as_mut_ptr(),
                            w,
                        );
                    }
                    if !w.barrier() {
                        return;
                    }
                } else {
                    // SAFETY: `normed_ptr` and `q1` are read-only; each rank writes disjoint columns of `wide_ptr`.
                    unsafe {
                        let normed = normed_ptr.slice(0, m * d);
                        let q_opt = gu_spec.map(|_| QuantRef {
                            m,
                            values: qv1.slice(0, m * max_k),
                            scales: qs1.slice(0, m * max_g),
                            sums: qm1.slice(0, m * max_g),
                        });
                        layer.gate_up.forward_worker_into(
                            normed,
                            q_opt,
                            m,
                            wide_ptr.as_mut_ptr(),
                            w,
                        );
                    }
                    if !w.barrier() {
                        return;
                    }
                    {
                        let rows = w.range(m);
                        // SAFETY: `wide_ptr` is read-only; each rank writes disjoint rows of `hidden_ptr` & `q2`.
                        unsafe {
                            for r in rows {
                                let wide_row = wide_ptr.slice(r * 2 * ffn, 2 * ffn);
                                let h = hidden_ptr.slice_mut(r * ffn, ffn);
                                h.copy_from_slice(&wide_row[..ffn]);
                                activation::silu(h);
                                for (a, &b) in h.iter_mut().zip(&wide_row[ffn..]) {
                                    *a *= b;
                                }
                                if let Some(ds) = down_spec {
                                    let groups = ffn / ds.group;
                                    quantize_row_into(
                                        ds,
                                        h,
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
                    // SAFETY: `hidden_ptr` and `q2` are read-only; each rank updates disjoint columns of `x_ptr`.
                    unsafe {
                        let hidden_ro = hidden_ptr.slice(0, m * ffn);
                        let q_opt = down_spec.map(|_| QuantRef {
                            m,
                            values: qv2.slice(0, m * max_k),
                            scales: qs2.slice(0, m * max_g),
                            sums: qm2.slice(0, m * max_g),
                        });
                        layer.down.forward_worker_residual(
                            hidden_ro,
                            q_opt,
                            m,
                            c.residual_multiplier,
                            x_ptr.as_mut_ptr(),
                            w,
                        );
                    }
                    if !w.barrier() {
                        return;
                    }
                }
            }

            // Phase 9: Final RMSNorm (+ optional Quantize for LM Head)
            if all_rows {
                let rows = w.range(m);
                // SAFETY: `x_ptr` is read-only; each rank writes disjoint rows of `normed_ptr` & `q1`.
                unsafe {
                    for r in rows {
                        let xr = x_ptr.slice(r * d, d);
                        let nr = normed_ptr.slice_mut(r * d, d);
                        self.norm.apply_row(xr, nr);
                        if let Some(spec) = head_q_spec {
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
            } else if w.rank() == 0 {
                // SAFETY: only rank 0 writes row 0 of `normed_ptr` & `q_head1` before the barrier.
                unsafe {
                    let xr = x_ptr.slice((m - 1) * d, d);
                    let nr = normed_ptr.slice_mut(0, d);
                    self.norm.apply_row(xr, nr);
                    if let Some(spec) = head_q_spec {
                        let groups = d / spec.group;
                        quantize_row_into(
                            spec,
                            nr,
                            qvh.slice_mut(0, d),
                            qsh.slice_mut(0, groups),
                            qmh.slice_mut(0, groups),
                        );
                    }
                }
            }
            if !w.barrier() {
                return;
            }

            // Phase 10: Fused LM Head + Argmax directly inside the persistent session!
            // SAFETY: `normed_ptr` and `q1`/`q_head1` are read-only after the barrier.
            let best = unsafe {
                let normed = normed_ptr.slice(0, head_m * d);
                let q_opt = head_q_spec.map(|_| {
                    if all_rows {
                        QuantRef {
                            m,
                            values: qv1.slice(0, m * max_k),
                            scales: qs1.slice(0, m * max_g),
                            sums: qm1.slice(0, m * max_g),
                        }
                    } else {
                        QuantRef {
                            m: 1,
                            values: qvh.slice(0, d),
                            scales: qsh.slice(0, head_g),
                            sums: qmh.slice(0, head_g),
                        }
                    }
                });
                head.argmax_worker(normed, q_opt, head_m, inv_scale, w)
            };
            if let Some(best) = best {
                // SAFETY: each rank owns its unique slot in `partials`.
                unsafe { partials_ptr.slice_mut(w.rank(), 1)[0] = Some(best) };
            }
        });

        crate::cpu::fgemm::merge_argmax_rows(partials, head_m)
    }

    /// The hidden states after every layer, before the final norm.
    fn hidden(
        &self,
        mut x: Buf,
        first: usize,
        (keys, values): (&mut [Vec<f32>], &mut [Vec<f32>]),
        causal: bool,
    ) -> Buf {
        let c = &self.config;
        let (d, hd, m) = (c.d, c.head_dim, x.len() / c.d);
        let (qd, kv) = (c.heads * hd, c.kv_heads * hd);
        scale_all(&mut x, c.embedding_multiplier);
        // `attention` divides by sqrt(head_dim); Granite's multiplier replaces that.
        let q_scale = c
            .attention_multiplier
            .map_or(1.0, |multiplier| multiplier * (hd as f32).sqrt());
        for (l, layer) in self.layers.iter().enumerate() {
            let normed = layer.norm_attn.apply(&x);
            let mut qkv = layer.qkv.forward(&normed, m);
            if let Some((q_norm, k_norm)) = &layer.qk_norm {
                team::chunks_mut(&mut qkv, qd + 2 * kv, |_, row| {
                    q_norm.apply_in_place(&mut row[..qd]);
                    k_norm.apply_in_place(&mut row[qd..qd + kv]);
                });
            }
            self.rotary
                .apply(&mut qkv, (m, qd + 2 * kv), (c.heads, hd), first);
            self.rotary
                .apply(&mut qkv[qd..], (m, qd + 2 * kv), (c.kv_heads, hd), first);
            if q_scale != 1.0 {
                team::chunks_mut(&mut qkv, qd + 2 * kv, |_, row| {
                    row[..qd].iter_mut().for_each(|v| *v *= q_scale)
                });
            }
            for row in qkv.chunks_exact(qd + 2 * kv) {
                keys[l].extend_from_slice(&row[qd..qd + kv]);
                values[l].extend_from_slice(&row[qd + kv..]);
            }
            let seen = first + m;
            let att = if causal && m <= 1 + MAX_DRAFT {
                let mut out = Buf::scratch(m * qd);
                attention_steps(
                    (&qkv, qd + 2 * kv),
                    |s| {
                        let n = (first + s + 1) * kv;
                        (&keys[l][..n], &values[l][..n])
                    },
                    m,
                    (qd, c.heads, c.kv_heads),
                    &mut out,
                );
                out
            } else {
                attention(
                    (&qkv, qd + 2 * kv),
                    (&keys[l], kv),
                    (&values[l], kv),
                    (m, seen),
                    (qd, c.heads, c.kv_heads),
                    causal,
                )
            };
            add_scaled_into(&mut x, &layer.out.forward(&att, m), c.residual_multiplier);
            let mut normed = layer.norm_mlp.apply(&x);
            if let Some(scales) = &self.ffn_scales {
                let scale = &scales[l];
                team::chunks_mut(&mut normed, d, |_, row| {
                    row.iter_mut().zip(scale).for_each(|(v, s)| *v *= s)
                });
            }
            let wide = layer.gate_up.forward(&normed, m);
            let mut hidden = Buf::scratch(m * c.ffn);
            team::chunks_mut(&mut hidden, c.ffn, |r, h| {
                let row = &wide[r * 2 * c.ffn..(r + 1) * 2 * c.ffn];
                h.copy_from_slice(&row[..c.ffn]);
                activation::silu(h);
                for (h, up) in h.iter_mut().zip(&row[c.ffn..]) {
                    *h *= up;
                }
            });
            add_scaled_into(
                &mut x,
                &layer.down.forward(&hidden, m),
                c.residual_multiplier,
            );
        }
        x
    }
}

/// Reusable CPU workspace allocated once per decode session for `step_persistent_tokens`.
struct CpuWorkspace {
    x: Vec<f32>,
    normed: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    wide: Vec<f32>,
    hidden: Vec<f32>,
    q_buf: Quantized,
    q_buf2: Quantized,
    q_head1: Quantized,
}

impl CpuWorkspace {
    fn new(c: &Config) -> Self {
        let max_m = 1 + MAX_DRAFT;
        let qd = c.heads * c.head_dim;
        let kv = c.kv_heads * c.head_dim;
        let max_k = c.d.max(qd).max(c.ffn);
        let max_groups = max_k.div_ceil(32);
        Self {
            x: vec![0.0; max_m * c.d],
            normed: vec![0.0; max_m * c.d],
            qkv: vec![0.0; max_m * (qd + 2 * kv)],
            att: vec![0.0; max_m * qd],
            wide: vec![0.0; max_m * 2 * c.ffn],
            hidden: vec![0.0; max_m * c.ffn],
            q_buf: Quantized::workspace(max_m, max_k, max_groups),
            q_buf2: Quantized::workspace(max_m, max_k, max_groups),
            q_head1: Quantized::workspace(1, c.d, c.d.div_ceil(32)),
        }
    }

    fn ensure(&mut self, c: &Config, m: usize) {
        let qd = c.heads * c.head_dim;
        let kv = c.kv_heads * c.head_dim;
        let max_k = c.d.max(qd).max(c.ffn);
        let max_groups = max_k.div_ceil(32);
        if self.x.len() < m * c.d {
            self.x.resize(m * c.d, 0.0);
        }
        if self.normed.len() < m * c.d {
            self.normed.resize(m * c.d, 0.0);
        }
        if self.qkv.len() < m * (qd + 2 * kv) {
            self.qkv.resize(m * (qd + 2 * kv), 0.0);
        }
        if self.att.len() < m * qd {
            self.att.resize(m * qd, 0.0);
        }
        if self.wide.len() < m * 2 * c.ffn {
            self.wide.resize(m * 2 * c.ffn, 0.0);
        }
        if self.hidden.len() < m * c.ffn {
            self.hidden.resize(m * c.ffn, 0.0);
        }
        self.q_buf.ensure_capacity(m, max_k, max_groups);
        self.q_buf2.ensure_capacity(m, max_k, max_groups);
        self.q_head1.ensure_capacity(1, c.d, c.d.div_ceil(32));
    }
}

/// Maximum tokens drafted per speculative step (batch size up to `1 + MAX_DRAFT`,
/// aligned with 3 AVX-512 `F = 6` tiles).
const MAX_DRAFT: usize = 17;

/// Searches `haystack` for `needle` starting from `cursor.saturating_sub(n)`.
/// When `local_only` is true, searches only `[start_from .. (cursor + 8).min(limit))`
/// to resume right at the current speaker cursor without jumping to earlier phrases.
fn find_match_in_lookup<T: PartialEq>(
    haystack: &[T],
    needle: &[T],
    cursor: usize,
    local_only: bool,
) -> Option<usize> {
    let n = needle.len();
    let limit = haystack.len() - n;
    let start_from = cursor.saturating_sub(n).min(limit);
    if local_only {
        let end = cursor.saturating_add(8).min(limit);
        (start_from..end).find(|&i| &haystack[i..i + n] == needle)
    } else {
        (start_from..limit)
            .chain(0..start_from)
            .find(|&i| &haystack[i..i + n] == needle)
    }
}

/// Finds the longest suffix of `generated` (up to 3 tokens) inside `lookup`,
/// preferring matches at or after `cursor`. Falls back to non-zero normalized
/// keys (`generated_norm` / `lookup_norm`) and, when `generated.len() >= 2`,
/// skipping one trailing unmatched token within a tight window around `cursor`.
/// Returns `(start, len)` of the continuation up to `cap` non-stop tokens.
fn draft_from_lookup(
    generated: &[usize],
    generated_norm: &[u64],
    lookup: &[usize],
    lookup_norm: &[u64],
    cursor: usize,
    cap: usize,
    stop: &[usize],
) -> Option<(usize, usize)> {
    if generated.is_empty() || lookup.len() < 2 || cap == 0 {
        return None;
    }
    let has_norm = !lookup_norm.is_empty()
        && lookup_norm.len() == lookup.len()
        && generated_norm.len() == generated.len();
    let continuation = |at: usize, n: usize| -> Option<(usize, usize)> {
        let cont = at + n;
        let mut len = 0;
        while len < cap && cont + len < lookup.len() && !stop.contains(&lookup[cont + len]) {
            len += 1;
        }
        (len > 0).then_some((cont, len))
    };
    let match_suffix =
        |ids: &[usize], norm: &[u64], local_only: bool| -> (Option<(usize, usize)>, bool) {
            let mut saw_stop = false;
            let max_n = ids.len().min(3).min(lookup.len() - 1);
            for n in (1..=max_n).rev() {
                let needle = &ids[ids.len() - n..];
                if let Some(at) = find_match_in_lookup(lookup, needle, cursor, local_only) {
                    if let Some(draft) = continuation(at, n) {
                        return (Some(draft), false);
                    }
                    saw_stop = true;
                }
            }
            if has_norm {
                for n in (1..=max_n).rev() {
                    let needle = &norm[norm.len() - n..];
                    if !needle.iter().all(|&k| k != 0) {
                        continue;
                    }
                    if let Some(at) = find_match_in_lookup(lookup_norm, needle, cursor, local_only)
                    {
                        if let Some(draft) = continuation(at, n) {
                            return (Some(draft), false);
                        }
                        saw_stop = true;
                    }
                }
            }
            (None, saw_stop)
        };

    let (found, hit_stop) = match_suffix(generated, generated_norm, false);
    if let Some(draft) = found {
        return Some(draft);
    }
    if hit_stop {
        return None;
    }
    if generated.len() >= 2 {
        let end = generated.len() - 1;
        let norm_prefix = if has_norm {
            &generated_norm[..end]
        } else {
            &[]
        };
        if let (Some(draft), _) = match_suffix(&generated[..end], norm_prefix, true) {
            return Some(draft);
        }
    }
    // When the first output token only changed casing from `lookup[0]`
    // (e.g. "send" -> "Send"), draft the continuation right after `lookup[0]`.
    if generated.len() == 1 && lookup.len() >= 2 {
        return continuation(0, 1);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::draft_from_lookup;

    #[test]
    fn exact_suffix_match_prefers_longest_suffix() {
        let lookup = [9, 2, 3, 4, 5, 6, 7, 1, 2, 30];
        let generated = [1, 2, 3, 4];
        assert_eq!(
            draft_from_lookup(&generated, &[], &lookup, &[], 0, 5, &[]),
            Some((4, 5))
        );
    }

    #[test]
    fn forward_cursor_preference_selects_match_at_or_after_cursor() {
        let lookup = [10, 20, 30, 31, 10, 20, 40, 41];
        let generated = [10, 20];
        assert_eq!(
            draft_from_lookup(&generated, &[], &lookup, &[], 4, 4, &[]),
            Some((6, 2))
        );
        // Wraps around when no occurrence remains at or after `cursor`.
        assert_eq!(
            draft_from_lookup(&generated, &[], &lookup, &[], 7, 4, &[]),
            Some((2, 4))
        );
    }

    #[test]
    fn normalized_case_change_match_bridges_token_ids() {
        let lookup = [1, 2, 3, 4, 5];
        let lookup_norm = [101, 102, 103, 104, 105];
        let generated = [11, 12];
        let generated_norm = [101, 102];
        assert_eq!(
            draft_from_lookup(
                &generated,
                &generated_norm,
                &lookup,
                &lookup_norm,
                0,
                3,
                &[]
            ),
            Some((2, 3))
        );
    }

    #[test]
    fn skip_one_trailing_inserted_punctuation_resumes_near_cursor() {
        let lookup = [10, 20, 30, 40, 50, 60];
        let lookup_norm = [110, 120, 130, 140, 150, 160];
        // Trailing `999` (e.g. inserted `,`, normalized key `0`) misses exact & normalized
        // matching, then skips `999` and matches `[10, 20]` near `cursor = 2`.
        let generated = [10, 20, 999];
        let generated_norm = [110, 120, 0];
        assert_eq!(
            draft_from_lookup(
                &generated,
                &generated_norm,
                &lookup,
                &lookup_norm,
                2,
                3,
                &[]
            ),
            Some((2, 3))
        );

        // Also works when the token before inserted punctuation changed case.
        let generated_cased = [10, 220, 999];
        assert_eq!(
            draft_from_lookup(
                &generated_cased,
                &generated_norm,
                &lookup,
                &lookup_norm,
                2,
                3,
                &[]
            ),
            Some((2, 3))
        );
    }

    #[test]
    fn skip_one_outside_local_window_returns_none() {
        // Stale earlier match before `cursor.saturating_sub(n)` must not trigger a jump.
        let lookup = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let generated = [10, 20, 999];
        assert_eq!(
            draft_from_lookup(&generated, &[], &lookup, &[], 10, 4, &[]),
            None
        );

        // Match strictly past `(cursor + 8).min(limit)` must also return `None`.
        let lookup_far = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
        let generated_far = [12, 999];
        assert_eq!(
            draft_from_lookup(&generated_far, &[], &lookup_far, &[], 1, 4, &[]),
            None
        );
    }

    #[test]
    fn stop_token_truncates_continuation() {
        let lookup = [10, 20, 30, 40, 99, 50];
        let generated = [10, 20];
        assert_eq!(
            draft_from_lookup(&generated, &[], &lookup, &[], 0, 10, &[99]),
            Some((2, 2))
        );
        // Match whose immediate continuation token is a stop token yields `None`.
        let lookup_immediate_stop = [10, 20, 99, 30];
        assert_eq!(
            draft_from_lookup(&generated, &[], &lookup_immediate_stop, &[], 0, 10, &[99]),
            None
        );
    }
}
