//! Whisper: OpenAI Whisper (tiny to large-v3, turbo), Distil-Whisper, and
//! other `WhisperForConditionalGeneration` checkpoints on Hugging Face.
//! Greedy decoding without timestamps, as one dictation take needs.

pub mod model;

use crate::audio::whisper_mel::{WhisperMel, WINDOW_SAMPLES};
use crate::config::Json;
use crate::cpu::buf::Buf;
use crate::layers::argmax;
use crate::models::files::Files;
use crate::models::parts::dictionary::MAX_TERM_CHARS;
use crate::models::{speech_windows_of, Family};
use crate::text::bpe::Bpe;
use crate::{BiasWeights, Device, Options, Precision, Segment, Task};
use parking_lot::RwLock;
use std::sync::OnceLock;

/// OpenAI Whisper's rule for a window of silence or noise: when the model
/// gives `<|nospeech|>` more than this probability after the start token...
const NO_SPEECH_PROBABILITY: f32 = 0.6;
/// ...and the text it writes averages less than this log probability per
/// token, the text is a guess ("you", "Thank you.") and is dropped.
const LOW_LOG_PROBABILITY: f32 = -1.0;

pub struct Whisper {
    model: model::Whisper,
    mel: WhisperMel,
    bpe: Bpe,
    tokens: Tokens,
    /// The dictionary as a previous-text prompt (`<|startofprev|>` and the
    /// terms), as OpenAI's `initial_prompt`; empty without one.
    previous: RwLock<Vec<usize>>,
}

/// Special tokens and decoding rules from `generation_config.json`.
struct Tokens {
    sot: usize,
    eos: usize,
    transcribe: Option<usize>,
    translate: Option<usize>,
    start_of_previous: Option<usize>,
    no_timestamps: usize,
    /// `<|nospeech|>` (`<|nocaptions|>` in older tokenizers).
    no_speech: Option<usize>,
    /// `(code, token)` per language; empty for English-only models.
    languages: Vec<(String, usize)>,
    suppress: Vec<usize>,
    begin_suppress: Vec<usize>,
}

impl Whisper {
    /// Tokens until end of text, the token limit, or a loop: greedy (or
    /// `beam` beams) at temperature 0, else sampled with a fixed seed, so a
    /// result repeats.
    fn generate(
        &self,
        session: &mut model::Session,
        mut logits: Buf,
        temperature: f32,
        beam: usize,
    ) -> Decoded {
        let t = &self.tokens;
        let limit = self.model.config.max_tokens;
        if beam > 1 && temperature == 0.0 {
            let best = if BEAM_RULES == crate::models::parts::beam::Rules::Transformers {
                if let Some(best) = self.model.beam_search_cuda(
                    session,
                    &logits,
                    beam,
                    limit.saturating_sub(session.position),
                    t.eos,
                    |l| self.mask(l, true),
                ) {
                    best
                } else {
                    crate::models::parts::beam::search_fused(
                        (beam, BEAM_RULES),
                        (session.clone(), logits),
                        (limit.saturating_sub(session.position), t.eos),
                        |logits, tokens| self.mask(logits, tokens.is_empty()),
                        |sessions, tokens, offered| {
                            self.model
                                .step_beams_fused(sessions, tokens, offered, true)
                        },
                    )
                }
            } else {
                crate::models::parts::beam::search_fused(
                    (beam, BEAM_RULES),
                    (session.clone(), logits),
                    (limit.saturating_sub(session.position), t.eos),
                    |logits, tokens| self.mask(logits, tokens.is_empty()),
                    |sessions, tokens, offered| {
                        self.model
                            .step_beams_fused(sessions, tokens, offered, false)
                    },
                )
            };
            let text = self.bpe.decode(&best.tokens);
            return Decoded {
                compression: compression_ratio(&text),
                log_probability: best.log_probability,
                text,
            };
        }
        let mut ids = Vec::new();
        let mut total = 0.0f32;
        let mut random = Random(SEED);
        while session.position < limit {
            self.mask(&mut logits, ids.is_empty());
            let next = if temperature > 0.0 {
                random.sample(&logits, temperature)
            } else {
                argmax(&logits)
            };
            total += log_softmax(&logits, next);
            if next == t.eos {
                break;
            }
            ids.push(next);
            if let Some(keep) = looping(&ids) {
                ids.truncate(keep);
                break;
            }
            logits = self.model.step(session, next);
        }
        let count = (ids.len() + 1) as f32;
        let text = self.bpe.decode(&ids);
        Decoded {
            compression: compression_ratio(&text),
            log_probability: total / count,
            text,
        }
    }
}

impl Family for Whisper {
    fn load(
        files: &Files,
        config: &Json,
        precision: Precision,
        device: Device,
    ) -> Result<Self, String> {
        let config = model::Config::parse(config)?;
        let mel = WhisperMel::new(config.mels);
        let tensors = files.tensors(precision, device)?;
        let model = model::Whisper::load(&tensors, config)?;
        drop(tensors);
        let bpe = Bpe::parse(&files.read("tokenizer.json")?)?;
        let generation = files
            .json("generation_config.json")
            .unwrap_or(serde_json::Value::Null);
        let tokens = Tokens::new(&bpe, &generation)?;
        #[cfg(all(
            feature = "gpu",
            target_pointer_width = "64",
            any(windows, unix),
            not(target_vendor = "apple")
        ))]
        model.set_suppress_mask(tokens.eos, &tokens.suppress);
        Ok(Self {
            model,
            mel,
            bpe,
            tokens,
            previous: RwLock::new(Vec::new()),
        })
    }

    /// Terms to favor, as a prompt of earlier text ("Kubernetes, PostgreSQL"):
    /// Whisper tends to spell words as its context does. Every term can be
    /// spelled. The prompt has room for half of the context minus one token
    /// (as OpenAI keeps): the last terms that fit are used, and the terms
    /// before them are skipped, as are terms longer than `MAX_TERM_CHARS`
    /// and, for a model with no `<|startofprev|>` token, every term.
    fn set_dictionary(&self, terms: &[String], _: BiasWeights) -> Vec<String> {
        let (mut skipped, terms): (Vec<&str>, Vec<&str>) = terms
            .iter()
            .map(|t| t.trim())
            .filter(|t| !t.is_empty())
            .partition(|t| t.chars().count() > MAX_TERM_CHARS);
        let mut previous = Vec::new();
        match self.tokens.start_of_previous {
            None => skipped.extend(&terms),
            Some(start) => {
                let keep = (self.model.config.max_tokens / 2).saturating_sub(1);
                let prompt =
                    |from: usize| self.bpe.encode(&format!(" {}", terms[from..].join(", ")));
                // The first term of the longest tail that fits: a longer
                // tail never has fewer tokens.
                let (mut first, mut end) = (0, terms.len());
                while first < end {
                    let middle = (first + end) / 2;
                    if prompt(middle).len() <= keep {
                        end = middle;
                    } else {
                        first = middle + 1;
                    }
                }
                skipped.extend(&terms[..first]);
                if first < terms.len() {
                    previous.push(start);
                    previous.extend(prompt(first));
                }
            }
        }
        *self.previous.write() = previous;
        skipped.into_iter().map(str::to_string).collect()
    }

    /// The codes of the language tokens; `en` alone for an English model.
    /// `None` for a multilingual model whose files list no languages.
    fn languages(&self) -> Option<Vec<String>> {
        let codes: Vec<String> = self
            .tokens
            .languages
            .iter()
            .map(|(code, _)| code.clone())
            .collect();
        match (codes.is_empty(), self.tokens.transcribe) {
            (false, _) => Some(codes),
            (true, None) => Some(vec!["en".to_string()]),
            (true, Some(_)) => None,
        }
    }

    fn segments(&self, samples: &[f32], options: &Options) -> Vec<Segment> {
        // A copy: a call must not wait for its turn with the lock (`cpu::turn`).
        let previous = self.previous.read().clone();
        let task = match options.task {
            Task::Transcribe => self.tokens.transcribe,
            Task::Translate => self.tokens.translate,
        };
        let given = options.language.as_deref().and_then(|code| {
            self.tokens
                .languages
                .iter()
                .find(|(c, _)| c == code)
                .map(|(_, id)| *id)
        });
        // The first window that has speech gives the language to the others.
        let detected = OnceLock::new();
        let together = given.is_some() || self.tokens.languages.is_empty();
        speech_windows_of(samples, WINDOW_SAMPLES, options, together, |window| {
            let language = given.or_else(|| detected.get().copied());
            let mel = self.mel.compute(window);
            let _window = self.model.window();
            let mut session = self.model.encode_session(&mel);
            let _decode = crate::prof::span(crate::prof::Stage::Decoder);
            let vocab = self.model.config.vocab;
            let (no_speech, prompt_logits, first_offset) = if previous.is_empty()
                && (self.tokens.languages.is_empty() || language.is_some())
            {
                // Prompt tokens are known up front: run one causal decoder batch
                // and read the token table once for both `sot` and the last prompt token.
                let mut prompt = Vec::with_capacity(4);
                prompt.push(self.tokens.sot);
                if let Some(lang) = language {
                    prompt.push(lang);
                    prompt.extend(task);
                }
                prompt.push(self.tokens.no_timestamps);
                if let Some(id) = self.tokens.no_speech {
                    let both = self.model.feed_first_and_last(&mut session, &prompt);
                    let no_speech = log_softmax(&both[..vocab], id).exp();
                    (no_speech, both, vocab)
                } else {
                    (0.0, self.model.feed(&mut session, &prompt), 0)
                }
            } else {
                let logits = self.model.step(&mut session, self.tokens.sot);
                let no_speech = self
                    .tokens
                    .no_speech
                    .map_or(0.0, |id| log_softmax(&logits, id).exp());
                let mut prompt = Vec::with_capacity(previous.len() + 4);
                if !previous.is_empty() {
                    // The previous text goes before the start of the transcript:
                    // decode again from position 0 with it.
                    session.rewind(0, self.model.config.d);
                    prompt.extend_from_slice(&previous);
                    prompt.push(self.tokens.sot);
                }
                if !self.tokens.languages.is_empty() {
                    // Detect once, on the first window, then keep it.
                    let lang = language.unwrap_or_else(|| {
                        *detected.get_or_init(|| {
                            let ids = self.tokens.languages.iter().map(|(_, id)| *id);
                            ids.max_by(|a, b| logits[*a].total_cmp(&logits[*b]))
                                .unwrap_or(self.tokens.sot)
                        })
                    });
                    prompt.push(lang);
                    prompt.extend(task);
                }
                prompt.push(self.tokens.no_timestamps);
                (no_speech, self.model.feed(&mut session, &prompt), 0)
            };
            let first = &prompt_logits[first_offset..first_offset + vocab];
            let after_prompt = session.position;
            // OpenAI's rule: decode at temperature 0; while the text repeats
            // itself (compresses too well) or the model is unsure, decode
            // again at the next temperature. Silence ends the search.
            let mut best: Option<Decoded> = None;
            for (attempt, temperature) in TEMPERATURES.iter().enumerate() {
                if attempt > 0 {
                    session.rewind(after_prompt, self.model.config.d);
                }
                let mut logits = Buf::scratch(first.len());
                logits.copy_from_slice(first);
                let decoded =
                    self.generate(&mut session, logits, *temperature, options.beams(BEAMS));
                let unsure = decoded.log_probability < LOW_LOG_PROBABILITY;
                let silent = no_speech > NO_SPEECH_PROBABILITY && unsure;
                let done = silent || (!decoded.repeats() && !unsure) || !options.fallback();
                // When every temperature fails: the most probable text that
                // does not repeat itself (as faster-whisper picks).
                let better = best.as_ref().is_none_or(|b| {
                    (b.repeats(), -b.log_probability)
                        > (decoded.repeats(), -decoded.log_probability)
                });
                if done || better {
                    best = Some(decoded);
                }
                if done {
                    break;
                }
            }
            let Some(decoded) = best else {
                return String::new();
            };
            if no_speech > NO_SPEECH_PROBABILITY && decoded.log_probability < LOW_LOG_PROBABILITY {
                return String::new();
            }
            decoded.text.trim().to_string()
        })
    }
}

impl Whisper {
    /// Blocks the tokens text may not hold: every special and timestamp id
    /// (above end of text), the suppress list, and at the start the
    /// begin-suppress list.
    fn mask(&self, logits: &mut [f32], first: bool) {
        let t = &self.tokens;
        if let Some(tail) = logits.get_mut(t.eos.saturating_add(1)..) {
            tail.fill(f32::NEG_INFINITY);
        }
        let begin = if first { &t.begin_suppress[..] } else { &[] };
        for &id in t.suppress.iter().chain(begin) {
            if let Some(x) = logits.get_mut(id) {
                *x = f32::NEG_INFINITY;
            }
        }
    }
}

impl Tokens {
    fn new(bpe: &Bpe, generation: &serde_json::Value) -> Result<Self, String> {
        let config_id = |key: &str| generation[key].as_u64().map(|v| v as usize);
        let token = |text: &str| bpe.id(text);
        let list = |key: &str| -> Vec<usize> {
            generation[key]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_u64().map(|v| v as usize))
                .collect()
        };
        let sot = config_id("decoder_start_token_id")
            .or_else(|| token("<|startoftranscript|>"))
            .ok_or("tokenizer has no <|startoftranscript|>")?;
        let eos = config_id("eos_token_id")
            .or_else(|| token("<|endoftext|>"))
            .ok_or("tokenizer has no <|endoftext|>")?;
        let no_timestamps = config_id("no_timestamps_token_id")
            .or_else(|| token("<|notimestamps|>"))
            .ok_or("tokenizer has no <|notimestamps|>")?;
        let multilingual = generation["is_multilingual"].as_bool().unwrap_or(true);
        let mut languages: Vec<(String, usize)> = generation["lang_to_id"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(key, id)| {
                let code = key.strip_prefix("<|")?.strip_suffix("|>")?;
                Some((code.to_string(), id.as_u64()? as usize))
            })
            .collect();
        languages.sort_by_key(|(_, id)| *id);
        if !multilingual {
            languages.clear();
        }
        Ok(Self {
            sot,
            eos,
            transcribe: token("<|transcribe|>").filter(|_| multilingual),
            translate: token("<|translate|>").filter(|_| multilingual),
            start_of_previous: token("<|startofprev|>"),
            no_timestamps,
            no_speech: token("<|nospeech|>").or_else(|| token("<|nocaptions|>")),
            languages,
            suppress: list("suppress_tokens"),
            begin_suppress: match list("begin_suppress_tokens") {
                // No generation config: OpenAI's `suppress_blank`, a space
                // ("Ġ") or end of text as the first token.
                ids if ids.is_empty() => token("Ġ").into_iter().chain([eos]).collect(),
                ids => ids,
            },
        })
    }
}

struct Decoded {
    text: String,
    /// Mean log probability per token, end of text included (as OpenAI counts it).
    log_probability: f32,
    /// Text bytes over zlib bytes; a loop compresses well.
    compression: f32,
}

impl Decoded {
    fn repeats(&self) -> bool {
        self.compression > MAX_COMPRESSION
    }
}

/// Beams unless the caller sets `Options::beam`: on the 456 English test
/// clips 5 beams gave 768 and 479 errors (tiny, base.en), greedy 894 and 519.
const BEAMS: usize = 5;
/// Whose beam search rules to follow: Transformers' gave 768 and 479 errors
/// (tiny, base.en), OpenAI's 782 and 472; Transformers' runtime made 772 and 479.
const BEAM_RULES: crate::models::parts::beam::Rules =
    crate::models::parts::beam::Rules::Transformers;

/// The temperatures OpenAI Whisper, faster-whisper, and whisper.cpp try.
const TEMPERATURES: [f32; 6] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
/// A text that compresses better than this repeats itself.
const MAX_COMPRESSION: f32 = 2.4;
const SEED: u64 = 0x5EED;

/// `len(text) / len(zlib.compress(text))`, as OpenAI computes it.
fn compression_ratio(text: &str) -> f32 {
    if text.is_empty() {
        return 0.0;
    }
    let packed = miniz_oxide::deflate::compress_to_vec_zlib(text.as_bytes(), 6);
    text.len() as f32 / packed.len() as f32
}

/// SplitMix64: a small generator with a fixed seed, so a sampled decode repeats.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    /// A token drawn from `softmax(logits / temperature)`.
    fn sample(&mut self, logits: &[f32], temperature: f32) -> usize {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weight = |x: f32| ((x - max) / temperature).exp();
        let total: f32 = logits.iter().map(|x| weight(*x)).sum();
        let mut left = self.next() * total;
        for (id, x) in logits.iter().enumerate() {
            left -= weight(*x);
            if left <= 0.0 {
                return id;
            }
        }
        argmax(logits)
    }
}

/// When the tail of `ids` is one span of 1 to 16 tokens repeated four times,
/// the length that keeps one copy. Greedy decoding can fall into such loops.
fn looping(ids: &[usize]) -> Option<usize> {
    for span in 1..=16 {
        let need = 4 * span;
        if ids.len() < need {
            break;
        }
        let tail = &ids[ids.len() - need..];
        if tail.chunks_exact(span).all(|c| c == &tail[..span]) {
            return Some(ids.len() - need + span);
        }
    }
    None
}

/// `log softmax(logits)[id]`; masked logits (minus infinity) count as zero.
fn log_softmax(logits: &[f32], id: usize) -> f32 {
    let (max, log_sum) = crate::models::parts::beam::log_sum_exp(logits);
    logits[id] - max - log_sum
}
