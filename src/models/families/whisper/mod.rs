//! Whisper: OpenAI Whisper (tiny to large-v3, turbo), Distil-Whisper, and
//! other `WhisperForConditionalGeneration` checkpoints on Hugging Face.
//! Greedy or beam decoding without timestamps, as one dictation take needs.

pub mod model;

use crate::audio::whisper_mel::{WhisperMel, WINDOW_SAMPLES};
use crate::config::Json;
use crate::cpu::buf::Buf;
use crate::layers::argmax;
use crate::models::files::Files;
use crate::models::parts::beam::{Search, StepOut};
use crate::models::parts::dictionary::MAX_TERM_CHARS;
use crate::models::{has_speech, speech_windows_of, Family};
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

enum Progress {
    Done(Decoded),
    Running(Driver),
}

enum Driver {
    Beam(Box<Search<model::Session>>),
    Sample {
        session: model::Session,
        ids: Vec<usize>,
        total: f32,
        next: [usize; 1],
        temperature: f32,
        random: Random,
    },
}

struct WindowMeta {
    index: usize,
    slot: usize,
    no_speech: f32,
    after_prompt: usize,
    attempt: usize,
    best: Option<Decoded>,
    root: Option<model::Session>,
    first: Option<Buf>,
}

struct Active {
    meta: WindowMeta,
    driver: Driver,
}

impl Whisper {
    /// Decodes one or more speech windows through the single batched path.
    /// A single window is a batch of one; multiple windows share GPU steps,
    /// freeing slots as windows finish and overlapping CPU mel with GPU encode.
    #[allow(clippy::too_many_arguments)]
    fn decode_windows(
        &self,
        windows: &[&[f32]],
        previous: &[usize],
        language: Option<usize>,
        detected: &OnceLock<usize>,
        task: Option<usize>,
        beams: usize,
        options: &Options,
    ) -> Vec<String> {
        // A window that is alone has place 0. A recording leaves it free for a call
        // that comes between two of its steps.
        let places = match windows.len() {
            0 | 1 => 0..1,
            count => 1..self.model.batch_capacity(beams).clamp(2, count + 1),
        };
        let vocab = self.model.config.vocab;
        let known = previous.is_empty() && (self.tokens.languages.is_empty() || language.is_some());
        let known_prompt = known.then(|| self.known_prompt(language, task));
        let both = self.tokens.no_speech.is_some();

        let mut results = vec![String::new(); windows.len()];
        let mut free_slots: Vec<usize> = places.rev().collect();
        let mut active: Vec<Active> = Vec::with_capacity(free_slots.len());
        let mut next_idx = 0usize;

        let mut turn = self.model.turn(windows.len() > 1);
        let mut cancelled = || {
            if let Some(turn) = &mut turn {
                turn.pass();
            }
            options.cancelled()
        };
        while next_idx < windows.len() || !active.is_empty() {
            if cancelled() {
                return Vec::new();
            }

            // Fill free slots, overlapping the next window's mel with GPU encode.
            let mut newly_begun: Vec<(usize, usize, model::Session)> = Vec::new();
            if !free_slots.is_empty() && next_idx < windows.len() {
                let take = free_slots.len().min(windows.len() - next_idx);
                let mut ready_mel = Some(self.mel.compute(windows[next_idx]));
                for offset in 0..take {
                    if cancelled() {
                        return Vec::new();
                    }
                    let idx = next_idx + offset;
                    let slot = free_slots.pop().expect("checked free_slots");
                    let mel = ready_mel
                        .take()
                        .unwrap_or_else(|| self.mel.compute(windows[idx]));
                    let next_win = (offset + 1 < take).then(|| windows[idx + 1]);
                    let (session, overlap) = self.model.begin_slot(slot, &mel, beams, || {
                        next_win
                            .filter(|_| !options.cancelled())
                            .map(|w| self.mel.compute(w))
                    });
                    ready_mel = overlap.flatten();
                    newly_begun.push((idx, slot, session));
                }
                next_idx += take;
            }

            if !newly_begun.is_empty() {
                let _decode = crate::prof::span(crate::prof::Stage::Decoder);
                let prepared = if let Some(prompt) = &known_prompt {
                    let mut reqs: Vec<model::PromptReq<'_>> = newly_begun
                        .iter_mut()
                        .map(|(_, _, session)| model::PromptReq {
                            session,
                            tokens: prompt,
                            both,
                        })
                        .collect();
                    let outs = self.model.feed_batch(&mut reqs);
                    newly_begun
                        .into_iter()
                        .zip(outs)
                        .map(|((idx, slot, session), out)| {
                            let (no_speech, off) = match self.tokens.no_speech {
                                Some(id) => (log_softmax(&out[..vocab], id).exp(), vocab),
                                None => (0.0, 0),
                            };
                            let mut first = Buf::scratch(vocab);
                            first.copy_from_slice(&out[off..off + vocab]);
                            (idx, slot, session, no_speech, first)
                        })
                        .collect::<Vec<_>>()
                } else {
                    let sot = [self.tokens.sot];
                    let mut sot_reqs: Vec<model::PromptReq<'_>> = newly_begun
                        .iter_mut()
                        .map(|(_, _, session)| model::PromptReq {
                            session,
                            tokens: &sot,
                            both: false,
                        })
                        .collect();
                    let sot_outs = self.model.feed_batch(&mut sot_reqs);
                    let mut no_speeches = Vec::with_capacity(sot_outs.len());
                    let mut prompts = Vec::with_capacity(sot_outs.len());
                    for ((_, _, session), logits) in newly_begun.iter_mut().zip(sot_outs) {
                        let ns = self
                            .tokens
                            .no_speech
                            .map_or(0.0, |id| log_softmax(&logits, id).exp());
                        no_speeches.push(ns);
                        let mut prompt = Vec::with_capacity(previous.len() + 4);
                        if !previous.is_empty() {
                            session.rewind(0, self.model.config.d);
                            prompt.extend_from_slice(previous);
                            prompt.push(self.tokens.sot);
                        }
                        if !self.tokens.languages.is_empty() {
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
                        prompts.push(prompt);
                    }
                    let mut rest_reqs: Vec<model::PromptReq<'_>> = newly_begun
                        .iter_mut()
                        .zip(&prompts)
                        .map(|((_, _, session), prompt)| model::PromptReq {
                            session,
                            tokens: prompt,
                            both: false,
                        })
                        .collect();
                    let rest_outs = self.model.feed_batch(&mut rest_reqs);
                    newly_begun
                        .into_iter()
                        .zip(no_speeches)
                        .zip(rest_outs)
                        .map(|(((idx, slot, session), ns), first)| (idx, slot, session, ns, first))
                        .collect::<Vec<_>>()
                };

                for (index, slot, session, no_speech, first) in prepared {
                    let after_prompt = session.position;
                    let (root, saved_first) = if options.fallback() {
                        let mut copy = Buf::scratch(vocab);
                        copy.copy_from_slice(&first);
                        (Some(session.clone()), Some(copy))
                    } else {
                        (None, None)
                    };
                    let meta = WindowMeta {
                        index,
                        slot,
                        no_speech,
                        after_prompt,
                        attempt: 0,
                        best: None,
                        root,
                        first: saved_first,
                    };
                    let start = self.start_attempt(session, first, TEMPERATURES[0], beams);
                    self.settle_attempt(
                        meta,
                        start,
                        beams,
                        options,
                        &mut results,
                        &mut active,
                        &mut free_slots,
                    );
                }
            }

            if active.is_empty() {
                continue;
            }

            let step_outs = {
                let _decode = crate::prof::span(crate::prof::Stage::Decoder);
                let _step = crate::prof::span(crate::prof::Stage::BeamStep);
                let mut reqs: Vec<model::StepReq<'_>> = active
                    .iter_mut()
                    .map(|win| match &mut win.driver {
                        Driver::Beam(search) => {
                            let (sessions, tokens, offered) = search.pending();
                            model::StepReq {
                                sessions,
                                tokens,
                                offered,
                            }
                        }
                        Driver::Sample { session, next, .. } => model::StepReq {
                            sessions: std::slice::from_mut(session),
                            tokens: &next[..],
                            offered: 0,
                        },
                    })
                    .collect();
                self.model.step_batch(&mut reqs)
            };

            let mut still_active = Vec::with_capacity(active.len());
            for (win, out) in active.into_iter().zip(step_outs) {
                let step_res = self.advance_driver(win.driver, out);
                self.settle_attempt(
                    win.meta,
                    step_res,
                    beams,
                    options,
                    &mut results,
                    &mut still_active,
                    &mut free_slots,
                );
            }
            active = still_active;
        }
        results
    }

    fn known_prompt(&self, language: Option<usize>, task: Option<usize>) -> Vec<usize> {
        let mut prompt = Vec::with_capacity(4);
        prompt.push(self.tokens.sot);
        if let Some(lang) = language {
            prompt.push(lang);
            prompt.extend(task);
        }
        prompt.push(self.tokens.no_timestamps);
        prompt
    }

    fn start_attempt(
        &self,
        session: model::Session,
        logits: Buf,
        temperature: f32,
        beams: usize,
    ) -> Progress {
        let limit = self.model.config.max_tokens;
        let max_new = limit.saturating_sub(session.position);
        if beams > 1 && temperature == 0.0 {
            let mask = |logits: &mut [f32], tokens: &[usize]| self.mask(logits, tokens.is_empty());
            let mut search = Search::new((beams, BEAM_RULES), session, (max_new, self.tokens.eos));
            return if search.start(logits, &mask) {
                Progress::Running(Driver::Beam(Box::new(search)))
            } else {
                let best = search.finish();
                let text = self.bpe.decode(&best.tokens);
                Progress::Done(Decoded {
                    compression: compression_ratio(&text),
                    log_probability: best.log_probability,
                    text,
                })
            };
        }
        self.sample_token(session, Vec::new(), 0.0, temperature, Random(SEED), logits)
    }

    fn advance_driver(&self, driver: Driver, out: StepOut) -> Progress {
        match driver {
            Driver::Beam(mut search) => {
                let mask =
                    |logits: &mut [f32], tokens: &[usize]| self.mask(logits, tokens.is_empty());
                if search.advance(out, &mask) {
                    Progress::Running(Driver::Beam(search))
                } else {
                    let best = search.finish();
                    let text = self.bpe.decode(&best.tokens);
                    Progress::Done(Decoded {
                        compression: compression_ratio(&text),
                        log_probability: best.log_probability,
                        text,
                    })
                }
            }
            Driver::Sample {
                session,
                ids,
                total,
                temperature,
                random,
                ..
            } => {
                #[allow(clippy::infallible_destructuring_match)]
                let logits = match out {
                    StepOut::Logits(l) => l,
                    #[cfg(all(
                        feature = "gpu",
                        target_pointer_width = "64",
                        any(windows, unix),
                        not(target_vendor = "apple")
                    ))]
                    StepOut::Offers(_) => unreachable!("sampling requests full logits"),
                };
                self.sample_token(session, ids, total, temperature, random, logits)
            }
        }
    }

    fn sample_token(
        &self,
        session: model::Session,
        mut ids: Vec<usize>,
        mut total: f32,
        temperature: f32,
        mut random: Random,
        mut logits: Buf,
    ) -> Progress {
        let limit = self.model.config.max_tokens;
        let finish = |ids: &[usize], total: f32| {
            let text = self.bpe.decode(ids);
            Decoded {
                compression: compression_ratio(&text),
                log_probability: total / (ids.len() + 1) as f32,
                text,
            }
        };
        if session.position >= limit {
            return Progress::Done(finish(&ids, total));
        }
        self.mask(&mut logits, ids.is_empty());
        let tok = if temperature > 0.0 {
            random.sample(&logits, temperature)
        } else {
            argmax(&logits)
        };
        total += log_softmax(&logits, tok);
        if tok == self.tokens.eos {
            return Progress::Done(finish(&ids, total));
        }
        ids.push(tok);
        if let Some(keep) = looping(&ids) {
            ids.truncate(keep);
            return Progress::Done(finish(&ids, total));
        }
        if session.position + 1 >= limit {
            return Progress::Done(finish(&ids, total));
        }
        Progress::Running(Driver::Sample {
            session,
            ids,
            total,
            next: [tok],
            temperature,
            random,
        })
    }

    /// Evaluates a finished attempt against the OpenAI temperature ladder,
    /// either retrying at the next temperature in the same slot or releasing
    /// the slot when the window is final.
    #[allow(clippy::too_many_arguments)]
    fn settle_attempt(
        &self,
        mut meta: WindowMeta,
        mut outcome: Progress,
        beams: usize,
        options: &Options,
        results: &mut [String],
        active: &mut Vec<Active>,
        free_slots: &mut Vec<usize>,
    ) {
        let vocab = self.model.config.vocab;
        loop {
            match outcome {
                Progress::Running(driver) => {
                    active.push(Active { meta, driver });
                    return;
                }
                Progress::Done(decoded) => {
                    let unsure = decoded.log_probability < LOW_LOG_PROBABILITY;
                    let silent = meta.no_speech > NO_SPEECH_PROBABILITY && unsure;
                    let done = silent || (!decoded.repeats() && !unsure) || !options.fallback();
                    // When every temperature fails: the most probable text that
                    // does not repeat itself (as faster-whisper picks).
                    let better = meta.best.as_ref().is_none_or(|b| {
                        (b.repeats(), -b.log_probability)
                            > (decoded.repeats(), -decoded.log_probability)
                    });
                    if done || better {
                        meta.best = Some(decoded);
                    }
                    if !done && meta.attempt + 1 < TEMPERATURES.len() {
                        meta.attempt += 1;
                        let mut session = meta
                            .root
                            .as_ref()
                            .expect("fallback retains prompt session")
                            .clone();
                        session.rewind(meta.after_prompt, self.model.config.d);
                        let mut first = Buf::scratch(vocab);
                        first.copy_from_slice(
                            meta.first.as_ref().expect("fallback retains first logits"),
                        );
                        outcome =
                            self.start_attempt(session, first, TEMPERATURES[meta.attempt], beams);
                    } else {
                        if let Some(best) = meta.best {
                            if !(meta.no_speech > NO_SPEECH_PROBABILITY
                                && best.log_probability < LOW_LOG_PROBABILITY)
                            {
                                results[meta.index] = best.text.trim().to_string();
                            }
                        }
                        free_slots.push(meta.slot);
                        return;
                    }
                }
            }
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
        let model = model::Whisper::load_from_files(files, config, precision, device)?;
        let bpe = Bpe::parse(files.json("tokenizer.json")?)?;
        let generation = files
            .json("generation_config.json")
            .unwrap_or(serde_json::Value::Null);
        let tokens = Tokens::new(&bpe, &generation)?;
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
                let max_prompt_tokens = (self.model.config.max_tokens / 2).saturating_sub(1);
                let (first, ids) = dictionary_prompt(&self.bpe, &terms, max_prompt_tokens);
                skipped.extend(&terms[..first]);
                if first < terms.len() {
                    previous.push(start);
                    previous.extend(ids);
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
        let beams = options.beams(BEAMS);
        // A GPU asks its driver for the free memory: no question for one window.
        if samples.len() <= WINDOW_SAMPLES || self.model.batch_capacity(beams) <= 1 {
            return speech_windows_of(samples, WINDOW_SAMPLES, options, together, |window| {
                let language = given.or_else(|| detected.get().copied());
                self.decode_windows(
                    &[window],
                    &previous,
                    language,
                    &detected,
                    task,
                    beams,
                    options,
                )
                .pop()
                .unwrap_or_default()
            });
        }
        let seconds = |n: usize| (n as f64 / f64::from(crate::SAMPLE_RATE)) as f32;
        let speech: Vec<(usize, usize, &[f32])> = crate::audio::windows(samples, WINDOW_SAMPLES)
            .into_iter()
            .filter(|w| has_speech(w))
            .map(|w| {
                let start = crate::audio::offset(samples, w);
                (start, start + w.len(), w)
            })
            .collect();
        let mut out = Vec::with_capacity(speech.len());
        let batch_from = if !together && speech.len() > 1 {
            let (start, end, first) = speech[0];
            let text = self
                .decode_windows(&[first], &previous, given, &detected, task, beams, options)
                .pop()
                .unwrap_or_default();
            if options.cancelled() {
                return Vec::new();
            }
            if !text.is_empty() {
                out.push(Segment {
                    start: seconds(start),
                    end: seconds(end),
                    text,
                });
            }
            1
        } else {
            0
        };
        let rest = &speech[batch_from..];
        if !rest.is_empty() {
            let lang = given.or_else(|| detected.get().copied());
            let slices: Vec<&[f32]> = rest.iter().map(|&(_, _, w)| w).collect();
            let texts =
                self.decode_windows(&slices, &previous, lang, &detected, task, beams, options);
            if options.cancelled() {
                return Vec::new();
            }
            for ((start, end, _), text) in rest.iter().zip(texts) {
                if !text.is_empty() {
                    out.push(Segment {
                        start: seconds(*start),
                        end: seconds(*end),
                        text,
                    });
                }
            }
        }
        out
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

/// The longest tail of `terms` that fits in `max_prompt_tokens`: the index
/// of its first term, and its tokens.
fn dictionary_prompt(bpe: &Bpe, terms: &[&str], max_prompt_tokens: usize) -> (usize, Vec<usize>) {
    let (mut first, mut end) = (0, terms.len());
    let mut prompt = Vec::new();
    // Nearly every term has a token of its own, so a tail that fits is seldom
    // longer than `max_prompt_tokens` terms: look there first. Not with a token
    // that holds ", ": a longer tail can then have fewer tokens, so the answer
    // depends on the order of the probes, and that stays at the midpoints.
    let mut probe =
        if max_prompt_tokens > 0 && end / 2 > max_prompt_tokens && bpe.splits_comma_space() {
            end - max_prompt_tokens
        } else {
            end / 2
        };
    while first < end {
        let ids = bpe.encode(&format!(" {}", terms[probe..].join(", ")));
        if ids.len() <= max_prompt_tokens {
            end = probe;
            prompt = ids;
        } else {
            first = probe + 1;
        }
        probe = (first + end) / 2;
    }
    (first, prompt)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt_with(
        tokenizer: serde_json::Value,
        terms: &[&str],
        max_prompt_tokens: usize,
    ) -> (usize, Vec<usize>) {
        dictionary_prompt(&Bpe::parse(tokenizer).unwrap(), terms, max_prompt_tokens)
    }

    /// "a" and "b" are one token each, and so is a comma.
    fn prompt(terms: &[&str], max_prompt_tokens: usize) -> (usize, Vec<usize>) {
        let tokenizer = serde_json::json!({
            "model": {
                "vocab": {",": 1, "a": 2, "b": 3, "Ġa": 4, "Ġb": 5},
                "merges": ["Ġ a", "Ġ b"]
            }
        });
        prompt_with(tokenizer, terms, max_prompt_tokens)
    }

    #[test]
    fn dictionary_prompt_with_room_for_every_term() {
        assert_eq!(prompt(&["a", "b"], 9), (0, vec![4, 1, 5]));
    }

    #[test]
    fn dictionary_prompt_with_room_for_the_last_terms() {
        let terms = ["a", "b", "a", "b", "a", "b", "a", "b"];
        assert_eq!(prompt(&terms, 3), (6, vec![4, 1, 5]));
    }

    #[test]
    fn dictionary_prompt_with_no_room() {
        assert_eq!(prompt(&["a", "b"], 0), (2, vec![]));
    }

    #[test]
    fn dictionary_prompt_of_no_terms() {
        assert_eq!(prompt(&[], 3), (0, vec![]));
    }

    /// More terms fit than the prompt has tokens for.
    #[test]
    fn dictionary_prompt_of_terms_that_have_no_tokens() {
        let tokenizer = serde_json::json!({
            "model": {"vocab": {"a": 0, "b": 1, "Ġa": 2, "Ġb": 3}, "merges": ["Ġ a", "Ġ b"]}
        });
        let terms = ["a", "b", "z", "z", "z", "z", "z", "z"];
        assert_eq!(prompt_with(tokenizer, &terms, 1), (1, vec![3]));
    }

    /// " b, c" fits in one token, and the shorter " c" takes two.
    #[test]
    fn dictionary_prompt_with_a_token_that_spans_two_terms() {
        let tokenizer = serde_json::json!({
            "model": {"vocab": ["Ġ", ",", "a", "b", "c"]},
            "added_tokens": [{"id": 5, "content": " b, c", "special": false}]
        });
        assert_eq!(
            prompt_with(tokenizer, &["a", "a", "b", "c"], 1),
            (2, vec![5])
        );
    }
}
