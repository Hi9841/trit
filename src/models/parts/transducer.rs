//! The transducer head of Parakeet: an LSTM prediction network and a joint
//! network over the encoder frames. TDT (`parakeet_tdt`) also predicts how
//! many frames each token lasts; RNNT (`parakeet_rnnt`) moves one frame per
//! blank. Greedy decoding, and the forward algorithm that scores dictionary
//! terms against the sound (`dictionary.rs`). The structure follows the
//! Apache-2.0 Hugging Face `ParakeetForTDT`.

use super::dictionary::{Candidate, Check, Dictionary, CAPITAL_PRIOR};
use super::fastconformer::{dense_host, Config};
use crate::cpu::activation;
use crate::cpu::buf::Buf;
use crate::cpu::gemm::{Blocks, Dense, Precision};
use crate::cpu::half::HalfDense;
use crate::cpu::team;
use crate::cpu::tensors::Tensors;
use crate::layers::argmax;
use crate::Cancel;
use std::collections::HashMap;

/// A decoder layer: f16 weights as stored under `Precision::Auto` and
/// `F16`, the precision the caller asked for under `F32` and `Int8`.
enum DecoderLayer {
    Half(HalfDense),
    Dense(Dense),
}

impl DecoderLayer {
    /// `name` (`.weight`, `.bias`) from the file.
    fn load(t: &Tensors, name: &str, out: usize, inp: usize) -> Result<Self, String> {
        let precision = t.precision_of(&format!("{name}.weight"));
        if matches!(
            precision,
            Precision::F32 | Precision::Int8 | Precision::Q8_0
        ) {
            let widened_tag = format!("dec_wide:{}:{out}x{inp}:{name}", precision.name());
            if t.has(&format!("{name}.weight")) {
                let bias = if t.has(&format!("{name}.bias")) {
                    Some(t.f32_len(&format!("{name}.bias"), out)?)
                } else {
                    None
                };
                if let Some(layer) = Dense::load_f32_cached(&widened_tag, bias, out, inp) {
                    return Ok(Self::Dense(layer));
                }
            }
            // Widened once: the joint runs one row per decoder step, and
            // widening its weights in each step cost 4 times the product.
            return Dense::load_cpu(t, &[(name, out)], inp)
                .map(|layer| Self::Dense(layer.widened_named(Some(&widened_tag))));
        }
        let bias = t.f32_len(&format!("{name}.bias"), out)?;
        let tag = format!("dec_f16:{out}x{inp}:{name}");
        if t.has(&format!("{name}.weight")) {
            if let Some(layer) = HalfDense::load_cached(&tag, Some(bias.clone()), out, inp) {
                return Ok(Self::Half(layer));
            }
        }
        let weight = t.f16_bits(&format!("{name}.weight"), out * inp)?;
        HalfDense::new_named(Some(&tag), weight, Some(bias), out, inp).map(Self::Half)
    }

    fn matvec(&self, x: &[f32]) -> Buf {
        match self {
            Self::Half(layer) => layer.matvec(x),
            Self::Dense(layer) => layer.forward(x, 1),
        }
    }

    /// Reuse the same token mask at every step of a greedy pass.
    fn masked<'a>(&'a self, banned: &'a [usize]) -> impl Fn(&[f32]) -> Buf + 'a {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let selected = match self {
            Self::Dense(layer) => layer.masked_matvec(banned),
            Self::Half(_) => None,
        };
        move |x| {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if let Some(score) = &selected {
                return score(x);
            }
            let mut logits = self.matvec(x);
            for &id in banned {
                logits[id] = f32::NEG_INFINITY;
            }
            logits
        }
    }

    fn forward(&self, x: &[f32], rows: usize) -> Buf {
        match self {
            Self::Half(layer) => layer.forward(x, rows),
            Self::Dense(layer) => layer.forward(x, rows),
        }
    }
}

struct Lstm {
    /// `[W_ih | W_hh]`, applied to `[input | hidden]`.
    gates: DecoderLayer,
    bias: Vec<f32>,
}

impl Lstm {
    fn cell(&self, gates: &mut [f32], h: &mut [f32], c: &mut [f32]) {
        let dh = h.len();
        for (g, b) in gates.iter_mut().zip(&self.bias) {
            *g += b;
        }
        // PyTorch gate order: input, forget, cell, output.
        let (input_forget, rest) = gates.split_at_mut(2 * dh);
        let (cell_gate, output) = rest.split_at_mut(dh);
        activation::sigmoid(input_forget);
        activation::tanh(cell_gate);
        activation::sigmoid(output);
        for u in 0..dh {
            c[u] = input_forget[dh + u] * c[u] + input_forget[u] * cell_gate[u];
        }
        h.copy_from_slice(c);
        activation::tanh(h);
        for (value, gate) in h.iter_mut().zip(output.iter()) {
            *value *= gate;
        }
    }
}

#[derive(Clone, Default)]
pub struct DecoderState {
    hidden: Vec<Vec<f32>>,
    cell: Vec<Vec<f32>>,
}

pub(crate) struct Transducer {
    pub(crate) encoder_projector: Dense,
    /// One row per token: f32 under `Precision::Auto`, else `Dense::table`.
    embedding: Dense,
    lstm: Vec<Lstm>,
    decoder_projector: DecoderLayer,
    joint: DecoderLayer,
}

impl Transducer {
    pub(crate) fn load(t: &Tensors, c: &Config) -> Result<Self, String> {
        let dh = c.decoder_hidden;
        let lstm = (0..c.decoder_layers)
            .map(|l| -> Result<Lstm, String> {
                let b_ih = t.f32_len(&format!("decoder.lstm.bias_ih_l{l}"), 4 * dh)?;
                // A GGUF file stores the sum of the two biases as `bias_ih`.
                let hh_bias = format!("decoder.lstm.bias_hh_l{l}");
                let b_hh = if t.has(&hh_bias) {
                    t.f32_len(&hh_bias, 4 * dh)?
                } else {
                    vec![0.0; 4 * dh]
                };
                // LSTM weights carry no `.weight` suffix.
                let (ih, hh) = (
                    format!("decoder.lstm.weight_ih_l{l}"),
                    format!("decoder.lstm.weight_hh_l{l}"),
                );
                let precision = t.precision_of(&ih);
                let lstm_tag = format!("lstm:{}:l{l}:{dh}", precision.name());
                let cached = if t.has(&ih) && t.has(&hh) {
                    match precision {
                        Precision::Q8_0 | Precision::F32 | Precision::Int8 => {
                            Dense::load_cached(&lstm_tag, None, 4 * dh, 2 * dh, precision)
                                .map(DecoderLayer::Dense)
                        }
                        Precision::Auto | Precision::F16 => {
                            HalfDense::load_cached(&lstm_tag, None, 4 * dh, 2 * dh)
                                .map(DecoderLayer::Half)
                        }
                    }
                } else {
                    None
                };
                let gates = match cached {
                    Some(layer) => layer,
                    None => match precision {
                        Precision::Q8_0 => {
                            let (w_ih, w_hh) =
                                (t.q8_0(&ih, 4 * dh * dh)?, t.q8_0(&hh, 4 * dh * dh)?);
                            let joined = Blocks::side_by_side(&w_ih, &w_hh, 4 * dh, dh, dh);
                            DecoderLayer::Dense(Dense::q8_0_named(
                                Some(&lstm_tag),
                                joined,
                                None,
                                4 * dh,
                                2 * dh,
                            )?)
                        }
                        precision @ (Precision::F32 | Precision::Int8) => {
                            let (w_ih, w_hh) =
                                (t.f32_len(&ih, 4 * dh * dh)?, t.f32_len(&hh, 4 * dh * dh)?);
                            let joined = HalfDense::side_by_side(&w_ih, &w_hh, 4 * dh, dh, dh);
                            DecoderLayer::Dense(Dense::with_precision_named(
                                Some(&lstm_tag),
                                joined,
                                None,
                                4 * dh,
                                2 * dh,
                                precision,
                            )?)
                        }
                        Precision::Auto | Precision::F16 => {
                            let (w_ih, w_hh) =
                                (t.f16_bits(&ih, 4 * dh * dh)?, t.f16_bits(&hh, 4 * dh * dh)?);
                            let joined = HalfDense::side_by_side(&w_ih, &w_hh, 4 * dh, dh, dh);
                            DecoderLayer::Half(HalfDense::new_named(
                                Some(&lstm_tag),
                                joined,
                                None,
                                4 * dh,
                                2 * dh,
                            )?)
                        }
                    },
                };
                Ok(Lstm {
                    gates,
                    bias: b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            encoder_projector: dense_host(t, "encoder_projector", dh, c.hidden)?,
            embedding: match t.precision_of("decoder.embedding.weight") {
                Precision::Auto => {
                    let emb_tag = format!("emb_f32:{}x{dh}:decoder.embedding.weight", c.vocab);
                    if let Some(layer) = t
                        .has("decoder.embedding.weight")
                        .then(|| Dense::load_f32_cached(&emb_tag, None, c.vocab, dh))
                        .flatten()
                    {
                        layer
                    } else {
                        Dense::new_named(
                            Some(&emb_tag),
                            t.f32_len("decoder.embedding.weight", c.vocab * dh)?,
                            None,
                            c.vocab,
                            dh,
                        )?
                    }
                }
                _ => Dense::table(t, "decoder.embedding.weight", c.vocab, dh)?,
            },
            lstm,
            decoder_projector: DecoderLayer::load(t, "decoder.decoder_projector", dh, dh)?,
            joint: DecoderLayer::load(t, "joint.head", c.vocab + c.durations.len(), dh)?,
        })
    }
}

/// The prediction network, the joint network, and the projection of the encoder's
/// output, for a greedy decoder on the GPU.
#[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
pub(crate) fn tdt_upload(
    t: &Tensors,
    c: &Config,
) -> Result<crate::gpu::encoder::TdtUpload, String> {
    use crate::gpu::{encoder::Mat, Layer, Upload};
    let (d, dh) = (c.hidden, c.decoder_hidden);
    let layer = |name: &str, out: usize| -> Result<(Vec<u16>, Vec<f32>), String> {
        Ok((
            t.f16_bits(&format!("{name}.weight"), out * dh)?,
            t.f32_len(&format!("{name}.bias"), out)?,
        ))
    };
    let enc_proj = t.f16_bits("encoder_projector.weight", dh * d)?;
    let enc_bias = match t.has("encoder_projector.bias") {
        true => Some(t.f32_len("encoder_projector.bias", dh)?),
        false => None,
    };
    let enc_proj = Layer::f16_bits(dh, d, &enc_proj, enc_bias.as_deref(), Upload::AtLoad)?;
    let mut lstm = Vec::with_capacity(c.decoder_layers);
    for l in 0..c.decoder_layers {
        let part = |kind: &str| format!("decoder.lstm.{kind}_l{l}");
        let mut bias = t.f32_len(&part("bias_ih"), 4 * dh)?;
        if t.has(&part("bias_hh")) {
            let second = t.f32_len(&part("bias_hh"), 4 * dh)?;
            bias.iter_mut().zip(second).for_each(|(a, b)| *a += b);
        }
        let input = t.f16_bits(&part("weight_ih"), 4 * dh * dh)?;
        let state = t.f16_bits(&part("weight_hh"), 4 * dh * dh)?;
        let mut rows = Vec::with_capacity(input.len() + state.len());
        for (input, state) in input.chunks_exact(dh).zip(state.chunks_exact(dh)) {
            rows.extend_from_slice(input);
            rows.extend_from_slice(state);
        }
        lstm.push((rows, bias));
    }
    Ok(crate::gpu::encoder::TdtUpload {
        enc_proj: Mat::from_layer(&enc_proj),
        embed_f32: t.f32_len("decoder.embedding.weight", c.vocab * dh)?,
        lstm,
        dec_proj: layer("decoder.decoder_projector", dh)?,
        joint: layer("joint.head", c.vocab + c.durations.len())?,
        dh,
        vocab: c.vocab,
        blank: c.blank,
        durations: c.durations.clone(),
        max_symbols: c.max_symbols,
        start_zero: c.start_zero,
    })
}

impl Transducer {
    fn decoder_step(
        &self,
        c: &Config,
        token: usize,
        state: &mut DecoderState,
        input: &mut [f32],
        joined: &mut [f32],
    ) -> Buf {
        let dh = c.decoder_hidden;
        if c.start_zero && token == c.blank {
            input.fill(0.0);
        } else {
            self.embedding.row(token, input);
        }
        for (layer, lstm) in self.lstm.iter().enumerate() {
            joined[..dh].copy_from_slice(input);
            joined[dh..].copy_from_slice(&state.hidden[layer]);
            let mut gates = lstm.gates.matvec(joined);
            lstm.cell(&mut gates, &mut state.hidden[layer], &mut state.cell[layer]);
            input.copy_from_slice(&state.hidden[layer]);
        }
        self.decoder_projector.matvec(input)
    }

    /// `decoder_step` for one token of each state at once: each weight is
    /// read once for all of them. Returns the outputs, one row per state.
    fn decoder_steps(&self, c: &Config, tokens: &[usize], states: &mut [DecoderState]) -> Buf {
        let (dh, n) = (c.decoder_hidden, tokens.len());
        let mut input = vec![0.0f32; n * dh];
        for (&token, row) in tokens.iter().zip(input.chunks_exact_mut(dh)) {
            // The blank is only ever the first input: zeros where the model says so.
            if !(c.start_zero && token == c.blank) {
                self.embedding.row(token, row);
            }
        }
        let mut joined = vec![0.0f32; n * 2 * dh];
        for (layer, lstm) in self.lstm.iter().enumerate() {
            for (i, row) in joined.chunks_exact_mut(2 * dh).enumerate() {
                row[..dh].copy_from_slice(&input[i * dh..(i + 1) * dh]);
                row[dh..].copy_from_slice(&states[i].hidden[layer]);
            }
            let mut gates = lstm.gates.forward(&joined, n);
            for (i, (row, state)) in gates
                .chunks_exact_mut(4 * dh)
                .zip(states.iter_mut())
                .enumerate()
            {
                lstm.cell(row, &mut state.hidden[layer], &mut state.cell[layer]);
                input[i * dh..(i + 1) * dh].copy_from_slice(&state.hidden[layer]);
            }
        }
        self.decoder_projector.forward(&input, n)
    }

    /// Greedy TDT decoding over projected encoder frames (`t x decoder_hidden`).
    /// `dictionary` terms then replace the words heard where the sound
    /// allows (see `dictionary.rs`). `cancel` gives no tokens.
    pub(crate) fn decode(
        &self,
        c: &Config,
        projected: &[f32],
        t: usize,
        dictionary: Option<&Dictionary>,
        banned: &[usize],
        cancel: Option<&Cancel>,
    ) -> (Vec<usize>, Vec<usize>) {
        let run = self.greedy(c, projected, t, banned, dictionary.is_some(), cancel);
        if cancel.is_some_and(Cancel::is_cancelled) {
            return (Vec::new(), Vec::new());
        }
        let Greedy {
            mut tokens,
            mut frames,
            trail,
        } = run;
        if let Some(dictionary) = dictionary {
            let heard = Heard {
                projected,
                t,
                banned,
                trail: &trail,
            };
            self.write_terms(c, dictionary, &heard, &mut tokens, &mut frames);
        }
        (tokens, frames)
    }

    /// One greedy pass; `keep` records the decoder before each token for
    /// the dictionary. `cancel` ends the pass early.
    fn greedy(
        &self,
        c: &Config,
        projected: &[f32],
        t: usize,
        banned: &[usize],
        keep: bool,
        cancel: Option<&Cancel>,
    ) -> Greedy {
        let dh = c.decoder_hidden;
        let mut state = DecoderState {
            hidden: vec![vec![0.0; dh]; c.decoder_layers],
            cell: vec![vec![0.0; dh]; c.decoder_layers],
        };
        let mut input = vec![0.0f32; dh];
        let mut joined = vec![0.0f32; 2 * dh];
        let mut dec = self.decoder_step(c, c.blank, &mut state, &mut input, &mut joined);
        let mut run = Greedy {
            tokens: Vec::new(),
            frames: Vec::new(),
            trail: Vec::new(),
        };
        let snapshot = |trail: &mut Vec<Snapshot>, state: &DecoderState, dec: &[f32], next| {
            if keep {
                trail.push(Snapshot {
                    state: state.clone(),
                    dec: dec.to_vec(),
                    next,
                });
            }
        };
        snapshot(&mut run.trail, &state, &dec, 0);
        let (mut frame, mut symbols) = (0usize, 0usize);
        let mut joint_in = vec![0.0f32; dh];
        let joint = self.joint.masked(banned);
        while frame < t && !cancel.is_some_and(Cancel::is_cancelled) {
            let enc = &projected[frame * dh..(frame + 1) * dh];
            for i in 0..dh {
                joint_in[i] = (enc[i] + dec[i]).max(0.0);
            }
            let logits = joint(&joint_in);
            let token = argmax(&logits[..c.vocab]);
            // RNNT has no durations: a token stays on its frame.
            let mut duration = match c.durations.is_empty() {
                true => 0,
                false => c.durations[argmax(&logits[c.vocab..])],
            };
            if token == c.blank {
                duration = duration.max(1);
            } else {
                run.tokens.push(token);
                run.frames.push(frame);
                dec = self.decoder_step(c, token, &mut state, &mut input, &mut joined);
                symbols += 1;
                if duration == 0 && symbols >= c.max_symbols {
                    duration = 1;
                }
                snapshot(&mut run.trail, &state, &dec, frame + duration);
            }
            if duration > 0 {
                symbols = 0;
            }
            frame += duration;
        }
        run
    }

    /// Replaces words of `tokens` with dictionary terms that the sound
    /// supports, the clearest wins first; a term takes the frame of the
    /// first word it replaces.
    fn write_terms(
        &self,
        c: &Config,
        dictionary: &Dictionary,
        heard: &Heard,
        tokens: &mut Vec<usize>,
        frames: &mut Vec<usize>,
    ) {
        let candidates = dictionary.candidates(tokens);
        let mut jobs: Vec<Job> = Vec::new();
        let mut job = |start: usize, spelling: &[usize], end: End| -> usize {
            let found = jobs
                .iter()
                .position(|j| j.start == start && j.tokens == spelling && j.end == end);
            found.unwrap_or_else(|| {
                jobs.push(Job {
                    start,
                    tokens: spelling.to_vec(),
                    end,
                });
                jobs.len() - 1
            })
        };
        let mut plans = Vec::new();
        for candidate in &candidates {
            let span = candidate.span.clone();
            let end = match tokens.get(span.end) {
                // A term ends within `SPAN_REACH` frames of the words it
                // replaces: a long pause after them is not scored.
                Some(&token) if frames[span.end] <= frames[span.end - 1] + SPAN_REACH => {
                    End::Token(token, frames[span.end])
                }
                _ => End::Close(heard.t.min(frames[span.end - 1] + SPAN_REACH)),
            };
            let (spellings, prior) = match candidate.check {
                Check::None => (Vec::new(), 0.0),
                Check::Capital => (vec![dictionary.written(candidate)], CAPITAL_PRIOR),
                Check::Sound => (
                    dictionary
                        .spellings(candidate)
                        .iter()
                        .map(Vec::as_slice)
                        .collect(),
                    dictionary.limit(candidate),
                ),
            };
            let words =
                (!spellings.is_empty()).then(|| job(span.start, &tokens[span.clone()], end));
            let terms: Vec<usize> = spellings.iter().map(|s| job(span.start, s, end)).collect();
            plans.push((words, terms, prior));
        }
        let scores = self.score(c, heard, frames, &jobs);
        let mut wins = Vec::new();
        for (candidate, (words, terms, prior)) in candidates.into_iter().zip(plans) {
            let gain = match words {
                None => f32::INFINITY,
                Some(words) => {
                    let term = terms
                        .iter()
                        .map(|&j| scores[j])
                        .fold(f32::NEG_INFINITY, f32::max);
                    term + prior - scores[words]
                }
            };
            if gain >= 0.0 {
                wins.push((gain, candidate));
            }
        }
        Self::apply_terms(dictionary, tokens, frames, wins);
    }

    /// Pure spelling changes need no decoder history or acoustic scores.
    #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
    pub(crate) fn apply_spelling(
        dictionary: &Dictionary,
        tokens: &mut Vec<usize>,
        frames: &mut Vec<usize>,
    ) -> bool {
        let candidates = dictionary.candidates(tokens);
        if candidates.iter().any(|c| c.check != Check::None) {
            return false;
        }
        if !candidates.is_empty() {
            let wins = candidates.into_iter().map(|c| (f32::INFINITY, c)).collect();
            Self::apply_terms(dictionary, tokens, frames, wins);
        }
        true
    }

    fn apply_terms(
        dictionary: &Dictionary,
        tokens: &mut Vec<usize>,
        frames: &mut Vec<usize>,
        mut wins: Vec<(f32, Candidate)>,
    ) {
        // A term that explains more of the words wins over a shorter one
        // inside it: "trip run time" is "Trit Runtime", not "Trit run time".
        wins.sort_by(|a, b| (b.1.span.len().cmp(&a.1.span.len())).then(b.0.total_cmp(&a.0)));
        let mut chosen: Vec<Candidate> = Vec::new();
        for (_, candidate) in wins {
            let free = chosen.iter().all(|other| {
                other.span.end <= candidate.span.start || candidate.span.end <= other.span.start
            });
            if free {
                chosen.push(candidate);
            }
        }
        chosen.sort_by_key(|candidate| std::cmp::Reverse(candidate.span.start));
        for candidate in chosen {
            let (span, term) = (candidate.span.clone(), dictionary.written(&candidate));
            let at = frames[span.start];
            frames.splice(span.clone(), std::iter::repeat_n(at, term.len()));
            tokens.splice(span, term.iter().copied());
        }
    }

    /// The log-probability of each job: that the decoder at its start emits
    /// its tokens and then reaches its end, summed over every alignment to
    /// the frames between (the TDT forward algorithm). Blanks move at least
    /// one frame; tokens may stay on theirs. All jobs share the decoder
    /// steps and one joint product, so each weight is read once. `frames`
    /// holds the frame of each token heard.
    fn score(&self, c: &Config, heard: &Heard, frames: &[usize], jobs: &[Job]) -> Vec<f32> {
        let dh = c.decoder_hidden;
        // A job starts where its start left the decoder, and within
        // `SPAN_REACH` of its first word: a long pause before the word would
        // add joint rows for every frame and every prefix.
        let first_frame = |start: usize| {
            heard.trail[start]
                .next
                .max(frames[start].saturating_sub(SPAN_REACH))
        };
        let spans: Vec<Option<(usize, usize, Option<usize>)>> = jobs
            .iter()
            .map(|job| {
                let from = first_frame(job.start);
                let (last, anchor) = match job.end {
                    End::Token(token, frame) => (frame, Some(token)),
                    End::Close(frame) => (frame, None),
                };
                (last >= from).then(|| (from, last - from, anchor))
            })
            .collect();
        let mut nodes: Vec<Node> = Vec::new();
        let mut index: HashMap<(usize, &[usize]), usize> = HashMap::new();
        let mut paths: Vec<Vec<usize>> = Vec::with_capacity(jobs.len());
        for (job, span) in jobs.iter().zip(&spans) {
            let Some((_, width, anchor)) = *span else {
                paths.push(Vec::new());
                continue;
            };
            let count = job.tokens.len();
            let mut path = Vec::with_capacity(count + 1);
            for u in 0..=count {
                let key = (job.start, &job.tokens[..u]);
                let node = *index.entry(key).or_insert_with(|| {
                    nodes.push(Node {
                        parent: path.last().copied(),
                        token: u.checked_sub(1).map(|p| job.tokens[p]),
                        start: job.start,
                        rows: 0,
                        base: 0,
                    });
                    nodes.len() - 1
                });
                let needed = rows(width, anchor);
                nodes[node].rows = nodes[node].rows.max(needed);
                path.push(node);
            }
            paths.push(path);
        }
        let mut outputs: Vec<Vec<f32>> = vec![Vec::new(); nodes.len()];
        let mut states: Vec<DecoderState> = vec![DecoderState::default(); nodes.len()];
        let mut pending: Vec<usize> = Vec::new();
        for (i, node) in nodes.iter().enumerate() {
            match node.parent {
                None => {
                    outputs[i] = heard.trail[node.start].dec.clone();
                    states[i] = heard.trail[node.start].state.clone();
                }
                Some(_) => pending.push(i),
            }
        }
        while !pending.is_empty() {
            let (ready, wait): (Vec<usize>, Vec<usize>) = pending
                .iter()
                .partition(|&&i| nodes[i].parent.is_some_and(|p| !outputs[p].is_empty()));
            if ready.is_empty() {
                break;
            }
            let step: Vec<usize> = ready.iter().filter_map(|&i| nodes[i].token).collect();
            let mut batch: Vec<DecoderState> = ready
                .iter()
                .filter_map(|&i| nodes[i].parent.map(|p| states[p].clone()))
                .collect();
            let out = self.decoder_steps(c, &step, &mut batch);
            for ((&i, state), row) in ready.iter().zip(batch).zip(out.chunks_exact(dh)) {
                states[i] = state;
                outputs[i] = row.to_vec();
            }
            pending = wait;
        }
        let mut input = Vec::new();
        let mut total = 0;
        for (node, output) in nodes.iter_mut().zip(&outputs) {
            let from = first_frame(node.start);
            node.base = total;
            total += node.rows;
            for f in from..from + node.rows {
                let enc = &heard.projected[f * dh..(f + 1) * dh];
                input.extend(enc.iter().zip(output).map(|(e, d)| (e + d).max(0.0)));
            }
        }
        let cols = c.vocab + c.durations.len();
        let mut logits = if total == 0 {
            Buf::scratch(0)
        } else {
            self.joint.forward(&input, total)
        };
        team::chunks_mut(&mut logits, cols, |_, row| {
            for &id in heard.banned {
                row[id] = f32::NEG_INFINITY;
            }
            let (token_part, duration_part) = row.split_at_mut(c.vocab);
            log_softmax(token_part);
            log_softmax(duration_part);
        });
        let row = |node: usize, f: usize| {
            let at = (nodes[node].base + f) * cols;
            logits[at..at + cols].split_at(c.vocab)
        };
        // RNNT: a blank moves one frame and a token none, both for certain.
        let rnnt = c.durations.is_empty();
        let rnnt_moves = [(0, 0.0), (1, 0.0)].into_iter().filter(|_| rnnt);
        let mut out = Vec::with_capacity(jobs.len());
        for ((job, span), path) in jobs.iter().zip(&spans).zip(&paths) {
            let Some((_, width, anchor)) = *span else {
                out.push(f32::NEG_INFINITY);
                continue;
            };
            let count = job.tokens.len();
            let at = |frame: usize, u: usize| frame * (count + 1) + u;
            let mut alpha = vec![f32::NEG_INFINITY; (width + 1) * (count + 1)];
            alpha[0] = 0.0;
            for (u, &node) in path.iter().enumerate() {
                let next = if u < count {
                    Some(job.tokens[u])
                } else {
                    anchor
                };
                for f in 0..rows(width, anchor) {
                    let here = alpha[at(f, u)];
                    if here == f32::NEG_INFINITY {
                        continue;
                    }
                    let (token_part, duration_part) = row(node, f);
                    let tdt = c
                        .durations
                        .iter()
                        .copied()
                        .zip(duration_part.iter().copied());
                    for (d, p) in tdt.chain(rnnt_moves.clone()) {
                        let target = if f + d <= width {
                            f + d
                        } else if anchor.is_some() {
                            continue;
                        } else {
                            width
                        };
                        if d > 0 {
                            let cell = &mut alpha[at(target, u)];
                            *cell = log_add(*cell, here + token_part[c.blank] + p);
                        }
                        if let (true, Some(id), true) = (u < count, next, d == 0 || !rnnt) {
                            let cell = &mut alpha[at(target, u + 1)];
                            *cell = log_add(*cell, here + token_part[id] + p);
                        }
                    }
                }
            }
            let end = alpha[at(width, count)];
            out.push(match anchor {
                Some(id) => end + row(path[count], width).0[id],
                None => end,
            });
        }
        out
    }
}

/// A decoder position shared by the jobs that reach it: their start and a
/// prefix of their tokens.
struct Node {
    parent: Option<usize>,
    /// The last token of the prefix; `None` at the start.
    token: Option<usize>,
    start: usize,
    /// Joint rows: the frames from the start that the jobs here cross.
    rows: usize,
    /// The first of those rows in the joint product.
    base: usize,
}

/// Joint rows of each step of a job: the frames it crosses, and the
/// anchor's own frame.
fn rows(width: usize, anchor: Option<usize>) -> usize {
    // Tokens may stay on the anchor's frame, before the anchor itself.
    if anchor.is_some() {
        width + 1
    } else {
        width
    }
}

/// Frames before the first word and after the last word of a span that its
/// sound check covers: 2 s.
const SPAN_REACH: usize = 25;

/// A spelling to score: from the decoder before token `start` of the
/// greedy pass, through `tokens`, to `end`.
struct Job {
    start: usize,
    tokens: Vec<usize>,
    end: End,
}

/// The tokens of one greedy pass, the encoder frame of each, and the
/// decoder before each (when kept).
struct Greedy {
    tokens: Vec<usize>,
    frames: Vec<usize>,
    trail: Vec<Snapshot>,
}

/// The decoder after a token, kept for the dictionary's sound check.
struct Snapshot {
    state: DecoderState,
    dec: Vec<f32>,
    /// The frame decoding moved to after the token.
    next: usize,
}

/// What one greedy decode heard, for scoring other words over its frames.
struct Heard<'a> {
    projected: &'a [f32],
    t: usize,
    banned: &'a [usize],
    /// `trail[i]`: the decoder before token `i`.
    trail: &'a [Snapshot],
}

/// Where a scored span ends: the next token heard and its frame, or the
/// end of the window.
#[derive(Clone, Copy, PartialEq, Eq)]
enum End {
    Token(usize, usize),
    /// Every path that reaches this frame, or goes past it, ends.
    Close(usize),
}

thread_local! {
    /// `log_softmax` scratch: a row of the joint, once per thread.
    static EXPS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn release_scratch() {
    crate::cpu::buf::discard(&EXPS);
}

fn log_softmax(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = EXPS.with(|exps| {
        let mut exps = exps.borrow_mut();
        exps.clear();
        exps.extend(values.iter().map(|v| v - max));
        activation::exp(&mut exps);
        exps.iter().sum()
    });
    let norm = max + sum.ln();
    values.iter_mut().for_each(|v| *v -= norm);
}

/// `ln(e^a + e^b)` without overflow.
fn log_add(a: f32, b: f32) -> f32 {
    let (high, low) = if a > b { (a, b) } else { (b, a) };
    if low == f32::NEG_INFINITY {
        return high;
    }
    high + (low - high).exp().ln_1p()
}

#[cfg(test)]
mod tests {
    use super::super::fastconformer::HeadKind;
    use super::*;
    use crate::config::Json;

    /// `verification/check.py` gives the best token and duration of each frame,
    /// and the text of the Lean model that is proved to be the one of the
    /// shaders too. Here the state of the network stays at zero and the joint
    /// network copies the frame, so the frames say what is best.
    #[test]
    fn verification_greedy_matches_the_model() {
        let Some(path) = std::env::var_os("TRIT_VERIFY_TRANSDUCER_EXPECTED") else {
            return;
        };
        let text = std::fs::read_to_string(path).unwrap();
        let numbers = |part: &str| -> Vec<usize> {
            part.split_whitespace()
                .map(|n| n.parse().unwrap())
                .collect()
        };
        let mut ran = 0;
        for line in text.lines() {
            let parts: Vec<Vec<usize>> = line.split('|').map(numbers).collect();
            let [timed, t, vocab, blanks, symbols, seed, mix] = parts[0][..] else {
                panic!("{line}")
            };
            if mix != 0 {
                // The best token depends on those before it: for the shaders.
                continue;
            }
            let durations: Vec<usize> = (0..5 * timed).collect();
            let config = serde_json::json!({
                "vocab_size": vocab, "blank_token_id": vocab - 1, "durations": durations,
                "max_symbols_per_step": symbols, "num_decoder_layers": 1,
                "decoder_hidden_size": vocab + 5,
                "encoder_config": {
                    "subsampling_factor": 8, "subsampling_conv_kernel_size": 3,
                    "subsampling_conv_stride": 2, "subsampling_conv_channels": 8,
                    "hidden_size": 8, "intermediate_size": 8, "num_attention_heads": 1,
                    "num_hidden_layers": 1, "num_mel_bins": 80, "conv_kernel_size": 9,
                },
            });
            let head = [HeadKind::Rnnt, HeadKind::Transducer][timed];
            let c = Config::parse(&Json::from_value(config), head).unwrap();
            let (dh, outputs) = (c.decoder_hidden, vocab + durations.len());
            let zeros = |n: usize, k: usize| Dense::new(vec![0.0; n * k], None, n, k).unwrap();
            let mut copy = vec![0.0; outputs * dh];
            for i in 0..outputs {
                copy[i * dh + i] = 1.0;
            }
            let transducer = Transducer {
                encoder_projector: zeros(dh, 8),
                embedding: zeros(vocab, dh),
                lstm: vec![Lstm {
                    gates: DecoderLayer::Dense(zeros(4 * dh, 2 * dh)),
                    bias: vec![0.0; 4 * dh],
                }],
                decoder_projector: DecoderLayer::Dense(zeros(dh, dh)),
                joint: DecoderLayer::Dense(Dense::new(copy, None, outputs, dh).unwrap()),
            };
            let hash = |seed: usize, frame: usize| {
                let x = seed * 13 + frame * 101;
                x * x % 65521 * 40503 % 65521
            };
            let mut projected = vec![0.0; t * dh];
            for (frame, row) in projected.chunks_exact_mut(dh).enumerate() {
                let h = hash(seed, frame);
                let blank = h % 10 < blanks;
                row[if blank { vocab - 1 } else { h / 10 % vocab }] = 1.0;
                row[vocab + hash(seed + 1, frame) / 7 % 5] = 1.0;
            }
            let (tokens, frames) = transducer.decode(&c, &projected, t, None, &[], None);
            assert_eq!(tokens, parts[1], "{line}");
            assert_eq!(frames, parts[2], "{line}");
            ran += 1;
        }
        assert!(ran > 100, "{ran} texts");
    }
}
