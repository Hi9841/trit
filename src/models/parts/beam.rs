//! Beam search for the decoder families, by the rules of one of the two
//! reference implementations (`Rules`). Both keep `width` live sequences
//! and feed them to the decoder as one batch per step.

use crate::cpu::{activation, buf::Buf};

/// Whose beam search to follow. They differ in which candidates they look
/// at, when an ended sequence counts, when they stop, and how they rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rules {
    /// OpenAI Whisper's `BeamSearchDecoder`: each live sequence offers its
    /// `width + 1` best tokens; candidates are walked best first, and an
    /// ended one counts while fewer than `width` live ones are kept; the
    /// search stops when `width` sequences have ended; the best has the
    /// highest log probability per text token. Blocked tokens are removed
    /// before the softmax.
    OpenAi,
    /// Transformers' `generate(num_beams=width)` with its defaults (length
    /// penalty 1, `early_stopping=False`): the `2 * width` best candidates
    /// of all live sequences; an ended one counts only among the first
    /// `width`, scored per generated token (end of text included); the
    /// search stops when `width` have ended and no live sequence can beat
    /// the worst of them. Blocked tokens are removed after the softmax.
    Transformers,
}

/// The tokens of the best sequence and its mean log probability per token
/// (end of text included, as OpenAI counts it).
pub struct Best {
    pub tokens: Vec<usize>,
    pub log_probability: f32,
}

struct Live<S> {
    tokens: Vec<usize>,
    score: f32,
    state: S,
    /// The best next tokens and their scores, best first: filled by the
    /// beam's task of a step. The caller gives it its room, so the task
    /// allocates nothing.
    offers: Vec<(usize, f32)>,
}

/// An ended sequence: its tokens (end of text not included), the sum of
/// its log probabilities, and its rank score.
struct Ended {
    tokens: Vec<usize>,
    sum: f32,
    rank: f32,
}

/// Output of one batched beam step: either full `beams x vocab` logits or
/// pre-scored per-beam `(token_id, log_prob)` offers fused inside a GPU kernel.
pub enum StepOut {
    Logits(Buf),
    #[cfg(all(
        feature = "gpu",
        target_pointer_width = "64",
        any(windows, unix),
        not(target_vendor = "apple")
    ))]
    Offers(Vec<Vec<(usize, f32)>>),
}

/// Searches with `width` beams by `rules` from `state`, whose next-token
/// logits are `logits`, for at most `limit` tokens. `mask(scores, tokens)`
/// blocks the tokens a sequence may not take next; `step(states, tokens)`
/// feeds `tokens[i]` to `states[i]`, all beams as one batch (the weights are
/// read once per step), and returns their next logits packed as `beams x vocab`
/// in one contiguous buffer. `S` is the decoder's own state (its self-attention
/// caches), cloned when a beam splits.
pub fn search<S: Clone + Send>(
    (width, rules): (usize, Rules),
    (state, logits): (S, Buf),
    (limit, eos): (usize, usize),
    mask: impl Fn(&mut [f32], &[usize]) + Sync,
    mut step: impl FnMut(&mut [S], &[usize]) -> Buf,
) -> Best {
    search_fused(
        (width, rules),
        (state, logits),
        (limit, eos),
        mask,
        |states, tokens, _| StepOut::Logits(step(states, tokens)),
    )
}

/// Step-by-step beam search state so a caller can drive several windows in
/// lockstep through a shared batched GPU decoder step.
pub struct Search<S> {
    width: usize,
    rules: Rules,
    limit: usize,
    eos: usize,
    vocab: usize,
    offered: usize,
    generated: usize,
    live: Vec<Live<S>>,
    ended: Vec<Ended>,
    candidates: Vec<(f32, usize, usize)>,
    kept: Vec<(usize, usize, f32)>,
    uses: Vec<usize>,
    fed: Vec<usize>,
    states: Vec<S>,
    parents: Vec<Option<(Vec<usize>, S)>>,
    children: Vec<Vec<usize>>,
    spare: Vec<(Vec<usize>, S)>,
    offer_pool: Vec<Vec<(usize, f32)>>,
}

impl<S: Clone + Send> Search<S> {
    pub fn new((width, rules): (usize, Rules), state: S, (limit, eos): (usize, usize)) -> Self {
        // Each parent has at most one EOS. Beyond width + 1, at least width
        // live siblings already outrank a token, and it cannot end in the top width.
        let offered = width + 1;
        let mut live = Vec::with_capacity(width);
        live.push(Live {
            tokens: Vec::with_capacity(limit.min(64)),
            score: 0.0,
            state,
            offers: Vec::with_capacity(offered + 1),
        });
        Self {
            width,
            rules,
            limit,
            eos,
            vocab: 0,
            offered,
            generated: 0,
            live,
            ended: Vec::with_capacity(width * 2),
            candidates: Vec::with_capacity(width * offered),
            kept: Vec::with_capacity(width),
            uses: Vec::with_capacity(width),
            fed: Vec::with_capacity(width),
            states: Vec::with_capacity(width),
            parents: Vec::with_capacity(width),
            children: Vec::with_capacity(width),
            spare: Vec::with_capacity(width),
            offer_pool: Vec::with_capacity(width),
        }
    }

    /// Consumes the initial prompt logits. Returns true when a decoder step
    /// is pending in `pending()`, or false when the search is already done.
    pub fn start(&mut self, logits: Buf, mask: &(impl Fn(&mut [f32], &[usize]) + Sync)) -> bool {
        self.vocab = logits.len();
        if self.vocab == 0 || self.limit == 0 {
            self.live.clear();
            return false;
        }
        self.process(StepOut::Logits(logits), mask)
    }

    /// Active beam states, next input tokens, and top-K count for the next
    /// batched decoder step.
    pub fn pending(&mut self) -> (&mut [S], &[usize], usize) {
        (&mut self.states, &self.fed, self.offered)
    }

    /// Advances the search with the decoder output for `pending()`. Returns
    /// true when another step is needed, or false when the search has ended.
    pub fn advance(
        &mut self,
        step_out: StepOut,
        mask: &(impl Fn(&mut [f32], &[usize]) + Sync),
    ) -> bool {
        for ((&(_, _, score), state), tokens) in self
            .kept
            .iter()
            .zip(self.states.drain(..))
            .zip(self.children.drain(..))
        {
            let offers = self
                .offer_pool
                .pop()
                .unwrap_or_else(|| Vec::with_capacity(self.offered + 1));
            self.live.push(Live {
                tokens,
                score,
                state,
                offers,
            });
        }
        self.generated += 1;
        if self.generated >= self.limit {
            return false;
        }
        self.process(step_out, mask)
    }

    fn process(
        &mut self,
        step_out: StepOut,
        mask: &(impl Fn(&mut [f32], &[usize]) + Sync),
    ) -> bool {
        let last = self.generated + 1 == self.limit;
        match step_out {
            StepOut::Logits(mut step_logits) => {
                assert_eq!(step_logits.len(), self.live.len() * self.vocab);
                let scores = crate::prof::span(crate::prof::Stage::BeamScores);
                let logits_ptr = crate::cpu::team::SendPtr::new(&mut step_logits);
                let (vocab, rules, offered) = (self.vocab, self.rules, self.offered);
                crate::cpu::team::chunks_mut(&mut self.live, 1, |b, beam| {
                    let beam = &mut beam[0];
                    // SAFETY: each task owns a disjoint `vocab`-wide row of `step_logits`,
                    // which outlives `chunks_mut`.
                    let row = unsafe { logits_ptr.slice_mut(b * vocab, vocab) };
                    let (max, log_sum) = match rules {
                        Rules::OpenAi => {
                            mask(row, &beam.tokens);
                            log_sum_exp(row)
                        }
                        Rules::Transformers => {
                            let normalizer = log_sum_exp(row);
                            mask(row, &beam.tokens);
                            normalizer
                        }
                    };
                    top(row, offered, &mut beam.offers);
                    let score = beam.score;
                    for (_, logit) in &mut beam.offers {
                        *logit = score + ((*logit - max) - log_sum);
                    }
                });
                scores.end();
                drop(step_logits);
            }
            #[cfg(all(
                feature = "gpu",
                target_pointer_width = "64",
                any(windows, unix),
                not(target_vendor = "apple")
            ))]
            StepOut::Offers(offers_per_beam) => {
                assert_eq!(offers_per_beam.len(), self.live.len());
                for (beam, offers) in self.live.iter_mut().zip(offers_per_beam) {
                    let score = beam.score;
                    beam.offers.clear();
                    beam.offers
                        .extend(offers.into_iter().map(|(tok, lp)| (tok, score + lp)));
                }
            }
        }
        self.candidates.clear();
        for (b, beam) in self.live.iter().enumerate() {
            self.candidates
                .extend(beam.offers.iter().map(|(token, score)| (*score, b, *token)));
        }
        self.candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        // (beam, token, score) of the sequences that go on.
        self.kept.clear();
        match self.rules {
            Rules::OpenAi => {
                for &(score, b, token) in &self.candidates {
                    if token == self.eos {
                        if self.ended.len() < self.width {
                            let tokens = self.live[b].tokens.clone();
                            let rank = score / tokens.len().max(1) as f32;
                            self.ended.push(Ended {
                                tokens,
                                sum: score,
                                rank,
                            });
                        }
                        continue;
                    }
                    self.kept.push((b, token, score));
                    if self.kept.len() == self.width {
                        break;
                    }
                }
            }
            Rules::Transformers => {
                for (place, &(score, b, token)) in
                    self.candidates.iter().take(2 * self.width).enumerate()
                {
                    // At the token limit every candidate ends.
                    let ends = token == self.eos || last;
                    if ends && place < self.width {
                        let mut tokens = self.live[b].tokens.clone();
                        if token != self.eos {
                            tokens.push(token);
                        }
                        let rank = score / (self.live[b].tokens.len() + 1) as f32;
                        self.ended.push(Ended {
                            tokens,
                            sum: score,
                            rank,
                        });
                    }
                    if !ends && self.kept.len() < self.width {
                        self.kept.push((b, token, score));
                    }
                }
                self.ended.sort_by(|a, b| b.rank.total_cmp(&a.rank));
                self.ended.truncate(self.width);
            }
        }
        let done = match self.rules {
            Rules::OpenAi => self.ended.len() >= self.width,
            // No live sequence can beat the worst ended one: the best live
            // score per token, if no later token cost anything.
            Rules::Transformers => {
                self.ended.len() >= self.width
                    && self.kept.first().is_none_or(|&(b, _, score)| {
                        score / (self.live[b].tokens.len() + 1) as f32
                            <= self.ended[self.width - 1].rank
                    })
            }
        };
        if self.kept.is_empty() {
            if self.ended.is_empty() {
                self.live.clear();
            }
            return false;
        }
        if done || last {
            // The search ends after this iteration: if nothing ended (token
            // limit reached, or zero-width OpenAI), record the kept selections
            // without cloning decoder state or running a discarded `step`.
            if self.ended.is_empty() {
                let parents: Vec<Vec<usize>> = std::mem::take(&mut self.live)
                    .into_iter()
                    .map(|beam| beam.tokens)
                    .collect();
                self.ended = self
                    .kept
                    .iter()
                    .map(|&(b, token, score)| {
                        let mut tokens = parents[b].clone();
                        tokens.push(token);
                        Ended {
                            rank: score / tokens.len().max(1) as f32,
                            sum: score,
                            tokens,
                        }
                    })
                    .collect();
            }
            return false;
        }
        // A sequence that goes on in one beam gives its state and token vec to
        // that beam. Only a sequence that splits is copied.
        self.uses.clear();
        self.uses.resize(self.live.len(), 0);
        for &(b, _, _) in &self.kept {
            self.uses[b] += 1;
        }
        self.parents.clear();
        self.spare.clear();
        for (b, beam) in self.live.drain(..).enumerate() {
            self.offer_pool.push(beam.offers);
            let parent = (beam.tokens, beam.state);
            if self.uses[b] == 0 {
                self.spare.push(parent);
                self.parents.push(None);
            } else {
                self.parents.push(Some(parent));
            }
        }
        self.fed.clear();
        for &(b, token, _) in &self.kept {
            self.uses[b] -= 1;
            let (mut tokens, state) = if self.uses[b] == 0 {
                self.parents[b].take().expect("last use of live parent")
            } else {
                let _span = crate::prof::span(crate::prof::Stage::BeamClone);
                let (source, state) = self.parents[b].as_ref().expect("split live parent");
                // An eliminated beam has cache buffers of exactly the right shape.
                if let Some((mut tokens, mut cache)) = self.spare.pop() {
                    tokens.clone_from(source);
                    cache.clone_from(state);
                    (tokens, cache)
                } else {
                    (source.clone(), state.clone())
                }
            };
            tokens.push(token);
            self.children.push(tokens);
            self.states.push(state);
            self.fed.push(token);
        }
        true
    }

    pub fn finish(mut self) -> Best {
        if self.ended.is_empty() {
            self.ended = self
                .live
                .into_iter()
                .map(|l| Ended {
                    rank: l.score / l.tokens.len().max(1) as f32,
                    sum: l.score,
                    tokens: l.tokens,
                })
                .collect();
        }
        self.ended
            .into_iter()
            .max_by(|a, b| a.rank.total_cmp(&b.rank))
            .map(|best| Best {
                log_probability: best.sum / (best.tokens.len() + 1) as f32,
                tokens: best.tokens,
            })
            .unwrap_or(Best {
                tokens: Vec::new(),
                log_probability: 0.0,
            })
    }
}

/// Like `search`, but allows `step` to return pre-masked, log-softmaxed top-`offered`
/// offers directly (skipping the full vocabulary DtoH copy and CPU `BeamScores` pass).
pub fn search_fused<S: Clone + Send>(
    (width, rules): (usize, Rules),
    (state, logits): (S, Buf),
    (limit, eos): (usize, usize),
    mask: impl Fn(&mut [f32], &[usize]) + Sync,
    mut step: impl FnMut(&mut [S], &[usize], usize) -> StepOut,
) -> Best {
    let mut search = Search::new((width, rules), state, (limit, eos));
    if search.start(logits, &mask) {
        loop {
            let out = {
                let (states, fed, offered) = search.pending();
                let _span = crate::prof::span(crate::prof::Stage::BeamStep);
                step(states, fed, offered)
            };
            if !search.advance(out, &mask) {
                break;
            }
        }
    }
    search.finish()
}

/// The maximum of `logits` and `log sum exp(logits - max)`, so that
/// `log softmax(x) = (x - max) - log_sum`. Sums exponentials directly from
/// `logits` in 16 SIMD lanes without writing a vocabulary-sized buffer.
pub(crate) fn log_sum_exp(logits: &[f32]) -> (f32, f32) {
    let max = activation::max(logits);
    (max, activation::exp_sum(logits, max).ln())
}

multiversion! {
    /// The `count` largest values with their indices, largest first, in `best`,
    /// which has room for `count + 1`. Minus infinity (a blocked token) is not
    /// a value.
    pub(crate) fn top(values: &[f32], count: usize, best: &mut Vec<(usize, f32)>) {
        /// Nearly every block of a vocabulary has no value above the current
        /// floor; one branchless vector scan over 32 values skips it.
        const BLOCK: usize = 32;
        best.clear();
        if count == 0 {
            return;
        }
        let (blocks, tail) = values.as_chunks::<BLOCK>();
        for (block, part) in blocks.iter().enumerate() {
            let floor = match best.len() == count {
                true => best[count - 1].1,
                false => f32::NEG_INFINITY,
            };
            if floor.is_nan()
                || part
                    .iter()
                    .fold(false, |hit, &v| hit | (v > floor) | v.is_nan())
            {
                offer(block * BLOCK, part, count, best);
            }
        }
        offer(blocks.len() * BLOCK, tail, count, best);
    }
}

/// Puts the values of `part`, whose indices start at `from`, into `best`:
/// the `count` largest so far, largest first.
#[inline(always)]
fn offer(from: usize, part: &[f32], count: usize, best: &mut Vec<(usize, f32)>) {
    for (i, &v) in part.iter().enumerate() {
        if v == f32::NEG_INFINITY || (best.len() == count && v <= best[count - 1].1) {
            continue;
        }
        let at = best.partition_point(|(_, b)| *b >= v);
        best.insert(at, (from + i, v));
        best.truncate(count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `verification/check.py` gives the texts of searches over all tokens,
    /// from the Lean model that is proved to give the same with `width + 1`
    /// tokens of each beam, and the best tokens of rows of logits.
    #[test]
    fn verification_search_matches_the_model() {
        let Some(path) = std::env::var_os("TRIT_VERIFY_BEAM_EXPECTED") else {
            return;
        };
        let text = std::fs::read_to_string(path).unwrap();
        let numbers = |part: &str| -> Vec<usize> {
            part.split_whitespace()
                .map(|n| n.parse().unwrap())
                .collect()
        };
        let mut ran = [0, 0];
        for line in text.lines() {
            let (kind, rest) = line.split_once(' ').unwrap();
            let parts: Vec<Vec<usize>> = rest.split('|').map(numbers).collect();
            if kind == "top" {
                let [vocab, count, seed, divisor] = parts[0][..] else {
                    panic!("{line}")
                };
                let row: Vec<f32> = (0..vocab)
                    .map(|t| match divisor > 0 && (t + seed) % divisor == 0 {
                        true => f32::NEG_INFINITY,
                        false => -((seed * t * t % 11) as f32),
                    })
                    .collect();
                let mut best = Vec::new();
                top(&row, count, &mut best);
                let best: Vec<usize> = best.iter().map(|(token, _)| *token).collect();
                assert_eq!(best, parts[1], "{line}");
                ran[1] += 1;
                continue;
            }
            let [rules, width, vocab, limit, blocks, seed, eos] = parts[0][..] else {
                panic!("{line}")
            };
            let rules = [Rules::Transformers, Rules::OpenAi][rules];
            // One token is certain, so the log of the sum is 0, and the
            // others have one of seven scores.
            let hash = |history: &[usize]| {
                let next = |h: usize, token: &usize| (h * 31 + token + 7) % 65521;
                history.iter().fold(seed, next)
            };
            let logits = |history: &[usize]| {
                let h = hash(history);
                (0..vocab).map(move |token| match token == h % vocab {
                    true => 0.0,
                    false => -((32 + 8 * ((h * (token + 3) * 17 + token * token * 5) % 7)) as f32),
                })
            };
            let mask = |scores: &mut [f32], history: &[usize]| {
                let h = hash(history);
                for (token, score) in scores.iter_mut().enumerate() {
                    let certain = token == h % vocab && rules == Rules::OpenAi;
                    if blocks > 0 && (token + h).is_multiple_of(blocks) && !certain {
                        *score = f32::NEG_INFINITY;
                    }
                }
            };
            let buf = |values: Vec<f32>| {
                let mut buf = Buf::scratch(values.len());
                buf.copy_from_slice(&values);
                buf
            };
            let best = search(
                (width, rules),
                (Vec::new(), buf(logits(&[]).collect())),
                (limit, eos),
                mask,
                |histories: &mut [Vec<usize>], tokens| {
                    for (history, &token) in histories.iter_mut().zip(tokens) {
                        history.push(token);
                    }
                    buf(histories.iter().flat_map(|h| logits(h)).collect())
                },
            );
            assert_eq!(best.tokens, parts[1], "{line}");
            assert_eq!(
                best.log_probability.to_bits() as usize,
                parts[2][0],
                "{line}"
            );
            ran[0] += 1;
        }
        assert!(ran[0] > 200 && ran[1] > 100, "{ran:?}");
    }

    #[test]
    fn split_replaces_the_discarded_beams_history() {
        let mut logits = Buf::zeroed(4);
        logits[2..].fill(-20.0);
        let mut steps = 0;
        search(
            (2, Rules::Transformers),
            (Vec::<usize>::new(), logits),
            (3, 3),
            |_, _| {},
            |states, tokens| {
                assert_eq!(tokens, &[0, 1]);
                if steps == 1 {
                    assert_eq!(states, &[vec![0], vec![0]]);
                }
                for (state, &token) in states.iter_mut().zip(tokens) {
                    state.push(token);
                }
                steps += 1;
                // Two equally good continuations from parent zero both beat
                // the uniform distribution of the other parent.
                let mut next = Buf::zeroed(8);
                next[2..4].fill(-20.0);
                next
            },
        );
        assert_eq!(steps, 2);
    }

    #[test]
    fn transformers_keeps_the_last_live_sibling_after_eos() {
        // EOS wins the first tie. The third live sibling can still win
        // after length normalization if its next token is certain.
        let mut logits = Buf::zeroed(6);
        logits[4..].fill(f32::NEG_INFINITY);
        let best = search_fused(
            (3, Rules::Transformers),
            ((), logits),
            (2, 0),
            |_, _| {},
            |_, tokens, offered| {
                assert_eq!(offered, 4);
                assert_eq!(tokens, &[1, 2, 3]);
                let mut next = Buf::zeroed(18);
                next[13..].fill(f32::NEG_INFINITY);
                StepOut::Logits(next)
            },
        );
        assert_eq!(best.tokens, [3]);
    }
}
