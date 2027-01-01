//! Dictionary terms for the TDT decoder, checked against the sound.
//!
//! Greedy decoding runs without help. Then each run of words spelled close
//! to a term (a few letters apart, or the same letters split or cased
//! another way) is a candidate. The joint network scores the words it heard
//! and the term over the same frames (`Tdt::score`), and the term
//! replaces the words when it loses by less than `Dictionary::limit`.
//! Speech that does not sound like the term keeps its own words, however
//! close the spelling.

use crate::models::parts::logit_bias::BiasWeights;
use crate::text::sentencepiece::{Tokenizer, WORD_START};
use std::collections::HashMap;
use std::ops::Range;

/// The longest run of heard words that one term may replace.
const MAX_SPAN_WORDS: usize = 4;
/// Terms shorter than this replace only the same letters: "Go" must not
/// replace "so", whatever the sound.
const MIN_FUZZY_LETTERS: usize = 4;
/// The words heard have at least this share of the letters of the term,
/// and the term of theirs.
const MIN_LENGTH_RATIO: f32 = 0.7;
/// Terms tried on one run of words, the closest first.
const TERMS_PER_SPAN: usize = 2;
/// Longer terms are skipped: no name is this long, and the merges of
/// `Tokenizer::encode` take time with the square of a word's length (one
/// term of 10,000 letters took 2 s to set).
pub(crate) const MAX_TERM_CHARS: usize = 100;
/// Sound checks per window, the closest spellings first.
const MAX_CANDIDATES: usize = 16;
/// The sound cannot tell "rust" from "Rust". A term that adds only a first
/// capital is written when the model gives the capital nearly the same
/// log-probability: "figma" becomes "Figma", but "go" stays "go".
pub const CAPITAL_PRIOR: f32 = 3.0;
/// The decoder finds every rare name unlikely, the more so the longer it is:
/// a term said right loses to the words heard by about 2 per letter ("Deno"
/// 6, "Trit Runtime" 13). A far spelling gets less room. Fitted on the names,
/// tech, accent, and LibriSpeech sets (`desktop/bench/terms.py` in the TDT repository).
const LIMIT_BASE: f32 = 4.0;
const LIMIT_PER_LETTER: f32 = 2.0;
const LIMIT_PER_DISTANCE: f32 = 30.0;

pub struct Dictionary {
    terms: Vec<Term>,
    /// Per token id: the piece without its word-start mark.
    text: Vec<String>,
    /// Per token id: lowercase letters and digits of the piece.
    keys: Vec<Vec<char>>,
    starts: Vec<bool>,
    /// How far the spelling heard may be from a term (0 the same, 1 nothing
    /// alike) for a sound check.
    distance: f32,
}

struct Term {
    tokens: Vec<usize>,
    /// Spellings to score the sound with: as written, and lowercase, which
    /// the model writes more often ("trit runtime" for "Trit Runtime").
    spellings: Vec<Vec<usize>>,
    key: Vec<char>,
    words: Vec<String>,
}

#[derive(Debug, PartialEq)]
pub struct Candidate {
    /// Token indices of the words heard.
    pub span: Range<usize>,
    term: usize,
    pub check: Check,
    distance: f32,
}

/// What decides whether a term replaces the words heard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Check {
    /// The same letters, cased or split the way only the term spells them
    /// ("web socket" for "WebSocket", "PNPM" for "pnpm"): always written.
    None,
    /// Only first capitals differ: `CAPITAL_PRIOR` against the term as written.
    Capital,
    /// Other spellings: `Dictionary::limit` against the best spelling of the term.
    Sound,
}

/// One word of the transcript: its tokens without trailing punctuation.
struct Word {
    tokens: Range<usize>,
    /// The next word starts right after these tokens: no punctuation between.
    joined: bool,
}

impl Dictionary {
    /// The dictionary of `terms`, with the terms the tokenizer cannot spell;
    /// `None` when no term is left.
    pub fn build(
        tokenizer: &Tokenizer,
        terms: &[String],
        weights: BiasWeights,
    ) -> (Option<Self>, Vec<String>) {
        let text: Vec<String> = (0..tokenizer.len())
            .map(|id| tokenizer.piece(id).replace(WORD_START, ""))
            .collect();
        let keys = text.iter().map(|piece| key(piece)).collect();
        // A later term with the same letters replaces an earlier one.
        let mut seen: HashMap<Vec<char>, usize> = HashMap::new();
        let mut skipped = Vec::new();
        let mut entries: Vec<Term> = Vec::new();
        for term in terms.iter().map(|t| t.trim()).filter(|t| !t.is_empty()) {
            let tokens = (term.chars().count() <= MAX_TERM_CHARS)
                .then(|| tokenizer.encode(term))
                .flatten();
            match tokens {
                Some(tokens) if !tokens.is_empty() => {
                    let mut spellings = vec![tokens.clone()];
                    if let Some(lower) = tokenizer.encode(&term.to_lowercase()) {
                        if lower != tokens {
                            spellings.push(lower);
                        }
                    }
                    let entry = Term {
                        spellings,
                        tokens,
                        key: key(term),
                        words: term.split_whitespace().map(str::to_string).collect(),
                    };
                    match seen.get(&entry.key) {
                        Some(&at) => entries[at] = entry,
                        None => {
                            seen.insert(entry.key.clone(), entries.len());
                            entries.push(entry);
                        }
                    }
                }
                _ => skipped.push(term.to_string()),
            }
        }
        let dictionary = Self {
            terms: entries,
            text,
            keys,
            starts: tokenizer.word_starts(),
            distance: weights.distance,
        };
        (
            (!dictionary.terms.is_empty()).then_some(dictionary),
            skipped,
        )
    }

    /// Runs of words in `tokens` that a term may replace, closest first.
    pub fn candidates(&self, tokens: &[usize]) -> Vec<Candidate> {
        let words = self.words(tokens);
        let mut out = Vec::new();
        let mut cost_row = Vec::new();
        for first in 0..words.len() {
            let mut heard: Vec<char> = Vec::new();
            for last in first..words.len().min(first + MAX_SPAN_WORDS) {
                if last > first && !words[last - 1].joined {
                    break;
                }
                for &token in &tokens[words[last].tokens.clone()] {
                    heard.extend_from_slice(self.key(token));
                }
                let span = words[first].tokens.start..words[last].tokens.end;
                let count = last - first + 1;
                // Words that spell one term are not another term: "rust"
                // is "Rust", not "REST". No two terms have the same key.
                let spelled_term = self.terms.iter().position(|term| heard == term.key);
                let possible_terms = spelled_term.map_or(0..self.terms.len(), |i| i..i + 1);
                for index in possible_terms {
                    let term = &self.terms[index];
                    // "trip run time" may be "Trit Runtime"; "data dog" "Datadog".
                    if count + 1 < term.words.len() || count > term.words.len() + 2 {
                        continue;
                    }
                    if tokens[span.clone()] == term.tokens[..] {
                        continue;
                    }
                    let candidate = if spelled_term.is_some() {
                        match self.same_letters(tokens, &words[first..=last], term) {
                            Some(check) => Candidate {
                                span: span.clone(),
                                term: index,
                                check,
                                distance: 0.0,
                            },
                            None => continue,
                        }
                    } else {
                        // A word heard wrong still starts with the sound of
                        // the term: "Dino" for "Deno", "Cotlin" for "Kotlin".
                        if term.key.len() < MIN_FUZZY_LETTERS || swap(heard[0], term.key[0]) >= 1.0
                        {
                            continue;
                        }
                        // The term with an ending is another word: "notions"
                        // is not "Notion".
                        if inflected(&heard, &term.key) {
                            continue;
                        }
                        // About as long as the term: "to" is never "Tokio".
                        let longest = heard.len().max(term.key.len()) as f32;
                        if (heard.len().min(term.key.len()) as f32) < MIN_LENGTH_RATIO * longest {
                            continue;
                        }
                        let distance =
                            spelling_distance(&heard, &term.key, &mut cost_row) / longest;
                        if distance > self.distance {
                            continue;
                        }
                        Candidate {
                            span: span.clone(),
                            term: index,
                            check: Check::Sound,
                            distance,
                        }
                    };
                    out.push(candidate);
                }
            }
        }
        out.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        // Only the closest run of words for each term ("promises", not also
        // "promises the"), and the closest terms for each run.
        let mut kept: Vec<Candidate> = Vec::new();
        for candidate in out {
            let overlaps = |other: &&Candidate| {
                other.span.start < candidate.span.end && candidate.span.start < other.span.end
            };
            let same_term = kept
                .iter()
                .filter(overlaps)
                .any(|k| k.term == candidate.term);
            let same_span = kept.iter().filter(|k| k.span == candidate.span).count();
            if !same_term && same_span < TERMS_PER_SPAN && kept.len() < MAX_CANDIDATES {
                kept.push(candidate);
            }
        }
        kept
    }

    pub fn pieces(&self) -> std::collections::HashSet<usize> {
        self.terms
            .iter()
            .flat_map(|term| term.spellings.iter().flatten().copied())
            .collect()
    }

    pub fn written(&self, candidate: &Candidate) -> &[usize] {
        &self.terms[candidate.term].tokens
    }

    /// How much log-probability a sound-checked term may lose by to the
    /// words heard and still replace them.
    pub fn limit(&self, candidate: &Candidate) -> f32 {
        let letters = self.terms[candidate.term].key.len() as f32;
        LIMIT_BASE + LIMIT_PER_LETTER * letters - LIMIT_PER_DISTANCE * candidate.distance
    }

    pub fn spellings(&self, candidate: &Candidate) -> &[Vec<usize>] {
        &self.terms[candidate.term].spellings
    }

    /// How to check heard words with the same letters as `term`; `None` to
    /// keep the words.
    fn same_letters(&self, tokens: &[usize], words: &[Word], term: &Term) -> Option<Check> {
        let heard: Vec<String> = words
            .iter()
            .map(|w| {
                w.tokens
                    .clone()
                    .map(|i| self.text[tokens[i]].as_str())
                    .collect()
            })
            .collect();
        let inner_capitals = |word: &str| word.chars().skip(1).any(char::is_uppercase);
        if heard.len() != term.words.len()
            || heard.iter().zip(&term.words).any(|(h, w)| key(h) != key(w))
        {
            // Split or joined another way. "web socket" is "WebSocket", but
            // "ray cast" may be words and not "Raycast": the sound decides.
            let camel = term.words.iter().any(|w| inner_capitals(w));
            return Some(if camel { Check::None } else { Check::Sound });
        }
        let mut check = None;
        for (heard, written) in heard.iter().zip(&term.words) {
            if heard == written {
                continue;
            }
            let (h, w) = (heard.chars().skip(1), written.chars().skip(1));
            if !h.eq(w) || inner_capitals(written) {
                // "PNPM" for "pnpm", "Graphql" for "GraphQL".
                check = Some(Check::None);
                continue;
            }
            // Only the first letter differs. Never lowercase it: it may
            // start a sentence.
            if !written.chars().next().is_some_and(char::is_uppercase) {
                return None;
            }
            check = check.or(Some(Check::Capital));
        }
        check
    }

    /// The letters of `token`. An id past the tables has none.
    fn key(&self, token: usize) -> &[char] {
        self.keys.get(token).map_or(&[], Vec::as_slice)
    }

    /// The words of `tokens`, each without its trailing punctuation.
    fn words(&self, tokens: &[usize]) -> Vec<Word> {
        let mut words: Vec<Word> = Vec::new();
        // The last word may still grow: no piece that starts a word came
        // after it. A quote that starts a word ("▁'") ends it too.
        let mut open = false;
        for (i, &token) in tokens.iter().enumerate() {
            let letters = !self.key(token).is_empty();
            if self.starts.get(token).copied().unwrap_or(false) {
                open = false;
            }
            match words.last_mut() {
                // Letters after punctuation without a space ("Node.js") join the word.
                Some(word) if open && letters => {
                    word.tokens.end = i + 1;
                    word.joined = true;
                }
                Some(word) if open => word.joined = false,
                _ if letters => {
                    words.push(Word {
                        tokens: i..i + 1,
                        joined: true,
                    });
                    open = true;
                }
                _ => {
                    if let Some(word) = words.last_mut() {
                        word.joined = false;
                    }
                }
            }
        }
        words
    }
}

fn key(text: &str) -> Vec<char> {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// `heard` is `term` with an English ending: "notions" for "Notion". A
/// doubled last "s" is a misspelling, not a plural: "postgress".
fn inflected(heard: &[char], term: &[char]) -> bool {
    match heard.strip_prefix(term) {
        Some(['s']) => term.last() != Some(&'s'),
        Some(['e', 's'] | ['e', 'd'] | ['i', 'n', 'g'] | ['e', 'r'] | ['e', 'r', 's']) => true,
        _ => false,
    }
}

/// Edit distance where letters that sound alike cost half: vowels for each
/// other, pairs such as c and k, and a vowel or h in or out. `cost_row` is
/// room for the costs, which the calls reuse.
fn spelling_distance(a: &[char], b: &[char], cost_row: &mut Vec<f32>) -> f32 {
    // A cheapest edit can always keep equal letters x at the ends. To drop
    // one x and pair the other with a letter y costs gap(x) + swap(x, y),
    // which is at least gap(y): what y costs when both x are kept.
    let same_start = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let (a, b) = (&a[same_start..], &b[same_start..]);
    let same_end = a
        .iter()
        .rev()
        .zip(b.iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let (a, b) = (&a[..a.len() - same_end], &b[..b.len() - same_end]);

    cost_row.clear();
    cost_row.push(0.0);
    for (j, &y) in b.iter().enumerate() {
        cost_row.push(cost_row[j] + gap(y));
    }
    for &x in a {
        let mut diagonal = cost_row[0];
        let drop_x = gap(x);
        cost_row[0] += drop_x;
        for (j, &y) in b.iter().enumerate() {
            let without_x = cost_row[j + 1];
            cost_row[j + 1] = (diagonal + swap(x, y))
                .min(without_x + drop_x)
                .min(cost_row[j] + gap(y));
            diagonal = without_x;
        }
    }
    cost_row[b.len()]
}

/// The cost of `c` in or out.
fn gap(c: char) -> f32 {
    if matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y' | 'h' | 'w') {
        0.5
    } else {
        1.0
    }
}

/// The cost of `x` where `y` is spelled: 0 the same, 0.5 alike, 1 apart.
fn swap(x: char, y: char) -> f32 {
    if x == y {
        return 0.0;
    }
    let vowel = |c: char| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
    const ALIKE: [(char, char); 11] = [
        ('c', 'k'),
        ('c', 's'),
        ('k', 'q'),
        ('s', 'z'),
        ('d', 't'),
        ('b', 'p'),
        ('f', 'v'),
        ('m', 'n'),
        ('g', 'j'),
        ('g', 'k'),
        ('x', 's'),
    ];
    if (vowel(x) && vowel(y)) || ALIKE.contains(&(x, y)) || ALIKE.contains(&(y, x)) {
        0.5
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn distance(heard: &str, term: &str) -> f32 {
        let chars = |text: &str| text.chars().collect::<Vec<_>>();
        spelling_distance(&chars(heard), &chars(term), &mut Vec::new())
    }

    #[test]
    fn distance_of_the_same_spelling() {
        assert_eq!(distance("deno", "deno"), 0.0);
    }

    #[test]
    fn distance_of_another_vowel() {
        assert_eq!(distance("dino", "deno"), 0.5);
    }

    #[test]
    fn distance_of_a_first_letter_that_sounds_alike() {
        assert_eq!(distance("cotlin", "kotlin"), 0.5);
    }

    #[test]
    fn distance_of_a_consonant_left_out() {
        assert_eq!(distance("figa", "figma"), 1.0);
    }

    #[test]
    fn distance_of_nothing_heard() {
        assert_eq!(distance("", "abc"), 2.5);
    }

    /// Every pair of words of up to three of these letters, against every
    /// way to edit one into the other.
    #[test]
    fn distance_is_the_cheapest_of_all_edits() {
        fn cheapest(a: &[char], b: &[char]) -> f32 {
            match (a, b) {
                ([], rest) | (rest, []) => rest.iter().fold(0.0, |sum, &c| sum + gap(c)),
                ([x, xs @ ..], [y, ys @ ..]) => (swap(*x, *y) + cheapest(xs, ys))
                    .min(gap(*x) + cheapest(xs, b))
                    .min(gap(*y) + cheapest(a, ys)),
            }
        }

        let letters = ['a', 'e', 'h', 'c', 'k'];
        let mut words = vec![vec![]];
        for x in letters {
            words.push(vec![x]);
            for y in letters {
                words.push(vec![x, y]);
                for z in letters {
                    words.push(vec![x, y, z]);
                }
            }
        }
        let mut cost_row = Vec::new();
        for a in &words {
            for b in &words {
                let got = spelling_distance(a, b, &mut cost_row);
                assert_eq!(got.to_bits(), cheapest(a, b).to_bits(), "{a:?} {b:?}");
            }
        }
    }

    /// The candidates of `heard`, where each letter is one token.
    fn candidates(heard: &str, terms: &[&str]) -> Vec<Candidate> {
        let letters: Vec<char> = ('a'..='z').chain('A'..='Z').collect();
        let vocab: Vec<String> = letters
            .iter()
            .flat_map(|c| [c.to_string(), format!("▁{c}")])
            .collect();
        let merges: Vec<String> = letters.iter().map(|c| format!("▁ {c}")).collect();
        let tokenizer = Tokenizer::parse(serde_json::json!({
            "model": {"vocab": vocab, "merges": merges}
        }))
        .unwrap();
        let terms: Vec<String> = terms.iter().map(|term| term.to_string()).collect();
        let (dictionary, _) = Dictionary::build(&tokenizer, &terms, BiasWeights::default());
        dictionary
            .unwrap()
            .candidates(&tokenizer.encode(heard).unwrap())
    }

    fn candidate(span: Range<usize>, term: usize, check: Check, distance: f32) -> Candidate {
        Candidate {
            span,
            term,
            check,
            distance,
        }
    }

    #[test]
    fn candidates_of_a_term_as_written() {
        assert_eq!(candidates("Deno", &["Deno"]), []);
    }

    #[test]
    fn candidates_of_a_term_without_its_capital() {
        assert_eq!(
            candidates("figma", &["Figma"]),
            [candidate(0..5, 0, Check::Capital, 0.0)]
        );
    }

    #[test]
    fn candidates_of_the_letters_of_one_term_that_are_close_to_another() {
        assert_eq!(
            candidates("rust", &["REST", "Rust"]),
            [candidate(0..4, 1, Check::Capital, 0.0)]
        );
    }

    #[test]
    fn candidates_of_a_term_as_written_that_is_close_to_another() {
        assert_eq!(candidates("Rust", &["REST", "Rust"]), []);
    }

    #[test]
    fn candidates_of_a_term_split_in_two() {
        assert_eq!(
            candidates("data dog", &["Datadog"]),
            [candidate(0..7, 0, Check::Sound, 0.0)]
        );
    }

    #[test]
    fn candidates_of_a_term_split_in_four() {
        assert_eq!(candidates("n e o vim", &["Neovim"]), []);
    }

    #[test]
    fn candidates_of_one_word_for_a_term_of_three() {
        assert_eq!(candidates("tritruntima", &["Trit Run Time"]), []);
    }

    #[test]
    fn candidates_of_a_word_with_another_vowel() {
        assert_eq!(
            candidates("dino", &["Deno"]),
            [candidate(0..4, 0, Check::Sound, 0.125)]
        );
    }

    #[test]
    fn candidates_of_a_word_close_to_two_terms() {
        assert_eq!(
            candidates("dino", &["Dana", "Deno"]),
            [
                candidate(0..4, 1, Check::Sound, 0.125),
                candidate(0..4, 0, Check::Sound, 0.25),
            ]
        );
    }

    #[test]
    fn candidates_of_a_word_that_starts_with_another_sound() {
        assert_eq!(candidates("zeno", &["Deno"]), []);
    }

    #[test]
    fn candidates_of_a_term_with_an_ending() {
        assert_eq!(candidates("notions", &["Notion"]), []);
    }

    #[test]
    fn candidates_of_a_word_close_to_a_short_term() {
        assert_eq!(candidates("ga", &["Go"]), []);
    }

    #[test]
    fn candidates_of_a_word_much_shorter_than_the_term() {
        assert_eq!(candidates("to", &["Tokio"]), []);
    }

    #[test]
    fn candidates_of_a_word_far_from_the_term() {
        assert_eq!(candidates("tabby", &["Tokio"]), []);
    }
}
