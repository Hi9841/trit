//! Byte-level BPE (GPT-2 style) from a Hugging Face `tokenizer.json`, as
//! Whisper and Qwen use it: every byte has a printable stand-in character,
//! and a token is a string of stand-ins.

use super::Words;
use serde_json::Value;
use std::path::Path;
use std::sync::OnceLock;

pub struct Bpe {
    /// Token id to its text: stand-ins, or, for an added token, itself.
    pieces: Vec<String>,
    kinds: Vec<Kind>,
    /// Added tokens as text, longest first, for `encode`.
    specials: Vec<(String, usize)>,
    split: Split,
    merges: Value,
    words: OnceLock<Words>,
}

#[derive(Clone, Copy)]
enum Kind {
    Piece,
    /// An added token that is text of the transcript.
    Added,
    Special,
}

/// The pre-tokenizer regex that cuts text into words before the merges.
#[derive(Clone, Copy)]
enum Split {
    /// GPT-2 and Whisper: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
    Gpt2,
    /// Qwen2 and Qwen3: contractions any case, `[^\r\n\p{L}\p{N}]?\p{L}+`,
    /// one digit at a time, ` ?[^\s\p{L}\p{N}]+[\r\n]*`, `\s*[\r\n]+`,
    /// `\s+(?!\S)`, `\s+`.
    Qwen,
}

impl Bpe {
    /// The older Qwen3-ASR tokenizer: `vocab.json`, `merges.txt`, and
    /// `tokenizer_config.json`, as text.
    pub fn from_legacy(
        vocab_json: &str,
        merges_txt: &str,
        tokenizer_config: &str,
    ) -> Result<Self, String> {
        let vocab: Value =
            serde_json::from_str(vocab_json).map_err(|e| format!("vocab.json is not JSON: {e}"))?;
        let config: Value = serde_json::from_str(tokenizer_config)
            .map_err(|e| format!("tokenizer_config.json is not JSON: {e}"))?;
        let added = config["added_tokens_decoder"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(id, token)| {
                let content = token["content"].as_str()?.to_string();
                Some((
                    id.parse().ok()?,
                    content,
                    token["special"].as_bool().unwrap_or(true),
                ))
            })
            .collect();
        let merges = merges_txt
            .lines()
            .filter(|line| !line.starts_with("#version"));
        let qwen = config["tokenizer_class"]
            .as_str()
            .is_some_and(|class| class.starts_with("Qwen"));
        Self::build(
            serde_json::json!({ "model": { "vocab": vocab, "merges": merges.collect::<Vec<_>>() } }),
            added,
            if qwen { Split::Qwen } else { Split::Gpt2 },
        )
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        Self::parse(
            serde_json::from_str(&text).map_err(|e| format!("tokenizer.json is not JSON: {e}"))?,
        )
    }

    /// The tokenizer of a `tokenizer.json`.
    pub fn parse(json: Value) -> Result<Self, String> {
        let added = json["added_tokens"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|added| {
                let id = usize::try_from(added["id"].as_u64()?).ok()?;
                let content = added["content"].as_str()?.to_string();
                Some((id, content, added["special"].as_bool().unwrap_or(true)))
            })
            .collect();
        let qwen = json["pre_tokenizer"]
            .to_string()
            .contains(r"[^\\r\\n\\p{L}\\p{N}]?\\p{L}+");
        Self::build(json, added, if qwen { Split::Qwen } else { Split::Gpt2 })
    }

    /// From a `tokenizer.json` and its added tokens `(id, text, special)`.
    fn build(
        mut json: Value,
        added: Vec<(usize, String, bool)>,
        split: Split,
    ) -> Result<Self, String> {
        let mut entries = super::vocabulary(&mut json)?;
        entries.extend(added.iter().map(|(id, text, _)| (*id, text.clone())));
        let pieces = super::by_id(entries)?;
        let mut kinds = vec![Kind::Piece; pieces.len()];
        let mut specials = Vec::new();
        for (id, content, special) in added {
            kinds[id] = if special { Kind::Special } else { Kind::Added };
            if !content.is_empty() {
                specials.push((content, id));
            }
        }
        specials.sort_by_key(|(text, _)| std::cmp::Reverse(text.len()));
        Ok(Self {
            pieces,
            kinds,
            specials,
            split,
            merges: json["model"]["merges"].take(),
            words: OnceLock::new(),
        })
    }

    fn words(&self) -> &Words {
        let pieces = || self.pieces.iter().enumerate();
        self.words
            .get_or_init(|| Words::new(pieces(), &self.merges))
    }

    /// The id of a token as written in the vocabulary, for example `<|en|>`.
    /// `id`, for a token the model cannot run without.
    pub fn token(&self, token: &str) -> Result<usize, String> {
        self.id(token)
            .ok_or_else(|| format!("the tokenizer has no {token}"))
    }

    pub fn id(&self, token: &str) -> Option<usize> {
        // A load asks for a few ids: a look at every piece takes less than the map.
        self.pieces.iter().rposition(|piece| piece == token)
    }

    /// Text of `ids` without special tokens. Invalid UTF-8 (a character cut
    /// between tokens) becomes U+FFFD.
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            match self.kinds.get(id) {
                Some(Kind::Piece) => bytes.extend(self.pieces[id].chars().map(unicode_to_byte)),
                Some(Kind::Added) => bytes.extend_from_slice(self.pieces[id].as_bytes()),
                Some(Kind::Special) | None => {}
            }
        }
        super::lossy(&bytes)
    }

    /// Whether no token of a text holds ", ". Both pre-tokenizers split
    /// there, so only an added token can.
    pub fn splits_comma_space(&self) -> bool {
        self.specials.iter().all(|(text, _)| !text.contains(", "))
    }

    /// Token ids of `text`. Special tokens written in the text (`<|im_start|>`)
    /// become their ids; the rest goes through the pre-tokenizer and merges.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let next = self
                .specials
                .iter()
                .filter_map(|(special, id)| {
                    rest.find(special.as_str())
                        .map(|at| (at, special.len(), *id))
                })
                .min_by_key(|(at, len, _)| (*at, std::cmp::Reverse(*len)));
            let (plain, special) = match next {
                Some((at, len, id)) => (&rest[..at], Some((len, id))),
                None => (rest, None),
            };
            for word in pretokenize(plain, self.split) {
                self.merge_word(word, &mut ids);
            }
            match special {
                Some((len, id)) => {
                    ids.push(id);
                    rest = &rest[plain.len() + len..];
                }
                None => break,
            }
        }
        ids
    }

    /// Token ids of `text` with no special tokens: `<|im_end|>` in the text
    /// stays characters.
    pub fn encode_plain(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        for word in pretokenize(text, self.split) {
            self.merge_word(word, &mut ids);
        }
        ids
    }

    fn merge_word(&self, word: &str, ids: &mut Vec<usize>) {
        let to_char = byte_to_unicode();
        let words = self.words();
        let mut symbols: Vec<String> = word
            .bytes()
            .map(|b| to_char[b as usize].to_string())
            .collect();
        super::merge_symbols(&mut symbols, |left, right| words.rank(left, right));
        ids.extend(symbols.iter().filter_map(|symbol| words.ids.get(symbol)));
    }
}

/// Splits `text` into the words the merges work on, as the regex of `split`
/// would: each step takes the first alternative that matches here.
fn pretokenize(text: &str, split: Split) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let at = |i: usize| chars.get(i).map(|(_, c)| *c);
    let offset = |i: usize| chars.get(i).map_or(text.len(), |(o, _)| *o);
    let letter = |c: char| c.is_alphabetic();
    let number = |c: char| c.is_numeric();
    let newline = |c: char| c == '\r' || c == '\n';
    let other = |c: char| !c.is_whitespace() && !letter(c) && !number(c);
    let mut words = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i].1;
        let start = i;
        // Contractions: 's 't 're 've 'm 'll 'd (Qwen: any case).
        if c == '\'' {
            let tail: String = chars[i + 1..chars.len().min(i + 3)]
                .iter()
                .map(|(_, c)| *c)
                .collect();
            let tail = match split {
                Split::Qwen => tail.to_lowercase(),
                Split::Gpt2 => tail,
            };
            let len = if ["re", "ve", "ll"].iter().any(|s| tail.starts_with(s)) {
                2
            } else if ["s", "t", "m", "d"].iter().any(|s| tail.starts_with(s)) {
                1
            } else {
                0
            };
            if len > 0 {
                i += 1 + len;
                words.push(&text[offset(start)..offset(i)]);
                continue;
            }
        }
        let run = |mut j: usize, f: &dyn Fn(char) -> bool| {
            while at(j).is_some_and(f) {
                j += 1;
            }
            j
        };
        let end = match split {
            Split::Gpt2 => {
                let lead = usize::from(c == ' ' && at(i + 1).is_some_and(|n| !n.is_whitespace()));
                let first = at(i + lead).unwrap_or(' ');
                if letter(first) {
                    Some(run(i + lead, &letter))
                } else if number(first) {
                    Some(run(i + lead, &number))
                } else if other(first) {
                    Some(run(i + lead, &other))
                } else {
                    None
                }
            }
            Split::Qwen => {
                // [^\r\n\p{L}\p{N}]?\p{L}+
                let lead = usize::from(!newline(c) && !letter(c) && !number(c));
                if at(i + lead).is_some_and(letter) {
                    Some(run(i + lead, &letter))
                } else if number(c) {
                    Some(i + 1)
                } else {
                    // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
                    let lead = usize::from(c == ' ');
                    if at(i + lead).is_some_and(other) {
                        Some(run(run(i + lead, &other), &newline))
                    } else {
                        None
                    }
                }
            }
        };
        i = match end {
            Some(end) => end,
            None => {
                // Whitespace. Qwen first takes `\s*[\r\n]+`: up to the last newline.
                let space_end = run(i, &|c: char| c.is_whitespace());
                let last_newline = (i..space_end).rev().find(|j| at(*j).is_some_and(newline));
                match (split, last_newline) {
                    (Split::Qwen, Some(nl)) => nl + 1,
                    // `\s+(?!\S)`: leave the last space for the next word.
                    _ if space_end < chars.len() && space_end - i > 1 => space_end - 1,
                    _ => space_end,
                }
            }
        };
        words.push(&text[offset(start)..offset(i)]);
    }
    words
}

/// GPT-2's `bytes_to_unicode`: printable bytes stand for themselves, the
/// other 68 map to U+0100 and up.
fn byte_to_unicode() -> [char; 256] {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut table = ['\0'; 256];
    let mut next = 0u32;
    for b in 0..=255u8 {
        table[b as usize] = if printable(b) {
            char::from(b)
        } else {
            next += 1;
            char::from_u32(255 + next).unwrap_or('?')
        };
    }
    table
}

/// The byte that `c` stands for, `?` for a character that stands for none.
fn unicode_to_byte(c: char) -> u8 {
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table = Vec::new();
        for (byte, c) in byte_to_unicode().into_iter().enumerate() {
            let at = c as usize;
            table.resize(table.len().max(at + 1), b'?');
            table[at] = byte as u8;
        }
        table
    });
    table.get(c as usize).copied().unwrap_or(b'?')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_added_token_does_not_loop() {
        let json = serde_json::json!({
            "model": { "vocab": { "a": 0 }, "merges": [] },
            "added_tokens": [{ "id": 1, "content": "", "special": true }],
        });
        assert_eq!(Bpe::parse(json).unwrap().encode("a"), vec![0]);
    }

    /// A GGUF file gives its tokens as a list, and Hugging Face as a map.
    #[test]
    fn a_list_and_a_map_give_the_same_tokenizer() {
        let added = serde_json::json!([
            { "id": 4, "content": "<|en|>", "special": true },
            { "id": 5, "content": "\u{e9}", "special": false },
        ]);
        let of = |vocab: Value| {
            let merges = ["\u{120} a", "\u{120}a b"];
            let model = serde_json::json!({ "vocab": vocab, "merges": merges });
            Bpe::parse(serde_json::json!({ "model": model, "added_tokens": added })).unwrap()
        };
        let list = of(serde_json::json!([
            "\u{120}",
            "a",
            "\u{120}a",
            "\u{120}ab",
            "<|en|>",
            "\u{e9}",
            "b"
        ]));
        let map =
            of(serde_json::json!({ "\u{120}": 0, "a": 1, "\u{120}a": 2, "\u{120}ab": 3, "b": 6 }));
        for bpe in [list, map] {
            assert_eq!(bpe.encode("<|en|> ab a b"), [4, 3, 2, 0, 6]);
            assert_eq!(bpe.decode(&[4, 3, 5, 2, 99]), " ab\u{e9} a");
            assert_eq!((bpe.id("<|en|>"), bpe.id("c")), (Some(4), None));
            // Also the start of other tokens.
            assert_eq!(bpe.id("\u{120}"), Some(0));
        }
    }

    fn with_added_token(content: &str) -> Bpe {
        Bpe::parse(serde_json::json!({
            "model": { "vocab": { "a": 0 }, "merges": [] },
            "added_tokens": [{ "id": 1, "content": content, "special": false }],
        }))
        .unwrap()
    }

    #[test]
    fn splits_comma_space_with_an_added_word() {
        assert!(with_added_token("a,").splits_comma_space());
    }

    #[test]
    fn splits_comma_space_unless_an_added_token_holds_both() {
        assert!(!with_added_token("a, b").splits_comma_space());
    }
}
