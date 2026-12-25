//! Tokenizers: token ids to text and back.

pub mod bpe;
pub mod sentencepiece;

use serde_json::Value;
use std::collections::HashMap;

/// Ids that a vocabulary may leave free past twice its entries.
const MAX_ID_GAP: usize = 1 << 16;

/// The tables that only encoding reads. A transcription decodes, and these
/// took 60 of the 72 ms of Whisper's tokenizer, so the first text to encode
/// builds them.
pub(super) struct Words {
    ids: HashMap<String, usize>,
    /// Merge rank of each adjacent pair of symbols, left then right; lower
    /// merges first. Two maps, so a lookup needs no key built from the pair.
    ranks: HashMap<String, HashMap<String, usize>>,
}

impl Words {
    /// `merges` is the list of a `tokenizer.json`. A piece that several ids
    /// share gets the last one of `pieces`.
    fn new<'a>(pieces: impl Iterator<Item = (usize, &'a String)>, merges: &Value) -> Self {
        let mut ranks: HashMap<String, HashMap<String, usize>> = HashMap::new();
        let merges = merges.as_array().into_iter().flatten();
        for (rank, (left, right)) in merges.filter_map(parse_merge).enumerate() {
            ranks.entry(left).or_default().entry(right).or_insert(rank);
        }
        Self {
            ids: pieces.map(|(id, piece)| (piece.clone(), id)).collect(),
            ranks,
        }
    }

    fn rank(&self, left: &str, right: &str) -> Option<usize> {
        self.ranks.get(left)?.get(right).copied()
    }
}

/// `entries` (id and text) as a table by id; an id with no entry has no text.
fn by_id(entries: Vec<(usize, String)>) -> Result<Vec<String>, String> {
    // A real vocabulary has few gaps. The table takes the size of the
    // largest id, and an allocation that fails ends the process.
    let limit = entries.len().saturating_mul(2).saturating_add(MAX_ID_GAP);
    let largest = entries.iter().map(|(id, _)| *id).max();
    if let Some(id) = largest.filter(|id| *id >= limit) {
        return Err(format!(
            "the tokenizer's id {id} is far past its {} tokens",
            entries.len()
        ));
    }
    let mut table = vec![String::new(); largest.map_or(0, |id| id + 1)];
    for (id, text) in entries {
        table[id] = text;
    }
    Ok(table)
}

/// The vocabulary of a `tokenizer.json`: a map of piece to id (BPE), or a list
/// of `piece` or `[piece, score]` whose position is the id (Unigram, GGUF). A
/// list keeps a piece that several ids share, as an aggregate tokenizer
/// (Canary) has.
fn vocabulary(json: &mut Value) -> Result<Vec<(usize, String)>, String> {
    match json["model"]["vocab"].take() {
        Value::Array(list) => Ok(list
            .into_iter()
            .enumerate()
            .map(|(id, entry)| match entry {
                Value::String(piece) => (id, piece),
                entry => (id, entry[0].as_str().unwrap_or_default().to_string()),
            })
            .collect()),
        Value::Object(map) => map
            .into_iter()
            .map(|(piece, id)| {
                let id = id.as_u64().and_then(|id| usize::try_from(id).ok());
                Ok((id.ok_or("the vocabulary has a bad id")?, piece))
            })
            .collect(),
        _ => Err("tokenizer.json has no model.vocab".into()),
    }
}

/// Joins the pair of neighbors with the lowest rank, the leftmost first,
/// until no pair has a rank: byte-pair merges. A heap holds the pairs, so a
/// word of `n` symbols takes `n log n` steps. A scan of all pairs for each
/// merge took `n * n` rank lookups: one word of 10,000 letters took 2 s.
pub(super) fn merge_symbols(symbols: &mut Vec<String>, rank: impl Fn(&str, &str) -> Option<usize>) {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    const NONE: usize = usize::MAX;
    let count = symbols.len();
    if count < 2 {
        return;
    }
    // A merge joins a symbol into the one before it. Each symbol knows its
    // neighbors that are still there, and how many times it grew.
    let mut next: Vec<usize> = (1..count).chain([NONE]).collect();
    let mut before: Vec<usize> = [NONE].into_iter().chain(0..count - 1).collect();
    let mut grown = vec![0u32; count];
    let mut gone = vec![false; count];
    // (rank, left symbol, its growth, the growth of its right neighbor).
    // The left symbols keep their order, so the lowest index is the leftmost.
    let mut pairs: BinaryHeap<Reverse<(usize, usize, u32, u32)>> = BinaryHeap::new();
    let offer = |pairs: &mut BinaryHeap<_>,
                 symbols: &[String],
                 next: &[usize],
                 grown: &[u32],
                 left: usize| {
        let right = next[left];
        if right != NONE {
            if let Some(rank) = rank(&symbols[left], &symbols[right]) {
                pairs.push(Reverse((rank, left, grown[left], grown[right])));
            }
        }
    };
    for left in 0..count - 1 {
        offer(&mut pairs, symbols, &next, &grown, left);
    }
    while let Some(Reverse((_, left, grew_left, grew_right))) = pairs.pop() {
        let right = next[left];
        // A pair whose symbols changed after the offer is not there any more.
        if gone[left] || right == NONE || grown[left] != grew_left || grown[right] != grew_right {
            continue;
        }
        let tail = std::mem::take(&mut symbols[right]);
        symbols[left].push_str(&tail);
        gone[right] = true;
        grown[left] += 1;
        next[left] = next[right];
        if next[left] != NONE {
            before[next[left]] = left;
        }
        if before[left] != NONE {
            offer(&mut pairs, symbols, &next, &grown, before[left]);
        }
        offer(&mut pairs, symbols, &next, &grown, left);
    }
    let mut index = 0;
    symbols.retain(|_| {
        index += 1;
        !gone[index - 1]
    });
}

/// `bytes` as text. A last character that is not complete (a decode that
/// the token limit stopped between the pieces of a character) is dropped;
/// other bytes that are not UTF-8 become U+FFFD.
pub(super) fn lossy(bytes: &[u8]) -> String {
    let len = bytes.len();
    let mut keep = len;
    for back in 1..=len.min(4) {
        let byte = bytes[len - back];
        // A continuation byte: the first byte of its character is before it.
        if byte & 0xC0 == 0x80 {
            continue;
        }
        let needs = match byte {
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF7 => 4,
            _ => 1,
        };
        if needs > back {
            keep = len - back;
        }
        break;
    }
    String::from_utf8_lossy(&bytes[..keep]).into_owned()
}

pub(super) fn parse_merge(value: &serde_json::Value) -> Option<(String, String)> {
    match value {
        serde_json::Value::Array(parts) => {
            let left = parts.first().and_then(|part| part.as_str())?;
            let right = parts.get(1).and_then(|part| part.as_str())?;
            Some((left.to_string(), right.to_string()))
        }
        serde_json::Value::String(text) => {
            let (left, right) = text.split_once(' ')?;
            Some((left.to_string(), right.to_string()))
        }
        _ => None,
    }
}
