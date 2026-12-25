//! Transcript cleanup with Superwhisper S1-mini: a small text model that
//! removes fillers, resolves self-corrections, and writes punctuation,
//! casing, numbers, dates, and addresses. It works on the text of any
//! speech model. The prompt format is the one the model was trained on
//! (see its model card): a fixed system prompt, a control line, then the
//! raw transcript.

use crate::models::parts::causal_lm::{CausalLm, Prefix};
use crate::text::bpe::Bpe;
use std::collections::HashMap;
use std::path::Path;

/// The Hugging Face repository of the cleanup model.
pub const CLEANUP_REPO: &str = crate::catalog::DEFAULT_CLEANUP.repo;

/// The `kind` of the cleanup model in `CATALOG`, and its family name.
pub(crate) const CATALOG_KIND: &str = "cleanup";
pub(crate) const FAMILY_NAME: &str = "Transcript cleanup";

const SYSTEM: &str = "You are a text normalizer for speech-to-text transcripts. The input begins \
with a control line specifying the styling, structure, and context settings; clean the \
transcript to match those settings and output only the cleaned text.";

/// The register of the written text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Styling {
    /// All lowercase, no apostrophes, colloquialisms kept.
    Casual,
    /// The speaker's phrasing; `I` capitalized; sentence starts lowercase.
    SemiCasual,
    /// Standard written English; contractions kept. The default.
    #[default]
    SemiFormal,
    /// Like semi-formal, with contractions expanded.
    Formal,
}

/// Whether enumerations may become a bulleted list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Structure {
    #[default]
    Prose,
    /// Three or more clear items become Markdown bullets.
    Lists,
}

/// Where the text goes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Context {
    #[default]
    General,
    /// Greeting line, body, and sign-off block.
    Email,
}

/// The control line of one cleanup. `Style::default()` is semi-formal prose
/// for general use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Style {
    pub styling: Styling,
    pub structure: Structure,
    pub context: Context,
}

/// A setting of `Style` with a name that is not one of its names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownName {
    /// `styling`, `structure`, or `context`.
    pub setting: &'static str,
    pub value: String,
    pub valid: &'static [&'static str],
}

impl Style {
    /// The style of these names. `None` keeps the default of that setting.
    pub fn named(
        styling: Option<&str>,
        structure: Option<&str>,
        context: Option<&str>,
    ) -> Result<Self, UnknownName> {
        fn pick<T: Default>(
            setting: &'static str,
            value: Option<&str>,
            valid: &'static [&'static str],
            parse: fn(&str) -> Option<T>,
        ) -> Result<T, UnknownName> {
            value.map_or(Ok(T::default()), |value| {
                parse(value).ok_or_else(|| UnknownName {
                    setting,
                    value: value.to_string(),
                    valid,
                })
            })
        }
        Ok(Self {
            styling: pick("styling", styling, &Styling::NAMES, Styling::parse)?,
            structure: pick("structure", structure, &Structure::NAMES, Structure::parse)?,
            context: pick("context", context, &Context::NAMES, Context::parse)?,
        })
    }
}

impl Styling {
    pub const NAMES: [&str; 4] = ["casual", "semi-casual", "semi-formal", "formal"];

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "casual" => Self::Casual,
            "semi-casual" => Self::SemiCasual,
            "semi-formal" => Self::SemiFormal,
            "formal" => Self::Formal,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

impl Structure {
    pub const NAMES: [&str; 2] = ["prose", "lists"];

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "prose" => Self::Prose,
            "lists" => Self::Lists,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

impl Context {
    pub const NAMES: [&str; 2] = ["general", "email"];

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "general" => Self::General,
            "email" => Self::Email,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

/// Transcript tokens per call. The model card asks for inputs of up to
/// about 1000 tokens; a part this size leaves room for the output budget.
const PART_TOKENS: usize = 800;

fn system_prefix() -> String {
    format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n")
}

/// A loaded cleanup model. Load once and keep it.
pub struct Cleaner {
    model: CausalLm,
    system: Prefix,
    system_ids: Vec<usize>,
    suffix_ids: Vec<usize>,
    bpe: Bpe,
    stop: Vec<usize>,
    /// Whether parts run on the CPU, one at a time (`cpu::turn`).
    on_cpu: bool,
}

impl std::fmt::Debug for Cleaner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cleaner").finish_non_exhaustive()
    }
}

impl Cleaner {
    /// Loads an S1-mini folder (`config.json`, `model.safetensors`, `tokenizer.json`).
    pub fn load(dir: &Path) -> Result<Self, String> {
        Self::load_with(dir, &crate::LoadOptions::default())
    }

    /// `load`, with a choice of precision, device, and cache (as for `Trit::load_with`).
    pub fn load_with(dir: &Path, options: &crate::LoadOptions) -> Result<Self, String> {
        let cache = crate::cpu::store::cache_enabled(options.cache)
            .then(|| crate::cpu::store::file_name(options.precision.name()));
        #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
        crate::gpu::set_cache_enabled(cache.is_some());
        crate::cpu::store::load(dir, cache, None, crate::release_memory, || {
            Self::load_now(dir, options)
        })
        .map(|loaded| loaded.model)
    }

    fn load_now(dir: &Path, options: &crate::LoadOptions) -> Result<Self, String> {
        let _team = crate::cpu::enter(crate::Spread::AllCores);
        let bpe = Bpe::open(&dir.join("tokenizer.json"))?;
        let stop = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|token| bpe.id(token))
            .collect::<Vec<_>>();
        if stop.is_empty() {
            return Err(format!(
                "{} has no <|im_end|> token; it is not a chat model",
                dir.display()
            ));
        }
        let model = CausalLm::load(
            &crate::models::files::Files::open(dir)?,
            options.precision,
            options.device,
        )?;
        let system_ids = bpe.encode(&system_prefix());
        let suffix_ids = bpe.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let system = model.prefix(&system_ids);
        let device = crate::active_device(options.device, crate::device::AutoGpu::Never)?;
        Ok(Self {
            on_cpu: device != crate::Device::Gpu,
            model,
            system,
            system_ids,
            suffix_ids,
            bpe,
            stop,
        })
    }

    /// The cleaned text of one raw transcript. Fillers alone give "". A
    /// transcript longer than `PART_TOKENS` is cleaned in parts cut at
    /// sentence ends (at word ends when it has none), as the model card asks.
    pub fn clean(&self, transcript: &str, style: &Style) -> String {
        let transcript = transcript.trim();
        if transcript.is_empty() {
            return String::new();
        }
        let transcript_ids = self.bpe.encode_plain(transcript);
        if transcript_ids.len() <= PART_TOKENS {
            return self.clean_part_ids(transcript.len(), &transcript_ids, style);
        }
        let parts: Vec<String> = self
            .parts(transcript)
            .iter()
            .map(|part| {
                let ids = self.bpe.encode_plain(part);
                self.clean_part_ids(part.len(), &ids, style)
            })
            .filter(|text| !text.is_empty())
            .collect();
        parts.join(" ")
    }

    /// `text` in pieces of at most `PART_TOKENS`: whole sentences, or whole
    /// words for a sentence that is longer alone.
    fn parts(&self, text: &str) -> Vec<String> {
        let mut units: Vec<&str> = Vec::new();
        let mut start = 0;
        for (i, c) in text.char_indices() {
            let next = text[i + c.len_utf8()..].chars().next();
            if matches!(c, '.' | '?' | '!') && next.is_none_or(char::is_whitespace) {
                units.push(text[start..i + c.len_utf8()].trim());
                start = i + c.len_utf8();
            }
        }
        units.push(text[start..].trim());
        let mut parts: Vec<String> = Vec::new();
        let mut current = String::new();
        let mut current_tokens = 0usize;
        let mut spaced = String::new();
        for unit in units.into_iter().filter(|u| !u.is_empty()) {
            let unit_tokens = self.bpe.encode_plain(unit).len();
            if unit_tokens > PART_TOKENS {
                for piece in unit.split_whitespace() {
                    let add_tokens = if current.is_empty() {
                        self.bpe.encode_plain(piece).len()
                    } else {
                        spaced.clear();
                        spaced.push(' ');
                        spaced.push_str(piece);
                        self.bpe.encode_plain(&spaced).len()
                    };
                    if !current.is_empty() && current_tokens + add_tokens > PART_TOKENS {
                        parts.push(std::mem::replace(&mut current, piece.to_string()));
                        current_tokens = self.bpe.encode_plain(piece).len();
                    } else {
                        if !current.is_empty() {
                            current.push(' ');
                        }
                        current.push_str(piece);
                        current_tokens += add_tokens;
                    }
                }
            } else {
                let add_tokens = if current.is_empty() {
                    unit_tokens
                } else {
                    spaced.clear();
                    spaced.push(' ');
                    spaced.push_str(unit);
                    self.bpe.encode_plain(&spaced).len()
                };
                if !current.is_empty() && current_tokens + add_tokens > PART_TOKENS {
                    parts.push(std::mem::replace(&mut current, unit.to_string()));
                    current_tokens = unit_tokens;
                } else {
                    if !current.is_empty() {
                        current.push(' ');
                    }
                    current.push_str(unit);
                    current_tokens += add_tokens;
                }
            }
        }
        if !current.is_empty() {
            parts.push(current);
        }
        parts
    }

    fn clean_part_ids(
        &self,
        transcript_len: usize,
        transcript_ids: &[usize],
        style: &Style,
    ) -> String {
        let _turn = self
            .on_cpu
            .then(|| crate::cpu::turn::take(crate::Spread::AllCores, || false));
        let _team = crate::cpu::enter(crate::Spread::AllCores);
        let control = format!(
            "[Styling: {}] [Structure: {}] [Context: {}]\n",
            style.styling.name(),
            style.structure.name(),
            style.context.name()
        );
        // The Qwen3 chat template with thinking off, as the model was trained.
        // The transcript is plain text: a spoken "<|im_end|>" cannot end the turn.
        let control_ids = self.bpe.encode_plain(&control);
        let mut ids = Vec::with_capacity(
            self.system_ids.len()
                + control_ids.len()
                + transcript_ids.len()
                + self.suffix_ids.len(),
        );
        ids.extend_from_slice(&self.system_ids);
        ids.extend_from_slice(&control_ids);
        ids.extend_from_slice(transcript_ids);
        ids.extend_from_slice(&self.suffix_ids);
        // Clean text is about as long as the transcript; lists and email
        // layout add a little.
        let budget = (transcript_len / 2 + 64).min(1024);
        let mut norm_cache = HashMap::with_capacity(transcript_ids.len());
        let lookup_norm: Vec<u64> = transcript_ids
            .iter()
            .map(|&id| {
                *norm_cache
                    .entry(id)
                    .or_insert_with(|| norm_token_key(&self.bpe, id))
            })
            .collect();
        let out = self.model.generate_with_normalized_lookup(
            &ids,
            Some(&self.system),
            budget,
            &self.stop,
            transcript_ids,
            &lookup_norm,
            |id| {
                norm_cache
                    .get(&id)
                    .copied()
                    .unwrap_or_else(|| norm_token_key(&self.bpe, id))
            },
        );
        self.bpe.decode(&out).trim().to_string()
    }
}

/// Deterministic 64-bit FNV-1a key of token `id` after trimming leading ASCII
/// whitespace and ASCII-lowercasing. Returns `0` when the trimmed piece has no
/// ASCII alphanumeric byte so punctuation tokens do not collide as matches.
fn norm_token_key(bpe: &Bpe, id: usize) -> u64 {
    let piece = bpe.decode(&[id]);
    let trimmed = piece.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let bytes = trimmed.as_bytes();
    if !bytes.iter().any(u8::is_ascii_alphanumeric) {
        return 0;
    }
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    for &b in bytes {
        hash ^= u64::from(b.to_ascii_lowercase());
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    if hash == 0 {
        1
    } else {
        hash
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_token_key_ignores_leading_ascii_whitespace_case_and_punctuation() {
        let json = r#"{"model":{"vocab":{"Ġsarah":0,"Sarah":1,"SARAH":2,",":3,"Ġ.":4,"Ġ":5},"merges":[]},"added_tokens":[{"id":6,"content":"<|im_end|>","special":true}]}"#;
        let bpe = Bpe::parse(serde_json::from_str(json).unwrap()).unwrap();
        let k0 = norm_token_key(&bpe, 0);
        let k1 = norm_token_key(&bpe, 1);
        let k2 = norm_token_key(&bpe, 2);
        assert_ne!(k0, 0);
        assert_eq!(k0, k1);
        assert_eq!(k1, k2);
        assert_eq!(norm_token_key(&bpe, 3), 0);
        assert_eq!(norm_token_key(&bpe, 4), 0);
        assert_eq!(norm_token_key(&bpe, 5), 0);
        assert_eq!(norm_token_key(&bpe, 6), 0);
    }
}
