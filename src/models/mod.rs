//! Speech models. `Model::load` reads the `model_type` of a folder's
//! `config.json` and loads that family from `FAMILIES`; each family wires
//! the shared building blocks (`parts/`) its config names. A new family is
//! one row in `FAMILIES` (its name, files, spread, and head), one `Family`
//! impl in `families/`, and its checkpoints in `CATALOG`; a GGUF file of it
//! is one row in `gguf::ARCH` too.

pub mod families;
pub mod fermion;
pub mod files;
pub mod gguf;
pub mod nemo;
pub(crate) mod on_cpu;
pub mod package;
pub mod parts;
#[cfg(test)]
pub(crate) mod tiny;

use families::{
    canary, canary_qwen, cohere_v2, fun_asr, granite_ctc, granite_nar, granite_speech, moonshine,
    moss, parakeet, qwen3_asr, sensevoice, voxtral, voxtral_realtime, wav2vec2, whisper,
};

use crate::cpu::turn;
use crate::device::AutoGpu;
use crate::{BiasWeights, Device, Options, Precision, Segment, Spread};
use parts::fastconformer::HeadKind;
use std::path::Path;

pub trait Family: Send + Sync {
    fn load(
        files: &files::Files,
        config: &crate::config::Json,
        precision: Precision,
        device: Device,
    ) -> Result<Self, String>
    where
        Self: Sized;

    fn segments(&self, samples: &[f32], options: &Options) -> Vec<Segment>;

    fn transcribe(&self, samples: &[f32], options: &Options) -> String {
        crate::joined(&self.segments(samples, options))
    }

    /// A family with a resident batch path can process independent clips
    /// together. None keeps the ordinary per-recording scheduling.
    fn try_transcribe_batch(&self, _clips: &[&[f32]], _options: &Options) -> Option<Vec<String>> {
        None
    }

    /// Sets the terms to favor; returns the terms it cannot use. A family
    /// with no way to steer its decoder skips every term.
    fn set_dictionary(&self, terms: &[String], _weights: BiasWeights) -> Vec<String> {
        terms.to_vec()
    }

    /// The language codes the model takes, when it has a list of them
    /// (Whisper's language tokens, Canary's prompt languages). `None`: the
    /// model takes no language, or any code. `Model` resolves
    /// `Options::language` against this list before a call: a family gets
    /// a code of its list as the list spells it, or `None`.
    fn languages(&self) -> Option<Vec<String>> {
        None
    }

    /// Whether a model that was loaded for the GPU runs on it. Without this,
    /// a model that falls back to the CPU kept the small thread team of a GPU
    /// model and did not queue: Nemotron streaming took 1.4 times as long.
    fn uses_gpu(&self) -> bool {
        true
    }

    /// Whether `Trit::check` holds a code to `languages()`. False keeps the
    /// ISO 639-1 form check for a family whose list came after that check
    /// (Voxtral, Qwen3-ASR, SenseVoice): a code outside the list runs as if
    /// no language was given.
    fn checks_languages(&self) -> bool {
        true
    }
}

type Load =
    fn(&files::Files, &crate::config::Json, Precision, Device) -> Result<Box<dyn Family>, String>;

/// One `model_type` Trit runs: its name on the site and in `trit skill
/// --catalog`, the files it reads, the worker spread its products need,
/// and how to load it.
pub struct Row {
    pub model_type: &'static str,
    /// The family as people name it (`Parakeet`, `wav2vec 2.0`).
    pub name: &'static str,
    /// The files its loader reads from a Hugging Face folder.
    pub files: &'static [&'static str],
    spread: Spread,
    /// Which GPU backends have a resident path faster than CPU under
    /// `Device::Auto` (see `active_device`).
    auto_gpu: AutoGpu,
    /// The head of a FastConformer family (Parakeet); `None` elsewhere.
    pub head: Option<HeadKind>,
    load: Load,
}

const fn row<F: Family + 'static>(model_type: &'static str, name: &'static str) -> Row {
    Row {
        model_type,
        name,
        files: HF_FILES,
        spread: Spread::OneCache,
        auto_gpu: AutoGpu::Never,
        head: None,
        load: |files, config, precision, device| {
            Ok(Box::new(F::load(files, config, precision, device)?))
        },
    }
}

impl Row {
    /// Use every core for the host encoder.
    const fn all_cores(self) -> Self {
        Self {
            spread: Spread::AllCores,
            ..self
        }
    }

    /// Declares which GPU backends have a verified resident path faster than
    /// CPU under `Device::Auto`.
    const fn auto_gpu(self, auto_gpu: AutoGpu) -> Self {
        Self { auto_gpu, ..self }
    }

    const fn head(self, head: HeadKind) -> Self {
        Self {
            head: Some(head),
            ..self
        }
    }

    const fn files(self, files: &'static [&'static str]) -> Self {
        Self { files, ..self }
    }

    /// The row of `model_type`.
    pub fn of(model_type: &str) -> Option<&'static Row> {
        FAMILIES.iter().find(|row| row.model_type == model_type)
    }
}

/// The files of a Hugging Face folder that most families read.
pub const HF_FILES: &[&str] = &["config.json", "tokenizer.json", "model.safetensors"];

/// Every family, by `model_type`. A new family is one row here and one
/// `Family` impl in `families/` (with its module in `families/mod.rs`);
/// its checkpoints go in `CATALOG`.
pub const FAMILIES: &[Row] = &[
    row::<parakeet::Parakeet>("parakeet_tdt", "Parakeet")
        .all_cores()
        .auto_gpu(AutoGpu::AnyHardware)
        .head(HeadKind::Transducer),
    row::<parakeet::Parakeet>("parakeet_rnnt", "Parakeet")
        .all_cores()
        .auto_gpu(AutoGpu::AnyHardware)
        .head(HeadKind::Rnnt),
    row::<parakeet::Parakeet>("parakeet_ctc", "Parakeet")
        .all_cores()
        .auto_gpu(AutoGpu::AnyHardware)
        .head(HeadKind::Ctc),
    row::<parakeet::Parakeet>("gigaam_rnnt", "GigaAM").head(HeadKind::Rnnt),
    row::<parakeet::Parakeet>("gigaam_ctc", "GigaAM").head(HeadKind::Ctc),
    row::<parakeet::Parakeet>("medasr", "MedASR").head(HeadKind::Ctc),
    row::<whisper::Whisper>("whisper", "Whisper")
        .all_cores()
        .auto_gpu(AutoGpu::CudaOnly)
        .files(&[
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "model.safetensors",
        ]),
    row::<moonshine::Moonshine>("moonshine", "Moonshine"),
    row::<moonshine::Moonshine>("moonshine_streaming", "Moonshine Streaming"),
    row::<canary::Canary>("canary", "Canary"),
    row::<cohere_v2::CohereV2>("cohere_asr_v2", "Cohere Transcribe 2")
        .all_cores()
        .auto_gpu(AutoGpu::CudaOrMetal),
    row::<wav2vec2::Wav2Vec2>("wav2vec2", "wav2vec 2.0").files(&[
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "vocab.json",
        "model.safetensors",
    ]),
    row::<qwen3_asr::Qwen3Asr>("qwen3_asr", "Qwen3-ASR")
        .all_cores()
        .files(&[
            "config.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "model.safetensors",
        ]),
    row::<canary_qwen::CanaryQwen>("canary_qwen", "Canary-Qwen"),
    row::<fun_asr::FunAsr>("fun_asr_nano", "Fun-ASR"),
    row::<granite_speech::GraniteSpeech>("granite_speech", "Granite Speech"),
    row::<voxtral::Voxtral>("voxtral", "Voxtral"),
    row::<voxtral_realtime::VoxtralRealtime>("voxtral_realtime", "Voxtral"),
    row::<moss::Moss>("moss", "MOSS"),
    row::<granite_nar::GraniteNar>("granite_speech_nar", "Granite Speech"),
    row::<granite_ctc::GraniteCtc>("granite_ctc", "Granite Speech"),
    row::<sensevoice::SenseVoice>("sensevoice", "SenseVoice"),
];

/// The `model_type` values Trit runs, for messages and `trit doctor`.
pub const MODEL_TYPES: [&str; FAMILIES.len()] = {
    let mut names = [""; FAMILIES.len()];
    let mut i = 0;
    while i < FAMILIES.len() {
        names[i] = FAMILIES[i].model_type;
        i += 1;
    }
    names
};

pub struct Model {
    kind: &'static str,
    spread: Spread,
    /// Whether calls run on the CPU, one at a time (`cpu::turn`).
    pub(crate) on_cpu: bool,
    family: Box<dyn Family>,
}

impl Model {
    pub fn load(dir: &Path, precision: Precision, device: Device) -> Result<Self, String> {
        let files = files::Files::open(dir)?;
        let config = crate::config::Json::parse(&files.read("config.json")?)?;
        let kind = config
            .str("model_type")
            .ok_or("config.json has no `model_type`")?;
        let row = FAMILIES
            .iter()
            .find(|row| row.model_type == kind)
            .ok_or_else(|| {
                if kind == "vits" {
                    return format!(
                        "{} holds a `vits` voice (text to speech); load it with `Voice::load` or `trit speak`",
                        dir.display()
                    );
                }
                format!(
                    "{} holds a `{kind}` model; Trit runs {}",
                    dir.display(),
                    MODEL_TYPES.join(", ")
                )
            })?;
        let device = crate::active_device(device, row.auto_gpu)?;
        // With a resident GPU engine only small host tasks remain (mel,
        // resampling, tokenization). Keep them in one L3 domain instead of
        // waking every core. Qwen3-ASR benefits from the larger team only
        // when the language model also runs on the CPU.
        let resident = || kind == "qwen3_asr" || crate::device::auto_gpu_matches(row.auto_gpu);
        // `resident` starts the GPU, so a CPU load must not call it.
        let spread = |on_gpu: bool| match on_gpu && resident() {
            true => Spread::OneCache,
            false => row.spread,
        };
        let _team = crate::cpu::enter(spread(device == Device::Gpu));
        let family = (row.load)(&files, &config, precision, device)?;
        let on_gpu = device == Device::Gpu && family.uses_gpu();
        Ok(Self {
            kind: row.model_type,
            spread: spread(on_gpu),
            on_cpu: !on_gpu,
            family,
        })
    }

    pub fn kind(&self) -> &'static str {
        self.kind
    }

    pub fn transcribe(&self, samples: &[f32], options: &Options) -> String {
        let options = self.resolved(options);
        self.in_turn(&options, || self.family.transcribe(samples, &options))
    }

    pub fn transcribe_batch(&self, clips: &[&[f32]], options: &Options) -> Vec<String> {
        let options = self.resolved(options);
        if !self.on_cpu && clips.len() > 1 {
            let _team = crate::cpu::enter(self.spread);
            if let Some(text) = self.family.try_transcribe_batch(clips, &options) {
                return text;
            }
        }
        clips
            .iter()
            .map(|clip| self.in_turn(&options, || self.family.transcribe(clip, &options)))
            .collect()
    }

    pub fn segments(&self, samples: &[f32], options: &Options) -> Vec<Segment> {
        let options = self.resolved(options);
        self.in_turn(&options, || self.family.segments(samples, &options))
    }

    /// `call` on the model's team, after the CPU calls that came before. A
    /// call that is cancelled while it waits gives nothing.
    fn in_turn<T: Default>(&self, options: &Options, call: impl FnOnce() -> T) -> T {
        let _turn = if self.on_cpu {
            let Some(turn) = turn::take(self.spread, || options.cancelled()) else {
                return T::default();
            };
            Some(turn)
        } else {
            None
        };
        let _team = crate::cpu::enter(self.spread);
        call()
    }

    /// `options` with its language as the family's list spells it (trimmed,
    /// any case), or none when the code is not in the list. A family with
    /// no list gets the code as it is.
    fn resolved<'a>(&self, options: &'a Options) -> std::borrow::Cow<'a, Options> {
        let Some(code) = options.language.as_deref() else {
            return std::borrow::Cow::Borrowed(options);
        };
        let Some(known) = self.family.languages() else {
            return std::borrow::Cow::Borrowed(options);
        };
        let language = known
            .into_iter()
            .find(|k| k.eq_ignore_ascii_case(code.trim()));
        std::borrow::Cow::Owned(Options {
            language,
            ..options.clone()
        })
    }

    pub fn set_dictionary(&self, terms: &[String], weights: BiasWeights) -> Vec<String> {
        self.family.set_dictionary(terms, weights)
    }

    /// Whether the model can obey `options`: the language is one of the
    /// model's list, or, for a model with no list, has the form of an
    /// ISO 639-1 code (`en`, `en-US`). A call with a code that fails here
    /// runs as if no language was given.
    pub fn check(&self, options: &Options) -> Result<(), String> {
        let Some(code) = options
            .language
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Ok(());
        };
        let checked = self
            .family
            .languages()
            .filter(|_| self.family.checks_languages());
        match checked {
            Some(known) if known.iter().any(|k| k.eq_ignore_ascii_case(code)) => Ok(()),
            Some(known) => Err(format!(
                "language `{code}` is not one that this {} model takes; it takes: {}",
                self.kind(),
                known.join(", ")
            )),
            None if iso_code(code) => Ok(()),
            None => Err(format!(
                "language `{code}` is not an ISO 639-1 code: two letters (`en`), or with a region (`en-US`)"
            )),
        }
    }
}

/// Two letters, or two letters, `-` or `_`, and a region of letters or digits.
fn iso_code(code: &str) -> bool {
    let (language, region) = match code.split_once(['-', '_']) {
        Some((language, region)) => (language, Some(region)),
        None => (code, None),
    };
    language.len() == 2
        && language.bytes().all(|b| b.is_ascii_alphabetic())
        && region.is_none_or(|r| {
            (2..=4).contains(&r.len()) && r.bytes().all(|b| b.is_ascii_alphanumeric())
        })
}

/// Discard each encoder and decoder's scratch on this thread.
pub(crate) fn release_scratch() {
    parts::fastconformer::release_scratch();
    parts::audio_encoder::release_scratch();
    parts::transducer::release_scratch();
    cohere_v2::release_scratch();
    moonshine::release_scratch();
    whisper::model::release_scratch();
}

/// Drops what recordings longer than the usual built.
pub fn release_caches() {
    parts::fastconformer::release_positions();
}

/// One segment per window of at most `max` samples that gives text. A
/// cancelled call stops before the next window and gives no segments, as
/// Parakeet does. Two windows can run at a time (`turn::parts`).
fn windowed(
    samples: &[f32],
    max: usize,
    options: &Options,
    text_of: impl Fn(&[f32]) -> String + Sync,
) -> Vec<Segment> {
    windows_of(samples, max, options, true, text_of)
}

/// `windowed`; without `together`, a window starts after the one before it.
fn windows_of(
    samples: &[f32],
    max: usize,
    options: &Options,
    together: bool,
    text_of: impl Fn(&[f32]) -> String + Sync,
) -> Vec<Segment> {
    let windows: Vec<_> = crate::audio::windows(samples, max)
        .into_iter()
        .map(|window| {
            let start = crate::audio::offset(samples, window);
            (start, start + window.len())
        })
        .collect();
    segments_of(samples, &windows, options, together, text_of)
}

/// `windows_of` for windows that the caller cut: the first sample of each, and
/// the sample after its last.
fn segments_of(
    samples: &[f32],
    windows: &[(usize, usize)],
    options: &Options,
    together: bool,
    text_of: impl Fn(&[f32]) -> String + Sync,
) -> Vec<Segment> {
    let seconds = |samples: usize| (samples as f64 / f64::from(crate::SAMPLE_RATE)) as f32;
    let mut segments = turn::parts(
        windows.len(),
        together,
        || options.cancelled(),
        |index| {
            let (start, end) = windows[index];
            Segment {
                start: seconds(start),
                end: seconds(end),
                text: text_of(&samples[start..end]),
            }
        },
    );
    segments.retain(|segment| !segment.text.is_empty());
    if options.cancelled() {
        segments.clear();
    }
    segments
}

/// Shorter than a spoken word: 100 ms. A decoder writes a guess for a
/// window this short (Whisper tiny wrote "you" for one sample, after all
/// six temperatures: 1.4 s).
const MIN_SPEECH_SAMPLES: usize = crate::SAMPLE_RATE as usize / 10;

/// `windowed`, without the windows that hold no speech.
fn speech_windows(
    samples: &[f32],
    max: usize,
    options: &Options,
    text_of: impl Fn(&[f32]) -> String + Sync,
) -> Vec<Segment> {
    speech_windows_of(samples, max, options, true, text_of)
}

/// `windows_of`, without the windows that hold no speech.
fn speech_windows_of(
    samples: &[f32],
    max: usize,
    options: &Options,
    together: bool,
    text_of: impl Fn(&[f32]) -> String + Sync,
) -> Vec<Segment> {
    windows_of(samples, max, options, together, |window| {
        if has_speech(window) {
            text_of(window)
        } else {
            String::new()
        }
    })
}

fn has_speech(window: &[f32]) -> bool {
    window.len() >= MIN_SPEECH_SAMPLES && !crate::audio::is_silent(window)
}
