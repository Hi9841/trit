//! Models that Trit has been run with, and where to get them. Any other
//! checkpoint of a supported family (`MODEL_TYPES`) loads too; these are
//! the ones known to work.

/// One downloadable model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Known {
    /// Short name; also the folder name under `models/`.
    pub name: &'static str,
    /// Hugging Face repository.
    pub repo: &'static str,
    /// `model_type` of its `config.json`; `vits` and `kokoro` are voices
    /// (text to speech), `g2p` the fallback of the English phonemizer, and
    /// `cleanup` S1-mini.
    pub kind: &'static str,
    /// Languages it writes.
    pub languages: &'static str,
    /// Size of the weights (`model.safetensors`, or the one `file`) in MB.
    pub mb: u32,
    /// The one file that holds the whole model, when Trit reads that file
    /// instead of Hugging Face files: an NVIDIA NeMo archive (`.nemo`) or a
    /// GGUF file (`.gguf`) of a repository that publishes several. A
    /// `.tar.zst` archive holds the files; `download_command` unpacks it.
    pub file: Option<&'static str>,
}

const fn hf(
    name: &'static str,
    repo: &'static str,
    kind: &'static str,
    languages: &'static str,
    mb: u32,
) -> Known {
    Known {
        name,
        repo,
        kind,
        languages,
        mb,
        file: None,
    }
}

const fn pkg(
    name: &'static str,
    repo: &'static str,
    kind: &'static str,
    languages: &'static str,
    mb: u32,
    file: &'static str,
) -> Known {
    Known {
        name,
        repo,
        kind,
        languages,
        mb,
        file: Some(file),
    }
}

/// The Q8_0 file of a model as transcribe.cpp (the engine of Hex) publishes it: the
/// short name, and the name as the repository and the file spell it.
macro_rules! q8_0 {
    ($name:literal, $file:literal, $kind:literal, $languages:literal, $mb:literal) => {
        pkg(
            concat!($name, "-q8_0"),
            concat!("handy-computer/", $file, "-gguf"),
            $kind,
            $languages,
            $mb,
            concat!($file, "-Q8_0.gguf"),
        )
    };
}

/// One line for each model: name, repository, `kind`, languages, MB, and `file`.
#[rustfmt::skip]
pub const CATALOG: &[Known] = &[
    hf("parakeet-redux", "moondream/parakeet-redux", "parakeet_tdt", "25 European", 178),
    hf("parakeet-tdt-0.6b-v3", "nvidia/parakeet-tdt-0.6b-v3", "parakeet_tdt", "25 European", 2508),
    hf("parakeet-ultra", "moondream/parakeet-ultra", "parakeet_tdt", "25 European", 1255),
    hf("parakeet-rnnt-0.6b", "nvidia/parakeet-rnnt-0.6b", "parakeet_rnnt", "en", 2467),
    pkg("parakeet-unified-en-0.6b", "nvidia/parakeet-unified-en-0.6b", "parakeet_rnnt", "en", 2474, "parakeet-unified-en-0.6b.nemo"),
    // ggml Q8_0 files, as transcribe.cpp (the engine of Hex) runs them.
    q8_0!("parakeet-unified-en-0.6b", "parakeet-unified-en-0.6b", "parakeet_rnnt", "en", 731),
    q8_0!("parakeet-tdt-0.6b-v3", "parakeet-tdt-0.6b-v3", "parakeet_tdt", "25 European", 740),
    q8_0!("parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v2", "parakeet_tdt", "en", 730),
    q8_0!("parakeet-ultra", "parakeet-ultra", "parakeet_tdt", "25 European", 740),
    hf("parakeet-ctc-0.6b", "nvidia/parakeet-ctc-0.6b", "parakeet_ctc", "en", 2436),
    hf("canary-1b-v2", "nvidia/canary-1b-v2", "canary", "25 European", 3916),
    hf("whisper-tiny", "openai/whisper-tiny", "whisper", "99", 151),
    hf("whisper-base.en", "openai/whisper-base.en", "whisper", "en", 290),
    hf("whisper-small.en", "openai/whisper-small.en", "whisper", "en", 967),
    hf("whisper-large-v3-turbo", "openai/whisper-large-v3-turbo", "whisper", "99", 1618),
    hf("whisper-large-v3", "openai/whisper-large-v3", "whisper", "99", 3087),
    hf("distil-large-v3.5", "distil-whisper/distil-large-v3.5", "whisper", "en", 3026),
    hf("moonshine-tiny", "UsefulSensors/moonshine-tiny", "moonshine", "en", 108),
    hf("moonshine-base", "UsefulSensors/moonshine-base", "moonshine", "en", 246),
    hf("qwen3-asr-0.6b", "Qwen/Qwen3-ASR-0.6B", "qwen3_asr", "30", 1876),
    hf("wav2vec2-base-960h", "facebook/wav2vec2-base-960h", "wav2vec2", "en", 378),
    // The rest of transcribe.cpp's speech catalog: its Q8_0 GGUF file of each.
    q8_0!("breeze-asr-25", "Breeze-ASR-25", "whisper", "zh,en", 1668),
    q8_0!("canary-180m-flash", "canary-180m-flash", "canary", "en,de,es,fr", 218),
    q8_0!("canary-1b-flash", "canary-1b-flash", "canary", "en,de,es,fr", 1048),
    q8_0!("canary-1b-v2", "canary-1b-v2", "canary", "25 European", 1144),
    q8_0!("canary-1b", "canary-1b", "canary", "en,de,es,fr", 1163),
    q8_0!("canary-qwen-2.5b", "canary-qwen-2.5b", "canary_qwen", "en", 2798),
    q8_0!("cohere-transcribe-03-2026", "cohere-transcribe-03-2026", "canary", "14", 2411),
    q8_0!("cohere-transcribe-arabic-07-2026", "cohere-transcribe-arabic-07-2026", "canary", "en,ar", 2411),
    q8_0!("cohere-transcribe-2.0", "cohere-transcribe-2.0", "cohere_asr_v2", "14", 2352),
    q8_0!("cohere-transcribe-2.0-nano", "cohere-transcribe-2.0-nano", "cohere_asr_v2", "14", 528),
    pkg("phonon-2", "FermionResearch/Phonon-2", "parakeet_tdt", "en", 164, "phonon-2.bps.tar.zst"),
    q8_0!("fun-asr-mlt-nano-2512", "Fun-ASR-MLT-Nano-2512", "fun_asr_nano", "31", 891),
    q8_0!("fun-asr-nano-2512", "Fun-ASR-Nano-2512", "fun_asr_nano", "zh,en,ja", 891),
    q8_0!("gigaam-v3-ctc", "gigaam-v3-ctc", "gigaam_ctc", "ru", 272),
    q8_0!("gigaam-v3-e2e-ctc", "gigaam-v3-e2e-ctc", "gigaam_ctc", "ru", 272),
    q8_0!("gigaam-v3-e2e-rnnt", "gigaam-v3-e2e-rnnt", "gigaam_rnnt", "ru", 274),
    q8_0!("gigaam-v3-rnnt", "gigaam-v3-rnnt", "gigaam_rnnt", "ru", 273),
    q8_0!("granite-4.0-1b-speech", "granite-4.0-1b-speech", "granite_speech", "6", 2560),
    q8_0!("granite-speech-4.1-2b-nar", "granite-speech-4.1-2b-nar", "granite_speech_nar", "5", 2498),
    q8_0!("granite-speech-4.1-2b-plus", "granite-speech-4.1-2b-plus", "granite_speech", "5", 2346),
    q8_0!("granite-speech-4.1-2b", "granite-speech-4.1-2b", "granite_speech", "6", 2560),
    q8_0!("granite-speech-5.0-470m-turboctc-nc", "granite-speech-5.0-470m-turboctc-nc", "granite_ctc", "en", 506),
    q8_0!("granite-speech-5.0-470m-turboctc", "granite-speech-5.0-470m-turboctc", "granite_ctc", "en", 506),
    q8_0!("medasr", "medasr", "medasr", "en", 128),
    q8_0!("moonshine-base-ar", "moonshine-base-ar", "moonshine", "ar", 77),
    q8_0!("moonshine-base-ja", "moonshine-base-ja", "moonshine", "ja", 77),
    q8_0!("moonshine-base-ko", "moonshine-base-ko", "moonshine", "ko", 77),
    q8_0!("moonshine-base-uk", "moonshine-base-uk", "moonshine", "uk", 77),
    q8_0!("moonshine-base-vi", "moonshine-base-vi", "moonshine", "vi", 77),
    q8_0!("moonshine-base-zh", "moonshine-base-zh", "moonshine", "zh", 77),
    q8_0!("moonshine-base", "moonshine-base", "moonshine", "en", 77),
    q8_0!("moonshine-streaming-medium", "moonshine-streaming-medium", "moonshine_streaming", "en", 296),
    q8_0!("moonshine-streaming-small", "moonshine-streaming-small", "moonshine_streaming", "en", 199),
    q8_0!("moonshine-streaming-tiny", "moonshine-streaming-tiny", "moonshine_streaming", "en", 50),
    q8_0!("moonshine-tiny-ar", "moonshine-tiny-ar", "moonshine", "ar", 35),
    q8_0!("moonshine-tiny-ja", "moonshine-tiny-ja", "moonshine", "ja", 35),
    q8_0!("moonshine-tiny-ko", "moonshine-tiny-ko", "moonshine", "ko", 35),
    q8_0!("moonshine-tiny-uk", "moonshine-tiny-uk", "moonshine", "uk", 35),
    q8_0!("moonshine-tiny-vi", "moonshine-tiny-vi", "moonshine", "vi", 35),
    q8_0!("moonshine-tiny-zh", "moonshine-tiny-zh", "moonshine", "zh", 35),
    q8_0!("moonshine-tiny", "moonshine-tiny", "moonshine", "en", 35),
    q8_0!("moss-transcribe-diarize", "MOSS-Transcribe-Diarize", "moss", "en,zh", 987),
    q8_0!("multitalker-parakeet-streaming-0.6b-v1", "multitalker-parakeet-streaming-0.6b-v1", "parakeet_rnnt", "en", 873),
    q8_0!("nemotron-3.5-asr-streaming-0.6b", "nemotron-3.5-asr-streaming-0.6b", "parakeet_rnnt", "32", 751),
    q8_0!("nemotron-speech-streaming-en-0.6b", "nemotron-speech-streaming-en-0.6b", "parakeet_rnnt", "en", 730),
    q8_0!("orukeet", "orukeet", "parakeet_tdt", "25 European", 740),
    q8_0!("parakeet-ctc-0.6b", "parakeet-ctc-0.6b", "parakeet_ctc", "en", 722),
    q8_0!("parakeet-ctc-1.1b", "parakeet-ctc-1.1b", "parakeet_ctc", "en", 1260),
    q8_0!("parakeet-primeline", "parakeet-primeline", "parakeet_tdt", "25 European", 740),
    q8_0!("parakeet-rnnt-0.6b", "parakeet-rnnt-0.6b", "parakeet_rnnt", "en", 730),
    q8_0!("parakeet-rnnt-1.1b", "parakeet-rnnt-1.1b", "parakeet_rnnt", "en", 1267),
    q8_0!("parakeet-tdt-1.1b", "parakeet-tdt-1.1b", "parakeet_tdt", "en", 1267),
    q8_0!("parakeet-tdt_ctc-1.1b", "parakeet-tdt_ctc-1.1b", "parakeet_tdt", "en", 1267),
    q8_0!("parakeet-tdt_ctc-110m", "parakeet-tdt_ctc-110m", "parakeet_tdt", "en", 135),
    q8_0!("qwen3-asr-0.6b", "Qwen3-ASR-0.6B", "qwen3_asr", "30", 850),
    q8_0!("qwen3-asr-1.7b", "Qwen3-ASR-1.7B", "qwen3_asr", "30", 2185),
    q8_0!("sensevoice-small", "SenseVoiceSmall", "sensevoice", "5", 253),
    q8_0!("voxtral-mini-3b-2507", "Voxtral-Mini-3B-2507", "voxtral", "8", 5000),
    q8_0!("voxtral-mini-4b-realtime-2602", "Voxtral-Mini-4B-Realtime-2602", "voxtral_realtime", "13", 4732),
    q8_0!("voxtral-small-24b-2507", "Voxtral-Small-24B-2507", "voxtral", "8", 25810),
    q8_0!("whisper-base.en", "whisper-base.en", "whisper", "en", 85),
    q8_0!("whisper-base", "whisper-base", "whisper", "99", 85),
    q8_0!("whisper-large-v2", "whisper-large-v2", "whisper", "99", 1668),
    q8_0!("whisper-large-v3-turbo", "whisper-large-v3-turbo", "whisper", "100", 886),
    q8_0!("whisper-large-v3", "whisper-large-v3", "whisper", "100", 1669),
    q8_0!("whisper-large", "whisper-large", "whisper", "99", 1668),
    q8_0!("whisper-medium.en", "whisper-medium.en", "whisper", "en", 831),
    q8_0!("whisper-medium", "whisper-medium", "whisper", "99", 832),
    q8_0!("whisper-small.en", "whisper-small.en", "whisper", "en", 270),
    q8_0!("whisper-small", "whisper-small", "whisper", "99", 270),
    q8_0!("whisper-tiny.en", "whisper-tiny.en", "whisper", "en", 46),
    q8_0!("whisper-tiny", "whisper-tiny", "whisper", "99", 46),
    hf("s1-mini", "superwhisper/s1-mini", "cleanup", "en", 1503),
    hf("kokoro-82m", "hexgrad/Kokoro-82M", "kokoro", "en (US, GB)", 327),
    hf("graphemes_to_phonemes_en_us", "PeterReid/graphemes_to_phonemes_en_us", "g2p", "en (US)", 3),
    hf("graphemes_to_phonemes_en_gb", "PeterReid/graphemes_to_phonemes_en_gb", "g2p", "en (GB)", 3),
    hf("mms-tts-eng", "facebook/mms-tts-eng", "vits", "en", 145),
];

impl Known {
    /// The files Trit reads from a folder of this kind: the list of its
    /// family row (`FAMILIES`), of its voice row (`tts::KIND_FILES`), or the
    /// files of a Hugging Face folder (the cleanup model).
    pub fn files(&self) -> Vec<&'static str> {
        if let Some(file) = self.file {
            return vec![file];
        }
        let files = crate::models::Row::of(self.kind)
            .map(|row| row.files)
            .or_else(|| crate::tts::files_of(self.kind))
            .unwrap_or(crate::models::HF_FILES);
        files.to_vec()
    }

    /// The family as people name it (`Parakeet`, `Text to speech`).
    pub fn family(&self) -> &'static str {
        match crate::models::Row::of(self.kind) {
            Some(row) => row.name,
            None if self.kind == crate::cleanup::CATALOG_KIND => crate::cleanup::FAMILY_NAME,
            None => crate::tts::FAMILY_NAME,
        }
    }

    /// Whether the model turns speech into text (a row of `FAMILIES`).
    pub fn is_speech_to_text(&self) -> bool {
        crate::models::Row::of(self.kind).is_some()
    }

    /// The command that downloads only the files Trit reads. The files are
    /// named one by one: on Windows `hf` expands a quoted `*.json` against
    /// the current folder, so an `--include` glob is not reliable.
    pub fn download_command(&self) -> String {
        let name = self.name;
        let get = format!(
            "hf download {} {} --local-dir models/{name}",
            self.repo,
            self.files().join(" "),
        );
        match self.file.filter(|file| file.ends_with(".tar.zst")) {
            // `;` works in PowerShell 5 too, where `&&` is an error.
            Some(file) => format!("{get}; tar --zstd -xf models/{name}/{file} -C models/{name}"),
            None => get,
        }
    }
}

/// A catalog entry by short name or repository.
pub fn known(name: &str) -> Option<&'static Known> {
    CATALOG.iter().find(|k| k.name == name || k.repo == name)
}

const fn index(name: &str) -> usize {
    let mut i = 0;
    while i < CATALOG.len() {
        if same(CATALOG[i].name, name) {
            return i;
        }
        i += 1;
    }
    panic!("a default is not in CATALOG")
}

const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The default of each kind of model: what `find_model`,
/// `find_cleanup_model`, and `find_voice` (in this order) look for, and
/// the phonemizer fallbacks (American, British).
pub(crate) const DEFAULT_MODEL: &Known = &CATALOG[index("parakeet-redux")];
pub(crate) const DEFAULT_CLEANUP: &Known = &CATALOG[index("s1-mini")];
pub(crate) const DEFAULT_VOICES: [&Known; 2] = [
    &CATALOG[index("kokoro-82m")],
    &CATALOG[index("mms-tts-eng")],
];
pub(crate) const PHONEMIZER_FALLBACK: [&Known; 2] = [
    &CATALOG[index("graphemes_to_phonemes_en_us")],
    &CATALOG[index("graphemes_to_phonemes_en_gb")],
];

/// Every `kind` of `CATALOG` is a `model_type` of `FAMILIES`, a voice kind
/// of `tts::KIND_FILES`, or `cleanup`: else the build fails.
const _: () = {
    let mut i = 0;
    while i < CATALOG.len() {
        let kind = CATALOG[i].kind;
        let mut known = same(kind, crate::cleanup::CATALOG_KIND);
        let mut f = 0;
        while f < crate::models::FAMILIES.len() {
            known |= same(kind, crate::models::FAMILIES[f].model_type);
            f += 1;
        }
        let mut v = 0;
        while v < crate::tts::KIND_FILES.len() {
            known |= same(kind, crate::tts::KIND_FILES[v].0);
            v += 1;
        }
        assert!(known, "a CATALOG kind has no family or voice");
        i += 1;
    }
};
