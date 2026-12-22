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

pub const CATALOG: &[Known] = &[
    hf(
        "parakeet-redux",
        "moondream/parakeet-redux",
        "parakeet_tdt",
        "25 European",
        178,
    ),
    hf(
        "parakeet-tdt-0.6b-v3",
        "nvidia/parakeet-tdt-0.6b-v3",
        "parakeet_tdt",
        "25 European",
        2508,
    ),
    hf(
        "parakeet-ultra",
        "moondream/parakeet-ultra",
        "parakeet_tdt",
        "25 European",
        1255,
    ),
    hf(
        "parakeet-rnnt-0.6b",
        "nvidia/parakeet-rnnt-0.6b",
        "parakeet_rnnt",
        "en",
        2467,
    ),
    pkg(
        "parakeet-unified-en-0.6b",
        "nvidia/parakeet-unified-en-0.6b",
        "parakeet_rnnt",
        "en",
        2474,
        "parakeet-unified-en-0.6b.nemo",
    ),
    // ggml Q8_0 files, as transcribe.cpp (the engine of Hex) runs them.
    pkg(
        "parakeet-unified-en-0.6b-q8_0",
        "handy-computer/parakeet-unified-en-0.6b-gguf",
        "parakeet_rnnt",
        "en",
        731,
        "parakeet-unified-en-0.6b-Q8_0.gguf",
    ),
    pkg(
        "parakeet-tdt-0.6b-v3-q8_0",
        "handy-computer/parakeet-tdt-0.6b-v3-gguf",
        "parakeet_tdt",
        "25 European",
        740,
        "parakeet-tdt-0.6b-v3-Q8_0.gguf",
    ),
    pkg(
        "parakeet-tdt-0.6b-v2-q8_0",
        "handy-computer/parakeet-tdt-0.6b-v2-gguf",
        "parakeet_tdt",
        "en",
        730,
        "parakeet-tdt-0.6b-v2-Q8_0.gguf",
    ),
    pkg(
        "parakeet-ultra-q8_0",
        "handy-computer/parakeet-ultra-gguf",
        "parakeet_tdt",
        "25 European",
        740,
        "parakeet-ultra-Q8_0.gguf",
    ),
    hf(
        "parakeet-ctc-0.6b",
        "nvidia/parakeet-ctc-0.6b",
        "parakeet_ctc",
        "en",
        2436,
    ),
    hf(
        "canary-1b-v2",
        "nvidia/canary-1b-v2",
        "canary",
        "25 European",
        3916,
    ),
    hf("whisper-tiny", "openai/whisper-tiny", "whisper", "99", 151),
    hf(
        "whisper-base.en",
        "openai/whisper-base.en",
        "whisper",
        "en",
        290,
    ),
    hf(
        "whisper-small.en",
        "openai/whisper-small.en",
        "whisper",
        "en",
        967,
    ),
    hf(
        "whisper-large-v3-turbo",
        "openai/whisper-large-v3-turbo",
        "whisper",
        "99",
        1618,
    ),
    hf(
        "whisper-large-v3",
        "openai/whisper-large-v3",
        "whisper",
        "99",
        3087,
    ),
    hf(
        "distil-large-v3.5",
        "distil-whisper/distil-large-v3.5",
        "whisper",
        "en",
        3026,
    ),
    hf(
        "moonshine-tiny",
        "UsefulSensors/moonshine-tiny",
        "moonshine",
        "en",
        108,
    ),
    hf(
        "moonshine-base",
        "UsefulSensors/moonshine-base",
        "moonshine",
        "en",
        246,
    ),
    hf(
        "qwen3-asr-0.6b",
        "Qwen/Qwen3-ASR-0.6B",
        "qwen3_asr",
        "30",
        1876,
    ),
    hf(
        "wav2vec2-base-960h",
        "facebook/wav2vec2-base-960h",
        "wav2vec2",
        "en",
        378,
    ),
    // The rest of transcribe.cpp's speech catalog: its Q8_0 GGUF file of each.
    pkg(
        "breeze-asr-25-q8_0",
        "handy-computer/Breeze-ASR-25-gguf",
        "whisper",
        "zh,en",
        1668,
        "Breeze-ASR-25-Q8_0.gguf",
    ),
    pkg(
        "canary-180m-flash-q8_0",
        "handy-computer/canary-180m-flash-gguf",
        "canary",
        "en,de,es,fr",
        218,
        "canary-180m-flash-Q8_0.gguf",
    ),
    pkg(
        "canary-1b-flash-q8_0",
        "handy-computer/canary-1b-flash-gguf",
        "canary",
        "en,de,es,fr",
        1048,
        "canary-1b-flash-Q8_0.gguf",
    ),
    pkg(
        "canary-1b-v2-q8_0",
        "handy-computer/canary-1b-v2-gguf",
        "canary",
        "25 European",
        1144,
        "canary-1b-v2-Q8_0.gguf",
    ),
    pkg(
        "canary-1b-q8_0",
        "handy-computer/canary-1b-gguf",
        "canary",
        "en,de,es,fr",
        1163,
        "canary-1b-Q8_0.gguf",
    ),
    pkg(
        "canary-qwen-2.5b-q8_0",
        "handy-computer/canary-qwen-2.5b-gguf",
        "canary_qwen",
        "en",
        2798,
        "canary-qwen-2.5b-Q8_0.gguf",
    ),
    pkg(
        "cohere-transcribe-03-2026-q8_0",
        "handy-computer/cohere-transcribe-03-2026-gguf",
        "canary",
        "14",
        2411,
        "cohere-transcribe-03-2026-Q8_0.gguf",
    ),
    pkg(
        "cohere-transcribe-arabic-07-2026-q8_0",
        "handy-computer/cohere-transcribe-arabic-07-2026-gguf",
        "canary",
        "en,ar",
        2411,
        "cohere-transcribe-arabic-07-2026-Q8_0.gguf",
    ),
    pkg(
        "cohere-transcribe-2.0-q8_0",
        "handy-computer/cohere-transcribe-2.0-gguf",
        "cohere_asr_v2",
        "14",
        2352,
        "cohere-transcribe-2.0-Q8_0.gguf",
    ),
    pkg(
        "cohere-transcribe-2.0-nano-q8_0",
        "handy-computer/cohere-transcribe-2.0-nano-gguf",
        "cohere_asr_v2",
        "14",
        528,
        "cohere-transcribe-2.0-nano-Q8_0.gguf",
    ),
    pkg(
        "phonon-2",
        "FermionResearch/Phonon-2",
        "parakeet_tdt",
        "en",
        164,
        "phonon-2.bps.tar.zst",
    ),
    pkg(
        "fun-asr-mlt-nano-2512-q8_0",
        "handy-computer/Fun-ASR-MLT-Nano-2512-gguf",
        "fun_asr_nano",
        "31",
        891,
        "Fun-ASR-MLT-Nano-2512-Q8_0.gguf",
    ),
    pkg(
        "fun-asr-nano-2512-q8_0",
        "handy-computer/Fun-ASR-Nano-2512-gguf",
        "fun_asr_nano",
        "zh,en,ja",
        891,
        "Fun-ASR-Nano-2512-Q8_0.gguf",
    ),
    pkg(
        "gigaam-v3-ctc-q8_0",
        "handy-computer/gigaam-v3-ctc-gguf",
        "gigaam_ctc",
        "ru",
        272,
        "gigaam-v3-ctc-Q8_0.gguf",
    ),
    pkg(
        "gigaam-v3-e2e-ctc-q8_0",
        "handy-computer/gigaam-v3-e2e-ctc-gguf",
        "gigaam_ctc",
        "ru",
        272,
        "gigaam-v3-e2e-ctc-Q8_0.gguf",
    ),
    pkg(
        "gigaam-v3-e2e-rnnt-q8_0",
        "handy-computer/gigaam-v3-e2e-rnnt-gguf",
        "gigaam_rnnt",
        "ru",
        274,
        "gigaam-v3-e2e-rnnt-Q8_0.gguf",
    ),
    pkg(
        "gigaam-v3-rnnt-q8_0",
        "handy-computer/gigaam-v3-rnnt-gguf",
        "gigaam_rnnt",
        "ru",
        273,
        "gigaam-v3-rnnt-Q8_0.gguf",
    ),
    pkg(
        "granite-4.0-1b-speech-q8_0",
        "handy-computer/granite-4.0-1b-speech-gguf",
        "granite_speech",
        "6",
        2560,
        "granite-4.0-1b-speech-Q8_0.gguf",
    ),
    pkg(
        "granite-speech-4.1-2b-nar-q8_0",
        "handy-computer/granite-speech-4.1-2b-nar-gguf",
        "granite_speech_nar",
        "5",
        2498,
        "granite-speech-4.1-2b-nar-Q8_0.gguf",
    ),
    pkg(
        "granite-speech-4.1-2b-plus-q8_0",
        "handy-computer/granite-speech-4.1-2b-plus-gguf",
        "granite_speech",
        "5",
        2346,
        "granite-speech-4.1-2b-plus-Q8_0.gguf",
    ),
    pkg(
        "granite-speech-4.1-2b-q8_0",
        "handy-computer/granite-speech-4.1-2b-gguf",
        "granite_speech",
        "6",
        2560,
        "granite-speech-4.1-2b-Q8_0.gguf",
    ),
    pkg(
        "granite-speech-5.0-470m-turboctc-nc-q8_0",
        "handy-computer/granite-speech-5.0-470m-turboctc-nc-gguf",
        "granite_ctc",
        "en",
        506,
        "granite-speech-5.0-470m-turboctc-nc-Q8_0.gguf",
    ),
    pkg(
        "granite-speech-5.0-470m-turboctc-q8_0",
        "handy-computer/granite-speech-5.0-470m-turboctc-gguf",
        "granite_ctc",
        "en",
        506,
        "granite-speech-5.0-470m-turboctc-Q8_0.gguf",
    ),
    pkg(
        "medasr-q8_0",
        "handy-computer/medasr-gguf",
        "medasr",
        "en",
        128,
        "medasr-Q8_0.gguf",
    ),
    pkg(
        "moonshine-base-ar-q8_0",
        "handy-computer/moonshine-base-ar-gguf",
        "moonshine",
        "ar",
        77,
        "moonshine-base-ar-Q8_0.gguf",
    ),
    pkg(
        "moonshine-base-ja-q8_0",
        "handy-computer/moonshine-base-ja-gguf",
        "moonshine",
        "ja",
        77,
        "moonshine-base-ja-Q8_0.gguf",
    ),
    pkg(
        "moonshine-base-ko-q8_0",
        "handy-computer/moonshine-base-ko-gguf",
        "moonshine",
        "ko",
        77,
        "moonshine-base-ko-Q8_0.gguf",
    ),
    pkg(
        "moonshine-base-uk-q8_0",
        "handy-computer/moonshine-base-uk-gguf",
        "moonshine",
        "uk",
        77,
        "moonshine-base-uk-Q8_0.gguf",
    ),
    pkg(
        "moonshine-base-vi-q8_0",
        "handy-computer/moonshine-base-vi-gguf",
        "moonshine",
        "vi",
        77,
        "moonshine-base-vi-Q8_0.gguf",
    ),
    pkg(
        "moonshine-base-zh-q8_0",
        "handy-computer/moonshine-base-zh-gguf",
        "moonshine",
        "zh",
        77,
        "moonshine-base-zh-Q8_0.gguf",
    ),
    pkg(
        "moonshine-base-q8_0",
        "handy-computer/moonshine-base-gguf",
        "moonshine",
        "en",
        77,
        "moonshine-base-Q8_0.gguf",
    ),
    pkg(
        "moonshine-streaming-medium-q8_0",
        "handy-computer/moonshine-streaming-medium-gguf",
        "moonshine_streaming",
        "en",
        296,
        "moonshine-streaming-medium-Q8_0.gguf",
    ),
    pkg(
        "moonshine-streaming-small-q8_0",
        "handy-computer/moonshine-streaming-small-gguf",
        "moonshine_streaming",
        "en",
        199,
        "moonshine-streaming-small-Q8_0.gguf",
    ),
    pkg(
        "moonshine-streaming-tiny-q8_0",
        "handy-computer/moonshine-streaming-tiny-gguf",
        "moonshine_streaming",
        "en",
        50,
        "moonshine-streaming-tiny-Q8_0.gguf",
    ),
    pkg(
        "moonshine-tiny-ar-q8_0",
        "handy-computer/moonshine-tiny-ar-gguf",
        "moonshine",
        "ar",
        35,
        "moonshine-tiny-ar-Q8_0.gguf",
    ),
    pkg(
        "moonshine-tiny-ja-q8_0",
        "handy-computer/moonshine-tiny-ja-gguf",
        "moonshine",
        "ja",
        35,
        "moonshine-tiny-ja-Q8_0.gguf",
    ),
    pkg(
        "moonshine-tiny-ko-q8_0",
        "handy-computer/moonshine-tiny-ko-gguf",
        "moonshine",
        "ko",
        35,
        "moonshine-tiny-ko-Q8_0.gguf",
    ),
    pkg(
        "moonshine-tiny-uk-q8_0",
        "handy-computer/moonshine-tiny-uk-gguf",
        "moonshine",
        "uk",
        35,
        "moonshine-tiny-uk-Q8_0.gguf",
    ),
    pkg(
        "moonshine-tiny-vi-q8_0",
        "handy-computer/moonshine-tiny-vi-gguf",
        "moonshine",
        "vi",
        35,
        "moonshine-tiny-vi-Q8_0.gguf",
    ),
    pkg(
        "moonshine-tiny-zh-q8_0",
        "handy-computer/moonshine-tiny-zh-gguf",
        "moonshine",
        "zh",
        35,
        "moonshine-tiny-zh-Q8_0.gguf",
    ),
    pkg(
        "moonshine-tiny-q8_0",
        "handy-computer/moonshine-tiny-gguf",
        "moonshine",
        "en",
        35,
        "moonshine-tiny-Q8_0.gguf",
    ),
    pkg(
        "moss-transcribe-diarize-q8_0",
        "handy-computer/MOSS-Transcribe-Diarize-gguf",
        "moss",
        "en,zh",
        987,
        "MOSS-Transcribe-Diarize-Q8_0.gguf",
    ),
    pkg(
        "multitalker-parakeet-streaming-0.6b-v1-q8_0",
        "handy-computer/multitalker-parakeet-streaming-0.6b-v1-gguf",
        "parakeet_rnnt",
        "en",
        873,
        "multitalker-parakeet-streaming-0.6b-v1-Q8_0.gguf",
    ),
    pkg(
        "nemotron-3.5-asr-streaming-0.6b-q8_0",
        "handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf",
        "parakeet_rnnt",
        "32",
        751,
        "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf",
    ),
    pkg(
        "nemotron-speech-streaming-en-0.6b-q8_0",
        "handy-computer/nemotron-speech-streaming-en-0.6b-gguf",
        "parakeet_rnnt",
        "en",
        730,
        "nemotron-speech-streaming-en-0.6b-Q8_0.gguf",
    ),
    pkg(
        "orukeet-q8_0",
        "handy-computer/orukeet-gguf",
        "parakeet_tdt",
        "25 European",
        740,
        "orukeet-Q8_0.gguf",
    ),
    pkg(
        "parakeet-ctc-0.6b-q8_0",
        "handy-computer/parakeet-ctc-0.6b-gguf",
        "parakeet_ctc",
        "en",
        722,
        "parakeet-ctc-0.6b-Q8_0.gguf",
    ),
    pkg(
        "parakeet-ctc-1.1b-q8_0",
        "handy-computer/parakeet-ctc-1.1b-gguf",
        "parakeet_ctc",
        "en",
        1260,
        "parakeet-ctc-1.1b-Q8_0.gguf",
    ),
    pkg(
        "parakeet-primeline-q8_0",
        "handy-computer/parakeet-primeline-gguf",
        "parakeet_tdt",
        "25 European",
        740,
        "parakeet-primeline-Q8_0.gguf",
    ),
    pkg(
        "parakeet-rnnt-0.6b-q8_0",
        "handy-computer/parakeet-rnnt-0.6b-gguf",
        "parakeet_rnnt",
        "en",
        730,
        "parakeet-rnnt-0.6b-Q8_0.gguf",
    ),
    pkg(
        "parakeet-rnnt-1.1b-q8_0",
        "handy-computer/parakeet-rnnt-1.1b-gguf",
        "parakeet_rnnt",
        "en",
        1267,
        "parakeet-rnnt-1.1b-Q8_0.gguf",
    ),
    pkg(
        "parakeet-tdt-1.1b-q8_0",
        "handy-computer/parakeet-tdt-1.1b-gguf",
        "parakeet_tdt",
        "en",
        1267,
        "parakeet-tdt-1.1b-Q8_0.gguf",
    ),
    pkg(
        "parakeet-tdt_ctc-1.1b-q8_0",
        "handy-computer/parakeet-tdt_ctc-1.1b-gguf",
        "parakeet_tdt",
        "en",
        1267,
        "parakeet-tdt_ctc-1.1b-Q8_0.gguf",
    ),
    pkg(
        "parakeet-tdt_ctc-110m-q8_0",
        "handy-computer/parakeet-tdt_ctc-110m-gguf",
        "parakeet_tdt",
        "en",
        135,
        "parakeet-tdt_ctc-110m-Q8_0.gguf",
    ),
    pkg(
        "qwen3-asr-0.6b-q8_0",
        "handy-computer/Qwen3-ASR-0.6B-gguf",
        "qwen3_asr",
        "30",
        850,
        "Qwen3-ASR-0.6B-Q8_0.gguf",
    ),
    pkg(
        "qwen3-asr-1.7b-q8_0",
        "handy-computer/Qwen3-ASR-1.7B-gguf",
        "qwen3_asr",
        "30",
        2185,
        "Qwen3-ASR-1.7B-Q8_0.gguf",
    ),
    pkg(
        "sensevoice-small-q8_0",
        "handy-computer/SenseVoiceSmall-gguf",
        "sensevoice",
        "5",
        253,
        "SenseVoiceSmall-Q8_0.gguf",
    ),
    pkg(
        "voxtral-mini-3b-2507-q8_0",
        "handy-computer/Voxtral-Mini-3B-2507-gguf",
        "voxtral",
        "8",
        5000,
        "Voxtral-Mini-3B-2507-Q8_0.gguf",
    ),
    pkg(
        "voxtral-mini-4b-realtime-2602-q8_0",
        "handy-computer/Voxtral-Mini-4B-Realtime-2602-gguf",
        "voxtral_realtime",
        "13",
        4732,
        "Voxtral-Mini-4B-Realtime-2602-Q8_0.gguf",
    ),
    pkg(
        "voxtral-small-24b-2507-q8_0",
        "handy-computer/Voxtral-Small-24B-2507-gguf",
        "voxtral",
        "8",
        25810,
        "Voxtral-Small-24B-2507-Q8_0.gguf",
    ),
    pkg(
        "whisper-base.en-q8_0",
        "handy-computer/whisper-base.en-gguf",
        "whisper",
        "en",
        85,
        "whisper-base.en-Q8_0.gguf",
    ),
    pkg(
        "whisper-base-q8_0",
        "handy-computer/whisper-base-gguf",
        "whisper",
        "99",
        85,
        "whisper-base-Q8_0.gguf",
    ),
    pkg(
        "whisper-large-v2-q8_0",
        "handy-computer/whisper-large-v2-gguf",
        "whisper",
        "99",
        1668,
        "whisper-large-v2-Q8_0.gguf",
    ),
    pkg(
        "whisper-large-v3-turbo-q8_0",
        "handy-computer/whisper-large-v3-turbo-gguf",
        "whisper",
        "100",
        886,
        "whisper-large-v3-turbo-Q8_0.gguf",
    ),
    pkg(
        "whisper-large-v3-q8_0",
        "handy-computer/whisper-large-v3-gguf",
        "whisper",
        "100",
        1669,
        "whisper-large-v3-Q8_0.gguf",
    ),
    pkg(
        "whisper-large-q8_0",
        "handy-computer/whisper-large-gguf",
        "whisper",
        "99",
        1668,
        "whisper-large-Q8_0.gguf",
    ),
    pkg(
        "whisper-medium.en-q8_0",
        "handy-computer/whisper-medium.en-gguf",
        "whisper",
        "en",
        831,
        "whisper-medium.en-Q8_0.gguf",
    ),
    pkg(
        "whisper-medium-q8_0",
        "handy-computer/whisper-medium-gguf",
        "whisper",
        "99",
        832,
        "whisper-medium-Q8_0.gguf",
    ),
    pkg(
        "whisper-small.en-q8_0",
        "handy-computer/whisper-small.en-gguf",
        "whisper",
        "en",
        270,
        "whisper-small.en-Q8_0.gguf",
    ),
    pkg(
        "whisper-small-q8_0",
        "handy-computer/whisper-small-gguf",
        "whisper",
        "99",
        270,
        "whisper-small-Q8_0.gguf",
    ),
    pkg(
        "whisper-tiny.en-q8_0",
        "handy-computer/whisper-tiny.en-gguf",
        "whisper",
        "en",
        46,
        "whisper-tiny.en-Q8_0.gguf",
    ),
    pkg(
        "whisper-tiny-q8_0",
        "handy-computer/whisper-tiny-gguf",
        "whisper",
        "99",
        46,
        "whisper-tiny-Q8_0.gguf",
    ),
    hf("s1-mini", "superwhisper/s1-mini", "cleanup", "en", 1503),
    hf(
        "kokoro-82m",
        "hexgrad/Kokoro-82M",
        "kokoro",
        "en (US, GB)",
        327,
    ),
    hf(
        "graphemes_to_phonemes_en_us",
        "PeterReid/graphemes_to_phonemes_en_us",
        "g2p",
        "en (US)",
        3,
    ),
    hf(
        "graphemes_to_phonemes_en_gb",
        "PeterReid/graphemes_to_phonemes_en_gb",
        "g2p",
        "en (GB)",
        3,
    ),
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
