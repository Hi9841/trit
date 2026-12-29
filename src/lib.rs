//! Trit: speech to text and text to speech with its own kernels and no
//! inference library, and no Python. It runs the models in `models/`; the
//! files are read as published on Hugging Face. Models run on the CPU by
//! default (`Device::Cpu`); when built with the default `gpu` feature, callers
//! can opt into GPU acceleration with `Device::Gpu` or `Device::Auto`.
//! Without the `gpu` feature every product runs on the CPU.
//!
//! ```no_run
//! let model = trit::find_model(None).expect("model not found");
//! let engine = trit::Trit::load(&model).unwrap();
//! let samples = trit::read_wav(std::path::Path::new("take.wav")).unwrap();
//! println!("{}", engine.transcribe(&samples));
//! ```

// First, so its `multiversion!` macro is in scope for the modules below.
#[macro_use]
mod cpu;
mod audio;
mod catalog;
mod cleanup;
mod config;
mod device;
#[cfg(feature = "gpu")]
mod gpu;
mod layers;
mod locate;
mod models;
mod options;
#[doc(hidden)]
pub mod prof;
mod text;
mod tts;

use std::path::Path;

pub use audio::resample::resample;
pub use audio::wav::{read_wav, write_wav};
pub use catalog::{known, Known, CATALOG};
pub use cleanup::{Cleaner, Context, Structure, Style, Styling, UnknownName, CLEANUP_REPO};
pub use cpu::gemm::Precision;
pub use cpu::{cpu_path, isa_problem, threads, Spread};
pub(crate) use device::active_device;
pub use device::{gpu_adapter, gpu_path, gpu_weight_bytes, Device};
pub use locate::{
    candidates, find_cleanup_model, find_model, find_voice, is_model, is_voice,
    missing_cleanup_model, missing_model, missing_voice, model_candidates, MODEL_FILES, MODEL_REPO,
};
pub use models::parts::logit_bias::BiasWeights;
pub use models::MODEL_TYPES;
pub use options::{hundredths, joined, language_code, Cancel, Options, Segment, Task};
pub use tts::{
    find_phonemizer_fallback, phonemize, voice_accent, Voice, Voicing, PHONEMIZER_FALLBACKS,
    VOICE_REPO, VOICE_REPOS,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Times the kernels in isolation (`examples/kernel_bench.rs`).
#[doc(hidden)]
pub fn kernel_bench(args: &[String]) -> Vec<String> {
    cpu::bench::run(args)
}

/// Where the engine writes what a call cannot return: a GPU failure and the
/// change to the CPU, and the GPU profile.
type Log = std::sync::Arc<dyn Fn(&str) + Send + Sync>;
static LOG: parking_lot::RwLock<Option<Log>> = parking_lot::RwLock::new(None);

/// Sends the engine's messages to `sink` (a line each, without a line end),
/// or to stderr again with `None`. A program with no console (a desktop
/// app, a service) sees GPU failures only this way. `sink` can run on any
/// thread, and must not call Trit.
pub fn set_log(sink: Option<Log>) {
    *LOG.write() = sink;
}

/// One message of the engine, for `set_log`'s sink or stderr.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn log(message: &str) {
    let sink = LOG.read().clone();
    match sink {
        Some(sink) => sink(message),
        #[allow(clippy::print_stderr)]
        None => eprintln!("trit: {message}"),
    }
}
/// `transcribe` takes mono samples at this rate; `resample` makes them
/// from audio at another rate.
pub const SAMPLE_RATE: u32 = 16_000;

/// How to load a model. `LoadOptions::default()` uses `Precision::Auto`,
/// `Device::Cpu`, and the mapped weight cache (`cache: true`).
/// Pass `Device::Gpu` (or `Device::Auto`, which picks the GPU for a family
/// with a resident GPU path on the active backend) to opt into GPU execution. `TRIT_DEVICE` overrides `device`
/// and `TRIT_CACHE` overrides `cache` at load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadOptions {
    pub precision: Precision,
    pub device: Device,
    /// Keep converted weights in `<model>/.trit/` and map that file directly
    /// on later loads. Mapped weights count as shared file memory rather than
    /// private heap memory (dropping private RAM by >90 % and cutting warm
    /// loads of large models by 10-30x), and the OS can drop and reload their
    /// pages under pressure. Each file carries a source fingerprint and full
    /// payload/index checksums, rebuilding automatically if the model changes
    /// and falling back silently on read-only or non-local disks.
    pub cache: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            precision: Precision::Auto,
            device: Device::Cpu,
            cache: true,
        }
    }
}

/// One loaded model. Load once and keep it. `Trit` is `Send + Sync`; calls
/// from several threads start on the CPU in the order they came: one at a
/// time, or two at a time on a CPU with two L3 domains.
pub struct Trit {
    model: models::Model,
    mapping: Option<std::sync::Arc<cpu::store::Mapping>>,
    cache_hit: bool,
}

impl std::fmt::Debug for Trit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Trit")
            .field("kind", &self.kind())
            .field("cache_hit", &self.cache_hit)
            .finish_non_exhaustive()
    }
}

impl Trit {
    /// Loads a model folder with `LoadOptions::default()` (`Device::Cpu`,
    /// `Precision::Auto`, mapped weight cache enabled). The family comes from
    /// `model_type` in its `config.json`; see `MODEL_TYPES`.
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        Self::load_with(model_dir, &LoadOptions::default())
    }

    /// `load`, with a choice of precision, device, and cache.
    pub fn load_with(model_dir: &Path, options: &LoadOptions) -> Result<Self, String> {
        Self::load_reporting(model_dir, options, None)
    }

    /// `load_with`; `progress` gets the fraction of the load done, from 0
    /// to 1. It never goes back. The calls come from the thread that loads
    /// and from the worker threads of the team, so `progress` must not
    /// touch state of one thread.
    pub fn load_reporting(
        model_dir: &Path,
        options: &LoadOptions,
        progress: Option<std::sync::Arc<dyn Fn(f32) + Send + Sync>>,
    ) -> Result<Self, String> {
        let gpu_before = gpu_weight_bytes();
        let name = match device::may_use_gpu(options.device) {
            true => cpu::store::gpu_file_name,
            false => cpu::store::file_name,
        };
        let cache =
            cpu::store::cache_enabled(options.cache).then(|| name(options.precision.name()));
        #[cfg(all(feature = "gpu", not(target_vendor = "apple")))]
        gpu::set_cache_enabled(cache.is_some());
        let loaded = cpu::store::load(model_dir, cache, progress, release_memory, || {
            models::Model::load(model_dir, options.precision, options.device)
        })?;
        // GPU weight upload faults cached CPU weight pages on Unix; release those
        // clean pages immediately while keeping the mapping valid for fallbacks.
        // The weights that stay mapped hold the mapping themselves.
        let (mapping, on_gpu) = (loaded.mapping, gpu_weight_bytes() > gpu_before);
        let mapping = match mapping {
            Some(mapping) if on_gpu => {
                mapping.release_pages();
                // To unmap a file takes 30 ms and more: not while a caller waits.
                let _ = std::thread::Builder::new().spawn(move || drop(mapping));
                None
            }
            mapping => mapping,
        };
        Ok(Self {
            model: loaded.model,
            mapping,
            cache_hit: loaded.cache_hit,
        })
    }

    /// Hints to the OS to fault mapped cache weight pages into RAM
    /// sequentially. No-op when the model was loaded without a mapped cache.
    pub fn prefetch_weights(&self) {
        #[cfg(all(feature = "gpu", target_vendor = "apple"))]
        gpu::metal::keep_ready_if_init();
        if let Some(mapping) = &self.mapping {
            mapping.prefetch();
        }
    }

    /// For a process that ends now: frees only what the system would take
    /// longer for, a mapped cache.
    #[doc(hidden)]
    pub fn leave(mut self) {
        let mapping = self.mapping.take();
        std::mem::forget(self);
        if let Some(mapping) = mapping {
            // SAFETY: the model that reads the buffers is gone but for its
            // memory, and `mapping` stays with it.
            unsafe { mapping.unmap_at_exit() };
            std::mem::forget(mapping);
        }
    }

    /// True when this model loaded from an existing mapped weight cache.
    pub fn loaded_from_cache(&self) -> bool {
        self.cache_hit
    }

    /// The model family, for example `parakeet_tdt`.
    pub fn kind(&self) -> &'static str {
        self.model.kind()
    }

    /// Whether this model loaded a GPU execution path, including any
    /// fallback to CPU decided while loading the weights.
    pub fn uses_gpu(&self) -> bool {
        !self.model.on_cpu
    }

    /// 16 kHz mono samples to text, with `Options::default()`.
    pub fn transcribe(&self, samples: &[f32]) -> String {
        self.transcribe_with(samples, &Options::default())
    }

    /// 16 kHz mono samples to text.
    ///
    /// # Panics
    /// When the GPU fails and the weights for the CPU cannot be read, because
    /// the model folder is gone or the memory is full. The next call tries again.
    pub fn transcribe_with(&self, samples: &[f32], options: &Options) -> String {
        self.model.transcribe(&audio::sanitized(samples), options)
    }

    /// Transcribe independent 16 kHz mono recordings in input order. Supported
    /// Parakeet GPU models can share work across clips. Other paths transcribe
    /// each recording separately with the same options.
    pub fn transcribe_batch(&self, clips: &[&[f32]], options: &Options) -> Vec<String> {
        let clean: Vec<_> = clips.iter().map(|clip| audio::sanitized(clip)).collect();
        let inputs: Vec<_> = clean.iter().map(|clip| clip.as_ref()).collect();
        self.model.transcribe_batch(&inputs, options)
    }

    /// The text and, with `timestamps`, its segments. With timestamps the
    /// text is the segments joined.
    pub fn transcript(
        &self,
        samples: &[f32],
        options: &Options,
        timestamps: bool,
    ) -> (String, Vec<Segment>) {
        if timestamps {
            let segments = self.segments(samples, options);
            (joined(&segments), segments)
        } else {
            (self.transcribe_with(samples, options), Vec::new())
        }
    }

    /// The text in timed segments: sentences or pauses for Parakeet (from
    /// the times its decoder emits tokens), one per window of up to 30 s for
    /// Whisper and Moonshine, and 40 s for Canary.
    pub fn segments(&self, samples: &[f32], options: &Options) -> Vec<Segment> {
        self.model.segments(&audio::sanitized(samples), options)
    }

    /// Whether the model can obey `options`. Fails for a language that the
    /// model does not take: a code outside the model's list (Whisper,
    /// Canary), or, for a model with no list, a code that is not ISO 639-1
    /// (`eng` for `en`). A call with such a code runs as if no language was
    /// given, so check the options that come from a user or a config file.
    pub fn check(&self, options: &Options) -> Result<(), String> {
        self.model.check(options)
    }

    /// Terms to favor while decoding, as written ("Kubernetes", "PostgreSQL").
    /// Returns the terms the model cannot spell; they are skipped. An empty
    /// list clears the dictionary.
    pub fn set_dictionary(&self, terms: &[String], weights: BiasWeights) -> Vec<String> {
        self.model.set_dictionary(terms, weights)
    }
}

/// Returns the memory that loading and transcribing freed to the system.
/// The engines take their temporaries from mimalloc (when the host's global
/// allocator is mimalloc, as in the CLI, the C library, and TDT), which keeps
/// freed pages for reuse. Every load (`Trit`, `Cleaner`, `Voice`) calls it
/// at its end. Call it when the app goes idle, not between calls: the next
/// call would allocate the pages again. The calling thread discards its
/// scratch buffers and Trit workers discard theirs when idle. Other host
/// threads keep theirs until they call this function or exit. It also
/// drops the position tables that recordings longer than 30 s built. With the
/// `gpu` feature it also frees the pooled GPU buffers and the staging buffers
/// of dropped GPU models.
pub fn release_memory() {
    models::release_caches();
    cpu::buf::clear_pool();
    #[cfg(feature = "gpu")]
    gpu::trim();
    // Each thread's heap keeps the pages its own frees left (layers load
    // on the workers); ask each worker to collect asynchronously without
    // blocking `team::submit`.
    cpu::team::request_collect();
}

#[cfg(feature = "dxil-gen")]
#[doc(hidden)]
pub fn dxil_gen(out_dir: &Path) -> Result<(), String> {
    gpu::dxil::generate(out_dir)
}

#[cfg(feature = "dxil-gen")]
#[doc(hidden)]
pub fn dxil_keys() -> Vec<(String, &'static str)> {
    gpu::dxil::list_keys()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_options_defaults_to_cpu_auto_precision_and_cache() {
        let options = LoadOptions::default();
        assert_eq!(Device::default(), Device::Cpu);
        assert_eq!(options.device, Device::Cpu);
        assert_eq!(options.precision, Precision::Auto);
        assert!(options.cache);
    }

    #[test]
    fn log_sink_allows_reentrant_set_log() {
        set_log(Some(std::sync::Arc::new(|_| set_log(None))));
        log("reentrant test");
        set_log(None);
    }

    #[test]
    fn wav_rejects_zero_rate_and_zero_channels() {
        let path = std::env::temp_dir().join(format!("trit-wav-edge-{}.wav", std::process::id()));
        assert!(write_wav(&path, &[0.0], 0).is_err());
        // Minimal RIFF/WAVE with channels = 0 in fmt chunk.
        let mut bad = Vec::new();
        bad.extend_from_slice(b"RIFF");
        bad.extend_from_slice(&36u32.to_le_bytes());
        bad.extend_from_slice(b"WAVEfmt ");
        bad.extend_from_slice(&16u32.to_le_bytes());
        bad.extend_from_slice(&1u16.to_le_bytes());
        bad.extend_from_slice(&0u16.to_le_bytes()); // channels = 0
        bad.extend_from_slice(&16000u32.to_le_bytes());
        bad.extend_from_slice(&32000u32.to_le_bytes());
        bad.extend_from_slice(&2u16.to_le_bytes());
        bad.extend_from_slice(&16u16.to_le_bytes());
        bad.extend_from_slice(b"data");
        bad.extend_from_slice(&0u32.to_le_bytes());
        std::fs::write(&path, &bad).unwrap();
        assert!(read_wav(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
