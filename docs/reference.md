# Trit reference

Trit is an offline speech-to-text and text-to-speech engine. It runs
Parakeet, Canary, Whisper, and Moonshine checkpoints as published on Hugging
Face, with its own kernels: no Python, no PyTorch, no ONNX Runtime.
Trit runs on the **CPU by default** (`Device::Cpu`, `--device cpu`,
`device="cpu"`). GPU acceleration (CUDA, Vulkan, DirectX 12, Metal) is compiled in
by default (`default = ["gpu"]`) so callers can opt in at runtime with
`--device gpu`, `Device::Gpu`, `device="gpu"`, or `TRIT_DEVICE=gpu`, or choose
`auto` (GPU for Parakeet on a hardware GPU, for Whisper on CUDA, and for
Cohere Transcribe 2 on CUDA or Metal; CPU otherwise); see [GPU](#gpu). Pass `--no-default-features` for a smaller
CPU-only build with no GPU dependencies.
Trit can also clean a raw transcript with Superwhisper S1-mini, and speak text
with Kokoro-82M (28 English voices) or a VITS voice (Meta MMS-TTS).

[TDT](https://github.com/Hi9841/tdt), an offline dictation app for Windows,
uses Trit for all of its speech.
Trit uses the [MIT License](../LICENSE).
The website, with benchmarks and a comparison: <https://hi9841.github.io/trit/>.

**Coding agents, scripts, and developers:** read [AGENTS.md](../AGENTS.md) first for integration steps and repository rules.

## Start here

| You want to | Go to |
|---|---|
| Transcribe files from a shell or a script | [Quick start](#quick-start), then [Command line](#command-line) |
| Put Trit into a Rust program | [Rust](#rust) |
| Put Trit into a C, C++, Go, Swift, or Zig program | [C ABI](#c-abi) |
| Put Trit into a Python, C#, or Node program | [Python](#python), [C# and .NET](#c-and-net), [Node and Bun](#node-and-bun) |
| Select a model | [Select a model](#select-a-model) |
| Make speech from text | [Text to speech](#text-to-speech) |
| Know what every integration must do | [The contract](#the-contract) |

## Quick start

```powershell
git clone https://github.com/Hi9841/trit
cd trit
cargo build --release                       # the CLI and the Rust library
hf download moondream/parakeet-redux config.json tokenizer.json model.safetensors --local-dir models/parakeet-redux
./target/release/trit transcribe take.wav
```

```text
model: ~/tdt/trit/models/parakeet-redux
files: 1 transcribed, 0 failed, 6.0 s of audio in 0.04 s (172x realtime)
results[1]{file,seconds,ms,text}:
  take.wav,6.0,35,"Restart the Kubernetes pod, then check the PostgreSQL logs."
```

To get only the command line, without the source folder:
`cargo install --git https://github.com/Hi9841/trit` puts `trit` on your PATH.

`trit doctor` tells you what is missing and how to fix it. `trit models`
lists the models, where they are on this computer, and the download command
of each.

## The contract

Every integration, in every language, follows these rules.

| Topic | Rule |
|---|---|
| Audio | Mono `f32` samples in -1..1, at 16 kHz. For samples at another rate (a microphone gives 44.1 or 48 kHz), give the rate: `sample_rate` in the C ABI and the bindings, `trit::resample` in Rust. Trit then resamples (4 to 384 kHz). Samples at another rate with no rate give wrong text and no error. `read_wav` and the CLI read WAV at any of these rates (16, 24, or 32-bit PCM, or 32-bit float; also in the extensible format) and mix channels to mono. Convert other formats first: `ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`. |
| Load once | Loading takes 0.2 s (Redux) to 5 s (the large models). Load one engine when the program starts and keep it. |
| Threads | `Trit` and `Cleaner` are `Send + Sync`. Share one engine between threads (`Arc` in Rust). Calls from several threads are safe. CPU calls of one process start in the order they came, also on different engines. They run one at a time, or two at a time on a CPU with two L3 domains (two-CCD Ryzen), each on the cores of one domain. A call that runs alone keeps the cores that are best for its model. A call that has run for 20 ms gives its place to the calls that wait at its next pause (the windows of a recording, the tokens of the cleaner, the blocks of a voice). A call that waits can be cancelled. |
| Model | A model is a Hugging Face folder with `config.json` and `model.safetensors`. Give a folder, a name from the [catalog](#models), or nothing (the default is `parakeet-redux`). |
| Output | Plain text. An empty string means no speech. `segments` gives timed parts. |
| Errors | Rust returns `Err(String)` with the cause and the fix. The C ABI returns NULL or -1; read `trit_last_error()`. The bindings raise `TritError` (Python, Node) or `TritException` (C#). |
| Memory | Trit keeps a buffer pool (up to 16 MB between calls, up to 128 MB while a call runs) and scratch per thread for the next call. Call `release_memory()` when the program goes idle. With `LoadOptions::cache`, the weights are a mapped file, not private memory (see "Weight cache"). |
| Language | `en` for English apps. Without a language, multilingual Whisper detects it. A code that the model does not take fails in the CLI, the C ABI, and the bindings; in Rust, `Trit::check(&Options)` gives the same error. See [Languages](#languages). |

## Select a model

Measured on 456 English clips (LibriSpeech test-clean and test-other,
developer terms, everyday dictation), AMD Ryzen 9 7950X3D, Trit's default CPU
settings. Full results: [docs/engine-comparison.md](engine-comparison.md).

| Model | Size | Word error rate | Time per clip | Memory | Use it for |
|---|---:|---:|---:|---:|---|
| `parakeet-redux` | 178 MB | 3.37 % | 18 ms | 529 MB | The default: small, fast, accurate. TDT uses it. |
| `parakeet-tdt-0.6b-v3` | 2.5 GB | **2.38 %** | 22 ms | 959 MB | The fewest errors. 25 European languages. |
| `moonshine-tiny` | 108 MB | 6.41 % | 14 ms | 233 MB | The smallest English model. |
| `moonshine-base` | 246 MB | 4.79 % | 28 ms | 359 MB | Small English model, fewer errors than tiny. |
| `whisper-tiny` | 151 MB | 8.84 % | 25 ms | 195 MB | 99 languages in a small model. |
| `whisper-base.en` | 290 MB | 5.45 % | 27 ms | 291 MB | Whisper for English. |

Time per clip is the median on LibriSpeech test-clean (clips of 2 to 35 s).
Memory is the working set after all clips.

## Command line

`trit` is built for agents ([AXI](https://axi.md)): TOON output on stdout,
errors on stdout as `error:` and `help:` lines, exit 0 (success), 1 (error),
2 (usage error), and no prompts. `trit` with no arguments shows the live state.
The agent skill for the CLI is [skill/SKILL.md](../skill/SKILL.md).

| Command | What it does |
|---|---|
| `trit` | Home view: the binary, the models, the CPU path, next commands |
| `trit transcribe <path>...` | Text of WAV files, or of every WAV file in a folder |
| `trit clean "<text>"` | A raw transcript as clean written English (S1-mini) |
| `trit speak "<text>"` | Speech of the text as a WAV file (Kokoro or MMS-TTS); see [Text to speech](#text-to-speech) |
| `trit phonemes "<text>"` | The phonemes Kokoro speaks for English text |
| `trit voices` | The voices of a Kokoro folder |
| `trit models` | The models Trit runs, where they are, how to get them |
| `trit doctor` | Where Trit looks for models, and the fix for each problem |
| `trit skill [--check <file>]` | The agent skill, made from the help text |
| `trit --version` | The version |

Flags of `transcribe`:

| Flag | Default | Meaning |
|---|---|---|
| `--model <dir or name>` | parakeet-redux | The speech model |
| `--language <code>` | detect | ISO 639-1 code (`en`, `de`, `fr`) |
| `--dictionary <file>` | none | Terms to favor, one per line (not CTC models: they skip every term) |
| `--task transcribe\|translate` | `transcribe` | `translate` writes English (multilingual Whisper, Canary) |
| `--timestamps` | off | Timed segments too: sentences for Parakeet, windows for the others |
| `--precision auto\|int8\|f16\|f32\|q8_0` | `auto` | How the weights are held; see [Precision](#precision) |
| `--device cpu\|gpu\|auto` | `cpu` | Where the products run; see [GPU](#gpu). `TRIT_DEVICE` overrides this |
| `--no-cache` | off (cache on) | Do not read or write `<model>/.trit/` mapped weight caches. `TRIT_CACHE=0` overrides |
| `--beam <n>` | 5 for Whisper and Moonshine, 1 for Canary | Beams; 1 is greedy, at most 16 |
| `--cleanup` | off | Clean each transcript with S1-mini; `--cleanup-model`, `--styling`, `--structure`, `--context` as for `clean` |
| `--format toon\|json\|text` | `toon` | `json` for programs; `text` gives one transcript per line |
| `--full` | off | Do not cut transcripts over 500 characters in a list of several files |

```powershell
trit transcribe clips/ --model whisper-large-v3-turbo --format json
trit transcribe interview.wav --model parakeet-tdt-0.6b-v3 --language de
trit transcribe take.wav --dictionary terms.txt --cleanup --format text
trit transcribe meeting.wav --timestamps --precision f32
trit transcribe meeting.wav --device gpu
trit clean "so um send the report by friday no wait thursday"
trit speak "The build passed. Ship it." --out done.wav
```

A program that cannot load a library can run the CLI as a subprocess with
`--format json` and read stdout.

## Rust

Trit is not on crates.io. Add it from git (or by path in a checkout):

```toml
[dependencies]
trit = { git = "https://github.com/Hi9841/trit" }
```

```rust
use std::path::Path;

let dir = trit::find_model(None).ok_or_else(|| trit::missing_model(None))?;  // parakeet-redux
let engine = trit::Trit::load(&dir)?;                    // load once, keep it
let samples = trit::read_wav(Path::new("take.wav"))?;   // 16 kHz mono f32, resampled if the file has another rate
// Samples from a microphone at 48 kHz: let samples = trit::resample(&mic, 48_000)?;
let text = engine.transcribe_with(&samples, &trit::Options::language("en"));

for segment in engine.segments(&samples, &trit::Options::language("en")) {
    println!("{:.2}-{:.2} {}", segment.start, segment.end, segment.text);
}
let skipped = engine.set_dictionary(&["Kubernetes".into()], trit::BiasWeights::default());
trit::release_memory();                                  // when the app goes idle
```

| Item | Meaning |
|---|---|
| `Trit::load(dir) -> Result<Trit, String>` | Loads a model folder with `LoadOptions::default()` (`Device::Cpu`, `Precision::Auto`, `cache: true`); the family comes from `config.json` |
| `Trit::load_with(dir, &LoadOptions { precision, device, cache })` | The same with a `Precision` (`Auto`, `Int8`, `F16`, `F32`, `Q8_0`), a `Device` (`Cpu` default, `Gpu`, `Auto`), and `cache` (`true` default; see "Weight cache") |
| `Trit::load_reporting(dir, &LoadOptions, Option<Arc<dyn Fn(f32) + Send + Sync>>)` | `load_with`; the function gets the fraction loaded, 0 to 1, for a progress bar. The value never goes back. The calls come from the loading thread and from worker threads |
| `Trit::transcribe(&self, &[f32]) -> String` | Text; the model detects the language |
| `Trit::transcribe_with(&self, &[f32], &Options) -> String` | Text with `Options { language, task, beam, fallback, cancel }` |
| `Cancel::new()`, `Cancel::cancel(&self)`, `Cancel::is_cancelled(&self)` | Stops a call from another thread through `Options::cancel`. Parakeet stops between encoder blocks, decoder steps, and windows. The other families stop between windows (30 s to 2 minutes of audio each). A cancelled call returns no text. A flag stays set: use a new one for each call. The C ABI has `trit_cancel(engine)` |
| `Trit::segments(&self, &[f32], &Options) -> Vec<Segment>` | Timed parts: `start`, `end` in seconds, `text` |
| `Trit::kind(&self) -> &str` | The family: one of `MODEL_TYPES`, for example `parakeet_tdt` or `whisper` |
| `Trit::check(&self, &Options) -> Result<(), String>` | Whether the model takes the language of the options: a code of the model's list (Whisper, Canary), or, for a model with no list, an ISO 639-1 code. `transcribe` does not fail for a code that fails here; it runs as if no language was given |
| `Trit::uses_gpu(&self) -> bool` | Whether this model loaded a GPU path. Individual operations can still use the CPU. |
| `Trit::set_dictionary(&self, &[String], BiasWeights) -> Vec<String>` | Terms to favor; returns the terms the model does not use (Parakeet: terms it cannot spell; Whisper: the first terms of a list longer than its prompt) |
| `set_log(Option<Arc<dyn Fn(&str) + Send + Sync>>)` | Sends the engine's messages (a GPU failure and the change to the CPU) to a function. Without it they go to stderr |
| `release_memory()` | Clears the shared buffer pool and the caller's scratch buffers. Trit workers clear theirs when idle. Other application threads keep their own scratch until they call this function or exit. Drops FastConformer position tables built for recordings over 30 s. The next long recording rebuilds them. |
| `Cleaner::load(dir)`, `Cleaner::load_with(dir, &LoadOptions)`, `Cleaner::clean(&self, &str, &Style) -> String` | S1-mini transcript cleanup |
| `find_model(Option<&Path>)`, `find_cleanup_model(Option<&Path>)` | The model search in [Models](#models) |
| `missing_model(Option<&Path>) -> String` | Why `find_model` found nothing, with the fix |
| `read_wav(&Path) -> Result<Vec<f32>, String>` | A WAV file as 16 kHz mono samples (a file at another rate is resampled) |
| `resample(&[f32], rate: u32) -> Result<Vec<f32>, String>` | Mono samples at `rate` Hz (4,000 to 384,000) as 16 kHz samples: a sinc filter with a Kaiser window, the same samples on every CPU. About 0.1 ms for each second of 48 kHz audio |
| `Voice::load(dir) -> Result<Voice, String>` | Loads a voice: Kokoro-82M or VITS (MMS-TTS) |
| `Voice::speak(&self, &str) -> Vec<f32>` | Speech of the text, mono at `Voice::sample_rate()` (24000 Kokoro, 16000 VITS) |
| `Voice::speak_with(&self, &str, &Voicing) -> Result<Vec<f32>, String>` | The same with `Voicing { voice, phonemes, speed, noise, noise_duration, seed }` |
| `Voice::speak_stream(&self, &str, &Voicing, &mut dyn FnMut(&[f32]) -> bool)` | The same, part by part; return false to stop |
| `Voice::phonemes(&self, &str, &Voicing) -> Result<String, String>` | The phonemes Kokoro speaks, one line per pass |
| `Voice::voices(&self) -> Vec<String>`, `Voice::kind(&self) -> &str` | The voices of a Kokoro folder; `kokoro` or `vits` |
| `Voice::reads(&self, &str) -> String` | What the voice reads of the text |
| `phonemize(&str, british, fallback) -> Result<String, String>` | English phonemes without a voice |
| `find_voice(Option<&Path>)`, `missing_voice(Option<&Path>)`, `is_voice(&Path)` | The voice search, and why it found nothing |
| `write_wav(&Path, &[f32], rate) -> Result<(), String>` | Mono samples as a 16-bit WAV file |
| `CATALOG`, `known(name)`, `candidates(repo)` | The model catalog and the places of a repository |
| `VOICE_REPO`, `VOICE_REPOS` | The default voice (`hexgrad/Kokoro-82M`), and the search order (Kokoro, MMS-TTS) |
| `cpu_path() -> &str`, `gpu_path() -> String`, `threads(Spread) -> usize` | The kernel paths in use; the worker count. `gpu_path` is the adapter, or the reason there is none |
| `SAMPLE_RATE`, `MODEL_TYPES`, `VERSION` | Constants |

## C ABI

Build the library: `cargo build --release -p trit-ffi`. It gives
`trit_ffi.dll` (Windows), `libtrit_ffi.so` (Linux), `libtrit_ffi.dylib`
(macOS), and a static library in `target/release`. The header is
[include/trit.h](../include/trit.h). A complete program is
[examples/transcribe.c](../examples/transcribe.c).

```c
#include "trit.h"

Trit *engine = trit_load("parakeet-redux");                 /* folder, name, or NULL */
if (!engine) { printf("error: %s\n", trit_last_error()); return 1; }
char *text = trit_transcribe_wav(engine, "take.wav", "en");
if (text) { puts(text); trit_free_text(text); }
trit_free(engine);
```

| Function | Returns |
|---|---|
| `trit_load(const char *model)` | An engine, or NULL. A folder, a name, or NULL for the default |
| `trit_load_with(const char *model, const char *precision)` | The same with `"auto"` (or NULL), `"int8"`, `"f16"`, `"f32"`, `"q8_0"`. Uses default device (`"cpu"`) and weight cache |
| `trit_load_ex(const char *model, const char *precision, const char *device)` | `trit_load_with` plus `"cpu"` (default, or NULL), `"gpu"`, or `"auto"` |
| `trit_load_json(const char *model, const char *options)` | `trit_load` with options. `options` is NULL or a JSON object with any of `precision`, `device`, `cache` (`true` by default; see "Weight cache"). An unknown key fails |
| `trit_gpu_info(void)` | The adapter text, or NULL. Free with `trit_free_text`. `trit_last_error` gives the reason |
| `trit_kind(engine)` | The `model_type`, static |
| `trit_transcribe(engine, const float *samples, size_t count, const char *language)` | Text, or NULL |
| `trit_transcribe_with(engine, samples, count, language, int beam)` | The same with beams (0: the model's default, 1: greedy, at most 16) |
| `trit_transcribe_wav(engine, const char *path, const char *language)` | Text, or NULL |
| `trit_transcribe_json(engine, samples, count, const char *options)`, `trit_transcribe_wav_json(engine, path, options)` | `{"text", "segments": [{"start", "end", "text"}]}` as JSON, or NULL. `options` is NULL or a JSON object with any of `language`, `task` (`"transcribe"`, `"translate"`), `beam`, `fallback`, `timestamps`, and for samples `sample_rate` (their rate in Hz, default 16000; Trit resamples another rate) |
| `trit_cancel(engine)` | The number of calls it stopped, or -1. Stops the calls that run on the engine now, on other threads: each returns NULL, and its `trit_last_error` says that it was cancelled. Parakeet stops in a part of a second; the other families between windows. A call that starts later is not stopped |
| `trit_set_dictionary(engine, const char *terms)` | Terms skipped, or -1. One term per line; a term over 100 characters is skipped |
| `trit_cleaner_load(const char *model)`, `trit_cleaner_load_with(model, precision)`, `trit_cleaner_load_ex(model, precision, device)` | A cleaner, or NULL. The device values are the same as for `trit_load_ex` |
| `trit_clean(cleaner, text, styling, structure, context)` | Clean text, or NULL. NULL settings take the default |
| `trit_voice_load(const char *model)` | A voice, or NULL. A folder, a name, or NULL for `kokoro-82m`, then `mms-tts-eng` |
| `trit_voice_sample_rate(voice)`, `trit_voice_kind(voice)` | The rate of the samples (24000 or 16000), or -1; `"kokoro"` or `"vits"` |
| `trit_voice_list(voice)`, `trit_phonemes(voice, text, options)` | The voice names, one per line; the phonemes of the text. Free with `trit_free_text` |
| `trit_speak(voice, const char *text, const char *options, size_t *count)` | Mono floats and their count, or NULL. `options` is NULL or a JSON object with any of `voice`, `phonemes`, `speed`, `noise`, `noise_duration`, `seed` |
| `trit_speak_stream(voice, text, options, TritSamplesFn callback, void *user_data)` | 0, or -1. The callback gets each part; it returns 1 to go on, 0 to stop |
| `trit_speak_wav(voice, text, const char *path, options)` | 0, or -1. A 16-bit mono WAV file |
| trit_prefetch_weights(const Trit *engine) | Reads evicted weights back into memory. Returns 0 on success or -1 on error |
| trit_loaded_from_cache(const Trit *engine) | Returns 1 on a weight cache hit, 0 on a miss or -1 on error |
| `trit_release_memory(void)` | Gives memory that earlier calls freed back to the system |
| `trit_set_log(TritLogFn callback, void *user_data)` | Sends the engine's messages (a GPU failure and the change to the CPU) to `callback(const char *message, void *user_data)`. NULL sends them to stderr again. The callback can run on any thread, and must not call Trit |
| `trit_last_error(void)` | The reason for the last failure on this thread |
| `trit_free_text(char *)`, `trit_free(Trit *)`, `trit_cleaner_free(TritCleaner *)`, `trit_voice_free(TritVoice *)`, `trit_free_samples(float *, size_t count)` | Free. NULL is a no-op |
| `trit_version(void)` | The version, for example `"0.28.0"` |

Rules: strings are UTF-8. `language` is an ISO 639-1 code or NULL. Free
every returned text with `trit_free_text`, and the samples of `trit_speak`
with `trit_free_samples`. An unknown option fails with the
list of valid ones. No panic crosses the ABI; it
becomes NULL or -1 and an error text. One engine takes calls from several
threads; `trit_free` must not run while a call uses the engine.

Other languages with a C FFI use the header as it is: Go (cgo), Swift,
Kotlin and Java (Panama or JNA), Zig, Ruby (FFI gem), Dart (dart:ffi), Lua
(LuaJIT FFI).

## Python

[bindings/python/trit.py](../bindings/python/trit.py) is one file with no
dependencies (ctypes). Copy it next to your code. It finds the library at
`TRIT_LIB`, next to `trit.py`, or in `trit/target/release`.

```python
import trit

engine = trit.Trit("parakeet-redux")              # folder, name, or None; precision="f16", device="cpu", cache=True (use "gpu" or "auto" for GPU)
print(trit.gpu_info())                            # the adapter, or TritError
print(engine.kind)                                # "parakeet_tdt"
print(engine.transcribe_wav("take.wav", language="en"))
print(engine.transcribe(samples, language="en"))  # list, array("f"), or numpy float32, 16 kHz mono
print(engine.transcribe(mic, sample_rate=48000))  # samples at another rate: Trit resamples
print(engine.transcribe(samples, beam=1))         # greedy
print(engine.transcribe_wav("take.wav", task="translate"))  # into English (Whisper, Canary)
for s in engine.segments_wav("take.wav", language="en"):    # also segments(samples)
    print(s.start, s.end, s.text)                 # seconds from the start
engine.set_dictionary(["Kubernetes", "PostgreSQL"])
engine.cancel()                                   # from another thread: the running calls raise TritError
trit.set_log(print)                               # the engine's messages, in place of stderr
trit.release_memory()                             # when the app goes idle

cleaner = trit.Cleaner()                          # S1-mini
print(cleaner.clean("so um send it friday no wait thursday", context="email"))

voice = trit.Voice()                              # kokoro-82m, else mms-tts-eng
voice.speak_wav("The build passed on March 3rd.", "done.wav", voice="bf_emma")
samples = voice.speak("Ship it.", speed=1.1, seed=3)  # array("f") at voice.sample_rate
for part in voice.stream(long_text):              # each pass as soon as it is made
    play(part)
print(voice.voices, voice.phonemes("I read it."))
```

Errors raise `trit.TritError` with the cause and the fix. `Trit`,
`Cleaner`, and `Voice` are context managers. A call releases the GIL, so
other Python threads run during it, and one of them can call `cancel()`.

## C# and .NET

Add [bindings/csharp/Trit.cs](../bindings/csharp/Trit.cs) to the project, set
`<AllowUnsafeBlocks>true</AllowUnsafeBlocks>`, and copy `trit_ffi.dll` next
to the program. .NET 7 or later.

```csharp
using TritSpeech;

using var engine = new Trit("parakeet-redux");           // precision, device ("cpu" default, "gpu", "auto"), cache: true
Console.WriteLine(Trit.GpuInfo());                       // the adapter, or TritException
Console.WriteLine(engine.TranscribeWav("take.wav", "en"));
Console.WriteLine(engine.Transcribe(samples, "en"));     // float[] or Span<float>, 16 kHz mono
Console.WriteLine(engine.Transcribe(mic, "en", sampleRate: 48000));  // another rate: Trit resamples
Console.WriteLine(engine.TranscribeWav("take.wav", task: "translate"));  // into English
foreach (var s in engine.SegmentsWav("take.wav", "en"))  // also Segments(samples)
    Console.WriteLine($"{s.Start} {s.End} {s.Text}");    // seconds from the start
engine.SetDictionary("Kubernetes", "PostgreSQL");
engine.Cancel();                                         // from another thread: the running calls throw
Trit.SetLog(line => logger.Warn(line));                  // the engine's messages, in place of stderr

using var cleaner = new TritCleaner();
Console.WriteLine(cleaner.Clean("so um send it friday no wait thursday"));

using var voice = new TritVoice();                       // kokoro-82m, else mms-tts-eng
voice.SpeakWav("The build passed on March 3rd.", "done.wav", voice: "bf_emma");
float[] samples = voice.Speak("Ship it.", speed: 1.1f);  // at voice.SampleRate
voice.SpeakStream(longText, part => { Play(part); return true; });
```

Errors throw `TritException`. The options of each call are `language`,
`beam`, `task`, and `fallback`, as in the C ABI.

## Node and Bun

[bindings/node/trit.mjs](../bindings/node/trit.mjs) uses
[koffi](https://koffi.dev): `npm install koffi` or `bun add koffi`.

```js
import { Trit, Cleaner, Voice, gpuInfo, releaseMemory } from "./trit.mjs";

const engine = new Trit("parakeet-redux");             // second argument: { precision: "f16", device: "cpu", cache: true } ("gpu" or "auto" for GPU)
console.log(gpuInfo());                                // the adapter, or TritError
console.log(engine.transcribeWav("take.wav", "en"));
console.log(engine.transcribe(samples, "en"));         // Float32Array, 16 kHz mono
console.log(engine.transcribe(mic, "en", { sampleRate: 48000 }));  // another rate: Trit resamples
console.log(engine.transcribeWav("take.wav", null, { task: "translate" }));  // into English
for (const s of engine.segmentsWav("take.wav", "en"))  // also segments(samples)
  console.log(s.start, s.end, s.text);                 // seconds from the start
engine.setDictionary(["Kubernetes", "PostgreSQL"]);
const pending = engine.transcribeAsync(samples, "en"); // on a worker thread: the event loop goes on
engine.cancel();                                       // `pending` rejects; also transcribeWavAsync
engine.close();
releaseMemory();

const cleaner = new Cleaner();
console.log(cleaner.clean("so um send it friday no wait thursday", { styling: "formal" }));
cleaner.close();

const voice = new Voice();                             // kokoro-82m, else mms-tts-eng
voice.speakWav("The build passed on March 3rd.", "done.wav", { voice: "bf_emma" });
const samples = voice.speak("Ship it.", { speed: 1.1 });  // Float32Array at voice.sampleRate
voice.speakStream(longText, (part) => { play(part); return true; });
voice.close();
```

Errors throw `TritError`. `transcribe` and `transcribeWav` hold the event
loop until the text is there: use `transcribeAsync` and `transcribeWavAsync`
in a server or a desktop app. An object that the program drops without
`close()` frees its model when the collector finds it.

## Models

Trit reads `config.json` and `model.safetensors` of a Hugging Face folder and
selects the network from `model_type`. These checkpoints have been run; other
checkpoints of the same families load the same way.

Trit also reads single-file formats as they are published:

- A GGUF file (`.gguf`) as transcribe.cpp writes them, in a folder that
  holds the one file and no `config.json`. Trit runs every speech model of
  the transcribe.cpp catalog (the `handy-computer/*-gguf` repositories):
  Parakeet (TDT, RNNT, CTC, hybrid TDT-CTC, Nemotron streaming,
  multitalker), Canary, Canary-Qwen, Cohere Transcribe 1 and 2, Whisper, Breeze
  ASR, Moonshine and Moonshine Streaming, Qwen3-ASR, Fun-ASR, SenseVoice,
  GigaAM, MedASR, Granite Speech (4.0, 4.1, 4.1 plus, 4.1 NAR, 5.0
  TurboCTC), Voxtral (Mini, Small, Mini Realtime), and MOSS Transcribe
  Diarize. Trit reads the tensor types of every quant they publish (F32,
  F16, BF16, Q8_0, Q6_K, Q5_K_M, Q4_K_M); the checks ran on the Q8_0
  files, and on Q6_K and Q4_K_M for some. Streaming models run offline, on
  the whole clip. On the same file, Trit's text is close to
  transcribe.cpp's (most clips give the same text). Trit writes text only:
  no speaker labels and no timestamps from the model.
- An NVIDIA NeMo archive (`.nemo`), for Parakeet RNNT models with full
  attention, in a folder with no `config.json`. Trit reads the archive in
  place and does not unpack it. The text is the same as from the folder
  that Transformers' `convert_nemo_to_hf.py` writes from the same archive.
- A Fermion container (`model.fermion`, with the NeMo config as
  `config.json` beside it), as Fermion Research publishes Phonon-2 (see
  below).

The text of an F32 GGUF file is the same as from the model's own files; see
[Precision](#precision) for Q8_0.

| Name | Repository | Family | Languages | MB |
|---|---|---|---|---:|
| parakeet-redux | moondream/parakeet-redux | Parakeet TDT, 1.58-bit | 25 European | 178 |
| parakeet-tdt-0.6b-v3 | nvidia/parakeet-tdt-0.6b-v3 | Parakeet TDT | 25 European | 2508 |
| parakeet-ultra | moondream/parakeet-ultra | Parakeet TDT (v3 trained further, f16) | 25 European | 1255 |
| parakeet-ctc-0.6b | nvidia/parakeet-ctc-0.6b | Parakeet CTC | English | 2436 |
| parakeet-rnnt-0.6b | nvidia/parakeet-rnnt-0.6b | Parakeet RNNT | English | 2467 |
| parakeet-unified-en-0.6b | nvidia/parakeet-unified-en-0.6b | Parakeet RNNT (`.nemo` archive) | English | 2474 |
| parakeet-unified-en-0.6b-q8_0 | handy-computer/parakeet-unified-en-0.6b-gguf | Parakeet RNNT (GGUF, Q8_0) | English | 731 |
| parakeet-tdt-0.6b-v3-q8_0 | handy-computer/parakeet-tdt-0.6b-v3-gguf | Parakeet TDT (GGUF, Q8_0) | 25 European | 740 |
| parakeet-tdt-0.6b-v2-q8_0 | handy-computer/parakeet-tdt-0.6b-v2-gguf | Parakeet TDT (GGUF, Q8_0) | English | 730 |
| parakeet-ultra-q8_0 | handy-computer/parakeet-ultra-gguf | Parakeet TDT (GGUF, Q8_0) | 25 European | 740 |
| canary-1b-v2 | nvidia/canary-1b-v2 | Canary (FastConformer + transformer decoder) | 25 European | 3916 |
| whisper-tiny | openai/whisper-tiny | Whisper | 99 | 151 |
| whisper-base.en | openai/whisper-base.en | Whisper | English | 290 |
| whisper-small.en | openai/whisper-small.en | Whisper | English | 967 |
| whisper-large-v3-turbo | openai/whisper-large-v3-turbo | Whisper | 99 | 1618 |
| whisper-large-v3 | openai/whisper-large-v3 | Whisper | 99 | 3087 |
| distil-large-v3.5 | distil-whisper/distil-large-v3.5 | Whisper | English | 3026 |
| moonshine-tiny | UsefulSensors/moonshine-tiny | Moonshine | English | 108 |
| moonshine-base | UsefulSensors/moonshine-base | Moonshine | English | 246 |
| wav2vec2-base-960h | facebook/wav2vec2-base-960h | wav2vec 2.0 (CTC) | English | 378 |
| qwen3-asr-0.6b | Qwen/Qwen3-ASR-0.6B | Qwen3-ASR | 30 | 1876 |
| breeze-asr-25-q8_0 | handy-computer/Breeze-ASR-25-gguf | Whisper (GGUF, Q8_0) | zh, en | 1668 |
| canary-180m-flash-q8_0 | handy-computer/canary-180m-flash-gguf | Canary (GGUF, Q8_0) | en, de, es, fr | 218 |
| canary-1b-flash-q8_0 | handy-computer/canary-1b-flash-gguf | Canary (GGUF, Q8_0) | en, de, es, fr | 1048 |
| canary-1b-v2-q8_0 | handy-computer/canary-1b-v2-gguf | Canary (GGUF, Q8_0) | 25 European | 1144 |
| canary-1b-q8_0 | handy-computer/canary-1b-gguf | Canary (GGUF, Q8_0) | en, de, es, fr | 1163 |
| canary-qwen-2.5b-q8_0 | handy-computer/canary-qwen-2.5b-gguf | Canary-Qwen (GGUF, Q8_0) | English | 2798 |
| cohere-transcribe-03-2026-q8_0 | handy-computer/cohere-transcribe-03-2026-gguf | Cohere Transcribe (Canary family) (GGUF, Q8_0) | 14 | 2411 |
| cohere-transcribe-arabic-07-2026-q8_0 | handy-computer/cohere-transcribe-arabic-07-2026-gguf | Cohere Transcribe (Canary family) (GGUF, Q8_0) | en, ar | 2411 |
| cohere-transcribe-2.0-q8_0 | handy-computer/cohere-transcribe-2.0-gguf | Cohere Transcribe 2 (GGUF, Q8_0) | 14 | 2352 |
| cohere-transcribe-2.0-nano-q8_0 | handy-computer/cohere-transcribe-2.0-nano-gguf | Cohere Transcribe 2 (GGUF, Q8_0) | 14 | 528 |
| phonon-2 | FermionResearch/Phonon-2 | Parakeet TDT (Fermion container, in an archive) | English | 164 |
| fun-asr-mlt-nano-2512-q8_0 | handy-computer/Fun-ASR-MLT-Nano-2512-gguf | Fun-ASR (GGUF, Q8_0) | 31 | 891 |
| fun-asr-nano-2512-q8_0 | handy-computer/Fun-ASR-Nano-2512-gguf | Fun-ASR (GGUF, Q8_0) | zh, en, ja | 891 |
| gigaam-v3-ctc-q8_0 | handy-computer/gigaam-v3-ctc-gguf | GigaAM CTC (GGUF, Q8_0) | ru | 272 |
| gigaam-v3-e2e-ctc-q8_0 | handy-computer/gigaam-v3-e2e-ctc-gguf | GigaAM CTC (GGUF, Q8_0) | ru | 272 |
| gigaam-v3-e2e-rnnt-q8_0 | handy-computer/gigaam-v3-e2e-rnnt-gguf | GigaAM RNNT (GGUF, Q8_0) | ru | 274 |
| gigaam-v3-rnnt-q8_0 | handy-computer/gigaam-v3-rnnt-gguf | GigaAM RNNT (GGUF, Q8_0) | ru | 273 |
| granite-4.0-1b-speech-q8_0 | handy-computer/granite-4.0-1b-speech-gguf | Granite Speech (GGUF, Q8_0) | 6 | 2560 |
| granite-speech-4.1-2b-nar-q8_0 | handy-computer/granite-speech-4.1-2b-nar-gguf | Granite Speech NAR (GGUF, Q8_0) | 5 | 2498 |
| granite-speech-4.1-2b-plus-q8_0 | handy-computer/granite-speech-4.1-2b-plus-gguf | Granite Speech (GGUF, Q8_0) | 5 | 2346 |
| granite-speech-4.1-2b-q8_0 | handy-computer/granite-speech-4.1-2b-gguf | Granite Speech (GGUF, Q8_0) | 6 | 2560 |
| granite-speech-5.0-470m-turboctc-nc-q8_0 | handy-computer/granite-speech-5.0-470m-turboctc-nc-gguf | Granite Speech (CTC) (GGUF, Q8_0) | English | 506 |
| granite-speech-5.0-470m-turboctc-q8_0 | handy-computer/granite-speech-5.0-470m-turboctc-gguf | Granite Speech (CTC) (GGUF, Q8_0) | English | 506 |
| medasr-q8_0 | handy-computer/medasr-gguf | MedASR (CTC) (GGUF, Q8_0) | English | 128 |
| moonshine-base-ar-q8_0 | handy-computer/moonshine-base-ar-gguf | Moonshine (GGUF, Q8_0) | ar | 77 |
| moonshine-base-ja-q8_0 | handy-computer/moonshine-base-ja-gguf | Moonshine (GGUF, Q8_0) | ja | 77 |
| moonshine-base-ko-q8_0 | handy-computer/moonshine-base-ko-gguf | Moonshine (GGUF, Q8_0) | ko | 77 |
| moonshine-base-uk-q8_0 | handy-computer/moonshine-base-uk-gguf | Moonshine (GGUF, Q8_0) | uk | 77 |
| moonshine-base-vi-q8_0 | handy-computer/moonshine-base-vi-gguf | Moonshine (GGUF, Q8_0) | vi | 77 |
| moonshine-base-zh-q8_0 | handy-computer/moonshine-base-zh-gguf | Moonshine (GGUF, Q8_0) | zh | 77 |
| moonshine-base-q8_0 | handy-computer/moonshine-base-gguf | Moonshine (GGUF, Q8_0) | English | 77 |
| moonshine-streaming-medium-q8_0 | handy-computer/moonshine-streaming-medium-gguf | Moonshine Streaming (GGUF, Q8_0) | English | 296 |
| moonshine-streaming-small-q8_0 | handy-computer/moonshine-streaming-small-gguf | Moonshine Streaming (GGUF, Q8_0) | English | 199 |
| moonshine-streaming-tiny-q8_0 | handy-computer/moonshine-streaming-tiny-gguf | Moonshine Streaming (GGUF, Q8_0) | English | 50 |
| moonshine-tiny-ar-q8_0 | handy-computer/moonshine-tiny-ar-gguf | Moonshine (GGUF, Q8_0) | ar | 35 |
| moonshine-tiny-ja-q8_0 | handy-computer/moonshine-tiny-ja-gguf | Moonshine (GGUF, Q8_0) | ja | 35 |
| moonshine-tiny-ko-q8_0 | handy-computer/moonshine-tiny-ko-gguf | Moonshine (GGUF, Q8_0) | ko | 35 |
| moonshine-tiny-uk-q8_0 | handy-computer/moonshine-tiny-uk-gguf | Moonshine (GGUF, Q8_0) | uk | 35 |
| moonshine-tiny-vi-q8_0 | handy-computer/moonshine-tiny-vi-gguf | Moonshine (GGUF, Q8_0) | vi | 35 |
| moonshine-tiny-zh-q8_0 | handy-computer/moonshine-tiny-zh-gguf | Moonshine (GGUF, Q8_0) | zh | 35 |
| moonshine-tiny-q8_0 | handy-computer/moonshine-tiny-gguf | Moonshine (GGUF, Q8_0) | English | 35 |
| moss-transcribe-diarize-q8_0 | handy-computer/MOSS-Transcribe-Diarize-gguf | MOSS (text only) (GGUF, Q8_0) | en, zh | 987 |
| multitalker-parakeet-streaming-0.6b-v1-q8_0 | handy-computer/multitalker-parakeet-streaming-0.6b-v1-gguf | Parakeet RNNT (GGUF, Q8_0) | English | 873 |
| nemotron-3.5-asr-streaming-0.6b-q8_0 | handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf | Parakeet RNNT (GGUF, Q8_0) | 32 | 751 |
| nemotron-speech-streaming-en-0.6b-q8_0 | handy-computer/nemotron-speech-streaming-en-0.6b-gguf | Parakeet RNNT (GGUF, Q8_0) | English | 730 |
| orukeet-q8_0 | handy-computer/orukeet-gguf | Parakeet TDT (GGUF, Q8_0) | 25 European | 740 |
| parakeet-ctc-0.6b-q8_0 | handy-computer/parakeet-ctc-0.6b-gguf | Parakeet CTC (GGUF, Q8_0) | English | 722 |
| parakeet-ctc-1.1b-q8_0 | handy-computer/parakeet-ctc-1.1b-gguf | Parakeet CTC (GGUF, Q8_0) | English | 1260 |
| parakeet-primeline-q8_0 | handy-computer/parakeet-primeline-gguf | Parakeet TDT (GGUF, Q8_0) | 25 European | 740 |
| parakeet-rnnt-0.6b-q8_0 | handy-computer/parakeet-rnnt-0.6b-gguf | Parakeet RNNT (GGUF, Q8_0) | English | 730 |
| parakeet-rnnt-1.1b-q8_0 | handy-computer/parakeet-rnnt-1.1b-gguf | Parakeet RNNT (GGUF, Q8_0) | English | 1267 |
| parakeet-tdt-1.1b-q8_0 | handy-computer/parakeet-tdt-1.1b-gguf | Parakeet TDT (GGUF, Q8_0) | English | 1267 |
| parakeet-tdt_ctc-1.1b-q8_0 | handy-computer/parakeet-tdt_ctc-1.1b-gguf | Parakeet TDT (GGUF, Q8_0) | English | 1267 |
| parakeet-tdt_ctc-110m-q8_0 | handy-computer/parakeet-tdt_ctc-110m-gguf | Parakeet TDT (GGUF, Q8_0) | English | 135 |
| qwen3-asr-0.6b-q8_0 | handy-computer/Qwen3-ASR-0.6B-gguf | Qwen3-ASR (GGUF, Q8_0) | 30 | 850 |
| qwen3-asr-1.7b-q8_0 | handy-computer/Qwen3-ASR-1.7B-gguf | Qwen3-ASR (GGUF, Q8_0) | 30 | 2185 |
| sensevoice-small-q8_0 | handy-computer/SenseVoiceSmall-gguf | SenseVoice (GGUF, Q8_0) | 5 | 253 |
| voxtral-mini-3b-2507-q8_0 | handy-computer/Voxtral-Mini-3B-2507-gguf | Voxtral (GGUF, Q8_0) | 8 | 5000 |
| voxtral-mini-4b-realtime-2602-q8_0 | handy-computer/Voxtral-Mini-4B-Realtime-2602-gguf | Voxtral Realtime (offline) (GGUF, Q8_0) | 13 | 4732 |
| voxtral-small-24b-2507-q8_0 | handy-computer/Voxtral-Small-24B-2507-gguf | Voxtral (GGUF, Q8_0) | 8 | 25810 |
| whisper-base.en-q8_0 | handy-computer/whisper-base.en-gguf | Whisper (GGUF, Q8_0) | English | 85 |
| whisper-base-q8_0 | handy-computer/whisper-base-gguf | Whisper (GGUF, Q8_0) | 99 | 85 |
| whisper-large-v2-q8_0 | handy-computer/whisper-large-v2-gguf | Whisper (GGUF, Q8_0) | 99 | 1668 |
| whisper-large-v3-turbo-q8_0 | handy-computer/whisper-large-v3-turbo-gguf | Whisper (GGUF, Q8_0) | 100 | 886 |
| whisper-large-v3-q8_0 | handy-computer/whisper-large-v3-gguf | Whisper (GGUF, Q8_0) | 100 | 1669 |
| whisper-large-q8_0 | handy-computer/whisper-large-gguf | Whisper (GGUF, Q8_0) | 99 | 1668 |
| whisper-medium.en-q8_0 | handy-computer/whisper-medium.en-gguf | Whisper (GGUF, Q8_0) | English | 831 |
| whisper-medium-q8_0 | handy-computer/whisper-medium-gguf | Whisper (GGUF, Q8_0) | 99 | 832 |
| whisper-small.en-q8_0 | handy-computer/whisper-small.en-gguf | Whisper (GGUF, Q8_0) | English | 270 |
| whisper-small-q8_0 | handy-computer/whisper-small-gguf | Whisper (GGUF, Q8_0) | 99 | 270 |
| whisper-tiny.en-q8_0 | handy-computer/whisper-tiny.en-gguf | Whisper (GGUF, Q8_0) | English | 46 |
| whisper-tiny-q8_0 | handy-computer/whisper-tiny-gguf | Whisper (GGUF, Q8_0) | 99 | 46 |
| s1-mini | superwhisper/s1-mini | Qwen3 text model (cleanup) | English | 1503 |
| kokoro-82m | hexgrad/Kokoro-82M | Kokoro voice (text to speech), 28 English voices | English (US, GB) | 327 |
| graphemes_to_phonemes_en_us | PeterReid/graphemes_to_phonemes_en_us | The phonemizer's fallback for unknown words (American) | English | 3 |
| graphemes_to_phonemes_en_gb | PeterReid/graphemes_to_phonemes_en_gb | The phonemizer's fallback for unknown words (British) | English | 3 |
| mms-tts-eng | facebook/mms-tts-eng | VITS voice (text to speech) | English | 145 |

Download only the files Trit reads:

```powershell
hf download openai/whisper-large-v3-turbo config.json generation_config.json tokenizer.json model.safetensors --local-dir models/whisper-large-v3-turbo
```

Phonon-2 (FermionResearch/Phonon-2, Parakeet TDT 0.6B v3 with a
five-value encoder) comes as one archive, `phonon-2.bps.tar.zst`. Unpack it
into a folder of its own; Trit reads the `model.fermion` and `config.json`
in it:

```powershell
hf download FermionResearch/Phonon-2 phonon-2.bps.tar.zst --local-dir models/phonon-2
tar --zstd -xf models/phonon-2/phonon-2.bps.tar.zst -C models/phonon-2
```

Trit looks for a model in this order:

1. The folder you give, or a name from the table.
2. `TRIT_MODEL` (when no model is named).
3. `models/<name>` and `../models/<name>` from the current folder.
4. `models/<name>` next to the executable, and two and three folders up.
5. `%LOCALAPPDATA%/TDT/models/<name>`.
6. The Hugging Face cache: `~/.cache/huggingface/hub/models--<owner>--<name>/snapshots/*`.

`trit doctor` prints each place and its status.

## Languages

| Family | Languages | `language` option |
|---|---|---|
| Whisper (multilingual) | 99 | Forces that language; without it, the model detects the language from the first 30 s |
| Whisper `.en`, Distil large-v3.5 | English | Ignored |
| Parakeet TDT v3, Redux | 25 European | Cannot be forced; `en` keeps the output to English tokens |
| Parakeet CTC, RNNT | English | `en` as above |
| wav2vec 2.0 | English | Ignored |
| Qwen3-ASR | 30 | Forces that language; without it, the model names the language it hears |
| Canary 1B v2 | 25 European | The spoken language; English when none is given (Canary does not detect it) |
| Moonshine | English, or the one language of a language release (`-ar`, `-ja`, `-ko`, `-uk`, `-vi`, `-zh`) | Ignored |
| Canary (GGUF), Cohere Transcribe 1 and 2 | The languages of the model | As Canary 1B v2 |
| Nemotron 3.5 streaming | 32 | Goes to the model's language prompt; none or an unknown code: the model finds it |
| SenseVoice | 5 | Goes to the model's language prompt; none or an unknown code: `auto` |
| Voxtral | 8 (Realtime 13) | Voxtral Mini and Small: goes into the request (`lang:fr`); none lets the model find it. Realtime: ignored |
| Fun-ASR, Granite Speech, MOSS, Canary-Qwen | The languages of the model | Ignored; the model finds the language |
| GigaAM | Russian | Ignored |
| MedASR | English | Ignored |

## Transcript cleanup

[Superwhisper S1-mini](https://huggingface.co/superwhisper/s1-mini) is a
0.6B text model (Qwen3) that turns the raw text of any speech model into
written English: fillers removed, self-corrections resolved ("friday no
wait thursday" becomes "Thursday"), punctuation, casing, numbers, dates,
times, currency, and email addresses. Trit sends the exact system prompt
and control line the model was trained on. About 200 ms for one sentence.

| Setting | Values |
|---|---|
| styling | `casual`, `semi-casual`, `semi-formal` (default), `formal` |
| structure | `prose` (default), `lists` |
| context | `general` (default), `email` |

Input that is only fillers gives an empty string. English only.

## Text to speech

Trit speaks with two kinds of voice:

| Voice | Model | Rate | Reads | Voices |
|---|---|---|---|---|
| `kokoro-82m` (the default) | [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M): StyleTTS 2 with an iSTFTNet vocoder, 82 M parameters | 24 kHz | English text: words, numbers, money, times, dates, symbols | 28: `af_`/`am_` American, `bf_`/`bm_` British |
| `mms-tts-eng` | [Meta MMS-TTS](https://huggingface.co/facebook/mms-tts-eng): VITS, 36 M parameters | 16 kHz | Letters only | 1 (the other MMS languages load too) |

```powershell
hf download hexgrad/Kokoro-82M config.json kokoro-v1_0.pth voices/af_heart.pt voices/bf_emma.pt --local-dir models/kokoro-82m
hf download PeterReid/graphemes_to_phonemes_en_us config.json generation_config.json model.safetensors --local-dir models/graphemes_to_phonemes_en_us
./target/release/trit speak "The build passed on March 3rd, and it cost $3.50." --out done.wav
./target/release/trit speak "Good morning from London." --voice bf_emma
./target/release/trit voices
```

`trit models` prints the command that gets all 28 English voices.

### How Kokoro reads text

Kokoro speaks phonemes. Trit's phonemizer (`src/tts/english/`) is a port of
[misaki](https://github.com/hexgrad/misaki) 0.9.4, the phonemizer that the
`kokoro` package uses, function for function:

- **Lexicons:** misaki's gold and silver dictionaries, American and British
  (about 180,000 words each), with misaki's rules for -s, -ed, and -ing,
  stress, and capitals. They ship in the binary, deflated (4 MB).
- **Numbers and symbols:** cardinals, ordinals, years, decimals, money in
  dollars, pounds, and euros, times, `%`, `&`, `+`, `@`, and addresses
  ("take dot wav"), as misaki reads them with num2words.
- **Tags:** misaki asks spaCy which words are verbs, nouns, and so on
  ("read" and "read", "the object" and "to object"). Trit tags with NLTK's
  averaged perceptron, on Penn Treebank tokens (`ca n't`), with a few
  corrections for orders and addresses.
- **Unknown words:** a small BART (`PeterReid/graphemes_to_phonemes_en_us`
  and `_gb`, the fallback of misaki's main branch) gives phonemes to a word
  that no dictionary holds. Without it, such words are not spoken.
- **Your own pronunciation:** misaki's markup works: `[Kokoro](/kˈOkəɹO/)`
  gives a word its phonemes, `[record](-1)` lowers its stress.
- **Passes:** Kokoro reads at most 510 phonemes in one pass. Trit cuts the
  text at line breaks, then at sentence ends, as the `kokoro` package does.

`trit phonemes "<text>"` and `Voice::phonemes` show the phonemes; `--phonemes`
(`Voicing::phonemes`) speaks phonemes that you give.

### Settings

| Setting | Default | Meaning |
|---|---|---|
| `voice` | `af_heart` | Kokoro voice; `"af_bella,af_sky"` is the mean of two |
| `speed` | 1 | Speaking rate: 1.25 is a quarter faster. From 0.25 to 4 |
| `noise` | Kokoro 1, VITS 0.667 | Kokoro: the noise of the vocoder's source. VITS: `noise_scale`, how much the voice varies; 0 is the flattest. From 0 to 4 |
| `noise_duration` | 0.8 | VITS only: how much the timing varies. From 0 to 2 |
| `seed` | 0 | The seed of the noise: one text and one seed give the same audio |
| `phonemes` | false | Kokoro: the text is phonemes, one pass per line |

`Voice::speak_stream` (`trit_speak_stream`, `Voice.stream` in Python,
`SpeakStream` in C#, `speakStream` in Node) gives each part as soon as it is
made: a pass for Kokoro, a sentence for VITS. Play can start before the
rest is spoken.

### Same as the reference

`bench/tts.py` checks each voice against its reference runtime, on the 56
sentences of `bench/corpus.txt` and `bench/tech-corpus.txt` (859 words).
Both runtimes speak; Parakeet Redux transcribes both.

- **Kokoro, the engine:** the `kokoro` package's `KModel` and Trit speak the
  same phonemes with the same noise (Trit's noise, reproduced in the bench).
  Every clip has the same length; the median SNR is 38 dB. That is float
  rounding, which the model amplifies: against exact float64 math, Trit is
  as close as PyTorch's own float32 (25.7 against 25.4 dB on the longest
  sentence, 37.0 against 36.6 dB on a short one).
- **Kokoro, the round trip:** text to speech with each full pipeline
  (`kokoro` with misaki, spaCy, and espeak; Trit), then transcribed: 70, 70,
  and 70 word errors with Trit over three seeds, 71, 71, and 70 with the
  reference.
- **The phonemizer:** given the same tokens, Trit's phonemes are misaki's,
  character for character (451 test lines with numbers, money, and markup;
  American and British). With its own tagger and the BART for unknown words,
  3.0 % of the phoneme words differ from misaki with spaCy and espeak.
- **VITS:** with the noise off, the audio is the same to 76 dB or more
  (near the limit of 16-bit WAV) on the AVX-512, AVX2, and scalar paths. The
  round trip gives 167 word errors with Trit and 171 with Transformers
  (noise off), and 536 against 553 (noise on, three seeds). Both runtimes
  get the same ids: Transformers' tokenizer drops the blanks around a "k"
  at the very start or end of a text, which MMS was not trained with.

### Limits

- Kokoro's other languages (Spanish, French, Hindi, Italian, Japanese,
  Portuguese, Chinese) need their own phonemizers. Their voices load; give
  them phonemes with `phonemes`.
- The tagger is not spaCy's. A word whose sound changes with its role
  ("read", "record", "that") can get the other sound. Mark it:
  `[read](/ɹˈɛd/)`.
- Trit does not apply Unicode NFKC to the text, as misaki does; ASCII and
  common text are the same under it.
- A VITS voice reads letters only (MMS English: a to z, digits 0 to 6,
  apostrophe, hyphen); write numbers as words. Sentences get 0.3 s of
  silence between them. One-speaker MMS checkpoints that read letters
  (`phonemize: false`) load; a language with `is_uroman: true` needs
  romanized text.
- Text to speech is the one part of Trit with lists of words: the
  lexicons, the number words, and the tagger's weights. A voice needs them
  to say text. Speech to text has none.


## Weight cache

`LoadOptions::cache` is on by default (`--no-cache` on the CLI, `"cache": false`
in `trit_load_json`, `cache=False` / `cache: false` in the bindings, or
`TRIT_CACHE=0` in the environment to turn it off). It stores converted weights
in `<model>/.trit/weights-<version>-<precision>-<kernels>.bin` and maps that
file directly on later loads. Model files on disk stay untouched. `Trit` and
`Cleaner` use it; voices do not.

- Memory: mapped weights count as shared file memory rather than private heap
  memory, so the OS can drop and reload pages under memory pressure instead of
  paging them out. Parakeet Ultra: private memory drops from 828 MB to 21 MB;
  Parakeet Redux: 425 MB to 24 MB.
- Speed: after the first load builds the cache, later loads verify the source
  directory fingerprint and the index checksum and map named buffers directly
  without re-reading or reconverting source tensors.
- Disk: the cache file matches the in-memory converted weight size (Redux
  ~293 MB, Ultra ~725 MB). When Trit writes a cache, it removes stale versions
  and stale kernel paths. It keeps this version's other precisions and one
  matching cache from the previous patch release, if present. Switching between
  adjacent patches can therefore use twice the disk space for that model.
  Each version reads only its own cache.
- Integrity and safety: any source change or byte corruption invalidates the
  fingerprint or checksum and triggers a clean rebuild. A load compares every byte
  of the cache with its checksum, and then sets the file's modification time to one
  between 2010 and 2020 that belongs to that checksum. Later loads skip the
  comparison while the file has that time, and a write to it or a plain copy of it
  takes the time away. On read-only folders,
  or on network, removable, or optical disks (Windows), Trit skips the cache
  silently and loads into private memory. Keep cached model folders on a local
  disk.

## Precision

`Precision` (`--precision`, `trit_load_with`, `precision=`) sets how a model
holds its dense layers and token tables. Parakeet Redux keeps its ternary
weights in every mode.

| Precision | Dense layers | Token tables | Use |
|---|---|---|---|
| `auto` (default) | int8 for layers 384 wide or more, f16 below | int8 storage with f32 math when 1024 wide or more (S1-mini, Canary), else f16 | The fastest; on the test clips as accurate as f32 or more |
| `int8` | int8 everywhere (int8 storage with f32 math where the int8 kernels cannot take the shape) | int8 storage, f32 math | The least memory; narrow models lose some accuracy |
| `f16` | f16 weights, f32 math | f16 | Half the memory of f32 |
| `f32` | f32, as the reference runtimes hold them | f32 | Checks against the reference |
| `q8_0` | ggml's Q8_0: blocks of 32 int8 values with an f16 scale, int8 activations in the same blocks (f32 math where the int8 kernels cannot take the shape) | Q8_0 storage, f32 math | The quantization of llama.cpp and transcribe.cpp, for a comparison on the same terms |

A GGUF file keeps the types it stores under `auto`: its Q8_0 tensors run as
`q8_0`, its F16 and F32 tensors as `f16` and `f32`. Another precision
converts them at load. Trit quantizes to Q8_0 as ggml does
(`quantize_row_q8_0`), so `q8_0` on f32 weights gives the same blocks as a
Q8_0 GGUF file of the same weights.

## CPU kernels

Trit selects the fastest kernel path of the CPU when it starts. `trit` and
`cpu_path()` show the path.

| CPU | Ternary (Redux) | Int8 | f32 and f16 |
|---|---|---|---|
| x86-64 with AVX-512 VNNI | `avx512-vnni` | `vnni512` | `avx512` |
| x86-64 with AVX2 | `avx2` | `vnni256` (with AVX-VNNI) or `avx2` | `avx2` |
| Apple M2 and later, other Armv8.6 cores | `neon-dotprod` | `neon-i8mm` | `neon` |
| Apple M1, other Armv8.2 cores | `neon-dotprod` | `neon-dotprod` | `neon` |
| Other arm64 | `neon` | `neon` | `neon` |

The int8 paths of one CPU give the same values: the integer sums are exact,
and the float steps are the same.

Threads:

| Worker team | Speech models on the CPU |
|---|---|
| All physical cores | Cohere Transcribe 2, Parakeet, Qwen3-ASR, Whisper |
| The physical cores of one L3 cache | All others |

S1-mini and the voices use all physical cores.

- Windows and Linux: a team of one L3 cache is pinned to it. An all-cores team
  is not pinned; on Windows, each of its threads has a preferred core. On
  Windows, a pinned team moves
  to another L3 cache of the same size between runs when its own is at least
  25 points busier. A team has no more threads
  than the process has cores: Windows counts the cores inside the process
  mask, and Linux also stops at `available_parallelism` (affinity and CPU
  quota). With `TRIT_FAST_CORES=1`, on a Windows CPU with several efficiency
  classes and 4 or more cores of the highest class, the team uses only those
  cores, pinned. This is off by default: it is not measured on such a CPU yet.
- Android: one thread per core of the fastest class (from sysfs), pinned.
  Android puts an app into a smaller set of cores as its state changes (a
  service often gets fewer cores than the app on screen). At each call the
  team lets only as many threads take tasks as that set has team cores; the
  others wait, and a parked thread gets its cores back when it wakes. The
  team reads the set from the calling thread: a caller that pins itself to
  fewer cores gets fewer threads.
- macOS and iOS (`target_vendor = "apple"`): one thread per core in the fastest
  tier and in each additional tier that the OS identifies by a name other than
  `Efficiency`. Trit requests user-interactive QoS for team threads. On Intel
  Macs without performance tiers, Trit uses the physical core count.

macOS and iOS: build on the Mac with `cargo build --release --workspace` (Apple
Silicon or Intel), or cross-compile for iOS (`aarch64-apple-ios`); Trit needs
no other tool. The GPU path uses pure native Metal custom kernels (see
[GPU](#gpu)).

## GPU

Speech to text runs on the **CPU by default** (`Device::Cpu`, `--device cpu`,
`device="cpu"`). GPU support is compiled in by default (`default = ["gpu"]`)
so callers can opt in at runtime with `--device gpu`, `Device::Gpu`,
`device="gpu"`, or `TRIT_DEVICE=gpu`, or choose `auto` (GPU for Parakeet on a
hardware GPU, for Whisper on CUDA, and for Cohere Transcribe 2 on CUDA or
Metal; CPU otherwise).

- **Apple targets (macOS and iOS, `target_vendor = "apple"`):** Trit uses pure
  native Metal custom kernels in `src/gpu/metal/` (`objc2-metal`, zero `wgpu`,
  `naga`, or `pollster`). Matrix multiplications run Metal 3.1
  `simdgroup_matrix` on macOS 13-15 and iOS, or Metal 4.0
  `mpp::tensor_ops::matmul2d` (including native per-row `int8` Conformer
  blocks) on macOS and iOS 26+ hardware (`TRIT_METAL_GEMM=m3` forces Metal 3,
  `TRIT_METAL_ENCODER=f16` forces fp16 Conformer blocks). Resident
  single-submit engines cover `CohereV2Metal`, `FastConformer`, and
  `AudioEncoder` (with fused Whisper `cross_kv`), alongside a unified packed
  `Layer` (`f32` converted to `f16`, `f16`, `int8`, and `ternary`). Set
  `TRIT_METAL_NATIVE=0` to disable native Metal (`Device::Gpu` then fails and
  `Device::Auto` stays on the CPU). On float checkpoints, `CohereV2Metal`
  quantizes decoder weights on the GPU into 4-bit affine storage by default
  (native `Q4_0` and `Q8_0` GGUF files keep their stored types); set
  `TRIT_METAL_DECODER=q8` for 8-bit row quantization or `TRIT_METAL_DECODER=q4`
  to force 4-bit affine.
- **Windows, Linux and Android** use Vulkan through wgpu, with DirectX 12
  as a fallback on Windows. Set `WGPU_BACKEND=dx12` or `WGPU_BACKEND=vulkan`
  to select a specific backend.
- **64-bit Windows and Linux** try CUDA first when GPU execution is requested
  and an NVIDIA driver and GPU with compute capability 8.0 or newer are available.
  Set `TRIT_GPU_BACKEND=wgpu` to skip CUDA or `TRIT_GPU_BACKEND=cuda` to
  require it even when `WGPU_BACKEND` is set. No CUDA toolkit is needed. CUDA can change transcripts,
  including punctuation and word choice. Use `TRIT_CUDA_GRAPHS=0` to
  disable graph replay for diagnosis.

For supported Parakeet models, the encoder runs on the GPU from 16 subsampled
frames on CUDA or 48 on other backends. CUDA uses a cooperative kernel
when supported through 128 frames. Longer inputs use a graph shared by
lengths in the same 32-frame tile. Attention and convolution use the actual frame count;
the padded rows are not part of the recording. For compatible Whisper models,
CUDA keeps the encoder's cross-attention keys and values on the device for
decoding and can return scored beam candidates directly. Canary (greedy),
Moonshine (not Moonshine Streaming), and Nemotron streaming run their encoder
and decoder on CUDA too. Canary and Moonshine use a CPU decoder for
dictionary terms. Cohere Transcribe 2 can score terms directly on CUDA
and Vulkan. With terms set, Cohere uses the CPU on DirectX 12 and Metal.
Parakeet TDT checks spelling on decoded tokens and reads
back projected frames from CUDA only for a sound check.
wav2vec 2.0 has no such path, so with CUDA it runs on the CPU, which is
faster. Text to speech runs on the CPU.

CPU Parakeet uses the all-core team for lower latency. This can increase
total CPU time. Set `TRIT_THREADS` to limit the worker count.

After editing `src/gpu/cuda/kernels.cu`, maintainers regenerate the compressed
PTX, and the machine code for sm_8x and sm_12x, with
`python tools/cuda_ptx.py --ptxas <path>` using Clang 22.1.8 and ptxas 12.9.86
(NVIDIA's wheel `nvidia-cuda-nvcc-cu12`). Add `--check` to compare them with the
bundled copies. A GPU or a driver that does not take the machine code gets the
PTX, which the driver compiles at the first load.

To build without GPU dependencies (for phone or CPU-only targets):

```powershell
cargo build --release --no-default-features
```

Without the `gpu` feature the build has no GPU code: `Device::Cpu` and
`Device::Auto` run on the CPU, and `Device::Gpu` fails.

| Device | Effect |
|---|---|
| `cpu` (default) | Every product runs on the CPU |
| `gpu` | Dense, int8, and ternary products run on the GPU. The load fails when the computer has no hardware GPU adapter (software adapters such as Microsoft Basic Render Driver are rejected), or when built with `--no-default-features` |
| `auto` | GPU for a family with a resident GPU path on the active backend: the Parakeet families on any hardware GPU adapter, Whisper on CUDA, and Cohere Transcribe 2 on CUDA or Metal. CPU for all other families and backends, and when no hardware GPU adapter is available |

`TRIT_DEVICE` (`cpu`, `gpu`, or `auto`) overrides the device of a load.
Set `WGPU_BACKEND=vulkan` or, on Windows, `WGPU_BACKEND=dx12` to select a wgpu backend.
`trit doctor` prints the hardware adapter, or the reason there is none.
`trit_gpu_info` returns the adapter text. It returns NULL, and
`trit_last_error` gives the reason, when the computer has no hardware adapter.
A GPU error does not stop a call: Trit runs that call on the CPU and writes
one line to stderr, or to the function of `set_log`. After 3 failures in
sequence, all later calls of the process use the CPU. When the CPU cannot read
its weights then (the model folder is gone, or the memory is full), the call
fails: an error in the C ABI and the bindings, a panic in Rust. The next call
tries again.

`auto` keeps a family on the CPU until a resident GPU path for it is
qualified on the active backend. Before the resident audio encoder,
per-product transfers on an RTX 4090 (Vulkan) against a Ryzen 7950X3D over 3
clips of 5 s (2026-11-09) ran slower than the CPU (Whisper tiny 89 ms versus
51 ms, base.en 176 versus 90 ms, large-v3-turbo 2030 versus 795 ms). When
`--device gpu` (or `Device::Gpu`) is selected on adapters with the verified
exact-GELU pipeline (Vulkan, Metal, and DX12 after a bitwise self-test), Whisper, Voxtral, and MOSS run a single-submit resident GPU audio
encoder, and Whisper fuses its decoder `cross_kv` projections into that same
submission.

On Vulkan and DirectX 12, these decoders run on the GPU too, with one
submission for each token and shaders that need no extension: the beam search
of Whisper with int8 weights (`int8` or `q8_0`), Cohere Transcribe 2, and the
TDT and RNNT decoders of Parakeet. Other precisions of Whisper decode on the
CPU. Where Vulkan reports an instruction for int8 dot products, the int8
layers of the encoders of Whisper, Parakeet, and Cohere Transcribe 2 quantize
their inputs, as the CPU does. That takes 131 to 244 MB more memory.

Median time for a clip in ms, on a Ryzen 9 7950X3D and an RTX 4090, with the
456 English clips (every fifth on the CPU for Whisper small to large),
measured on 2026-12-24 at commit `d27f56a`. No other GPU was measured:

| Model | CPU | CUDA | Vulkan | DirectX 12 |
|---|---:|---:|---:|---:|
| Parakeet v3 | 19.8 | 4.6 | 8.2 | 15.9 |
| Parakeet Unified | 25.5 | 5.5 | 9.4 | 16.2 |
| Cohere 2B | 85.5 | 17.2 | 27.0 | 46.4 |
| Cohere nano | 24.1 | 7.3 | 12.1 | 17.6 |
| Whisper large-v3-turbo | 244 | 19.1 | 41.6 | 71.7 |
| Whisper medium | 269 | 39.5 | 69.8 | 113 |
| Whisper medium.en | 270 | 38.5 | 69.3 | 110 |
| Whisper small | 73.9 | 18.5 | 32.9 | 51.2 |
| Whisper small.en | 73.2 | 17.7 | 32.5 | 49.2 |
| Whisper base.en | 25.0 | 9.4 | 23.8 | 28.1 |
| Whisper tiny | 24.6 | 6.7 | 16.3 | 22.6 |

On DX12, Trit compares 64 shader outputs with CPU GELU at startup.
When the exact-GELU pipeline is unavailable on an adapter,
such as when compiling it fails, the resident audio encoder is skipped and
eligible dense matrix products can still run unfused on the GPU with CPU GELU
and CPU attention between layers. If three fused `cross_kv` calls fail in a row,
Whisper disables fused `cross_kv` and runs decoder `cross_kv` projections
separately after encoding. This does not change `auto`.

The GPU sums in another order than the CPU, so some takes differ from the
CPU text. Parakeet Redux on an RTX 4090 (Vulkan), 46 takes of 0.8 to 39 s, median
time of a take over 5 rounds:

| Takes | CPU (Ryzen 7950X3D) | GPU |
|---|---|---|
| All 46 | 74 ms | 43 ms |
| 5 s or longer (33) | 93 ms | 47 ms |
| 20 s or longer (8) | 212 ms | 83 ms |

9 of the 46 texts differ from the CPU text by a word or a punctuation mark.
The GPU text can also change between two runs on a take where two words
score almost the same. The CPU text stays the same. The speed-up is measured for
Parakeet Redux on Vulkan, not for other models or backends.

### Apple Silicon (Metal 3)

Measured on 2026-12-08 over 40 LibriSpeech `test-clean` clips (285.74 s of
audio, 780 normalized words, `cache=false`, 3 rounds) on a Revyl macOS 26.6.2
VM (`Apple M5 Pro (Virtual)`, 11 vCPUs, 14 GiB RAM, `Apple Paravirtual device`
`air64_v27`), comparing `v0.23.0` Pure Metal against `v0.22.0` `wgpu` Metal
and 11-thread ARM64 CPU:

| Model | Path | Total (3-round median) | Speed | Clip p50 / p95 | Word errors | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| `parakeet-redux` | 11-thread CPU | 2288.7 ms | 124.85x | 41.9 / 119.3 ms | 7 (0.90 %) | 608.1 MB |
| `parakeet-redux` | `v0.22.0` `wgpu` Metal | 3504.5 ms | 81.54x | 86.6 / 169.8 ms | 7 (0.90 %) | 480.6 MB |
| `parakeet-redux` | Pure Metal `FastConformer` | 1932.9 ms | 147.83x | 39.2 / 91.2 ms | 7 (0.90 %) | 636.9 MB |
| `whisper-base.en` | 11-thread CPU | 4525.0 ms | 63.15x | 98.0 / 143.7 ms | 22 (2.82 %) | 336.9 MB |
| `whisper-base.en` | `v0.22.0` `wgpu` Metal | 3507.0 ms | 81.48x | 71.2 / 140.6 ms | 22 (2.82 %) | 374.8 MB |
| `whisper-base.en` | Pure Metal `AudioEncoder` + `cross_kv` | 3579.1 ms | 79.84x | 75.3 / 124.3 ms | 22 (2.82 %) | 398.6 MB |
| `moonshine-tiny` (`f16`) | 11-thread CPU | 1323.4 ms | 215.92x | 25.1 / 73.8 ms | 23 (2.95 %) | 236.0 MB |
| `moonshine-tiny` (`f16`) | `v0.22.0` `wgpu` Metal | timeout (> 30 s) | - | - | - | - |
| `moonshine-tiny` (`f16`) | Pure Metal `Layer` | 1985.0 ms | 143.95x | 38.9 / 90.3 ms | 23 (2.95 %) | 311.4 MB |
| `cohere2-nano-q8_0` | 11-thread CPU | 2664.5 ms | 107.24x | 46.3 / 143.6 ms | 4 (0.51 %) | 893.7 MB |
| `cohere2-nano-q8_0` | Pure Metal `Q8_0` (default) | 1466.1 ms | 194.90x | 29.0 / 67.7 ms | 4 (0.51 %) | 1519.2 MB |
| `cohere2-nano-q8_0` | Pure Metal `Q4` (`TRIT_METAL_DECODER=q4`) | 1328.6 ms | 215.06x | 26.7 / 59.1 ms | 5 (0.64 %) | 1486.9 MB |
| `cohere2-nano-f16` | 11-thread CPU | 5897.0 ms | 48.46x | 101.6 / 360.0 ms | 4 (0.51 %) | 1222.7 MB |
| `cohere2-nano-f16` | Pure Metal `Q8Row` (the default of v0.23.0) | 1458.5 ms | 195.92x | 28.9 / 66.9 ms | 4 (0.51 %) | 1756.6 MB |
| `cohere2-nano-q4_0` | 11-thread CPU | 2433.8 ms | 117.40x | 43.2 / 129.2 ms | 5 (0.64 %) | 534.2 MB |
| `cohere2-nano-q4_0` | Pure Metal `Q4_0` | 1314.6 ms | 217.35x | 26.4 / 58.1 ms | 5 (0.64 %) | 1288.4 MB |
| `cohere2-q8_0` | 11-thread CPU | 9130.6 ms | 31.29x | 154.0 / 489.4 ms | 1 (0.13 %) | 2807.6 MB |
| `cohere2-q8_0` | Pure Metal `Q8_0` (default) | 5203.3 ms | 54.92x | 103.5 / 238.3 ms | 1 (0.13 %) | 5368.0 MB |

Notes:
- Bare-metal macOS 26 Metal 4 (`gemm_m4.metal`) did not execute in the
  paravirtualized VM (`air64_v27` exposes Metal 3 only).
- `cohere2-nano-q4_0` was quantized on the VM from the published `Q8_0` GGUF
  for this comparison.
- Removing `wgpu`, `naga`, and `pollster` reduced `libtrit_ffi.dylib` on macOS
  arm64 from 10.69 MB (82 crates) to 8.09 MB (34 crates), linking only Apple
  system frameworks (`Metal`, `CoreFoundation`, `Foundation`, `libobjc`,
  `libiconv`, `libSystem`).

## Behavior and limits

- **Centered mel features:** Granite Speech and Voxtral Realtime reject a
  transform length (`n_fft`) outside 1 to 4096 at load. Their direct DFT
  stores a basis whose size grows quadratically with the transform length.
- **Long audio:** Trit cuts long audio at the quietest 100 ms near the end of
  each window: 30 s for Whisper and Moonshine, 40 s for Canary, 60 s for
  Parakeet.
- **Decoding:** Whisper and Moonshine use beam search with 5 beams, by the
  rules of Transformers' `generate(num_beams=5)`. All beams go through each
  decoder step as one batch, so beam 5 costs about 1.3 to 2.2 times the
  greedy time. Parakeet and Canary decode greedy. `beam = 1` makes every
  family greedy. Whisper decodes a window again at temperatures 0.2 to 1.0
  when its text repeats itself or is unlikely, as OpenAI Whisper does
  (`Options::fallback`).
- **Dictionary:** Parakeet TDT decodes greedy, then finds runs of words
  spelled close to a term ("Perakeet", "trip run time", "wire shark") and
  scores the words and the term over the same frames with the joint
  network. The term replaces the words when it loses by less than 4 + 2
  log-probability units per letter of the term, less for a far spelling:
  the decoder finds long names unlikely. Cohere Transcribe 2 (including Nano), Canary and Moonshine raise the
  logits of the terms' tokens while they decode; with terms set they
  decode greedy. Whisper puts the terms in a previous-text prompt, as
  OpenAI's `initial_prompt`.
- **English:** with `language: "en"`, Parakeet never writes pieces that
  only other languages use.
- **Timestamps:** `segments` gives sentences or pauses of 1 s for Parakeet,
  and one segment per window for the others.
- **Silence:** Parakeet returns an empty string under 80 ms of audio, and
  Redux when its speech head finds no 0.1 s of speech. Whisper and Moonshine
  skip a window under -60 dBFS RMS unless a 20 ms frame reaches -60 dBFS RMS
  and has at least four times the window's mean power. Whisper also drops
  a window that the model rates as no speech.
- **Threads:** [CPU kernels](#cpu-kernels) gives the worker team of each
  model. Workers spin for 3 ms after a step, then sleep. `TRIT_THREADS` sets
  the count.
- **CPU:** x86-64 with AVX-512 or AVX2 (with F16C) is fast; int8 also uses
  AVX-VNNI. arm64 runs NEON, and uses `sdot` and `smmla` when the CPU has
  them. The scalar path gives the same text and is much slower. x86-64
  Windows and one Android phone (Snapdragon 8 Gen 3) have been measured.
- **Whisper** reads windows of 30 s, which silence fills after a shorter
  recording. Its models need that silence, but its positions are nearly the
  same, so 1 of 4 runs and counts four times in the attention (1 of 3 for the
  large models, all for tiny). A clip of 5 s takes about half the time of a
  full window. The errors on 5,559 recordings of LibriSpeech stay level,
  but 3 to 11 % of the texts are not those of 0.29.0: a word, a capital, or a
  comma changes (`src/models/parts/silence.rs` has the measurements).
- **Cores that are not equally fast:** the P-cores and E-cores of Intel, the
  big and LITTLE cores of ARM, cores with different caches, or a core that
  another program uses. Each token of a decoder gives a thread as much work as
  it did in time before (`src/cpu/pace.rs`).

## Environment variables

| Variable | Effect |
|---|---|
| `TRIT_MODEL` | The speech model folder, when the caller names none |
| `TRIT_CLEANUP_MODEL` | The S1-mini folder, when the caller names none |
| `TRIT_VOICE` | The voice folder, when the caller names none (else Kokoro, then MMS-TTS) |
| `TRIT_THREADS` | The worker count; turns pinning off |
| `TRIT_CPU_MEGA` | Set to `0` or `false` to disable persistent CPU worker sessions in FastConformer and the shared causal language model. Cohere Transcribe 2 has its own encoder and ignores this setting. Trit reads this setting once per process. |
| `TRIT_FAST_CORES` | `1`: on a Windows hybrid CPU, the team uses only the cores of the highest efficiency class (4 or more) |
| `TRIT_DEVICE` | `cpu` (default), `gpu`, or `auto`. Overrides the device of a load |
| `TRIT_ARC_XMX` | Experimental Parakeet cooperative matrices on Windows Vulkan, Arc Pro B65 (8086:e222), driver 101.9261 only. Set before loading. `int8` accelerates Q8 products. `mixed` also rounds two convolution projection inputs to FP16 and can change words. Unset by default. Other adapters retain standard kernels. |
| `TRIT_GPU_BACKEND` | `cuda` or `wgpu` on non-Apple targets. Selects the backend when GPU execution is requested |
| `TRIT_CUDA_GRAPHS` | `0` runs CUDA kernels without graph capture or replay |
| `TRIT_CLM_MEGA` | `0` turns off the cooperative CUDA kernel of the language models, for diagnosis |
| `TRIT_CLM_CTA_MULT` | Workgroups for each GPU core in the cooperative CUDA kernels of the language models, for tests |
| `TRIT_METAL_NATIVE` | `0` turns native Metal off: `gpu` fails, and `auto` stays on the CPU |
| `TRIT_METAL_GEMM` | `m3` forces the Metal 3 products |
| `TRIT_METAL_ENCODER` | `f16` forces fp16 Conformer blocks on Metal 4 |
| `TRIT_METAL_DECODER` | `q8` or `q4`: the weights of the Cohere Transcribe 2 decoder on Metal (default: 4-bit for float checkpoints) |
| `TRIT_GPU_PROFILE` | `1` writes the times of the GPU passes to the engine's messages |
| `TRIT_CACHE` | `0`/`false`/`off` disables `<model>/.trit/` weight caching; `1`/`true`/`on` enables it |
| `WGPU_BACKEND` | Restricts GPU selection to a backend compiled into the build. Verify it with `trit doctor` |
| `WGPU_ADAPTER_NAME` | Selects the `wgpu` adapter whose name contains this text |
| `TRIT_ISA` | Forces another kernel path, for tests: `scalar`, `avx2`, or `avxvnni` on x86-64; `scalar`, `neon`, or `dotprod` on arm64 |
| `TRIT_LIB` | The library path, for the Python and Node bindings |

## Layout of the code

| Folder or file | Part |
|---|---|
| `src/lib.rs` | Public API |
| `src/locate.rs` | Model search |
| `src/cli/` | The `trit` CLI |
| `src/catalog.rs` | The model catalog |
| `src/cleanup.rs` | `Cleaner`: S1-mini prompt and styles |
| `src/tts/` | Text to speech: `Voice` and `Voicing` (`mod.rs`), Kokoro (`kokoro/`), VITS (`vits.rs`), their layers (`conv.rs`, `lstm.rs`, `noise.rs`), the English phonemizer (`english/`: tokenizer, tagger, lexicon, numbers, BART fallback, data) |
| `src/cpu/` | Kernels and threads: f32/f16/Bf16 GEMM (`fgemm.rs`), dense layers and `Precision` (`gemm.rs`), int8 (`int8.rs`), ternary (`kernels.rs`), native packed `Q4_0` (`q4_0.rs`), f16/Bf16/f32/Q8 matvec (`half.rs`), isolated microbenchmarks (`bench.rs`), worker teams (`team.rs`), safetensors reader (`tensors.rs`), PyTorch checkpoint reader (`torch_file.rs`), ggml block types (`ggml_quants.rs`), Fermion records (`fermion.rs`) |
| `src/gpu/` | GPU backends behind the `gpu` feature: native Metal on Apple targets, CUDA on supported NVIDIA GPUs (`src/gpu/cuda/`), and `wgpu` (DX12 and Vulkan) on Windows, Linux, and Android |
| `src/audio/` | WAV reader and writer, STFT and its inverse (`stft.rs`), power spectrum (`dft.rs`), NeMo log-mel (`mel.rs`), Whisper log-mel (`whisper_mel.rs`), log-mel from a file's filterbank (`table_mel.rs`), Kaldi filterbank (`kaldi_fbank.rs`), windows for long audio |
| `src/text/` | SentencePiece tokenizer (Parakeet, Moonshine), BPE: byte-level (Whisper, Qwen, Granite) and SentencePiece BPE |
| `src/models/mod.rs` | `FAMILIES`: one row per `model_type` (its loader and thread spread), and the `Family` trait |
| `src/config.rs` | The `config.json` reader that every family uses |
| `src/models/files.rs`, `gguf/`, `nemo.rs`, `fermion.rs` | The files of a model: a Hugging Face folder, or one published file (GGUF, `.nemo`, Fermion) that gives the same `config.json`, tokenizer, and tensor names. `gguf/` has one file per GGUF architecture |
| `src/layers.rs` | Shared layers: norms, GELU, rotary positions, attention, conv columns |
| `src/models/parts/` | Building blocks that the config picks: the FastConformer encoder (`fastconformer.rs`), the TDT and RNNT head (`transducer.rs`), CTC (`ctc.rs`), beam search (`beam.rs`), the decoder-only language model of Qwen3, Llama, Mistral, and Granite (`causal_lm.rs`), the Granite Conformer (`granite_conformer.rs`), the SAN-M encoder (`sanm.rs`), the Moonshine Streaming encoder (`moonshine_streaming.rs`), the sound-checked dictionary (`dictionary.rs`), the logit dictionary (`logit_bias.rs`) |
| `src/models/families/` | One file per checkpoint family. It reads the family's files and wires the parts: Parakeet (also GigaAM and MedASR), Canary (also Cohere Transcribe), Cohere Transcribe 2, Canary-Qwen, Whisper, Moonshine, wav2vec 2.0, Qwen3-ASR, Fun-ASR, SenseVoice, Granite Speech (autoregressive, NAR, CTC), Voxtral, Voxtral Realtime, and MOSS |
| `ffi/` | `trit-ffi`: the C ABI |
| `bindings/` | Python, C#, Node |

## License

Trit uses the [MIT License](../LICENSE). The licence of each model and each
dependency is in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

Each model has its own license: Parakeet and Canary CC-BY-4.0, Whisper and
Moonshine MIT, S1-mini Apache-2.0 with a naming clause, MMS-TTS
CC-BY-NC-4.0 (noncommercial), Kokoro-82M and the G2P fallback Apache-2.0.
The models of the transcribe.cpp catalog keep their upstream licenses. Some
are noncommercial (canary-1b CC-BY-NC-4.0, Granite Speech 5.0 TurboCTC NC
CC-BY-NC-SA-4.0), and some have their own terms (the NVIDIA Open Model
License, the Moonshine AI Community License of the Moonshine language
releases, the FunASR licenses, Health AI Developer Foundations for MedASR).
Follow it when you ship the model. The phonemizer's lexicons (misaki, Apache-2.0) and
tagger (MIT) ship in Trit: see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
