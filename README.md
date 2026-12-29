# Trit

Trit is an offline speech-to-text and text-to-speech engine written in Rust.
It runs Parakeet, Canary, Whisper, Moonshine, Qwen3-ASR, and wav2vec 2.0
checkpoints as published on Hugging Face, NeMo files, and every speech model of
the transcribe.cpp GGUF catalog (Granite Speech, Voxtral, Fun-ASR, SenseVoice,
GigaAM, Cohere Transcribe, Cohere Transcribe 2 with Q8_0 and Q4_0 GGUFs, and
more), with its own kernels: no Python, no PyTorch, no ONNX Runtime.
It can also clean a transcript with Superwhisper S1-mini, and speak text with
Kokoro-82M (28 English voices) or a VITS voice.
It runs on Windows, Linux, macOS, iOS, and Android, on x86-64 and arm64, with
kernels for AVX-512, AVX2, and Arm NEON (`sdot` and `smmla` on Apple M chips),
pure native Metal custom kernels on Apple targets, and `wgpu` on Windows, Linux,
and Android.

Trit runs on the **CPU by default** (`Device::Cpu`, `--device cpu`,
`device="cpu"`). GPU acceleration (CUDA, Vulkan, DirectX 12, Metal) is compiled in
by default (`default = ["gpu"]`) so any CLI call or library caller can opt in
at runtime with `--device gpu`, `Device::Gpu`, `device="gpu"`, or
`TRIT_DEVICE=gpu`, or choose `auto` (GPU for Parakeet on a hardware GPU, for
Whisper on CUDA, and for Cohere Transcribe 2 on CUDA or Metal; CPU otherwise). Pass `--no-default-features` for a smaller
CPU-only build with no GPU dependencies.

[TDT](https://github.com/Hi9841/tdt), an offline dictation app for Windows,
uses Trit for all of its speech. Trit uses the [MIT License](LICENSE).

**[Reference](docs/reference.md)** ·
**[Contributing](CONTRIBUTING.md)** ·
**[Website and benchmarks](https://hi9841.github.io/trit/)** ·
**Agents and developers:** read [AGENTS.md](AGENTS.md) first, or use [skill/SKILL.md](skill/SKILL.md).

<p align="center">
  <img src="docs/images/architecture.png" alt="Trit architecture: programs call the Trit API through the CLI, Rust, or the C ABI; speech to text runs log-mel, encoder, decoder, tokenizer, and optional S1-mini cleanup; the device picks the CPU kernels, which a call queue and a pinned worker team feed, or the CUDA, Metal, and wgpu engines; the loader converts Hugging Face, GGUF, and NeMo checkpoints into a mapped weight cache; text to speech runs the phonemizer and a voice." width="920">
</p>

## Quick start

```powershell
git clone https://github.com/Hi9841/trit
cd trit
cargo build --release                       # CLI and Rust library (CPU default, GPU compiled in)
hf download moondream/parakeet-redux config.json tokenizer.json model.safetensors --local-dir models/parakeet-redux
./target/release/trit transcribe take.wav
./target/release/trit transcribe take.wav --device gpu  # opt into GPU at runtime
```

```text
model: ~/tdt/trit/models/parakeet-redux
files: 1 transcribed, 0 failed, 6.0 s of audio in 0.04 s (172x realtime)
results[1]{file,seconds,ms,text}:
  take.wav,6.0,35,"Restart the Kubernetes pod, then check the PostgreSQL logs."
```

`cargo install --git https://github.com/Hi9841/trit` puts only the `trit`
command on your PATH. Add `--no-default-features` to build without GPU
dependencies. `trit doctor` tells you what is missing and how to fix it.

## Use it from your program

| Language | How | Reference |
|---|---|---|
| Shell, scripts | `trit transcribe`, `trit clean`, `trit speak` | [Command line](docs/reference.md#command-line) |
| Rust | `trit = { git = "https://github.com/Hi9841/trit" }` | [Rust](docs/reference.md#rust) |
| C, C++, Go, Swift, Zig | `cargo build --release -p trit-ffi` and [include/trit.h](include/trit.h) | [C ABI](docs/reference.md#c-abi) |
| Python | [bindings/python/trit.py](bindings/python/trit.py), one file, no dependencies | [Python](docs/reference.md#python) |
| C# and .NET | [bindings/csharp/Trit.cs](bindings/csharp/Trit.cs) | [C# and .NET](docs/reference.md#c-and-net) |
| Node and Bun | [bindings/node/trit.mjs](bindings/node/trit.mjs) with koffi | [Node and Bun](docs/reference.md#node-and-bun) |

Every integration follows [the contract](docs/reference.md#the-contract):
mono `f32` audio (at 16 kHz, or with its sample rate), load the engine once,
and share it between threads.

## Select a model

> Historical draft. The [engine comparison](docs/engine-comparison.md) reports 32 rule violations. Do not use these numbers for rankings.

Measured on **Trit v0.30.0** (`b65a676`, Windows 11, AMD Ryzen 9 7950X3D + NVIDIA
RTX 4090, 456 English clips for WER, short-clip speed on CPU 16 threads and CUDA).
The small default model `parakeet-redux` (178 MB) remains available alongside the
six flagship checkpoints below. Full 13-engine, 107-table results are in
[docs/engine-comparison.md](docs/engine-comparison.md) and on the
[benchmark site](https://hi9841.github.io/trit/benchmarks/).

| Model | Size | WER (456 clips) | CPU (16t) | CUDA (RTX 4090) | Use it for |
|---|---:|---:|---:|---:|---|
| `parakeet-tdt-0.6b-v3` | 2.5 GB | 2.61 % | 211× RT | **1,155× RT** | Fastest GPU & 25 European languages. |
| `parakeet-unified-en-0.6b-q8_0` | 731 MB | 2.26 % | 215× RT | 1,149× RT | Fast, compact, accurate English Q8_0 GGUF. |
| `cohere-transcribe-2.0-q8_0` | 2.1 GB | **1.91 %** | 64× RT | 340× RT | Lowest error rate (14 languages, Q8_0 GGUF). |
| `cohere-transcribe-2.0-nano-q8_0` | 314 MB | 2.48 % | 232× RT | 762× RT | Small, fast 14-language Q8_0 GGUF. |
| `whisper-large-v3-turbo-q8_0` | 1.6 GB | 2.69 % (5-beam) | 25× RT | 341× RT | 99 languages and translation. |
| `moonshine-base` | 240 MB | 4.97 % (5-beam) | **304× RT** | 503× RT | Fastest CPU English model. |

The [kernel verification notes](verification/README.md) describe the Lean proof of the ternary group dot, the Rust differential tests, and what neither verifies.

## Contributing

Found a bug, a slow recording, or a gap in the docs? [Open an issue](https://github.com/Hi9841/trit/issues/new/choose)
or send a pull request from a fork. The [contributor guide](CONTRIBUTING.md)
includes a CPU-only test path that needs no model downloads.
Anyone can review changes. Only [@Hi9841](https://github.com/Hi9841) merges them.

Please [report security issues privately](SECURITY.md).

## License

Trit uses the [MIT License](LICENSE).

Each model has its own license: Parakeet and Canary CC-BY-4.0 (Parakeet
Unified English: the NVIDIA Open Model License), Whisper and
Moonshine MIT, S1-mini Apache-2.0 with a naming clause, MMS-TTS
CC-BY-NC-4.0 (noncommercial), Kokoro-82M and the G2P fallback Apache-2.0.
The models of the transcribe.cpp catalog keep their upstream licenses, and
some are noncommercial: see [Models](docs/reference.md#models) and the
[License](docs/reference.md#license) section of the reference.
Follow it when you ship the model. The phonemizer's lexicons (misaki, Apache-2.0) and
tagger (MIT) ship in Trit: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
