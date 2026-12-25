# Trit: guide for coding agents and developers

Trit is an offline speech-to-text and text-to-speech engine in Rust with no
external inference library. It runs Parakeet, Canary, Whisper, Moonshine,
Qwen3-ASR, wav2vec 2.0, and the transcribe.cpp GGUF catalog, plus the S1-mini
transcript cleaner and Kokoro-82M and VITS (Meta MMS-TTS) voices.

Trit runs on the **CPU by default** (`Device::Cpu`, `--device cpu`,
`device="cpu"`). GPU acceleration (CUDA, Vulkan, DirectX 12, Metal) is compiled in
by default so any CLI call or library caller can opt in at runtime with
`--device gpu`, `Device::Gpu`, `device="gpu"`, or `TRIT_DEVICE=gpu`, or use
`auto` (GPU for Parakeet on a hardware GPU, for Whisper on CUDA, and for
Cohere Transcribe 2 on CUDA or Metal; CPU otherwise). Pass `--no-default-features` for a smaller CPU-only build with no
GPU dependencies.

Read [docs/reference.md](docs/reference.md) for the full API of each language,
the model table, and all options. This file gives the steps.

Select your branch:

- **Integrate:** put Trit into a program or a script. Go to [Integrate Trit](#integrate-trit).
- **Change:** change the code of Trit itself. Go to [Change Trit](#change-trit).

## Integrate Trit

Do the steps in order. Each step ends on a check.

1. **Select the way in** from the program's language:

   | Program | Way in |
   |---|---|
   | Rust | `trit = { git = "https://github.com/Hi9841/trit" }` in `Cargo.toml` |
   | Python | Copy `bindings/python/trit.py`; it needs the `trit-ffi` library |
   | C# | Add `bindings/csharp/Trit.cs`; it needs the `trit-ffi` library |
   | Node or Bun | Copy `bindings/node/trit.mjs` and add `koffi`; it needs the `trit-ffi` library |
   | C, C++, Go, Swift, Zig, other FFI | `include/trit.h` and the `trit-ffi` library |
   | Shell, or no FFI | The `trit` CLI with `--format json` |

   Check: you have named the exact file to copy, header plus library, or
   dependency line.

2. **Build** in the repository root:
   - CLI: `cargo build --release` (GPU support compiled in; CPU is the runtime default).
   - Library for FFI/bindings: `cargo build --release -p trit-ffi`.
   - CPU-only build with no GPU dependencies: append `--no-default-features` to
     either command.

   Check: `target/release/trit` (or `target/release/trit.exe`) and `trit_ffi.dll`
   (`libtrit_ffi.so`, `libtrit_ffi.dylib`) exist on disk.

3. **Get the model.** Pick `parakeet-redux` (178 MB) for fast, accurate English
   and 25 European languages unless the task needs another model:
   - Highest English accuracy: `parakeet-unified-en-0.6b-q8_0` (731 MB)
   - 25 European languages, highest accuracy: `parakeet-tdt-0.6b-v3` (2.5 GB)
   - Smallest English model: `moonshine-tiny` (108 MB)
   - 99 languages: `whisper-tiny` (151 MB) or `whisper-large-v3-turbo` (1618 MB)
   - Transcript cleanup or speech synthesis: `s1-mini` (`trit clean`) or
     `kokoro-82m` (`trit speak`)

   Run `./target/release/trit models` to print all models and exact download
   commands. Example for the default model:
   `hf download moondream/parakeet-redux config.json tokenizer.json model.safetensors --local-dir models/parakeet-redux`

   Check: `./target/release/trit doctor` reports the chosen model as `ok`.

4. **Record the expected text** using the CLI:
   `./target/release/trit transcribe <clip.wav> --model <name> --language en --format json`
   (This runs on CPU by default; pass `--device gpu` to test GPU execution.)

   Check: you have the JSON output and exact reference text for one clip.

5. **Write the integration** following [docs/reference.md](docs/reference.md#the-contract).
   Defaults at load are `device = "cpu"` (`Device::Cpu`), `precision = "auto"`,
   and `cache = true` (mapped weight cache in `<model>/.trit/`). To opt into
   GPU acceleration, pass `device = "gpu"` (`Device::Gpu`, `--device gpu`, or
   `TRIT_DEVICE=gpu`), or `"auto"` (`Device::Auto`, which uses the GPU for a
   family with a resident path on the active backend and the CPU otherwise).

   Follow these five contract rules:
   - Pass mono `f32` samples in `-1..1` at 16 kHz, or supply the input sample
     rate whenever audio is not 16 kHz (`sample_rate` in C ABI and bindings,
     `trit::resample` in Rust). Microphones usually produce 44.1 or 48 kHz;
     samples at another rate with no rate given produce wrong text and no error.
   - Load `Trit` (and `Cleaner` or `Voice`) once at startup and keep it alive.
     Never reload per call.
   - Pass `language: "en"` (or the known ISO 639-1 code) instead of relying on
     detection when the language is known.
   - C ABI: free every returned string with `trit_free_text` (and samples with
     `trit_free_samples`). Whenever a call returns `NULL` or `-1`, read
     `trit_last_error()`.
   - Call `release_memory()` (`trit_release_memory()`) when the program goes
     idle, not between back-to-back calls.

   Check: the integration compiles or imports cleanly, loads the model once,
   and passes `sample_rate` and `language`.

6. **Verify:** run your program on the clip from step 4.

   Check: the output text matches the CLI text from step 4 character for
   character (compare `--device cpu` against CPU runs, or `--device gpu` against
   GPU runs).

7. **License:** Trit uses the [MIT License](LICENSE). Each model has its own license
   ([docs/reference.md](docs/reference.md#license)).

   Check: the software and model licences match how the program will be
   distributed.

## Change Trit

Before a change to speed, memory, or threads, search
[oploop/LEDGER.md](oploop/LEDGER.md) for the function and the idea: it holds
what was tried, what was rejected, and the numbers. The entries before
2026-12-03 (`SI-001` and later) are in the git history only:
`git show 219181d^:oploop/LEDGER.md`. [oploop/BOUNDS.md](oploop/BOUNDS.md)
gives the least time that each model can take, and
[oploop/PERF.md](oploop/PERF.md) the decisions on the call queue.

### Commands (run in the repository root)

| Task | Command |
|---|---|
| Build CLI and library (GPU on by default) | `cargo build --release --workspace` |
| Build CPU-only | `cargo build --release --workspace --no-default-features` |
| Lint | `cargo clippy --workspace --all-targets --release -- -D warnings` (and `-p trit --no-default-features` for CPU-only) |
| Unit tests | `cargo test --release --workspace` (and `-p trit --no-default-features`) |
| GPU tests on each backend | `cargo test --release -p trit --lib -- gpu:: wgpu` with `TRIT_GPU_BACKEND=wgpu` and `WGPU_BACKEND=vulkan`, then `dx12`. Without them the tests run on one backend only: CUDA on a computer with an NVIDIA GPU |
| Format | `cargo fmt --all` |
| Repository rules: names in the guides, environment variables, the C ABI, word lists | `python tools/lint.py` (2 s, builds nothing) |
| Signed SM 6.4 DXIL bundle for DirectX 12 | `python tools/dxil_pack.py` on Windows with the Windows SDK after changing any `.wgsl` shader or `src/gpu` shader builder; `python tools/dxil_pack.py --check-keys` checks all catalog keys in CI without a GPU |
| Proofs of the kernels, of the attention and int8 shaders, of the thinned silence, of the shares of the threads, and of the decoders (beams, transducers, drafts, Whisper's cache) | `python verification/check.py`, with `LEAN` as the path of Lean 4.19.0 ([verification/README.md](verification/README.md)). After a change to `flash_attn.wgsl`, `gemm_int8.wgsl`, `quantize_int8.wgsl`, `kernels.rs`, `int8.rs`, `ggml_quants.rs`, `silence.rs`, `pace.rs`, `beam.rs`, `transducer.rs`, `whisper_decoder.rs`, `verify_drafts`, or a decoder shader |
| Models of the threads and the locks (TLA+) | `python verification/tla/check.py`, with `TLA2TOOLS` as the path of `tla2tools.jar` 1.8.0 (20 s; [verification/README.md](verification/README.md)). After a change to `turn.rs`, `team.rs`, `store.rs`, to a lock in `src/gpu`, or to a barrier in `kernels.cu` |
| Smoke test | `./target/release/trit doctor`, then `./target/release/trit transcribe <file.wav> --model <name>` |
| Kernel microbench | `cargo run --release --example kernel_bench -- <peak\|ternary\|int8\|q8_0\|f32\|f16\|nn\|attention\|softmax\|beam> ...` |
| Skill current? | `./target/release/trit skill --check skill/SKILL.md --check-docs docs/reference.md --check-catalog site/catalog.json` (on Windows PowerShell, write UTF-8 without BOM and LF endings instead of `>` which writes UTF-16LE) |
| Voices against their references | `python bench/tts.py kokoro <trit.exe> <kokoro dir> <parakeet-redux dir>` and `python bench/tts.py vits <trit.exe> <mms dir> <parakeet-redux dir>`, in the environment that `bench/tts.py` names |
| Phonemes of a text | `./target/release/trit phonemes "<text>"` (`--british`, `--no-fallback`) |
| Same text on every kernel path | `python bench/paths.py <trit.exe> <model> <clip.wav>...` (each `TRIT_ISA` value, and 1 thread) |
| Damaged and hostile files | `python bench/hostile.py <trit.exe> --mutate <small model folder> --runs 150` |
| Same model on other runtimes | `uv run --no-project --python 3.12 python bench/runtimes.py <engine>` (`--rounds 3` for published numbers: the report gives the median and the spread) |
| Same GGUF file as transcribe.cpp (Hex's engine) | `uv run --no-project --python 3.12 --with whisper-normalizer==0.1.12 python bench/gguf.py run <models dir> --rounds 3`, then `... bench/gguf.py report`; build `bench/gguf` first (CMake) |
| Release | Bump the version in `Cargo.toml` and `ffi/Cargo.toml`, push the tag, then `gh release create <tag>`. `.github/workflows/release.yml` attaches the Linux, macOS, and Windows builds. For an older tag: `gh workflow run release.yml -f tag=<tag>` |
| Speed of one change | `uv run --no-project --python 3.12 --with numpy --with whisper-normalizer==0.1.12 --with scipy python oploop/ab.py <model> <A.dll> <B.dll>` (interleaved A/B of two `trit_ffi` builds) |
| Where the time and the allocations go | `cargo build --release -p trit --features profile`, then `./target/release/trit transcribe <folder> --model <name> --format json 2> profile.txt > result.json`: one line for each call (ms, allocations, bytes, team jobs, team moves), a table of the stages, and a table of the matrix products by kernel and shape with the floor of each (the time of its multiply-adds at the peak of the CPU) (`src/prof.rs`). Build the workspace again after it for the normal `trit` |
| Stability of one model | `uv run --no-project --python 3.12 --with numpy --with scipy --with whisper-normalizer==0.1.12 python oploop/steady.py <model> <A.dll> [<B.dll>]` (one clip many times, after an idle time, by length, said another way; `--tests load` adds busy threads) |
| Cost to attach | `uv run --no-project --python 3.12 --with numpy --with scipy python oploop/attach.py <model> <trit.exe> <trit_ffi.dll>` (one cold call, the first text from Python, audio that is not 16 kHz) |
| Long recordings | `uv run bench/long_clips.py` writes `bench/clips/long-clean` and `long-other` (40 recordings each, 45 to 130 s); then `ab.py <model> A B --sets long-clean,long-other`. For the CPU time and the memory of the CLI on them: `uv run --no-project --python 3.12 --with numpy --with whisper-normalizer==0.1.12 python oploop/longrun.py <model> <A trit.exe> <B trit.exe>` (`--make` first writes `very-long`: 6, 16, and 30 minutes) |
| Audio at another rate | `cargo run --release --example resample_check` (tones, no model), then `uv run --no-project --python 3.12 --with numpy --with scipy --with whisper-normalizer==0.1.12 python bench/rates.py <model> <trit_ffi library>` (the clips at 48, 44.1, and 8 kHz) |

The checks are:

- **Unit tests:** `cargo test --release --workspace` (and `-p trit --no-default-features`) covers kernels, cache integrity, GPU shaders, resampler, and TTS helpers.
- **TDT's model:** Parakeet Redux on CPU must keep clean 81 errors, other 172,
  tech 34, all without a dictionary (`bench/runtimes.py trit --sets
  clean,other,tech`). A change must not raise one of them. TDT checks the
  same numbers with its own ratchet (`desktop/bench/engine-budget.json` in
  the TDT repository).
- **Other families:** the error totals over the 456 clips. After a change,
  rerun the affected engines with `runtimes.py`, then
  `python bench/wer_rule.py`. It must exit 0: Trit's default
  has the fewest errors, or a tie, for each model. The last full run is
  `bench/runtimes-results.jsonl`.
- **Voices:** `bench/tts.py`. Kokoro: with the same phonemes and noise,
  every clip has the reference's length, and the SNR stays where float
  rounding puts it (last run: median 38.2 dB, lowest 31.0 dB; PyTorch's own
  float32 against float64 is 25 to 37 dB); the round-trip word errors are
  not above the reference's (last run: 70, 70, 70 against 71, 71, 70).
  VITS: with the noise off, the same length and 75 dB or more; errors 167
  against 171, and 536 against 553.
- **Phonemizer:** given the same tokens, Trit's phonemes equal misaki's
  (`misaki` 0.9.4; run misaki with `g2p.nlp` returning Trit's tokens); last
  check: 451 lines, 0 differences, American and British. The tagger's gap
  to spaCy is separate: 3.0 % of phoneme words on the bench corpus.
- **Speed:** a change is a gain only when `ab.py --alternate-order` (an even
  number of rounds) shows p < 0.01, a ratio outside the noise of about 1 %,
  and the same text on every clip. p < 0.01 alone is not enough: in one
  fixed order, a library against itself reached it.
- **Long recordings:** a change to `audio::windows`, to a window length, or
  to a join must not raise the errors of `long-clean` and `long-other`
  (Redux, 60 s windows: 187 and 479). Windows of 30 s gave 17 % less time
  and 510 errors on `long-other`.
- **Sample rates:** a change to `audio/resample.rs` must keep
  `resample_check` at exit 0 (a tone below the cutoff within 0.05 dB, a
  tone from 9.5 kHz 70 dB down, the same hash with `TRIT_ISA=scalar` and
  `avx2`) and `bench/rates.py` at exit 0: at 48 and 44.1 kHz the errors
  stay within 3 of SciPy's resample (Redux and Moonshine tiny).
- **Error counts:** use `whisper-normalizer` 0.1.12, as the commands say.
  Version 1.0.1 counts 77 errors for the texts that 0.1.12 counts as 81.
- **Files:** a change to a reader (`cpu/torch_file.rs`, `models/nemo.rs`,
  `audio/wav.rs`, `config.rs`, a tokenizer, a family's `Config`) must keep
  `bench/hostile.py` at exit 0: a damaged or hostile file gives an error,
  not a crash, a hang, or a full memory. When a run fails, fix the reader
  and keep the case (last run: 450 damaged copies of Moonshine tiny, 0
  fail).

### Architecture

- `src/lib.rs`: the public API (`Trit`, `Cleaner`, `Voice`, `read_wav`, `write_wav`). One way to do each thing. `options.rs` is what one call asks and gets (`Options`, `Segment`); `device.rs` picks the device of a load; `locate.rs` finds models, one `Lookup` per kind.
- `src/tts/`: text to speech. `mod.rs` is `Voice`: it is not a `Family` (audio in, text out); it picks Kokoro (`kokoro/`: ALBERT, prosody, decoder, iSTFTNet generator) or VITS (`vits.rs`, `characters.rs`) from the folder's files, cuts text into passes, and seeds the noise (`Voicing::seed`), so one text always gives the same audio. `english/` is Kokoro's phonemizer, a port of misaki: `tokens.rs` (tokenizer and tag corrections), `tagger.rs` (NLTK's perceptron), `lexicon.rs` and `numbers.rs` (misaki's lexicon and num2words), `fallback.rs` (the BART for unknown words), `data/` (written by `tools/tts_data.py`). Voices keep f32 weights (`Precision` does not apply): the vocoder writes every sample from them. Kokoro's `.pth` is read by `cpu/torch_file.rs`; `tts/lstm.rs`, `tts/conv.rs`, and `audio/stft.rs` are its layers.
- `src/models/mod.rs`: `FAMILIES` has one row per `model_type`: its type, its name, its files, and its worker spread (`Spread::OneCache`, or every core with `.all_cores()`). `MODEL_TYPES` comes from it. Every family implements `Family` in its own file: `load` and `segments`, usually through `speech_windows`. `transcribe` and `set_dictionary` have defaults. Every load and call enters the team of its spread; each spread has its own team.
- `src/models/parts/`: building blocks that the config picks, shared across families. `fastconformer.rs` is the encoder of Parakeet and Canary; `transducer.rs` the TDT and RNNT head; `ctc.rs`, `beam.rs`, `causal_lm.rs` (the language model of the audio-LLM families and S1-mini), `audio_encoder.rs` (Whisper's, also run by Voxtral and MOSS). `dictionary.rs` is the TDT dictionary: terms replace close spellings when the joint network's score allows. `logit_bias.rs` is the logit dictionary of Canary and Moonshine.
- `src/models/gguf/`: GGUF files, as transcribe.cpp writes them. `ARCH` has one row per architecture, and each has one file. The metadata gives the config and tokenizer; the tensors keep their stored types (F32, F16, Q8_0) under `Precision::Auto` (`Tensors::precision_of`). `models::package::Package` is the one way in for a single-file model (GGUF or `.nemo`).
- `src/models/nemo.rs`: NVIDIA NeMo archives (`.nemo`). It reads the tar in place and gives the config, tensor names, and tokenizer that Transformers' `convert_nemo_to_hf.py` writes; the Parakeet loader then runs as for a Hugging Face folder.
- `src/models/families/`: one file per checkpoint family; it reads the files and wires the parts.
- `src/layers.rs`: the layers speech and voice share (norms, GELU, rotary, attention with grouped heads, conv columns). `src/config.rs` reads `config.json`.
- Weights: store each large model buffer as `Store::weights(vec)` (`cpu/store.rs`), never as a bare `Vec` in a layer. During a load with `LoadOptions::cache` it becomes a view of the mapped cache file when the bytes are equal. A buffer that grows after the load (`RelCache`) is `Store::owned`. Every load goes through `cpu::store::load` or `in_turn`, one at a time, so the buffers of one load never reach the file of another.
- Precision: `Tensors` carries the `Precision` of `LoadOptions` (`Tensors::open_dir` takes it); `Dense::load` and `Dense::table` (token tables) read it through `Tensors::precision_of`. Load every dense layer through them, so all five precisions work. `q8_0` is ggml's Q8_0 (`Blocks::quantize` makes ggml's bytes; `Int8` runs it with 32-value groups and f16 scales).
- `src/cpu/`: kernels. `fgemm.rs` is the f32/f16/Bf16 GEMM (`Weight`). `kernels.rs` is ternary (Redux), `int8.rs` int8 (VNNI 512, VNNI 256, AVX2; on arm64 `smmla`, `sdot`, NEON), and `q4_0.rs` runs packed GGML `Q4_0` weights with `Q8_0` activations. Each has AVX-512, AVX2, NEON, and scalar paths (docs/reference.md, "CPU kernels"); `TRIT_ISA=scalar|avx2|avxvnni` (x86-64) or `scalar|neon|dotprod` (arm64) forces a path. Check arm64 text under QEMU (`-cpu max` has `sdot` and `i8mm`). All paths must give the same text. Worker threads allocate nothing per task (thread-local scratch, `Buf` pool on the caller): allocator heaps of workers keep what they free.
- `src/gpu/`: matrix products and resident GPU encoders. Apple targets (`target_vendor = "apple"`, macOS and iOS) use pure native Metal custom kernels (`objc2-metal`, zero `wgpu`) in `src/gpu/metal/` (`cohere_v2.rs`, `fastconformer.rs`, `audio_encoder.rs`, `common.metal`, `cohere_v2.metal`, `encoders.metal`, `gemm_m4.metal`). Windows, Linux, and Android use `wgpu` (DX12 and Vulkan), with one product shader for each weight type from the templates `tiled_vec4.wgsl`, `tiled_gemm.wgsl`, and `gemm_basic.wgsl`, then `tiled_ternary.wgsl`, `gelu_exact.wgsl`, and `src/gpu/shaders/encoder/` (`product.rs` picks the shader and the tile of a product for each resident engine), plus `AudioEncoder` (`src/gpu/audio_encoder.rs`) with fused `cross_kv` on Vulkan and on DX12 adapters that pass the exact-GELU check. 64-bit Windows and Linux try CUDA first (`src/gpu/cuda/`); `tools/cuda_ptx.py` compiles `kernels.cu` into `kernels.ptx.z`. The `gpu` feature is on by default in both `trit` and `trit-ffi` (CPU-only builds pass `--no-default-features`). `Device::Cpu` is the runtime default; `Device::Gpu` opts into GPU (failing without a hardware adapter or `gpu` feature); `Device::Auto` uses the GPU for a family whose `FAMILIES` row names the active backend (`AutoGpu`: Parakeet on any hardware GPU, Whisper on CUDA, Cohere Transcribe 2 on CUDA or Metal) and the CPU otherwise. A GPU error falls back to the CPU for that call (after 3 errors in sequence, for all later calls; a readback or wait is bounded to 10 s). A model whose engine is on the GPU keeps its CPU weights in an `OnCpu` (`src/models/on_cpu.rs`), which reads them at the first call that needs them; when it cannot, the call is an error. Shaders (`.wgsl` and `.metal`) are read with `include_str!` (CI allows this in `src/gpu` only). Text must stay the same on `--device cpu` and in a build without `gpu`.
- `src/audio/`, `src/text/`: frontends and tokenizers. `bpe.rs` encodes with hand-written pre-tokenizers (GPT-2 and Qwen); it matches Hugging Face `tokenizers` ids.
- `src/cli/`: the `trit` CLI. One `Command` value per command (help, flags, `run`), in `COMMANDS`; a command file holds its help text. AXI rules: TOON on stdout, errors on stdout with a `help:` fix, exit 0/1/2, unknown flags fail with the valid list.
- `ffi/`: `trit-ffi`, the C ABI. `include/trit.h` must match it by hand (`tools/lint.py` compares the names). Change both together, then the three bindings in `bindings/`, then the tables in docs/reference.md.

### Add a model family

1. Read the reference implementation (Transformers `modeling_<family>.py`) and the tensor names (`model.safetensors` header). Note every norm epsilon, activation form, rotary layout, and scale.
2. Reuse the parts in `src/models/parts/` that the config names (a FastConformer checkpoint needs only a new head or none). Put what is new in `parts/` when another family can share it, else in `src/models/families/<family>.rs`, from `layers.rs`, `Dense::load` layers, and `Dense::table` token tables.
3. Add one row to `FAMILIES` in `src/models/mod.rs` (its name, files, spread, and FastConformer head) and implement `Family` for the new type in its file (module in `families/mod.rs`). A GGUF file of it also needs a row in `ARCH` (`src/models/gguf/mod.rs`).
4. Add the checkpoints you ran to `src/catalog.rs`, then run `trit skill > skill/SKILL.md` and `trit skill --catalog > site/catalog.json`, and update the tables in docs/reference.md and THIRD_PARTY_NOTICES.md (its license), and in README.md when the model is in its short table; `trit skill --check-docs docs/reference.md` checks the table.
5. Check: the same text as the reference runtime on a few clips of `bench/clips/tts16`.

### Rules the code does not show

- **No word lists in speech to text.** Speech to text decodes with the
  model alone: no list of words, pieces, or terms ships in it, and no bench
  runs with one, so Trit is scored the same way as every other runtime.
  Rules that read the model's own vocabulary are allowed ("pieces with
  accented letters"); a file of chosen words is not. Failure seen: a 580 KB
  English word list, a 1,132-piece foreign list, and 130 built-in developer
  terms shipped and gave Trit help no other runtime had. `tools/lint.py`
  fails on `include_str!` in `src/` and `ffi/` outside `src/tts/` and
  `src/gpu/` (shaders), and on text files in `src/` outside `src/tts/`.
- **Text to speech may hold lists** (the owner's decision, 2026-10-25): a
  voice needs text normalization and a pronunciation lexicon to say text.
  Keep them in `src/tts/`, and their sources and licenses in
  `THIRD_PARTY_NOTICES.md` and `src/tts/english/data/README.md`.
- **Build with `cargo`, or with `forge build --llvm`.** `forge build` alone uses
  Forge's own code generator, and the CPU kernels run 19 times slower: Moonshine
  tiny took 267 ms for a clip and not 14 ms. Never measure or ship such a build.
- **The phonemizer follows misaki.** Port a misaki change function for
  function, then rerun the phonemizer check. Where Trit differs on purpose,
  say so in a comment: the tokens and tags (not spaCy), and the BART reads
  only word-like groups.

- `skill/SKILL.md` comes from `trit skill`. Change the text in `src/cli/` (`HOME_HELP` and `DESCRIPTION` in `home.rs`, the help of a command in its file, `skill_text` in `skill.rs`) and `src/catalog.rs`, then regenerate `skill/SKILL.md` and `site/catalog.json` as UTF-8 without BOM (on Windows PowerShell, use Python or `[System.IO.File]::WriteAllText` instead of `>`). CI fails when either file is stale.
- TDT (https://github.com/Hi9841/tdt) depends on a tag of this repository and passes `Options::language("en")`. A public API change must build there too. In a TDT checkout: `cargo build --release --manifest-path desktop/Cargo.toml --config "patch.'https://github.com/Hi9841/trit'.trit.path='<this repository>'"`.
- Read the model files as published. Converting at load (F32 or BF16 to f16) is the only change allowed; the files on disk stay as Hugging Face ships them. The weight cache (`<model>/.trit/`) is a separate file of converted buffers, on by default (`LoadOptions::cache`, disabled with `--no-cache` or `TRIT_CACHE=0`).
- S1-mini's system prompt and control line are its trained input format (`src/cleanup.rs`). Keep them word for word.
- On this Windows computer, a debug build of `libmimalloc-sys` can fail with MSVC error D8050. Use `--release` for clippy.
