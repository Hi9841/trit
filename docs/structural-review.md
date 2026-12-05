# Trit structural review

Starting revision: `e72c40d`. Preserve the existing uncommitted OpLoop and Lean work. Optional comment cleanup is not selected. Keep regression tests through the implementation phase; assess duplicates by the failure they catch, not by coverage overlap alone.

## Decisions and evidence

- Give the shared benchmark audio reader its own dependencies, independent of runtime registration and CLI startup. `bench/runtimes.py:437` uses `np` defined only when executing the script as a worker. A direct import followed by `read_clip` on the first sorted `tts16` WAV raised `NameError: name 'np' is not defined`. `oploop/ab.py`, `oploop/steady.py`, and `bench/rates.py` each repair the imported module by assigning `runtimes.np`. Importing that module also installs a process-wide warning filter. Move the reader behind a small audio-only interface; keep listing engines possible without NumPy. Verify 16 sorted `tts16` WAVs, 2,083,040 trimmed samples, SHA-256 `29239d29168113187eff95613dbce546619d8e52aae81068ec26ece6af41cfac` (concatenate each little-endian u64 sample count followed by its float32 array). Check the other NumPy reference in the external runtime WAV adapter before removing the startup import.
- Make benchmark correctness use all measured outputs, not just round one. `oploop/ab.py` compares stripped transcripts for the first round only, whereas `oploop/efficiency.py` validates exact raw strings, clip order and error counts across all rounds. Baseline comparisons and deliberately changed later-round output are needed to distinguish a correctness regression from timing noise. Preserve cleanup-mode support (rows lack CPU timing).
- Preserve the schema boundary between `src/catalog.rs` and `site/catalog.json`: the latter is generated, and the skill freshness check verifies the relationship. Do not implement another catalogue in the website. Preserve public C signatures and call ownership across the bindings. Per-engine isolated Python environments, CPU affinity and GPU device fallback are behavioral contracts, not candidates for removal simply because they are special cases.

## Inference review decisions

- Unify strict GPU-test policy: `src/gpu/mod.rs` currently returns before assertions for one test and interprets any defined flag as required for another. `audio_encoder.rs` requires the value `1`. Keep optional headless tests, explicitly require hardware when requested.
- Validate centered-mel dimensions at load before allocation or divisions by hop. Share the minimum-input contract between Granite and Voxtral, not their distinct padding or log-scale policies.
- Check FlashAttention host and WGSL tile/storage declarations against the Lean geometry without rewriting the GPU kernel. Deliberately mutate one side to validate the check. This does not prove barriers or floating-point equivalence.
- Unify package discovery while preserving ordinary folder precedence and Fermion sidecars. Pin ambiguous layouts before changing how errors are reported.
- Use parsed config and regular checkpoint files for Kokoro classification and reuse the evidence at load. Preserve ordering for valid multiple checkpoints; keep VITS and Kokoro synthesis separate.
- Place task sizing with the CPU team and shared decoder-name mapping with GGUF blocks. Pin mapping results before moving code. Keep architecture-specific weight packing, scalar oracles, and model-specific preprocessing independent.

## Verification so far

- Benchmark input: `bench/clip_audio.py` produced the baseline bytes for every `tts16` sample. Engine listing ran with `python -S`, without NumPy. Both benchmark tools now check all rounds through `oploop/paired_outputs.py`. Appending a space to one saved candidate transcript in round 3 previously reported zero differences. It now rejects both online and offline verdicts, identifies the row and leaves the raw output intact. A two-round, 16-clip A/A passed.
- GPU tests: with `WGPU_BACKEND=vulkan` and a nonexistent `WGPU_ADAPTER_NAME`, the pipeline test previously passed with `TRIT_TEST_REQUIRE_GPU=1`. It now fails with the adapter error, and still exits successfully when the flag is `0`. All 13 GPU tests passed with the flag set to `1` and adapter `4090`. The change is test-only. The separate fused-GELU requirement still applies to its own test.
- Centered mel: the loader rejects zero hop and invalid or overflowing dimensions before constructing the transform. Six synthetic release checks passed in both feature configurations. The loader now caps `n_fft` at 4096; this is a load-time limit, not a global allocation budget. No full Granite or Voxtral Realtime checkpoints were found under the local `models/` directory, so do not claim transcript parity for those families from the fixtures.

- FlashAttention: the verification runner now compares shader and host declarations to the Lean definitions. In-memory changes to the query tile length (272 to 271) and host budget (16128 to 16132) each failed in Lean. Inference code is untouched by this check.
- CPU scheduling: moved the shared row and chunk calculations to `cpu::team`. Their formulas and thresholds are unchanged; audio preprocessing no longer imports transformer layers for task sizing.

## Model selection and qualification

- Package recognition and loading now use the same selection without opening weights during recognition. Ordinary folders with `config.json` still take precedence over GGUF and NeMo; Fermion retains its config sidecar. A duplicate extension supplies no candidate for that extension. Mixed eligible formats remain ambiguous. Four release tests exercise these rules using the actual recognizer and loader.
- Voice loading parses `config.json` once, looks for a top-level `istftnet` object and passes the first regular `.pth` file in lexical order to Kokoro. A `.pth` directory, an unrelated `"istftnet"` string and missing weights have separate regression cases. On the installed Kokoro-82M and MMS English checkpoints, `Good morning.` with seed 17 produced byte-identical WAV files before and after. This is one deterministic clip per voice, not a full voice-quality comparison.
- Eight GGUF adapters share the decoder tensor-name mapper in `gguf::blocks`. Before moving it, the regression test pinned Fun-ASR's layer alias, MOSS's prefix, Qwen's output norm and an unknown tensor through the adapter entry points. Family-specific names stay in each adapter.
- The public API and bindings did not change. The header matches all 34 C exports; all 27 names used by the Python, C# and Node bindings resolve. The generated skill and site catalog and the reference model table passed the CLI freshness check. Keep the separate Rust, CLI and C ABI device-default tests: they exercise a Rust default, absent CLI flags and null C arguments respectively.
- Local release Clippy passed in both feature configurations. The CPU-only suite passed 40 library tests, one CLI test and one doctest. Windows Vulkan with an RTX 4090 required passed 53 library tests, CLI, C ABI and doctest. No Linux or macOS run is implied.

## Final review

GPU-enabled Rust test code cross-checked with `cargo check --release --locked --tests -p trit` for arm64 and x86-64 macOS and arm64 Linux (musl). This was compilation on Windows, not native execution. All 13 RTX 4090 GPU tests passed separately on Vulkan and DX12. DX12 needed the Windows SDK x64 shader compiler DLLs on the process PATH; the earlier ordinary-PATH run was stopped and is not counted. On both backends the final Whisper Tiny CLI transcript for `tts16/short-02.wav` matched the reference text and the archived 0.18.0 CLI. This is a correctness smoke check, not a GPU benchmark.

`bench/hostile.py` completed all 164 reader cases (including 150 mutations of Moonshine Tiny). This checks for process failure and timeouts, not whether every damaged fixture must be rejected. Lean 4.19.0 compiled the models, checked the source geometry and passed all six Rust differential comparisons. With the final dispatch change, the original MMS model and the formerly rejected extra-key config both produced WAV SHA-256 `9442a9bc48157307dcf38165bc750ad35901da998a0931657513557ac798c7b3`; the final Kokoro WAV also matched its baseline.

The row-reduction test in `src/gpu/encoder.rs` passed with a deliberately nonexistent required adapter before the fix. After routing it through the shared hardware check, the same invocation failed with the adapter error; optional mode still passed.

Windows and macOS CI now run the full CPU-only suite instead of filtering on `verification_`. The Linux Lean-vector gate remains separate. Hosted runners do not require a hardware GPU.

The final independent review found one compatibility issue: an MMS config with an additional top-level `istftnet` object was rejected before the VITS loader saw `model_type: vits`. This was reproduced using the installed MMS weights. An explicit VITS declaration now precedes Kokoro structural detection. No test was deleted: the package, frontend, voice, GPU and oracle tests each guard a distinct caller-visible result or failure.

The first four-round `clean` comparison (`structural-clean-064355.json`) matched all 800 transcript pairs and 81 word errors per round. Median paired round ratios were 1.014 CPU, 1.015 p50 and 1.015 p95, but the per-clip median ratio was 1.058 (paired signed-rank p < 0.01); the candidate was slower in the first two rounds and faster in the last two. Do not infer performance parity or a win from these results. Recheck under quiet conditions before deciding.

On the final CPU-only build (`d146a2e194a39edfd97223596154624be8e75c8b586b26903072710d8b0caf8f`), reverse the sides and use six alternating rounds (`structural-reverse-065038.json`, A = final, B = control). On the Windows 7950X3D, medians of the round summaries (control vs final): p50 30.25 vs 30.06 ms, p95 101.63 vs 100.68 ms, process CPU per 200 clips 63.27 vs 63.12 s. The earlier slowdown did not reproduce. The paired signed-rank p was 0.036; retain the structural change, not a speed claim. The smaller text-only panel was not used to qualify timing. All 456 distinct Redux clips matched the control exactly: clean 81, other 172, tech 34 and tts16 6 word errors. No universal latency bound, energy saving or GPU performance improvement is established.

## v0.21.1 release benchmark

Compared the published v0.21.0 Windows x64 DLL with the local v0.21.1 release DLL on a Ryzen 9 7950X3D. Both libraries include GPU support; this run used CPU inference with default threads and ISA. The four alternating rounds used Parakeet Redux and all 456 clips. All 1,824 transcript pairs matched exactly. Each side had 81, 172, 34 and 6 word errors on clean, other, tech and tts16 respectively in every round.

| Median of round measurements | v0.21.0 | v0.21.1 |
|---|---:|---:|
| p50 latency (ms) | 31.90 | 32.58 |
| p95 latency (ms) | 103.09 | 108.17 |
| Process CPU time per 456 clips (s) | 152.70 | 152.76 |

The median per-clip latency ratio was 1.002 (paired signed-rank p = 0.11). The round-by-round p95 ratios ranged from 0.974 to 1.103. The higher observed tail latency is not ruled out by the per-clip test. Ship the correctness changes without claiming a speedup, latency equivalence or a GPU result.

SHA-256 of benchmark inputs: v0.21.0 `ce829a404c118e5907686bc0b714612e15eab8717ff396ad9ec5e51ab73fb48d`; v0.21.1 `5cd30198a75de790fe37fc2e1b5e93fb9c6e531f815990b8e3cf365f8878ffc9`. Local raw measurements: `target/release-check-v0.21.1/final-paired.json`.
