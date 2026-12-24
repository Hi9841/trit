# Same model, different runtime: Trit and the main speech runtimes

This report runs each model on every CPU runtime that supports it, in
English, so the runtime is the only difference. Trit, TDT's own engine, runs
every model. The other runtimes: Photon (Moondream's Kestrel engine) and
Transformers for Parakeet Redux; ONNX Runtime, sherpa-onnx, and Transformers
for Parakeet TDT v3; faster-whisper, whisper.cpp, Transformers, and OpenAI
Whisper for Whisper; Transformers and sherpa-onnx for Moonshine;
Transformers and llama.cpp for S1-mini.

The same page with charts: [engine-comparison.html](engine-comparison.html).
Measured on 2026-12-24 (Trit defaults, commit `d27f56a` on main), 2026-11-27 (other Trit precisions), and 2026-10-21 (other runtimes) on an AMD Ryzen 9 7950X3D (16 cores), 32 GB RAM, and
Windows 11, CPU only. Raw results:
[bench/runtimes-results.jsonl](../bench/runtimes-results.jsonl)
and [bench/cleanup-results.jsonl](../bench/cleanup-results.jsonl).

## 1. Summary

Errors over all 456 English clips (LibriSpeech test-clean and test-other,
developer terms, everyday dictation), Trit's default against each other
runtime's best setting. Lower is better; the lowest is bold.

<!-- summary:start -->
| Model | Trit (default) | Other runtimes (best setting each) | Trit time per clip | Fastest other |
|---|---:|---|---:|---:|
| Parakeet Redux 0.6B, 1.58-bit (TDT's model) | **293** | Transformers, weights expanded 299, Photon (Kestrel, PyTorch) 300 | 18 ms | 162 ms (Photon (Kestrel, PyTorch)) |
| Parakeet TDT 0.6B v3 | **207** | ONNX Runtime 208, Transformers 211, sherpa-onnx 293 | 22 ms | 130 ms (ONNX Runtime) |
| Whisper base.en | **473** | Transformers 479, whisper.cpp 505, faster-whisper (CTranslate2) 531, OpenAI Whisper 555 | 27 ms | 199 ms (whisper.cpp) |
| Whisper tiny | **768** | Transformers 772, faster-whisper (CTranslate2) 791, OpenAI Whisper 800, whisper.cpp 822 | 25 ms | 109 ms (whisper.cpp) |
| Moonshine tiny | **557** | Transformers **557**, sherpa-onnx 635 | 14 ms | 97 ms (sherpa-onnx) |
| Moonshine base | **416** | Transformers **416**, sherpa-onnx 479 | 28 ms | 134 ms (sherpa-onnx) |
| S1-mini (formatted words, 62 cases) | **42** | Transformers fp32 43, llama.cpp f16 GGUF 43, llama.cpp q4_k_m GGUF 44 | 124 ms | 148 ms (llama.cpp q4_k_m GGUF) |
<!-- summary:end -->

1. Trit's default has the fewest errors over all clips, or ties, for every
   model. The check is `bench/wer_rule.py`.
2. Whisper and Moonshine decode with 5 beams by default, by the rules of
   Transformers. Every runtime with beam search ran it with 5 beams too;
   greedy rows of every runtime stay in the tables.
3. Single sets differ by a few errors between runtimes in both directions,
   so no runtime has the fewest errors on every set; the rule is the total.
4. sherpa-onnx runs Moonshine from its own model export and decodes greedy
   only.

## Cleanup model (S1-mini)

Text in, text out: the 56 sentences of the developer-term and dictation sets
as raw lowercase text without punctuation, plus the six examples of the
model card. Every runtime gets the model's exact prompt and greedy
decoding. Formatted WER counts casing and punctuation. All runtimes ran one
after another in one session.

<!-- cleanup:start -->
| Runtime | Precision | Formatted WER | Exact sentences | Median per case |
|---|---|---:|---:|---:|
| **Trit** | auto (int8) | 4.70 % (42 / 894) | 37 / 62 | 124 ms (122–125) |
| **Trit** | int8 | 4.70 % (42 / 894) | 37 / 62 | 129 ms (129–131) |
| llama.cpp | q4_k_m GGUF | 4.92 % (44 / 894) | 38 / 62 | 148 ms |
| **Trit** | f16 | 4.81 % (43 / 894) | 36 / 62 | 243 ms (232–254) |
| llama.cpp | f16 GGUF | 4.81 % (43 / 894) | 36 / 62 | 362 ms |
| **Trit** | f32 | 4.81 % (43 / 894) | 36 / 62 | 401 ms (400–440) |
| Transformers (PyTorch) | fp32 | 4.81 % (43 / 894) | 36 / 62 | 1591 ms |
<!-- cleanup:end -->

## 2. Results by model

Each table lists the runtimes of one model from fastest to slowest. Time and
speed are for LibriSpeech test-clean (200 clips of about 7 s). WER is the word
error rate; lower is better. Memory is the CPU working set of the process
after all 456 clips, including the same Python harness in every process.
Trit is called through its Python binding with `language="en"`.

<!-- results:start -->
### Parakeet Redux 0.6B, 1.58-bit (TDT's model)

| Runtime | Precision | Median per clip | Speed | Clean WER | Other WER | Dev terms WER | Memory after load | Memory after all clips |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Trit** | auto (ternary + f16), CPU | 18 ms (18–19) | 315x | 2.02 % | 4.51 % | 7.19 % | 347 MB | 529 MB |
| **Trit** | f16, CPU | 32 ms (30–49) | 173x | 2.02 % | 4.51 % | 7.19 % | 346 MB | 521 MB |
| **Trit** | int8, CPU | 35 ms (30–46) | 160x | 2.05 % | 4.59 % | 6.98 % | 349 MB | 608 MB |
| **Trit** | f32, CPU | 36 ms (36–53) | 154x | 2.02 % | 4.51 % | 7.19 % | 394 MB | 566 MB |
| Photon (Kestrel, PyTorch) | dense fallback, CPU | 162 ms | 37x | 2.07 % | 4.64 % | 7.19 % | 2,357 MB | 2,960 MB |
| Transformers (PyTorch), weights expanded | fp32, CPU | 331 ms | 19x | 2.05 % | 4.64 % | 7.19 % | 5,390 MB | 5,796 MB |

### Parakeet TDT 0.6B v3

| Runtime | Precision | Median per clip | Speed | Clean WER | Other WER | Dev terms WER | Memory after load | Memory after all clips |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Trit** | auto (int8), CPU | 22 ms (20–25) | 268x | 1.45 % | 3.25 % | 4.23 % | 779 MB | 959 MB |
| **Trit** | int8, CPU | 38 ms (33–46) | 148x | 1.50 % | 3.36 % | 4.23 % | 811 MB | 1,070 MB |
| **Trit** | f16, CPU | 121 ms (106–143) | 48x | 1.50 % | 3.33 % | 4.23 % | 1,346 MB | 1,525 MB |
| ONNX Runtime | int8, CPU | 130 ms | 47x | 1.75 % | 4.59 % | 5.71 % | 774 MB | 1,151 MB |
| **Trit** | f32, CPU | 151 ms (140–250) | 40x | 1.50 % | 3.33 % | 4.23 % | 2,531 MB | 2,711 MB |
| ONNX Runtime | fp32, CPU | 163 ms | 36x | 1.50 % | 3.22 % | 4.23 % | 2,265 MB | 2,820 MB |
| sherpa-onnx | int8, CPU | 194 ms | 31x | 1.67 % | 4.80 % | 6.98 % | 741 MB | 1,110 MB |
| Transformers (PyTorch) | fp32, CPU | 300 ms | 20x | 1.50 % | 3.30 % | 4.23 % | 3,150 MB | 3,750 MB |

### Whisper base.en

| Runtime | Precision | Median per clip | Speed | Clean WER | Other WER | Dev terms WER | Memory after load | Memory after all clips |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Trit** | auto (f16), beam 5, CPU | 27 ms | 225x | 3.24 % | 7.94 % | 6.55 % | 156 MB | 291 MB |
| **Trit** | int8, beam 5, CPU | 67 ms (66–78) | 100x | 3.17 % | 8.07 % | 7.19 % | 158 MB | 260 MB |
| **Trit** | auto (f16), greedy, CPU | 75 ms (73–77) | 90x | 3.47 % | 8.99 % | 6.55 % | 176 MB | 266 MB |
| **Trit** | f16, beam 5, CPU | 105 ms (100–143) | 64x | 3.17 % | 8.18 % | 6.55 % | 205 MB | 295 MB |
| **Trit** | f32, beam 5, CPU | 173 ms (140–182) | 38x | 3.17 % | 8.18 % | 6.55 % | 340 MB | 431 MB |
| whisper.cpp | f16, greedy, CPU | 199 ms | 35x | 3.34 % | 9.12 % | 6.55 % | 265 MB | 364 MB |
| whisper.cpp | f16, beam 5, CPU | 265 ms | 25x | 3.32 % | 8.75 % | 6.13 % | 266 MB | 395 MB |
| faster-whisper (CTranslate2) | int8, greedy, CPU | 306 ms | 23x | 3.69 % | 9.86 % | 6.34 % | 172 MB | 194 MB |
| faster-whisper (CTranslate2) | int8, beam 5, CPU | 313 ms | 22x | 3.62 % | 9.07 % | 6.55 % | 173 MB | 195 MB |
| OpenAI Whisper (PyTorch) | fp32, greedy, CPU | 375 ms | 17x | 3.82 % | 9.52 % | 6.34 % | 946 MB | 1,019 MB |
| Transformers (PyTorch) | fp32, greedy, CPU | 466 ms | 14x | 3.47 % | 8.91 % | 6.55 % | 919 MB | 1,007 MB |
| OpenAI Whisper (PyTorch) | fp32, beam 5, CPU | 548 ms | 11x | 5.21 % | 9.04 % | 7.19 % | 946 MB | 1,118 MB |
| Transformers (PyTorch) | fp32, beam 5, CPU | 900 ms | 7x | 3.17 % | 8.18 % | 6.55 % | 919 MB | 1,227 MB |

### Whisper tiny

| Runtime | Precision | Median per clip | Speed | Clean WER | Other WER | Dev terms WER | Memory after load | Memory after all clips |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Trit** | auto (f16), beam 5, CPU | 25 ms | 270x | 5.89 % | 12.79 % | 8.03 % | 115 MB | 195 MB |
| **Trit** | auto (f16), greedy, CPU | 32 ms (29–50) | 215x | 6.76 % | 14.89 % | 10.15 % | 126 MB | 185 MB |
| **Trit** | int8, beam 5, CPU | 38 ms (32–53) | 176x | 5.84 % | 12.69 % | 7.61 % | 108 MB | 181 MB |
| **Trit** | f16, beam 5, CPU | 57 ms (44–69) | 118x | 5.94 % | 12.79 % | 7.61 % | 137 MB | 208 MB |
| **Trit** | f32, beam 5, CPU | 67 ms (63–98) | 99x | 5.94 % | 12.79 % | 7.61 % | 207 MB | 270 MB |
| whisper.cpp | f16, greedy, CPU | 109 ms | 64x | 7.03 % | 15.07 % | 9.51 % | 185 MB | 256 MB |
| faster-whisper (CTranslate2) | int8, greedy, CPU | 162 ms | 43x | 6.98 % | 15.44 % | 8.46 % | 137 MB | 156 MB |
| whisper.cpp | f16, beam 5, CPU | 169 ms | 39x | 6.29 % | 13.63 % | 8.67 % | 186 MB | 282 MB |
| faster-whisper (CTranslate2) | int8, beam 5, CPU | 204 ms | 34x | 5.99 % | 13.24 % | 8.67 % | 137 MB | 157 MB |
| OpenAI Whisper (PyTorch) | fp32, greedy, CPU | 227 ms | 28x | 7.18 % | 15.12 % | 8.46 % | 747 MB | 850 MB |
| OpenAI Whisper (PyTorch) | fp32, beam 5, CPU | 308 ms | 20x | 6.29 % | 13.21 % | 7.82 % | 749 MB | 921 MB |
| Transformers (PyTorch) | fp32, greedy, CPU | 314 ms | 19x | 6.86 % | 14.89 % | 9.51 % | 780 MB | 870 MB |
| Transformers (PyTorch) | fp32, beam 5, CPU | 632 ms | 10x | 6.04 % | 12.79 % | 7.61 % | 781 MB | 1,031 MB |

### Moonshine tiny

| Runtime | Precision | Median per clip | Speed | Clean WER | Other WER | Dev terms WER | Memory after load | Memory after all clips |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Trit** | auto (f16), beam 5, CPU | 14 ms | 387x | 3.32 % | 9.80 % | 8.46 % | 107 MB | 233 MB |
| **Trit** | auto (f16), greedy, CPU | 14 ms (14–17) | 385x | 4.04 % | 11.17 % | 11.84 % | 112 MB | 178 MB |
| **Trit** | int8, beam 5, CPU | 22 ms (20–35) | 254x | 3.37 % | 10.09 % | 8.03 % | 103 MB | 204 MB |
| **Trit** | f16, beam 5, CPU | 25 ms (18–33) | 223x | 3.32 % | 9.80 % | 8.46 % | 112 MB | 219 MB |
| **Trit** | f32, beam 5, CPU | 31 ms (24–55) | 174x | 3.32 % | 9.80 % | 8.46 % | 167 MB | 272 MB |
| sherpa-onnx | int8, greedy (no beam search), CPU | 97 ms | 63x | 3.67 % | 11.30 % | 9.94 % | 197 MB | 564 MB |
| Transformers (PyTorch) | fp32, greedy, CPU | 174 ms | 34x | 4.04 % | 11.17 % | 11.84 % | 714 MB | 994 MB |
| Transformers (PyTorch) | fp32, beam 5, CPU | 216 ms | 25x | 3.32 % | 9.80 % | 8.46 % | 714 MB | 1,085 MB |

### Moonshine base

| Runtime | Precision | Median per clip | Speed | Clean WER | Other WER | Dev terms WER | Memory after load | Memory after all clips |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Trit** | auto (f16), beam 5, CPU | 28 ms (28–29) | 188x | 2.62 % | 7.21 % | 6.77 % | 163 MB | 359 MB |
| **Trit** | auto (f16), greedy, CPU | 38 ms (35–39) | 138x | 2.82 % | 8.39 % | 6.98 % | 172 MB | 226 MB |
| **Trit** | int8, beam 5, CPU | 42 ms (40–43) | 127x | 2.57 % | 7.13 % | 6.77 % | 136 MB | 223 MB |
| **Trit** | f16, beam 5, CPU | 44 ms (43–49) | 128x | 2.62 % | 7.18 % | 6.77 % | 182 MB | 324 MB |
| **Trit** | f32, beam 5, CPU | 80 ms (70–91) | 72x | 2.62 % | 7.18 % | 6.77 % | 296 MB | 367 MB |
| sherpa-onnx | int8, greedy (no beam search), CPU | 134 ms | 44x | 3.14 % | 8.20 % | 6.77 % | 316 MB | 755 MB |
| Transformers (PyTorch) | fp32, greedy, CPU | 287 ms | 20x | 2.84 % | 8.47 % | 7.40 % | 849 MB | 1,144 MB |
| Transformers (PyTorch) | fp32, beam 5, CPU | 426 ms | 11x | 2.64 % | 7.18 % | 6.77 % | 847 MB | 1,363 MB |
<!-- results:end -->

## 3. How the numbers were measured

- **Clips:** 200 LibriSpeech test-clean and 200 test-other (every 13th and
  14th utterance), 40 sentences with developer terms, and 16 everyday
  dictation sentences spoken by the Windows voices. The method of the sets is
  in [bench/README.md](../bench/README.md).
- **Same input:** every runtime gets the same 16 kHz float arrays. The quiet
  after the last word is cut to 150 ms, as the TDT app does.
- **Same timer:** the model loads first and one warm-up clip runs. Then each
  clip is one call, timed from the call to the returned text. No batching.
- **Same scorer:** the Whisper English normalizer, as the Open ASR Leaderboard
  uses, then word edit distance.
- **Decoding:** English, no timestamps, no VAD, no prompt from earlier
  clips. Greedy, and for Whisper and Moonshine also 5 beams on every runtime
  that has beam search (sherpa-onnx has none for Moonshine).
- **Precision:** each runtime runs the precision it ships or recommends for
  the device: int8 for CTranslate2 on CPU, q5_0 for whisper.cpp turbo, fp16 on
  the GPU. Kestrel has no ternary CPU kernel for Windows, so Photon on the CPU
  runs dense weights, as TDT's old Photon worker did.
- **Threads:** the other CPU runtimes get 16 threads (all physical cores).
  Trit uses its default: 8 threads on the CPU complex with the large L3 cache
  for Parakeet and S1-mini, 16 for Whisper.
- **Memory:** the working set after loading, and after all 456 clips, both
  read after a garbage collection. The second varies by up to about 35 MB
  between runs of the same code.
- **Isolation:** each runtime runs in its own process and its own Python
  environment, one after another. Other programs on the computer were idle
  but not stopped.
- **Rounds:** every runtime ran three times (`--rounds 3`), each round
  starting from a later runtime, so a slow drift of the computer falls on
  all of them. A table gives the median of the three rounds; the time per
  clip also gives the lowest and highest round in brackets. The word errors
  were the same in every round.
- **Trit from Python:** Trit is timed through its Python binding, the same
  path as the other runtimes. The Rust CLI is about 5 % faster.

## 4. What Trit is

| Part | Choice | Where |
|---|---|---|
| Models | Parakeet TDT and CTC (Redux included), Canary, Whisper, Moonshine; S1-mini (Qwen3) for cleanup. The family comes from `model_type` in `config.json` | `src/models/` |
| Weights | Read from `model.safetensors` as published; no conversion step | `src/cpu/tensors.rs` |
| Frontends | NeMo log-mel (Parakeet, Canary), Whisper log-mel, raw audio (Moonshine) | `src/audio/` |
| Ternary kernel | Redux: i8 activations, `vpdpbusd` on AVX-512 VNNI, `vpmaddubsw` on AVX2, scalar | `src/cpu/kernels.rs` |
| Int8 kernel | W8A8 for layers 384 wide or more: VNNI 512, VNNI 256, AVX2, NEON, `sdot`, `smmla`, scalar | `src/cpu/int8.rs` |
| Float kernels | f32 GEMM with FMA register tiles; f16 weights with F16C | `src/cpu/fgemm.rs`, `src/cpu/half.rs` |
| Decoding | Beam 5 for Whisper and Moonshine (Transformers rules, all beams in one batch); greedy for Parakeet and Canary | `src/models/parts/beam.rs` |
| Threads | Own teams of spinning workers: one per physical core of one L3 domain (Parakeet, S1-mini), all physical cores (Whisper) | `src/cpu/team.rs` |
| Dictionary | Trie of token paths with a logit bonus (Parakeet, Canary, Moonshine); a previous-text prompt (Whisper) | `src/models/parakeet/bias.rs` |
| Dependencies | `std`, `parking_lot`, `serde_json`, `miniz_oxide`, `mimalloc`. No inference library | `Cargo.toml` |
| Ways in | `trit` CLI, Rust crate, C ABI, Python, C#, Node and Bun | [reference.md](reference.md) |

## 5. Where Trit is behind

1. **CPU only.** Trit has no GPU path. On a server with a GPU and batches of
   files, a GPU runtime gives more throughput.
2. **Measured on x86-64 Windows.** The fast kernels need AVX2 or AVX-512 on
   x86-64. arm64 runs NEON, and `sdot` and `smmla` when the CPU has them.
   The scalar path gives the same text and is much slower. Only x86-64
   Windows has been measured.
3. **No streaming API.** Each call takes a whole clip. The TDT app cuts long
   recordings at pauses itself.
4. **Whisper encodes a full 30 s window**, so a short clip costs as much as
   a long one.

## 6. Reproduce

From the repository root, after `cargo build --release -p trit-ffi`:

```powershell
uv run --no-project --python 3.12 python bench/runtimes.py all --rounds 3
uv run --no-project --python 3.12 python bench/cleanup_runtimes.py all --rounds 3
python bench/runtimes_report.py
```

`bench/runtimes.py --list` shows every engine; a model name (for example
`whisper-turbo`) runs all runtimes of that model. Details are in
[bench/README.md](../bench/README.md).

## 7. One GGUF file, two engines: Trit and transcribe.cpp

Trit and [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp),
the engine of [Hex](https://github.com/anomalyco/hex), read the very same
GGUF file (`handy-computer/parakeet-*-gguf`), so the model and its
quantization are the same: Q8_0, F16, or F32, as the file stores it.
transcribe.cpp is built as Hex 3.2.0 builds its Windows release
(`-DGGML_NATIVE=OFF`: AVX2, no OpenMP) and called as Hex calls it: a new
session per clip, language `en`, segment timestamps. Trit runs with the
file's stored types (`--precision auto`), at its default (AVX-512) and with
`TRIT_ISA=avx2`, the instruction set of the transcribe.cpp build. Both use 8
threads on the same 8 cores. A time is the median clean clip; the median of
three rounds, with the lowest and highest round. Errors are over the 456
clips; "Same text" counts the clips where Trit wrote what transcribe.cpp
wrote. Run it with `bench/gguf.py`; raw results:
[bench/gguf-results.json](../bench/gguf-results.json).

<!-- gguf:start -->
| Model | Quant | Engine | ISA | Errors | Clean WER | Other WER | Median clean clip | Speed | Working set | Same text |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Parakeet Unified English 0.6B (RNNT) | Q8_0 | Trit | AVX-512 VNNI | 178 | 1.40 % | 2.60 % | 50 ms (50-50) | 121x | 1063 MB | 355 |
| Parakeet Unified English 0.6B (RNNT) | Q8_0 | Trit | AVX2 | 178 | 1.40 % | 2.60 % | 86 ms (86-86) | 69x | 1030 MB | 353 |
| Parakeet Unified English 0.6B (RNNT) | Q8_0 | transcribe.cpp (Hex 3.2.0 build) | AVX2 | 178 | 1.42 % | 2.57 % | 156 ms (156-157) | 38x | 1046 MB |  |
| Parakeet Unified English 0.6B (RNNT) | F16 | Trit | AVX-512 VNNI | 179 | 1.42 % | 2.60 % | 117 ms (114-117) | 52x | 1469 MB | 358 |
| Parakeet Unified English 0.6B (RNNT) | F16 | Trit | AVX2 | 179 | 1.42 % | 2.60 % | 118 ms (118-134) | 45x | 1471 MB | 358 |
| Parakeet Unified English 0.6B (RNNT) | F16 | transcribe.cpp (Hex 3.2.0 build) | AVX2 | 181 | 1.47 % | 2.60 % | 134 ms (133-134) | 45x | 1531 MB |  |
| Parakeet Unified English 0.6B (RNNT) | F32 | Trit | AVX-512 VNNI | 179 | 1.42 % | 2.60 % | 125 ms (124-127) | 48x | 2622 MB | 358 |
| Parakeet Unified English 0.6B (RNNT) | F32 | Trit | AVX2 | 179 | 1.42 % | 2.60 % | 130 ms (128-131) | 46x | 2630 MB | 358 |
| Parakeet Unified English 0.6B (RNNT) | F32 | transcribe.cpp (Hex 3.2.0 build) | AVX2 | 181 | 1.47 % | 2.60 % | 147 ms (147-148) | 41x | 2420 MB |  |
| Parakeet TDT 0.6B v2 | Q8_0 | Trit | AVX-512 VNNI | 186 | 1.47 % | 2.57 % | 47 ms (47-47) | 128x | 1022 MB | 440 |
| Parakeet TDT 0.6B v2 | Q8_0 | Trit | AVX2 | 185 | 1.47 % | 2.54 % | 83 ms (82-83) | 72x | 1025 MB | 439 |
| Parakeet TDT 0.6B v2 | Q8_0 | transcribe.cpp (Hex 3.2.0 build) | AVX2 | 186 | 1.47 % | 2.57 % | 154 ms (154-155) | 39x | 1045 MB |  |
| Parakeet TDT 0.6B v2 | F16 | Trit | AVX-512 VNNI | 187 | 1.47 % | 2.57 % | 112 ms (112-112) | 54x | 1480 MB | 443 |
| Parakeet TDT 0.6B v2 | F16 | Trit | AVX2 | 187 | 1.47 % | 2.57 % | 115 ms (114-116) | 53x | 1455 MB | 443 |
| Parakeet TDT 0.6B v2 | F16 | transcribe.cpp (Hex 3.2.0 build) | AVX2 | 186 | 1.45 % | 2.57 % | 131 ms (131-131) | 46x | 1529 MB |  |
| Parakeet TDT 0.6B v2 | F32 | Trit | AVX-512 VNNI | 187 | 1.47 % | 2.57 % | 122 ms (122-129) | 47x | 2619 MB | 444 |
| Parakeet TDT 0.6B v2 | F32 | Trit | AVX2 | 187 | 1.47 % | 2.57 % | 127 ms (126-128) | 48x | 2622 MB | 444 |
| Parakeet TDT 0.6B v2 | F32 | transcribe.cpp (Hex 3.2.0 build) | AVX2 | 186 | 1.45 % | 2.57 % | 145 ms (145-146) | 41x | 2418 MB |  |
| Parakeet TDT 0.6B v3 | Q8_0 | Trit | AVX-512 VNNI | 212 | 1.55 % | 3.30 % | 49 ms (49-49) | 123x | 1029 MB | 434 |
| Parakeet TDT 0.6B v3 | Q8_0 | Trit | AVX2 | 212 | 1.55 % | 3.30 % | 85 ms (84-85) | 70x | 1021 MB | 433 |
| Parakeet TDT 0.6B v3 | Q8_0 | transcribe.cpp (Hex 3.2.0 build) | AVX2 | 209 | 1.52 % | 3.25 % | 156 ms (156-157) | 38x | 1090 MB |  |
| Parakeet TDT 0.6B v3 | F16 | Trit | AVX-512 VNNI | 213 | 1.52 % | 3.33 % | 112 ms (112-113) | 54x | 1466 MB | 442 |
| Parakeet TDT 0.6B v3 | F16 | Trit | AVX2 | 213 | 1.52 % | 3.33 % | 116 ms (116-116) | 52x | 1499 MB | 442 |
| Parakeet TDT 0.6B v3 | F16 | transcribe.cpp (Hex 3.2.0 build) | AVX2 | 211 | 1.52 % | 3.28 % | 133 ms (133-134) | 45x | 1583 MB |  |
| Parakeet TDT 0.6B v3 | F32 | Trit | AVX-512 VNNI | 213 | 1.52 % | 3.33 % | 127 ms (124-132) | 47x | 2663 MB | 441 |
| Parakeet TDT 0.6B v3 | F32 | Trit | AVX2 | 213 | 1.52 % | 3.33 % | 127 ms (127-128) | 48x | 2650 MB | 441 |
| Parakeet TDT 0.6B v3 | F32 | transcribe.cpp (Hex 3.2.0 build) | AVX2 | 211 | 1.52 % | 3.28 % | 147 ms (147-147) | 41x | 2489 MB |  |
| Parakeet Ultra 0.6B | Q8_0 | Trit | AVX-512 VNNI | 205 | 1.50 % | 3.15 % | 49 ms (49-49) | 123x | 1040 MB | 446 |
| Parakeet Ultra 0.6B | Q8_0 | Trit | AVX2 | 203 | 1.45 % | 3.15 % | 85 ms (85-85) | 70x | 1032 MB | 448 |
| Parakeet Ultra 0.6B | Q8_0 | transcribe.cpp (Hex 3.2.0 build) | AVX2 | 201 | 1.45 % | 3.09 % | 156 ms (155-157) | 38x | 1090 MB |  |
| Parakeet Ultra 0.6B | F16 | Trit | AVX-512 VNNI | 203 | 1.52 % | 3.09 % | 112 ms (112-113) | 54x | 1490 MB | 454 |
| Parakeet Ultra 0.6B | F16 | Trit | AVX2 | 203 | 1.52 % | 3.09 % | 116 ms (116-117) | 52x | 1481 MB | 454 |
| Parakeet Ultra 0.6B | F16 | transcribe.cpp (Hex 3.2.0 build) | AVX2 | 201 | 1.52 % | 3.04 % | 132 ms (132-133) | 45x | 1584 MB |  |
| Parakeet Ultra 0.6B | F32 | Trit | AVX-512 VNNI | 203 | 1.52 % | 3.09 % | 124 ms (124-124) | 49x | 2645 MB | 454 |
| Parakeet Ultra 0.6B | F32 | Trit | AVX2 | 203 | 1.52 % | 3.09 % | 127 ms (127-127) | 48x | 2647 MB | 454 |
| Parakeet Ultra 0.6B | F32 | transcribe.cpp (Hex 3.2.0 build) | AVX2 | 201 | 1.52 % | 3.04 % | 146 ms (146-146) | 41x | 2491 MB |  |
<!-- gguf:end -->
