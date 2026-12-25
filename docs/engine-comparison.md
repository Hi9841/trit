# Trit v0.30.0 Engine Comparison

Measured on **Trit v0.30.0** (commit `b65a676`) on 2026-12-25 against 12 competing speech-to-text engines across 6 models on Windows 11 x64 (AMD Ryzen 9 7950X3D, NVIDIA GeForce RTX 4090, driver 621.01).

All 51 benchmark sessions passed Trit's first/last control check (within 3%). Every engine and model cell is listed, including `unsupported`, `failed`, and `not measured` entries with reasons and sources.

- **Methodology:** [docs/benchmark-methodology.md](benchmark-methodology.md)
- **Lock file:** [bench/benchmark.lock.json](../bench/benchmark.lock.json)
- **Raw JSON:** [bench/arena-report.json](../bench/arena-report.json)
- **Apple Silicon (M5 Pro Metal + CPU):** pending separate macOS run.

---
Trit b65a676afcd37a8adee5a0d10e946648a1e96d4a, lock 2182f8de9040, 2026-12-25, AMD Ryzen 9 7950X3D 16-Core Processor, NVIDIA GeForce RTX 4090
**32 faults: a draft, not to be published**
- F3: onnx-asr, parakeet-unified, cpu, clips: asked for 16 threads, 31 worked
- F3: onnx-asr, parakeet-unified, cpu, clips: asked for 16 threads, 31 worked
- F3: onnx-asr, parakeet-unified, cpu, clips: asked for 16 threads, 31 worked
- F3: sherpa-onnx, parakeet-unified, cpu, clips: asked for 16 threads, 41 worked
- F3: sherpa-onnx, parakeet-unified, cpu, clips: asked for 16 threads, 41 worked
- F3: sherpa-onnx, parakeet-unified, cpu, clips: asked for 16 threads, 37 worked
- F3: sherpa-onnx, cohere-nano, cpu, clips: asked for 16 threads, 31 worked
- F3: sherpa-onnx, cohere-nano, cpu, clips: asked for 16 threads, 31 worked
- F3: sherpa-onnx, cohere-nano, cpu, clips: asked for 16 threads, 31 worked
- F3: sherpa-onnx, moonshine-base, cpu, clips: asked for 16 threads, 61 worked
- F3: sherpa-onnx, moonshine-base, cpu, clips: asked for 16 threads, 61 worked
- F3: sherpa-onnx, moonshine-base, cpu, clips: asked for 16 threads, 61 worked
- F3: sherpa-onnx, whisper-turbo, cpu, clips: asked for 16 threads, 31 worked
- F3: sherpa-onnx, whisper-turbo, cpu, clips: asked for 16 threads, 31 worked
- F3: sherpa-onnx, whisper-turbo, cpu, clips: asked for 16 threads, 31 worked
- F3: onnx-asr, whisper-turbo, cpu, clips: asked for 16 threads, 31 worked
- F3: onnx-asr, whisper-turbo, cpu, clips: asked for 16 threads, 31 worked
- F3: onnx-asr, whisper-turbo, cpu, clips: asked for 16 threads, 31 worked
- F3: onnx-asr, parakeet-v3, cpu, clips: asked for 16 threads, 31 worked
- F3: onnx-asr, parakeet-v3, cpu, clips: asked for 16 threads, 31 worked
- F3: onnx-asr, parakeet-v3, cpu, clips: asked for 16 threads, 31 worked
- F3: sherpa-onnx, parakeet-v3, cpu, clips: asked for 16 threads, 46 worked
- F3: sherpa-onnx, parakeet-v3, cpu, clips: asked for 16 threads, 46 worked
- F3: sherpa-onnx, parakeet-v3, cpu, clips: asked for 16 threads, 46 worked
- F3: sherpa-onnx, cohere-2b, cpu, clips: asked for 16 threads, 31 worked
- F3: sherpa-onnx, cohere-2b, cpu, clips: asked for 16 threads, 31 worked
- F3: sherpa-onnx, cohere-2b, cpu, clips: asked for 16 threads, 31 worked
- F6: transcribe.cpp, whisper-turbo, cpu: no load with a cold and a warm file cache
- F6: audio.cpp, whisper-turbo, cpu: no load with a cold and a warm file cache
- F6: sherpa-onnx, whisper-turbo, cpu: no load with a cold and a warm file cache
- F6: onnx-asr, whisper-turbo, cpu: no load with a cold and a warm file cache
- F6: wavo, whisper-turbo, cpu: no load with a cold and a warm file cache

### Cohere Transcribe 2.0 (2B), CPU, 16 threads, greedy: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 2.124 (2.114 to 2.143) | 63.7 | 87 | 201 | 15.05 | 16.0 | 16 | 0.213 | 0.102 | 326 (314) | 2287 (2287) |
| 2 | sherpa-onnx 2.0.4 | sherpa-2b, int8 | 7.056 (6.955 to 7.162) | 19.2 | 289 | 689 | 56.67 | 18.0 | 31 | 0.354 | 0.318 | 2582 (2576) | 102 (24) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 9.043 (8.921 to 9.205) | 15.0 | 360 | 1033 | 57.13 | 14.2 | 14 | 0.558 | 0.374 | 915 (70) | 2260 (2260) |
| 4 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 9.670 (9.445 to 10.040) unstable | 14.0 | 331 | 910 | 68.50 | 16.0 | 16 | 0.496 | 0.548 | 2597 (2581) | 2177 (2177) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 24.412 (24.051 to 24.879) | 5.5 | 1084 | 2107 | 172.85 | 16.0 | 16 | 1.419 | 1.169 | 14444 (14421) | 153 (153) |
| 6 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 40.090 (39.984 to 40.299) | 3.4 | 1893 | 2814 | 93.14 | 5.3 | 5 | 1.969 | 1.996 | 2365 (2312) | 8 (8) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | |

### Cohere Transcribe 2.0 (2B), CPU, 16 threads, greedy: folder  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | sherpa-onnx 2.0.4 | sherpa-2b, int8 | 10.689 (10.689 to 10.689) | 18.8 | 58.01 | 18.2 | 31 | 0.371 | 0.315 | 2859 (2837) | 128 (25) |
| 2 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 11.071 (11.071 to 11.071) | 18.1 | 49.85 | 15.1 | 15 | 0.556 | 0.378 | 1681 (687) | 2260 (2260) |
| 3 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 29.915 (29.915 to 29.915) | 6.7 | 142.59 | 16.0 | 16 | 1.294 | 1.166 | 19230 (15414) | 153 (153) |
| 4 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 37.778 (37.778 to 37.778) | 5.3 | 176.66 | 15.7 | 16 | 0.491 | 0.462 | 7997 (7888) | 2177 (2177) |
| | trit | not measured: no batch mode on CPU | | | | | | | | | |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | |
| | wavo | not measured: no batch mode on CPU | | | | | | | | | |

### Cohere Transcribe 2.0 (2B), CPU, 16 threads, greedy: long  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 5.102 (5.102 to 5.102) | 71.8 | 13.26 | 15.9 | 16 | 0.717 | 0.107 | 766 (679) | 2287 (2287) |
| 2 | sherpa-onnx 2.0.4 | sherpa-2b, int8 | 21.060 (21.060 to 21.060) | 17.4 | 66.28 | 19.2 | 31 | 0.371 | 0.315 | 2903 (2860) | 128 (26) |
| 3 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 22.485 (22.485 to 22.485) | 16.3 | 58.83 | 16.0 | 16 | 1.294 | 1.166 | 19230 (15068) | 153 (153) |
| 3 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 22.488 (22.488 to 22.488) | 16.3 | 58.83 | 16.0 | 16 | 0.491 | 0.462 | 8466 (8225) | 2177 (2177) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 22.999 (22.999 to 22.999) | 15.9 | 54.50 | 14.5 | 14 | 0.556 | 0.378 | 1684 (682) | 2260 (2260) |
| 6 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 52.610 (52.610 to 52.610) | 7.0 | 57.00 | 6.6 | 7 | 2.025 | 2.042 | 2405 (2310) | 8 (8) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | |

### Cohere Transcribe 2.0 (2B), CPU, 16 threads, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.036 (0.026 to 0.046) unstable | 0.708 | 144 (144) | 2287 (2287) |
| 2 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.303 (0.294 to 0.311) unstable | 2.027 | 2332 (2305) | 9 (9) |
| 2 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.303 (0.232 to 0.374) unstable | 0.549 | 779 (52) | 2260 (2260) |
| 4 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 1.156 (1.024 to 1.288) unstable | 0.667 | 2316 (2314) | 2177 (2177) |
| 5 | sherpa-onnx 2.0.4 | sherpa-2b, int8 | 7.786 (7.631 to 7.941) | 0.377 | 2360 (2360) | 113 (23) |
| 6 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 9.008 (8.718 to 9.298) unstable | 1.283 | 14260 (14240) | 153 (153) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | |

### Cohere Transcribe 2.0 (2B), CPU, 16 threads, greedy: start cold (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.045 (0.045 to 0.045) | 0.213 | 146 (146) | 2287 (2287) |
| 2 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.850 (0.850 to 0.850) | 0.558 | 778 (49) | 2260 (2260) |
| 3 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 1.111 (1.111 to 1.111) | 1.969 | 2334 (2316) | 8 (8) |
| 4 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 2.379 (2.379 to 2.379) | 0.496 | 2316 (2314) | 2177 (2177) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 8.382 (8.382 to 8.382) | 1.419 | 14206 (14199) | 153 (153) |
| 5 | sherpa-onnx 2.0.4 | sherpa-2b, int8 | 8.401 (8.401 to 8.401) | 0.354 | 2361 (2361) | 102 (23) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | |

### Cohere Transcribe 2.0 (2B), CPU, 4 threads, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.038 (0.038 to 0.038) | 0.713 | 110 (110) | 2287 (2287) |
| 2 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.233 (0.233 to 0.233) | 1.048 | 777 (50) | 2260 (2260) |
| 3 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 0.827 (0.827 to 0.827) | 1.213 | 2310 (2308) | 2177 (2177) |
| 4 | sherpa-onnx 2.0.4 | sherpa-2b, int8 | 7.409 (7.409 to 7.409) | 0.335 | 2354 (2354) | 116 (23) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 7.811 (7.811 to 7.811) | 1.745 | 13782 (13773) | 153 (153) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | |

### Cohere Transcribe 2.0 (2B), CPU, 4 threads, greedy: threads  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 2.022 (2.018 to 2.040) | 26.1 | 185 | 550 | 9.17 | 4.0 | 4 | 0.713 | 0.241 | 202 (199) | 2287 (2287) |
| 2 | sherpa-onnx 2.0.4 | sherpa-2b, int8 | 2.787 (2.779 to 3.409) unstable | 18.9 | 259 | 745 | 13.72 | 4.3 | 7 | 0.335 | 0.333 | 2564 (2564) | 116 (24) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 7.632 (7.527 to 7.889) | 6.9 | 721 | 2097 | 33.63 | 3.9 | 4 | 1.048 | 0.795 | 863 (64) | 2260 (2260) |
| 4 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 8.156 (8.149 to 8.172) | 6.5 | 680 | 2049 | 37.12 | 4.0 | 4 | 1.213 | 1.017 | 2504 (2497) | 2177 (2177) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 12.952 (12.894 to 12.976) | 4.1 | 1205 | 3221 | 58.89 | 4.0 | 4 | 1.745 | 1.569 | 13883 (13861) | 153 (153) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | | | | | | | | |

### Cohere Transcribe 2.0 (2B), CPU, 16 threads, greedy: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 21.569 (21.569 to 21.569) | 63.0 | 90 | 236 | 1.69 | 15.13 | 15.9 | 16 | 0.700 | 0.102 | 487 (366) | 2287 (2287) |
| 2 | sherpa-onnx 2.0.4 | sherpa-2b, int8 | 71.688 (71.688 to 71.688) | 19.0 | 277 | 854 | 1.77 | 57.32 | 18.1 | 31 | 0.383 | 0.313 | 2960 (2865) | 113 (28) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 86.438 (86.438 to 86.438) | 15.7 | 331 | 1041 | 1.69 | 54.15 | 14.2 | 14 | 0.543 | 0.371 | 1070 (79) | 2260 (2260) |
| 4 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 96.618 (96.618 to 96.618) | 14.1 | 418 | 1057 | 1.69 | 68.20 | 16.0 | 16 | 0.842 | 0.684 | 2846 (2730) | 2177 (2177) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 237.274 (237.274 to 237.274) | 5.7 | 986 | 2327 | 1.69 | 167.40 | 16.0 | 16 | 1.272 | 1.097 | 14814 (14702) | 153 (153) |
| 6 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 395.474 (395.474 to 395.474) | 3.4 | 1818 | 3117 | 1.69 | 91.62 | 5.2 | 5 | 2.030 | 2.024 | 2377 (2333) | 9 (9) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | |

### Cohere Transcribe 2.0 (2B), GPU, greedy: callers , 4 callers (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.604 (0.604 to 0.604) | 332.3 | 62 | 122 | 0.37 | 1.8 | 7 | 47 | 0.032 | 0.021 | 4395 (4278) | 15 (15) | 3820 (3820) | 80 (80) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 1.326 (1.326 to 1.326) | 151.5 | 180 | 248 | 1.40 | 2.2 | 2 | 98 | 0.149 | 0.077 | 12111 (12065) | 2275 (2275) | 10378 (10378) | 78 (78) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 2.745 (2.745 to 2.745) | 73.2 | 295 | 586 | 1.68 | 1.8 | 2 | 109 | 0.185 | 0.202 | 13545 (10455) | 98 (98) | 9913 (9563) | 78 (78) |
| 4 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 3.380 (3.380 to 3.380) | 59.4 | 345 | 633 | 1.17 | 1.0 | 1 | 147 | 0.131 | 0.251 | 2668 (2594) | 30 (30) | 2424 (2424) | 29 (29) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 9.550 (9.550 to 9.550) | 21.0 | 949 | 2028 | 13.41 | 4.2 | 12 | 189 | 0.937 | 0.418 | 8102 (8013) | 178 (178) | 5180 (5180) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |
| | sherpa-onnx | failed: 12 of 12 words of the test clip are wrong | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | | | |

### Cohere Transcribe 2.0 (2B), GPU, greedy: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.399 (0.398 to 0.404) | 339.7 | 17 | 33 | 0.33 | 1.9 | 8 | 40 | 0.030 | 0.021 | 3581 (3570) | 15 (15) | 3350 (3350) | 78 (78) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 1.232 (1.232 to 1.241) | 109.9 | 56 | 108 | 0.58 | 1.0 | 1 | 83 | 0.150 | 0.076 | 4217 (4181) | 2276 (2276) | 2960 (2960) | 78 (78) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 1.856 (1.853 to 1.857) | 72.9 | 81 | 153 | 0.89 | 1.1 | 1 | 97 | 0.187 | 0.092 | 4316 (3532) | 98 (98) | 2812 (2680) | 78 (78) |
| 4 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 2.215 (2.114 to 2.353) unstable | 61.1 | 107 | 170 | 0.81 | 0.9 | 1 | 121 | 0.130 | 0.255 | 2619 (2543) | 31 (31) | 2422 (2422) | 25 (25) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 8.863 (8.841 to 8.968) | 15.3 | 368 | 780 | 29.84 | 7.6 | 16 | 184 | 0.805 | 0.448 | 7937 (7936) | 178 (178) | 5028 (5028) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |
| | sherpa-onnx | failed: 12 of 12 words of the test clip are wrong | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | | | |

### Cohere Transcribe 2.0 (2B), GPU, greedy: files 48000 (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.308 (0.308 to 0.308) | 296.5 | 19 | 75 | 0.23 | 1.1 | 1 | 43 | 0.030 | 0.021 | 4264 (4264) | 15 (15) | 3828 (3828) | 80 (80) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 0.897 (0.897 to 0.897) | 101.8 | 66 | 140 | 0.59 | 1.0 | 1 | 85 | 0.154 | 0.084 | 4160 (4151) | 2274 (2274) | 2904 (2904) | 78 (78) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 1.163 (1.163 to 1.163) | 78.5 | 84 | 206 | 0.82 | 1.1 | 1 | 90 | 0.193 | 0.091 | 4201 (3491) | 98 (98) | 2816 (2664) | 78 (78) |
| 4 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 1.382 (1.382 to 1.382) | 66.1 | 113 | 196 | 0.89 | 1.0 | 1 | 113 | 0.129 | 0.330 | 2558 (2553) | 31 (31) | 2417 (2417) | 27 (27) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 5.444 (5.444 to 5.444) | 16.8 | 391 | 1019 | 26.60 | 7.4 | 16 | 164 | 0.991 | 0.443 | 7881 (7878) | 178 (178) | 4973 (4973) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |
| | sherpa-onnx | failed: 12 of 12 words of the test clip are wrong | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | | | |

### Cohere Transcribe 2.0 (2B), GPU, greedy: folder  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.619 (0.619 to 0.619) | 324.5 | 0.39 | 2.1 | 8 | 45 | 0.030 | 0.021 | 4299 (4289) | 15 (15) | 3852 (3852) | 80 (80) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 1.216 (1.216 to 1.216) | 165.2 | 0.23 | 0.6 | 1 | 107 | 0.154 | 0.084 | 9778 (9718) | 2277 (2277) | 8458 (8458) | 78 (78) |
| 3 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 1.759 (1.759 to 1.759) | 114.2 | 1.87 | 3.6 | 16 | 78 | 0.991 | 0.443 | 10064 (10034) | 178 (178) | 6935 (6935) | 88 (88) |
| 4 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 1.919 (1.919 to 1.919) | 104.7 | 0.59 | 1.0 | 1 | 66 | 0.193 | 0.091 | 4938 (4080) | 98 (98) | 3452 (3314) | 78 (78) |
| 5 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 3.376 (3.376 to 3.376) | 59.5 | 1.02 | 1.0 | 1 | 129 | 0.129 | 0.330 | 2587 (2579) | 43 (43) | 2417 (2417) | 27 (27) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | |
| | sherpa-onnx | failed: 12 of 12 words of the test clip are wrong | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | |

### Cohere Transcribe 2.0 (2B), GPU, greedy: long  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.739 (0.739 to 0.739) | 495.5 | 0.13 | 1.1 | 8 | 33 | 0.030 | 0.021 | 4322 (4192) | 15 (15) | 3866 (3866) | 80 (80) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 1.743 (1.743 to 1.743) | 210.0 | 0.29 | 1.0 | 1 | 58 | 0.154 | 0.084 | 10215 (9949) | 2277 (2277) | 8750 (8584) | 78 (78) |
| 3 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 2.098 (2.098 to 2.098) | 174.5 | 1.05 | 3.1 | 3 | 43 | 0.991 | 0.443 | 10368 (10311) | 179 (179) | 6937 (6937) | 88 (88) |
| 4 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 2.620 (2.620 to 2.620) | 139.7 | 0.28 | 0.6 | 1 | 64 | 0.129 | 0.330 | 2953 (2844) | 43 (43) | 2688 (2688) | 29 (29) |
| 5 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 3.129 (3.129 to 3.129) | 117.0 | 0.55 | 1.1 | 1 | 68 | 0.193 | 0.091 | 5024 (4179) | 98 (98) | 3548 (3306) | 78 (78) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | |
| | sherpa-onnx | failed: 12 of 12 words of the test clip are wrong | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | |

### Cohere Transcribe 2.0 (2B), GPU, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.508 (0.474 to 0.542) unstable | 0.029 | 3509 (3394) | 15 (15) | 3238 (3238) | 78 (78) |
| 2 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.572 (0.551 to 0.593) unstable | 0.130 | 2621 (2621) | 31 (31) | 2283 (2283) | 22 (22) |
| 3 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 0.926 (0.903 to 0.950) unstable | 0.152 | 3721 (3721) | 2274 (2274) | 2650 (2650) | 78 (78) |
| 4 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 1.537 (1.516 to 1.558) | 0.191 | 4174 (3484) | 98 (98) | 2700 (2664) | 78 (78) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 6.748 (6.196 to 7.300) unstable | 0.927 | 7840 (7840) | 177 (177) | 4824 (4824) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |
| | sherpa-onnx | failed: 12 of 12 words of the test clip are wrong | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | |

### Cohere Transcribe 2.0 (2B), GPU, greedy: start cold (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.852 (0.852 to 0.852) | 0.030 | 3460 (3460) | 15 (15) | 3302 (3302) | 78 (78) |
| 2 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 1.256 (1.256 to 1.256) | 0.130 | 2618 (2618) | 31 (31) | 2281 (2281) | 18 (18) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 1.815 (1.815 to 1.815) | 0.187 | 4173 (3483) | 98 (98) | 2700 (2664) | 78 (78) |
| 4 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 2.369 (2.369 to 2.369) | 0.150 | 3722 (3722) | 2274 (2274) | 2650 (2650) | 78 (78) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 7.567 (7.567 to 7.567) | 0.805 | 7836 (7836) | 177 (177) | 4824 (4824) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |
| | sherpa-onnx | failed: 12 of 12 words of the test clip are wrong | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | |

### Cohere Transcribe 2.0 (2B), GPU, greedy: start , 4 callers (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.516 (0.516 to 0.516) | 0.131 | 2668 (2666) | 30 (30) | 2283 (2283) | 22 (22) |
| 2 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 0.535 (0.535 to 0.535) | 0.032 | 3458 (3458) | 15 (15) | 3302 (3302) | 78 (78) |
| 3 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 0.914 (0.914 to 0.914) | 0.149 | 3721 (3721) | 2274 (2274) | 2650 (2650) | 78 (78) |
| 4 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 5.221 (5.221 to 5.221) | 0.185 | 10935 (10245) | 98 (98) | 9434 (9398) | 78 (78) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 7.048 (7.048 to 7.048) | 0.937 | 7811 (7811) | 177 (177) | 4824 (4824) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |
| | sherpa-onnx | failed: 12 of 12 words of the test clip are wrong | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | |

### Cohere Transcribe 2.0 (2B), GPU, greedy: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 9.046 (9.046 to 9.046) | 342.1 | 17 | 40 | 1.91 | 0.32 | 1.8 | 8 | 43 | 0.028 | 0.021 | 4400 (4196) | 15 (15) | 3756 (3756) | 80 (80) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-q8_0.gguf, Q8_0 | 22.457 (22.457 to 22.457) | 137.8 | 41 | 99 | 1.91 | 0.44 | 1.0 | 1 | 77 | 0.150 | 0.085 | 4621 (4403) | 2276 (2276) | 3172 (3172) | 78 (78) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 41.964 (41.964 to 41.964) | 73.7 | 79 | 179 | 1.91 | 0.82 | 1.0 | 1 | 96 | 0.188 | 0.091 | 4519 (3513) | 98 (98) | 2896 (2690) | 78 (78) |
| 4 | wavo 0.10.0 | cohere-transcribe-2.0-Q8_0.gguf, Q8_0 | 48.457 (48.457 to 48.457) | 63.9 | 102 | 169 | 1.91 | 0.68 | 0.7 | 1 | 120 | 0.132 | 0.253 | 2942 (2938) | 43 (43) | 2715 (2715) | 29 (29) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 198.852 (198.852 to 198.852) | 15.6 | 368 | 923 | 1.89 | 29.66 | 7.7 | 16 | 179 | 0.863 | 0.451 | 8901 (8674) | 178 (178) | 5838 (5838) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | | |
| | sherpa-onnx | failed: 12 of 12 words of the test clip are wrong | | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | | | | |

### Cohere Transcribe 2.0 Nano, CPU, 16 threads, greedy: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.583 (0.582 to 0.588) | 232.1 | 25 | 52 | 4.11 | 15.9 | 16 | 0.035 | 0.033 | 242 (201) | 477 (477) |
| 2 | sherpa-onnx 2.0.4 | sherpa-nano-sak, int8 on the CPU, f32 on the GPU | 2.937 (2.892 to 3.009) | 46.1 | 127 | 278 | 27.89 | 21.3 | 31 | 0.150 | 0.126 | 840 (827) | 80 (20) |
| 3 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 3.214 (3.197 to 3.230) | 42.1 | 120 | 319 | 22.81 | 16.0 | 16 | 0.204 | 0.170 | 846 (828) | 470 (470) |
| 4 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 3.362 (3.327 to 3.455) | 40.3 | 142 | 325 | 18.22 | 12.4 | 12 | 0.211 | 0.163 | 894 (49) | 520 (520) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 9.804 (9.802 to 9.944) | 13.8 | 420 | 894 | 69.41 | 16.0 | 16 | 0.561 | 0.477 | 3831 (3800) | 153 (153) |
| 6 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 18.689 (18.609 to 18.835) | 7.2 | 864 | 1342 | 32.71 | 4.0 | 4 | 0.929 | 0.922 | 527 (494) | 9 (9) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | |

### Cohere Transcribe 2.0 Nano, CPU, 16 threads, greedy: folder  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 3.722 (3.722 to 3.722) | 54.0 | 16.36 | 14.7 | 15 | 0.220 | 0.175 | 1356 (363) | 520 (520) |
| 2 | sherpa-onnx 2.0.4 | sherpa-nano-sak, int8 on the CPU, f32 on the GPU | 4.408 (4.408 to 4.408) | 45.6 | 28.28 | 21.5 | 31 | 0.126 | 0.126 | 1116 (1093) | 30 (21) |
| 3 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 9.130 (9.130 to 9.130) | 22.0 | 43.60 | 16.0 | 16 | 0.559 | 0.470 | 8575 (8517) | 153 (153) |
| 4 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 12.785 (12.785 to 12.785) | 15.7 | 57.72 | 15.1 | 16 | 0.179 | 0.163 | 5738 (5628) | 470 (470) |
| | trit | not measured: no batch mode on CPU | | | | | | | | | |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | |
| | wavo | not measured: no batch mode on CPU | | | | | | | | | |

### Cohere Transcribe 2.0 Nano, CPU, 16 threads, greedy: long  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 1.309 (1.309 to 1.309) | 279.6 | 3.36 | 15.7 | 16 | 0.159 | 0.033 | 716 (552) | 478 (478) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 7.728 (7.728 to 7.728) | 47.4 | 20.18 | 15.9 | 16 | 0.179 | 0.163 | 6296 (5939) | 470 (470) |
| 3 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 7.990 (7.990 to 7.990) | 45.8 | 20.89 | 16.0 | 16 | 0.559 | 0.470 | 8612 (8524) | 153 (153) |
| 4 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 8.602 (8.602 to 8.602) | 42.6 | 19.07 | 13.5 | 14 | 0.220 | 0.175 | 1357 (362) | 520 (520) |
| 5 | sherpa-onnx 2.0.4 | sherpa-nano-sak, int8 on the CPU, f32 on the GPU | 9.049 (9.049 to 9.049) | 40.5 | 32.79 | 22.1 | 31 | 0.126 | 0.126 | 1156 (1105) | 30 (23) |
| 6 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 24.566 (24.566 to 24.566) | 14.9 | 21.25 | 5.3 | 5 | 0.939 | 0.924 | 571 (495) | 8 (8) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | |

### Cohere Transcribe 2.0 Nano, CPU, 16 threads, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.022 (0.020 to 0.023) unstable | 0.170 | 109 (109) | 477 (477) |
| 2 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.108 (0.103 to 0.113) unstable | 0.932 | 504 (487) | 9 (9) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.139 (0.138 to 0.139) | 0.218 | 764 (36) | 520 (520) |
| 4 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 0.212 (0.210 to 0.214) | 0.191 | 585 (584) | 470 (470) |
| 5 | sherpa-onnx 2.0.4 | sherpa-nano-sak, int8 on the CPU, f32 on the GPU | 1.544 (1.542 to 1.545) | 0.132 | 623 (623) | 39 (18) |
| 6 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 4.457 (4.442 to 4.473) | 0.556 | 3665 (3665) | 153 (153) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | |

### Cohere Transcribe 2.0 Nano, CPU, 16 threads, greedy: start cold (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.261 (0.261 to 0.261) | 0.035 | 105 (105) | 476 (476) |
| 2 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.272 (0.272 to 0.272) | 0.211 | 764 (37) | 520 (520) |
| 3 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.323 (0.323 to 0.323) | 0.929 | 501 (487) | 9 (9) |
| 4 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 0.708 (0.708 to 0.708) | 0.204 | 585 (584) | 470 (470) |
| 5 | sherpa-onnx 2.0.4 | sherpa-nano-sak, int8 on the CPU, f32 on the GPU | 1.927 (1.927 to 1.927) | 0.150 | 622 (622) | 80 (18) |
| 6 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 4.433 (4.433 to 4.433) | 0.561 | 3659 (3659) | 153 (153) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | |

### Cohere Transcribe 2.0 Nano, CPU, 4 threads, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.019 (0.019 to 0.019) | 0.209 | 76 (76) | 477 (477) |
| 2 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.136 (0.136 to 0.136) | 0.330 | 763 (36) | 520 (520) |
| 3 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 0.203 (0.203 to 0.203) | 0.370 | 580 (578) | 470 (470) |
| 4 | sherpa-onnx 2.0.4 | sherpa-nano-sak, int8 on the CPU, f32 on the GPU | 1.358 (1.358 to 1.358) | 0.184 | 615 (615) | 80 (18) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 4.351 (4.351 to 4.351) | 0.603 | 3264 (3264) | 153 (153) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | |

### Cohere Transcribe 2.0 Nano, CPU, 4 threads, greedy: threads  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.593 (0.589 to 0.595) | 89.0 | 52 | 159 | 2.68 | 4.0 | 4 | 0.209 | 0.090 | 166 (142) | 478 (478) |
| 2 | sherpa-onnx 2.0.4 | sherpa-nano-sak, int8 on the CPU, f32 on the GPU | 1.256 (1.251 to 1.278) | 42.0 | 109 | 348 | 6.70 | 4.7 | 7 | 0.184 | 0.182 | 824 (824) | 80 (19) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 2.394 (2.392 to 2.429) | 22.0 | 217 | 674 | 10.45 | 3.8 | 4 | 0.330 | 0.277 | 845 (44) | 520 (520) |
| 4 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 2.766 (2.737 to 2.770) | 19.1 | 245 | 692 | 12.50 | 4.0 | 4 | 0.370 | 0.358 | 756 (750) | 470 (470) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 4.487 (4.483 to 4.523) | 11.8 | 392 | 1158 | 20.41 | 4.0 | 4 | 0.603 | 0.570 | 3344 (3315) | 153 (153) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | | | | | | | | |

### Cohere Transcribe 2.0 Nano, CPU, 16 threads, greedy: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 9.170 (9.170 to 9.170) | 148.2 | 36 | 106 | 2.24 | 6.46 | 15.9 | 16 | 0.180 | 0.056 | 403 (313) | 478 (478) |
| 2 | sherpa-onnx 2.0.4 | sherpa-nano-sak, int8 on the CPU, f32 on the GPU | 31.523 (31.523 to 31.523) | 43.1 | 121 | 389 | 2.44 | 29.21 | 21.0 | 31 | 0.137 | 0.139 | 1207 (1113) | 39 (26) |
| 3 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 35.834 (35.834 to 35.834) | 37.9 | 152 | 387 | 2.26 | 25.29 | 16.0 | 16 | 0.203 | 0.187 | 1085 (968) | 470 (470) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 36.116 (36.116 to 36.116) | 37.6 | 136 | 415 | 2.24 | 20.70 | 13.0 | 13 | 0.216 | 0.176 | 1046 (55) | 520 (520) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 97.588 (97.588 to 97.588) | 13.9 | 396 | 1037 | 2.24 | 68.87 | 16.0 | 16 | 0.553 | 0.476 | 4281 (4183) | 153 (153) |
| 6 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 185.337 (185.337 to 185.337) | 7.3 | 854 | 1503 | 2.24 | 32.19 | 3.9 | 4 | 0.926 | 0.922 | 550 (525) | 9 (9) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | |

### Cohere Transcribe 2.0 Nano, GPU, greedy: callers , 4 callers (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.250 (0.250 to 0.250) | 803.5 | 25 | 53 | 0.30 | 3.5 | 8 | 16 | 0.013 | 0.009 | 2354 (2259) | 15 (15) | 1774 (1774) | 80 (80) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 0.698 (0.698 to 0.698) | 287.6 | 100 | 118 | 0.68 | 2.4 | 2 | 43 | 0.113 | 0.038 | 9645 (9632) | 568 (568) | 7512 (7512) | 78 (78) |
| 3 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 1.054 (1.054 to 1.054) | 190.5 | 115 | 205 | 0.34 | 1.0 | 1 | 43 | 0.048 | 0.134 | 1040 (1030) | 30 (30) | 901 (901) | 25 (25) |
| 4 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 1.410 (1.410 to 1.410) | 142.4 | 153 | 285 | 0.84 | 1.8 | 2 | 49 | 0.142 | 0.048 | 6482 (3406) | 98 (98) | 2846 (2538) | 78 (78) |
| 5 | sherpa-onnx 2.0.4+cuda12.cudnn9 | cohere-nano-f32, int8 on the CPU, f32 on the GPU | 3.980 (3.980 to 3.980) | 50.5 | 347 | 749 | 2.51 | 1.9 | 2 | 134 | 0.422 | 0.189 | 4906 (4863) | 139 (139) | 3576 (3576) | 80 (80) |
| 6 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 5.453 (5.453 to 5.453) | 36.8 | 565 | 1108 | 10.32 | 5.6 | 12 | 87 | 0.671 | 0.231 | 4670 (4623) | 178 (178) | 1716 (1716) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | | | |

### Cohere Transcribe 2.0 Nano, GPU, greedy: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.178 (0.176 to 0.179) | 762.3 | 7 | 15 | 0.28 | 3.5 | 8 | 13 | 0.014 | 0.009 | 1536 (1526) | 15 (15) | 1326 (1326) | 78 (78) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 0.657 (0.656 to 0.659) | 206.1 | 26 | 61 | 0.29 | 1.0 | 1 | 37 | 0.112 | 0.038 | 2386 (2338) | 569 (569) | 1196 (1168) | 78 (78) |
| 3 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.869 (0.843 to 0.910) unstable | 155.8 | 41 | 72 | 0.34 | 0.9 | 1 | 44 | 0.049 | 0.050 | 1040 (1032) | 31 (31) | 901 (901) | 25 (25) |
| 4 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.950 (0.948 to 0.950) | 142.6 | 42 | 77 | 0.44 | 1.0 | 1 | 44 | 0.142 | 0.048 | 2602 (1765) | 98 (98) | 1056 (924) | 78 (78) |
| 5 | sherpa-onnx 2.0.4+cuda12.cudnn9 | cohere-nano-f32, int8 on the CPU, f32 on the GPU | 3.694 (3.190 to 3.944) unstable | 36.6 | 152 | 274 | 1.51 | 0.9 | 1 | 115 | 0.416 | 0.193 | 4748 (4726) | 139 (139) | 3454 (3454) | 80 (80) |
| 6 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 5.020 (4.907 to 5.096) | 27.0 | 206 | 455 | 25.19 | 11.5 | 16 | 107 | 0.590 | 0.249 | 4459 (4458) | 178 (178) | 1560 (1560) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | | | |

### Cohere Transcribe 2.0 Nano, GPU, greedy: files 48000 (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.161 (0.161 to 0.161) | 568.4 | 9 | 48 | 0.16 | 1.6 | 2 | 9 | 0.015 | 0.009 | 2174 (2174) | 15 (15) | 1762 (1762) | 80 (80) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 0.487 (0.487 to 0.487) | 187.2 | 34 | 83 | 0.32 | 1.0 | 1 | 32 | 0.112 | 0.037 | 2321 (2312) | 567 (567) | 1116 (1116) | 78 (78) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.611 (0.611 to 0.611) | 149.3 | 45 | 107 | 0.40 | 1.0 | 1 | 46 | 0.136 | 0.047 | 2566 (1719) | 98 (98) | 1052 (914) | 78 (78) |
| 3 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.619 (0.619 to 0.619) | 147.4 | 42 | 117 | 0.31 | 0.8 | 2 | 46 | 0.049 | 0.038 | 793 (793) | 32 (32) | 694 (694) | 25 (25) |
| 5 | sherpa-onnx 2.0.4+cuda12.cudnn9 | cohere-nano-f32, int8 on the CPU, f32 on the GPU | 2.815 (2.815 to 2.815) | 32.4 | 194 | 522 | 1.55 | 0.8 | 1 | 124 | 0.422 | 0.191 | 4222 (4216) | 140 (140) | 2944 (2944) | 80 (80) |
| 6 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 3.146 (3.146 to 3.146) | 29.0 | 225 | 578 | 24.20 | 11.7 | 16 | 100 | 0.751 | 0.254 | 4406 (4403) | 178 (178) | 1530 (1530) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | | | |

### Cohere Transcribe 2.0 Nano, GPU, greedy: folder  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.277 (0.277 to 0.277) | 724.7 | 0.31 | 3.7 | 8 | 14 | 0.015 | 0.009 | 2204 (2192) | 15 (15) | 1774 (1774) | 80 (80) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 0.573 (0.573 to 0.573) | 350.4 | 0.14 | 0.8 | 1 | 42 | 0.112 | 0.037 | 7359 (7302) | 569 (569) | 6116 (6116) | 78 (78) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.971 (0.971 to 0.971) | 206.8 | 0.31 | 1.1 | 1 | 27 | 0.136 | 0.047 | 2872 (2018) | 98 (98) | 1390 (1254) | 78 (78) |
| 4 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 1.272 (1.272 to 1.272) | 157.9 | 2.51 | 6.6 | 16 | 27 | 0.751 | 0.254 | 6585 (6553) | 179 (179) | 3488 (3488) | 88 (88) |
| 5 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 1.323 (1.323 to 1.323) | 151.8 | 0.32 | 0.8 | 1 | 40 | 0.049 | 0.038 | 798 (794) | 32 (32) | 694 (694) | 25 (25) |
| 6 | sherpa-onnx 2.0.4+cuda12.cudnn9 | cohere-nano-f32, int8 on the CPU, f32 on the GPU | 5.184 (5.184 to 5.184) | 38.7 | 1.38 | 0.9 | 1 | 93 | 0.422 | 0.191 | 4259 (4208) | 140 (140) | 2944 (2944) | 80 (80) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | |

### Cohere Transcribe 2.0 Nano, GPU, greedy: long  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.349 (0.349 to 0.349) | 1048.8 | 0.10 | 1.7 | 8 | 10 | 0.015 | 0.009 | 2214 (2181) | 15 (15) | 1782 (1782) | 80 (80) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 1.013 (1.013 to 1.013) | 361.4 | 0.24 | 1.5 | 1 | 27 | 0.112 | 0.037 | 7793 (7514) | 569 (569) | 6394 (6238) | 78 (78) |
| 3 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 1.127 (1.127 to 1.127) | 324.8 | 0.21 | 1.2 | 1 | 22 | 0.049 | 0.038 | 1071 (1032) | 43 (43) | 905 (905) | 25 (25) |
| 3 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 1.132 (1.132 to 1.132) | 323.3 | 0.90 | 4.8 | 16 | 16 | 0.751 | 0.254 | 6898 (6829) | 179 (179) | 3490 (3490) | 88 (88) |
| 5 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 1.517 (1.517 to 1.517) | 241.3 | 0.25 | 1.0 | 1 | 28 | 0.136 | 0.047 | 3023 (2111) | 98 (98) | 1484 (1252) | 78 (78) |
| 6 | sherpa-onnx 2.0.4+cuda12.cudnn9 | cohere-nano-f32, int8 on the CPU, f32 on the GPU | 10.017 (10.017 to 10.017) | 36.5 | 1.61 | 1.0 | 1 | 118 | 0.422 | 0.191 | 4306 (4230) | 140 (140) | 2944 (2944) | 80 (80) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | |

### Cohere Transcribe 2.0 Nano, GPU, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.198 (0.193 to 0.204) unstable | 0.013 | 1448 (1448) | 15 (15) | 1298 (1298) | 78 (78) |
| 2 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.268 (0.266 to 0.270) | 0.057 | 809 (809) | 31 (31) | 553 (553) | 18 (18) |
| 3 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 0.361 (0.348 to 0.373) unstable | 0.113 | 1986 (1986) | 567 (567) | 924 (924) | 78 (78) |
| 4 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.533 (0.531 to 0.534) | 0.142 | 2423 (1739) | 97 (97) | 950 (914) | 78 (78) |
| 5 | sherpa-onnx 2.0.4+cuda12.cudnn9 | cohere-nano-f32, int8 on the CPU, f32 on the GPU | 2.570 (2.559 to 2.581) | 0.432 | 4184 (4184) | 133 (133) | 2938 (2938) | 80 (80) |
| 6 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 4.702 (4.641 to 4.764) | 0.704 | 4339 (4339) | 177 (177) | 1372 (1372) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | |

### Cohere Transcribe 2.0 Nano, GPU, greedy: start cold (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.294 (0.294 to 0.294) | 0.014 | 1444 (1444) | 15 (15) | 1298 (1298) | 78 (78) |
| 2 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.469 (0.469 to 0.469) | 0.049 | 857 (857) | 31 (31) | 553 (553) | 18 (18) |
| 3 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.571 (0.571 to 0.571) | 0.142 | 2388 (1738) | 97 (97) | 950 (914) | 78 (78) |
| 4 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 0.831 (0.831 to 0.831) | 0.112 | 1986 (1986) | 567 (567) | 924 (924) | 78 (78) |
| 5 | sherpa-onnx 2.0.4+cuda12.cudnn9 | cohere-nano-f32, int8 on the CPU, f32 on the GPU | 2.992 (2.992 to 2.992) | 0.416 | 4182 (4182) | 133 (133) | 2940 (2940) | 80 (80) |
| 6 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 4.601 (4.601 to 4.601) | 0.590 | 4336 (4336) | 177 (177) | 1372 (1372) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | |

### Cohere Transcribe 2.0 Nano, GPU, greedy: start , 4 callers (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.190 (0.190 to 0.190) | 0.013 | 1451 (1451) | 15 (15) | 1298 (1298) | 78 (78) |
| 2 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 0.273 (0.273 to 0.273) | 0.048 | 810 (810) | 30 (30) | 553 (553) | 18 (18) |
| 3 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 0.366 (0.366 to 0.366) | 0.113 | 1986 (1986) | 567 (567) | 924 (924) | 78 (78) |
| 4 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 1.441 (1.441 to 1.441) | 0.142 | 3916 (3264) | 97 (97) | 2462 (2426) | 78 (78) |
| 5 | sherpa-onnx 2.0.4+cuda12.cudnn9 | cohere-nano-f32, int8 on the CPU, f32 on the GPU | 2.580 (2.580 to 2.580) | 0.422 | 4188 (4188) | 133 (133) | 2946 (2946) | 80 (80) |
| 6 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 4.664 (4.664 to 4.664) | 0.671 | 4306 (4306) | 177 (177) | 1372 (1372) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | |

### Cohere Transcribe 2.0 Nano, GPU, greedy: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 3.932 (3.932 to 3.932) | 787.0 | 7 | 18 | 2.48 | 0.28 | 3.6 | 8 | 15 | 0.011 | 0.009 | 2404 (2186) | 15 (15) | 1772 (1772) | 80 (80) |
| 2 | audio.cpp 0.9.9 | cohere-transcribe-2.0-nano-q8_0.gguf, Q8_0 | 11.883 (11.883 to 11.883) | 260.4 | 22 | 55 | 2.46 | 0.25 | 1.1 | 1 | 36 | 0.114 | 0.037 | 2719 (2548) | 569 (569) | 1360 (1360) | 78 (78) |
| 3 | wavo 0.10.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 17.662 (17.662 to 17.662) | 175.2 | 34 | 68 | 2.48 | 0.29 | 0.8 | 1 | 39 | 0.066 | 0.042 | 865 (851) | 43 (43) | 727 (726) | 27 (27) |
| 4 | transcribe.cpp 0.6.0 | cohere-transcribe-2.0-nano-Q8_0.gguf, Q8_0 | 21.492 (21.492 to 21.492) | 144.0 | 41 | 89 | 2.48 | 0.44 | 1.1 | 1 | 44 | 0.147 | 0.048 | 2834 (1775) | 98 (98) | 1128 (922) | 78 (78) |
| 5 | sherpa-onnx 2.0.4+cuda12.cudnn9 | cohere-nano-f32, int8 on the CPU, f32 on the GPU | 67.533 (67.533 to 67.533) | 45.8 | 129 | 300 | 2.48 | 1.30 | 1.0 | 1 | 111 | 0.441 | 0.191 | 6029 (5831) | 139 (139) | 4476 (4476) | 80 (80) |
| 6 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 110.662 (110.662 to 110.662) | 28.0 | 208 | 503 | 2.50 | 25.15 | 11.7 | 16 | 113 | 0.658 | 0.252 | 5502 (5305) | 179 (179) | 2352 (2352) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT only ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/README.md)) | | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: support came on 2026-12-21, after the release: it needs 0.14.0 ([source](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)) | | | | | | | | | | | | | | | |

### Moonshine base, CPU, 16 threads, greedy: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.445 (0.445 to 0.446) | 304.0 | 17 | 50 | 1.57 | 8.0 | 8 | 0.023 | 0.022 | 235 (226) | 78 (78) |
| 2 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 2.520 (2.507 to 2.536) | 53.7 | 96 | 262 | 13.61 | 12.1 | 12 | 0.106 | 0.092 | 446 (64) | 90 (90) |
| 3 | sherpa-onnx 2.0.4 | sherpa-onnx-moonshine-base-en-int8, int8 | 3.251 (3.234 to 3.369) | 41.6 | 134 | 311 | 35.98 | 24.8 | 61 | 0.116 | 0.115 | 552 (548) | 12 (12) |
| 4 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 5.700 (5.676 to 5.751) | 23.8 | 238 | 501 | 8.25 | 3.2 | 3 | 0.238 | 0.243 | 136 (89) | 8 (8) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 6.413 (6.396 to 6.515) | 21.1 | 241 | 657 | 45.36 | 16.0 | 16 | 0.269 | 0.234 | 1938 (1935) | 152 (152) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | | | |

### Moonshine base, CPU, 16 threads, greedy: folder  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 3.694 (3.694 to 3.694) | 54.4 | 12.60 | 11.4 | 11 | 0.107 | 0.094 | 464 (58) | 90 (90) |
| 2 | sherpa-onnx 2.0.4 | sherpa-onnx-moonshine-base-en-int8, int8 | 5.066 (5.066 to 5.066) | 39.6 | 37.33 | 24.7 | 61 | 0.115 | 0.122 | 611 (592) | 12 (12) |
| 3 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 7.077 (7.077 to 7.077) | 28.4 | 33.56 | 15.9 | 16 | 0.269 | 0.236 | 3623 (3219) | 152 (152) |
| | trit | not measured: no batch mode on CPU | | | | | | | | | |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | |
| | wavo | not measured: no batch mode on CPU | | | | | | | | | |

### Moonshine base, CPU, 16 threads, greedy: long  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.972 (0.972 to 0.972) | 376.5 | 2.52 | 15.8 | 16 | 0.039 | 0.030 | 554 (535) | 78 (78) |
| 2 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 10.727 (10.727 to 10.727) | 34.1 | 6.51 | 3.7 | 4 | 0.234 | 0.239 | 214 (92) | 8 (8) |
| 3 | sherpa-onnx 2.0.4 | sherpa-onnx-moonshine-base-en-int8, int8 | 11.266 (11.266 to 11.266) | 32.5 | 46.59 | 25.2 | 61 | 0.115 | 0.122 | 651 (606) | 12 (12) |
| | transcribe.cpp | failed: RuntimeError: 1 of 1 texts are empty | | | | | | | | | |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | transformers | failed: RuntimeError: 1 of 1 texts are empty | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | |

### Moonshine base, CPU, 16 threads, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.016 (0.015 to 0.016) unstable | 0.041 | 71 (71) | 78 (78) |
| 2 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.037 (0.036 to 0.039) unstable | 0.237 | 94 (82) | 8 (8) |
| 3 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.130 (0.123 to 0.137) unstable | 0.106 | 388 (41) | 90 (90) |
| 4 | sherpa-onnx 2.0.4 | sherpa-onnx-moonshine-base-en-int8, int8 | 0.708 (0.701 to 0.715) | 0.123 | 328 (328) | 12 (12) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 3.794 (3.746 to 3.841) | 0.261 | 1802 (1802) | 152 (152) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | |

### Moonshine base, CPU, 16 threads, greedy: start cold (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.045 (0.045 to 0.045) | 0.023 | 71 (71) | 78 (78) |
| 2 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.086 (0.086 to 0.086) | 0.238 | 94 (81) | 8 (8) |
| 3 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.155 (0.155 to 0.155) | 0.106 | 388 (41) | 90 (90) |
| 4 | sherpa-onnx 2.0.4 | sherpa-onnx-moonshine-base-en-int8, int8 | 0.815 (0.815 to 0.815) | 0.116 | 330 (330) | 12 (12) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 3.644 (3.644 to 3.644) | 0.269 | 1800 (1800) | 152 (152) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | |

### Moonshine base, CPU, 4 threads, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.014 (0.014 to 0.014) | 0.042 | 47 (47) | 78 (78) |
| 2 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.119 (0.119 to 0.119) | 0.116 | 386 (41) | 90 (90) |
| 3 | sherpa-onnx 2.0.4 | sherpa-onnx-moonshine-base-en-int8, int8 | 0.681 (0.681 to 0.681) | 0.088 | 316 (316) | 12 (12) |
| 4 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 3.756 (3.756 to 3.756) | 0.258 | 1382 (1382) | 152 (152) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | |

### Moonshine base, CPU, 4 threads, greedy: threads  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.325 (0.324 to 0.325) | 162.3 | 27 | 95 | 1.45 | 3.9 | 4 | 0.042 | 0.038 | 153 (133) | 78 (78) |
| 2 | sherpa-onnx 2.0.4 | sherpa-onnx-moonshine-base-en-int8, int8 | 0.873 (0.867 to 0.881) | 60.4 | 71 | 281 | 6.33 | 6.3 | 13 | 0.088 | 0.084 | 463 (463) | 12 (12) |
| 3 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 1.186 (1.162 to 1.213) | 44.5 | 90 | 357 | 5.14 | 3.8 | 4 | 0.116 | 0.103 | 429 (58) | 90 (90) |
| 4 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 2.380 (2.368 to 2.380) | 22.2 | 209 | 633 | 10.79 | 4.0 | 4 | 0.258 | 0.233 | 1425 (1425) | 152 (152) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | | | | | | | | |

### Moonshine base, CPU, 16 threads, greedy: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 7.226 (7.226 to 7.226) | 188.0 | 27 | 93 | 5.28 | 2.55 | 8.0 | 8 | 0.042 | 0.030 | 324 (228) | 78 (78) |
| 2 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 26.374 (26.374 to 26.374) | 51.5 | 96 | 335 | 5.43 | 14.39 | 12.4 | 12 | 0.105 | 0.095 | 577 (74) | 90 (90) |
| 3 | sherpa-onnx 2.0.4 | sherpa-onnx-moonshine-base-en-int8, int8 | 33.062 (33.062 to 33.062) | 41.1 | 134 | 382 | 5.56 | 35.57 | 24.4 | 59 | 0.131 | 0.100 | 908 (818) | 12 (12) |
| 4 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 55.212 (55.212 to 55.212) | 24.6 | 224 | 561 | 5.41 | 8.78 | 3.6 | 4 | 0.241 | 0.233 | 165 (111) | 8 (8) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 63.874 (63.874 to 63.874) | 21.3 | 249 | 707 | 5.43 | 45.08 | 16.0 | 16 | 0.253 | 0.234 | 2265 (2160) | 152 (152) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | | | | |

### Moonshine base, CPU, 16 threads, 5 beams: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.507 (0.501 to 0.510) | 266.8 | 20 | 53 | 1.75 | 7.9 | 8 | 0.029 | 0.029 | 284 (265) | 78 (78) |
| 2 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 8.557 (8.546 to 8.638) | 15.8 | 297 | 931 | 60.52 | 16.0 | 16 | 0.346 | 0.279 | 2070 (2067) | 153 (153) |
| | transcribe.cpp | not measured: the engine has no such setting for this model | | | | | | | | | | | |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | | | |
| | sherpa-onnx | not measured: the engine has no such setting for this model | | | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | | | | | | | | |

### Moonshine base, CPU, 16 threads, 5 beams: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.019 (0.019 to 0.019) | 0.029 | 91 (91) | 78 (78) |
| 2 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 3.678 (3.678 to 3.678) | 0.346 | 1858 (1858) | 152 (152) |
| | transcribe.cpp | not measured: the engine has no such setting for this model | | | | |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | |
| | sherpa-onnx | not measured: the engine has no such setting for this model | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | |

### Moonshine base, GPU, greedy: callers , 4 callers (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.405 (0.405 to 0.405) | 496.1 | 34 | 123 | 0.09 | 0.7 | 1 | 16 | 0.009 | 0.009 | 869 (852) | 90 (90) | 674 (674) | 80 (80) |
| 2 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.656 (0.656 to 0.656) | 306.0 | 62 | 149 | 0.17 | 0.8 | 3 | 14 | 0.023 | 0.043 | 689 (684) | 30 (30) | 585 (585) | 29 (29) |
| 3 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 5.373 (5.373 to 5.373) | 37.4 | 439 | 1678 | 11.24 | 6.4 | 6 | 71 | 0.320 | 0.244 | 3175 (1708) | 95 (95) | 948 (858) | 78 (78) |
| 4 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 6.711 (6.711 to 6.711) | 29.9 | 655 | 1393 | 10.30 | 4.7 | 12 | 55 | 0.479 | 0.158 | 3511 (3508) | 170 (170) | 692 (692) | 88 (88) |
| 5 | sherpa-onnx 2.0.4+cuda12.cudnn9 | sherpa-onnx-moonshine-base-en-int8, int8 | 7.940 (7.940 to 7.940) | 25.3 | 629 | 1609 | 5.04 | 1.9 | 3 | 172 | 0.516 | 0.346 | 2752 (2747) | 132 (132) | 1364 (1364) | 94 (94) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | | | | | | |

### Moonshine base, GPU, greedy: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.269 (0.269 to 0.270) | 502.8 | 9 | 30 | 0.08 | 0.6 | 1 | 15 | 0.009 | 0.009 | 856 (846) | 90 (90) | 666 (666) | 80 (80) |
| 2 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.487 (0.486 to 0.508) | 278.1 | 23 | 54 | 0.19 | 0.9 | 3 | 17 | 0.041 | 0.019 | 720 (718) | 43 (43) | 585 (585) | 29 (29) |
| 3 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 4.446 (4.421 to 4.594) | 30.5 | 175 | 433 | 22.39 | 11.4 | 16 | 49 | 0.463 | 0.180 | 3466 (3378) | 170 (170) | 596 (596) | 88 (88) |
| 4 | sherpa-onnx 2.0.4+cuda12.cudnn9 | sherpa-onnx-moonshine-base-en-int8, int8 | 6.530 (6.251 to 7.712) unstable | 20.7 | 249 | 653 | 2.83 | 1.0 | 1 | 197 | 0.519 | 0.351 | 2355 (2352) | 132 (132) | 1060 (1060) | 94 (94) |
| 5 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 17.579 (17.059 to 17.835) | 7.7 | 635 | 1911 | 44.26 | 5.6 | 6 | 42 | 0.591 | 0.530 | 1587 (1118) | 95 (95) | 540 (504) | 78 (78) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | | | | | | |

### Moonshine base, GPU, greedy: files 48000 (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.193 (0.193 to 0.193) | 472.6 | 11 | 52 | 0.06 | 0.5 | 1 | 15 | 0.009 | 0.009 | 876 (876) | 90 (90) | 674 (674) | 80 (80) |
| 2 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.336 (0.336 to 0.336) | 271.8 | 22 | 64 | 0.11 | 0.5 | 2 | 13 | 0.025 | 0.050 | 311 (311) | 31 (31) | 233 (233) | 20 (20) |
| 3 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 2.921 (2.921 to 2.921) | 31.3 | 204 | 554 | 22.43 | 11.7 | 16 | 77 | 0.503 | 0.173 | 3459 (3366) | 170 (170) | 600 (600) | 88 (88) |
| 4 | sherpa-onnx 2.0.4+cuda12.cudnn9 | sherpa-onnx-moonshine-base-en-int8, int8 | 4.290 (4.290 to 4.290) | 21.3 | 283 | 961 | 2.82 | 1.0 | 1 | 198 | 0.467 | 0.237 | 2351 (2346) | 132 (132) | 1058 (1058) | 94 (94) |
| 5 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 10.845 (10.845 to 10.845) | 8.4 | 722 | 2494 | 43.53 | 6.1 | 6 | 66 | 0.595 | 0.516 | 1592 (1130) | 95 (95) | 542 (486) | 78 (78) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | | | | | | |

### Moonshine base, GPU, greedy: folder  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.411 (0.411 to 0.411) | 488.5 | 0.09 | 0.7 | 1 | 14 | 0.009 | 0.009 | 895 (878) | 90 (90) | 674 (674) | 80 (80) |
| 2 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.703 (0.703 to 0.703) | 285.7 | 0.14 | 0.6 | 2 | 15 | 0.025 | 0.050 | 678 (676) | 31 (31) | 585 (585) | 25 (25) |
| 3 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 0.944 (0.944 to 0.944) | 212.8 | 1.19 | 4.2 | 15 | 23 | 0.503 | 0.173 | 3966 (3964) | 171 (171) | 1104 (1104) | 88 (88) |
| 4 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 9.063 (9.063 to 9.063) | 22.2 | 16.32 | 6.0 | 6 | 139 | 0.595 | 0.516 | 2626 (2050) | 96 (96) | 1470 (1338) | 78 (78) |
| 5 | sherpa-onnx 2.0.4+cuda12.cudnn9 | sherpa-onnx-moonshine-base-en-int8, int8 | 10.668 (10.668 to 10.668) | 18.8 | 3.01 | 0.9 | 1 | 212 | 0.467 | 0.237 | 2371 (2347) | 132 (132) | 1058 (1058) | 94 (94) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | | | | |

### Moonshine base, GPU, greedy: long  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.840 (0.840 to 0.840) | 435.8 | 0.03 | 0.2 | 1 | 18 | 0.009 | 0.009 | 941 (906) | 90 (90) | 704 (704) | 80 (80) |
| 2 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.990 (0.990 to 0.990) | 369.8 | 0.08 | 0.5 | 2 | 14 | 0.025 | 0.050 | 777 (740) | 31 (31) | 649 (649) | 25 (25) |
| 3 | sherpa-onnx 2.0.4+cuda12.cudnn9 | sherpa-onnx-moonshine-base-en-int8, int8 | 16.244 (16.244 to 16.244) | 22.5 | 2.67 | 1.0 | 1 | 152 | 0.467 | 0.237 | 2422 (2370) | 132 (132) | 1060 (1060) | 94 (94) |
| | transcribe.cpp | failed: RuntimeError: 1 of 1 texts are empty | | | | | | | | | | | | |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | transformers | failed: RuntimeError: 1 of 1 texts are empty | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | | | | |

### Moonshine base, GPU, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.199 (0.193 to 0.205) unstable | 0.025 | 272 (272) | 31 (31) | 169 (169) | 16 (16) |
| 2 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.250 (0.248 to 0.252) | 0.009 | 758 (758) | 90 (90) | 622 (622) | 78 (78) |
| 3 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.290 (0.289 to 0.292) | 0.595 | 1591 (1249) | 95 (95) | 494 (484) | 78 (78) |
| 4 | sherpa-onnx 2.0.4+cuda12.cudnn9 | sherpa-onnx-moonshine-base-en-int8, int8 | 1.254 (1.198 to 1.310) unstable | 0.460 | 1904 (1904) | 132 (132) | 737 (736) | 82 (82) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 3.861 (3.824 to 3.898) | 0.530 | 3455 (3455) | 170 (170) | 576 (576) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | |

### Moonshine base, GPU, greedy: start cold (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.247 (0.247 to 0.247) | 0.041 | 273 (273) | 31 (31) | 169 (169) | 16 (16) |
| 2 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.296 (0.296 to 0.296) | 0.009 | 757 (757) | 90 (90) | 622 (622) | 78 (78) |
| 3 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.325 (0.325 to 0.325) | 0.591 | 1587 (1246) | 95 (95) | 494 (484) | 78 (78) |
| 4 | sherpa-onnx 2.0.4+cuda12.cudnn9 | sherpa-onnx-moonshine-base-en-int8, int8 | 1.378 (1.378 to 1.378) | 0.519 | 1841 (1841) | 132 (132) | 676 (676) | 82 (82) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 3.993 (3.993 to 3.993) | 0.463 | 3465 (3465) | 170 (170) | 562 (562) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | |

### Moonshine base, GPU, greedy: start , 4 callers (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.203 (0.203 to 0.203) | 0.023 | 273 (273) | 30 (30) | 169 (169) | 16 (16) |
| 2 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.249 (0.249 to 0.249) | 0.009 | 760 (760) | 90 (90) | 622 (622) | 78 (78) |
| 3 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.481 (0.481 to 0.481) | 0.320 | 1839 (1498) | 95 (95) | 716 (706) | 78 (78) |
| 4 | sherpa-onnx 2.0.4+cuda12.cudnn9 | sherpa-onnx-moonshine-base-en-int8, int8 | 1.308 (1.308 to 1.308) | 0.516 | 1850 (1850) | 132 (132) | 686 (686) | 82 (82) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 3.729 (3.729 to 3.729) | 0.479 | 3471 (3471) | 170 (170) | 562 (562) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | |

### Moonshine base, GPU, greedy: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 5.984 (5.984 to 5.984) | 517.1 | 9 | 39 | 5.63 | 0.08 | 0.7 | 1 | 16 | 0.009 | 0.009 | 1091 (887) | 90 (90) | 704 (704) | 80 (80) |
| 2 | wavo 0.10.0 | moonshine-base-Q8_0.gguf, Q8_0 | 10.290 (10.290 to 10.290) | 300.7 | 19 | 47 | 5.63 | 0.14 | 0.7 | 3 | 17 | 0.024 | 0.025 | 770 (767) | 44 (44) | 649 (649) | 29 (29) |
| 3 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 100.443 (100.443 to 100.443) | 30.8 | 179 | 501 | 5.68 | 22.62 | 11.6 | 16 | 50 | 0.556 | 0.179 | 3573 (3376) | 170 (170) | 602 (602) | 88 (88) |
| 4 | sherpa-onnx 2.0.4+cuda12.cudnn9 | sherpa-onnx-moonshine-base-en-int8, int8 | 161.814 (161.814 to 161.814) | 19.1 | 268 | 912 | 5.68 | 3.15 | 1.0 | 1 | 196 | 0.453 | 0.244 | 3118 (2909) | 132 (132) | 1436 (1436) | 110 (110) |
| 5 | transcribe.cpp 0.6.0 | moonshine-base-Q8_0.gguf, Q8_0 | 401.920 (401.920 to 401.920) | 7.7 | 662 | 2387 | 5.57 | 45.24 | 5.8 | 6 | 52 | 0.595 | 0.519 | 1771 (1137) | 95 (95) | 583 (527) | 78 (78) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | | | | | | | |

### Moonshine base, GPU, 5 beams: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.375 (0.374 to 0.375) | 360.9 | 13 | 40 | 0.17 | 1.0 | 1 | 21 | 0.013 | 0.013 | 859 (850) | 90 (90) | 666 (666) | 80 (80) |
| 2 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 5.395 (5.391 to 5.494) | 25.1 | 221 | 515 | 24.77 | 10.2 | 16 | 96 | 0.558 | 0.203 | 3645 (3615) | 175 (175) | 664 (664) | 88 (88) |
| | transcribe.cpp | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | | | | | | |
| | sherpa-onnx | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | | | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | |

### Moonshine base, GPU, 5 beams: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 0.250 (0.249 to 0.250) | 0.013 | 759 (759) | 90 (90) | 622 (622) | 78 (78) |
| 2 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 3.820 (3.792 to 3.849) | 0.556 | 3644 (3644) | 175 (175) | 582 (582) | 88 (88) |
| | transcribe.cpp | not measured: the engine has no such setting for this model | | | | | | |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | |
| | sherpa-onnx | not measured: the engine has no such setting for this model | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | | | |

### Moonshine base, GPU, 5 beams: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | moonshine-base-Q8_0.gguf, Q8_0 | 8.535 (8.535 to 8.535) | 362.5 | 13 | 52 | 4.97 | 0.17 | 1.0 | 1 | 25 | 0.013 | 0.013 | 1133 (887) | 90 (90) | 704 (704) | 80 (80) |
| 2 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 123.987 (123.987 to 123.987) | 25.0 | 225 | 615 | 4.96 | 25.01 | 10.4 | 16 | 114 | 0.554 | 0.204 | 3905 (3707) | 175 (175) | 724 (724) | 88 (88) |
| | transcribe.cpp | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | | |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT 0.6B v2 and v3 ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/parakeet-cli/README.md)) | | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | | |
| | audio.cpp | unsupported: it reads the streaming Moonshine models only ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/models/moonshine_asr.md)) | | | | | | | | | | | | | | | |
| | sherpa-onnx | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | | |
| | onnx-asr | unsupported: not in its list of models ([source](https://github.com/istupakov/onnx-asr/blob/v0.13.0/docs/supported-models.md)) | | | | | | | | | | | | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | | |

### Parakeet Unified English 0.6B, CPU, 16 threads, greedy: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.629 (0.627 to 0.630) | 215.3 | 24 | 62 | 4.61 | 16.5 | 16 | 0.033 | 0.034 | 308 (291) | 801 (801) |
| 2 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 2.802 (2.673 to 2.953) unstable | 48.3 | 100 | 332 | 18.46 | 15.1 | 15 | 0.187 | 0.131 | 635 (372) | 715 (715) |
| 3 | onnx-asr 0.13.0 | unified, int8 | 2.983 (2.960 to 2.993) | 45.4 | 114 | 285 | 27.34 | 20.6 | 31 | 0.126 | 0.116 | 1049 (1037) | 16 (16) |
| 4 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 3.606 (3.504 to 3.609) | 37.5 | 129 | 383 | 25.46 | 16.0 | 16 | 0.157 | 0.198 | 1045 (1017) | 2 (2) |
| 5 | sherpa-onnx 2.0.4 | unified, int8 | 4.020 (3.993 to 4.195) unstable | 33.7 | 156 | 434 | 35.11 | 19.8 | 41 | 0.181 | 0.182 | 977 (966) | 12 (12) |
| 6 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 4.912 (4.871 to 4.990) | 27.6 | 179 | 544 | 17.37 | 8.0 | 8 | 0.602 | 0.207 | 3228 (3210) | 558 (558) |
| 7 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 5.343 (5.248 to 5.346) | 25.3 | 240 | 417 | 37.72 | 16.0 | 16 | 0.288 | 0.245 | 9871 (6259) | 187 (187) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | | | | | | |

### Parakeet Unified English 0.6B, CPU, 16 threads, greedy: folder  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 9.655 (9.655 to 9.655) | 20.8 | 45.95 | 15.9 | 16 | 1.809 | 0.238 | 10501 (10355) | 187 (187) |
| 2 | onnx-asr 0.13.0 | unified, int8 | 10.583 (10.583 to 10.583) | 19.0 | 45.24 | 14.3 | 16 | 0.120 | 0.116 | 7364 (7250) | 16 (16) |
| 2 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 10.643 (10.643 to 10.643) | 18.9 | 50.26 | 15.8 | 16 | 0.203 | 0.202 | 3172 (458) | 715 (715) |
| 4 | sherpa-onnx 2.0.4 | unified, int8 | 15.137 (15.137 to 15.137) | 13.3 | 46.72 | 10.3 | 16 | 0.190 | 0.173 | 7245 (7183) | 12 (12) |
| 5 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 15.994 (15.994 to 15.994) | 12.6 | 75.34 | 15.8 | 16 | 0.162 | 0.152 | 5419 (5119) | 2 (2) |
| | trit | not measured: no batch mode on CPU | | | | | | | | | |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | | | | |
| | nemo-speech.cpp | not measured: no batch mode on CPU | | | | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | | | | |

### Parakeet Unified English 0.6B, CPU, 16 threads, greedy: long  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 1.505 (1.505 to 1.505) | 243.2 | 3.59 | 14.5 | 15 | 0.262 | 0.035 | 687 (659) | 802 (802) |
| 2 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 6.336 (6.336 to 6.336) | 57.8 | 16.56 | 15.9 | 16 | 1.809 | 0.238 | 10633 (10606) | 187 (187) |
| 3 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 7.798 (7.798 to 7.798) | 46.9 | 20.04 | 15.7 | 16 | 0.203 | 0.202 | 3172 (460) | 715 (715) |
| 4 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 11.375 (11.375 to 11.375) | 32.2 | 26.22 | 14.1 | 16 | 0.162 | 0.152 | 5420 (5121) | 2 (2) |
| 5 | onnx-asr 0.13.0 | unified, int8 | 12.775 (12.775 to 12.775) | 28.7 | 28.83 | 13.8 | 16 | 0.120 | 0.116 | 7456 (7254) | 16 (16) |
| 6 | sherpa-onnx 2.0.4 | unified, int8 | 18.357 (18.357 to 18.357) | 19.9 | 31.93 | 10.6 | 16 | 0.190 | 0.173 | 7278 (7183) | 12 (12) |
| 7 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 51.820 (51.820 to 51.820) | 7.1 | 67.66 | 8.0 | 8 | 0.277 | 0.209 | 9652 (8901) | 592 (592) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | | | | |

### Parakeet Unified English 0.6B, CPU, 16 threads, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 0.011 (0.011 to 0.012) | 0.282 | 2957 (2957) | 556 (556) |
| 2 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.016 (0.012 to 0.020) unstable | 0.259 | 187 (187) | 801 (801) |
| 3 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 0.157 (0.152 to 0.162) unstable | 0.160 | 916 (910) | 1 (1) |
| 4 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.358 (0.299 to 0.417) unstable | 0.185 | 556 (363) | 715 (715) |
| 5 | onnx-asr 0.13.0 | unified, int8 | 1.250 (1.225 to 1.275) | 0.131 | 899 (899) | 15 (15) |
| 5 | sherpa-onnx 2.0.4 | unified, int8 | 1.289 (1.251 to 1.327) unstable | 0.188 | 827 (827) | 12 (12) |
| 7 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 14.934 (12.268 to 17.600) unstable | 1.085 | 9870 (8930) | 186 (186) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | |

### Parakeet Unified English 0.6B, CPU, 16 threads, greedy: start cold (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 0.012 (0.012 to 0.012) | 0.602 | 2957 (2957) | 556 (556) |
| 2 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.434 (0.434 to 0.434) | 0.033 | 187 (187) | 801 (801) |
| 3 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 0.467 (0.467 to 0.467) | 0.157 | 916 (910) | 1 (1) |
| 4 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.531 (0.531 to 0.531) | 0.187 | 556 (362) | 715 (715) |
| 5 | onnx-asr 0.13.0 | unified, int8 | 1.316 (1.316 to 1.316) | 0.126 | 898 (898) | 15 (15) |
| 6 | sherpa-onnx 2.0.4 | unified, int8 | 1.484 (1.484 to 1.484) | 0.181 | 827 (827) | 12 (12) |
| 7 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 12.645 (12.645 to 12.645) | 0.288 | 9871 (8931) | 186 (186) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | |

### Parakeet Unified English 0.6B, CPU, 4 threads, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.014 (0.014 to 0.014) | 0.304 | 60 (60) | 801 (801) |
| 2 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 0.153 (0.153 to 0.153) | 0.277 | 914 (908) | 1 (1) |
| 3 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.255 (0.255 to 0.255) | 0.363 | 555 (362) | 715 (715) |
| 4 | onnx-asr 0.13.0 | unified, int8 | 1.223 (1.223 to 1.223) | 0.170 | 879 (879) | 15 (15) |
| 4 | sherpa-onnx 2.0.4 | unified, int8 | 1.230 (1.230 to 1.230) | 0.228 | 820 (820) | 12 (12) |
| 6 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 13.757 (13.757 to 13.757) | 0.436 | 9455 (8504) | 186 (186) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | |
| | nemo-speech.cpp | not measured: the engine has no such setting for this model | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | |

### Parakeet Unified English 0.6B, CPU, 4 threads, greedy: threads  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.686 (0.672 to 0.703) | 76.9 | 63 | 195 | 3.14 | 4.0 | 4 | 0.304 | 0.089 | 121 (105) | 802 (802) |
| 2 | onnx-asr 0.13.0 | unified, int8 | 1.470 (1.468 to 1.480) | 35.9 | 140 | 394 | 7.75 | 4.6 | 7 | 0.170 | 0.154 | 1021 (1018) | 16 (16) |
| 3 | sherpa-onnx 2.0.4 | unified, int8 | 1.776 (1.769 to 1.789) | 29.7 | 168 | 485 | 9.47 | 4.7 | 5 | 0.228 | 0.183 | 964 (956) | 12 (12) |
| 4 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 2.735 (2.735 to 2.883) unstable | 19.3 | 262 | 837 | 12.44 | 3.9 | 4 | 0.363 | 0.312 | 607 (369) | 715 (715) |
| 4 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 2.845 (2.812 to 2.874) | 18.5 | 260 | 840 | 12.94 | 4.0 | 4 | 0.277 | 0.274 | 995 (977) | 2 (2) |
| 6 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 3.527 (3.526 to 3.536) | 15.0 | 345 | 861 | 16.05 | 4.0 | 4 | 0.436 | 0.410 | 9455 (8646) | 187 (187) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | | | | | | |
| | nemo-speech.cpp | not measured: the engine has no such setting for this model | | | | | | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | | | | | | |

### Parakeet Unified English 0.6B, CPU, 16 threads, greedy: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 6.247 (6.247 to 6.247) | 217.5 | 25 | 68 | 1.95 | 4.38 | 15.9 | 16 | 0.256 | 0.035 | 463 (349) | 802 (802) |
| 2 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 27.862 (27.862 to 27.862) | 48.8 | 106 | 311 | 1.95 | 18.61 | 15.1 | 15 | 0.167 | 0.131 | 778 (376) | 715 (715) |
| 3 | onnx-asr 0.13.0 | unified, int8 | 29.486 (29.486 to 29.486) | 46.1 | 122 | 306 | 2.03 | 27.35 | 21.0 | 31 | 0.141 | 0.144 | 1410 (1311) | 16 (16) |
| 4 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 35.671 (35.671 to 35.671) | 38.1 | 130 | 454 | 1.92 | 25.17 | 16.0 | 16 | 0.157 | 0.150 | 1194 (1079) | 2 (2) |
| 5 | sherpa-onnx 2.0.4 | unified, int8 | 40.853 (40.853 to 40.853) | 33.3 | 160 | 473 | 2.11 | 36.00 | 20.0 | 41 | 0.185 | 0.162 | 1334 (1238) | 12 (12) |
| 6 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 48.856 (48.856 to 48.856) | 27.8 | 178 | 606 | 1.92 | 17.23 | 8.0 | 8 | 0.286 | 0.213 | 3436 (3330) | 560 (560) |
| 7 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 52.221 (52.221 to 52.221) | 26.0 | 222 | 464 | 1.92 | 36.81 | 16.0 | 16 | 0.361 | 0.239 | 9870 (6467) | 187 (187) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | | | | | | | |

### Parakeet Unified English 0.6B, GPU, greedy: callers , 4 callers (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.167 (0.167 to 0.167) | 1202.5 | 20 | 27 | 0.26 | 4.6 | 7 | 10 | 0.009 | 0.006 | 1886 (1774) | 15 (15) | 1442 (1442) | 80 (80) |
| 2 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 0.770 (0.770 to 0.770) | 261.0 | 90 | 133 | 0.22 | 0.9 | 4 | 28 | 0.250 | 0.016 | 8102 (8100) | 80 (80) | 1460 (1460) | 78 (78) |
| 3 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 1.153 (1.153 to 1.153) | 174.2 | 115 | 256 | 0.42 | 1.1 | 1 | 40 | 0.119 | 0.040 | 2934 (2922) | 82 (82) | 1750 (1750) | 80 (80) |
| 4 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 1.231 (1.231 to 1.231) | 163.2 | 135 | 243 | 3.68 | 8.7 | 9 | 27 | 0.214 | 0.084 | 5219 (4263) | 97 (97) | 3488 (3260) | 78 (78) |
| 5 | sherpa-onnx 2.0.4+cuda12.cudnn9 | unified, int8 | 3.761 (3.761 to 3.761) | 53.4 | 358 | 943 | 4.13 | 3.2 | 3 | 77 | 0.379 | 0.296 | 4790 (4768) | 104 (104) | 2626 (2626) | 336 (336) |
| 5 | onnx-asr 0.13.0 | unified, int8 | 3.761 (3.761 to 3.761) | 53.4 | 389 | 916 | 10.06 | 7.8 | 8 | 77 | 0.425 | 0.275 | 3966 (3960) | 131 (131) | 1710 (1710) | 336 (336) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | | | | | | | | | |
| | nemo | failed: RuntimeError: ValueError('Cannot unfreeze partially without first freezing the module with `freeze()`') | | | | | | | | | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | | | | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | | | | | | | | | |

### Parakeet Unified English 0.6B, GPU, greedy: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.118 (0.118 to 0.119) | 1149.2 | 5 | 8 | 0.24 | 4.7 | 8 | 8 | 0.011 | 0.006 | 1656 (1645) | 15 (15) | 1398 (1398) | 78 (78) |
| 2 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 0.350 (0.323 to 0.391) unstable | 386.4 | 13 | 33 | 0.15 | 1.0 | 1 | 19 | 0.465 | 0.016 | 8030 (8028) | 80 (80) | 1388 (1388) | 78 (78) |
| 3 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 0.789 (0.785 to 0.809) | 171.7 | 36 | 61 | 0.35 | 1.0 | 1 | 37 | 0.124 | 0.037 | 2701 (2692) | 81 (81) | 1656 (1656) | 80 (80) |
| 4 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.981 (0.972 to 1.015) | 138.0 | 45 | 74 | 3.59 | 8.0 | 7 | 26 | 0.163 | 0.045 | 2265 (2023) | 97 (97) | 1182 (1098) | 78 (78) |
| 5 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 1.944 (1.935 to 1.998) | 69.6 | 91 | 157 | 13.16 | 15.3 | 16 | 48 | 0.405 | 0.093 | 8256 (8255) | 215 (215) | 5264 (5264) | 88 (88) |
| 6 | onnx-asr 0.13.0 | unified, int8 | 4.981 (4.976 to 5.132) | 27.2 | 209 | 448 | 42.83 | 19.3 | 31 | 71 | 0.356 | 0.209 | 2936 (2933) | 131 (131) | 1022 (1022) | 176 (176) |
| 7 | sherpa-onnx 2.0.4+cuda12.cudnn9 | unified, int8 | 8.800 (8.616 to 9.001) | 15.4 | 340 | 930 | 3.91 | 1.0 | 1 | 72 | 0.382 | 0.299 | 2665 (2664) | 104 (104) | 914 (914) | 176 (176) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | | | | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | | | | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | | | | | | | | | |

### Parakeet Unified English 0.6B, GPU, greedy: files 48000 (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.110 (0.110 to 0.110) | 831.2 | 7 | 28 | 0.36 | 5.0 | 8 | 11 | 0.011 | 0.006 | 1744 (1744) | 15 (15) | 1462 (1462) | 80 (80) |
| 2 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 0.308 (0.308 to 0.308) | 296.1 | 20 | 68 | 0.20 | 1.0 | 1 | 24 | 0.260 | 0.016 | 7711 (7705) | 79 (79) | 1304 (1304) | 78 (78) |
| 3 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 0.526 (0.526 to 0.526) | 173.4 | 37 | 99 | 0.35 | 1.0 | 1 | 33 | 0.120 | 0.038 | 2537 (2527) | 82 (82) | 1610 (1610) | 80 (80) |
| 4 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.649 (0.649 to 0.649) | 140.5 | 47 | 110 | 3.06 | 7.2 | 7 | 27 | 0.172 | 0.046 | 2145 (1912) | 97 (97) | 1190 (1102) | 78 (78) |
| 5 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 1.399 (1.399 to 1.399) | 65.2 | 101 | 235 | 14.02 | 15.2 | 16 | 50 | 0.539 | 0.090 | 9599 (9599) | 216 (216) | 5268 (5268) | 90 (90) |
| 6 | onnx-asr 0.13.0 | unified, int8 | 3.328 (3.328 to 3.328) | 27.4 | 210 | 698 | 40.61 | 18.6 | 31 | 61 | 0.320 | 0.177 | 3244 (3238) | 131 (131) | 1046 (1046) | 304 (304) |
| 7 | sherpa-onnx 2.0.4+cuda12.cudnn9 | unified, int8 | 5.775 (5.775 to 5.775) | 15.8 | 374 | 1242 | 3.79 | 1.0 | 1 | 78 | 0.379 | 0.297 | 2929 (2923) | 104 (104) | 912 (912) | 304 (304) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | | | | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | | | | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | | | | | | | | | |

### Parakeet Unified English 0.6B, GPU, greedy: folder  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.182 (0.182 to 0.182) | 1106.1 | 0.21 | 4.0 | 8 | 8 | 0.011 | 0.006 | 1760 (1753) | 15 (15) | 1474 (1474) | 80 (80) |
| 2 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 0.526 (0.526 to 0.526) | 381.8 | 1.12 | 7.1 | 16 | 18 | 0.539 | 0.090 | 12046 (12019) | 217 (217) | 7614 (7614) | 90 (90) |
| 3 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 0.574 (0.574 to 0.574) | 350.1 | 0.17 | 1.0 | 1 | 24 | 0.260 | 0.016 | 7797 (7790) | 80 (80) | 1334 (1334) | 78 (78) |
| 4 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 0.724 (0.724 to 0.724) | 277.5 | 0.14 | 0.7 | 1 | 38 | 0.120 | 0.038 | 6927 (6623) | 82 (82) | 5710 (5710) | 80 (80) |
| 5 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.986 (0.986 to 0.986) | 203.6 | 3.26 | 11.1 | 11 | 32 | 0.172 | 0.046 | 4907 (2283) | 98 (98) | 3848 (1338) | 78 (78) |
| 6 | onnx-asr 0.13.0 | unified, int8 | 8.847 (8.847 to 8.847) | 22.7 | 36.28 | 13.7 | 29 | 119 | 0.320 | 0.177 | 14436 (14396) | 131 (131) | 7702 (7702) | 2352 (2352) |
| 7 | sherpa-onnx 2.0.4+cuda12.cudnn9 | unified, int8 | 31.553 (31.553 to 31.553) | 6.4 | 9.44 | 1.0 | 1 | 186 | 0.379 | 0.297 | 13566 (13505) | 104 (104) | 7056 (7056) | 2352 (2352) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | | | | | | | |

### Parakeet Unified English 0.6B, GPU, greedy: long  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.175 (0.175 to 0.175) | 2090.8 | 0.07 | 2.5 | 8 | 4 | 0.011 | 0.006 | 2210 (2170) | 15 (15) | 1734 (1734) | 82 (82) |
| 2 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 0.620 (0.620 to 0.620) | 590.8 | 0.59 | 5.8 | 16 | 14 | 0.539 | 0.090 | 12046 (12004) | 217 (217) | 7614 (7614) | 90 (90) |
| 3 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 1.257 (1.257 to 1.257) | 291.1 | 2.59 | 12.6 | 13 | 21 | 0.172 | 0.046 | 4907 (2293) | 98 (98) | 3848 (1338) | 78 (78) |
| 4 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 2.359 (2.359 to 2.359) | 155.2 | 0.36 | 0.9 | 1 | 37 | 0.120 | 0.038 | 6927 (6597) | 82 (82) | 5728 (5728) | 80 (80) |
| 5 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 7.419 (7.419 to 7.419) | 49.3 | 1.12 | 0.9 | 1 | 113 | 0.260 | 0.016 | 11734 (10856) | 80 (80) | 5014 (4296) | 78 (78) |
| 6 | onnx-asr 0.13.0 | unified, int8 | 13.113 (13.113 to 13.113) | 27.9 | 27.88 | 13.0 | 29 | 105 | 0.320 | 0.177 | 18693 (18629) | 132 (132) | 11798 (11798) | 2352 (2352) |
| 7 | sherpa-onnx 2.0.4+cuda12.cudnn9 | unified, int8 | 36.848 (36.848 to 36.848) | 9.9 | 6.05 | 1.0 | 1 | 129 | 0.379 | 0.297 | 22072 (21986) | 105 (105) | 15248 (15248) | 2352 (2352) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | | | | | | | |

### Parakeet Unified English 0.6B, GPU, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 0.150 (0.148 to 0.152) | 0.261 | 7523 (7523) | 79 (79) | 1116 (1116) | 78 (78) |
| 2 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.278 (0.274 to 0.283) | 0.011 | 1446 (1446) | 15 (15) | 1306 (1306) | 78 (78) |
| 3 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 0.378 (0.377 to 0.379) | 0.120 | 2418 (2038) | 81 (81) | 1302 (1302) | 78 (78) |
| 4 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.629 (0.623 to 0.635) | 0.175 | 2134 (1975) | 96 (96) | 1122 (1100) | 78 (78) |
| 5 | onnx-asr 0.13.0 | unified, int8 | 1.724 (1.724 to 1.724) | 0.329 | 2367 (2367) | 130 (130) | 614 (614) | 112 (112) |
| 6 | sherpa-onnx 2.0.4+cuda12.cudnn9 | unified, int8 | 2.220 (2.212 to 2.229) | 0.380 | 2122 (2122) | 104 (104) | 530 (530) | 112 (112) |
| 7 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 12.725 (12.709 to 12.741) | 0.498 | 9552 (9552) | 215 (215) | 5228 (5228) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | |

### Parakeet Unified English 0.6B, GPU, greedy: start cold (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 0.139 (0.139 to 0.139) | 0.465 | 7523 (7523) | 79 (79) | 1116 (1116) | 78 (78) |
| 2 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.432 (0.432 to 0.432) | 0.011 | 1454 (1454) | 15 (15) | 1306 (1306) | 78 (78) |
| 3 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 0.710 (0.710 to 0.710) | 0.124 | 2416 (2034) | 81 (81) | 1302 (1302) | 78 (78) |
| 4 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 1.429 (1.429 to 1.429) | 0.163 | 2134 (1974) | 96 (96) | 1122 (1097) | 78 (78) |
| 5 | onnx-asr 0.13.0 | unified, int8 | 1.929 (1.929 to 1.929) | 0.356 | 2362 (2362) | 130 (130) | 614 (614) | 112 (112) |
| 6 | sherpa-onnx 2.0.4+cuda12.cudnn9 | unified, int8 | 2.397 (2.397 to 2.397) | 0.382 | 2120 (2120) | 104 (104) | 530 (530) | 112 (112) |
| 7 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 13.279 (13.279 to 13.279) | 0.405 | 8212 (8212) | 215 (215) | 5226 (5226) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | |

### Parakeet Unified English 0.6B, GPU, greedy: start , 4 callers (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 0.139 (0.139 to 0.139) | 0.250 | 7525 (7525) | 79 (79) | 1116 (1116) | 78 (78) |
| 2 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 0.254 (0.254 to 0.254) | 0.009 | 1421 (1421) | 15 (15) | 1274 (1274) | 78 (78) |
| 3 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 0.373 (0.373 to 0.373) | 0.119 | 2417 (2038) | 81 (81) | 1302 (1302) | 78 (78) |
| 4 | onnx-asr 0.13.0 | unified, int8 | 1.732 (1.732 to 1.732) | 0.425 | 2329 (2329) | 130 (130) | 614 (614) | 112 (112) |
| 5 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 1.834 (1.834 to 1.834) | 0.214 | 4344 (4176) | 96 (96) | 3218 (3194) | 78 (78) |
| 6 | sherpa-onnx 2.0.4+cuda12.cudnn9 | unified, int8 | 2.202 (2.202 to 2.202) | 0.379 | 2124 (2124) | 104 (104) | 530 (530) | 112 (112) |
| 7 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 12.138 (12.138 to 12.138) | 0.512 | 9535 (9535) | 215 (215) | 5228 (5228) | 88 (88) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | |

### Parakeet Unified English 0.6B, GPU, greedy: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 2.674 (2.674 to 2.674) | 1157.2 | 5 | 9 | 2.26 | 0.25 | 4.9 | 8 | 12 | 0.010 | 0.006 | 1876 (1680) | 15 (15) | 1471 (1471) | 80 (80) |
| 2 | nemo-speech.cpp 0.4.0 | nemo-speech-unified-q8_0.gguf, Q8_0 | 9.139 (9.139 to 9.139) | 338.6 | 15 | 46 | 2.22 | 0.18 | 1.0 | 1 | 24 | 0.262 | 0.017 | 9742 (9537) | 80 (80) | 1946 (1946) | 78 (78) |
| 3 | parakeet.cpp 0.6.1 | parakeet.cpp-unified-q8_0.gguf, Q8_0 | 18.617 (18.617 to 18.617) | 166.2 | 35 | 79 | 2.24 | 0.36 | 1.0 | 1 | 37 | 0.120 | 0.038 | 3695 (3101) | 82 (82) | 1930 (1930) | 80 (80) |
| 4 | transcribe.cpp 0.6.0 | parakeet-unified-en-0.6b-Q8_0.gguf, Q8_0 | 23.703 (23.703 to 23.703) | 130.5 | 45 | 103 | 2.23 | 3.40 | 7.4 | 7 | 23 | 0.178 | 0.045 | 2585 (2040) | 98 (98) | 1238 (1108) | 78 (78) |
| 5 | nemo 3.1.0 | parakeet-unified-en-0.6b.nemo, f32 on the CPU, bf16 on the GPU | 44.880 (44.880 to 44.880) | 68.9 | 85 | 191 | 2.25 | 13.24 | 15.2 | 16 | 48 | 0.457 | 0.091 | 10317 (10121) | 216 (216) | 5754 (5754) | 88 (88) |
| 6 | onnx-asr 0.13.0 | unified, int8 | 110.753 (110.753 to 110.753) | 27.9 | 207 | 459 | 2.48 | 41.64 | 19.4 | 31 | 68 | 0.339 | 0.176 | 3438 (3232) | 131 (131) | 1022 (1022) | 304 (304) |
| 7 | sherpa-onnx 2.0.4+cuda12.cudnn9 | unified, int8 | 201.800 (201.800 to 201.800) | 15.3 | 343 | 1098 | 2.32 | 3.91 | 1.0 | 1 | 70 | 0.381 | 0.298 | 3706 (3490) | 104 (104) | 1426 (1426) | 304 (304) |
| | whisper.cpp | unsupported: it reads Whisper and Parakeet TDT, and Unified is an RNN-T model ([source](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-parakeet-to-ggml.py)) | | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | | |
| | transformers | unsupported: the model is published as a .nemo file only, and 5.27.1 has no converter for it ([source](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/main)) | | | | | | | | | | | | | | | |
| | audio.cpp | unsupported: its Parakeet family is TDT; Unified is an RNN-T model and not in its list ([source](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/asr.md)) | | | | | | | | | | | | | | | |
| | wavo | unsupported: its own answer to the file: stt.parakeet.head_kind is "rnnt", only ["tdt"] supported ([source](https://github.com/vladkens/wavo/blob/v0.10.0/docs/models.md)) | | | | | | | | | | | | | | | |

### Parakeet TDT 0.6B v3, CPU, 16 threads, greedy: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.641 (0.639 to 0.655) | 211.2 | 24 | 63 | 4.50 | 15.9 | 16 | 0.061 | 0.035 | 296 (282) | 829 (829) |
| 2 | onnx-asr 0.13.0 | parakeet-v3, int8 on the CPU, f16 on the GPU | 2.293 (2.241 to 2.299) | 59.1 | 99 | 194 | 21.89 | 21.5 | 31 | 0.102 | 0.101 | 1081 (1051) | 16 (16) |
| 3 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 2.945 (2.722 to 3.022) unstable | 46.0 | 127 | 274 | 19.65 | 15.1 | 15 | 0.164 | 0.130 | 672 (408) | 723 (723) |
| 4 | sherpa-onnx 2.0.4 | parakeet-v3, int8 on the CPU, f32 on the GPU | 3.149 (3.125 to 3.184) | 43.0 | 136 | 285 | 31.66 | 22.8 | 46 | 0.130 | 0.113 | 984 (970) | 12 (12) |
| 5 | whisper.cpp 1.9.6-dev | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 3.384 (3.379 to 3.443) | 40.0 | 127 | 358 | 23.97 | 16.0 | 16 | 0.142 | 0.130 | 1348 (1338) | 2 (2) |
| 6 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 3.525 (3.496 to 3.611) | 38.4 | 125 | 380 | 24.94 | 16.0 | 16 | 0.149 | 0.147 | 1095 (1067) | 2 (2) |
| 7 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 4.624 (4.582 to 4.643) | 29.3 | 170 | 499 | 16.38 | 8.0 | 8 | 0.586 | 0.202 | 3190 (3179) | 562 (562) |
| 8 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 5.069 (5.057 to 5.172) | 26.7 | 223 | 523 | 35.78 | 15.9 | 16 | 0.201 | 0.133 | 2984 (2914) | 831 (6) |
| 9 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 5.786 (5.770 to 5.807) | 23.4 | 267 | 467 | 41.06 | 16.0 | 16 | 0.332 | 0.270 | 4213 (4212) | 143 (143) |
| 10 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 6.013 (6.001 to 6.268) | 22.5 | 271 | 479 | 42.58 | 16.0 | 16 | 0.327 | 0.277 | 10060 (9505) | 187 (187) |
| 11 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 14.457 (14.411 to 14.478) | 9.4 | 709 | 876 | 32.44 | 5.1 | 5 | 0.734 | 0.753 | 798 (759) | 8 (8) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |

### Parakeet TDT 0.6B v3, CPU, 16 threads, greedy: folder  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | onnx-asr 0.13.0 | parakeet-v3, int8 on the CPU, f16 on the GPU | 6.718 (6.718 to 6.718) | 29.9 | 30.60 | 15.2 | 16 | 0.107 | 0.098 | 7384 (7270) | 16 (16) |
| 2 | sherpa-onnx 2.0.4 | parakeet-v3, int8 on the CPU, f32 on the GPU | 8.901 (8.901 to 8.901) | 22.6 | 41.79 | 15.7 | 16 | 0.133 | 0.129 | 7250 (7186) | 12 (12) |
| 3 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 10.020 (10.020 to 10.020) | 20.0 | 47.74 | 15.9 | 16 | 0.280 | 0.259 | 13290 (12994) | 187 (187) |
| 4 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 10.408 (10.408 to 10.408) | 19.3 | 49.62 | 16.0 | 16 | 0.369 | 0.268 | 8546 (4983) | 143 (143) |
| 5 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 11.441 (11.441 to 11.441) | 17.6 | 53.04 | 15.5 | 16 | 0.177 | 0.134 | 3255 (495) | 723 (723) |
| 6 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 14.794 (14.794 to 14.794) | 13.6 | 69.58 | 15.7 | 16 | 0.153 | 0.148 | 5470 (5171) | 2 (2) |
| | trit | not measured: no batch mode on CPU | | | | | | | | | |
| | whisper.cpp | not measured: no batch mode on CPU | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | nemo-speech.cpp | not measured: no batch mode on CPU | | | | | | | | | |
| | audio.cpp | not measured: no batch mode on CPU | | | | | | | | | |
| | wavo | not measured: no batch mode on CPU | | | | | | | | | |

### Parakeet TDT 0.6B v3, CPU, 16 threads, greedy: long  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 1.547 (1.547 to 1.547) | 236.6 | 3.75 | 14.8 | 15 | 0.244 | 0.037 | 679 (651) | 829 (829) |
| 2 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 6.554 (6.554 to 6.554) | 55.9 | 17.11 | 15.9 | 16 | 0.280 | 0.259 | 13290 (13204) | 187 (187) |
| 3 | onnx-asr 0.13.0 | parakeet-v3, int8 on the CPU, f16 on the GPU | 8.334 (8.334 to 8.334) | 43.9 | 19.17 | 14.0 | 16 | 0.107 | 0.098 | 7657 (7273) | 16 (16) |
| 4 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 8.844 (8.844 to 8.844) | 41.4 | 22.69 | 15.7 | 16 | 0.177 | 0.134 | 3255 (497) | 723 (723) |
| 5 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 10.539 (10.539 to 10.539) | 34.7 | 18.45 | 10.7 | 11 | 0.753 | 0.715 | 869 (776) | 8 (8) |
| 5 | sherpa-onnx 2.0.4 | parakeet-v3, int8 on the CPU, f32 on the GPU | 10.665 (10.665 to 10.665) | 34.3 | 24.87 | 14.2 | 16 | 0.133 | 0.129 | 7284 (7191) | 12 (12) |
| 7 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 11.261 (11.261 to 11.261) | 32.5 | 25.51 | 13.8 | 16 | 0.153 | 0.148 | 5470 (5172) | 2 (2) |
| 8 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 20.254 (20.254 to 20.254) | 18.1 | 52.97 | 16.0 | 16 | 0.369 | 0.268 | 8546 (5236) | 143 (143) |
| 9 | whisper.cpp 1.9.6-dev | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 30.952 (30.952 to 30.952) | 11.8 | 80.80 | 15.9 | 16 | 0.141 | 0.130 | 4858 (4775) | 2 (2) |
| 10 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 35.080 (35.080 to 35.080) | 10.4 | 45.71 | 7.9 | 8 | 0.252 | 0.204 | 8956 (8846) | 597 (597) |
| 11 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 68.142 (68.142 to 68.142) | 5.4 | 134.80 | 12.1 | 16 | 0.208 | 0.137 | 51865 (51740) | 756 (0) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | |

### Parakeet TDT 0.6B v3, CPU, 16 threads, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.026 (0.022 to 0.031) unstable | 0.255 | 179 (179) | 829 (829) |
| 1 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 0.027 (0.027 to 0.028) | 0.263 | 2947 (2947) | 559 (559) |
| 3 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 0.318 (0.277 to 0.359) unstable | 0.157 | 959 (959) | 1 (1) |
| 3 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.353 (0.319 to 0.386) unstable | 0.176 | 592 (398) | 722 (722) |
| 3 | whisper.cpp 1.9.6-dev | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 0.389 (0.379 to 0.398) unstable | 0.141 | 1236 (1236) | 2 (2) |
| 3 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.484 (0.135 to 0.833) unstable | 0.744 | 769 (762) | 9 (9) |
| 7 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 1.256 (1.249 to 1.264) | 0.206 | 2632 (2059) | 778 (5) |
| 7 | onnx-asr 0.13.0 | parakeet-v3, int8 on the CPU, f16 on the GPU | 1.337 (1.190 to 1.484) unstable | 0.106 | 914 (914) | 15 (15) |
| 7 | sherpa-onnx 2.0.4 | parakeet-v3, int8 on the CPU, f32 on the GPU | 1.494 (1.207 to 1.781) unstable | 0.132 | 832 (832) | 12 (12) |
| 10 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 6.063 (4.879 to 7.246) unstable | 0.352 | 4013 (4013) | 143 (143) |
| 11 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 17.102 (16.857 to 17.347) | 0.861 | 10046 (9179) | 187 (187) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |

### Parakeet TDT 0.6B v3, CPU, 16 threads, greedy: start cold (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 0.015 (0.015 to 0.015) | 0.586 | 2948 (2948) | 559 (559) |
| 2 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.033 (0.033 to 0.033) | 0.061 | 176 (176) | 829 (829) |
| 3 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 0.528 (0.528 to 0.528) | 0.149 | 960 (960) | 1 (1) |
| 4 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.545 (0.545 to 0.545) | 0.164 | 593 (398) | 722 (722) |
| 5 | whisper.cpp 1.9.6-dev | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 0.660 (0.660 to 0.660) | 0.142 | 1236 (1236) | 2 (2) |
| 6 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.786 (0.786 to 0.786) | 0.734 | 768 (759) | 8 (8) |
| 7 | onnx-asr 0.13.0 | parakeet-v3, int8 on the CPU, f16 on the GPU | 1.312 (1.312 to 1.312) | 0.102 | 914 (914) | 15 (15) |
| 7 | sherpa-onnx 2.0.4 | parakeet-v3, int8 on the CPU, f32 on the GPU | 1.339 (1.339 to 1.339) | 0.130 | 833 (833) | 12 (12) |
| 9 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 1.981 (1.981 to 1.981) | 0.201 | 2984 (2058) | 831 (5) |
| 10 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 5.055 (5.055 to 5.055) | 0.332 | 4009 (4009) | 143 (143) |
| 11 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 19.635 (19.635 to 19.635) | 0.327 | 10060 (9193) | 186 (186) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |

### Parakeet TDT 0.6B v3, CPU, 4 threads, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.027 (0.027 to 0.027) | 0.295 | 64 (64) | 829 (829) |
| 2 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 0.157 (0.157 to 0.157) | 0.284 | 959 (959) | 1 (1) |
| 3 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.351 (0.351 to 0.351) | 0.361 | 590 (398) | 722 (722) |
| 4 | whisper.cpp 1.9.6-dev | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 0.380 (0.380 to 0.380) | 0.340 | 1235 (1235) | 2 (2) |
| 5 | onnx-asr 0.13.0 | parakeet-v3, int8 on the CPU, f16 on the GPU | 1.088 (1.088 to 1.088) | 0.115 | 896 (896) | 15 (15) |
| 6 | sherpa-onnx 2.0.4 | parakeet-v3, int8 on the CPU, f32 on the GPU | 1.165 (1.165 to 1.165) | 0.145 | 825 (825) | 12 (12) |
| 7 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 1.200 (1.200 to 1.200) | 0.386 | 2447 (2057) | 810 (5) |
| 8 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 5.044 (5.044 to 5.044) | 0.493 | 3599 (3599) | 143 (143) |
| 9 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 17.393 (17.393 to 17.393) | 0.439 | 9644 (8767) | 186 (186) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | |
| | nemo-speech.cpp | not measured: the engine has no such setting for this model | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | |

### Parakeet TDT 0.6B v3, CPU, 4 threads, greedy: threads  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.697 (0.697 to 0.697) | 75.7 | 66 | 190 | 3.15 | 4.0 | 4 | 0.295 | 0.091 | 120 (108) | 829 (829) |
| 2 | onnx-asr 0.13.0 | parakeet-v3, int8 on the CPU, f16 on the GPU | 0.967 (0.966 to 0.968) | 54.5 | 90 | 254 | 5.21 | 4.7 | 7 | 0.115 | 0.107 | 1041 (1033) | 16 (16) |
| 3 | sherpa-onnx 2.0.4 | parakeet-v3, int8 on the CPU, f32 on the GPU | 1.310 (1.302 to 1.320) | 40.3 | 124 | 356 | 7.23 | 4.9 | 5 | 0.145 | 0.138 | 968 (962) | 12 (12) |
| 4 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 2.776 (2.760 to 2.845) | 19.0 | 264 | 776 | 12.50 | 4.0 | 4 | 0.361 | 0.313 | 641 (403) | 723 (723) |
| 5 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 2.883 (2.872 to 2.909) | 18.3 | 263 | 842 | 13.08 | 4.0 | 4 | 0.284 | 0.276 | 1046 (1028) | 2 (2) |
| 6 | whisper.cpp 1.9.6-dev | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 3.481 (3.472 to 3.487) | 15.2 | 323 | 1001 | 15.93 | 4.0 | 4 | 0.340 | 0.332 | 1306 (1302) | 2 (2) |
| 7 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 3.732 (3.727 to 3.755) | 14.1 | 356 | 923 | 16.99 | 4.0 | 4 | 0.493 | 0.426 | 3721 (3721) | 143 (143) |
| 7 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 3.762 (3.754 to 3.774) | 14.0 | 362 | 934 | 17.08 | 4.0 | 4 | 0.439 | 0.424 | 9644 (8880) | 187 (187) |
| 9 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 3.952 (3.916 to 3.998) | 13.3 | 371 | 1101 | 17.92 | 4.0 | 4 | 0.386 | 0.330 | 2595 (2589) | 810 (6) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | |
| | nemo-speech.cpp | not measured: the engine has no such setting for this model | | | | | | | | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | | | | | | | | |

### Parakeet TDT 0.6B v3, CPU, 16 threads, greedy: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 6.933 (6.933 to 6.933) | 196.0 | 30 | 81 | 2.39 | 4.87 | 15.9 | 16 | 0.265 | 0.036 | 451 (341) | 829 (829) |
| 2 | onnx-asr 0.13.0 | parakeet-v3, int8 on the CPU, f16 on the GPU | 23.323 (23.323 to 23.323) | 58.3 | 97 | 230 | 2.34 | 22.23 | 21.6 | 31 | 0.104 | 0.097 | 1429 (1319) | 16 (16) |
| 3 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 28.042 (28.042 to 28.042) | 48.5 | 105 | 369 | 2.37 | 18.64 | 15.1 | 15 | 0.174 | 0.130 | 862 (409) | 723 (723) |
| 4 | sherpa-onnx 2.0.4 | parakeet-v3, int8 on the CPU, f32 on the GPU | 30.523 (30.523 to 30.523) | 44.5 | 135 | 324 | 2.50 | 30.83 | 22.9 | 46 | 0.130 | 0.114 | 1348 (1244) | 12 (12) |
| 5 | whisper.cpp 1.9.6-dev | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 34.497 (34.497 to 34.497) | 39.4 | 133 | 415 | 2.39 | 24.56 | 16.1 | 16 | 0.141 | 0.131 | 1480 (1392) | 2 (2) |
| 6 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 35.775 (35.775 to 35.775) | 38.0 | 141 | 426 | 2.34 | 25.25 | 16.0 | 16 | 0.161 | 0.148 | 1246 (1129) | 2 (2) |
| 7 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 45.955 (45.955 to 45.955) | 29.6 | 179 | 599 | 2.37 | 32.46 | 16.0 | 16 | 0.204 | 0.133 | 3514 (3420) | 778 (6) |
| 7 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 45.977 (45.977 to 45.977) | 29.6 | 168 | 562 | 2.34 | 16.23 | 8.0 | 8 | 0.275 | 0.203 | 3412 (3298) | 566 (566) |
| 9 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 57.194 (57.194 to 57.194) | 23.8 | 243 | 563 | 2.37 | 40.34 | 16.0 | 16 | 1.441 | 0.310 | 10046 (9729) | 187 (187) |
| 9 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 57.205 (57.205 to 57.205) | 23.8 | 250 | 513 | 2.37 | 40.35 | 16.0 | 16 | 0.336 | 0.239 | 4675 (4581) | 143 (143) |
| 11 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 145.245 (145.245 to 145.245) | 9.4 | 713 | 928 | 2.31 | 31.72 | 4.9 | 5 | 0.736 | 0.713 | 818 (792) | 9 (9) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |

### Parakeet TDT 0.6B v3, GPU, greedy: callers , 4 callers (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.157 (0.157 to 0.157) | 1281.6 | 18 | 26 | 0.23 | 4.3 | 7 | 10 | 0.010 | 0.006 | 1997 (1978) | 15 (15) | 1474 (1474) | 80 (80) |
| 2 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 0.518 (0.518 to 0.518) | 387.5 | 65 | 85 | 1.41 | 1.2 | 1 | 70 | 0.100 | 0.023 | 21248 (20849) | 929 (100) | 18624 (18624) | 80 (80) |
| 3 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 0.653 (0.653 to 0.653) | 307.6 | 80 | 111 | 0.13 | 0.6 | 3 | 25 | 0.250 | 0.013 | 8141 (8141) | 80 (80) | 1524 (1524) | 78 (78) |
| 4 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 0.918 (0.918 to 0.918) | 218.7 | 109 | 179 | 0.35 | 1.1 | 1 | 35 | 0.117 | 0.033 | 2979 (2939) | 82 (82) | 1756 (1756) | 80 (80) |
| 5 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 1.054 (1.054 to 1.054) | 190.6 | 118 | 182 | 0.97 | 2.6 | 3 | 39 | 0.087 | 0.173 | 1216 (1209) | 30 (30) | 1088 (1088) | 27 (27) |
| 5 | onnx-asr 0.13.0 | v3-onnx-fp16, int8 on the CPU, f16 on the GPU | 1.062 (1.062 to 1.062) | 189.1 | 111 | 240 | 1.17 | 3.3 | 3 | 40 | 0.493 | 0.030 | 4839 (4836) | 144 (144) | 2996 (2996) | 80 (80) |
| 7 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 1.489 (1.489 to 1.489) | 134.9 | 161 | 273 | 5.04 | 10.0 | 10 | 31 | 0.217 | 0.092 | 5377 (4483) | 98 (98) | 3512 (3292) | 78 (78) |
| 8 | sherpa-onnx 2.0.4+cuda12.cudnn9 | parakeet-v3-f32, int8 on the CPU, f32 on the GPU | 30.295 (30.295 to 30.295) | 6.6 | 3654 | 4932 | 14.86 | 1.5 | 2 | 832 | 1.666 | 1.079 | 6322 (6316) | 145 (145) | 4896 (4896) | 80 (80) |
| | whisper.cpp | failed: RuntimeError: parakeet_full is "not thread safe for same context" (parakeet.h, v1.9.6) | | | | | | | | | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | transformers | failed: RuntimeError: AttributeError("'ParakeetForTDT' object has no attribute '_step_durations'") | | | | | | | | | | | | | | |
| | nemo | failed: RuntimeError: ValueError('Cannot unfreeze partially without first freezing the module with `freeze()`') | | | | | | | | | | | | | | |

### Parakeet TDT 0.6B v3, GPU, greedy: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.117 (0.116 to 0.118) | 1155.1 | 5 | 8 | 0.26 | 5.0 | 8 | 8 | 0.009 | 0.007 | 1659 (1649) | 15 (15) | 1395 (1387) | 78 (78) |
| 2 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 0.234 (0.224 to 0.302) unstable | 579.8 | 10 | 20 | 0.11 | 1.0 | 1 | 16 | 0.466 | 0.014 | 8460 (8458) | 79 (79) | 1762 (1762) | 78 (78) |
| 3 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 0.494 (0.493 to 0.498) | 274.1 | 23 | 35 | 0.24 | 1.1 | 1 | 25 | 0.158 | 0.024 | 3780 (3402) | 894 (100) | 2282 (2278) | 80 (80) |
| 4 | whisper.cpp 1.9.6 | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 0.659 (0.655 to 0.661) | 205.5 | 30 | 49 | 0.39 | 1.3 | 1 | 26 | 0.131 | 0.030 | 2467 (2372) | 125 (125) | 1260 (1252) | 78 (78) |
| 4 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 0.668 (0.665 to 0.687) | 202.5 | 30 | 49 | 0.30 | 1.0 | 1 | 30 | 0.120 | 0.033 | 2700 (2698) | 81 (81) | 1674 (1674) | 80 (80) |
| 6 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 0.917 (0.908 to 0.917) | 147.7 | 44 | 51 | 6.38 | 15.7 | 16 | 22 | 0.614 | 0.045 | 8369 (5279) | 222 (222) | 5320 (2140) | 88 (88) |
| 7 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 1.124 (1.116 to 1.165) | 120.5 | 49 | 88 | 4.62 | 9.0 | 9 | 24 | 0.149 | 0.050 | 2306 (2045) | 97 (97) | 1202 (1118) | 78 (78) |
| 8 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 1.341 (1.330 to 1.519) unstable | 100.9 | 60 | 110 | 1.10 | 1.9 | 2 | 49 | 0.071 | 0.195 | 1244 (1238) | 31 (31) | 1130 (1130) | 25 (25) |
| 9 | onnx-asr 0.13.0 | v3-onnx-fp16, int8 on the CPU, f16 on the GPU | 1.556 (1.527 to 1.624) unstable | 87.0 | 74 | 109 | 1.50 | 2.2 | 2 | 28 | 0.336 | 0.031 | 4641 (4639) | 144 (144) | 2820 (2820) | 80 (80) |
| 10 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 1.811 (1.807 to 1.920) unstable | 74.8 | 80 | 145 | 12.85 | 15.9 | 16 | 46 | 0.429 | 0.089 | 5977 (5976) | 173 (173) | 1842 (1842) | 88 (88) |
| 11 | sherpa-onnx 2.0.4+cuda12.cudnn9 | parakeet-v3-f32, int8 on the CPU, f32 on the GPU | 18.021 (18.002 to 19.757) unstable | 7.5 | 892 | 943 | 8.02 | 1.0 | 1 | 625 | 1.406 | 1.125 | 5030 (5026) | 145 (145) | 3677 (3669) | 80 (80) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |

### Parakeet TDT 0.6B v3, GPU, greedy: files 48000 (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.107 (0.107 to 0.107) | 852.4 | 6 | 26 | 0.36 | 5.1 | 8 | 11 | 0.010 | 0.006 | 1750 (1750) | 15 (15) | 1462 (1462) | 80 (80) |
| 2 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 0.224 (0.224 to 0.224) | 408.1 | 15 | 41 | 0.14 | 1.0 | 1 | 17 | 0.249 | 0.014 | 7689 (7689) | 79 (79) | 1278 (1278) | 78 (78) |
| 3 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 0.317 (0.317 to 0.317) | 288.4 | 23 | 47 | 0.21 | 1.0 | 1 | 24 | 0.143 | 0.022 | 4004 (3314) | 926 (100) | 2192 (2144) | 80 (80) |
| 4 | whisper.cpp 1.9.6 | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 0.414 (0.414 to 0.414) | 220.6 | 30 | 67 | 0.39 | 1.4 | 1 | 26 | 0.130 | 0.030 | 2340 (2325) | 125 (125) | 1204 (1162) | 78 (78) |
| 4 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 0.421 (0.421 to 0.421) | 216.9 | 29 | 74 | 0.28 | 1.0 | 1 | 30 | 0.117 | 0.032 | 2556 (2556) | 82 (82) | 1642 (1642) | 80 (80) |
| 6 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 0.763 (0.763 to 0.763) | 119.6 | 61 | 83 | 7.92 | 15.8 | 16 | 25 | 1.984 | 0.044 | 8371 (5224) | 222 (222) | 5312 (2102) | 90 (90) |
| 6 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.772 (0.772 to 0.772) | 118.3 | 57 | 125 | 4.68 | 9.2 | 9 | 34 | 0.176 | 0.054 | 2193 (1958) | 98 (98) | 1198 (1110) | 78 (78) |
| 8 | onnx-asr 0.13.0 | v3-onnx-fp16, int8 on the CPU, f16 on the GPU | 0.857 (0.857 to 0.857) | 106.6 | 69 | 117 | 1.13 | 2.0 | 2 | 48 | 0.498 | 0.031 | 4668 (4662) | 144 (144) | 2844 (2844) | 80 (80) |
| 9 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.926 (0.926 to 0.926) | 98.6 | 68 | 153 | 0.89 | 1.5 | 2 | 57 | 0.066 | 0.176 | 1212 (1212) | 31 (31) | 1092 (1092) | 25 (25) |
| 10 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 1.185 (1.185 to 1.185) | 77.0 | 85 | 198 | 12.47 | 16.0 | 16 | 51 | 0.751 | 0.086 | 5976 (5974) | 173 (173) | 1802 (1802) | 88 (88) |
| 11 | sherpa-onnx 2.0.4+cuda12.cudnn9 | parakeet-v3-f32, int8 on the CPU, f32 on the GPU | 12.688 (12.688 to 12.688) | 7.2 | 883 | 1461 | 7.27 | 0.9 | 1 | 680 | 1.792 | 1.201 | 5031 (5025) | 145 (145) | 3662 (3660) | 80 (80) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | |

### Parakeet TDT 0.6B v3, GPU, greedy: folder  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.171 (0.171 to 0.171) | 1172.4 | 0.18 | 3.6 | 8 | 4 | 0.010 | 0.006 | 1764 (1758) | 15 (15) | 1474 (1474) | 80 (80) |
| 2 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 0.377 (0.377 to 0.377) | 533.2 | 1.00 | 8.9 | 16 | 13 | 1.984 | 0.044 | 8371 (5466) | 223 (223) | 5312 (2088) | 90 (90) |
| 3 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 0.433 (0.433 to 0.433) | 464.2 | 0.13 | 1.0 | 1 | 17 | 0.249 | 0.014 | 7761 (7740) | 79 (79) | 1282 (1282) | 78 (78) |
| 4 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 0.633 (0.633 to 0.633) | 317.2 | 0.13 | 0.7 | 1 | 37 | 0.117 | 0.032 | 6956 (6655) | 82 (82) | 5742 (5742) | 80 (80) |
| 5 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 0.700 (0.700 to 0.700) | 286.8 | 0.20 | 1.0 | 1 | 25 | 0.143 | 0.022 | 4004 (3394) | 926 (100) | 2286 (2286) | 80 (80) |
| 6 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 0.791 (0.791 to 0.791) | 254.0 | 2.36 | 10.0 | 16 | 19 | 0.751 | 0.086 | 8110 (8108) | 174 (174) | 3758 (3758) | 88 (88) |
| 6 | onnx-asr 0.13.0 | v3-onnx-fp16, int8 on the CPU, f16 on the GPU | 0.807 (0.807 to 0.807) | 248.8 | 0.39 | 1.6 | 2 | 37 | 0.498 | 0.031 | 10612 (10572) | 145 (145) | 8476 (8476) | 80 (80) |
| 8 | whisper.cpp 1.9.6 | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 0.934 (0.934 to 0.934) | 215.1 | 0.29 | 1.1 | 1 | 27 | 0.130 | 0.030 | 2459 (2444) | 125 (125) | 1268 (1268) | 78 (78) |
| 9 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 1.262 (1.262 to 1.262) | 159.1 | 4.55 | 12.1 | 12 | 40 | 0.176 | 0.054 | 4952 (2371) | 98 (98) | 3902 (1346) | 78 (78) |
| 10 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 2.328 (2.328 to 2.328) | 86.3 | 0.98 | 1.4 | 1 | 65 | 0.066 | 0.176 | 1216 (1213) | 31 (31) | 1092 (1092) | 25 (25) |
| 11 | sherpa-onnx 2.0.4+cuda12.cudnn9 | parakeet-v3-f32, int8 on the CPU, f32 on the GPU | 2.573 (2.573 to 2.573) | 78.1 | 0.56 | 0.7 | 1 | 91 | 1.792 | 1.201 | 11466 (11409) | 145 (145) | 9804 (9804) | 80 (80) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |

### Parakeet TDT 0.6B v3, GPU, greedy: long  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 0.155 (0.155 to 0.155) | 2366.4 | 0.38 | 15.0 | 16 | 1 | 1.984 | 0.044 | 8371 (6896) | 223 (223) | 5312 (3616) | 90 (90) |
| 2 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.166 (0.166 to 0.166) | 2211.3 | 0.04 | 1.3 | 1 | 3 | 0.010 | 0.006 | 2150 (2121) | 15 (15) | 1734 (1734) | 82 (82) |
| 3 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 0.599 (0.599 to 0.599) | 611.2 | 0.14 | 1.4 | 1 | 23 | 0.143 | 0.022 | 6768 (6593) | 926 (100) | 5312 (5312) | 80 (80) |
| 4 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 1.153 (1.153 to 1.153) | 317.5 | 0.17 | 0.9 | 1 | 69 | 0.249 | 0.014 | 10804 (10624) | 79 (79) | 4192 (4192) | 78 (78) |
| 5 | whisper.cpp 1.9.6 | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 1.194 (1.194 to 1.194) | 306.7 | 0.30 | 1.6 | 2 | 42 | 0.130 | 0.030 | 6526 (6424) | 125 (125) | 5180 (5180) | 78 (78) |
| 6 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 1.604 (1.604 to 1.604) | 228.2 | 3.55 | 13.5 | 14 | 23 | 0.176 | 0.054 | 4952 (2333) | 98 (98) | 3902 (1346) | 78 (78) |
| 7 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 1.896 (1.896 to 1.896) | 193.1 | 0.63 | 2.0 | 2 | 36 | 0.066 | 0.176 | 1658 (1533) | 44 (44) | 1236 (1236) | 25 (25) |
| 8 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 2.289 (2.289 to 2.289) | 159.9 | 0.37 | 1.0 | 1 | 37 | 0.117 | 0.032 | 6956 (6625) | 82 (82) | 5758 (5758) | 80 (80) |
| 8 | onnx-asr 0.13.0 | v3-onnx-fp16, int8 on the CPU, f16 on the GPU | 2.316 (2.316 to 2.316) | 158.1 | 1.46 | 3.8 | 5 | 37 | 0.498 | 0.031 | 14883 (14819) | 145 (145) | 12572 (12572) | 80 (80) |
| 8 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 2.383 (2.383 to 2.383) | 153.6 | 1.03 | 2.6 | 3 | 40 | 0.751 | 0.086 | 8131 (7930) | 174 (174) | 3758 (3758) | 88 (88) |
| 11 | sherpa-onnx 2.0.4+cuda12.cudnn9 | parakeet-v3-f32, int8 on the CPU, f32 on the GPU | 6.430 (6.430 to 6.430) | 56.9 | 1.05 | 1.0 | 1 | 100 | 1.792 | 1.201 | 19975 (19893) | 146 (146) | 17996 (17996) | 80 (80) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | |

### Parakeet TDT 0.6B v3, GPU, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 0.150 (0.148 to 0.151) | 0.252 | 7534 (7534) | 79 (79) | 1128 (1128) | 78 (78) |
| 2 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.309 (0.303 to 0.314) | 0.067 | 1155 (1155) | 31 (31) | 809 (809) | 20 (20) |
| 2 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.317 (0.312 to 0.323) | 0.011 | 1498 (1498) | 15 (15) | 1338 (1338) | 78 (78) |
| 4 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 0.422 (0.412 to 0.432) | 0.117 | 2484 (1896) | 81 (81) | 1334 (1334) | 78 (78) |
| 5 | whisper.cpp 1.9.6 | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 0.576 (0.567 to 0.586) | 0.129 | 2332 (2332) | 125 (125) | 1144 (1144) | 78 (78) |
| 6 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.760 (0.694 to 0.825) unstable | 0.177 | 2195 (2023) | 96 (96) | 1132 (1108) | 78 (78) |
| 7 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 1.413 (1.397 to 1.429) | 0.144 | 3650 (3221) | 873 (100) | 2102 (2102) | 78 (78) |
| 8 | onnx-asr 0.13.0 | v3-onnx-fp16, int8 on the CPU, f16 on the GPU | 2.310 (2.248 to 2.373) unstable | 0.512 | 4348 (4348) | 137 (137) | 2792 (2792) | 80 (80) |
| 9 | sherpa-onnx 2.0.4+cuda12.cudnn9 | parakeet-v3-f32, int8 on the CPU, f32 on the GPU | 2.465 (2.428 to 2.502) | 1.779 | 4965 (4965) | 138 (138) | 3636 (3636) | 80 (80) |
| 10 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 6.008 (5.603 to 6.413) unstable | 0.740 | 5901 (5901) | 173 (173) | 1648 (1648) | 88 (88) |
| 11 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 18.437 (17.796 to 19.077) unstable | 1.303 | 8320 (5281) | 221 (221) | 5298 (1986) | 88 (88) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |

### Parakeet TDT 0.6B v3, GPU, greedy: start cold (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 0.133 (0.133 to 0.133) | 0.466 | 7470 (7470) | 79 (79) | 1128 (1128) | 78 (78) |
| 2 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.458 (0.458 to 0.458) | 0.009 | 1496 (1466) | 15 (15) | 1306 (1306) | 78 (78) |
| 3 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.608 (0.608 to 0.608) | 0.071 | 1157 (1157) | 30 (30) | 817 (817) | 16 (16) |
| 4 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 0.757 (0.757 to 0.757) | 0.120 | 2484 (2088) | 81 (81) | 1336 (1336) | 78 (78) |
| 5 | whisper.cpp 1.9.6 | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 0.826 (0.826 to 0.826) | 0.131 | 2334 (2334) | 125 (125) | 1144 (1144) | 78 (78) |
| 6 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 1.397 (1.397 to 1.397) | 0.149 | 1884 (1826) | 96 (96) | 1128 (1108) | 78 (78) |
| 7 | onnx-asr 0.13.0 | v3-onnx-fp16, int8 on the CPU, f16 on the GPU | 1.836 (1.836 to 1.836) | 0.336 | 4345 (4345) | 137 (137) | 2792 (2790) | 80 (80) |
| 8 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 2.245 (2.245 to 2.245) | 0.158 | 3780 (3223) | 894 (100) | 2101 (2101) | 78 (78) |
| 9 | sherpa-onnx 2.0.4+cuda12.cudnn9 | parakeet-v3-f32, int8 on the CPU, f32 on the GPU | 4.025 (4.025 to 4.025) | 1.406 | 4988 (4988) | 138 (138) | 3667 (3667) | 80 (80) |
| 10 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 5.717 (5.717 to 5.717) | 0.429 | 5896 (5896) | 173 (173) | 1652 (1648) | 88 (88) |
| 11 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 17.810 (17.810 to 17.810) | 0.614 | 8369 (5297) | 221 (221) | 5320 (1991) | 88 (88) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |

### Parakeet TDT 0.6B v3, GPU, greedy: start , 4 callers (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 0.168 (0.168 to 0.168) | 0.250 | 7533 (7533) | 79 (79) | 1128 (1128) | 78 (78) |
| 2 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.293 (0.293 to 0.293) | 0.087 | 1139 (1139) | 30 (30) | 809 (809) | 20 (20) |
| 3 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 0.304 (0.304 to 0.304) | 0.010 | 1461 (1461) | 15 (15) | 1306 (1306) | 78 (78) |
| 4 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 0.394 (0.394 to 0.394) | 0.117 | 2484 (2087) | 81 (81) | 1334 (1334) | 78 (78) |
| 5 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 1.300 (1.300 to 1.300) | 0.100 | 3540 (3223) | 903 (100) | 2102 (2102) | 78 (78) |
| 6 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 1.989 (1.989 to 1.989) | 0.217 | 4492 (4356) | 96 (96) | 3248 (3226) | 78 (78) |
| 7 | onnx-asr 0.13.0 | v3-onnx-fp16, int8 on the CPU, f16 on the GPU | 2.104 (2.104 to 2.104) | 0.493 | 4313 (4313) | 137 (137) | 2792 (2792) | 80 (80) |
| 8 | sherpa-onnx 2.0.4+cuda12.cudnn9 | parakeet-v3-f32, int8 on the CPU, f32 on the GPU | 2.365 (2.365 to 2.365) | 1.666 | 4972 (4972) | 138 (138) | 3644 (3644) | 80 (80) |
| 9 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 5.506 (5.506 to 5.506) | 0.734 | 5909 (5909) | 173 (173) | 1648 (1648) | 88 (88) |
| 10 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 17.748 (17.748 to 17.748) | 0.575 | 8304 (5226) | 221 (221) | 5312 (1986) | 88 (88) |
| | whisper.cpp | failed: RuntimeError: parakeet_full is "not thread safe for same context" (parakeet.h, v1.9.6) | | | | | | |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | |

### Parakeet TDT 0.6B v3, GPU, greedy: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 2.508 (2.508 to 2.508) | 1233.8 | 5 | 9 | 2.61 | 0.24 | 4.9 | 8 | 11 | 0.012 | 0.006 | 1952 (1718) | 15 (15) | 1506 (1506) | 80 (80) |
| 2 | nemo-speech.cpp 0.4.0 | parakeet-tdt-0.6b-v3.q8_0.gguf, Q8_0 | 6.682 (6.682 to 6.682) | 463.1 | 13 | 26 | 2.59 | 0.13 | 1.0 | 1 | 20 | 0.255 | 0.014 | 8939 (8730) | 79 (79) | 1614 (1614) | 78 (78) |
| 3 | audio.cpp 0.9.9 | parakeet-tdt-0.6b-v3-q8_0.gguf, Q8_0 | 8.977 (8.977 to 8.977) | 344.7 | 20 | 35 | 2.60 | 0.18 | 1.0 | 1 | 24 | 0.145 | 0.023 | 3712 (3514) | 873 (100) | 2376 (2376) | 80 (80) |
| 4 | whisper.cpp 1.9.6 | ggml-parakeet-tdt-0.6b-v3-q8_0.bin, Q8_0 | 13.921 (13.921 to 13.921) | 222.3 | 27 | 52 | 2.58 | 0.38 | 1.4 | 1 | 29 | 0.128 | 0.029 | 2686 (2453) | 126 (126) | 1350 (1350) | 78 (78) |
| 5 | parakeet.cpp 0.6.1 | p.gguf, Q8_0 | 14.550 (14.550 to 14.550) | 212.7 | 28 | 55 | 2.59 | 0.28 | 1.0 | 1 | 33 | 0.117 | 0.033 | 3108 (2871) | 81 (81) | 1784 (1784) | 80 (80) |
| 6 | nemo 3.1.0 | parakeet-tdt-0.6b-v3.nemo, f32 on the CPU, bf16 on the GPU | 22.067 (22.067 to 22.067) | 140.2 | 45 | 66 | 2.59 | 6.66 | 15.6 | 16 | 22 | 0.621 | 0.045 | 8320 (5404) | 222 (222) | 5298 (2050) | 88 (88) |
| 7 | onnx-asr 0.13.0 | v3-onnx-fp16, int8 on the CPU, f16 on the GPU | 24.472 (24.472 to 24.472) | 126.4 | 41 | 113 | 2.59 | 1.96 | 4.1 | 4 | 31 | 0.525 | 0.030 | 4854 (4647) | 144 (144) | 2818 (2818) | 80 (80) |
| 8 | transcribe.cpp 0.6.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 27.781 (27.781 to 27.781) | 111.4 | 48 | 130 | 2.59 | 4.20 | 7.8 | 8 | 22 | 0.177 | 0.049 | 2665 (2084) | 98 (98) | 1320 (1116) | 78 (78) |
| 9 | wavo 0.10.0 | parakeet-tdt-0.6b-v3-Q8_0.gguf, Q8_0 | 32.178 (32.178 to 32.178) | 96.2 | 66 | 121 | 2.58 | 0.88 | 1.4 | 1 | 54 | 0.068 | 0.086 | 1457 (1450) | 43 (43) | 1161 (1161) | 27 (27) |
| 10 | transformers 5.27.1 | model.safetensors, f32 on the CPU, bf16 on the GPU | 39.965 (39.965 to 39.965) | 77.4 | 76 | 166 | 2.60 | 12.35 | 15.9 | 16 | 42 | 0.728 | 0.084 | 7023 (6796) | 174 (174) | 2640 (2640) | 88 (88) |
| 11 | sherpa-onnx 2.0.4+cuda12.cudnn9 | parakeet-v3-f32, int8 on the CPU, f32 on the GPU | 403.435 (403.435 to 403.435) | 7.7 | 869 | 945 | 2.61 | 7.74 | 1.0 | 1 | 663 | 1.766 | 1.372 | 6300 (6095) | 145 (145) | 4670 (4668) | 80 (80) |
| | faster-whisper | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | | |
| | whisperx | unsupported: it runs Whisper only: CTranslate2 converts no Parakeet, Cohere Transcribe, or Moonshine ([source](https://github.com/OpenNMT/CTranslate2/blob/v4.9.4/docs/guides/transformers.md)) | | | | | | | | | | | | | | | |

### Whisper large-v3-turbo, CPU, 16 threads, greedy: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 3.234 (3.194 to 3.256) | 25.2 | 224 | 477 | 38.06 | 16.0 | 16 | 0.289 | 0.243 | 381 (374) | 883 (883) |
| 2 | sherpa-onnx 2.0.4 | whisper-turbo, int8 on the CPU, f32 on the GPU | 11.994 (11.867 to 12.037) | 6.8 | 761 | 2475 | 140.29 | 15.9 | 31 | 0.776 | 0.753 | 2438 (2413) | 12 (12) |
| 3 | onnx-asr 0.13.0 | whisper-turbo, int8 on the CPU, f16 on the GPU | 20.948 (20.911 to 20.979) | 3.9 | 1605 | 2530 | 252.97 | 16.4 | 31 | 1.647 | 1.613 | 3061 (3047) | 16 (16) |
| 4 | transcribe.cpp 0.6.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 23.357 (22.934 to 23.767) | 3.5 | 1930 | 2273 | 268.99 | 15.6 | 16 | 1.880 | 1.841 | 503 (95) | 859 (859) |
| 5 | wavo 0.10.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 27.305 (27.176 to 27.407) | 3.0 | 2142 | 3026 | 286.67 | 14.3 | 14 | 2.223 | 2.212 | 1034 (934) | 23 (23) |
| 6 | whisper.cpp 1.9.6-dev | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 28.451 (28.313 to 28.581) | 2.9 | 2344 | 2487 | 334.77 | 16.0 | 16 | 2.396 | 2.359 | 1546 (1539) | 2 (2) |
| 6 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 28.975 (28.517 to 29.097) | 2.8 | 2213 | 3415 | 340.75 | 16.0 | 16 | 2.211 | 2.140 | 5638 (5604) | 143 (143) |
| 8 | audio.cpp 0.9.9 | model.safetensors, f16 | 34.002 (33.938 to 34.093) | 2.4 | 2789 | 3108 | 399.98 | 16.0 | 16 | 3.291 | 2.824 | 1764 (1741) | 1548 (1548) |
| 8 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 34.341 (34.181 to 34.498) | 2.4 | 2839 | 3016 | 401.66 | 15.9 | 16 | 2.908 | 2.839 | 1576 (908) | 15 (15) |
| 8 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 34.628 (34.603 to 34.726) | 2.4 | 2845 | 3110 | 405.80 | 15.9 | 16 | 3.142 | 2.838 | 3383 (2406) | 175 (174) |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | |

### Whisper large-v3-turbo, CPU, 16 threads, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) |
|---:|---|---|---:|
| | trit | not measured: the engine has no such setting for this model | |
| | transcribe.cpp | not measured: the engine has no such setting for this model | |
| | whisper.cpp | not measured: the engine has no such setting for this model | |
| | faster-whisper | not measured: the engine has no such setting for this model | |
| | whisperx | not measured: the engine has no such setting for this model | |
| | transformers | not measured: the engine has no such setting for this model | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | |
| | audio.cpp | not measured: the engine has no such setting for this model | |
| | sherpa-onnx | not measured: the engine has no such setting for this model | |
| | onnx-asr | not measured: the engine has no such setting for this model | |
| | wavo | not measured: the engine has no such setting for this model | |

### Whisper large-v3-turbo, CPU, 16 threads, greedy: start cold (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.308 (0.308 to 0.308) | 0.289 | 263 (263) | 883 (883) |
| 2 | transcribe.cpp 0.6.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.389 (0.389 to 0.389) | 1.880 | 491 (90) | 859 (859) |
| 3 | whisper.cpp 1.9.6-dev | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 0.587 (0.587 to 0.587) | 2.396 | 1534 (1534) | 2 (2) |
| 4 | wavo 0.10.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.744 (0.744 to 0.744) | 2.223 | 1015 (907) | 23 (23) |
| 5 | sherpa-onnx 2.0.4 | whisper-turbo, int8 on the CPU, f32 on the GPU | 1.414 (1.414 to 1.414) | 0.776 | 1482 (1482) | 11 (11) |
| 6 | audio.cpp 0.9.9 | model.safetensors, f16 | 1.744 (1.744 to 1.744) | 3.291 | 1741 (1738) | 1548 (1548) |
| 7 | onnx-asr 0.13.0 | whisper-turbo, int8 on the CPU, f16 on the GPU | 2.016 (2.016 to 2.016) | 1.647 | 2511 (2510) | 15 (15) |
| 8 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 2.690 (2.690 to 2.690) | 2.908 | 1576 (902) | 14 (14) |
| 9 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 13.346 (13.346 to 13.346) | 2.211 | 5632 (5597) | 142 (142) |
| 10 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 23.770 (23.770 to 23.770) | 3.142 | 3383 (2390) | 173 (173) |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | |

### Whisper large-v3-turbo, CPU, 16 threads, 5 beams: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | first call s | after a pause s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 3.271 (3.186 to 3.292) | 24.9 | 224 | 470 | 38.04 | 15.9 | 16 | 0.282 | 0.250 | 399 (395) | 883 (883) |
| 2 | whisper.cpp 1.9.6-dev | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 29.278 (29.192 to 29.366) | 2.8 | 2389 | 2665 | 345.41 | 16.0 | 16 | 2.415 | 2.401 | 1616 (1608) | 2 (2) |
| 3 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 34.018 (34.010 to 34.164) | 2.4 | 2780 | 3178 | 398.51 | 15.9 | 16 | 2.852 | 2.817 | 3319 (2406) | 174 (174) |
| 3 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 34.347 (34.169 to 34.490) | 2.4 | 2828 | 3121 | 401.40 | 15.9 | 16 | 2.852 | 2.735 | 1854 (908) | 15 (15) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 38.942 (38.533 to 39.658) | 2.1 | 2865 | 5138 | 457.61 | 16.0 | 16 | 3.249 | 2.962 | 6292 (6235) | 143 (143) |
| | transcribe.cpp | not measured: the engine has no such setting for this model | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | |
| | audio.cpp | not measured: the engine has no such setting for this model | | | | | | | | | | | |
| | sherpa-onnx | not measured: the engine has no such setting for this model | | | | | | | | | | | |
| | onnx-asr | not measured: the engine has no such setting for this model | | | | | | | | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | | | | | | | | |

### Whisper large-v3-turbo, CPU, 16 threads, 5 beams: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) |
|---:|---|---|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.031 (0.031 to 0.031) | 0.282 | 265 (265) | 883 (883) |
| 2 | whisper.cpp 1.9.6-dev | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 0.518 (0.518 to 0.518) | 2.415 | 1600 (1598) | 2 (2) |
| 3 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 1.976 (1.976 to 1.976) | 2.852 | 1854 (902) | 14 (14) |
| 4 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 4.856 (4.856 to 4.856) | 3.249 | 6260 (6246) | 143 (143) |
| 5 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 9.183 (9.183 to 9.183) | 2.852 | 3319 (2396) | 174 (174) |
| | transcribe.cpp | not measured: the engine has no such setting for this model | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | |
| | audio.cpp | not measured: the engine has no such setting for this model | | | | |
| | sherpa-onnx | not measured: the engine has no such setting for this model | | | | |
| | onnx-asr | not measured: the engine has no such setting for this model | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | |

### Whisper large-v3-turbo, GPU, greedy: callers , 4 callers (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.593 (0.593 to 0.593) | 338.7 | 61 | 118 | 0.46 | 2.3 | 8 | 60 | 0.021 | 0.017 | 1719 (1646) | 15 (15) | 1416 (1416) | 88 (88) |
| 2 | audio.cpp 0.9.9 | model.safetensors, f16 | 1.037 (1.037 to 1.037) | 193.7 | 126 | 174 | 1.52 | 2.9 | 3 | 146 | 0.140 | 0.052 | 8307 (8267) | 1642 (1642) | 7252 (7252) | 78 (78) |
| 3 | transcribe.cpp 0.6.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 1.240 (1.240 to 1.240) | 161.9 | 141 | 217 | 1.72 | 4.0 | 4 | 120 | 0.156 | 0.064 | 6480 (4849) | 95 (95) | 4244 (4036) | 78 (78) |
| 3 | whisper.cpp 1.9.6 | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 1.272 (1.272 to 1.272) | 157.9 | 141 | 244 | 1.20 | 2.7 | 3 | 126 | 0.128 | 0.054 | 5137 (5132) | 126 (126) | 2506 (2506) | 78 (78) |
| 5 | onnx-asr 0.13.0 | whisper-turbo-fp16, int8 on the CPU, f16 on the GPU | 1.776 (1.776 to 1.776) | 113.1 | 197 | 331 | 1.52 | 2.5 | 2 | 179 | 0.512 | 0.068 | 7594 (7589) | 139 (139) | 5922 (5922) | 78 (78) |
| 6 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 1.970 (1.970 to 1.970) | 102.0 | 245 | 337 | 1.61 | 2.4 | 4 | 194 | 0.298 | 0.078 | 4133 (3692) | 95 (95) | 3002 (2586) | 78 (78) |
| 7 | wavo 0.10.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 2.347 (2.347 to 2.347) | 85.6 | 238 | 322 | 0.90 | 1.2 | 1 | 202 | 0.074 | 0.173 | 1373 (1334) | 30 (30) | 1232 (1232) | 25 (25) |
| 8 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 2.762 (2.762 to 2.762) | 72.7 | 288 | 551 | 8.47 | 9.1 | 12 | 177 | 0.483 | 0.106 | 5188 (5158) | 173 (173) | 2494 (2494) | 88 (88) |
| 9 | sherpa-onnx 2.0.4+cuda12.cudnn9 | whisper-turbo-f32, int8 on the CPU, f32 on the GPU | 3.122 (3.122 to 3.122) | 64.3 | 321 | 741 | 2.85 | 2.7 | 3 | 211 | 0.326 | 0.143 | 7963 (7941) | 131 (131) | 6640 (6640) | 80 (80) |
| | whisperx | failed: the process ended (exit 0xc0000374): Using cache found in C:\Users\hi/.cache\torch\hub\snakers4_silero-vad_master | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |

### Whisper large-v3-turbo, GPU, greedy: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.398 (0.397 to 0.398) | 340.6 | 17 | 33 | 0.42 | 2.4 | 2 | 48 | 0.020 | 0.017 | 1721 (1641) | 15 (15) | 1446 (1446) | 88 (88) |
| 2 | audio.cpp 0.9.9 | model.safetensors, f16 | 0.986 (0.984 to 0.988) | 137.3 | 46 | 73 | 0.50 | 1.1 | 1 | 127 | 0.139 | 0.052 | 3220 (3013) | 1642 (1642) | 2098 (2098) | 78 (78) |
| 3 | whisper.cpp 1.9.6 | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 1.173 (1.171 to 1.180) | 115.4 | 53 | 100 | 0.73 | 1.4 | 2 | 113 | 0.132 | 0.054 | 2534 (2323) | 126 (126) | 1474 (1474) | 78 (78) |
| 4 | transcribe.cpp 0.6.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 1.269 (1.258 to 1.287) | 106.7 | 58 | 99 | 0.77 | 1.3 | 1 | 120 | 0.144 | 0.060 | 2421 (1912) | 95 (95) | 1346 (1294) | 78 (78) |
| 5 | wavo 0.10.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 1.430 (1.413 to 2.431) unstable | 94.7 | 67 | 91 | 0.64 | 1.0 | 1 | 159 | 0.088 | 0.165 | 1370 (1335) | 31 (31) | 1232 (1232) | 25 (25) |
| 5 | onnx-asr 0.13.0 | whisper-turbo-fp16, int8 on the CPU, f16 on the GPU | 1.505 (1.503 to 1.506) | 89.9 | 67 | 127 | 0.67 | 1.0 | 1 | 169 | 0.517 | 0.068 | 5205 (5202) | 139 (139) | 3608 (3608) | 78 (78) |
| 5 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 1.555 (1.555 to 1.564) | 87.1 | 74 | 110 | 0.69 | 1.0 | 1 | 168 | 0.299 | 0.076 | 3217 (3073) | 95 (95) | 2178 (2050) | 78 (78) |
| 8 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 2.677 (2.677 to 2.696) | 50.6 | 119 | 220 | 1.18 | 1.0 | 2 | 209 | 0.432 | 0.121 | 4736 (4588) | 196 (196) | 2178 (2050) | 78 (78) |
| 8 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 2.706 (2.679 to 2.715) | 50.0 | 119 | 257 | 18.12 | 15.2 | 16 | 173 | 0.453 | 0.119 | 5013 (4866) | 173 (173) | 2270 (2270) | 88 (88) |
| 8 | sherpa-onnx 2.0.4+cuda12.cudnn9 | whisper-turbo-f32, int8 on the CPU, f32 on the GPU | 2.740 (2.711 to 2.740) | 49.4 | 125 | 274 | 1.21 | 1.0 | 1 | 209 | 0.288 | 0.114 | 6752 (6742) | 131 (131) | 5498 (5498) | 80 (80) |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |

### Whisper large-v3-turbo, GPU, greedy: files 48000 (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.265 (0.265 to 0.265) | 344.4 | 18 | 47 | 0.25 | 1.4 | 1 | 52 | 0.020 | 0.017 | 1621 (1621) | 15 (15) | 1416 (1416) | 88 (88) |
| 2 | audio.cpp 0.9.9 | model.safetensors, f16 | 0.634 (0.634 to 0.634) | 144.1 | 46 | 92 | 0.42 | 1.0 | 1 | 125 | 0.142 | 0.051 | 3217 (3066) | 1642 (1642) | 2098 (2098) | 78 (78) |
| 3 | whisper.cpp 1.9.6 | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 0.735 (0.735 to 0.735) | 124.2 | 51 | 126 | 0.63 | 1.3 | 1 | 97 | 0.124 | 0.053 | 2535 (2329) | 126 (126) | 1474 (1474) | 78 (78) |
| 4 | transcribe.cpp 0.6.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.809 (0.809 to 0.809) | 112.9 | 57 | 128 | 0.68 | 1.3 | 1 | 103 | 0.144 | 0.059 | 2480 (2062) | 95 (95) | 1346 (1294) | 78 (78) |
| 5 | wavo 0.10.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.906 (0.906 to 0.906) | 100.7 | 72 | 113 | 0.63 | 1.1 | 1 | 133 | 0.074 | 0.202 | 1387 (1352) | 30 (30) | 1232 (1232) | 27 (27) |
| 6 | onnx-asr 0.13.0 | whisper-turbo-fp16, int8 on the CPU, f16 on the GPU | 0.935 (0.935 to 0.935) | 97.6 | 64 | 154 | 0.62 | 1.0 | 1 | 142 | 0.513 | 0.068 | 5245 (5238) | 140 (140) | 3634 (3634) | 78 (78) |
| 7 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 1.661 (1.661 to 1.661) | 55.0 | 105 | 313 | 16.18 | 14.8 | 16 | 164 | 0.527 | 0.119 | 5011 (4857) | 173 (173) | 2270 (2270) | 88 (88) |
| 7 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 1.702 (1.702 to 1.702) | 53.6 | 120 | 284 | 1.13 | 1.0 | 2 | 180 | 0.432 | 0.163 | 4728 (4579) | 196 (196) | 2178 (2050) | 78 (78) |
| 9 | sherpa-onnx 2.0.4+cuda12.cudnn9 | whisper-turbo-f32, int8 on the CPU, f32 on the GPU | 1.860 (1.860 to 1.860) | 49.1 | 127 | 377 | 1.22 | 1.0 | 1 | 203 | 0.327 | 0.113 | 7928 (7928) | 131 (131) | 6650 (6650) | 80 (80) |
| | faster-whisper | failed: TypeError: open() got an unexpected keyword argument 'metadata_errors' | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |

### Whisper large-v3-turbo, GPU, greedy: folder  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.592 (0.592 to 0.592) | 339.5 | 0.54 | 3.0 | 8 | 48 | 0.020 | 0.017 | 1643 (1624) | 15 (15) | 1416 (1416) | 88 (88) |
| 2 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 0.992 (0.992 to 0.992) | 202.4 | 1.48 | 5.0 | 16 | 97 | 0.527 | 0.119 | 6786 (6786) | 174 (174) | 4068 (4068) | 88 (88) |
| 3 | transcribe.cpp 0.6.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 1.421 (1.421 to 1.421) | 141.4 | 1.06 | 2.5 | 2 | 101 | 0.144 | 0.059 | 4788 (3286) | 95 (95) | 2902 (2462) | 78 (78) |
| 4 | audio.cpp 0.9.9 | model.safetensors, f16 | 1.472 (1.472 to 1.472) | 136.5 | 0.51 | 1.2 | 1 | 123 | 0.142 | 0.051 | 3217 (3018) | 1642 (1642) | 2098 (2098) | 78 (78) |
| 5 | onnx-asr 0.13.0 | whisper-turbo-fp16, int8 on the CPU, f16 on the GPU | 1.569 (1.569 to 1.569) | 128.0 | 0.47 | 1.0 | 1 | 145 | 0.513 | 0.068 | 19177 (19137) | 140 (140) | 16946 (16946) | 78 (78) |
| 6 | whisper.cpp 1.9.6 | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 1.737 (1.737 to 1.737) | 115.6 | 0.59 | 1.1 | 1 | 111 | 0.124 | 0.053 | 2535 (2327) | 126 (126) | 1474 (1474) | 78 (78) |
| 7 | wavo 0.10.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 3.180 (3.180 to 3.180) | 63.2 | 0.99 | 1.0 | 1 | 242 | 0.074 | 0.202 | 1387 (1354) | 30 (30) | 1232 (1232) | 27 (27) |
| 8 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 3.957 (3.957 to 3.957) | 50.8 | 1.16 | 1.0 | 2 | 198 | 0.432 | 0.163 | 4740 (4591) | 196 (196) | 2178 (2050) | 78 (78) |
| 9 | sherpa-onnx 2.0.4+cuda12.cudnn9 | whisper-turbo-f32, int8 on the CPU, f32 on the GPU | 4.095 (4.095 to 4.095) | 49.0 | 1.23 | 1.0 | 1 | 210 | 0.327 | 0.113 | 7969 (7930) | 131 (131) | 6650 (6650) | 80 (80) |
| | faster-whisper | failed: TypeError: open() got an unexpected keyword argument 'metadata_errors' | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | |

### Whisper large-v3-turbo, GPU, greedy: long  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.379 (0.379 to 0.379) | 966.8 | 0.06 | 1.0 | 1 | 22 | 0.020 | 0.017 | 2216 (2187) | 15 (15) | 1942 (1942) | 104 (104) |
| 2 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 1.452 (1.452 to 1.452) | 252.2 | 0.85 | 3.6 | 4 | 69 | 0.527 | 0.119 | 6840 (6756) | 175 (175) | 4072 (4072) | 88 (88) |
| 3 | wavo 0.10.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 1.544 (1.544 to 1.544) | 237.1 | 0.30 | 1.2 | 1 | 52 | 0.074 | 0.202 | 1414 (1372) | 41 (41) | 1232 (1232) | 29 (29) |
| 3 | audio.cpp 0.9.9 | model.safetensors, f16 | 1.562 (1.562 to 1.562) | 234.4 | 0.26 | 1.0 | 1 | 63 | 0.142 | 0.051 | 3217 (3042) | 1642 (1642) | 2098 (2098) | 78 (78) |
| 5 | transcribe.cpp 0.6.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 1.912 (1.912 to 1.912) | 191.4 | 0.38 | 1.2 | 1 | 52 | 0.144 | 0.059 | 4788 (1991) | 95 (95) | 2902 (1360) | 78 (78) |
| 6 | whisper.cpp 1.9.6 | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 2.396 (2.396 to 2.396) | 152.8 | 0.55 | 1.4 | 1 | 64 | 0.124 | 0.053 | 2535 (2416) | 128 (128) | 1534 (1534) | 78 (78) |
| 7 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 3.546 (3.546 to 3.546) | 103.2 | 0.58 | 1.0 | 2 | 56 | 0.432 | 0.163 | 6436 (4746) | 196 (196) | 3778 (2114) | 78 (78) |
| 8 | onnx-asr 0.13.0 | whisper-turbo-fp16, int8 on the CPU, f16 on the GPU | 7.718 (7.718 to 7.718) | 47.4 | 1.74 | 1.4 | 5 | 317 | 0.513 | 0.068 | 28667 (20404) | 140 (140) | 23215 (17967) | 78 (78) |
| 9 | sherpa-onnx 2.0.4+cuda12.cudnn9 | whisper-turbo-f32, int8 on the CPU, f32 on the GPU | 8.919 (8.919 to 8.919) | 41.0 | 1.47 | 1.0 | 1 | 250 | 0.327 | 0.113 | 8011 (7946) | 132 (132) | 6650 (6650) | 80 (80) |
| | faster-whisper | failed: TypeError: open() got an unexpected keyword argument 'metadata_errors' | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | |

### Whisper large-v3-turbo, GPU, greedy: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.315 (0.293 to 0.337) unstable | 0.021 | 1777 (1580) | 15 (15) | 1414 (1414) | 88 (88) |
| 1 | wavo 0.10.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.331 (0.320 to 0.342) unstable | 0.074 | 1376 (1376) | 31 (31) | 1019 (1019) | 18 (18) |
| 3 | whisper.cpp 1.9.6 | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 0.682 (0.672 to 0.692) | 0.127 | 2532 (2532) | 126 (126) | 1474 (1474) | 78 (78) |
| 3 | transcribe.cpp 0.6.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.698 (0.690 to 0.706) | 0.151 | 2365 (2073) | 95 (95) | 1300 (1294) | 78 (78) |
| 5 | audio.cpp 0.9.9 | model.safetensors, f16 | 0.738 (0.733 to 0.743) | 0.141 | 3200 (3197) | 1642 (1642) | 2090 (2090) | 78 (78) |
| 6 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 1.510 (1.440 to 1.579) unstable | 0.300 | 2975 (2975) | 95 (95) | 2050 (2050) | 78 (78) |
| 7 | sherpa-onnx 2.0.4+cuda12.cudnn9 | whisper-turbo-f32, int8 on the CPU, f32 on the GPU | 2.038 (2.020 to 2.055) | 0.326 | 5720 (5720) | 131 (131) | 4530 (4530) | 80 (80) |
| 8 | onnx-asr 0.13.0 | whisper-turbo-fp16, int8 on the CPU, f16 on the GPU | 2.589 (2.514 to 2.665) unstable | 0.513 | 5191 (5191) | 139 (139) | 3606 (3606) | 78 (78) |
| 9 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 5.080 (4.827 to 5.334) unstable | 0.518 | 4943 (4943) | 173 (173) | 2194 (2194) | 88 (88) |
| 10 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 11.513 (11.439 to 11.588) | 0.430 | 4475 (4475) | 196 (196) | 2050 (2050) | 78 (78) |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |

### Whisper large-v3-turbo, GPU, greedy: start cold (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.463 (0.463 to 0.463) | 0.020 | 1721 (1606) | 15 (15) | 1446 (1446) | 88 (88) |
| 2 | wavo 0.10.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.584 (0.584 to 0.584) | 0.088 | 1366 (1366) | 31 (31) | 1019 (1019) | 16 (16) |
| 3 | whisper.cpp 1.9.6 | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 0.722 (0.722 to 0.722) | 0.132 | 2530 (2530) | 126 (126) | 1474 (1474) | 78 (78) |
| 4 | transcribe.cpp 0.6.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.796 (0.796 to 0.796) | 0.144 | 2380 (2069) | 95 (95) | 1306 (1294) | 78 (78) |
| 5 | audio.cpp 0.9.9 | model.safetensors, f16 | 1.672 (1.672 to 1.672) | 0.139 | 3194 (3194) | 1642 (1642) | 2090 (2090) | 78 (78) |
| 6 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 1.973 (1.973 to 1.973) | 0.299 | 2976 (2976) | 95 (95) | 2050 (2050) | 78 (78) |
| 7 | onnx-asr 0.13.0 | whisper-turbo-fp16, int8 on the CPU, f16 on the GPU | 2.898 (2.898 to 2.898) | 0.517 | 5190 (5190) | 139 (139) | 3606 (3606) | 78 (78) |
| 8 | sherpa-onnx 2.0.4+cuda12.cudnn9 | whisper-turbo-f32, int8 on the CPU, f32 on the GPU | 3.654 (3.654 to 3.654) | 0.288 | 5664 (5664) | 131 (131) | 4474 (4474) | 80 (80) |
| 9 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 4.937 (4.937 to 4.937) | 0.453 | 4946 (4946) | 173 (173) | 2194 (2194) | 88 (88) |
| 10 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 11.387 (11.387 to 11.387) | 0.432 | 4481 (4481) | 196 (196) | 2050 (2050) | 78 (78) |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |

### Whisper large-v3-turbo, GPU, greedy: start , 4 callers (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | wavo 0.10.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.307 (0.307 to 0.307) | 0.074 | 1368 (1368) | 30 (30) | 1019 (1019) | 16 (16) |
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.308 (0.308 to 0.308) | 0.021 | 1581 (1581) | 15 (15) | 1414 (1414) | 88 (88) |
| 3 | whisper.cpp 1.9.6 | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 0.699 (0.699 to 0.699) | 0.128 | 2532 (2532) | 126 (126) | 1474 (1474) | 78 (78) |
| 4 | audio.cpp 0.9.9 | model.safetensors, f16 | 0.731 (0.731 to 0.731) | 0.140 | 3191 (3191) | 1642 (1642) | 2090 (2090) | 78 (78) |
| 5 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 1.539 (1.539 to 1.539) | 0.298 | 2976 (2976) | 95 (95) | 2058 (2058) | 78 (78) |
| 6 | sherpa-onnx 2.0.4+cuda12.cudnn9 | whisper-turbo-f32, int8 on the CPU, f32 on the GPU | 1.998 (1.998 to 1.998) | 0.326 | 5672 (5672) | 131 (131) | 4476 (4476) | 80 (80) |
| 7 | transcribe.cpp 0.6.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 2.289 (2.289 to 2.289) | 0.156 | 4994 (4644) | 95 (95) | 3878 (3826) | 78 (78) |
| 8 | onnx-asr 0.13.0 | whisper-turbo-fp16, int8 on the CPU, f16 on the GPU | 2.416 (2.416 to 2.416) | 0.512 | 5155 (5155) | 139 (139) | 3606 (3606) | 78 (78) |
| 9 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 4.855 (4.855 to 4.855) | 0.483 | 4927 (4927) | 173 (173) | 2194 (2194) | 88 (88) |
| | whisperx | failed: the process ended (exit 0xc0000374): Using cache found in C:\Users\hi/.cache\torch\hub\snakers4_silero-vad_master | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |

### Whisper large-v3-turbo, GPU, greedy: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 8.936 (8.936 to 8.936) | 346.3 | 16 | 37 | 2.75 | 0.39 | 2.2 | 2 | 54 | 0.021 | 0.018 | 1895 (1686) | 15 (15) | 1479 (1479) | 88 (88) |
| 2 | audio.cpp 0.9.9 | model.safetensors, f16 | 22.363 (22.363 to 22.363) | 138.4 | 45 | 76 | 2.67 | 0.51 | 1.2 | 1 | 130 | 0.141 | 0.051 | 3269 (3021) | 1642 (1642) | 2098 (2098) | 78 (78) |
| 3 | whisper.cpp 1.9.6 | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 26.386 (26.386 to 26.386) | 117.3 | 51 | 105 | 2.69 | 0.63 | 1.2 | 1 | 114 | 0.130 | 0.054 | 2537 (2331) | 126 (126) | 1474 (1470) | 78 (78) |
| 4 | transcribe.cpp 0.6.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 29.097 (29.097 to 29.097) | 106.3 | 58 | 104 | 2.69 | 0.91 | 1.6 | 2 | 120 | 0.158 | 0.060 | 2507 (1916) | 95 (95) | 1346 (1294) | 78 (78) |
| 5 | onnx-asr 0.13.0 | whisper-turbo-fp16, int8 on the CPU, f16 on the GPU | 33.864 (33.864 to 33.864) | 91.4 | 66 | 134 | 2.76 | 0.66 | 1.0 | 1 | 174 | 0.513 | 0.069 | 5438 (5197) | 139 (139) | 3609 (3609) | 78 (78) |
| 5 | wavo 0.10.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 34.245 (34.245 to 34.245) | 90.4 | 69 | 99 | 2.75 | 0.43 | 0.7 | 1 | 161 | 0.073 | 0.071 | 1376 (1361) | 43 (43) | 1232 (1232) | 25 (25) |
| 7 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 35.317 (35.317 to 35.317) | 87.6 | 72 | 115 | 2.76 | 0.69 | 1.0 | 1 | 176 | 0.301 | 0.076 | 3412 (3076) | 95 (95) | 2178 (2050) | 78 (78) |
| 8 | sherpa-onnx 2.0.4+cuda12.cudnn9 | whisper-turbo-f32, int8 on the CPU, f32 on the GPU | 59.309 (59.309 to 59.309) | 52.2 | 105 | 281 | 2.88 | 1.14 | 1.0 | 1 | 204 | 0.325 | 0.154 | 8070 (7865) | 131 (131) | 6578 (6578) | 80 (80) |
| 8 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 60.426 (60.426 to 60.426) | 51.2 | 112 | 271 | 2.71 | 17.54 | 15.0 | 16 | 171 | 0.510 | 0.118 | 5094 (4895) | 175 (175) | 2270 (2270) | 88 (88) |
| 8 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 60.528 (60.528 to 60.528) | 51.1 | 115 | 248 | 3.17 | 1.16 | 1.0 | 2 | 205 | 0.428 | 0.119 | 5098 (4606) | 196 (196) | 2306 (2082) | 78 (78) |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | | |

### Whisper large-v3-turbo, GPU, 5 beams: clips  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.403 (0.402 to 0.407) | 335.8 | 17 | 33 | 0.39 | 2.2 | 2 | 52 | 0.020 | 0.019 | 1665 (1654) | 15 (15) | 1452 (1452) | 88 (88) |
| 2 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 1.684 (1.679 to 1.689) | 80.4 | 79 | 120 | 0.74 | 1.0 | 1 | 179 | 0.248 | 0.080 | 3212 (3069) | 95 (95) | 2178 (2050) | 78 (78) |
| 3 | whisper.cpp 1.9.6 | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 1.868 (1.868 to 1.870) | 72.5 | 82 | 171 | 1.59 | 1.9 | 2 | 135 | 0.157 | 0.083 | 2604 (2388) | 127 (127) | 1534 (1534) | 78 (78) |
| 4 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 2.801 (2.791 to 2.801) | 48.3 | 126 | 231 | 1.23 | 1.0 | 2 | 212 | 0.321 | 0.126 | 4730 (4582) | 196 (196) | 2178 (2050) | 78 (78) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 3.502 (3.502 to 3.509) | 38.7 | 153 | 315 | 21.88 | 14.1 | 16 | 244 | 0.531 | 0.159 | 5162 (5139) | 176 (176) | 2418 (2418) | 88 (88) |
| | transcribe.cpp | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | |
| | audio.cpp | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | |
| | sherpa-onnx | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | |
| | onnx-asr | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | |

### Whisper large-v3-turbo, GPU, 5 beams: start  (suite 1)

| Place | Engine | File, precision | s (low to high) | first call s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 0.269 (0.264 to 0.274) | 0.021 | 1618 (1618) | 15 (15) | 1452 (1452) | 88 (88) |
| 2 | whisper.cpp 1.9.6 | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 0.667 (0.663 to 0.670) | 0.156 | 2603 (2603) | 127 (127) | 1534 (1534) | 78 (78) |
| 3 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 1.485 (1.292 to 1.679) unstable | 0.247 | 2960 (2960) | 94 (94) | 2082 (2050) | 78 (78) |
| 4 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 4.698 (4.596 to 4.800) | 0.533 | 5077 (5077) | 176 (176) | 2340 (2340) | 88 (88) |
| 5 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 8.888 (8.838 to 8.938) | 0.309 | 4492 (4466) | 195 (195) | 2082 (2050) | 78 (78) |
| | transcribe.cpp | not measured: the engine has no such setting for this model | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | |
| | audio.cpp | not measured: the engine has no such setting for this model | | | | | | |
| | sherpa-onnx | not measured: the engine has no such setting for this model | | | | | | |
| | onnx-asr | not measured: the engine has no such setting for this model | | | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | | | |

### Whisper large-v3-turbo, GPU, 5 beams: words  (suite 1)

| Place | Engine | File, precision | s (low to high) | x real time | p50 ms | p95 ms | WER % | CPU s per min | cores | threads | J per min | first call s | after a pause s | private MB (after) | mapped MB (after) | video MB (after) | shared MB (after) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trit 0.30.0 | whisper-large-v3-turbo-Q8_0.gguf, Q8_0 | 9.251 (9.251 to 9.251) | 334.5 | 17 | 37 | 2.69 | 0.39 | 2.2 | 2 | 60 | 0.022 | 0.019 | 1953 (1756) | 15 (15) | 1540 (1540) | 104 (104) |
| 2 | faster-whisper 1.2.1 | model.bin, int8 on the CPU, f16 on the GPU | 37.945 (37.945 to 37.945) | 81.5 | 77 | 128 | 3.13 | 0.75 | 1.0 | 1 | 180 | 0.246 | 0.080 | 3410 (3076) | 95 (95) | 2178 (2050) | 78 (78) |
| 3 | whisper.cpp 1.9.6 | ggml-large-v3-turbo-q8_0.bin, Q8_0 | 42.024 (42.024 to 42.024) | 73.6 | 78 | 184 | 2.70 | 1.51 | 1.9 | 2 | 136 | 0.155 | 0.083 | 2630 (2400) | 127 (127) | 1534 (1534) | 78 (78) |
| 4 | whisperx 3.8.6 | model.bin, int8 on the CPU, f16 on the GPU | 63.390 (63.390 to 63.390) | 48.8 | 121 | 262 | 2.93 | 1.28 | 1.0 | 2 | 212 | 0.296 | 0.125 | 4960 (4623) | 196 (196) | 2178 (2082) | 78 (78) |
| 5 | transformers 5.27.1 | model.safetensors, f32 on the CPU, f16 on the GPU | 78.359 (78.359 to 78.359) | 39.5 | 146 | 336 | 2.74 | 21.40 | 14.1 | 16 | 252 | 0.534 | 0.157 | 5351 (5145) | 177 (177) | 2420 (2420) | 88 (88) |
| | transcribe.cpp | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | | |
| | nemo | unsupported: not a model of NeMo ([source](https://docs.nvidia.com/nemo/speech/latest/asr/results.html)) | | | | | | | | | | | | | | | |
| | nemo-speech.cpp | unsupported: not in its list of models ([source](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.4.0/docs/asr/models.md)) | | | | | | | | | | | | | | | |
| | parakeet.cpp | unsupported: not in its list of models ([source](https://github.com/mudler/parakeet.cpp/blob/v0.6.1/README.md)) | | | | | | | | | | | | | | | |
| | audio.cpp | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | | |
| | sherpa-onnx | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | | |
| | onnx-asr | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | | |
| | wavo | not measured: the engine has no such setting for this model | | | | | | | | | | | | | | | |

### Sessions that do not count, because Trit did not agree with itself

None.

### Runs that were thrown away

- nemo-speech.cpp: 1 times, other programs took 16 % of the CPU or the GPU
- trit: 1 times, other programs took 10 % of the CPU or the GPU
