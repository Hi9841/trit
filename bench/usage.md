# Cohere 2 and Parakeet transcription on Windows

December 12, 2026. Ryzen 9 7950X3D (16 cores / 32 logical CPUs), RTX 4090 (24 GiB), CUDA sm_89. Local release DLL SHA-256 `03aba22a77b34e292c95a7b6b7b25694d929dcdfc17bd6b2febdb10d09cfe95c`, not a published release. No dictionary, English specified, default decoding and thread selection.

- `cohere`: full Cohere Transcribe 2.0 Q8_0 GGUF (2,352,361,856 bytes), not Nano.
- `unified`: Parakeet Unified English 0.6B Q8_0 GGUF (731,357,568 bytes).
- `v3`: Parakeet TDT 0.6B V3 safetensors (2,508,311,120 bytes), Trit automatic mixed precision, **not** forced F32.
- `v3-q8`: Parakeet TDT 0.6B V3 Q8_0 GGUF (739,508,576 bytes).

## Measurements

Latency in **milliseconds** from in-memory mono audio to the full returned text, not time to first streaming token. 456 English clips: 200 clean, 200 other, 40 technical, 16 synthetic. After the standard trailing-silence cut, 3,094.42 s total, median 5.15 s, range 1.44–31.21 s. One warm-up and two full rounds in separate processes, reversing model and device order. Percentiles use each clip's median across the rounds; throughput divides total audio by summed median inference time. These are local baselines, not speedup claims.

Load and first call are separate medians of three additional fresh processes per configuration, using existing weight caches and the same 5.345 s `tech-01` audio. The last column is the median **combined** time, not the sum of the two medians. Excludes Python startup, importing the binding, audio reading, downloading weights and initial cache conversion. Keep the model loaded when processing successive recordings.

CPU is process CPU time divided by elapsed time, shown as logical cores and percentage of 32. GPU is the busiest Windows GPU engine's accumulated running time for this process divided by elapsed time, not whole-board load or CUDA occupancy. Both include WAV preparation between calls, not loading or scoring. GPU means CUDA requested and activity measured; the CPU still does work. Windows Cohere uses GPU matrix products, not a resident CUDA decoder. Memory is MiB: median end-of-run process working set (RSS), highest process peak including loading, and highest end-of-run dedicated GPU memory (not peak VRAM). Host memory includes the Python runner. CPU runs do not probe the GPU.

Quality is normalized word edit distance over 8,683 reference words, counted once per clip. Text changes compare exact CPU and GPU strings, including punctuation. All paired baseline rounds repeated their own text exactly, but this does not guarantee determinism across future runs. The last table groups warm median ms by duration (147 / 188 / 62 / 59 clips).

| Model | p50 | p75 | p95 | x realtime | Load | First | Load + first |
|---|---:|---:|---:|---:|---:|---:|---:|
| cohere-cpu | 146.4 | 233.3 | 455.0 | 35.5 | 279 | 186 | 464 |
| cohere-gpu | 179.2 | 239.9 | 429.5 | 34.0 | 823 | 218 | 1041 |
| unified-cpu | 31.7 | 45.9 | 90.4 | 171.2 | 99 | 38 | 137 |
| unified-gpu | 23.0 | 25.9 | 32.8 | 281.0 | 354 | 26 | 380 |
| v3-cpu | 25.3 | 36.6 | 72.3 | 213.0 | 91 | 29 | 120 |
| v3-gpu | 11.1 | 13.6 | 22.1 | 551.1 | 321 | 17 | 335 |
| v3-q8-cpu | 33.4 | 49.2 | 89.1 | 165.5 | 144 | 42 | 184 |
| v3-q8-gpu | 25.3 | 28.0 | 33.4 | 263.3 | 380 | 30 | 411 |

| Model | CPU cores | CPU | GPU | RSS | Peak RSS | VRAM |
|---|---:|---:|---:|---:|---:|---:|
| cohere-cpu | 7.9 | 24.7% | - | 2398 | 2538 | - |
| cohere-gpu | 7.8 | 24.5% | 47.0% | 2562 | 2728 | 2940 |
| unified-cpu | 15.5 | 48.5% | - | 1039 | 1059 | - |
| unified-gpu | 4.4 | 13.7% | 82.0% | 1034 | 1110 | 1264 |
| v3-cpu | 15.4 | 48.1% | - | 967 | 982 | - |
| v3-gpu | 9.4 | 29.5% | 60.0% | 1001 | 1043 | 1144 |
| v3-q8-cpu | 15.5 | 48.5% | - | 1068 | 1087 | - |
| v3-q8-gpu | 4.5 | 14.0% | 79.5% | 1069 | 1164 | 1260 |

| Model | Clean | Other | Tech | TTS16 | Errors | WER | Text changes vs CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| cohere-cpu | 44 | 94 | 10 | 4 | 152 | 1.75% | - |
| cohere-gpu | 44 | 94 | 10 | 4 | 152 | 1.75% | 1 |
| unified-cpu | 56 | 100 | 18 | 7 | 181 | 2.08% | - |
| unified-gpu | 54 | 100 | 18 | 7 | 179 | 2.06% | 7 |
| v3-cpu | 58 | 124 | 20 | 5 | 207 | 2.38% | - |
| v3-gpu | 57 | 125 | 20 | 5 | 207 | 2.38% | 16 |
| v3-q8-cpu | 60 | 128 | 20 | 5 | 213 | 2.45% | - |
| v3-q8-gpu | 60 | 128 | 20 | 5 | 213 | 2.45% | 10 |

| Model | <4 s | 4-8 s | 8-12 s | >=12 s |
|---|---:|---:|---:|---:|
| cohere-cpu | 95.6 | 153.1 | 262.5 | 429.4 |
| cohere-gpu | 98.3 | 183.4 | 261.7 | 383.0 |
| unified-cpu | 22.7 | 32.4 | 52.1 | 84.9 |
| unified-gpu | 21.0 | 21.9 | 25.8 | 30.8 |
| v3-cpu | 18.3 | 26.0 | 41.6 | 65.9 |
| v3-gpu | 8.7 | 10.9 | 14.4 | 21.0 |
| v3-q8-cpu | 23.7 | 34.6 | 53.9 | 82.4 |
| v3-q8-gpu | 23.6 | 25.3 | 28.1 | 32.4 |

## Thread experiments

Against the same DLL with default threads, Unified CPU with `TRIT_THREADS=8` used 203.2 vs 308.3 CPU-seconds per 456-clip burst, but p75 rose from 48.7 to 65.5 ms and p95 from 92.4 to 134.3 ms. Median paired latency ratio 1.283, Wilcoxon p = 6.1e-76, exact transcripts in two alternating rounds. No default change.

V3 CUDA with `TRIT_THREADS=4` vs default: rejected the four-round timing comparison. On `clean/1089-134686-0022` the last character changed between comma and question mark, including between two default processes, without affecting WER. In 20 fresh processes per mode the comma appeared 16 times with graphs on and 15 with graphs off. Repeated calls within a process were stable. Graph replay alone does not explain the difference.

## CUDA stability fix and validation

The position table was uploaded on the default stream and projected on a nonblocking stream. The encoder now waits for the upload event before projection at model load or table growth, not on every transcription. This changes neither the model precision nor the decoding rules.

In 24 alternating pairs of fresh V3 CUDA processes, the original DLL produced 19 commas and 5 question marks; the patched DLL produced 24 commas. The standalone `--check-starts 20` gate also failed before and passed after. This tests repeatability, not whether a particular punctuation mark is correct. It is not a guarantee for every input or GPU.

Two new 456-clip passes per affected model, reversing order, reproduced the baseline transcripts in all 2,736 comparisons. Same WER and zero logged fallbacks. The following measurements supersede the three Parakeet GPU timing rows for the patched DLL (`d45c1df336912a54bd0c1a5418ea6b4f39821983844d9c062512fc4c6aff2f95`). CPU and Cohere do not execute this encoder path. The timing runs were not interleaved against the previous build; do not attribute timing changes to the fix.

| CUDA model | p50 ms | p75 ms | p95 ms | x realtime | Load + first ms | CPU | GPU | Peak RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unified Q8 | 21.8 | 23.7 | 30.3 | 294.5 | 357 | 14.5% | 84.5% | 1123 | 1264 |
| V3 auto | 9.6 | 11.8 | 18.5 | 627.6 | 306 | 30.9% | 76.4% | 1059 | 1144 |
| V3 Q8 | 22.4 | 24.5 | 31.1 | 287.7 | 323 | 14.8% | 83.4% | 1156 | 1260 |

## Cohere 2 Q8 CPU modes

On the same Windows machine, set `$env:TRIT_CPU_MODE = 'performance'` **before loading**
Cohere 2 to use more cores for the encoder but not the sequential decoder. Keep
`balanced` (the default) on battery or when sharing the CPU. Clear explicit
`TRIT_THREADS` overrides for this comparison. The two modes coincide when the
all-core team has no more workers than the cache-local team. No GPU path changes.

Separate paired run, not a comparison against the earlier timing table. One
warm pass per side on 456 clips, baseline first. The 40-clip technical subset
also ran in four alternating rounds to check for order effects. Percentiles
use per-clip timings. CPU share here divides summed process time by 32 times
summed inference time; it excludes clip loading and includes the harness's
5 ms post-call accounting window in process time.

| CPU mode | p50 ms | p95 ms | Total elapsed s | CPU s | CPU share | Peak RSS MiB | WER |
|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced (baseline) | 131.0 | 432.4 | 79.56 | 630.2 | 24.8% | 2543 | 1.75% |
| Performance | 120.0 | 348.7 | 69.45 | 947.6 | 42.6% | 2547 | 1.75% |

Exact text matched on every clip (44/94/10/4 errors). Median paired latency
fell 10.4% (signed-rank p = 7.8e-55), but CPU seconds rose 50.4%. Private
memory at the end rose from 955 to 1063 MiB. This is a latency option, not
an efficiency improvement. Only the Ryzen 9 7950X3D was measured.

To compare modes on the same release build, with no other Trit overrides:

```powershell
$lib = 'target/release/trit_ffi.dll'
uv run --no-project --python 3.12 --with numpy --with scipy --with whisper-normalizer==0.1.12 python oploop/ab.py target/tech-bench/trit-check/trit-cohere2-q8_0 $lib $lib --env-a TRIT_CPU_MODE=balanced --env-b TRIT_CPU_MODE=performance --sets clean,other,tech,tts16 --alternate-order --rounds 2 --save target/cohere-modes.json
```

## Reproduce

Build with `cargo build --release --workspace --locked`. Install the four checkpoints above in separate folders (one file per GGUF directory) and prepare the repository's four clip sets with transcripts. The paths below are the local folders used here; substitute your own. Use a quiet machine with Windows GPU performance counters, no `TRIT_*` overrides, and the same cached models for startup measurements.

```powershell
$models = [ordered]@{
  'v3-q8' = 'target/tech-bench/trit-check/trit-parakeet-v3-q8_0'
  'unified' = 'target/tech-bench/trit-check/trit-parakeet-unified-q8_0'
  'v3' = 'models/parakeet-tdt-0.6b-v3'
  'cohere' = 'target/tech-bench/trit-check/trit-cohere2-q8_0'
}
$options = @('run','--no-project','--python','3.12','--with','numpy','--with','psutil','--with','whisper-normalizer==0.1.12','--with','pywin32','python')
$order = foreach ($device in 'gpu','cpu') { foreach ($name in $models.Keys) { "$name-$device" } }
foreach ($round in 1..2) {
  foreach ($key in $order) {
    $name, $device = $key -split '-(?=gpu$|cpu$)'
    uv @options bench/usage.py $models[$name] $device "target/usage/$key-$round.json"
    if ($LASTEXITCODE) { throw $key }
  }
  [array]::Reverse($order)
}
foreach ($round in 1..3) {
  foreach ($name in 'cohere','v3','unified','v3-q8') {
    foreach ($device in 'cpu','gpu') {
      uv @options bench/usage.py $models[$name] $device "target/usage/$name-$device-start-$round.json" --startup-only
      if ($LASTEXITCODE) { throw $name }
    }
  }
}
uv @options bench/usage_report.py target/usage
uv @options bench/usage.py $models['v3'] gpu target/usage/stability.json --check-starts 20
```

`usage_report.py` checks per-set word-error ceilings, repeat text, startup text, clip identity, build consistency, logged fallbacks and measured GPU activity. It exits nonzero on regression. Run locally on the model host; hosted CI lacks the four checkpoints and GPU counters. Timings are diagnostic, not CI budgets. To repeat the CPU thread trial use `oploop/ab.py <unified folder> <DLL> <same DLL> --env-b TRIT_THREADS=8 --sets clean,other,tech,tts16 --rounds 2 --alternate-order --burst` with the same Python packages plus SciPy. For V3 use the V3 folder, `TRIT_DEVICE=gpu`, `TRIT_GPU_BACKEND=cuda`, four rounds and `TRIT_THREADS=4` on B only.
