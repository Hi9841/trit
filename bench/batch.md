# Parakeet batch throughput

Use `Trit::transcribe_batch(&clips, &options)` for independent 16 kHz mono
recordings. Output order matches input order. For offline work, sort by
duration first and retain the indices to restore order. The wgpu path groups
up to 48 recordings, 3,072 encoder rows and 56 blocks of 128 queries.
It keeps attention, convolution, decoder state and timestamps local to each recording. Other paths use
per-recording transcription. A batch waits for every result.

## Reproduce on Windows

Put the English clean, other and tech WAVs and references in bench/clips.
Install NumPy and whisper-normalizer and run these PowerShell commands
from the repository root.

```powershell
$env:CARGO_PROFILE_RELEASE_LTO = 'off'
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = '16'
cargo build --release --example batch_bench
python bench/batch_clips.py target/float-clips > target/inputs.txt
$env:TRIT_GPU_BACKEND = 'wgpu'
$env:WGPU_BACKEND = 'vulkan'
$exe = 'target/release/examples/batch_bench.exe'
$model = 'models/parakeet-unified-en-q8'
$env:TRIT_ARC_XMX = ''
foreach ($mode in 'mixed','int8') {
    $env:TRIT_ARC_XMX = $mode
    Get-Content target/inputs.txt | & $exe $model 440 440 440 440 > "target/$mode.jsonl"
}
Remove-Item Env:TRIT_ARC_XMX
Get-Content target/inputs.txt | & $exe $model 440 440 440 440 > target/std.jsonl
Get-Content target/inputs.txt | & $exe $model 1 1 1 1 > target/serial.jsonl
python bench/batch_report.py target
```

Check stderr for "Arc XMX encoder active" and the requested mode. XMX is
experimental and limited to the tested Arc Pro B65 Vulkan driver 101.9261
on Windows. The fragment mapping assumes 32 lanes, columns selected by
lane modulo 16, and even and odd rows owned by separate half-subgroups.
Before accepting the pipelines the runtime verifies a full output tile with
different values at every cell. A failed self-test or unsupported driver uses
the standard kernels. The INT8 path accumulates each
32-element block into integers before applying its two scales. Mixed mode
also uses FP16 inputs with FP32 accumulation in the two convolution
projections. Rounding can change transcripts.

Each JSON line contains the submitted duration, wall time, RTFx, times per
API call and all output strings. The timer covers frontend through text.
Model load, WAV reading, sorting, one full warm-up pass per run and JSON output
are excluded. The numerator counts the actual samples after the shared
silence cut. Size 1 calls transcribe_with. Size 440 submits all recordings
in one call and includes internal grouping.

## Measurements

Parakeet Unified English Q8_0, Arc Pro B65, 200 clean + 200 other + 40 tech
clips, 2,964.225 seconds. Medians of four warm runs, sorted by original
WAV length. Text differences are relative to the serial Vulkan baseline.

| Vulkan mode | RTFx | Changed clips | Word errors / 8,297 |
| --- | ---: | ---: | ---: |
| Serial | 328.4 | 0 | 173 |
| Batched | 706.8 | 0 | 173 |
| Batched XMX INT8 | 924.0 | 0 | 173 |
| Batched XMX mixed | 1,163.2 | 2 | 174 |

Mixed mode changed "state" to "states" in clean/4077-13754-0007 and
punctuation in clean/8224-274381-0005. This measures aggregate throughput
on the short English set. It does not predict streaming latency or speed
on one long recording.

## What would 10,000× require?

The time budget would be 296.4 ms. The 440 clips produce 37,221 encoder rows
and the sum of squared clip lengths in rows is 4,650,801. The following is
a compute estimate for the current precision mix at advertised peak rates,
counting a multiply and an add as two operations and ignoring padded rows.

| Work for 24 layers of width 1,024 | Useful operations | Peak rate | Ideal time |
| --- | ---: | ---: | ---: |
| INT8 projections, 20 squared widths per row per layer | 37.47 trillion | 197 TOPS | 190.2 ms |
| FP16 projections, 3 squared widths per row per layer | 5.62 trillion | 98.5 TFLOPS | 57.1 ms |
| FP32 attention, three dot products per query/key and channel | 0.686 trillion | 12.28 TFLOPS | 55.8 ms |

These sequential kernels alone add up to about 303 ms at peak, before
subsampling, normalization, quantization, softmax, decoder or memory stalls.
This estimate assumes the current arithmetic and scheduling. It does not
bound designs that change either one. Intel lists the
[B65 peak rates](https://www.intel.com/content/www/us/en/products/sku/245796/intel-arc-pro-b65-graphics/specifications.html).
The FP16 estimate uses the 1:2 FP16 to INT8 ratio in Intel's
[Xe2 operations per clock table](https://cdrdv2-public.intel.com/824434/2024_Intel_Tech%20Tour%20TW_Xe2%20and%20Lunar%20Lakes%20GPU.pdf).

## Rebuild the embedded kernels

From src/gpu/shaders/xmx with glslang 16.7.0, run

```powershell
glslang -V --target-env vulkan1.3 -Os int8.comp -o int8.spv
glslang -V --target-env vulkan1.3 -Os half.comp -o half.spv
```
