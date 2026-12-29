# Parakeet batch throughput

Use `Trit::transcribe_batch(&clips, &options)` for independent 16 kHz mono
recordings. Output order matches input order. For offline work, sort by
duration first and retain the indices to restore order. The wgpu path groups
up to 16 recordings and 1,024 encoder rows. It keeps attention, convolution,
decoder state and timestamps local to each recording. Other paths use
per-recording transcription. A batch waits for every result.

## Reproduce on Windows

With the English clean, other and tech WAVs in bench/clips and NumPy installed,
run these PowerShell commands from the repository root.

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
Get-Content target/inputs.txt | & $exe $model 1 440 440 1 1 440 440 1 > target/standard.jsonl
foreach ($mode in 'int8','mixed') {
    $env:TRIT_ARC_XMX = $mode
    Get-Content target/inputs.txt | & $exe $model 440 440 440 440 > "target/$mode.jsonl"
}
Remove-Item Env:TRIT_ARC_XMX
```

Check stderr for "Arc XMX encoder active" and the requested mode. XMX is
experimental and limited to the tested Arc Pro B65 Vulkan driver 101.9261
on Windows. The fragment mapping assumes 32 lanes, columns selected by
lane modulo 16, and even and odd rows owned by separate half-subgroups.
Other devices use the standard kernels. The INT8 path accumulates each
32-element block into integers before applying its two scales. Mixed mode
also uses FP16 inputs with FP32 accumulation in the two convolution
projections. Rounding can change transcripts.

Each JSON line contains the submitted duration, wall time, RTFx, times per
API call and all output strings. The timer covers frontend through text.
Model load, WAV reading, sorting, one warm-up call per run and JSON output
are excluded. The numerator counts the actual samples after the shared
silence cut. Size 1 calls transcribe_with. Size 440 submits all recordings
in one call and includes internal grouping.

## Measurements

Parakeet Unified English Q8_0, Arc Pro B65, 200 clean + 200 other + 40 tech
clips, 2,964.225 seconds. Medians of four warm runs, sorted by original
WAV length. Text differences are relative to the serial Vulkan baseline.

| Vulkan mode | RTFx | Changed clips | Word errors / 8,297 |
| --- | ---: | ---: | ---: |
| Serial | 326.4 | 0 | 173 |
| Batched | 636.7 | 0 | 173 |
| Batched XMX INT8 | 817.2 | 0 | 173 |
| Batched XMX mixed | 1,024.2 | 2 | 174 |

Mixed mode changed "state" to "states" in clean/4077-13754-0007 and
punctuation in clean/8224-274381-0005. This measures aggregate throughput
on the short English set. It does not predict streaming latency or speed
on one long recording.

## Rebuild the embedded kernels

From src/gpu/shaders/xmx with glslang 16.7.0, run

```powershell
glslang -V --target-env vulkan1.3 -Os int8.comp -o int8.spv
glslang -V --target-env vulkan1.3 -Os half.comp -o half.spv
```
