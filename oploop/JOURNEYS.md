# Journeys

What a user waits for: one dictation or one file, transcribed with Trit's defaults
(auto precision, auto device, mapped weight cache; Whisper and Moonshine with 5 beams).
Measured with `oploop/ab.py` from the repository root: fresh process per side, one
warm-up clip, then every clip of the set, one call each. Set `TRIT_DEVICE=cpu` to
measure CPU paths on Parakeet models.

| ID | Journey | Command (A, B = trit_ffi library paths) | Metric | WER floor (456 clips) |
|---|---|---|---|---|
| J1 | Whisper tiny, one clip | `ab.py whisper-tiny A B --rounds 3` | median ms, test-clean (200) | 760 |
| J2 | Whisper base.en, one clip | `ab.py whisper-base.en A B --rounds 3` | median ms, test-clean | 468 |
| J3 | Moonshine tiny / base, one clip | `ab.py moonshine-tiny A B`, `ab.py moonshine-base A B` | median ms, test-clean | 557 / 415 |
| J4 | Parakeet Redux (TDT's model) | `TRIT_DEVICE=cpu ab.py parakeet-redux A B` | median ms; CPU errors 81/172/34 (clean/other/tech) | 293 |
| J5 | S1-mini cleanup | `ab.py x A B --cleanup` | median ms per case | 42 errors, 37 exact |

WER check for a candidate: `ab.py <model> A B --rounds 1 --sets clean,other,tech,tts16`
(totals) and `bench/wer_rule.py` after a full rerun.

`ab.py` also reports round CPU time (all threads) and memory per side. The clips live
in `bench/clips` (`uv run bench/librispeech.py` fetches `clean` and `other`).

## Stability and long runs

| ID | Journey | Command | Metric |
|---|---|---|---|
| J9 | One clip, 40 calls with no pause | `steady.py <model> A [B] --tests repeat` | p50, p95, max; p95 / p50 |
| J10 | One clip after 0.2, 1, 3 s idle and `release_memory` | `steady.py <model> A [B] --tests gap` | p50 by idle time |
| J11 | Time per audio second, 1 to 90 s | `steady.py <model> A [B] --tests length` | ms per audio second |
| J12 | Same words with level, pause, noise, offset, pace shifts | `steady.py <model> A [B] --tests delivery` | text diffs vs plain, errors, ms |
| J9L | One clip while other threads spin | `steady.py <model> A [B] --tests load --loads 0,8,16` | p50, p95, max by load |
| J13 | Cold startup and attach cost | `attach.py <model> <trit.exe> <trit_ffi.dll>` | cold CLI ms, first Python text ms, non-16 kHz checks |
| J14 | Long recordings | `ab.py <model> A B --sets long-clean,long-other` (`bench/long_clips.py` makes the sets) | median ms, errors (Redux CPU: 187 and 479), peak working set |
| J15 | Calls that arrive while others run | `tail.py A [B] --loads redux,two-teams,all`; `contract.py check B` for the responses | p95 and p99 from due to answer; 0 wrong texts |

## GPU and ISA micro-journeys

- **Parakeet Redux GPU:** `python oploop/gpu_pair.py --backend <vulkan|dx12|metal> A B models/parakeet-redux <results.json> <clip.wav>...` on `bench/clips/tts16` (and `long-clean` to qualify). Both binaries must report the same adapter, backend, and f16 support. Use `TRIT_GPU_PROFILE=1` in a separate process to inspect per-pass GPU timestamps.
- **Forced AVX2 five-beam decode:** set `TRIT_DEVICE=cpu` and `TRIT_ISA=avx2`, then run `ab.py moonshine-tiny A B --rounds 5 --sets clean` in both orders (`A B` and `B A`), plus `whisper-tiny --sets tts16`.
- **Isolated kernels:** `cargo run --release --example kernel_bench -- <peak|ternary|int8|q8_0|f32|f16|nn|attention|softmax|beam> ...`.

## CPU efficiency (Windows 7950X3D)

Set `TRIT_DEVICE=cpu` and leave `TRIT_THREADS` and `TRIT_ISA` unset on the control. `D` is the absolute path to `target/trit-oploop/cpu-opt/efficiency`. Under the exclusive `oploop/bench.lock`, run:

```
uv run --offline --no-project --python 3.12 --with numpy --with scipy --with whisper-normalizer==0.1.12 python oploop/ab.py parakeet-redux A B --sets tts16 --rounds 4 --alternate-order --save RESULT.json
uv run --offline --no-project --python 3.12 --with numpy python oploop/efficiency.py RESULT.json
```

For A/A use `D/base.dll` twice. For isolated variants put `D/spin1.dll`, `D/spin0.dll`, or `D/dispatch.dll` on side B. For a runtime configuration use the control twice and `--env-b TRIT_THREADS=N` (this override also changes placement). Check `clean` and `clean,other,tech` on a promising candidate, with `--burst` for a back-to-back guard. Normal runs charge process CPU through a 5 ms post-call gap; burst runs preload audio and defer scoring until all calls finish. Never compare different modes or corpora. The summary checks every raw transcript, takes each round's total CPU time, p50 and p95, then reports the median paired B/A and range. `ab.py` saves raw rows before checking and withholds the timing verdict if any round differs from the reference.
