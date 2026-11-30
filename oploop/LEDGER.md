# OpLoop ledger: Trit speed at beam-5 int8 accuracy

## Workspace

- Baseline: `oploop/baseline/trit_ffi.dll` and `trit-src.tgz`, the tree of 2026-10-22 03:12
  (Whisper/Moonshine 5 beams, Transformers rules; int8 from 384 wide; pool 16 MB; S1 int8 head).
- Work: the working tree (`trit/`). The kept changes are in commit `cdec553`.
- Machine: AMD Ryzen 9 7950X3D (16 cores, 2 CCDs), 32 GB, Windows 11.
- Runtime: Rust 1.98.1 release (fat LTO), Python 3.12 harness through the ctypes binding.

## Correctness floor

| Check | Command | Baseline result |
|---|---|---|
| WER totals | `ab.py ... --sets clean,other,tech,tts16` | tiny 760, base.en 468, moon-tiny 557, moon-base 415, Redux 293, v3 207 |
| TDT ratchet | `uv run bench/accuracy.py <bench-asr.exe> clean other tech tts16 --engine native` | 81/172/34/6 |
| Lint | `cargo clippy --workspace --all-targets --release -- -D warnings`, `cargo fmt --check` | clean |
| Skill | `trit skill --check skill/SKILL.md` | current |

## Noise

A/A Whisper tiny, 3 rounds x 200 clips: medians 64.8-66.9 ms, per-clip ratio 1.002,
p = 0.83, 0 texts differ.

## Journeys

| ID | Journey | Baseline (median, range, n) | Current | Change |
|---|---|---|---|---|
| J1 | Whisper tiny | 65.4 ms (64.8-66.9, 3x200) | | |

## Iterations

### Profile P-1 (Whisper, 200 test-clean clips, CLI, timers; one run, not a reported number)

| Stage | tiny ms | base.en ms |
|---|---:|---:|
| encode | 5581 (36 %) | 10863 (41 %) |
| decoder layers in beam steps (`whisper/model.rs` step_beams) | 3585 (23 %) | 6945 (27 %) |
| beam work: log-softmax, top-k, sort (`beam.rs` search) | 2651 (17 %) | 2571 (10 %) |
| output projection (`embed.forward`, f16 table 51864 rows) | 2060 (13 %) | 2952 (11 %) |
| cross K/V layout (`session`) | 597 (4 %) | 1229 (5 %) |
| prompt | 382 | 692 |
| mel | 132 | 121 |
| total | 15543 | 26198 |

### I-001 beam log-softmax without vocabulary-sized vectors

- Journey: J1 (also J2, J3)
- Profile: `beam.rs` `log_softmax` + `top` per beam per step: 2651 ms of 15543 (17 %) on tiny.
- Hypothesis: `log_softmax` allocates and fills two 51864-float vectors per beam per
  step (about 0.8 MB written per beam step), and `top` scans a third. Computing the
  log-sum-exp in a reused per-thread buffer and taking the top-k straight from the
  logits (minus the same normalizer) should cut the beam work by half or more:
  about 6 ms of 66 ms per tiny clip.
- Test: the same text on all 200 clips (A/B `texts differing: 0`) and the same errors:
  the arithmetic is the same, in the same order.
- Result: J1 tiny A 64.3 ms (62.9-65.5) vs B 61.7 ms (60.8-62.6), per-clip ratio 0.940,
  p = 0.0088, 3 rounds x 200 clips; errors 231 = 231, 0 of 200 texts differ.
- Other journeys: J2 base.en 110.1 vs 110.3 ms, ratio 0.997, p = 0.68 (no change), 0 texts differ.
- Decision: KEEP (commit `cdec553`). Base.en did not move: its beam work is a smaller
  share and the saving is inside its noise.

### Profile P-2 (Whisper encoder and decoder steps, 200 test-clean clips, timers)

| Part | tiny ms | base.en ms |
|---|---:|---:|
| encoder attention (f32, 1500 x 1500) | 2696 | 5224 |
| encoder dense + norms + GELU (int8 from 384 wide) | 2342 | 4936 |
| encoder conv stem | 395 | 517 |
| decoder self-attention (beams, per step) | 1148 | 1974 |
| decoder cross-attention | 1084 | 2330 |
| decoder dense | 915 | 1944 |

Encoder attention: ~6.9 G FMA per tiny clip in 13.5 ms = ~44 % of f32 FMA peak.
Encoder int8 dense: ~10.6 G int8 MAC in 11.7 ms = ~20 % of VNNI peak.

### I-002 int8 product parallel over frames too

- Journey: J1, J2 (also J3, J4 v3, J5)
- Profile: encoder int8 dense 2342 ms of 15543 (15 %) on tiny.
- Hypothesis: `Int8::forward` (`src/cpu/int8.rs`) makes one task per 32 outputs and
  each task runs all frames. A 384-wide output (tiny attention out, fc2) gives 12 tasks for
  16 threads: 4 idle. Tasks over (frame chunk x output block) keep all threads busy;
  each output keeps the same sum in the same order. Expected: encoder dense about 25 %
  faster, about 3 ms of 62 ms per tiny clip.
- Test: 0 texts differ on 200 clips (same arithmetic per output).
- Result: J1 tiny A 62.3 ms (62.0-63.0) vs B 60.8 ms (58.9-62.6), ratio 0.975, p = 0.18;
  J2 base.en 113.0 vs 114.1 ms, ratio 0.995, p = 0.51; 0 texts differ.
- Decision: REVERT (no significant gain). Idle threads in narrow int8 layers are not the
  limiter of the int8 time; find it inside the layer before the next change.

### Profile P-3 (inside int8 layers, Whisper encoder, 200 clips)

| | tiny | base.en |
|---|---:|---:|
| activation quantization (`Quantized::new`) | 820 ms | 1522 ms |
| VNNI kernel | 1180 ms (2.2 T MAC/s) | 2788 ms (2.5 T MAC/s) |

### I-003 no zero fill of the reused quantized buffer

- Journey: J1, J2 (also J4 Redux and v3: the ternary and int8 products share `Quantized`)
- Profile: `Quantized::new` (`src/cpu/kernels.rs:428`) 820 ms of 2000 ms int8 time on tiny.
- Hypothesis: `values.clear(); values.resize(m * k, 0)` zero-fills m x k bytes on the
  calling thread, single-threaded, before the parallel quantizer overwrites every byte:
  about 4.6 MB per tiny encoder layer, ~1.8 ms per clip. Growing the buffer only when it
  is too short removes the fill in steady state: about 1.5 ms of 62 ms per tiny clip.
- Test: 0 texts differ (the quantizer writes every value it reads later); Redux ratchet.
- Result: J2 base.en A 110.0 ms (109.4-117.4) vs B 107.3 ms (105.8-110.2), ratio 0.959,
  p = 0.0074; J1 tiny 61.7 vs 59.9 ms, ratio 0.952, p = 0.03; J4 Redux 34.8 vs 34.7 ms,
  p = 0.66. 0 texts differ on all three (231, 124, 81 errors on both sides).
- Decision: KEEP (commit `cdec553`).

### I-004 TDT beam search (Parakeet Redux and v3), 2026-10-23

- Hypothesis: a frame-synchronous beam over TDT paths (top tokens x every
  duration, paths with the same tokens merged) lowers word errors of
  Parakeet Redux, TDT's model.
- Result (trit CLI, whole clips, errors clean/other/tech/tts16, median ms):
  Redux greedy 78/180/35/8 = 301 (27-44 ms); beam 2: 300 (108-133 ms);
  beam 4: 301 (276-350 ms); beam 8: 301 (435-539 ms). Parakeet v3 greedy
  207 (31-40 ms), beam 4: 202 (262-333 ms).
- Decision: REVERT. No gain on Redux; 2.4 % on v3 at 8x the time is not
  worth about 190 lines. The patch is kept outside the repo.

### I-005 app path: parts of at least 10 s between pause cuts, 2026-10-23

- Hypothesis: the app cuts a take at the first 500 ms pause after 3 s and
  transcribes each part alone; the cuts inside sentences cost words.
- Result (app path, word errors clean/other/tech/tts16): Redux 3 s
  81/185/34/8 = 308, 10 s 82/173/34/6 = 295, whole clips 293. v3 215 -> 208.
  Wait after release, 20 longest test-other clips at real speed (median):
  Redux 34 -> 80 ms, v3 39 -> 91 ms; 15 s parts: 90 / 97 ms, no fewer errors.
- Decision: REVERT. The owner judged 46 ms more wait not worth 4 % fewer errors;
  next: keep 3 s parts and give each part the audio before its cut as context.

### I-006 app path: the audio before a cut as context for the next part, 2026-10-23

- Hypothesis: keep 3 s parts, but decode each part with 1 to 4 s of the
  audio before its cut (started at the quietest 10 ms) and write only the
  words after the cut (new Options::context).
- Result (app path, errors all sets): Redux 308 -> 303; v3 215 -> 222.
  A context that starts inside a word made v3 write nothing for a whole
  part; the quiet start fixed that, but v3 stayed worse.
- Decision: REVERT. Too small and mixed for a new public option. Patch kept
  outside the repo.

## Sessions of 2026-10-27 (run in the TDT checkout before Trit moved here)

Their iteration IDs start with S, apart from the I-004 to I-006 above. Paths in
`oploop/results/` and `trit/src/...` are those of the TDT checkout; the code is
now in `src/cpu/team.rs`, `src/cpu/half.rs`, `src/models/parts/fastconformer.rs`,
`src/models/parts/transducer.rs`, and `src/models/families/parakeet.rs`.

### Session 2026-10-27: latency stability (J6)

The user saw 145 ms for "We need different icons." (about 2 s of speech); the same
engine takes about 12 ms for a phrase of that length. The app history
(`%APPDATA%\tdt\TDT\config\stats.json`) shows the app 2 to 10 times slower than the
isolated bench on the same takes, for example 144 ms in the app against 64 ms in the
bench for take-1793044070928 (10 s).

| ID | Journey | Command (from `desktop/`) | Metric |
|---|---|---|---|
| J6 | One Redux take by engine state and CPU load | `uv run --no-project --python 3.12 python ../oploop/idle.py --lib <dll> --states <s> --load <N>` | median and max ms per clip, n rounds |

Clips: three of the user's own takes (`target/accuracy/takes`, not in git): 1.6 s,
2.9 s, 10 s.

### Profile P-4 (J6 by state, load 0, n = 6)

| State | 1.6 s | 2.9 s | 10 s | faults (1.6 s) |
|---|---:|---:|---:|---:|
| warm | 11.5 | 18.4 | 63.9 | 40 |
| released (the app's state 5 s after a take) | 12.8 | 19.6 | 60.2 | 1934 |
| trimmed (EmptyWorkingSet) | 24.1 | 30.8 | 75.3 | 55386 |
| idle 15 s | 12.1 | | | 103 |
| released + idle 15 s | 12.8 | | | 2026 |

The idle release costs about 1 ms; idle time costs nothing; a trimmed working set
costs about 12 ms. None of them gives 145 ms.

### Profile P-5 (J6 warm, by CPU load, n = 15)

| Busy processes (32 logical CPUs) | 1.6 s | 2.9 s | 10 s |
|---|---:|---:|---:|
| 0 | 11.4 (max 12.0) | 18.7 (24.7) | 62.3 (66.4) |
| 16 | 15.8 (19.9) | 26.6 (29.2) | 93.2 (101.8) |
| 32 | 519.2 (793.0) | 516.0 (660.5) | 935.9 (1029.9) |

### SI-004 team threads above normal priority

- Journey: J6 under load (also J4: no change expected at load 0)
- Profile: P-5. At full load a 1.6 s take is 45 times slower.
- Hypothesis: `trit/src/cpu/team.rs` runs about 1,200 parallel steps per take, and the
  caller spin-waits each step until every worker is done (`busy == 0`). The workers
  and the caller run at normal priority, so with all CPUs busy each step waits for
  a descheduled worker to get a new quantum. Running the workers, and the caller while
  it is inside the engine (`enter`), at THREAD_PRIORITY_ABOVE_NORMAL lets them preempt
  normal-priority work. Expected: J6 at load 32 within 2 times of load 0 (under 30 ms
  for the 1.6 s clip), load 0 unchanged, same text.
- Test: same text on the J6 clips and the Redux ratchet (81/172/17).
- Result, back to back (no gap), load 32, n = 8 x 2 processes per side: A 3096 / 3856 ms
  median (1.6 s clip), B 39 / 34 ms; load 0: A 11.6 / 11.3 ms, B 11.1 / 11.6 ms. Same
  text on every clip. Gate: ratchet 81/172/17 (equal), clippy and fmt clean.
- Result, 1 s gap before each take (closer to real dictation), load 32, n = 10 x 3
  processes per side, 1.6 s clip: A 676 / 717 / 717 ms; B 2001 / 78 / 1968 ms. B is
  bimodal per process and its slow mode is worse than A. Load 24 (no
  oversubscription), n = 6 x 3: A 19-25 ms, B 20-27 ms, no difference.
- Decision: REVERT. Not better beyond noise; worse in some processes.
- Trace (temporary build, not kept; `oploop/results/T_trace_trit_ffi.dll`): in a slow
  process, 1065 stalled steps in 16 takes. On each, the caller's own share of the step
  took about 9.3 ms (normal: under 1 ms), the same for 8 or 125 tasks: a fixed wait,
  not slow arithmetic. The workers then spin out (3 ms) and park mid-take
  (`parked-at-start` 4-6), so each step also pays a wake-up.
- A team at THREAD_PRIORITY_TIME_CRITICAL (test build `X_tc_trit_ffi.dll`, not a
  candidate) is bimodal the same way (2086 / 36 / 2071 / 79 ms). So the starved
  threads' priority boost is not the cause. Next: an ETW context-switch trace (WPR,
  needs an elevated shell) of one slow process to name the wait.

### Journey J7: latency after release through the app path, under native load

`python ../oploop/realtime.py <bench-asr.exe> [<B bench-asr.exe>] --loads 0,24,32 --runs 3`
from `desktop/`: `bench-asr --realtime` feeds 8 of the user's takes (1.6 to 10 s,
`target/accuracy/takes-short`) at speaking pace through
`SttEngine::transcribe_live_reporting`; `oploop/results/spin.exe N` (native) is the load.

Baseline A (`oploop/results/realtime-A.txt`), Redux, n = 24 takes per load:

| Busy threads | median | p90 | max |
|---|---:|---:|---:|
| 0 | 26 | 57 | 87 |
| 24 | 43 | 86 | 136 |
| 32 | 6358 | 7907 | 10277 |

At load 32 the three processes gave medians of 698, 7006, 6433 ms: bimodal in the app
path too, so the Python harness did not cause it.

### SI-005 yield the CPU while a team thread waits

- Journey: J7 at load 32 (also J7 at load 0, J4: must not slow down)
- Hypothesis: a step ends only when all 8 team threads (pinned to one CCD) have run.
  With more ready threads than CPUs, the team threads that run spin and use their own
  time slice, while a teammate waits for a CPU, often one that a spinning teammate
  holds. Calling `std::thread::yield_now` (SwitchToThread) in the wait loops, after a
  short pure spin, gives that CPU to a ready thread, often the teammate. With no load,
  SwitchToThread returns at once when nothing else is ready. Expected: J7 at load 32
  under 200 ms median; load 0 within noise of 26 ms; same text.
- Result (`oploop/results/realtime-I005.txt`, stopped after the first load-32 pair):
  load 0 A 25/25/26 ms vs B 25/24/24 ms; load 32 A 686 ms vs B 17152 ms median.
- Decision: REVERT. A thread that yields goes to the back of the queue, and the busy
  threads, which never yield, take its CPU for a full time slice.

### Profile P-6 (J7, app path, normal priority; temporary trace build `T5_trace_bench-asr.exe`)

Per take: the caller's wait after its own tasks, split into the time while tasks still
run and the time after every task is done (waiting only for workers to check in).

| Load | latency | wait while tasks run | wait after all tasks done |
|---|---:|---:|---:|
| 0 | 16-84 ms | 0.6-17 ms | 0.1-0.2 ms |
| 32, slow process (2 of 3) | 5781-9030 ms | 335-1778 ms | 3015-5050 ms |
| 32, fast process (1 of 3) | 456-846 ms | 138-514 ms | 111-221 ms |

### SI-006 a step ends when its tasks are done, not when every worker checked in

- Journey: J7 at load 32 (J7 at load 0 and J4 must not slow down)
- Hypothesis: `Team::for_each` (`trit/src/cpu/team.rs`) waits for `busy == 0`, so every
  worker must get a CPU once per step, even one that took no task. P-6: that wait is
  3-5 s of a 6-9 s take at load 32. Claiming tasks with one atomic word that holds
  (job number, task count, next task), and waiting for a count of finished tasks,
  lets the threads that run finish the step: a worker that wakes late finds no task
  and no job to read. Expected: J7 at load 32 below the fast-process level (under
  500 ms median), with no slow mode; load 0 within noise; same text and ratchet.
- Correctness: same text as A on 486 clips (takes 46, clean 200, other 200, tech 40;
  `bench-asr --native`, times removed, `cmp`). Ratchet 81/172/17 (equal). Clippy and
  fmt clean on trit and desktop.
- Result (`oploop/results/realtime-I006.txt`), A = `A5_bench-asr.exe`, B =
  `B6_bench-asr.exe`, interleaved, 3 processes x 8 takes per side and load:

  | Load | A median / p90 / max | B median / p90 / max | rank-sum p (B faster) |
  |---|---|---|---:|
  | 0 | 32 / 76 / 119 | 32 / 72 / 110 | 0.55 (no change) |
  | 24 | 286 / 486 / 632 | 164 / 326 / 359 | 0.0026 |
  | 32 | 5385 / 6349 / 8992 | 944 / 2105 / 2628 | 6.5e-06 |

  The prediction (under 500 ms at load 32) was not met: the gain is 5.7 times, and the
  6 s mode is gone (B process medians 1042, 1112, 308 ms).
- Decision: KEEP (`trit/src/cpu/team.rs`, copy in `oploop/results/team.rs.I006`).
  Not committed: the file also holds earlier uncommitted work (the panic handling).
- Remaining at load 32: about 1 s. By P-6 it is the wait while claimed tasks run (a
  worker preempted inside its task) and the caller's own preemption.

### Profile P-7 (J7, SI-006 kept, load 32; temporary trace build `T6_trace_bench-asr.exe`)

Per take (whole take, speech included), 3 processes x 8 takes:

| | load 0 | load 32 |
|---|---:|---:|
| caller's own tasks | 13-100 ms | 90-683 ms |
| caller's wait for tasks other threads claimed | 1-10 ms | 114-613 ms |
| caller's share of tasks | 8-13 % | 13-50 % |
| latency after release | 19-85 ms | 300-1304 ms |

A Redux step already has 32 or more tasks for 8 threads (`kernels.rs:194`), so smaller
tasks would not help: a worker paused inside a task resumes only at its next time
slice, whatever the task size.

### SI-007 team threads above normal priority, on top of SI-006

- Journey: J7 at loads 24 and 32 (J7 at load 0 must not slow down)
- Hypothesis: SI-004 failed while each step waited for all 8 threads. With SI-006, only a
  thread that holds a task can delay a step, and P-7 shows that delay (114-613 ms) plus
  the caller's own paused time (90-683 ms) are now most of the take. Workers and the
  caller inside `enter` at THREAD_PRIORITY_ABOVE_NORMAL are not paused by
  normal-priority work. Expected: J7 at load 32 under 200 ms median; load 0 unchanged.
- Correctness: same text as B6 on 486 clips; ratchet 81/172/17; lint clean.
- Result (`oploop/results/realtime-I007.txt`), A = B6 (SI-006), B = B7:

  | Load | A median / p90 / max | B median / p90 / max | p (B faster) |
  |---|---|---|---:|
  | 0 | 26 / 56 / 84 | 25 / 58 / 83 | 0.6 |
  | 24 | 47 / 123 / 205 | 38 / 88 / 137 | 0.13 |
  | 32 | 566 / 639 / 688 | 136 / 898 / 1901 | 0.0096 |

  B process medians at load 32: 128, 838, 125 ms: bimodal again.
- Decision: NOT KEPT ALONE. The median is better, but the tail (p90, max) is worse,
  and the tail is the target of this session. Kept in the tree only as the base of
  SI-008; if SI-008 fails, both go out.

### SI-008 one ideal processor per team thread, on top of SI-007

- Hypothesis: Windows assigns ideal processors round-robin per process. A ready
  thread above normal priority preempts a lower-priority thread only on its ideal
  or last processor; if two team threads share an ideal processor, one waits a time
  slice behind its teammate while other CPUs of its set run normal-priority work.
  That is a per-process chance, which fits the per-process bimodality of SI-004 and
  SI-007. Giving thread i of the team (caller 0, workers 1..) the i-th physical core of
  its set as ideal processor removes the shared case. Expected: J7 at load 32 with
  every process near 130 ms median and max under 300 ms; load 0 unchanged.
- Correctness: same text as B6 on 486 clips; ratchet 81/172/17; clippy and fmt clean.
- Result, load 32, B6 / B7 / B8 interleaved, 6 processes x 8 takes each
  (`oploop/results/realtime-I008-load32.txt`):

  | Build | median | p90 | max | process medians |
  |---|---:|---:|---:|---|
  | B6 (SI-006) | 662 | 1372 | 1597 | 514-1164 |
  | B7 (+ priority) | 316 | 1416 | 1833 | 2 of 6 near 900 |
  | B8 (+ ideal processors) | 128 | 164 | 197 | 117-145 |

  B8 vs B6 p = 1.6e-17; B8 vs B7 p = 8.5e-05.
- Loads 0 and 24, B6 vs B8, 3 processes (`realtime-I008-load0-24.txt`): load 24 median
  67 -> 36 ms, max 266 -> 133 ms (p = 0.035). Load 0: 25 vs 26 ms; a paired test per
  take gave +0.9 ms (p = 0.0021).
- Load 0 again, 6 processes, B6 / B8 / B8b (odd CPUs, to avoid CPU 0)
  (`realtime-I008b-load0.txt`), paired per take, n = 48: B8 +0.48 ms (p = 0.031),
  B8b +0.33 ms (p = 0.098). Under the project's p < 0.01 rule this is not a
  significant cost; at most about 1 ms of a 25 ms take. B8 and B8b are within noise
  of each other, so B8 stays as built.
- Decision: KEEP SI-007 and SI-008 together (`oploop/results/team.rs.I008`). The
  slow mode is gone in all 6 processes. Not committed (the file holds earlier
  uncommitted work).

#### Session result: original (A5) vs current tree (B8), one interleaved run

Files: `oploop/results/realtime-session-A5-vs-B8.txt` (load 0, stopped after 4 A and
3 B processes) and `realtime-session-A5-vs-B8-loaded.txt` (3 processes x 8 takes).

| Load | A5 median / p90 / max | B8 median / p90 / max | p (B8 faster) |
|---|---|---|---:|
| 0 | 24-27 per process, max 85 | 25-26 per process, max 91 | (see SI-008 paired test) |
| 24 | 37 / 87 / 135 | 34 / 84 / 131 | 0.33 |
| 32 | 1038 / 4258 / 4624 | 60 / 132 / 139 | 1.5e-09 |

Load 24 varies between runs on this machine (A medians 37 to 286 ms in earlier runs);
in this run it shows no difference. Load 32: A process medians 816, 4217, 844 ms;
B8 60, 64, 64 ms.

### Session 2026-10-27 (2): engine review, Parakeet attention

### Profile P-8 (J8: 44 of the 46 takes, CLI, one process, load 0; temporary timer build, `oploop/results/prof_patch.py`)

Median take 61 ms (sums over the 24 blocks):

| Part | Share | Median per take |
|---|---:|---:|
| Feed-forward ternary products (up + down, both modules) | 38 % | 25.5 ms |
| Attention heads (scores, softmax, values; `team::map` over 8 heads) | 19 % | 8.7 ms |
| qkv, o, pw1, pw2 ternary products | 18 % | 11.2 ms |
| Subsampling | 9 % | 5.7 ms |
| Decoder (greedy TDT) | 8 % | 5.5 ms |
| Mel, speech head, depthwise conv | 3 % | 1.8 ms |

The attention ran one task per head (8 tasks for 8 threads), allocated its buffers on
the workers, computed 2t-1 position columns per query where t are used, and copied
every head's output on the caller after the step.

### SI-009 attention per head and block of queries, broadcast-form products

- Hypothesis: tasks per head and block of 32 queries (`transformer::attention_with`
  layout), `matmul_nn` (no horizontal sums), a band of t+m-1 position columns per
  block, thread-local scratch, output written in the task. Expected: heads part about
  half, take 5-10 % faster.
- Result (`oploop/results/ab-I009b.txt`), A9 (tree) vs B9, 3 rounds x 486 clips:
  31.2 -> 30.1 ms median, per-clip ratio 0.957, paired signed-rank p = 2.3e-69.
  Errors: takes 105/105, clean 81/81, other 172 -> 175, tech 34/34; 35 texts differ.
- Decision: REVERTED. `other` breaks the ratchet. The text change comes from the
  order of the sums: activations are rounded to 8 bits before each ternary product, so
  a last-bit difference moves some roundings and grows. A change to any sum's order
  must therefore pass the ratchet per set; identical text is not reachable for it.
- Harness: `ab.py` now prints a paired signed-rank test on the per-clip medians (the
  rank-sum test pools clips of very different lengths and gave p = 0.045 for the same
  data), the errors per set, and writes all rows with `--save FILE`.

### SI-009c the SI-009 structure with dot-form products (the old sums)

- Hypothesis: keep the task structure, scratch, band, and direct output of SI-009, but
  use the dot-form kernel (`fgemm::matmul_into`, new: `matmul` on the calling thread).
  A value of that kernel does not depend on the tile around it, so every value equals
  the old one: same text. K as rows and V transposed per head are laid out once per
  layer on the caller (pool); the position table is cached per head
  (`[head][position][hd]`), so a block's band of positions is consecutive rows.
- Result (`oploop/results/ab-I009c.txt`), A9 vs B9c, 3 rounds x 486 clips: 31.1 ->
  30.2 ms median, per-clip ratio 0.973, paired signed-rank p = 6.4e-65. Errors equal in
  every set (105/81/172/34); 0 texts differ.
- Decision: KEEP (`trit/src/models/parakeet/model.rs`, `trit/src/cpu/fgemm.rs`).

### SI-010 a per-thread buffer for the conv0 rows of the subsampling strips

- Finding: `conv_strip` (`parakeet/model.rs`) allocated and zero-filled up to 1 MB per
  task on the workers (`vec![0.0; rows * w1 * ch]`); `trit/AGENTS.md` forbids allocation
  per task on worker threads. `conv0_row` writes every value it reads, so no fill is
  needed.
- Change: a thread-local `CONV0` buffer, taken and put back around the loop.
- Result (`oploop/results/ab-I010.txt`), B9c vs B10: 30.3 -> 30.0 ms median, per-clip
  ratio 0.998, paired p = 5.2e-05. 0 texts differ, errors equal per set.
- Decision: KEEP (small gain; removes a breach of the worker rule).

### Dictionary lock (review fix, no speed claim)

`Parakeet` (`parakeet/mod.rs`) kept the dictionary and the English ban without its
pieces in two locks, written one after the other. A `set_dictionary` call during a
transcription on another thread could pair the new dictionary with the old ban. Both
are now one `RwLock<Terms>`. The app sets the dictionary on the transcribing thread,
so the app path did not hit it; the library promises `Send + Sync`.

### SI-011 four rows at once in the f16 matrix-vector product (decoder)

- Hypothesis: `HalfDense::matvec` (joint 8198 x 640 per frame, LSTM 2 x 2560 x 1280 per
  token) ran one row as one chain of dependent FMAs, bound by their latency. Four
  rows side by side, each with its own accumulator, overlap the chains and share the
  loads of `x`; each row's sum keeps its order, so the values do not change.
- Result (`oploop/results/ab-I011.txt`), B10 vs B11: 30.6 -> 29.9 ms median, per-clip
  ratio 0.987, paired p = 2.1e-41. 0 texts differ, errors equal per set.
- Decision: KEEP (`trit/src/cpu/half.rs`).

### Profile P-9 (J8 again, SI-009c, SI-010, SI-011 kept)

Median take 61.0 -> 54.9 ms (same 44 takes, same temporary timer build method). Heads
8.0 -> 5.9 ms, decoder 5.2 -> 4.4 ms. Ternary products are now 61 % of a take, and at
about 2.1 T multiply-adds per second they run near the 8-core VNNI peak (one 512-bit
`vpdpbusd` per cycle, about 2.6 T). The subsampling's f32 products (pw1 1.8 ms,
linear 1.6 ms) run at about half the f32 peak; a faster form changes the order of
their sums and so the text (see SI-009).

### Gates of this session's tree

- Clippy `-D warnings --release` and fmt: clean on trit and desktop.
- Ratchet (`accuracy.py`, `B11_bench-asr.exe`, native): clean 81, other 172, tech 17
  with `TDT_DICTIONARY=assets/dictionary/developer-terms.txt` (A5: 17). No unit tests in
  the repo (no `#[test]`, `#[cfg(test)]`, test folders, or `cargo test` in CI).
- Text: each kept change gave 0 differing texts of 486 against its parent.

### Port to this repository (Trit 0.3.1)

SI-006 to SI-011, the dictionary lock, the precision fix (Parakeet head, subsampling,
LSTM, and embedding load in the requested precision; `Auto` unchanged), and the CTC
ban guard, ported onto v0.3.0. Interleaved A/B, v0.3.0 vs the port, 3 rounds x 486
clips (`ab.py`): 30.9 -> 29.7 ms median, per-clip ratio 0.961, paired p = 1.9e-69;
0 texts differ; errors equal per set (takes 105, clean 81, other 172, tech 34).
Control: `--precision int8` changes 24 of 200 `other` texts (0 before the fix).
Clippy, fmt, and `trit skill --check` clean.

## Session 2026-10-28 (stability)

Goal: the speech-to-text path (Parakeet Redux and v3 first) must not crash, hang,
give wrong or empty text, or grow memory. Method: read the code, then prove each
defect with a real run through `bindings/python/trit.py` (one process per input,
probes kept outside git). Each kept change is a fix, not a speed claim.

### Probe P-S1 (inputs, Redux, before the fixes)

- No defect: empty audio, 1 sample, 0.05 to 0.13 s, 5 s of zeros, DC 0.5, DC under
  speech, speech clipped at full scale, a square wave, uniform noise, int16-scale
  samples (x 32768), 1e-30 and 1e-40 scale (empty, as digital silence), 120 s
  (0.8 s) and 600 s (4.2 s) of speech, `segments` on 120 s.
- 1000 calls on one engine (86 takes and tech clips, cycled): 0 texts change
  between repeats; private bytes 1481 MB after 100 calls, 1417 to 1519 MB up to
  1000, 1343 MB after `release_memory`. `release_memory` after every call (300):
  flat at 1343 MB. One take in three made three times longer (300): 1468 MB, 1344
  MB after release. No growth.
- Two threads on one engine and on two engines, 3 x 20 clips each, with
  `release_memory` from a third thread every 50 ms: 0 texts differ, no error.
- Dictionary: empty list, empty and blank terms, non-ASCII, punctuation, control
  characters, 5000 terms, 100 copies of one term: no error, same text.

### SI-S1 sanitize the samples (`src/audio/mod.rs`, `src/lib.rs`)

- Defect: one NaN, +Inf, -Inf, or 3.4e38 sample in a 10.6 s clip gave empty text
  (`transcribe` and `segments`): the log-mel of its window became NaN. Speech at
  1e20 scale gave empty text too (the power spectrum overflows f32).
- Change: `audio::sanitized` maps non-finite samples to 0 and clamps finite ones
  to +-1e10, before every family. Samples in range are borrowed, not copied.
- Result: the four one-sample cases give the clean text; 1e20 scale gives the
  text with 2 words changed; all-NaN gives "". Commit `7601d9e`.

### SI-S2 safetensors offsets near 2^64 (`src/cpu/tensors.rs`, coldstart's file)

- Defect: an end offset of 2^64 - 1 wrapped past the length check; the load
  panicked with "capacity overflow" (the C ABI gave "internal error (panic)").
- Change: `checked_add` on the offsets. Result: "tensor ... points outside the
  file". Commit `216d288`.

### SI-S3 config and tokenizer that do not fit (`fastconformer.rs`, `parakeet.rs`)

- Defects: `blank_token_id` 99999 loaded, and then every call panicked in the
  embedding lookup (`gemm.rs:234`). A `tokenizer.json` with 2 pieces loaded, and
  every call gave "".
- Change: `blank < vocab` in `Config::parse`; Parakeet load fails when the
  tokenizer has fewer pieces than `vocab - 1`. Commit `567e2fc`.

### SI-S4 long dictionary terms (`dictionary.rs`)

- Defect: `Tokenizer::encode` merges in time quadratic in a word's length. One
  term of 10,000 letters took 2.2 s in `set_dictionary`; 100,000 would take
  minutes.
- Change: terms over 100 characters are skipped (returned as skipped).
  Result: 0.11 s. Commit `d9b61eb`.

### SI-S5 at most 16 beams (`src/lib.rs`, PUBLIC API behavior)

- Defect: `trit_transcribe_with(beam = 10^8)` on Whisper tiny held 14 GB within
  a minute and still grew (each beam clones its decoder caches); the probe was
  stopped by hand.
- Change: `Options::beams` caps at 16; the signature does not change.
  Result: the call returns, with the same text as beam 16. Commit `dbaf577`.

### Not fixed

- One word (1 s) after 40 s or more of silence gives "" (35 s: "At most."; 40,
  50, 58 s of zeros, and 50, 58 s of noise at -70 dBFS: ""). The per-bin
  normalization of `audio/mel.rs` runs over the whole window, so the long
  silence sets the mean and spread. A fix changes the features of every take.
- `RelCache` (`fastconformer.rs`) grows from 375 to 750 positions after the
  first take over 30 s and keeps them: about 74 MB (24 layers x 751 rows x
  1024 x 4 B) that `release_memory` does not return. Bounded by the 60 s window.
- `durations` in `config.json` are not checked: a duration of 2^62 loads and
  gives "".

### Gates of the branch head (`dbaf577`)

- `ab.py parakeet-redux`, baseline v0.3.1 vs head, 1 round, 486 clips: 0 texts
  differ; errors takes 105, clean 81, other 172, tech 34 on both sides.
- `ab.py parakeet-tdt-0.6b-v3`, the same: 0 texts differ; errors takes 56, clean 58,
  other 124, tech 20 on both sides.
- Clippy `-D warnings --release` and `cargo fmt --all --check`: clean.

## Session 2026-11-01 (ultra)

Branch `feat/parakeet-ultra` from `origin/main` (0.4.0). Machine: Ryzen 9 7950X3D,
RTX 4090, Windows 11. Probe (not in the repo): `%TEMP%\ultra-scripts\floor`,
`floor.exe <model> <clip> cpu|auto|switch` (memory after load, after 10 takes, after
`release_memory`; `switch` = load on the GPU, one take, drop, load on the CPU).

### Parakeet Ultra (moondream/parakeet-ultra)

Parakeet TDT 0.6B v3 trained further, f16 matrices, f32 norms, plus `vad_head.*`.
It loads with no engine change. CLI, CPU, 456 clips, whole clips: 260 errors (v3 262,
Redux 356), 36.8 ms median on clean. On the GPU it is slower than on the CPU (101
against 59 ms a take): its int8 CPU weights become f16 on the GPU.

### G-001 the GPU path keeps memory

- Hypothesis: `release_memory` does not clear the GPU pool, and the device allocates
  large blocks, so a GPU model costs RAM and keeps it after the drop.
- Change (`src/gpu/mod.rs`, `release_memory`): `MemoryHints::MemoryUsage`; weight uploads
  flush the queued writes every 32 MB (wgpu kept one staging copy of the whole model
  until the next submit); `gpu::trim` frees the pooled activation and staging buffers
  and is called by `release_memory`. The device stays.
- Test: 200 clean clips, Redux and Ultra, `--device gpu` and `--device cpu`, before and
  after: 0 texts differ in the first round. Redux on the GPU is not stable run to run
  (one punctuation difference per round, in both builds).
- Result (probe, idle, working set / private MB): Redux GPU 736 / 1277 to 438 / 929;
  Redux GPU dropped and released 358 / 731 to 100 / 390; Ultra GPU load peak working set
  2143 to 1071 MB. CPU numbers and take times: same.
- Decision: KEEP.
- Left: the wgpu device and the driver keep about 75 MB working set and 300 MB private
  after the drop. The CPU copy of GPU weights stays (short takes under 48 frames, the
  decoder rows under 48, `warm_positions`, and the GPU fallback read it).

### Open: Ultra on the website (owner: investigate first)

- `bench/runtimes.py` (3 rounds): Trit int8 (the default) 200 errors, 36 ms a clip,
  1050 MB; Trit f16 and f32 198 (127 ms); Transformers fp32 197 (248 ms, 3719 MB).
  `wer_rule.py` would fail on Ultra, so Ultra is not in `TEST_MODELS` or
  `bench/benchmarks.json` yet. The results are in `target/runtimes/results.jsonl`.
- The gap by set: other 119 (int8) / 117 (f16) against 116; tech 20 / 19 against 19;
  clean 56 / 57 against 57.
- Next: find the layers whose int8 products cost the words (Ultra's source weights are
  f16, so int8 is a second rounding), and the one clip where f16 loses a word.
- Sensitivity: on Redux, a gain of 1.00003 (`/ 32767` against `/ 32768`) changes 15 of 46
  take texts and 5 errors on `other`. Error counts that differ by a few words are within
  this noise.

## Session 2026-11-01 (memory)

### M-001 the weight cache (`cpu/store.rs`, PUBLIC API: `LoadOptions::cache`, `Trit::load_reporting`)

- Measured: Parakeet Ultra, private memory 828 MB after load and `release_memory`,
  live heap 734 MB (int8 encoder 592 MB, `RelCache` 70 MB, f32 joint and
  subsampler 39 MB, LSTM and embedding 23 MB). mimalloc held about 120 MB
  over the live heap (Redux too: 425 MB against 300 MB live); the
  `MIMALLOC_ARENA_EAGER_COMMIT`, `MIMALLOC_PURGE_*` options did not change it.
- Rejected: the system allocator as the global allocator. It removes the
  gap (Redux 315 MB, Ultra 746 MB), but `ab.py` gives Redux 4.5 % and Ultra
  4.0 % slower (p < 1e-38), 0 texts differ.
- Change: large weight buffers are `Store`s. With `cache`, the first load
  writes them to `<model>/.trit/`, then loads again from the mapped file; a
  buffer is mapped only when its bytes equal the fresh conversion.
- Result (probe, after `release_memory`): Redux private 425 -> 24 MB, working
  set 324 -> 313 MB; Ultra private 828 -> 21 MB, working set 800 -> 747 MB.
  Load: Redux 110 -> 146 ms, Ultra 354 -> 458 ms; first load 0.75 s and 2.0 s.
- Gate: `ab.py` v0.4.1 against the cache build, 3 rounds, clean, other, tech,
  takes: Redux 0 of 486 texts differ, errors 392 = 392, medians 30.2 and 30.1 ms
  (per-clip ratio 1.006); Ultra 0 of 486, errors 255 = 255, 34.1 and 34.1 ms
  (ratio 0.994). The two ratios go opposite ways: noise.

## Session 2026-11-04 (stable under load)

- Load on the team's own L3 domain, 7950X3D, 16 workers on both hardware threads of
  CCD0, Parakeet Unified, a 20 s take, p50: quiet 120 ms, loaded 222 ms (1.9 times).
  `THREAD_PRIORITY_ABOVE_NORMAL` does not help: the load is on the second hardware
  thread of each team core. The same take with the process on CCD1: 159 ms.
- Quiet, the model runs at the same speed on both CCDs: 120 ms on CCD0 and on CCD1.
  The V-cache gives Parakeet nothing here, so `pick_domain` stays as the first choice
  only, and the team may leave it.
- Change: `Team::steer` reads the per-processor times at each `enter`. With a window of
  200 ms to 30 s and a gap of 25 points or more, the team moves to the quieter domain of
  the same size. It moves through the thread handles, so no barrier waits for a CPU.
- Result under the same load, with TDT's windows: 20 s take 138 to 103 ms, 8 s take
  92 to 70 ms, 46 s take 68 to 43 ms (4 rounds each, steering off to on).
- `keep_full_speed` takes team threads out of Windows power throttling, as the QoS class
  does on macOS. A background app can get lower clocks or, on a hybrid CPU, the slow cores.
  Not measured: this PC has neither, so only the call itself ran.
- Not covered: a load on all cores of both CCDs (this PC crashes under it), and Linux
  (`cpu_times` has no Linux source yet, so a team stays on its first domain there).

### Open: a recording can decode to nothing (seen 2026-11-05)

- Parakeet Unified, Trit 0.6.0 and 0.8.0, greedy: 29 s of clear speech that starts inside a
  sentence gave 0 tokens, and 2 frames less audio gave 98 words. The encoder is healthy (no
  NaN). At frame 4 the first word lost a close call (blank 0.04, word -0.28). The decoder
  then stays in its first state, where the blank leads by more than 10, for the whole clip.
- Rejected: run again from the closest call when a pass has no token. It rescued the clip,
  but the margins overlap: real misses 0.20 to 0.58, no-speech clips 0.18 to 0.6 and up. Room
  noise turned into "I don't want to do it."
- Seen only on audio that starts inside speech: 0 of 400 long takes and 0 of 143 owner takes
  came back empty. TDT's windows treat an empty window as a failed join. Not fixed in Trit.

## Session 2026-11-05 (review fixes, Trit 0.9.0)

A review of the engine for stability gave these changes. The gate compared the `trit` CLI of
`main` (2352bce) with the fixed build, clip by clip, through `safe.cmd` (8 processors).

Text gate, texts that differ between the two builds:

- Parakeet Redux: clean 0 of 200, other 0 of 200, tech 0 of 40, the owner's 143 takes 0, the
  long sets 0 of 200 and 0 of 200 (135 of these clips are over 60 s). With the owner's
  dictionary: takes 0 of 143, tech 0 of 40. With a dictionary of 22 names: long sets 0 of 400.
- Parakeet Unified English (GGUF, `--precision int8`): clean 0, other 0, tech 0, takes 0.
- Whisper tiny (tech 0 of 40, clean 0 of 200), Moonshine tiny, Parakeet TDT-CTC 110M Q8_0,
  Nemotron streaming Q8_0, Parakeet CTC 0.6B, wav2vec2 base: tech 0 of 40 each.
- GPU (`--device gpu`, RTX 4090, Vulkan), `main` against fixed: Redux tech 0 of 40 and clean 0
  of 200, Whisper tiny tech 0 of 40.

Speed, Redux on the 200 clean clips, total of the per-clip times, 4 rounds in turns, fixed
against `main`: 8,157 against 8,149 ms under the 8-processor mask (ratio 1.001), and 8,107
against 8,071 ms with the full mask (1.004). No speed claim for Redux. Whisper tiny under the
8-processor mask: 6,011 to 2,130 ms on tech and 34,789 to 13,367 ms on clean (one run each),
because the team no longer has more threads than the process has cores.

Changes:

- Team size: `engine_threads` counts only the cores inside the process mask and keeps the
  team mask inside it. Linux also stops at `available_parallelism` (a CPU quota is in no mask).
- Hybrid CPUs: with `TRIT_FAST_CORES=1` on Windows, with more than one `EfficiencyClass` and
  4 or more cores of the highest class, the team uses those cores, pinned. Off by default: it
  cannot be measured here (this PC reports class 0 on all 16 cores), and with few fast cores
  all the cores can be the faster team.
- Threads are `trit-speech-{slot}-{index}`. `on_every_thread` gives up after 1 s and runs on
  the caller (a forked child has no workers), so `release_memory` cannot wait without end.
- `trit_last_error` holds the message of a panic on the calling thread.
- `Level::Avx512` needs `avx512bw` and `avx512vl` too: `multiversion!` compiles with them.
- Damaged files: the GGUF header has bounds on the tensor count, the alignment, the sizes, and
  the array depth. `Tokenizer::parse` rejects an id far past its entries. The NeMo and PyTorch
  readers add sizes with a check, and an inflated zip member has a limit of 256 MB. The cache
  index rejects an offset that is not aligned.
- Cache: each cached load deletes `weights-*.tmp` in `.trit/` that are older than one hour.
- Position tables: the table of the load stays. A take over 30 s builds a table apart (about
  148 MB for a model 1,024 wide), and `release_memory` drops it. The long sets cover this path.
- `trit::Cancel` and `Options::cancel` stop a Parakeet call between encoder blocks, decoder
  steps, and windows. No C ABI change.
- Dictionary: a sound check starts at most `SPAN_REACH` frames before its first word, so a long
  pause before a candidate does not add joint rows for each frame. A token id past the
  dictionary tables counts as a piece with no letters.
- GPU: a readback waits at most 10 s (`Device::poll` with a time limit), and after 3 failures
  in sequence all later calls use the CPU.

Rejected, with the measurement:

- Steering without the team's own load (`GetProcessTimes` taken off the busy time of the
  current domain). The defect is real: on a quiet PC `main` moved the team 28 times in one
  7 s run over the 143 takes, about one move for each 250 ms, and the change gave 0 moves
  (1 move, at 313 ms, with five busy cores on the first domain). But in a batch the moves
  cost nothing here: with the change the 200 clean clips took 0.9 % more (8,144 against
  8,069 ms, 4 rounds, full mask), and under the 8-processor mask, where no build moves, the
  two were level (0.999). Not measured: isolated takes, where a move puts the read that the
  user waits for on cores that slept.
- The panic payload of a worker kept in the task loop of `run_tasks` (a lock in the panic
  branch): 0.8 % to 1.1 % more time on the 200 clean clips in five runs of 3 or 4 rounds.
  The layout of `Shared` was not the cause: three layouts, with each word on its own cache
  line too, gave the same loss, and the code of `main` in `run_tasks` removed it. The panic
  hook of the host still prints the message of the worker.
- A yield in the wait of `Team::for_each` for its last tasks. `SwitchToThread` can give the
  CPU to a thread of lower priority for a time slice. With the team size inside the process
  mask it has no case left.
- A window cut at a pause that the decoder shows, for recordings over 60 s. Against the cut at
  the quietest 100 ms: long-clean 726 to 729 errors, long-other 1,213 to 1,207 (55,414 words),
  and 25 % more time on both sets (64,183 to 80,466 ms and 60,911 to 75,631 ms), because each
  window is read at the full 60 s and read again when it has no pause.
- A join of two TDT windows at a pause that both show (with word times from Trit). When the
  first window drops speech near its end and the second drops the same speech near its start,
  both show a pause there, the join passes, and the speech is lost. The equal-word join fails
  in that case and the whole take runs, which loses nothing.

Not done:

- A cache that a load trusts with no conversion. Each layer converts its weights before it
  asks for the cached buffer, so this needs a change of every loader.
- One joint product for the frames between two tokens. It needs an A/B session.
- The new Linux and macOS lines did not compile on this PC (no C compiler for those targets).
- `trit ... | head` ends with a panic on the closed pipe (seen with `trit doctor`).

## Session 2026-11-09 (review fixes, then speed and CPU load of the decoder families)

Work: branch `oploop` (from `main` 4760865). A = `oploop/baseline/trit_ffi-base.dll` (main).
The clips of `clean` and `other` came back with `bench/librispeech.py` (now in `bench/clips`);
`tech`, `tts16`, and the owner's takes are not on this computer, so this session has no
gate on them.

### Floor F0 (commits 636e38f, fa2b66b, 26ebcba: the review fixes)

- Redux, `ab.py`, main against F0, 3 rounds, clean and other: 0 of 400 texts differ, errors
  81 and 172 on both sides, per-clip ratio 0.995 (paired p = 0.074).
- Whisper tiny, base.en, Moonshine tiny, 3 rounds x 200 clean: 0 texts differ each, errors
  231, 124, 133 on both sides.
- Clippy `-D warnings --release` (workspace, and `-p trit` with the GPU off), fmt, and
  `trit skill --check`: clean.
- Live: 25 edge-case WAV files with no crash; the same text for 3 clips on
  `TRIT_ISA=scalar|avx2|avxvnni`, 1 and 3 threads, and 4 models (before the fixes; `bench/paths.py`
  now checks it).
- Put back: the panic payload of a worker in `run_tasks`. I wrote it again in the review
  fixes; this ledger rejected it on 2026-11-05 (0.8 % to 1.1 % slower). `team.rs` has the
  task loop of main again.

### Noise (A against A, Redux, F0 twice, 3 rounds x 200 clean)

Medians 32.2 and 31.0 ms, per-clip ratio 0.991, paired signed-rank p = 3e-05. The paired
test calls a 0.9 % difference of one build with itself significant: the side that runs
second in a round is a little faster. A gain counts in this session only above 1.5 %,
and when it repeats. CPU time per clip: 250 and 250 ms (ratio 1.000).

### Harness: CPU time and memory (`ab.py`, commit after F0)

`ab.py` now charges each call its CPU time (`time.process_time`, all threads, with the
3 ms that the workers spin after a call), and reports the private memory and the peak
working set of each side. Redux: 250 ms of CPU for a 31 ms clip, so all 8 threads are busy
for the whole call. The private memory of a side (1.49 GB) is mostly numpy and scipy:
use it only to compare A with B.

### SI-012 beam search: a sequence that goes on in one beam keeps its state

- Written after the change (it was part of the review fixes), so this is a record, not a test
  of a forecast. The review estimated the copies at 20 MB per step for large-v3-turbo.
- Change: `beam.rs` cloned every kept beam's state (all self-attention caches) at each
  step. A parent with one child now gives its state; only a parent that splits is cloned.
- Result, main against F0, 3 rounds x 200 clean, 0 texts differ: Whisper tiny ratio 0.929
  (p = 1.6e-16; one noisy A round, 62.2 to 85.6 ms), base.en 0.971 (p = 2.9e-08), Moonshine
  tiny 0.956 (p = 2.5e-10). F0 holds the other review fixes too, but none of them is in the
  decode path of these models.
- Decision: KEEP (commit 26ebcba).

### Profile P-10 (the thread team by job: `oploop/baseline/trace.exe`, a temporary build)

`Team::for_each` counted each parallel job, its duration, and the serial time between two
jobs (a gap). CLI, 200 clean clips, one process, one run, not a reported number.

| | Redux | Whisper tiny | Moonshine tiny |
|---|---:|---:|---:|
| Calls, total | 9,139 ms | 17,604 ms | 13,227 ms |
| Inside parallel jobs | 8,804 ms (96 %) | 12,511 ms (71 %) | 7,374 ms (56 %) |
| Jobs under 5 us (count, time) | 44,940, 133 ms | 346,824, 902 ms | 528,575, 796 ms |
| Serial gaps of 100 us to 3 ms (count, time) | 528, 269 ms | 9,481, 4,353 ms | 7,400, 3,344 ms |
| Serial gaps of 3 ms or more | 9, 62 ms | 22, 158 ms | 98, 1,775 ms |

- Redux is parallel for 96 % of a call. Its jobs under 5 us are 1.5 % of the time.
- Whisper tiny: about 24 gaps of 0.65 ms and 23 gaps of 0.25 ms per clip, 22 ms of 88 ms.
  The 0.65 ms gap is the beam step on the caller: for each of 5 beams, `log_sum_exp` over
  51,864 logits, a scalar `max` fold, `mask`, and `top`. All other threads spin meanwhile.
- Whisper tiny runs 1,734 jobs under 5 us per clip (mean 2.6 us): the decoder's norms, GELU,
  per-beam attention, and dense products for 5 rows. The work of one is far under 1 us.
- Moonshine tiny: 45 % of a call is serial. 98 gaps of 18 ms (not found yet), and 32 gaps
  of 0.36 ms per clip (the beam step, vocabulary 32,768).

### SI-013 beam step: the beams' scores in parallel

- Journey: J1, J2, J3.
- Hypothesis: the beam step on the caller (`beam.rs` `search`: `log_sum_exp`, `mask`, `top`
  for each live beam, one after the other) costs about 16 ms of 88 ms per Whisper tiny clip
  (18 %), and about 11 ms of 66 ms per Moonshine tiny clip. One task per beam on the team
  should cut that stage about 4 times (5 beams), so tiny about 12 % faster and Moonshine
  tiny about 12 % faster. CPU time per clip falls too: 15 threads spin less.
- Test: each beam's candidates are computed alone and joined in beam order, so the sort
  sees the same list: 0 texts differ.
- Result (`ab.py`, F0 against B13, 3 rounds x 200 clean, 0 texts differ, errors equal):

  | Journey | A | B | per-clip ratio | paired p | CPU time of a round |
  |---|---:|---:|---:|---:|---:|
  | J1 Whisper tiny | 62.3 ms (58.0-62.5) | 54.6 ms (52.8-55.9) | 0.899 | 7e-33 | not summed yet |
  | J2 Whisper base.en | 105.8 ms (99.8-106.0) | 95.8 ms (95.0-98.1) | 0.940 | 9.4e-26 | 369.9 to 343.5 s (0.928) |
  | J3 Moonshine tiny | 34.8 ms (33.9-35.4) | 29.8 ms (29.3-30.2) | 0.847 | 9.1e-25 | not summed yet |

- Limiter after the change: the beam step is one job of 5 tasks, bound by the three passes
  of one beam over the vocabulary.
- Decision: KEEP. The forecast (12 % for both) held for tiny (10 %) and was low for
  Moonshine tiny (15 %).
- Harness: the CPU clock of Windows has steps of 15.6 ms, so `ab.py` now sums the CPU time
  of a round and gives the ratio of the round medians.

### SI-014 small steps on the calling thread

- Journey: J1, J2, J3 (J4 as a guard: its jobs under 5 us are 1.5 % of a call).
- Hypothesis: Whisper tiny runs 1,734 jobs under 5 us per clip (902 ms of 17,604 ms, 5 %),
  mean 2.6 us, and Moonshine tiny 2,643 (796 ms of 13,227 ms, 6 %). They are the layer norms
  of 5 rows, and the self-attention of one query per beam (`HeadMajor::new` and
  `attention_with`, 6 tasks each). The work of one is under 1 us; the rest is the hand-out
  to 16 threads. A scope that keeps the steps of a short input on the calling thread
  (`team::here`) should save about 3 ms per tiny clip (5 %) and about 2 ms per Moonshine
  clip, and some CPU time.
- Test: the same functions run per row and per head, in the same order: 0 texts differ.
- Result (`ab.py`, B13 against B14, 3 rounds x 200 clean, 0 texts differ, errors equal):
  Whisper tiny 50.4 and 50.0 ms, ratio 0.998 (p = 0.42). Moonshine tiny 29.7 to 31.8 ms,
  ratio 1.055 (p = 8.8e-07): slower. Redux ratio 0.991 (the A against A level).
- Decision: REVERT. The jobs under 5 us are not only hand-out cost: their work runs faster
  on the team than on one thread (the mean of 2.6 us holds work of several us in total).
  The forecast of the cost of one thread was too low. `SMALL` and `here_if` are gone.

### Profile P-11 (after SI-013; `oploop/baseline/trace2.exe` names the code around each gap of 100 us or more)

`oploop/results/s1109/trace_patch.py` applies the temporary patch. 200 clean clips, CLI, one run.

| | Whisper tiny | Moonshine tiny |
|---|---:|---:|
| Calls, total | 11,436 ms | 8,226 ms |
| Inside parallel jobs | 9,665 ms (85 %) | 6,469 ms (79 %) |
| Serial gaps under 100 us (count, time) | 496,173, 953 ms | 725,062, 839 ms |
| Serial gaps of 100 us or more | 3,993, 1,000 ms | 1,859, 1,016 ms |

Gaps of 100 us or more, by the jobs before and after:

- Whisper tiny: a dense product, then `HeadMajor::new` (`layers.rs:327`): 364 ms, 1,536 times.
  A norm, then the quantizer of an int8 layer (`kernels.rs:650`): 158 ms, 849 times.
  `HeadMajor::new`, then `attention_with`: 95 ms, 611 times. In each of them the caller
  takes a `Buf::scratch` of 2 to 9 MB that the pool does not hold (16 MB limit), and
  `Vec::resize` fills it with zeros on one thread: 617 ms, 5.4 % of the time.
- Moonshine tiny: a product, then `HeadMajor::new`: 610 ms, 1,218 times, 0.5 ms each. The code
  between them is `Rotary::apply` on the queries and the keys (`layers.rs:254`): it calls
  `sin_cos` for every row, every head, and every pair, and the result does not depend on
  the head. The decoder steps do the same for one row per beam and layer (in the small gaps).

### SI-015 rotary positions: the turn of a pair once per row, not once per head

- Journey: J3 (Moonshine). Also the language-model families and S1-mini (`causal_lm.rs` calls
  `Rotary::apply` twice per layer for each token; J5 cannot run here: no S1-mini folder).
- Hypothesis: `Rotary::apply` (`src/layers.rs:254`) costs at least 610 ms of 8,226 ms (7 %) of
  Moonshine tiny in the large gaps, and more in the decoder steps (5 beams x 6 layers x 2
  calls x 8 heads x 18 pairs of `sin_cos` per step). The turn of a pair depends on the row
  and the pair only. One `sin_cos` per row and pair, kept in a buffer of the thread and
  used for every head, removes 7 of 8 calls: about 10 % of a Moonshine tiny clip.
- Test: the same `sin_cos` values rotate the same numbers: 0 texts differ.
- Result (`ab.py`, B13 against B15, 3 rounds x 200 clean): Moonshine tiny 29.3 ms (28.5-29.9)
  to 26.9 ms (26.8-27.5), per-clip ratio 0.936, paired p = 1.1e-08; time of a round 7.71 to
  7.12 s (0.923); CPU time of a round 65.7 to 60.5 s (0.921). 0 of 200 texts differ, errors
  133 on both sides.
- Decision: KEEP. Not measured: the language-model families and S1-mini, which call
  `Rotary::apply` for each token and layer (no model folder here).

### SI-016 the pool keeps the buffers of a call that runs

- Journey: J1, J2 (J4 as a guard, and the peak working set of each side).
- Hypothesis: in a Whisper tiny clip the caller fills 2 to 9 MB buffers with zeros about
  15 times (`Buf::scratch`, `src/cpu/buf.rs:50`: the pool holds 16 MB at most, so a pass of
  1,500 frames finds no buffer and `Vec::resize` writes a new one on one thread): 617 ms
  of 11,436 ms (5.4 %). The 16 MB limit is there for the memory of an idle program. If the
  pool keeps every buffer while a call runs, and goes back under 16 MB when the last call
  ends, a pass finds its buffers again: about 4 % of a Whisper clip, with the same memory
  after a call.
- Test: a buffer from the pool holds old values where a new one holds zeros; every user of
  `scratch` writes all values before it reads them (the rule of `Buf::scratch` today, and
  the pool already gives old buffers). 0 texts differ on J1, J2, J4.
- Result (`ab.py`, B15 against B16, 3 rounds x 200 clean, two runs, 0 texts differ, errors
  equal). Another session ran a benchmark on 8 cores in the first run, and the rounds of the
  second run still spread by 40 % for Whisper (tiny 52.7 to 78.3 ms for one build):
  - Whisper tiny: per-clip ratio 0.968 (p = 0.29), then 0.995 (p = 0.79); time of a round
    1.004, then 1.000.
  - Whisper base.en: 0.746 in the first run (the A rounds were the disturbed ones), then 0.950
    with a round time ratio of 1.005. The two numbers of the second run do not agree: noise.
  - Redux: 1.021, then 0.984 (round time 0.982). The A against A level is 0.991.
  - Peak working set: equal (tiny 273 and 256 MB, base.en 343 and 343, Redux 655 and 636).
- Decision: REVERT. No gain above the noise in two runs, and the forecast (4 %) did not show
  in the round times of Whisper tiny. So the zero fill is not proven as the cause of the
  gaps of P-11. The patch is `oploop/results/s1109/SI-016-pool.patch` for a run on a quiet
  computer, after a trace that times `Buf::scratch` itself.
- Harness: `oploop/results/s1109/quiet.ps1` prints the cores that other processes use.
  Whisper runs on all 16 cores and is the first to show another load; Redux (8 cores of
  one L3 domain, with steering) is not.

### SI-017 one sinusoid table for all layers of a position table

- Journey: the load of a FastConformer model, and the first take over 30 s after a load or
  after `release_memory` (J4 as a guard).
- Hypothesis: `RelCache::rows` (`src/models/parts/fastconformer.rs`) builds the sinusoid
  table of its reach for each layer (`relative_positions`: 751 x 1,024 values at the load,
  1,501 x 1,024 for a take over 30 s, with one `sin` and one `cos` per pair), and every
  one of the 24 layers gets the same table. One table for all layers should save about
  23 of 24 builds: some tens of ms of the 140 ms load of Redux, and about 100 ms of the
  first take over 30 s.
- Test: the same table goes into the same product of each layer: 0 texts differ.
- Harness: `oploop/results/s1109/load.py` (a fresh process per run, A and B in turns: the load
  of Redux, a 5 s take, the first 31.6 s take, the same take again). A against A, 6 runs:
  load 139.1 and 139.1 ms, first long take 233.3 and 234.5 ms (ratios 1.000 and 1.005).
- Result (B15 against B17, 14 runs per side): load 141.7 to 137.8 ms (0.972); the first take
  over 30 s 239.6 to 225.0 ms (0.939; a run of 8 gave 0.930); the same take again 187.7 and
  189.2 ms (1.008). The text is the same in all runs.
- Gate (`ab.py`, Redux, 3 rounds, clean and other): 0 of 400 texts differ, errors 81 and 172,
  per-clip ratio 0.996.
- Decision: KEEP. The forecast was far too high (4 ms of the load, not tens; 15 ms of the
  first long take, not 100): `sin` and `cos` run in parallel and are fast. The first long take
  still costs 37 ms more than the next one: 24 products of 1,501 rows.

### SI-018 ternary product: tiles of 10 frames (AVX-512 VNNI)

- Journey: J4 (Redux; ternary products are 61 % of a take, profile P-9).
- Hypothesis: `Ternary::vnni_tile` (`src/cpu/kernels.rs`) unpacks the 2-bit codes of each 16
  inputs with 7 vector operations per block (3 shifts, 4 masks), and a tile of 6 frames then
  runs 24 `vpdpbusd` with them: 0.58 unpack operation for each product. A tile of 10 frames
  runs 40 products for the same unpack (0.35), and its 20 integer sums, 8 weight vectors, and
  2 constants still fit the 32 registers. If the products are bound by the vector ports
  (2.1 of 2.6 T multiply-adds per second today), the ternary products run about 8 % faster
  and a take about 4 %.
- Test: the group sums are integers and the float steps of each output and frame keep their
  order: every value is the same, so 0 texts differ.
- Result (`ab.py`, B17 against B18, 5 rounds x 200 clean, two runs; another session built
  with `rustc` in both, 1 to 5 cores, and the medians were 34 to 38 ms, not 31): per-clip
  ratio 1.017 (p = 0.0054), then 0.999 (p = 0.84); time of a round 1.039, then 1.028. 0 of
  200 texts differ and 81 errors in both runs, so the values are the same, as forecast.
- Decision: REVERT. No gain in either run, and the round times lean to a loss. The unpack
  is not what limits the ternary product; the limiter is not found. Together with P-9
  (2.1 of 2.6 T multiply-adds per second) this says: the ternary kernel has no cheap gain
  left on this CPU, and a change of the order of its float sums changes the text (SI-009).
  A new attempt needs a quiet computer and a counter of the vector operations, not a guess.

### Gates of the branch head (after SI-017, with SI-014, SI-016, SI-018 reverted)

- Clippy `-D warnings --release` (workspace, and `-p trit` with the GPU off), fmt, and
  `trit skill --check`: clean. The commit of SI-017 went in before clippy ran and broke it
  (`type_complexity`); the next commit has the fix. Run clippy before each commit.
- Text, main against the head (`ab.py`): Redux 0 of 400 texts differ (clean 81, other 172
  errors on both sides); Whisper tiny 0 of 200 (231), base.en 0 of 200 (124), Moonshine tiny
  0 of 200 (133).
- `bench/paths.py` (3 clips; `TRIT_ISA=scalar|avx2|avxvnni`, 1 thread): the same text for
  Moonshine tiny, Redux, and Whisper tiny. The script now makes the path of the executable
  absolute: Windows did not start `target/release/trit.exe` as written, so the new CI
  step failed before this fix.
- 25 edge-case WAV files: no crash; the six sample formats of one clip give its text.
  6 threads x 8 calls with `release_memory`: 0 wrong texts (Redux, Whisper tiny).
- Not run: `tech`, `tts16`, the owner's takes (no clips here), the voices, S1-mini, the
  language-model families, and a build of TDT against this branch (another session worked
  in that checkout).

### Journeys, main against the head

Another session used 6 cores during this last run, so the medians are high (Redux 49 ms, not
31). Both sides ran in turns. The ratios agree with the products of the steps measured
on a quieter computer (tiny 0.929 x 0.899, base.en 0.971 x 0.940, Moonshine 0.956 x 0.847 x 0.936).

| Journey | Per-clip ratio | Time of a round | CPU time of a round | Rounds x clips |
|---|---:|---:|---:|---:|
| J1 Whisper tiny | 0.875 | 0.848 | 0.853 | 2 x 200 |
| J2 Whisper base.en | 0.918 | 0.893 | 0.885 | 2 x 200 |
| J3 Moonshine tiny | 0.778 | 0.772 | 0.797 | 2 x 200 |
| J4 Redux | 0.988 (p = 0.096) | 1.059 (disturbed) | 0.984 | 3 x 400 |
| Redux load / first take over 30 s | 0.972 / 0.939 | | | 14 runs |

Kept: SI-012, SI-013, SI-015, SI-017. Reverted: SI-014, SI-016, SI-018 (and the panic
payload of the review fixes).

### Next

- Whisper, the gaps of P-11 again with a timer on `Buf::scratch` itself, on a quiet
  computer; then SI-016 again if the fill is the cause.
- Moonshine: the serial code between the conv layers of the encoder (0.77 ms per clip), and
  one table of rotary turns for the queries and the keys of all layers of a call.
- The decoder steps: self-attention builds the head-major copy of all keys and values
  again for each token (`layers.rs` `attention`, called from `causal_lm.rs` and the Whisper
  and Moonshine steps). Keep the caches in that layout. It needs S1-mini for J5.
- Memory: the first take over 30 s adds 148 MB of position tables (the reach doubles to the
  60 s of a full window). A reach in steps of 10 s gives 98 MB for a 31 s take.

## Session 2026-11-10 (the open items of the review; no speed change)

No hypothesis ran. This session changed the file readers, the C ABI, the bindings, and CI,
not a hot path. The only new work of a call is in `trit-ffi`: `Running::start` and `finish`
take one lock and keep one list entry for each call.

### Changes

- Readers: the pickle reader of `cpu/torch_file.rs` refuses values nested more than 32 deep
  (`shallow`); a Moonshine `partial_rotary_factor` must be above 0 and at most 1.
- C ABI: `trit_load_json` (`precision`, `device`, `cache`), `trit_cancel`, `trit_set_log`.
  A panic of a worker thread now gives its own message in `trit_last_error`: a panic hook
  in `trit-ffi` keeps the message of a `trit-speech-*` thread. `run_tasks` did not change
  (the payload there cost 0.8 % to 1.1 % on 2026-11-05).
- Bindings: `cache`, `cancel`, and the log function in Python and C#; `cache`, `cancel`,
  `transcribeAsync`, `transcribeWavAsync`, and a finalizer in Node.
- Weight cache: `Cleaner::load_with` takes `cache`; on Windows a load from a network,
  removable, or optical disk uses no cache (`local_disk`).
- Voices: `noise_duration` is from 0 to 2. MMS-TTS, one sentence: 3.9 s at 0.8, 6.0 s at
  1.5, 14 s at 2, 47 s at 2.5, and an error above.
- New check, `bench/hostile.py`: hostile pickles in a NeMo archive, a deep YAML, damaged WAV
  files, and random damage of `config.json`, `tokenizer.json`, and the safetensors header.
- CI: the damaged-files step (Windows), the text check and the Python binding on Linux
  (espeak-ng and sox make the clips), and `audit.yml` (`cargo audit`, each week).

### What `bench/hostile.py` found

- `main` stops with a stack overflow on `pickle-deep` (tuples 200,000 deep) and on
  `yaml-deep` (5,000 deep). The branch gives an error for both.
- Random damage, 150 copies of Moonshine tiny: 1 crash. `"partial_rotary_factor":
  18446744073709551615.9` asked for a position table of that size (`capacity overflow`).
  After the fix: 450 copies, 0 fail (seed 7).

### A finding of the review that was wrong

The review said that a Parakeet segment ends early (80 ms after the start of its last
token). Measured on three clips: the old end is 0.34 to 0.40 s after the real end of the
speech, because the last token starts late. A change that added the token's duration made
the ends later. Reverted; `docs/engine-review.html` now says so. Measure a timestamp claim
against the audio before the change.

### Gates of the result (build R3)

- Windows: fmt, clippy `-D warnings --release` (workspace, and `-p trit` with the GPU
  off), `cargo check -p trit-ffi --no-default-features`, `trit skill --check`, and the
  header check of CI (34 exports): clean.
- Text, main against R3 (`ab.py`, 1 round; another session ran `ab.py` on 15 cores, so no
  time is given): Redux 0 of 400 texts differ (clean 81, other 172); Whisper tiny 0 of 200
  (231); base.en 0 of 200 (124); Moonshine tiny 0 of 200 (133); S1-mini 0 of 62 (25 and 25).
- `bench/paths.py`, 3 clips: the same text on each `TRIT_ISA` value and on 1 thread, for
  Moonshine tiny, Redux, and Whisper tiny.
- Voices: Kokoro and MMS-TTS write the same bytes as main for one text.
- `bench/hostile.py --mutate <Moonshine tiny> --runs 150`: 164 of 164 pass. 25 edge-case
  WAV files: no crash. 6 threads x 8 calls with `release_memory`: 0 wrong texts.
- Cancel through the C ABI: Redux stops at 0.31 s of 4.15 s, Whisper tiny at 0.36 s of
  5.19 s; the next call gives the correct text. Node and Bun: 165 ms of 1,670 ms. C#:
  165 ms of 1,651 ms, 0 build warnings, 89 log lines through `SetLog` (GPU profile on).
- Cache through `trit_load_json` (Moonshine tiny): first load 482 ms, second 170 ms, the
  same text.
- Linux (WSL, Ubuntu 24.04, the same CPU): the workspace builds; both clippy runs and the
  `trit-ffi` check are clean; `paths.py` gives the same text on every path, and the text of
  Redux and Moonshine tiny equals the Windows text on 3 clips; `hostile.py` 104 of 104;
  cancel through the Python binding works. This is the first text check on Linux in this
  ledger.
- `cargo audit` on `Cargo.lock`: 105 crates, 0 advisories.
- Not run: `tech`, `tts16`, and the owner's takes (no clips here), the language-model
  families other than S1-mini, `bench/tts.py`, macOS, arm64, and a build of TDT against
  this branch.

### Not done, and why

- A speech check before Whisper and Moonshine: it needs a model or a threshold from data.
- The head-major cache of the decoder steps: a large change to families with no model here.
- A shutdown function for the team, and the hybrid-CPU default: the team loop is sensitive
  to 1 % (2026-11-05), and this computer cannot measure a hybrid CPU.
- Whisper segments from its timestamp tokens; dictionary weights and load progress in the
  C ABI; a log function in the Node binding (a callback from another thread).
- GPU device loss: CPU first. Fuzz targets, Miri, unit tests: `bench/hostile.py` is the
  check in their place. Actions pinned by SHA, more release targets: the owner's decision.

## Session 2026-11-10 (the kernels written again, branch `kernels-rewrite`)

A separate job, not an OpLoop iteration: write the product kernels again from nothing, then
compare them with the first set. Work: a worktree of branch `kernels-rewrite` (from 8494e19).
The second set is `src/cpu/v2/`, next to the first. `TRIT_KERNELS=v2` (or `v2-int`,
`v2-float`) selects it for a process; the default is the first set. It runs every CPU of the
first set (K-006). In Trit 0.11.0.

### Harness: `examples/kernel_bench.rs` (`src/cpu/v2/bench.rs`)

- `kernel_bench peak one|all`: the clock of the team (a chain of dependent shifts, 6 cycles
  for each step), then `vpdpbusd` alone and `vfmadd231ps` alone, 12 sums in registers.
- `kernel_bench ternary2|int82|q8_02|f322|f162 one|all <n> <k> <m>...`: the first set against
  the second on the same input, in turns, with the count of the values that have other bits.
- Quiet computer: 5.25 to 5.30 GHz with one thread, and one 512-bit `vpdpbusd` and one 512-bit
  `vfmadd231ps` for each cycle and core. 8 threads: 2.43 T int8 multiply-adds per second.
  16 threads: 4.86 T int8 and 1.29 T f32.

### Finding: the limit of the ternary product (the limiter that SI-018 did not find)

- Zen 4 (uops.info, measured): `vpdpbusd zmm` uses the pipes FP0 and FP1, one instruction for
  each cycle. `vmulps` and `vfmadd` use the same two pipes. Shifts use FP2 and FP3, `vpand`
  any pipe, `vcvtdq2ps` FP2 and FP3.
- One group (128 inputs) of 16 rows and one frame costs 32 `vpdpbusd`, 1 `vmulps`, and
  1 `vfmadd` on FP0 and FP1. So the product can reach 32 / 34 = 94 % of the `vpdpbusd` peak.
  The unpack of the codes and the tile shape do not change that.
- Measured, first kernel: 0.300 to 0.308 T/s of 0.323 with one thread (93 to 95 %), and 2.22
  to 2.36 T/s of 2.43 with 8 threads. The "2.1 of 2.6 T" of P-9 used a clock of 5.07 GHz and
  no float steps.
- So the ternary product has no gain left on this CPU without a change of its arithmetic,
  and that changes the text (SI-009).

### K-001 integer product: codes unpacked once into a byte panel, 14 frames side by side

- Hypothesis: the unpack of the 2-bit codes (7 operations for each 16 inputs and block) and the
  correction step take time from the products. A task that unpacks its rows once into a
  thread's byte panel, with the frames of a tile stored side by side (one stream), can run
  tiles of 14 frames that hold only `vpdpbusd`.
- Result (`kernel_bench ternary2`, one thread, 0 values with other bits): 5 to 7 % slower at
  90 to 375 frames, 16 to 26 % slower at 14 to 28 frames, 3 times slower at 1 frame. The inner
  loop was as planned (28 `vpdpbusd`, 14 broadcasts, 2 loads), so the loss is the panel: 4 times
  the bytes of the codes, written and read again for each call.
- Decision: REVERT. The unpack in registers uses pipes that the products do not use.

### K-002 integer product: one tile for ternary and int8 (`v2/product.rs`)

- Change: the tile shape of the first kernels (two 16-row blocks by 6 frames, codes unpacked
  in registers), written once for ternary and int8, for AVX-512 VNNI, 256-bit VNNI, AVX2, and
  scalar. A dot product starts at `-bias * sum(x)`, so there is no correction step. The scalar
  path uses the float steps of the SIMD paths (`mul_add`). The last unit of 16 rows can be
  partial. A layer with few rows splits its frames too.
- Result (`kernel_bench`, 0 values with other bits on the SIMD paths): ternary 0.97 to 1.01
  with one thread and 0.99 to 1.00 with 8 threads; int8 0.97 to 1.02 with one thread; Q8_0
  0.94 to 1.00. With 16 threads and 1,500 frames: 384 x 1536 0.83, 384 x 384 0.90,
  512 x 2048 0.89 (the frame split), and 1536 x 384 and 2048 x 512 0.98 to 1.00.
- A full transcription does not show the frame split (Whisper tiny and base.en), as I-002
  found.
- 256-bit VNNI for ternary layers (`TRIT_ISA=avxvnni`, EVEX form on this CPU): 0.189 to
  0.204 T/s, against 0.138 to 0.141 for the AVX2 path that the first kernel uses on a CPU
  with AVX-VNNI and no AVX-512. Not measured on such a CPU.
- The scalar path is 1.4 to 1.7 times slower than the first scalar path (`mul_add` without
  FMA is a library call). It gives the bits of the SIMD paths.

### K-003 float product: f16 widens in the tile, always (`v2/float.rs`)

- Finding: `fgemm::matmul` writes an f32 copy of a 64-row weight panel for each block of 5
  rows or more (`W::WIDEN && rows.len() > 4`). On Zen 4 `vcvtph2ps` does not use FP0 and FP1:
  f16 with 4 rows (no copy) runs as fast as f32. With 5 rows (a decoder step with 5 beams) the
  f16 product ran at 44 % of the `vfmadd` peak.
- Result (`kernel_bench f162`, one thread, 0 values with other bits): 5 rows 0.61 to 0.65
  (288 x 288, 1152 x 288, 288 x 1152, 32768 x 288), 8 rows 0.71, 16 rows 0.86, 64 to 300 rows
  0.92 to 0.98. With 16 threads and 5 rows: 51864 x 384 0.79, 51864 x 512 0.85, 32768 x 288
  0.75. f32 products: 0.97 to 1.00.
- This change is one line in the first kernel.

### K-005 float product: the tail of `k` as one masked load

- Finding: when `k` is not a multiple of 16, the AVX-512 tile of `fgemm.rs` writes the last
  values of each weight row into an array, one value at a time, and loads the array as one
  vector. The load waits for the small stores, and an f16 value converts in scalar code. The
  comment there says that `k` is a multiple of 16 in every model. It is not: the first layer
  of Moonshine has `k` = 127 (`moonshine.rs`, `conv1`, one row for each 64 samples), and the
  mel filters of Whisper have `k` = 201 (`whisper_mel.rs`).
- Change (`v2/float.rs`): `vmovups {k}{z}` for f32 and `vmovdqu16 {k}{z}` with `vcvtph2ps` for
  f16. The values are the same.
- Result (`kernel_bench`, one thread): 300 x 200 f16 0.50, 300 x 203 f32 0.57.

### K-004 float product: wider tiles for 1, 2, 3, and 5 rows

- Hypothesis: a strip of 1 to 3 rows has 3 to 9 sums in flight, so it waits on the 4 cycles of
  a fused multiply-add. Tiles 1 x 6, 2 x 6, 3 x 4 keep 12 in flight.
- Result (one thread): f32 1 x 6 the same as 1 x 3; 2 x 6 1.13 to 1.30; 3 x 4 1.23 to 1.31.
  f16: 0.89 to 1.00. One row runs at 45 % of the peak with any tile: it waits on the weights
  (one 64-byte line for each cycle from L2), not on the multiply-add.
- Decision: REVERT to 3 columns. Kept: 5 rows as one strip (5 x 3); it is level with 4 x 3
  and then 1 x 3 for f32.

### Finding: the first scalar path gives other text for Whisper tiny

`bench/paths.py` with the first three `clean` clips: Whisper tiny with `TRIT_ISA=scalar` writes
"arms" where every other path writes "alms" (clip 1089-134686-0009; the build of the `oploop`
head too). The first scalar int8 path computes `dot * weight scale * frame scale` without the
fused step of the SIMD paths. With the second set the scalar path gives the same text.

### Transcription, first set against second set

`ab.py <model> K4.dll K4.dll --rounds 3 --env-b TRIT_KERNELS=v2` (one library, the kernel set
from the environment of side B; `--env-a` and `--env-b` are new in `ab.py`). The computer was
quiet before and after each run (0.02 to 0.09 cores in use).

| Model | Clips | First | Second | Per-clip ratio | Time of a round | Texts that differ | Errors |
|---|---:|---:|---:|---:|---:|---:|---|
| Parakeet Redux | 400 | 29.9 ms | 29.1 ms | 0.992 | 0.989 | 0 | 81 and 172, both sides |
| Parakeet Ultra | 200 | 34.5 ms | 33.7 ms | 0.989 | 0.989 | 0 | 56 |
| Whisper tiny | 200 | 50.1 ms | 49.1 ms | 0.962, then 0.972 | 0.961, then 0.976 | 0 | 231 |
| Whisper base.en | 200 | 88.6 ms | 87.8 ms | 0.980, then 0.972 | 0.987, then 0.962 | 0 | 124 |
| Moonshine tiny | 200 | 26.3 ms | 20.9 ms | 0.824, then 0.823 | 0.849, then 0.837 | 0 | 133 |
| Moonshine base | 200 | 50.0 ms | 41.5 ms | 0.889 | 0.912 | 0 | 105 |

- `TRIT_KERNELS=v2-float` alone: Moonshine tiny 0.822, Whisper tiny 0.967. So the gains come
  from the float product (K-003 and K-005). The integer product gives the same time
  (`v2-int`, Whisper base.en: 0.995).
- With the build before K-005: Moonshine tiny 0.933 and 0.952, Moonshine base 0.960, Whisper
  tiny 1.001, Whisper base.en 0.992. So K-003 gives 4 to 7 % for Moonshine, and K-005 gives
  the rest for Moonshine and all of the gain for Whisper.
- Redux and Ultra are under the 1.5 % level of this ledger: the same.
- `bench/paths.py` with `TRIT_KERNELS=v2` (3 clips; `TRIT_ISA=scalar|avx2|avxvnni`, 1 thread):
  the same text for Redux, Whisper tiny, and Moonshine tiny.
- Clippy `-D warnings --release` (workspace): clean but for `type_complexity` in
  `fastconformer.rs:1450`, which is in the base commit (fixed on `oploop` in bd8b18e). fmt and
  `trit skill --check`: clean.
- Not run: `tech`, `tts16`, the owner's takes (no clips here), a CPU with AVX-VNNI and no
  AVX-512, and an Intel CPU (`vcvtph2ps` and the shifts use other ports there). arm64: see
  K-006.

### Finding: the first set gives other text on AVX2 than on AVX-512

`bench/paths.py`, Parakeet Ultra, the first three `clean` clips: `TRIT_ISA=avx2` writes "land."
where AVX-512 writes "land?" (clip 1089-134686-0022). The first float product adds in 16 lanes
on AVX-512, 8 on AVX2, and 4 on NEON, with the k tail value by value; the f16 matrix-vector
product (`half.rs`) does the same; `matmul_nn_into` adds the edge columns of AVX2 and NEON
without fusing; the scalar activations do not fuse. So a CPU without AVX-512 (Intel desktop
CPUs, Zen 2 and 3, every arm64 CPU) can give other text. `ab.py` on the AVX2 path, first set:
Whisper tiny 228 errors and Ultra 55, where AVX-512 gives 231 and 56.

### K-006 every CPU: arm64 paths, and one set of bits on every path

- Hypothesis: the second set can run every CPU that the first runs, and give the same bits on
  all of them, so that the text does not change with the CPU.
- Change:
  - Integer product, arm64 (`v2/product.rs`, `arm`): one unit (16 rows) by 4 frames with
    `sdot`, `smull` (Armv8.0), or `smmla` (i8mm, int8 layers; their bytes are `[k / 8][16][8]`).
    16 sums in flight; the first arm64 tiles keep 8. NEON quantizer (`v2/quantize.rs`).
  - Float products: one sum order on every path. 16 lanes, the k tail padded with zeros (what
    the AVX-512 masked load gives), then the tree of `_mm512_reduce_add_ps` (lane i + i+8,
    i+4, i+2, then the last two; checked on 200000 random vectors). AVX2 holds the lanes in 2
    registers (tiles 2 x 3), NEON in 4 (2 x 3, 28 registers), scalar in an array with `mul_add`.
    The k tails are padded once per block of columns and once per strip of rows.
  - `half.rs` matrix-vector product: through `v2::float::matmul` with one row.
  - `v2/nn.rs`: `matmul_nn_into` with fused steps in every column and on every path.
  - `v2/activation.rs`: the scalar activations with the fused steps of the SIMD paths.
  - `v2::enabled()` on every target (it was x86-64 only). The arm64 build did not compile
    before (x86 macros called on every target); fixed.
- Gate:
  - `kernel_bench` adds a hash of the second set's output. 40 shapes (ternary, int8, Q8_0,
    f32, f16; n of 48, 67, 80, 100, 384; k of 96 to 1536, with k = 127 and 201; m of 1 to 400):
    the same hash on all 9 configurations: x86 default (AVX-512 VNNI), `avxvnni` (256-bit EVEX),
    `avx2`, `scalar`; QEMU 8.2 user mode `-cpu max` (i8mm), `max` with `dotprod`, `neon`,
    `scalar`, and `cortex-a53`. First against second, arm64 SIMD paths: 0 values with other
    bits on 240 of 240 products (the first scalar path differs, as on x86).
  - Text: `bench/paths.py` with `TRIT_KERNELS=v2`, x86: Redux, Ultra, Whisper tiny, Moonshine
    tiny: the same text on every path (Ultra on AVX2 and Whisper tiny on scalar too). arm64
    under QEMU (`max` default, `dotprod`, `neon`, `scalar`, `cortex-a72`): Redux, Ultra, Ultra
    `--precision q8_0`, Whisper tiny, Moonshine tiny, Moonshine tiny `--precision f32`: one text
    for each, and that text is word for word the x86 text (AVX-512 and AVX2).
  - Clippy `-D warnings --release`: x86-64 and `aarch64-unknown-linux-gnu`, clean but for the
    finding of the base commit.
- Measure (`ab.py`, `K5.dll` both sides, 3 rounds, 200 `clean` clips; other sessions used 1 to 3
  cores during the runs, so the AVX2 numbers have more noise):

  | Model | Path | Per-clip ratio | Time of a round | Errors first / second | Texts that differ |
  |---|---|---:|---:|---|---:|
  | Moonshine tiny | AVX-512 | 0.854 | 0.857 | 133 / 133 | 0 |
  | Whisper tiny | AVX-512 | 0.961 | 0.952 | 231 / 231 | 0 |
  | Parakeet Redux | AVX-512 | 0.967 | 1.005 | 81 / 81 | 0 |
  | Moonshine tiny | AVX2 | 0.908 | 0.942 | 133 / 133 | 0 |
  | Whisper tiny | AVX2 (5 rounds) | 1.018 | 1.020 | 228 / 231 | 12 |
  | Parakeet Ultra | AVX2 | 1.051 | 1.042 | 55 / 56 | 8 |

  On AVX2 the second set gives the AVX-512 text, so its errors are the AVX-512 errors.
  `kernel_bench`, AVX2, 1 thread: f32 with many rows 1.04 to 1.21 (2 x 3 tiles where the first
  fits 4 x 3 with 8 lanes), f16 0.73 to 1.05, k = 127 0.70 to 0.80.
- Not run: arm64 speed (QEMU gives no times), a real arm64 CPU, AVX-VNNI in VEX form (Zen 4
  does not have it, and QEMU 8.2 does not emulate it: the path differs from the EVEX path in
  the encoding of one instruction), RISC-V and other targets (scalar path; not built).
- Decision: KEEP in the second set.

### Next

- Port K-005 and K-003 to `fgemm.rs` as two OpLoop iterations (a masked tail load; no f32
  panel for f16). Both keep every value.
- The scalar int8 path of the first set: use the float steps of the SIMD paths, so that
  `TRIT_ISA=scalar` gives the text of the other paths.

## Session 2026-11-11 (speed, stability, dynamicality: a review and new journeys)

Work: branch `oploop`, moved forward to `origin/main` f8e3bf9 (Trit 0.11.0). A =
`oploop/baseline/V11.dll` and `V11.exe` (a build of f8e3bf9). The models are in
`C:\Users\hi\Desktop\Work\TDT\models` (Whisper tiny, Moonshine tiny, Parakeet v3 and others) and
`%LOCALAPPDATA%\TDT\models` (Redux, Ultra); Whisper base.en and Moonshine base are not on this
computer. `tech`, `tts16`, and the owner's takes are absent, as on 2026-11-09.

The owner named three metrics, and asked for more:

| Metric | What it is | Journey | Harness |
|---|---|---|---|
| Speed | The time from the audio to the text | J1 to J6 | `ab.py`, `load.py` |
| Stability | The same time for the same words: call after call, after an idle time, while the computer is busy, and when the speaker says the words another way | J9 to J12 (new) | `oploop/steady.py` (new) |
| Dynamicality | How little work it is to put Trit into a program, to attach it at run time, and to do a test of it | J13 (new) | `oploop/attach.py` (new) |
| CPU load (other) | The CPU time of one call, all threads: what other programs and the battery lose | with J1 to J4 | `ab.py`, "CPU time of a round" |
| Memory (other) | Private memory after a call and after `release_memory`, peak working set | with J1 to J4 | `ab.py` |
| Same text on every CPU (other) | One text for one clip on AVX-512, AVX2, NEON, scalar | `bench/paths.py` | first set: not equal (K-006); second set: equal |

### Load on the computer during this session

Not quiet. Another session ran `cargo` and `rustc` builds (1 to 5 cores) from the start. From
about 20:45 a game used 9 to 12 cores. `quiet.ps1` gave 2.3 cores before the first run of
`steady.py`, and 12.1 cores during the load test and the Whisper and Moonshine runs. So each
time below is a time on a busy computer. A and B always ran in turns.

### Baseline J9 to J12, Redux (`steady.py parakeet-redux V11.dll --procs 2`, 2.3 cores of other load)

- Load 219 ms (with the Python import and the library). First call 34.0 ms, second 30.2 ms.
- J9, one clip 40 times in sequence (2 processes):

  | Clip | p50 | p95 | max | p95 / p50 | max / p50 |
  |---|---:|---:|---:|---:|---:|
  | 2.2 s | 13.4 ms | 16.2 | 17.6 | 1.21 | 1.32 |
  | 5.7 s | 31.7 ms | 38.2 | 40.5 | 1.20 | 1.28 |
  | 20.1 s | 119.4 ms | 136.5 | 146.1 | 1.14 | 1.22 |

  One text for each clip in all 80 calls.
- J10, the 5.7 s clip after an idle time (8 calls x 2 processes): 0.2 s 32.2 ms; 1 s 37.1 ms;
  3 s 37.5 ms; 3 s with `release_memory` 41.1 ms. A dictation is always a call after an idle
  time, so the time that a user gets is 17 % above the time of a batch, and 30 % above it when
  the app released the memory.
- J11, the time for each second of audio (best of 3): 1 s 8.8 ms; 2 to 40 s 5.6 to 7.3 ms;
  55 s 8.4 ms; 59 s 8.7 ms (514 ms); 61 s 8.8 ms (two windows); 90 s 7.7 ms. A take of 59 s costs
  46 % more than two takes of 29 s (176 ms each): the attention grows with the square of the
  frames, and one window holds up to 60 s.
- J12, the same words said another way, 20 clips (errors against the reference, texts that
  differ from the plain clip, median ms):

  | Variant | Errors | Texts that differ | Median ms | ms for each second |
  |---|---:|---:|---:|---:|
  | plain | 2 | 0 | 41.0 | 7.52 |
  | quiet (-20 dB) | 2 | 0 | 44.1 | 7.39 |
  | loud (+10 dB, clipped) | 2 | 0 | 43.5 | 7.41 |
  | pause 1 s before | 2 | 0 | 50.6 | 7.17 |
  | pause 2 s after | 2 | 0 | 57.8 | 7.24 |
  | room noise 1 s before, 2 s after | 2 | 0 | 64.7 | 7.25 |
  | noise at 20 dB SNR | 2 | 0 | 47.5 | 6.79 |
  | moved by 5 ms | 2 | 0 | 50.8 | 7.10 |
  | 10 % faster | 2 | 0 | 43.8 | 7.15 |
  | 10 % slower | 2 | 0 | 50.2 | 7.35 |

  The text of Redux does not change with the level, a pause, noise, a 5 ms move, or the pace.
  The time follows the length of the audio: a pause of 3 s around a 5.5 s clip adds 58 %.
  Trit does not cut the pauses; TDT cuts the end of a take before the call (`read_clip` of
  the bench does the same).
- Load (`--tests load --loads 0,8,16`, 12 calls x 2 processes, 0.5 s between calls). The game
  ran during this test (9 to 12 cores), so "0" is not a quiet computer:

  | Other busy threads | Clip | p50 | p95 | max | p95 / p50 |
  |---|---|---:|---:|---:|---:|
  | game only | 2.2 s | 20.9 ms | 25.8 | 39.9 | 1.23 |
  | game only | 5.7 s | 48.6 ms | 59.5 | 60.7 | 1.23 |
  | game + 8 | 2.2 s | 23.6 ms | 43.1 | 71.5 | 1.83 |
  | game + 8 | 5.7 s | 51.6 ms | 66.9 | 88.8 | 1.30 |
  | game + 16 | 2.2 s | 59.3 ms | 130.0 | 317.5 | 2.19 |
  | game + 16 | 5.7 s | 166.6 ms | 721.1 | 882.8 | 4.33 |

  The game alone costs 1.5 times the quiet time (13.4 and 31.7 ms). With 16 more busy threads
  about 28 of the 32 processors are busy, the 8 team threads have no free core, and the tail
  grows to 23 times the quiet median. More than 16 was not run: the ledger of 2026-11-04 says
  that this computer is not stable with every processor busy.

### Baseline J9, J10, J12, Whisper tiny and Moonshine tiny (V11, 1 process, the game ran)

| | Whisper tiny | Moonshine tiny |
|---|---:|---:|
| J9 p50, clips of 2.2 / 5.7 / 20.1 s | 63.8 / 91.7 / 140.4 ms | 19.8 / 43.2 / 127.0 ms |
| J9 p95 / p50 | 1.14 / 1.18 / 1.10 | 1.39 / 1.12 / 1.10 |
| J10, after 0.2 / 1 / 3 s of idle time | 93.8 / 95.1 / 107.0 ms | 42.6 / 45.2 / 48.9 ms |
| J12 errors, plain | 10 | 5 |
| J12 texts that differ from plain (of 20): quiet, loud | 2, 2 | 1, 1 |
| pause 1 s before, pause 2 s after | 3, 0 | 2, 3 (8 errors) |
| room noise 1 s before and 2 s after | 2 | 4 (9 errors) |
| noise at 20 dB SNR | 4 (14 errors) | 4 (10 errors) |
| moved by 5 ms | 2 (13 errors) | 2 |
| 10 % faster, 10 % slower | 2, 1 | 2, 2 |

The two decoder models change their text when the speaker changes the level, adds a pause, or
moves by 5 ms; Redux does not (0 of 20 in each variant). Moonshine writes 60 to 80 % more
errors when 2 to 3 s of pause or room noise follow the words. Trit gives the audio to the
model as it comes; a cut of the quiet ends before the decoder families is a candidate (the
gate: the error totals of `clean`, `other`, and the J12 variants).

### Baseline J13, the cost to attach (`attach.py parakeet-redux`, 5.9 s clip, 5 runs, 1.2 cores of other load)

- One `trit transcribe <clip> --format json`: 198 ms, with 35 ms of engine time inside. A
  program with no FFI pays the other 163 ms (start, find, load, release) for each call.
  `trit doctor`: 304 ms.
- A fresh Python process: import 25 ms, load 127 ms, first text 34 ms, second text 34 ms.
- Audio that is not 16 kHz mono f32:

  | Input | Result |
  |---|---|
  | 48 kHz WAV file, 44.1 kHz WAV file | An error that names the rate and gives the `ffmpeg` command |
  | 16 kHz stereo WAV file | Right text |
  | 48 kHz samples | Empty text, no error |
  | 44.1 kHz samples | "Of color" (wrong text), no error |
  | int16-scale samples, int16 numpy array | Right text |

  A caller that gives microphone samples at 44.1 or 48 kHz gets a wrong or empty text and
  cannot see why. `AGENTS.md` names this as the rule that integrations get wrong most.
- `trit.exe` 13.3 MB, `trit_ffi.dll` 13.3 MB, 34 C functions. A build from source takes about
  1 minute 50 s here (fat LTO); the releases hold built files for 3 systems.

### Review: where the three metrics can improve (2026-11-11)

Speed:

- The second float kernel set is 18 % faster for Moonshine tiny and 3 % for Whisper tiny with
  the same text on AVX-512, and it is off by default (see SI-019).
- A recording of 45 to 130 s costs 7.0 ms for each second, and 5.8 ms with 30 s windows, but
  30 s windows cost words (SI-022). The cause of the cost of a 60 s window is not found.
- The load of Redux is 127 ms and is most of a cold call (J13). It was not profiled.

Stability:

- Quiet: p95 / p50 is 1.1 to 1.3 for the three models. Busy: the game alone gave 1.5 times the
  quiet time, and with 16 more busy threads the p95 was 23 times the quiet median (J9L). The
  team has 8 threads and then has no free core: the size of the team does not follow the load.
- The time follows the length of the audio, so a pause costs time (J12): 3 s of pause add
  58 % to a 5.5 s clip. Trit cuts no pause.
- The text of Whisper and Moonshine changes with the delivery (J12). The text of Redux does not.
- The first set of kernels gives other text on AVX2 than on AVX-512 (K-006): the same words
  on two computers can give two texts. The second set removes that.

Dynamicality:

- Audio at another rate (J13): no way to give the rate, so no error and no resample.
- No function tells a host what a loaded engine is: its languages, its threads, its
  precision, the rate it wants. `trit_kind` is the only one.
- A host cannot detach: the worker threads never stop, so a host that unloads the library
  while they live can crash (2026-11-10, "Not done").
- A program with no FFI loads the model for each call (198 ms against 35 ms). The CLI has no
  mode that stays open and takes requests.
- A test of an integration needs a clip and a model that the integrator must get first. No
  command says "this computer transcribes one known clip in N ms" (`trit doctor` checks the
  files, not a transcription).
- The bindings are files to copy, and the library is a build or a release download. No
  package of pip, npm, or NuGet.

### SI-019 float product: the tail of `k` as one masked load (K-005 in the first set)

- Journey: J3 (Moonshine tiny; `conv1` has k = 127), J1 (Whisper tiny; the mel filters have
  k = 201). J4 as a guard (Redux: every k is a multiple of 16).
- Hypothesis: `avx512::tile` in `src/cpu/fgemm.rs` writes the last `k % 16` weights of each
  column into an array, one value at a time, and loads the array: the load waits for the small
  stores, and an f16 value converts in scalar code. K-005 measured the second kernel set, where
  the tail is one masked load: Moonshine tiny 0.82 with K-003, about 0.87 from K-005 alone;
  Whisper tiny 0.967. `Weight` already has `Element::wide16_first`. The same change in the first
  set should give Moonshine tiny about 0.88 and Whisper tiny about 0.97, and nothing for Redux.
- Test: a masked load gives zeros in the lanes that the array left at zero, and `vcvtph2ps`
  gives the value of `f16_to_f32`: every value is the same, so 0 texts differ.
- Result (`ab.py`, V11 against B19, 200 clean clips, 6 to 7 cores of other load; 0 texts differ
  and equal errors in each run):
  - Moonshine tiny, 3 rounds: 31.9 to 34.4 ms, per-clip ratio 1.051 (p = 5.2e-09), round time
    1.096. With the sides in the opposite order, 4 rounds: the candidate 32.2 ms, the baseline
    31.6 ms, ratio of the candidate 1.033 (p = 0.0001), round time 1.019.
  - Whisper tiny, 3 rounds: 87.5 to 83.7 ms, per-clip ratio 0.956 (p = 5.5e-09), round time 0.945.
- Decision: REVERT. Moonshine is slower in both orders, and the gain of Whisper is one run on
  a busy computer.
- Why the forecast was wrong: K-005 compared two states of the second set. Before K-005 the
  second set had its own slow tail. In the first set an f16 layer with more than 4 rows goes
  through the f32 panel, and `conv1` of Moonshine (1,425 x 288 x 127 for a 5.7 s clip) is
  about 1 % of a clip, so the tail can give 1.5 % at most. Do not carry a ratio from one
  kernel set to the other.
- What this means for speed: the measured gain of the decoder families is the whole second
  float set (`TRIT_KERNELS=v2-float`: Moonshine tiny 0.82, Whisper tiny 0.967, the same text on
  AVX-512), not one of its parts. It is behind an environment variable. To make it the default
  on the AVX-512 level is the owner's decision: it was not run on an Intel CPU with AVX-512,
  where `vcvtph2ps` uses the ports of the multiply-add, and `tech`, `tts16`, and the owner's
  takes were not run.
- The model folders of this session give 129 errors for Moonshine tiny and 226 for Whisper
  tiny on `clean` (the ledger had 133 and 231 with the folders of the Hugging Face cache,
  which is gone). Both sides of each run use the same folder.

### SI-021 the workers park when the call ends

- Journey: the CPU load of J1 to J4 ("CPU time of a round" of `ab.py`). The time of a clip is
  the guard.
- Profile: `work` in `src/cpu/team.rs` spins for `SPIN_FOR` (3 ms) after the last job before it
  parks. That is right inside a call (the gaps between the steps are short). After the last
  step of a call it is waste: 7 workers x 3 ms = 21 ms of CPU for each Redux or Moonshine call,
  15 x 3 = 45 ms for each Whisper call. Redux uses about 250 ms of CPU for a 31 ms clip (ledger
  2026-11-09), and about 104 ms for a 2.2 s clip.
- Hypothesis: when the guard of `enter` drops, it stores the job number of that moment in
  `Shared::rest`. A worker that spins with no job after that number parks at once. The next
  job wakes it as today (one wake-up for each call, about 20 us). Expected: CPU time of a
  round 0.92 for Redux, 0.94 for Moonshine tiny, 0.95 for Whisper tiny; 0.83 for 2 s takes. The
  time of a clip does not change. No change in the task loop (`run_tasks`), which is sensitive
  to 1 % (2026-11-05).
- Test: the same tasks run in the same order: 0 texts differ.
- Did it happen (`oploop/results/s1111/idle_cpu.py`, a 2.4 s clip, 150 calls, 2 processes for
  each build): CPU time of the process in the 20 ms after a call: V11 27.8 and 27.7 ms, B21
  0.0 and 0.1 ms. CPU time inside the call: 133 to 136 ms and 140 to 154 ms (the game ran).
- Result (`ab.py`, 200 clean clips, 0 texts differ and equal errors in each run; 2.5 to 6
  cores of other load, so the rounds spread widely):

  | Model | Order | Rounds | Time of a clip, B21 / V11 | Paired p | CPU time of a round, B21 / V11 |
  |---|---|---:|---:|---:|---:|
  | Redux | V11 first | 4 | 0.962 | 1.7e-05 | 0.876 |
  | Redux | B21 first | 4 | 0.930 | 4.6e-21 | 0.853 |
  | Whisper tiny | V11 first | 3 | 0.987 | 0.18 | 0.971 |
  | Moonshine tiny | V11 first | 3 | 1.023 | 0.28 | 1.004 (lowest rounds: 0.916) |

- Guard (`steady.py parakeet-redux V11.dll B21.dll --tests repeat,gap --procs 3`): 40 calls
  with no pause, p50 13.5 and 13.4 ms (2.2 s clip), 32.5 and 32.1 ms (5.7 s), 115.0 and
  112.2 ms (20.1 s); p95 17.7 and 17.0, 41.2 and 39.4, 138.8 and 132.5 ms. After an idle time
  of 0.2 to 3 s: 34.8 to 39.5 ms and 38.1 to 39.0 ms. The two builds start such a call in the
  same state (parked), so that difference is the noise of this test: about 3 ms.
- Gates: fmt, clippy `-D warnings --release` (workspace), `trit skill --check`, and
  `bench/paths.py` (Redux, 3 clips: the same text on `scalar`, `avx2`, `avxvnni`, 1 thread).
- Decision: KEEP (commit 4ff9c9a). The claim is the CPU time of a Redux call: 0.86 (the
  forecast was 0.92: the spin is 27.8 ms, not 21 ms). The clip time of Redux was 4 to 7 %
  lower in both orders. That is not a claim: the forecast was no change, and the computer was
  busy. A possible cause: `steer` no longer sees the team's own spin as load on its domain
  (2026-11-05: 28 moves in 7 s on a quiet computer). Measure it on a quiet computer.
- Not shown: the CPU gain for Moonshine tiny (its rounds spread by 8 %; the median of 3 rounds
  cannot show 6 %).
- Quiet computer (the game stopped; 1.2 cores of other load before and after), V11 against
  B21, 4 rounds x 400 clips (`clean`, `other`), `whisper-normalizer` 0.1.12: 0 of 400 texts
  differ, errors 81 and 172 on both sides. Time of a clip 31.7 and 32.2 ms, per-clip ratio
  0.995 (paired p = 0.33): no change, as forecast. CPU time of a round 138.5 to 129.9 s
  (0.938): 21.5 ms less for each call, as forecast (7 workers x 3 ms). So the quiet numbers
  are: CPU time 0.94 on these 400 clips, time the same. The 0.86 and the lower clip time are
  the numbers of the busy computer.

### Open: the cost of an idle time before a call (J10), and the moves of the team

- J10 gave 37 ms after 1 to 3 s of idle time against 32 ms with no pause (5.7 s clip). A second
  test (`oploop/results/s1111/gap.py`, B21, 3 processes) did not repeat it: 35.1 ms with no
  pause, 34.7 ms after 1 s, 30.8 ms after 10 ms. The calls fall in two groups, near 30 ms and
  near 35 ms. A 0.5 s clip is no warm-up call: it returns in 0.4 ms (no speech).
- Guess, not tested: the team moves between the two L3 domains because `steer` counts the
  team's own work as load (2026-11-05: 28 moves in 7 s). `oploop/results/s1111/domain.py` runs
  the clip with the process on the first domain, on the second, and free. Its one run is not
  valid: another session started a test suite, and every case went to 46 ms.
- Next: run `domain.py` and `steady.py --tests repeat,gap` on a quiet computer.

### SI-022 Parakeet: windows of 30 s for a long recording

- Journey: J11 (the time for each second of audio), and the memory of a long recording.
- Profile (J11, V11): 29 s 176 ms (6.1 ms for each second), 59 s 514 ms (8.7), 61 s 536 ms,
  90 s 689 ms. One window holds up to 60 s (`WINDOW_SAMPLES` in
  `src/models/families/parakeet.rs`). The attention of the 24 blocks grows with the square of
  the frames (750 frames at 60 s), and a take over 30 s builds a position table of 148 MB
  (`RelCache`, reach 750) with 24 products of 1,501 rows.
- Hypothesis: with windows of 30 s (375 frames: the reach of the table of the load), a
  recording of 45 to 120 s costs 6.1 to 6.5 ms for each second, so 25 to 30 % less time than
  today, and the 148 MB table never comes. The cost is one or two more cuts in a recording
  (at the quietest 100 ms of the last third of a window). Expected: the errors grow by less
  than 1 % of the errors (2026-10-23, I-005: parts of 10 s gave 295 errors against 293).
- Test: 0 texts differ for clips of 30 s and less (`clean`, `other`: the longest is 35 s, so a
  few clips can change). For long recordings the text changes at the cuts: the gate is the
  error count on two new sets, `long-clean` and `long-other`
  (`oploop/results/s1111/long_set.py`: utterances of one LibriSpeech chapter that follow each
  other, joined to 45 to 120 s, from `bench/clips-src`).
- This changes the text of each recording over 30 s. So a keep needs the owner's word: it is
  a trade of errors against time, with the numbers below.
- Result (`ab.py parakeet-redux B21.dll B22.dll --rounds 3 --sets long-clean,long-other`,
  80 recordings of 40 to 133 s, 108 minutes, about 17,700 words; 2.4 cores of other load):

  | | 60 s windows (B21) | 30 s windows (B22) | B22 / B21 |
  |---|---:|---:|---:|
  | Median time of a recording | 560.3 ms (rounds 523.9-737.6) | 463.5 ms (448.7-525.7) | per-clip 0.833, p = 9.2e-13 |
  | Time for each second of audio | 6.9 to 7.2 ms | 5.76 to 5.90 ms | 0.80 to 0.84 in each length group |
  | CPU time of a round | 372.7 s | 310.2 s | 0.832 |
  | Peak working set | 779 MB | 517 MB | 262 MB less |
  | Errors, `long-clean` | 187 | 180 | 5 recordings worse, 5 better, 30 the same |
  | Errors, `long-other` | 479 | 510 | 21 worse, 9 better, 10 the same |

- Decision: REVERT. The time and the memory went as forecast in direction (17 %, not 25 %:
  the 60 s build already cuts the recordings over 60 s into windows of 40 to 60 s). The error
  forecast was wrong: 6.5 % more errors on the noisy set, spread over 21 recordings (not one
  lost window), where the forecast was less than 1 %. A cut costs words when the speech is
  hard, and 30 s windows make about 1.4 more cuts in each recording. Accuracy comes first.
- Kept from this iteration: `bench/long_clips.py` and the floor of the two sets for Redux
  with 60 s windows: `long-clean` 187, `long-other` 479 (`whisper-normalizer` 0.1.12). A change
  to `audio::windows`, to `WINDOW_SAMPLES`, or to a join now has a gate on this computer.
- What stays open: the 60 s window costs 7.0 ms for each second where 30 s costs 5.8 ms. The
  attention arithmetic alone gives about 40 ms of the 160 ms between one window of 59 s and
  two of 29 s. The rest is not found: a profile of one 59 s take by stage is the next step.

### Profile P-12 (the load of Redux by phase; `oploop/baseline/trace-load.exe`, a temporary build, not kept)

Timers in `Parakeet::load` and around the load in `trit transcribe`. 4 warm runs, 2 to 3 cores
of other load (the quiet load is 127 ms; here 143 to 165 ms):

| Phase | ms | Share |
|---|---:|---:|
| `model::Parakeet::load`: 24 blocks in parallel, each reads and packs its layers | 110 to 125 | 77 % |
| `warm_positions`: 24 products of 751 rows | 24 to 28 | 17 % |
| The tokenizer (1.16 MB of JSON) | 6.6 to 9.0 | 5 % |
| Open the tensors, config, front end | 1.3 to 1.9 | 1 % |
| `release_memory` after the load | 3.9 to 6.4 | (after the load) |

The ternary layers are most of `Parakeet::load`. `Ternary::from_base3`
(`src/cpu/kernels.rs:91`) reads 5 codes from each byte of the file with
`copy_from_slice(&DIGITS[byte][..five.len()])`: a copy of a length that the compiler does
not know, for each 5 of about 600 million codes. `from_rows` (`kernels.rs:172`) then packs
16 codes into 4 bytes, one byte and one code at a time.

### SI-023 the load of a ternary model: copies of 5 known bytes, and 4 bytes packed as one word

- Journey: J6 (the load of Redux), J13 (a cold `trit transcribe`). J4 as a guard: the same text.
- Hypothesis: the two loops above cost about 70 of the 115 ms of `Parakeet::load` (about 120
  million small copies, and 600 million byte steps, on 8 threads). A copy of exactly 5 bytes
  for each file byte (`as_chunks_mut::<5>`), and a pack of a 16-code span as four 32-bit
  words (`w0 | w1 << 2 | w2 << 4 | w3 << 6`: a code is 0 to 2, so no bit leaves its byte),
  should give the same bytes in less than half the time: the load of Redux about 0.70
  (127 to about 90 ms), and a cold `trit transcribe` about 0.82 (198 to about 162 ms).
- Test: the packed bytes are the same, so 0 texts differ (`ab.py`, `clean` and `other`), and
  `bench/paths.py` gives the same text on every path. The second kernel set has the same
  pack loop: both use one function.
- Result, B21 against B23 (2 cores of other load):
  - `oploop/results/s1109/load.py`, 14 fresh processes for each side, in turns: load 149.4 ms
    (137.3-343.6) to 109.7 ms (101.4-122.2), 0.734. The first 5 s take 31.5 and 29.1 ms, the
    first 31.6 s take 228.3 and 225.8 ms. The same text in all runs.
  - `oploop/results/s1111/cold.py`, one `trit transcribe` of a 5.9 s clip, 15 runs for each
    side, in turns: 180 ms (177-209) to 146 ms (142-175), 0.812. The same text.
- Gates: `ab.py`, 2 rounds, `clean` and `other`: 0 of 400 texts differ, errors 81 and 172,
  per-clip ratio 1.002 (the time of a clip does not change). With `TRIT_KERNELS=v2` on both
  sides: 0 of 200. `bench/paths.py` (Redux, 3 clips): the same text on every path. fmt,
  clippy `-D warnings --release`, and `trit skill --check`: clean.
- Decision: KEEP (commit 6df55a9). Both forecasts held (0.70 and 0.82).
- Limiter after the change (from P-12, not measured again): `warm_positions` (about 25 ms, at
  the peak of its arithmetic), the rest of `Parakeet::load` (about 70 ms: the digit table
  still writes 600 million code bytes before the pack), and the tokenizer (7 ms).
- Not run: `bench/hostile.py` (its small model has no ternary layer; the size and digit
  checks of `from_base3` did not change), and a ternary model other than Redux (none exists).

### D-001 audio at another rate (PUBLIC API: `trit::resample`, the `sample_rate` option, `read_wav`)

- The owner's decision (2026-11-11, asked with the J13 numbers): "do whatever you think". So
  the choice of the additions is mine. Order: the sample rate first (it is the one case that
  gives a wrong text with no error). `trit_shutdown`, a mode of the CLI that stays open, an
  info function, and a test command are not built in this session.
- Journey: J13, "audio that is not 16 kHz". Baseline: a 48 or 44.1 kHz WAV file is an error
  with an `ffmpeg` command; 48 kHz samples give "", 44.1 kHz samples give "Of color".
- Plan: `src/audio/resample.rs`, a polyphase filter (sinc with a Kaiser window, 16 zero
  crossings on each side, cutoff at 0.95 of the lower Nyquist rate), exact for a ratio of
  whole numbers. Lanes with separate multiply and add steps, so each CPU gives the same
  bits. `trit::resample(samples, rate)`; `read_wav` and the CLI take a WAV file of any usual
  rate; `sample_rate` in the JSON options of `trit_transcribe_json` and in the three bindings.
- Expected: the texts of 48 and 44.1 kHz copies of the clips equal the texts of the 16 kHz
  clips for nearly all clips, with the same error totals within 2; a tone above 8 kHz comes
  out more than 60 dB down; the cost is below 0.3 ms for each second of 48 kHz audio.
- Gate: `bench/rates.py` (new): tones, and the clips of `clean` at 48 and 44.1 kHz through
  the Python binding (samples and WAV files) against the 16 kHz clips.
- The first filter had its cutoff at 0.95 of the Nyquist rate (full level up to 6.3 kHz).
  Redux did not show it (83 errors, SciPy's resample 83). Moonshine tiny did: 63 errors for
  SciPy's 57, and 27 of 100 texts changed. `oploop/results/s1111/filter_lab.py` builds the
  same filter in numpy: each cutoff below the Nyquist rate costs words (0.95: 63 errors; 0.97
  with 32 zero crossings: 63; 0.98: 58 to 60), and a cutoff at the Nyquist rate gives SciPy's
  57. Real speech at 24 kHz from Kokoro (`wideband.py`, 16 sentences, 1.4 % of the energy above
  8 kHz): Moonshine tiny 21 errors with the cutoff at the Nyquist rate and with SciPy, 23 with
  0.95; Redux 9 with each filter. So the cutoff is the Nyquist rate, as in `resample_poly`.
- A first form of the filter loop (16 lanes in plain Rust under `multiversion!`) took 0.49 ms
  for each second of 48 kHz audio: the compiler kept the lanes in memory. The loop now calls
  the dot product of the second kernel set (`v2::float::matmul_into`, one row): 0.105 ms for
  each second at 48 kHz, 0.106 at 44.1 kHz, 0.30 at 192 kHz, and one sum order on every CPU.
  The tap table of the last rate stays (44.1 kHz: 15,360 taps, about 2 ms to build).
- Result:
  - `cargo run --release --example resample_check`: tones up to 0.75 of the cutoff within
    0.001 dB, tones from 9.5 kHz at -83 dB or lower, a constant stays exact, the lengths are
    right, the rates 0, 3,999, 384,001, and 44,101 fail. The same hash of the output with
    the default path, `TRIT_ISA=avx2`, and `TRIT_ISA=scalar`.
  - `bench/rates.py` (errors at the rate, SciPy's resample, the 16 kHz clips):

    | Model, clips | 48 kHz | 44.1 kHz | 8 kHz | 16 kHz |
    |---|---:|---:|---:|---:|
    | Redux, 200 | 80 (SciPy 83) | 83 (83) | 90 (90) | 81 |
    | Moonshine tiny, 100 | 57 (57) | 57 (57) | | 56 |
    | Whisper tiny, 100 | 88 (91) | | | 89 |

  - J13 after the change: a 48 or 44.1 kHz WAV file gives the right text; samples with
    `sample_rate` give the right text; samples at another rate with no rate still give ""
    and "Of color" (the engine cannot know the rate of bare samples).
  - The cost inside a call (`rate_cost.py`, a 5.6 s clip, 40 calls in turns, cutoff 0.95
    build): 35.1 ms at 16 kHz, +1.1 ms at 48 kHz, +1.9 ms at 44.1 kHz (the table is built
    again when the rates take turns).
  - Node 26 and Bun 1.3 (`sampleRate`), .NET 10 (`sampleRate:`): 48 and 44.1 kHz samples, a
    48 kHz WAV file, segments, and the async call give the text of the 16 kHz clip; a rate of
    44,101 and `sample_rate` with a WAV file give the planned errors.
- Gates: `ab.py` B23 against B24, `clean` and `other`: 0 of 400 texts differ at 16 kHz (81 and
  172). `bench/hostile.py --mutate <Moonshine tiny> --runs 150`: exit 0. fmt, clippy
  `-D warnings --release` (workspace, and `-p trit`), `trit skill --check`: clean.
- Lesson: `cargo build --workspace --examples` builds the examples only. One gate run used a
  library from before a change and repeated the old numbers exactly; equal numbers after a
  change are a reason to look at the time of the file.
- Not run: a real 48 kHz recording (none here; Kokoro at 24 kHz is the nearest), macOS and
  arm64 (the filter uses the second kernel set, which K-006 ran under QEMU), and a build of
  TDT (the change only adds `trit::resample`).

## Session 2026-11-11, part 2 (low-level performance: the brief of the owner)

The owner gave a brief with four goals: lower latency, more compute for each cycle, less
memory traffic, and the same accuracy. Its list of places: the second float kernels in the
default path, the key and value cache of the decoders, FastConformer, beam search, and the
team. The rule of this ledger stays: one hypothesis, `ab.py`, keep or revert.

### SI-025 float product: f16 weights with no f32 panel, and a masked tail (K-003 and K-005 together, AVX-512 level)

- Journey: J3 (Moonshine tiny: every layer is f16), J1 (Whisper tiny: the f16 token table of
  51,864 x 384 with 5 rows for each beam step). J4 as a guard (Redux: no f16 product with
  more than 4 rows changes its path? measure).
- Why SI-019 failed and this is another test: SI-019 took K-005 alone. In the first set an
  f16 layer with more than 4 rows first writes an f32 copy of its 64-column weight panel
  (`fgemm::matmul`, `W::WIDEN && rows.len() > 4`), so the tail of `k` was already f32 and
  cheap. K-003 is the larger part: on Zen 4 `vcvtph2ps` does not use the pipes of the
  multiply-add, so the tile can widen the f16 weights itself, and the copy (a store and a
  load again of each weight, for each block and call) is waste. `kernel_bench f162`
  (2026-11-10): 5 rows 0.61 to 0.65, 8 rows 0.71, 16 rows 0.86, 64 to 300 rows 0.92 to 0.98.
  Without the panel the tail of `k` is f16 again, and then K-005 matters (Moonshine `conv1`,
  k = 127).
- Hypothesis: on the AVX-512 level, `matmul` with f16 weights runs the tiles on the f16
  weights (no panel), and the tail of `k` is one masked load. Every value stays the same
  (the widen is exact, and the masked lanes are zero as before). Expected, from the second
  set (`TRIT_KERNELS=v2-float`: Moonshine tiny 0.82, Whisper tiny 0.967): Moonshine tiny
  about 0.85, Whisper tiny about 0.97, Redux the same.
- Not known: an Intel CPU with AVX-512, where `vcvtph2ps` shares a port with the
  multiply-add. The AVX2 and NEON levels keep the panel.
- Test: 0 texts differ (`ab.py`), `kernel_bench f162` with 0 values with other bits, and
  `bench/paths.py`.
- `kernel_bench f162` and `f322`, the first set after the change against the second (one
  thread; 4.3 cores of other load): 0 values with other bits in every shape.

  | Shape (n x k, rows) | Second / first before (2026-11-10) | Second / first now |
  |---|---:|---:|
  | f16 288 x 288, 5 rows | 0.61 to 0.65 | 0.857 |
  | f16 288 x 288, 8 / 16 / 64 / 300 rows | 0.71 / 0.86 / 0.92 to 0.98 | 0.97 / 0.96 to 0.98 / 0.97 to 0.98 / 0.99 to 1.02 |
  | f16 288 x 127, 5 / 300 rows | 0.50 (300 x 200) | 0.86 / 1.00 |
  | f16 32768 x 288, 5 rows | 0.75 (16 threads) | 0.865 |
  | f16 51864 x 384, 5 rows, 16 threads | 0.79 | 0.92 to 0.945 |
  | f32 80 x 201, 300 rows | 0.57 (300 x 203) | 0.97 |

  So the first set is level with the second from 8 rows. At 5 rows the second set still has
  14 %: it runs 5 rows as one strip (SI-026).

### SI-026 float product: 5 rows as one strip on the AVX-512 level

- Journey: J3 (Moonshine: each decoder step has one row for each of the 5 beams, and every
  layer is f16), J1 (Whisper: the token table for 5 rows).
- Profile: `kernel_bench f162` after SI-025, 5 rows: the second set is at 0.857 of the first
  (288 x 288, 288 x 127, 32768 x 288) and 0.92 to 0.945 (51864 x 384, 16 threads). The first
  set runs 5 rows as a 4 x 3 tile and a 1 x 3 tile: the fifth row loads and widens each
  weight vector again, and one row waits on the weights, not on the multiply-add (K-004).
- Hypothesis: `avx512::block` in `src/cpu/fgemm.rs` takes 5 rows that remain as one 5 x 3
  tile (15 sums, 3 weight vectors, 1 input row: 19 of 32 registers). A value's sum does not
  depend on its tile, so every value stays. Expected: the f16 products of a decoder step
  about 0.87; Moonshine tiny about 0.95 (its decoder is about half of a clip), Whisper tiny
  about 0.99.
- Test: `kernel_bench f162` with 0 values with other bits and second / first near 1.0 at 5
  rows; `ab.py` with 0 texts differ.
- `kernel_bench` after the change (quiet computer), second / first at 5 rows: f16 288 x 288
  1.000, 288 x 127 1.000, 32768 x 288 1.005 to 1.010, 51864 x 384 with 16 threads 1.012 to
  1.023, f32 384 x 384 1.000; 9 rows 0.97, 10 rows 0.98 to 1.00. 0 values with other bits.

### Result of SI-025 and SI-026 (builds B24 = head, B25 = SI-025, B26 = SI-025 and SI-026)

`ab.py`, 200 `clean` clips for each model, 0 texts differ and equal errors in every run. Other
sessions used 1 to 7 cores at times; a run with rounds that spread by more than 20 % is
marked and does not count.

| Step | Model | Rounds | Per-clip ratio | Paired p | Time of a round | Note |
|---|---|---:|---:|---:|---:|---|
| SI-025 | Moonshine tiny | 3 | 0.883 | 2.7e-24 | 0.889 | 29.6 to 25.4 ms, rounds 28.4-30.1 and 25.3-26.3 |
| SI-025 | Whisper tiny, 8 threads | 4 | 0.945 | 9.2e-27 | 0.942 | `TRIT_THREADS=8` on both sides |
| SI-025 | Whisper tiny, 16 threads | 3 | 1.053 | | 1.028 | does not count: rounds of A 59.8 to 78.7 ms |
| SI-025 | Whisper tiny, 16 threads, B25 first | 3 | 1.013 for B25 | 0.0017 | 1.012 | inside the second-side effect |
| SI-026 | Moonshine tiny | 3 | 0.963 | 0.074 | 0.973 | |
| SI-026 | Moonshine tiny, B26 first | 4 | 0.961 for B26 | 1.4e-06 | 0.971 | |
| SI-026 | Moonshine tiny | 6 | 1.059 | | 1.001 | does not count: rounds of B 25.7 to 41.3 ms |
| both | Whisper tiny, 16 threads | 4 | 0.986 | 1.4e-08 | 0.972 | B24 against B26 |
| both | Redux (guard) | 5 | 0.975 | 0.019 | 0.950 | B24 against B26; errors 81 and 81 |
| both | Redux, `clean` and `other` (guard) | 2 and 3 | 1.033, then 0.872 | | | do not count: 4.7 cores of other load, then rounds 31.5 to 42.8 ms; 0 of 400 texts differ, 81 and 172 |
| both | S1-mini, 62 cases (guard) | 2 and 2 | 1.07, then 0.93 for B26 | | | the side that runs second is slower in both orders; 0 texts differ, 25 errors |

- Decision: KEEP both. Moonshine tiny: 0.883 from SI-025 and 0.96 from SI-026, about 0.85
  together (the forecast was 0.85 and 0.95). Whisper tiny: 0.986 with 16 threads and 0.945
  with 8 (the forecast was 0.97). Redux and S1-mini: no change shown.
- Why Whisper gains less with 16 threads: its 5-row product is the token table, 51,864 x 384
  f16 values, 40 MB for each decoder step. That is more than the 32 MB L3 of the second CCD,
  so 8 of the 16 threads read it from memory, and memory, not arithmetic, sets the time. With
  8 threads on the CCD with 96 MB of L3 the table stays in the cache, and the saved copy shows.
- Gates: fmt and clippy `-D warnings --release` clean. `bench/paths.py` with B26: Moonshine
  tiny and Redux the same text on every path; Whisper tiny differs on `TRIT_ISA=scalar` in one
  text, the same as with B24 (the finding of 2026-11-10, not new). Kokoro and MMS-TTS write
  the same bytes with B24 and B26 for one sentence (their f32 products have k tails).
- Not run: an Intel CPU with AVX-512 (`vcvtph2ps` shares a port with the multiply-add there:
  the tile can be slower than the panel for many rows), Moonshine base and Whisper base.en
  (not on this computer), `tech`, `tts16`.
- J5 baseline from the guard: S1-mini takes 260 to 285 ms for a median case and about 15 ms
  for each output token. Estimate, not measured: each token reads the 28 layers (352 MB of
  int8 weights) and the int8 head (151,936 x 1,024: 155 MB) once, and 507 MB do not fit a
  96 MB L3, so the token time is the time to read the weights from memory. The key and value
  copies of a step (28 layers x about 250 tokens x 1,024 values) are about 0.5 ms of the 15.

### Profile P-13 (attention and decoder steps by stage; `oploop/baseline/trace13.exe`, a temporary build)

`oploop/results/s1111/prof_patch.py` adds the timers. CLI, 200 `clean` clips, one process, one
run. Other work used 1.3 cores at the start and 8.4 at the end, so the totals are high
(Whisper tiny 75.8 ms for each clip, quiet about 53). "Thread" is time summed over the tasks
of all threads; "wall" is time on the calling thread.

| Stage | Whisper tiny | Moonshine tiny |
|---|---:|---:|
| The calls, wall | 15,162 ms | 11,033 ms |
| Attention with more than one query (`attention_with`), thread: scores | 17,765 ms | 2,132 ms |
| softmax | 15,473 ms | 3,002 ms |
| values | 14,273 ms | 2,622 ms |
| query scale and copy out | 694 ms | 115 ms |
| Attention with one query (a decoder step, one for each beam and layer), thread: all stages | 722 ms | 708 ms |
| The same calls, wall: `HeadMajor::new` (up to 64 keys) and `attention_with` | 895 ms (104,168 calls) | 710 ms (165,396 calls) |
| `HeadMajor::new` with more than 64 keys, wall | 867 ms (4,968 calls) | 122 ms |
| `Buf::scratch` fill of 64 KB and more, wall | 843 ms (5,459 fills) | 124 ms |
| Decoder steps of the beam search, wall | 6,518 ms | 5,276 ms |
| Score job of the beam search, wall | 768 ms | 709 ms |

- The softmax is 32 % of the attention time of Whisper and 39 % of Moonshine's, as much as
  one of the two matrix products. Whisper: 58.7 million values for each clip in 77 ms of
  thread time, 6.5 cycles for each value. The cause is in `layers.rs:410-416`: the maximum
  is a scalar `fold` and the sum is a scalar `sum`, so each value waits for the one before
  it (3 to 4 cycles), where `exp` and the two scale passes are vector code.
- The one-query attention of a decoder step does 0.7 s of arithmetic in 0.9 s (Whisper) of
  wall time: two jobs of 6 tasks for each beam and layer, with two pool buffers each.
- The zero fill of pool buffers is 5.6 % of the wall time of Whisper again (P-11: 5.4 %).

### SI-027 softmax: the maximum and the sum of 8 rows side by side

- Journey: J1 (Whisper tiny), J3 (Moonshine tiny). Every family that calls
  `layers::attention_with` gets it. J4 as a guard (the FastConformer has its own attention).
- Hypothesis: the order of a row's sum must stay (SI-009), but the chains of different rows
  do not depend on each other. If a task takes 8 rows together (for each key, one step of
  the maximum of each of the 8 rows, then the same for the sum), the CPU runs 8 chains at
  once, and each row still adds its values in the same order: the same bits. Expected: the
  softmax from 6.5 to about 2.5 cycles for each value; Whisper tiny about 0.95 (3 ms of
  53 ms), Moonshine tiny about 0.95.
- Test: every value is the same (`f32::max` with a blocked key of minus infinity leaves the
  maximum as it is, so the maximum can run over the whole row): 0 texts differ, also with
  `TRIT_ISA=avx2` and `scalar` against the same build of before.
- Did it happen (`trace27.exe`, the timers of P-13 on the candidate, the same 200 clips, a
  game on the computer in both runs): softmax thread time, Whisper tiny 15,473 to 9,886 ms
  (0.64), with the scores at 17,765 and 18,609 ms; Moonshine tiny 3,002 to 1,711 ms (0.57),
  with the scores at 2,132 and 1,938 ms. The forecast was 0.38: `exp` is now most of what is
  left.
- Result (`ab.py`, B26 against B27, 200 `clean` clips, 0 texts differ and equal errors; a
  game used 5.8 to 6.8 cores):

  | Model | Rounds | Per-clip ratio | Paired p | Time of a round | CPU time of a round |
  |---|---:|---:|---:|---:|---:|
  | Whisper tiny | 4 | 0.975 | 1.7e-05 | 0.932 | 0.954 |
  | Moonshine tiny | 4 | 0.969 | 4.6e-06 | 0.984 | 0.983 |
  | Moonshine tiny, B27 first | 3 | 0.997 for B27 | 0.59 | 0.998 | 1.03 |

- Decision: KEEP, with this limit on the claim: the softmax stage takes 36 to 43 % less
  thread time (measured in the stage), which is about 3 % of a clip. End to end, two runs
  give 0.97 and one gives no difference, on a busy computer. Measure it again on a quiet one.
- Gates: fmt, clippy `-D warnings --release`. The path check runs with SI-028.
- The FastConformer has the same pattern (`fastconformer.rs:1084-1101`: the maximum in the
  loop that adds the position scores, and a scalar sum). For a take of 6 s it is about 1 % of
  the time (t = 75: 1 million values); for a window of 60 s it is about 3 % (t = 750: 108
  million values), and part of what a long window costs (SI-022). Not done yet.

### SI-028 the self-attention of a decoder step: one job for all beams

- Written after the code and before the first measurement.
- Journey: J1 (Whisper tiny), J3 (Moonshine tiny).
- Profile (P-13): the attention with one query, one call for each beam and layer of a step,
  costs 895 ms of 15,162 ms of wall time for Whisper tiny (5.9 %) and 710 ms of 11,033 ms for
  Moonshine tiny (6.4 %), for 0.7 s of arithmetic summed over the threads. Each call is two
  jobs (`HeadMajor::new` and `attention_with`, one task for each head) and three pool
  buffers: with 5 beams, 10 of the about 21 jobs of a layer in a step.
- Hypothesis: `layers::attention_steps` runs the queries of all beams of a layer as one job
  (one task for each beam and key head). A task makes the head-major copy of its keys and
  values in the buffer of its thread and then calls the same two products and the same
  softmax, with the same arguments: the same bits. Expected: 8 of 10 jobs and all the pool
  buffers of that stage go: Whisper tiny about 0.96, Moonshine tiny about 0.95.
- Test: 0 texts differ (`ab.py`), and `bench/paths.py` on every path.
- Result (`ab.py`, B27 against B28, 200 `clean` clips, 4 rounds each, 0 texts differ and equal
  errors; a game used 5 to 7 cores):

  | Model | Per-clip ratio | Paired p | Time of a round | CPU time of a round |
  |---|---:|---:|---:|---:|
  | Whisper tiny | 0.947 | 2.3e-31 | 0.929 | 0.923 |
  | Moonshine tiny | 0.948 | 3.1e-18 | 0.942 | 0.924 |
  | Moonshine tiny, B28 first | 0.952 for B28 | 8.2e-17 | 0.928 | 0.942 |

- Decision: KEEP. The forecast held (0.96 and 0.95).
- Gates: fmt, clippy `-D warnings --release` (workspace, and `-p trit`). `bench/paths.py` with
  B28: Moonshine tiny and Redux the same text on every path, Whisper tiny with its known
  scalar text. SI-027 and SI-028 together on the other paths, B26 against B28, 200 clips:
  0 texts differ for Moonshine tiny with `TRIT_ISA=avx2` and `scalar`, and for Whisper tiny
  with `avx2` (228 errors on both sides).
- Not changed: the one-query calls of Canary, the causal language model, and the greedy step
  of Moonshine still use `attention`. S1-mini: one job less for each layer and token would
  be about 1 % of a token (15 ms), which this computer cannot show.

### Next, from P-13 and this part of the session

- The zero fill of pool buffers: 843 ms of 15,162 ms for Whisper tiny (5.6 %). SI-016 keeps
  the buffers while a call runs (`oploop/results/s1109/SI-016-pool.patch`). Its two runs were
  on a busy computer. Run it again with the stage timer of P-13 as the direct check.
- `HeadMajor::new` with 1,500 keys (867 ms for Whisper tiny, the fill above included): the
  keys go to their transposed place one value at a time, each to another cache line.
- The softmax of the FastConformer (see SI-027), with J14 (the long sets) as the journey.
- The token table of Whisper (40 MB for each step) is bound by memory with 16 threads. An
  int8 table is 20 MB and fits each L3, but it changes the logits: a WER decision.
- Decoder steps as one task for each beam were not built: each beam would read the weights
  of every layer for itself (5 times the traffic), where a batch reads them once.

### Contract for the low-level work (written 2026-11-11, 23:40; it applies from SI-029 on)

The owner started the `low-level-systems-engineering` workflow. Its first step is a written
contract. Each later entry is judged against it.

- Boundary: one `transcribe` call through the C library, warm engine, one call for each clip
  (`ab.py`). Inputs: the 200 `clean` clips for the decoder models, `clean` and `other` (400)
  for Redux, the 62 cases for S1-mini.
- Primary metric: the median of the per-clip ratio B / A, with the time of a round next to it.
- Secondary metrics: CPU time of a round, peak working set, private memory after
  `release_memory`.
- Minimum useful change: 2 %. Keep rule: per-clip ratio at or below 0.98 with paired
  signed-rank p < 0.01 in two runs with the sides in opposite order. A run where the round
  medians of one side spread by more than 20 % does not count. When the computer is too busy
  for that, a stage timer that shows the mechanism in one process can stand for one of the
  two runs, and the entry says so.
- Guards: no other model above 1.02 in both orders; peak working set at most 10 % above the
  baseline; private memory after `release_memory` at most 2 % above it.
- Correctness: 0 texts differ and equal errors (Redux: `clean` 81, `other` 172);
  `bench/paths.py` (each `TRIT_ISA` value, 1 thread); for a change of shared state, unsafe
  code, or a buffer's life: the invariant in the entry, and a run with several threads.
- Environment: Ryzen 9 7950X3D, AVX-512 VNNI, Windows 11, Rust release with fat LTO, 8 threads
  on one L3 domain (16 for Whisper). Other sessions and a game use 1 to 7 cores at times: each
  entry gives the load that `quiet.ps1` saw. No hardware counters are in use (no elevated
  shell for a kernel trace), so a mechanism is shown with stage timers and `kernel_bench`.
- Stop rule: three entries in a row with no kept change close a journey.
- Limit of this contract: the peak working set guard was written after the first SI-029
  numbers (Moonshine tiny 228 to 249 MB) were on the screen. It is not a blind gate for SI-029.

### SI-029 the pool keeps the buffers of a call that runs (SI-016 again, with a direct check)

- Journey: J1 (Whisper tiny). J3 and J4 as guards, and the memory of each side.
- Profile (P-13): `Buf::scratch` fills a new buffer of 64 KB or more with zeros 5,459 times
  in 200 Whisper tiny clips, 843 ms of 15,162 ms of wall time (5.6 %), on the calling thread
  while the team waits. Moonshine tiny: 124 ms of 11,033 ms (1.1 %). The pool holds 16 MB at
  most, and one pass of 1,500 frames frees buffers of 2 to 9 MB.
- Why again: SI-016 (2026-11-09) had the same change and showed no gain in two runs on a busy
  computer, and its cause was not proven. P-13 now has a timer on the fill itself. The check
  is direct: with the change that stage must go to about zero, in the same run where the
  other stages keep their time.
- Hypothesis (the patch of SI-016, unchanged): while a call runs (the guard of `cpu::enter`),
  the pool keeps up to 256 buffers and 256 MB; when the last call ends it goes back under
  64 buffers and 16 MB, the largest first. Expected: the fill stage under 50 ms; Whisper tiny
  about 0.95; Moonshine tiny and Redux the same; the private memory after a call and the
  peak working set the same.
- Test: a pool buffer holds old values where a new one holds zeros, and every user of
  `scratch` writes all values before it reads them (the rule of `Buf::scratch` today): 0
  texts differ.
- Did it happen (`trace29.exe`, the timers of P-13 on B29, back to back with `trace27.exe`,
  6.7 cores of other load): the fill stage 957 ms to 153 ms over the 200 Whisper tiny clips
  (5,459 fills to 1,045: about 5 for each clip, the first use of each large size in a call).
- Result, B28 against two forms of the change. B29 keeps up to 256 buffers and 256 MB in a
  call; B29b keeps 64 buffers and 256 MB. 0 texts differ and equal errors in every run.

  | Model | Form | Order | Rounds | Per-clip ratio of the candidate | Paired p | Time of a round | Other load |
  |---|---|---|---:|---:|---:|---:|---|
  | Whisper tiny | B29 | B28 first | 4 | 0.939 | 2.1e-33 | 0.939 | 6 cores |
  | Whisper tiny | B29 | B29 first | 3 | 0.948 | 1.3e-30 | 0.957 | 6 cores |
  | Moonshine tiny | B29 | B28 first | 3 | 1.063 | 8.5e-12 | 1.053 | 6 cores |
  | Redux, 400 clips | B29 | B28 first | 3 | 0.957 | 7.3e-17 | 0.970 | 6 cores |
  | Whisper tiny | B29b | B28 first | 4 | 0.924 | 1.6e-34 | 0.931 | 1 core |
  | Whisper tiny | B29b | B29b first | 3 | 0.932 | 6.6e-31 | 0.935 | 1 core |
  | Moonshine tiny | B29b | B28 first | 4 | 1.006 | | 1.002 | 3 cores |
  | Moonshine tiny | B29b | B29b first | 4 | 1.030 | 0.58 | 1.005 | 1 core |
  | Redux, 400 clips | B29b | B28 first | 3 | 1.021 | 3.4e-09 | 1.100 | 1 core |
  | Redux, 400 clips | B29b | B29b first | 3 | 1.038 | 1.4e-05 | 1.078 | 1 core |

- Memory (`oploop/results/s1111/idle_mem.py`, a process with no numpy, 20 clips, B28 and
  B29b): private memory after `release_memory` 218 and 221 MB (Whisper tiny), 143 and 143
  (Moonshine tiny), 485 and 485 (Redux); peak working set 254 to 223, 186 to 184, 465 to 439
  MB. 4 threads x 20 calls on one engine: 0 wrong texts with each build.
- Decision: neither form passes the contract. Whisper tiny clears the keep rule with both
  (two orders, p < 0.01, 5 to 8 %). B29 fails the guard for Moonshine tiny (1.063, one
  order). B29b fails the guard for Redux (1.021 and 1.038, both orders). Not kept as built.
- What the two failures have in common: each `Buf::scratch` looks at every buffer of the pool
  for the best fit, and each drop adds up the bytes of every buffer, under one lock. With 256
  small buffers in the pool (B29) Moonshine pays for that in each decoder step. With a byte
  limit that no longer binds (B29b), the pool of Redux fills to its 64 buffers where the
  16 MB limit held about 10. This is a guess from the code: no timer was on the pool itself.

### SI-030 the pool: buffers in order of size, found by a binary search

- Journey: J1 (Whisper tiny: the gain of SI-029), with J3 and J4 as the guards that SI-029
  failed.
- Hypothesis: if the pool keeps its buffers in order of capacity and its byte total as a
  number, a request finds the smallest buffer that fits with a binary search, and a drop
  needs no sum. Then the size of the pool costs almost nothing, and the limits of SI-029 in
  a call (256 buffers, 256 MB) can stay. Expected: Whisper tiny about 0.93 as in SI-029;
  Moonshine tiny and Redux between 0.98 and 1.02 in both orders. If Redux or Moonshine is
  again above 1.02 in both orders, the guess about the scans is wrong, and the change goes
  out.
- Invariants: a buffer is in the pool or in one `Buf`, never in both (it moves under the
  lock). The call count changes under the pool's lock and a drop reads it under the same
  lock, so no buffer enters with the limits of a call after the trim at the end of the last
  call. A pool buffer holds old values; each user of `scratch` writes before it reads (the
  rule of today). Acceptance: 0 texts differ, 4 threads x 20 calls with 0 wrong texts, and
  the private memory after `release_memory` within 2 %.
- Changed code: `src/cpu/buf.rs` (`Pool`: `free` in order of capacity, `bytes`, `calls`;
  `take`, `keep`, `trim`; `IDLE` 64 buffers and 16 MB, `IN_CALL` 256 buffers and 256 MB) and
  `src/cpu/mod.rs` (`Entered` holds the team guard and `buf::InCall`). Build B30.
- Did it happen (`trace30.exe` against `trace27.exe`, back to back, two pairs for Whisper):
  fill stage of Whisper tiny 769 to 121 ms and 871 to 193 ms over 200 clips (5,459 fills to
  1,045); Redux 391 to 222 ms (2,875 fills to 514).
- Result, B28 against B30 (0 texts differ and equal errors in every run). "Spread" is the
  largest spread of the round medians of one side; the contract counts a run only at 20 % or
  less.

  | Model | Order | Rounds | Per-clip ratio of B30 | Paired p | Time of a round | Spread | Counts |
  |---|---|---:|---:|---:|---:|---:|---|
  | Whisper tiny | B28 first | 3 | 0.947 | 4.3e-07 | 0.941 | 50 % | no |
  | Whisper tiny | B30 first | 3 | 1.005 | 0.83 | 0.967 | 27 % | no |
  | Whisper tiny | B28 first | 4 | 0.960 | 8.7e-10 | 0.889 | 33 % | no |
  | Whisper tiny | B30 first | 4 | 0.929 | 1.6e-20 | 0.947 | 46 % | no |
  | Whisper tiny | B28 first | 4 | 0.983 | 0.84 | 1.006 | 37 % | no |
  | Whisper tiny | B30 first | 4 | 0.942 | 4.1e-31 | 0.928 | 50 % (B28: 4 %) | no |
  | Moonshine tiny | B28 first | 4 | 1.004 | 0.21 | 1.011 | 23 % | no |
  | Moonshine tiny | B30 first | 4 | 1.012 | 0.062 | 0.983 | 22 % | no |
  | Redux, 400 clips | B28 first | 3 | 0.953 | 1.3e-09 | 0.956 | 35 % | no |
  | Redux, 400 clips | B30 first | 3 | 1.073 | 3e-15 | 1.041 | 42 % | no |
  | Redux, 200 clips | B28 first | 4 | 0.965 | 7.4e-06 | 0.928 | 32 % | no |
  | Redux, 200 clips | B30 first | 4 | 1.002 | 0.95 | 0.997 | 4 % | yes |

- Memory (`idle_mem.py`, B28 and B30): private memory after `release_memory` 217 and 217 MB
  (Whisper tiny), 147 and 143 (Moonshine tiny), 485 and 487 (Redux); peak working set 278 to
  217, 193 to 188, 459 to 438 MB. In the `ab.py` process the peak of Moonshine tiny is 227 to
  247 MB (9 % more, inside the 10 % guard). 4 threads x 20 calls: 0 wrong texts.
- Gates: fmt, clippy `-D warnings --release` (workspace, and `-p trit`), `trit skill --check`,
  `bench/paths.py` with B30 (Moonshine tiny and Redux the same text on every path, Whisper
  tiny with its known scalar text).
- Decision: KEEP, as a result that the contract only partly covers. What holds: the stage
  timer shows the mechanism in three pairs (the fill of Whisper tiny falls by 650 to 680 ms
  in 200 clips, 3.3 ms for each clip); Whisper tiny is faster in five of six A/B runs, 4 to
  7 % in the three with p < 0.01, in both orders; the form with a linear pool (B29b) gave
  0.924 and 0.932 with rounds inside 4 %; Redux is level in the one run that counts;
  Moonshine tiny is level in both orders; all memory and text guards pass. What does not
  hold: no Whisper run of B30 has rounds inside 20 % (Whisper uses all 16 cores and another
  session builds in bursts), so the size of the gain is "about 5 %", not a number with a
  tight interval.
- Not run: models larger than tiny (their buffers pass 256 MB sooner: Whisper large has
  1,500 x 5,120 values, 30 MB, in one buffer), and the GPU build.
- Left in the stage: about 5 fills for each Whisper clip and 2.6 for each Redux clip (222 ms
  in 200 clips, 1.1 ms for each clip): the first use of each large size after the trim at
  the end of the call before. A pool that keeps more between calls removes them and costs
  idle memory: the owner's trade.

### Journeys, the start build (V11, Trit 0.11.0) against the head (B30, commit 3c9826f)

| Journey | V11 | B30 | Ratio | Run |
|---|---:|---:|---:|---|
| J3 Moonshine tiny, a clip | 28.1 ms (rounds 26.5-28.2) | 22.6 ms (22.1-23.6) | per-clip 0.821, p = 6.4e-22; round time 0.828 | 4 x 200 `clean`, counts (spread 6 %) |
| J3 CPU time of a round | 63.0 s | 49.0 s | 0.777 | the same run |
| J1 Whisper tiny, a clip | 53.1 ms (50.5-60.1) | 50.7 ms (44.6-67.7) | per-clip 0.937, p = 2e-05 | 4 x 200, does not count (spread 52 %); the two rounds before the other load: 54.6 to 47.7 and 50.5 to 44.6 ms (0.87, 0.88) |
| J1 CPU time of a round | 196.0 s | 177.8 s | 0.907 | the same run |
| J4 Redux, a clip | 31.7 ms | 32.2 ms | 0.995 (SI-021), then 0.998 (SI-030) | no change; errors 81 and 172 |
| J4 CPU time of a Redux round | 138.5 s | 129.9 s | 0.938 | SI-021, quiet |
| J6 Redux, the load | 149.4 ms | 109.7 ms | 0.734 | SI-023 |
| J13 one cold `trit transcribe` | 180 ms | 146 ms | 0.812 | SI-023 |
| J13 48 kHz samples | "" with no error | the right text | | D-001 |
| Peak working set, Whisper tiny | 278 MB | 217 MB | 0.78 | SI-030, `idle_mem.py` |

0 texts differ between V11 and B30 on the 200 `clean` clips of Moonshine tiny and Whisper tiny.

Kept in part 2: SI-025, SI-026, SI-027, SI-028, SI-030 (with SI-029). Not kept as built:
the two first forms of SI-029 (they became SI-030).

### Next (after part 2)

- Valid runs on a quiet computer for what this session could only bound: Whisper tiny with
  SI-027 and SI-030, and J10 with `domain.py`.
- The softmax of the FastConformer with 8 rows side by side (the helper of SI-027), on J14.
- The fills that are left: the first use of each large buffer after the trim at the end of a
  call (Redux 1.1 ms for each clip, Whisper tiny about 1 ms). Keep the pool for some
  milliseconds after a call, or raise the idle limit: a memory trade for the owner.
- `HeadMajor::new` with 1,500 keys: 400 ms in 200 Whisper tiny clips after SI-030. A copy in
  blocks of 16 keys writes whole cache lines.
- The token table of Whisper (40 MB for each step, bound by memory with 16 threads): fewer
  threads for this one product, or an int8 table (a WER decision).
- Whisper tiny with 8 threads on the CCD with the large L3 against 16 threads: one
  `ab.py --env-b TRIT_THREADS=8` run on a quiet computer says if the spread of the small
  Whisper models is right.

## Session 2026-11-12 (root causes and counts: a profile build, allocations, the beam scores)

The owner asked for the work to go on with two more rules: get the foundations right first,
and correct a fault where it starts. Other sessions used up to 26 cores during this part, so
each claim here rests on a count or on a stage timer in one process, not on wall time.

### Scaffold: a profile build in the repository (`--features profile`, `src/prof.rs`)

- Why first: P-10 to P-13 each used a patch script that had to be written again when the
  code changed. Each later step of this work needs stage times and counts.
- What: `prof::span(Stage)` and `prof::count`, empty in a normal build. With the feature,
  `trit transcribe` prints on stderr one line for each call (ms, allocations, bytes, team
  jobs, team moves) and a table: wall time of the main stages, thread time of the attention
  stages, the count of jobs and moves, and the allocations of the process by size (the CLI
  wraps its allocator).
- Cost in a normal build: none. `trit_ffi.dll` has 13,929,472 bytes with and without it.

### P-14 census (the profile build, 200 `clean` clips, counts for each call)

| | Redux | Whisper tiny | Moonshine tiny |
|---|---:|---:|---:|
| Heap allocations, median | 517 | 2,236 | 1,356 |
| Allocated bytes, median | 11.7 MB | 45.2 MB | 19.6 MB |
| Team jobs, median | 802 | 1,267 | 1,812 |

- Redux: 384 of the 517 allocations were the scale and sum vectors of `Quantized::grouped`,
  two for each ternary product. Its bytes are large buffers: about 12 allocations of 128 KB
  to 32 MB for each call (the first use of each pool buffer after the trim at the end of the
  call before, the mel features, the CLI's file).
- Whisper tiny and Moonshine tiny: about 340 and 280 allocations of 8 to 131 KB for each
  call, 12 and 11 MB: the key and value history of a beam, copied when the beam splits.
- Team moves on a quiet computer: 16 in the first 80 Redux calls, about one for each 250 ms,
  and none after another session's build began to load both domains. So the team does move
  because of its own work (the finding of 2026-11-05 still holds after SI-021). What a move
  costs a single call is still not measured: no quiet period was long enough.

### Root causes named, with what was done

- "A new buffer filled with zeros at each call" has one cause: the pool goes back to 16 MB at
  the end of each call, so "the call ended" stands for "the program is idle". The signal for
  idle is `release_memory`, which clears the pool. To keep the buffers of the last call
  until then would remove the fills that are left (Redux 0.8 ms for each call) and would
  change the memory that the reference promises (16 MB). Not changed: the owner chose 16 MB
  on 2026-10-22 with numbers.
- "The team moves away from its own work": `steer` reads the busy time of each processor,
  and that holds the team's own time. The change of 2026-11-05 that took the process's own
  time out gave 0 moves and was rejected on a batch mean. The right test is a single call
  after an idle time (J10) on a quiet computer.

### Rejected with a measurement: one shared key and value history for all beams

- Guess from the census: a split copies 8 to 12 vectors of up to 131 KB, 12 MB for each call,
  so a history that beams share (rows in one arena, a list of row numbers for each beam)
  saves 2 % (Whisper tiny) to 5 % (Moonshine tiny).
- Measured with a span on the copy (`Stage::BeamClone`): 63.5 ms of 10,508 ms (0.6 %) for
  Whisper tiny, 54.7 ms of 6,144 ms (0.9 %) for Moonshine tiny. A copy of 100 KB from the L2
  cache is fast. Not built: the gain is under 1 % for a change of both decoders.

### SI-031 the quantizer keeps its scale and sum vectors

- Journey: the allocations of a call (a count: the same on a busy computer).
- Hypothesis: `Quantized::grouped` makes two zeroed vectors for each product. The thread
  already keeps the byte buffer between products; it can keep these two the same way. The
  quantizer writes each scale and sum, so no value changes. Expected: Redux 517 to about 130
  allocations for each call, Whisper tiny 2,236 to about 830; time about 0.3 %, too small to
  show.
- Result (the profile build before and after, 200 clips each): Redux 517 to 130 allocations
  (107,900 to 31,098 in total), 11.66 to 10.14 MB; Whisper tiny 2,236 to 1,047 (505,899 to
  223,957), 45.2 to 43.8 MB; Moonshine tiny 1,356 and 1,356 (no int8 layer). 0 of 600 texts
  differ.
- Decision: KEEP as a cleanup proven by count. No time claim.

### SI-032 beam scores: the maximum of the logits in 16 lanes

- Journey: J1 and J3, the stage "beam search: score job" (759 ms of 10,508 ms for Whisper
  tiny, 7.2 %; 411 ms of 6,144 ms for Moonshine tiny, 6.7 %).
- Profile: one task for each beam makes three scalar passes over its logits (51,864 or
  32,768): the maximum (`fold` with `f32::max`), the sum of the exponentials, and the top
  tokens. The maximum and the sum are chains, as in SI-027, but here a task has one row.
- Hypothesis: a maximum does not depend on the order of its values, so 16 lanes give the
  value of the fold (a zero of the other sign changes nothing after `exp`). The sum must keep
  its order and stays. Expected: the score job about 0.8 of its time, 1.5 % of a clip.
- Test: 0 texts differ; the stage time in the profile build before and after.
- Result (profile builds before and after, two pairs in turns, 200 clips, 2 cores of other
  load): score job of Whisper tiny 822 to 676 ms and 645 to 600 ms (0.82 and 0.93); Moonshine
  tiny 398 to 390 ms and 402 to 394 ms (0.98). 0 texts differ.
- Decision: REVERT. That is 0.5 to 1.4 % of a Whisper tiny clip and 0.1 % of a Moonshine tiny
  clip, under the 2 % of the contract, and the forecast (0.8 of the stage for both) did not
  hold for Moonshine. The maximum is not what limits the job: the sum of the exponentials
  (a chain of 3 cycles for each of 51,864 values, about 31 us) and `exp` are, and the sum
  must keep its order.

### Gates of the head (B32: the profile scaffold and SI-031)

- `ab.py`, B30 against B32: Redux 0 of 400 texts differ (81 and 172), Whisper tiny 0 of 200
  (231), Moonshine tiny 0 of 200 (133). Per-clip ratios 0.968 and 1.011 with B32 as the
  second side: no time claim.
- 4 threads x 20 calls on one engine: 0 wrong texts (Redux, Whisper tiny). Private memory
  after `release_memory`: Redux 489 MB (B30: 487), Whisper tiny 225 and 221 MB (B30: 217): the
  kept scale and sum vectors of each thread stay, inside the 2 % guard at the second reading.
- fmt; clippy `-D warnings --release` for the workspace and for `-p trit --features profile`;
  `trit skill --check`; `bench/paths.py` (Redux the same text on every path, Whisper tiny
  with its known scalar text).

### P-15 the cause of two levels of call time (quiet computer, 2026-11-12 07:35, 0.2 to 1 core of other load)

`oploop/results/s1111/domain.py B32.dll 3`: Redux, one 5.7 s clip, 60 calls with no pause and
15 after each idle time, 3 processes for each case. The process is free (the team can move
between the two L3 domains), or its affinity mask holds one domain (the team cannot move).

| Case | p10 | p50 | p90 | max (no pause) |
|---|---:|---:|---:|---:|
| Free | 30.9 | 33.0 | 37.8 | 42.7 |
| First domain only | 30.5 | 32.4 | 36.8 | 46.5 |
| Second domain only | 29.4 | 34.6 | 54.4 | 63.9 |

The pooled numbers hide the pattern, which is in the order of the calls of one process:

- Free: `31 31 31 32 31 31 | 39 39 38 38 38 39 | 32 31 32 31 32 32 32 | 40 39 39 39 | 33 33 35
  31 31 34 32 31 32 | 43 39 39 39 | 33 ...`. Two levels, 31 to 32 ms and 38 to 39 ms, in
  blocks of 4 to 9 calls: about one change for each 200 to 250 ms, the window of `steer`.
- One domain: `34 34 34 34 34 34 35 34 34 33 34 ...` for all 60 calls (33 to 35 ms).

So on a quiet computer the moves of the team make about 4 of each 10 calls 25 % slower. P-14
counted the moves (16 in 80 calls). The cause is in `Team::steer` (`src/cpu/team.rs`): the
busy time of a processor holds the team's own work, so the team's domain always looks half
busy next to an idle one, and the gap of 0.25 is passed after each window. The slow block
comes after a move (the cores of the other domain slept), and lasts until the next move.

### SI-033 the team does not move away from its own work

- Journey: J9 (one clip many times: the spread) and J10. J4 as the guard for the mean.
- Hypothesis: `steer` takes the CPU time of this process in the window off the busy time of
  the team's domain before it compares the domains. On a quiet computer the gap is then
  near zero and the team stays; a load of other programs on its domain still gives a gap,
  and the team still moves. Expected: the order of calls of a free process is flat like the
  one-domain case; p90 / p10 of 60 calls from about 1.22 to about 1.08; moves on a quiet
  computer 0; with 8 busy threads of another process on the team's domain, the team moves in
  its first second as today.
- History: the change of 2026-11-05 did this with `GetProcessTimes`, gave 0 moves, and was
  rejected because a batch of 200 clips took 0.9 % more. That test took the mean of a batch.
  The fault is in single calls, and P-15 is the test that shows it.
- Risk: the process time holds host threads that are not on the team's domain (a UI thread
  that works hard). The team then sees its domain as quieter than it is and can stay where
  it would move today. It never makes a move more likely.
- Test: the same tasks: 0 texts differ. `domain.py` free against one domain; the profile
  build counts the moves, quiet and with a load on the domain.
- First form (B33: the process's own time out of the count). Quiet computer, in turns:
  - `moves.py B32 B33`, 80 calls with no pause, 3 processes each: p90 / p10 of each process
    1.23, 1.19, 1.23 before and 1.03, 1.04, 1.04 after; max 36.9 to 38.6 ms before, 32.6 to
    36.5 after. The order of calls of B33 is flat at 30 to 32 ms. The median goes from 30.5 to
    31.1 ms: the fast phase of B32 was 29 ms.
  - `foreign.py` with the profile builds, 200 calls: no other load: 32 moves before, 0 after
    (6.09 to 5.34 ms for each second of audio). 8 busy threads of another process on the
    first domain: 1 move in call 2 with each build.
  - `ab.py`, Redux, 400 clips, 3 rounds, both orders, rounds inside 4 %: per-clip 0.904
    (p = 2.5e-48) and 0.891 (p = 7.4e-56); time of a round 0.934 and 0.915; CPU time 0.930
    and 0.915. 0 of 400 texts differ, errors 81 and 172.
- What B33 showed next (`levels.py`, 6 processes for each case, 50 calls): Moonshine tiny
  takes 17.7 to 17.9 ms on the first domain (96 MB of L3) and 24.3 to 24.6 ms on the second
  (32 MB): 37 % more. Redux takes 30.4 to 30.9 and 29.4 to 30.2 ms. So the two domains are
  not equal for a model that fits one cache and not the other, and a team that left for
  another program's load and stays away keeps a small model 37 % slower. In the Moonshine
  A/B of B33 some processes ran at 21 to 24 ms and some at 29 to 31 ms for this reason.
- Second form (B34, the candidate): a team that is not on its first domain goes back when
  that domain is at most 5 points busier than the one it is on (`RETURN_AT_BUSY_GAP`).
  The profile build now shows what `steer` sees (the load on each domain and where the team
  is). A run with 8 busy threads on the first domain for 3 s: the team leaves in call 2
  (load 50 %), stays while the load is there, and came back in call 134, after another
  session's 11 to 20 % on that domain went away.
- Result of B34, quiet computer (0.1 to 0.7 cores of other load before each run):

  | Model | Order | Per-clip ratio of B34 | Paired p | Time of a round | CPU time | Spread of rounds |
  |---|---|---:|---:|---:|---:|---:|
  | Moonshine tiny | B32 first | 0.889 | 7.8e-17 | 0.855 | 0.849 | 5 % |
  | Moonshine tiny | B34 first | 0.909 | 5.3e-14 | 0.869 | 0.864 | 9 % |
  | Redux, 400 clips | B32 first | 0.964 | 2.2e-20 | 0.969 | 0.972 | 6 % |
  | Redux, 400 clips | B34 first | 1.011 | 0.012 | 1.018 | 1.012 | 5 % |
  | Whisper tiny (guard: its team has no domain) | B32 first | 1.008 | 0.47 | | | |

  `moves.py B32 B34`: p90 / p10 of each process 1.18, 1.12, 1.19 before and 1.10, 1.05, 1.04
  after; p90 34.7, 32.6, 34.9 ms before and 33.1, 31.6, 31.2 ms after.
- Decision: KEEP. Moonshine tiny clears the keep rule (two orders, p < 0.01, 9 to 11 %,
  rounds inside 10 %). Redux: 0 moves is certain; its batch gain is 10 % in the pair where
  the old build moved most and 0 to 4 % in the second pair, because the old build moves
  less when another session loads the second domain a little. The call times of one
  process are steadier with each form.
- Gates: 0 texts differ in each run (Redux 81 and 172, Moonshine tiny 133, Whisper tiny
  231). fmt; clippy `-D warnings --release` for the workspace and for
  `-p trit --features profile`; `trit skill --check`; `bench/paths.py` with B34 (Moonshine
  tiny and Redux: the same text on every path); 4 threads x 20 calls with 0 wrong texts;
  private memory after `release_memory` 488 MB (Redux) and 143 MB (Moonshine tiny), as before.
- Limits: Windows only (`cpu_times` has no source on Linux and macOS, so a team there never
  moved and does not now). One CPU (7950X3D: two domains of 8 cores, 96 and 32 MB). A host
  that burns CPU on its own threads makes the team's domain look quieter than it is.
- Left open: with 1 to 3 busy threads of another program on the first domain (6 to 19 %),
  the team stays (below the 25 points to leave) and shares cores with them; and it returns
  only when the first domain is nearly idle. The right limits depend on the model: Redux
  loses nothing on the second domain, Moonshine tiny loses 37 %. A model that says if its
  weights fit the smaller cache could choose; not built.
- Why the test of 2026-11-05 missed this: it compared batch means, at a time when the
  workers still spun after each call, and it had no test of the order of single calls.

### Journeys, the start build (V11, Trit 0.11.0) against the head (B34, commit 3c61d1a), quiet computer

2026-11-12, 0.1 to 0.4 cores of other load before each run, `ab.py`, V11 first. Each run
counts: the round medians of each side are inside 5 %.

| Journey | V11 | B34 | Per-clip ratio | Paired p | Time of a round | CPU time of a round |
|---|---:|---:|---:|---:|---:|---:|
| J3 Moonshine tiny, 3 x 200 | 27.0 ms (26.8-27.4) | 19.4 ms (19.2-20.1) | 0.694 | 1.4e-34 | 0.718 | 0.674 |
| J1 Whisper tiny, 4 x 200 | 51.6 ms (50.3-53.1) | 46.5 ms (44.8-47.0) | 0.895 | 1.5e-34 | 0.892 | 0.847 |
| J4 Redux, 3 x 400 | 31.2 ms (30.9-32.0) | 30.5 ms (29.9-30.6) | 0.982 | 1.3e-15 | 0.992 | 0.918 |

0 texts differ in each run; errors 133, 231, and 253 (81 and 172) on both sides. Peak working
set of the `ab.py` process: Whisper tiny 274 to 250 MB, Redux 647 to 635, Moonshine tiny 228
to 240.

### J15 long recordings through the CLI: time, CPU time, memory (`oploop/longrun.py`, new)

The owner asked for a test on long files, with the CPU time and the memory. 83 recordings,
160.8 minutes of audio, 26,503 words: `long-clean` and `long-other` (40 to 133 s) and
`very-long` (6, 16, and 30 minutes, joined from them by `longrun.py --make`). One process for
each run (`trit transcribe <folders> --format json`), V11 and B34 in turns, 3 runs each,
medians; quiet computer (0.9 to 1.3 cores of other load before each model). Memory and CPU
time come from Windows for the process that ended.

| | Redux V11 | Redux B34 | Moonshine tiny V11 | B34 | Whisper tiny V11 | B34 |
|---|---:|---:|---:|---:|---:|---:|
| Engine time, s | 80.4 | 60.1 (0.747) | 58.9 | 37.8 (0.641) | 59.3 | 43.6 (0.735) |
| Audio seconds for each engine second | 120 | 161 | 164 | 256 | 163 | 221 |
| CPU time, s | 642.7 | 477.3 (0.743) | 470.9 | 300.6 (0.638) | 946.7 | 694.8 (0.734) |
| CPU seconds for each hour of audio | 239.8 | 178.1 | 175.7 | 112.2 | 353.2 | 259.3 |
| Cores busy on average | 7.9 | 7.9 | 7.9 | 7.8 | 15.8 | 15.7 |
| Peak working set, MB | 848 | 979 (1.154) | 358 | 461 (1.289) | 406 | 374 (0.920) |
| Peak private memory, MB | 1,038 | 1,204 (1.161) | 449 | 502 (1.118) | 550 | 490 (0.891) |
| Word errors | 835 | 835 | 1,568 | 1,568 | 2,146 | 2,146 |
| Recordings with another text | | 0 of 83 | | 0 of 83 | | 0 of 83 |

- The gain on long recordings is larger than on short clips (Redux 0.75 against 0.98): a
  long window has larger buffers (more zero fill before SI-030) and runs longer (more moves
  before SI-033).
- Fault found: the peak memory of Redux and Moonshine tiny is 12 to 29 % above V11, outside
  the 10 % guard of the contract. The short clips did not show it. Whisper is lower, not
  higher.
- Cause: the windows of a long recording have many lengths (cuts at quiet points), so each
  window asks for buffers of its own sizes. A request takes the smallest pool buffer that is
  large enough, so a buffer of a shorter window is of no use to a longer one, and the pool
  fills to its 256 MB of a call. Whisper's windows always have 1,500 frames.

### SI-034 pool buffers in size steps

- Journey: J15, the peak memory of Redux and Moonshine tiny; the engine time is the guard.
- Hypothesis: a new buffer gets a capacity rounded up to a step of one eighth of its power
  of two (at most 12.5 % more). Windows of nearly the same length then ask for the same
  capacity, and the pool holds about one pass of buffers and not one pass for each window
  length. Expected: peak working set of Redux and Moonshine tiny within 5 % of V11, the
  engine time the same or lower (fewer new buffers), the same text.
- Test: 0 of 83 recordings with another text; `ab.py` guards on the short clips.
- Result of the steps alone (B35 against B34, 2 runs, the 83 recordings): Moonshine tiny
  peak working set 461 to 354 MB (V11: 358), peak private 502 to 446 MB (V11: 449), engine
  time 0.954. Redux 979 to 962 MB and 1,204 to 1,170 MB: not corrected.
- Why Redux stays high (`peak.py`, one 30-minute recording, each build once): 840 MB (V11),
  789 (B28), 967 (B30, the pool), 961 (B35), 845 (B35 with 64 MB in a call). The first layer
  of a 60 s window makes one buffer of 123 MB (3,000 x 40 x 256 values), and with 256 MB in a
  call it waits in the pool while the rest of the window runs.
- The limit of a call, Redux on `very-long` (52 minutes, 3 runs, against V11):

  | Limit in a call | Engine time | Peak working set | Peak private |
  |---|---:|---:|---:|
  | 64 MB | 0.943 | 1.131 | 1.079 |
  | 128 MB | 0.907 | 1.093 | 1.101 |
  | 256 MB | 0.953 (other load in this run) | 1.160 | 1.144 |

  The time does not follow the limit; the memory does. Whisper tiny with 64 MB against 256:
  engine time 0.994, peak private 476 and 499 MB (V11: 550).
- Final form (B36): 64 MB in a call, steps for buffers of 16 KB to 16 MB. J15, V11 against
  B36, 3 runs, quiet computer (0.4 to 1.5 cores of other load):

  | | Redux V11 | B36 | Moonshine tiny V11 | B36 | Whisper tiny V11 | B36 |
  |---|---:|---:|---:|---:|---:|---:|
  | Engine time, s | 65.0 | 61.6 (0.946) | 59.8 | 38.4 (0.642) | 50.3 | 38.3 (0.761) |
  | Audio seconds for each engine second | 148 | 157 | 161 | 251 | 192 | 252 |
  | CPU time, s | 517.7 | 489.7 (0.946) | 478.4 | 305.8 (0.639) | 804.9 | 609.9 (0.758) |
  | CPU seconds for each hour of audio | 193.1 | 182.7 | 178.5 | 114.1 | 300.3 | 227.6 |
  | Cores busy on average | 7.9 | 7.9 | 7.9 | 7.8 | 15.8 | 15.7 |
  | Peak working set, MB | 830 | 901 (1.085) | 357 | 353 (0.989) | 408 | 380 (0.933) |
  | Peak private memory, MB | 1,031 | 1,134 (1.100) | 454 | 432 (0.951) | 552 | 496 (0.899) |
  | Word errors | 835 | 835 | 1,568 | 1,568 | 2,146 | 2,146 |
  | Recordings with another text | | 0 of 83 | | 0 of 83 | | 0 of 83 |

- Redux in the first J15 run took 80.4 s with V11 and 60.1 s with B34 (0.747); here V11 takes
  65.0 s. V11 moves between the domains, and how often depends on the other load of the
  moment, so its time changes from run to run. The head does not move and took 60.1, 61.6,
  57.5, and 58.2 s in four runs.
- Guards, B34 against B36 on the short clips, both orders: Whisper tiny 0.990 and 1.009;
  Redux 1.051 and 0.973 (the side that runs second is slower in both); Moonshine tiny 1.058,
  then 0.990 and 1.000 in two runs with rounds inside 2 %. 0 texts differ (Redux 81 and 172).
  Private memory after `release_memory` 491 MB (Redux) and 221 MB (Whisper tiny); 4 threads
  x 20 calls with 0 wrong texts; `bench/paths.py` the same text on every path; fmt, clippy.
- Decision: KEEP. Peak memory: Moonshine tiny and Whisper tiny below V11, Redux 8.5 % (working
  set) and 10.0 % (private) above it, at the limit of the 10 % guard. The reference now says
  64 MB while a call runs.

### Finding: the error counts move with the version of `whisper-normalizer`

- Each model gave 4 to 5 errors fewer on `clean` than the ledger: Redux 77 for 81, Moonshine
  tiny 129 for 133, Whisper tiny 226 for 231, on both sides of each run.
- Cause: the commands said `--with whisper-normalizer` with no version, and `uv` took the new
  1.0.1. The saved texts of Redux (`ab-021-redux.json`), counted again
  (`oploop/results/s1111/recount.py`): 77 errors with 1.0.1, 81 with 0.1.12 and with 0.0.10.
  So the texts did not change, and the floor of 81 holds. The model file is the same in both
  folders (sha256 78ec2573...).
- Change: `whisper-normalizer==0.1.12` in `AGENTS.md`, `bench/runtimes.py` (`BASE`),
  `bench/gguf.py`, `bench/parity.py`, `bench/tts.py`, `oploop/ab.py`, and `oploop/steady.py`.
  The error counts in the tables of this session before this entry came from 1.0.1.
- TDT has its own harness (`bench/accuracy.py` in the TDT repository). If it has no pin, its
  counts go down by 4 with no change of the engine, and the ratchet then hides 4 new errors.

## Session 2026-11-16 (the method of kernel-autoresearch on the CPU kernels: floors, then bounded ideas)

The owner asked to use https://github.com/gauravjain14/kernel-autoresearch-plugin (commit
64d53f3) on the CPU kernels. Its harness cannot run them: it times CUDA kernels (NVRTC, CUDA
graphs, `torch.cuda`, nsys and ncu). Its method does apply, and this session uses it inside the
rules of this ledger:

1. Model the score: what one millisecond of each product shape is worth in a clip.
2. Measure floors, not only times: the gap to the floor, shape by shape, is the backlog.
3. Bound each idea with the cheapest test before the build.
4. Keep each change that is proven, and stack them.

Other sessions used 17 to 23 cores during this part (Rust builds). `kernel_bench peak` gave
0.67 to 0.82 products for each cycle and core, where a quiet computer gives 1.0. So a claim
here rests on one thread with the least time of many rounds, on a count, or on two builds in
turns in one state of the computer.

### Scaffold: the products by shape in the profile build (`prof::product`, `prof::products`)

- `--features profile` now prints a table of the matrix products by kernel, shape, row count,
  and thread count: calls, time, the floor, and the time over the floor. The floor of a line
  is the time of its multiply-adds alone at the peak of this CPU (`vpdpbusd` and `vfmadd231ps`
  alone, measured in the same process at the end of the run) on the threads of the line. A
  product inside a task counts thread time on one thread; a product on the calling thread
  counts wall time on the team.
- A lock-free table of 4,096 slots keeps the lines. A normal build has no code for it.
- `kernel_bench nn2 <one|all> <n> <k> <m>...`: the broadcast-form product (`matmul_nn_into`),
  first set against second. `kernel_bench attention <one|all> <tq> <tk> <d> <heads> [layers]`:
  `layers::attention_with` and the head-major copy, with the keys and values of `layers`
  layers in turn, and a hash of the output.

### P-16 gap table (profile build `prof37.exe`, 200 `clean` clips, one run, busy computer)

The times are high (busy computer); the order of the lines and the ratios inside one line
are what counts. Full tables: `oploop/results/s1116/gap-<model>.txt`.

| Model | Line | Time | Share of the run | Of its floor |
|---|---|---:|---:|---:|
| Whisper tiny (12,626 ms) | Attention with a head-major copy, wall | 4,350 ms | 34 % | |
| | f32 broadcast 1500 x 64 and 64 x 1500, 65 to 128 rows (encoder), thread time | 25,758 ms | | 93 to 102 % |
| | f32 broadcast 1500 x 64, 5 rows (cross-attention scores of a step), thread time | 4,008 ms | | 27 % |
| | f32 broadcast 64 x 1500, 5 rows (its values), thread time | 2,058 ms | | 53 % |
| | f16 51865 x 384, 5 rows (token table), wall | 1,734 ms | 13.7 % | 34 % |
| | int8, up to 2,048 rows (encoder), wall | 1,690 ms | 13.4 % | 34 to 53 % |
| | int8, 5 rows (decoder), wall | 640 ms | 5.1 % | 6 to 13 % |
| Moonshine tiny (6,339 ms) | f16 32768 x 288, 5 rows (token table), wall | 798 ms | 12.6 % | 52 % |
| | f16, 5 rows (decoder layers), wall | 1,102 ms | 17.4 % | 24 to 47 % |
| | f16, 129 to 2,048 rows (encoder), wall | about 1,200 ms | 19 % | 60 to 71 % |
| | f32 broadcast 36 x tk (attention values), thread time | 2,124 ms (stage) | | 38 to 52 % |
| | f32 broadcast tk x 36 (attention scores), thread time | 1,494 ms (stage) | | 65 to 76 % |
| Redux (10,204 ms) | Ternary, 33 to 512 rows, wall | 6,654 ms | 65 % | 69 to 96 % |
| | f16 vector 2560 x 1280 and 8198 x 640 (decoder), wall | 723 ms | 7.1 % | 32 to 37 % |
| | f32 into (attention, dot form), thread time | about 1,100 ms | | 68 to 111 % |

What the table says:

- Whisper tiny, cross-attention of a decoder step (5 queries): the scores take 31.5 us of
  thread time for each head and the values 16.2 us, for the same count of multiply-adds
  (6 us at the peak) and the same bytes (384 KB of keys or values for each head). On one
  thread with the keys in L2, `kernel_bench nn2` gives 6.1 us for each. So a step waits on
  the keys and values (18.4 MB for the 4 layers, more than all L2 caches), and the scores
  wait twice as long as the values. The scores read 64 rows of the transposed keys side by
  side (64 streams, 6,000 bytes apart); the values read one stream.
- Moonshine, values of the attention: 53 % of the peak on one thread too (`nn2 36 x 1000`,
  125 rows: 0.044 T/s; `1000 x 36`: 0.075 T/s; the peak is 0.083). A head has 36 values: the
  tile runs 32 columns in two registers, then 4 columns in two registers again, where the
  second register is masked to nothing. 24 multiply-adds for each key and 6 rows, where
  13.5 are the work.
- The encoder products of Whisper (f32 broadcast, 125 rows) run at 94 % of the peak on one
  thread with the keys in L2 (0.078 T/s). No gain is there.
- The token tables and the one-row decoder products of Redux wait on memory (38 MB, 18 MB,
  16 MB for each step). A smaller table changes the logits: a WER decision (the ledger of
  2026-11-11 has this open).
- Ternary: the limit of 2026-11-10 holds (94 % of the peak on a quiet computer). The 69 to
  96 % here is the busy computer.

### SI-035 broadcast product: the columns that remain in one register, or in half of one

- Journey: J3 (Moonshine tiny: 36 values for each head). Moonshine base (52 for each head)
  is not on this computer. J1 as a guard (Whisper: 64 for each head, no columns remain).
- Profile (P-16): the values of the attention are 2,124 ms of thread time in 200 clips, 39 %
  of the attention thread time; the attention is 857 ms of 6,339 ms of wall time (13.5 %).
  `kernel_bench nn2 one 36 1000 125`: 0.1029 ms, 0.044 T/s (53 % of the peak).
- Hypothesis: `nn_avx512::block` in `src/cpu/fgemm.rs` runs the columns that remain after
  the strips of 32 in one 512-bit register (9 to 16 columns), in one 256-bit register (1 to
  8 columns), or in both (17 to 24). On Zen 4 a 256-bit multiply-add takes one of the two
  pipes and a 512-bit one takes both. For 36 columns and 6 rows: 12 wide and 6 half
  multiply-adds for each key, 16 cycles (the half ones wait 4 cycles on their own sums)
  where the tile now takes 24. Each output still adds its products in the order of the
  keys with fused steps: the same bits. Expected: `nn2 36 x 1000` at 125 rows from 0.103 ms
  to about 0.070 ms (0.68); the values stage of Moonshine tiny about 0.7 of its thread time;
  Moonshine tiny about 0.985 for each clip (under the 2 % of the contract, so the stage and
  the bench are the proof, and the entry makes no end-to-end claim without a quiet A/B).
- Not known: an Intel CPU with two 512-bit multiply-add units (a 256-bit step saves nothing
  there, and loses nothing).
- Test: `kernel_bench nn2` with 0 values with other bits against the second set at n of 36,
  52, 20, 8, 3, 64, and 1500; `ab.py` with 0 texts differ; `bench/paths.py`; Kokoro and
  MMS-TTS write the same bytes (their convolutions use this product).
- Result, the kernel (`kernel_bench nn2 one`, builds `kb37.exe` and `kb38.exe`, one thread,
  least time; 0 values with other bits against the second set in every shape, and the
  hashes of the second set are equal in both builds):

  | Shape (n x k, rows) | Before | After | Ratio |
  |---|---:|---:|---:|
  | 36 x 1000, 125 rows (Moonshine tiny values) | 0.1001 ms | 0.0663 ms | 0.66 |
  | 36 x 1000, 5 rows | 0.0040 ms | 0.0027 ms | 0.68 |
  | 52 x 1000, 125 rows (Moonshine base values) | 0.0999 ms | 0.0916 ms | 0.92 |
  | 48 x 300, 125 rows | 0.0297 ms | 0.0227 ms | 0.76 |
  | 24 x 300 and 20 x 300, 125 rows | 0.0151 and 0.0150 ms | 0.0126 and 0.0121 ms | 0.83 and 0.81 |
  | 8 x 300 and 3 x 300, 125 rows | 0.0150 ms | 0.0049 and 0.0048 ms | 0.33 |
  | 64 x 1500, 1500 x 64, 1000 x 36 (no columns remain, or 1 strip in 47) | | | 1.00 |

- Result, the stage (`prof37.exe` and `prof38.exe` in turns, 2 pairs, Moonshine tiny, 200
  `clean` clips): values of the attention, thread time, 2,108 to 1,468 ms and 2,020 to
  1,381 ms (0.70 and 0.68; the forecast was 0.7). Attention, wall: 843 to 722 ms and 758 to
  677 ms. 0 of 200 texts differ.
- Result, a clip (`ab.py`, B37 against B38, Moonshine tiny, 4 rounds): per-clip ratio 1.002,
  p = 0.99, rounds 18.8 to 21.1 ms, 2 to 8 cores of other load. The run in the other order
  does not count (rounds 19.9 to 49.4 ms). So no change of a clip is shown. The forecast of
  0.985 is inside the noise of this computer today.
- Guards: Whisper tiny 0 of 200 texts differ (231 errors), Redux 0 of 400 (81 and 172);
  their times do not count (another build started). `bench/paths.py` with B38, Moonshine
  tiny: the same text on every path. Kokoro and MMS-TTS: the same bytes for one sentence of
  10.6 s (times 693 to 907 ms and 707 to 931 ms; 375 to 462 ms and 397 to 449 ms: no change
  shown). fmt clean. Clippy `-D warnings --release`: clean but for two findings of the base
  commit that Rust 1.100 brings (`fgemm.rs:48` `needless_bool`, `audio/mel.rs:202`
  `needless_range_loop`); not changed here.
- Decision: KEEP as a correction of the kernel, with no claim for a clip. The tile did 24
  multiply-adds where 16 do the work, and the bench and the stage show the forecast. It
  does not pass the keep rule of the contract (2 % of a clip, two orders): the gain of a
  Moonshine tiny clip is about 1.5 % by the stage times. It is one commit, so the owner can
  take it out. Measure Moonshine tiny and Moonshine base again on a quiet computer.
- Not done: the AVX2 tile (6 x 16) runs the columns that remain one value at a time, with
  sums that are not fused (the finding of 2026-11-10); a tile for them changes the bits of
  that path. NEON was not read. The second set (`v2/nn.rs`) keeps its form: 36 x 1000 is
  now 1.47 times slower there than in the first set.

### SI-036 broadcast product with few rows: the weights as one stream

- Journey: J1 (Whisper tiny: the cross-attention scores of a decoder step, 5 queries against
  1,500 keys). J3 (Moonshine tiny, the same stage with fewer keys).
- Profile (P-16): 127,104 score products of 5 rows take 4,008 ms of thread time, 31.5 us
  each; the value products of the same step take 16.2 us; the multiply-adds are 6 us at the
  peak, and both kernels reach that on one thread with the weights in L2. 6 tasks run a
  step of a layer, so the 15 us between scores and values are about 320 ms of the 12,626 ms
  of wall time (2.5 %), on a busy computer.
- Cause (a guess, not measured): the tile takes 32 columns of each of the 64 key rows in
  turn, so it reads 64 streams that are 6,000 bytes apart, and a prefetcher does not follow
  a step that crosses a 4 KB page. The keys of a head (384 KB) are not in L2 at a step: the
  4 layers hold 18.4 MB of keys and values. The values are one stream.
- Hypothesis: for at most 6 rows and many columns, the product keeps the sums in the output
  buffer (5 x 1,500 values, 30 KB) and takes the weights row by row: one stream. Each output
  still adds its products in the order of the keys with fused steps: the same bits. More
  loads and stores for each multiply-add, so with the weights in L2 it can be slower; a
  block of columns (sums of a block in L1, shorter streams) is the middle form. Expected:
  the scores of a step near the values (16 us); `kernel_bench attention all 5 1500 384 6 4`
  from about 30 us for each layer to about 24 us; Whisper tiny about 0.975.
- Bound test first (the method of this session): a probe build takes the block size from
  `TRIT_NN_BLOCK` (0: the tile of today). Build the change only if the attention bench with
  5 queries and 4 layers gains 10 % or more at some block size, and `nn2 1500 x 64` with 5
  rows (weights in L2) loses less than that.
- Bound test of this form (probe build `kb-probe36.exe`, 0 values with other bits): with the
  weights in L2, 5 rows of 1500 x 64 take 6.4 us in the tile and 19.5 to 22.5 us with the
  sums in memory (blocks of 64, 256, 512, and all columns): a load and a store for each
  multiply-add cost 3.4 cycles, not 1. The attention bench with 5 queries and 4 layers: 31.3
  and 31.7 us for each layer in the tile, 46.5 to 52.0 us with the sums in memory. Decision:
  NOT BUILT. The probe is not in the repository.
- Second form, from the same cause: the tile stays, and the transposed keys go in strips of
  32 keys (`[strip][hd][32]`), so a tile reads one run of 8 KB and not 64 runs that are 6,000
  bytes apart. Bound test (a probe in `kernel_bench`, not kept: the scores of 6 heads and 4
  layers as jobs of the team, transposed keys against keys in strips, 400 rounds in turns,
  the same sums): with warm keys 18.97 and 19.62 us for each layer (1.02 to 1.03, the probe
  made 47 calls and copies for each head); after every thread read 40 MB that the product
  does not use (what the token table of a Whisper step does) 35.5 and 22.3 us, then 42.2 and
  29.4 us (0.62 and 0.69 at the median). Moonshine (keys of 6 layers: 6.9 MB, one L3 of
  96 MB): 1.02 to 1.06. So the cause holds where the keys are in no cache, and the gain is
  above the 10 % of the rule. Built.
- Change: `fgemm::matmul_nn_strips_into` and `nn_avx512::strips` (the tiles of SI-035 now
  take the distance between weight rows); `fgemm::nn_strips()` is true on the AVX-512 level
  of the first set; `layers::HeadMajor` keeps the keys in strips when it is true, and
  `attention_with` calls the product that fits. The other levels, the second set, and
  `attention_steps` (keys of a few tokens, in the buffer of the thread) keep `hd x tk`.
  `kernel_bench attention ... cold` reads 40 MB on every thread before each timed round.
- Invariant of the unsafe code: a head has `ceil(tk / 32) * hd * 32` values in `kt`; strip
  `s` starts at `s * hd * 32`; a tile of `c` columns loads and stores only its first `c`
  places (masked loads and stores; two registers only from 17 columns), so the places of
  the last strip that no key takes are never read.
- Result, the bench (`kb38c.exe`: this bench with the old layout; `kb39.exe`; in turns; the
  same output hash in every pair):

  | `kernel_bench attention` | Before | After |
  |---|---:|---:|
  | Whisper step, cold: `all 5 1500 384 6 4 cold`, 5th percentile, 2 pairs | 36.5 and 29.4 us | 29.5 and 23.9 us |
  | The same, median | 58.9 and 49.1 us | 39.4 and 32.4 us |
  | Whisper step, warm: `all 5 1500 384 6 4`, 5th percentile, 1 pair | 23.4 us | 27.1 us |
  | Whisper encoder: `all 1500 1500 384 6 4` | 2,353 us | 2,327 us |
  | Moonshine step, cold: `one 5 1000 288 8 6 cold` | 11.35 us | 11.07 us |
  | Moonshine encoder: `one 1000 1000 288 8 6` | 1,523 us | 1,532 us |
  | Head-major copy, Moonshine (1,000 keys) | 26.3 us | 18.8 us |
  | Head-major copy, Whisper (1,500 keys), least and median | 62 to 110 and 160 to 182 us | 77 to 173 and 174 to 209 us |

  `nn2` (the tiles after the change, one thread): 1500 x 64, 64 x 1500, 1000 x 36, and
  36 x 1000 at the times of SI-035, 0 values with other bits.
- Result, the stage (`prof38.exe` and `prof39.exe` in turns, Whisper tiny, 200 clips, 2
  pairs; the totals of the runs spread from 10.0 to 13.5 s, so the values of the same step
  are the control inside each run): the 127,104 score products of 5 rows take 4,448 and
  2,045 ms of thread time before (2.01 and 1.55 times the values) and 1,823 and 1,693 ms
  after (0.86 and 0.88 times the values).
- Result, a clip (`ab.py`, B38 against B39, 200 `clean` clips, 4 rounds, 0.2 to 2 cores of
  other load):

  | Model | Order | Per-clip ratio of B39 | Paired p | Time of a round | CPU time | Rounds |
  |---|---|---:|---:|---:|---:|---|
  | Whisper tiny | B38 first | 0.935 | 1.6e-22 | 0.943 | 0.951 | 46.7-54.9 and 44.7-50.5 ms |
  | Whisper tiny | B39 first | 0.962 | 1.8e-22 | 0.968 | 0.965 | 43.6-47.6 and 44.7-50.5 ms |
  | Whisper tiny | B38 first, under load | 0.924 | 9e-18 | 0.925 | 0.923 | does not count: rounds 48.2-78.7 ms; B39 is the faster side in each of the 4 rounds |
  | Moonshine tiny (guard), 3 rounds | B38 first | 1.012 | 0.031 | 1.002 | 1.024 | inside 7 % |
  | Moonshine tiny (guard), 3 rounds | B39 first | 0.972 | 0.00096 | 0.987 | 0.962 | inside 14 %; the side that runs second is slower in both |
  | Redux, `clean` and `other` (guard), 3 rounds | B38 first | 0.897 | | | | no time claim: Redux does not use this code, and the rounds of B38 spread by 22 %; 0 of 400 texts differ, 81 and 172 |

- Decision: KEEP. Whisper tiny passes the keep rule in both orders (0.935 and 0.962; the
  forecast was 0.975). 0 texts differ in every run, errors 231, 133, and 253 on both sides.
- Gates: `bench/paths.py` with B39: Moonshine tiny the same text on every path, Whisper tiny
  with its known scalar text (the same line with B38). `TRIT_KERNELS=v2`, B38 against B39,
  3 clips: the same text for Whisper tiny, Moonshine tiny, and Canary 1B v2 (Canary also
  with the first set). Kokoro and MMS-TTS: the same bytes. 4 threads x 20 calls on one
  engine: 0 wrong texts; private memory after `release_memory` 223 and 222 MB (Whisper
  tiny), 147 and 144 MB (Moonshine tiny); peak working set 223 and 218 MB, 198 and 198 MB.
  fmt; clippy with the two findings of the base commit allowed, for the workspace and for
  `--features profile`; `trit skill --check`.
- Not known: a Whisper model on a CPU with one L3 that holds the token table and the keys
  (the warm case: one bench pair gave 23.4 against 27.1 us, the A/B on this CPU gave a
  gain). Whisper base.en and larger are not on this computer. AVX2 and NEON keep `hd x tk`.

### SI-035 on a quiet computer (added after SI-036)

`ab.py`, Moonshine tiny, B37 against B38, 5 rounds, 0.2 cores of other load, rounds inside
16 %: per-clip ratio of B38 0.995 with B37 first (p = 0.24) and 0.985 with B38 first
(p = 0.0029). 0 texts differ. The forecast was 0.985. It stays a correction with no claim
for a clip.

### Next

- The token table of Whisper and Moonshine (13.7 % and 12.6 % of a run, 34 % and 52 % of
  their floors): it waits on memory, and after SI-036 it is the largest line that is not
  at its floor. An int8 table changes the logits (a WER decision of the owner).
- The copy of the values in `HeadMajor::new`: the product can take the values where they
  are, with the row distance of the layer (`matmul_nn` with a stride), so half of the copy
  and half of its memory go. About 1.5 % of a Whisper tiny clip at most (P-16: 407 ms).
- The first set against the second on 1500 x 64 with 125 rows: the second is 3 to 4 % faster
  in every run of `nn2` (0.957 to 0.971). Find the difference in the loop of `v2/nn.rs`; the
  encoder products of Whisper are the largest block of thread time.
- The tile of SI-035 for the second set and for AVX2 (with fused sums there: a bits change
  of that path, so with the error counts).
- Clippy of Rust 1.100: `fgemm.rs:48` and `audio/mel.rs:202` fail `-D warnings` in the base
  commit. CI uses the stable toolchain, so its lint step fails at the next push.

## Session 2026-11-16, part 2 (a quiet computer: the gap table again, and the passes after a product)

### P-17 gap table of Whisper tiny on a quiet computer (`prof39.exe`, 0.2 cores of other load)

`oploop/results/s1116/threads-16-1.txt`: 200 `clean` clips, 9,898 ms; the peak in the same
process: 5.01 GHz, 0.95 `vpdpbusd` and 0.94 `vfmadd` for each cycle and core.

| Line | Time | Share of the run | Of its floor |
|---|---:|---:|---:|
| Attention with a head-major copy, wall | 2,988 ms | 30.2 % | |
| f32 broadcast 1500 x 64 and 64 x 1500, 125 rows (encoder), thread time | 20,535 ms | | 86 and 93 % |
| f32 broadcast, 5 rows (cross-attention of a step): scores and values, thread time | 1,522 and 2,003 ms | | 53 and 40 % |
| int8, up to 2,048 rows (encoder), wall | 1,419 ms | 14.3 % | 29 to 44 % |
| f16 51865 x 384, 5 rows (token table), wall | 1,145 ms | 11.6 % | 38 % |
| Beam search: score job, wall | 707 ms | 7.1 % | |
| int8, 5 rows (decoder), wall | 581 ms | 5.9 % | 5 to 10 % |

- After SI-036 the scores of a step cost less than its values (1,522 against 2,003 ms).
- The token table takes 216 us for each step here (the 327 to 400 us of P-16 came from the
  busy computer). `kernel_bench f16 all|one 51865 384 5`, 3 pairs in turns: 0.168 to 0.185 ms
  with 16 threads, 0.224 to 0.273 ms with the 8 threads of the 96 MB domain.

### Rejected with a bound test: the token table on the 8 threads of the large L3 only

- The open idea of 2026-11-11: the table (38 MB) does not fit the 32 MB L3 of the second
  domain, so the 8 threads there read it from memory; the 8 threads of the 96 MB domain
  alone can be faster.
- Bound test (no build): the profile build with `TRIT_THREADS=8` against 16 threads, in
  turns, quiet: the table product takes 1,145 ms with 16 threads and 1,388 ms with 8 (216
  and 262 us for each step); the decoder steps take 3,619 and 3,583 ms; the run takes 9,898
  and 11,289 ms. So 8 threads do not make the table faster, and the encoder loses.
- Decision: NOT BUILT. This also answers the open item "Whisper tiny with 8 threads against
  16": 16 threads are right for Whisper tiny on this CPU (0.877 of the time of 8).

### Not clear, not built: attention blocks of fewer queries

- Guess: a block of 128 queries gives the 16-thread team 72 tasks for a Whisper encoder
  layer (4.5 for each thread), so the last round of tasks leaves threads idle.
- Probe (`TRIT_ATTENTION_ROWS` in a probe build, `kernel_bench attention all 1500 1500 384 6
  4`, 3 rounds in turns, quiet, the same hash): median for each layer 2,377, 2,318, 2,154 us
  at 128 queries; 2,134, 2,043, 2,130 us at 64; 2,192, 2,160, 2,247 us at 48; 2,024, 2,098,
  2,224 us at 32; 2,211, 2,181, 2,110 us at 24. No order that repeats; at most 8 % of the
  encoder attention, which is under 2 % of a clip. The probe is not in the repository.

### P-18 the passes after a product (`prof40.exe`: new stages `Bias`, `Gelu`, `Norm`, `Add`; quiet)

| Stage, wall | Whisper tiny (9,766 ms) | Moonshine tiny (5,317 ms) | Redux (8,816 ms) |
|---|---:|---:|---:|
| Bias and ReLU pass after a product | 674 ms (6.9 %) | 79 ms (1.5 %) | 13 ms |
| GELU pass | 299 ms (3.1 %) | 58 ms (1.1 %) | |
| Layer norm pass | 307 ms (3.1 %) | 102 ms (1.9 %) | 24 ms |
| Residual add pass | 173 ms (1.8 %) | 39 ms (0.7 %) | |

- A Whisper encoder layer has 1,500 rows, so its buffers are 2.3 to 9.2 MB (1,500 x 384 to
  1,500 x 1,536 values). The product writes a buffer, a second pass reads and writes it to
  add the bias, a third applies GELU, and the quantizer of the next product reads it again.
  Each pass moves the buffer through memory: about 0.16 ms for a bias pass, as much as the
  multiply-adds of the product at the peak (0.18 ms).
- These passes are not in the product lines of P-17. They explain a part of the int8
  products at 29 to 44 % of their floor: the quantizer reads a buffer that left the caches.

### SI-037 int8 product: the bias inside the tile (AVX-512 VNNI)

- Journey: J1 (Whisper tiny). Canary and the other int8 families get it. J3 and J4 as guards.
- Profile (P-18): the bias pass is 674 ms of 9,766 ms (6.9 %). About 4,200 of its 141,174
  calls are encoder products (0.16 ms each); the decoder calls have 5 rows and run inline.
- Hypothesis: `Int8::vnni_tile` adds the 16 bias values of its block to each sum before it
  stores the sum, and `Dense::forward_then` then skips the pass. A value is the same sum
  with the same one addition of the bias: the same bits. Each output is written once, so
  the pass and its memory traffic go. Expected: the bias stage of Whisper tiny from 674 ms
  to under 100 ms (the float products and the other paths keep the pass); Whisper tiny
  about 0.94 for each clip.
- Test: 0 texts differ (`ab.py`, Whisper tiny; Canary on 3 clips); `bench/paths.py`;
  `TRIT_KERNELS=v2` keeps the pass and the same text.
- Change: `Int8::forward_biased` and `Int8::adds_bias` (`src/cpu/int8.rs`); `vnni_tile` adds
  the bias of its block before the store; `Dense::forward_then` gives the bias to the
  product when `adds_bias()` and keeps its pass for ReLU, for the float and Q8 products,
  and for the other int8 paths (256-bit VNNI, AVX2, NEON, scalar, the second set). With no
  bias the tile adds nothing (a bias of zero would turn a sum of -0.0 into +0.0).
- Result, the stage (`prof40.exe` and `prof41.exe` in turns, 2 pairs, Whisper tiny, 200
  clips, 3 to 11 cores of other load): the bias pass 757.5 to 21.6 ms and 708.9 to 20.5 ms
  (141,174 calls to 201: the float convolution keeps it); the int8 products with their
  quantizer 2,819 to 2,678 ms and 2,494 to 2,271 ms. 0 of 200 texts differ.
- Result, a clip (`ab.py`, B39 against B41, Whisper tiny, 200 `clean` clips, 4 rounds, 0.1
  to 5 cores of other load, rounds inside 13 %):

  | Order | Per-clip ratio of B41 | Paired p | Time of a round | CPU time | Rounds |
  |---|---:|---:|---:|---:|---|
  | B39 first | 0.912 | 1.6e-34 | 0.913 | 0.908 | 44.0-49.9 and 40.5-43.8 ms |
  | B41 first | 0.916 | 1.6e-31 | 0.923 | 0.932 | 40.9-45.3 and 45.7-47.7 ms |
  | B39 first, under load | 0.888 | 4e-33 | 0.887 | 0.884 | does not count: rounds 44.3-57.8 ms |
  | B41 first, under load | 1.045 | 5.7e-06 | | | does not count: rounds 44.5-65.3 ms |

- Guards (B39 first, 3 rounds, quiet): Redux `clean` and `other` 0.989, 0 of 400 texts
  differ, errors 81 and 172; Moonshine tiny 0.963 in one order (it has no int8 layer: no
  claim), 0 of 200 texts differ, 133 errors.
- Decision: KEEP. Whisper tiny 0.912 and 0.916 (the forecast was 0.94): the pass, and a
  quantizer and a product that find their buffers in a cache more often.
- Gates: 0 texts differ in every run (231 errors). `bench/paths.py` with B41: Whisper tiny
  with its known scalar text, the other paths the same text. B39 against B41 on 3 clips,
  first and second kernel set: the same text for Whisper tiny, Canary 1B v2, Moonshine
  tiny, and Redux. 4 threads x 20 calls: 0 wrong texts; private memory after
  `release_memory` 222 and 226 MB (inside the 2 % guard). fmt; clippy as before.
- Not done: the 256-bit VNNI, AVX2, and NEON tiles, the second set, the ternary product
  (Redux: 13 ms of bias pass in 8,816 ms), and the float product (Moonshine tiny: 79 ms in
  5,317 ms).

### Next (after part 2)

- GELU inside the tile of the product before it (Whisper tiny: 299 ms of 9,766 ms, 3.1 %;
  the arithmetic of GELU stays, the pass over 9.2 MB goes). The vector GELU gives each
  lane the value of the pass, so the bits can stay; rows of 1,536 values have no tail.
- The layer norm with its residual add in one pass (`Norm::residual` exists; the audio
  encoder calls `add_into` and then `Norm::apply`): 173 ms of add passes in Whisper tiny.
- The first product of the feed-forward block can write int8 values for the second one
  (no 9.2 MB buffer of f32 at all). It needs tasks of 128 outputs (a quantizer group).
- The token table (11.6 % of Whisper tiny, 38 % of its floor) and the cross-attention
  values of a step (40 % of their floor) wait on memory. A smaller table changes the
  logits: a WER decision of the owner.
- This list replaces the "Next" of part 1. Two items there were wrong: the copy of the
  values in `HeadMajor::new` is already one run of bytes for each head (the transposed keys
  were the slow part), and the token table is not faster on 8 threads.

### SI-038 int8 product: the exact GELU inside the tile (AVX-512 VNNI)

- Journey: J1 (Whisper tiny: `fc1` of each encoder and decoder layer). The models that
  share the audio encoder (Voxtral, MOSS) get the encoder part.
- Profile (P-18, and `prof41.exe` after SI-037): the GELU pass is 299 to 323 ms of a run of
  about 9,000 ms (3.3 %): 800 encoder passes over 9.2 MB (about 0.27 ms each, where the
  arithmetic of GELU on 2.3 million values is about 0.06 ms on 16 threads) and 21,184
  decoder passes of 5 rows as jobs of 5 tasks (about 4 us each).
- Hypothesis: `Int8::vnni_tile` applies the vector GELU of `activation.rs` to each sum
  (after the bias) before the store, and `Dense::forward_gelu` skips the pass. The pass
  gives each value `compute(v, Gelu)` in a lane of a 512-bit register, with a masked
  register for a tail, so a value does not depend on the lanes next to it: the same bits.
  Expected: the GELU stage near 0; the int8 products about 60 ms more (the arithmetic
  moves there); Whisper tiny about 0.975 for each clip.
- Only for the exact form (config `gelu`) on the AVX-512 level. The tanh form (GGUF files of
  whisper.cpp) and the other paths keep the pass.
- Test: 0 texts differ (`ab.py`); `bench/paths.py`; the second set keeps the pass and the
  same text; Canary on 3 clips.
- Result of the first form (the vector GELU on the sums in the registers of the tile;
  `prof41.exe` and `prof42.exe` in turns, 2 pairs, quiet): the GELU pass 288 to 48 ms and
  289 to 50 ms (the convolutions of the stem keep it); the int8 products 2,090 to 2,306 ms
  and 2,060 to 2,485 ms. `ab.py`, B41 against B42, 4 rounds, quiet, rounds inside 12 %:
  per-clip ratio of B42 1.035 (B41 first, p = 3.5e-16) and 1.010 (B42 first, p = 1.5e-05).
  0 texts differ. Slower.
- Second form (the tile calls `activation::gelu` on the 32 values of a frame that it just
  stored, through a function that is not inlined, so the loop of the product keeps its
  registers; B43): per-clip ratio 1.000 (B41 first, p = 0.56) and 1.007 (B43 first,
  p = 1e-05), rounds inside 8 %. 0 texts differ. No gain.
- Why (a probe in `kernel_bench`, not kept: each activation on 1,536 values in L1, one
  thread, 5.24 GHz): GELU takes 56 cycles for each 16 values, `exp` 19, SiLU 24, tanh 27.
  So the GELU of a Whisper encoder layer (2.3 million values) is 8.1 million cycles, 0.1 ms
  on 16 threads: the pass was bound by its arithmetic and not by memory, and the forecast
  (0.06 ms of arithmetic in a pass of 0.27 ms) was wrong. The first form also made each
  int8 product slower: the tile then holds the code and the constants of GELU.
- Decision: REVERT both forms. `Int8::forward_biased` stays as SI-037 left it.
- For a later idea: a faster GELU needs other operations for each value (a division, a
  chain of 10 fused steps, and `exp` now), and that changes the bits: with the error counts.

### Rejected by the ledger: the layer norms of 5 rows on the calling thread

P-18 shows 75,883 layer norm passes in Whisper tiny (307 ms) and 113,877 in Moonshine tiny
(102 ms); most have 5 rows and are a job of 5 tasks. SI-014 (2026-11-09) ran them on the
calling thread: Whisper tiny 0.998, Moonshine tiny 1.055. Not built again. The sums of
`moments` already run in 32 lanes.

### Journeys, the start of this session (B37, commit 9b90d1d) against the head (B41, commit ee100d9)

`ab.py`, 200 `clean` clips, 4 rounds, 0.02 to 0.2 cores of other load, rounds inside 7 %.

| Journey | B37 | B41 | Per-clip ratio, B37 first | B41 first | Paired p | CPU time of a round |
|---|---:|---:|---:|---:|---:|---:|
| J1 Whisper tiny, a clip | 43.3 ms (42.4-44.6) | 38.8 ms (38.1-41.0) | 0.897 | 0.889 | 1.5e-34 and 1.4e-34 | 0.896 and 0.891 |
| J3 Moonshine tiny, a clip | 18.7 ms (18.3-19.1) | 18.1 ms (17.9-19.1) | 0.986 | 0.985 | 4.6e-21 and 9.4e-21 | 0.983 and 0.982 |
| J4 Redux, `clean` and `other` (B39 against B41, 3 rounds) | 32.3 ms | 32.1 ms | 0.989 | | no change claimed | 0.998 |

- 0 texts differ in every run; errors 231, 133, and 253 (81 and 172) on both sides.
- Moonshine tiny gets its 1.5 % from SI-035 alone (it has no int8 layer, and its keys stay
  in the L3): both orders now show the forecast of that entry. It stays under the 2 % of
  the contract.
- Kept in this session: SI-035, SI-036, SI-037. Not built after a bound test: the sums in
  memory (SI-036, first form), the token table on 8 threads, attention blocks of fewer
  queries. Reverted after an A/B: SI-038 (two forms).

### Next (after SI-038; this replaces the list above)

- The token table (11.6 % of Whisper tiny before SI-037, 38 % of its floor) and the
  cross-attention values of a step (40 % of their floor) wait on memory. A smaller table
  or f16 values change the logits: a WER decision of the owner.
- The bias inside the tile for the other int8 paths (256-bit VNNI, AVX2, NEON) and for the
  second set: the same change, for CPUs that this computer cannot time (`TRIT_ISA` gives
  the text, not the speed of such a CPU).
- The first product of a feed-forward block can write int8 values for the second (no
  buffer of 9.2 MB of f32): tasks of 128 outputs, and GELU before the quantizer. The bound
  first: the quantizer stage of the encoder products in the profile build.
- Whisper base.en, Moonshine base, and larger models are not on this computer: SI-035
  (52 values for each head) and SI-036 are not measured on them.
- Clippy of Rust 1.100: `fgemm.rs:48` and `audio/mel.rs:202` fail `-D warnings` in the base
  commit. CI uses the stable toolchain, so its lint step fails at the next push.

## Session 2026-11-17 (the passes of a softmax and of a beam score: the ordered sum is a chain)

Branch `oploop`, head `88174e8`. Baseline builds: `oploop/baseline/B41.dll` and `prof41.exe`
(the head code), `kb44.exe` (the head with the two new bench modes).

### P-19 what is not a matrix product (`prof41.exe`, Whisper tiny, 200 `clean` clips, 9,286 ms, quiet)

`oploop/results/s1116/si038-prof41-2.txt`. The products of the encoder attention run at 79
to 84 % of their floor, so the next lines are the ones with no product in them:

| Line | Time | Share of the run |
|---|---:|---:|
| Beam search: score job, wall (5,296 steps, 140 us each) | 744 ms | 8.0 % |
| Attention: softmax, thread time (7.2 million encoder rows and 0.6 million decoder rows of 1,500 values) | 7,499 ms | about 5 % as wall |

- New bench modes (`kernel_bench softmax <one|all> <rows> <width> [tasks]` and `beam
  <one|all> <vocabulary> [beams]`), on `kb44.exe`, quiet, 5.11 GHz:

  | Case | Time | Cycles |
  |---|---:|---:|
  | Softmax, 128 rows x 1,500 (an encoder task), 1 and 16 tasks | 655 and 672 ns for each row | 3,400 for each row, 36 for each 16 values |
  | Softmax, 5 rows x 1,500 (the cross-attention of a step) | 1,290 ns for each row | 6,600 for each row |
  | Beam scores, 5 beams x 51,865 (Whisper) | 84 us for each step | |
  | Beam scores, 1 beam x 51,865 | 75 us | 383,000: 118 for each 16 values |
  | Beam scores, 5 beams x 32,768 (Moonshine) | 54 us | |

- The floor of both is `exp`: 19 cycles for each 16 values (the probe of SI-038). So the
  softmax of an encoder task is at 53 % of its floor, the softmax of a decoder step at 27 %,
  and a beam score at 16 %.
- Cause: each makes its passes one after the other. The softmax of 8 rows: the maximum (8
  scalar chains), the subtraction, `exp`, the sum (8 scalar chains), the scale; each pass
  reads the 48 KB of the 8 rows again. A beam score: the maximum (one scalar chain over
  51,865 values), a copy with the subtraction to a buffer of 207 KB, `exp`, the sum (one
  chain: 3 cycles for each value, 31 us, with the CPU idle around it), the top tokens (a
  scalar pass).
- What the same-bits rule allows: a maximum does not depend on the order of its values, so
  it can run in lanes (SI-032 showed this, and was under 2 % alone). The sum must add the
  values of a row in their order, but nothing says that `exp` must end before the sum
  starts: one pass can make the 16 exponentials of a register and add them to the chain,
  and the CPU then runs the `exp` of the next registers while the chain waits for its adds.

### SI-039 softmax: the maximum in lanes, and `exp` with the ordered sum in one pass

- Journey: J1 (Whisper tiny), J3 (Moonshine tiny). Every family that calls
  `layers::attention_with` or `attention_steps` gets it. J4 as a guard (the FastConformer
  has its own softmax).
- Profile: P-19.
- Hypothesis: `activation::max` gives the maximum of a row from 16 lanes, and
  `activation::exp_sums` takes up to 8 rows side by side: for each 16 values of each row,
  `exp(v - max)` in place, then the 16 values added to the sum of that row in their order.
  Each value is the same `exp` of the same subtraction, and each sum adds the same values
  in the same order from 0: the same bits. On the AVX-512 level the pass is one loop; the
  other levels take blocks of 64 values through the `exp` they have now (a block is a
  multiple of every lane count, so the same values go through the tail code as before).
  Expected: the softmax of an encoder task from 655 to about 450 ns for each row, of a
  decoder step from 1,290 to about 450 ns; Whisper tiny about 0.975 for each clip.
- Test: `kernel_bench softmax` gives the same hash before and after, also with
  `TRIT_ISA=avx2` and `scalar` and with `TRIT_KERNELS=v2`; 0 texts differ (`ab.py`);
  `bench/paths.py`.
- Change: `activation::max`, `activation::exp_sums`, and `activation::SIDE` (8 rows side by
  side) in `src/cpu/activation.rs`; `layers::softmax_rows` calls them, and `fold_rows` is
  gone. On the AVX-512 level `exp_sums` keeps the sums of the 8 rows in the 8 lanes of one
  register: the 16 exponentials of each row are turned into 16 columns (24 shuffles and 8
  extracts for 128 values), and 16 vector adds in sequence give each row its ordered sum.
  The other levels keep their passes (subtract, `exp`, the sums of 8 rows side by side);
  only their maximum now comes from 16 lanes.
- Three forms did not work, with the same bits each time (`kernel_bench softmax all 128
  1500 1`, start 655 ns for each row):
  - The 16 adds of a row from a buffer after its `exp`: 815 ns.
  - The sums one step behind, one scalar add of each row in turn: 818 ns. The disassembly
    shows the cause: the compiler made one vector add of the 8 scalar adds and fills it with
    a gather of 8 loads. A probe gave 460 ns of the 852 ns to the sums, 1.5 cycles for each
    value.
  - On the other levels, blocks of 64 values: AVX2 753 to 1,074 ns. And a lane maximum
    with `f32::max` costs 5 instructions for each vector (215 ns for each row on AVX2); a
    comparison and a store are one.
- Result, the kernel (`kb44.exe` against `kb45.exe`, in turns, quiet, the same hash in each
  case, also with `TRIT_KERNELS=v2`):

  | Case | Before | After | Ratio |
  |---|---:|---:|---:|
  | AVX-512, 128 rows x 1,500, 1 and 16 tasks | 660 and 675 ns for each row | 485 and 496 ns | 0.73 |
  | AVX-512, 5 rows x 1,500 | 1,290 ns | 550 ns | 0.43 |
  | AVX-512, 128 rows x 300 and x 40 | 146 and 33 ns | 103 and 22 ns | 0.71 and 0.67 |
  | `TRIT_ISA=avx2`, 128 rows and 5 rows x 1,500 | 753 and 1,380 ns | 716 and 1,260 ns | 0.95 and 0.91 |
  | `TRIT_ISA=scalar`, 128 rows x 1,500 (3 pairs) | 2,430 to 2,540 ns | 2,440 to 2,540 ns | the same |

  After the change the softmax of an encoder task is 26.5 cycles for each 16 values: `exp`
  alone is 15 in this loop (a probe), the maximum 3, the scale 4.5, the sums 4.
- Result, the stage (`prof41.exe` and `prof45.exe` in turns, 2 pairs, Whisper tiny, 200
  clips, quiet): softmax thread time 6,948 to 4,225 ms and 7,044 to 4,245 ms (0.61 and
  0.60); the attention, wall, 2,775 to 2,529 ms and 2,795 to 2,533 ms; the run 8,696 to
  8,182 ms and 8,631 to 8,337 ms. 0 of 200 texts differ.
- Result, a clip (`ab.py`, B41 against B45, 200 `clean` clips, 4 rounds, 0.05 to 0.2 cores
  of other load; `oploop/results/s1117/ab-039-*.txt`):

  | Model | Order | Per-clip ratio of B45 | Paired p | CPU time of a round | Rounds |
  |---|---|---:|---:|---:|---|
  | Whisper tiny | B41 first | 0.971 | 4.7e-22 | 0.975 | 38.3-39.0 and 37.2-38.1 ms |
  | Whisper tiny | B45 first | 0.968 | 1.1e-25 | 0.967 | 36.7-37.3 and 37.4-38.3 ms |
  | Whisper tiny, the last build, other load | B45 first | 0.960 | 1.9e-25 | 0.985 | 39.3-46.2 and 42.8-49.4 ms |
  | Moonshine tiny | B41 first | 0.990 | 6.2e-11 | 0.994 | 17.7-18.5 and 18.5-18.8 ms |
  | Moonshine tiny | B45 first | 0.988 | 1.8e-22 | 0.997 | 17.4-18.5 and 17.5-18.5 ms |
  | Redux, `clean` and `other`, 3 rounds (guard) | B41 first | 0.991 | no claim | 1.008 | 29.6-30.0 and 29.2-29.6 ms |

  0 texts differ in every run; errors 231, 133, and 253 (81 and 172) on both sides.
- Decision: KEEP. Whisper tiny 0.971 and 0.968 in the two orders (the forecast was 0.975).
  Moonshine tiny gets 1 % in both orders: under the 2 % of the contract, no claim.
- Gates: `bench/paths.py` with the change: Whisper tiny with its known scalar text,
  Moonshine tiny the same text on every path. B41 against B45 on 3 clips, with no setting,
  `TRIT_KERNELS=v2`, `TRIT_ISA=avx2`, `TRIT_ISA=scalar`, and both: the same text for
  Whisper tiny, Moonshine tiny, and Canary 1B v2. `ab.py` with `TRIT_ISA=avx2` on both
  sides: 0 of 200 texts differ for Whisper tiny (228 errors) and Moonshine tiny; with
  `scalar`: 0 of 200 for Whisper tiny (233 errors). 4 threads x 20 calls
  (`oploop/results/s1117/threads.py`): 0 wrong texts for Whisper tiny, Moonshine tiny, and
  Redux. Memory after the run: 1,060 and 1,056 MB private, 257 and 254 MB peak. fmt;
  clippy as before (the two findings of the base commit allowed); `trit skill --check`.
- Limits: the speed is measured on the AVX-512 level of this CPU. The AVX2 and NEON
  levels keep their passes: an 8 x 8 transposition for them is the same idea and is not
  written. The FastConformer has its own softmax (one row at a time, a scalar maximum and
  sum) and does not use `exp_sums` yet.

### SI-040 beam scores: the maximum in lanes, `exp` with the ordered sum, and a top list that skips

- Journey: J1 (Whisper tiny), J3 (Moonshine tiny); Canary uses the same search.
- Profile (P-19, and `prof45.exe`): the score job is 560 to 672 ms of a run of 8,200 to
  8,700 ms (7 to 8 %), 106 to 127 us for each step; `kernel_bench beam all 51865 5` gives
  84 us for a step and 75 us for one beam. A beam's task: a scalar maximum (one chain over
  51,865 values), a copy with the subtraction to a buffer of 207 KB, `exp` over the buffer,
  a scalar sum (one chain, 31 us), and the top 6 tokens (a scalar pass with two tests for
  each value).
- Hypothesis: the task takes `activation::max`, then `activation::exp_sums` on blocks of
  1,024 logits copied to the stack with one running sum (the same `exp` of the same
  subtraction, the same adds in the same order: the same bits; a block is a multiple of
  every lane count), and a top list that first tests 32 values against the least value
  that can still get in and skips them when none can. The sum chain stays (3 cycles for
  each value: 31 us for Whisper); the `exp` runs beside it, and the other passes go from
  about 40 us to about 5 us. Expected: `kernel_bench beam` 84 to about 45 us for a step;
  the score job about 0.6 of its time; Whisper tiny about 0.975 for each clip, Moonshine
  tiny about 0.98.
- The sums of fewer than 8 rows on the levels without AVX-512 must stay in registers (one
  row is the case of a beam): a copy of the loop for each count of rows.
- Test: `kernel_bench beam` gives the same hash before and after on every path; 0 texts
  differ (`ab.py`); `bench/paths.py`; Canary on 3 clips.

- Change: `beam::log_sum_exp` (the lane maximum, then `exp_sums` on blocks of 1,024 logits
  with one running sum; the buffer of each thread for the exponentials is gone), `beam::top`
  (a test of 32 values with no branch for each value, then the old loop for a block that
  has a value above the floor; a NaN counts as above, as before). In `activation.rs`:
  `exp_sums` for one row on the AVX-512 level adds the 16 values of a register with scalar
  adds (the columns of 8 rows put 3 times the operations beside the one chain: 42 us
  against 31 us of chain for 51,865 values), and the other levels have a copy of the sum
  loop for each count of rows (`add_side`), so the sums stay in registers.
- Result, the kernel (`kb45.exe` against `kb46.exe`, in turns, the same hash in each case):

  | Case | Before | After | Ratio |
  |---|---:|---:|---:|
  | AVX-512, 5 beams x 51,865, 3 cores of other load | 84 and 87 us for each step | 57 and 56 us | 0.66 |
  | AVX-512, 1 beam x 51,865 | 77 us | 50 us | 0.65 |
  | AVX-512, 5 beams x 32,768 | 56 us | 36 us | 0.65 |
  | The same three, 16 cores of other load | 121, 105, 77 us | 55, 45, 37 us | 0.46, 0.43, 0.48 |
  | `TRIT_ISA=avx2`, 5 beams x 51,865, 16 cores of other load | 127 us | 76 us | 0.60 |
  | `TRIT_ISA=scalar`, the same | 232 us | 188 us | 0.81 |
  | `TRIT_KERNELS=v2 TRIT_ISA=scalar`, the same | 181 us | 130 us | 0.72 |

- Result, the stage (`prof45.exe` and `prof46.exe` in turns, 200 clips, 4 to 6 cores of
  other load): the score job of Whisper tiny 771 to 342 ms and 706 to 359 ms (0.44 and
  0.51); of Moonshine tiny 403 to 220 ms (0.55). 0 of 200 texts differ for both.
- Result, a clip (`ab.py`, B45 against B46, 200 `clean` clips, 4 rounds). Other sessions
  ran builds and a virtual machine through all of this part (up to 22 cores), so each run
  started on a quiet computer and most got load:

  | Model | Order | Per-clip ratio of B46 | Paired p | Rounds | Load after |
  |---|---|---:|---:|---|---:|
  | Whisper tiny | B45 first | 0.964 | 8.3e-20 | 40.3-42.3 and 37.4-43.1 ms (15 %) | 1.4 cores |
  | Whisper tiny | B46 first | 0.978 | 6e-10 | 38.4-40.4 and 38.9-41.8 ms (8 %) | 0.3 cores |
  | Moonshine tiny | B45 first | 0.981 | 0.032 | 19.0-20.4 and 18.1-20.9 ms (15 %) | 1.6 cores |
  | Moonshine tiny | B45 first, second set | 0.970 | 2.4e-17 | 18.6-21.0 and 18.0-18.6 ms (13 %) | 1.5 cores |
  | 10 more runs (`ab-040b.log`) and the Redux guard | | 0.87 to 1.22 | | do not count: rounds spread by 36 to 126 % | 0.9 to 22 cores |

  0 texts differ in all 16 runs; errors 231, 133, and 253 (81 and 172) on both sides.
- Decision: KEEP, by the rule of the contract for Whisper tiny (0.964 and 0.978 in the two
  orders, p < 0.01, rounds inside 20 %), with this limit: the computer was not quiet in
  either run (the medians are 1 to 3 ms above the quiet 37 to 38 ms). The stage shows the
  cause (the score job at half its time, 4 % of a run). Moonshine tiny has no run in the
  second order that counts: no claim for a clip. Measure both again on a quiet computer.
- Release 0.13.0 (2026-11-17): the code of this entry is NOT in the release. The owner's
  rule for the release: only what is proved, and this entry has no A/B on a quiet computer.
  The code stays as the top commit of the local branch `oploop` until that A/B.
- Gates (B45 against B46): the same text on 3 clips for Whisper tiny, Moonshine tiny, and
  Canary 1B v2 with no setting, `TRIT_KERNELS=v2`, `TRIT_ISA=avx2`, `TRIT_ISA=scalar`, and
  both; `bench/paths.py`: Whisper tiny with its known scalar text, Moonshine tiny the same
  text on every path; 4 threads x 20 calls: 0 wrong texts for Whisper tiny, Moonshine
  tiny, and Canary 1B v2; fmt; clippy as before.

### SI-041 int8 product with many rows: a task takes a range of frames, not a range of outputs

- Written while the A/B of SI-040 ran; the probe code was written and not built.
- Journey: J1 (Whisper tiny: every encoder product has 1,500 rows). Voxtral and MOSS run the
  same encoder. J4 as a guard (Redux has int8 products of 5 to 250 rows in its decoder and
  none in its encoder).
- Profile (P-19, the table of products): the int8 products of the encoder take 1,420 ms of
  9,286 ms (15.3 %) with their quantizer, and their floor is 543 ms: 28 to 46 % of the
  floor for each shape, the largest gap that is left.
- Cause, from the code (`Int8::forward_biased`, `vnni_task`): a task is 32 outputs over
  all frames. For the second product of a feed-forward block (384 x 1,536, 1,500 rows) that
  is 12 tasks for 16 threads, each task reads all 2.3 MB of the quantized input (more than
  the 1 MB L2 of a core, so 12 times through the L3), and writes its 128 bytes of each
  frame 1.5 to 6 KB apart over a buffer of 2.3 to 9.2 MB.
- Hypothesis: with many rows, a task takes a range of frames and all outputs: for each 32
  outputs, the tiles of its frames. The input of a task (48 frames: 18 to 74 KB) and its
  output (74 to 295 KB) stay in the L2 of its thread, the weights of 32 outputs (12 to
  49 KB) stay in the L1 or L2 while the frames of the task go by, and 1,500 rows give 32
  tasks for 16 threads. Each output is the same sums in the same order: the same bits.
  Expected: the encoder int8 products from 1,420 to about 950 ms; Whisper tiny about 0.95
  for each clip.
- Bound first: `kernel_bench int8 all <n> <k> 1500` with the probe (frames for each task,
  and the least rows for the split) against the head, for the 5 shapes of the encoder; then
  rows of 6 to 750 for the rule.
- Test: 0 texts differ (`ab.py`); `bench/paths.py`; Canary on 3 clips (its products have
  the rows of a clip); the second kernel set keeps its own tasks.
- Bound test (a probe build, `kernel_bench int8 all <n> <k> <m>`, the product with its
  quantizer; 5 to 6 cores of other load, so the times of 16 threads are rough):

  | Shape, 1,500 rows | 16 threads, tasks by outputs | 16 threads, by frames (24) | 1 thread, by outputs | 1 thread, by frames |
  |---|---:|---:|---:|---:|
  | 384 x 1,536 | 0.36 to 0.58 ms | 0.36 to 0.37 ms | 3.24 ms | 3.22 to 3.26 ms |
  | 1,536 x 384 | 0.29 to 0.33 ms | 0.33 ms | 2.99 ms | 3.06 ms |
  | 1,152 x 384 | 0.30 ms | 0.26 ms | 2.24 ms | 2.29 to 2.33 ms |
  | 384 x 384 | 0.13 to 0.15 ms | 0.10 ms | 0.80 ms | 0.83 ms |

  With 96 to 768 rows the split by frames is slower or the same for each shape (too few
  tasks), and slower for 4,096 x 1,024 at each count of rows.
- The cause in the hypothesis is wrong. On one thread the two splits take the same time,
  and the product with its quantizer runs at 0.27 to 0.30 T multiply-adds for each second:
  84 to 91 % of the peak of one core (0.326 T). So the input that goes through the L3
  costs nothing that this test can see, and the kernel is near its floor. What the 16
  threads lose is in the scaling: a layer of 384 outputs is 12 tasks for 16 threads (at
  most 12 times one thread), and the quantizer reads 2.3 to 9.2 MB of f32.
- Decision: NOT BUILT as written; the probe is not in the repository. What is left of it:
  more tasks for a layer of 384 outputs (each 32 outputs in 3 ranges of frames). The
  second product of a feed-forward block and the 384 x 384 products are 567 ms of a run of
  9,286 ms, so at most 1.5 % of a clip: measure it on a quiet computer.

### Journeys, the start of this session (B41) against the head with SI-040 (B46)

Not measured as one A/B: other sessions used 5 to 22 cores from the A/B of SI-040 on. From
the two entries: Whisper tiny 0.971 and 0.968 (SI-039, quiet), then 0.964 and 0.978
(SI-040, not quiet), so about 0.94 for a clip against B41 and about 0.84 against the start
of 2026-11-16 (B37). Moonshine tiny: 0.990 and 0.988 for SI-039; SI-040 is not shown for a
clip. Redux: no change (0.991 as a guard of SI-039; 81 and 172 errors).

### Next (after SI-041; this replaces the list above)

- On a quiet computer: B41 against B46 for Whisper tiny and Moonshine tiny in both orders
  (`oploop/results/s1117/ab-quiet.sh` repeats a run that got other load), and B45 against
  B46 again.
- `exp_sums` for the AVX2 and NEON levels: the columns of 8 rows of 8 (or 4) values. On
  this CPU `TRIT_ISA=avx2` gives the text and a first time; most computers without
  AVX-512 run this level.
- The FastConformer softmax (`fastconformer.rs`, one row at a time with a scalar maximum
  and sum) through `activation::max` and `exp_sums`: about 1 % of a Redux take of 6 s and
  3 % of a window of 60 s by the count of SI-027. Measure with `long-clean`.
- More tasks for an int8 layer of 384 outputs with many rows (the rest of SI-041).
- The feed-forward block of the audio encoder by ranges of frames: the first product, the
  GELU, and the quantizer of the second product on 6 to 24 frames at a time, so no buffer
  of 9.2 MB of f32 is written, read for the GELU, and read again by the quantizer. GELU
  stays a pass over a block in the L1 (SI-038: not inside the tile).
- The token table and the cross-attention values of a decoder step wait on memory. A
  smaller table or f16 values change the logits: a WER decision of the owner.
- Clippy of Rust 1.100: `fgemm.rs:48` and `audio/mel.rs:202` fail `-D warnings` in the base
  commit. CI uses the stable toolchain, so its lint step fails at the next push.

## Session 2026-11-18 (arm64: an Android phone, from TDT for Android)

Measured on a OnePlus 13R (Snapdragon 8 Gen 3: 1 Cortex-X4, 5 Cortex-A720, 2 Cortex-A520;
the team has the 6 fast cores) with Parakeet Unified English (Q8_0 GGUF) as `int8`, in TDT
for Android's copy of Trit 0.11.0, then ported to 0.13.0 here. Screen on: in doze the shell
benchmark stalls for about 200 ms at random and the products run at about 70 % speed.
Bit-exact gate: hashes of every changed function's output, and the text of 81 takes on the
phone (Trit 0.13.0 against this branch: 0 differ, `int8` and `q8_0`).

### SI-042 `smmla` int8 product: the frames paired once per product

- Profile: the int8 products were 77 % of the encoder. Per accumulator and 128-input group the
  tile issued 16 `smmla`, 4 frame zips, and about 5 epilogue operations: 63 % of the vector
  slots were `smmla`.
- Change: `paired` writes the quantized frames once per product as 16-byte rows (8 codes of
  frame 2p, then 8 of frame 2p+1, zeros past the last frame) and the scales as
  `[x0, x0, x1, x1]`; the tile loads them as they are. The f32 steps are those of
  `neon_tile`.
- One block's 8 products, 6 threads, 200 rows: 438-458 -> 527-563 GMAC/s (screen off;
  817 with the screen on). Output hash equal at 200, 41, and 7 rows. Session 2 of the phone
  saw no gain with Q8_0's 32-input groups, where the zips were 10 % of the slots.

### SI-043 exp, SiLU, sigmoid, tanh: four NEON vectors at a time

- SiLU took about 43 cycles per vector on an A720: one vector's exp and divide are a chain
  of about 30 operations, and the core keeps too few in flight.
- `compute4` and `exp4` run each step on four vectors. Hashes of the four functions over 1M
  inputs equal. SiLU per 1M values: A720 5.83 -> 2.81 ms, X4 1.66 -> 1.38 ms.

### SI-044 the joint widened once at load (every CPU)

- The joint (1,030 x 640) is a shape the int8 kernels cannot take, so it runs on int8
  storage with f32 math, and each call widened its weights into a 164 KB panel per task.
- `Dense::widened` keeps the widened f32 weights from the load (2 MB more); the product
  uses the same tiles, so the same values. Decoder of a 21 s take on the phone: joint 24.5
  -> 6.6 ms. On the 7950X3D (8 cores, AVX-512), 81 takes, 3 rounds: decoder 271-288 ->
  184-186 ms; texts equal on AVX-512 and `TRIT_ISA=avx2`, `int8` and `auto`.

### SI-045 one-row int8 products: row blocks grouped per task (arm64)

- A decoder step's LSTM product had 320 tasks of about 0.1 us each; the claims took longer.
- Each task gets at least 800K multiply-adds, and each thread at least two tasks. One-row
  products 42-47 -> 99-136 GMAC/s; 7 rows 175-256 -> 250-333; 200 rows unchanged.
  With SI-044: decoder of a 21 s take 39.7 -> 15.3 ms.
- x86-64 has the same cause (the profile: the LSTM product 2,560 x 1,280 with one row, 72 ms
  of which 61 over the floor, 81 takes): not changed here, about 0.75 ms per take.
- Not kept: tasks by ranges of frames for tall products (the subsampler's 17K x 256): no gain.

### SI-046 load: NEON group quantizer, parallel Q8_0 widening

- `Int8::quantize` divided one weight at a time, and `Blocks::to_f32` ran on one thread.
- arm64: `quantize_group_neon` (rows with a NaN or an infinity take the scalar code: there
  the order of the maximum matters); every CPU: `to_f32` in parallel spans. Same weights
  (the cache file is not written again). Load with cache on the phone: 812-841 ->
  571-584 ms; on the 7950X3D a load and a 1.1 s clip: 728-788 -> 643-719 ms.

### Totals on the phone (Trit 0.11.0 + SI-042 to SI-046, screen on, 5 takes of 53.5 s)

| Build | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| before | 1,298 ms | 1,171 ms | 1,176 ms |
| after | 1,075 ms | 942 ms | 928 ms |

Reviewed by GPT-6.2 Sol (high, read-only); its findings are in SI-046 (NaN rows) and in
`Blocks::to_f32` (a malformed block list keeps the old length, no panic).

## Session 2026-11-18 (later): the rest of the phone's changes

### SI-047 a product task of every int8 path has whole blocks of at least 800K multiply-adds

- SI-045 grouped the row blocks of one-row products on the `smmla` path only. `grouped` now
  splits the tasks of every path (scalar, VNNI 512, VNNI 256, AVX2, NEON, `sdot`) the same
  way. Each block is the same work in any task: the same bits.
- 7950X3D, 8 threads, 81 takes, 3 rounds, profile build: the LSTM product (2,560 x 1,280, one
  row) 58-62 ms against 60-67 ms, the decoder 157-167 ms against 161-179 ms. No change on
  x86-64: there the one-row product waits on its 3.1 MB of weights, not on its 80 claims.
  Kept for arm64 (`sdot` and NEON have the cause of SI-045; not measured on such a CPU) and
  as one rule for all paths.
- Texts: 0 differ against 0.14.0 on the 81 takes with AVX-512 (3 rounds), `TRIT_ISA=avx2`,
  and `auto`.

### SI-048 Android: the team fits the cpuset of the app

- From TDT for Android 0.6.2 (it was only in that app's copy of Trit). Android moves an app
  between cpusets (a service often has fewer cores than the app on screen). The team started
  one thread per fast core and never looked at the cpuset, so 6 spinning threads could share 5
  cores, and each step waited for a time slice for the thread with its last task.
- `Team::fit_to` at each `enter`: as many threads take tasks as the cpuset has team cores; the
  others wait on the condition variable. A worker that wakes from a park pins itself to its
  cores again (Android resets the affinity of an app's threads on a move).
  `on_every_thread` lets every thread take its task, also those that sit out.
- Emulator (x86-64, 4 cores, rooted), the process in a cpuset of 2 cores, Redux, a 12.3 s
  clip: 519-625 ms before, 289-331 ms after (1 thread alone: 514-568 ms). All 4 cores:
  171-444 against 175-253 ms. On the OnePlus 13R the bubble's cpuset holds all 8 cores, so
  this does not change that phone.
- Merged with 0.12.0's `rest` (a worker parks at once after the last step of a call): the
  check of `active` comes before the spin, the park and its new pin after it. Other
  systems: `active` stays at all threads.
- Check of the merge (emulator, x86-64, 4 cores, not rooted, Redux, 5 takes, 2 rounds):
  the same text as 0.14.0 in every run; all cores 893-904 against 900-968 ms.
- Limit: the team follows the cores of the calling thread. A caller that pins itself to
  fewer cores than its cpuset gets fewer threads. `taskset 3` binds only the caller (the
  workers pin themselves to the team's cores again), so 0.14.0 ran on 4 cores and this
  build on 2: 1,432 against 929 ms in round 2. In a cpuset the kernel binds every thread,
  and this build is the faster one (the numbers above). TDT does not pin its threads.

### Lint

`fgemm.rs` `widens_in_tile` and `audio/mel.rs` `Fft::run` gave the two findings of the new
stable clippy that failed `-D warnings` since 0.13.0. Rewritten in the same steps (a
`cfg` return; an iterator over `reversed`). Clippy with `-D warnings` is clean for
x86-64 Windows and aarch64-linux-android.

## Session 2026-11-22 (ordered softmax)

### SI-049 Reduce softmax across rows

- AVX2 transposes exponentials from four to seven rows into columns and adds the columns
  in order. A full group of eight rows uses the existing reduction. Six pairs of
  `kernel_bench softmax one 5 1500` runs on a 7950X3D with forced AVX2 gave 1,290 to
  820 ns per row and equal hashes. The full-group probe at 128 x 1,500 gave 715 to
  723 ns per row, so the AVX2 dispatch keeps the existing path for that group size.
- NEON adds columns from four rows at a time. AVX2 and QEMU ARM64 NEON produced
  identical exponentials and sums against the baseline on 2,295 shapes per path.
  The probe included masked values, partial rows, and nonzero initial sums.
- FastConformer applies the relative-position scores and context mask before it calls
  the shared softmax. Four alternating CLI pairs on 12 long clips with Parakeet Unified
  English Q8_0 and forced AVX2 gave a median of 1,061.40 to 1,053.44 ms, a paired ratio
  of 0.9957, and p = 0.00049. Every run gave identical transcripts.
- Six alternating CLI pairs on 80 Whisper tiny clips with forced AVX2 gave a median
  of 53.07 to 52.21 ms, a paired ratio of 0.9869, and p = 7.25e-7. The 95th percentile
  was 94.15 to 89.62 ms. Every run gave identical transcripts.
- The 200-clip Whisper FFI run gave 228 errors on both builds and zero transcript
  differences in round one. The per-clip ratio was 1.141, p = 6e-32. Control medians
  ranged from 54.3 to 73.5 ms. A later measurement found a background process used
  about six logical CPUs. The run cannot establish steady-state FFI performance.
- A second Whisper FFI run used eight workers, 80 clips, and six alternating pairs.
  Every transcript matched. The paired ratio was 1.0433, p = 1.73e-14, and the 95th
  percentile went from 118.76 to 126.75 ms.
- Decision: revert the new SIMD paths. ARM64 timing needs a native CPU, and the
  Whisper FFI regression exceeds the gain in the five-row microbenchmark.
- Windows workspace release build and Clippy passed. ARM64 Android Clippy passed.
  Native ARM64 latency and the Redux quality sets still need results.

### SI-050 Use the shared softmax in FastConformer

- The final build keeps only the FastConformer change. It applies the context mask
  before the shared softmax, which selects the existing CPU path at runtime.
- Four alternating FFI pairs on the same 12 long Parakeet Unified English Q8_0
  clips used the default CPU path on the 7950X3D. The median of the per-clip
  medians was 648.01 to 587.91 ms. The paired ratio was 0.9060, p = 0.00146,
  and the 95th percentile was 1,041.86 to 892.08 ms. All runs gave identical
  transcripts and 80 word errors. Raw samples are in
  `target/softmax-ab-parakeet-ffi-default.json`.
- Decision: keep the shared softmax.
- Quiet repeat (CPU load under 1.5 %, `A0_ea900fd.dll` vs `B_si050.dll`, 3 rounds each,
  `oploop/results/s1122/ab_si050_*.txt`):
  - Parakeet Redux `long-clean,long-other` (80 clips): forward 443.5 -> 438.0 ms, per-clip
    B/A 0.979, paired p = 1.4e-13, CPU time 0.979; reversed (B first) 434.1 vs 447.6 ms,
    per-clip A/B 1.031 (B/A 0.970), paired p = 1.3e-14, CPU time B/A 0.974. Errors
    187 / 479 equal on both sides; 0 of 80 texts differ.
  - Parakeet Redux `clean,other` (400 clips): 30.8 -> 30.6 ms, per-clip B/A 1.001,
    paired p = 0.17 (no regression). Errors 81 / 172 equal; 0 of 400 texts differ.
  - Parakeet Unified English Q8_0 `long-clean` (40 clips): 583.3 -> 573.8 ms, per-clip
    B/A 0.986, paired p = 1.3e-10, CPU time 0.988. Errors 120 equal; 0 of 40 texts differ.
  - `bench/paths.py` on Redux (short and long): same text on default, `scalar`, `avx2`,
    `avxvnni`, and `TRIT_THREADS=1`. Release build, Clippy, fmt, and `trit skill --check`
    clean. Native ARM64 timing remains open.

### SI-051 Fused `exp_sum` and branchless block filter in beam search

- Profile of `A0` (`ea900fd`) showed `beam search: score job` taking 616.2 ms (7.5 %) on
  Whisper tiny `clean` and 384.9 ms (7.7 %) on Moonshine tiny `clean`. `beam::log_sum_exp`
  copied all 51,865 / 32,768 logits into a thread-local buffer, ran scalar max, ran `exp`,
  then summed serially; `beam::top` branched per element.
- Change: added `activation::exp_sum` (4-vector AVX-512 `exp4` and matching 16-lane binary
  tree reduction across AVX-512, AVX2, NEON, and scalar), switched `beam::log_sum_exp` and
  Whisper's `log_softmax` to `activation::max` + `activation::exp_sum`, and replaced the
  per-element branch in `beam::top` with a `multiversion!` 32-element block filter.
- `kernel_bench beam`: Whisper (5 x 51,865) 96.30 -> 19.10 us (5.04x); Moonshine
  (5 x 32,768) 80.30 -> 13.10 us (6.13x).
- Interleaved A/B (`K1_si050.dll` vs `B_si051.dll`, quiet 7950X3D, 3 rounds each,
  `oploop/results/s1122/ab_si051_*.txt`):
  - Whisper tiny `clean` (200 clips): forward 36.3 -> 34.7 ms, per-clip B/A 0.963,
    paired p = 3.7e-23, CPU time 128.4 -> 122.1 s (B/A 0.951), round wall 7.90 -> 7.60 s;
    reversed (B first) 34.5 vs 37.1 ms, per-clip A/B 1.077 (B/A 0.928), paired p = 7.5e-33,
    CPU time 117.7 vs 130.8 s (B/A 0.900), round wall 7.41 vs 8.08 s. Errors 231 equal;
    0 of 200 texts differ.
  - Whisper tiny `other` (200 clips, 1 round): 35.2 -> 33.6 ms, per-clip B/A 0.947,
    paired p = 1.1e-19, CPU time 122.5 -> 114.0 s. Errors 487 equal; 0 of 200 texts differ.
  - Moonshine tiny `clean` (200 clips): forward 18.4 -> 17.0 ms, per-clip B/A 0.944,
    paired p = 7.7e-31, CPU time 37.3 -> 36.2 s (B/A 0.970), round wall 4.74 -> 4.48 s;
    reversed (B first) 17.3 vs 17.9 ms, per-clip A/B 1.065 (B/A 0.939), paired p = 8.7e-31,
    CPU time 36.2 vs 38.3 s (B/A 0.945), round wall 4.50 vs 4.77 s. Errors 133 equal;
    0 of 200 texts differ.
  - Moonshine tiny `other` (200 clips, 1 round): 17.9 -> 16.8 ms, per-clip B/A 0.940,
    paired p = 1.4e-25, CPU time 36.9 -> 33.2 s. Errors 374 equal; 0 of 200 texts differ.
  - `bench/paths.py`: Moonshine tiny identical across default, `scalar`, `avx2`, `avxvnni`,
    `TRIT_THREADS=1`. Whisper tiny identical across default, `avx2`, `avxvnni`,
    `TRIT_THREADS=1` (pre-existing `scalar` difference on `1089-134686-0009.wav` unchanged).
  - Decision: keep. Release build, Clippy, fmt, and `trit skill --check` clean.

### SI-052 Tile-aligned blocking and fused bias/ReLU epilogue in `fgemm`

- Profile of `A0` showed Moonshine tiny spending 77.7 ms (73,086 calls) and Parakeet
  Unified English Q8_0 spending 100.0 ms (36,956 calls) in the separate `Stage::Bias`
  pass after `fgemm::matmul`, while `BLOCK = 64` was not a multiple of the x86 `C = 3`
  tile width (leaving a `C = 1` tail in every block) and split narrow decoder layers
  (`n = 288` on 8 threads) into 5 tasks with 3 idle threads.
- Change: replaced fixed `64 x 64` blocks in `src/cpu/fgemm.rs` with tile-aligned
  (`TILE_C = 3` on x86, `4` on arm64) column and row spans, balancing single-row-block
  products (`m <= 64`) to multiples of `team::threads()` when work allows; added
  `fgemm::matmul_then` and folded optional `bias` and ReLU into tile stores across
  AVX-512, AVX2, NEON, and scalar (`gemm.rs`, `half.rs`).
- `kernel_bench` (M0 vs SI-052): `f16 288x288 m=5` 0.218 -> 0.259 T/s; `f16 288x1152 m=5`
  0.259 -> 0.369 T/s; `f16 32768x288 m=5` 104 -> 98 us; `f32 640x640 m=1` 0.146 -> 0.178 T/s.
- Interleaved A/B (`K2_si051.dll` vs `B_si052.dll`, quiet 7950X3D, 3 rounds each,
  `oploop/results/s1122/ab_si052_*.txt`):
  - Moonshine tiny `clean` (200 clips): forward 17.2 -> 16.1 ms, per-clip B/A 0.962,
    paired p = 3.6e-28, CPU time 35.9 -> 33.0 s (B/A 0.922), round wall 4.45 -> 4.30 s;
    reversed (B first) 16.3 vs 17.4 ms, per-clip A/B 1.041 (B/A 0.961), paired p = 1.3e-26,
    CPU time 34.6 vs 37.5 s (B/A 0.921), round wall 4.32 vs 4.48 s. Errors 133 equal;
    0 of 200 texts differ.
  - Parakeet Unified English Q8_0 `clean` (200 clips): forward 44.8 -> 44.5 ms, per-clip
    B/A 0.987, paired p = 1.9e-20, round wall 11.16 -> 10.99 s; reversed (B first)
    44.5 vs 44.8 ms, per-clip A/B 1.008 (B/A 0.992), paired p = 1.8e-13, round wall
    11.01 vs 11.08 s. Errors 56 equal; 0 of 200 texts differ.
  - Parakeet Redux `clean,other` (400 clips): 29.5 -> 29.4 ms, per-clip B/A 0.996,
    paired p = 1.3e-16, round wall 14.91 -> 14.86 s. Errors 81 / 172 equal; 0 of 400 texts
    differ.
  - Whisper tiny `clean` (200 clips): 35.2 -> 35.2 ms, per-clip B/A 1.001, paired p = 0.47
    (no regression). Errors 231 equal; 0 of 200 texts differ.
  - `bench/paths.py`: Moonshine tiny and Parakeet Unified English Q8_0 identical across
    default, `scalar`, `avx2`, `avxvnni`, and `TRIT_THREADS=1`.
  - Decision: keep. Release build, Clippy, fmt, and `trit skill --check` clean.

### SI-053 Pre-biased VNNI dots, 2D frame split, `m = 1` dual chain, and small-product grouping in `int8`

- Profile of `A0` showed Whisper tiny encoder `int8` layers (`384 x 1536`, `768 x 384`,
  `1152 x 384`, `384 x 384`) leaving 4 to 8 of 16 threads idle because `Int8::forward_biased`
  split only over output blocks (12, 24, 36 units), Whisper decoder `m = 1` and `m = 5`
  layers spawning tiny tasks across 16 threads on 2 CCDs, and `vnni_tile` paying per-group
  zero-init + post-loop `vpsubd` + bounds checks, plus 2-chain `vpdpbusd` latency on
  `m = 1` (`2560 x 1280` LSTM in Unified Q8_0).
- Change in `src/cpu/int8.rs`:
  - Pre-initialize `dots` to `-128 * sum(x)` and hoist row/scale/sum pointers in `vnni_tile`
    (100 % bit-exact in wrapping i32).
  - Add `vnni_tile_m1` with two independent `k4` chains per block (4 `vpdpbusd` chains in
    flight for single-frame products).
  - Split frames across `gcd`-balanced multiples of 6 when `units < 6 * threads` does not
    divide `threads` and `m >= min_spans * 24`.
  - Fix `grouped()` to run tiny products (`<= 250,000` MACs) inline and cap medium decoder
    steps at `<= threads` evenly balanced tasks.
  - Note: a 4-way preloaded weight array (`w0[4]`, `w1[4]`) spilled ZMM registers (33 live)
    and regressed Whisper `m = 1500` by 10 to 16 %; loading one `w0`/`w1` pair per `k4`
    eliminated the spill and recovered both Whisper and Q8_0.
- `kernel_bench` (M0 vs SI-053d): `q8_0 1024x4096 m=128` 1.853 -> 1.889 T/s;
  `q8_0 4096x1024 m=750` 1.930 -> 1.970 T/s; `q8_0 2560x1280 m=1` 0.697 -> 0.819 T/s
  (+17.5 %, 0 bits differ vs v2); `int8 384x1536 m=1500` 2.541 -> 3.115 T/s (+22.6 %);
  `int8 768x384 m=1500` 2.535 -> 3.187 T/s (+25.7 %); `int8 1152x384 m=1500` 2.917 ->
  3.415 T/s (+17.1 %); `int8 384x384 m=1500` 2.005 -> 2.572 T/s (+28.3 %);
  `int8 384x384 m=5` 0.273 -> 0.369 T/s (+35.2 %); `int8 1536x384 m=5` 0.556 -> 0.867 T/s
  (+55.9 %).
- Interleaved A/B (`K3_si052.dll` vs `B_si053d.dll`, quiet 7950X3D, 3 rounds each,
  `oploop/results/s1122/ab_si053d_*.txt`):
  - Whisper tiny `clean` (200 clips): forward 35.2 -> 34.0 ms, per-clip B/A 0.977,
    paired p = 2.5e-22, CPU time 120.4 -> 118.0 s (B/A 0.980), round wall 7.61 -> 7.37 s;
    reversed (B first) 34.5 vs 35.1 ms, per-clip A/B 1.020 (B/A 0.980), paired p = 3.5e-15,
    CPU time 116.7 vs 119.6 s (B/A 0.976), round wall 7.44 vs 7.57 s. Errors 231 equal;
    0 of 200 texts differ.
  - Parakeet Unified English Q8_0 `clean` (200 clips): 44.3 -> 44.2 ms, per-clip B/A 0.994,
    paired p = 2.0e-19, CPU time 0.992, round wall 11.03 -> 10.97 s. Errors 56 equal;
    0 of 200 texts differ.
  - Parakeet Unified English Q8_0 `long-clean` (40 clips): 574.0 -> 573.6 ms, per-clip
    B/A 0.993, paired p = 5.5e-12, CPU time 0.991, round wall 24.20 -> 24.03 s. Errors
    120 equal; 0 of 40 texts differ.
  - Decision: keep. Release build, Clippy, fmt, `bench/paths.py`, and `trit skill --check`
    clean.

### SI-054 Row-batched norms and fused residual-norm in Whisper and Moonshine

- Profile of `A0` showed Whisper tiny spending 306.5 ms in `layer norm pass` (75,883
  calls) and 179.7 ms in `residual add pass` (97,469 calls), and Moonshine tiny spending
  103.3 ms in `layer norm pass` and 39.6 ms in `residual add pass`: `Norm::apply` and
  `Norm::residual` spawned 1 task per row (waking 8 or 16 threads for 5 decoder rows of
  288 or 384 floats), and Whisper and Moonshine ran `add_into` + `Norm::apply` as two
  separate passes over `x`.
- Change:
  - `src/layers.rs`: batch `Norm::apply`, `Norm::residual`, `RmsNorm::apply`, and large
    `Gelu::apply` calls by `ELEMENTWISE_CHUNK = 4096` floats per task (keeping 5-row
    decoder norms inline and cutting encoder task claims 4x to 10x); add `add_plain`
    for `scale == 1.0` in `Norm::residual`.
  - `src/models/parts/audio_encoder.rs`, `src/models/families/whisper/model.rs`,
    `src/models/families/moonshine.rs`: chain `Norm::residual(&mut x, &out, 1.0)` across
    sub-layers and inline positional-embedding row additions.
- Interleaved A/B (`K4_si053.dll` vs `B_si054.dll`, quiet 7950X3D, 3 rounds each,
  `oploop/results/s1122/ab_si054_*.txt`):
  - Whisper tiny `clean` (200 clips): forward 32.9 -> 32.2 ms, per-clip B/A 0.972,
    paired p = 5.2e-21, CPU time 113.6 -> 110.4 s (B/A 0.972), round wall 7.12 -> 6.97 s;
    reversed (B first) 32.5 vs 33.1 ms, per-clip A/B 1.013 (B/A 0.987), paired p = 2.1e-06,
    CPU time 110.8 vs 114.8 s (B/A 0.965), round wall 6.99 vs 7.16 s. Errors 231 equal;
    0 of 200 texts differ.
  - Moonshine tiny `clean` (200 clips): forward 16.4 -> 16.0 ms, per-clip B/A 0.992,
    paired p = 2.7e-21, CPU time 34.9 -> 33.8 s (B/A 0.968), round wall 4.33 -> 4.28 s;
    reversed (B first) 15.9 vs 16.2 ms, per-clip A/B 1.014 (B/A 0.986), paired p = 1.9e-22,
    round wall 4.27 vs 4.33 s. Errors 133 equal; 0 of 200 texts differ.
  - Parakeet Redux `clean` (200 clips): 30.1 -> 30.0 ms, per-clip B/A 0.996,
    paired p = 4.2e-11. Errors 81 equal; 0 of 200 texts differ.
  - Parakeet Unified English Q8_0 `clean` (200 clips): 44.1 -> 43.9 ms, per-clip B/A 0.996,
    paired p = 4.6e-06. Errors 56 equal; 0 of 200 texts differ.
  - `bench/paths.py`: Moonshine tiny and Parakeet Redux identical across default, `scalar`,
    `avx2`, `avxvnni`, and `TRIT_THREADS=1`.
  - Decision: keep. Release build, Clippy, fmt, and `trit skill --check` clean.

### SI-055 Four-vector AVX-512 `compute4` for `activation::apply`

- `activation::avx512::apply` processed one 16-lane vector at a time (`compute`), leaving
  the Horner polynomial and `vdivps` latency chains exposed across `Exp`, `Silu`, `Sigmoid`,
  `Tanh`, and `Gelu` (whereas the NEON path already ran four vectors step by step).
- Change: added `avx512::compute4` in `src/cpu/activation.rs` to run four AVX-512 vectors
  step by step with `exp4` (100 % bit-exact per lane).
- Interleaved A/B (`K5_si054.dll` vs `B_si055.dll`, quiet 7950X3D, 3 rounds each,
  `oploop/results/s1122/ab_si055_*.txt`):
  - Moonshine tiny `clean` (200 clips): forward 16.4 -> 16.0 ms, per-clip B/A 0.986,
    paired p = 3.1e-23, round wall 4.29 -> 4.22 s; reversed (B first) 15.7 vs 15.8 ms,
    per-clip A/B 1.017 (B/A 0.983), paired p = 2.0e-25, round wall 4.24 vs 4.29 s.
    Errors 133 equal; 0 of 200 texts differ.
  - Parakeet Redux `clean,other` (400 clips): 28.9 -> 28.8 ms, per-clip B/A 0.994,
    paired p = 3.4e-27. Errors 81 / 172 equal; 0 of 400 texts differ.
  - Parakeet Redux `long-clean` (40 clips): 437.2 -> 431.7 ms, per-clip B/A 0.992,
    paired p = 2.7e-08, CPU time 0.992, round wall 18.44 -> 18.31 s. Errors 187 equal;
    0 of 40 texts differ.
  - Parakeet Unified English Q8_0 `clean` (200 clips): 43.9 -> 43.9 ms, per-clip B/A 0.996,
    paired p = 1.8e-11, CPU time 0.985. Errors 56 equal; 0 of 200 texts differ.
  - Whisper tiny `clean` (200 clips): neutral (fwd B/A 0.999 p = 0.43; rev A/B 1.001
    p = 0.76). Errors 231 equal; 0 of 200 texts differ.
  - Decision: keep. Release build, Clippy, fmt, and `trit skill --check` clean.

### SI-056 Spill-free pre-biased `Ternary::vnni_tile` and Q8_0/AVX-512 `Quantized` fast paths

- `Ternary::vnni_tile` kept 8 unpacked weight ZMM vectors live alongside 12 `acc` + 12
  `dots` + `low` + `x` (34 > 32 ZMMs), zeroed `dots` then subtracted `q.sums[index]` with
  bounds checks per group; `Quantized::grouped` shrank/re-zeroed `scales`/`sums`, reloaded
  Q8_0's 32 floats from memory on pass 2, used scalar bit-twiddling for `half_scales`, and
  ran a single accumulator chain in `quantize_avx512`.
- Change in `src/cpu/kernels.rs`:
  - `Ternary::vnni_tile`: unpack one `s` step at a time (30 <= 32 ZMMs, zero spills),
    pre-initialize `dots` to `-q.sums`, and hoist weight/scale/activation pointers.
  - `Quantized::grouped` and `quantize_avx512`: reuse `scales`/`sums` without zero-fill
    when long enough, keep 32-element Q8_0 blocks in two ZMM registers across max and
    quantize passes, round `half_scales` via F16C when available, and use dual max/sum
    accumulators with `_mm512_cvtepi32_epi8` on 128-element groups.
- `kernel_bench` (vs M0 and v2, 0 bits differ on every shape):
  - `ternary 1024x4096 m=128/750`: 2.252/2.258 -> 2.276/2.280 T/s (beats v2 2.267).
  - `ternary 4096x1024 m=64/128/256/750`: 2.089/2.322/2.336/2.029 -> 2.326/2.339/2.350/2.340 T/s.
  - `q8_0 1024x4096 m=128/750`: 1.889/1.877 -> 1.900/1.908 T/s (beats v2 1.890/1.895).
- Interleaved A/B (`K6_si055.dll` vs `B_si056.dll`, quiet 7950X3D, 3 rounds each,
  `oploop/results/s1122/ab_si056_*.txt`):
  - Parakeet Unified English Q8_0 `clean` (200 clips): forward 43.4 -> 43.3 ms, per-clip
    B/A 0.993, paired p = 1.4e-17, round wall 10.85 -> 10.77 s; reversed (B first)
    43.3 vs 43.7 ms, per-clip A/B 1.007 (B/A 0.993), paired p = 1.1e-21, CPU time B/A 0.986,
    round wall 10.76 vs 10.83 s. Errors 56 equal; 0 of 200 texts differ.
  - Parakeet Unified English Q8_0 `long-clean` (40 clips): 568.3 -> 564.8 ms, per-clip
    B/A 0.992, paired p = 1.8e-12, CPU time 0.991, round wall 23.83 -> 23.61 s. Errors
    120 equal; 0 of 40 texts differ.
  - Parakeet Redux `clean,other` (400 clips): forward 29.0 -> 28.6 ms, per-clip B/A 0.994,
    paired p = 7.7e-20; reversed 28.7 vs 28.8 ms, per-clip A/B 1.002 (B/A 0.998),
    paired p = 0.00021. Errors 81 / 172 equal; 0 of 400 texts differ.
  - Parakeet Redux `long-clean` (40 clips): forward per-clip B/A 0.997, paired p = 1.2e-07;
    reversed per-clip A/B 1.004 (B/A 0.996), paired p = 1.8e-12. Errors 187 equal;
    0 of 40 texts differ.
  - Whisper tiny `clean` (200 clips): wall neutral (B/A 1.002 p = 0.091), CPU time 0.976.
    Errors 231 equal; 0 of 200 texts differ.
  - `bench/paths.py`: Redux and Unified Q8_0 identical across default, `scalar`, `avx2`,
    `avxvnni`, and `TRIT_THREADS=1`.
  - Decision: keep. Release build, Clippy, fmt, and `trit skill --check` clean.

### SI-057 Balanced 8-row AVX-512 `HalfDense::matvec`, zero-alloc transducer steps, and block `argmax`

- Profile of `A0` showed Parakeet Redux spending 798.8 ms (9.8 %) in the decoder on
  `clean` and 1,308.2 ms on `long-clean`: `HalfDense::matvec` split with fixed
  `ROWS_PER_TASK = 128` (5 tasks on 8 threads for `640 x 640`, 20 for `2560 x 1280`, 65
  for `8198 x 640`), ran 4 rows at a time on AVX-512 (half the 8 FMA chains Zen 4 needs),
  added bias in a second loop, `Transducer::decoder_step` allocated two `Vec<f32>` per
  emitted token (15,434 allocations per 200 clips), and `layers::argmax` ran a scalar
  branch loop with a per-element `values[best]` lookup over 8,192 logits.
- Change:
  - `src/cpu/half.rs`: tile-aligned (8-row) balanced task partitioning in `HalfDense::matvec`
    (inline <= 131K MACs, 1 task/thread < 1M MACs, 2 tasks/thread >= 1M MACs), 8-row
    AVX-512 tile when `!k.is_multiple_of(2048)` (avoiding 4 KB L1 aliasing), and bias
    folded into tile stores across all ISAs.
  - `src/models/parts/transducer.rs`: reuse `input` and `joined` scratch buffers across
    decoder steps in `Transducer::greedy`.
  - `src/layers.rs`: `multiversion!` 32-element branchless block scan in `argmax` (exact
    first-wins ties and NaN semantics).
- Interleaved A/B (`K7_si056.dll` vs `B_si057.dll`, quiet 7950X3D, 3 rounds each,
  `oploop/results/s1122/ab_si057_*.txt`):
  - Parakeet Redux `clean,other` (400 clips): forward 28.8 -> 28.4 ms, per-clip B/A 0.989,
    paired p = 7.7e-44, round wall 14.71 -> 14.49 s; reversed (B first) 28.5 vs 28.9 ms,
    per-clip A/B 1.007 (B/A 0.993), paired p = 3.6e-30, CPU time B/A 0.971, round wall
    14.47 vs 14.60 s. Errors 81 / 172 equal; 0 of 400 texts differ.
  - Parakeet Redux `long-clean` (40 clips): forward 430.6 -> 426.5 ms, per-clip B/A 0.989,
    paired p = 9.7e-10, CPU time 0.988, round wall 18.31 -> 18.09 s; reversed (B first)
    426.7 vs 432.0 ms, per-clip A/B 1.011 (B/A 0.989), paired p = 1.6e-09, CPU time B/A
    0.991, round wall 18.11 vs 18.32 s. Errors 187 equal; 0 of 40 texts differ.
  - Parakeet Unified English Q8_0 `clean` (200 clips): neutral (B/A 1.000, p = 0.051).
    Errors 56 equal; 0 of 200 texts differ.
  - `bench/paths.py`: Redux identical across default, `scalar`, `avx2`, `avxvnni`, and
    `TRIT_THREADS=1`.
  - Decision: keep. Release build, Clippy, fmt, and `trit skill --check` clean.

### SI-058 `fgemm::matmul_into` 4x6 AVX-512 tile and L1 column-panel blocking (reverted)

- Re-profile after `K8` (`prof_K8_redux_long.txt`, `prof_K8_unified_long.txt`) showed
  `f32 into 685 x 128` (`m <= 32`) at 71 to 77 % of floor in FastConformer attention.
- Tested an AVX-512 `4 x 6` tile (`tile_wide<4, 6>`) when `!k.is_multiple_of(1024)` plus
  L1 column-panel blocking in `src/cpu/fgemm.rs`.
- Result (`K8_si057.dll` vs `B_si058.dll`, 3 rounds each, `oploop/results/s1122/ab_si058_*.txt`):
  regressed across every journey (`kernel_bench` f32 `256x256` -14 %, 1-thread `685x128` -24 %;
  Parakeet Redux `long-clean` B/A 1.101 fwd / 1.091 rev = +9.5 % slower, Redux `clean` +2.0 %,
  Unified Q8_0 `long-clean` +4.1 %, Moonshine tiny `clean` +1.7 %; 0 texts differed).
- Cause: `4 + 6 = 10` concurrent input and weight streams exceed Zen 4's 8-way L1D
  associativity and stream prefetcher capacity and add 24 horizontal reductions.
- Decision: revert (`git checkout -- src/cpu/fgemm.rs`). Keep `4 x 3` / `5 x 3` tiles.

### SI-059 Parallel strip-chunked `HeadMajor::new` and inline small `Gelu::apply` (reverted)

- Re-profile after `K8` (`prof_K8_whisper_clean.txt`) showed `head-major copy` at 303.2 ms
  (6 heads on 16 threads) and `GELU pass` at 257.3 ms (21,184 decoder calls of `5 x 1536`).
- Tested two variants (`K8_si057.dll` vs `B_si059.dll` and `B_si059b.dll`, 3 rounds each,
  `oploop/results/s1122/ab_si059*.txt`, 0 texts differed on all runs):
  - `SI-059` (both strip-chunked 8x8 AVX2 `HeadMajor::new` + inline `Gelu <= 16384`):
    Whisper tiny `clean` fwd B/A 1.020 (+2.0 % slower, CPU 1.038), rev B/A 0.992 (mixed /
    net slower); Moonshine tiny `clean` fwd 0.999, rev 0.996 (flat, CPU 1.028).
  - `SI-059b` (`Gelu::apply` `GELU_CHUNK = 8192` alone, keeping `5 x 1536` inline):
    Whisper tiny `clean` fwd B/A 1.005 (p = 0.0013), rev B/A 1.002 (p = 0.72) — slightly
    slower; Moonshine tiny `clean` fwd 0.998 (0.2 %, flat).
- Cause: splitting `HeadMajor` across 16 threads pulled 9 MB of keys/values across both CCDs
  (instead of staying inside CCD0's 96 MB V-cache on 6 threads), and 5 spinning cores finish
  5 rows of exact `erfcc` GELU faster (~2 us) than 1 core inline (~4-5 us).
- Decision: revert (`git checkout -- src/layers.rs`).

### SI-060 Zero-copy `values` and task batching in `attention_steps` (reverted)

- Re-profile after `K8` (`prof_K8_moonshine_clean.txt`, `prof_K8_whisper_clean.txt`) showed
  `self-attention of a decoder step` at 194.6 ms (33,930 calls) on Moonshine tiny and
  146.2 ms (21,184 calls) on Whisper tiny.
- Tested two variants (`K8_si057.dll` vs `B_si060.dll` and `B_si060b.dll`, 3 rounds each,
  `oploop/results/s1122/ab_si060*.txt`, 0 texts differed on all runs):
  - `SI-060` (inline `<= 16384`, 1 task/sequence for `tk < 128`, plus strided `matmul_nn`
    directly over `values` without copying `vh`/`head_out`): Moonshine tiny `clean` fwd B/A
    1.025 (p = 3.6e-24), rev A/B 1.025 (+2.5 % slower); Whisper tiny `clean` neutral (fwd
    0.997, rev 1.006).
  - `SI-060b` (keep `sequences * kv_heads` tasks, only add `fgemm::matmul_nn_strided_into`
    to skip copying `vh` and `head_out`): Moonshine tiny `clean` fwd 0.998 (p = 0.038),
    rev 1.020 (p = 0.029, noisy); Whisper tiny `clean` fwd 0.996 (p = 0.76), rev 1.002
    (p = 0.48).
- Cause: 5 sequence tasks leave 3 of 8 spinning cores idle on Moonshine tiny, inline steps
  are slower than the hot-spinning 8-core team, and reading strided `values` (1.1-1.5 KB
  stride) offers no wall gain over copying 16-30 tiny rows into contiguous L1 scratch.
- Decision: revert (`git checkout -- src/cpu/fgemm.rs src/layers.rs`). Stop optimization
  loop (three consecutive reverted hypotheses after re-profiling; dominant kernels sit at
  87 to 94 % of hardware peak).

### Final A/B (`ea900fd` vs `b77e6b5`, 8 kept commits, 3 reverted)

Interleaved A/B (`oploop/results/s1122/A0_ea900fd.dll` vs `FINAL.dll`, quiet 7950X3D,
3 rounds each in forward and reversed orders; `other` sets 1 round quality/speed check;
`oploop/results/s1122/ab_final_*.txt`):

| Journey | A0 median (rounds) | Final median (rounds) | Per-clip Final/A0 (fwd / rev) | Round wall Final/A0 | CPU Final/A0 | Errors (A0 / Final) | Texts differing |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parakeet Redux `clean,other` (400) | 30.0 ms (29.8-30.1) | 29.0 ms (28.5-29.4) | 0.970 / 0.964 (-3.3 %) | 0.968 / 0.942 | 0.975 / 0.942 | 81, 172 / 81, 172 | 0 / 400 |
| Parakeet Redux `long-clean,long-other` (80) | 442.8 ms (441.7-450.2) | 426.2 ms (422.7-428.9) | 0.953 / 0.957 (-4.5 %) | 0.953 / 0.956 | 0.955 / 0.957 | 187, 479 / 187, 479 | 0 / 80 |
| Parakeet Unified Q8_0 `clean` (200) | 45.0 ms (44.6-45.0) | 43.0 ms (42.8-43.4) | 0.963 / 0.964 (-3.7 %) | 0.961 / 0.965 | 0.983 / 0.952 | 56 / 56 | 0 / 200 |
| Parakeet Unified Q8_0 `long-clean` (40) | 591.4 ms (583.5-597.5) | 568.6 ms (564.3-570.6) | 0.949 / 0.961 (-4.5 %) | 0.950 / 0.960 | 0.949 / 0.960 | 120 / 120 | 0 / 40 |
| Whisper tiny `clean` (200) | 37.7 ms (37.3-38.0) | 33.7 ms (33.5-33.8) | 0.904 / 0.899 (-9.9 %) | 0.902 / 0.900 | 0.876 / 0.901 | 231 / 231 | 0 / 200 |
| Whisper tiny `other` (200, 1 rd) | 36.2 ms | 31.1 ms | 0.867 (-13.3 %) | 0.856 | 0.872 | 487 / 487 | 0 / 200 |
| Moonshine tiny `clean` (200) | 18.4 ms (18.3-18.9) | 16.1 ms (15.9-16.3) | 0.885 / 0.882 (-11.7 %) | 0.891 / 0.895 | 0.926 / 0.907 | 133 / 133 | 0 / 200 |
| Moonshine tiny `other` (200, 1 rd) | 18.3 ms | 15.7 ms | 0.880 (-12.0 %) | 0.885 | 0.898 | 374 / 374 | 0 / 200 |

All paired signed-rank p <= 1.8e-12 in both orders. Final gates clean: `cargo fmt --all --check`,
`cargo clippy --workspace --all-targets --release -- -D warnings` (default and `--features trit/gpu`),
`trit skill --check skill/SKILL.md --check-docs docs/reference.md --check-catalog site/catalog.json`,
`bench/paths.py` (Redux, Unified Q8_0, Moonshine tiny identical across default, `scalar`, `avx2`,
`avxvnni`, `TRIT_THREADS=1`; Whisper tiny identical across default, `avx2`, `avxvnni`,
`TRIT_THREADS=1` with the pre-existing `scalar` difference on clip `1089-134686-0009.wav`), and
`TRIT_KERNELS=v2` exact text match on Redux.

### Cross-CPU dynamic topology, hybrid work stealing, and review fixes

Following an independent review with `gpt-6.2-sol` (medium) covering all 15 changed files
plus `src/cpu/{mod,isa,team}.rs`, landed portability and edge-case fixes without changing
measured speed on the homogeneous 7950X3D baseline (`FINAL.dll` vs `FINAL_v2.dll`, 3 rounds
each, `oploop/results/s1122/ab_v2_*.txt`):

- Dynamic CPU topology (`src/cpu/mod.rs`, `src/cpu/team.rs`):
  - Windows: switched `topology()` to `GetLogicalProcessorInformationEx` (group-aware,
    handles >64-CPU multi-group hosts without broken 64-bit pinning, records per-core
    `EfficiencyClass`, assigns one physical core per worker in `ideal_cpu` so asymmetric-SMT
    Intel hybrid CPUs never double-book a P-core).
  - macOS: enumerates `hw.perflevel0..hw.nperflevels` by name, including every non-Efficiency
    tier (uses both Super and Performance cores on Apple M5 Pro/Max instead of only
    `perflevel0`, while still skipping Efficiency cores on M1 to M5) and sets `heterogeneous`
    when multiple fast tiers are included.
  - Linux/Android: reads allowed CPUs up to 1024 via `sched_getaffinity`, intersects sysfs
    cores and L3 domains with the process affinity mask, handles >64 CPUs cleanly, reads
    `cpu_capacity` / `cpuinfo_max_freq` for heterogeneity detection, and makes `team::threads()`
    return the active thread count (`s.active`) for Android cpuset reductions.
- Hybrid-CPU work stealing (`src/cpu/fgemm.rs`, `src/cpu/half.rs`, `src/cpu/int8.rs`):
  - Exposes `team::is_heterogeneous()`; when true (Intel P+E+LP-E, Apple M5 Pro/Max
    Super+Performance, Snapdragon big.LITTLE/X2 Elite), keeps >= 4x task waves in the
    work-claiming queue so fast cores dynamically steal from slower cores, while leaving
    homogeneous scheduling unchanged.
  - Extended 2D `(unit, frame_span)` splitting in `int8.rs` to every SIMD path (`Vnni512`,
    `Vnni256Vex`, `Vnni256Evex`, `Avx2`, `Neon`, `NeonDot`, `NeonMmla`) and restored
    `MIN_TASK_WORK = 800_000` for large encoder products (`>= 8M` MACs).
- Review correctness and ISA dispatch fixes:
  - `src/cpu/isa.rs`, `src/cpu/int8.rs`, `src/cpu/v2/product.rs`: split `Path::Vnni256Vex`
    and `Path::Vnni256Evex`, checked all target features (`avx2`, `fma`, `avx512f/bw/vl/vnni`,
    `avxvnni`) in one place, and made `TRIT_ISA=avx2` select plain AVX2 on AVX-VNNI CPUs.
  - `src/models/parts/beam.rs`: early return for `count == 0` and scan whenever `floor.is_nan()`
    in `beam::top`.
  - `src/cpu/kernels.rs`: IEEE maxNum NaN-ignoring operand order in `quantize_avx512` and
    `quantize_avx2`, `vmaxnmq_f32`/`vmaxnmvq_f32` in `quantize_neon`, plus odd-16 tail handling
    and length assertions in `quantize_avx512`.
  - `src/cpu/activation.rs`: clamp NaN to `LOW` uniformly in `exp_scalar` (`max(LOW).min(HIGH)`)
    and NEON `exp`/`exp4` (`vmaxnmq_f32`/`vminnmq_f32`), matching x86.
  - `src/layers.rs`: assert positive width and whole rows in `Norm::apply`, `Norm::residual`,
    and `RmsNorm::apply`.
- Regression A/B (`FINAL.dll` vs `FINAL_v2.dll`, 3 rounds each, 0 texts differing on all 1,000
  clips): Redux `clean,other` B/A 1.001 (p = 0.035, 81 / 172 errors), Unified Q8_0 `clean`
  1.000 (p = 0.44, 56 errors), Whisper tiny `clean` 1.003 (p = 0.084, 231 errors), Moonshine
  tiny `clean` 0.995 (p = 0.67, 133 errors). Clippy (default and `trit/gpu`), fmt, `trit skill
  --check`, and `bench/paths.py` clean.
- Follow-up verification (`gpt-6.2-sol` medium, including ARM64 QEMU probes and 5-target
  Clippy) flagged three remaining edge cases, all fixed and verified with `FINAL.dll` vs
  `FINAL_v3.dll` (Redux `clean,other` B/A 0.999 p = 0.086, 0/400 differ; Unified Q8_0 `clean`
  B/A 1.001 p = 0.84, 0/200 differ):
  - `src/cpu/kernels.rs`: float-clamped + ordered-masked conversion in `quantize_avx512` and
    `quantize_avx2` (NaN encodes to 0, +Inf to 127, -Inf to -127, matching scalar and NEON);
    `vbslq_f32(vcgtq_f32(abs, vmax), abs, vmax)` in `quantize_neon` so signaling NaNs never
    erase finite peaks.
  - `src/cpu/activation.rs`: `vbslq_f32` with `vcgeq_f32`/`vcleq_f32` in NEON `exp`/`exp4`
    so both quiet and signaling NaNs clamp to `LOW` like x86 and scalar.
  - `src/cpu/mod.rs`, `src/cpu/team.rs`: Windows multi-group `GetProcessGroupAffinity`
    filtering + `SetThreadGroupAffinity` `OneCache` pinning; Linux >64-CPU L3 domain
    selection + 16-word `sched_getaffinity`/`sched_setaffinity` pinning up to 1024 CPUs
    (both `set_affinity` and `set_affinity_cpus`); Android `TRIT_THREADS` checks speed-tier
    heterogeneity across all CPUs when unpinned.
  - Follow-up fixes (`81c779b`, `0686d8e`): preserve host multi-group affinity on Windows
    by pinning worker threads only, reject mixed-group masks with `TRIT_FAST_CORES=1`,
    and save/restore the full 16-word Linux/Android CPU mask on `team::enter`. Verified
    PASS by `gpt-6.2-sol` (medium) across all five targets.

### Pass 2: Subsampling buffer/bandwidth fusion, Whisper prompt fusion, and zero-copy beam logits (`0686d8e..b08b70e`)

Baseline for this pass: `oploop/results/s1122/B0_0686d8e.dll` (`0686d8e`). Note: a background
foreground game was active on this host during parts of Pass 2, so every candidate was verified
in both forward (`A vs B`) and reversed (`B vs A`) A/B orders plus interleaved `kernel_bench`
probes.

#### SI-061a `Buf::scratch` / `Buf::zeroed` `alloc_zeroed` (`vec![0.0; stepped(len)]`)

- Hypothesis: replacing `Vec::with_capacity(stepped(len))` + `resize(len, 0.0)` with
  `vec![0.0; stepped(len)]` avoids single-threaded zeroing of fresh OS segments.
- Result (`B0_0686d8e.dll` vs `B_si061a.dll`, 3 rounds each):
  - Redux `long-clean,long-other`: fwd B/A `0.980` (`p = 6.6e-5`), rev `1.016` (`p = 0.011`).
  - Whisper tiny `clean`: fwd B/A `1.012` (`p = 2.6e-6`), rev `0.941` (`p = 2.2e-31`;
    `SI-061a` +5.9 % slower, wall `8.51 -> 9.02 s`, CPU `134.1 -> 142.9 s`).
  - Moonshine tiny `clean`: B/A `1.001` (`p = 0.42`).
  - Root cause: untouched Windows demand-zero pages faulted concurrently across 16 Whisper
    threads contend on the kernel working-set lock, matching `src/cpu/buf.rs:2-3`.
- Decision: REVERT.

#### SI-061b Fused streaming FastConformer 2D subsampling (`src/models/parts/fastconformer.rs`, `src/cpu/fgemm.rs`, `src/cpu/gemm.rs`, `src/cpu/v2/float.rs`)

- Profile: `prof_K8_redux_long.txt` / `prof_K8_unified_long.txt` showed 102 allocations of
  38 to 49 MB (`3,880 MB`), `268 to 312 ms` in `BufFill`, and `402 to 412 ms` in `pw1`
  (`f32 256 x 256`, 49 to 53 % of floor) from two simultaneous `h2 * w2 * ch` (49.2 MB)
  buffers plus `dw2`/`pw2` (12.3 MB each).
- Hypothesis: stream `conv0 -> dw1 -> pw1 -> dw2 -> pw2 -> transpose` in strips of `h3`
  output rows (`MAX_FUSED_STRIP_ROWS = 16`, `4 * threads` target strips on heterogeneous
  teams and `2 * threads` on homogeneous teams) using 3-row rolling rings (`352 KiB` per
  worker at `pad = 1` and `361 KiB` at `pad = 2` for 128 mels and 256 channels) when `pw1`
  and `pw2` are CPU `F32`/`F16` (`Dense::can_forward_into`, `fgemm::matmul_into_then`).
  Eliminates both 49.2 MB buffers and both 12.3 MB intermediates. Runtime measurements
  below were taken on the Ryzen 9 7950X3D host.
- Result (`B0_0686d8e.dll` vs `B_si061b.dll`, 3 rounds each, 0 differing texts everywhere):
  - Redux `long-clean,long-other` (80 clips, 187 / 479 errors):
    fwd per-clip B/A `0.972` (`p = 2.2e-7`), wall `0.961`, CPU `0.962`, mem `1652/793 -> 1592/692 MB`;
    rev per-clip B/A `1.054` (`SI-061b / B0 = 0.949`, `p = 5.8e-8`), wall `1.055`, mem `1574/694 vs 1657/796 MB` (-101 MB peak WS).
  - Parakeet Unified Q8_0 `long-clean` (40 clips, 120 errors):
    fwd per-clip B/A `0.981` (`p = 0.0044`), wall `0.969`, CPU `0.971`, mem `2046/1323 -> 2035/1214 MB` (-109 MB peak WS).
  - Redux `clean` (200 clips, 81 errors): neutral (`1.007`, `p = 0.31`, wall `0.994`), mem `1500/647 -> 1485/580 MB` (-67 MB peak WS).
- Decision: KEEP (commit `0b60a5e`).

#### SI-062a Cap `fgemm::block_counts` column tasks to `2 * threads` (`4 * threads` heterogeneous)

- Hypothesis: reducing 786 (`51865 / 66`) and 497 (`32768 / 66`) tasks to `2 * threads`
  with `COL_BLOCK`-chunked panel widening cuts atomic claim traffic on `s.claim`.
- Result (`kernel_bench f162` interleaved against unmodified `v2::float` with `COLS = 63`):
  - `51865x384 m=5` (`all`): `v2/fgemm` least `0.910`, median `0.890` (coarse tasks 10 to 12 % slower).
  - `32768x288 m=5` (`one`): `v2/fgemm` least `1.049`, median `0.725` (27 % slower median).
  - `51865x512 m=5` (`all`): `v2/fgemm` least `0.874`, median `0.891`.
  - Root cause: coarse tasks amplify stragglers under OS load and dual-CCD cache asymmetry.
- Decision: REVERT.

#### SI-062b Wider AVX-512 `f16` tiles (`5x4`, `4x4`, `1x8`) + 4-way SIMD reduction (`reduce4`) + `COL_BLOCK = 72`

- Hypothesis: wider `C = 4` tiles for `r = 4, 5` and `1x8` for `r = 1` with bit-exact 4-way
  transpose reduction reduce `x` reloads and reduction instructions on non-power-of-two `k`.
- Result (`kernel_bench f162`, 0 differing bits):
  - `5x4` (`5 + 4 = 9` streams): `v2/fgemm` `0.780 to 0.852` (15 to 22 % slower on `51865x384`,
    `32768x288`, `51865x512`, `2304x288`, `1152x288`) — exceeds 8-way L1D streams.
  - `1x8` (`m = 1`): `1.015 to 1.025` on `51865x384/512`, `0.976` on `32768x288` (bandwidth bound).
- Decision: REVERT.

#### SI-063 Whisper fused SOT + prompt decoder batch (`src/models/families/whisper/{model,mod}.rs`)

- Profile: `prof_K8_whisper_clean.txt` showed 402 calls of `f16 51865 x 384 rows 1` (`151.7 ms`,
  4 % of floor) plus separate `m = 1` and `m = 3` prompt cross-attention (`311.9 ms` thread time)
  and `int8` decoder calls (`52.3 ms`) because `step(sot)` and `feed(prompt)` ran separately.
- Hypothesis: when no dictionary prompt is active and the language is already fixed (or English-only),
  run `[sot, (lang, task), no_timestamps]` in one causal decoder batch (`feed_first_and_last`)
  and project both `sot` (for `no_speech`) and the final prompt row in one `m = 2` call to
  `embed.forward`, reading the 38+ MB token table once instead of twice.
- Result (`B1_si061b.dll` vs `B_si063.dll`, 3 rounds each, 0 differing texts everywhere):
  - Whisper tiny `clean` (200 clips, 231 errors):
    fwd per-clip B/A `0.981` (`p = 6.9e-11`), wall `0.984`;
    rev per-clip B/A `1.019` (`SI-063 / B1 = 0.981`, `p = 1.6e-14`), wall `1.021`.
  - Whisper tiny `other` (200 clips, 487 errors):
    fwd per-clip B/A `0.986` (`p = 3.5e-7`).
- Decision: KEEP (commit `a2e7009`).

#### SI-064 Zero-copy contiguous `beam::search` logits (`src/models/parts/beam.rs`, `whisper/model.rs`, `moonshine.rs`, `canary.rs`)

- Hypothesis: `Whisper::step_beams` and `Moonshine::step_beams` allocate a `beams x vocab` buffer
  (`1.04 MB` / `655 KB`), then copy each row into 5 separate `Buf::scratch(vocab)` buffers on one
  thread (`5.5 GB` memcpy in Whisper `clean`, `3.7 GB` in Moonshine `clean`). Returning the single
  contiguous `Buf` directly to `beam::search`, scoring disjoint rows via `SendPtr`, and dropping
  the buffer before calling `step` eliminates all copies and reuses one L3-warm buffer in place.
- Result (`B2_si063.dll` vs `B_si064.dll`, 3 rounds each, 0 differing texts everywhere):
  - Whisper tiny `clean` (200 clips, 231 errors):
    fwd per-clip B/A `0.964` (`p = 3.2e-24`), wall `0.959`, CPU `0.944`;
    rev per-clip B/A `1.034` (`SI-064 / B2 = 0.967`, `p = 1.1e-20`), wall `1.041`, CPU `1.042`.
  - Moonshine tiny `clean` (200 clips, 133 errors):
    fwd per-clip B/A `0.985` (`p = 2.1e-5`), wall `0.988`;
    rev per-clip B/A `1.017` (`SI-064 / B2 = 0.983`, `p = 0.00014`), wall `1.023`, CPU `1.042`.
- Decision: KEEP (commit `b08b70e`).

#### SI-065 4-way SIMD horizontal reduction (`reduce4`) inside `fgemm::avx512::tile` (`5x3` / `4x3`)

- Hypothesis: replacing 12 scalar `_mm512_reduce_add_ps` reductions on rows `0..4` with 3 `reduce4`
  calls shrinks epilogue overhead for short `k` (`288`, `384`).
- Result (`kernel_bench f162` / `f322`, 0 differing bits): `v2/fgemm` `0.78 to 0.83` (about 20 %
  slower on `51865x384`, `32768x288`, `2304x288`, `1152x288`, `685x128`) due to stack/register
  spills in the non-inlined `#[target_feature]` reduction helper.
- Decision: REVERT.

#### Pass 2 review fixes (`aa66299`)

- Independent review (`gpt-6.2-sol` medium) verified all code paths and flagged zero-channel
  frame-count parity in `Subsampling::fused_convs`, `out_len(0, 1)` underflow, and cache-size
  wording. Fixed by returning `(Buf::scratch(0), h3)` when `h3 > 0` and width or channels are
  zero, rejecting `sub_channels == 0` for `Conv2d` in `Config::parse`, guarding `out_len` with
  `saturating_add` and `padded < 2 => 0`, and stating exact per-worker ring sizes (`352 KiB`
  at `pad = 1`, `361 KiB` at `pad = 2` for 128 mels and 256 channels).

#### Pass 2 cumulative A/B (`B0_0686d8e.dll` vs `FINAL_v4.dll` at `b08b70e`, Ryzen 9 7950X3D)

Only journeys run directly on `FINAL_v4.dll` (note: Parakeet long-clip numbers for `0b60a5e`
appear under SI-061b above; five journeys were re-run on `FINAL_v5.dll` below: Redux
`long-clean,long-other`, Unified `long-clean`, Whisper tiny `clean` and `other`, and
Moonshine tiny `clean`):

| Journey | Per-clip B/A (fwd / rev) | Round wall B/A | Peak WS (A -> B) | Errors (A / B) | Texts differing |
|---|---:|---:|---:|---:|---:|
| Parakeet Redux `clean,other` (400, 1 rd) | 0.963 | 0.939 | 664 -> 586 MB | 81, 172 / 81, 172 | 0 / 400 |
| Whisper tiny `clean` (200, 3 rds) | 0.912 / 0.954 | 0.879 / 0.947 | 254 -> 246 MB | 231 / 231 | 0 / 200 |
| Whisper tiny `other` (200, 3 rds, fwd only) | 1.014 | 1.041 | 231 -> 233 MB | 487 / 487 | 0 / 200 |
| Moonshine tiny `clean` (200, 3 rds) | 0.981 / 0.966 | 0.972 / 0.957 | 245 -> 247 MB | 133 / 133 | 0 / 200 |
| Moonshine tiny `other` (200, 1 rd, fwd only) | 0.991 | 1.000 | 236 -> 236 MB | 374 / 374 | 0 / 200 |

#### Pass 2 cumulative A/B (`B0_0686d8e.dll` vs `FINAL_v5.dll` at `aa66299`+, Ryzen 9 7950X3D)

All rows below were measured directly on `B0_0686d8e.dll` vs `FINAL_v5.dll` (3 rounds each;
note an active foreground game remained running on this host during these runs, causing
round-to-round variance especially on 16-thread Whisper):

| Journey | Per-clip B/A fwd (p) | Per-clip B/A rev -> B/A (p) | Round wall B/A (fwd / rev) | Peak WS (A -> B) | Errors (A / B) | Texts differing |
|---|---:|---:|---:|---:|---:|---:|
| Parakeet Redux `long-clean,long-other` (80) | 0.990 (0.19) | 1.019 -> 0.981 (6.5e-11) | 1.008 / 0.982 | 803 -> 696 MB | 187, 479 / 187, 479 | 0 / 80 |
| Parakeet Unified Q8_0 `long-clean` (40) | 0.978 (5.8e-6) | n/a | 0.951 | 1328 -> 1231 MB | 120 / 120 | 0 / 40 |
| Whisper tiny `clean` (200) | 1.023 (4.1e-8) | 1.020 -> 0.980 (7.6e-7) | 1.031 / 0.986 | 248 -> 253 MB | 231 / 231 | 0 / 200 |
| Whisper tiny `other` (200) | 0.953 (1.9e-31) | 1.045 -> 0.957 (3.4e-29) | 0.953 / 0.962 | 236 -> 233 MB | 487 / 487 | 0 / 200 |
| Moonshine tiny `clean` (200) | 0.999 (0.14) | 1.020 -> 0.980 (3.4e-11) | 1.026 / 0.979 | 239 -> 247 MB | 133 / 133 | 0 / 200 |

Gates verified: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --release -- -D warnings`
(default and `--features trit/gpu`), cross-target Clippy on ARM64 Linux, ARM64/x64 Android, and
ARM64/x64 macOS, `trit doctor`, `trit skill --check skill/SKILL.md --check-docs docs/reference.md --check-catalog site/catalog.json`,
`bench/paths.py` (Redux, Unified Q8_0, Moonshine tiny, Whisper tiny), `TRIT_KERNELS=v2` parity across all four models,
Whisper auto-language and `--dictionary` parity, and Parakeet Redux `f16`/`int8`/`f32` precision parity.

### Memory-latency and macOS / Mac CPU pass (`ac71cef`+)

Motivated by cache-locality / memory-latency principles (eliminating strided cold-key reads,
second full-buffer passes, per-token KV re-allocation, false sharing on contended pool atomics,
and macOS/Apple Silicon page/cache mismatches):

- **Tile-width contiguous attention strips (`src/cpu/fgemm.rs`, `src/layers.rs`)**:
  replaced fixed 32-column AVX-512-only `nn_strips()` with `nn_strip_cols()` returning `32` on
  AVX-512 and `16` on AVX2 and ARM64 NEON (matching each level's tile width so every strip row is
  read sequentially with zero skipped bytes; 32-col strips on AVX2 caused a +7.5 % Whisper regression
  by skipping every other 64-byte line, while 16-col strips cut AVX2 cold cross-attention
  `kernel_bench attention all 5 1500 384 6 4 cold` median from `77.20 us` to `32.60 us`, 2.37x).
- **Fused Int8 bias epilogue across all first-set paths (`src/cpu/int8.rs`)**:
  `Int8::adds_bias()` now covers `Vnni256Vex`, `Vnni256Evex`, `Avx2`, `NeonMmla`, `NeonDot`,
  `Neon`, and `Scalar` in addition to `Vnni512`, eliminating the second memory pass and team
  barrier on biased Int8 layers. Also pooled `Paired.scales` in `PAIRED` on `aarch64` `NeonMmla`.
- **128-byte cache-line padding in `team::Shared` (`src/cpu/team.rs`)**:
  separated `claim`, `done`, `parked`, and read-mostly dispatch atomics (`generation`, `job`,
  `collect_gen`, `rest`, `active`) onto distinct 128-byte lines (covering both 64 B x86 and
  128 B Apple Silicon lines).
- **Single-token `attention_steps` and `F16` matvec routing (`src/models/parts/causal_lm.rs`,
  `src/models/families/moonshine.rs`, `src/cpu/half.rs`, `src/cpu/gemm.rs`)**:
  single-token `CausalLm` / `Moonshine::step` decode uses `attention_steps` (one team step and
  thread-local scratch instead of two `Buf::scratch` pool buffers + two barriers), and
  `Dense::forward` routes `Weights::F16` with `rows == 1 && !relu && k % 16 == 0` through
  `half::matvec_slice` (8-row tiles and `<= 2 * threads` tasks instead of 66-col `fgemm` blocks).
- **Apple Silicon & macOS (`src/cpu/fgemm.rs`, `src/cpu/half.rs`, `src/cpu/kernels.rs`,
  `src/cpu/store.rs`, `src/cpu/team.rs`, `src/locate.rs`, `src/cli/doctor.rs`)**:
  in-tile f16 widening and `5x4` NEON tiles in `fgemm::neon`, `f16x8` (`vld1q_u16` + `fcvtl`/`fcvtl2`)
  and 8-row tiles in `half::neon_rows`, hardware `fcvt` Q8_0 scale rounding on `aarch64`, real
  `sysconf(_SC_PAGESIZE)` (16 KB on Apple Silicon) and `libc::mincore` residency probing in
  `store.rs`, `libc::statfs` `MNT_LOCAL` guard on macOS, 128-byte cache-write alignment (keeping
  64-byte read compatibility), macOS QoS relative-priority preservation, `~/Library/Application Support/TDT/models`
  lookup, and architecture-accurate `trit doctor` scalar warning.
- **Rejected experiments (reverted)**:
  - `Quantized` 4 KB row-stride padding for `k % 2048 == 0`: null (`B/A 0.999`, `p = 0.22` on
    Parakeet Unified Q8_0; `B/A 1.000`, `p = 0.59` on Parakeet Redux).
  - Software `_mm_prefetch` inside `half::avx512_tile`: null (`B/A 1.001`, `p = 0.055` on Redux;
    `B/A 1.002`, `p = 0.08` on S1-mini; Zen 4 hardware stream prefetcher already saturates it).

Cumulative interleaved A/B vs `ac71cef` (`oploop/ab.py`, 3 rounds each, Ryzen 9 7950X3D):

| Journey | A -> B median ms | Per-clip B/A (paired p) | CPU B/A | Errors (A / B) | Texts differing |
|---|---:|---:|---:|---:|---:|
| Parakeet Redux `clean,other` (AVX-512, 400) | 30.2 -> 30.3 | 1.001 (0.027) | 0.971 | 81, 172 / 81, 172 | 0 / 400 |
| Whisper tiny `clean` (AVX-512, 200; 2 sweeps, bimodal) | 36.3 -> 31.8 / 34.3 -> 36.2 | 0.890 / 1.049 | 0.877 / 1.064 | 231 / 231 | 0 / 200 |
| Whisper tiny `clean` (`TRIT_ISA=avxvnni`, 200) | 40.6 -> 35.4 | 0.876 (1.5e-34) | 0.870 | 231 / 231 | 0 / 200 |
| Whisper tiny `clean` (`TRIT_ISA=avx2`, 200) | 54.8 -> 50.8 | 0.935 (5.1e-34) | 0.939 | 228 / 232 | 12 / 200* |
| Moonshine tiny `clean` (`TRIT_ISA=avx2`, 200) | 24.6 -> 22.9 | 0.919 (2.0e-31) | 0.860 | 133 / 133 | 0 / 200 |
| S1-mini `--cleanup` (AVX-512, 62 cases) | 186.4 -> 180.6 | 0.986 (1.6e-11) | n/a | 25 / 25 | 0 / 62 |

`*` AVX2 Whisper tail columns (`1488..1500` of `1500`) now use FMA (`_mm256_fmadd_ps`) instead of
non-FMA scalar, matching AVX-512's `kernel_bench attention` hash (`ca9dcc43d8660296`) bit-for-bit.
ARM64/macOS paths were cross-verified with `cargo clippy --target aarch64-apple-darwin` and
`x86_64-apple-darwin` (`-D warnings`, 0 warnings); native Apple Silicon runtime was not timed on
this Windows host.

### Portable WGSL GPU kernel autoresearch pass (`ac71cef`+)

Applied roofline/timestamp-driven iteration (`TRIT_GPU_PROFILE=1` on RTX 4090 Vulkan, 128 SMs,
49,152 B shared memory, `SHADER_F16`) keeping all WGSL shaders strictly portable across Vulkan,
DX12, and Apple Silicon Metal (`<= 18.4 KB` workgroup storage, well under Metal's 32,768 B limit,
32-thread warp/simdgroup width where applicable, and `unpack` fallback when `SHADER_F16` is absent):

- **Baseline GPU profile (48.4 s clip, RTX 4090 Vulkan):**
  - `parakeet-tdt-0.6b-v3` (F16): `383.2 ms` GPU (`gemm 362.3`, `rel 8.7`, `attn 8.5`), `508.1 ms` wall.
  - `parakeet-redux` (Ternary): `96.5 ms` GPU (`gemm 75.2`, `rel 8.9`, `attn 8.6`), `187.3 ms` wall;
    10.6 s clip `30.6 ms` GPU (`gemm 26.4`, `rel 0.9`, `attn 0.6`).
- **H1 (`tiled_f16.wgsl`, `tiled_f16_unpack.wgsl`, `tiled_f32.wgsl`):** `64x64` (`16x16` threads,
  `4x4` outputs/thread, `BK = 32`, `18,432 B` smem) replacing `16x16` F16/F32 GEMM (`0.6b-v3`
  `gemm` `362.3 -> 40.5 ms`, 8.95x).
- **H2 (`quantize_group128.wgsl` + `tiled_ternary.wgsl`):** decoupled group-128 activation
  quantization into a dedicated 32-thread (1 warp / 1 Apple simdgroup) `vec4<f32>` pass so each
  activation is quantized once instead of once per N-tile, paired with a `32x64` (`16x8` = 128 threads,
  `4x4`/thread, `13,824 B` smem) ternary kernel where each thread decodes 1 `u32` code word (zero
  redundant code/scale loads, 2x more M-tiles on short clips).
- **H3 (`attn_weighted_sum.wgsl`):** tiled `32x64` (`16x16` threads, `BK = 32`, `13,312 B` smem)
  reusing softmax weights across 64 dims and values across 32 queries (`8.6 -> 1.1-1.3 ms`, ~6.6x).
- **H4 (`rel_pos_scores.wgsl`):** tiled `32x64` (`16x16` threads, `BK = 16`, `17,840 B` smem) with
  tail handling for any `hd` and separate `c`/`p` accumulators matching baseline `(c + p) * scale`
  summation order (`8.9 -> 2.1-2.6 ms`, ~3.4x).
- **H5 + H7 (`tiled_f16_vec4.wgsl`, `tiled_f16_unpack_vec4.wgsl`, `tiled_f32_vec4.wgsl`):**
  fast `k % 4 == 0` `32x64` (`16x8` = 128 threads, `4x4`/thread) kernels using 128-bit `vec4<f32>`
  `x` loads, `vec4<f16>` in workgroup storage (`9,216 B` total -> 5 WGs/SM on RTX 4090, 3 WGs/core
  on Metal), and `fma()` (`mad4`) accumulation (`0.6b-v3` 60 s window `gemm` `40.5 -> 25.6-26.8 ms`,
  total GPU `32.0-34.1 ms`, 3 long clips 210.8 s in `0.34 s` = `625x` realtime; `tiled_ternary.wgsl`
  retains `dot()` to stay bit-exact with baseline's group-128 quantized rounding).
- **Rejected experiments (reverted):**
  - **H6 (64-thread `(8, 8, 1)` K-major XOR-swizzled `4x8` GEMM):** regressed `gemm` by +22 to +73 %
    (`29.5 -> 40.1 ms` long, `17.0 -> 29.6 ms` short on `0.6b-v3`) because 2 warps/WG left half of
    each 4-scheduler SM idle on short/medium clips and added global-load transpose overhead.
  - **Dropping group-128 quantization on GPU ternary:** degraded `parakeet-redux` accuracy
    (`clean 81 -> 82`, `other 172 -> 177`, 19/400 diffs) because Redux is QAT-trained with group-128
    activation quantization.
- **Adversarial audit & safety fixes (`src/gpu/mod.rs`):** replaced WGSL `select(..., buf[idx], cond)`
  with `if (cond)` across all tiled shaders (preventing unconditional OOB reads on the 16-byte dummy
  bias buffer and edge rows), added `gpu_pipelines_and_edge_shapes` testing `f32`, `f16`, and
  `ternary` across `k % 4 == 0` and `k % 4 != 0` odd shapes, all 4 `(bias, relu)` flags, `-0.0`,
  all-zero rows, and pooled buffer reuse.

Interleaved end-to-end GPU A/B vs baseline (`oploop/ab.py`, `TRIT_DEVICE=gpu`, 3 rounds each, RTX 4090 Vulkan):

| Journey | A -> B median ms | Per-clip B/A (paired p) | Round wall s (A -> B, B/A) | Errors (A / B) | Texts differing |
|---|---:|---:|---:|---:|---:|
| Parakeet TDT 0.6B v3 `long-clean` (40) | 696.6 -> 146.3 | 0.206 (1.8e-12) | 28.67 -> 6.02 (0.210) | 164 / 164 | 0 / 40 |
| Parakeet TDT 0.6B v3 `clean` (200) | 61.0 -> 23.9 | 0.386 (3.0e-34) | 13.95 -> 5.21 (0.374) | 61 / 61 | 0 / 200 |
| Parakeet Redux `long-clean` (40) | 213.8 -> 135.5 | 0.621 (2.7e-09) | 8.76 -> 5.64 (0.644) | 184 / 184 | 0 / 40 |
| Parakeet Redux `clean,other` (400) | 24.5 -> 22.0 | 0.891 (2.7e-51) | 10.60 -> 9.20 (0.868) | 81, 172 / 81, 172 | 0 / 400 |
| Whisper tiny `clean` (200) | 72.7 -> 58.0 | 0.791 (1.4e-34) | 15.08 -> 12.18 (0.808) | 227 / 227 | 0 / 200 |
| Moonshine tiny `clean` (200) | 21.6 -> 18.9 | 0.869 (4.5e-33) | 5.69 -> 4.90 (0.862) | 133 / 133 | 0 / 200 |

### Cross-platform CPU kernel autoresearch pass (`ac71cef`+)

Roofline-driven CPU optimization pass (`--features profile` on Ryzen 9 7950X3D across AVX-512,
`TRIT_ISA=avxvnni`, and `TRIT_ISA=avx2`, plus macOS `aarch64-apple-darwin` and
`x86_64-apple-darwin` cross-compiled with `clippy -D warnings`):

- **C1 (`src/cpu/kernels.rs`, `src/cpu/isa.rs`):**
  - AVX2 ternary (`avx2_tile`): replaced per-`k4` `vpmaddwd + vpaddd` with overflow-free `i16`
    group accumulation (`|sum| <= 32 * 508 = 16,256 <= 32,767`, 1 `vpmaddwd` per 128-value group)
    and 2-block x 4-frame tiles (`14 <= 16` YMMs), plus SIMD horizontal reductions in `quantize_avx2`.
  - AVX-VNNI 256-bit ternary (`Isa::AvxVnniVex`, `Isa::AvxVnniEvex`): added 2-block x 4-frame
    256-bit `vpdpbusd` ternary paths (`36.0 ms` vs `58.1 ms` pre-change AVX2 on `parakeet-redux`
    for Intel 12th/13th/14th/Core Ultra CPUs without AVX-512).
  - AVX-512 ternary (`vnni_tile`): kept spill-free `F = 6` (`30 <= 32` ZMMs), pre-loaded `-q.sums`,
    held all 8 ZMM vectors in registers for 128-value `quantize_avx512`, and replaced fixed
    8-row `Quantized::grouped` chunking with balanced thread partitioning.
  - Apple Silicon / ARM64 ternary (`Isa::NeonMmla`, `neon_tile`, `quantize_neon`): added Armv8.6
    `smmla` ternary path (`[n/8][k/32][4][16]` 2-bit layout, `P = 4` = 8 frames, reusing
    `int8::paired`), widened `sdot`/NEON ternary tiles from `F = 4` to `F = 8`, and 4-way unrolled
    `quantize_neon`.
- **C2 (`src/cpu/fgemm.rs`, `src/cpu/half.rs`):**
  - Bit-exact vectorized horizontal reductions: `hsum4` using base `avx512f` `_mm512_extractf64x4_pd`
    (fixing an initial `_mm512_extractf32x8_ps` `avx512dq` mismatch caught via `--emit=asm` that
    had emitted 152 out-of-line `call` + `vzeroupper` pairs), AVX2 `hsum4` (also removing stack
    store-load stalls in `half::avx2_tile`), and ARM64 NEON `vpaddq_f32` + `vst1q_f32` in
    `fgemm::neon::tile` and `half::neon_tile`.
  - Widened `fgemm::avx512` to `4x4` and `5x4` tiles when `!k.is_multiple_of(512)` (no 4 KB L1d
    set aliasing on `k = 128, 256, 288, 384`).
  - Added `12x32` (`pair_full::<12>`, 27 ZMMs) and `6x64` (`quad::<6>`, 29 ZMMs) broadcast tiles
    in `fgemm::nn_avx512` and explicit `vld1q_dup_f32` in `fgemm::nn_neon`.
- **C3 + C5 (`src/cpu/int8.rs`):**
  - Replaced runtime-bounded `vnni256_task!` with `const F` 2-block x 4-frame `define_vnni256!`
    tiles (`11 <= 16` YMMs) + 2-chain single-frame fast path + L1d K-blocking (`K_BYTES = 1024`,
    16 KB weights) for `k >= 2048`.
  - Widened `int8::avx2_tile` to 2-block x 4-frame (`15 <= 16` YMMs).
  - Added L1d-resident K-blocking (`K_BYTES = 512`, 16 KB weights, `STRIP = 48`) to `Int8::vnni_task`
    for `k >= 1024` (`const FIRST/LAST` zero-branch tiles, bit-exact group order).
  - Widened ARM64 `int8::mmla_task` (`P = 4` = 8 frames) and `int8::neon_task` (`F = 8`) for
    `group >= 128`.
  - Added path-aware inline thresholds (`1M` MACs on VNNI-512, `500K` on VNNI-256/`i8mm`, `250K`
    otherwise) so Whisper's `384x384 x 5` products run inline instead of waking 16 threads.
- **C4a + C5 (`src/cpu/activation.rs`, `src/layers.rs`, `src/models/parts/fastconformer.rs`):**
  - Interleaved `exp4` inside `avx512::exp_sums`, replaced closure in `avx512::columns` with a
    macro, added 2-wide `avx2::compute2`/`exp2`, 4-way `avx2::max` and `neon::max`, and 4-way
    `Op::Gelu` in `neon::compute4`.
  - Balanced task chunking (`balanced_rows`/`balanced_chunk`, capping to `2 * threads` or
    `4 * threads` on heterogeneous CPUs), removed single-threaded `Buf::zeroed` in
    `Block::convolution`, added `multiversion!` on attention bias/position-scale, softmax scaling,
    and elementwise ops, plus 8-frame blocked `v_t` transpose and sequential-store `fused_convs`
    transpose.
- **Rejected experiments (reverted):**
  - `F = 10` in AVX-512 ternary `vnni_tile` (`+2.0%` wall regression from spilling 20 `acc` ZMMs
    per group).
  - K-blocking in AVX-512 ternary `vnni_task` (`+0.8%` on `long-clean` because 2-bit weights
    already fit in L2).
  - Raising `fgemm::MIN_COL_WORK` from `32_768` to `131_072` (`+3.6%` on `moonshine-tiny` AVX2
    by under-utilizing threads on `288x288 x 5`).

Cumulative interleaved end-to-end CPU A/B vs pre-change baseline (`oploop/ab.py`, `TRIT_DEVICE=cpu`,
3 rounds each, Ryzen 9 7950X3D):

| Journey | ISA | A -> B median ms | Per-clip B/A (paired p) | Round wall s (A -> B, B/A) | CPU s (A -> B, B/A) | Errors (A / B) | Texts differing |
|---|---|---:|---:|---:|---:|---:|---:|
| Parakeet TDT 0.6B v3 `clean` (200) | `avxvnni` | 46.9 -> 35.0 | 0.743 (1.4e-34) | 12.16 -> 9.00 (0.740) | 97.8 -> 71.5 (0.732) | 58 / 58 | 0 / 200 |
| Parakeet Redux `clean` (200) | `avx2` | 58.1 -> 45.8 | 0.798 (1.4e-34) | 14.80 -> 11.60 (0.784) | 118.9 -> 93.5 (0.787) | 81 / 81 | 0 / 200 |
| Parakeet TDT 0.6B v3 `clean` (200) | AVX-512 | 34.4 -> 33.5 | 0.932 (1.2e-14) | 8.78 -> 8.56 (0.974) | 70.0 -> 68.2 (0.975) | 58 / 58 | 0 / 200 |
| Parakeet Redux `long-clean,long-other` (80) | AVX-512 | 456.6 -> 443.2 | 0.968 (5.1e-13) | 39.54 -> 37.99 (0.961) | 314.9 -> 302.5 (0.961) | 187, 479 / 187, 479 | 0 / 80 |
| Moonshine tiny `clean` (200) | `avx2` | 22.9 -> 22.0 | 0.965 (8.5e-28) | 5.94 -> 5.75 (0.967) | 46.8 -> 45.8 (0.979) | 133 / 133 | 0 / 200 |
| Parakeet TDT 0.6B v3 `clean` (200) | `avx2` | 76.4 -> 73.6 | 0.968 (2.8e-24) | 19.41 -> 18.92 (0.975) | 154.1 -> 151.6 (0.984) | 59 / 59 | 0 / 200 |
| Moonshine tiny `clean` (200) | AVX-512 | 18.0 -> 17.0 | 0.979 (1.9e-20) | 4.59 -> 4.50 (0.980) | 36.8 -> 36.4 (0.987) | 133 / 133 | 0 / 200 |
| Parakeet Redux `clean,other` (400) | AVX-512 | 30.2 -> 29.8 | 0.983 (3.0e-24) | 15.40 -> 15.25 (0.990) | 124.2 -> 122.4 (0.985) | 81, 172 / 81, 172 | 0 / 400 |
| Parakeet 110M Q8_0 `clean` (200) | AVX-512 | 11.1 -> 11.3 | 0.987 (0.04) | 2.87 -> 2.91 (1.014) | 22.9 -> 22.6 (0.989) | 91 / 91 | 0 / 200 |
| Whisper tiny `clean` (200)* | AVX-512 | 36.5 -> 32.3 | 0.902 (6.4e-34) | 7.90 -> 6.93 (0.878) | 124.4 -> 109.5 (0.880) | 231 / 231 | 0 / 200 |

(*`whisper-tiny` runs `Spread::AllCores` across both CCDs of the 7950X3D and exhibits bimodal
~32 ms vs ~36 ms rounds depending on calling-thread CCD placement; best-round medians were
32.6 ms A vs 31.9 ms B. Apple Silicon ARM64 `i8mm`/`sdot`/NEON changes were verified via
cross-target `aarch64-apple-darwin` Clippy `-D warnings` and were not timed on Mac hardware.)

#### Follow-up CPU pass (`C6b` + `C8-half`)

- **C6b (`src/cpu/fgemm.rs`):**
  - Widened AVX-512 `fgemm::avx512` to `6 x 4` tiles (`29 <= 32` ZMMs, cutting weight loads and
    f16 conversions by 33 %) when `!k.is_multiple_of(512)` with runt-free tail stepping
    (`m = 16 -> 6,6,4`, `m = 32 -> 6,6,6,6,4,4`), folded `avx512::hsum4` in 512-bit with base
    `avx512f` `vshuff32x4` (verified 0 out-of-line SIMD calls across all 46 `fgemm` functions in
    `--emit=asm`), widened `nn_avx512::columns12` `single`/`half` tails to `by_rows12!`, widened
    ARM64 `fgemm::neon` to `6 x 4` (`29 <= 32` NEON regs), and used `vld1q_dup_f32` in
    `nn_neon::tile8`/`tile4`.
  - Interleaved A/B vs pre-C6 baseline (`oploop/ab.py`, `TRIT_DEVICE=cpu`, 3 rounds, 0 diffs):
    - `moonshine-tiny` `clean` (200, AVX-512): `18.0 -> 17.3 ms`, per-clip B/A `0.947` (`p = 3.7e-16`),
      wall B/A `0.965`, CPU B/A `0.954`, errors `133 / 133`, `0 / 200` diffs.
    - `parakeet-110m-q8` `clean` (200, AVX-512): `11.0 -> 10.9 ms`, CPU B/A `0.929` (`22.6 -> 21.0 s`),
      errors `91 / 91`, `0 / 200` diffs.
    - `parakeet-redux` `long-clean` (40, AVX-512): wall B/A `0.977` (`19.58 -> 19.14 s`), CPU B/A
      `0.976` (`155.9 -> 152.1 s`), errors `187 / 187`, `0 / 40` diffs.
- **C8-half (`src/cpu/half.rs`):**
  - Widened `half::avx2_rows` to 8 rows (`10 <= 16` YMMs, dropping to 4 on 4 KB f16 row strides)
    with two `avx2_hsum4` vector stores.
  - Interleaved A/B vs C6b (`TRIT_ISA=avx2`, `TRIT_DEVICE=cpu`, 3 rounds, 0 diffs):
    - `parakeet-redux` `clean` (200, `avx2`): `44.8 -> 44.2 ms`, per-clip B/A `0.990` (`p = 8.8e-14`),
      wall B/A `0.971` (`11.71 -> 11.37 s`), CPU B/A `0.962` (`92.8 -> 89.3 s`), errors `81 / 81`,
      `0 / 200` diffs.
    - `s1-mini` `--cleanup` (62, `avx2`): per-clip B/A `0.996` (`p = 0.0024`), errors `25 / 25`,
      `0 / 62` diffs.
- **Rejected experiments (reverted):**
  - Capping `fgemm::block_counts` to `threads` / `2 * threads` when `no_panel`: `+11.5%` regression
    on `moonshine-tiny` (`p = 9.1e-31`) from straggler tail latency under coarse waves.
  - C7 (`src/layers.rs` inlining `attention_steps` `<= 65,536` MACs, strided `V` read, and
    splitting `HeadMajor::new`): regressed `moonshine-tiny` (`+3.4%` AVX-512, `+5.0%` AVX2) and
    `whisper-tiny` (`+2.8%` AVX-512) because spinning workers beat single-threaded softmax+matmul
    and strided `V` touched 8x more cache lines.
  - C8 `Int8::vnni_task` `F = 4` / `K_BYTES = 1024` for `k % 4096 == 0` and disabling K-blocking
    for `k < 2048` and `Q8_0`: regressed `parakeet-tdt-0.6b-v3` (`+3.6%`, `p = 1.8e-13`) and
    `parakeet-110m-q8` (`+1.3%`, `p = 9.2e-09`, CPU `+7.8%`), confirming `K_BYTES = 512` + `F = 6`
    is faster across all `k >= 1024` shapes.

#### Frontend and voice pass (`C9` + `C10`)

- **C9 (`src/audio/mel.rs`):**
  - Replaced the 512-point radix-2 complex FFT with a 256-point radix-4 real-to-complex FFT
    (`Rfft512`, full `f64` precision, contiguous stage twiddles, base-4 digit-reversal packing) and
    blocked per-bin `normalize` in 16-mel contiguous cache-line blocks in exact frame order with
    `balanced_rows` and `multiversion!` loops.
  - Interleaved A/B vs C8-half (`oploop/ab.py`, `TRIT_DEVICE=cpu`, 3 rounds, 0 diffs):
    - `parakeet-110m-q8` `clean` (200, AVX-512): `11.7 -> 11.3 ms`, per-clip B/A `0.978`
      (`p = 1.4e-04`), wall B/A `0.967` (`2.91 -> 2.82 s`), errors `91 / 91`, `0 / 200` diffs.
    - `parakeet-redux` `clean` (200, AVX-512): `32.9 -> 31.4 ms`, per-clip B/A `0.971`
      (`p = 2.8e-05`), errors `81 / 81`, `0 / 200` diffs.
    - `parakeet-tdt-0.6b-v3` `clean` (200, AVX-512): `33.4 -> 32.7 ms`, per-clip B/A `0.955`
      (`p = 1.3e-20`), wall B/A `0.991`, errors `58 / 58`, `0 / 200` diffs.
    - `parakeet-redux` `long-clean` (40, AVX-512): best round `477.3 -> 453.7 ms`, CPU
      `157.0 -> 152.2 s`, per-clip B/A `0.779` (`p = 1.8e-11`), errors `187 / 187`, `0 / 40` diffs.
- **C10 (`src/tts/conv.rs`, `src/audio/stft.rs`):**
  - Transposed `Depthwise` and `DepthwiseUpsample` weights to tap-major `[tap][channel]` with
    `multiversion!` leaky/bias/weighted-add/gather helpers, parallelized `Stft::forward` with
    `balanced_rows`, and reordered `istft_frame_add` to read contiguous `[bin][n]` table rows.
  - Interleaved synthesis-only A/B via `trit.Voice` (5 sentences, `seed = 7`, 3 rounds):
    - `kokoro-82m` (`af_heart`): `2886.4 -> 2794.2 ms` (B/A `0.968`, `-3.2%`), bit-exact
      (`max_diff = 0.0`, `SNR = inf dB`).
    - `mms-tts-eng` (VITS): `1728.6 -> 1682.2 ms` (B/A `0.973`, `-2.7%`), bit-exact
      (`max_diff = 0.0`, `SNR = inf dB`).
- **Rejected experiment (reverted):**
  - C11 (`src/cpu/half.rs` `HalfTransposed` column-major sparse `joint.head` skipping ReLU zeros):
    not significant on `parakeet-redux` AVX-512 (`B/A 0.999`, `p = 0.25`), regressed
    `parakeet-redux` AVX2 (`+2.4%`, `p = 1.1e-05`, wall `+3.1%`, CPU `+3.9%`), and on
    `parakeet-tdt-0.6b-v3` lost two of three rounds (`32.9 -> 33.7 ms`, `33.6 -> 34.3 ms`) with
    overall B/A skewed by a single A round spike (`39.1 ms`). Reverted cleanly.

#### S1-mini cleanup thread spread

Keep `Spread::AllCores` for S1-mini. The 151,936 by 1,024 token table streams
148.4 MiB per generated token. The earlier profile measured 499.9 ms for 164
table products, or about 51 GB/s for the weight reads alone. More cores can
service those reads on the two-CCD Ryzen 9 7950X3D. The fused Q8 matrix-vector
trial did not improve S1-mini on this host and was reverted.

The release FFI comparison used `oploop/ab.py s1-mini ... --cleanup --rounds 5`
on Windows, with one cache domain for A and all physical cores for B. Each
round used 62 cases. The keep criteria were consistent round medians, paired
`p < 0.01`, and exact text parity.

| ISA | A median and range (ms) | B median and range (ms) | Per-case B/A | Paired p |
|---|---:|---:|---:|---:|
| AVX-512 | 189.3 (186.8 to 200.9) | 173.0 (170.4 to 176.5) | 0.909 | 7.6e-12 |
| AVX2 | 202.2 (195.4 to 204.2) | 175.9 (170.0 to 179.5) | 0.875 | 7.6e-12 |

Each of the 620 outputs per ISA matched its baseline case byte for byte.
Each round had 25 differences from the reference text on both sides.
Raw samples are in `target/io3-s1-avx512.json` and `target/io3-s1-avx2.json`.
The cleanup benchmark records wall time. The CPU-time cost and performance
on other processor topologies are unmeasured.

The review fixed the ARM64 f16 register constraint, GPU ternary fallback
quantization, first touch of mapped weights, and STFT worker allocations.
Revyl's virtual Apple M5 Pro passed the release build, Clippy, and 18 unit
tests. Moonshine tiny produced the same text on the default, scalar, NEON,
dot-product, and one-thread CPU paths. Parakeet Redux produced the same
text on CPU and Metal on all three clips. The Metal fallback regression
test passed. These are functional checks. They do not measure Mac speed.
Intel macOS passed release Clippy for `x86_64-apple-darwin` on the same VM.

Windows passed release Clippy, 18 unit tests, the Moonshine CPU path check,
and 150 Moonshine file mutations. Kokoro and VITS each wrote a byte-identical
WAV for the same passage and seed before and after the review fixes.

The Windows FFI Redux rerun used `runtimes.read_clip` and
`whisper-normalizer` 0.1.12. CPU and Vulkan both met the error totals of
81, 172, and 34 on clean, other, and tech. The before and after builds
matched on all 440 clips on each device in the repeat run. CPU and Vulkan
differed on 17 clips in both builds. The first pass had one additional
Vulkan capitalization difference on `4077-13751-0003.wav`. It did not
recur in 24 calls per binary on that clip or in the repeat run.

#### Batch query heads in decoder attention

S1-mini has 16 query heads and eight key/value heads. Batch both queries
that use one cache head in `attention_steps`. This lets the existing matrix
kernels reuse the packed keys and values without changing the cache format
or the number of worker jobs. In the previous profile, step attention took
123.7 ms of 2,341 ms, about 5%. The experiment uses the all-core build as
the control, with the 62 cleanup cases and five rounds per build per pass.
Keep the change only if the repeat comparison confirms a latency gain and
all outputs match byte for byte.

| Pass | Control median and range (ms) | Batch median and range (ms) | Median paired latency change | Paired p |
|---|---:|---:|---:|---:|
| AVX-512, control first | 172.9 (163.8 to 177.8) | 167.5 (166.5 to 181.5) | -0.85% | 0.0012 |
| AVX-512, batch first | 165.3 (163.6 to 172.3) | 168.3 (166.3 to 172.7) | +0.35% | 0.058 |
| AVX2, control first | 170.8 (169.4 to 173.8) | 170.6 (169.8 to 170.8) | +0.25% | 0.0098 |

Reverted the change. The AVX-512 gain did not repeat in reverse order.
AVX2 regressed on the paired measure. All 1,860 outputs matched their
control case byte for byte. Raw samples are in `target/io2-s1-avx512.json`,
`target/io2-s1-avx512-reverse.json`, and `target/io2-s1-avx2.json`.

#### Windows Vulkan: Whisper turbo Q8 GPU readback

Control: `da68f743` plus the existing quiet-speech and deferred-upload patch,
release binary SHA-256 `8fabdf20e1afa9c696fb9997a10dc09944b3a37ff9f95a1bcaa636a55389e65d`.
Keep those changes separate. The earlier profile took 13,165 ms for 11
transcriptions, with 2,571 ms in attention and 997 ms in decoder steps.
Even eliminating all other work cannot remove those stages. The profile
records about 3.7 GB allocated per call. `Gpu::forward` materializes every
mapped product as a `Vec` and then copies it into the CPU buffer pool.
For 32 encoder layers, 1,500 rows and 1,280-wide states, QKV, attention
projection and FFN outputs total 32 * 1500 * 1280 * (3+1+4+1) * 4 =
2.21 GB per call. At an assumed 50 GB/s payload copy rate, bypassing one
copy could save roughly 44 ms. This is an estimate, not a measured ceiling.
Rank this ahead of keeping intermediates on the GPU: it tests the copy
cost without changing shader math or device policy.

Gate: eight alternating paired blocks, an excluded warm-up, exact transcript
and filename parity, zero CLI/fallback errors, at least 2% lower median
block time, paired two-sided sign test p < 0.01, no accuracy loss. Run A/A
first. If median absolute paired noise exceeds 2%, do not rank candidates
with this runner until it is repaired. Keep the existing power profile.

| Warm journey (ms, median of block medians) | Control (range) | Direct (range) | Paired result |
|---|---:|---:|---|
| CLI A/A, same binary, 8 blocks | 1340 (1322-1369) | 1347 (1300-1365) | median absolute noise 1.21% |
| CLI A/B, 8 blocks | 1369 (1356-1382) | 1240 (1169-1262) | -9.52%, sign p=0.0078125 |
| CLI reversed, 8 blocks | 1363 (1299-1384) | 1254 (1237-1278) | about -8.2%, sign p=0.0078125 |
| `ab.py`, FFI, tts16, 5 blocks | 1315.6 (1250.4-1327.0) | 1217.7 (1203.4-1223.5) | median per-clip B/A 0.923, signed-rank p=0.000031 |

**Keep the direct mapped copy.** All measured CLI transcripts matched.
The FFI benchmark scored two word errors per pass on both builds. Median
round CPU seconds fell from 179.8 to 173.2; private/peak working set was
3847/1531 vs 3863/1537 MiB. This is a latency win, not a footprint claim.
The isolated release build passed all 18 library tests including GPU edge
shapes and release workspace Clippy with warnings denied, as did the control.
All 500 Parakeet v3 transcripts, all seven quiet French Whisper transcripts,
and three long-dictionary outputs matched the control byte for byte.

The cost exceeded the initial copy-only estimate. On four matching warm
clips the earlier profile allocated 3.47-3.73 GB per call; the direct build
allocated 1.11-1.16 GB. These are allocation totals, not live memory. The
profile does not separate copy time from allocator and page costs. After
the change, zero fill took 92.8 ms in 6329.5 ms (1.47%), so removing even
all zero fill cannot meet this journey's 2% gate. CPU attention took 1097 ms
(17.3%); measuring the transfer and kernel time for a resident encoder is
the next larger experiment. This is not a three-rejection plateau.

Windows 11, Ryzen 7950X3D, RTX 4090 Vulkan 621.01, AC, unchanged HiOS
power plan. One benchmark job at a time, normal desktop activity. Both
orders use the same binary pair. No Metal measurement, p99 claim, or
device-default change. Raw CLI and FFI samples: `target/independent-eval/`
`oploop-aa.json`, `oploop-copy-ab.json`, `oploop-copy-reverse.json`,
and `oploop-copy-ffi.json`.

Full-length check: the same 30-minute recording gave identical text and
75 errors over 5,043 reference words. One call per build took 113.1 and
106.1 seconds, with 1,625 and 1,506 MiB peak working set. Both used a
1,569 MiB increase in device VRAM. This was a stability check, not a
latency distribution. No Metal qualification was run.
One kept change, zero rejected candidates, zero invalid trials; no host
settings changed or services left running.

Clean qualification: archive of `8186b80`, new empty Cargo target directory,
locked release GPU build, binary SHA-256 `e721b6610c3a0a8f93182fafb10908b81e7bfb1381192bd8150e49603947b4f7`.
The clean commit does not include the working tree's quiet-speech or
deferred-upload patches. Against pristine `da68f743`, the clean CLI won
8/8 blocks: 1386.0 (1315.4-1394.6) vs 1289.5 (1218.7-1307.1) ms,
median paired change -7.06%, p=0.0078125. Against the combined candidate,
1267.7 (1250.2-1297.2) vs clean 1288.8 (1258.9-1311.8) ms, paired
+2.15%, p=0.73. That misses the 2% parity target; these results support
the isolated speedup against upstream but not equivalence to the combined
build. Both comparisons matched every transcript. The integrated working
tree also passed the release workspace build, all 18 release GPU library
tests, release Clippy, and CPU-only `cargo check`.

Concurrent soak: two clean CLI processes each transcribed the same 30-minute
file. Both matched the single-process control exactly with zero CLI errors
and no fallback logs. Both finished in 187.1 s total. Sampled every 50 ms:
combined private commit peaked at 6898 MiB (guard 10240), working set at
3105 MiB, device-wide VRAM increase at 3356 MiB (guard 6144). This checks
two processes, not concurrent requests within one model instance. Raw
samples: `oploop-copy-clean-{cumulative,parity}.json` and
`oploop-soak-summary.json` in `target/independent-eval/`.

### 2026-11-29: Whisper GPU-resident feed-forward pair - rejected

Control: working tree at `8f4ddfe`, including the pending quiet-speech and
deferred decoder upload changes. RTX 4090, Vulkan, Ryzen 7950X3D, Windows;
forced GPU, Whisper large-v3-turbo Q8_0 GGUF. Ran the same two projection
kernels with WGSL GELU between them; only the final projection came back to
the CPU. Eight alternating warm CLI blocks, five English clips per side:
median of round p50s 1333.6 ms (1223.8-1360.0) vs 581.7 ms (576.4-597.3);
pooled means 1300.9 vs 582.5 ms. Paired reduction 55.9%, sign-test p=0.0078;
all timing transcripts matched, no fallback. No app tail, p99 or Metal timing.

The 200 French FLEURS clips rejected the change: six transcripts differed,
although word errors fell from 304 to 303 of 5300 and neither build returned
empty text. Replacing the shader exponential with the CPU polynomial left four
of those six texts different; refining the reciprocal left three. These are
focused retests, not new full-set measurements. Reverted all three variants;
no change to automatic GPU selection. English 300 not run after the French
gate failed. Raw results in `target/independent-eval/`: `ffn-ab.json`,
`ffn-all-fr-{ffn-control,resident}.json`, `ffn-{poly,refined}-changed.json`.

### 2026-11-29: GPU upload buffer reuse (kept) and host attention batching (rejected)

Control: working tree at `8f4ddfe` with the pending quiet-speech and deferred
decoder-upload edits (`trit-upload-A.exe`, SHA-256
`7dff628bb4dc49a94c4b2c5d2fa9a57e936f090253d35243eaec30be434494eb`).

#### G1: Persistent mapped GPU activation upload buffer (`src/gpu/mod.rs`) - kept

A Whisper large-v3-turbo encoder window uploads 32 x 1500 x 1280 x (1+1+1+4) x 4
= 1.72 GB across 128 dense projections. `queue.write_buffer` suballocated fresh
staging memory and submitted separate pending-write command buffers on each
call. `Pool::write_activation` reuses one `MAP_WRITE | COPY_SRC` buffer (power
of two, `1..=32 MiB`) inside the compute command encoder via
`copy_buffer_to_buffer` and `map_buffer_on_submit` guarded by an `AtomicBool`
completion flag, falling back to `queue.write_buffer` outside `1..=32 MiB` or
while unmapped, and dropping the buffer on `trim()` or readback error. Candidate
binary `trit-upload-final.exe` SHA-256
`6d36469b88e520ec6fd0643bba1311ca81eaeb756270c23e0d5ddf788d9e0b62`.

| Warm journey (RTX 4090 Vulkan, Whisper turbo Q8_0) | Control (range) | Upload reuse (range) | Paired result |
|---|---:|---:|---|
| CLI A/B, quiet host, 8 blocks (`upload-ab-quiet.json`) | 1398.8 ms (1385.6-1449.5) | 723.3 ms (717.6-817.7) | B/A 0.5189 (-48.11%), 8/8 blocks, sign p=0.0078125 |
| CLI reversed, quiet host, 8 blocks (`upload-reverse.json`) | 1473.5 ms (1360.8-1519.5) | 765.5 ms (738.2-778.8) | upload/control 0.5189 (-48.11%), 8/8 blocks, sign p=0.0078125 |
| CLI A/B, loaded host, 8 blocks (`upload-ab.json`) | 1726.5 ms (1314.7-1864.7) | 843.4 ms (709.6-979.6) | B/A 0.5471 (-45.29%), 8/8 blocks, sign p=0.0078125 |
| `ab.py`, FFI, `tts16`, 5 rounds (`upload-ffi.json`) | 1466.1 ms (1347.0-1493.3) | 736.1 ms (695.1-894.0) | per-clip B/A 0.5261 (-47.39%), Wilcoxon p=3.05e-5 |

All CLI and FFI transcripts matched byte for byte. `upload-ffi.json` scored 2
word errors per pass on both builds (0/16 texts differing), median round CPU
seconds 191.2 -> 184.7, private / peak working set 3805/1516 vs 3805/1555 MiB.
`upload_quality.py` confirmed exact byte-for-byte parity on all 200 French
FLEURS Whisper clips (304/5300 errors, 0 empty), all 300 English LibriSpeech
Whisper clips (126/6283 errors, 0 empty), all 7 quiet French clips, and all 500
Parakeet v3 clips (118/6283 EN, 303/5300 FR). Warm profile allocations per call
fell from 3.47-3.75 GB (`profile-whisper-gpu.log`) to 1.18-1.45 GB
(`profile-g1-whisper-gpu.log`).

Clean qualification: archive of `8f4ddfe` plus only the `src/gpu/mod.rs` upload
reuse patch (`target/independent-eval/upload-clean-src`), locked release GPU
build (`trit-upload-isolated.exe`, SHA-256
`92966b5e15a1a244f0170e655b17b5a35c76af1d66dbfb5fe25ecd10247c5225`), 19/19
library tests (including `large_uploads_reuse_only_completed_mappings`) and
workspace release Clippy (`-D warnings`) passing.
- Cumulative vs pristine `da68f743` (`upload-clean-cumulative.json`, 8 blocks):
  1778.3 ms (1608.1-2110.0) vs 959.2 ms (776.2-971.7), 8/8 blocks, median B/A
  0.5041 (-49.59%), sign p=0.0078125.
- Parity vs combined working-tree build (`upload-clean-parity.json`, 8 blocks):
  774.6 ms (756.8-923.8) vs clean 808.2 ms (763.9-878.0), median B/A 1.0426
  (+4.26%, sign p=0.289); the clean commit omits the uncommitted quiet-speech
  and deferred decoder-upload edits.
- Concurrent 30-minute soak (`oploop_soak.py`): two simultaneous clean CLI
  processes both matched the single-process transcript exactly with empty error
  logs in 142.5 s total (vs 187.1 s at `8186b80`); combined peak private commit
  6985 MiB (guard 10240), working set 3184 MiB, device VRAM delta 3439 MiB
  (guard 6144). No Metal measurement or `Device::Auto` change.

#### C1: Host attention 4-block query batching (`src/layers.rs`) - rejected

Grouping four 64-row query chunks per `attention_with` task when `chunks >= 8`
preserved `kernel_bench` hashes (`412f73878f393873` on 1500x1500 d=1280 20h,
`dfd89210465d4a17` on 1500x1500 d=384 6h) but slowed `kernel_bench attention`
medians from 6437.3 to 6679.2 us/layer (+3.8%) on turbo and 2074.8 to 2329.6
us/layer (+12.3%) on tiny by leaving 12 of 16 threads idle on tiny's final wave
(36 tasks across 16 threads). Three-round CPU FFI A/B on `whisper-tiny` `clean`
(`c1-whisper-tiny.json`) regressed per-clip B/A to 1.017 (Wilcoxon p=5.8e-8,
231/231 errors, 0/200 differing texts). Reverted `src/layers.rs`.

### 2026-11-29: Bit-exact GPU-resident FFN pair (`gelu_exact.wgsl`) - kept

Control: working tree at `7eaf31a` with the pending quiet-speech and deferred
decoder-upload edits (`trit-upload-final.exe`, SHA-256
`6d36469b88e520ec6fd0643bba1311ca81eaeb756270c23e0d5ddf788d9e0b62`, and
`upload-final.dll`, SHA-256
`7c3efd0c385346233384a1c026cb4cd5366cd4a5f7a2576b4c39747463506ec5`).

#### G2: Bit-exact GPU-resident encoder FFN pair (`src/gpu/gelu_exact.wgsl`, `src/gpu/mod.rs`, `src/cpu/gemm.rs`, `src/models/parts/audio_encoder.rs`, `src/models/families/moonshine.rs`) - kept

In `profile-g1-whisper-gpu.log`, the 32 Whisper large-v3-turbo encoder layers
still read back `1500 x 5120 x 4 = 30.72 MB` per layer (983 MB per clip), ran
CPU `Gelu::Exact` (`283.0 ms` wall across 11 clips), and uploaded `30.72 MB`
back for `fc2`. Earlier WGSL GELU trials (`ffn-ab.json`) changed 6 of 200 French
FLEURS transcripts for three separate reasons: SPIR-V/PTX contraction of
adjacent multiply and add/subtract ops, `<= 2.5 ULP` reciprocal error in
`1.0 / denom` vs `_mm512_div_ps`, and GPU FTZ flushing subnormal `tail = t * e`
to zero when `v <= -12.0` before `(0.5 * v) * tail` scales it back into normal
`f32` range.

`gelu_exact.wgsl` operates on `array<u32>`, blocks driver contraction via an
opaque zero-XOR helper, refines `1.0 / denom` with two Markstein FMA steps, and
computes negative normal tails at `2^24` scale with single-rounding FMA
subnormal rounding at `0x0c800000` (`2^-102`). Unit test
`wgsl_gelu_and_ffn_pair_match_cpu_bit_for_bit` verified 0 bit mismatches across
more than 3 million `f32` inputs (special values, subnormals, `-14..-11`,
`[-25, 25]`, and strided full-exponent sweeps) and 0 bit mismatches between
`Layer::forward_gelu_pair` and `fc1 -> cpu::activation::gelu -> fc2`.
`Dense::forward_gelu_pair` dispatches `fc1 -> gelu_exact -> fc2` in one GPU
command encoder when `gelu == Gelu::Exact` and `rows >= MIN_ROWS`, keeping the
intermediate buffer in `Pool`. Candidate binary `trit-g2.exe` SHA-256
`21d641122e5b968e42e8ad1c11e39d9bd151b8da5c0ab6f8f4b32439766c71e9` (`g2.dll`
`94e9705c1a4dd599e3b34ca21e9a9b3566594f6bb1d9b94f8aa21b3823f6f08c`).

| Warm journey (RTX 4090 Vulkan) | Control (range) | Resident FFN (range) | Paired result |
|---|---:|---:|---|
| Whisper turbo Q8_0 CLI A/B, 8 blocks (`g2-ab-quiet.json`) | 740.3 ms (725.7-762.4) | 575.1 ms (562.8-590.3) | B/A 0.7720 (-22.80%), 8/8 blocks, sign p=0.0078125 |
| Whisper turbo Q8_0 CLI reversed, 8 blocks (`g2-reverse.json`) | 744.8 ms (717.4-807.9) | 576.9 ms (564.8-594.5) | g2/control 0.7875 (-21.25%), 8/8 blocks, sign p=0.0078125 |
| Whisper turbo Q8_0 `ab.py` FFI, `tts16`, 5 rounds (`g2-ffi.json`) | 721.9 ms (707.9-735.7) | 549.4 ms (543.6-555.6) | per-clip B/A 0.771 (-22.9%), Wilcoxon p=3.1e-5 |
| Moonshine tiny `ab.py` FFI, `clean`, 3 rounds (`g2-moonshine-ffi.json`) | 24.2 ms (23.2-27.7) | 20.4 ms (18.1-21.9) | per-clip B/A 0.834 (-16.6%), Wilcoxon p=1.1e-31 |

All CLI and FFI transcripts matched byte for byte:
- `g2-ffi.json`: 2/2 word errors, 0/16 differing texts, round CPU seconds
  179.2 -> 143.9 (-19.7%), private / peak working set 3808/1528 vs 3766/1573 MiB.
- `g2-moonshine-ffi.json`: 133/133 word errors, 0/200 differing texts, round CPU
  seconds 46.6 -> 39.5 (-15.1%), private / peak working set 1526/338 vs
  1557/338 MiB; GPU vs CPU `tts16` (`g2-moonshine-{cpu,gpu}.json`) 0/16 diffs.
- Whisper GPU corpus parity: 0/6 differing texts on the Run-4 failure subset,
  0/200 differing texts on French FLEURS (`g2-verified-fr.json`, 304/5300
  errors, 0 empty, p50 617.3 ms), and 0/300 differing texts on English
  LibriSpeech (`g2-verified-en.json`, 126/6283 errors, 0 empty, p50 549.7 ms).

Clean qualification: archive of `7eaf31a` plus only the G2 files
(`target/independent-eval/g2-clean-src`), locked release GPU build
(`trit-g2-isolated.exe`, SHA-256
`f0c83961758c6e2315966d4f4b6b05cbc9dd6d113219d11fe678ebbe627c352b`), 20/20
library tests and GPU/CPU release Clippy (`-D warnings`) passing.
- Cumulative vs pristine `da68f743` (`g2-clean-cumulative.json`, 8 blocks):
  1576.2 ms (1482.9-1590.8) vs 577.8 ms (574.1-595.1), 8/8 blocks, median B/A
  0.3663 (-63.37%), sign p=0.0078125.
- Parity vs combined working-tree build (`g2-clean-parity.json`, 8 blocks):
  574.5 ms (566.4-580.8) vs clean 570.4 ms (566.9-594.3), median B/A 0.9948
  (-0.52%, median absolute paired change 1.13%, sign p=0.289), inside the 2%
  equivalence gate.
- Concurrent 30-minute soak (`oploop_soak.py`): two simultaneous clean CLI
  processes both matched the single-process transcript with empty error logs in
  108.3 s total (down from 142.5 s at `7eaf31a` and 187.1 s at `8186b80`);
  combined peak private commit 6963.4 MiB (guard 10240), working set 2997.0 MiB,
  device VRAM delta 3461.5 MiB (guard 6144). No Metal measurement or
  `Device::Auto` change.

#### G3: Parakeet GPU encoder mapped upload and scratch readback (`src/gpu/encoder.rs`) - rejected

Replacing `queue.write_buffer` with `Pool::write_activation` and copying the
mapped readback buffer straight into `Buf::scratch` kept 0 differing texts on
all sets, scoring 81/81 word errors on Redux `clean`, 184/184 on Redux
`long-clean`, and 61/61 on Parakeet 0.6B-v3 `clean`. Short Parakeet `clean`
clips upload about 365 KB per window, which already fits wgpu's persistent
`StagingBelt`, whereas explicit map and unmap synchronization on small buffers
added per-call variance:
- In `g3-redux-clean.json` over 3 forward rounds, control scored 25.4 ms vs
  trial 28.0 ms, per-clip B/A 1.083, Wilcoxon p=4.6e-26.
- In `g3-redux-clean-rev.json` over 3 reversed rounds, trial scored 24.4 ms vs
  control 25.1 ms, control/trial 1.028, Wilcoxon p=5.3e-15, opposite to forward
  order.
- In `g3-redux-long.json` over 3 forward rounds on 40 long clips, control scored
  148.6 ms vs trial 147.6 ms, per-clip B/A 0.996, Wilcoxon p=0.23, not
  significant.
- In `g3-v3-clean.json` over 3 forward rounds, control scored 25.0 ms vs trial
  23.8 ms, per-clip B/A 0.955, Wilcoxon p=7.4e-21.

Reverted `src/gpu/encoder.rs` and `src/gpu/mod.rs`.

#### C2: Token table Q8_0 in-register and L1d strip widening (`src/cpu/q8.rs`, `src/cpu/fgemm.rs`) - rejected

Tested three variants to remove the temporary `Buf::scratch` widening buffer in
`Dense::forward` on `Weights::Q8` token tables, which hold 74.7 MB on Whisper
large-v3-turbo and 174.7 MB on S1-mini:
- A dedicated `src/cpu/q8.rs` kernel moved Whisper turbo GPU FFI in
  `c2-whisper-gpu-ffi.json` from 526.9 to 520.0 ms with per-clip B/A 0.988 at
  Wilcoxon p=1.5e-4, moved Whisper turbo CPU FFI in `c2-whisper-cpu-ffi.json`
  and `c2-whisper-cpu-rev.json` to B/A 0.985 forward at p=0.034 and 0.994
  reversed at p=0.12, and flipped with order on S1-mini in `c2-s1-mini.json`
  and `c2-s1-mini-rev.json` at B/A 1.045 forward and control/trial 0.957
  reversed.
- Adding `k = 1024` `6x4` tiles and 256 KB tasks in `src/cpu/q8.rs` won S1-mini
  in both orders in `c2b-s1-mini.json` and `c2b-s1-mini-rev.json`, moving from
  84.7 to 83.1 ms forward with B/A 0.983 at p=5.7e-11 and 83.7 vs 84.4 ms
  reversed with control/trial 1.016 at p=6.1e-10, 25/25 errors, and 0/62
  differing texts, still under the 2% gate.
- Widening each `n_strip x k` slice inside a 16 KB thread-local L1d buffer in
  `fgemm::matmul_widened` gave 529.4 to 526.3 ms on Whisper turbo GPU FFI in
  `c2c-whisper-gpu-ffi.json` with B/A 0.992 at p=0.0017, gave B/A 0.986 forward
  and control/trial 1.006 reversed on S1-mini in `c2c-s1-mini.json` and
  `c2c-s1-mini-rev.json`, and gave B/A 0.973 forward at p=0.0042 but 0.993
  reversed at p=0.21 on Whisper turbo CPU FFI in `c2c-whisper-cpu-ffi.json` and
  `c2c-whisper-cpu-rev.json`.

Both vocabulary tables exceed CCD1's 32 MB L3 cache and stream from dual-channel
DDR5 DRAM at 75 to 90 GB/s, leaving under 1.7% headroom above the memory
bandwidth floor. Deleted `src/cpu/q8.rs` and reverted `src/cpu/mod.rs`,
`src/cpu/gemm.rs`, and `src/cpu/fgemm.rs`.

#### C3: Small-batch Int8 single-block tasks and 1-wave dispatch cap (`src/cpu/int8.rs`) - rejected

Added 16-row single-block tasks via `vnni_single_task`, candidate SHA-256
`d350ac515887a9941ec54d19e31fa34f9df725d159343326412872efe89c3ba2`, when `q.m`
is 2 to 6 and `(n / 32) % threads != 0`, plus a 1-wave `extent <= 16` cap in
`dispatch_2d_with` for 5-beam Whisper decoder layers:
- On Whisper turbo Q8_0 GPU CLI over 8 blocks, `c3-whisper-gpu-ab.json` gave B/A
  1.0186 at sign p=0.289 forward, and `c3-whisper-gpu-rev.json` gave
  control/trial 0.9995 at sign p=1.0 reversed.
- On Whisper turbo Q8_0 GPU FFI over 4 rounds on `tts16` in
  `c3-whisper-gpu-ffi.json`, control scored 517.7 ms vs trial 517.6 ms, per-clip
  B/A 1.001, Wilcoxon p=0.19, 2/2 errors, and 0/16 differing texts.
- On Whisper tiny CPU FFI over 4 rounds on `clean` in `c3-whisper-tiny.json` and
  `c3-whisper-tiny-rev.json`, second-side thermal drift dominated with B/A 1.037
  forward and control/trial 0.927 reversed, 231/231 errors, and 0/200 differing
  texts.
- On S1-mini cleanup FFI over 4 rounds in `c3-s1-mini.json` and
  `c3-s1-mini-rev.json`, medians were 85.5 vs 84.9 ms forward with B/A 1.003 at
  p=0.035 and 85.2 vs 85.0 ms reversed with control/trial 0.997 at p=0.0094,
  25/25 errors, and 0/62 differing texts.

Whisper turbo reads 74.8 MB of `Int8` decoder weights per token step across both
CCDs, and halving from 32-row pairs to 16-row blocks doubles scalar activation
broadcasts per output row, canceling the tail-wave saving. Reverted
`src/cpu/int8.rs`.

#### C4: Single-wave HalfDense matrix-vector task threshold (`src/cpu/half.rs`) - rejected

Raised `TWO_WAVE_WORK` from `1_000_000` to `16_000_000` in candidate `c4.dll`,
SHA-256 `00673acc46fd1759c267683017d7819cf4641585ec84e7aca2ce177a2e1e9dca`, so
Parakeet TDT joint `8198 x 640` and prediction LSTM `2560 x 1280` projections
dispatch `threads` tasks in one wave instead of `2 * threads` tasks on
homogeneous teams:
- On Parakeet Redux GPU FFI over 4 rounds on `clean` in `c4-redux-gpu.json` and
  `c4-redux-gpu-rev.json`, control scored 22.0 ms vs trial 22.4 ms forward with
  B/A 1.001 at p=0.14, and trial scored 22.4 ms vs control 21.9 ms reversed with
  control/trial 0.995 at p=0.017; round CPU seconds rose from 18.7 to 20.5
  forward, with 81/81 errors and 0/200 differing texts.
- On Parakeet Redux CPU FFI over 4 rounds on `clean` in `c4-redux-cpu.json` and
  `c4-redux-cpu-rev.json`, medians were 30.0 vs 29.7 ms forward with B/A 1.001
  at p=0.30 and 29.5 vs 29.7 ms reversed with control/trial 1.001 at p=0.063,
  with 81/81 errors and 0/200 differing texts.
- On Parakeet 0.6B-v3 GPU FFI over 4 rounds on `clean` in `c4-v3-gpu.json`,
  trial slowed in both orders, moving from 23.7 to 24.9 ms forward with B/A
  1.044 at Wilcoxon p=7.6e-31 and round CPU seconds 20.9 to 25.1, and 24.3 vs
  23.8 ms reversed with control/trial 0.969 at Wilcoxon p=2.2e-21, 61/61 errors,
  and 0/200 differing texts.

During a GPU Parakeet encoder pass, the 7 worker threads park for 15 to 20 ms
and wake with OS scheduling jitter when greedy decoding starts. Keeping
`2 * threads` tasks lets early-waking cores finish the second half of the matrix
instead of spinning behind the slowest waking thread. Reverted `src/cpu/half.rs`
and stopped the optimization loop at plateau after four consecutive post-G2
rejections.
