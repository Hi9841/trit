# Benchmarking Trit

This is the only methodology for Trit benchmarks, including PRs, releases
and the website. Run commands from the repository root. Use the section
that matches the claim. A local profile can identify work to improve.
It cannot establish a speedup or a ranking.

## Publish every benchmark with the website

Every benchmark report pushed to this repository must ship its results, machine
specifications and website update in the same PR. This includes new suites and refreshed results.
Keep development traces local. PR validation notes and ledger entries document
experiments and must link to the site for any published performance claim. Before pushing, build the site and check both the rendered page and
its JSON against the measurements. Pages deploys on merge to main. Never
hand-copy numbers into the UI. Store public reports as `bench/arena-*.json`. New suites need a page, download, entry in
the site check and Pages trigger before their data can land.

Record the date, versions, build, CPU model, physical and logical cores, cores
used, RAM capacity and speed, storage, GPU, VRAM, driver, OS edition, build,
architecture and power plan at measurement time. On the Windows CUDA host
run `python bench/machine.py target/host.json` before the desktop audit. Arena records it
automatically. Keep machine identifiers and private transcripts out of Git.
Never infer old settings from a different run.

From `site/`, run `bun install --frozen-lockfile`, `bun run lint` and
`bun run build`. Run `python tools/check_benchmarks.py` from the root.
A new harness needs a new lock. Preserve old locks with their historical runs.

## Current website models

The 2026-12-29 TDT audit is the sole legacy exception to at-run capture.
Its report identifies the details checked afterward. Do not reuse those
settings for future measurements.

The [TDT desktop audit](bench/arena-english.json) supplies the homepage,
`/benchmarks` and `/speech.json`. Use the measured TDT tag's
`desktop/bench/dictionary_audit.py`. Record both CPU and CUDA for every
model, with 200 clean, 200 other and 40 technical clips, greedy decoding,
one pass without warmup. Keep raw and formatted results together. TDT checks
130 terms after decoding. Display formatted WER and audio duration divided
by decode, check and formatting time. These are descriptive app measurements.
Use the separate A/B test for speed claims and dictionary-free runs for
engine comparisons.

Export the two aggregate JSON arrays with the same fields as the published
rows. Substitute the actual date, versions, build and active core count.
Review the generated report and run the website checks before committing.

```sh
python bench/export_speech.py target/host.json target/cpu.json target/cuda.json --date YYYY-MM-DD --tdt VERSION --trit VERSION --build "Forge with LLVM" --cpu-cores 8
```

| TDT ID | Model |
|---|---|
| `cohere-transcribe-2-q8` | Cohere Transcribe 2.0 |
| `cohere-transcribe-2.0-nano` | Cohere Transcribe 2.0 Nano |
| `parakeet-tdt-0.6b-v3` | Parakeet TDT v3 |
| `parakeet-unified-en` | Parakeet Unified English |
| `whisper-large-v3-turbo` | Whisper large-v3-turbo |

## Historical engine comparison

These IDs have timed Trit runs in the [recorded tables](bench/arena-report.json).
The [matrix](bench/arena_matrix.py) maps them to weights. A catalog entry,
a planned run or an unsupported cell does not count. Coverage alone does
not validate a result. The [current comparison](docs/engine-comparison.md)
is marked as a draft because it has rule violations.

| Arena ID | Model |
|---|---|
| `cohere-2b` | Cohere Transcribe 2.0 (2B) |
| `cohere-nano` | Cohere Transcribe 2.0 Nano |
| `moonshine-base` | Moonshine base |
| `parakeet-unified` | Parakeet Unified English 0.6B |
| `parakeet-v3` | Parakeet TDT 0.6B v3 |
| `whisper-turbo` | Whisper large-v3-turbo |

Update this list with the report. Keep regression fixtures separate from
this comparison. Never drop a failed cell from the report.

## Before measuring

Before a change to speed, memory, or threads, search
[oploop/LEDGER.md](oploop/LEDGER.md) for the function and the idea: it holds
what was tried, what was rejected, and the numbers. The entries before
2026-12-03 (`SI-001` and later) are in the git history only:
`git show 219181d^:oploop/LEDGER.md`. [oploop/BOUNDS.md](oploop/BOUNDS.md)
gives the least time that each model can take, and
[oploop/PERF.md](oploop/PERF.md) the decisions on the call queue.

Choose the metric, workloads and rounds before running. Build both revisions
in release mode with Cargo or Forge with LLVM, matching features and flags.
Record the commits, toolchain, hardware, OS, driver, actual backend, threads,
model files, precision, decoding settings, clips and cache state. Hold these
fixed except for the variable under test. Verify GPU execution on both sides.
Separate cold load, first call, warm latency, throughput, CPU time and memory.

## Compare two Trit revisions

Build `cargo build --release -p trit-ffi` at each revision and preserve both
libraries. A is the baseline and B the candidate. Substitute real paths below.

```sh
uv run --no-project --python 3.12 --with numpy --with whisper-normalizer==0.1.12 --with scipy python oploop/ab.py MODEL A.dll B.dll --sets clean,other,tech --rounds 4 --alternate-order --save results.json
```

Set `TRIT_DEVICE=gpu` for GPU runs. The default is CPU.
Use an even number of alternating rounds. Each side starts a fresh process,
loads once and warms up before timing. Require identical clips, raw outputs
and error counts in every round. Reject fallback or incomplete runs. Claim
a latency gain only for a median per-clip B/A below 0.99 and paired signed-rank
p < 0.01. Fixed order can make identical libraries look different. Report
inconclusive outcomes too. For other metrics use the matching workload below
and report its units and spread separately.

Include the setup above, exact commands, per-side medians and ranges, ratio,
both reported p-values, output checks and any exclusions in the PR. Retain raw
rows privately when they contain transcripts. Report all affected workloads,
including losses and anything untested. For an intentional output change,
report accuracy separately and withhold an equivalent-output speed claim.

## Regression checks

- **TDT's model:** Parakeet Redux on CPU must keep clean 81 errors, other 172,
  tech 34, all without a dictionary (`bench/runtimes.py trit --sets
  clean,other,tech`). A change must not raise one of them. TDT checks the
  same numbers with its own ratchet (`desktop/bench/engine-budget.json` in
  the TDT repository).
- **Other families:** compare the candidate and baseline on all 456 clips
  (clean, other, tech, tts16) with the same settings and no dictionary.
  Reject an increase in total word errors for any affected model. For models
  covered by `bench/wer_rule.py`, refresh the full CPU results for Trit and
  competing engines with `bench/runtimes.py`, then run `python bench/wer_rule.py`.
  Require exit 0 (Trit ties or beats the best other runtime). Missing or stale
  inputs leave this check incomplete. The smaller arena CPU sample cannot
  replace it.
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

## Supporting commands

Use these for diagnostics and regression checks. Only the locked arena
below establishes cross-engine rankings.

| Task | Command |
|---|---|
| Kernel microbench | `cargo run --release --example kernel_bench -- <peak\|ternary\|int8\|q8_0\|f32\|f16\|nn\|attention\|softmax\|beam> ...` |
| Voices against their references | `python bench/tts.py kokoro <trit.exe> <kokoro dir> <parakeet-redux dir>` and `python bench/tts.py vits <trit.exe> <mms dir> <parakeet-redux dir>`, in the environment that `bench/tts.py` names |
| Same text on every kernel path | `python bench/paths.py <trit.exe> <model> <clip.wav>...` (each `TRIT_ISA` value, and 1 thread) |
| Same model on other runtimes | `uv run --no-project --python 3.12 python bench/runtimes.py <engine>` (`--rounds 3` for diagnostic runs: the report gives the median and the spread) |
| Same GGUF file as transcribe.cpp (Hex's engine) | `uv run --no-project --python 3.12 --with whisper-normalizer==0.1.12 python bench/gguf.py run <models dir> --rounds 3`, then `... bench/gguf.py report`; build `bench/gguf` first (CMake) |
| Where the time and the allocations go | `cargo build --release -p trit --features profile`, then `./target/release/trit transcribe <folder> --model <name> --format json 2> profile.txt > result.json`: one line for each call (ms, allocations, bytes, team jobs, team moves), a table of the stages, and a table of the matrix products by kernel and shape with the floor of each (the time of its multiply-adds at the peak of the CPU) (`src/prof.rs`). Build the workspace again after it for the normal `trit` |
| Stability of one model | `uv run --no-project --python 3.12 --with numpy --with scipy --with whisper-normalizer==0.1.12 python oploop/steady.py <model> <A.dll> [<B.dll>]` (one clip many times, after an idle time, by length, said another way; `--tests load` adds busy threads) |
| Cost to attach | `uv run --no-project --python 3.12 --with numpy --with scipy python oploop/attach.py <model> <trit.exe> <trit_ffi.dll>` (one cold call, the first text from Python, audio that is not 16 kHz) |
| Long recordings | `uv run bench/long_clips.py` writes `bench/clips/long-clean` and `long-other` (40 recordings each, 45 to 130 s); then `ab.py <model> A B --sets long-clean,long-other --rounds 4 --alternate-order`. For the CPU time and the memory of the CLI on them: `uv run --no-project --python 3.12 --with numpy --with whisper-normalizer==0.1.12 python oploop/longrun.py <model> <A trit.exe> <B trit.exe>` (`--make` first writes `very-long`: 6, 16, and 30 minutes) |
| Audio at another rate | `cargo run --release --example resample_check` (tones, no model), then `uv run --no-project --python 3.12 --with numpy --with scipy --with whisper-normalizer==0.1.12 python bench/rates.py <model> <trit_ffi library>` (the clips at 48, 44.1, and 8 kHz) |

## Cross-engine comparison

The harness is `bench/arena.py`. Each numbered rule below has a corresponding
test in `bench/test_arena.py`. The suite fails if one is missing.

## What is the same each time, and what cannot be

| Part | Two runs give |
|---|---|
| Clips, models, engines, settings, order, number of calls | the same, to the byte |
| Texts and word errors of Trit | the same, to the byte |
| Texts of other engines | the same, or the table says how many changed |
| Tables and charts from one result file | the same, to the byte |
| Times, CPU time, energy, memory | not the same. They must agree within the limits of C1 to C6, or they are not published |

No benchmark on a real computer repeats a time exactly. So the suite fixes all that
can be fixed, measures how much the rest moves, and shows that next to each number.

## Deterministic: D rules

| Rule | |
|---|---|
| D1 | **Everything that goes in is pinned** in `bench/benchmark.lock.json`: each clip and each model file with its SHA-256, each Hugging Face repository with its revision, each engine with its version and the SHA-256 of its package or binary, the scorer, Python, and the harness itself. A run stops when one of them differs |
| D2 | **The clips are files, not a recipe.** Synthetic clips are never made again for a run: another Windows voice gives another sound. Use the original files and verify their hashes against the lock. Stop if a file is unavailable |
| D3 | **The order is fixed.** The engines of a model take turns, and each round starts with the next engine. No clock and no random number decides the order |
| D4 | **The amount of work is fixed.** Speed and words have sets of their own, the same for each engine and each model (D9). Speed and thread cells have 3 rounds in one process, and each round has the same calls. A fast engine is over in a moment, so a round repeats the whole set until it takes about 3 s, an odd number of times and at most 9; the median pass counts. How often is in the lock (`bench/arena_speeds.json`), not decided during the run. The harness never drops a round or a clip because an engine is fast or slow. With several callers, each caller has a fixed list of clips; the time for all of them is measured, not the number of clips in some seconds |
| D5 | **The same start.** Each engine, model, and device starts in a new process: load, one warm-up clip, 2 s of rest, the warm-up clip for 2 s, then the measured calls. Load, the first call, and the first call after the rest are measured in the same place, and are results of their own. The 2 s are there because a graphics card without work for 7 s goes to a tenth of its clock: without them the same build took 0.37 to 0.66 s for the same clips |
| D6 | **Fixed settings.** Threads, precision, beams, batch size, and language are in the lock and in the result. Sampling is off or has a fixed seed. An engine that decides by itself (dynamic batches, a change of precision) is asked what it did, and the result says so |
| D7 | **One result file.** The report reads only that file. The same file gives the same tables, the same charts, and the same page, byte for byte. No number is typed by hand |
| D8 | **A new version is a new lock.** An engine, a model, or a clip changes in a commit of its own, and then all engines of that model run again. Results of two locks never stand in one table |
| D9 | **Fixed clip sets, all in the lock.** *Words:* all 456 clips on the GPU, and 200 evenly sampled by length on the CPU, one pass. *Speed:* 20 evenly sampled clips (12 for Whisper large on the CPU), 3 rounds. *Batch/callers:* 30 evenly sampled clips. *Threads:* 8 of the 20. Nobody gets another set inside a table, however slow the engine is |

## Consistent: C rules

| Rule | |
|---|---|
| C1 | **A quiet computer.** A run starts when all other programs together take at most 10 % of the CPU and at most 10 % of the GPU for 30 s, and both are recorded during the run. Interrupts and the kernel are not another program: some engines cause 3 cores of interrupts with their many small calls of the GPU, and this has a number of its own in the result. The suite waits for that as long as it takes. Above 10 % of one of them the round does not count and is repeated, up to 8 times |
| C2 | **A control in each session.** Trit runs first and last, as if it were two engines. The two must agree within 3 %. (The first plan said 1 % for short clips. Trit against itself moves by 1 to 2 % on the Ryzen 9 7950X3D host, so the limit is what the computer can tell apart, and C4 makes no claim below it.) If not, the whole session does not count, also when Trit looks good in it |
| C3 | **The spread is part of the number.** The value is the median of the 3 rounds, and the lowest and the highest round stand next to it. If they are more than 5 % apart, the cell runs once more from the start. If it is still so, the table marks it as unstable |
| C4 | **No winner inside the noise.** Two engines whose ranges overlap, or that are less than 3 % apart, are "no difference", for speed. For words it needs a sign test over the recordings (p < 0.05) |
| C5 | **The hardware did nothing special.** The clocks of the CPU and the GPU, the temperature, the power plan, the driver, and the Windows build are recorded. On a CPU with two kinds of cores, Windows picks the kind by chance, which was 20 % for some engines: a run on the GPU has a fixed place, the faster half or all cores, whichever was better for that engine with that model. The power saving of the graphics driver stays as Windows users have it. It lowers the clock for an engine that gives the card little work, so such an engine can have two speeds: C3 marks it as unstable. A run with an error of the graphics driver in the Windows event log (NVIDIA 13, 14, 153) does not count, for any engine |
| C6 | **When two suites are run** with a restart of the computer between them, the medians of the two must agree within 5 % in each cell, and the page shows the largest difference that was found |

A rule for throwing a run away is written here before the run, holds for each engine
in the same way, and never looks at who is faster. The harness counts the runs that it
threw away, with the reason, and the report prints the list.

## Fair: F rules

| Rule | |
|---|---|
| F1 | CPU seconds for each minute of audio and the mean number of busy cores stand next to each time; on the GPU also the energy, less that of an idle card. No claim about batteries |
| F2 | The CPU runs at 4 and 16 threads. Fewer threads on a desktop are called that, not "laptop". Another computer has its own table |
| F3 | All engines have the same number of threads in the main table, counted in the running process. A second table gives each engine its own best number |
| F4 | Private memory, mapped files, and video memory are separate numbers, without the empty Python process, at the peak and after the last call |
| F5 | One clip after the other, a long recording, a folder, and 4 callers are all main results. An engine with a batch mode uses it |
| F6 | Load with a cold and with a warm file cache, the first call, and the later calls are separate numbers |
| F7 | Each row names its file, its precision, and its search. An engine with several files for a model has the fastest one that gives a right text, for the CPU and for the GPU. A run whose texts are mostly empty is a failure, not a speed. Greedy and beam search are never ranked in one list without saying so |
| F8 | All engines of a model run in one session, on one build of Trit with its commit |
| F9 | Every engine runs on every clip of each set (D9): word errors never come from a part of the clips, and a speed row says that it is from the speed set |
| F10 | One test starts from WAV files at 48 kHz with their silence, and has the reading and the resampling inside the timer |

## Models, engines, and empty places

The models are Parakeet TDT 0.6B v3, Parakeet Unified English 0.6B, Cohere Transcribe 2.0
(2B and Nano), Whisper large-v3-turbo, and Moonshine base. Every engine of the list has a
place in the table of each model, on the CPU and on the GPU, with one of these:

- a result;
- `unsupported`: the engine does not take this model. With the reason, the version, and the source;
- `failed`: the engine says that it takes it, and it did not work here. With its message;
- `not measured`: with the reason.

`unsupported` is never written for something that nobody tried or looked up. A row where Trit
loses has the same place and the same type as one where it wins.

## Words

Word errors are counted against the reference text after the normalizer of the lock
(`whisper-normalizer`), summed over all clips, with the number of reference words. No engine
gets a dictionary, a prompt, or text from another clip. An empty text counts as all of its
words wrong, and the number of empty texts is shown.

## Run the comparison

Use the [environment setup](bench/comparison.md), [engine installation](bench/arena.md) and [locked inputs](bench/benchmark.lock.json).
The historical timings in the setup guide are not acceptance criteria.
The committed lock describes the archived run. Before measuring a changed
harness, engine, model or corpus, [make a new lock](bench/arena.md#make-a-new-lock).
Run the rule tests without weights. The Windows runner needs model folders
and Hugging Face snapshots. Set `TRIT_ROOT` to the checkout with
the models if it differs from the source checkout.

```powershell
uv run --no-project --python 3.12 --with numpy --with psutil --with whisper-normalizer==0.1.12 python bench/test_arena.py
powershell -ExecutionPolicy Bypass -File bench/run.ps1 -Check
powershell -ExecutionPolicy Bypass -File bench/run.ps1
```

Resume with the same command. An interrupted session restarts at its first
engine for C2. For C6 restart the machine and run the same command with
`-Suite 2`. Keep the lock, raw rows and report together in private storage.
Publish only the lock and reviewed aggregate reports. Never commit raw
transcripts, private audio or machine identifiers. Resolve faults
before publication. Never publish dry runs or bypass the input checks.

Run `python bench/arena_report.py target/x100/arena/result --publish` in the
arena environment. Only after it passes, update `bench/arena-report.json`
and `docs/engine-comparison.md` from the same output. Verify `/compare`,
`/workloads` and `/benchmarks.json`. Keep the v0.30.0 draft as historical evidence only. The site must
withhold comparison data and rankings until a verified report replaces it.
