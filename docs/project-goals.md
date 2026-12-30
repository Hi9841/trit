# Fastest transcription on every model, with unchanged WER

## Release decision

For every speech-to-text checkpoint Trit supports, return the complete
transcript faster than every comparable engine while preserving Trit's word
error rate (WER). Count each catalog entry separately, including quantizations.
Track additional supported checkpoints supplied by users as separate cases.
Voices and transcript cleanup have different tasks and scores.

**Target: 100% of models win.** Divide models winning every applicable
comparison by all supported models in the release. For each model, compare
on the same machine, device, thread budget, search and workload. Include
every compatible rival in the [engine matrix](../bench/arena_matrix.py).
Record file and precision differences. Require at least one rival. A tie,
missing result, unstable timing, fallback or failed accuracy check leaves
the model short of the goal. Publish unknowns separately from losses.

Use two complete sessions per release candidate under one benchmark lock,
with a restart between sessions. For each engine take the median of three
rounds of elapsed time from input samples to complete text. Divide Trit's
time by the fastest rival's. Require Trit to be faster outside the 3% noise
band with disjoint ranges in both sessions, following the
[benchmark methodology](benchmark-methodology.md). Report the largest
ratio and its model first. An average can hide a slow model.

## Accuracy gate

Freeze the accepted Trit build before optimizing. On identical inputs,
require identical text per clip and equal integer error counts per set.
WER is 100 times substitutions, deletions and insertions summed together
divided by reference words. Use whisper-normalizer 0.1.12, no dictionary,
all 456 short clips and all 80 long recordings for applicable English models.
For other languages, pin a suitable labeled corpus and scorer before ranking.
Score once per recording regardless of timing repeats. Review intentional
accuracy changes separately before replacing the reference.

## Proposed targets for each part of a call

Apply these to each model and device within the same release sessions.

| User experience | Measure and proposed target | Why it matters |
|---|---|---|
| Start dictating | Median load plus first call, separately for cold and warm file caches, faster than the fastest rival | A fast decoder can still leave the user waiting at startup |
| Resume after a pause | Median first call after 10 seconds idle, faster than the fastest rival | Reveals the cost of waking the device or restoring weights |
| Transcribe a clip | Median time for the fixed 60-clip pass, win by the release rule | Measures repeated dictation with the model loaded |
| Import recordings | Win separately on the long file, 456-file folder and WAV input at each supported test rate | Includes batching, window joins and input conversion where applicable |
| Share the engine | Win on elapsed time for fixed work at 1, 4 and 16 callers. Keep p99 from scheduled arrival to answer at or below the accepted build | Protects short requests while a large job runs |

## Baseline measured 2026-12-30

At `43a6477`, 93 of 98 [catalog entries](../site/catalog.json) are speech
to text. The arena covers six model cases and 13 engines on CPU and CUDA.
**The current win rate and worst ratio are unknown.** The archived CPU
campaigns below contain Trit alone. They cannot establish a rival ranking,
current build parity, or coverage of the rest of the catalog. Startup with
first call, resume, the 60-clip pass, imports and concurrent p99 also lack
a complete matched release baseline.

Historical CPU measurements use six default configurations, three rounds
each on each date, 36 runs in total. Each run covers 456 clips and 8,683
reference words. Times are seconds. Load excludes the first call.

| Model | Dec 24 load | Dec 9 full pass | Dec 24 full pass | Dec 9 errors | Dec 24 errors |
|---|---:|---:|---:|---:|---:|
| Parakeet Redux | 0.05 | 16.809 | 9.841 | 293 | 293 |
| Parakeet v3 | 0.10 | 18.376 | 11.693 | 207 | 207 |
| Whisper base.en | 0.05 | 29.398 | 14.137 | 470 | 473 |
| Whisper tiny | 0.05 | 13.994 | 12.027 | 768 | 768 |
| Moonshine tiny | 0.04 | 9.092 | 7.977 | 557 | 557 |
| Moonshine base | 0.04 | 18.843 | 16.472 | 416 | 416 |

Five of six kept equal counts on all four sets. Transcript identity is
unknown from totals. Whisper base.en rose from 5.41% to 5.45% WER.
Clean rose from 123 to 130 errors, other fell from 305 to 303, tech fell
from 33 to 31 and tts16 stayed at 9. Reproduce that difference on paired
builds before accepting a new reference. The dates alone cannot establish
which change caused it.

## Repeat the measurement

1. Count entries with `speech_to_text` true in the catalog. For the historical
   table, filter the archived [runtime results](https://github.com/hi9841/trit/blob/43a6477/bench/runtimes-results.jsonl) by
   `campaign` equal to `2026-12-09T15:24` or `2026-12-24T12:47`. Group by
   campaign and engine. Require three CPU rows per group, each with clean
   (200), other (200), tech (40) and tts16 (16). Sum `busy_s` across sets
   per row, then take the median. Take median `load_s` separately. Check
   all three error vectors agree before summing one.
2. For a release, inventory every catalog entry against the matrix. Add
   missing files, rivals, devices and labeled sets to the lock. Record
   unsupported combinations with evidence. Leave gaps visible.
3. Follow [the arena run instructions](../bench/arena.md#run-it) twice in
   separate output directories. Check controls, spreads and session agreement.
   Capture scheduled arrival and completion for p99 where missing.
4. Compare accepted and candidate transcripts and counts per set. Run
   `uv run --no-project python bench/wer_rule.py` as the separate CPU check
   against rivals. Save both reports, lock, build IDs and per-model verdicts
   with the release date. Recompute the fraction only with complete coverage.
