# The slowest calls, 2026-12-22

Trit has no HTTP server. Its API is the C ABI (`trit_ffi`), which all bindings call, so this work measures those calls. The score is the p99 of a call from the moment it is due to its answer, with other calls in the same process.

Control A: `target/least-work/final.dll`, SHA-256 `531bacce…310c` (the work of 2026-12-21). Candidate B: `target/tail/text.dll`, SHA-256 `ecaebf0f…dfc6`. CPU-only builds, Ryzen 9 7950X3D, Windows 11, `TRIT_DEVICE=cpu`.

## Where the time went

With no other call, 99 % of the calls of a speech model end in 50 to 80 ms. At about half load, the p99 was 4 to 35 times that. The difference is waiting:

- Each parallel step of each call took one lock for the team. Two calls took turns about 1,000 times, and each lost its caches.
- The team of Parakeet and the team of Whisper ran on the same cores. Threads of both spin, so each stopped the other in the middle of a step.

## The fix

`src/cpu/turn.rs`: the CPU calls of a process run one at a time, in the order they came. A call that has run for 20 ms (50 ms for a language model) gives its place to the calls that wait, at its next safe point: a window of a recording, a token of a language model, or a block of a voice. A voice also gives it away while its caller has a part. GPU calls do not wait.

## Before and after

`oploop/tail.py`, the same seeded arrivals for A and B, rounds in turns. p95 and p99 in ms.

| Load | Call | Calls | p95 | p99 | p99 B / A |
|---|---|---:|---:|---:|---:|
| Parakeet Redux alone | redux | 983 | 311 to 121 | 506 to 187 | 0.37 |
| Whisper tiny alone | whisper | 544 | 512 to 124 | 842 to 164 | 0.19 |
| Moonshine tiny alone | moonshine | 779 | 301 to 139 | 682 to 203 | 0.30 |
| Redux and Whisper | both | 888 | 343 to 112 | 850 to 263 | 0.31 |
| All kinds of calls | all | 897 | 667 to 192 | 1336 to 408 | 0.31 |
| All kinds of calls | redux | 279 | 567 to 120 | 1000 to 208 | 0.21 |
| All kinds of calls | whisper | 231 | 1126 to 137 | 1773 to 299 | 0.17 |
| All kinds of calls | moonshine | 309 | 175 to 138 | 222 to 300 | 1.35 |
| All kinds of calls | cleaner | 62 | 447 to 326 | 837 to 897 | 1.07 |
| Redux next to long recordings | redux | 289 | 148 to 145 | 439 to 290 | 0.66 |
| Cleaner, voice, and Moonshine | moonshine | 624 | 93 to 89 | 186 to 142 | 0.76 |
| Cleaner, voice, and Moonshine | cleaner | 175 | 237 to 226 | 332 to 368 | 1.11 |
| Cleaner, voice, and Moonshine | voice | 47 | 1718 to 1368 | 1893 to 1927 | 1.02 |
| Cleaner alone | cleaner | 129 | 235 to 225 | 374 to 310 | 0.83 |
| Voice alone | voice | 36 | 876 to 861 | 944 to 1577 | 1.67 |
| Dictation, 2.5 calls per second | redux | 72 | 59 to 59 | 91 to 84 | 0.93 |

One call at a time, no other call (`ab.py`, 200 clips, four rounds, the order of A and B in turns): Redux 1.003, Whisper tiny 1.002, Moonshine tiny 1.004. That is inside the 1 % noise of `ab.py`.

What these numbers do not show:

- The computer was about a third slower in this run than in an earlier one, on both sides. Compare A with B, not with another day.
- The p99 of a call with fewer than about 200 calls is one or two calls. Moonshine in "all" was 0.59 in one run and 1.35 in this one, so it is not a gain or a loss. The voice (36 calls) is one slow call in one round; the other round was 665 to 653.
- The p99 of the cleaner next to a voice was higher in all four rounds, by 2 to 30 %. This is the cost of the change.

## Noise floor

- The old build against itself: p99 of Redux 466 and 259 ms, of Redux with Whisper 998 and 731 ms. Calls that interleave do not repeat.
- The new build against itself, five rounds of Moonshine: 149 and 147 ms, median ratio 0.99.

## Each step, predicted and measured

A queue simulator with the measured time of each clip gave the predictions.

| Step | Predicted p99, ms | Measured p99, ms | Result |
|---|---|---|---|
| One call at a time | Redux 150, two teams 170 | 96, 166 | Kept |
| A slice of 20 ms | short calls 560 to 160 | Redux 768 to 149, Whisper 800 to 180 | Kept |
| More safe points in the voice | Moonshine 191 to 153 | 202 to 107 in "all" | Kept |
| 50 ms for the language model | cleaner p95 356 to 275 | 356 to 226 | Kept |

Rejected in the simulator: the shortest call first (p99 of two teams 186, against 170), and the call with the least used time first (long recordings 453 to about 1,300 ms).

Failed on the way:

- **A deadlock.** Moonshine and Whisper held the lock of their dictionary over all windows. With `trit_set_dictionary` between two calls, one call waited for the lock with the turn, and the other for the turn with the lock. They now copy the dictionary. `contract.py` runs this case.
- **Without slices**, short calls waited for a whole sentence of the voice: Moonshine 139 to 266 ms.
- **One slice for all calls** gave the cleaner a p95 1.5 times the old one next to a voice.

## The checks

- `oploop/contract.py`: 418 responses recorded once from `c3917e6` in `contract.lock.json` (speech with timestamps, cleaner, voice, and 15 bad requests for each speech model). They are the same byte for byte one at a time, and with eight threads on two engines. It also changes the dictionary during calls, and cancels a call that waits (it ends in 0 to 21 ms).
- Every text under load is compared with the text of the same call alone: 10,741 calls of the new builds, 0 different.
- CI, job `tail`: records the responses of the base of a pull request, checks its head against them, and fails when the p99 of Moonshine tiny is more than 1.5 times that of the base. Its first run on a GitHub runner, 371 calls: p95 575 to 416 ms, p99 905 to 531 ms, median ratio of the rounds 0.51, 0 wrong texts. The 1.5 comes from the desktop computer; set it again when the noise of the runner is known.

A pull request that changes texts on purpose fails the first check. Look at each difference, then delete the lock and record it again in that pull request.

Not caused by this change: with `TRIT_ISA=avx2`, Whisper tiny gives another text than the default path on 4 of 60 full clips, and with `scalar` on 4. v0.27.4 gives the same texts on the same clips, on each path.

## Structural changes that need a decision

The gains are from the simulator, for Redux.

1. **A second team on the other L3 domain.** Done on the same day: `oploop/LEDGER.md`, "Two CPU calls at once". The prediction was p99 176 to 95 ms at this rate, and 401 to 118 ms at 1.5 times the rate. Only on CPUs with two L3 domains, with about twice the CPU use at peak. Calls on the smaller cache are 1.37 times slower alone.
2. **A limit on calls that wait**, with an error above it. It bounds the wait under overload and does nothing at half load. It adds an error that callers must handle.
3. **A deadline for each call.** The same, for a caller that knows when an answer is too late.

## Changes to the API, not made

- **A priority in the options** (`"priority": "background"`): dictation would not wait for a long recording or a voice.
- **Text of a long recording window by window**, as the voice does with its parts: the first text after one window.
- **The length of the queue in a call**, so that a server can refuse work before it waits.
