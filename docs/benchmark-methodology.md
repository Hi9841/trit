# Benchmark methodology

How Trit is compared with other speech-to-text engines, and what makes two runs
of the benchmark give the same result. The harness is `bench/arena.py`. Each rule
below has a number, and `bench/test_arena.py` has a test with that number: a rule
without a test is not a rule, and the test suite fails when one is missing.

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
| D2 | **The clips are files, not a recipe.** Synthetic clips are never made again for a run: another Windows voice gives another sound. The lock says where to get each file |
| D3 | **The order is fixed.** The engines of a model take turns, and each round starts with the next engine. No clock and no random number decides the order |
| D4 | **The amount of work is fixed.** Speed and words have sets of their own, the same for each engine and each model (D9). A speed cell has 3 rounds, each in a new process, and each round has the same calls. A fast engine is over in a moment, so a round repeats the whole set until it takes about 10 s, an odd number of times and at most 31; the median pass counts. How often is in the lock (`bench/arena_speeds.json`), not decided during the run. The harness never drops a round or a clip because an engine is fast or slow. With several callers, each caller has a fixed list of clips; the time for all of them is measured, not the number of clips in some seconds |
| D5 | **The same start.** Each engine, model, device, and round has a new process: load, one warm-up clip, 10 s of rest, the warm-up clip for 2 s, then the measured calls. Load, the first call, and the first call after the rest are measured in the same place, and are results of their own. The 2 s are there because a graphics card without work for 7 s goes to a tenth of its clock: without them the same build took 0.37 to 0.66 s for the same clips |
| D6 | **Fixed settings.** Threads, precision, beams, batch size, and language are in the lock and in the result. Sampling is off or has a fixed seed. An engine that decides by itself (dynamic batches, a change of precision) is asked what it did, and the result says so |
| D7 | **One result file.** The report reads only that file. The same file gives the same tables, the same charts, and the same page, byte for byte. No number is typed by hand |
| D8 | **A new version is a new lock.** An engine, a model, or a clip changes in a commit of its own, and then all engines of that model run again. Results of two locks never stand in one table |
| D9 | **Three sets, all in the lock.** *Words:* all 456 clips, one pass, because errors need many clips. *Speed:* 60 of them, picked once by length (from 1 to 30 s, as often as in the whole set), 3 rounds, because a median needs few clips and many repeats. *Threads:* 12 of the 60, for the table with 1, 4, 8, and 16 threads. Nobody gets another set, however slow the engine is |

## Consistent: C rules

| Rule | |
|---|---|
| C1 | **A quiet computer.** A run starts when all other programs together take at most 10 % of the CPU and at most 10 % of the GPU for 30 s, and both are recorded during the run. Interrupts and the kernel are not another program: some engines cause 3 cores of interrupts with their many small calls of the GPU, and this has a number of its own in the result. The suite waits for that as long as it takes. Above 10 % of one of them the round does not count and is repeated, up to 8 times |
| C2 | **A control in each session.** Trit runs first and last, as if it were two engines. The two must agree within 3 %. (The first plan said 1 % for short clips. Trit against itself moves by 1 to 2 % on this computer, so the limit is what the computer can tell apart, and C4 makes no claim below it.) If not, the whole session does not count, also when Trit looks good in it |
| C3 | **The spread is part of the number.** The value is the median of the 3 rounds, and the lowest and the highest round stand next to it. If they are more than 5 % apart, the cell runs once more from the start. If it is still so, the table marks it as unstable |
| C4 | **No winner inside the noise.** Two engines whose ranges overlap, or that are less than 3 % apart, are "no difference", for speed. For words it needs a sign test over the recordings (p < 0.05) |
| C5 | **The hardware did nothing special.** The clocks of the CPU and the GPU, the temperature, the power plan, the driver, and the Windows build are recorded. On a CPU with two kinds of cores, Windows picks the kind by chance, which was 20 % for some engines: a run on the GPU has a fixed place, the faster half or all cores, whichever was better for that engine with that model. The power saving of the graphics driver stays as Windows users have it. It lowers the clock for an engine that gives the card little work, so such an engine can have two speeds: C3 marks it as unstable. A run with an error of the graphics driver in the Windows event log (NVIDIA 13, 14, 153) does not count, for any engine |
| C6 | **The whole suite runs twice** before a result is published, in two sessions with a restart of the computer between them. The medians of the two must agree within 5 % in each cell, and the page shows the largest difference that was found |

A rule for throwing a run away is written here before the run, holds for each engine
in the same way, and never looks at who is faster. The harness counts the runs that it
threw away, with the reason, and the report prints the list.

## Fair: F rules

| Rule | |
|---|---|
| F1 | CPU seconds for each minute of audio and the mean number of busy cores stand next to each time; on the GPU also the energy, less that of an idle card. No claim about batteries |
| F2 | The CPU runs at 1, 4, 8, and 16 threads. Fewer threads on a desktop are called that, not "laptop". Another computer has its own table |
| F3 | All engines have the same number of threads in the main table, counted in the running process. A second table gives each engine its own best number |
| F4 | Private memory, mapped files, and video memory are separate numbers, without the empty Python process, at the peak and after the last call |
| F5 | One clip after the other, a long recording, a folder, and 1, 4, and 16 callers are all main results. An engine with a batch mode uses it |
| F6 | Load with a cold and with a warm file cache, the first call, and the later calls are separate numbers |
| F7 | Each row names its file, its precision, and its search. An engine with several files for a model has the fastest one that gives a right text, for the CPU and for the GPU. A run whose texts are mostly empty is a failure, not a speed. Greedy and beam search are never ranked in one list without saying so |
| F8 | All engines of a model run in one session, on one build of Trit with its commit |
| F9 | Every engine runs on every clip of each set (D9): word errors never come from a part of the clips, and a speed row says that it is from the speed set |
| F10 | One test starts from WAV files at 48 and 44.1 kHz with their silence, and has the reading and the resampling inside the timer |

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

## Run it

`bench/comparison.md` has the commands: get the files of the lock, check them, run the suite,
write the report. A run can be stopped and goes on where it stopped; a session that was cut
starts again from its first engine, because of C2.
