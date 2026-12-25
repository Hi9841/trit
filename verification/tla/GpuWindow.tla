----------------------------- MODULE GpuWindow -----------------------------
\* A decoder on the GPU has places for windows, and several callers want it. Each
\* window gets a number, and a step with an old number goes to the CPU. A window
\* that is alone has place 0. Those of a recording have the others, here one.
\*
\*   Whisper on CUDA      `begin_window`, `feed`, `step_beams` and `invalidate` in
\*                        `src/gpu/cuda/whisper_decoder.rs`
\*   Whisper on Vulkan    the same in `src/gpu/whisper_decoder.rs`
\*   Moonshine on CUDA    `begin_beams`, `step_beams` and `transcribe_greedy` in
\*                        `src/gpu/cuda/moonshine.rs`
\*
\* `src/models/families/whisper/model/gpu.rs` has the locks `window` and
\* `recording`, `Turn::pass` in `model.rs` lets the others go first between two
\* steps of a recording, and `move_to_cpu` there is the takeover. One action is one call of the
\* decoder, which has its own lock (`work`, `state`) for that time.
EXTENDS Naturals, FiniteSets

CONSTANTS
    Searches,       \* callers that decode step by step
    Recordings,     \* those of them with several windows, which can pass
    Greedy,         \* callers that take one call of the decoder (Moonshine)
    Steps, Faults,  \* steps of a search, and errors of the GPU in all
    Lock,           \* TRUE: a search has `window` from its start to its end
    NumberFirst,    \* TRUE: a window takes its number before it writes the state.
                    \* FALSE: after its encoder worked (Whisper on CUDA)
    Restart,        \* TRUE: `invalidate` starts the numbers again (Whisper on CUDA)
    GreedyCounts,   \* TRUE: a greedy call takes a number too
    Apart           \* TRUE: a recording leaves place 0 free

VARIABLES
    window,         \* who has the lock `window`
    recording,      \* who has the lock `recording`
    last,           \* the last number that a window got
    number, audio,  \* on the GPU, for each place: its window, and whose audio is there
    history,        \* on the GPU, for each place: tokens of the sequence
    place,          \* the window number of each search, 0 when it is on the CPU
    pc, tokens,     \* tokens that a search has
    faults,
    mixed           \* TRUE when a step read the audio of another caller

vars == <<window, recording, last, number, audio, history, place, pc, tokens, faults, mixed>>
locks == <<window, recording>>
Callers == Searches \cup Greedy
Free == "free"
Nothing == "nothing"

Places == {0, 1}
At(c) == IF Apart /\ c \in Recordings THEN 1 ELSE 0

Init ==
    /\ window = Free /\ recording = Free /\ last = 0
    /\ number = [p \in Places |-> 0] /\ audio = [p \in Places |-> Nothing]
    /\ history = [p \in Places |-> 0]
    /\ place = [c \in Callers |-> 0] /\ pc = [c \in Callers |-> "start"]
    /\ tokens = [c \in Callers |-> 0]
    /\ faults = Faults /\ mixed = FALSE

Go(c, to) == pc' = [pc EXCEPT ![c] = to]

\* `Engine::turn`: a recording takes a lock of its own first.
TakeRecording(c) ==
    /\ pc[c] = "start" /\ c \in Recordings /\ recording = Free
    /\ recording' = c
    /\ Go(c, "turn")
    /\ UNCHANGED <<window, last, number, audio, history, place, tokens, faults, mixed>>

TakeWindow(c) ==
    /\ \/ pc[c] = "start" /\ c \in Searches \ Recordings
       \/ pc[c] = "turn"
    /\ IF Lock THEN window = Free /\ window' = c ELSE UNCHANGED window
    /\ Go(c, "begin")
    /\ UNCHANGED <<recording, last, number, audio, history, place, tokens, faults, mixed>>

\* `Turn::pass` between two steps: `MutexGuard::bump` gives the lock to a call
\* that waits, and takes it again after that. A step comes before the next pass.
Pass(c) ==
    /\ pc[c] = "step" /\ c \in Recordings /\ tokens[c] < Steps
    /\ window' = Free
    /\ Go(c, "passed")
    /\ UNCHANGED <<recording, last, number, audio, history, place, tokens, faults, mixed>>

GoOn(c) ==
    /\ pc[c] = "passed" /\ window = Free
    /\ window' = c
    /\ Go(c, "must step")
    /\ UNCHANGED <<recording, last, number, audio, history, place, tokens, faults, mixed>>

\* `begin_slot`: the encoder writes the audio, and the window gets its number.
Begin(c) ==
    /\ pc[c] = "begin"
    /\ last' = last + 1
    /\ number' = [number EXCEPT ![At(c)] = last + 1]
    /\ audio' = [audio EXCEPT ![At(c)] = c]
    /\ history' = [history EXCEPT ![At(c)] = 0]
    /\ place' = [place EXCEPT ![c] = last + 1]
    /\ Go(c, "step")
    /\ UNCHANGED <<locks, tokens, faults, mixed>>

\* The encoder fails after it wrote a part of the audio.
BeginFails(c) ==
    /\ pc[c] = "begin" /\ faults > 0
    /\ faults' = faults - 1
    /\ last' = IF NumberFirst THEN last + 1 ELSE last
    /\ number' = IF NumberFirst THEN [number EXCEPT ![At(c)] = last + 1] ELSE number
    /\ audio' = [audio EXCEPT ![At(c)] = c]
    /\ Go(c, "step")
    /\ UNCHANGED <<locks, history, place, tokens, mixed>>

\* `feed` or `step` with the number and the length of this search.
Runs(c) == pc[c] \in {"step", "must step"}
Holds(c) == place[c] = number[At(c)] /\ history[At(c)] >= tokens[c]
Step(c) ==
    /\ Runs(c) /\ place[c] # 0 /\ tokens[c] < Steps
    /\ IF Holds(c)
         THEN /\ mixed' = (mixed \/ audio[At(c)] # c)
              /\ history' = [history EXCEPT ![At(c)] = tokens[c] + 1]
              /\ tokens' = [tokens EXCEPT ![c] = @ + 1]
              /\ Go(c, "step")
              /\ UNCHANGED place
         ELSE /\ place' = [place EXCEPT ![c] = 0]           \* `move_to_cpu`
              /\ UNCHANGED <<mixed, history, tokens, pc>>
    /\ UNCHANGED <<locks, last, number, audio, faults>>

\* An error in a step, which can have written a part of the state. After it no
\* window goes on at any place.
StepFails(c) ==
    /\ Runs(c) /\ place[c] # 0 /\ tokens[c] < Steps /\ Holds(c) /\ faults > 0
    /\ faults' = faults - 1
    /\ IF Restart
         THEN last' = 0 /\ number' = [p \in Places |-> 0]
         ELSE UNCHANGED <<last, number>>
    /\ history' = [p \in Places |-> 0]
    /\ place' = [place EXCEPT ![c] = 0]
    /\ UNCHANGED <<locks, audio, pc, tokens, mixed>>

\* On the CPU, which read the audio and the tokens of this search again.
CpuStep(c) ==
    /\ Runs(c) /\ place[c] = 0 /\ tokens[c] < Steps
    /\ tokens' = [tokens EXCEPT ![c] = @ + 1]
    /\ Go(c, "step")
    /\ UNCHANGED <<locks, last, number, audio, history, place, faults, mixed>>

End(c) ==
    /\ pc[c] = "step" /\ tokens[c] = Steps
    /\ window' = IF Lock THEN Free ELSE window
    /\ recording' = IF recording = c THEN Free ELSE recording
    /\ Go(c, "over")
    /\ UNCHANGED <<last, number, audio, history, place, tokens, faults, mixed>>

\* `transcribe_greedy`: the encoder and all tokens in one call of the decoder,
\* which writes over the audio and the caches of a search.
GreedyCall(c) ==
    /\ pc[c] = "start" /\ c \in Greedy
    /\ last' = IF GreedyCounts THEN last + 1 ELSE last
    /\ number' = IF GreedyCounts THEN [number EXCEPT ![0] = last + 1] ELSE number
    /\ audio' = [audio EXCEPT ![0] = c]
    /\ Go(c, "over")
    /\ UNCHANGED <<locks, history, place, tokens, faults, mixed>>

Goes(c) ==
    \/ TakeRecording(c) \/ TakeWindow(c) \/ GoOn(c)
    \/ Begin(c) \/ Step(c) \/ CpuStep(c) \/ End(c) \/ GreedyCall(c)
Next == \E c \in Callers : Goes(c) \/ Pass(c) \/ BeginFails(c) \/ StepFails(c)
Spec == Init /\ [][Next]_vars /\ \A c \in Callers : SF_vars(Goes(c))

-----------------------------------------------------------------------------
\* A step never reads the window of another caller.
OwnAudio == ~mixed

\* A search leaves the GPU only after an error, not because another one came.
OnlyErrorsLeave ==
    \A c \in Searches : Runs(c) /\ place[c] = 0 => faults < Faults

\* Each call ends, on the GPU or on the CPU.
CallsEnd == <>[](\A c \in Callers : pc[c] = "over")
=============================================================================
