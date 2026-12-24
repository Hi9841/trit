----------------------------- MODULE GpuWindow -----------------------------
\* A decoder on the GPU has the state of one window, and several callers want
\* it. Each window gets a number, and a step with an old number goes to the CPU.
\*
\*   Whisper on CUDA      `begin_window`, `feed`, `step_beams` and `invalidate` in
\*                        `src/gpu/cuda/whisper_decoder.rs`
\*   Whisper on Vulkan    the same in `src/gpu/whisper_decoder.rs`
\*   Moonshine on CUDA    `begin_beams`, `step_beams` and `transcribe_greedy` in
\*                        `src/gpu/cuda/moonshine.rs`
\*
\* `src/models/families/whisper/model/gpu.rs` has the lock `window`, and
\* `move_to_cpu` in `model.rs` the takeover. One action is one call of the
\* decoder, which has its own lock (`work`, `state`) for that time.
EXTENDS Naturals, FiniteSets

CONSTANTS
    Searches,       \* callers that decode step by step
    Greedy,         \* callers that take one call of the decoder (Moonshine)
    Steps, Faults,  \* steps of a search, and errors of the GPU in all
    Lock,           \* TRUE: a search has `window` from its start to its end
    NumberFirst,    \* TRUE: a window takes its number before it writes the state.
                    \* FALSE: after its encoder worked (Whisper on CUDA)
    Restart,        \* TRUE: `invalidate` starts the numbers again (Whisper on CUDA)
    GreedyCounts    \* TRUE: a greedy call takes a number too

VARIABLES
    window,         \* who has the lock
    number, audio,  \* on the GPU: the window that runs, and whose audio is there
    history,        \* on the GPU: tokens of the sequence
    place,          \* the window number of each search, 0 when it is on the CPU
    pc, tokens,     \* tokens that a search has
    faults,
    mixed           \* TRUE when a step read the audio of another caller

vars == <<window, number, audio, history, place, pc, tokens, faults, mixed>>
Callers == Searches \cup Greedy
Free == "free"
Nothing == "nothing"

Init ==
    /\ window = Free /\ number = 0 /\ audio = Nothing /\ history = 0
    /\ place = [c \in Callers |-> 0] /\ pc = [c \in Callers |-> "start"]
    /\ tokens = [c \in Callers |-> 0]
    /\ faults = Faults /\ mixed = FALSE

Go(c, to) == pc' = [pc EXCEPT ![c] = to]

\* `let _window = self.model.window();`
TakeWindow(c) ==
    /\ pc[c] = "start" /\ c \in Searches
    /\ IF Lock THEN window = Free /\ window' = c ELSE UNCHANGED window
    /\ Go(c, "begin")
    /\ UNCHANGED <<number, audio, history, place, tokens, faults, mixed>>

\* `encode_session`: the encoder writes the audio, and the window gets its number.
Begin(c) ==
    /\ pc[c] = "begin"
    /\ number' = number + 1 /\ audio' = c /\ history' = 0
    /\ place' = [place EXCEPT ![c] = number + 1]
    /\ Go(c, "step")
    /\ UNCHANGED <<window, tokens, faults, mixed>>

\* The encoder fails after it wrote a part of the audio.
BeginFails(c) ==
    /\ pc[c] = "begin" /\ faults > 0
    /\ faults' = faults - 1
    /\ number' = IF NumberFirst THEN number + 1 ELSE number
    /\ audio' = c
    /\ Go(c, "step")
    /\ UNCHANGED <<window, history, place, tokens, mixed>>

\* `feed` or `step` with the number and the length of this search.
Holds(c) == place[c] = number /\ history >= tokens[c]
Step(c) ==
    /\ pc[c] = "step" /\ place[c] # 0 /\ tokens[c] < Steps
    /\ IF Holds(c)
         THEN /\ mixed' = (mixed \/ audio # c)
              /\ history' = tokens[c] + 1
              /\ tokens' = [tokens EXCEPT ![c] = @ + 1]
              /\ UNCHANGED place
         ELSE /\ place' = [place EXCEPT ![c] = 0]           \* `move_to_cpu`
              /\ UNCHANGED <<mixed, history, tokens>>
    /\ UNCHANGED <<window, number, audio, pc, faults>>

\* An error in a step, which can have written a part of the state.
StepFails(c) ==
    /\ pc[c] = "step" /\ place[c] # 0 /\ tokens[c] < Steps /\ Holds(c) /\ faults > 0
    /\ faults' = faults - 1
    /\ number' = IF Restart THEN 0 ELSE number
    /\ history' = 0
    /\ place' = [place EXCEPT ![c] = 0]
    /\ UNCHANGED <<window, audio, pc, tokens, mixed>>

\* On the CPU, which read the audio and the tokens of this search again.
CpuStep(c) ==
    /\ pc[c] = "step" /\ place[c] = 0 /\ tokens[c] < Steps
    /\ tokens' = [tokens EXCEPT ![c] = @ + 1]
    /\ UNCHANGED <<window, number, audio, history, place, pc, faults, mixed>>

End(c) ==
    /\ pc[c] = "step" /\ tokens[c] = Steps
    /\ window' = IF Lock THEN Free ELSE window
    /\ Go(c, "over")
    /\ UNCHANGED <<number, audio, history, place, tokens, faults, mixed>>

\* `transcribe_greedy`: the encoder and all tokens in one call of the decoder,
\* which writes over the audio and the caches of a search.
GreedyCall(c) ==
    /\ pc[c] = "start" /\ c \in Greedy
    /\ number' = IF GreedyCounts THEN number + 1 ELSE number
    /\ audio' = c
    /\ Go(c, "over")
    /\ UNCHANGED <<window, history, place, tokens, faults, mixed>>

Goes(c) == TakeWindow(c) \/ Begin(c) \/ Step(c) \/ CpuStep(c) \/ End(c) \/ GreedyCall(c)
Next == \E c \in Callers : Goes(c) \/ BeginFails(c) \/ StepFails(c)
Spec == Init /\ [][Next]_vars /\ \A c \in Callers : SF_vars(Goes(c))

-----------------------------------------------------------------------------
\* A step never reads the window of another caller.
OwnAudio == ~mixed

\* Each call ends, on the GPU or on the CPU.
CallsEnd == <>[](\A c \in Callers : pc[c] = "over")
=============================================================================
