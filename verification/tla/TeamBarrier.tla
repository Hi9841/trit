---------------------------- MODULE TeamBarrier ----------------------------
\* The barrier between the phases of one `persistent_run` in `src/cpu/team.rs`:
\* `Worker::barrier`, `PersistentState::park` and `abort`. The phases are those
\* of a decoder step with a `Pace`: all threads read their shares in one, and
\* in the next rank 0 writes the shares (`end_step`) while the others wait.
EXTENDS Naturals, FiniteSets

CONSTANTS
    Threads,        \* rank 0 is the number 0
    Phases,
    MayPanic,       \* TRUE: one thread can panic in a phase
    WakeInLock,     \* TRUE: the last arrival takes the lock before it notifies
    PlanAlone       \* TRUE: a barrier lies between reading a share and `end_step`

VARIABLES
    arrived,        \* `arrived`
    sense,          \* `sense`: [phase, waiting], its bits 0 and 1
    aborted,
    owner,          \* the thread that holds `lock`
    asleep,         \* the threads in `wake.wait`
    pc,
    phase,          \* barriers that a thread passed
    came            \* barriers at which it arrived

vars == <<arrived, sense, aborted, owner, asleep, pc, phase, came>>

Free == 99      \* no rank
Go(t, to) == pc' = [pc EXCEPT ![t] = to]

\* The phases in which the threads read their shares, and those at whose end
\* rank 0 writes them.
Reads(p) == p < Phases /\ (PlanAlone => p % 2 = 0)
Plans(p) == p < Phases /\ (PlanAlone => p % 2 = 1)

\* `local_sense` after the arrival: the phase bit that ends this wait.
Wanted(t) == came[t] % 2

Init ==
    /\ arrived = 0 /\ sense = [phase |-> 0, waiting |-> FALSE]
    /\ aborted = FALSE /\ owner = Free /\ asleep = {}
    /\ pc = [t \in Threads |-> "work"]
    /\ phase = [t \in Threads |-> 0] /\ came = [t \in Threads |-> 0]

-----------------------------------------------------------------------------
\* The end of the work of a phase, and `st.aborted` at the start of `barrier`.
Enter(t) ==
    /\ pc[t] = "work"
    /\ Go(t, IF phase[t] = Phases \/ aborted THEN "out"
             ELSE IF t = 0 /\ Plans(phase[t]) THEN "plan" ELSE "arrive")
    /\ UNCHANGED <<arrived, sense, aborted, owner, asleep, phase, came>>

\* `end_step`: `Seen::step` writes the shares of the next step.
Plan(t) ==
    /\ pc[t] = "plan"
    /\ Go(t, "arrive")
    /\ UNCHANGED <<arrived, sense, aborted, owner, asleep, phase, came>>

\* `st.arrived.fetch_add(1, AcqRel)`; the last one stores 0.
Arrive(t) ==
    /\ pc[t] = "arrive"
    /\ came' = [came EXCEPT ![t] = @ + 1]
    /\ IF arrived + 1 = Cardinality(Threads)
         THEN arrived' = 0 /\ Go(t, "flip")
         ELSE arrived' = arrived + 1 /\ Go(t, "spin")
    /\ UNCHANGED <<sense, aborted, owner, asleep, phase>>

Pass(t) ==
    IF aborted THEN Go(t, "out") /\ UNCHANGED phase
    ELSE Go(t, "work") /\ phase' = [phase EXCEPT ![t] = @ + 1]

\* `st.sense.swap(next_sense, AcqRel) & WAITING`
Flip(t) ==
    /\ pc[t] = "flip"
    /\ sense' = [phase |-> Wanted(t), waiting |-> FALSE]
    /\ IF sense.waiting THEN Go(t, "notify") /\ UNCHANGED phase ELSE Pass(t)
    /\ UNCHANGED <<arrived, aborted, owner, asleep, came>>

Notify(t) ==
    /\ pc[t] = "notify"
    /\ WakeInLock => owner = Free
    /\ asleep' = {}
    /\ Pass(t)
    /\ UNCHANGED <<arrived, sense, aborted, owner, came>>

\* The loop of 16,384 looks, which can end at any time without the phase.
Spin(t) ==
    /\ pc[t] = "spin"
    /\ IF sense.phase = Wanted(t) THEN Pass(t)
       ELSE Go(t, IF aborted THEN "out" ELSE "park") /\ UNCHANGED phase
    /\ UNCHANGED <<arrived, sense, aborted, owner, asleep, came>>

\* `park`: the lock, then `sense.compare_exchange(old, old | WAITING)`.
Park(t) ==
    /\ pc[t] = "park" /\ owner = Free
    /\ owner' = t
    /\ sense' = IF sense.phase = Wanted(t) THEN sense ELSE [sense EXCEPT !.waiting = TRUE]
    /\ Go(t, "check")
    /\ UNCHANGED <<arrived, aborted, asleep, phase, came>>

\* `while phase != next && !aborted`
Check(t) ==
    /\ pc[t] = "check"
    /\ IF sense.phase = Wanted(t) \/ aborted
         THEN owner' = Free /\ Pass(t)
         ELSE Go(t, "sleep") /\ UNCHANGED <<owner, phase>>
    /\ UNCHANGED <<arrived, sense, aborted, asleep, came>>

\* `self.wake.wait(&mut guard)`
Sleep(t) ==
    /\ pc[t] = "sleep"
    /\ asleep' = asleep \cup {t} /\ owner' = Free
    /\ Go(t, "asleep")
    /\ UNCHANGED <<arrived, sense, aborted, phase, came>>

Wake(t) ==
    /\ pc[t] = "asleep" /\ t \notin asleep /\ owner = Free
    /\ owner' = t
    /\ Go(t, "check")
    /\ UNCHANGED <<arrived, sense, aborted, asleep, phase, came>>

\* A panic in a phase: `abort` stores, and notifies with the lock.
Panic(t) ==
    /\ MayPanic /\ ~aborted
    /\ pc[t] = "work" /\ owner = Free
    /\ aborted' = TRUE /\ asleep' = {}
    /\ Go(t, "out")
    /\ UNCHANGED <<arrived, sense, owner, phase, came>>

Step(t) ==
    Enter(t) \/ Plan(t) \/ Arrive(t) \/ Flip(t) \/ Notify(t) \/ Spin(t) \/ Check(t) \/ Sleep(t)
Next == \E t \in Threads : Step(t) \/ Park(t) \/ Wake(t) \/ Panic(t)

Spec ==
    /\ Init /\ [][Next]_vars
    /\ \A t \in Threads : SF_vars(Step(t)) /\ SF_vars(Park(t)) /\ SF_vars(Wake(t))

-----------------------------------------------------------------------------
\* A thread that passed a barrier knows that all others arrived at it.
NobodyIsAhead == \A t, u \in Threads : phase[t] <= came[u]

\* Nobody reads a share while rank 0 writes the shares.
SharesStay == pc[0] = "plan" => \A t \in Threads : ~(pc[t] = "work" /\ Reads(phase[t]))

\* All threads leave, also after a panic.
AllLeave == <>[](\A t \in Threads : pc[t] = "out")
=============================================================================
