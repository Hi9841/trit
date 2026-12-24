----------------------------- MODULE TeamJobs -----------------------------
\* How the workers of a team in `src/cpu/team.rs` get a job: `persistent_run`
\* and `for_each` publish it, `work` spins, parks and wakes, and `run_tasks`
\* takes the tasks. A task of `persistent_run` ends only when every thread of
\* the team has one, so a worker that sleeps through a job stops the call.
EXTENDS Naturals, FiniteSets

CONSTANTS
    Workers,
    Jobs,           \* jobs one after the other
    CountFirst      \* TRUE: `work` counts itself in `parked` before it looks at
                    \* the generation for the last time

VARIABLES
    generation,     \* `Shared::generation`
    claim,          \* `Shared::claim`: the job, and its next task
    done,           \* `Shared::done`
    parked,         \* `Shared::parked`
    owner,          \* the thread that holds `Shared::lock`
    asleep,         \* the threads in `wake.wait`, which gave the lock back
    seen,           \* `seen` of each worker
    pc,
    has             \* the job whose task a thread runs, 0 for none

vars == <<generation, claim, done, parked, owner, asleep, seen, pc, has>>

Caller == "caller"
Threads == Workers \cup {Caller}
Tasks == Cardinality(Threads)       \* `participants`
Free == "free"

Init ==
    /\ generation = 0 /\ claim = [job |-> 0, next |-> Tasks]
    /\ done = Tasks /\ parked = 0
    /\ owner = Free /\ asleep = {}
    /\ seen = [w \in Workers |-> 0]
    /\ pc = [t \in Threads |-> IF t = Caller THEN "publish" ELSE "spin"]
    /\ has = [t \in Threads |-> 0]

Go(t, to) == pc' = [pc EXCEPT ![t] = to]

-----------------------------------------------------------------------------
\* The caller, which holds `submit` for all of this.

\* `s.done.store(0)`, then `s.claim.store(.., Release)`. A late worker can take
\* a task before the generation changes.
Publish ==
    /\ pc[Caller] = "publish" /\ generation < Jobs
    /\ done' = 0
    /\ claim' = [job |-> generation + 1, next |-> 0]
    /\ Go(Caller, "raise")
    /\ UNCHANGED <<generation, parked, owner, asleep, seen, has>>

\* `s.generation.store(generation, SeqCst)`
Raise ==
    /\ pc[Caller] = "raise"
    /\ generation' = generation + 1
    /\ Go(Caller, "look")
    /\ UNCHANGED <<claim, done, parked, owner, asleep, seen, has>>

\* `if s.parked.load(SeqCst) > 0`
Look ==
    /\ pc[Caller] = "look"
    /\ Go(Caller, IF parked > 0 THEN "notify" ELSE "run")
    /\ UNCHANGED <<generation, claim, done, parked, owner, asleep, seen, has>>

\* `let _lock = s.lock.lock(); s.wake.notify_all();`
Notify ==
    /\ pc[Caller] = "notify" /\ owner = Free
    /\ asleep' = {}
    /\ Go(Caller, "run")
    /\ UNCHANGED <<generation, claim, done, parked, owner, seen, has>>

\* `while s.done.load(Acquire) < participants`
AllDone ==
    /\ pc[Caller] = "wait" /\ done = Tasks
    /\ Go(Caller, "publish")
    /\ UNCHANGED <<generation, claim, done, parked, owner, asleep, seen, has>>

-----------------------------------------------------------------------------
\* `run_tasks`, in the caller and in the workers.

Claim(t) ==
    /\ pc[t] = "run"
    /\ IF claim.next < Tasks
         THEN /\ claim' = [claim EXCEPT !.next = @ + 1]
              /\ has' = [has EXCEPT ![t] = claim.job]
              /\ Go(t, "task")
         ELSE /\ Go(t, IF t = Caller THEN "wait" ELSE "spin")
              /\ UNCHANGED <<claim, has>>
    /\ UNCHANGED <<generation, done, parked, owner, asleep, seen>>

\* The barriers of the session (`TeamBarrier.tla`): every task has a thread.
Task(t) ==
    /\ pc[t] = "task" /\ claim.next = Tasks
    /\ done' = done + 1
    /\ has' = [has EXCEPT ![t] = 0]
    /\ Go(t, "run")
    /\ UNCHANGED <<generation, claim, parked, owner, asleep, seen>>

-----------------------------------------------------------------------------
\* The loop of `work`.

Spin(w) ==
    /\ pc[w] = "spin"
    /\ IF generation # seen[w]
         THEN seen' = [seen EXCEPT ![w] = generation] /\ Go(w, "run")
         ELSE Go(w, "park") /\ UNCHANGED seen
    /\ UNCHANGED <<generation, claim, done, parked, owner, asleep, has>>

\* `let mut lock = s.lock.lock(); s.parked.fetch_add(1, SeqCst);`
Park(w) ==
    /\ pc[w] = "park" /\ owner = Free
    /\ owner' = w
    /\ parked' = IF CountFirst THEN parked + 1 ELSE parked
    /\ Go(w, "check")
    /\ UNCHANGED <<generation, claim, done, asleep, seen, has>>

\* `while s.generation.load(SeqCst) == seen`
Check(w) ==
    /\ pc[w] = "check"
    /\ Go(w, IF generation = seen[w] THEN "sleep" ELSE "leave")
    /\ UNCHANGED <<generation, claim, done, parked, owner, asleep, seen, has>>

\* `s.wake.wait(&mut lock)`: gives the lock back and sleeps, in one step.
Sleep(w) ==
    /\ pc[w] = "sleep"
    /\ parked' = IF CountFirst THEN parked ELSE parked + 1
    /\ owner' = Free
    /\ asleep' = asleep \cup {w}
    /\ Go(w, "asleep")
    /\ UNCHANGED <<generation, claim, done, seen, has>>

Wake(w) ==
    /\ pc[w] = "asleep" /\ w \notin asleep /\ owner = Free
    /\ owner' = w
    /\ parked' = IF CountFirst THEN parked ELSE parked - 1
    /\ Go(w, "check")
    /\ UNCHANGED <<generation, claim, done, asleep, seen, has>>

\* `s.parked.fetch_sub(1, SeqCst)`, and the lock drops.
Leave(w) ==
    /\ pc[w] = "leave"
    /\ parked' = IF CountFirst THEN parked - 1 ELSE parked
    /\ owner' = Free
    /\ Go(w, "spin")
    /\ UNCHANGED <<generation, claim, done, asleep, seen, has>>

Work(w) == Spin(w) \/ Park(w) \/ Check(w) \/ Sleep(w) \/ Wake(w) \/ Leave(w)
Call == Publish \/ Raise \/ Look \/ Notify \/ AllDone
Run(t) == Claim(t) \/ Task(t)

Next == Call \/ (\E t \in Threads : Run(t)) \/ (\E w \in Workers : Work(w))

\* A lock that is free again and again goes to each thread that wants it (SF).
Spec ==
    /\ Init /\ [][Next]_vars
    /\ SF_vars(Call) /\ \A t \in Threads : WF_vars(Run(t))
    /\ \A w \in Workers : SF_vars(Park(w)) /\ SF_vars(Wake(w)) /\ WF_vars(Work(w))

-----------------------------------------------------------------------------
\* The closure of a job lives until the caller has seen all of its tasks end:
\* no thread has a task of an older job.
TasksOfThisJob ==
    \A t \in Threads : has[t] # 0 => has[t] = claim.job /\ pc[Caller] # "publish"

\* Every job ends. A lost wake leaves a task that no thread takes.
JobsEnd == <>[](generation = Jobs /\ pc[Caller] = "publish")
=============================================================================
