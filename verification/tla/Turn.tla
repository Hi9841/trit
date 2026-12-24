------------------------------- MODULE Turn --------------------------------
\* The queue of CPU calls in `src/cpu/turn.rs`, on a CPU with two L3 domains.
\* One long call runs its parts with a helper (`parts`). Short calls come at any
\* time, and are cancelled while they wait, or give their turn away once.
\*
\* Each action is what one thread does under one lock of `CALLS`, or between
\* two of them. Time is left out: a slice, and the 500 ms of `MEET_FOR`, can
\* end at any moment. A thread that waits looks every 20 ms (`park_timeout`),
\* so no action needs an `unpark`.
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Shorts,      \* the short calls
    OneCache,    \* those of them with `Spread::OneCache`; the others take all cores
    Passes,      \* those of them that give their turn away once
    Parts,       \* parts of the long call
    Faults,      \* TRUE: the long call can panic, and its caller can cancel it
    NoneLeft,    \* TRUE: a caller that ends leaves no part, also by a panic
    PassUntil    \* what ends the wait of a `pass` in `parts`: "done" or "cancelled"

VARIABLES
    list,        \* `Calls::list`: [number, who, helper, lane]
    met,         \* `Calls::meet()`: calls met in the last 500 ms
    mine,        \* `MINE` of each thread: [number, lane], or none
    pc, back,    \* where a thread is, and where it goes on after `wait`
    next,        \* `next`: the first part that nobody took
    cancel       \* the caller of the long call cancelled it

vars == <<list, met, mine, pc, back, next, cancel>>

Main == "main"
Helper == "helper"
Threads == Shorts \cup {Main, Helper}
None == "none"
Nobody == [number |-> 0, lane |-> None]

-----------------------------------------------------------------------------
\* `Calls::start` and what it calls.

LanesIn(l) == {l[i].lane : i \in DOMAIN l} \ {None}
Waits(l) == \E i \in DOMAIN l : l[i].lane = None
HelperIn(l) == \E i \in DOMAIN l : l[i].helper

FreeLane(running, oneCache, share) ==
    CASE running = {} -> IF share \/ oneCache THEN "First" ELSE "Whole"
      [] running = {"First"} -> "Second"
      [] running = {"Second"} -> "First"
      [] OTHER -> None

RECURSIVE Fill(_, _)
Fill(l, share) ==
    IF ~Waits(l) THEN l
    ELSE LET i == CHOOSE i \in DOMAIN l :
                     l[i].lane = None /\ \A j \in 1..(i - 1) : l[j].lane # None
             lane == FreeLane(LanesIn(l), l[i].who \in OneCache, share)
         IN IF lane = None THEN l ELSE Fill([l EXCEPT ![i].lane = lane], share)

Start(l) ==
    LET meets == met \/ Cardinality({i \in DOMAIN l : ~l[i].helper}) > 1
    IN /\ met' = meets
       /\ list' = Fill(l, meets \/ HelperIn(l))

Without(number) == SelectSeq(list, LAMBDA call : call.number # number)

\* The lane of the call that `t` has in the list.
Entry(t) == CHOOSE i \in DOMAIN list : list[i].who = t

\* `remove`, for `leave` and for a wait that ends without a turn.
Leave(t) ==
    /\ mine' = [mine EXCEPT ![t] = Nobody]
    /\ IF mine[t].number = 0 THEN UNCHANGED <<list, met>> ELSE Start(Without(mine[t].number))

\* The first half of `wait`: into the queue.
Enter(t, then) ==
    /\ LET number == IF list = <<>> THEN 1 ELSE list[Len(list)].number + 1
       IN Start(Append(list, [number |-> number, who |-> t, helper |-> t = Helper, lane |-> None]))
    /\ pc' = [pc EXCEPT ![t] = "wait"]
    /\ back' = [back EXCEPT ![t] = then]
    /\ UNCHANGED mine

\* The second half: the thread finds that it has a lane.
Granted(t) ==
    /\ pc[t] = "wait"
    /\ list[Entry(t)].lane # None
    /\ mine' = [mine EXCEPT ![t] = [number |-> list[Entry(t)].number, lane |-> list[Entry(t)].lane]]
    /\ pc' = [pc EXCEPT ![t] = IF back[t] = "helps" THEN "work" ELSE back[t]]
    /\ UNCHANGED <<list, met, back, next, cancel>>

-----------------------------------------------------------------------------
\* `parts`: the caller and the helper.

Done == cancel \/ next >= Parts

\* Whether a wait of the long call ends without a turn.
GivesUp(t) ==
    CASE back[t] = "split" -> cancel                             \* `take`
      [] back[t] = "helps" -> Done                               \* the first wait of the helper
      [] OTHER -> IF PassUntil = "done" THEN Done ELSE cancel    \* `pass`

GiveUp(t) ==
    /\ pc[t] = "wait"
    /\ GivesUp(t)
    /\ Start(Without(list[Entry(t)].number))
    /\ pc' = [pc EXCEPT ![t] = IF back[t] = "helps" THEN "loop"
                               ELSE IF back[t] = "split" THEN "over" ELSE back[t]]
    /\ UNCHANGED <<mine, back, next, cancel>>

Take ==
    /\ pc[Main] = "take"
    /\ Enter(Main, "split")
    /\ UNCHANGED <<next, cancel>>

\* `split`: leaves one domain to the helper, which can be in the queue before it.
Split ==
    /\ pc[Main] = "split"
    /\ IF mine[Main].lane = "Whole" /\ ~met
         THEN /\ Start([list EXCEPT ![Entry(Main)].lane = "First"])
              /\ mine' = [mine EXCEPT ![Main].lane = "First"]
         ELSE UNCHANGED <<list, met, mine>>
    /\ pc' = [pc EXCEPT ![Main] = "work"]
    /\ UNCHANGED <<back, next, cancel>>

\* The loop `while !done() && !stop()` of `work`. Only the helper has a `stop`.
\* `fetch_add` gives each part to one thread.
Work(t) ==
    /\ pc[t] = "work"
    /\ pc' = [pc EXCEPT ![t] = IF Done \/ (t = Helper /\ met) THEN "end" ELSE "claim"]
    /\ UNCHANGED <<list, met, mine, back, next, cancel>>

Claim(t) ==
    /\ pc[t] = "claim"
    /\ next' = next + 1
    /\ pc' = [pc EXCEPT ![t] = IF next < Parts THEN "run" ELSE "work"]
    /\ UNCHANGED <<list, met, mine, back, cancel>>

\* `run` panics in the caller. The scope waits for the helper before the turn
\* of the call drops.
Panic ==
    /\ Faults /\ pc[Main] = "run"
    /\ next' = IF NoneLeft THEN Parts ELSE next
    /\ pc' = [pc EXCEPT ![Main] = "unwind"]
    /\ UNCHANGED <<list, met, mine, back, cancel>>

\* `pass_after`, after a part: the slice can be over or not.
Best(t) == FreeLane({}, t \in OneCache, FALSE)
MustMove(t) == Waits(list) \/ (Len(list) = 1 /\ Best(t) # mine[t].lane)
Pass(t) ==
    /\ pc[t] = "run"
    /\ \/ pc' = [pc EXCEPT ![t] = "work"]
       \/ ~Done /\ MustMove(t) /\ pc' = [pc EXCEPT ![t] = "leave"]
    /\ UNCHANGED <<list, met, mine, back, next, cancel>>

PassLeaves(t) ==
    /\ pc[t] = "leave"
    /\ Leave(t)
    /\ pc' = [pc EXCEPT ![t] = "again"]
    /\ UNCHANGED <<back, next, cancel>>

PassWaits(t) ==
    /\ pc[t] = "again"
    /\ Enter(t, "work")
    /\ UNCHANGED <<next, cancel>>

\* The caller after its last part: `drop(none_left)`, `leave`, `helper.join()`.
\* The helper: its `Turn` drops.
Ends(t) ==
    /\ pc[t] = "end"
    /\ Leave(t)
    /\ next' = IF t = Main /\ NoneLeft THEN Parts ELSE next
    /\ pc' = [pc EXCEPT ![t] = IF t = Main THEN "join" ELSE "loop"]
    /\ UNCHANGED <<back, cancel>>

Join ==
    /\ pc[Main] \in {"join", "unwind"}
    /\ pc[Helper] = "over"
    /\ Leave(Main)
    /\ pc' = [pc EXCEPT ![Main] = "over"]
    /\ UNCHANGED <<back, next, cancel>>

\* The loop of the helper: it sleeps while calls meet.
Loop ==
    /\ pc[Helper] = "loop"
    /\ pc[Main] \notin {"take", "wait"} \/ back[Main] = "work"
    /\ IF Done
         THEN /\ pc' = [pc EXCEPT ![Helper] = "over"]
              /\ UNCHANGED <<list, met, mine, back>>
         ELSE ~met /\ Enter(Helper, "helps")
    /\ UNCHANGED <<next, cancel>>

Cancel ==
    /\ Faults /\ ~cancel
    /\ cancel' = TRUE
    /\ UNCHANGED <<list, met, mine, pc, back, next>>

-----------------------------------------------------------------------------
\* A short call: `take`, one job, perhaps a `pass` or a `without`, one more job.

ShortTakes(s) ==
    /\ pc[s] = "take"
    /\ Enter(s, "job")
    /\ UNCHANGED <<next, cancel>>

ShortGivesUp(s) ==
    /\ pc[s] = "wait" /\ back[s] = "job"
    /\ Start(Without(list[Entry(s)].number))
    /\ pc' = [pc EXCEPT ![s] = "over"]
    /\ UNCHANGED <<mine, back, next, cancel>>

ShortPasses(s) ==
    /\ pc[s] = "job" /\ s \in Passes
    /\ Leave(s)
    /\ pc' = [pc EXCEPT ![s] = "again"]
    /\ UNCHANGED <<back, next, cancel>>

ShortWaits(s) ==
    /\ pc[s] = "again"
    /\ Enter(s, "last job")
    /\ UNCHANGED <<next, cancel>>

ShortEnds(s) ==
    /\ pc[s] \in {"job", "last job"}
    /\ Leave(s)
    /\ pc' = [pc EXCEPT ![s] = "over"]
    /\ UNCHANGED <<back, next, cancel>>

-----------------------------------------------------------------------------
\* 500 ms without two calls at once.
Forget ==
    /\ met
    /\ met' = FALSE
    /\ UNCHANGED <<list, mine, pc, back, next, cancel>>

Init ==
    /\ list = <<>> /\ met = FALSE
    /\ mine = [t \in Threads |-> Nobody]
    /\ pc = [t \in Threads |-> IF t = Helper THEN "loop" ELSE "take"]
    /\ back = [t \in Threads |-> None]
    /\ next = 0
    /\ cancel = FALSE

OfLong(t) == Work(t) \/ Claim(t) \/ Pass(t) \/ PassLeaves(t) \/ PassWaits(t) \/ Ends(t)
Long == Take \/ Split \/ Join \/ Loop \/ (\E t \in {Main, Helper} : OfLong(t) \/ Granted(t) \/ GiveUp(t))
Short(s) == ShortTakes(s) \/ ShortWaits(s) \/ ShortEnds(s) \/ Granted(s)
Next == Long \/ Panic \/ Cancel \/ Forget \/ \E s \in Shorts : Short(s) \/ ShortPasses(s) \/ ShortGivesUp(s)

\* Every thread goes on when it can, and each short call ends.
Fair ==
    /\ \A t \in {Main, Helper} : WF_vars(OfLong(t)) /\ WF_vars(Granted(t)) /\ WF_vars(GiveUp(t))
    /\ WF_vars(Take) /\ WF_vars(Split) /\ WF_vars(Join)
    /\ SF_vars(Loop) /\ WF_vars(Forget)
    /\ \A s \in Shorts : WF_vars(Short(s))
Spec == Init /\ [][Next]_vars /\ Fair

-----------------------------------------------------------------------------
\* One call on a lane, and none next to one that has all of the CPU.
OneCallOnALane ==
    \A i, j \in DOMAIN list :
        i # j /\ list[i].lane # None /\ list[j].lane # None =>
            list[i].lane # list[j].lane /\ "Whole" \notin {list[i].lane, list[j].lane}

\* `remove` takes the call of its own thread only.
OwnNumber ==
    /\ \A i, j \in DOMAIN list : i # j => list[i].number # list[j].number
    /\ \A t \in Threads : mine[t] # Nobody =>
           \E i \in DOMAIN list : /\ list[i].who = t
                                  /\ list[i].number = mine[t].number
                                  /\ list[i].lane = mine[t].lane

\* No part and no job runs without a turn.
WorkHasATurn == \A t \in Threads : pc[t] \in {"run", "job", "last job"} => mine[t] # Nobody

\* Each call runs to its end or is cancelled, and the queue is empty then.
AllEnd == <>[](list = <<>> /\ \A t \in Threads : pc[t] = "over")

\* A long call with no part left does not wait for the turn of another call:
\* where it waits for its helper, the helper does not wait for a lane.
EndsOnItsOwn ==
    pc[Main] \in {"join", "unwind"} /\ pc[Helper] = "wait" => GivesUp(Helper)
=============================================================================
