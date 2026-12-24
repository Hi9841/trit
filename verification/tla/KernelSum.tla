----------------------------- MODULE KernelSum -----------------------------
\* Two sums one after the other in a block of a CUDA kernel: the mean and the
\* variance of a layer norm, with `block_sum_512` of
\* `src/gpu/cuda/kernels.cu`. Each warp puts its part in its own place of the
\* shared memory. A warp runs its lanes together, so it is one thread here.
EXTENDS Naturals

CONSTANTS
    Warps,          \* the numbers 0..n
    OwnTotal        \* TRUE: each warp adds up all places. FALSE: warp 0 does, and
                    \* the others read the total in place 0 (before 1b4fb29)

Sums == 2

VARIABLES
    sm,             \* `sm16`: a place for each warp
    pc, sum,        \* the step of a warp, and which sum it makes
    place, total,   \* the loop over the places
    came            \* `syncthreads()` calls of each warp

vars == <<sm, pc, sum, place, total, came>>

\* The part of warp `w` in sum `s`: powers of two, so every mix shows.
Part(s, w) == 2 ^ ((s - 1) * 4 + w)
RECURSIVE Upto(_, _)
Upto(s, w) == IF w = 0 THEN Part(s, 0) ELSE Part(s, w) + Upto(s, w - 1)
Last == CHOOSE w \in Warps : \A v \in Warps : v <= w
Right(s) == Upto(s, Last)

Init ==
    /\ sm = [w \in Warps |-> 0]
    /\ pc = [w \in Warps |-> "store"] /\ sum = [w \in Warps |-> 1]
    /\ place = [w \in Warps |-> 0] /\ total = [w \in Warps |-> 0]
    /\ came = [w \in Warps |-> 0]

Go(w, to) == pc' = [pc EXCEPT ![w] = to]

\* `if (lane == 0) sm16[wid] = val;`
Store(w) ==
    /\ pc[w] = "store"
    /\ sm' = [sm EXCEPT ![w] = Part(sum[w], w)]
    /\ Go(w, "sync 1")
    /\ UNCHANGED <<sum, place, total, came>>

\* `syncthreads()`: a warp arrives, and goes on when all have.
Arrive(w, from, to) ==
    /\ pc[w] = from
    /\ came' = [came EXCEPT ![w] = @ + 1]
    /\ Go(w, to)
    /\ UNCHANGED <<sm, sum, place, total>>

All(w) == \A v \in Warps : came[v] >= came[w]

\* The first look after the barrier.
Begin(w) ==
    /\ pc[w] = "met 1" /\ All(w)
    /\ total' = [total EXCEPT ![w] = 0] /\ place' = [place EXCEPT ![w] = 0]
    /\ Go(w, IF OwnTotal \/ w = 0 THEN "add" ELSE "sync 2")
    /\ UNCHANGED <<sm, sum, came>>

\* `warp_sum((lane < 16) ? sm16[lane] : 0.0f)`, a place at a time.
Add(w) ==
    /\ pc[w] = "add"
    /\ total' = [total EXCEPT ![w] = @ + sm[place[w]]]
    /\ IF place[w] = Last
         THEN Go(w, IF OwnTotal THEN "sync 2" ELSE "put") /\ UNCHANGED place
         ELSE place' = [place EXCEPT ![w] = @ + 1] /\ UNCHANGED pc
    /\ UNCHANGED <<sm, sum, came>>

\* Before 1b4fb29: `if (lane == 0) sm16[0] = s;`
Put(w) ==
    /\ pc[w] = "put"
    /\ sm' = [sm EXCEPT ![0] = total[w]]
    /\ Go(w, "sync 2")
    /\ UNCHANGED <<sum, place, total, came>>

\* `return val;`, and before 1b4fb29 `return sm16[0];`
Return(w) ==
    /\ pc[w] = "met 2" /\ All(w)
    /\ total' = [total EXCEPT ![w] = IF OwnTotal THEN @ ELSE sm[0]]
    /\ Go(w, "have")
    /\ UNCHANGED <<sm, sum, place, came>>

\* On to the next sum, with no barrier between.
Next1(w) ==
    /\ pc[w] = "have" /\ sum[w] < Sums
    /\ sum' = [sum EXCEPT ![w] = @ + 1]
    /\ Go(w, "store")
    /\ UNCHANGED <<sm, place, total, came>>

Next == \E w \in Warps :
    \/ Store(w) \/ Arrive(w, "sync 1", "met 1") \/ Begin(w) \/ Add(w) \/ Put(w)
    \/ Arrive(w, "sync 2", "met 2") \/ Return(w) \/ Next1(w)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
\* Every warp gets the total of the sum that it asked for.
OwnSum == \A w \in Warps : pc[w] = "have" => total[w] = Right(sum[w])
=============================================================================
