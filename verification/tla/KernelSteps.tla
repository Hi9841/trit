---------------------------- MODULE KernelSteps ----------------------------
\* The blocks of one launch that run the steps of a decoder together: the grid
\* barrier of `src/gpu/cuda/kernels.cu` (`tdt_grid_sync` and
\* `grid_barrier_arrive_wait`), and the LSTM of Parakeet, `tdt_run_dec_step`.
\* Each block makes some rows of the gates of a layer, waits for the others,
\* and reads all rows.
EXTENDS Naturals

CONSTANTS
    Blocks,
    Layers, Steps,
    OwnGates,       \* TRUE: each layer has gates of its own in the buffer
    Left            \* what a launch before this one left in the counters: 0
                    \* after `memset_d32_async`

VARIABLES
    bars,           \* the two counters that take turns
    target, slot,   \* `bar0`, `bar1` and `bar_slot` of each block
    came, passed,   \* grid barriers at which a block arrived, and that it passed
    gates,          \* by layer and block: the [step, layer] that wrote the rows
    pc, step, layer,
    row,            \* the block whose rows are read next
    right           \* FALSE when a block read the gates of another layer or step

vars == <<bars, target, slot, came, passed, gates, pc, step, layer, row, right>>

G == CHOOSE n \in 1..9 : \A b \in 0..9 : b \in Blocks <=> b < n     \* `nctaid_x()`
Place(l) == IF OwnGates THEN l ELSE 1
Go(b, to) == pc' = [pc EXCEPT ![b] = to]

Init ==
    /\ bars = [s \in {0, 1} |-> Left]
    /\ target = [b \in Blocks |-> [s \in {0, 1} |-> 0]] /\ slot = [b \in Blocks |-> 0]
    /\ came = [b \in Blocks |-> 0] /\ passed = [b \in Blocks |-> 0]
    /\ gates = [l \in 1..Layers |-> [b \in Blocks |-> <<0, 0>>]]
    /\ pc = [b \in Blocks |-> "gates"]
    /\ step = [b \in Blocks |-> 1] /\ layer = [b \in Blocks |-> 1]
    /\ row = [b \in Blocks |-> 0] /\ right = TRUE

\* `tdt_gemv_f16_hw16_smem(.., gates, ..)`: the rows of this block.
Gates(b) ==
    /\ pc[b] = "gates"
    /\ gates' = [gates EXCEPT ![Place(layer[b])][b] = <<step[b], layer[b]>>]
    /\ Go(b, "arrive")
    /\ UNCHANGED <<bars, target, slot, came, passed, step, layer, row, right>>

\* `tdt_grid_sync`: the next target of this turn's counter, and one more there.
Arrive(b) ==
    /\ pc[b] \in {"arrive", "arrive last"}
    /\ target' = [target EXCEPT ![b][slot[b]] = @ + G]
    /\ bars' = [bars EXCEPT ![slot[b]] = @ + 1]
    /\ came' = [came EXCEPT ![b] = @ + 1]
    /\ Go(b, IF pc[b] = "arrive" THEN "wait" ELSE "wait last")
    /\ UNCHANGED <<slot, passed, gates, step, layer, row, right>>

\* `while (ld_acquire_gpu_u32(bar) < target) {}`
Wait(b) ==
    /\ pc[b] \in {"wait", "wait last"}
    /\ bars[slot[b]] >= target[b][slot[b]]
    /\ slot' = [slot EXCEPT ![b] = 1 - @]
    /\ passed' = [passed EXCEPT ![b] = @ + 1]
    /\ row' = [row EXCEPT ![b] = 0]
    /\ IF pc[b] = "wait" THEN Go(b, "read") /\ UNCHANGED <<step, layer>>
       ELSE /\ step' = [step EXCEPT ![b] = @ + 1]
            /\ layer' = [layer EXCEPT ![b] = 1]
            /\ Go(b, IF step[b] = Steps THEN "out" ELSE "gates")
    /\ UNCHANGED <<bars, target, came, gates, right>>

\* `ld_global_f32(gates + ..)`: the rows of all blocks. After the last ones
\* comes `syncthreads()`, which only the threads of this block wait for.
Read(b) ==
    /\ pc[b] = "read"
    /\ right' = (right /\ gates[Place(layer[b])][row[b]] = <<step[b], layer[b]>>)
    /\ IF row[b] < G - 1 THEN row' = [row EXCEPT ![b] = @ + 1] /\ UNCHANGED <<pc, layer>>
       ELSE /\ UNCHANGED row
            /\ IF layer[b] < Layers THEN layer' = [layer EXCEPT ![b] = @ + 1] /\ Go(b, "gates")
               ELSE Go(b, "arrive last") /\ UNCHANGED layer      \* after `dec_proj`
    /\ UNCHANGED <<bars, target, slot, came, passed, gates, step>>

Next == \E b \in Blocks : Gates(b) \/ Arrive(b) \/ Wait(b) \/ Read(b)
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

-----------------------------------------------------------------------------
\* A block that passed a grid barrier knows that all others arrived at it.
NobodyIsAhead == \A b, c \in Blocks : passed[b] <= came[c]

\* A block reads the gates of its own layer and step.
OwnLayer == right

\* No launch hangs: every block leaves.
AllLeave == <>(\A b \in Blocks : pc[b] = "out")
=============================================================================
