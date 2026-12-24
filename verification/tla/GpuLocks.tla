----------------------------- MODULE GpuLocks ------------------------------
\* The locks around the error scopes of wgpu (Vulkan and DirectX 12). Threads
\* take them in different orders, and each order below is one from the code.
\*
\*   SCOPE_LOCK  from `push_scopes` to `pop_scopes`, and in `pipeline`, which
\*               compiles a shader (`src/gpu/mod.rs`)
\*   gate        the buffer pool of single products (`WgpuGpu::forward`)
\*   submit      the team of the CPU (`src/cpu/team.rs`): the caller of a job has
\*               it until the last task ends
\*   shader      an `OnceLock` of `WgpuGpu`: one thread compiles, the others wait
EXTENDS Naturals, Sequences

CONSTANTS
    Reentrant,      \* TRUE: SCOPE_LOCK lets its thread take it again
    CompileFirst,   \* TRUE: `ensure_layer_pipes` runs before `push_scopes`
    FrontendInside, \* TRUE: `decode_features` runs `while_running` in its scopes
    Threads

VARIABLES
    at,             \* the step of each thread
    owner,          \* the thread that has each lock
    depth,          \* how often its thread has SCOPE_LOCK
    shader          \* "none", a thread that compiles, or "ready"

vars == <<at, owner, depth, shader>>

Free == "free"
Locks == {"scope", "gate", "submit"}

\* The program of each thread: takes and gives of locks, and `use`, which is
\* `get_or_init` of the shader. `compile` is the lock that its init takes.
Compile == <<"use", "take scope", "give scope", "compiled">>
Program(t) ==
    CASE t = "engine" -> Compile        \* the load of a resident engine: `Tiles::of`
      [] t \in {"product 1", "product 2"} ->
            (IF CompileFirst THEN Compile ELSE <<>>)
                \o <<"take gate", "take scope">> \o Compile \o <<"give scope", "give gate">>
      [] t = "long recording" ->        \* `decode_features`: the next window's frontend
            IF FrontendInside THEN <<"take scope", "take submit", "give submit", "give scope">>
            ELSE <<"take scope", "give scope", "take submit", "give submit", "take scope", "give scope">>
      [] t = "load" ->                  \* `team::map` over layers, whose tasks upload
            <<"take submit", "take scope", "give scope", "give submit">>

Init ==
    /\ at = [t \in Threads |-> 1]
    /\ owner = [l \in Locks |-> Free]
    /\ depth = 0
    /\ shader = "none"

Over(t) == at[t] > Len(Program(t))
Now(t) == Program(t)[at[t]]
Goes(t) == at' = [at EXCEPT ![t] = @ + 1]

Take(t, l) ==
    /\ Now(t) = "take " \o l
    /\ owner[l] = Free \/ (l = "scope" /\ Reentrant /\ owner[l] = t)
    /\ owner' = [owner EXCEPT ![l] = t]
    /\ depth' = IF l = "scope" THEN depth + 1 ELSE depth
    /\ Goes(t)
    /\ UNCHANGED shader

Give(t, l) ==
    /\ Now(t) = "give " \o l
    /\ depth' = IF l = "scope" THEN depth - 1 ELSE depth
    /\ owner' = IF l = "scope" /\ depth > 1 THEN owner ELSE [owner EXCEPT ![l] = Free]
    /\ Goes(t)
    /\ UNCHANGED shader

\* The first thread compiles. With the shader ready, `get_or_init` is one look.
Use(t) ==
    /\ Now(t) = "use"
    /\ \/ shader = "none" /\ shader' = t /\ Goes(t)
       \/ shader = "ready" /\ at' = [at EXCEPT ![t] = @ + Len(Compile)] /\ UNCHANGED shader
    /\ UNCHANGED <<owner, depth>>

Compiled(t) ==
    /\ Now(t) = "compiled"
    /\ shader' = "ready"
    /\ Goes(t)
    /\ UNCHANGED <<owner, depth>>

Next == \E t \in Threads :
    ~Over(t) /\ (Use(t) \/ Compiled(t) \/ \E l \in Locks : Take(t, l) \/ Give(t, l))

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
\* While a thread has work, some thread can go on. All programs end, so then
\* every call ends.
NoCallWaitsForever == (\E t \in Threads : ~Over(t)) => ENABLED Next

\* The errors of one thread do not get into the scopes of another.
ScopesOfOneThread == owner["scope"] = Free <=> depth = 0
=============================================================================
