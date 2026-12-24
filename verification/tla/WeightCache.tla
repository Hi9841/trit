---------------------------- MODULE WeightCache ----------------------------
\* The cache file of the weights, `store::load` in `src/cpu/store.rs`, when two
\* processes load the same model at once, one of them stops at any point, and
\* somebody changes the files of the model.
\*
\* In one process the lock `LOADS` lets one load run at a time. A file is a set
\* of blocks behind a name, and a rename moves the name: a process that has the
\* file open or mapped keeps the blocks. A load that compared a file with its
\* digest seals it (`seal`): it gives the file a time that no write gives, and
\* the next load does not compare it again.
EXTENDS Naturals, FiniteSets

CONSTANTS
    Processes,
    OwnFile,        \* TRUE: `Writer::create` never opens a file that is there.
                    \* FALSE: `File::create` with the process id in the name, which
                    \* two containers with one model folder can share
    LookAgain,      \* TRUE: `load` takes the fingerprint again before the rename
    Damage,         \* TRUE: once, somebody writes into the published file
    SameTime        \* TRUE: `reader` seals a file only when its time is still that
                    \* from before the comparison

VARIABLES
    version,        \* the version of the model's files
    changed,        \* TRUE after the one change of the files
    files,          \* by number: [tag, blocks, sum, time, sealed]
    names,          \* `published` and `temporary`: the number of a file, 0 for none
    pc,
    tag,            \* the fingerprint that a load took at its start
    took,           \* the version of the weights that a load converted
    order,          \* the order in which its threads gave the buffers to the writer
    open,           \* the file that a load writes
    mapped,         \* the file that a load mapped, 0 for none
    seen,           \* the time of that file before the comparison
    damaged         \* TRUE after `Damage`

vars == <<version, changed, files, names, pc, tag, took, order, open, mapped, seen, damaged>>

Places == 1..2                  \* blocks of a file
Empty == <<0, 0, 0>>
Block(v, o, i) == <<v, o, i>>   \* version, order of the buffers, place
NewFile == [tag |-> 0, blocks |-> [i \in Places |-> Empty], sum |-> <<0, 0>>,
            time |-> 0, sealed |-> FALSE]
Numbers == 1..Cardinality(Processes)
Used == {n \in Numbers : files[n].tag # 0}

\* What `read_index` accepts: the tag, and the seal or the digest over all blocks.
Whole(f) == \A i \in Places : f.blocks[i] = Block(f.sum[1], f.sum[2], i)
Valid(n, t) == n # 0 /\ files[n].tag = t
               /\ (files[n].sealed \/ (files[n].sum # <<0, 0>> /\ Whole(files[n])))

Init ==
    /\ version = 1 /\ changed = FALSE
    /\ files = [n \in Numbers |-> NewFile]
    /\ names = [published |-> 0, temporary |-> 0]
    /\ pc = [p \in Processes |-> "start"]
    /\ tag = [p \in Processes |-> 0] /\ took = [p \in Processes |-> 0]
    /\ order \in [Processes -> 1..2]
    /\ open = [p \in Processes |-> 0] /\ mapped = [p \in Processes |-> 0]
    /\ seen = [p \in Processes |-> 0] /\ damaged = FALSE

Go(p, to) == pc' = [pc EXCEPT ![p] = to]

\* `dir_fingerprint`, and `cache_header_matches` with `reader` behind it.
Start(p) ==
    /\ pc[p] = "start"
    /\ tag' = [tag EXCEPT ![p] = version]
    /\ IF Valid(names.published, version)
         THEN /\ mapped' = [mapped EXCEPT ![p] = names.published] /\ Go(p, "seal")
              /\ seen' = [seen EXCEPT ![p] = files[names.published].time]
         ELSE Go(p, "create") /\ UNCHANGED <<mapped, seen>>
    /\ UNCHANGED <<version, changed, files, names, took, order, open, damaged>>

\* `Writer::create`: an empty file behind the name of the temporary one.
Create(p) ==
    /\ pc[p] = "create"
    /\ IF ~OwnFile /\ names.temporary # 0
         THEN /\ files' = [files EXCEPT ![names.temporary] = [NewFile EXCEPT !.tag = tag[p]]]
              /\ open' = [open EXCEPT ![p] = names.temporary]
              /\ UNCHANGED names
         ELSE LET n == CHOOSE n \in Numbers \ Used : TRUE
              IN /\ files' = [files EXCEPT ![n] = [NewFile EXCEPT !.tag = tag[p]]]
                 /\ open' = [open EXCEPT ![p] = n]
                 /\ names' = IF OwnFile THEN names ELSE [names EXCEPT !.temporary = n]
    /\ Go(p, "convert")
    /\ UNCHANGED <<version, changed, tag, took, order, mapped, seen, damaged>>

\* `load()` reads the weights of the model.
Convert(p) ==
    /\ pc[p] = "convert"
    /\ took' = [took EXCEPT ![p] = version]
    /\ Go(p, "write 1")
    /\ UNCHANGED <<version, changed, files, names, tag, order, open, mapped, seen, damaged>>

\* `Writer::add`: each write goes to the next place of this writer.
Write(p, i) ==
    /\ pc[p] = IF i = 1 THEN "write 1" ELSE "write 2"
    /\ files' = [files EXCEPT ![open[p]].blocks[i] = Block(took[p], order[p], i),
                              ![open[p]].sealed = FALSE]
    /\ Go(p, IF i = 1 THEN "write 2" ELSE "finish")
    /\ UNCHANGED <<version, changed, names, tag, took, order, open, mapped, seen, damaged>>

\* `Writer::finish`: the digest of what this writer wrote.
Finish(p) ==
    /\ pc[p] = "finish"
    /\ files' = [files EXCEPT ![open[p]].sum = <<took[p], order[p]>>,
                              ![open[p]].tag = tag[p]]
    /\ Go(p, "publish")
    /\ UNCHANGED <<version, changed, names, tag, took, order, open, mapped, seen, damaged>>

\* `rename(&temporary, &path)`. Without the name, the load keeps its own weights.
Publish(p) ==
    /\ pc[p] = "publish"
    /\ LET from == IF OwnFile THEN open[p] ELSE names.temporary
       IN IF from = 0 \/ (LookAgain /\ version # tag[p])
            THEN UNCHANGED names /\ Go(p, "over")
            ELSE names' = [published |-> from, temporary |-> 0] /\ Go(p, "map")
    /\ UNCHANGED <<version, changed, files, tag, took, order, open, mapped, seen, damaged>>

\* `reader(&path, &fp)`. This load does not seal its own file.
Map(p) ==
    /\ pc[p] = "map"
    /\ mapped' = [mapped EXCEPT ![p] = IF Valid(names.published, tag[p]) THEN names.published ELSE 0]
    /\ Go(p, "over")
    /\ UNCHANGED <<version, changed, files, names, tag, took, order, open, seen, damaged>>

\* `seal_file` in `reader`, after the comparison.
Seal(p) ==
    /\ pc[p] = "seal"
    /\ files' = IF SameTime /\ files[mapped[p]].time # seen[p] THEN files
                ELSE [files EXCEPT ![mapped[p]].sealed = TRUE]
    /\ Go(p, "over")
    /\ UNCHANGED <<version, changed, names, tag, took, order, open, mapped, seen, damaged>>

\* Somebody writes into the published file, which gives it another time.
Harm ==
    /\ Damage /\ ~damaged /\ names.published # 0
    /\ damaged' = TRUE
    /\ files' = [files EXCEPT ![names.published].blocks[1] = Empty,
                              ![names.published].time = 1, ![names.published].sealed = FALSE]
    /\ UNCHANGED <<version, changed, names, pc, tag, took, order, open, mapped, seen>>

\* The process stops. Its temporary file stays (`remove_old_temporaries`).
Crash(p) ==
    /\ pc[p] \notin {"start", "over"}
    /\ Go(p, "over")
    /\ UNCHANGED <<version, changed, files, names, tag, took, order, open, mapped, seen, damaged>>

\* Somebody puts another version of the model into the folder.
Change ==
    /\ ~changed
    /\ changed' = TRUE /\ version' = 2
    /\ UNCHANGED <<files, names, pc, tag, took, order, open, mapped, seen, damaged>>

Next == Change \/ Harm \/ \E p \in Processes :
    \/ Start(p) \/ Create(p) \/ Convert(p) \/ Write(p, 1) \/ Write(p, 2)
    \/ Finish(p) \/ Publish(p) \/ Map(p) \/ Seal(p) \/ Crash(p)
Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
\* The weights behind a mapping are whole, and stay so while it is used.
MappedIsWhole == \A p \in Processes : mapped[p] # 0 => Whole(files[mapped[p]])

\* A file that a load accepts has the weights of the files in its tag.
TagIsTrue ==
    LET n == names.published
    IN n # 0 /\ Valid(n, files[n].tag) => files[n].sum[1] = files[n].tag

\* No load skips the comparison of a file with damage.
SealIsTrue == \A n \in Numbers : files[n].sealed => Whole(files[n])
=============================================================================
