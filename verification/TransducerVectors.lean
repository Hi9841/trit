import Transducer

open Trit.Transducer

/-! What the greedy decoder gives, for `Transducer::greedy` and for the shaders, which `check.py` runs. -/

private def words (values : List Nat) : String := " ".intercalate (values.map toString)

/-- A made-up model. The other sides compute the same: with `mix` 0 the tokens before do not matter, and
the Rust test then needs no weights for the state. -/
private def hash (seed mix : Nat) (history : List Nat) (frame : Nat) : Nat :=
  let x := (history.foldl (fun h token => (h * 31 + token + 7) % 65521) seed) * mix + seed * 13 + frame * 101
  x * x % 65521 * 40503 % 65521

private def durations : List Nat := [0, 1, 2, 3, 4]

private def net (vocab blanks seed mix : Nat) (timed : Bool) : Net where
  token history frame :=
    let h := hash seed mix history frame
    if h % 10 < blanks then vocab - 1 else h / 10 % vocab
  duration history frame :=
    if timed then durations.getD (hash (seed + 1) mix history frame / 7 % durations.length) 0 else 0

/-- `timed t vocab blanks max_symbols seed mix | tokens | their frames`. -/
def main : IO Unit := do
  for timed in [0, 1] do
    for t in [1, 2, 3, 4, 5, 9, 40] do
      for (blanks, symbols) in [(0, 1), (0, 3), (3, 2), (5, 10), (8, 10), (10, 10)] do
        for (seed, mix) in [(1, 0), (2, 0), (3, 0), (4, 0), (1, 1), (2, 1), (3, 1)] do
          let vocab := 12 + 5 * seed
          let s := cpu (net vocab blanks seed mix (timed == 1)) (vocab - 1) symbols t (t * symbols) .start
          IO.println s!"{timed} {t} {vocab} {blanks} {symbols} {seed} {mix} | {words s.tokens} | {words s.frames}"
