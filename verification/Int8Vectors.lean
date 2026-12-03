import Int8
import Lean.Elab.Command
import Lean.Util.CollectAxioms

open Lean in
run_cmd do
  let env ← getEnv
  let some model := env.getModuleIdx? `Int8 | throwError "model not imported"
  let mut theorems := 0
  for (name, info) in env.constants.toList do
    if env.getModuleIdxFor? name == some model then
      if let .axiomInfo _ := info then throwError "local axiom {name} is not allowed"
      if info.isTheorem then
        theorems := theorems + 1
        for axiomName in ← collectAxioms name do
          unless #[``propext, ``Quot.sound, ``Classical.choice].contains axiomName do
            throwError "{name} depends on unexpected axiom {axiomName}"
  if theorems == 0 then throwError "Int8 contains no theorems"

open Trit.Int8

private def sampleW (row col : Nat) : Int :=
  if row = 0 then 127
  else if row = 1 then -127
  else if row = 2 then 0
  else if row = 3 then if col % 2 = 0 then 127 else -127
  else if col % 32 = 0 then 127
  else (((17 * col + 29 * row) % 255 : Nat) : Int) - 127

private def sampleX (frame col : Nat) : Int :=
  if frame = 0 then 127
  else if frame = 1 then -127
  else if frame = 2 then 0
  else if frame = 3 then if col % 2 = 0 then 127 else -127
  else if col % 32 = 0 then 127
  else (((19 * col + 31 * frame) % 255 : Nat) : Int) - 127

private theorem sampleW_bounds (row col : Nat) : -127 ≤ sampleW row col ∧ sampleW row col ≤ 127 := by
  dsimp [sampleW]
  repeat' split <;> omega

private theorem sampleX_bounds (frame col : Nat) : -127 ≤ sampleX frame col ∧ sampleX frame col ≤ 127 := by
  dsimp [sampleX]
  repeat' split <;> omega

private def samplePair (row frame col : Nat) : Pair :=
  ⟨sampleW row col, sampleX frame col,
    (sampleW_bounds row col).1, (sampleW_bounds row col).2,
    (sampleX_bounds frame col).1, (sampleX_bounds frame col).2⟩

def main : IO Unit := do
  for width in [32, 64, 128, 256] do
    for frame in [0:7] do
      for row in [0:32] do
        let pairs := (List.range width).map fun col => samplePair row frame col
        IO.println (dotList scalarTerm pairs)
