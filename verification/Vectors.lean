import Ternary
import Lean.Elab.Command
import Lean.Util.CollectAxioms

open Lean in
run_cmd do
  let env ← getEnv
  let some model := env.getModuleIdx? `Ternary | throwError "model not imported"
  for (name, info) in env.constants.toList do
    if env.getModuleIdxFor? name == some model then
      if let .axiomInfo _ := info then throwError "local axiom {name} is not allowed"
      if info.isTheorem then
        for axiomName in ← collectAxioms name do
          unless #[``propext, ``Quot.sound, ``Classical.choice].contains axiomName do
            throwError "{name} depends on unexpected axiom {axiomName}"

open Trit.Ternary

private def sample (frame row col : Nat) : Term :=
  let code : Fin 3 := match row with
    | 0 => 0 | 1 => 2 | 2 => 1 | _ => ⟨(row + col / 4 + col % 4 + col / 128) % 3, by omega⟩
  let act : Int := if frame = 0 then 127 else if frame = 1 then -127 else
    if col % 128 = 0 then 127 else (((19 * col + 31 * frame) % 255 : Nat) : Int) - 127
  have range : -127 ≤ act ∧ act ≤ 127 := by dsimp [act]; repeat' split <;> omega
  ⟨code, act, range.1, range.2⟩

def main : IO Unit := do
  for groups in [1, 2] do
    for frame in [0:25] do
      for row in [0:32] do
        let term := sample frame row
        let steps := (List.range (32 * groups)).map fun i =>
          Quad.mk (term (4*i)) (term (4*i+1)) (term (4*i+2)) (term (4*i+3))
        IO.println (tally spec steps)
