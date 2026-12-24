import Pace

open Trit.Pace

/-! The floats of `divide`, as the code computes them: the proofs hold for any values here. -/

private def guess (total : Nat) (speeds : List Float32) : List Nat :=
  let all := speeds.foldl (· + ·) 0
  speeds.map fun speed => (total.toUInt64.toFloat32 * speed / all).toUInt64.toNat

/-- The order of `f32::total_cmp`. -/
private def key (x : Float32) : Int :=
  let bits := x.toBits.toNat
  if bits < 2 ^ 31 then bits else -(bits - 2 ^ 31 : Int) - 1

/-- The first thread that would end first with one more unit, as `min_by` finds it. -/
private def next (speeds : List Float32) (units : List Nat) : Nat :=
  let ends := (units.zip speeds).map fun (n, speed) => key ((n + 1).toUInt64.toFloat32 / speed)
  match ends with
  | [] => 0
  | first :: rest =>
    (rest.foldl (fun (best, at', i) value => if value < best then (value, i, i + 1) else (best, at', i + 1))
      (first, 0, 1)).2.1

private def lcg (seed : Nat) : Nat := (seed * 1103515245 + 12345) % 2 ^ 31

/-- Speeds from 0.02 to 2, as the measurements give them. -/
private def someSpeeds : Nat → Nat → List Float32
  | 0, _ => []
  | n + 1, seed => (0.02 + (lcg seed / 2 ^ 11 % 1000).toUInt64.toFloat32 * 0.00198) :: someSpeeds n (lcg seed)

private def inf : Float32 := 1.0 / 0.0

private def patterns (ranks : Nat) : List (List Float32) :=
  let with' := fun value => (List.range ranks).map fun rank => if rank = ranks / 2 then value else 1.0
  [List.replicate ranks 1.0, with' 0.02, with' 0.0, with' 64.0, with' inf, List.replicate ranks 0.0,
    (List.range ranks).map (fun rank => if rank < ranks / 2 then 1.0 else 0.4),
    someSpeeds ranks (17 * ranks), someSpeeds ranks (17 * ranks + 5)]

/-- Speeds that the measurements can give. The others can leave the first guess empty, and then each unit
of the total is one step: they get small totals. -/
private def possible (speeds : List Float32) : Bool := speeds.all fun speed => 0 < speed && speed < inf

private def words (values : List Nat) : String := " ".intercalate (values.map toString)

/-- `units align paced | bits of the speeds | where the part of each thread starts, and the end`. -/
private def case (units align : Nat) (paced : Bool) (speeds : List Float32) : IO Unit := do
  let ranks := speeds.length
  let blocks := (units + (align - 1)) / align
  let shares := divide blocks (guess blocks speeds) (next speeds)
  let cut := if paced then sumCut shares else evenCut ranks blocks
  let cuts := (List.range (ranks + 1)).map (alignedCut cut align units)
  IO.println s!"{units} {align} {if paced then 1 else 0} | {words (speeds.map (·.toBits.toNat))} | {words cuts}"

def main : IO Unit := do
  for ranks in [2, 3, 8, 16, 64] do
    for speeds in patterns ranks do
      for (units, align) in [(0, 1), (1, 1), (ranks - 1, 1), (ranks, 1), (80, 1), (1500, 1), (6500, 1),
          (51865, 1), (1, 32), (80, 16), (1281, 32), (51865, 32)] do
        if units ≤ 1500 || possible speeds then case units align true speeds
    for (units, align) in [(0, 1), (1, 1), (ranks + 1, 1), (6500, 1), (51865, 32), (4294967295, 1)] do
      case units align false (List.replicate ranks 1.0)
  -- Totals that `f32` rounds up and down: the first guess can be above the total.
  for speeds in (patterns 2 ++ patterns 3).filter possible do
    for units in [16777217, 16777219, 268435455, 4294967295] do
      case units 1 true speeds
