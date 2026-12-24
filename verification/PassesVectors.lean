import Passes

open Trit.Passes

/-- `frames pad rows`, then `frame frames row rows before` of each pass. -/
def main : IO Unit := do
  for pad in [1, 2] do
    let all := List.range 20 ++ [1007, 1008, 1009, 1016, 1017, 1018, 1019, 1023, 1024, 1025, 1040, 1041,
      2040, 2041, 2042, 2048, 2049, 3000, 3066, 3072, 6000, 6001, 12345]
    for frames in all do
      let rows := rowsOf frames pad
      let mut line := s!"{frames} {pad} {rows}"
      for i in List.range (count rows) do
        let p := pass frames rows i
        line := line ++ s!" | {p.frame} {p.frames} {p.row} {p.rows} {p.before}"
      IO.println line
