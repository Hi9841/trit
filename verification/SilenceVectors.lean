import Silence

open Trit.Silence

private def words (values : List Nat) : String := " ".intercalate (values.map toString)

/-- Frames before `audio` have sound, but for the frame `hole`: a pause in the audio is no silence at
the end. A line is `window audio hole keep`, then what runs, or `none`. -/
private def case (window audio keep : Nat) : IO Unit := do
  let hole := if audio < 2 then audio else audio / 3
  let silent := fun frame => decide (audio ≤ frame ∨ frame = hole)
  let found := audioEnd silent (2 * window)
  let result := match thin window found keep with
    | none => "none"
    | some t =>
      let rows := (List.range t.positions.length).map t.row
      s!"{t.first} {t.stop} {t.front} {t.back} | {words t.positions} | {words rows}"
  IO.println s!"{window} {audio} {hole} {keep} | {result}"

def main : IO Unit := do
  -- The smallest windows that can and cannot thin out: 20 + 2 * keep + 50 positions.
  for window in [0, 1, 49, 50, 73, 74, 75, 76, 80, 101] do
    for keep in [0, 1, 2, 3, 4, 5] do
      for audio in [0, 1, 2, 3, 4, 9, 40, 2 * window - 1, 2 * window] do
        if audio ≤ 2 * window then case window audio keep
  for keep in [2, 3, 4, 5, 7] do
    for audio in [0, 1, 2, 7, 500, 501, 502, 1234, 2700, 2701, 2840, 2841, 2843, 2850, 2851, 2853,
        2999, 3000] do
      case 1500 audio keep
