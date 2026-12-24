import Drafts

open Trit.Drafts

/-- The best next token of a made-up model, the same as in the Rust test: it reads the whole text. -/
private def next (vocab : Nat) (text : List Nat) : Nat :=
  let h := text.foldl (fun h token => (h * 31 + token + 7) % 65521) 1
  h * 40503 % 65521 % vocab

private def words (values : List Nat) : String := " ".intercalate (values.map toString)

/-- Every `gap`-th token of a text is another one: a lookup whose guesses are right for some tokens. -/
private def changed (gap vocab : Nat) : Nat → List Nat → List Nat
  | _, [] => []
  | n, token :: rest => (if n % gap = gap - 1 then (token + 1) % vocab else token) :: changed gap vocab (n + 1) rest

/-- `vocab most draft | the prompt | the lookup | the text without a guess`. Token 0 ends a text. -/
def main : IO Unit := do
  for vocab in [3, 9, 40, 400] do
    for most in [0, 1, 2, 7, 40] do
      for draft in [1, 4, 17] do
        for gap in [3, 8, 100] do
          let prompt := (List.range (gap % 5 + 1)).map fun i => (i * 7 + vocab + most) % vocab
          let stop := fun token => token == 0
          let text := greedy (next vocab) stop prompt most [] (next vocab prompt)
          -- What a text would be that never ends, so that the lookup goes on after the end.
          let long := greedy (next vocab) (fun _ => false) prompt (most + 5) [] (next vocab prompt)
          IO.println s!"{vocab} {most} {draft} | {words prompt} | {words (changed gap vocab 0 long)} | {words text}"
