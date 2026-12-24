import Beam

open Trit.Beam

/-! Searches over all tokens, for `beam::search` and its `width + 1` tokens of each beam, and rows of
logits for the `top` of the CPU and for `top_tokens.wgsl`. -/

/-- The order of `f32::total_cmp`. -/
private def key (x : Float32) : Int :=
  let bits := x.toBits.toNat
  if bits < 2 ^ 31 then bits else -(bits - 2 ^ 31 : Int) - 1

private def scores : Scores Float32 where
  le a b := key a ≤ key b
  per score n := score / n.toUInt64.toFloat32

/-- A made-up model, the same as in the Rust test. One token of each step is certain and the others have
one of seven scores, so many are equal, and the softmax has no rounding: its log of the sum is 0. -/
private def hash (seed : Nat) (history : List Nat) : Nat :=
  history.foldl (fun h token => (h * 31 + token + 7) % 65521) seed

private def logit (vocab hash token : Nat) : Int :=
  if token = hash % vocab then 0 else -(32 + 8 * ((hash * (token + 3) * 17 + token * token * 5) % 7 : Nat))

/-- `Rules::Transformers` can block the certain token, after the softmax. -/
private def blocked (rules : Rules) (vocab hash token blocks : Nat) : Bool :=
  blocks != 0 && (token + hash) % blocks == 0 && (rules == .transformers || token != hash % vocab)

private def model (rules : Rules) (vocab seed blocks : Nat) : Offer Float32 := fun live =>
  let h := hash seed live.tokens
  let open_ := (List.range vocab).filter fun token => !blocked rules vocab h token blocks
  (order scores.le (open_.map fun token => (token, Float32.ofInt (logit vocab h token)))).map
    fun (token, lp) => (token, live.score + lp)

private def words (values : List Nat) : String := " ".intercalate (values.map toString)

private def searches : IO Unit := do
  for rules in [Rules.transformers, .openAi] do
    for width in [1, 2, 3, 5] do
      for (vocab, limit) in [(2, 3), (4, 6), (7, 5), (23, 9)] do
        for blocks in [0, 2, 3] do
          for seed in [1, 2, 3] do
            let eos := (seed * 5) % vocab
            let best := search scores rules width eos limit 0 (model rules vocab seed blocks)
            let (tokens, sum) := match best with
              | some best => (best.tokens, best.sum / (best.tokens.length + 1).toUInt64.toFloat32)
              | none => ([], 0)
            IO.println s!"search {if rules = .openAi then 1 else 0} {width} {vocab} {limit} {blocks} {seed} {eos} | {words tokens} | {sum.toBits.toNat}"

/-- `top vocab count seed divisor | the best tokens`: token `t` has the logit `-(seed * t * t % 11)`, and
is blocked when `divisor` divides `t + seed`. -/
private def tops : IO Unit := do
  for vocab in [1, 5, 31, 32, 33, 255, 257, 700] do
    for count in [1, 3, 6] do
      for (seed, divisor) in [(1, 0), (3, 2), (7, 5), (11, 1), (0, 3)] do
        let open_ := (List.range vocab).filter fun t => divisor == 0 || (t + seed) % divisor != 0
        let row := open_.map fun t => (t, -((seed * t * t % 11 : Nat) : Int))
        let best := (order (fun a b : Int => decide (a ≤ b)) row).take count
        IO.println s!"top {vocab} {count} {seed} {divisor} | {words (best.map (·.1))}"

def main : IO Unit := do
  searches
  tops
