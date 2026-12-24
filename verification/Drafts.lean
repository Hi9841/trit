import Std

namespace Trit.Drafts

/-! The language model of the audio models and of S1-mini writes several tokens in one step when it can guess
them (`verify_drafts` in `src/models/parts/causal_lm.rs`). A guess must never change the text: it has to be
the one of `greedy_from_first`, one token at a time.

`next` is the best token after a text, any function. -/

variable (next : List Nat → Nat) (stop : Nat → Bool)

/-- `greedy_from_first`: `left` tokens to go, the text so far, and the token that comes next. -/
def greedy (prompt : List Nat) : Nat → List Nat → Nat → List Nat
  | 0, out, _ => out
  | left + 1, out, token =>
    if stop token then out else greedy prompt left (out ++ [token]) (next (prompt ++ (out ++ [token])))

/-! ## One step with a guess -/

/-- What the model gives for a batch: after `history` and each token of the guess, the best next one. -/
def predict (history : List Nat) : List Nat → List Nat
  | [] => [next history]
  | token :: rest => next history :: predict (history ++ [token]) rest

/-- `batch[1..].iter().zip(&preds).take_while(|(a, b)| a == b).count()`. -/
def agree : List Nat → List Nat → Nat
  | a :: as, b :: bs => if a = b then agree as bs + 1 else 0
  | _, _ => 0

/-- The state of the loop: the text, the rows that the cache of keys and values holds (as the tokens that
they belong to), and `pos`. -/
structure State where
  out : List Nat
  cache : List Nat
  pos : Nat

/-- The loop of `verify_drafts`. `guess` can be anything: it gets the text and the number of the step. The
caches are cut to `pos` rows, and the batch goes after them. -/
def verify (guess : List Nat → Nat → List Nat) (most : Nat) : Nat → State → List Nat
  | 0, s => s.out
  | fuel + 1, s =>
    if s.out.length < most then
      let drafted := guess s.out fuel
      let batch := s.out.getLastD 0 :: drafted
      let history := s.cache.take s.pos ++ [s.out.getLastD 0]
      let preds := predict next history drafted
      let accepted := agree drafted preds
      let out := s.out ++ preds.take accepted
      let token := preds.getD accepted 0
      if stop token then out
      else verify guess most fuel
        { out := out ++ [token], cache := s.cache.take s.pos ++ batch, pos := s.pos + (1 + accepted) }
    else s.out

/-- `verify_drafts` after the prompt, whose best next token is `first`. -/
def search (guess : List Nat → Nat → List Nat) (prompt : List Nat) (most first : Nat) : List Nat :=
  if most = 0 ∨ stop first then []
  else verify next stop guess most most { out := [first], cache := prompt, pos := prompt.length }

variable {next stop}

private theorem predict_length (history drafted : List Nat) :
    (predict next history drafted).length = drafted.length + 1 := by
  induction drafted generalizing history with
  | nil => rfl
  | cons t rest ih => simp [predict, ih]

private theorem agree_le (as bs : List Nat) : agree as bs ≤ as.length := by
  induction as generalizing bs with
  | nil => simp [agree]
  | cons a as ih =>
    cases bs with
    | nil => simp [agree]
    | cons b bs => unfold agree; split <;> simp; exact ih bs

/-- The tokens of a guess that the model agrees with are the ones that greedy decoding writes, and the
prediction after them is its next token. -/
private theorem accepted_is_greedy (prompt : List Nat) (left : Nat) (out drafted : List Nat)
    (hfit : drafted.length ≤ left) (hstop : ∀ t ∈ drafted, stop t = false) :
    let preds := predict next (prompt ++ out) drafted
    let n := agree drafted preds
    greedy next stop prompt left out (next (prompt ++ out)) =
      greedy next stop prompt (left - n) (out ++ preds.take n) (preds.getD n 0) ∧
    preds.take n = drafted.take n := by
  induction drafted generalizing left out with
  | nil => simp [predict, agree]
  | cons t rest ih =>
    unfold predict agree
    by_cases h : t = next (prompt ++ out)
    · cases left with
      | zero => simp at hfit
      | succ left =>
        have h1 := ih left (out ++ [t]) (by simpa using hfit) fun x hx => hstop x (by simp [hx])
        have hs : stop (next (prompt ++ out)) = false := h ▸ hstop t (by simp)
        simp only [h, ↓reduceIte, greedy, hs, Bool.false_eq_true, List.take_succ_cons,
          List.getD_cons_succ, Nat.reduceSubDiff, List.append_assoc, List.cons_append,
          List.nil_append] at h1 ⊢
        exact ⟨h1.1, by rw [h1.2]⟩
    · simp [h]

private theorem take_append_exact (a b : List Nat) (n : Nat) (h : n = a.length) :
    (a ++ b).take n = a := by
  subst h; simp

/-- What holds at the start of each step: the first `pos` rows of the cache are those of the prompt and of
all tokens of the text but the last, which is the first of the next batch. -/
structure Sound (prompt : List Nat) (s : State) : Prop where
  some_text : s.out ≠ []
  rows : s.cache.take s.pos = prompt ++ s.out.dropLast
  place : s.pos + 1 = prompt.length + s.out.length

private theorem last_of (l : List Nat) (h : l ≠ []) : l.dropLast ++ [l.getLastD 0] = l := by
  rw [List.getLastD_eq_getLast?, List.getLast?_eq_getLast h]
  exact List.dropLast_concat_getLast h

/-- **A rejected guess leaves no trace**: after a step the rows that the next one reads are again those of
the text, for any guess, and `pos` never goes past the rows that are there. -/
theorem step_sound (prompt : List Nat) (s : State) (h : Sound prompt s) (drafted : List Nat) (token : Nat) :
    let last := s.out.getLastD 0
    let preds := predict next (s.cache.take s.pos ++ [last]) drafted
    let n := agree drafted preds
    let s' : State :=
      { out := s.out ++ preds.take n ++ [token], cache := s.cache.take s.pos ++ (last :: drafted)
        pos := s.pos + (1 + n) }
    Sound prompt s' ∧ s'.pos ≤ s'.cache.length := by
  dsimp only
  have hhist : s.cache.take s.pos ++ [s.out.getLastD 0] = prompt ++ s.out := by
    rw [h.rows, List.append_assoc, last_of _ h.some_text]
  rw [hhist]
  have hle := agree_le drafted (predict next (prompt ++ s.out) drafted)
  have htake := (accepted_is_greedy (next := next) (stop := fun _ => false) prompt drafted.length s.out
    drafted (Nat.le_refl _) (by simp)).2
  generalize agree drafted (predict next (prompt ++ s.out) drafted) = n at *
  rw [htake]
  have hrows : (s.cache.take s.pos).length = s.pos := by
    have h1 := congrArg List.length h.rows
    have h2 := h.place
    have h3 : 0 < s.out.length := List.length_pos_iff.2 h.some_text
    simp only [List.length_append, List.length_dropLast] at h1
    omega
  refine ⟨⟨by simp, ?_, ?_⟩, ?_⟩
  · have h1 : s.cache.take s.pos ++ (s.out.getLastD 0 :: drafted) =
        (prompt ++ s.out ++ drafted.take n) ++ drafted.drop n := by
      rw [← hhist, List.append_assoc _ (drafted.take n), List.take_append_drop]
      simp
    dsimp only
    rw [h1, take_append_exact]
    · simp
    · have := h.place
      simp only [List.length_append, List.length_take]
      omega
  · have := h.place
    simp only [List.length_append, List.length_take, List.length_cons, List.length_nil]
    omega
  · simp only [List.length_append, List.length_cons, hrows]
    omega

private theorem verify_is_greedy (guess : List Nat → Nat → List Nat) (prompt : List Nat) (most : Nat)
    (hfit : ∀ out turn, out.length < most → (guess out turn).length ≤ most - out.length - 1)
    (hstop : ∀ out turn, ∀ t ∈ guess out turn, stop t = false) (fuel : Nat) (s : State)
    (h : Sound prompt s) (hfuel : most ≤ s.out.length + fuel) :
    verify next stop guess most fuel s =
      greedy next stop prompt (most - s.out.length) s.out (next (prompt ++ s.out)) := by
  induction fuel generalizing s with
  | zero => rw [show most - s.out.length = 0 by omega]; rfl
  | succ fuel ih =>
    unfold verify
    by_cases hlen : s.out.length < most
    · simp only [hlen, ↓reduceIte]
      have hhist : s.cache.take s.pos ++ [s.out.getLastD 0] = prompt ++ s.out := by
        rw [h.rows, List.append_assoc, last_of _ h.some_text]
      have hd := hfit s.out fuel hlen
      have h1 := accepted_is_greedy (next := next) (stop := stop) prompt (most - s.out.length) s.out
        (guess s.out fuel) (by omega) (hstop s.out fuel)
      have h2 := fun token => (step_sound (next := next) prompt s h (guess s.out fuel) token).1
      dsimp only at h1 h2
      rw [hhist] at h2 ⊢
      rw [h1.1]
      have hle := agree_le (guess s.out fuel) (predict next (prompt ++ s.out) (guess s.out fuel))
      have hpl := predict_length (next := next) (prompt ++ s.out) (guess s.out fuel)
      generalize predict next (prompt ++ s.out) (guess s.out fuel) = preds at *
      generalize agree (guess s.out fuel) preds = n at *
      have htl : (preds.take n).length = n := by rw [List.length_take]; omega
      obtain ⟨left, hleft⟩ : ∃ left, most - s.out.length - n = left + 1 :=
        ⟨most - s.out.length - n - 1, by omega⟩
      rw [hleft, greedy]
      cases hs : stop (preds.getD n 0)
      · simp only [Bool.false_eq_true, ↓reduceIte]
        rw [ih _ (h2 _) (by simp only [List.length_append, htl, List.length_cons, List.length_nil]; omega)]
        simp only [List.length_append, htl, List.length_cons, List.length_nil]
        rw [show most - (s.out.length + n + (0 + 1)) = left by omega]
      · simp
    · simp only [hlen, ↓reduceIte]
      rw [show most - s.out.length = 0 by omega]
      rfl

/-- **Guesses never change the text**, whatever they are, if none has a token that ends the text and none is
longer than the tokens that are left but one: `draft_from_lookup` stops before such a token and at `cap`. -/
theorem same_text (guess : List Nat → Nat → List Nat) (prompt : List Nat) (most first : Nat)
    (hfirst : first = next prompt)
    (hfit : ∀ out turn, out.length < most → (guess out turn).length ≤ most - out.length - 1)
    (hstop : ∀ out turn, ∀ t ∈ guess out turn, stop t = false) :
    search next stop guess prompt most first = greedy next stop prompt most [] (next prompt) := by
  unfold search
  subst hfirst
  cases most with
  | zero => simp [greedy]
  | succ most =>
    cases hs : stop (next prompt)
    · simp only [Nat.add_one_ne_zero, Bool.false_eq_true, or_self, ↓reduceIte]
      rw [verify_is_greedy guess prompt (most + 1) hfit hstop (most + 1) _
        ⟨by simp, by simp, by simp⟩ (by simp)]
      simp [greedy, hs]
    · simp [greedy, hs]

/-- The rule about the end is needed: a guess that has the token of the end, and is right, goes on after
it. Here the text is `1` and then the end, `0`. -/
theorem guessed_end_goes_on :
    let next := fun text : List Nat => if text.length = 1 then 1 else if text.length = 2 then 0 else 5
    let stop := fun t : Nat => t == 0
    greedy next stop [9] 4 [] (next [9]) = [1] ∧
      search next stop (fun _ _ => [0]) [9] 4 1 ≠ [1] := by
  decide

end Trit.Drafts
