import Std

namespace Trit.Silence

/-! Which positions of a window of Whisper run when silence fills its end
(`Thinned` in `src/models/parts/silence.rs`). All numbers are natural numbers: the ones of the code
stay below the length of a window, far from the end of `usize`. -/

/-- Positions of silence after the audio that all stay. -/
def MARGIN : Nat := 20
/-- Positions at the end of the window that all stay. -/
def END : Nat := 50
/-- Positions around the gap in the features whose convolution sees the gap. -/
def SEAM : Nat := 2

/-- Frames up to the last one that is not `silent`, of the first `n`. The code calls a frame silent
when it equals the last frame of the window, and looks from the end. -/
def audioEnd (silent : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => if silent n then audioEnd silent n else n + 1

/-- `count` numbers from `start` on, `step` apart: a range of Rust, with `step_by`. (With `List.map` in
its place the compiler of Lean adds axioms of its own, and the audit allows none.) -/
def every (start step : Nat) : Nat → List Nat
  | 0 => []
  | count + 1 => start :: every (start + step) step count

structure Thinned where
  /-- The position in the window of each row that runs. -/
  positions : List Nat
  /-- `counts.first` and `counts.end`: the rows between them stand for `keep` positions each. -/
  first : Nat
  stop : Nat
  /-- The code stores `ln keep`. -/
  keep : Nat
  /-- Feature frames that the convolutions read from the start and from the end of the window. -/
  front : Nat
  back : Nat

/-- `Thinned::of` for a window of `window` positions with `audio` frames before the silence. -/
def thin (window audio keep : Nat) : Option Thinned :=
  if keep < 2 then none
  else if window < END then none
  else
    let stop := window - END
    let first := (audio + 1) / 2 + MARGIN
    if first + 2 * keep > stop then none
    else
      let first := first + (stop - first) % keep
      -- `(first..stop).step_by(keep)`, whose length rounds up, each plus `keep / 2`.
      let blocks := every (first + keep / 2) keep ((stop - first + (keep - 1)) / keep)
      let kept := every 0 1 first ++ blocks ++ every stop 1 END
      some {
        positions := kept
        first
        stop := kept.length - END
        keep
        front := 2 * (first + SEAM)
        back := 2 * (END + SEAM) }

/-- `Thinned::row`. -/
def Thinned.row (t : Thinned) (i : Nat) : Nat :=
  if i < t.first then i
  else if i < t.stop then t.front / 2 - SEAM
  else t.front / 2 + t.back / 2 - (t.positions.length - i)

/-- How many positions of the window row `i` counts for. -/
def Thinned.weight (t : Thinned) (i : Nat) : Nat :=
  if t.first ≤ i ∧ i < t.stop then t.keep else 1

/-- The first position that row `i` counts for. -/
def Thinned.start (t : Thinned) (i : Nat) : Nat :=
  if i < t.first then i
  else if i < t.stop then t.first + (i - t.first) * t.keep
  else t.first + (t.stop - t.first) * t.keep + (i - t.stop)

/-- Row `i` counts for position `p` of the window. -/
def Thinned.StandsFor (t : Thinned) (i p : Nat) : Prop :=
  t.start i ≤ p ∧ p < t.start i + t.weight i

/-! ## The silence at the end -/

theorem audioEnd_le (silent : Nat → Bool) (n : Nat) : audioEnd silent n ≤ n := by
  induction n with
  | zero => simp [audioEnd]
  | succ n ih => unfold audioEnd; split <;> omega

/-- All frames from `audioEnd` on are silent, and the one before it is not. -/
theorem audioEnd_spec (silent : Nat → Bool) (n : Nat) :
    (∀ f, audioEnd silent n ≤ f → f < n → silent f = true) ∧
      (0 < audioEnd silent n → silent (audioEnd silent n - 1) = false) := by
  induction n with
  | zero => simp [audioEnd]
  | succ n ih =>
    unfold audioEnd
    cases hs : silent n
    · constructor
      · intro f hf hlt
        simp at hf
        omega
      · intro _
        simpa using hs
    · constructor
      · intro f hf hlt
        by_cases h : f = n
        · rw [h, hs]
        · exact ih.1 f (by simpa using hf) (by omega)
      · intro hpos
        simpa using ih.2 (by simpa using hpos)

/-! ## The shape of the result -/

private theorem every_length (start step count : Nat) : (every start step count).length = count := by
  induction count generalizing start with
  | zero => rfl
  | succ count ih => simp [every, ih]

private theorem every_getElem (start step count i : Nat) (hi : i < (every start step count).length) :
    (every start step count)[i] = start + i * step := by
  induction count generalizing start i with
  | zero => simp [every] at hi
  | succ count ih =>
    cases i with
    | zero => simp [every]
    | succ i =>
      have := ih (start + step) i (by simpa [every] using hi)
      simp only [every, List.getElem_cons_succ, this, Nat.succ_mul]
      omega

private theorem ceil_exact (keep blocks : Nat) (hk : 0 < keep) :
    (keep * blocks + (keep - 1)) / keep = blocks := by
  rw [Nat.mul_add_div hk, Nat.div_eq_of_lt (by omega), Nat.add_zero]

/-- What `thin` gives, with the number of its blocks: they fill the place up to the end exactly. -/
theorem thin_shape {window audio keep : Nat} {t : Thinned} (h : thin window audio keep = some t) :
    ∃ blocks, 2 ≤ keep ∧ 2 ≤ blocks ∧ t.keep = keep ∧
      (audio + 1) / 2 + MARGIN ≤ t.first ∧ t.first < (audio + 1) / 2 + MARGIN + keep ∧
      t.first + blocks * keep + END = window ∧
      t.stop = t.first + blocks ∧
      t.front = 2 * (t.first + SEAM) ∧ t.back = 2 * (END + SEAM) ∧
      t.positions = every 0 1 t.first ++ every (t.first + keep / 2) keep blocks ++
        every (window - END) 1 END := by
  unfold thin at h
  split at h
  · contradiction
  rename_i hkeep
  split at h
  · contradiction
  rename_i hwindow
  dsimp only at h
  split at h
  · contradiction
  rename_i hroom
  have hk : 0 < keep := by omega
  generalize hf : (audio + 1) / 2 + MARGIN = first at h hroom
  generalize hs : window - END = stop at h hroom
  have hmod := Nat.mod_lt (stop - first) hk
  have hdiv := Nat.div_add_mod (stop - first) keep
  have hrest : stop - (first + (stop - first) % keep) = keep * ((stop - first) / keep) := by omega
  have htwo : 2 ≤ (stop - first) / keep := (Nat.le_div_iff_mul_le hk).2 (by omega)
  rw [hrest, ceil_exact _ _ hk] at h
  simp only [Option.some.injEq] at h
  subst h
  refine ⟨(stop - first) / keep, by omega, htwo, rfl, by simp, by simp; omega, ?_, ?_, rfl, rfl, rfl⟩
  · have := Nat.mul_comm keep ((stop - first) / keep)
    dsimp only
    omega
  · simp only [List.length_append, every_length]
    omega

/-- The position of row `i`. -/
theorem positions_getElem {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) (i : Nat) (hi : i < t.positions.length) :
    t.positions[i] = if t.first ≤ i ∧ i < t.stop then t.start i + keep / 2 else t.start i := by
  obtain ⟨blocks, hk, hb, hkeep, hlo, hhi, hsum, hstop, hfront, hback, hpos⟩ := thin_shape h
  have hlen : t.positions.length = t.first + blocks + END := by simp [hpos, every_length]; omega
  simp only [hpos, Thinned.start, List.getElem_append, List.length_append, every_length,
    every_getElem, hkeep]
  have hmul : (t.stop - t.first) * keep = blocks * keep := by rw [hstop, Nat.add_sub_cancel_left]
  rw [hmul]
  repeat' split
  all_goals omega

theorem positions_length {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) :
    t.positions.length = t.stop + END ∧ t.first + 2 ≤ t.stop ∧ t.positions.length < window := by
  obtain ⟨blocks, hk, hb, hkeep, hlo, hhi, hsum, hstop, hfront, hback, hpos⟩ := thin_shape h
  have hlen : t.positions.length = t.first + blocks + END := by simp [hpos, every_length]; omega
  have := Nat.mul_le_mul_left blocks hk
  omega

/-! ## The kept positions -/

private theorem start_step {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) (i : Nat) :
    t.start (i + 1) = t.start i + t.weight i := by
  obtain ⟨blocks, hk, hb, hkeep, hlo, hhi, hsum, hstop, hfront, hback, hpos⟩ := thin_shape h
  unfold Thinned.start Thinned.weight
  by_cases h1 : i + 1 < t.first
  · simp [h1, show i < t.first by omega, show ¬ t.first ≤ i by omega]
  by_cases h2 : i < t.first
  · have hi : i + 1 = t.first := by omega
    simp [h2, hi, show t.first < t.stop by omega, show ¬ t.first ≤ i by omega]
  by_cases h3 : i + 1 < t.stop
  · have hs : i + 1 - t.first = (i - t.first) + 1 := by omega
    simp only [h1, h2, h3, show i < t.stop by omega, show t.first ≤ i by omega, hs, Nat.add_mul,
      ↓reduceIte, and_self, Nat.one_mul]
    omega
  by_cases h4 : i < t.stop
  · have hs : t.stop - t.first = (i - t.first) + 1 := by omega
    simp only [h1, h2, h3, h4, show t.first ≤ i by omega, hs, Nat.add_mul, ↓reduceIte, and_self,
      Nat.one_mul]
    omega
  · simp only [h1, h2, h3, h4, ↓reduceIte, and_false]
    omega

private theorem start_mono {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) {i j : Nat} (hij : i < j) :
    t.start i + t.weight i ≤ t.start j := by
  induction j with
  | zero => omega
  | succ j ih =>
    rw [start_step h j]
    by_cases hj : i = j
    · rw [hj]; omega
    · have := ih (by omega); omega

private theorem weight_pos {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) (i : Nat) : 0 < t.weight i := by
  obtain ⟨_, hk, _, hkeep, _⟩ := thin_shape h
  unfold Thinned.weight
  split <;> omega

private theorem sum_concat (xs : List Nat) (x : Nat) : (xs ++ [x]).sum = xs.sum + x := by
  induction xs with
  | nil => simp
  | cons y rest ih => simp only [List.cons_append, List.sum_cons, ih]; omega

/-- The weights of the rows before `n`, summed. -/
private theorem weight_sum {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) (n : Nat) :
    ((List.range n).map t.weight).sum = t.start n := by
  induction n with
  | zero =>
    obtain ⟨_, _, _, _, hlo, _⟩ := thin_shape h
    simp [Thinned.start, show 0 < t.first by dsimp [MARGIN] at hlo; omega]
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_singleton, sum_concat, ih, start_step h n]

private theorem start_length {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) : t.start t.positions.length = window := by
  obtain ⟨blocks, hk, hb, hkeep, hlo, hhi, hsum, hstop, hfront, hback, hpos⟩ := thin_shape h
  have hlen := (positions_length h).1
  have hmul : (t.stop - t.first) * t.keep = blocks * keep := by
    rw [hstop, hkeep, Nat.add_sub_cancel_left]
  unfold Thinned.start
  rw [hmul]
  simp only [show ¬ t.positions.length < t.first by omega,
    show ¬ t.positions.length < t.stop by omega, ↓reduceIte]
  omega

/-- **The attention sees exactly as many positions as before**: the rows that count once and `keep`
times those that count for several are the positions of the window, for every window, every length
of the audio and every `keep`. -/
theorem weights_add_up {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) :
    ((List.range t.positions.length).map t.weight).sum = window ∧
      t.first + (t.stop - t.first) * t.keep + (t.positions.length - t.stop) = window := by
  refine ⟨by rw [weight_sum h, start_length h], ?_⟩
  obtain ⟨blocks, hk, hb, hkeep, hlo, hhi, hsum, hstop, hfront, hback, hpos⟩ := thin_shape h
  have hlen := (positions_length h).1
  have hmul : (t.stop - t.first) * t.keep = blocks * keep := by
    rw [hstop, hkeep, Nat.add_sub_cancel_left]
  omega

/-- The position of a row is one of those that it counts for. -/
theorem position_stands_for_itself {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) (i : Nat) (hi : i < t.positions.length) :
    t.StandsFor i t.positions[i] := by
  obtain ⟨_, hk, _, hkeep, _⟩ := thin_shape h
  rw [positions_getElem h i hi]
  unfold Thinned.StandsFor Thinned.weight
  split <;> omega

/-- Each position of the window is counted by one row, and by no other. -/
theorem counted_once {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) (p : Nat) (hp : p < window) :
    ∃ i, i < t.positions.length ∧ t.StandsFor i p ∧ ∀ j, t.StandsFor j p → j = i := by
  have hfind : ∀ n, p < t.start n → ∃ i, i < n ∧ t.StandsFor i p := by
    intro n
    induction n with
    | zero =>
      have := weight_sum h 0
      simp at this
      omega
    | succ n ih =>
      intro hn
      by_cases hlt : p < t.start n
      · obtain ⟨i, hi, hs⟩ := ih hlt
        exact ⟨i, by omega, hs⟩
      · exact ⟨n, by omega, by unfold Thinned.StandsFor; rw [start_step h n] at hn; omega⟩
  obtain ⟨i, hi, hs⟩ := hfind t.positions.length (by rw [start_length h]; exact hp)
  refine ⟨i, hi, hs, ?_⟩
  intro j hj
  unfold Thinned.StandsFor at hs hj
  by_cases hij : i < j
  · have := start_mono h hij; omega
  by_cases hji : j < i
  · have := start_mono h hji; omega
  omega

/-- The kept positions rise strictly, and all are positions of the window. -/
theorem positions_increasing {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) :
    t.positions.Pairwise (· < ·) ∧ ∀ p ∈ t.positions, p < window := by
  constructor
  · rw [List.pairwise_iff_getElem]
    intro i j hi hj hij
    have h1 := position_stands_for_itself h i hi
    have h2 := position_stands_for_itself h j hj
    have := start_mono h hij
    unfold Thinned.StandsFor at h1 h2
    omega
  · intro p hp
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hp
    have h1 := position_stands_for_itself h i hi
    have h2 := start_mono h hi
    rw [start_length h] at h2
    unfold Thinned.StandsFor at h1
    omega

/-- All positions of the audio and of the margin after it stay, each at its own place and counted
once: a position with audio is `f / 2` of a frame `f` before the silence. -/
theorem audio_and_margin_stay {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) (p : Nat) (hp : p < (audio + 1) / 2 + MARGIN) :
    t.positions[p]? = some p ∧ t.weight p = 1 := by
  obtain ⟨_, _, _, _, hlo, _⟩ := thin_shape h
  have hlen := positions_length h
  have hi : p < t.positions.length := by omega
  rw [List.getElem?_eq_getElem hi, positions_getElem h p hi]
  simp only [Thinned.start, Thinned.weight, show p < t.first by omega,
    show ¬ t.first ≤ p by omega, false_and, ↓reduceIte, and_self]

/-- The last `END` positions stay, in the last rows, counted once. -/
theorem end_stays {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) (j : Nat) (hj : j < END) :
    t.positions[t.stop + j]? = some (window - END + j) ∧ t.weight (t.stop + j) = 1 := by
  obtain ⟨blocks, hk, hb, hkeep, hlo, hhi, hsum, hstop, hfront, hback, hpos⟩ := thin_shape h
  have hlen := positions_length h
  have hi : t.stop + j < t.positions.length := by omega
  have hmul : (t.stop - t.first) * t.keep = blocks * keep := by
    rw [hstop, hkeep, Nat.add_sub_cancel_left]
  rw [List.getElem?_eq_getElem hi, positions_getElem h _ hi]
  simp only [Thinned.start, Thinned.weight, show ¬ t.stop + j < t.first by omega,
    show ¬ t.stop + j < t.stop by omega, and_false, ↓reduceIte, hmul, Option.some.injEq, and_true]
  omega

/-- `Counts::add_to` slices a row of scores with `first..stop`: the range is in the row. -/
theorem counts_in_row {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) : t.first < t.stop ∧ t.stop < t.positions.length := by
  have := positions_length h
  dsimp [END] at this
  omega

/-! ## The rows of the convolutions -/

/-- The features that the convolutions read are not more than the window has, so `front` and `back`
do not overlap and both slices of `features` are in bounds. -/
theorem features_fit {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) : t.front + t.back ≤ 2 * window := by
  obtain ⟨blocks, hk, hb, hkeep, hlo, hhi, hsum, hstop, hfront, hback, hpos⟩ := thin_shape h
  have := Nat.mul_le_mul hb hk
  dsimp [SEAM] at *
  omega

/-- `row(i)` is one of the rows that the convolutions give for the short features. -/
theorem row_lt {window audio keep : Nat} {t : Thinned}
    (h : thin window audio keep = some t) (i : Nat) (hi : i < t.positions.length) :
    t.row i < (t.front + t.back) / 2 := by
  obtain ⟨blocks, hk, hb, hkeep, hlo, hhi, hsum, hstop, hfront, hback, hpos⟩ := thin_shape h
  unfold Thinned.row
  dsimp [SEAM] at *
  repeat' split
  all_goals omega

/-- A convolution of width 3 with zeros around the input: row `i` is a function `g` of the inputs at
`stride * i - 1`, `stride * i` and `stride * i + 1`, where an input outside is `none`. -/
def conv {A B : Type} (stride : Int) (g : Option A → Option A → Option A → B) (rows : Nat)
    (x : Int → Option A) : Int → Option B := fun i =>
  if 0 ≤ i ∧ i < rows then
    some (g (x (stride * i - 1)) (x (stride * i)) (x (stride * i + 1)))
  else none

/-- The `n` frames of `mel`, and nothing around them. -/
def framesOf {F : Type} (n : Nat) (mel : Nat → F) : Int → Option F := fun j =>
  if 0 ≤ j ∧ j < n then some (mel j.toNat) else none

/-- The stem of the encoder: the second convolution has stride 2. `g₁` and `g₂` are any functions:
the weights, the bias and the activation do not matter here. -/
def stem {F A B : Type} (g₁ : Option F → Option F → Option F → A)
    (g₂ : Option A → Option A → Option A → B) (n : Nat) (mel : Nat → F) : Int → Option B :=
  conv 2 g₂ (n / 2) (conv 1 g₁ n (framesOf n mel))

/-- `Thinned::features`. -/
def Thinned.features {F : Type} (t : Thinned) (window : Nat) (mel : Nat → F) : Nat → F := fun j =>
  if j < t.front then mel j else mel (2 * window - t.back + (j - t.front))

private theorem conv_congr {F A : Type} (g : Option F → Option F → Option F → A) (n n' : Nat)
    (x x' : Int → Option F) (i i' : Int) (hin : (0 ≤ i ∧ i < n) ↔ (0 ≤ i' ∧ i' < n'))
    (h : ∀ d : Int, -1 ≤ d → d ≤ 1 → x (i + d) = x' (i' + d)) :
    conv 1 g n x i = conv 1 g n' x' i' := by
  have h0 := h (-1) (by omega) (by omega)
  have h1 := h 0 (by omega) (by omega)
  have h2 := h 1 (by omega) (by omega)
  simp only [Int.add_zero] at h1
  unfold conv
  simp only [Int.one_mul, Int.sub_eq_add_neg, h0, h1, h2]
  by_cases hc : 0 ≤ i ∧ i < n
  · rw [if_pos hc, if_pos (hin.1 hc)]
  · rw [if_neg hc, if_neg (fun hc' => hc (hin.2 hc'))]

/-- A row of the stem depends on the five frames around twice its number, and on which of them are
outside. -/
private theorem stem_congr {F A B : Type} (g₁ : Option F → Option F → Option F → A)
    (g₂ : Option A → Option A → Option A → B) (n n' : Nat) (mel mel' : Nat → F) (r r' : Nat)
    (hr : r < n / 2) (hr' : r' < n' / 2)
    (hin : ∀ d : Int, -2 ≤ d → d ≤ 2 →
      ((0 ≤ 2 * (r : Int) + d ∧ 2 * (r : Int) + d < n) ↔
        (0 ≤ 2 * (r' : Int) + d ∧ 2 * (r' : Int) + d < n')))
    (h : ∀ d : Int, -2 ≤ d → d ≤ 2 → 0 ≤ 2 * (r : Int) + d → 2 * (r : Int) + d < n →
      mel (2 * (r : Int) + d).toNat = mel' (2 * (r' : Int) + d).toNat) :
    stem g₁ g₂ n mel r = stem g₁ g₂ n' mel' r' := by
  have hframes : ∀ d : Int, -2 ≤ d → d ≤ 2 →
      framesOf n mel (2 * (r : Int) + d) = framesOf n' mel' (2 * (r' : Int) + d) := by
    intro d hlo hhi
    unfold framesOf
    by_cases hc : 0 ≤ 2 * (r : Int) + d ∧ 2 * (r : Int) + d < n
    · rw [if_pos hc, if_pos ((hin d hlo hhi).1 hc), h d hlo hhi hc.1 hc.2]
    · rw [if_neg hc, if_neg (fun hc' => hc ((hin d hlo hhi).2 hc'))]
  have hone : ∀ e : Int, -1 ≤ e → e ≤ 1 →
      conv 1 g₁ n (framesOf n mel) (2 * (r : Int) + e) =
        conv 1 g₁ n' (framesOf n' mel') (2 * (r' : Int) + e) := by
    intro e hlo hhi
    refine conv_congr g₁ n n' _ _ _ _ (hin e (by omega) (by omega)) ?_
    intro d hdlo hdhi
    rw [Int.add_assoc, Int.add_assoc]
    exact hframes (e + d) (by omega) (by omega)
  have h0 := hone (-1) (by omega) (by omega)
  have h1 := hone 0 (by omega) (by omega)
  have h2 := hone 1 (by omega) (by omega)
  simp only [Int.add_zero] at h1
  unfold stem
  generalize conv 1 g₁ n (framesOf n mel) = one at *
  generalize conv 1 g₁ n' (framesOf n' mel') = one' at *
  unfold conv
  rw [if_pos ⟨by omega, Int.ofNat_lt.2 hr⟩, if_pos ⟨by omega, Int.ofNat_lt.2 hr'⟩]
  simp only [Int.sub_eq_add_neg, h0, h1, h2]

/-- **Each kept position gets the row of its own frames, or one of equal silent frames**: row
`row(i)` of the convolutions over the short features is the row of the whole window at the position
of `i`, for any convolutions of width 3, when all frames after the audio are the same. -/
theorem row_has_the_value_of_its_position {F A B : Type}
    (g₁ : Option F → Option F → Option F → A) (g₂ : Option A → Option A → Option A → B)
    {window audio keep : Nat} {t : Thinned} (h : thin window audio keep = some t)
    (mel : Nat → F) (silence : F) (hsilence : ∀ f, audio ≤ f → f < 2 * window → mel f = silence)
    (i : Nat) (hi : i < t.positions.length) :
    stem g₁ g₂ (t.front + t.back) (t.features window mel) (t.row i) =
      stem g₁ g₂ (2 * window) mel (t.positions[i] : Nat) := by
  have hrow := row_lt h i hi
  have hfit := features_fit h
  have hposition := (positions_increasing h).2 _ (List.getElem_mem hi)
  have hgap := positions_getElem h i hi
  have hstart := start_mono h hi
  rw [start_length h] at hstart
  obtain ⟨blocks, hk, hb, hkeep, hlo, hhi, hsum, hstop, hfront, hback, hpos⟩ := thin_shape h
  have hlen := (positions_length h).1
  have hmul : (t.stop - t.first) * t.keep = blocks * keep := by
    rw [hstop, hkeep, Nat.add_sub_cancel_left]
  have hself := position_stands_for_itself h i hi
  have hmiddle : t.first ≤ i → i < t.stop →
      t.first ≤ t.positions[i] ∧ t.positions[i] < t.first + blocks * keep := by
    intro h1 h2
    have h3 := start_mono h (show i < i + 1 by omega)
    have h4 : t.start (i + 1) ≤ t.start t.stop := by
      by_cases he : i + 1 = t.stop
      · rw [he]; omega
      · have := start_mono h (show i + 1 < t.stop by omega); omega
    have h5 : t.start t.stop = t.first + blocks * keep := by
      unfold Thinned.start
      rw [hmul]
      simp only [show ¬ t.stop < t.first by omega, Nat.lt_irrefl, ↓reduceIte]
      omega
    have h6 : t.first ≤ t.start i := by
      unfold Thinned.start
      simp only [show ¬ i < t.first by omega, h2, ↓reduceIte]
      omega
    unfold Thinned.StandsFor at hself
    omega
  generalize t.positions[i] = p at *
  dsimp only [SEAM, MARGIN, END] at *
  unfold Thinned.start at hgap
  rw [hmul] at hgap
  unfold Thinned.row at *
  dsimp only [SEAM] at *
  apply stem_congr g₁ g₂ _ _ _ _ _ _ hrow (by omega)
  · intro d hd1 hd2
    by_cases c1 : i < t.first
    · simp only [c1, show ¬ t.first ≤ i by omega, false_and, ↓reduceIte] at hgap ⊢
      omega
    by_cases c2 : i < t.stop
    · have := hmiddle (by omega) c2
      simp only [c1, c2, ↓reduceIte]
      omega
    · simp only [c1, c2, and_false, ↓reduceIte] at hgap ⊢
      omega
  · intro d hd1 hd2 hlo' hhi'
    unfold Thinned.features
    by_cases c1 : i < t.first
    · simp only [c1, show ¬ t.first ≤ i by omega, false_and, ↓reduceIte] at hgap hlo' hhi' ⊢
      rw [if_pos (by omega), hgap]
    by_cases c2 : i < t.stop
    · have := hmiddle (by omega) c2
      simp only [c1, c2, ↓reduceIte] at hlo' hhi' ⊢
      rw [if_pos (by omega), hsilence _ (by omega) (by omega), hsilence _ (by omega) (by omega)]
    · simp only [c1, c2, and_false, ↓reduceIte] at hgap hlo' hhi' ⊢
      rw [if_neg (by omega)]
      congr 1
      omega

/-- The same for the frames that the code finds: it calls a frame silent when it equals the last one of
the window. -/
theorem row_has_the_value_of_the_window {F A B : Type} [DecidableEq F]
    (g₁ : Option F → Option F → Option F → A) (g₂ : Option A → Option A → Option A → B)
    {window keep : Nat} {t : Thinned} (mel : Nat → F)
    (h : thin window (audioEnd (fun f => mel f = mel (2 * window - 1)) (2 * window)) keep = some t)
    (i : Nat) (hi : i < t.positions.length) :
    stem g₁ g₂ (t.front + t.back) (t.features window mel) (t.row i) =
      stem g₁ g₂ (2 * window) mel (t.positions[i] : Nat) :=
  row_has_the_value_of_its_position g₁ g₂ h mel (mel (2 * window - 1))
    (fun f hlo hhi => of_decide_eq_true ((audioEnd_spec _ _).1 f hlo hhi)) i hi

/-- When all positions run: a window that ends in audio is one of these. -/
theorem runs_whole (window audio keep : Nat) :
    thin window audio keep = none ↔
      keep < 2 ∨ window < (audio + 1) / 2 + MARGIN + 2 * keep + END := by
  unfold thin
  dsimp only
  repeat' split
  all_goals simp only [reduceCtorEq, true_iff, false_iff]
  all_goals omega

end Trit.Silence
