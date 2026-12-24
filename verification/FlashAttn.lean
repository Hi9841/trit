import Std

namespace Trit.FlashAttn

/-- Exact algebraic model of ordered scores `S` and a commutative ring `R`
equipped with an exponential-shift map `shift a b` representing `exp(a - b)`.
Models exact attention accumulation without IEEE-754 rounding or `-inf` arithmetic. -/
structure SoftmaxAlg (S R : Type) where
  le : S → S → Prop
  max : S → S → S
  le_refl : ∀ a, le a a
  le_trans : ∀ {a b c}, le a b → le b c → le a c
  le_max_left : ∀ a b, le a (max a b)
  le_max_right : ∀ a b, le b (max a b)
  max_lub : ∀ {a b c}, le a c → le b c → le (max a b) c
  le_antisymm : ∀ {a b}, le a b → le b a → a = b
  max_comm : ∀ a b, max a b = max b a
  max_assoc : ∀ a b c, max (max a b) c = max a (max b c)
  max_eq_or : ∀ a b, max a b = a ∨ max a b = b
  zero : R
  one : R
  add : R → R → R
  neg : R → R
  mul : R → R → R
  add_comm : ∀ a b, add a b = add b a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  zero_add : ∀ a, add zero a = a
  add_neg_cancel : ∀ a, add a (neg a) = zero
  mul_comm : ∀ a b, mul a b = mul b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  zero_mul : ∀ a, mul zero a = zero
  shift : S → S → R
  shift_self : ∀ a, shift a a = one
  shift_mul : ∀ {a b c}, le a b → le b c → mul (shift a b) (shift b c) = shift a c

private theorem add_zero {S R : Type} (alg : SoftmaxAlg S R) (a : R) :
    alg.add a alg.zero = a := by
  rw [alg.add_comm, alg.zero_add]

private theorem mul_one {S R : Type} (alg : SoftmaxAlg S R) (a : R) :
    alg.mul a alg.one = a := by
  rw [alg.mul_comm, alg.one_mul]

private theorem mul_zero {S R : Type} (alg : SoftmaxAlg S R) (a : R) :
    alg.mul a alg.zero = alg.zero := by
  rw [alg.mul_comm, alg.zero_mul]

private theorem right_distrib {S R : Type} (alg : SoftmaxAlg S R) (a b c : R) :
    alg.mul (alg.add a b) c = alg.add (alg.mul a c) (alg.mul b c) := by
  rw [alg.mul_comm, alg.left_distrib, alg.mul_comm c a, alg.mul_comm c b]

/-- Rescaling an entry contribution `(shift s m) * v` by `shift m M` matches `(shift s M) * v`. -/
theorem weight_shift {S R : Type} (alg : SoftmaxAlg S R) {s m M : S}
    (hsm : alg.le s m) (hmM : alg.le m M) (v : R) :
    alg.mul (alg.mul (alg.shift s m) v) (alg.shift m M) = alg.mul (alg.shift s M) v := by
  rw [alg.mul_assoc, alg.mul_comm v (alg.shift m M), ← alg.mul_assoc, alg.shift_mul hsm hmM]

/-- One key-value score entry; `valid = false` models masked tail positions `k >= T`. -/
structure Entry (S R : Type) where
  valid : Bool
  score : S
  value : R

/-- Online softmax state: `.empty` before any valid key is seen, or `.running m l o` afterward.
`flash_attn.wgsl` has no empty state: it starts at `top = -3e38` and zero sums, which
`low_start_eq_global_two_pass` proves equal. -/
inductive State (S R : Type) where
  | empty : State S R
  | running : S → R → R → State S R

/-- Global two-pass denominator at reference maximum `M`. -/
def globalDenom {S R : Type} (alg : SoftmaxAlg S R) (M : S) : List (Entry S R) → R
  | [] => alg.zero
  | e :: rest =>
    let tail := globalDenom alg M rest
    if e.valid then alg.add (alg.shift e.score M) tail else tail

/-- Global two-pass unnormalized numerator at reference maximum `M`. -/
def globalNumer {S R : Type} (alg : SoftmaxAlg S R) (M : S) : List (Entry S R) → R
  | [] => alg.zero
  | e :: rest =>
    let tail := globalNumer alg M rest
    if e.valid then alg.add (alg.mul (alg.shift e.score M) e.value) tail else tail

/-- Maximum score across all valid entries in a list, or `none` when none are valid. -/
def maxValid? {S R : Type} (alg : SoftmaxAlg S R) : List (Entry S R) → Option S
  | [] => none
  | e :: rest =>
    let tail := maxValid? alg rest
    if !e.valid then tail
    else match tail with
      | none => some e.score
      | some m => some (alg.max e.score m)

/-- Single-entry online softmax update. -/
def stepEntry {S R : Type} (alg : SoftmaxAlg S R) (st : State S R) (e : Entry S R) : State S R :=
  if !e.valid then st
  else match st with
    | .empty => .running e.score alg.one e.value
    | .running m l o =>
      let newM := alg.max m e.score
      let alpha := alg.shift m newM
      let beta := alg.shift e.score newM
      .running newM
        (alg.add (alg.mul l alpha) beta)
        (alg.add (alg.mul o alpha) (alg.mul beta e.value))

/-- Tile-level update modeling one `first` iteration of `flash_attn.wgsl`. -/
def stepTile {S R : Type} (alg : SoftmaxAlg S R) (st : State S R) (tile : List (Entry S R)) :
    State S R :=
  match maxValid? alg tile with
  | none => st
  | some tileMax =>
    match st with
    | .empty =>
      .running tileMax (globalDenom alg tileMax tile) (globalNumer alg tileMax tile)
    | .running m l o =>
      let newM := alg.max m tileMax
      let alpha := alg.shift m newM
      .running newM
        (alg.add (alg.mul l alpha) (globalDenom alg newM tile))
        (alg.add (alg.mul o alpha) (globalNumer alg newM tile))

theorem no_valid_of_maxValid?_none {S R : Type} (alg : SoftmaxAlg S R) (xs : List (Entry S R))
    (h : maxValid? alg xs = none) : ∀ e ∈ xs, e.valid = false := by
  induction xs with
  | nil => intro e he; simp at he
  | cons x rest ih =>
    intro e he
    simp only [List.mem_cons] at he
    cases hxv : x.valid
    · simp only [maxValid?, hxv, Bool.not_false, ↓reduceIte] at h
      rcases he with rfl | hmem
      · exact hxv
      · exact ih h e hmem
    · simp only [maxValid?, hxv, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
      cases htail : maxValid? alg rest <;> simp [htail] at h

theorem maxValid?_none_of_all_invalid {S R : Type} (alg : SoftmaxAlg S R) (xs : List (Entry S R))
    (h : ∀ e ∈ xs, e.valid = false) : maxValid? alg xs = none := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    have hxv : x.valid = false := h x List.mem_cons_self
    simp only [maxValid?, hxv, Bool.not_false, ↓reduceIte]
    exact ih (fun e he => h e (List.mem_cons_of_mem x he))

theorem maxValid?_some_le {S R : Type} (alg : SoftmaxAlg S R) (xs : List (Entry S R))
    {M : S} (hM : maxValid? alg xs = some M) :
    ∀ e ∈ xs, e.valid = true → alg.le e.score M := by
  induction xs generalizing M with
  | nil => simp [maxValid?] at hM
  | cons x rest ih =>
    intro e he hv
    simp only [List.mem_cons] at he
    cases hxv : x.valid
    · simp only [maxValid?, hxv, Bool.not_false, ↓reduceIte] at hM
      rcases he with rfl | hmem
      · simp [hxv] at hv
      · exact ih hM e hmem hv
    · cases htail : maxValid? alg rest with
      | none =>
        simp only [maxValid?, hxv, Bool.not_true, Bool.false_eq_true, ↓reduceIte, htail] at hM
        cases hM
        rcases he with rfl | hmem
        · exact alg.le_refl _
        · have hfalse := no_valid_of_maxValid?_none alg rest htail e hmem
          simp [hv] at hfalse
      | some mt =>
        simp only [maxValid?, hxv, Bool.not_true, Bool.false_eq_true, ↓reduceIte, htail] at hM
        cases hM
        rcases he with rfl | hmem
        · exact alg.le_max_left _ _
        · exact alg.le_trans (ih htail e hmem hv) (alg.le_max_right _ _)

theorem maxValid?_mem {S R : Type} (alg : SoftmaxAlg S R) (xs : List (Entry S R))
    {M : S} (hM : maxValid? alg xs = some M) :
    ∃ e ∈ xs, e.valid = true ∧ e.score = M := by
  induction xs generalizing M with
  | nil => simp [maxValid?] at hM
  | cons x rest ih =>
    cases hxv : x.valid
    · simp only [maxValid?, hxv, Bool.not_false, ↓reduceIte] at hM
      obtain ⟨e, hm, hv, hs⟩ := ih hM
      exact ⟨e, List.mem_cons_of_mem x hm, hv, hs⟩
    · cases htail : maxValid? alg rest with
      | none =>
        simp only [maxValid?, hxv, Bool.not_true, Bool.false_eq_true, ↓reduceIte, htail] at hM
        cases hM
        exact ⟨x, List.mem_cons_self, hxv, rfl⟩
      | some mt =>
        simp only [maxValid?, hxv, Bool.not_true, Bool.false_eq_true, ↓reduceIte, htail] at hM
        cases hM
        rcases alg.max_eq_or x.score mt with h | h
        · rw [h]
          exact ⟨x, List.mem_cons_self, hxv, rfl⟩
        · rw [h]
          obtain ⟨e, hm, hv, hs⟩ := ih htail
          exact ⟨e, List.mem_cons_of_mem x hm, hv, hs⟩

theorem globalDenom_of_all_invalid {S R : Type} (alg : SoftmaxAlg S R) (M : S)
    (xs : List (Entry S R)) (h : ∀ e ∈ xs, e.valid = false) :
    globalDenom alg M xs = alg.zero := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    have hxv : x.valid = false := h x List.mem_cons_self
    simp only [globalDenom, hxv, Bool.false_eq_true, ↓reduceIte]
    exact ih (fun e he => h e (List.mem_cons_of_mem x he))

theorem globalNumer_of_all_invalid {S R : Type} (alg : SoftmaxAlg S R) (M : S)
    (xs : List (Entry S R)) (h : ∀ e ∈ xs, e.valid = false) :
    globalNumer alg M xs = alg.zero := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    have hxv : x.valid = false := h x List.mem_cons_self
    simp only [globalNumer, hxv, Bool.false_eq_true, ↓reduceIte]
    exact ih (fun e he => h e (List.mem_cons_of_mem x he))

theorem globalDenom_append {S R : Type} (alg : SoftmaxAlg S R) (M : S)
    (xs ys : List (Entry S R)) :
    globalDenom alg M (xs ++ ys) = alg.add (globalDenom alg M xs) (globalDenom alg M ys) := by
  induction xs with
  | nil => simp [globalDenom, alg.zero_add]
  | cons x rest ih =>
    cases hxv : x.valid <;> simp only [List.cons_append, globalDenom, hxv, Bool.false_eq_true,
      ↓reduceIte, ih, alg.add_assoc]

theorem globalNumer_append {S R : Type} (alg : SoftmaxAlg S R) (M : S)
    (xs ys : List (Entry S R)) :
    globalNumer alg M (xs ++ ys) = alg.add (globalNumer alg M xs) (globalNumer alg M ys) := by
  induction xs with
  | nil => simp [globalNumer, alg.zero_add]
  | cons x rest ih =>
    cases hxv : x.valid <;> simp only [List.cons_append, globalNumer, hxv, Bool.false_eq_true,
      ↓reduceIte, ih, alg.add_assoc]

theorem globalDenom_shift {S R : Type} (alg : SoftmaxAlg S R) {m M : S}
    (xs : List (Entry S R))
    (hbound : ∀ e ∈ xs, e.valid = true → alg.le e.score m)
    (hmM : alg.le m M) :
    alg.mul (globalDenom alg m xs) (alg.shift m M) = globalDenom alg M xs := by
  induction xs with
  | nil => simp [globalDenom, alg.zero_mul]
  | cons x rest ih =>
    have iht := ih (fun e he => hbound e (List.mem_cons_of_mem x he))
    cases hxv : x.valid
    · simp only [globalDenom, hxv, Bool.false_eq_true, ↓reduceIte]
      exact iht
    · simp only [globalDenom, hxv, ↓reduceIte]
      rw [right_distrib, iht, alg.shift_mul (hbound x List.mem_cons_self hxv) hmM]

theorem globalNumer_shift {S R : Type} (alg : SoftmaxAlg S R) {m M : S}
    (xs : List (Entry S R))
    (hbound : ∀ e ∈ xs, e.valid = true → alg.le e.score m)
    (hmM : alg.le m M) :
    alg.mul (globalNumer alg m xs) (alg.shift m M) = globalNumer alg M xs := by
  induction xs with
  | nil => simp [globalNumer, alg.zero_mul]
  | cons x rest ih =>
    have iht := ih (fun e he => hbound e (List.mem_cons_of_mem x he))
    cases hxv : x.valid
    · simp only [globalNumer, hxv, Bool.false_eq_true, ↓reduceIte]
      exact iht
    · simp only [globalNumer, hxv, ↓reduceIte]
      rw [right_distrib, iht, weight_shift alg (hbound x List.mem_cons_self hxv) hmM x.value]

/-- Exact equivalence between entry-by-entry online softmax and tile-level `stepTile`. -/
theorem foldl_stepEntry_eq_stepTile {S R : Type} (alg : SoftmaxAlg S R)
    (st : State S R) (tile : List (Entry S R)) :
    tile.foldl (stepEntry alg) st = stepTile alg st tile := by
  induction tile generalizing st with
  | nil => simp [stepTile, maxValid?]
  | cons e rest ih =>
    simp only [List.foldl_cons, ih]
    cases hev : e.valid
    · simp only [stepEntry, hev, Bool.not_false, ↓reduceIte, stepTile, maxValid?]
      cases htail : maxValid? alg rest <;>
        simp only [globalDenom, globalNumer, hev, Bool.false_eq_true, ↓reduceIte]
    · cases hst : st with
      | empty =>
        simp only [stepEntry, hev, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        cases htail : maxValid? alg rest with
        | none =>
          have hall := no_valid_of_maxValid?_none alg rest htail
          simp only [stepTile, maxValid?, hev, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
            htail, globalDenom, globalNumer, globalDenom_of_all_invalid alg e.score rest hall,
            globalNumer_of_all_invalid alg e.score rest hall, alg.shift_self,
            add_zero, alg.one_mul]
        | some mt =>
          simp only [stepTile, maxValid?, hev, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
            htail, globalDenom, globalNumer, alg.one_mul,
            mul_one alg (alg.shift e.score (alg.max e.score mt)), alg.mul_comm e.value]
      | running m l o =>
        simp only [stepEntry, hev, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        cases htail : maxValid? alg rest with
        | none =>
          have hall := no_valid_of_maxValid?_none alg rest htail
          simp only [stepTile, maxValid?, hev, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
            htail, globalDenom, globalNumer,
            globalDenom_of_all_invalid alg (alg.max m e.score) rest hall,
            globalNumer_of_all_invalid alg (alg.max m e.score) rest hall,
            add_zero]
        | some mt =>
          simp only [stepTile, maxValid?, hev, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
            htail, globalDenom, globalNumer]
          have hassoc : alg.max (alg.max m e.score) mt = alg.max m (alg.max e.score mt) :=
            alg.max_assoc m e.score mt
          have h_m_m1 : alg.le m (alg.max m e.score) := alg.le_max_left m e.score
          have h_e_m1 : alg.le e.score (alg.max m e.score) := alg.le_max_right m e.score
          have h_m1_newM : alg.le (alg.max m e.score) (alg.max m (alg.max e.score mt)) := by
            rw [← hassoc]; exact alg.le_max_left (alg.max m e.score) mt
          rw [hassoc]
          congr 1
          · rw [right_distrib, alg.mul_assoc, alg.shift_mul h_m_m1 h_m1_newM,
              alg.shift_mul h_e_m1 h_m1_newM, alg.add_assoc]
          · rw [right_distrib, alg.mul_assoc, alg.shift_mul h_m_m1 h_m1_newM,
              weight_shift alg h_e_m1 h_m1_newM e.value, alg.add_assoc]

theorem stepTile_append {S R : Type} (alg : SoftmaxAlg S R)
    (st : State S R) (xs ys : List (Entry S R)) :
    stepTile alg st (xs ++ ys) = stepTile alg (stepTile alg st xs) ys := by
  rw [← foldl_stepEntry_eq_stepTile, List.foldl_append,
    foldl_stepEntry_eq_stepTile, foldl_stepEntry_eq_stepTile]

/-- Folding `stepTile` across any list of tiles equals folding `stepEntry` over `tiles.flatten`. -/
theorem tile_merging_eq_flatten {S R : Type} (alg : SoftmaxAlg S R)
    (st : State S R) (tiles : List (List (Entry S R))) :
    tiles.foldl (stepTile alg) st = (tiles.flatten).foldl (stepEntry alg) st := by
  induction tiles generalizing st with
  | nil => rfl
  | cons tile rest ih =>
    simp only [List.foldl_cons, List.flatten_cons, List.foldl_append,
      ih, foldl_stepEntry_eq_stepTile]

/-- Folding `stepTile` across `tiles` starting from `.empty` equals global two-pass
softmax at the exact global maximum `M` of `tiles.flatten`. -/
theorem tiles_eq_global_two_pass {S R : Type} (alg : SoftmaxAlg S R)
    (tiles : List (List (Entry S R))) {M : S}
    (hM : maxValid? alg tiles.flatten = some M) :
    tiles.foldl (stepTile alg) .empty =
      .running M (globalDenom alg M tiles.flatten) (globalNumer alg M tiles.flatten) := by
  rw [tile_merging_eq_flatten, foldl_stepEntry_eq_stepTile]
  simp only [stepTile, hM]

private theorem max_eq_of_le {S R : Type} (alg : SoftmaxAlg S R) {a b : S} (h : alg.le a b) :
    alg.max a b = b :=
  alg.le_antisymm (alg.max_lub h (alg.le_refl b)) (alg.le_max_right a b)

/-- The start of `flash_attn.wgsl`: a maximum `low` (`-3e38`) that no valid score is below, and zero
sums. It ends in the same state as the start without any key, so `low` never reaches the output. -/
theorem low_start_eq_global_two_pass {S R : Type} (alg : SoftmaxAlg S R)
    (tiles : List (List (Entry S R))) {low M : S}
    (hlow : ∀ e ∈ tiles.flatten, e.valid = true → alg.le low e.score)
    (hM : maxValid? alg tiles.flatten = some M) :
    tiles.foldl (stepTile alg) (.running low alg.zero alg.zero) =
      .running M (globalDenom alg M tiles.flatten) (globalNumer alg M tiles.flatten) := by
  obtain ⟨e, hmem, hv, hs⟩ := maxValid?_mem alg _ hM
  have hle : alg.le low M := hs ▸ hlow e hmem hv
  rw [tile_merging_eq_flatten, foldl_stepEntry_eq_stepTile]
  simp only [stepTile, hM, max_eq_of_le alg hle, alg.zero_mul, alg.zero_add]

/-- `n` as an element of the ring. -/
def count {S R : Type} (alg : SoftmaxAlg S R) : Nat → R
  | 0 => alg.zero
  | n + 1 => alg.add alg.one (count alg n)

/-- Thinned silence: a key whose score has `count_log = ln n` added, so that its weight is `n` times
that of `e`, gives the sums of `n` copies of `e`. Real silent positions are only nearly equal. -/
theorem counted_key_eq_copies {S R : Type} (alg : SoftmaxAlg S R) (M : S) (n : Nat)
    (e counted : Entry S R) (he : e.valid = true) (hc : counted.valid = true)
    (hvalue : counted.value = e.value)
    (hweight : alg.shift counted.score M = alg.mul (count alg n) (alg.shift e.score M)) :
    globalDenom alg M [counted] = globalDenom alg M (List.replicate n e) ∧
      globalNumer alg M [counted] = globalNumer alg M (List.replicate n e) := by
  have hdenom : ∀ n, globalDenom alg M (List.replicate n e) =
      alg.mul (count alg n) (alg.shift e.score M) := by
    intro n
    induction n with
    | zero => simp only [List.replicate_zero, globalDenom, count, alg.zero_mul]
    | succ n ih =>
      simp only [List.replicate_succ, globalDenom, he, ↓reduceIte, ih, count, right_distrib,
        alg.one_mul]
  have hnumer : ∀ n, globalNumer alg M (List.replicate n e) =
      alg.mul (alg.mul (count alg n) (alg.shift e.score M)) e.value := by
    intro n
    induction n with
    | zero => simp only [List.replicate_zero, globalNumer, count, alg.zero_mul]
    | succ n ih =>
      simp only [List.replicate_succ, globalNumer, he, ↓reduceIte, ih, count, right_distrib,
        alg.one_mul]
  constructor
  · simp only [globalDenom, hc, ↓reduceIte, add_zero, hweight, hdenom]
  · simp only [globalNumer, hc, ↓reduceIte, add_zero, hweight, hvalue, hnumer]

/-- Any two tile partitions with the same flattened entry sequence give the same state. -/
theorem partition_invariance {S R : Type} (alg : SoftmaxAlg S R)
    (st : State S R) (tiles₁ tiles₂ : List (List (Entry S R)))
    (hflat : tiles₁.flatten = tiles₂.flatten) :
    tiles₁.foldl (stepTile alg) st = tiles₂.foldl (stepTile alg) st := by
  rw [tile_merging_eq_flatten, tile_merging_eq_flatten, hflat]

/-- Tail-masking invariance: appending masked entries (`valid = false`, modeling `k >= T`)
leaves `maxValid?`, `globalDenom`, `globalNumer`, `stepTile`, and `foldl stepEntry` unchanged. -/
theorem tail_masking_maxValid {S R : Type} (alg : SoftmaxAlg S R)
    (tile pad : List (Entry S R)) (hpad : ∀ e ∈ pad, e.valid = false) :
    maxValid? alg (tile ++ pad) = maxValid? alg tile := by
  induction tile with
  | nil => exact maxValid?_none_of_all_invalid alg pad hpad
  | cons x rest ih =>
    cases hxv : x.valid
    · simp only [List.cons_append, maxValid?, hxv, Bool.not_false, ↓reduceIte, ih]
    · simp only [List.cons_append, maxValid?, hxv, Bool.not_true, Bool.false_eq_true, ↓reduceIte, ih]

theorem tail_masking_globalDenom {S R : Type} (alg : SoftmaxAlg S R) (M : S)
    (tile pad : List (Entry S R)) (hpad : ∀ e ∈ pad, e.valid = false) :
    globalDenom alg M (tile ++ pad) = globalDenom alg M tile := by
  rw [globalDenom_append, globalDenom_of_all_invalid alg M pad hpad, add_zero]

theorem tail_masking_globalNumer {S R : Type} (alg : SoftmaxAlg S R) (M : S)
    (tile pad : List (Entry S R)) (hpad : ∀ e ∈ pad, e.valid = false) :
    globalNumer alg M (tile ++ pad) = globalNumer alg M tile := by
  rw [globalNumer_append, globalNumer_of_all_invalid alg M pad hpad, add_zero]

theorem tail_masking_invariance {S R : Type} (alg : SoftmaxAlg S R)
    (st : State S R) (tile pad : List (Entry S R)) (hpad : ∀ e ∈ pad, e.valid = false) :
    stepTile alg st (tile ++ pad) = stepTile alg st tile ∧
      (tile ++ pad).foldl (stepEntry alg) st = tile.foldl (stepEntry alg) st := by
  have htile : stepTile alg st (tile ++ pad) = stepTile alg st tile := by
    simp only [stepTile, tail_masking_maxValid alg tile pad hpad,
      tail_masking_globalDenom alg _ tile pad hpad,
      tail_masking_globalNumer alg _ tile pad hpad]
  exact ⟨htile, by rw [foldl_stepEntry_eq_stepTile, htile, ← foldl_stepEntry_eq_stepTile]⟩

private theorem int_max_le_left (a b : Int) : a ≤ (if a ≤ b then b else a) := by
  split <;> omega

private theorem int_max_le_right (a b : Int) : b ≤ (if a ≤ b then b else a) := by
  split <;> omega

private theorem int_max_lub {a b c : Int} (hac : a ≤ c) (hbc : b ≤ c) :
    (if a ≤ b then b else a) ≤ c := by
  split <;> omega

private theorem int_max_comm (a b : Int) :
    (if a ≤ b then b else a) = (if b ≤ a then a else b) := by
  repeat' split <;> omega

private theorem int_max_assoc (a b c : Int) :
    (if (if a ≤ b then b else a) ≤ c then c else (if a ≤ b then b else a)) =
      (if a ≤ (if b ≤ c then c else b) then (if b ≤ c then c else b) else a) := by
  repeat' split <;> omega

private theorem int_max_eq_or (a b : Int) :
    (if a ≤ b then b else a) = a ∨ (if a ≤ b then b else a) = b := by
  split <;> omega

private theorem int_shift_mul {a b c : Int} (_ : a ≤ b) (_ : b ≤ c) :
    (1 : Int) * 1 = 1 := by
  decide

/-- Witness that `SoftmaxAlg` is consistent and inhabited on `(Int, Int)`. -/
noncomputable def trivialIntAlg : SoftmaxAlg Int Int where
  le a b := a ≤ b
  max a b := if a ≤ b then b else a
  le_refl _ := Int.le_refl _
  le_trans hab hbc := Int.le_trans hab hbc
  le_max_left := int_max_le_left
  le_max_right := int_max_le_right
  max_lub := int_max_lub
  le_antisymm := Int.le_antisymm
  max_comm := int_max_comm
  max_assoc := int_max_assoc
  max_eq_or := int_max_eq_or
  zero := 0
  one := 1
  add a b := a + b
  neg a := -a
  mul a b := a * b
  add_comm := Int.add_comm
  add_assoc := Int.add_assoc
  zero_add := Int.zero_add
  add_neg_cancel := Int.add_right_neg
  mul_comm := Int.mul_comm
  mul_assoc := Int.mul_assoc
  one_mul := Int.one_mul
  left_distrib := Int.mul_add
  zero_mul := Int.zero_mul
  shift _ _ := 1
  shift_self _ := rfl
  shift_mul := int_shift_mul

/-! ## Indexing, workgroup memory, and coverage of `flash_attn.wgsl` -/

/-- Queries of a workgroup, one for each invocation. -/
def QUERIES : Nat := 256
/-- Keys of a tile. -/
def KEYS : Nat := 32
/-- `vec4` of one head. -/
def QUADS : Nat := 16
/-- Width of one head. -/
def HD : Nat := 64
/-- `vec4` of `keys`, and of `values`. -/
def TILE_LEN4 : Nat := KEYS * QUADS

theorem tile_dims_exact : HD = 4 * QUADS ∧ TILE_LEN4 = 512 := by
  decide

/-- Both arrays together take exactly the 16 KiB that every WebGPU adapter gives. -/
theorem shared_memory_le_16kb : (TILE_LEN4 + TILE_LEN4) * 16 = 16384 ∧ 16384 ≤ 16 * 1024 := by
  decide

private theorem flat_offset_lt (row width col rows : Nat)
    (hr : row < rows) (hc : col < width) : row * width + col < rows * width := by
  have h1 : (row + 1) * width ≤ rows * width := Nat.mul_le_mul_right width (by omega)
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

/-- A lane past the last query reads the last one (`min(query, t - 1)`), and does not write. -/
theorem clamped_query_lt (T query : Nat) (hT : 0 < T) :
    min query (T - 1) < T ∧ (query < T → min query (T - 1) = query) := by
  omega

theorem qkv_stride_q_lt (T heads idx head quad : Nat)
    (hidx : idx < T) (hhead : head < heads) (hquad : quad < QUADS) :
    let d4 := heads * QUADS
    idx * (3 * d4) + head * QUADS + quad < T * (3 * d4) := by
  intro d4
  have h1 : head * QUADS + quad < d4 := flat_offset_lt head QUADS quad heads hhead hquad
  have h2 : head * QUADS + quad < 3 * d4 := by dsimp [d4, QUADS] at *; omega
  have h3 := flat_offset_lt idx (3 * d4) (head * QUADS + quad) T hidx h2
  omega

theorem qkv_stride_k_lt (T heads idx head quad : Nat)
    (hidx : idx < T) (hhead : head < heads) (hquad : quad < QUADS) :
    let d4 := heads * QUADS
    idx * (3 * d4) + d4 + head * QUADS + quad < T * (3 * d4) := by
  intro d4
  have h1 : head * QUADS + quad < d4 := flat_offset_lt head QUADS quad heads hhead hquad
  have h2 : d4 + head * QUADS + quad < 3 * d4 := by dsimp [d4, QUADS] at *; omega
  have h3 := flat_offset_lt idx (3 * d4) (d4 + head * QUADS + quad) T hidx h2
  omega

theorem qkv_stride_v_lt (T heads idx head quad : Nat)
    (hidx : idx < T) (hhead : head < heads) (hquad : quad < QUADS) :
    let d4 := heads * QUADS
    idx * (3 * d4) + 2 * d4 + head * QUADS + quad < T * (3 * d4) := by
  intro d4
  have h1 : head * QUADS + quad < d4 := flat_offset_lt head QUADS quad heads hhead hquad
  have h2 : 2 * d4 + head * QUADS + quad < 3 * d4 := by dsimp [d4, QUADS] at *; omega
  have h3 := flat_offset_lt idx (3 * d4) (2 * d4 + head * QUADS + quad) T hidx h2
  omega

theorem out_offset_lt (T heads query head quad : Nat)
    (hq : query < T) (hhead : head < heads) (hquad : quad < QUADS) :
    let d4 := heads * QUADS
    query * d4 + head * QUADS + quad < T * d4 := by
  intro d4
  have h1 : head * QUADS + quad < d4 := flat_offset_lt head QUADS quad heads hhead hquad
  have h2 := flat_offset_lt query d4 (head * QUADS + quad) T hq h1
  omega

/-- The load loop (`n = lane, lane + QUERIES, ..` below `KEYS * QUADS`): `n >> 4` is a key of the
tile, `n & 15` a `vec4` of the head, and place `n` is the one that `key * QUADS + quad` reads. -/
theorem tile_load_coords (n : Nat) (hn : n < TILE_LEN4) :
    n >>> 4 < KEYS ∧ n &&& 15 < QUADS ∧ (n >>> 4) * QUADS + (n &&& 15) = n := by
  have hand : n &&& 15 = n % 16 := Nat.and_two_pow_sub_one_eq_mod n 4
  rw [hand, Nat.shiftRight_eq_div_pow]
  dsimp [KEYS, QUADS, TILE_LEN4] at *; omega

/-- Every place of a tile is written by one lane, in one turn of its loop. -/
theorem tile_load_coverage (n : Nat) (hn : n < TILE_LEN4) :
    let lane := n % QUERIES
    let turn := n / QUERIES
    lane < QUERIES ∧ turn < 2 ∧ lane + turn * QUERIES = n := by
  dsimp [KEYS, QUADS, QUERIES, TILE_LEN4] at *; omega

/-- Two lanes never write the same place, so the load has no race. -/
theorem tile_load_disjoint (lane₁ lane₂ turn₁ turn₂ : Nat)
    (h₁ : lane₁ < QUERIES) (h₂ : lane₂ < QUERIES)
    (h : lane₁ + turn₁ * QUERIES = lane₂ + turn₂ * QUERIES) : lane₁ = lane₂ ∧ turn₁ = turn₂ := by
  dsimp [QUERIES] at *; omega

/-- Reads of `keys` and `values`, and of `score`, whose length is `KEYS`. -/
theorem tile_read_lt (T first j quad : Nat) (hj : j < min KEYS (T - first)) (hquad : quad < QUADS) :
    j * QUADS + quad < TILE_LEN4 ∧ j < KEYS ∧ first + j < T := by
  dsimp [KEYS, QUADS, TILE_LEN4] at *; omega

/-- Every key below `T` is in one tile, and the tile's `count` includes it. -/
theorem tile_coverage (T k : Nat) (hk : k < T) :
    let first := k / KEYS * KEYS
    let j := k % KEYS
    first < T ∧ j < min KEYS (T - first) ∧ first + j = k := by
  dsimp [KEYS]; omega

/-- Every query below `T` has one lane of one of the `ceil(T / QUERIES)` workgroups. -/
theorem query_coverage (T q : Nat) (hq : q < T) :
    let wid := q / QUERIES
    let lane := q % QUERIES
    wid < (T + (QUERIES - 1)) / QUERIES ∧ lane < QUERIES ∧ wid * QUERIES + lane = q := by
  dsimp [QUERIES]; omega

/-- A visited tile has a key, so its maximum is a score and not the start value. -/
theorem tile_not_empty (T first : Nat) (hf : first < T) : 0 < min KEYS (T - first) := by
  dsimp [KEYS]; omega

end Trit.FlashAttn
