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

/-- Online softmax state: `.empty` before any valid key is seen (modeling `k_tile == 0`
in `flash_attn.wgsl` without `-inf`), or `.running m l o` afterward. -/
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

/-- Tile-level update modeling one `k_tile` iteration of `flash_attn.wgsl`. -/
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

/-! ## Indexing, Shared-Memory, and Tile-Coverage Bounds for `flash_attn.wgsl` v2 -/

def BR : Nat := 16
def BC : Nat := 32
def HD : Nat := 64
def HD4 : Nat := 16
def STRIDE4 : Nat := 17
def WG : Nat := 64

def Q_TILE_LEN4 : Nat := BR * STRIDE4
def KV_TILE_LEN4 : Nat := BC * STRIDE4
def S_TILE_LEN : Nat := BR * BC
def RED_LEN : Nat := BR * 8

theorem tile_dims_exact :
    HD = 4 * HD4 ∧ Q_TILE_LEN4 = 272 ∧ KV_TILE_LEN4 = 544 ∧
      S_TILE_LEN = 512 ∧ RED_LEN = 128 := by
  decide

theorem shared_memory_lt_16kb :
    (Q_TILE_LEN4 * 4 + KV_TILE_LEN4 * 4 + S_TILE_LEN + RED_LEN + RED_LEN) * 4 = 16128 ∧
      16128 < 16384 := by
  decide

theorem thread_coord_bounds (lid : Nat) (hl : lid < WG) :
    let ty := lid / 8
    let tx := lid % 8
    let rA := ty * 2
    let rB := ty * 2 + 1
    let c0 := tx * 2
    let c1 := tx * 2 + 1
    ty < 8 ∧ tx < 8 ∧ ty * 8 + tx = lid ∧
      rA < BR ∧ rB < BR ∧ c0 < HD4 ∧ c1 < HD4 := by
  dsimp only [WG, BR, HD4] at *; omega

private theorem flat_offset_lt (row width col rows : Nat)
    (hr : row < rows) (hc : col < width) : row * width + col < rows * width := by
  have h1 : (row + 1) * width ≤ rows * width := Nat.mul_le_mul_right width (by omega)
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

theorem qkv_stride_q_lt (T heads idx head col4 : Nat)
    (hidx : idx < T) (hhead : head < heads) (hcol : col4 < HD4) :
    let d4 := heads * HD4
    idx * (3 * d4) + head * HD4 + col4 < T * (3 * d4) := by
  intro d4
  have h1 : head * HD4 + col4 < d4 := flat_offset_lt head HD4 col4 heads hhead hcol
  have h2 : head * HD4 + col4 < 3 * d4 := by dsimp [d4, HD4] at *; omega
  have h3 := flat_offset_lt idx (3 * d4) (head * HD4 + col4) T hidx h2
  omega

theorem qkv_stride_k_lt (T heads idx head col4 : Nat)
    (hidx : idx < T) (hhead : head < heads) (hcol : col4 < HD4) :
    let d4 := heads * HD4
    idx * (3 * d4) + d4 + head * HD4 + col4 < T * (3 * d4) := by
  intro d4
  have h1 : head * HD4 + col4 < d4 := flat_offset_lt head HD4 col4 heads hhead hcol
  have h2 : d4 + head * HD4 + col4 < 3 * d4 := by dsimp [d4, HD4] at *; omega
  have h3 := flat_offset_lt idx (3 * d4) (d4 + head * HD4 + col4) T hidx h2
  omega

theorem qkv_stride_v_lt (T heads idx head col4 : Nat)
    (hidx : idx < T) (hhead : head < heads) (hcol : col4 < HD4) :
    let d4 := heads * HD4
    idx * (3 * d4) + 2 * d4 + head * HD4 + col4 < T * (3 * d4) := by
  intro d4
  have h1 : head * HD4 + col4 < d4 := flat_offset_lt head HD4 col4 heads hhead hcol
  have h2 : 2 * d4 + head * HD4 + col4 < 3 * d4 := by dsimp [d4, HD4] at *; omega
  have h3 := flat_offset_lt idx (3 * d4) (2 * d4 + head * HD4 + col4) T hidx h2
  omega

theorem out_offset_lt (T heads q_row head col4 : Nat)
    (hq : q_row < T) (hhead : head < heads) (hcol : col4 < HD4) :
    let d4 := heads * HD4
    q_row * d4 + head * HD4 + col4 < T * d4 := by
  intro d4
  have h1 : head * HD4 + col4 < d4 := flat_offset_lt head HD4 col4 heads hhead hcol
  have h2 := flat_offset_lt q_row d4 (head * HD4 + col4) T hq h1
  omega

theorem q_tile_load_lt (ty rowOff tx colOff : Nat)
    (hty : ty < 8) (hro : rowOff < 2) (htx : tx < 8) (hco : colOff < 2) :
    (ty * 2 + rowOff) * STRIDE4 + (tx * 2 + colOff) < Q_TILE_LEN4 := by
  dsimp [BR, STRIDE4, Q_TILE_LEN4] at *; omega

theorem q_tile_read_lt (row k4 : Nat) (hr : row < BR) (hk : k4 < HD4) :
    row * STRIDE4 + k4 < Q_TILE_LEN4 := by
  dsimp [BR, HD4, STRIDE4, Q_TILE_LEN4] at *; omega

theorem kv_tile_load_lt (half ty rowOff tx colOff : Nat)
    (hh : half < 2) (hty : ty < 8) (hro : rowOff < 2) (htx : tx < 8) (hco : colOff < 2) :
    (half * 16 + ty * 2 + rowOff) * STRIDE4 + (tx * 2 + colOff) < KV_TILE_LEN4 := by
  dsimp [BC, STRIDE4, KV_TILE_LEN4] at *; omega

theorem kv_tile_k_read_lt (tx c k4 : Nat) (htx : tx < 8) (hc : c < 4) (hk : k4 < HD4) :
    (tx * 4 + c) * STRIDE4 + k4 < KV_TILE_LEN4 := by
  dsimp [BC, HD4, STRIDE4, KV_TILE_LEN4] at *; omega

theorem kv_tile_v_read_lt (j tx colOff : Nat)
    (hj : j < BC) (htx : tx < 8) (hco : colOff < 2) :
    j * STRIDE4 + (tx * 2 + colOff) < KV_TILE_LEN4 := by
  dsimp [BC, STRIDE4, KV_TILE_LEN4] at *; omega

theorem s_tile_lane_lt (row tx c : Nat) (hr : row < BR) (htx : tx < 8) (hc : c < 4) :
    row * BC + tx * 4 + c < S_TILE_LEN := by
  dsimp [BR, BC, S_TILE_LEN] at *; omega

theorem s_tile_read_lt (row j : Nat) (hr : row < BR) (hj : j < BC) :
    row * BC + j < S_TILE_LEN := by
  dsimp [BR, BC, S_TILE_LEN] at *; omega

theorem red_index_lt (row tx : Nat) (hr : row < BR) (htx : tx < 8) :
    row * 8 + tx < RED_LEN := by
  dsimp [BR, RED_LEN] at *; omega

theorem stride4_bank_properties :
    STRIDE4 % 8 = 1 ∧ Nat.gcd (STRIDE4 * 4) 32 = 4 := by
  decide

/-- Rows whose indices differ modulo 8 map to disjoint 4-bank (`mod 32`) groups at fixed `k4`. -/
theorem distinct_rows_mod8_distinct_banks (r1 r2 k4 e1 e2 : Nat)
    (hr : r1 % 8 ≠ r2 % 8) (he1 : e1 < 4) (he2 : e2 < 4) :
    ((r1 * STRIDE4 + k4) * 4 + e1) % 32 ≠ ((r2 * STRIDE4 + k4) * 4 + e2) % 32 := by
  dsimp [STRIDE4] at *; omega

/-- For a fixed `tx` and `k4`, the four consecutive key rows (`j_base + 0..3`) read by one lane
occupy distinct 4-bank (`mod 32`) groups; this proves per-lane disjointness across consecutive rows,
not zero bank conflicts across all simultaneous lanes of a warp. -/
theorem key_cols_distinct_banks (tx c1 c2 k4 e1 e2 : Nat)
    (hc1 : c1 < 4) (hc2 : c2 < 4) (hne : c1 ≠ c2) (he1 : e1 < 4) (he2 : e2 < 4) :
    (((tx * 4 + c1) * STRIDE4 + k4) * 4 + e1) % 32 ≠
      (((tx * 4 + c2) * STRIDE4 + k4) * 4 + e2) % 32 := by
  dsimp [STRIDE4] at *; omega

theorem tile_coverage (T k : Nat) (hk : k < T) :
    let tile := k / BC
    let j := k % BC
    tile < (T + 31) / 32 ∧ j < BC ∧ tile * BC + j = k := by
  dsimp [BC]; omega

theorem q_tile_coverage (T q : Nat) (hq : q < T) :
    let wid := q / BR
    let row := q % BR
    wid < (T + 15) / 16 ∧ row < BR ∧ wid * BR + row = q := by
  dsimp [BR]; omega

theorem tile_lane_decomposition (T tile j : Nat) (hj : j < BC) (hvalid : tile * BC + j < T) :
    let tx := j / 4
    let c := j % 4
    tx < 8 ∧ c < 4 ∧ tx * 4 + c = j ∧ tile * BC + tx * 4 + c < T := by
  dsimp [BC] at *; omega

theorem first_lane_always_valid (T k_tile : Nat) (hk : k_tile < T) :
    k_tile + 0 * 4 < T := by omega

end Trit.FlashAttn
