import Std

namespace Trit.GgmlQuants

private theorem bounded_succ {p : Nat → Prop} {n : Nat} (zero : p 0)
    (rest : ∀ i < n, p (i + 1)) : ∀ i < n + 1, p i := by
  intro i hi
  cases i with
  | zero => exact zero
  | succ j => exact rest j (by omega)

private theorem fin2_cases (h : Fin 2) : h = 0 ∨ h = 1 := by
  match h with
  | ⟨0, _⟩ => exact Or.inl rfl
  | ⟨1, _⟩ => exact Or.inr rfl

private theorem fin4_cases (q : Fin 4) : q = 0 ∨ q = 1 ∨ q = 2 ∨ q = 3 := by
  match q with
  | ⟨0, _⟩ => exact Or.inl rfl
  | ⟨1, _⟩ => exact Or.inr (Or.inl rfl)
  | ⟨2, _⟩ => exact Or.inr (Or.inr (Or.inl rfl))
  | ⟨3, _⟩ => exact Or.inr (Or.inr (Or.inr rfl))

local macro "byte_bits" : tactic => `(tactic|
  (apply BitVec.eq_of_getLsbD_eq
   iterate 8 (apply bounded_succ; · simp (config := { ground := true }))
   intro _ hi; omega))

private theorem bitvec8_toNat_le_of_high_clear (x mask : BitVec 8) (bound : Nat)
    (hmask : ∀ (v : BitVec 8), (v &&& mask).toNat ≤ bound)
    (h : x &&& mask = x) : x.toNat ≤ bound := by
  rw [← h]
  exact hmask x

/-! ## Q4_0 and Q4_1 nibble packing and bounds -/

def unpackLo (b : BitVec 8) : BitVec 8 := b &&& 0x0F#8
def unpackHi (b : BitVec 8) : BitVec 8 := b >>> 4

def packNibbles (lo hi : BitVec 8) : BitVec 8 :=
  (lo &&& 0x0F#8) ||| ((hi &&& 0x0F#8) <<< 4)

theorem unpackLo_lt_16 (b : BitVec 8) : (unpackLo b).toNat < 16 := by
  revert b; decide

theorem unpackHi_lt_16 (b : BitVec 8) : (unpackHi b).toNat < 16 := by
  revert b; decide

theorem q4_roundtrip_masked (lo hi : BitVec 8) :
    unpackLo (packNibbles lo hi) = lo &&& 0x0F#8 ∧
      unpackHi (packNibbles lo hi) = hi &&& 0x0F#8 := by
  unfold unpackLo unpackHi packNibbles
  constructor <;> byte_bits

private theorem bitvec8_mask0f_of_lt_16 (x : BitVec 8) (h : x.toNat < 16) :
    x &&& 0x0F#8 = x := by
  revert x h; decide

theorem q4_roundtrip (lo hi : BitVec 8) (hlo : lo.toNat < 16) (hhi : hi.toNat < 16) :
    unpackLo (packNibbles lo hi) = lo ∧ unpackHi (packNibbles lo hi) = hi := by
  have hm := q4_roundtrip_masked lo hi
  exact ⟨hm.1.trans (bitvec8_mask0f_of_lt_16 lo hlo),
         hm.2.trans (bitvec8_mask0f_of_lt_16 hi hhi)⟩

def q4_0Code (nibble : BitVec 8) : Int := (nibble.toNat : Int) - 8

theorem q4_0_bounds (b : BitVec 8) :
    -8 ≤ q4_0Code (unpackLo b) ∧ q4_0Code (unpackLo b) ≤ 7 ∧
      -8 ≤ q4_0Code (unpackHi b) ∧ q4_0Code (unpackHi b) ≤ 7 := by
  have hlo := unpackLo_lt_16 b
  have hhi := unpackHi_lt_16 b
  unfold q4_0Code
  omega

theorem q4_1_bounds (b : BitVec 8) :
    (unpackLo b).toNat ≤ 15 ∧ (unpackHi b).toNat ≤ 15 := by
  have hlo := unpackLo_lt_16 b
  have hhi := unpackHi_lt_16 b
  omega

/-! ## Q5_0 and Q5_1 fifth-bit extraction, disjointness, and roundtrip -/

def q5Xh0 (qh : BitVec 32) (j : Nat) : BitVec 8 :=
  (((qh >>> j) <<< 4) &&& 0x10#32).setWidth 8

def q5Xh1 (qh : BitVec 32) (j : Nat) : BitVec 8 :=
  ((qh >>> (j + 12)) &&& 0x10#32).setWidth 8

def q5HiByte (bit : Bool) : BitVec 8 :=
  if bit then 0x10#8 else 0#8

private theorem bitvec_mask10_bit (i : Fin 8) :
    (0x10#32 : BitVec 32).getLsbD i.val = decide (i.val = 4) := by
  revert i; decide

private theorem q5HiByte_getLsbD (b : Bool) (i : Fin 8) :
    (q5HiByte b).getLsbD i.val = (b && decide (i.val = 4)) := by
  revert b i; decide

private theorem trunc8_mask10_eq (w : BitVec 32) :
    (w &&& 0x10#32).setWidth 8 = q5HiByte (w.getLsbD 4) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  let fi : Fin 8 := ⟨i, hi⟩
  change ((w &&& 0x10#32).setWidth 8).getLsbD fi.val = (q5HiByte (w.getLsbD 4)).getLsbD fi.val
  rw [BitVec.getLsbD_setWidth, show decide (fi.val < 8) = true from decide_eq_true hi,
    Bool.true_and, BitVec.getLsbD_and, bitvec_mask10_bit fi, q5HiByte_getLsbD (w.getLsbD 4) fi]
  by_cases h4 : fi.val = 4
  · rw [h4]
  · simp [h4]

theorem q5_high_bits_eq (qh : BitVec 32) (j : Fin 16) :
    q5Xh0 qh j.val = q5HiByte (qh.getLsbD j.val) ∧
      q5Xh1 qh j.val = q5HiByte (qh.getLsbD (j.val + 16)) := by
  have hj := j.isLt
  have h0_bit : (((qh >>> j.val) <<< 4).getLsbD 4) = qh.getLsbD j.val := by
    simp [BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ushiftRight, show j.val < 32 by omega]
  have h1_bit : ((qh >>> (j.val + 12)).getLsbD 4) = qh.getLsbD (j.val + 16) := by
    have hsum : 4 + (j.val + 12) = j.val + 16 := by omega
    simp [BitVec.getLsbD_ushiftRight, hsum, show j.val + 16 < 32 by omega]
  constructor
  · unfold q5Xh0
    rw [trunc8_mask10_eq, h0_bit]
  · unfold q5Xh1
    rw [trunc8_mask10_eq, h1_bit]

def q5Unpack0 (qsj : BitVec 8) (qh : BitVec 32) (j : Fin 16) : BitVec 8 :=
  unpackLo qsj ||| q5Xh0 qh j.val

def q5Unpack1 (qsj : BitVec 8) (qh : BitVec 32) (j : Fin 16) : BitVec 8 :=
  unpackHi qsj ||| q5Xh1 qh j.val

private theorem q5_disjoint_lo (qsj : BitVec 8) (b : Bool) :
    unpackLo qsj &&& q5HiByte b = 0#8 := by
  cases b <;> unfold unpackLo q5HiByte <;> byte_bits

private theorem q5_disjoint_hi (qsj : BitVec 8) (b : Bool) :
    unpackHi qsj &&& q5HiByte b = 0#8 := by
  cases b <;> unfold unpackHi q5HiByte <;> byte_bits

theorem q5_disjoint (qsj : BitVec 8) (qh : BitVec 32) (j : Fin 16) :
    unpackLo qsj &&& q5Xh0 qh j.val = 0#8 ∧
      unpackHi qsj &&& q5Xh1 qh j.val = 0#8 := by
  have hbits := q5_high_bits_eq qh j
  rw [hbits.1, hbits.2]
  exact ⟨q5_disjoint_lo qsj _, q5_disjoint_hi qsj _⟩

private theorem q5_combine_bound (lo : BitVec 8) (b : Bool) (hlo : lo.toNat < 16) :
    (lo ||| q5HiByte b).toNat ≤ 31 := by
  revert lo b hlo; decide

theorem q5_1_bounds (qsj : BitVec 8) (qh : BitVec 32) (j : Fin 16) :
    (q5Unpack0 qsj qh j).toNat ≤ 31 ∧ (q5Unpack1 qsj qh j).toNat ≤ 31 := by
  have hbits := q5_high_bits_eq qh j
  have hlo := unpackLo_lt_16 qsj
  have hhi := unpackHi_lt_16 qsj
  unfold q5Unpack0 q5Unpack1
  rw [hbits.1, hbits.2]
  exact ⟨q5_combine_bound (unpackLo qsj) (qh.getLsbD j.val) hlo,
         q5_combine_bound (unpackHi qsj) (qh.getLsbD (j.val + 16)) hhi⟩

theorem q5_0_bounds (qsj : BitVec 8) (qh : BitVec 32) (j : Fin 16) :
    -16 ≤ ((q5Unpack0 qsj qh j).toNat : Int) - 16 ∧
      ((q5Unpack0 qsj qh j).toNat : Int) - 16 ≤ 15 ∧
      -16 ≤ ((q5Unpack1 qsj qh j).toNat : Int) - 16 ∧
      ((q5Unpack1 qsj qh j).toNat : Int) - 16 ≤ 15 := by
  have hb := q5_1_bounds qsj qh j
  omega

def packQ5QhStep (vals : Fin 32 → BitVec 5) (acc : BitVec 32) (i : Fin 32) : BitVec 32 :=
  acc ||| ((((vals i >>> 4) &&& 1#5).setWidth 32) <<< i.val)

private def foldQ5QhAux (vals : Fin 32 → BitVec 5) (acc : BitVec 32) :
    List (Fin 32) → BitVec 32
  | [] => acc
  | i :: rest => foldQ5QhAux vals (packQ5QhStep vals acc i) rest

def packQ5Qh (vals : Fin 32 → BitVec 5) : BitVec 32 :=
  foldQ5QhAux vals 0#32 (List.finRange 32)

def packQ5Qs (vals : Fin 32 → BitVec 5) (j : Fin 16) : BitVec 8 :=
  let lo := (vals ⟨j.val, by omega⟩ &&& 0x0F#5).setWidth 8
  let hi := (vals ⟨j.val + 16, by omega⟩ &&& 0x0F#5).setWidth 8
  packNibbles lo hi

private theorem bitvec5_hi_testbit (m : Nat) (h : (1#5).getLsbD m = true) : m = 0 := by
  match m with
  | 0 => rfl
  | 1 | 2 | 3 | 4 => simp_all
  | n + 5 =>
    have hlt : n + 5 < 5 := BitVec.lt_of_getLsbD h
    omega

private theorem getLsbD_q5_bit (v : BitVec 5) (m : Nat) :
    ((v >>> 4 &&& 1#5).setWidth 32).getLsbD m = (decide (m = 0) && v.getLsbD 4) := by
  by_cases hm : m = 0
  · subst hm
    simp [BitVec.getLsbD_setWidth, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
  · simp only [hm, decide_false, Bool.false_and]
    cases hres : ((v >>> 4 &&& 1#5).setWidth 32).getLsbD m with
    | false => rfl
    | true =>
      rw [BitVec.getLsbD_setWidth, Bool.and_eq_true, BitVec.getLsbD_and, Bool.and_eq_true] at hres
      exact absurd (bitvec5_hi_testbit m hres.2.2) hm

private theorem getLsbD_foldl_packQ5Qh (vals : Fin 32 → BitVec 5) (xs : List (Fin 32))
    (acc : BitVec 32) (k : Nat) (hk : k < 32) :
    (foldQ5QhAux vals acc xs).getLsbD k =
      (acc.getLsbD k || xs.any fun i => decide (i.val = k) && (vals i).getLsbD 4) := by
  induction xs generalizing acc with
  | nil => simp [foldQ5QhAux]
  | cons i rest ih =>
    simp only [foldQ5QhAux]
    rw [ih]
    have hstep : (packQ5QhStep vals acc i).getLsbD k =
        (acc.getLsbD k || (decide (i.val = k) && (vals i).getLsbD 4)) := by
      unfold packQ5QhStep
      rw [BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft]
      by_cases hklt : k < i.val
      · have hne : i.val ≠ k := by omega
        simp [hk, hklt, hne]
      · simp only [hk, hklt, decide_true, decide_false, Bool.not_false, Bool.true_and]
        rw [getLsbD_q5_bit]
        have hiff : decide (k - i.val = 0) = decide (i.val = k) := by
          by_cases heq : i.val = k <;> simp [heq] <;> omega
        rw [hiff]
    rw [hstep, List.any_cons, Bool.or_assoc]

private theorem any_eq_true_iff {α : Type} (p : α → Bool) :
    ∀ (xs : List α), xs.any p = true ↔ ∃ x ∈ xs, p x = true
  | [] => by simp
  | x :: xs => by simp [List.any_cons, any_eq_true_iff p xs]

private theorem mem_finRange32 (k : Fin 32) : k ∈ List.finRange 32 := by
  revert k; decide

private theorem packQ5Qh_getLsbD (vals : Fin 32 → BitVec 5) (k : Fin 32) :
    (packQ5Qh vals).getLsbD k.val = (vals k).getLsbD 4 := by
  unfold packQ5Qh
  rw [getLsbD_foldl_packQ5Qh _ _ _ _ k.isLt]
  simp only [BitVec.getLsbD_zero, Bool.false_or]
  rw [Bool.eq_iff_iff, any_eq_true_iff]
  constructor
  · rintro ⟨i, _, hi⟩
    rw [Bool.and_eq_true, decide_eq_true_eq] at hi
    have : i = k := Fin.ext hi.1
    subst this
    exact hi.2
  · intro hk4
    exact ⟨k, mem_finRange32 k, by simp [hk4]⟩

private theorem bitvec5_low4_lt_16 (v : BitVec 5) :
    ((v &&& 0x0F#5).setWidth 8).toNat < 16 := by
  revert v; decide

private theorem bitvec5_reconstruct (v : BitVec 5) :
    (v &&& 0x0F#5).setWidth 8 ||| q5HiByte (v.getLsbD 4) = v.setWidth 8 := by
  revert v; decide

theorem q5_roundtrip (vals : Fin 32 → BitVec 5) (j : Fin 16) :
    q5Unpack0 (packQ5Qs vals j) (packQ5Qh vals) j =
        (vals ⟨j.val, by omega⟩).setWidth 8 ∧
      q5Unpack1 (packQ5Qs vals j) (packQ5Qh vals) j =
        (vals ⟨j.val + 16, by omega⟩).setWidth 8 := by
  have hbits := q5_high_bits_eq (packQ5Qh vals) j
  let v0 := vals ⟨j.val, by omega⟩
  let v1 := vals ⟨j.val + 16, by omega⟩
  have hq4 := q4_roundtrip ((v0 &&& 0x0F#5).setWidth 8) ((v1 &&& 0x0F#5).setWidth 8)
    (bitvec5_low4_lt_16 v0) (bitvec5_low4_lt_16 v1)
  have hb0 := packQ5Qh_getLsbD vals ⟨j.val, by omega⟩
  have hb1 := packQ5Qh_getLsbD vals ⟨j.val + 16, by omega⟩
  unfold q5Unpack0 q5Unpack1 packQ5Qs
  change unpackLo (packNibbles ((v0 &&& 0x0F#5).setWidth 8) ((v1 &&& 0x0F#5).setWidth 8)) |||
      q5Xh0 (packQ5Qh vals) j.val = v0.setWidth 8 ∧
    unpackHi (packNibbles ((v0 &&& 0x0F#5).setWidth 8) ((v1 &&& 0x0F#5).setWidth 8)) |||
      q5Xh1 (packQ5Qh vals) j.val = v1.setWidth 8
  rw [hq4.1, hq4.2, hbits.1, hbits.2, hb0, hb1]
  exact ⟨bitvec5_reconstruct v0, bitvec5_reconstruct v1⟩

/-! ## K-quant 6-bit scale and min packing (`scale_min_k4`) -/

def scaleMinK4 (j : Fin 8) (q : Fin 12 → BitVec 8) : BitVec 8 × BitVec 8 :=
  if h : j.val < 4 then
    (q ⟨j.val, by omega⟩ &&& 63#8, q ⟨j.val + 4, by omega⟩ &&& 63#8)
  else
    (
      (q ⟨j.val + 4, by omega⟩ &&& 0x0F#8) ||| ((q ⟨j.val - 4, by omega⟩ >>> 6) <<< 4),
      (q ⟨j.val + 4, by omega⟩ >>> 4) ||| ((q ⟨j.val, by omega⟩ >>> 6) <<< 4)
    )

private theorem k4_low6_bound (x : BitVec 8) : (x &&& 63#8).toNat ≤ 63 := by
  revert x; decide

private theorem k4_hi_combine_lo_bound (a b : BitVec 8) :
    ((a &&& 0x0F#8) ||| ((b >>> 6) <<< 4)).toNat ≤ 63 := by
  have hall : (((a &&& 0x0F#8) ||| ((b >>> 6) <<< 4)) &&& 63#8) =
      ((a &&& 0x0F#8) ||| ((b >>> 6) <<< 4)) := by
    byte_bits
  exact bitvec8_toNat_le_of_high_clear _ 63#8 63 k4_low6_bound hall

private theorem k4_hi_combine_hi_bound (a b : BitVec 8) :
    ((a >>> 4) ||| ((b >>> 6) <<< 4)).toNat ≤ 63 := by
  have hall : (((a >>> 4) ||| ((b >>> 6) <<< 4)) &&& 63#8) =
      ((a >>> 4) ||| ((b >>> 6) <<< 4)) := by
    byte_bits
  exact bitvec8_toNat_le_of_high_clear _ 63#8 63 k4_low6_bound hall

theorem scale_min_k4_bounds (j : Fin 8) (q : Fin 12 → BitVec 8) :
    (scaleMinK4 j q).1.toNat ≤ 63 ∧ (scaleMinK4 j q).2.toNat ≤ 63 := by
  unfold scaleMinK4
  split
  · exact ⟨k4_low6_bound _, k4_low6_bound _⟩
  · exact ⟨k4_hi_combine_lo_bound _ _, k4_hi_combine_hi_bound _ _⟩

def packScalesMinsK4 (sc mn : Fin 8 → BitVec 6) (k : Fin 12) : BitVec 8 :=
  if h1 : k.val < 4 then
    (sc ⟨k.val, by omega⟩).setWidth 8 ||| (((sc ⟨k.val + 4, by omega⟩ >>> 4).setWidth 8) <<< 6)
  else if h2 : k.val < 8 then
    (mn ⟨k.val - 4, by omega⟩).setWidth 8 ||| (((mn ⟨k.val, by omega⟩ >>> 4).setWidth 8) <<< 6)
  else
    let i := k.val - 8
    ((sc ⟨i + 4, by omega⟩ &&& 0x0F#6).setWidth 8) |||
      (((mn ⟨i + 4, by omega⟩ &&& 0x0F#6).setWidth 8) <<< 4)

private theorem k4_pack_lt4 (a b : BitVec 6) :
    (a.setWidth 8 ||| ((b >>> 4).setWidth 8 <<< 6)) &&& 63#8 = a.setWidth 8 := by
  byte_bits

private theorem k4_pack_ge4 (loPart hiPart aUnused : BitVec 6) :
    (((loPart &&& 0x0F#6).setWidth 8 ||| ((aUnused &&& 0x0F#6).setWidth 8 <<< 4)) &&& 0x0F#8) |||
      (((hiPart.setWidth 8 ||| ((loPart >>> 4).setWidth 8 <<< 6)) >>> 6) <<< 4) =
      loPart.setWidth 8 := by
  byte_bits

private theorem k4_pack_ge4_min (mnPart scLo scUnused : BitVec 6) :
    (((scUnused &&& 0x0F#6).setWidth 8 ||| ((mnPart &&& 0x0F#6).setWidth 8 <<< 4)) >>> 4) |||
      (((scLo.setWidth 8 ||| ((mnPart >>> 4).setWidth 8 <<< 6)) >>> 6) <<< 4) =
      mnPart.setWidth 8 := by
  byte_bits

theorem scale_min_k4_roundtrip (sc mn : Fin 8 → BitVec 6) (j : Fin 8) :
    (scaleMinK4 j (packScalesMinsK4 sc mn)).1 = (sc j).setWidth 8 ∧
      (scaleMinK4 j (packScalesMinsK4 sc mn)).2 = (mn j).setWidth 8 := by
  have hj := j.isLt
  unfold scaleMinK4 packScalesMinsK4
  split
  · next h =>
    have hfin : (⟨j.val, by omega⟩ : Fin 8) = j := Fin.ext rfl
    simp only [h, ↓reduceDIte, show ¬(j.val + 4 < 4) by omega, show j.val + 4 < 8 by omega,
      show j.val + 4 - 4 = j.val by omega, hfin]
    exact ⟨k4_pack_lt4 _ _, k4_pack_lt4 _ _⟩
  · next h =>
    have hidx : (⟨j.val - 4 + 4, by omega⟩ : Fin 8) = j := Fin.ext (by dsimp; omega)
    have hfin : (⟨j.val, by omega⟩ : Fin 8) = j := Fin.ext rfl
    simp only [show ¬(j.val + 4 < 4) by omega, ↓reduceDIte, show ¬(j.val + 4 < 8) by omega,
      show j.val - 4 < 4 by omega, show j.val - 4 + 4 = j.val by omega,
      show ¬(j.val < 4) by omega, show j.val < 8 by omega,
      show j.val + 4 - 8 = j.val - 4 by omega, hidx, hfin]
    exact ⟨k4_pack_ge4 (sc j) (sc ⟨j.val - 4, by omega⟩) (mn j),
           k4_pack_ge4_min (mn j) (mn ⟨j.val - 4, by omega⟩) (sc j)⟩

/-! ## Q5_K high-bit masks, partition, bounds, and indexing -/

def q5kU1 (b : Fin 4) : BitVec 8 := 1#8 <<< (2 * b.val)
def q5kU2 (b : Fin 4) : BitVec 8 := 2#8 <<< (2 * b.val)

def q5kMask (b : Fin 4) (h : Fin 2) : BitVec 8 :=
  if h.val = 0 then q5kU1 b else q5kU2 b

def q5kShiftStep : Nat → BitVec 8 × BitVec 8 → BitVec 8 × BitVec 8
  | 0, p => p
  | n + 1, p => q5kShiftStep n (p.1 <<< 2, p.2 <<< 2)

theorem q5k_step_eq (b : Fin 4) :
    q5kShiftStep b.val (1#8, 2#8) = (q5kU1 b, q5kU2 b) := by
  revert b; decide

theorem q5k_mask_disjoint (b₁ b₂ : Fin 4) (h₁ h₂ : Fin 2)
    (hne : (b₁, h₁) ≠ (b₂, h₂)) :
    q5kMask b₁ h₁ &&& q5kMask b₂ h₂ = 0#8 := by
  revert b₁ b₂ h₁ h₂ hne; decide

theorem q5k_mask_partition :
    (q5kU1 0 ||| q5kU2 0 ||| q5kU1 1 ||| q5kU2 1 |||
      q5kU1 2 ||| q5kU2 2 ||| q5kU1 3 ||| q5kU2 3) = 0xFF#8 := by
  decide

def q5kVal (ql qh : BitVec 8) (mask : BitVec 8) (hiHalf : Bool) : Nat :=
  (if hiHalf then (unpackHi ql).toNat else (unpackLo ql).toNat) +
    (if qh &&& mask ≠ 0#8 then 16 else 0)

theorem q5_k_bounds (ql qh mask : BitVec 8) (hiHalf : Bool) :
    q5kVal ql qh mask hiHalf ≤ 31 := by
  unfold q5kVal
  have hlo := unpackLo_lt_16 ql
  have hhi := unpackHi_lt_16 ql
  cases hiHalf <;> by_cases hm : qh &&& mask ≠ 0#8 <;> simp [hm] <;> omega

private theorem q5k_lo_16 (ql : BitVec 8) :
    (unpackLo ql).toNat + 16 = (unpackLo ql ||| 16#8).toNat := by
  revert ql; decide

private theorem q5k_hi_16 (ql : BitVec 8) :
    (unpackHi ql).toNat + 16 = (unpackHi ql ||| 16#8).toNat := by
  revert ql; decide

theorem q5k_val_eq_or (ql qh mask : BitVec 8) (hiHalf : Bool) :
    q5kVal ql qh mask hiHalf =
      ((if hiHalf then unpackHi ql else unpackLo ql) |||
        (if qh &&& mask ≠ 0#8 then 16#8 else 0#8)).toNat := by
  unfold q5kVal
  by_cases hm : qh &&& mask ≠ 0#8
  · cases hiHalf <;> simp only [if_pos hm]
    · exact q5k_lo_16 ql
    · exact q5k_hi_16 ql
  · cases hiHalf <;> simp [hm]

def packQ5kQhStep (vals : Fin 4 → Fin 2 → BitVec 5) (acc : BitVec 8)
    (pair : Fin 4 × Fin 2) : BitVec 8 :=
  let (b, h) := pair
  acc ||| (if (vals b h).getLsbD 4 then q5kMask b h else 0#8)

def packQ5kQh (vals : Fin 4 → Fin 2 → BitVec 5) : BitVec 8 :=
  let a0 := packQ5kQhStep vals 0#8 (0, 0)
  let a1 := packQ5kQhStep vals a0 (0, 1)
  let a2 := packQ5kQhStep vals a1 (1, 0)
  let a3 := packQ5kQhStep vals a2 (1, 1)
  let a4 := packQ5kQhStep vals a3 (2, 0)
  let a5 := packQ5kQhStep vals a4 (2, 1)
  let a6 := packQ5kQhStep vals a5 (3, 0)
  packQ5kQhStep vals a6 (3, 1)

def packQ5kQl (vals : Fin 4 → Fin 2 → BitVec 5) (b : Fin 4) : BitVec 8 :=
  packNibbles ((vals b 0 &&& 0x0F#5).setWidth 8) ((vals b 1 &&& 0x0F#5).setWidth 8)

private theorem getLsbD_q5kMask (b : Fin 4) (h : Fin 2) (k : Fin 8) :
    (q5kMask b h).getLsbD k.val = decide (k.val = 2 * b.val + h.val) := by
  revert b h k; decide

private theorem bitvec8_and_q5kMask_iff (x : BitVec 8) (b : Fin 4) (h : Fin 2) :
    (x &&& q5kMask b h ≠ 0#8) ↔ x.getLsbD (2 * b.val + h.val) = true := by
  let idx : Fin 8 := ⟨2 * b.val + h.val, by have := b.isLt; have := h.isLt; omega⟩
  have hbit : (q5kMask b h).getLsbD idx.val = true := by
    rw [getLsbD_q5kMask b h idx]
    simp [idx]
  constructor
  · intro hneq
    cases hx : x.getLsbD (2 * b.val + h.val) with
    | true => rfl
    | false =>
      exfalso
      apply hneq
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      let fi : Fin 8 := ⟨i, hi⟩
      change (x &&& q5kMask b h).getLsbD fi.val = (0#8).getLsbD fi.val
      rw [BitVec.getLsbD_and, getLsbD_q5kMask b h fi, BitVec.getLsbD_zero]
      by_cases heq : i = 2 * b.val + h.val
      · dsimp only [fi]
        rw [heq, hx]
        simp
      · dsimp only [fi]
        simp [heq]
  · intro hxzero heq
    have h1 := congrArg (fun v : BitVec 8 => v.getLsbD idx.val) heq
    change (x &&& q5kMask b h).getLsbD (2 * b.val + h.val) = (0#8).getLsbD idx.val at h1
    rw [BitVec.getLsbD_and, hbit, hxzero, BitVec.getLsbD_zero] at h1
    exact Bool.noConfusion h1

private theorem q5k_getLsbD_ite_zero (c : Bool) (m : BitVec 8) (k : Nat) :
    (if c then m else 0#8).getLsbD k = (c && m.getLsbD k) := by
  cases c <;> simp

private theorem q5k_pack_step_getLsbD (vals : Fin 4 → Fin 2 → BitVec 5)
    (acc : BitVec 8) (p : Fin 4 × Fin 2) (k : Fin 8) :
    (packQ5kQhStep vals acc p).getLsbD k.val =
      (acc.getLsbD k.val || (decide (k.val = 2 * p.1.val + p.2.val) && (vals p.1 p.2).getLsbD 4)) := by
  unfold packQ5kQhStep
  rw [BitVec.getLsbD_or, q5k_getLsbD_ite_zero, getLsbD_q5kMask, Bool.and_comm]

private theorem fin4_vals :
    (0 : Fin 4).val = 0 ∧ (1 : Fin 4).val = 1 ∧ (2 : Fin 4).val = 2 ∧ (3 : Fin 4).val = 3 :=
  ⟨rfl, rfl, rfl, rfl⟩

private theorem fin2_vals :
    (0 : Fin 2).val = 0 ∧ (1 : Fin 2).val = 1 :=
  ⟨rfl, rfl⟩

private theorem packQ5kQh_getLsbD (vals : Fin 4 → Fin 2 → BitVec 5) (b : Fin 4) (h : Fin 2) :
    (packQ5kQh vals).getLsbD (2 * b.val + h.val) = (vals b h).getLsbD 4 := by
  let idx : Fin 8 := ⟨2 * b.val + h.val, by have := b.isLt; have := h.isLt; omega⟩
  change (packQ5kQh vals).getLsbD idx.val = (vals b h).getLsbD 4
  unfold packQ5kQh
  dsimp only
  iterate 8 rw [q5k_pack_step_getLsbD]
  rw [BitVec.getLsbD_zero]
  rcases fin4_cases b with rfl | rfl | rfl | rfl <;>
    rcases fin2_cases h with rfl | rfl <;>
    simp [idx, fin4_vals, fin2_vals]

private theorem q5k_fold_mask_and (vals : Fin 4 → Fin 2 → BitVec 5) (b : Fin 4) (h : Fin 2) :
    ((packQ5kQh vals &&& q5kMask b h) ≠ 0#8) ↔ (vals b h).getLsbD 4 = true := by
  rw [bitvec8_and_q5kMask_iff, packQ5kQh_getLsbD]

private theorem bitvec5_toNat_eq_low4_plus_16 (v : BitVec 5) :
    ((v &&& 0x0F#5).setWidth 8).toNat + (if v.getLsbD 4 then 16 else 0) = v.toNat := by
  revert v; decide

theorem q5_k_roundtrip (vals : Fin 4 → Fin 2 → BitVec 5) (b : Fin 4) (h : Fin 2) :
    q5kVal (packQ5kQl vals b) (packQ5kQh vals) (q5kMask b h) (h.val = 1) = (vals b h).toNat := by
  have hq4 := q4_roundtrip ((vals b 0 &&& 0x0F#5).setWidth 8)
    ((vals b 1 &&& 0x0F#5).setWidth 8)
    (bitvec5_low4_lt_16 (vals b 0)) (bitvec5_low4_lt_16 (vals b 1))
  have hm := q5k_fold_mask_and vals b h
  unfold q5kVal packQ5kQl
  rcases fin2_cases h with rfl | rfl
  · simp only [Fin.val_zero, decide_false, Bool.false_eq_true, ↓reduceIte]
    rw [hq4.1]
    simp only [hm]
    exact bitvec5_toNat_eq_low4_plus_16 (vals b 0)
  · simp only [Fin.val_one, decide_true, ↓reduceIte]
    rw [hq4.2]
    simp only [hm]
    exact bitvec5_toNat_eq_low4_plus_16 (vals b 1)

def q5kOutIdx (b : Fin 4) (h : Fin 2) (l : Fin 32) : Nat :=
  b.val * 64 + h.val * 32 + l.val

theorem q5_k_index_lt (b : Fin 4) (h : Fin 2) (l : Fin 32) :
    q5kOutIdx b h l < 256 := by
  have hb := b.isLt; have hh := h.isLt; have hl := l.isLt
  unfold q5kOutIdx; omega

theorem q5_k_index_inj (b₁ b₂ : Fin 4) (h₁ h₂ : Fin 2) (l₁ l₂ : Fin 32)
    (heq : q5kOutIdx b₁ h₁ l₁ = q5kOutIdx b₂ h₂ l₂) :
    b₁ = b₂ ∧ h₁ = h₂ ∧ l₁ = l₂ := by
  have hb₁ := b₁.isLt; have hb₂ := b₂.isLt
  have hh₁ := h₁.isLt; have hh₂ := h₂.isLt
  have hl₁ := l₁.isLt; have hl₂ := l₂.isLt
  unfold q5kOutIdx at heq
  exact ⟨Fin.ext (by omega), Fin.ext (by omega), Fin.ext (by omega)⟩

/-! ## Q6_K 6-bit unpacking, signed range safety, roundtrip, and bijections -/

def q6kRaw (qlByte qhByte : BitVec 8) (quad : Fin 4) : BitVec 8 :=
  let lo := if quad.val < 2 then qlByte &&& 0x0F#8 else qlByte >>> 4
  let hi := ((qhByte >>> (2 * quad.val)) &&& 3#8) <<< 4
  lo ||| hi

private theorem q6kRaw_mask63_low_nib (ql h : BitVec 8) :
    ((ql &&& 0x0F#8) ||| ((h &&& 3#8) <<< 4)) &&& 63#8 =
      ((ql &&& 0x0F#8) ||| ((h &&& 3#8) <<< 4)) := by
  byte_bits

private theorem q6kRaw_mask63_hi_nib (ql h : BitVec 8) :
    ((ql >>> 4) ||| ((h &&& 3#8) <<< 4)) &&& 63#8 =
      ((ql >>> 4) ||| ((h &&& 3#8) <<< 4)) := by
  byte_bits

private theorem q6kRaw_mask63 (qlByte qhByte : BitVec 8) (quad : Fin 4) :
    q6kRaw qlByte qhByte quad &&& 63#8 = q6kRaw qlByte qhByte quad := by
  unfold q6kRaw
  split
  · exact q6kRaw_mask63_low_nib qlByte (qhByte >>> (2 * quad.val))
  · exact q6kRaw_mask63_hi_nib qlByte (qhByte >>> (2 * quad.val))

theorem q6kRaw_le_63 (qlByte qhByte : BitVec 8) (quad : Fin 4) :
    (q6kRaw qlByte qhByte quad).toNat ≤ 63 :=
  bitvec8_toNat_le_of_high_clear _ 63#8 63 k4_low6_bound (q6kRaw_mask63 qlByte qhByte quad)

private theorem bitvec8_toInt_eq_toNat_of_mask63 (x : BitVec 8) (h : x &&& 63#8 = x) :
    x.toInt = (x.toNat : Int) := by
  revert x h; decide

/-- `raw <= 63 < 128`, so Rust's `raw as i8` never wraps negative. -/
theorem q6kRaw_toInt_eq_toNat (qlByte qhByte : BitVec 8) (quad : Fin 4) :
    (q6kRaw qlByte qhByte quad).toInt = ((q6kRaw qlByte qhByte quad).toNat : Int) :=
  bitvec8_toInt_eq_toNat_of_mask63 _ (q6kRaw_mask63 qlByte qhByte quad)

def q6kCode (qlByte qhByte : BitVec 8) (quad : Fin 4) : Int :=
  (q6kRaw qlByte qhByte quad).toInt - 32

theorem q6_k_bounds (qlByte qhByte : BitVec 8) (quad : Fin 4) :
    -32 ≤ q6kCode qlByte qhByte quad ∧ q6kCode qlByte qhByte quad ≤ 31 := by
  have hle := q6kRaw_le_63 qlByte qhByte quad
  have heq := q6kRaw_toInt_eq_toNat qlByte qhByte quad
  unfold q6kCode
  omega

def packQ6kQlA (v : Fin 4 → BitVec 6) : BitVec 8 :=
  packNibbles ((v 0 &&& 0x0F#6).setWidth 8) ((v 2 &&& 0x0F#6).setWidth 8)

def packQ6kQlB (v : Fin 4 → BitVec 6) : BitVec 8 :=
  packNibbles ((v 1 &&& 0x0F#6).setWidth 8) ((v 3 &&& 0x0F#6).setWidth 8)

def packQ6kQh (v : Fin 4 → BitVec 6) : BitVec 8 :=
  ((v 0 >>> 4).setWidth 8) |||
    (((v 1 >>> 4).setWidth 8) <<< 2) |||
    (((v 2 >>> 4).setWidth 8) <<< 4) |||
    (((v 3 >>> 4).setWidth 8) <<< 6)

private theorem q6k_hi2_eq (c : BitVec 6) :
    (c >>> 4).setWidth 8 = ((c >>> 4).setWidth 2).setWidth 8 := by
  revert c; decide

private theorem q6k_slot_0 (s0 s1 s2 s3 : BitVec 2) :
    ((((s0.setWidth 8 ||| (s1.setWidth 8 <<< 2) |||
        (s2.setWidth 8 <<< 4) ||| (s3.setWidth 8 <<< 6)) >>> 0) &&& 3#8) <<< 4) =
      (s0.setWidth 8 <<< 4) := by
  revert s0 s1 s2 s3; decide

private theorem q6k_slot_1 (s0 s1 s2 s3 : BitVec 2) :
    ((((s0.setWidth 8 ||| (s1.setWidth 8 <<< 2) |||
        (s2.setWidth 8 <<< 4) ||| (s3.setWidth 8 <<< 6)) >>> 2) &&& 3#8) <<< 4) =
      (s1.setWidth 8 <<< 4) := by
  revert s0 s1 s2 s3; decide

private theorem q6k_slot_2 (s0 s1 s2 s3 : BitVec 2) :
    ((((s0.setWidth 8 ||| (s1.setWidth 8 <<< 2) |||
        (s2.setWidth 8 <<< 4) ||| (s3.setWidth 8 <<< 6)) >>> 4) &&& 3#8) <<< 4) =
      (s2.setWidth 8 <<< 4) := by
  revert s0 s1 s2 s3; decide

private theorem q6k_slot_3 (s0 s1 s2 s3 : BitVec 2) :
    ((((s0.setWidth 8 ||| (s1.setWidth 8 <<< 2) |||
        (s2.setWidth 8 <<< 4) ||| (s3.setWidth 8 <<< 6)) >>> 6) &&& 3#8) <<< 4) =
      (s3.setWidth 8 <<< 4) := by
  revert s0 s1 s2 s3; decide

private theorem q6k_reconstruct_bitvec6 (c : BitVec 6) :
    ((c &&& 0x0F#6).setWidth 8) ||| (((c >>> 4).setWidth 2).setWidth 8 <<< 4) =
      c.setWidth 8 := by
  revert c; decide

private theorem q6k_low4_lt_16 (c : BitVec 6) :
    ((c &&& 0x0F#6).setWidth 8).toNat < 16 := by
  revert c; decide

private theorem q6k_pack4_slots (v : Fin 4 → BitVec 6) :
    q6kRaw (packQ6kQlA v) (packQ6kQh v) 0 = (v 0).setWidth 8 ∧
      q6kRaw (packQ6kQlB v) (packQ6kQh v) 1 = (v 1).setWidth 8 ∧
      q6kRaw (packQ6kQlA v) (packQ6kQh v) 2 = (v 2).setWidth 8 ∧
      q6kRaw (packQ6kQlB v) (packQ6kQh v) 3 = (v 3).setWidth 8 := by
  have ha := q4_roundtrip ((v 0 &&& 0x0F#6).setWidth 8) ((v 2 &&& 0x0F#6).setWidth 8)
    (q6k_low4_lt_16 (v 0)) (q6k_low4_lt_16 (v 2))
  have hb := q4_roundtrip ((v 1 &&& 0x0F#6).setWidth 8) ((v 3 &&& 0x0F#6).setWidth 8)
    (q6k_low4_lt_16 (v 1)) (q6k_low4_lt_16 (v 3))
  let s0 := (v 0 >>> 4).setWidth 2
  let s1 := (v 1 >>> 4).setWidth 2
  let s2 := (v 2 >>> 4).setWidth 2
  let s3 := (v 3 >>> 4).setWidth 2
  have hqh : packQ6kQh v =
      s0.setWidth 8 ||| (s1.setWidth 8 <<< 2) |||
        (s2.setWidth 8 <<< 4) ||| (s3.setWidth 8 <<< 6) := by
    unfold packQ6kQh
    rw [q6k_hi2_eq (v 0), q6k_hi2_eq (v 1), q6k_hi2_eq (v 2), q6k_hi2_eq (v 3)]
  have hs0 := q6k_slot_0 s0 s1 s2 s3
  have hs1 := q6k_slot_1 s0 s1 s2 s3
  have hs2 := q6k_slot_2 s0 s1 s2 s3
  have hs3 := q6k_slot_3 s0 s1 s2 s3
  unfold q6kRaw packQ6kQlA packQ6kQlB
  rw [hqh]
  refine ⟨?_, ?_, ?_, ?_⟩
  · change unpackLo (packNibbles ((v 0 &&& 0x0F#6).setWidth 8) ((v 2 &&& 0x0F#6).setWidth 8)) |||
        ((((s0.setWidth 8 ||| (s1.setWidth 8 <<< 2) |||
            (s2.setWidth 8 <<< 4) ||| (s3.setWidth 8 <<< 6)) >>> 0) &&& 3#8) <<< 4) =
        (v 0).setWidth 8
    rw [ha.1, hs0]
    exact q6k_reconstruct_bitvec6 (v 0)
  · change unpackLo (packNibbles ((v 1 &&& 0x0F#6).setWidth 8) ((v 3 &&& 0x0F#6).setWidth 8)) |||
        ((((s0.setWidth 8 ||| (s1.setWidth 8 <<< 2) |||
            (s2.setWidth 8 <<< 4) ||| (s3.setWidth 8 <<< 6)) >>> 2) &&& 3#8) <<< 4) =
        (v 1).setWidth 8
    rw [hb.1, hs1]
    exact q6k_reconstruct_bitvec6 (v 1)
  · change unpackHi (packNibbles ((v 0 &&& 0x0F#6).setWidth 8) ((v 2 &&& 0x0F#6).setWidth 8)) |||
        ((((s0.setWidth 8 ||| (s1.setWidth 8 <<< 2) |||
            (s2.setWidth 8 <<< 4) ||| (s3.setWidth 8 <<< 6)) >>> 4) &&& 3#8) <<< 4) =
        (v 2).setWidth 8
    rw [ha.2, hs2]
    exact q6k_reconstruct_bitvec6 (v 2)
  · change unpackHi (packNibbles ((v 1 &&& 0x0F#6).setWidth 8) ((v 3 &&& 0x0F#6).setWidth 8)) |||
        ((((s0.setWidth 8 ||| (s1.setWidth 8 <<< 2) |||
            (s2.setWidth 8 <<< 4) ||| (s3.setWidth 8 <<< 6)) >>> 6) &&& 3#8) <<< 4) =
        (v 3).setWidth 8
    rw [hb.2, hs3]
    exact q6k_reconstruct_bitvec6 (v 3)

private theorem bitvec6_setWidth8_toNat (x : BitVec 6) :
    (x.setWidth 8).toNat = x.toNat := by
  have hx : x.toNat < 256 := Nat.lt_trans x.isLt (by decide)
  simp [BitVec.toNat_setWidth, Nat.mod_eq_of_lt hx]

theorem q6_k_roundtrip (v : Fin 4 → BitVec 6) :
    q6kCode (packQ6kQlA v) (packQ6kQh v) 0 = ((v 0).toNat : Int) - 32 ∧
      q6kCode (packQ6kQlB v) (packQ6kQh v) 1 = ((v 1).toNat : Int) - 32 ∧
      q6kCode (packQ6kQlA v) (packQ6kQh v) 2 = ((v 2).toNat : Int) - 32 ∧
      q6kCode (packQ6kQlB v) (packQ6kQh v) 3 = ((v 3).toNat : Int) - 32 := by
  have hraw := q6k_pack4_slots v
  have h0 := q6kRaw_toInt_eq_toNat (packQ6kQlA v) (packQ6kQh v) 0
  have h1 := q6kRaw_toInt_eq_toNat (packQ6kQlB v) (packQ6kQh v) 1
  have h2 := q6kRaw_toInt_eq_toNat (packQ6kQlA v) (packQ6kQh v) 2
  have h3 := q6kRaw_toInt_eq_toNat (packQ6kQlB v) (packQ6kQh v) 3
  unfold q6kCode
  rw [h0, h1, h2, h3, hraw.1, hraw.2.1, hraw.2.2.1, hraw.2.2.2,
    bitvec6_setWidth8_toNat, bitvec6_setWidth8_toNat,
    bitvec6_setWidth8_toNat, bitvec6_setWidth8_toNat]
  exact ⟨rfl, rfl, rfl, rfl⟩

def q6kOutIdx (half : Fin 2) (quad : Fin 4) (l : Fin 32) : Nat :=
  half.val * 128 + quad.val * 32 + l.val

theorem q6_k_index_lt (half : Fin 2) (quad : Fin 4) (l : Fin 32) :
    q6kOutIdx half quad l < 256 := by
  have hh := half.isLt; have hq := quad.isLt; have hl := l.isLt
  unfold q6kOutIdx; omega

theorem q6_k_index_inj (h₁ h₂ : Fin 2) (q₁ q₂ : Fin 4) (l₁ l₂ : Fin 32)
    (heq : q6kOutIdx h₁ q₁ l₁ = q6kOutIdx h₂ q₂ l₂) :
    h₁ = h₂ ∧ q₁ = q₂ ∧ l₁ = l₂ := by
  have hh₁ := h₁.isLt; have hh₂ := h₂.isLt
  have hq₁ := q₁.isLt; have hq₂ := q₂.isLt
  have hl₁ := l₁.isLt; have hl₂ := l₂.isLt
  unfold q6kOutIdx at heq
  exact ⟨Fin.ext (by omega), Fin.ext (by omega), Fin.ext (by omega)⟩

def q6kQlIdx (half : Fin 2) (quad : Fin 4) (l : Fin 32) : Nat :=
  half.val * 64 + l.val + if quad.val % 2 = 1 then 32 else 0

theorem q6_k_ql_lt (half : Fin 2) (quad : Fin 4) (l : Fin 32) :
    q6kQlIdx half quad l < 128 := by
  have hh := half.isLt; have hq := quad.isLt; have hl := l.isLt
  unfold q6kQlIdx
  split <;> omega

def q6kQhIdx (half : Fin 2) (l : Fin 32) : Nat :=
  half.val * 32 + l.val

theorem q6_k_qh_lt (half : Fin 2) (l : Fin 32) :
    q6kQhIdx half l < 64 := by
  have hh := half.isLt; have hl := l.isLt
  unfold q6kQhIdx; omega

def q6kScaleIdx (half : Fin 2) (quad : Fin 4) (l : Fin 32) : Nat :=
  half.val * 8 + l.val / 16 + 2 * quad.val

theorem q6_k_scale_index_lt (half : Fin 2) (quad : Fin 4) (l : Fin 32) :
    q6kScaleIdx half quad l < 16 := by
  have hh := half.isLt; have hq := quad.isLt; have hl := l.isLt
  unfold q6kScaleIdx; omega

/-! ## Block types, byte/value sizes, and layout bounds (`TYPES`, `expand`, `layout`) -/

inductive BlockType where
  | q4_0
  | q4_1
  | q5_0
  | q5_1
  | q4_k
  | q5_k
  | q6_k
  deriving DecidableEq, Repr

/-- `(values_per_block, bytes_per_block)` matching `TYPES` in `src/cpu/ggml_quants.rs`. -/
def blockSpec : BlockType → Nat × Nat
  | .q4_0 => (32, 18)
  | .q4_1 => (32, 20)
  | .q5_0 => (32, 22)
  | .q5_1 => (32, 24)
  | .q4_k => (256, 144)
  | .q5_k => (256, 176)
  | .q6_k => (256, 210)

theorem blockSpec_pos (bt : BlockType) :
    0 < (blockSpec bt).1 ∧ 0 < (blockSpec bt).2 := by
  cases bt <;> decide

theorem block_headers_fit :
    (2 + 16 = (blockSpec .q4_0).2) ∧
    (4 + 16 = (blockSpec .q4_1).2) ∧
    (2 + 4 + 16 = (blockSpec .q5_0).2) ∧
    (4 + 4 + 16 = (blockSpec .q5_1).2) ∧
    (4 + 12 + 128 = (blockSpec .q4_k).2) ∧
    (4 + 12 + 32 + 128 = (blockSpec .q5_k).2) ∧
    (128 + 64 + 16 + 2 = (blockSpec .q6_k).2) := by
  decide

private theorem chunk_offset_lt (blocks stride idx off : Nat)
    (hi : idx < blocks) (ho : off < stride) :
    idx * stride + off < blocks * stride := by
  have h1 : idx + 1 ≤ blocks := hi
  have h2 := Nat.mul_le_mul_right stride h1
  rw [Nat.add_mul, Nat.one_mul] at h2
  omega

theorem expand_block_bounds (bt : BlockType) (byteLen blockIdx byteOff elemOff : Nat)
    (hblock : blockIdx < byteLen / (blockSpec bt).2)
    (hbyte : byteOff < (blockSpec bt).2)
    (helem : elemOff < (blockSpec bt).1) :
    blockIdx * (blockSpec bt).2 + byteOff < byteLen ∧
      blockIdx * (blockSpec bt).1 + elemOff <
        (byteLen / (blockSpec bt).2) * (blockSpec bt).1 := by
  have hpos := (blockSpec_pos bt).2
  have hin : blockIdx * (blockSpec bt).2 + byteOff <
      (byteLen / (blockSpec bt).2) * (blockSpec bt).2 :=
    chunk_offset_lt (byteLen / (blockSpec bt).2) (blockSpec bt).2 blockIdx byteOff hblock hbyte
  have hdiv : (byteLen / (blockSpec bt).2) * (blockSpec bt).2 ≤ byteLen := by
    have := Nat.div_add_mod byteLen (blockSpec bt).2
    rw [Nat.mul_comm] at this
    omega
  have hout := chunk_offset_lt (byteLen / (blockSpec bt).2) (blockSpec bt).1 blockIdx elemOff hblock helem
  exact ⟨Nat.lt_of_lt_of_le hin hdiv, hout⟩

theorem layout_consistent (bt : BlockType) (count : Nat)
    (hmult : count % (blockSpec bt).1 = 0) :
    let values := (blockSpec bt).1
    let bytes := (blockSpec bt).2
    ((count / values) * bytes) / bytes * values = count := by
  have hpos := blockSpec_pos bt
  dsimp only
  rw [Nat.mul_div_cancel _ hpos.2]
  have hdiv := Nat.div_add_mod count (blockSpec bt).1
  rw [Nat.mul_comm, hmult, Nat.add_zero] at hdiv
  exact hdiv

/-! ## Deterministic integer block evaluators (unit/integer half-float headers) -/

private def bitvec8At (bytes : List UInt8) (idx : Nat) : BitVec 8 :=
  BitVec.ofNat 8 (bytes.getD idx 0).toNat

/-- Decodes exact integer IEEE-754 binary16 bit patterns (`0, ±1, ±2, ±3, ±4, ...`). -/
def decodeExactIntF16 (lo hi : UInt8) : Option Int :=
  let u := lo.toNat + 256 * hi.toNat
  if u = 0 then
    some 0
  else if u = 0x8000 then
    some 0
  else
    let sign := u / 32768
    let exp := (u / 1024) % 32
    let mant := u % 1024
    if 15 ≤ exp ∧ exp ≤ 25 then
      let shift := 25 - exp
      let step := 2 ^ shift
      if mant % step = 0 then
        let mag : Int := (((1024 + mant) / step : Nat) : Int)
        some (if sign = 1 then -mag else mag)
      else
        none
    else
      none

def halfAtInt (b : List UInt8) (atIdx : Nat) : Option Int :=
  decodeExactIntF16 (b.getD atIdx 0) (b.getD (atIdx + 1) 0)

def u32LeAt (b : List UInt8) (atIdx : Nat) : BitVec 32 :=
  let b0 := BitVec.ofNat 32 (b.getD atIdx 0).toNat
  let b1 := BitVec.ofNat 32 (b.getD (atIdx + 1) 0).toNat
  let b2 := BitVec.ofNat 32 (b.getD (atIdx + 2) 0).toNat
  let b3 := BitVec.ofNat 32 (b.getD (atIdx + 3) 0).toNat
  b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24)

private def collectListAux {α : Type} (n : Nat) (f : Nat → α) : Nat → List α
  | 0 => []
  | m + 1 => f (n - (m + 1)) :: collectListAux n f m

private def collectList {α : Type} (n : Nat) (f : Nat → α) : List α :=
  collectListAux n f n

def evalQ4_0Block (b : List UInt8) : Option (List Int) := do
  let d ← halfAtInt b 0
  let lo := collectList 16 fun j =>
    q4_0Code (unpackLo (bitvec8At b (2 + j))) * d
  let hi := collectList 16 fun j =>
    q4_0Code (unpackHi (bitvec8At b (2 + j))) * d
  pure (lo ++ hi)

def evalQ4_1Block (b : List UInt8) : Option (List Int) := do
  let d ← halfAtInt b 0
  let m ← halfAtInt b 2
  let lo := collectList 16 fun j =>
    ((unpackLo (bitvec8At b (4 + j))).toNat : Int) * d + m
  let hi := collectList 16 fun j =>
    ((unpackHi (bitvec8At b (4 + j))).toNat : Int) * d + m
  pure (lo ++ hi)

def evalQ5_0Block (b : List UInt8) : Option (List Int) := do
  let d ← halfAtInt b 0
  let qh := u32LeAt b 2
  let lo := collectList 16 fun j =>
    if h : j < 16 then
      (((q5Unpack0 (bitvec8At b (6 + j)) qh ⟨j, h⟩).toNat : Int) - 16) * d
    else 0
  let hi := collectList 16 fun j =>
    if h : j < 16 then
      (((q5Unpack1 (bitvec8At b (6 + j)) qh ⟨j, h⟩).toNat : Int) - 16) * d
    else 0
  pure (lo ++ hi)

def evalQ5_1Block (b : List UInt8) : Option (List Int) := do
  let d ← halfAtInt b 0
  let m ← halfAtInt b 2
  let qh := u32LeAt b 4
  let lo := collectList 16 fun j =>
    if h : j < 16 then
      ((q5Unpack0 (bitvec8At b (8 + j)) qh ⟨j, h⟩).toNat : Int) * d + m
    else 0
  let hi := collectList 16 fun j =>
    if h : j < 16 then
      ((q5Unpack1 (bitvec8At b (8 + j)) qh ⟨j, h⟩).toNat : Int) * d + m
    else 0
  pure (lo ++ hi)

private def evalQ4KChunk (b : List UInt8) (d minVal : Int) (qFn : Fin 12 → BitVec 8)
    (iter : Fin 4) : List Int :=
  let is0 : Fin 8 := ⟨2 * iter.val, by omega⟩
  let is1 : Fin 8 := ⟨2 * iter.val + 1, by omega⟩
  let p0 := scaleMinK4 is0 qFn
  let p1 := scaleMinK4 is1 qFn
  let d1 := d * (p0.1.toNat : Int)
  let m1 := minVal * (p0.2.toNat : Int)
  let d2 := d * (p1.1.toNat : Int)
  let m2 := minVal * (p1.2.toNat : Int)
  let qOff := 16 + iter.val * 32
  let ys0 := collectList 32 fun l =>
    d1 * ((unpackLo (bitvec8At b (qOff + l))).toNat : Int) - m1
  let ys1 := collectList 32 fun l =>
    d2 * ((unpackHi (bitvec8At b (qOff + l))).toNat : Int) - m2
  ys0 ++ ys1

def evalQ4_KBlock (b : List UInt8) : Option (List Int) := do
  let d ← halfAtInt b 0
  let minVal ← halfAtInt b 2
  let qFn : Fin 12 → BitVec 8 := fun k => bitvec8At b (4 + k.val)
  pure (evalQ4KChunk b d minVal qFn 0 ++ evalQ4KChunk b d minVal qFn 1 ++
    evalQ4KChunk b d minVal qFn 2 ++ evalQ4KChunk b d minVal qFn 3)

private def evalQ5KChunk (b : List UInt8) (d minVal : Int) (qFn : Fin 12 → BitVec 8)
    (iter : Fin 4) : List Int :=
  let is0 : Fin 8 := ⟨2 * iter.val, by omega⟩
  let is1 : Fin 8 := ⟨2 * iter.val + 1, by omega⟩
  let p0 := scaleMinK4 is0 qFn
  let p1 := scaleMinK4 is1 qFn
  let d1 := d * (p0.1.toNat : Int)
  let m1 := minVal * (p0.2.toNat : Int)
  let d2 := d * (p1.1.toNat : Int)
  let m2 := minVal * (p1.2.toNat : Int)
  let qlOff := 48 + iter.val * 32
  let u1 := q5kU1 iter
  let u2 := q5kU2 iter
  let ys0 := collectList 32 fun l =>
    d1 * (q5kVal (bitvec8At b (qlOff + l)) (bitvec8At b (16 + l)) u1 false : Int) - m1
  let ys1 := collectList 32 fun l =>
    d2 * (q5kVal (bitvec8At b (qlOff + l)) (bitvec8At b (16 + l)) u2 true : Int) - m2
  ys0 ++ ys1

def evalQ5_KBlock (b : List UInt8) : Option (List Int) := do
  let d ← halfAtInt b 0
  let minVal ← halfAtInt b 2
  let qFn : Fin 12 → BitVec 8 := fun k => bitvec8At b (4 + k.val)
  pure (evalQ5KChunk b d minVal qFn 0 ++ evalQ5KChunk b d minVal qFn 1 ++
    evalQ5KChunk b d minVal qFn 2 ++ evalQ5KChunk b d minVal qFn 3)

private def evalQ6KHalf (b : List UInt8) (d : Int) (half : Fin 2) : List Int :=
  let ys0 := collectList 32 fun l =>
    let sc := (bitvec8At b (192 + half.val * 8 + l / 16)).toInt
    let q := q6kCode (bitvec8At b (half.val * 64 + l)) (bitvec8At b (128 + half.val * 32 + l)) 0
    d * sc * q
  let ys1 := collectList 32 fun l =>
    let sc := (bitvec8At b (192 + half.val * 8 + l / 16 + 2)).toInt
    let q := q6kCode (bitvec8At b (half.val * 64 + l + 32)) (bitvec8At b (128 + half.val * 32 + l)) 1
    d * sc * q
  let ys2 := collectList 32 fun l =>
    let sc := (bitvec8At b (192 + half.val * 8 + l / 16 + 4)).toInt
    let q := q6kCode (bitvec8At b (half.val * 64 + l)) (bitvec8At b (128 + half.val * 32 + l)) 2
    d * sc * q
  let ys3 := collectList 32 fun l =>
    let sc := (bitvec8At b (192 + half.val * 8 + l / 16 + 6)).toInt
    let q := q6kCode (bitvec8At b (half.val * 64 + l + 32)) (bitvec8At b (128 + half.val * 32 + l)) 3
    d * sc * q
  ys0 ++ ys1 ++ ys2 ++ ys3

def evalQ6_KBlock (b : List UInt8) : Option (List Int) := do
  let d ← halfAtInt b 208
  pure (evalQ6KHalf b d 0 ++ evalQ6KHalf b d 1)

def evalBlock (bt : BlockType) (b : List UInt8) : Option (List Int) :=
  match bt with
  | .q4_0 => evalQ4_0Block b
  | .q4_1 => evalQ4_1Block b
  | .q5_0 => evalQ5_0Block b
  | .q5_1 => evalQ5_1Block b
  | .q4_k => evalQ4_KBlock b
  | .q5_k => evalQ5_KBlock b
  | .q6_k => evalQ6_KBlock b

end Trit.GgmlQuants
