import Std

namespace Trit.Ternary

def packByte (a b c d : Fin 3) : Nat := a.val + 4*b.val + 16*c.val + 64*d.val

theorem byte_implementation : ∀ a b c d : Fin 3,
    ((BitVec.ofNat 8 a.val ||| (BitVec.ofNat 8 b.val <<< 2) |||
      (BitVec.ofNat 8 c.val <<< 4) ||| (BitVec.ofNat 8 d.val <<< 6)).toNat) =
      packByte a b c d := by decide

def laneMask : BitVec 32 := 0x03030303
def packWord (a b c d : BitVec 32) := a ||| (b <<< 2) ||| (c <<< 4) ||| (d <<< 6)

def shiftHalves (w : BitVec 32) (s : Nat) :=
  ((w &&& 0xffff) >>> s) ||| (((w >>> 16) >>> s) <<< 16)

private theorem bounded_succ {p : Nat → Prop} {n : Nat} (zero : p 0)
    (rest : ∀ i < n, p (i+1)) : ∀ i < n+1, p i := by
  intro i hi; cases i with
  | zero => exact zero
  | succ j => exact rest j (by omega)

local macro "word_bits" : tactic => `(tactic|
  (apply BitVec.eq_of_getLsbD_eq
   iterate 32 (apply bounded_succ; · simp (config := { ground := true }) [shiftHalves, packWord, laneMask])
   intro i hi; omega))

theorem simd_unpack (w : BitVec 32) (s : Nat) (valid : s = 0 ∨ s = 2 ∨ s = 4 ∨ s = 6) :
    shiftHalves w s &&& laneMask = (w >>> s) &&& laneMask := by
  rcases valid with h | h | h | h <;> subst s <;> word_bits

theorem word_roundtrip (a b c d : BitVec 32) :
    let w := packWord (a &&& laneMask) (b &&& laneMask) (c &&& laneMask) (d &&& laneMask)
    w &&& laneMask = a &&& laneMask ∧ (w >>> 2) &&& laneMask = b &&& laneMask ∧
      (w >>> 4) &&& laneMask = c &&& laneMask ∧ (w >>> 6) &&& laneMask = d &&& laneMask := by
  dsimp only; repeat' apply And.intro
  all_goals word_bits

theorem pack_roundtrip (a b c d : Fin 3) :
    let byte := packByte a b c d
    byte < 256 ∧ byte % 4 = a.val ∧ byte / 4 % 4 = b.val ∧
      byte / 16 % 4 = c.val ∧ byte / 64 % 4 = d.val := by
  dsimp [packByte]; have := a.isLt; have := b.isLt; have := c.isLt; have := d.isLt
  omega

structure Term where
  code : Fin 3
  act : Int
  lo : -127 ≤ act
  hi : act ≤ 127

def raw (t : Term) : Int := (t.code.val : Int) * t.act
def signedTerm (t : Term) : Int := ((t.code.val : Int) - 1) * t.act

theorem correction (t : Term) : raw t - t.act = signedTerm t := by
  simp [raw, signedTerm, Int.sub_mul]

private theorem term_bounds (t : Term) : -254 ≤ raw t ∧ raw t ≤ 254 := by
  have cases : t.code.val = 0 ∨ t.code.val = 1 ∨ t.code.val = 2 := by have := t.code.isLt; omega
  have := t.lo; have := t.hi
  rcases cases with h | h | h <;> simp [raw, h] <;> omega

structure Quad where
  a : Term
  b : Term
  c : Term
  d : Term

def lowPair (q : Quad) := raw q.a + raw q.b
def highPair (q : Quad) := raw q.c + raw q.d
def activationSum (q : Quad) := q.a.act + q.b.act + q.c.act + q.d.act
def spec (q : Quad) := signedTerm q.a + signedTerm q.b + signedTerm q.c + signedTerm q.d

def tally (f : Quad → Int) : List Quad → Int
  | [] => 0
  | q :: rest => f q + tally f rest

theorem scalar_eq_simd (steps : List Quad) :
    tally lowPair steps + tally highPair steps - tally activationSum steps = tally spec steps := by
  induction steps with
  | nil => rfl
  | cons q rest ih =>
    simp only [tally]; unfold lowPair highPair activationSum spec at *
    have := correction q.a; have := correction q.b
    have := correction q.c; have := correction q.d; omega

private theorem pair_bounds (q : Quad) :
    (-508 ≤ lowPair q ∧ lowPair q ≤ 508) ∧ (-508 ≤ highPair q ∧ highPair q ≤ 508) := by
  have := term_bounds q.a; have := term_bounds q.b
  have := term_bounds q.c; have := term_bounds q.d; unfold lowPair highPair; omega

private theorem tally_bounds (f : Quad → Int) (h : ∀ q, -508 ≤ f q ∧ f q ≤ 508)
    (steps : List Quad) :
    -508 * (steps.length : Int) ≤ tally f steps ∧ tally f steps ≤ 508 * (steps.length : Int) := by
  induction steps with
  | nil => simp [tally]
  | cons q rest ih =>
    have := h q; simp only [List.length_cons, Int.natCast_succ, tally]; omega

theorem activation_sum_bounds (steps : List Quad) (h : steps.length ≤ 32) :
    -16256 ≤ tally activationSum steps ∧ tally activationSum steps ≤ 16256 := by
  have limits := tally_bounds activationSum (by
    intro q; unfold activationSum
    have := q.a.lo; have := q.b.lo; have := q.c.lo; have := q.d.lo
    have := q.a.hi; have := q.b.hi; have := q.c.hi; have := q.d.hi; omega) steps
  omega

theorem accumulator_bounds (steps : List Quad) (h : steps.length ≤ 32) :
    let low := tally lowPair steps
    let high := tally highPair steps;
    -16256 ≤ low ∧ low ≤ 16256 ∧ -16256 ≤ high ∧ high ≤ 16256 ∧
      -32512 ≤ low + high ∧ low + high ≤ 32512 ∧
      -16256 ≤ low + high - tally activationSum steps ∧
      low + high - tally activationSum steps ≤ 16256 := by
  have lo := tally_bounds lowPair (fun q => (pair_bounds q).1) steps
  have hi := tally_bounds highPair (fun q => (pair_bounds q).2) steps
  have signedBounds (t : Term) : -127 ≤ signedTerm t ∧ signedTerm t ≤ 127 := by
    have cases : t.code.val = 0 ∨ t.code.val = 1 ∨ t.code.val = 2 := by have := t.code.isLt; omega
    have := t.lo; have := t.hi
    rcases cases with h | h | h <;> simp [signedTerm, h] <;> omega
  have result := tally_bounds spec (by
    intro q; have := signedBounds q.a; have := signedBounds q.b
    have := signedBounds q.c; have := signedBounds q.d; unfold spec; omega) steps
  have := scalar_eq_simd steps; dsimp; omega

def lane16 (pair : Quad → Int) : List Quad → BitVec 16
  | [] => 0
  | q :: rest => BitVec.ofInt 16 (max (-32768) (min 32767 (pair q))) + lane16 pair rest

private theorem lane_eq (pair : Quad → Int) (bounds : ∀ q, -508 ≤ pair q ∧ pair q ≤ 508)
    (steps : List Quad) : lane16 pair steps = BitVec.ofInt 16 (tally pair steps) := by
  induction steps with
  | nil => rfl
  | cons q rest ih =>
    have := bounds q
    simp only [lane16, tally, ih, BitVec.ofInt_add, Int.min_eq_right (by omega : pair q ≤ 32767),
      Int.max_eq_right (by omega : -32768 ≤ pair q)]

def packedDot (steps : List Quad) : Int :=
  let widened := BitVec.ofInt 32 ((lane16 lowPair steps).toInt + (lane16 highPair steps).toInt)
  (BitVec.ofInt 32 (widened.toInt - tally activationSum steps)).toInt

theorem machine_eq_scalar (steps : List Quad) (size : steps.length ≤ 32) :
    packedDot steps = tally spec steps := by
  have lim := accumulator_bounds steps size; dsimp only at lim
  have small (x : Int) (lo : -16256 ≤ x) (hi : x ≤ 16256) : (BitVec.ofInt 16 x).toInt = x :=
    BitVec.toInt_ofInt_eq_self (by decide) (by change -32768 ≤ x; omega) (by change x < 32768; omega)
  have wide (x : Int) (lo : -32512 ≤ x) (hi : x ≤ 32512) : (BitVec.ofInt 32 x).toInt = x :=
    BitVec.toInt_ofInt_eq_self (by decide) (by change -2147483648 ≤ x; omega) (by change x < 2147483648; omega)
  dsimp only [packedDot]
  rw [lane_eq lowPair (fun q => (pair_bounds q).1), lane_eq highPair (fun q => (pair_bounds q).2),
    small _ (by omega) (by omega), small _ (by omega) (by omega),
    wide (tally lowPair steps + tally highPair steps) (by omega) (by omega),
    wide _ (by omega) (by omega), scalar_eq_simd]

def nearest (value step : Int) : Int :=
  let base := value / step
  let rem := value % step
  if 2 * rem > step ∨ (2 * rem = step ∧ base % 2 = 1) then base + 1 else base

theorem dequant_error (value step : Int) (positive : 0 < step) :
    let error := nearest value step * step - value;
    -step ≤ 2 * error ∧ 2 * error ≤ step := by
  have := Int.emod_nonneg value (by omega : step ≠ 0)
  have := Int.emod_lt_of_pos value positive
  have eqn := Int.ediv_add_emod value step
  rw [Int.mul_comm step (value / step)] at eqn
  dsimp [nearest]; split <;> (try simp only [Int.add_mul, Int.one_mul]) <;> omega

def quantize (value step : Int) := max (-127) (min 127 (nearest value step))

theorem code_bounds (value step : Int) : -127 ≤ quantize value step ∧ quantize value step ≤ 127 := by
  unfold quantize; omega

theorem clipped_error (x s : Int) (hs : 0 < s) (lo : -127 * s ≤ x) (hi : x ≤ 127 * s) :
    let err := quantize x s * s - x;
    -s ≤ 2 * err ∧ 2 * err ≤ s := by
  have h := dequant_error x s hs; dsimp only at h ⊢
  unfold quantize
  by_cases lower : nearest x s ≤ -127
  · rw [Int.min_eq_right (by omega), Int.max_eq_left lower]
    have := Int.mul_le_mul_of_nonneg_right lower (by omega : 0 ≤ s); omega
  · by_cases upper : 127 ≤ nearest x s
    · rw [Int.min_eq_left upper, Int.max_eq_right (by decide)]
      have := Int.mul_le_mul_of_nonneg_right upper (by omega : 0 ≤ s); omega
    · rw [Int.min_eq_right (by omega), Int.max_eq_right (by omega)]; exact h

theorem activation_load (groups group quad shift : Nat) (hg : group < groups)
    (hq : quad < 8) (hs : shift < 4) :
    (4 * (group * 8 + quad) + shift) * 4 + 3 < groups * 128 := by omega

theorem group_quant_error (s : Int) (hs : 0 < s) (xs : List (Fin 3 × Int))
    (inRange : ∀ pair ∈ xs, -127 * s ≤ pair.2 ∧ pair.2 ≤ 127 * s) :
    let err := (xs.map (fun (code, x) => ((code.val : Int) - 1) * (quantize x s * s - x))).sum;
    -(xs.length : Int) * s ≤ 2 * err ∧ 2 * err ≤ (xs.length : Int) * s := by
  induction xs with
  | nil => simp
  | cons pair rest ih =>
    obtain ⟨c, x⟩ := pair
    have bounds := inRange (c,x) (by simp)
    have term := clipped_error x s hs bounds.1 bounds.2
    have tail := ih (fun p hp => inRange p (by simp [hp]))
    have cases : c.val = 0 ∨ c.val = 1 ∨ c.val = 2 := by have := c.isLt; omega
    dsimp only at term tail ⊢
    rcases cases with h | h | h <;>
      simp [h, Int.add_mul, Int.neg_mul] at * <;> omega

theorem flat_index (rows width row col : Nat) (hr : row < rows) (hc : col < width) :
    row * width + col < rows * width := by
  have bound := Nat.mul_le_mul_right width (show row + 1 ≤ rows by omega)
  rw [Nat.add_mul, Nat.one_mul] at bound; omega

theorem packed_load (tiles blockTile : Nat) (valid : blockTile < tiles) :
    blockTile * 32 + 31 < tiles * 32 := by omega

theorem tie_even (value step : Int) (tie : 2 * (value % step) = step) :
    nearest value step % 2 = 0 := by
  dsimp [nearest]; split <;> omega

end Trit.Ternary
