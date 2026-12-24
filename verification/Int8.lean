import Std

namespace Trit.Int8

/-- Signed weight and activation input pair restricted to `[-127, 127]`, matching `Int8` / `Q8_0`
weight codes (`quantize_code`) and `Quantized` activations. -/
structure Pair where
  w : Int
  x : Int
  w_lo : -127 ≤ w
  w_hi : w ≤ 127
  x_lo : -127 ≤ x
  x_hi : x ≤ 127

def scalarTerm (p : Pair) : Int := p.w * p.x

def dotList (f : Pair → Int) : List Pair → Int
  | [] => 0
  | p :: rest => f p + dotList f rest

private theorem natAbs_le_of_bounds {a : Int} {n : Nat}
    (hlo : -(n : Int) ≤ a) (hhi : a ≤ (n : Int)) : a.natAbs ≤ n := by
  omega

private theorem bounds_of_natAbs_le {a : Int} {n : Nat} (h : a.natAbs ≤ n) :
    -(n : Int) ≤ a ∧ a ≤ (n : Int) := by
  omega

private theorem mul_bound (a b : Int) {na nb : Nat}
    (ha_lo : -(na : Int) ≤ a) (ha_hi : a ≤ (na : Int))
    (hb_lo : -(nb : Int) ≤ b) (hb_hi : b ≤ (nb : Int)) :
    -((na * nb : Nat) : Int) ≤ a * b ∧ a * b ≤ ((na * nb : Nat) : Int) := by
  have ha := natAbs_le_of_bounds ha_lo ha_hi
  have hb := natAbs_le_of_bounds hb_lo hb_hi
  have hab : (a * b).natAbs ≤ na * nb := by
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul ha hb
  exact bounds_of_natAbs_le hab

private theorem dotList_append (f : Pair → Int) (xs ys : List Pair) :
    dotList f (xs ++ ys) = dotList f xs + dotList f ys := by
  induction xs with
  | nil => simp [dotList]
  | cons p rest ih => simp [dotList, ih]; omega

private theorem dotList_bound (f : Pair → Int) (m : Int)
    (hf : ∀ p, -m ≤ f p ∧ f p ≤ m) (ps : List Pair) :
    -(m * (ps.length : Int)) ≤ dotList f ps ∧ dotList f ps ≤ m * (ps.length : Int) := by
  induction ps with
  | nil => simp [dotList]
  | cons p rest ih =>
    have hp := hf p
    simp only [dotList, List.length_cons, Int.natCast_succ, Int.mul_add, Int.mul_one]
    omega

theorem scalar_term_bounds (p : Pair) :
    -16129 ≤ scalarTerm p ∧ scalarTerm p ≤ 16129 := by
  have h := mul_bound p.w p.x (na := 127) (nb := 127) p.w_lo p.w_hi p.x_lo p.x_hi
  simpa [scalarTerm] using h

/-! ## VNNI unsigned byte flip (`vpdpbusd`) -/

/-- Flips signed byte weight `w ∈ [-127, 127]` to unsigned byte `w + 128`, modeling
`code ^ i8::MIN` stored for `_mm512_dpbusd_epi32` / `_mm256_dpbusd_epi32`. -/
def flip (w : Int) : Int := w + 128

theorem flip_bounds (w : Int) (hwlo : -127 ≤ w) (hwhi : w ≤ 127) :
    1 ≤ flip w ∧ flip w ≤ 255 := by
  unfold flip; omega

theorem flip_xor_eq (c : BitVec 8) :
    ((c ^^^ BitVec.ofNat 8 128).toNat : Int) = c.toInt + 128 := by
  revert c; decide

def vnniTerm (p : Pair) : Int := flip p.w * p.x

def negBias (ps : List Pair) : Int := (-128) * dotList (·.x) ps

theorem vnni_term_eq (p : Pair) : -128 * p.x + vnniTerm p = scalarTerm p := by
  unfold vnniTerm flip scalarTerm
  rw [Int.add_mul]
  omega

theorem vnni_eq_scalar (ps : List Pair) :
    negBias ps + dotList vnniTerm ps = dotList scalarTerm ps := by
  induction ps with
  | nil => rfl
  | cons p rest ih =>
    simp only [negBias, dotList, Int.mul_add] at *
    have h := vnni_term_eq p
    omega

theorem vnni_term_bounds (p : Pair) :
    -32385 ≤ vnniTerm p ∧ vnniTerm p ≤ 32385 := by
  have hf := flip_bounds p.w p.w_lo p.w_hi
  have h := mul_bound (flip p.w) p.x (na := 255) (nb := 127) (by omega) (by omega) p.x_lo p.x_hi
  simpa [vnniTerm] using h

/-- For any group of up to 128 pairs, total VNNI unsigned products, negative bias, scalar dot,
and every running prefix biased accumulator stay well within signed 32-bit bounds. -/
theorem vnni_i32_bounds (ps : List Pair) (hlen : ps.length ≤ 128) :
    (-4145280 ≤ dotList vnniTerm ps ∧ dotList vnniTerm ps ≤ 4145280) ∧
    (-2080768 ≤ negBias ps ∧ negBias ps ≤ 2080768) ∧
    (-2064512 ≤ dotList scalarTerm ps ∧ dotList scalarTerm ps ≤ 2064512) := by
  have hv := dotList_bound vnniTerm 32385 vnni_term_bounds ps
  have hx := dotList_bound (·.x) 127 (fun p => ⟨p.x_lo, p.x_hi⟩) ps
  have hs := dotList_bound scalarTerm 16129 scalar_term_bounds ps
  unfold negBias
  omega

theorem vnni_prefix_i32_bounds (pref suff : List Pair) (hlen : pref.length + suff.length ≤ 128) :
    let acc := negBias (pref ++ suff) + dotList vnniTerm pref
    acc = dotList scalarTerm pref + negBias suff ∧
    -2080768 ≤ acc ∧ acc ≤ 2080768 := by
  have hsplit : negBias (pref ++ suff) + dotList vnniTerm pref =
      dotList scalarTerm pref + negBias suff := by
    unfold negBias
    rw [dotList_append, Int.mul_add]
    have heq := vnni_eq_scalar pref
    unfold negBias at heq
    omega
  have hs := dotList_bound scalarTerm 16129 scalar_term_bounds pref
  have hx := dotList_bound (·.x) 127 (fun p => ⟨p.x_lo, p.x_hi⟩) suff
  unfold negBias at hsplit ⊢
  dsimp only
  omega

def vnniAccum32 (acc : BitVec 32) : List Pair → BitVec 32
  | [] => acc
  | p :: rest => vnniAccum32 (acc + BitVec.ofInt 32 (vnniTerm p)) rest

private theorem vnniAccum32_eq (acc : BitVec 32) (ps : List Pair) :
    vnniAccum32 acc ps = acc + BitVec.ofInt 32 (dotList vnniTerm ps) := by
  induction ps generalizing acc with
  | nil => simp [vnniAccum32, dotList]
  | cons p rest ih =>
    simp only [vnniAccum32, dotList, ih, BitVec.add_assoc, BitVec.ofInt_add]

/-- Models `vpdpbusd` accumulating 4 unsigned-by-signed products into a `BitVec 32` lane. -/
def vnniQuadStep32 (acc : BitVec 32) (a b c d : Pair) : BitVec 32 :=
  acc + BitVec.ofInt 32 (vnniTerm a + vnniTerm b + vnniTerm c + vnniTerm d)

theorem vnni_quad_step_eq (acc : BitVec 32) (a b c d : Pair) :
    vnniQuadStep32 acc a b c d = vnniAccum32 acc [a, b, c, d] := by
  simp only [vnniQuadStep32, vnniAccum32, BitVec.add_assoc, BitVec.ofInt_add]

def vnniDot32 (ps : List Pair) : Int :=
  (vnniAccum32 (BitVec.ofInt 32 (negBias ps)) ps).toInt

theorem vnni_machine_eq_scalar (ps : List Pair) (hlen : ps.length ≤ 128) :
    vnniDot32 ps = dotList scalarTerm ps := by
  have hlim := (vnni_i32_bounds ps hlen).2.2
  have hself : (BitVec.ofInt 32 (dotList scalarTerm ps)).toInt = dotList scalarTerm ps :=
    BitVec.toInt_ofInt_eq_self (by decide)
      (by change -2147483648 ≤ dotList scalarTerm ps; omega)
      (by change dotList scalarTerm ps < 2147483648; omega)
  unfold vnniDot32
  rw [vnniAccum32_eq, ← BitVec.ofInt_add, vnni_eq_scalar, hself]

/-! ## AVX2 sign trick (`vpmaddubsw(|w|, sign(x, w))` + `vpmaddwd`) -/

def signApply (x w : Int) : Int :=
  if w < 0 then -x else if w = 0 then 0 else x

def avx2Term (p : Pair) : Int := (p.w.natAbs : Int) * signApply p.x p.w

theorem avx2_term_eq (x w : Int) : (w.natAbs : Int) * signApply x w = w * x := by
  unfold signApply
  by_cases hneg : w < 0
  · simp only [hneg, ↓reduceIte]
    have hw : (w.natAbs : Int) = -w := by omega
    rw [hw]
    simp [Int.neg_mul, Int.mul_neg]
  · simp only [hneg, ↓reduceIte]
    by_cases hzero : w = 0
    · subst hzero; simp
    · simp only [hzero, ↓reduceIte]
      have hw : (w.natAbs : Int) = w := by omega
      rw [hw]

structure Int8Pair where
  a : Pair
  b : Pair

def avx2PairSum (p : Int8Pair) : Int := avx2Term p.a + avx2Term p.b

def sat16 (v : Int) : Int := max (-32768) (min 32767 v)

theorem avx2_pair_no_sat (p : Int8Pair) :
    -32258 ≤ avx2PairSum p ∧ avx2PairSum p ≤ 32258 ∧ sat16 (avx2PairSum p) = avx2PairSum p := by
  have ha := scalar_term_bounds p.a
  have hb := scalar_term_bounds p.b
  have hea : avx2Term p.a = scalarTerm p.a := avx2_term_eq p.a.x p.a.w
  have heb : avx2Term p.b = scalarTerm p.b := avx2_term_eq p.b.x p.b.w
  unfold avx2PairSum sat16
  omega

def abs8 (w : BitVec 8) : Nat :=
  if w.toInt < 0 then (-w).toNat else w.toNat

def sign8 (x w : BitVec 8) : Int :=
  if w.toInt < 0 then (-x).toInt else if w.toInt = 0 then 0 else x.toInt

private theorem abs8_eq_natAbs (w : BitVec 8) :
    (abs8 w : Int) = w.toInt.natAbs := by
  revert w; decide

private theorem neg8_toInt_eq (x : BitVec 8) (hx : -127 ≤ x.toInt) :
    (-x).toInt = -x.toInt := by
  revert x hx; decide

theorem avx2_byte_ops_match_int (w x : BitVec 8) (_hw : -127 ≤ w.toInt) (hx : -127 ≤ x.toInt) :
    (abs8 w : Int) = w.toInt.natAbs ∧ sign8 x w = signApply x.toInt w.toInt := by
  refine ⟨abs8_eq_natAbs w, ?_⟩
  have hneg := neg8_toInt_eq x hx
  unfold sign8 signApply
  by_cases hlt : w.toInt < 0
  · simp [hlt, hneg]
  · simp [hlt]

def avx2Pair8 (w0 x0 w1 x1 : BitVec 8) : Int :=
  (abs8 w0 : Int) * sign8 x0 w0 + (abs8 w1 : Int) * sign8 x1 w1

/-- Contrast theorem: `-128` breaks the AVX2 sign trick at the instruction level.
`_mm256_abs_epi8(-128)` yields `128`, whereas `_mm256_sign_epi8(-128, -128)` leaves `-128`
unchanged because two's-complement negation wraps `-128`. Their lane product is
`128 * (-128) = -16384` (pair sum `-32768`, wrong sign relative to the true product `16384`),
while the true two-pair sum `32768 > 32767` exceeds `i16::MAX`. -/
theorem minus_128_sign_breaks :
    let m128 : BitVec 8 := BitVec.ofInt 8 (-128)
    let term : Int := (abs8 m128 : Int) * sign8 m128 m128
    let pairSum : Int := avx2Pair8 m128 m128 m128 m128
    term = -16384 ∧
      pairSum = -32768 ∧
      m128.toInt * m128.toInt = 16384 ∧
      pairSum ≠ m128.toInt * m128.toInt + m128.toInt * m128.toInt ∧
      32767 < m128.toInt * m128.toInt + m128.toInt * m128.toInt := by
  decide

def scalarPairListSum : List Int8Pair → Int
  | [] => 0
  | p :: rest => (scalarTerm p.a + scalarTerm p.b) + scalarPairListSum rest

private def avx2Pair16 (p : Int8Pair) : BitVec 16 :=
  BitVec.ofInt 16 (sat16 (avx2PairSum p))

private theorem avx2Pair16_toInt (p : Int8Pair) :
    (avx2Pair16 p).toInt = scalarTerm p.a + scalarTerm p.b := by
  have h := avx2_pair_no_sat p
  have hea : avx2Term p.a = scalarTerm p.a := avx2_term_eq p.a.x p.a.w
  have heb : avx2Term p.b = scalarTerm p.b := avx2_term_eq p.b.x p.b.w
  have hself : (BitVec.ofInt 16 (avx2PairSum p)).toInt = avx2PairSum p :=
    BitVec.toInt_ofInt_eq_self (by decide)
      (by change -32768 ≤ avx2PairSum p; omega)
      (by change avx2PairSum p < 32768; omega)
  unfold avx2Pair16
  rw [h.2.2, hself]
  unfold avx2PairSum
  omega

def avx2Accum32 (acc : BitVec 32) : List Int8Pair → BitVec 32
  | [] => acc
  | p :: rest => avx2Accum32 (acc + BitVec.ofInt 32 (avx2Pair16 p).toInt) rest

private theorem avx2Accum32_eq (acc : BitVec 32) (pairs : List Int8Pair) :
    avx2Accum32 acc pairs = acc + BitVec.ofInt 32 (scalarPairListSum pairs) := by
  induction pairs generalizing acc with
  | nil => simp [avx2Accum32, scalarPairListSum]
  | cons p rest ih =>
    simp only [avx2Accum32, scalarPairListSum, avx2Pair16_toInt, ih, BitVec.add_assoc,
      BitVec.ofInt_add]

private theorem scalarPairListSum_bound (pairs : List Int8Pair) :
    -(32258 * (pairs.length : Int)) ≤ scalarPairListSum pairs ∧
    scalarPairListSum pairs ≤ 32258 * (pairs.length : Int) := by
  induction pairs with
  | nil => simp [scalarPairListSum]
  | cons p rest ih =>
    have ha := scalar_term_bounds p.a
    have hb := scalar_term_bounds p.b
    simp only [scalarPairListSum, List.length_cons, Int.natCast_succ, Int.mul_add, Int.mul_one]
    omega

def avx2Dot32 (pairs : List Int8Pair) : Int :=
  (avx2Accum32 (0 : BitVec 32) pairs).toInt

theorem avx2_machine_eq_scalar (pairs : List Int8Pair) (hlen : pairs.length ≤ 64) :
    avx2Dot32 pairs = scalarPairListSum pairs := by
  have hb := scalarPairListSum_bound pairs
  have hself : (BitVec.ofInt 32 (scalarPairListSum pairs)).toInt = scalarPairListSum pairs :=
    BitVec.toInt_ofInt_eq_self (by decide)
      (by change -2147483648 ≤ scalarPairListSum pairs; omega)
      (by change scalarPairListSum pairs < 2147483648; omega)
  have hz : (0 : BitVec 32) = BitVec.ofInt 32 0 := by decide
  unfold avx2Dot32
  rw [avx2Accum32_eq, hz, ← BitVec.ofInt_add, Int.zero_add, hself]

/-! ## AVX2 unsigned-abs + XOR trick (`vpmaddubsw(|x|, w ^ sign_mask(x))` + `sum_{x<0} |x|`) -/

/-- Full two's-complement byte domain `[-128, 127]`, including `-128`. -/
structure FullPair where
  w : BitVec 8
  x : BitVec 8

def xSignMask (x : BitVec 8) : BitVec 8 :=
  if x.toInt < 0 then BitVec.ofNat 8 0xFF else BitVec.ofNat 8 0x00

def xorTerm (p : FullPair) : Int :=
  (abs8 p.x : Int) * (p.w ^^^ xSignMask p.x).toInt

def xorNegContrib (p : FullPair) : Int :=
  if p.x.toInt < 0 then (abs8 p.x : Int) else 0

private theorem bv8_toInt_bounds (v : BitVec 8) : -128 ≤ v.toInt ∧ v.toInt ≤ 127 := by
  revert v; decide

theorem xor_term_exact (w x : BitVec 8) :
    let m := xSignMask x
    (abs8 x : Int) * (w ^^^ m).toInt + (if x.toInt < 0 then (abs8 x : Int) else 0) =
      w.toInt * x.toInt := by
  have hneg_w : ∀ a : BitVec 8, (a ^^^ BitVec.ofNat 8 0xFF).toInt = -a.toInt - 1 := by
    decide
  have hzero_w : ∀ a : BitVec 8, (a ^^^ BitVec.ofNat 8 0x00).toInt = a.toInt := by
    decide
  have habs := abs8_eq_natAbs x
  unfold xSignMask
  by_cases hlt : x.toInt < 0
  · simp only [hlt, ↓reduceIte, hneg_w]
    have hx : (abs8 x : Int) = -x.toInt := by omega
    rw [hx, Int.mul_sub, Int.mul_neg, Int.mul_one, Int.neg_mul, Int.mul_comm x.toInt w.toInt]
    omega
  · simp only [hlt, ↓reduceIte, hzero_w]
    have hx : (abs8 x : Int) = x.toInt := by omega
    rw [hx, Int.mul_comm x.toInt w.toInt]
    omega

def xorPairSum (a b : FullPair) : Int := xorTerm a + xorTerm b

theorem xor_pair_no_sat (a b : FullPair) :
    -32768 ≤ xorPairSum a b ∧ xorPairSum a b ≤ 32512 ∧ sat16 (xorPairSum a b) = xorPairSum a b := by
  have hbound : ∀ p : FullPair, -16384 ≤ xorTerm p ∧ xorTerm p ≤ 16256 := by
    intro p
    have hxp := bv8_toInt_bounds p.x
    have habs : 0 ≤ (abs8 p.x : Int) ∧ (abs8 p.x : Int) ≤ 128 := by
      have h := abs8_eq_natAbs p.x
      omega
    have hwx := bv8_toInt_bounds (p.w ^^^ xSignMask p.x)
    have h1 := Int.mul_le_mul_of_nonneg_left hwx.1 habs.1
    have h2 := Int.mul_le_mul_of_nonneg_left hwx.2 habs.1
    unfold xorTerm
    omega
  have ha := hbound a
  have hb := hbound b
  unfold xorPairSum sat16
  omega

private def xorPair16 (a b : FullPair) : BitVec 16 :=
  BitVec.ofInt 16 (sat16 (xorPairSum a b))

private theorem xorPair16_toInt (a b : FullPair) :
    (xorPair16 a b).toInt = xorPairSum a b := by
  have h := xor_pair_no_sat a b
  have hself : (BitVec.ofInt 16 (xorPairSum a b)).toInt = xorPairSum a b :=
    BitVec.toInt_ofInt_eq_self (by decide)
      (by change -32768 ≤ xorPairSum a b; omega)
      (by change xorPairSum a b < 32768; omega)
  unfold xorPair16
  rw [h.2.2, hself]

def fullDot : List (FullPair × FullPair) → Int
  | [] => 0
  | (a, b) :: rest => (a.w.toInt * a.x.toInt + b.w.toInt * b.x.toInt) + fullDot rest

def xorNegBias : List (FullPair × FullPair) → Int
  | [] => 0
  | (a, b) :: rest => (xorNegContrib a + xorNegContrib b) + xorNegBias rest

def xorPairListSum : List (FullPair × FullPair) → Int
  | [] => 0
  | (a, b) :: rest => xorPairSum a b + xorPairListSum rest

private theorem xor_list_eq_full (pairs : List (FullPair × FullPair)) :
    xorNegBias pairs + xorPairListSum pairs = fullDot pairs := by
  induction pairs with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨a, b⟩
    have ha := xor_term_exact a.w a.x
    have hb := xor_term_exact b.w b.x
    simp only [xorNegBias, xorPairListSum, fullDot, xorPairSum, xorTerm, xorNegContrib] at *
    omega

def xorAccum32 (acc : BitVec 32) : List (FullPair × FullPair) → BitVec 32
  | [] => acc
  | (a, b) :: rest => xorAccum32 (acc + BitVec.ofInt 32 (xorPair16 a b).toInt) rest

private theorem xorAccum32_eq (acc : BitVec 32) (pairs : List (FullPair × FullPair)) :
    xorAccum32 acc pairs = acc + BitVec.ofInt 32 (xorPairListSum pairs) := by
  induction pairs generalizing acc with
  | nil => simp [xorAccum32, xorPairListSum]
  | cons p rest ih =>
    rcases p with ⟨a, b⟩
    simp only [xorAccum32, xorPairListSum, xorPair16_toInt, ih, BitVec.add_assoc, BitVec.ofInt_add]

private theorem fullDot_bound (pairs : List (FullPair × FullPair)) :
    -(32768 * (pairs.length : Int)) ≤ fullDot pairs ∧
    fullDot pairs ≤ 32768 * (pairs.length : Int) := by
  induction pairs with
  | nil => simp [fullDot]
  | cons p rest ih =>
    rcases p with ⟨a, b⟩
    have hmul : ∀ q : FullPair, -16384 ≤ q.w.toInt * q.x.toInt ∧ q.w.toInt * q.x.toInt ≤ 16384 := by
      intro q
      have hw := bv8_toInt_bounds q.w
      have hx := bv8_toInt_bounds q.x
      have h := mul_bound q.w.toInt q.x.toInt (na := 128) (nb := 128)
        (by omega) (by omega) (by omega) (by omega)
      simpa using h
    have ha := hmul a
    have hb := hmul b
    simp only [fullDot, List.length_cons, Int.natCast_succ, Int.mul_add, Int.mul_one]
    omega

/-- Exact machine equivalence of the AVX2 `x_abs + (w ^ x_sgn)` kernel over all
`[-128, 127]^2` bytes (up to 64 pairs = 128 elements), including `(-128, -128)`. -/
theorem avx2_xor_machine_eq_scalar (pairs : List (FullPair × FullPair)) (hlen : pairs.length ≤ 64) :
    (xorAccum32 (BitVec.ofInt 32 (xorNegBias pairs)) pairs).toInt = fullDot pairs := by
  have hb := fullDot_bound pairs
  have hself : (BitVec.ofInt 32 (fullDot pairs)).toInt = fullDot pairs :=
    BitVec.toInt_ofInt_eq_self (by decide)
      (by change -2147483648 ≤ fullDot pairs; omega)
      (by change fullDot pairs < 2147483648; omega)
  rw [xorAccum32_eq, ← BitVec.ofInt_add, xor_list_eq_full, hself]

/-! ## Packed layout index safety (`Path::at`) -/

def simdAt (rows k row kk : Nat) : Nat :=
  ((row / rows * (k / 4) + kk / 4) * rows + row % rows) * 4 + kk % 4

def mmlaAt (k row kk : Nat) : Nat :=
  ((row / 8 * (k / 8) + kk / 8) * 8 + row % 8) * 8 + kk % 8

private theorem pack2_bounds (N A a b : Nat) (ha : a < N) (hb : b < A) :
    a * A + b < N * A := by
  have bound := Nat.mul_le_mul_right A (show a + 1 ≤ N by omega)
  rw [Nat.add_mul, Nat.one_mul] at bound
  omega

private theorem pack2_decode (A a₁ a₂ b₁ b₂ : Nat) (hb₁ : b₁ < A) (hb₂ : b₂ < A)
    (heq : a₁ * A + b₁ = a₂ * A + b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have ha : a₁ = a₂ := by
    by_cases hlt : a₁ < a₂
    · have h1 := Nat.mul_le_mul_right A (show a₁ + 1 ≤ a₂ by omega)
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    · by_cases hgt : a₂ < a₁
      · have h2 := Nat.mul_le_mul_right A (show a₂ + 1 ≤ a₁ by omega)
        rw [Nat.add_mul, Nat.one_mul] at h2
        omega
      · omega
  subst ha
  omega

private theorem div_lt_of_exact {x y d : Nat} (hd : 0 < d) (hm : y % d = 0) (hlt : x < y) :
    x / d < y / d := by
  have hxy : x / d * d + x % d = x := by
    have h := Nat.div_add_mod x d
    rw [Nat.mul_comm] at h
    exact h
  have hy : y / d * d = y := by
    have h := Nat.div_add_mod y d
    rw [Nat.mul_comm, hm, Nat.add_zero] at h
    exact h
  have hmod : x % d < d := Nat.mod_lt x hd
  by_cases hlt_q : x / d < y / d
  · exact hlt_q
  · have hle : y / d ≤ x / d := Nat.le_of_not_lt hlt_q
    have hmul := Nat.mul_le_mul_right d hle
    omega

theorem simdAt_lt (rows n k row kk : Nat)
    (hrows : 0 < rows) (hn : n % rows = 0) (hk : k % 4 = 0)
    (hr : row < n) (hkk : kk < k) :
    simdAt rows k row kk < n * k := by
  have hb : row / rows < n / rows := div_lt_of_exact hrows hn hr
  have hq : kk / 4 < k / 4 := div_lt_of_exact (by decide) hk hkk
  have hrem_r : row % rows < rows := Nat.mod_lt row hrows
  have hrem_c : kk % 4 < 4 := by omega
  have hbq : row / rows * (k / 4) + kk / 4 < (n / rows) * (k / 4) :=
    pack2_bounds (n / rows) (k / 4) (row / rows) (kk / 4) hb hq
  have hbqr : (row / rows * (k / 4) + kk / 4) * rows + row % rows <
      (n / rows * (k / 4)) * rows :=
    pack2_bounds (n / rows * (k / 4)) rows _ (row % rows) hbq hrem_r
  have hfull : simdAt rows k row kk < ((n / rows * (k / 4)) * rows) * 4 := by
    unfold simdAt
    exact pack2_bounds ((n / rows * (k / 4)) * rows) 4 _ (kk % 4) hbqr hrem_c
  have hn_eq : n / rows * rows = n := by
    have h := Nat.div_add_mod n rows; rw [Nat.mul_comm, hn, Nat.add_zero] at h; exact h
  have hk_eq : k / 4 * 4 = k := by
    have h := Nat.div_add_mod k 4; rw [Nat.mul_comm, hk, Nat.add_zero] at h; exact h
  have hre : ((n / rows * (k / 4)) * rows) * 4 = (n / rows * rows) * (k / 4 * 4) := by ac_rfl
  rw [hre, hn_eq, hk_eq] at hfull
  exact hfull

theorem simdAt_inj (rows k row₁ kk₁ row₂ kk₂ : Nat)
    (hrows : 0 < rows) (hk : k % 4 = 0) (hk₁ : kk₁ < k) (hk₂ : kk₂ < k)
    (heq : simdAt rows k row₁ kk₁ = simdAt rows k row₂ kk₂) :
    row₁ = row₂ ∧ kk₁ = kk₂ := by
  unfold simdAt at heq
  have hc := pack2_decode 4 _ _ (kk₁ % 4) (kk₂ % 4) (by omega) (by omega) heq
  have hr := pack2_decode rows _ _ (row₁ % rows) (row₂ % rows)
    (Nat.mod_lt row₁ hrows) (Nat.mod_lt row₂ hrows) hc.1
  have hq₁ : kk₁ / 4 < k / 4 := div_lt_of_exact (by decide) hk hk₁
  have hq₂ : kk₂ / 4 < k / 4 := div_lt_of_exact (by decide) hk hk₂
  have hqb := pack2_decode (k / 4) (row₁ / rows) (row₂ / rows) (kk₁ / 4) (kk₂ / 4) hq₁ hq₂ hr.1
  have hrow₁ := Nat.div_add_mod row₁ rows
  have hrow₂ := Nat.div_add_mod row₂ rows
  have hcol₁ := Nat.div_add_mod kk₁ 4
  have hcol₂ := Nat.div_add_mod kk₂ 4
  rw [hqb.1, hr.2] at hrow₁
  rw [hqb.2, hc.2] at hcol₁
  exact ⟨by omega, by omega⟩

theorem mmlaAt_lt (n k row kk : Nat)
    (hn : n % 8 = 0) (hk : k % 8 = 0) (hr : row < n) (hkk : kk < k) :
    mmlaAt k row kk < n * k := by
  have hb : row / 8 < n / 8 := div_lt_of_exact (by decide) hn hr
  have hq : kk / 8 < k / 8 := div_lt_of_exact (by decide) hk hkk
  have hbq : row / 8 * (k / 8) + kk / 8 < (n / 8) * (k / 8) :=
    pack2_bounds (n / 8) (k / 8) (row / 8) (kk / 8) hb hq
  have hbqr : (row / 8 * (k / 8) + kk / 8) * 8 + row % 8 < (n / 8 * (k / 8)) * 8 :=
    pack2_bounds (n / 8 * (k / 8)) 8 _ (row % 8) hbq (by omega)
  have hfull : mmlaAt k row kk < ((n / 8 * (k / 8)) * 8) * 8 := by
    unfold mmlaAt
    exact pack2_bounds ((n / 8 * (k / 8)) * 8) 8 _ (kk % 8) hbqr (by omega)
  have hn_eq : n / 8 * 8 = n := by
    have h := Nat.div_add_mod n 8; rw [Nat.mul_comm, hn, Nat.add_zero] at h; exact h
  have hk_eq : k / 8 * 8 = k := by
    have h := Nat.div_add_mod k 8; rw [Nat.mul_comm, hk, Nat.add_zero] at h; exact h
  have hre : ((n / 8 * (k / 8)) * 8) * 8 = (n / 8 * 8) * (k / 8 * 8) := by ac_rfl
  rw [hre, hn_eq, hk_eq] at hfull
  exact hfull

theorem mmlaAt_inj (k row₁ kk₁ row₂ kk₂ : Nat)
    (hk : k % 8 = 0) (hk₁ : kk₁ < k) (hk₂ : kk₂ < k)
    (heq : mmlaAt k row₁ kk₁ = mmlaAt k row₂ kk₂) :
    row₁ = row₂ ∧ kk₁ = kk₂ := by
  unfold mmlaAt at heq
  have hc := pack2_decode 8 _ _ (kk₁ % 8) (kk₂ % 8) (by omega) (by omega) heq
  have hr := pack2_decode 8 _ _ (row₁ % 8) (row₂ % 8) (by omega) (by omega) hc.1
  have hq₁ : kk₁ / 8 < k / 8 := div_lt_of_exact (by decide) hk hk₁
  have hq₂ : kk₂ / 8 < k / 8 := div_lt_of_exact (by decide) hk hk₂
  have hqb := pack2_decode (k / 8) (row₁ / 8) (row₂ / 8) (kk₁ / 8) (kk₂ / 8) hq₁ hq₂ hr.1
  have hrow₁ := Nat.div_add_mod row₁ 8
  have hrow₂ := Nat.div_add_mod row₂ 8
  have hcol₁ := Nat.div_add_mod kk₁ 8
  have hcol₂ := Nat.div_add_mod kk₂ 8
  rw [hqb.1, hr.2] at hrow₁
  rw [hqb.2, hc.2] at hcol₁
  exact ⟨by omega, by omega⟩

/-! ## Conv-stem im2col bounds (`src/gpu/shaders/encoder/conv_columns.wgsl`) -/

theorem conv_col_out_lt (out_frames channels t c tap : Nat)
    (ht : t < out_frames) (hc : c < channels) (htap : tap < 3) :
    t * (channels * 3) + c * 3 + tap < out_frames * (channels * 3) := by
  have h1 : t * channels + c < out_frames * channels := pack2_bounds out_frames channels t c ht hc
  have h2 : (t * channels + c) * 3 + tap < (out_frames * channels) * 3 :=
    pack2_bounds (out_frames * channels) 3 (t * channels + c) tap h1 htap
  simp only [Nat.add_mul, Nat.mul_assoc] at h2 ⊢
  exact h2

theorem conv_col_in_lt (frames channels t stride tap c : Nat)
    (_hlo : 1 ≤ t * stride + tap) (hhi : t * stride + tap - 1 < frames) (hc : c < channels) :
    let pos := t * stride + tap
    (pos - 1) * channels + c < frames * channels := by
  exact pack2_bounds frames channels (t * stride + tap - 1) c hhi hc

end Trit.Int8
