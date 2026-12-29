import Int8

namespace Trit.Int8Gpu

open Trit.Int8 (Pair Int8Pair dotList scalarTerm vnniDot32 avx2Dot32 scalarPairListSum
  vnni_machine_eq_scalar avx2_machine_eq_scalar)

/-! The int8 product on the GPU: `src/gpu/shaders/gemm_int8.wgsl`, `quantize_int8.wgsl` and the
dispatch in `src/gpu/int8_dot.rs`. -/

/-! ## Codes and words -/

/-- `clamp(round(v / scale), -127, 127)`, from the whole number `z` that `round` gives. -/
def clamp (z : Int) : Int := max (-127) (min 127 z)

/-- The byte of `pack4xI8(vec4<i32>(..))`: the low 8 bits of the `i32`. -/
def code (z : Int) : BitVec 8 := (BitVec.ofInt 32 (clamp z)).setWidth 8

/-- Each code is in -127..127, and its byte keeps the sign. -/
theorem code_bounds (z : Int) :
    (code z).toInt = clamp z ∧ -127 ≤ (code z).toInt ∧ (code z).toInt ≤ 127 := by
  have h : (code z).toInt = clamp z := by
    unfold code clamp
    rw [BitVec.toInt_setWidth, BitVec.toNat_ofInt]
    simp only [Int.bmod, Nat.reducePow]
    split <;> omega
  rw [h]
  unfold clamp
  omega

/-- Byte `i` of a word, the first one in the low bits. -/
def byteAt (word : BitVec 32) (i : Nat) : BitVec 8 := word.extractLsb' (8 * i) 8

/-- The word of four codes. `pack4xI8` makes it for the activations. For the weights it is the
little-endian read of four bytes of the file. -/
def pack4 (b : Nat → BitVec 8) : BitVec 32 :=
  (b 0).setWidth 32 ||| (b 1).setWidth 32 <<< 8 ||| (b 2).setWidth 32 <<< 16 |||
    (b 3).setWidth 32 <<< 24

theorem pack4_byte (b : Nat → BitVec 8) (i : Nat) (hi : i < 4) : byteAt (pack4 b) i = b i := by
  have hcases : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
  unfold byteAt pack4
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  rcases hcases with rfl | rfl | rfl | rfl <;>
    simp only [BitVec.getLsbD_extractLsb', BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft,
      BitVec.getLsbD_setWidth, hj, decide_true, Bool.true_and]
  · simp [show j < 32 by omega, show j < 8 by omega, show j < 16 by omega, show j < 24 by omega]
  · simp [show 8 + j < 32 by omega, show 8 + j < 16 by omega, show 8 + j < 24 by omega,
      show 8 + j - 8 = j by omega, show j < 32 by omega, BitVec.getLsbD_ge (b 0) (8 + j) (by omega)]
  · simp [show 16 + j < 32 by omega, show 16 + j < 24 by omega, show 16 + j - 16 = j by omega,
      show j < 32 by omega, BitVec.getLsbD_ge (b 0) (16 + j) (by omega),
      BitVec.getLsbD_ge (b 1) (16 + j - 8) (by omega)]
  · simp [show 24 + j < 32 by omega, show 24 + j - 24 = j by omega, show j < 32 by omega,
      BitVec.getLsbD_ge (b 0) (24 + j) (by omega), BitVec.getLsbD_ge (b 1) (24 + j - 8) (by omega),
      BitVec.getLsbD_ge (b 2) (24 + j - 16) (by omega)]

/-- `dot4I8Packed`: four products of sign-extended bytes, added in `i32`. -/
def dot4 (a b : BitVec 32) : BitVec 32 :=
  (byteAt a 0).signExtend 32 * (byteAt b 0).signExtend 32 +
    (byteAt a 1).signExtend 32 * (byteAt b 1).signExtend 32 +
    (byteAt a 2).signExtend 32 * (byteAt b 2).signExtend 32 +
    (byteAt a 3).signExtend 32 * (byteAt b 3).signExtend 32

/-- `dots` of the shader: 8 words of activations in `a` and `b`, 8 of weights in `c` and `d`. -/
def dots (a b c d : Nat → BitVec 32) : BitVec 32 :=
  dot4 (a 0) (c 0) + dot4 (a 1) (c 1) + dot4 (a 2) (c 2) + dot4 (a 3) (c 3) +
    dot4 (b 0) (d 0) + dot4 (b 1) (d 1) + dot4 (b 2) (d 2) + dot4 (b 3) (d 3)

/-! ## The sum -/

def sumTo (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumTo f n + f n

/-- The plain dot of the first `n` codes. -/
def plainDot (x w : Nat → BitVec 8) (n : Nat) : Int := sumTo (fun i => (x i).toInt * (w i).toInt) n

private theorem natAbs_mul_le (a b : Int) {na nb : Nat} (ha : a.natAbs ≤ na) (hb : b.natAbs ≤ nb) :
    (a * b).natAbs ≤ na * nb := by
  rw [Int.natAbs_mul]; exact Nat.mul_le_mul ha hb

private theorem sumTo_bound (f : Nat → Int) (m n : Nat) (h : ∀ i, i < n → (f i).natAbs ≤ m) :
    (sumTo f n).natAbs ≤ n * m := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih =>
    have h1 := ih fun i hi => h i (by omega)
    have h2 := h n (by omega)
    rw [Nat.add_mul, Nat.one_mul]
    unfold sumTo
    omega

/-- A sum of `n` products of codes in -127..127. -/
theorem plainDot_bound (x w : Nat → BitVec 8) (n : Nat)
    (hx : ∀ i, i < n → -127 ≤ (x i).toInt) (hw : ∀ i, i < n → -127 ≤ (w i).toInt) :
    (plainDot x w n).natAbs ≤ n * (127 * 127) := by
  refine sumTo_bound _ _ n fun i hi => natAbs_mul_le _ _ ?_ ?_
  · have := hx i hi; have := BitVec.toInt_lt (x := x i); omega
  · have := hw i hi; have := BitVec.toInt_lt (x := w i); omega

/-- The same when the weights are any `i8`: a GGUF file can hold -128, and nothing clamps it. -/
theorem plainDot_bound_any_weight (x w : Nat → BitVec 8) (n : Nat)
    (hx : ∀ i, i < n → -127 ≤ (x i).toInt) : (plainDot x w n).natAbs ≤ n * (127 * 128) := by
  refine sumTo_bound _ _ n fun i hi => natAbs_mul_le _ _ ?_ ?_
  · have := hx i hi; have := BitVec.toInt_lt (x := x i); omega
  · have := BitVec.le_toInt (w i); have := BitVec.toInt_lt (x := w i); omega

private theorem product_eq (a b : BitVec 8) :
    a.signExtend 32 * b.signExtend 32 = BitVec.ofInt 32 (a.toInt * b.toInt) := by
  rw [BitVec.ofInt_mul]; rfl

/-- `dot4I8Packed` over packed words is the plain dot of their codes: byte `i` of the one word meets
byte `i` of the other. -/
theorem dot4_pack4 (x w : Nat → BitVec 8) :
    dot4 (pack4 x) (pack4 w) = BitVec.ofInt 32 (plainDot x w 4) := by
  simp only [dot4, pack4_byte _ _ (show 0 < 4 by omega), pack4_byte _ _ (show 1 < 4 by omega),
    pack4_byte _ _ (show 2 < 4 by omega), pack4_byte _ _ (show 3 < 4 by omega), product_eq,
    plainDot, sumTo, Int.zero_add, BitVec.ofInt_add]

/-- Word `j` of the codes `b`. -/
def word (b : Nat → BitVec 8) (j : Nat) : BitVec 32 := pack4 fun i => b (4 * j + i)

private theorem dots_eq_ofInt (x w : Nat → BitVec 8) :
    dots (word x) (fun j => word x (4 + j)) (word w) (fun j => word w (4 + j)) =
      BitVec.ofInt 32 (plainDot x w 32) := by
  simp only [dots, word, dot4_pack4, ← BitVec.ofInt_add]
  congr 1
  simp only [plainDot, sumTo, Int.zero_add, Nat.mul_zero, Nat.zero_add, Nat.reduceMul, Nat.reduceAdd,
    Nat.add_zero]
  omega

/-! ## Whole numbers in `f32` -/

/-- `n` is a value of `f32`: 24 bits, times a power of two. -/
def HoldsF32 (n : Int) : Prop := ∃ m e : Nat, m < 2 ^ 24 ∧ e ≤ 104 ∧ n.natAbs = m * 2 ^ e

theorem holds_below (n : Int) (h : n.natAbs < 2 ^ 24) : HoldsF32 n :=
  ⟨n.natAbs, 0, h, by omega, by simp⟩

/-- The bound is the right one: the whole number after 2^24 has no `f32`. -/
theorem not_holds_after : ¬ HoldsF32 (2 ^ 24 + 1) := by
  rintro ⟨m, e, hm, _, h⟩
  cases e with
  | zero => simp at h; omega
  | succ e =>
    rw [Nat.pow_succ, ← Nat.mul_assoc] at h
    simp at h
    omega

/-- **The sum of 32 products on the GPU is the exact dot**: `i32` does not wrap, and `f32` holds the
sum. For codes in -127..127 it is at most 516,128, and for any `i8` weight at most 520,192. -/
theorem dots_exact (x w : Nat → BitVec 8) (hx : ∀ i, i < 32 → -127 ≤ (x i).toInt) :
    let sum := (dots (word x) (fun j => word x (4 + j)) (word w) (fun j => word w (4 + j))).toInt
    sum = plainDot x w 32 ∧ HoldsF32 sum ∧ sum.natAbs ≤ 520192 ∧
      ((∀ i, i < 32 → -127 ≤ (w i).toInt) → sum.natAbs ≤ 516128) := by
  have hb := plainDot_bound_any_weight x w 32 hx
  have hsum : (dots (word x) (fun j => word x (4 + j)) (word w)
      (fun j => word w (4 + j))).toInt = plainDot x w 32 := by
    rw [dots_eq_ofInt]
    exact BitVec.toInt_ofInt_eq_self (by decide)
      (by change -2147483648 ≤ plainDot x w 32; omega)
      (by change plainDot x w 32 < 2147483648; omega)
  dsimp only
  rw [hsum]
  refine ⟨rfl, holds_below _ (by omega), by omega, ?_⟩
  intro hw
  have := plainDot_bound x w 32 hx hw
  omega

/-- How far the exact sum goes: up to 1,032 products before the conversion to `f32`, for any weights.
A shader that adds 64 or 128 products for one scale is still exact. -/
theorem products_that_fit (x w : Nat → BitVec 8) (n : Nat) (hn : n ≤ 1032)
    (hx : ∀ i, i < n → -127 ≤ (x i).toInt) : HoldsF32 (plainDot x w n) := by
  have := plainDot_bound_any_weight x w n hx
  exact holds_below _ (by omega)

/-! ## The CPU kernels -/

/-- The codes of value `i`, as `Int8.lean` has them. -/
def pair (x w : Nat → BitVec 8) (hx : ∀ i, -127 ≤ (x i).toInt) (hw : ∀ i, -127 ≤ (w i).toInt)
    (i : Nat) : Pair :=
  ⟨(w i).toInt, (x i).toInt, hw i, by have := BitVec.toInt_lt (x := w i); omega,
    hx i, by have := BitVec.toInt_lt (x := x i); omega⟩

private theorem dotList_concat (ps : List Pair) (p : Pair) :
    dotList scalarTerm (ps ++ [p]) = dotList scalarTerm ps + scalarTerm p := by
  induction ps with
  | nil => simp [dotList]
  | cons q rest ih => simp only [List.cons_append, dotList, ih]; omega

private theorem pairs_eq (x w : Nat → BitVec 8) (hx : ∀ i, -127 ≤ (x i).toInt)
    (hw : ∀ i, -127 ≤ (w i).toInt) (n : Nat) :
    dotList scalarTerm ((List.range n).map (pair x w hx hw)) = plainDot x w n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_singleton, dotList_concat, ih]
    simp only [plainDot, sumTo, scalarTerm, pair, Int.mul_comm (w n).toInt]

private theorem scalarPairListSum_concat (ps : List Int8Pair) (p : Int8Pair) :
    scalarPairListSum (ps ++ [p]) = scalarPairListSum ps + (scalarTerm p.a + scalarTerm p.b) := by
  induction ps with
  | nil => simp [scalarPairListSum]
  | cons q rest ih => simp only [List.cons_append, scalarPairListSum, ih]; omega

private theorem int8_pairs_eq (x w : Nat → BitVec 8) (hx : ∀ i, -127 ≤ (x i).toInt)
    (hw : ∀ i, -127 ≤ (w i).toInt) (n : Nat) :
    scalarPairListSum ((List.range n).map fun i =>
      ⟨pair x w hx hw (2 * i), pair x w hx hw (2 * i + 1)⟩) = plainDot x w (2 * n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_singleton, scalarPairListSum_concat, ih,
      show 2 * (n + 1) = 2 * n + 1 + 1 by omega]
    simp only [plainDot, sumTo, scalarTerm, pair, Int.mul_comm (w _).toInt]
    omega

/-- **The GPU has the same whole number as the CPU** for a group of 32: the machine models of the VNNI
and AVX2 kernels in `Int8.lean` end in the same sum. -/
theorem dots_eq_cpu (x w : Nat → BitVec 8) (hx : ∀ i, -127 ≤ (x i).toInt)
    (hw : ∀ i, -127 ≤ (w i).toInt) :
    let sum := (dots (word x) (fun j => word x (4 + j)) (word w) (fun j => word w (4 + j))).toInt
    sum = vnniDot32 ((List.range 32).map (pair x w hx hw)) ∧
      sum = avx2Dot32 ((List.range 16).map fun i =>
        ⟨pair x w hx hw (2 * i), pair x w hx hw (2 * i + 1)⟩) := by
  have h := (dots_exact x w fun i _ => hx i).1
  dsimp only at h ⊢
  rw [h]
  constructor
  · rw [vnni_machine_eq_scalar _ (by simp), pairs_eq]
  · rw [avx2_machine_eq_scalar _ (by simp), int8_pairs_eq]

/-! ## A tile

Eight rows of lanes, two output columns per lane. Four lanes load each line of 64 values in
one pass, one 16-byte place each. -/

structure Tile where
  rows : Nat
  stride : Nat

def Tile.lanes (t : Tile) : Nat := (t.rows / 2) * 8

/-- The two ways a lane indexes one axis of the tile. -/
def Tile.width (t : Tile) (column : Bool) : Nat := if column then t.rows / 2 else 8
def Tile.each (t : Tile) (column : Bool) : Nat := if column then 2 else t.rows / 8

structure Tile.Good (t : Tile) : Prop where
  rows_pos : 0 < t.rows
  lanes_load : t.lanes = 4 * t.rows
  room : 4 ≤ t.stride
  axis : ∀ c, 0 < t.width c ∧ t.each c * t.width c = t.rows

def LARGE : Tile := { rows := 64, stride := 5 }
def SMALL : Tile := { rows := 32, stride := 5 }

theorem large_good : LARGE.Good := by constructor <;> decide
theorem small_good : SMALL.Good := by constructor <;> decide

/-- Bytes of `tx`, `tw`, `sx` and `sw`. WebGPU promises 16 KiB. -/
def Tile.bytes (t : Tile) : Nat := 2 * (t.stride * t.rows * 16) + 2 * (2 * t.rows * 4)

theorem tiles_fit_in_16kb : LARGE.bytes ≤ 16384 ∧ SMALL.bytes ≤ 16384 := by decide

/-- Each lane writes one quarter of one line. -/
def Tile.place (t : Tile) (lane : Nat) : Nat := t.stride * (lane / 4) + lane % 4

private theorem flat_lt {a b width rows : Nat} (ha : a < rows) (hb : b < width) :
    a * width + b < rows * width := by
  have h := Nat.mul_le_mul_right width (show a + 1 ≤ rows by omega)
  rw [Nat.add_mul, Nat.one_mul] at h
  omega

private theorem flat_inj {width a₁ a₂ b₁ b₂ : Nat} (h₁ : b₁ < width) (h₂ : b₂ < width)
    (h : a₁ * width + b₁ = a₂ * width + b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have ha : a₁ = a₂ := by
    by_cases hlt : a₁ < a₂
    · have := Nat.mul_le_mul_right width (show a₁ + 1 ≤ a₂ by omega)
      rw [Nat.add_mul, Nat.one_mul] at this
      omega
    · by_cases hgt : a₂ < a₁
      · have := Nat.mul_le_mul_right width (show a₂ + 1 ≤ a₁ by omega)
        rw [Nat.add_mul, Nat.one_mul] at this
        omega
      · omega
  subst ha
  omega

theorem line_lt (t : Tile) (h : t.Good) {lane : Nat} (hl : lane < t.lanes) :
    lane / 4 < t.rows := by
  have := h.lanes_load
  omega

theorem place_lt (t : Tile) (h : t.Good) {lane : Nat} (hl : lane < t.lanes) :
    t.place lane < t.stride * t.rows := by
  have := h.room
  unfold Tile.place
  rw [Nat.mul_comm t.stride, Nat.mul_comm t.stride]
  exact flat_lt (line_lt t h hl) (by omega)

/-- No two loads write the same place. -/
theorem place_inj (t : Tile) (h : t.Good) {a b : Nat}
    (heq : t.place a = t.place b) : a = b := by
  have := h.room
  unfold Tile.place at heq
  rw [Nat.mul_comm t.stride, Nat.mul_comm t.stride] at heq
  have parts := flat_inj (by omega) (by omega) heq
  omega

theorem place_loaded (t : Tile) (h : t.Good) {r part : Nat} (hr : r < t.rows) (hp : part < 4) :
    ∃ lane, lane < t.lanes ∧ lane / 4 = r ∧ lane % 4 = part ∧
      t.place lane = t.stride * r + part := by
  have := h.lanes_load
  refine ⟨4 * r + part, by omega, by omega, by omega, ?_⟩
  unfold Tile.place
  rw [show (4 * r + part) / 4 = r by omega, show (4 * r + part) % 4 = part by omega]

/-- The reads: lane `l` reads line `q * width + l`, and half `g` of 64 values is in the
places `2 * g` and `2 * g + 1` of the line. The scale is at `2 * row + g`. -/
theorem tile_read_lt (t : Tile) (h : t.Good) (c : Bool) {q l g : Nat} (hq : q < t.each c) (hl : l < (t.width c))
    (hg : g < 2) :
    let r := q * (t.width c) + l
    r < t.rows ∧ t.stride * r + 2 * g + 1 < t.stride * t.rows ∧ 2 * r + g < 2 * t.rows := by
  have h1 := h.room
  have hr : q * (t.width c) + l < t.rows := (h.axis c).2 ▸ flat_lt hq hl
  have h2 := flat_lt (a := q * (t.width c) + l) (b := 2 * g + 1) (width := t.stride) hr (by omega)
  rw [Nat.mul_comm _ t.stride, Nat.mul_comm _ t.stride] at h2
  dsimp only
  omega

/-- The scales: lane `lane` writes `sx[lane]`, the scale of half `lane & 1` of line `lane >> 1`. Each
of the `2 * rows` places has one such lane. -/
theorem scale_loaded (t : Tile) (h : t.Good) {r g : Nat} (hr : r < t.rows) (hg : g < 2) :
    2 * r + g < t.lanes ∧ (2 * r + g) / 2 = r ∧ (2 * r + g) % 2 = g := by
  have := h.lanes_load
  omega

/-! ## Storage

`k` is a multiple of 64, and of 128 for weights with a scale for 128 values (`Ops::takes`). -/

private theorem mul_div_exact {row k d : Nat} (h : k % d = 0) : row * (k / d) * d = row * k := by
  have := Nat.div_add_mod k d
  rw [h, Nat.add_zero, Nat.mul_comm] at this
  rw [Nat.mul_assoc, this]

/-- `read_x` and `read_w`: `m` rows of `k / 16` places of 16 codes. -/
theorem codes_read_lt {m k row at' part : Nat} (hk : k % 64 = 0) (ha : at' % 64 = 0)
    (hrow : row < m) (hat : at' < k) (hp : part < 4) :
    row * (k >>> 4) + (at' >>> 4) + part < m * (k >>> 4) := by
  simp only [Nat.shiftRight_eq_div_pow, Nat.reducePow]
  have := flat_lt (a := row) (b := at' / 16 + part) (width := k / 16) hrow (by omega)
  omega

/-- `read_sx`: a scale for each 32 activations. -/
theorem x_scale_read_lt {m k row at' g : Nat} (hk : k % 64 = 0) (ha : at' % 64 = 0)
    (hrow : row < m) (hat : at' < k) (hg : g < 2) :
    row * (k >>> 5) + ((at' >>> 5) + g) < m * (k >>> 5) := by
  simp only [Nat.shiftRight_eq_div_pow, Nat.reducePow]
  exact flat_lt hrow (by omega)

/-- `read_sw`: a scale for each `2 ^ shift` weights. -/
theorem w_scale_read_lt {n k col at' g shift : Nat}
    (hshift : (shift = 5 ∧ k % 64 = 0) ∨ (shift = 7 ∧ k % 128 = 0)) (ha : at' % 64 = 0)
    (hcol : col < n) (hat : at' < k) (hg : g < 2) :
    col * (k >>> shift) + ((at' + 32 * g) >>> shift) < n * (k >>> shift) := by
  rcases hshift with ⟨rfl, hk⟩ | ⟨rfl, hk⟩ <;>
    simp only [Nat.shiftRight_eq_div_pow, Nat.reducePow] <;>
    exact flat_lt hcol (by omega)

/-- Value `i` of half `g` of the 64 values from `at'` on is byte `i % 4` of word `i / 4 % 4` of the place
`2 * g + i / 16` that a lane loads: the flat place `row * k + at' + 32 * g + i` of the code. -/
theorem code_place {k row at' g i : Nat} (hk : k % 64 = 0) (ha : at' % 64 = 0) (hg : g < 2)
    (hi : i < 32) :
    2 * g + i / 16 < 4 ∧
      4 * (4 * (row * (k >>> 4) + (at' >>> 4) + (2 * g + i / 16)) + i / 4 % 4) + i % 4 =
        row * k + (at' + 32 * g + i) := by
  simp only [Nat.shiftRight_eq_div_pow, Nat.reducePow]
  have := mul_div_exact (row := row) (show k % 16 = 0 by omega)
  omega

/-- Word `j` of place `at'` of a buffer with the codes `b`. -/
def stored (b : Nat → BitVec 8) (at' j : Nat) : BitVec 32 := pack4 fun i => b (4 * (4 * at' + j) + i)

/-- **From the buffers to the number**: `dots` of the two places of a row and the two of a column, as
`products` reads them, is the plain dot of the 32 codes of that row and that column. -/
theorem loaded_dot (x w : Nat → BitVec 8) {k row col at' g : Nat} (hk : k % 64 = 0)
    (ha : at' % 64 = 0) (hx : ∀ i, i < 32 → -127 ≤ (x (row * k + (at' + 32 * g) + i)).toInt) :
    let px := row * (k >>> 4) + (at' >>> 4) + 2 * g
    let pw := col * (k >>> 4) + (at' >>> 4) + 2 * g
    (dots (stored x px) (stored x (px + 1)) (stored w pw) (stored w (pw + 1))).toInt =
      plainDot (fun i => x (row * k + (at' + 32 * g) + i)) (fun i => w (col * k + (at' + 32 * g) + i))
        32 := by
  have hplace : ∀ (b : Nat → BitVec 8) (r : Nat),
      stored b (r * (k >>> 4) + (at' >>> 4) + 2 * g) =
          word (fun i => b (r * k + (at' + 32 * g) + i)) ∧
        stored b (r * (k >>> 4) + (at' >>> 4) + 2 * g + 1) =
          fun j => word (fun i => b (r * k + (at' + 32 * g) + i)) (4 + j) := by
    intro b r
    simp only [Nat.shiftRight_eq_div_pow, Nat.reducePow]
    have := mul_div_exact (row := r) (show k % 16 = 0 by omega)
    constructor <;> funext j <;> unfold stored word <;> congr 1 <;> funext i <;> congr 1 <;> omega
  dsimp only
  rw [(hplace x row).1, (hplace x row).2, (hplace w col).1, (hplace w col).2]
  exact (dots_exact _ _ hx).1

/-- The 32 products of one sum have the same scales: those of its first value. -/
theorem one_scale_for_32 {at' g i shift : Nat} (hs : shift = 5 ∨ shift = 7) (ha : at' % 64 = 0)
    (hi : i < 32) :
    (at' + 32 * g + i) >>> 5 = (at' >>> 5) + g ∧
      (at' + 32 * g + i) >>> shift = (at' + 32 * g) >>> shift := by
  rcases hs with rfl | rfl <;> simp only [Nat.shiftRight_eq_div_pow, Nat.reducePow] <;> omega

/-- Every value below `k` is in one step of the loop, one half and one of 32. -/
theorem steps_cover {k kk : Nat} (hk : k % 64 = 0) (h : kk < k) :
    let at' := kk / 64 * 64
    let g := kk % 64 / 32
    let i := kk % 32
    at' < k ∧ at' % 64 = 0 ∧ g < 2 ∧ i < 32 ∧ at' + 32 * g + i = kk := by
  dsimp only
  omega

/-! ## Outputs -/

/-- **Each row of the matrix is made once**: by one of the `ceil(m / rows)` workgroups of a column, one
line of lanes and one of the rows of a lane. The columns are the same with `n`. -/
theorem output_once (t : Tile) (h : t.Good) (c : Bool) {m row : Nat} (hrow : row < m) :
    let group := row / t.rows
    let q := row % t.rows / (t.width c)
    let l := row % t.rows % (t.width c)
    group < (m + (t.rows - 1)) / t.rows ∧ q < t.each c ∧ l < (t.width c) ∧
      group * t.rows + (q * (t.width c) + l) = row ∧
      ∀ group' q' l', q' < t.each c → l' < (t.width c) → group' * t.rows + (q' * (t.width c) + l') = row →
        group' = group ∧ q' = q ∧ l' = l := by
  obtain ⟨hside, shape⟩ := h.axis c
  have hrows := h.rows_pos
  have hdiv := Nat.div_add_mod row t.rows
  have hmod := Nat.mod_lt row hrows
  have hdiv' := Nat.div_add_mod (row % t.rows) (t.width c)
  have hmod' := Nat.mod_lt (row % t.rows) hside
  have hq : row % t.rows / (t.width c) < t.each c := (Nat.div_lt_iff_lt_mul hside).2 (by rw [shape]; exact hmod)
  rw [Nat.mul_comm] at hdiv hdiv'
  have hback : row / t.rows * t.rows + (row % t.rows / (t.width c) * (t.width c) + row % t.rows % (t.width c)) = row := by
    omega
  refine ⟨?_, hq, hmod', hback, ?_⟩
  · refine (Nat.le_div_iff_mul_le hrows).2 ?_
    rw [Nat.succ_mul]
    omega
  · intro group' q' l' hq' hl' heq
    have ha := flat_lt hq' hl'
    have hb := flat_lt hq hmod'
    rw [shape] at ha hb
    have h1 := flat_inj ha hb (heq.trans hback.symm)
    have h2 := flat_inj hl' hmod' h1.2
    exact ⟨h1.1, h2.1, h2.2⟩

/-- The writes of `y` (and `bias`, with `col < n`): in bounds, and one place for each output. -/
theorem y_write {m n row col : Nat} (hrow : row < m) (hcol : col < n) :
    row * n + col < m * n ∧
      ∀ row' col', col' < n → row' * n + col' = row * n + col → row' = row ∧ col' = col :=
  ⟨flat_lt hrow hcol, fun _ _ hcol' heq => flat_inj hcol' hcol heq⟩

/-- The row guard precedes the multiplication. A padded column can alias the
next row even if its flat address fits, so check both axes independently. -/
def storeIndex (m n row col : Nat) : Option Nat :=
  if row ≥ m then none else if col < n then some (row * n + col) else none

theorem store_exact (m n row col atIdx : Nat) :
    storeIndex m n row col = some atIdx ↔
      row < m ∧ col < n ∧ atIdx = row * n + col := by
  unfold storeIndex
  by_cases hr : row < m <;> by_cases hc : col < n <;> simp [hr, hc, Nat.not_le, eq_comm]

/-- Neither the row offset nor the final addition wraps in a u32 output buffer. -/
theorem store_no_wrap {m n row col atIdx : Nat} (fits : m * n ≤ 2^32)
    (write : storeIndex m n row col = some atIdx) :
    row * n < 2^32 ∧ atIdx < 2^32 := by
  obtain ⟨hr, hc, rfl⟩ := (store_exact ..).mp write
  have bound := Nat.lt_of_lt_of_le (y_write hr hc).1 fits
  exact ⟨Nat.lt_of_le_of_lt (Nat.le_add_right _ _) bound, bound⟩

/-! ## The quantizer -/

/-- Lanes of a workgroup of `quantize_int8`, lanes of a group of 32 values, and groups. -/
def QUANT_LANES : Nat := 128
def GROUP_LANES : Nat := 8
def QUANT_GROUPS : Nat := QUANT_LANES / GROUP_LANES

/-- Each word of 4 codes is written by one lane of one of the `ceil(groups / 16)` workgroups, from the
activations at the same place: `group * 8 + sub`. -/
theorem quantized_once {groups at' : Nat} (h : at' < groups * GROUP_LANES) :
    let wid := at' / QUANT_LANES
    let lane := at' % QUANT_LANES
    let group := fun wid lane => wid * QUANT_GROUPS + lane >>> 3
    wid < (groups + (QUANT_GROUPS - 1)) / QUANT_GROUPS ∧ lane < QUANT_LANES ∧
      group wid lane < groups ∧ group wid lane * GROUP_LANES + (lane &&& 7) = at' ∧
      ∀ wid' lane', lane' < QUANT_LANES →
        group wid' lane' * GROUP_LANES + (lane' &&& 7) = at' → wid' = wid ∧ lane' = lane := by
  have hand : ∀ n, n &&& 7 = n % 8 := fun n => Nat.and_two_pow_sub_one_eq_mod n 3
  simp only [hand, Nat.shiftRight_eq_div_pow, Nat.reducePow]
  dsimp only [QUANT_LANES, GROUP_LANES, QUANT_GROUPS] at *
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  intro wid' lane' h1 h2
  omega

/-- The eight places that a lane reads of `smem` are those of the lanes of its own group, so all lanes
of a group have the same scale. -/
theorem group_maximum {lane j : Nat} (hl : lane < QUANT_LANES) (hj : j < GROUP_LANES) :
    let place := ((lane >>> 3) <<< 3) + j
    place < QUANT_LANES ∧ place >>> 3 = lane >>> 3 := by
  simp only [Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq, Nat.reducePow]
  dsimp only [QUANT_LANES, GROUP_LANES] at *
  omega

/-- The groups of `m` rows of `k` values have exactly those values. -/
theorem quantizer_covers {m k : Nat} (hk : k % 64 = 0) :
    m * (k >>> 5) * GROUP_LANES * 4 = m * k := by
  simp only [Nat.shiftRight_eq_div_pow, Nat.reducePow, GROUP_LANES]
  have := mul_div_exact (row := m) (show k % 32 = 0 by omega)
  omega

end Trit.Int8Gpu
