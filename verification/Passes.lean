import Std

namespace Trit.Passes

/-! The subsampler of Parakeet on a GPU runs in passes (`passes` in `src/gpu/transducer.rs`): each one reads a
part of the features and gives up to 128 rows of the encoder. Three convolutions of width 3 and stride 2
stand between them, so a row depends on frames before and after its own, and a pass reads some more. -/

/-- Encoder rows that one pass gives. -/
def ROWS : Nat := 128
/-- Encoder rows before those of a pass, which only fill the edge. -/
def BEFORE : Nat := 2

/-- `out_len` of `src/models/parts/fastconformer.rs`: the rows of a convolution over `n`. -/
def outLen (n pad : Nat) : Nat := if n + pad < 2 then 0 else (n + pad - 2) / 2 + 1

/-- The encoder rows of `frames` frames: `Subsampler::rows`. -/
def rowsOf (frames pad : Nat) : Nat := outLen (outLen (outLen frames pad) pad) pad

structure Pass where
  /-- The first frame that it reads, and how many. -/
  frame : Nat
  frames : Nat
  /-- The first row that it gives, how many, and the rows before them that it leaves out. -/
  row : Nat
  rows : Nat
  before : Nat

/-- Pass `i` of `passes(frames, rows)`. -/
def pass (frames rows i : Nat) : Pass :=
  let row := i * ROWS
  let before := min row BEFORE
  let frame := 8 * (row - before)
  { frame
    frames := (if rows ≤ row + ROWS then frames else 8 * (row + ROWS)) - frame
    row
    rows := min ROWS (rows - row)
    before }

/-- `(0..rows).step_by(ROWS)`. -/
def count (rows : Nat) : Nat := (rows + (ROWS - 1)) / ROWS

/-- **Every encoder row is given by one pass, and by no other.** -/
theorem every_row_once (frames rows r : Nat) (h : r < rows) :
    let i := r / ROWS
    i < count rows ∧ (pass frames rows i).row ≤ r ∧
      r < (pass frames rows i).row + (pass frames rows i).rows ∧
      ∀ j, (pass frames rows j).row ≤ r → r < (pass frames rows j).row + (pass frames rows j).rows →
        j = i := by
  dsimp only [pass, count, ROWS]
  refine ⟨by omega, by omega, by omega, ?_⟩
  intro j h1 h2
  omega

/-! ## Convolutions -/

/-- A row of a convolution of width 3 and stride 2 over `n` rows, with `pad` rows of zeros before them: a
function `g` of the rows `2 * i - pad`, the next one and the one after it. A row outside is `none`. The
shaders do the same: `ih = 2 * oh + dt - pad`, and no value when it is not in `0..h`. -/
def conv {A B : Type} (g : Option A → Option A → Option A → B) (n pad : Nat) (x : Int → Option A) :
    Int → Option B := fun i =>
  if 0 ≤ i ∧ i < outLen n pad then
    some (g (x (2 * i - pad)) (x (2 * i - pad + 1)) (x (2 * i - pad + 2)))
  else none

/-- `n` frames, and nothing around them. -/
def framesOf {F : Type} (n : Nat) (x : Nat → F) : Int → Option F := fun j =>
  if 0 ≤ j ∧ j < n then some (x j.toNat) else none

/-- The three convolutions, with any weights and activations (a product for each row between them is part
of the functions). -/
def subsample {F A B C : Type} (g₁ : Option F → Option F → Option F → A)
    (g₂ : Option A → Option A → Option A → B) (g₃ : Option B → Option B → Option B → C)
    (n pad : Nat) (x : Nat → F) : Int → Option C :=
  conv g₃ (outLen (outLen n pad) pad) pad
    (conv g₂ (outLen n pad) pad (conv g₁ n pad (framesOf n x)))

/-- The rows of a part are those of the whole, `off` further on, from `lo` on and below `hi`. -/
private def Agree {A : Type} (whole part : Int → Option A) (off lo hi : Int) : Prop :=
  ∀ i, lo ≤ i → i < hi → part i = whole (off + i)

private theorem conv_agree {A B : Type} (g : Option A → Option A → Option A → B) {n m pad : Nat}
    {whole part : Int → Option A} {off lo hi lo' hi' : Int}
    (h : Agree whole part (2 * off) lo hi) (hlo : lo ≤ 2 * lo' - pad) (hhi : 2 * (hi' - 1) - pad + 2 < hi)
    (hrange : ∀ i : Int, lo' ≤ i → i < hi' →
      ((0 ≤ i ∧ i < outLen m pad) ↔ (0 ≤ off + i ∧ off + i < outLen n pad))) :
    Agree (conv g n pad whole) (conv g m pad part) off lo' hi' := by
  intro i h1 h2
  have ha := h (2 * i - pad) (by omega) (by omega)
  have hb := h (2 * i - pad + 1) (by omega) (by omega)
  have hc := h (2 * i - pad + 2) (by omega) (by omega)
  unfold conv
  rw [ha, hb, hc]
  have hr := hrange i h1 h2
  rw [show 2 * off + (2 * i - (pad : Int)) = 2 * (off + i) - pad by omega,
    show 2 * off + (2 * i - (pad : Int) + 1) = 2 * (off + i) - pad + 1 by omega,
    show 2 * off + (2 * i - (pad : Int) + 2) = 2 * (off + i) - pad + 2 by omega]
  by_cases hc' : 0 ≤ i ∧ i < outLen m pad
  · rw [if_pos hc', if_pos (hr.1 hc')]
  · rw [if_neg hc', if_neg fun hw => hc' (hr.2 hw)]

/-- `out_len` for the two paddings that `Subsampler::new` takes. -/
private theorem outLen_one (n : Nat) : outLen n 1 = (n + 1) / 2 := by
  unfold outLen; split <;> omega

private theorem outLen_two (n : Nat) : outLen n 2 = n / 2 + 1 := by
  unfold outLen; split <;> omega

/-- **The rows of all passes are the rows of one pass over the whole window**: for both paddings (1, and 2
of a causal model), any number of frames, the first pass, the last one, and those between them. The
functions of the convolutions can be any. `at'` is the row in the pass, after the `before` rows that the
pass leaves out.

`buffer` has the frames of the window, and after them what a longer window left there. A pass of a causal
model can read up to 6 of these: 1,018 to 1,023 frames give 129 rows, so the first pass takes 1,024
frames. No row that the pass gives depends on them. -/
theorem pass_rows {F A B C : Type} (g₁ : Option F → Option F → Option F → A)
    (g₂ : Option A → Option A → Option A → B) (g₃ : Option B → Option B → Option B → C)
    (frames pad i at' : Nat) (x buffer : Nat → F) (hx : ∀ j, j < frames → buffer j = x j) (hpad : pad = 1 ∨ pad = 2)
    (hi : i * ROWS < rowsOf frames pad) (ha : at' < (pass frames (rowsOf frames pad) i).rows) :
    let p := pass frames (rowsOf frames pad) i
    p.frame + p.frames ≤ frames + 6 * (pad - 1) ∧
      subsample g₁ g₂ g₃ p.frames pad (fun j => buffer (p.frame + j)) (p.before + at' : Nat) =
        subsample g₁ g₂ g₃ frames pad x (p.row + at' : Nat) ∧
      p.row + at' < rowsOf frames pad ∧ p.before + at' < rowsOf p.frames pad := by
  dsimp only
  generalize hrows : rowsOf frames pad = rows at *
  obtain ⟨p, hp⟩ : ∃ p, p = pass frames rows i := ⟨_, rfl⟩
  rw [← hp] at ha ⊢
  -- `k` rows of the encoder come before the first one that the pass computes.
  obtain ⟨k, hk⟩ : ∃ k, k = i * ROWS - min (i * ROWS) BEFORE := ⟨_, rfl⟩
  have hframe : p.frame = 8 * k := by rw [hp, hk]; rfl
  have hrow : p.row = k + p.before := by rw [hp, hk]; dsimp only [pass, BEFORE]; omega
  have hplace : p.row = i * ROWS := by rw [hp]; rfl
  have hedge : k = 0 ∧ p.before = 0 ∨ p.before = 2 := by
    rw [hp, hk]; dsimp only [pass, BEFORE, ROWS]; omega
  have hend : p.frames = frames - 8 * k ∧ rows ≤ k + p.before + 128 ∨
      p.frames = 8 * (p.before + 128) ∧ k + p.before + 128 < rows := by
    rw [hp, hk]; dsimp only [pass, BEFORE, ROWS]; split <;> omega
  have hcount : p.rows ≤ 128 ∧ p.row + p.rows ≤ rows := by
    rw [hp]; dsimp only [pass]; dsimp only [ROWS] at *; omega
  clear hp hk
  generalize p.before = before at *
  generalize p.frames = m at *
  rw [hframe, hrow]
  rw [hrow] at hplace hcount
  -- The lengths of the three levels, of the whole window and of the pass.
  have hlen : ∀ n, outLen n pad = (n + pad) / 2 := by
    intro n
    rcases hpad with rfl | rfl
    · exact outLen_one n
    · rw [outLen_two]; omega
  unfold rowsOf at hrows ⊢
  have a1 := hlen frames
  have a2 := hlen (outLen frames pad)
  have a3 := hlen (outLen (outLen frames pad) pad)
  have b1 := hlen m
  have b2 := hlen (outLen m pad)
  have b3 := hlen (outLen (outLen m pad) pad)
  have hpad' : 1 ≤ pad ∧ pad ≤ 2 := by omega
  have hfit : 8 * k + m ≤ frames + 6 * (pad - 1) := by
    rcases hpad with rfl | rfl <;> omega
  -- In each level, the first row that has all it reads, and the one after the last.
  obtain ⟨l0, l1, l2, hl⟩ : ∃ l0 l1 l2 : Int,
      (k = 0 ∧ l0 = -20 ∧ l1 = -9 ∧ l2 = -3) ∨ (before = 2 ∧ l0 = 0 ∧ l1 = 1 ∧ l2 = 2) := by
    rcases hedge with h | h
    · exact ⟨-20, -9, -3, Or.inl ⟨h.1, rfl, rfl, rfl⟩⟩
    · exact ⟨0, 1, 2, Or.inr ⟨h, rfl, rfl, rfl⟩⟩
  obtain ⟨h0, h1, h2, hh⟩ : ∃ h0 h1 h2 : Int,
      (m = frames - 8 * k ∧ h0 = m + 16 ∧ h1 = outLen m pad + 4 ∧ h2 = outLen (outLen m pad) pad + 1) ∨
      (m = 8 * (before + 128) ∧ k + before + 128 < rows ∧ h0 = m - 6 * (pad - 1) ∧
        h1 = 4 * (before + 128) - 3 * (pad - 1) ∧ h2 = 2 * (before + 128) - (pad - 1)) := by
    rcases hend with h | h
    · exact ⟨_, _, _, Or.inl ⟨h.1, rfl, rfl, rfl⟩⟩
    · exact ⟨_, _, _, Or.inr ⟨h.1, h.2, rfl, rfl, rfl⟩⟩
  have agree0 : Agree (framesOf frames x) (framesOf m fun j => buffer (8 * k + j)) (8 * k : Nat) l0 h0 := by
    intro j hj1 hj2
    unfold framesOf
    by_cases hj : 0 ≤ j ∧ j < m
    · have hin : 8 * k + j.toNat < frames := by rcases hpad with rfl | rfl <;> omega
      rw [if_pos hj, if_pos (by omega)]
      show some (buffer (8 * k + j.toNat)) = _
      rw [hx _ hin]
      congr 2
      omega
    · rw [if_neg hj, if_neg (by rcases hpad with rfl | rfl <;> omega)]
  have agree1 := conv_agree g₁ (n := frames) (m := m) (pad := pad) (off := (4 * k : Nat))
    (lo' := l1) (hi' := h1) (by rwa [show ((8 * k : Nat) : Int) = 2 * (4 * k : Nat) by omega] at agree0)
    (by omega) (by rcases hpad with rfl | rfl <;> omega)
    (by intro i hi1 hi2; rcases hpad with rfl | rfl <;> omega)
  have agree2 := conv_agree g₂ (n := outLen frames pad) (m := outLen m pad) (pad := pad)
    (off := (2 * k : Nat)) (lo' := l2) (hi' := h2)
    (by rwa [show ((4 * k : Nat) : Int) = 2 * (2 * k : Nat) by omega] at agree1)
    (by omega) (by rcases hpad with rfl | rfl <;> omega)
    (by intro i hi1 hi2; rcases hpad with rfl | rfl <;> omega)
  have agree3 := conv_agree g₃ (n := outLen (outLen frames pad) pad)
    (m := outLen (outLen m pad) pad) (pad := pad) (off := (k : Nat)) (lo' := before)
    (hi' := before + at' + 1)
    (by rwa [show ((2 * k : Nat) : Int) = 2 * (k : Nat) by omega] at agree2)
    (by omega) (by rcases hpad with rfl | rfl <;> omega)
    (by intro i hi1 hi2; rcases hpad with rfl | rfl <;> omega)
  refine ⟨hfit, ?_, by omega, by rcases hpad with rfl | rfl <;> omega⟩
  have := agree3 (before + at' : Nat) (by omega) (by omega)
  unfold subsample
  rw [this]
  congr 1
  omega

/-- What a pass reads is in the buffer of the features, whose room is a multiple of 1,024 frames: 1,024, or
the next power of two when there are more. -/
theorem pass_in_buffer (frames pad i room : Nat) (hpad : pad = 1 ∨ pad = 2)
    (hi : i * ROWS < rowsOf frames pad) (hroom : frames ≤ room) (h1024 : room % 1024 = 0) :
    let p := pass frames (rowsOf frames pad) i
    p.frame + p.frames ≤ room := by
  unfold rowsOf at *
  dsimp only [pass, ROWS, BEFORE] at *
  rcases hpad with rfl | rfl
  · simp only [outLen_one] at *
    split <;> omega
  · simp only [outLen_two] at *
    split <;> omega

/-- The buffers `a` and `b` have room for the convolutions of a pass: `Subsampler::new` makes them for
`8 * (ROWS + BEFORE)` frames. -/
theorem pass_fits (frames pad i : Nat) (hpad : pad = 1 ∨ pad = 2)
    (hi : i * ROWS < rowsOf frames pad) :
    let p := pass frames (rowsOf frames pad) i
    outLen p.frames pad ≤ outLen (8 * (ROWS + BEFORE)) pad ∧
      outLen (outLen p.frames pad) pad ≤ outLen (outLen (8 * (ROWS + BEFORE)) pad) pad := by
  unfold rowsOf at *
  dsimp only [pass, ROWS, BEFORE] at *
  rcases hpad with rfl | rfl
  · simp only [outLen_one] at *
    split <;> omega
  · simp only [outLen_two] at *
    split <;> omega

/-- One row less before a pass is not enough for a causal model: row `before` of the last level reads
`2 * before - 2`, which reads one row before the first one that is right. -/
theorem two_rows_are_needed :
    let sum := fun a b c : Option Nat => a.getD 0 + 2 * b.getD 0 + 3 * c.getD 0
    let x := fun j : Nat => j % 7 + 1
    subsample sum sum sum 80 2 (fun j => x (8 * 4 + j)) 1 ≠ subsample sum sum sum 112 2 x (4 + 1) ∧
      subsample sum sum sum 80 2 (fun j => x (8 * 4 + j)) 2 = subsample sum sum sum 112 2 x (4 + 2) := by
  decide

end Trit.Passes
