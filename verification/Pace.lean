import Std

namespace Trit.Pace

/-! The shares of work that threads get from their measured speeds (`divide`, `Seen::plan` and
`Seen::part` in `src/cpu/pace.rs`, `Worker::aligned_range` in `src/cpu/team.rs`).

The code computes the first guess of each share and the choice of the next thread in `f32`. Here the
guess is **any** list of numbers and the choice **any** thread, so nothing is assumed about speeds or
about rounding: they can be zero, infinite, or not a number. -/

/-! ## Cuts: where the part of each thread starts, and the end -/

/-- `x` is a unit of the part of `rank`: `starts[rank]..starts[rank + 1]`. -/
def InPart (cut : Nat → Nat) (rank x : Nat) : Prop := cut rank ≤ x ∧ x < cut (rank + 1)

/-- Cuts of `total` units for `ranks` threads: they begin at 0, never go back, and end at `total`. -/
structure Cuts (cut : Nat → Nat) (ranks total : Nat) : Prop where
  first : cut 0 = 0
  last : cut ranks = total
  step : ∀ rank, rank < ranks → cut rank ≤ cut (rank + 1)

theorem Cuts.mono {cut : Nat → Nat} {ranks total : Nat} (h : Cuts cut ranks total)
    {a b : Nat} (hab : a ≤ b) (hb : b ≤ ranks) : cut a ≤ cut b := by
  induction b with
  | zero => rw [show a = 0 by omega]; exact Nat.le_refl _
  | succ b ih =>
    by_cases ha : a = b + 1
    · rw [ha]; exact Nat.le_refl _
    · exact Nat.le_trans (ih (by omega) (by omega)) (h.step b (by omega))

/-- **Every unit is in the part of exactly one thread**, for any cuts that never go back. -/
theorem Cuts.covers {cut : Nat → Nat} {ranks total : Nat} (h : Cuts cut ranks total)
    (x : Nat) (hx : x < total) :
    ∃ rank, rank < ranks ∧ InPart cut rank x ∧
      ∀ other, other < ranks → InPart cut other x → other = rank := by
  have hfind : ∀ n, n ≤ ranks → x < cut n → ∃ rank, rank < n ∧ InPart cut rank x := by
    intro n
    induction n with
    | zero => intro _ hlt; rw [h.first] at hlt; omega
    | succ n ih =>
      intro hn hlt
      by_cases hx : x < cut n
      · obtain ⟨rank, hr, hin⟩ := ih (by omega) hx
        exact ⟨rank, by omega, hin⟩
      · exact ⟨n, by omega, by unfold InPart; omega⟩
  obtain ⟨rank, hr, hin⟩ := hfind ranks (Nat.le_refl _) (by rw [h.last]; exact hx)
  refine ⟨rank, hr, hin, ?_⟩
  intro other ho hin'
  unfold InPart at hin hin'
  by_cases h1 : other < rank
  · have := h.mono (show other + 1 ≤ rank by omega) (by omega); omega
  by_cases h2 : rank < other
  · have := h.mono (show rank + 1 ≤ other by omega) (by omega); omega
  omega

/-- No thread gets a unit outside the total, and the parts are in the order of the threads. -/
theorem Cuts.inside_and_in_order {cut : Nat → Nat} {ranks total : Nat} (h : Cuts cut ranks total)
    {a b x y : Nat} (hb : b < ranks) (hx : InPart cut a x) (hy : InPart cut b y) :
    y < total ∧ (a < b → x < y) := by
  unfold InPart at hx hy
  constructor
  · have := h.mono (show b + 1 ≤ ranks by omega) (Nat.le_refl _)
    rw [h.last] at this
    omega
  · intro hab
    have := h.mono (show a + 1 ≤ b by omega) (by omega)
    omega

/-- The cuts are stored in `u32`: that keeps them, because `totals` holds the total in a `u32`. -/
theorem Cuts.fit_u32 {cut : Nat → Nat} {ranks total : Nat} (h : Cuts cut ranks total)
    (htotal : total < 2 ^ 32) (rank : Nat) (hr : rank ≤ ranks) : cut rank % 2 ^ 32 = cut rank := by
  have := h.mono hr (Nat.le_refl _)
  rw [h.last] at this
  exact Nat.mod_eq_of_lt (by omega)

/-! ## Equal shares -/

/-- `rank * total / ranks`, of `plan` with even speeds and of a team without a pace. -/
def evenCut (ranks total rank : Nat) : Nat := rank * total / ranks

theorem even_cuts (ranks total : Nat) (hr : 0 < ranks) : Cuts (evenCut ranks total) ranks total where
  first := by simp [evenCut]
  last := by simp [evenCut, Nat.mul_div_cancel_left total hr]
  step rank _ := (Nat.le_div_iff_mul_le hr).2
    (Nat.le_trans (Nat.div_mul_le_self _ _) (Nat.mul_le_mul_right total (by omega)))

/-! ## Shares that follow the speeds -/

/-- `units.iter().sum()`. (This, and `reaches` below, are recursions of their own: for `List.sum` and
`List.any` the compiler of Lean adds axioms, and the audit allows none.) -/
def sum : List Nat → Nat
  | [] => 0
  | u :: rest => u + sum rest

/-- `units[at] = f(units[at])`. -/
def change (f : Nat → Nat) : List Nat → Nat → List Nat
  | [], _ => []
  | u :: rest, 0 => f u :: rest
  | u :: rest, at' + 1 => u :: change f rest at'

/-- Whether a share is `u` or more. -/
def reaches (u : Nat) : List Nat → Bool
  | [] => false
  | v :: rest => u ≤ v || reaches u rest

/-- The last of the largest shares, as `max_by_key` finds it. -/
def most : List Nat → Nat
  | [] => 0
  | u :: rest => if reaches u rest then most rest + 1 else 0

theorem change_length (f : Nat → Nat) (units : List Nat) (at' : Nat) :
    (change f units at').length = units.length := by
  induction units generalizing at' with
  | nil => rfl
  | cons u rest ih => cases at' <;> simp [change, ih]

theorem change_sum (f : Nat → Nat) (units : List Nat) (at' : Nat) (h : at' < units.length) :
    sum (change f units at') + units[at'] = sum units + f units[at'] := by
  induction units generalizing at' with
  | nil => simp at h
  | cons u rest ih =>
    cases at' with
    | zero => simp only [change, sum, List.getElem_cons_zero]; omega
    | succ at' =>
      have := ih at' (by simpa using h)
      simp only [change, sum, List.getElem_cons_succ]
      omega

private theorem reaches_iff (u : Nat) (units : List Nat) :
    reaches u units = true ↔ ∃ v ∈ units, u ≤ v := by
  induction units with
  | nil => simp [reaches]
  | cons v rest ih => simp [reaches, ih]

theorem most_spec (units : List Nat) (h : units ≠ []) :
    ∃ hm : most units < units.length, ∀ u ∈ units, u ≤ units[most units] := by
  induction units with
  | nil => contradiction
  | cons u rest ih =>
    unfold most
    by_cases hany : reaches u rest = true
    · have hne : rest ≠ [] := by intro he; simp [he, reaches] at hany
      obtain ⟨hm, hle⟩ := ih hne
      simp only [hany, ↓reduceIte, List.length_cons, List.getElem_cons_succ]
      refine ⟨by omega, ?_⟩
      intro v hv
      rcases List.mem_cons.1 hv with rfl | hv
      · obtain ⟨w, hw, hle'⟩ := (reaches_iff _ _).1 hany
        exact Nat.le_trans hle' (hle w hw)
      · exact hle v hv
    · simp only [hany, Bool.false_eq_true, ↓reduceIte, List.length_cons, List.getElem_cons_zero]
      refine ⟨by omega, ?_⟩
      intro v hv
      rcases List.mem_cons.1 hv with rfl | hv
      · exact Nat.le_refl _
      · have : ¬ u ≤ v := fun hle => hany ((reaches_iff _ _).2 ⟨v, hv, hle⟩)
        omega

private theorem sum_zero_of_all_zero (units : List Nat) (h : ∀ u ∈ units, u ≤ 0) :
    sum units = 0 := by
  induction units with
  | nil => rfl
  | cons u rest ih =>
    have h1 := h u (by simp)
    have h2 := ih fun v hv => h v (by simp [hv])
    simp only [sum]
    omega

/-- One turn of the loop that takes units back: with a sum above the total, the largest share is not
zero, so `-= 1` does not wrap, and the sum gets smaller by one. -/
theorem take_one (units : List Nat) (h : 0 < sum units) :
    sum (change (· - 1) units (most units)) + 1 = sum units := by
  have hne : units ≠ [] := by intro he; simp [he, sum] at h
  obtain ⟨hm, hle⟩ := most_spec units hne
  have hpos : 0 < units[most units] := by
    by_cases hz : units[most units] = 0
    · rw [hz] at hle
      have := sum_zero_of_all_zero units hle
      omega
    · omega
  have := change_sum (· - 1) units (most units) hm
  omega

/-- `while units.iter().sum() > total { units[most] -= 1 }`. That Lean accepts it proves that the loop
ends. -/
def takeBack (total : Nat) (units : List Nat) : List Nat :=
  if h : total < sum units then takeBack total (change (· - 1) units (most units)) else units
termination_by sum units - total
decreasing_by
  have := take_one units (by omega)
  omega

/-- `for _ in units.iter().sum()..total { units[next] += 1 }`. `next` is the thread that would end
first: in the code a comparison of floats, here any function. -/
def topUp (next : List Nat → Nat) : Nat → List Nat → List Nat
  | 0, units => units
  | n + 1, units => topUp next n (change (· + 1) units (next units))

/-- `divide`, from the first guess: in the code `(total as f32 * speed / all) as usize`. -/
def divide (total : Nat) (guess : List Nat) (next : List Nat → Nat) : List Nat :=
  let units := takeBack total guess
  topUp next (total - sum units) units

theorem takeBack_spec (total : Nat) (units : List Nat) :
    sum (takeBack total units) ≤ total ∧ (takeBack total units).length = units.length ∧
      (sum units ≤ total → takeBack total units = units) := by
  induction units using takeBack.induct total with
  | case1 units h ih =>
    rw [takeBack, dif_pos h]
    exact ⟨ih.1, by rw [ih.2.1, change_length], by omega⟩
  | case2 units h =>
    rw [takeBack, dif_neg h]
    exact ⟨by omega, rfl, fun _ => rfl⟩

private theorem topUp_spec (next : List Nat → Nat) (hnext : ∀ u, u ≠ [] → next u < u.length)
    (n : Nat) (units : List Nat) (hne : units ≠ []) :
    sum (topUp next n units) = sum units + n ∧ (topUp next n units).length = units.length := by
  induction n generalizing units with
  | zero => exact ⟨rfl, rfl⟩
  | succ n ih =>
    have hlen := change_length (· + 1) units (next units)
    have hne' : change (· + 1) units (next units) ≠ [] := by
      intro he
      rw [he] at hlen
      exact hne (List.length_eq_zero_iff.1 hlen.symm)
    have hsum := change_sum (· + 1) units (next units) (hnext units hne)
    have := ih _ hne'
    unfold topUp
    omega

/-- **The shares add up to the total and there is one for each thread**, for any first guess and any
choice of the next thread: so for any speeds, and for any error of the floats. -/
theorem divide_spec (total : Nat) (guess : List Nat) (next : List Nat → Nat) (hne : guess ≠ [])
    (hnext : ∀ u, u ≠ [] → next u < u.length) :
    sum (divide total guess next) = total ∧ (divide total guess next).length = guess.length := by
  have h := takeBack_spec total guess
  have hne' : takeBack total guess ≠ [] := by
    intro he
    rw [he] at h
    exact hne (List.length_eq_zero_iff.1 h.2.1.symm)
  have := topUp_spec next hnext (total - sum (takeBack total guess)) _ hne'
  unfold divide
  dsimp only
  omega

/-- The running sum that `plan` stores: `at` before each share, and after the last one. -/
def sumCut (units : List Nat) (rank : Nat) : Nat := sum (units.take rank)

private theorem sum_take_succ (units : List Nat) (rank : Nat) (h : rank < units.length) :
    sum (units.take (rank + 1)) = sum (units.take rank) + units[rank] := by
  induction units generalizing rank with
  | nil => simp at h
  | cons u rest ih =>
    cases rank with
    | zero => simp [sum]
    | succ rank =>
      have := ih rank (by simpa using h)
      simp only [List.take_succ_cons, sum, List.getElem_cons_succ, this]
      omega

theorem sum_cuts (units : List Nat) : Cuts (sumCut units) units.length (sum units) where
  first := by simp [sumCut, sum]
  last := by simp [sumCut]
  step rank h := by
    unfold sumCut
    rw [sum_take_succ units rank h]
    omega

/-- **`plan` gives every unit to exactly one thread**, in order, for any speeds: a thread that is very
slow, or whose speed is zero, can get no units, and another one then has them. -/
theorem plan_covers (total : Nat) (guess : List Nat) (next : List Nat → Nat) (hne : guess ≠ [])
    (hnext : ∀ u, u ≠ [] → next u < u.length) :
    Cuts (sumCut (divide total guess next)) guess.length total := by
  have h := divide_spec total guess next hne hnext
  have := sum_cuts (divide total guess next)
  rwa [h.1, h.2] at this

/-- The part of a thread is as long as its share. -/
theorem part_length (units : List Nat) (rank : Nat) (h : rank < units.length) :
    sumCut units (rank + 1) - sumCut units rank = units[rank] := by
  unfold sumCut
  rw [sum_take_succ units rank h]
  omega

/-! ## Parts in blocks -/

/-- `aligned_range`: a cut of the blocks, times the size of a block, and not past the total. -/
def alignedCut (cut : Nat → Nat) (align total rank : Nat) : Nat := min (cut rank * align) total

/-- Cuts of the blocks (`total.div_ceil(align)` of them) give cuts of the units. -/
theorem aligned_cuts {cut : Nat → Nat} {ranks align total : Nat} (ha : 0 < align)
    (h : Cuts cut ranks ((total + (align - 1)) / align)) :
    Cuts (alignedCut cut align total) ranks total where
  first := by simp [alignedCut, h.first]
  last := by
    have h1 := Nat.div_add_mod (total + (align - 1)) align
    have h2 := Nat.mod_lt (total + (align - 1)) ha
    have h3 := Nat.mul_comm align ((total + (align - 1)) / align)
    unfold alignedCut
    rw [h.last]
    omega
  step rank hr := by
    have := Nat.mul_le_mul_right align (h.step rank hr)
    unfold alignedCut
    omega

/-- Each part starts and ends between two blocks, or at the end of the units: two threads never have
units of the same block. -/
theorem aligned_cut_on_block (cut : Nat → Nat) (align total rank : Nat) :
    alignedCut cut align total rank % align = 0 ∨ alignedCut cut align total rank = total := by
  unfold alignedCut
  by_cases h : cut rank * align ≤ total
  · left; rw [Nat.min_eq_left h, Nat.mul_mod_left]
  · right; omega

end Trit.Pace
