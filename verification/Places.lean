import Std

namespace Trit.Places

/-! The cache of Whisper's decoder on Vulkan and DirectX 12 (`src/gpu/whisper_decoder.rs`). The keys and
values of a token stay at the place where its step wrote them, and a beam is a list of places
(`Work::rows`). A beam that splits copies nothing, so a step must not write where a beam still reads.

A place holds what the layers made of one token: a value of any type `V`, made by `make` from the values
of the tokens before it and the token. -/

/-- Rows of one window: beams, or tokens of a prompt chunk. -/
def ROWS : Nat := 5
/-- Words of metadata per active row in `state`: `(batch_slot, beam_slot, pos, hist_off)`. -/
def ROW_META_WORDS : Nat := 4

variable {V : Type} (make : List V → Nat → V)

/-- The values of the tokens of a text, each one from those before it: what a decoder computes that has
its own cache for each beam. -/
def valuesFrom : List V → List Nat → List V
  | before, [] => before
  | before, token :: rest => valuesFrom (before ++ [make before token]) rest

def values (text : List Nat) : List V := valuesFrom make [] text

/-- Reads the values at some places. -/
def readAll (cache : Nat → V) (places : List Nat) : List V := places.map cache

/-- A slot has the text `text`: its places hold the values of the tokens, the one of token `j` is one of
the `ROWS` places of position `j`. -/
structure Holds (cache : Nat → V) (places : List Nat) (text : List Nat) : Prop where
  reads : readAll cache places = values make text
  blocks : ∀ j (h : j < places.length), places[j] / ROWS = j

variable {make}

private theorem valuesFrom_append (before : List V) (a b : List Nat) :
    valuesFrom make before (a ++ b) = valuesFrom make (valuesFrom make before a) b := by
  induction a generalizing before with
  | nil => rfl
  | cons t rest ih => simp [valuesFrom, ih]

theorem values_concat (text : List Nat) (token : Nat) :
    values make (text ++ [token]) = values make text ++ [make (values make text) token] := by
  unfold values
  rw [valuesFrom_append]
  rfl

private theorem valuesFrom_length (before : List V) (text : List Nat) :
    (valuesFrom make before text).length = before.length + text.length := by
  induction text generalizing before with
  | nil => rfl
  | cons t rest ih => simp [valuesFrom, ih]; omega

private theorem valuesFrom_prefix (before : List V) (text : List Nat) :
    (valuesFrom make before text).take before.length = before := by
  induction text generalizing before with
  | nil => simp [valuesFrom]
  | cons t rest ih =>
    have h := congrArg (List.take before.length) (ih (before ++ [make before t]))
    rw [List.take_take] at h
    simpa [valuesFrom, Nat.min_eq_left] using h

/-- The first values of a text are those of its first tokens. -/
theorem values_take (text : List Nat) (n : Nat) (h : n ≤ text.length) :
    (values make text).take n = values make (text.take n) := by
  conv => lhs; rw [← List.take_append_drop n text]
  unfold values
  rw [valuesFrom_append]
  have hlen : (valuesFrom make [] (text.take n)).length = n := by
    rw [valuesFrom_length]; simp; omega
  have := valuesFrom_prefix (make := make) (valuesFrom make [] (text.take n)) (text.drop n)
  rwa [hlen] at this

theorem Holds.length {cache : Nat → V} {places text : List Nat} (h : Holds make cache places text) :
    places.length = text.length := by
  have := congrArg List.length h.reads
  simpa [readAll, values, valuesFrom_length] using this

/-- A slot that a search leaves can go back to its first `n` tokens: `rewind`, for the next temperature. -/
theorem Holds.first {cache : Nat → V} {places text : List Nat} (h : Holds make cache places text)
    (n : Nat) (hn : n ≤ places.length) : Holds make cache (places.take n) (text.take n) where
  reads := by
    rw [← values_take _ _ (by rw [← h.length]; exact hn), ← h.reads]
    simp [readAll, List.map_take]
  blocks j hj := by
    rw [List.getElem_take]
    exact h.blocks j (by simp at hj; omega)

/-! ## One pass of the decoder -/

/-- Row `i` of a pass: the places of the tokens before it, its own place, and its token. -/
structure Row where
  before : List Nat
  own : Nat
  token : Nat

/-- What a pass makes of the cache. In each layer all rows write first, and then each one reads the places
of its list. So a row can read what another row of the same pass wrote, and the values are those of the
cache after the pass. -/
structure Pass (make : List V → Nat → V) (cache cache' : Nat → V) (rows : List Row) : Prop where
  written : ∀ row ∈ rows, cache' row.own = make (readAll cache' row.before) row.token
  kept : ∀ place, (∀ row ∈ rows, row.own ≠ place) → cache' place = cache place

private theorem readAll_congr {cache cache' : Nat → V} {places : List Nat}
    (h : ∀ p ∈ places, cache' p = cache p) : readAll cache' places = readAll cache places := by
  unfold readAll
  exact List.map_congr_left h

private theorem block_of_mem {places : List Nat} (h : ∀ j (hj : j < places.length), places[j] / ROWS = j)
    {p : Nat} (hp : p ∈ places) : p / ROWS < places.length := by
  obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hp
  rw [h j hj]
  exact hj

private theorem blocks_concat {places : List Nat} {own : Nat}
    (h : ∀ j (hj : j < places.length), places[j] / ROWS = j) (ho : own / ROWS = places.length) :
    ∀ j (hj : j < (places ++ [own]).length), (places ++ [own])[j] / ROWS = j := by
  intro j hj
  rw [List.getElem_append]
  split
  · exact h j _
  · simp at hj ⊢; omega

/-! ## A step of the beams -/

/-- The row of beam `i`, which goes on from the first `seen` tokens of a slot with `places`:
`rows[i].push((seen * ROWS + i) as u32)`. -/
def beamRow (seen i : Nat) (places : List Nat) (token : Nat) : Row :=
  { before := places.take seen, own := seen * ROWS + i, token }

/-- What `step` makes of the slots: for each beam the places of its parent, and its token. -/
def beamRows (seen : Nat) : Nat → List (List Nat × Nat) → List Row
  | _, [] => []
  | i, (places, token) :: rest => beamRow seen i places token :: beamRows seen (i + 1) rest

private theorem mem_beamRows {seen i : Nat} {beams : List (List Nat × Nat)} {row : Row}
    (h : row ∈ beamRows seen i beams) : ∃ k, i ≤ k ∧ k < i + beams.length ∧ row.own = seen * ROWS + k := by
  induction beams generalizing i with
  | nil => simp [beamRows] at h
  | cons b rest ih =>
    rcases List.mem_cons.1 h with rfl | h
    · exact ⟨i, by omega, by simp, rfl⟩
    · obtain ⟨k, h1, h2, h3⟩ := ih h
      exact ⟨k, by omega, by simp; omega, h3⟩

private theorem beamRows_get {seen i : Nat} {beams : List (List Nat × Nat)} {k : Nat}
    (h : k < beams.length) :
    beamRow seen (i + k) beams[k].1 beams[k].2 ∈ beamRows seen i beams := by
  induction beams generalizing i k with
  | nil => simp at h
  | cons b rest ih =>
    cases k with
    | zero => simp [beamRows]
    | succ k =>
      have := ih (i := i + 1) (k := k) (by simpa using h)
      simp only [beamRows, List.getElem_cons_succ]
      rw [show i + (k + 1) = i + 1 + k by omega]
      exact List.mem_cons_of_mem _ this

/-- **No step writes a place that a live beam still reads**, when all beams of the step have the same
number of tokens: a slot with at most `seen` tokens reads the same as before. -/
theorem step_keeps {cache cache' : Nat → V} {seen : Nat} {beams : List (List Nat × Nat)}
    {places text : List Nat} (hbeams : beams.length ≤ ROWS)
    (hp : Pass make cache cache' (beamRows seen 0 beams)) (h : Holds make cache places text)
    (hseen : places.length ≤ seen) : Holds make cache' places text where
  reads := by
    rw [← h.reads]
    apply readAll_congr
    intro p hpm
    apply hp.kept
    intro row hrow heq
    obtain ⟨k, _, hk, ho⟩ := mem_beamRows hrow
    have := block_of_mem h.blocks hpm
    rw [← heq, ho] at this
    dsimp only [ROWS] at *
    omega
  blocks := h.blocks

/-- **Each beam reads its own history, for any choice of parents**: after a step slot `k` has the text of
its parent and its token. Beams can have the same parent, or change places. -/
theorem step_holds {cache cache' : Nat → V} {seen : Nat} {beams : List (List Nat × Nat)}
    (hbeams : beams.length ≤ ROWS) (hp : Pass make cache cache' (beamRows seen 0 beams)) (k : Nat)
    (hk : k < beams.length) {text : List Nat} (h : Holds make cache beams[k].1 text)
    (hseen : seen ≤ beams[k].1.length) :
    Holds make cache' (beams[k].1.take seen ++ [seen * ROWS + k]) (text.take seen ++ [beams[k].2]) := by
  have hfirst := h.first seen hseen
  have hlen : (beams[k].1.take seen).length = seen := by simp; omega
  have hkeep := step_keeps hbeams hp hfirst (by omega)
  have hrow := hp.written _ (beamRows_get (i := 0) (seen := seen) hk)
  simp only [beamRow, Nat.zero_add] at hrow
  constructor
  · rw [values_concat, ← hkeep.reads]
    simp only [readAll, List.map_append, List.map_cons, List.map_nil]
    rw [hrow]
    rfl
  · exact blocks_concat hkeep.blocks (by rw [hlen]; dsimp only [ROWS] at *; omega)

/-! ## A prompt -/

/-- The rows of one part of a prompt, after `places`: row `r` is the token at `start + r`, its place is
`(start + r) * ROWS + r`, and it sees the rows before it. -/
def promptRows : Nat → List Nat → List Nat → List Row
  | _, _, [] => []
  | r, places, token :: rest =>
    let own := places.length * ROWS + r
    { before := places, own, token } :: promptRows (r + 1) (places ++ [own]) rest

/-- The places of the prompt after that part. -/
def promptPlaces : Nat → List Nat → List Nat → List Nat
  | _, places, [] => places
  | r, places, _ :: rest => promptPlaces (r + 1) (places ++ [places.length * ROWS + r]) rest

private theorem mem_promptRows {r : Nat} {places tokens : List Nat} {row : Row}
    (h : row ∈ promptRows r places tokens) :
    ∃ k, k < tokens.length ∧ row.own = (places.length + k) * ROWS + (r + k) := by
  induction tokens generalizing r places with
  | nil => simp [promptRows] at h
  | cons t rest ih =>
    rcases List.mem_cons.1 h with rfl | h
    · exact ⟨0, by simp, by simp⟩
    · obtain ⟨k, h1, h2⟩ := ih h
      refine ⟨k + 1, by simp; omega, ?_⟩
      rw [h2]
      simp only [List.length_append, List.length_cons, List.length_nil]
      rw [show places.length + (0 + 1) + k = places.length + (k + 1) by omega,
        show r + 1 + k = r + (k + 1) by omega]

/-- One part of a prompt, at most `ROWS` tokens in one pass. -/
private theorem part_holds {cache' : Nat → V} {r : Nat} {places text tokens : List Nat}
    (hfit : r + tokens.length ≤ ROWS) (h : Holds make cache' places text)
    (hw : ∀ row ∈ promptRows r places tokens,
      cache' row.own = make (readAll cache' row.before) row.token) :
    Holds make cache' (promptPlaces r places tokens) (text ++ tokens) := by
  induction tokens generalizing r places text with
  | nil => simpa [promptPlaces] using h
  | cons t rest ih =>
    simp only [List.length_cons] at hfit
    have hrow := hw _ (List.mem_cons_self ..)
    dsimp only at hrow
    have hnext : Holds make cache' (places ++ [places.length * ROWS + r]) (text ++ [t]) := by
      constructor
      · rw [values_concat, ← h.reads]
        simp only [readAll, List.map_append, List.map_cons, List.map_nil]
        rw [hrow]
        rfl
      · exact blocks_concat h.blocks (by dsimp only [ROWS] at *; omega)
    have := ih (r := r + 1) (by omega) hnext fun row hr => hw row (List.mem_cons_of_mem _ hr)
    simpa [promptPlaces] using this

/-- `x.chunks(ROWS * d)`: the parts of a prompt, one pass after the other, from the slot `places`. `Fed`
says that `cache'` and `places'` are what these passes make. -/
inductive Fed (make : List V → Nat → V) : (Nat → V) → List Nat → List (List Nat) → (Nat → V) → List Nat → Prop
  | nil (cache places) : Fed make cache places [] cache places
  | cons {cache middle cache' : Nat → V} {places places' part : List Nat} {rest : List (List Nat)}
      (hpass : Pass make cache middle (promptRows 0 places part)) (hfit : part.length ≤ ROWS)
      (hrest : Fed make middle (promptPlaces 0 places part) rest cache' places') :
      Fed make cache places (part :: rest) cache' places'

/-- **A prompt of any length, in passes of at most five rows, gives the slot its text**, after the first
tokens that the slot keeps. `feed` gives these places to every slot, so all of them hold it. -/
theorem prompt_holds {cache cache' : Nat → V} {places places' text : List Nat} {parts : List (List Nat)}
    (h : Holds make cache places text) (hf : Fed make cache places parts cache' places') :
    Holds make cache' places' (text ++ parts.flatten) := by
  induction hf generalizing text with
  | nil => simpa using h
  | @cons cache middle cache' places places' part rest hpass hfit hrest ih =>
    have hkeep : Holds make middle places text := by
      constructor
      · rw [← h.reads]
        apply readAll_congr
        intro p hp
        apply hpass.kept
        intro row hrow heq
        obtain ⟨k, hk, ho⟩ := mem_promptRows hrow
        have := block_of_mem h.blocks hp
        rw [← heq, ho] at this
        dsimp only [ROWS] at *
        omega
      · exact h.blocks
    have := ih (part_holds (by omega) hkeep hpass.written)
    simpa [List.append_assoc] using this

/-! ## Bounds -/

/-- The write of `store_kv.wgsl`, `((batch_slot * room + pos) * 5 + beam_slot) * quads + i`,
is in the cache of `windows * room` positions when `batch_slot < windows` and `pos < room`. -/
theorem store_lt {batch_slot windows position beam quads i room : Nat}
    (hs : batch_slot < windows) (hp : position < room) (hb : beam < ROWS) (hi : i < quads) :
    ((batch_slot * room + position) * ROWS + beam) * quads + i <
      windows * room * ROWS * quads := by
  have h0 : batch_slot * room + position + 1 ≤ windows * room := by
    have := Nat.mul_le_mul_right room (show batch_slot + 1 ≤ windows from hs)
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  have h1 : (batch_slot * room + position) * ROWS + beam + 1 ≤ windows * room * ROWS := by
    have := Nat.mul_le_mul_right ROWS h0
    rw [Nat.add_mul, Nat.one_mul] at this
    dsimp only [ROWS] at *
    omega
  have h2 := Nat.mul_le_mul_right quads h1
  rw [Nat.add_mul, Nat.one_mul] at h2
  omega

/-- Each row's metadata slot `r * ROW_META_WORDS + f` stays before `hist_base = rows * ROW_META_WORDS`. -/
theorem state_lt {r f rows : Nat} (hr : r < rows) (hf : f < ROW_META_WORDS) :
    r * ROW_META_WORDS + f < rows * ROW_META_WORDS := by
  have := Nat.mul_le_mul_right ROW_META_WORDS (show r + 1 ≤ rows from hr)
  rw [Nat.add_mul, Nat.one_mul] at this
  dsimp only [ROW_META_WORDS] at *
  omega

/-! ## Why the beams need the same number of tokens -/

/-- With two beams of 1 and 2 tokens in one step, the first one writes place `1 * ROWS + 0`, where the second
one has its second token. So `step_holds` needs one `seen`. The beams of a search always have it
(`Beam.same_length`), and `step` does not check it. -/
theorem different_lengths_break :
    let second := [1, 5]
    (∀ j (h : j < second.length), second[j] / ROWS = j) ∧ (beamRow 1 0 [0] 7).own ∈ second := by
  decide

end Trit.Places
