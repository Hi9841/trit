import Std

namespace Trit.Transducer

/-! The greedy decoder of Parakeet: `Transducer::greedy` in `src/models/parts/transducer.rs` takes one
frame at a time, `step_update.wgsl` up to four of RNNT, and
one of TDT with a duration.

The networks are any functions. What they give depends on the tokens so far and on the frame: the state
of the LSTM changes only with a token. -/

structure Net where
  /-- The best token that is not banned, by the logits at a frame. -/
  token : List Nat → Nat → Nat
  /-- The best duration, 0 for a model without durations. -/
  duration : List Nat → Nat → Nat

structure Decoder where
  frame : Nat
  /-- Tokens since the frame changed. -/
  symbols : Nat
  tokens : List Nat
  /-- The frame of each token. -/
  frames : List Nat
deriving DecidableEq

def Decoder.start : Decoder := { frame := 0, symbols := 0, tokens := [], frames := [] }

/-! ## The CPU -/

/-- One turn of the loop of `greedy`. -/
def step (net : Net) (blank most : Nat) (s : Decoder) : Decoder :=
  let token := net.token s.tokens s.frame
  let duration := net.duration s.tokens s.frame
  if token = blank then
    { s with frame := s.frame + max duration 1, symbols := 0 }
  else
    let symbols := s.symbols + 1
    let duration := if duration = 0 ∧ most ≤ symbols then 1 else duration
    { frame := s.frame + duration
      symbols := if 0 < duration then 0 else symbols
      tokens := s.tokens ++ [token]
      frames := s.frames ++ [s.frame] }

/-- `while frame < t`, at most `n` turns. -/
def cpu (net : Net) (blank most t : Nat) : Nat → Decoder → Decoder
  | 0, s => s
  | n + 1, s => if s.frame < t then cpu net blank most t n (step net blank most s) else s

private theorem cpu_succ (net : Net) (blank most t n : Nat) (s : Decoder) :
    cpu net blank most t (n + 1) s =
      if s.frame < t then cpu net blank most t n (step net blank most s) else s := rfl

theorem cpu_add (net : Net) (blank most t a b : Nat) (s : Decoder) :
    cpu net blank most t (a + b) s = cpu net blank most t b (cpu net blank most t a s) := by
  induction a generalizing s with
  | zero => simp [cpu]
  | succ a ih =>
    rw [show a + 1 + b = (a + b) + 1 by omega, cpu_succ, cpu_succ]
    split
    · exact ih _
    · rename_i h
      cases b with
      | zero => rfl
      | succ b => rw [cpu_succ, if_neg h]

theorem cpu_ended (net : Net) (blank most t n : Nat) (s : Decoder) (h : t ≤ s.frame) :
    cpu net blank most t n s = s := by
  cases n with
  | zero => rfl
  | succ n => simp [cpu, show ¬ s.frame < t by omega]

/-- Whatever the number of turns, a decoder that has ended has the same tokens and frames. -/
theorem cpu_unique (net : Net) (blank most t a b : Nat) (s : Decoder)
    (ha : t ≤ (cpu net blank most t a s).frame) (hb : t ≤ (cpu net blank most t b s).frame) :
    cpu net blank most t a s = cpu net blank most t b s := by
  by_cases h : a ≤ b
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
    rw [cpu_add, cpu_ended _ _ _ _ _ _ ha]
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le (show b ≤ a by omega)
    rw [cpu_add, cpu_ended _ _ _ _ _ _ hb]

/-! ## How far it is to the end -/

/-- Turns that are left at most: each one gives a token or ends a frame. -/
def left (most t : Nat) (s : Decoder) : Nat := (t - s.frame) * most - s.symbols

/-- `symbols` never gets to `max_symbols`. -/
def Fits (most : Nat) (s : Decoder) : Prop := s.symbols < most

private theorem left_later {most t frame later symbols : Nat} (hf : frame < t) (hl : frame < later)
    (hs : symbols < most) : (t - later) * most + 1 ≤ (t - frame) * most - symbols := by
  have h1 := Nat.mul_le_mul_right most (show (t - later) + 1 ≤ t - frame by omega)
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

theorem step_progress (net : Net) (blank most t : Nat) (s : Decoder) (hf : s.frame < t)
    (hs : Fits most s) :
    Fits most (step net blank most s) ∧
      left most t (step net blank most s) + 1 ≤ left most t s ∧
      (step net blank most s).tokens.length ≤ s.tokens.length + 1 ∧
      ((step net blank most s).frame = s.frame ∨ s.frame < (step net blank most s).frame) := by
  unfold Fits at *
  have hroom := Nat.mul_le_mul_right most (show 1 ≤ t - s.frame by omega)
  unfold step left
  dsimp only
  by_cases hb : net.token s.tokens s.frame = blank
  · simp only [hb, ↓reduceIte, Nat.sub_zero]
    have := left_later (later := s.frame + max (net.duration s.tokens s.frame) 1) hf (by omega) hs
    omega
  · simp only [hb, ↓reduceIte, List.length_append, List.length_cons, List.length_nil]
    generalize net.duration s.tokens s.frame = d
    by_cases hd : d = 0
    · by_cases hm : most ≤ s.symbols + 1
      · have := left_later (later := s.frame + 1) hf (by omega) hs
        simp only [hd, hm, and_self, ↓reduceIte, Nat.lt_one_iff, Nat.zero_lt_one]
        omega
      · simp only [hd, hm, and_false, ↓reduceIte, Nat.lt_irrefl, Nat.add_zero]
        exact ⟨by omega, by omega, by omega, Or.inl trivial⟩
    · have := left_later (later := s.frame + d) hf (by omega) hs
      have hd' : 0 < d := by omega
      simp only [hd, hd', false_and, ↓reduceIte]
      omega

/-- **The decoder ends**: after `left` turns, which is at most `t * max_symbols` from the start. The
last submission of `Decoder::plan` has more steps than that. -/
theorem cpu_ends (net : Net) (blank most t : Nat) (n : Nat) (s : Decoder) (hs : Fits most s)
    (hn : left most t s ≤ n) : t ≤ (cpu net blank most t n s).frame := by
  induction n generalizing s with
  | zero =>
    unfold cpu left Fits at *
    by_cases h : s.frame < t
    · have := Nat.mul_le_mul_right most (show 1 ≤ t - s.frame by omega)
      omega
    · omega
  | succ n ih =>
    unfold cpu
    split
    · rename_i h
      have := step_progress net blank most t s h hs
      exact ih _ this.1 (by omega)
    · omega

/-- **The tokens fit**: there are never more than `t * max_symbols`, the room that `Decoder::prepare`
gives them. -/
theorem tokens_fit (net : Net) (blank most t n : Nat) (s : Decoder) (hs : Fits most s) :
    (cpu net blank most t n s).tokens.length + left most t (cpu net blank most t n s) ≤
        s.tokens.length + left most t s ∧
      Fits most (cpu net blank most t n s) := by
  induction n generalizing s with
  | zero => exact ⟨Nat.le_refl _, hs⟩
  | succ n ih =>
    unfold cpu
    split
    · rename_i h
      have h1 := step_progress net blank most t s h hs
      have h2 := ih _ h1.1
      exact ⟨by omega, h2.2⟩
    · exact ⟨Nat.le_refl _, hs⟩

/-- `Decoder::new` gives the shader `max_symbols.max(1)`, and the CPU has the number of the config. -/
theorem no_symbols_is_one (net : Net) (blank : Nat) (s : Decoder) :
    step net blank 0 s = step net blank 1 s := by
  unfold step
  simp

/-! ## The state of the shaders -/

/-- The words of `state_ctrl`, and the output. `last` and `need` tell the network which token to take. -/
structure Words where
  done : Bool
  frame : Nat
  symbols : Nat
  need : Bool
  last : Nat
  overflow : Bool
  /-- `out_buf`, whose length is the word `count`. -/
  tokens : List Nat
  frames : List Nat
  /-- The tokens that the network has taken: what the next scores are about. -/
  heard : List Nat

/-- `tdt_init`. -/
def Words.start (blank t : Nat) : Words :=
  { done := t == 0, frame := 0, symbols := 0, need := t != 0, last := blank, overflow := false
    tokens := [], frames := [], heard := [] }

/-- The network after a step: it takes the last token when there is one and the decoder goes on. -/
def Words.network (w : Words) : Words :=
  if !w.done && w.need then { w with heard := w.heard ++ [w.last] } else w

/-- The loop of `step_update` over the frames that are left of the four, `best` of them. -/
def batch (blank most room : Nat) : List Nat → Words → Words
  | [], w => w
  | token :: rest, w =>
    if token = blank then batch blank most room rest { w with frame := w.frame + 1, symbols := 0 }
    else
      let w :=
        if w.tokens.length < room then
          { w with tokens := w.tokens ++ [token], frames := w.frames ++ [w.frame] }
        else { w with overflow := true }
      let symbols := w.symbols + 1
      { w with
        need := true
        last := token
        frame := if most ≤ symbols then w.frame + 1 else w.frame
        symbols := if most ≤ symbols then 0 else symbols }

/-- The best tokens of the frames from `frame` on, `count` of them, all with the same state. The joint
network reads frame `min(frame + i, t - 1)`. -/
def scored (net : Net) (heard : List Nat) (t frame : Nat) : Nat → Nat → List Nat
  | _, 0 => []
  | i, count + 1 => net.token heard (min (frame + i) (t - 1)) :: scored net heard t frame (i + 1) count

/-- One step of the RNNT decoder on the GPU: the joint network, the update, and the network. -/
def rnnt (net : Net) (blank most room t : Nat) (w : Words) : Words :=
  if w.done then w
  else
    let w' := batch blank most room (scored net w.heard t w.frame 0 (min 4 (t - w.frame)))
      { w with need := false }
    let done := w'.overflow || decide (t ≤ w'.frame)
    Words.network { w' with done, need := w'.need && !done }

/-- One step of the TDT decoder on the GPU. -/
def tdt (net : Net) (blank most room t : Nat) (w : Words) : Words :=
  if w.done then w
  else
    let token := net.token w.heard w.frame
    let duration := net.duration w.heard w.frame
    let w' :=
      if token = blank then { w with need := false }
      else if w.tokens.length < room then
        { w with
          need := true, tokens := w.tokens ++ [token], frames := w.frames ++ [w.frame]
          symbols := w.symbols + 1 }
      else { w with need := true, overflow := true, symbols := w.symbols + 1 }
    let duration :=
      if token = blank then (if duration < 1 then 1 else duration)
      else if duration = 0 ∧ most ≤ w'.symbols then 1 else duration
    let frame := w.frame + duration
    let done := w'.overflow || decide (t ≤ frame)
    Words.network { w' with
      done, frame, last := token, need := w'.need && !done
      symbols := if 0 < duration then 0 else w'.symbols }

/-- `n` steps of the GPU. -/
def gpu (one : Words → Words) : Nat → Words → Words
  | 0, w => w
  | n + 1, w => gpu one n (one w)

/-! ## The same tokens -/

/-- The GPU is where the CPU is: the same place and output, the network has all tokens while the decoder
goes on, and nothing overflowed. -/
structure Same (t : Nat) (w : Words) (s : Decoder) : Prop where
  frame : w.frame = s.frame
  symbols : w.symbols = s.symbols
  tokens : w.tokens = s.tokens
  frames : w.frames = s.frames
  done : w.done = decide (t ≤ s.frame)
  fits : w.overflow = false
  heard : s.frame < t → w.heard = s.tokens

theorem same_start (blank t : Nat) : Same t (Words.start blank t) Decoder.start where
  frame := rfl
  symbols := rfl
  tokens := rfl
  frames := rfl
  done := by unfold Words.start Decoder.start; cases t <;> simp
  fits := rfl
  heard _ := rfl

/-- The loop over the scored frames takes the turns of the CPU, one for each frame that it uses. -/
private theorem batch_same (net : Net) (blank most room t : Nat) (hdur : ∀ h f, net.duration h f = 0)
    (heard : List Nat) (first : Nat) (count i : Nat) (w : Words) (s : Decoder)
    (hi : first + i = s.frame) (hcount : s.frame + count ≤ t) (hneed : w.need = false)
    (hf : w.frame = s.frame) (hs : w.symbols = s.symbols) (ht : w.tokens = s.tokens)
    (hfr : w.frames = s.frames) (ho : w.overflow = false) (hh : heard = s.tokens)
    (hroom : s.tokens.length < room) :
    ∃ n, (0 < count → 0 < n) ∧ n ≤ count ∧
      let w' := batch blank most room (scored net heard t first i count) w
      let s' := cpu net blank most t n s
      w'.frame = s'.frame ∧ w'.symbols = s'.symbols ∧ w'.tokens = s'.tokens ∧ w'.frames = s'.frames ∧
        w'.overflow = false ∧ w'.heard = w.heard ∧
        ((w'.need = false ∧ s'.tokens = s.tokens) ∨
          (w'.need = true ∧ s'.tokens = s.tokens ++ [w'.last])) := by
  induction count generalizing i w s with
  | zero => exact ⟨0, by omega, by omega, by simp [scored, batch, cpu, *]⟩
  | succ count ih =>
    have hlt : s.frame < t := by omega
    have hread : min (first + i) (t - 1) = s.frame := by omega
    unfold scored batch
    rw [hread, hh]
    by_cases hb : net.token s.tokens s.frame = blank
    · have hstep : step net blank most s = { s with frame := s.frame + 1, symbols := 0 } := by
        simp [step, hb, hdur]
      obtain ⟨n, _, h2, h3⟩ := ih (i + 1) { w with frame := w.frame + 1, symbols := 0 }
        { s with frame := s.frame + 1, symbols := 0 } (by dsimp only; omega) (by dsimp only; omega)
        hneed (by dsimp only; omega) rfl ht hfr ho hh hroom
      refine ⟨n + 1, by omega, by omega, ?_⟩
      rw [hh] at h3
      simp only [hb, ↓reduceIte, cpu, hlt, hstep]
      exact h3
    · refine ⟨1, by omega, by omega, ?_⟩
      have hlen : w.tokens.length < room := by rw [ht]; exact hroom
      simp only [hb, ↓reduceIte, cpu, hlt, hlen, hroom, step, hdur, true_and, hs, hf, ht, hfr, ho]
      by_cases hm : most ≤ s.symbols + 1 <;> simp [hm]

/-- **One step of the RNNT shader is some turns of the CPU**, at least one while the decoder goes on. -/
theorem rnnt_step (net : Net) (blank most room t : Nat) (hdur : ∀ h f, net.duration h f = 0)
    (w : Words) (s : Decoder) (h : Same t w s) (hroom : s.frame < t → s.tokens.length < room) :
    ∃ n, (s.frame < t → 0 < n) ∧
      Same t (rnnt net blank most room t w) (cpu net blank most t n s) := by
  by_cases hlt : s.frame < t
  · have hdone : w.done = false := by rw [h.done]; simp; omega
    obtain ⟨n, h1, _, h3, h4, h5, h6, h7, h8, h9⟩ :=
      batch_same net blank most room t hdur w.heard w.frame (min 4 (t - w.frame)) 0
        { w with need := false } s (by simp [h.frame]) (by rw [h.frame]; omega) rfl h.frame h.symbols
        h.tokens h.frames h.fits (h.heard hlt) (hroom hlt)
    refine ⟨n, fun _ => h1 (by rw [h.frame]; omega), ?_⟩
    unfold rnnt
    rw [if_neg (by simp [hdone])]
    generalize batch blank most room (scored net w.heard t w.frame 0 (min 4 (t - w.frame)))
      { w with need := false } = w' at *
    dsimp only at *
    generalize cpu net blank most t n s = s' at *
    have hheard : w'.heard = s.tokens := by rw [h8]; exact h.heard hlt
    unfold Words.network
    by_cases hend : t ≤ s'.frame
    · constructor <;> simp [h3, h4, h5, h6, h7, hend]
      omega
    · rcases h9 with ⟨hn, ht⟩ | ⟨hn, ht⟩ <;> constructor <;>
        simp [h3, h4, h5, h6, h7, hend, hn, hheard, ht]
  · refine ⟨0, fun hf => absurd hf hlt, ?_⟩
    have hdone : w.done = true := by rw [h.done]; simp; omega
    simpa [rnnt, hdone, cpu] using h

/-- **One step of the TDT shader is one turn of the CPU**, with any durations. -/
theorem tdt_step (net : Net) (blank most room t : Nat) (w : Words) (s : Decoder) (h : Same t w s)
    (hroom : s.frame < t → s.tokens.length < room) :
    Same t (tdt net blank most room t w) (cpu net blank most t 1 s) := by
  by_cases hlt : s.frame < t
  · have hdone : w.done = false := by rw [h.done]; simp; omega
    have hlen : w.tokens.length < room := by rw [h.tokens]; exact hroom hlt
    have hheard := h.heard hlt
    unfold tdt
    simp only [hdone, Bool.false_eq_true, ↓reduceIte, cpu, hlt, step, hheard, h.frame, hlen]
    generalize net.duration s.tokens s.frame = d
    generalize net.token s.tokens s.frame = token
    unfold Words.network
    by_cases hb : token = blank
    · have hd : (if d < 1 then 1 else d) = max d 1 := by split <;> omega
      simp only [hb, ↓reduceIte, hd, show 0 < max d 1 by omega, h.fits, Bool.false_or, Bool.false_and,
        Bool.and_false, Bool.false_eq_true]
      constructor <;> simp [h.tokens, h.frames, h.fits, hheard]
    · simp only [hb, ↓reduceIte, h.symbols, h.fits, Bool.false_or, Bool.true_and]
      generalize (if d = 0 ∧ most ≤ s.symbols + 1 then 1 else d) = d'
      by_cases hend : t ≤ s.frame + d' <;> constructor <;>
        simp [hend, h.tokens, h.frames, h.fits, hheard] <;> omega
  · have hdone : w.done = true := by rw [h.done]; simp; omega
    simpa [tdt, hdone, cpu, hlt] using h

/-- Steps of the GPU, for any step that is some turns of the CPU. -/
private theorem gpu_same (net : Net) (blank most room t : Nat) (one : Words → Words) (hm : 0 < most)
    (hone : ∀ w s, Same t w s → (s.frame < t → s.tokens.length < room) →
      ∃ n, (s.frame < t → 0 < n) ∧ Same t (one w) (cpu net blank most t n s))
    (hroom : t * most ≤ room) (n : Nat) :
    ∃ turns, Same t (gpu one n (Words.start blank t)) (cpu net blank most t turns Decoder.start) ∧
      (n ≤ turns ∨ t ≤ (cpu net blank most t turns Decoder.start).frame) := by
  have hstart : Fits most Decoder.start := hm
  have hwalk : ∀ n w s, Same t w s → Fits most s → s.tokens.length + left most t s ≤ t * most →
      ∃ turns, Same t (gpu one n w) (cpu net blank most t turns s) ∧
        (n ≤ turns ∨ t ≤ (cpu net blank most t turns s).frame) := by
    intro n
    induction n with
    | zero => intro w s h _ _; exact ⟨0, h, by omega⟩
    | succ n ih =>
      intro w s h hf hl
      have hspace : s.frame < t → s.tokens.length < room := by
        intro hlt
        have h1 := Nat.mul_le_mul_right most (show 1 ≤ t - s.frame by omega)
        unfold left Fits at *
        omega
      obtain ⟨a, ha, h1⟩ := hone w s h hspace
      have h2 := tokens_fit net blank most t a s hf
      obtain ⟨b, h3, h4⟩ := ih _ _ h1 h2.2 (by omega)
      refine ⟨a + b, by rw [cpu_add]; exact h3, ?_⟩
      rw [cpu_add]
      by_cases hlt : s.frame < t
      · have := ha hlt; omega
      · right
        rw [cpu_ended _ _ _ _ a s (by omega), cpu_ended _ _ _ _ b s (by omega)]
        omega
  exact hwalk n _ _ (same_start blank t) hstart (by simp [left, Decoder.start])

private theorem finish (net : Net) (blank most t n turns m : Nat) (w : Words) (hm : 0 < most)
    (h1 : Same t w (cpu net blank most t m Decoder.start))
    (h2 : n ≤ m ∨ t ≤ (cpu net blank most t m Decoder.start).frame)
    (hcpu : t ≤ (cpu net blank most t turns Decoder.start).frame) :
    (w.done = true → w.tokens = (cpu net blank most t turns Decoder.start).tokens ∧
        w.frames = (cpu net blank most t turns Decoder.start).frames ∧ w.overflow = false) ∧
      (t * most ≤ n → w.done = true) := by
  constructor
  · intro hdone
    rw [h1.done] at hdone
    have := cpu_unique net blank most t m turns Decoder.start (of_decide_eq_true hdone) hcpu
    rw [← this]
    exact ⟨h1.tokens, h1.frames, h1.fits⟩
  · intro hn
    rw [h1.done]
    rcases h2 with h2 | h2
    · exact decide_eq_true (cpu_ends net blank most t m Decoder.start hm
        (by simp [left, Decoder.start]; omega))
    · exact decide_eq_true h2

/-- **Four frames at a time give the tokens and the frames of one at a time**, for any model without
durations, any window, and any `max_symbols`: when the shader says that it is done, it has what the CPU
has at its end; `t * max_symbols` steps are enough, and the tokens fit. -/
theorem rnnt_same (net : Net) (blank most room t n turns : Nat) (hm : 0 < most)
    (hdur : ∀ h f, net.duration h f = 0) (hroom : t * most ≤ room)
    (hcpu : t ≤ (cpu net blank most t turns Decoder.start).frame) :
    let w := gpu (rnnt net blank most room t) n (Words.start blank t)
    let s := cpu net blank most t turns Decoder.start
    (w.done = true → w.tokens = s.tokens ∧ w.frames = s.frames ∧ w.overflow = false) ∧
      (t * most ≤ n → w.done = true) := by
  obtain ⟨m, h1, h2⟩ := gpu_same net blank most room t _ hm
    (fun w s h hs => rnnt_step net blank most room t hdur w s h hs) hroom n
  exact finish net blank most t n turns m _ hm h1 h2 hcpu

/-- **The TDT shader gives the tokens and the frames of the CPU**, with any durations: also 0 with
`max_symbols` tokens, a blank with 0, and one that goes past the end. -/
theorem tdt_same (net : Net) (blank most room t n turns : Nat) (hm : 0 < most) (hroom : t * most ≤ room)
    (hcpu : t ≤ (cpu net blank most t turns Decoder.start).frame) :
    let w := gpu (tdt net blank most room t) n (Words.start blank t)
    let s := cpu net blank most t turns Decoder.start
    (w.done = true → w.tokens = s.tokens ∧ w.frames = s.frames ∧ w.overflow = false) ∧
      (t * most ≤ n → w.done = true) := by
  obtain ⟨m, h1, h2⟩ := gpu_same net blank most room t _ hm
    (fun w s h hs => ⟨1, fun _ => by omega, tdt_step net blank most room t w s h hs⟩) hroom n
  exact finish net blank most t n turns m _ hm h1 h2 hcpu

/-! ## Multiple clips in one dispatch -/

/-- The RNNT joint network clamps each lookahead to this clip's last row,
even when another clip immediately follows it in the encoder buffer. -/
theorem stream_lookahead (base t frame i : Nat) (ht : 0 < t) :
    min (base + frame + i) (base + t - 1) = base + min (frame + i) (t - 1) ∧
    min (base + frame + i) (base + t - 1) < base + t := by
  omega

/-- Moving both frame and end to absolute coordinates leaves the number of
frames available to the update unchanged, also for a duration past the end. -/
theorem stream_remaining (base t frame : Nat) :
    (base + t) - (base + frame) = t - frame := by
  omega

/-- A stream's state, scores and token buffers use fixed strides. Each
in-range index comes strictly before every index of a later stream. -/
theorem stream_disjoint (a b stride i j : Nat) (hab : a < b) (hi : i < stride) :
    a * stride + i < b * stride + j := by
  have h := Nat.mul_le_mul_right stride (show a + 1 ≤ b from hab)
  rw [Nat.add_mul, Nat.one_mul] at h
  omega

end Trit.Transducer
