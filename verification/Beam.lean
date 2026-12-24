import Std

namespace Trit.Beam

/-! The beam search of `src/models/parts/beam.rs` when a GPU gives only the best `width + 1` tokens of
each beam, and how the shaders find these tokens.

Scores are of any type with an order `le`, which has to be total and transitive: `f32::total_cmp` is, and
so is `<=` of `f32` without NaN. The functions have recursions of their own and no `List.map`, for which
the compiler of Lean adds axioms. -/

structure Total {S : Type} (le : S → S → Bool) : Prop where
  total : ∀ a b, le a b = true ∨ le b a = true
  trans : ∀ {a b c}, le a b = true → le b c = true → le a c = true

theorem Total.of_not {S : Type} {le : S → S → Bool} (h : Total le) {a b : S}
    (hn : ¬ le a b = true) : le b a = true := (h.total a b).resolve_left hn

/-! ## A stable sort, best first -/

section Sorting

variable {T S : Type} (key : T → S) (le : S → S → Bool)

/-- Puts `c` before the first element that is not better. `c` came before all of `l`, so among equals it
stays first: `sort_by` of Rust is stable. -/
def insert (c : T) : List T → List T
  | [] => [c]
  | d :: rest => if le (key d) (key c) then c :: d :: rest else d :: insert c rest

def sort : List T → List T
  | [] => []
  | c :: rest => insert key le c (sort rest)

/-- No element is better than one before it. -/
def Sorted (l : List T) : Prop := l.Pairwise fun a b => le (key b) (key a) = true

variable {key le}

private theorem mem_insert (c x : T) (l : List T) : x ∈ insert key le c l ↔ x = c ∨ x ∈ l := by
  induction l with
  | nil => simp [insert]
  | cons d rest ih =>
    unfold insert
    split
    · simp
    · simp only [List.mem_cons, ih]
      constructor
      · rintro (h | h | h) <;> simp [h]
      · rintro (h | h | h) <;> simp [h]

private theorem insert_sorted (ho : Total le) (c : T) (l : List T) (h : Sorted key le l) :
    Sorted key le (insert key le c l) := by
  induction l with
  | nil => simp [insert, Sorted]
  | cons d rest ih =>
    unfold Sorted at h ih ⊢
    rw [List.pairwise_cons] at h
    unfold insert
    split
    · rename_i hle
      rw [List.pairwise_cons, List.pairwise_cons]
      refine ⟨?_, h⟩
      intro x hx
      rcases List.mem_cons.1 hx with rfl | hx
      · exact hle
      · exact ho.trans (h.1 x hx) hle
    · rename_i hle
      rw [List.pairwise_cons]
      refine ⟨?_, ih h.2⟩
      intro x hx
      rcases (mem_insert c x rest).1 hx with rfl | hx
      · exact ho.of_not hle
      · exact h.1 x hx

theorem sort_sorted (ho : Total le) (l : List T) : Sorted key le (sort key le l) := by
  induction l with
  | nil => simp [sort, Sorted]
  | cons c rest ih => exact insert_sorted ho c _ ih

theorem mem_sort (x : T) (l : List T) : x ∈ sort key le l ↔ x ∈ l := by
  induction l with
  | nil => simp [sort]
  | cons c rest ih => simp [sort, mem_insert, ih]

private theorem insert_length (c : T) (l : List T) : (insert key le c l).length = l.length + 1 := by
  induction l with
  | nil => rfl
  | cons d rest ih => unfold insert; split <;> simp [ih]

theorem sort_length (l : List T) : (sort key le l).length = l.length := by
  induction l with
  | nil => rfl
  | cons c rest ih => simp [sort, insert_length, ih]

private theorem insert_front (c : T) (l : List T) (h : ∀ d ∈ l, le (key d) (key c) = true) :
    insert key le c l = c :: l := by
  cases l with
  | nil => rfl
  | cons d rest => unfold insert; rw [if_pos (h d (by simp))]

theorem sort_of_sorted (l : List T) (h : Sorted key le l) : sort key le l = l := by
  induction l with
  | nil => rfl
  | cons c rest ih =>
    unfold Sorted at h ih
    rw [List.pairwise_cons] at h
    rw [sort, ih h.2, insert_front c rest h.1]

private theorem insert_filter (ho : Total le) (p : T → Bool) (c : T) (l : List T)
    (h : Sorted key le l) :
    (insert key le c l).filter p =
      if p c then insert key le c (l.filter p) else l.filter p := by
  induction l with
  | nil => by_cases hc : p c <;> simp [insert, hc]
  | cons d rest ih =>
    unfold Sorted at h ih
    rw [List.pairwise_cons] at h
    by_cases hle : le (key d) (key c) = true
    · have hall : ∀ x ∈ (d :: rest).filter p, le (key x) (key c) = true := by
        intro x hx
        rcases List.mem_cons.1 (List.mem_filter.1 hx).1 with rfl | hx
        · exact hle
        · exact ho.trans (h.1 x hx) hle
      rw [insert_front c _ hall]
      simp only [insert, hle, ↓reduceIte]
      rw [List.filter_cons]
    · by_cases hd : p d <;> by_cases hc : p c <;>
        simp [insert, hle, List.filter_cons, hd, hc, ih h.2]

/-- Leaving elements out before a stable sort or after it is the same. -/
theorem sort_filter (ho : Total le) (p : T → Bool) (l : List T) :
    (sort key le l).filter p = sort key le (l.filter p) := by
  induction l with
  | nil => rfl
  | cons c rest ih =>
    rw [sort, insert_filter ho p c _ (sort_sorted ho rest), ih]
    by_cases hc : p c <;> simp [hc, List.filter_cons, sort]

end Sorting

/-! ## The choice of one step -/

structure Cand (S : Type) where
  score : S
  beam : Nat
  /-- Its place among the tokens of its beam, best first. -/
  index : Nat
  token : Nat

section Choice

variable {S : Type} (le : S → S → Bool)

/-- The candidates of beam `b`, from its tokens and their scores, best first. -/
def tag (b : Nat) : Nat → List (Nat × S) → List (Cand S)
  | _, [] => []
  | i, (token, score) :: rest => ⟨score, b, i, token⟩ :: tag b (i + 1) rest

/-- `candidates.extend(..)` for the beams from `b` on. -/
def gather : Nat → List (List (Nat × S)) → List (Cand S)
  | _, [] => []
  | b, offers :: rest => tag b 0 offers ++ gather (b + 1) rest

/-- `candidates.sort_by(|a, b| b.0.total_cmp(&a.0))`. -/
def ranked (offers : List (List (Nat × S))) : List (Cand S) := sort Cand.score le (gather 0 offers)

/-- The walk of `Rules::Transformers` from place `place` on, with `kept` sequences so far: the
candidates that end, and those that go on. -/
def walk (width eos : Nat) (last : Bool) : Nat → Nat → List (Cand S) → List (Cand S) × List (Cand S)
  | _, _, [] => ([], [])
  | place, kept, c :: rest =>
    let ends := c.token == eos || last
    let more := walk width eos last (place + 1) (if !ends && kept < width then kept + 1 else kept) rest
    (if ends && place < width then c :: more.1 else more.1,
      if !ends && kept < width then c :: more.2 else more.2)

/-- `candidates.iter().take(2 * width)`, walked. -/
def transformers (width eos : Nat) (last : Bool) (offers : List (List (Nat × S))) :
    List (Cand S) × List (Cand S) :=
  walk width eos last 0 0 ((ranked le offers).take (2 * width))

/-- The walk of `Rules::OpenAi`, with `ended` and `kept` sequences so far. -/
def walkOpenAi (width eos : Nat) : Nat → Nat → List (Cand S) → List (Cand S) × List (Cand S)
  | _, _, [] => ([], [])
  | ended, kept, c :: rest =>
    if c.token == eos then
      let more := walkOpenAi width eos (if ended < width then ended + 1 else ended) kept rest
      (if ended < width then c :: more.1 else more.1, more.2)
    else if kept + 1 = width then ([], [c])
    else
      let more := walkOpenAi width eos ended (kept + 1) rest
      (more.1, c :: more.2)

def openAi (width eos ended : Nat) (offers : List (List (Nat × S))) :
    List (Cand S) × List (Cand S) :=
  walkOpenAi width eos ended 0 (ranked le offers)

/-- What the search needs of the tokens of a beam: they come best first, and the end of the text is at
most one of them. Which of two equal tokens comes first does not matter here. -/
structure Good (eos : Nat) (offers : List (Nat × S)) : Prop where
  sorted : offers.Pairwise fun a b => le b.2 a.2 = true
  one_end : (offers.filter fun o => o.1 == eos).length ≤ 1

variable {le}

private theorem mem_tag {b i : Nat} {offers : List (Nat × S)} {c : Cand S} (h : c ∈ tag b i offers) :
    c.beam = b ∧ i ≤ c.index ∧ ∃ o ∈ offers, c.score = o.2 ∧ c.token = o.1 := by
  induction offers generalizing i with
  | nil => simp [tag] at h
  | cons o rest ih =>
    unfold tag at h
    rcases List.mem_cons.1 h with rfl | h
    · exact ⟨rfl, Nat.le_refl _, o, by simp, rfl, rfl⟩
    · obtain ⟨h1, h2, o', ho', h3⟩ := ih h
      exact ⟨h1, by omega, o', by simp [ho'], h3⟩

private theorem tag_sorted (b i : Nat) (offers : List (Nat × S))
    (h : offers.Pairwise fun a b => le b.2 a.2 = true) : Sorted Cand.score le (tag b i offers) := by
  induction offers generalizing i with
  | nil => simp [tag, Sorted]
  | cons o rest ih =>
    rw [List.pairwise_cons] at h
    unfold tag Sorted
    rw [List.pairwise_cons]
    refine ⟨?_, ih (i + 1) h.2⟩
    intro c hc
    obtain ⟨_, _, o', ho', hs, _⟩ := mem_tag hc
    rw [hs]
    exact h.1 o' ho'

/-- The candidate at place `n` of a beam has the index `n`. -/
private theorem tag_index (b i : Nat) (offers : List (Nat × S)) (pre post : List (Cand S)) (c : Cand S)
    (h : tag b i offers = pre ++ c :: post) : c.index = i + pre.length := by
  induction offers generalizing i pre with
  | nil => simp [tag] at h
  | cons o rest ih =>
    unfold tag at h
    cases pre with
    | nil =>
      simp only [List.nil_append, List.cons.injEq] at h
      rw [← h.1]; simp
    | cons d pre =>
      simp only [List.cons_append, List.cons.injEq] at h
      have := ih (i + 1) pre h.2
      simp only [List.length_cons]
      omega

private theorem tag_take (b i k : Nat) (offers : List (Nat × S)) :
    tag b i (offers.take k) = (tag b i offers).filter fun c => decide (c.index < i + k) := by
  induction offers generalizing i k with
  | nil => simp [tag]
  | cons o rest ih =>
    cases k with
    | zero =>
      simp only [List.take_zero, tag, Nat.add_zero]
      symm
      rw [List.filter_eq_nil_iff]
      intro c hc
      rcases List.mem_cons.1 hc with rfl | hc
      · simp
      · have := (mem_tag hc).2.1
        simp; omega
    | succ k =>
      simp only [List.take_succ_cons, tag]
      rw [List.filter_cons, if_pos (by simp), ih (i + 1) k, show i + 1 + k = i + (k + 1) by omega]

/-- Beams that offer their first `k` tokens. -/
def cut (k : Nat) : List (List (Nat × S)) → List (List (Nat × S))
  | [] => []
  | offers :: rest => offers.take k :: cut k rest

private theorem gather_cut (b k : Nat) (offers : List (List (Nat × S))) :
    gather b (cut k offers) = (gather b offers).filter fun c => decide (c.index < k) := by
  induction offers generalizing b with
  | nil => rfl
  | cons o rest ih =>
    simp only [cut, gather, List.filter_append, ih, tag_take, Nat.zero_add]

private theorem gather_beam (b : Nat) (offers : List (List (Nat × S))) (c : Cand S)
    (h : c ∈ gather b offers) : b ≤ c.beam ∧ ∃ o ∈ offers,
      (gather b offers).filter (fun d => d.beam == c.beam) = tag c.beam 0 o := by
  induction offers generalizing b with
  | nil => simp [gather] at h
  | cons o rest ih =>
    unfold gather at h ⊢
    rw [List.filter_append]
    by_cases hb : c.beam = b
    · refine ⟨by omega, o, by simp, ?_⟩
      have h1 : (tag b 0 o).filter (fun d => d.beam == c.beam) = tag b 0 o :=
        List.filter_eq_self.2 fun d hd => by simp [(mem_tag hd).1, hb]
      have h2 : (gather (b + 1) rest).filter (fun d => d.beam == c.beam) = [] :=
        List.filter_eq_nil_iff.2 fun d hd => by have := (ih (b + 1)); have := lower _ _ _ hd; simp; omega
      rw [h1, h2, List.append_nil, hb]
    · rcases List.mem_append.1 h with h | h
      · exact absurd (mem_tag h).1 hb
      · obtain ⟨h1, o', ho', h2⟩ := ih (b + 1) h
        refine ⟨by omega, o', by simp [ho'], ?_⟩
        have h3 : (tag b 0 o).filter (fun d => d.beam == c.beam) = [] :=
          List.filter_eq_nil_iff.2 fun d hd => by have := (mem_tag hd).1; simp; omega
        rw [h3, h2, List.nil_append]
where
  lower (b : Nat) (offers : List (List (Nat × S))) (c : Cand S) (h : c ∈ gather b offers) :
      b ≤ c.beam := by
    induction offers generalizing b with
    | nil => simp [gather] at h
    | cons o rest ih =>
      unfold gather at h
      rcases List.mem_append.1 h with h | h
      · have := (mem_tag h).1; omega
      · have := ih (b + 1) h; omega

private theorem tag_ends (b i eos : Nat) (offers : List (Nat × S)) :
    ((tag b i offers).filter fun c => c.token == eos).length =
      (offers.filter fun o => o.1 == eos).length := by
  induction offers generalizing i with
  | nil => rfl
  | cons o rest ih =>
    simp only [tag, List.filter_cons]
    by_cases h : (o.1 == eos) = true <;> simp [h, ih]

private theorem gather_ends (b eos : Nat) (offers : List (List (Nat × S)))
    (h : ∀ o ∈ offers, Good le eos o) :
    ((gather b offers).filter fun c => c.token == eos).length ≤ offers.length := by
  induction offers generalizing b with
  | nil => simp [gather]
  | cons o rest ih =>
    have h1 := (h o (by simp)).one_end
    have h2 := ih (b + 1) fun o ho => h o (by simp [ho])
    simp only [gather, List.filter_append, List.length_append, tag_ends, List.length_cons]
    omega

/-- **A candidate has as many better ones of its own beam before it as its index says.** -/
private theorem index_before (ho : Total le) {eos : Nat} (offers : List (List (Nat × S)))
    (h : ∀ o ∈ offers, Good le eos o) (pre post : List (Cand S)) (c : Cand S)
    (hs : ranked le offers = pre ++ c :: post) :
    c.index = (pre.filter fun d => d.beam == c.beam).length ∧
      ((pre ++ [c]).filter fun d => d.beam == c.beam && d.token == eos).length ≤ 1 := by
  have hmem : c ∈ gather 0 offers := by
    have : c ∈ ranked le offers := by rw [hs]; simp
    exact (mem_sort c _).1 this
  obtain ⟨_, o, hom, heq⟩ := gather_beam 0 offers c hmem
  have hsort : (ranked le offers).filter (fun d => d.beam == c.beam) = tag c.beam 0 o := by
    unfold ranked
    rw [sort_filter ho, heq, sort_of_sorted _ (tag_sorted _ _ _ (h o hom).sorted)]
  rw [hs, List.filter_append, List.filter_cons, if_pos (by simp)] at hsort
  have hindex := tag_index c.beam 0 o _ _ c hsort.symm
  refine ⟨by omega, ?_⟩
  have hone := (h o hom).one_end
  rw [← tag_ends c.beam 0 eos o, ← hsort] at hone
  simp only [List.filter_append, List.filter_cons, List.filter_nil, List.filter_filter,
    List.length_append, beq_self_eq_true, Bool.true_and] at hone ⊢
  have hcomm : (pre.filter fun d => d.beam == c.beam && d.token == eos).length =
      (pre.filter fun d => d.token == eos && d.beam == c.beam).length := by
    congr 2; funext d; exact Bool.and_comm _ _
  by_cases hc : (c.token == eos) = true <;>
    simp only [hc, Bool.false_eq_true, ↓reduceIte, List.length_cons, List.length_nil] at hone ⊢ <;>
    omega

private theorem split_of_mem_take {T : Type} (q : T → Bool) (l : List T) (n : Nat) (c : T)
    (h : c ∈ (l.filter q).take n) :
    ∃ pre post, l = pre ++ c :: post ∧ (pre.filter q).length < n ∧ q c = true := by
  induction l generalizing n with
  | nil => simp at h
  | cons d rest ih =>
    rw [List.filter_cons] at h
    by_cases hd : q d = true
    · rw [if_pos hd] at h
      cases n with
      | zero => simp at h
      | succ n =>
        rw [List.take_succ_cons] at h
        rcases List.mem_cons.1 h with rfl | h
        · exact ⟨[], rest, rfl, by simp, hd⟩
        · obtain ⟨pre, post, h1, h2, h3⟩ := ih n h
          exact ⟨d :: pre, post, by simp [h1], by simp [List.filter_cons, hd]; omega, h3⟩
    · rw [if_neg hd] at h
      obtain ⟨pre, post, h1, h2, h3⟩ := ih n h
      exact ⟨d :: pre, post, by simp [h1], by simp [List.filter_cons, hd]; omega, h3⟩

private theorem take_filter {T : Type} (p : T → Bool) (l : List T) (n : Nat)
    (h : ∀ c ∈ l.take n, p c = true) : (l.filter p).take n = l.take n := by
  induction l generalizing n with
  | nil => rfl
  | cons d rest ih =>
    cases n with
    | zero => simp
    | succ n =>
      rw [List.take_succ_cons] at h ⊢
      rw [List.filter_cons, if_pos (h d (by simp)), List.take_succ_cons,
        ih n fun c hc => h c (by simp [hc])]

private theorem take_enough {T : Type} (q : T → Bool) (l : List T) (n m : Nat)
    (h : (l.filter fun c => !q c).length ≤ m) :
    ((l.take (n + m)).filter q).take n = (l.filter q).take n := by
  induction l generalizing n m with
  | nil => simp
  | cons d rest ih =>
    by_cases hd : q d = true
    · cases n with
      | zero => simp
      | succ n =>
        rw [show n + 1 + m = (n + m) + 1 by omega, List.take_succ_cons]
        simp only [List.filter_cons, hd, ↓reduceIte, List.take_succ_cons]
        rw [ih n m (by simpa [List.filter_cons, hd] using h)]
    · cases m with
      | zero => simp [List.filter_cons, hd] at h
      | succ m =>
        rw [← Nat.add_assoc, List.take_succ_cons]
        simp only [List.filter_cons, hd, Bool.false_eq_true, ↓reduceIte]
        exact ih n m (by simpa [List.filter_cons, hd] using h)

/-- What the walk gives: of the first `width` places those that end, and the first `width` that do not. -/
theorem walk_spec (width eos : Nat) (last : Bool) (place kept : Nat) (cs : List (Cand S)) :
    walk width eos last place kept cs =
      ((cs.take (width - place)).filter (fun c => c.token == eos || last),
        (cs.filter fun c => !(c.token == eos || last)).take (width - kept)) := by
  induction cs generalizing place kept with
  | nil => simp [walk]
  | cons c rest ih =>
    unfold walk
    dsimp only
    rw [ih]
    cases hends : (c.token == eos || last)
    · have hends' : (!(c.token == eos || last)) = true := by rw [hends]; rfl
      by_cases hk : kept < width
      · have hw : width - kept = (width - (kept + 1)) + 1 := by omega
        have h2 : (List.take (width - (place + 1)) rest).filter (fun c => c.token == eos || last) =
            (List.take (width - place) (c :: rest)).filter (fun c => c.token == eos || last) := by
          cases hp : width - place with
          | zero => rw [show width - (place + 1) = 0 by omega]; simp
          | succ p =>
            rw [show width - (place + 1) = p by omega, List.take_succ_cons, List.filter_cons, hends]
            simp
        rw [h2, hw, List.filter_cons, if_pos hends', List.take_succ_cons]
        simp [hk]
      · have hw : width - kept = 0 := by omega
        have h2 : (List.take (width - (place + 1)) rest).filter (fun c => c.token == eos || last) =
            (List.take (width - place) (c :: rest)).filter (fun c => c.token == eos || last) := by
          cases hp : width - place with
          | zero => rw [show width - (place + 1) = 0 by omega]; simp
          | succ p =>
            rw [show width - (place + 1) = p by omega, List.take_succ_cons, List.filter_cons, hends]
            simp
        simp [hk, hw, h2]
    · have hends' : ¬ (!(c.token == eos || last)) = true := by rw [hends]; simp
      by_cases hp : place < width
      · have hw : width - place = (width - (place + 1)) + 1 := by omega
        rw [List.filter_cons, if_neg hends', hw, List.take_succ_cons, List.filter_cons, if_pos hends]
        simp [hp]
      · have hw : width - place = 0 := by omega
        rw [List.filter_cons, if_neg hends', hw, show width - (place + 1) = 0 by omega]
        simp [hp]

private theorem beam_count (l : List (Cand S)) (b eos : Nat) :
    (l.filter fun d => d.beam == b).length ≤
      (l.filter fun d => !(d.token == eos)).length +
        (l.filter fun d => d.beam == b && d.token == eos).length := by
  induction l with
  | nil => simp
  | cons d rest ih =>
    simp only [List.filter_cons]
    cases hb : d.beam == b <;> cases he : d.token == eos <;> simp <;> omega

private theorem filter_le {T : Type} (p q : T → Bool) (l : List T)
    (h : ∀ x, p x = true → q x = true) : (l.filter p).length ≤ (l.filter q).length := by
  induction l with
  | nil => simp
  | cons d rest ih =>
    simp only [List.filter_cons]
    by_cases hp : p d = true
    · simp [hp, h d hp, ih]
    · by_cases hq : q d = true <;> simp [hp, hq] <;> omega

/-- **`Rules::Transformers`: one step chooses the same with `width + 1` tokens of each beam as with
all of them**, at most `width` beams. -/
theorem transformers_same (ho : Total le) (width eos k : Nat) (last : Bool)
    (offers : List (List (Nat × S))) (hk : width + 1 ≤ k) (hbeams : offers.length ≤ width)
    (h : ∀ o ∈ offers, Good le eos o) :
    transformers le width eos last (cut k offers) = transformers le width eos last offers := by
  have hcut : ranked le (cut k offers) =
      (ranked le offers).filter fun c => decide (c.index < k) := by
    unfold ranked
    rw [gather_cut, sort_filter ho]
  have hdead : ((ranked le offers).filter fun c => c.token == eos).length ≤ width := by
    unfold ranked
    rw [sort_filter ho, sort_length]
    exact Nat.le_trans (gather_ends 0 eos offers h) hbeams
  have hfirst : ∀ c ∈ (ranked le offers).take width, decide (c.index < k) = true := by
    intro c hc
    have hc' : c ∈ ((ranked le offers).filter fun _ => true).take width := by
      rwa [List.filter_eq_self.2 (by simp)]
    obtain ⟨pre, post, h1, h2, _⟩ := split_of_mem_take _ _ _ _ hc'
    have h3 := (index_before ho offers h pre post c h1).1
    have h4 := List.length_filter_le (fun d : Cand S => d.beam == c.beam) pre
    rw [List.filter_eq_self.2 (by simp)] at h2
    simp; omega
  unfold transformers
  rw [walk_spec, walk_spec, hcut]
  simp only [Nat.sub_zero, List.take_take, show min width (2 * width) = width by omega]
  rw [take_filter _ _ _ hfirst]
  congr 1
  cases last with
  | true =>
    have hnone : ∀ l : List (Cand S), l.filter (fun _ => false) = [] := fun l =>
      List.filter_eq_nil_iff.2 (by simp)
    simp only [Bool.or_true, Bool.not_true, hnone]
  | false =>
    simp only [Bool.or_false]
    have henough : ∀ l : List (Cand S), (l.filter fun c => c.token == eos).length ≤ width →
        ((l.take (2 * width)).filter fun c => !(c.token == eos)).take width =
          (l.filter fun c => !(c.token == eos)).take width := by
      intro l hl
      rw [Nat.two_mul]
      exact take_enough _ l width width (by simpa using hl)
    rw [henough _ hdead, henough]
    · rw [List.filter_filter]
      have hswap : ((ranked le offers).filter fun c => !(c.token == eos) && decide (c.index < k)) =
          ((ranked le offers).filter fun c => !(c.token == eos)).filter
            fun c => decide (c.index < k) := by
        rw [List.filter_filter]
        congr 1
        funext c
        exact Bool.and_comm _ _
      rw [hswap]
      apply take_filter
      intro c hc
      obtain ⟨pre, post, h1, h2, h3⟩ := split_of_mem_take _ _ _ _ hc
      obtain ⟨h4, h5⟩ := index_before ho offers h pre post c h1
      have h6 := beam_count pre c.beam eos
      have h7 : (pre.filter fun d => d.beam == c.beam && d.token == eos).length ≤ 1 := by
        rw [List.filter_append, List.length_append] at h5; omega
      simp; omega
    · refine Nat.le_trans ?_ hdead
      rw [List.filter_filter]
      exact filter_le _ _ _ fun c hc => by simp at hc; simp [hc.1]

/-- The walk of OpenAI's rules looks only at candidates with fewer than `width` live ones before. -/
private theorem walkOpenAi_filter (width eos : Nat) (p : Cand S → Bool) (ended kept : Nat)
    (cs : List (Cand S)) (hkept : kept < width)
    (h : ∀ pre c post, cs = pre ++ c :: post →
      kept + (pre.filter fun d => !(d.token == eos)).length < width → p c = true) :
    walkOpenAi width eos ended kept (cs.filter p) = walkOpenAi width eos ended kept cs := by
  induction cs generalizing ended kept with
  | nil => rfl
  | cons c rest ih =>
    rw [List.filter_cons, if_pos (h [] c rest rfl (by simpa using hkept))]
    unfold walkOpenAi
    by_cases he : (c.token == eos) = true
    · simp only [he, ↓reduceIte]
      rw [ih _ _ hkept]
      intro pre d post hs hlen
      exact h (c :: pre) d post (by simp [hs]) (by simpa [List.filter_cons, he] using hlen)
    · simp only [he, Bool.false_eq_true, ↓reduceIte]
      by_cases hw : kept + 1 = width
      · simp only [hw, ↓reduceIte]
      · simp only [hw, ↓reduceIte]
        rw [ih _ _ (by omega)]
        intro pre d post hs hlen
        exact h (c :: pre) d post (by simp [hs]) (by
          simp only [List.filter_cons, he, Bool.not_false, ↓reduceIte, List.length_cons]; omega)

/-- **`Rules::OpenAi`: the same.** OpenAI's own search offers `width + 1` tokens of each beam. -/
theorem openAi_same (ho : Total le) (width eos ended k : Nat) (offers : List (List (Nat × S)))
    (hw : 0 < width) (hk : width + 1 ≤ k) (h : ∀ o ∈ offers, Good le eos o) :
    openAi le width eos ended (cut k offers) = openAi le width eos ended offers := by
  unfold openAi
  have hcut : ranked le (cut k offers) =
      (ranked le offers).filter fun c => decide (c.index < k) := by
    unfold ranked
    rw [gather_cut, sort_filter ho]
  rw [hcut]
  apply walkOpenAi_filter _ _ _ _ _ _ hw
  intro pre c post hs hlen
  obtain ⟨h4, h5⟩ := index_before ho offers h pre post c hs
  have h6 := beam_count pre c.beam eos
  have h7 : (pre.filter fun d => d.beam == c.beam && d.token == eos).length ≤ 1 := by
    rw [List.filter_append, List.length_append] at h5; omega
  simp; omega

end Choice

/-! ## The whole search -/

section Search

variable {S : Type}

/-- What the search computes with scores: their order, and a score per token (`score / n`). -/
structure Scores (S : Type) where
  le : S → S → Bool
  per : S → Nat → S

structure Live (S : Type) where
  tokens : List Nat
  score : S

structure Ended (S : Type) where
  tokens : List Nat
  sum : S
  rank : S

inductive Rules
  | openAi
  | transformers
deriving DecidableEq

/-- The tokens that follow a sequence, with the score of the longer sequence, best first. -/
abbrev Offer (S : Type) := Live S → List (Nat × S)

def offersOf (offer : Offer S) : List (Live S) → List (List (Nat × S))
  | [] => []
  | live :: rest => offer live :: offersOf offer rest

def tokensOf (live : List (Live S)) (b : Nat) : List Nat :=
  match live[b]? with
  | some l => l.tokens
  | none => []

/-- The candidates that end, as ended sequences. -/
def endedOf (s : Scores S) (rules : Rules) (eos : Nat) (live : List (Live S)) :
    List (Cand S) → List (Ended S)
  | [] => []
  | c :: rest =>
    let before := tokensOf live c.beam
    (match rules with
      | .openAi => { tokens := before, sum := c.score, rank := s.per c.score (max before.length 1) }
      | .transformers =>
        { tokens := if c.token == eos then before else before ++ [c.token], sum := c.score,
          rank := s.per c.score (before.length + 1) }) :: endedOf s rules eos live rest

/-- The candidates that go on, as live sequences. -/
def liveOf (live : List (Live S)) : List (Cand S) → List (Live S)
  | [] => []
  | c :: rest => { tokens := tokensOf live c.beam ++ [c.token], score := c.score } :: liveOf live rest

/-- Live sequences that count at the end of the search. -/
def close (s : Scores S) : List (Live S) → List (Ended S)
  | [] => []
  | l :: rest => { tokens := l.tokens, sum := l.score, rank := s.per l.score (max l.tokens.length 1) } ::
      close s rest

/-- What a step chooses: the candidates that end, and those that go on. -/
def choose (s : Scores S) (rules : Rules) (width eos : Nat) (last : Bool) (ended : Nat)
    (offers : List (List (Nat × S))) : List (Cand S) × List (Cand S) :=
  match rules with
  | .openAi => openAi s.le width eos ended offers
  | .transformers => transformers s.le width eos last offers

/-- The loop of `search_fused` with `left` tokens to go: the ended sequences at its end. -/
def loop (s : Scores S) (rules : Rules) (width eos : Nat) (offer : Offer S) :
    Nat → List (Live S) → List (Ended S) → List (Ended S)
  | 0, live, ended => if ended.isEmpty then close s live else ended
  | left + 1, live, ended =>
    let last := left == 0
    let found := choose s rules width eos last ended.length (offersOf offer live)
    let ended := ended ++ endedOf s rules eos live found.1
    let ended := match rules with
      | .openAi => ended
      | .transformers => (sort Ended.rank s.le ended).take width
    let next := liveOf live found.2
    let done := match rules with
      | .openAi => width ≤ ended.length
      | .transformers =>
        match ended[width - 1]?, next with
        | some worst, l :: _ => s.le (s.per l.score l.tokens.length) worst.rank
        | some _, [] => true
        | none, _ => false
    if next.isEmpty then ended
    else if done || last then (if ended.isEmpty then close s next else ended)
    else loop s rules width eos offer left next ended

/-- `max_by` of Rust: the last of the best. -/
def bestOf (s : Scores S) : List (Ended S) → Option (Ended S)
  | [] => none
  | e :: rest =>
    match bestOf s rest with
    | none => some e
    | some b => if s.le e.rank b.rank then some b else some e

/-- `search_fused` from an empty text. -/
def search (s : Scores S) (rules : Rules) (width eos limit : Nat) (start : S) (offer : Offer S) :
    Option (Ended S) :=
  bestOf s (loop s rules width eos offer limit [{ tokens := [], score := start }] [])

/-- A step that offers only the best `k` tokens of each beam: `StepOut::Offers`. -/
def fewer (k : Nat) (offer : Offer S) : Offer S := fun live => (offer live).take k

private theorem offersOf_fewer (k : Nat) (offer : Offer S) (live : List (Live S)) :
    offersOf (fewer k offer) live = cut k (offersOf offer live) := by
  induction live with
  | nil => rfl
  | cons l rest ih => simp [offersOf, cut, ih, fewer]

private theorem offersOf_length (offer : Offer S) (live : List (Live S)) :
    (offersOf offer live).length = live.length := by
  induction live with
  | nil => rfl
  | cons l rest ih => simp [offersOf, ih]

private theorem mem_offersOf (offer : Offer S) (live : List (Live S)) (o : List (Nat × S))
    (h : o ∈ offersOf offer live) : ∃ l, o = offer l := by
  induction live with
  | nil => simp [offersOf] at h
  | cons l rest ih =>
    rcases List.mem_cons.1 h with rfl | h
    · exact ⟨l, rfl⟩
    · exact ih h

private theorem liveOf_length (live : List (Live S)) (cs : List (Cand S)) :
    (liveOf live cs).length = cs.length := by
  induction cs with
  | nil => rfl
  | cons c rest ih => simp [liveOf, ih]

private theorem walkOpenAi_kept (width eos ended kept : Nat) (cs : List (Cand S))
    (h : kept < width) : kept + (walkOpenAi width eos ended kept cs).2.length ≤ width := by
  induction cs generalizing ended kept with
  | nil => simp [walkOpenAi]; omega
  | cons c rest ih =>
    unfold walkOpenAi
    split
    · exact ih _ _ h
    · split
      · simp; omega
      · have := ih ended (kept + 1) (by omega)
        simp only [List.length_cons]
        omega

/-- At most `width` sequences go on. -/
theorem kept_le (s : Scores S) (rules : Rules) (width eos ended : Nat) (last : Bool)
    (offers : List (List (Nat × S))) (hw : 0 < width) :
    (choose s rules width eos last ended offers).2.length ≤ width := by
  cases rules with
  | openAi =>
    have := walkOpenAi_kept width eos ended 0 (ranked s.le offers) hw
    simpa [choose, openAi] using this
  | transformers =>
    simp only [choose, transformers, walk_spec, Nat.sub_zero, List.length_take]
    omega

private theorem choose_fewer (s : Scores S) (ho : Total s.le) (rules : Rules) (width eos k ended : Nat)
    (last : Bool) (offer : Offer S) (live : List (Live S)) (hw : 0 < width) (hk : width + 1 ≤ k)
    (hlive : live.length ≤ width) (hgood : ∀ l, Good s.le eos (offer l)) :
    choose s rules width eos last ended (offersOf (fewer k offer) live) =
      choose s rules width eos last ended (offersOf offer live) := by
  have hg : ∀ o ∈ offersOf offer live, Good s.le eos o := by
    intro o hm
    obtain ⟨l, rfl⟩ := mem_offersOf offer live o hm
    exact hgood l
  rw [offersOf_fewer]
  cases rules with
  | openAi => exact openAi_same ho width eos ended k _ hw hk hg
  | transformers =>
    exact transformers_same ho width eos k last _ hk (by rwa [offersOf_length]) hg

/-- **The whole search gives the same text, with the same score, from the best `width + 1` tokens of
each beam as from all tokens**: for every model (`offer`), every rule, every limit, with ties, blocked
tokens (they are not in the list), and beams that have fewer than `width + 1` tokens to offer. -/
theorem search_same (s : Scores S) (ho : Total s.le) (rules : Rules) (width eos limit k : Nat)
    (start : S) (offer : Offer S) (hw : 0 < width) (hk : width + 1 ≤ k)
    (hgood : ∀ l, Good s.le eos (offer l)) :
    search s rules width eos limit start (fewer k offer) =
      search s rules width eos limit start offer := by
  have hloop : ∀ left live ended, live.length ≤ width →
      loop s rules width eos (fewer k offer) left live ended =
        loop s rules width eos offer left live ended := by
    intro left
    induction left with
    | zero => intros; rfl
    | succ left ih =>
      intro live ended hlive
      unfold loop
      dsimp only
      rw [choose_fewer s ho rules width eos k ended.length (left == 0) offer live hw hk hlive hgood]
      have hnext : (liveOf live (choose s rules width eos (left == 0) ended.length
          (offersOf offer live)).2).length ≤ width := by
        rw [liveOf_length]; exact kept_le s rules width eos _ _ _ hw
      rw [ih _ _ hnext]
  unfold search
  rw [hloop limit _ _ (by simpa using hw)]

/-- All live sequences have the same number of tokens. `Places.lean` needs it. -/
theorem same_length (live : List (Live S)) (cs : List (Cand S)) (n : Nat)
    (h : ∀ l ∈ live, l.tokens.length = n) (hb : ∀ c ∈ cs, c.beam < live.length) :
    ∀ l ∈ liveOf live cs, l.tokens.length = n + 1 := by
  induction cs with
  | nil => simp [liveOf]
  | cons c rest ih =>
    intro l hl
    rcases List.mem_cons.1 hl with rfl | hl
    · have hlt := hb c (by simp)
      have := h live[c.beam] (List.getElem_mem hlt)
      simp [tokensOf, List.getElem?_eq_getElem hlt, this]
    · exact ih (fun c hc => hb c (by simp [hc])) l hl

end Search

/-! ## How the best tokens are found

`top_tokens.wgsl`, the kernels of CUDA (`wd_topk_better`) and `top` of the CPU all put the higher logit
first, and of equal ones the lower token. -/

section Top

variable {S : Type} (le : S → S → Bool)

/-- Whether token `a` does not come before `b`: a lower logit, or the same one and a token that is not
lower. An entry is `(token, logit)`. -/
def behind (a b : Nat × S) : Bool := le a.2 b.2 && (!le b.2 a.2 || decide (b.1 ≤ a.1))

theorem behind_total (ho : Total le) : Total (behind le) where
  total a b := by
    unfold behind
    have := ho.total a.2 b.2
    cases h1 : le a.2 b.2 <;> cases h2 : le b.2 a.2 <;> simp [h1, h2] at this ⊢
    omega
  trans {a b c} h1 h2 := by
    unfold behind at *
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at *
    refine ⟨ho.trans h1.1 h2.1, ?_⟩
    cases hca : le c.2 a.2
    · simp
    · right
      have hba := ho.trans h2.1 hca
      have hcb := ho.trans hca h1.1
      rcases h1.2 with h | h
      · rw [hba] at h; contradiction
      rcases h2.2 with h' | h'
      · rw [hcb] at h'; contradiction
      omega

/-- The tokens of a row, best first. -/
def order (l : List (Nat × S)) : List (Nat × S) := sort id (behind le) l

variable {le}

private theorem take_insert {T K : Type} {key : T → K} {lt : K → K → Bool} (c : T) (l : List T) (k : Nat) :
    (insert key lt c (l.take k)).take k = (insert key lt c l).take k := by
  induction l generalizing k with
  | nil => simp
  | cons d rest ih =>
    cases k with
    | zero => simp
    | succ k =>
      simp only [List.take_succ_cons, insert]
      split
      · simp only [List.take_succ_cons]
        cases k with
        | zero => simp
        | succ k => simp [List.take_succ_cons, List.take_take]
      · simp only [List.take_succ_cons, ih]

/-- The lanes of the shaders and the CPU hold only the best `k` so far: putting each token into that
short list gives the first `k` of all. -/
def keep {T K : Type} (key : T → K) (lt : K → K → Bool) (k : Nat) : List T → List T
  | [] => []
  | c :: rest => (insert key lt c (keep key lt k rest)).take k

theorem keep_eq {T K : Type} (key : T → K) (lt : K → K → Bool) (k : Nat) (l : List T) :
    keep key lt k l = (sort key lt l).take k := by
  induction l with
  | nil => simp [keep, sort]
  | cons c rest ih => rw [keep, sort, ih, take_insert]

/-- Logits of different tokens never tie in this order, so the order in which they arrive does not
matter. -/
theorem order_perm (ho : Total le) {l l' : List (Nat × S)} (hp : l.Perm l')
    (hids : l.Pairwise fun a b => a.1 ≠ b.1) : order le l = order le l' := by
  have hb := behind_total le ho
  have hcomm : ∀ (a b : Nat × S) (l : List (Nat × S)), a.1 ≠ b.1 → Sorted id (behind le) l →
      insert id (behind le) a (insert id (behind le) b l) =
        insert id (behind le) b (insert id (behind le) a l) := by
    intro a b l hne hs
    have hstrict : ¬ (behind le a b = true ∧ behind le b a = true) := by
      unfold behind
      cases h1 : le a.2 b.2 <;> cases h2 : le b.2 a.2 <;> simp
      omega
    induction l with
    | nil =>
      simp only [insert, id]
      rcases hb.total a b with h | h
      · have h' : ¬ behind le b a = true := fun h' => hstrict ⟨h, h'⟩
        simp [h, h']
      · have h' : ¬ behind le a b = true := fun h' => hstrict ⟨h', h⟩
        simp [h, h']
    | cons d rest ih =>
      unfold Sorted at hs ih
      rw [List.pairwise_cons] at hs
      by_cases hda : behind le d a = true <;> by_cases hdb : behind le d b = true
      · rcases hb.total a b with h | h
        · have h' : ¬ behind le b a = true := fun h' => hstrict ⟨h, h'⟩
          simp [insert, hda, hdb, h, h']
        · have h' : ¬ behind le a b = true := fun h' => hstrict ⟨h', h⟩
          simp [insert, hda, hdb, h, h']
      · have h' : ¬ behind le a b = true := fun h' => hdb (hb.trans hda h')
        have h := hb.of_not h'
        simp [insert, hda, hdb, h']
      · have h' : ¬ behind le b a = true := fun h' => hda (hb.trans hdb h')
        simp [insert, hda, hdb, h']
      · simp [insert, hda, hdb, ih hs.2]
  unfold order
  induction hp with
  | nil => rfl
  | cons x _ ih => simp only [sort, ih (List.pairwise_cons.1 hids).2]
  | swap x y l =>
    simp only [sort]
    rw [List.pairwise_cons] at hids
    exact hcomm y x _ (hids.1 x (by simp)) (sort_sorted hb l)
  | trans h1 _ ih1 ih2 =>
    rw [ih1 hids, ih2 (h1.pairwise hids fun h => h.symm)]

private theorem insert_behind (c : Nat × S) (l : List (Nat × S)) (k : Nat)
    (hk : k ≤ l.length) (h : ∀ d ∈ l.take k, ¬ behind le d c = true) :
    (insert id (behind le) c l).take k = l.take k := by
  induction l generalizing k with
  | nil => simp at hk; simp [hk]
  | cons d rest ih =>
    cases k with
    | zero => simp
    | succ k =>
      rw [List.take_succ_cons] at h
      have hd := h d (by simp)
      simp only [insert, id, hd, Bool.false_eq_true, ↓reduceIte, List.take_succ_cons]
      rw [ih k (by simpa using hk) fun x hx => h x (by simp [hx])]

/-- **The best `k` of the best `k` of each part are the best `k` of all.** So the lanes, warps and groups
of a GPU can each keep `k` tokens, and only these are compared at the end. -/
theorem best_of_parts (ho : Total le) (a b : List (Nat × S)) (k : Nat)
    (hids : (a ++ b).Pairwise fun x y => x.1 ≠ y.1) :
    (order le ((order le a).take k ++ b)).take k = (order le (a ++ b)).take k := by
  have hb := behind_total le ho
  -- Tokens behind the first `k` of `a` change nothing, one after the other.
  have hdrop : ∀ (tail : List (Nat × S)) (l : List (Nat × S)), k ≤ (order le l).length →
      (∀ t ∈ tail, ∀ d ∈ (order le l).take k, ¬ behind le d t = true) →
      (order le (tail ++ l)).take k = (order le l).take k := by
    intro tail l hlen h
    induction tail with
    | nil => rfl
    | cons t rest ih =>
      have hrest := ih fun t ht => h t (by simp [ht])
      have hlen' : k ≤ (order le (rest ++ l)).length := by
        unfold order at hlen ⊢; rw [sort_length] at hlen ⊢; simp; omega
      show (insert id (behind le) t (order le (rest ++ l))).take k = _
      rw [insert_behind t _ k hlen' (by rw [hrest]; exact h t (by simp)), hrest]
  by_cases hlen : (order le a).length ≤ k
  · rw [List.take_of_length_le hlen]
    congr 1
    refine order_perm ho ((sort_perm a).append_right b) ?_
    exact ((sort_perm a).append_right b).symm.pairwise hids fun h => h.symm
  · have hperm : (a ++ b).Perm ((order le a).drop k ++ ((order le a).take k ++ b)) := by
      rw [← List.append_assoc]
      refine List.Perm.append_right b ?_
      refine (sort_perm a).symm.trans ?_
      conv => lhs; rw [← List.take_append_drop k (sort id (behind le) a)]
      exact List.perm_append_comm
    rw [order_perm ho hperm hids]
    refine (hdrop _ ((order le a).take k ++ b) ?_ ?_).symm
    · have h1 : (order le ((order le a).take k ++ b)).length = _ := sort_length _
      simp only [h1, List.length_append, List.length_take]
      omega
    · intro t ht d hd hbad
      -- The first `k` of the longer list are not behind the first `k` of `a`, which are before `t`.
      exact absurd hbad (ahead a b k t d hb (by omega) hids ht hd)
where
  sort_perm (l : List (Nat × S)) : (sort id (behind le) l).Perm l := by
    induction l with
    | nil => exact List.Perm.nil
    | cons c rest ih => exact (insert_perm c _).trans (ih.cons c)
  insert_perm (c : Nat × S) (l : List (Nat × S)) : (insert id (behind le) c l).Perm (c :: l) := by
    induction l with
    | nil => exact List.Perm.refl _
    | cons d rest ih =>
      unfold insert
      split
      · exact List.Perm.refl _
      · exact (ih.cons d).trans (List.Perm.swap c d rest)
  ahead (a b : List (Nat × S)) (k : Nat) (t d : Nat × S) (hb : Total (behind le))
      (hlen : k < (order le a).length) (hids : (a ++ b).Pairwise fun x y => x.1 ≠ y.1)
      (ht : t ∈ (order le a).drop k)
      (hd : d ∈ (order le ((order le a).take k ++ b)).take k) : ¬ behind le d t = true := by
    intro hbad
    -- `k` tokens of `a` are ahead of `t`, and all of them are ahead of `d` or are `d`: too many.
    obtain ⟨l, hl⟩ : ∃ l, l = (order le a).take k ++ b := ⟨_, rfl⟩
    rw [← hl] at hd
    obtain ⟨i, hi, hget⟩ := List.getElem_of_mem hd
    have hi' : i < k := by simp at hi; omega
    have hsortedA : Sorted id (behind le) (order le a) := sort_sorted hb a
    have hsortedL : Sorted id (behind le) (order le l) := sort_sorted hb l
    have hsplit := List.take_append_drop k (order le a)
    unfold Sorted at hsortedA
    rw [← hsplit, List.pairwise_append] at hsortedA
    have hidsA : (order le a).Pairwise fun x y => x.1 ≠ y.1 :=
      (sort_perm a).symm.pairwise (List.pairwise_append.1 hids).1 fun h => h.symm
    rw [← hsplit, List.pairwise_append] at hidsA
    -- Each of the first `k` of `a` is strictly ahead of `d`.
    have hfirst : ∀ x ∈ (order le a).take k, ¬ behind le x d = true := by
      intro x hx hxd
      have h1 := hsortedA.2.2 x hx t ht
      have h2 : behind le x t = true := hb.trans hxd hbad
      have hne := hidsA.2.2 x hx t ht
      simp only [id] at h1
      unfold behind at h1 h2
      simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h1 h2
      rcases h1.2 with h | h
      · rw [h2.1] at h; contradiction
      rcases h2.2 with h' | h'
      · rw [h1.1] at h'; contradiction
      omega
    -- In the sorted list all of them are before `d`, at a place below `k`.
    have hil : i < (order le l).length := by simp only [List.length_take] at hi; omega
    have hget' : (order le l)[i] = d := by simpa using hget
    have hbefore : ∀ x ∈ (order le a).take k, x ∈ (order le l).take i := by
      intro x hx
      have hxl : x ∈ order le l := (mem_sort x l).2 (hl ▸ List.mem_append_left _ hx)
      obtain ⟨j, hj, hjx⟩ := List.getElem_of_mem hxl
      by_cases hji : j < i
      · rw [← hjx]
        exact List.mem_take_iff_getElem.2 ⟨j, by omega, rfl⟩
      · exfalso
        by_cases hje : j = i
        · subst hje
          rw [hget'] at hjx
          exact hfirst x hx (by rw [hjx]; unfold behind; have := ho.total x.2 x.2; simp_all)
        · have := (List.pairwise_iff_getElem.1 hsortedL) i j hil hj (by omega)
          rw [hget', hjx] at this
          exact hfirst x hx this
    have hnodup : ((order le a).take k).Pairwise fun x y => x.1 ≠ y.1 := hidsA.1
    have hcount := length_le_of_subset _ _ (hnodup.imp fun h he => h (by rw [he])) hbefore
    simp only [List.length_take] at hcount
    simp at hi
    omega
  length_le_of_subset {T : Type} (l m : List T) (hn : l.Pairwise (· ≠ ·)) (h : ∀ x ∈ l, x ∈ m) :
      l.length ≤ m.length := by
    induction l generalizing m with
    | nil => simp
    | cons x rest ih =>
      rw [List.pairwise_cons] at hn
      obtain ⟨p, q, hm⟩ := List.append_of_mem (h x (by simp))
      have := ih (p ++ q) hn.2 fun y hy => by
        have hy' := h y (by simp [hy])
        rw [hm] at hy'
        rcases List.mem_append.1 hy' with h1 | h1
        · exact List.mem_append_left _ h1
        · rcases List.mem_cons.1 h1 with rfl | h1
          · exact absurd rfl (hn.1 _ hy)
          · exact List.mem_append_right _ h1
      rw [hm]
      simp only [List.length_append, List.length_cons] at this ⊢
      omega

/-- The first `n` of a list of sorted parts, one best head after the other: the rounds at the end of
`top_tokens.wgsl` and of `wd_mega_beam_reduce`. -/
def bestHead (le : S → S → Bool) : List (List (Nat × S)) → Option (Nat × S)
  | [] => none
  | [] :: rest => bestHead le rest
  | (c :: _) :: rest =>
    match bestHead le rest with
    | none => some c
    | some d => if behind le d c then some c else some d

/-- Each lane whose next token is the one that won goes on to its next one. -/
def advance (won : Nat × S) : List (List (Nat × S)) → List (List (Nat × S))
  | [] => []
  | [] :: rest => [] :: advance won rest
  | (c :: more) :: rest => (if c.1 == won.1 then more else c :: more) :: advance won rest

def rounds (le : S → S → Bool) : Nat → List (List (Nat × S)) → List (Nat × S)
  | 0, _ => []
  | n + 1, parts =>
    match bestHead le parts with
    | none => []
    | some won => won :: rounds le n (advance won parts)

private theorem bestHead_none (parts : List (List (Nat × S))) (h : bestHead le parts = none) :
    parts.flatten = [] := by
  induction parts with
  | nil => rfl
  | cons part rest ih =>
    cases part with
    | nil => simpa [bestHead] using ih h
    | cons c more =>
      unfold bestHead at h
      split at h
      · contradiction
      · split at h <;> contradiction

private theorem bestHead_spec (ho : Total le) (parts : List (List (Nat × S))) (won : Nat × S)
    (hs : ∀ part ∈ parts, Sorted id (behind le) part) (h : bestHead le parts = some won) :
    won ∈ parts.flatten ∧ ∀ x ∈ parts.flatten, behind le x won = true := by
  have hb := behind_total le ho
  have hself : ∀ x : Nat × S, behind le x x = true := fun x => (hb.total x x).elim id id
  induction parts generalizing won with
  | nil => simp [bestHead] at h
  | cons part rest ih =>
    have hrest := fun won => ih won fun part hp => hs part (by simp [hp])
    cases part with
    | nil => simpa [bestHead] using hrest won (by simpa [bestHead] using h)
    | cons c more =>
      have hc := hs (c :: more) (by simp)
      unfold Sorted at hc
      rw [List.pairwise_cons] at hc
      have hmine : ∀ x ∈ c :: more, behind le x c = true := by
        intro x hx
        rcases List.mem_cons.1 hx with rfl | hx
        · exact hself x
        · exact hc.1 x hx
      unfold bestHead at h
      split at h
      · rename_i hnone
        simp only [Option.some.injEq] at h
        subst h
        rw [List.flatten_cons, bestHead_none rest hnone, List.append_nil]
        exact ⟨by simp, hmine⟩
      · rename_i d hd
        obtain ⟨h1, h2⟩ := hrest d hd
        split at h
        · rename_i hdc
          simp only [Option.some.injEq] at h
          subst h
          refine ⟨by simp, ?_⟩
          intro x hx
          rw [List.flatten_cons] at hx
          rcases List.mem_append.1 hx with hx | hx
          · exact hmine x hx
          · exact hb.trans (h2 x hx) hdc
        · rename_i hdc
          simp only [Option.some.injEq] at h
          subst h
          refine ⟨by simp only [List.flatten_cons]; exact List.mem_append_right _ h1, ?_⟩
          intro x hx
          rw [List.flatten_cons] at hx
          rcases List.mem_append.1 hx with hx | hx
          · exact hb.trans (hmine x hx) (hb.of_not hdc)
          · exact h2 x hx

private theorem advance_perm (won : Nat × S) (parts : List (List (Nat × S)))
    (hids : parts.flatten.Pairwise fun a b => a.1 ≠ b.1) (hw : won ∈ parts.flatten)
    (hhead : ∃ part ∈ parts, part.head? = some won) :
    parts.flatten.Perm (won :: (advance won parts).flatten) := by
  have hnone : ∀ parts : List (List (Nat × S)), (∀ x ∈ parts.flatten, x.1 ≠ won.1) →
      advance won parts = parts := by
    intro parts h
    induction parts with
    | nil => rfl
    | cons part rest ih =>
      have hr := ih fun x hx => h x (by rw [List.flatten_cons]; exact List.mem_append_right _ hx)
      cases part with
      | nil => simp [advance, hr]
      | cons c more =>
        have := h c (by simp)
        simp [advance, hr, this]
  induction parts with
  | nil => simp at hw
  | cons part rest ih =>
    rw [List.flatten_cons, List.pairwise_append] at hids
    obtain ⟨p, hp, hph⟩ := hhead
    rcases List.mem_cons.1 hp with rfl | hp
    · cases p with
      | nil => simp at hph
      | cons c more =>
        simp only [List.head?_cons, Option.some.injEq] at hph
        subst hph
        have : advance c rest = rest := hnone rest fun x hx => (hids.2.2 c (by simp) x hx).symm
        simp [advance, this]
    · have hwr : won ∈ rest.flatten :=
        List.mem_flatten.2 ⟨p, hp, by cases p with
          | nil => simp at hph
          | cons c more => simp at hph; simp [hph]⟩
      have hr := ih hids.2.1 hwr ⟨p, hp, hph⟩
      have hpart : ∀ x ∈ part, x.1 ≠ won.1 := fun x hx => hids.2.2 x hx won hwr
      have hadv : (advance won (part :: rest)).flatten = part ++ (advance won rest).flatten := by
        cases part with
        | nil => simp [advance]
        | cons c more => simp [advance, hpart c (by simp)]
      rw [List.flatten_cons, hadv]
      exact (hr.append_left part).trans List.perm_middle

private theorem bestHead_head (parts : List (List (Nat × S))) (won : Nat × S)
    (h : bestHead le parts = some won) : ∃ part ∈ parts, part.head? = some won := by
  induction parts generalizing won with
  | nil => simp [bestHead] at h
  | cons part rest ih =>
    cases part with
    | nil =>
      obtain ⟨p, hp, h1⟩ := ih won (by simpa [bestHead] using h)
      exact ⟨p, by simp [hp], h1⟩
    | cons c more =>
      unfold bestHead at h
      split at h
      · simp at h; exact ⟨c :: more, by simp, by simp [h]⟩
      · rename_i d hd
        split at h
        · simp at h; exact ⟨c :: more, by simp, by simp [h]⟩
        · simp at h
          obtain ⟨p, hp, h1⟩ := ih d hd
          exact ⟨p, by simp [hp], by simp [h1, h]⟩

/-- **The rounds give the best tokens of all lanes in order.** -/
theorem rounds_eq (ho : Total le) (n : Nat) (parts : List (List (Nat × S)))
    (hs : ∀ part ∈ parts, Sorted id (behind le) part)
    (hids : parts.flatten.Pairwise fun a b => a.1 ≠ b.1) :
    rounds le n parts = (order le parts.flatten).take n := by
  induction n generalizing parts with
  | zero => simp [rounds]
  | succ n ih =>
    unfold rounds
    split
    · rename_i h
      rw [bestHead_none parts h]
      rfl
    · rename_i won h
      obtain ⟨h1, h2⟩ := bestHead_spec ho parts won hs h
      have hp := advance_perm won parts hids h1 (bestHead_head parts won h)
      have hids' := hp.pairwise hids fun h => h.symm
      rw [List.pairwise_cons] at hids'
      have hfirst : ∀ d ∈ order le (advance won parts).flatten, behind le d won = true := by
        intro d hd
        exact h2 d (hp.symm.subset (List.mem_cons_of_mem _ ((mem_sort d _).1 hd)))
      have hrest : ∀ part ∈ advance won parts, Sorted id (behind le) part := still won parts hs
      rw [order_perm ho hp hids, ih _ hrest hids'.2]
      show _ = (insert id (behind le) won (order le (advance won parts).flatten)).take (n + 1)
      rw [insert_front won _ hfirst, List.take_succ_cons]
where
  still (won : Nat × S) (parts : List (List (Nat × S)))
      (hs : ∀ part ∈ parts, Sorted id (behind le) part) :
      ∀ part ∈ advance won parts, Sorted id (behind le) part := by
    induction parts with
    | nil => simp [advance]
    | cons part rest ih =>
      have hr := ih fun p hp => hs p (by simp [hp])
      cases part with
      | nil =>
        intro p hp
        rcases List.mem_cons.1 hp with rfl | hp
        · simp [Sorted]
        · exact hr p hp
      | cons c more =>
        have hc := hs (c :: more) (by simp)
        intro p hp
        rcases List.mem_cons.1 hp with rfl | hp
        · split
          · exact (List.pairwise_cons.1 hc).2
          · exact hc
        · exact hr p hp

/-- The scores of a beam, `score + ((logit - max) - log_sum)` in floats, come in the same order: rounding
can make two of them equal, and cannot turn them around. So the tokens of a beam are `Good`. -/
theorem scores_sorted (ho : Total le) (l : List (Nat × S)) (f : S → S)
    (hf : ∀ a b, le a b = true → le (f a) (f b) = true) :
    (order le l).Pairwise fun a b => le (f b.2) (f a.2) = true := by
  refine List.Pairwise.imp ?_ (sort_sorted (behind_total le ho) l)
  intro a b h
  unfold behind at h
  simp only [id, Bool.and_eq_true] at h
  exact hf _ _ h.1

end Top

/-! ## The bounds are the right ones -/

private def smaller (a b : Int) : Bool := decide (a ≤ b)

/-- With only `width` tokens of each beam a step loses a sequence: here the end of the text is the best
token, and the next best one has to go on. -/
theorem width_is_not_enough :
    (transformers smaller 1 0 false (cut 1 [[(0, 5), (1, 4)]])).2.length = 0 ∧
      (transformers smaller 1 0 false [[(0, 5), (1, 4)]]).2.length = 1 := by
  decide

/-- The order of equal tokens is a choice that the text shows: a GPU has to make the one of the CPU. -/
theorem ties_matter :
    ((transformers smaller 1 0 false [[(1, 5), (2, 5)]]).2.head?.map (·.token)) = some 1 ∧
      ((transformers smaller 1 0 false [[(2, 5), (1, 5)]]).2.head?.map (·.token)) = some 2 := by
  decide

end Trit.Beam
