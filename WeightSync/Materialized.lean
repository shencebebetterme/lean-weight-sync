import WeightSync.Release

/-!
Optional concrete receipts for small files. The kernel receives every selected
physical tensor, before interpreting split or fused layout. It checks prefix
lengths and the exact first differing words against these lists.
-/

namespace WeightSync.Release

structure Image where
  version : Nat
  rank : Option Nat
  layer : Nat
  slot : Nat
  words : List Nat

abbrev Memory := List Image

def Memory.tensor (m : Memory) (v : Nat) (r : Option Nat) (l slot : Nat) :=
  ((m.find? fun x =>
    x.version == v && x.rank == r && x.layer == l && x.slot == slot).map Image.words).getD []

def Memory.source (m : Memory) : Trainer :=
  fun v l p => ((m.tensor v none l p.slot)[p.word]?).getD 0

def Memory.target (m : Memory) : Receiver :=
  fun v r l p => ((m.tensor v (some r) l p.slot)[p.word]?).getD 0

/-- Check the whole reported prefix and, for a disagreement, the first
    unequal machine word that follows it. Neither digest participates. -/
abbrev Scan.Shown (s : Scan) (x y : List Nat) : Prop :=
  s.source.word + s.words ≤ x.length ∧ s.target.word + s.words ≤ y.length ∧
  ((x.drop s.source.word).take s.matched = (y.drop s.target.word).take s.matched) ∧
  ((s.matched = s.words ∧ s.first = none) ∨
    (s.matched < s.words ∧
     (x[s.source.word + s.matched]?).getD 0 ≠ (y[s.target.word + s.matched]?).getD 0 ∧
     s.first = some ⟨(x[s.source.word + s.matched]?).getD 0,
                     (y[s.target.word + s.matched]?).getD 0⟩))

abbrev Scan.FromFiles (s : Scan) (m : Memory) (v r l : Nat) :=
  s.Shown (m.tensor v none l s.source.slot) (m.tensor v (some r) l s.target.slot)

abbrev Materialized (t : Trace) (m : Memory) :=
  ∀ u ∈ t.updates, ∀ w ∈ u.workers, ∀ e ∈ w.pairs,
    e.gate.FromFiles m u.version w.rank e.layer ∧ e.up.FromFiles m u.version w.rank e.layer

theorem Scan.Shown.agrees {x y : List Nat} {s : Scan} (h : s.Shown x y)
    {i : Nat} (hi : i < s.matched) :
    x[s.source.word + i]? = y[s.target.word + i]? := by
  have atIndex := congrArg (fun v : List Nat => v[i]?) h.2.2.1
  simpa only [List.getElem?_take_of_lt hi, List.getElem?_drop] using atIndex

theorem Materialized.observed {t : Trace} {m : Memory} (h : Materialized t m) :
    Observed t m.source m.target := by
  intro u hu w hw e he p j hj
  have files : (e.get p).FromFiles m u.version w.rank e.layer := by
    cases p
    · exact (h u hu w hw e he).1
    · exact (h u hu w hw e he).2
  exact congrArg (fun x => x.getD 0) (files.agrees hj)

theorem Materialized.exact_words {t : Trace} {m : Memory}
    (h : Materialized t m) (ok : Valid t) (u : Update) (hu : u ∈ t.updates)
    (l : Layer) (hl : l ∈ t.layers) (p : Part) (i : Nat) (hi : i < t.world * l.size) :
    ∃ w ∈ u.workers, w.rank = i / l.size ∧ w.ack = u.version ∧
      m.source u.version l.id (u.trainer.place (t.world * l.size) p i) =
      m.target u.version w.rank l.id (w.format.place l.size p (i % l.size)) :=
  reconstruct ok h.observed u hu l hl p i hi

/-- Lookups in the named physical tensors. Absent positions stay absent. -/
def Memory.cell (m : Memory) (v : Nat) (r : Option Nat) (l : Nat) (p : Position) :=
  (m.tensor v r l p.slot)[p.word]?

theorem Scan.Shown.contains {x y : List Nat} {s : Scan} (h : s.Shown x y)
    {i : Nat} (hi : i < s.matched) :
    ∃ z, x[s.source.word + i]? = some z ∧ y[s.target.word + i]? = some z := by
  have bound : s.matched ≤ s.words := by
    rcases h.2.2.2 with clean | fault
    · exact Nat.le_of_eq clean.1
    · exact Nat.le_of_lt fault.1
  have src := h.1
  have inRange : s.source.word + i < x.length := by omega
  exact ⟨_, List.getElem?_eq_getElem inRange, (h.agrees hi).symm.trans
    (List.getElem?_eq_getElem inRange)⟩

/-- Every selected word exists on both sides, so a missing list entry cannot
    masquerade as a zero. Includes the unique TP worker for this position. -/
theorem Materialized.present {t : Trace} {m : Memory}
    (h : Materialized t m) (ok : Valid t) (u : Update) (hu : u ∈ t.updates)
    (l : Layer) (hl : l ∈ t.layers) (p : Part) (i : Nat) (hi : i < t.world * l.size) :
    ∃ w ∈ u.workers, w.rank = i / l.size ∧ w.ack = u.version ∧
      (∀ v ∈ u.workers, v.rank = i / l.size → v = w) ∧
      ∃ z,
        m.cell u.version none l.id (u.trainer.place (t.world * l.size) p i) = some z ∧
        m.cell u.version (some w.rank) l.id (w.format.place l.size p (i % l.size)) = some z := by
  obtain ⟨w, hw, ack, rank, only, e, he, id, mapped⟩ := ok.positions u hu l hl i hi
  obtain ⟨reached, left, right⟩ := mapped p
  have files : (e.get p).FromFiles m u.version w.rank e.layer := by
    cases p
    · exact (h u hu w hw e he).1
    · exact (h u hu w hw e he).2
  refine ⟨w, hw, rank, ack, only, ?_⟩
  rw [← left, ← right, ← id]
  exact files.contains reached

theorem Scan.Shown.different {x y : List Nat} {s : Scan} (h : s.Shown x y)
    {d : Difference} (bad : s.first = some d) :
    x[s.source.word + s.matched]? = some d.wanted ∧
    y[s.target.word + s.matched]? = some d.found ∧ d.wanted ≠ d.found := by
  obtain ⟨a, b, _, clean | ⟨lt, neq, eq⟩⟩ := h
  · rw [clean.2] at bad
    contradiction
  · have h₁ : s.source.word + s.matched < x.length := by omega
    have h₂ : s.target.word + s.matched < y.length := by omega
    have same := Option.some.inj (eq.symm.trans bad)
    subst d
    simp only [List.getElem?_eq_getElem h₁, List.getElem?_eq_getElem h₂,
      Option.getD_some] at neq ⊢
    exact ⟨True.intro, True.intro, neq⟩

/-- A compact BF16 copy/forward recording uses exactly these physical
    trainer and worker images, including any differing bits. -/
abbrev Memory.SameProbe (m : Memory) (id : Nat) (probe : WeightSync.Trace) :=
  ∀ f ∈ probe.frames,
    m.tensor f.version none id 0 = f.gate.flatten ∧
    m.tensor f.version none id 1 = f.up.flatten ∧
    ∀ w ∈ f.workers, m.tensor f.version (some w.rank) id 0 = w.fused.flatten

end WeightSync.Release
