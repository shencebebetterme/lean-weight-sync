import WeightSync.Geometry
import WeightSync.Timeline
import WeightSync.Diagnostics
import WeightSync.Bucket
import WeightSync.Capacity

namespace WeightSync

/-- Each source projection is copied once, in either arrival order. -/
def Transfers (s : Shape) (w : Worker) : Prop :=
  w.writes = plan s w.rank ∨ w.writes = (plan s w.rank).reverse

/-- The projections and the held-out probe are compared to the trainer's
    rows. Merely agreeing with the worker's own tensor would be weaker. -/
def Measured (s : Shape) (f : Frame) (w : Worker) : Prop :=
  w.served = served (expected s f w.rank) f.inputs ∧
  w.holdout = column (expected s f w.rank) f.probe

structure Safe (s : Shape) (f : Frame) : Prop where
  gate : WellSized s f.gate
  up : WellSized s f.up
  validColumns : ∀ j ∈ f.probe :: f.inputs, j < s.width
  rankIds : f.workers.map Worker.rank = List.range s.world
  loaded : ∀ w ∈ f.workers,
    w.ack = f.version ∧ Transfers s w ∧ RowsAt s f w ∧ Measured s f w
  exactSource : ∀ p, rebuild s f p = f.source p

theorem frame_iff {s : Shape} {f : Frame} :
    (layout s f && f.workers.all (workerOK s f)) = true ↔ Safe s f := by
  simp only [layout, workerOK, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq,
    List.all_eq_true, proper_iff, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨⟨⟨gate, up⟩, cols⟩, ranks⟩, ok⟩
    have placed : ∀ w ∈ f.workers, RowsAt s f w := by
      intro w hw
      exact (placement_iff gate.1 up.1 (rank_bound ranks hw)).mp (ok w hw).1.1.2
    refine ⟨gate, up, cols, ranks, ?_, rebuild_exact ranks gate.1 up.1 placed⟩
    intro w hw
    obtain ⟨⟨⟨⟨ack, writes⟩, eq⟩, rows⟩, probe⟩ := ok w hw
    rw [eq] at rows probe
    exact ⟨ack, writes, placed w hw, rows, probe⟩
  · intro safe
    refine ⟨⟨⟨⟨safe.gate, safe.up⟩, safe.validColumns⟩, safe.rankIds⟩, ?_⟩
    intro w hw
    obtain ⟨ack, writes, rows, served, probe⟩ := safe.loaded w hw
    have eq := (placement_iff safe.gate.1 safe.up.1 (rank_bound safe.rankIds hw)).mpr rows
    rw [← eq] at served probe
    exact ⟨⟨⟨⟨ack, writes⟩, eq⟩, served⟩, probe⟩

/-- An accepted transfer reconstructs not only each matrix, but the
    rank-concatenated outputs of *any* identical row-local calculation.
    The function may include the input vector and any fixed rounding rule. -/
theorem parallel_rows {s : Shape} {f : Frame} (safe : Safe s f)
    (p : Part) {α : Type} (eval : Row → α) :
    (f.workers.flatMap fun w => half s p (w.fused.map eval)) =
      (f.source p).map eval := by
  rw [← safe.exactSource p, rebuild, List.map_flatMap]
  cases p <;> simp [half, List.map_take, List.map_drop]

/-- Each token selects one release. Each input row has one owner in that
    release, whose acknowledgment and gate/up words match its label. -/
def Assigned (t : Trace) (i : Nat) : Prop :=
  ∃ f ∈ t.frames, f.covers i ∧ f.label = f.version ∧
    (∀ g ∈ t.frames, g.covers i → g = f) ∧
    (∀ g ∈ t.frames, g.stop ≤ i → g.version < f.version) ∧
    ∀ j < t.shape.height, ∃ w ∈ f.workers, w.ack = f.label ∧
      w.rank = j / t.shape.blockRows ∧
      (∀ p : Part, w.fused[p.offset t.shape + j % t.shape.blockRows]? = (f.source p)[j]?) ∧
      ∀ v ∈ f.workers, v.rank * t.shape.blockRows ≤ j →
        j < (v.rank + 1) * t.shape.blockRows → v = w

structure Valid (t : Trace) : Prop where
  positive : 0 < t.shape.world ∧ 0 < t.shape.blockRows ∧ 0 < t.shape.width ∧ 0 < t.numTokens
  timeline : Timeline t.numTokens 0 0 t.frames
  releases : ∀ f ∈ t.frames, Safe t.shape f
  positions : ∀ i < t.numTokens, Assigned t i

/-- The checker compares local copies. The conclusion also quantifies over
    all source coordinates and all token positions in the recorded run. -/
theorem sound {t : Trace} (h : check t = true) : Valid t := by
  rw [check, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq, schedule_iff, List.all_eq_true] at h
  simp only [frame_iff] at h
  obtain ⟨⟨positive, timeline⟩, frames⟩ := h
  refine ⟨positive, timeline, frames, ?_⟩
  intro i lt
  obtain ⟨f, hf, covers, unique, before⟩ := timeline.assignment i (Nat.zero_le _) lt
  have safe := frames f hf
  have label := (timeline.member hf).2.2.2.2.1
  refine ⟨f, hf, covers, label, unique, before, ?_⟩
  intro j hj
  obtain ⟨w, hw, rank, cells, only⟩ :=
    unique_owner positive.2.1 safe.rankIds (fun v hv => (safe.loaded v hv).2.2.1) j hj
  exact ⟨w, hw, (safe.loaded w hw).1.trans label.symm, rank, cells, only⟩

theorem complete {t : Trace} (h : Valid t) : check t = true := by
  unfold check
  exact Bool.and_eq_true_iff.mpr ⟨Bool.and_eq_true_iff.mpr
    ⟨decide_eq_true h.positive, schedule_iff.mpr h.timeline⟩,
    List.all_eq_true.mpr fun f hf => frame_iff.mpr (h.releases f hf)⟩

end WeightSync
