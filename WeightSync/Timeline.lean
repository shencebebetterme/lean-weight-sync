import WeightSync.Trace

namespace WeightSync

def Frame.covers (f : Frame) (i : Nat) : Prop := f.start ≤ i ∧ i < f.stop

/-- Adjacent half-open ranges, one nonempty batch per release. The first
    version may be arbitrary. Versions may skip numbers and cannot regress. -/
inductive Timeline (n : Nat) : Nat → Nat → List Frame → Prop
  | done {lower} : Timeline n lower n []
  | step {lower start f fs} (later : lower ≤ f.version) (published : f.label = f.version)
      (first : f.start = start) (active : f.inputs ≠ []) (last : f.stop = f.start + f.inputs.length)
      (tail : Timeline n (f.version + 1) f.stop fs) :
      Timeline n lower start (f :: fs)

theorem schedule_iff {n lower start : Nat} {fs : List Frame} :
    schedule n lower start fs = true ↔ Timeline n lower start fs := by
  induction fs generalizing lower start with
  | nil =>
    simp only [schedule, beq_iff_eq]
    constructor
    · rintro rfl
      exact .done
    · intro h
      cases h
      rfl
  | cons f fs ih =>
    simp only [schedule, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, Bool.not_eq_true',
      List.isEmpty_eq_false_iff, ih]
    constructor
    · rintro ⟨⟨⟨⟨⟨later, published⟩, first⟩, active⟩, last⟩, tail⟩
      exact .step later published first active last tail
    · intro h
      cases h with
      | step later published first active last tail =>
        exact ⟨⟨⟨⟨⟨later, published⟩, first⟩, active⟩, last⟩, tail⟩

namespace Timeline

variable {n lower start : Nat} {fs : List Frame}

theorem bounds (h : Timeline n lower start fs) : start ≤ n := by
  induction h with
  | done => exact Nat.le_refl _
  | step _ _ first _ last _ ih => omega

theorem member (h : Timeline n lower start fs) {g : Frame} (hg : g ∈ fs) :
    start ≤ g.start ∧ g.start < g.stop ∧ g.stop ≤ n ∧
    lower ≤ g.version ∧ g.label = g.version ∧ g.stop = g.start + g.inputs.length := by
  induction h with
  | done => contradiction
  | step later published first active last tail ih =>
    have pos := List.length_pos_iff.mpr active
    rcases List.mem_cons.mp hg with rfl | rest
    · have le := tail.bounds
      omega
    · obtain ⟨_, _, _, _, _, _⟩ := ih rest
      omega

/-- Every in-scope token belongs to one frame and all earlier ranges use
    strictly lower versions. This excludes gaps and cross-frame reuse. -/
theorem assignment (h : Timeline n lower start fs) (i : Nat) (lo : start ≤ i) (hi : i < n) :
    ∃ f ∈ fs, f.covers i ∧ (∀ g ∈ fs, g.covers i → g = f) ∧
      (∀ g ∈ fs, g.stop ≤ i → g.version < f.version) := by
  induction h with
  | done => omega
  | @step _ _ f fs _ _ first _ last tail ih =>
    by_cases earlier : i < f.stop
    · refine ⟨f, List.mem_cons_self, ⟨by omega, earlier⟩, ?_, ?_⟩
      · intro g hg within
        rcases List.mem_cons.mp hg with rfl | rest
        · rfl
        · have after := (tail.member rest).1
          have before := within.1
          omega
      · intro g hg stop
        rcases List.mem_cons.mp hg with rfl | rest
        · omega
        · obtain ⟨_, _, _⟩ := tail.member rest
          omega
    · obtain ⟨g, hg, within, only, before⟩ := ih (by omega)
      refine ⟨g, List.mem_cons_of_mem _ hg, within, ?_, ?_⟩
      · intro w hw covers
        rcases List.mem_cons.mp hw with rfl | rest
        · exact absurd covers.2 earlier
        · exact only w rest covers
      · intro w hw stops
        rcases List.mem_cons.mp hw with rfl | rest
        · exact (tail.member hg).2.2.2.1
        · exact before w rest stops

end Timeline
end WeightSync
