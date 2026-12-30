import WeightSync.Preflight

/-! For a valid recorded packing, characterize exactly the capacities that
    preserve every placement. Determine whether another packing of the same
    order can avoid a demonstrated overwrite at those capacities. -/

namespace WeightSync.Preflight

def lower : List Write → Nat
  | [] => 0
  | w :: ws => max w.stop (lower ws)

/-- Exclusive upper bound. At a split, the first tensor in the new bucket
    must not fit into the previous one. The limit handles a one-bucket plan. -/
def upper (limit : Nat) : Nat → Nat → List Write → Nat
  | _, _, [] => limit
  | k, off, w :: ws =>
      min (if w.bucket = k then limit else off + w.bytes)
          (upper limit w.bucket w.stop ws)

theorem packed_band {old k off limit : Nat} {ws : List Write}
    (h : packed old k off ws = true) (n : Nat) (hn : n < limit) :
    packed n k off ws = true ↔ lower ws ≤ n ∧ n < upper limit k off ws := by
  induction ws generalizing k off with
  | nil => simp [packed, lower, upper, hn]
  | cons w tail ih =>
    rw [packed, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨size, aligned, fits⟩, dest⟩, next⟩ := h
    rw [packed, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq, ih next, lower, upper]
    split at dest <;> simp only [Bool.and_eq_true, beq_iff_eq] at dest <;>
      split <;> simp only [Bool.and_eq_true, beq_iff_eq, Write.stop] <;> split <;> omega

def Plan.least (p : Plan) := lower p.writes
def Plan.past (p : Plan) := upper (2 ^ 63) 0 0 p.writes

theorem layout_band {p : Plan} (h : layout p = true) (n : Nat) (hn : n < 2 ^ 63) :
    layout {p with capacity := n} = true ↔ p.least ≤ n ∧ n < p.past := by
  rw [layout, Bool.and_eq_true, Bool.and_eq_true] at h
  unfold layout
  change ((!p.pairs.isEmpty && packed n 0 0 p.writes && p.pairs.all _) = true) ↔ _
  rw [Bool.and_eq_true, Bool.and_eq_true, h.1.1, h.2, packed_band h.1.2 n hn]
  simp [Plan.least, Plan.past]

theorem unique_placements {c k off : Nat} {xs ys : List Write}
    (hx : packed c k off xs) (hy : packed c k off ys)
    (same : xs.map Write.bytes = ys.map Write.bytes) : xs = ys := by
  induction xs generalizing ys k off with
  | nil => simpa using same
  | cons w ws ih =>
    cases ys with
    | nil => contradiction
    | cons v vs =>
      obtain ⟨eq, tail⟩ := List.cons.inj same
      rw [packed, Bool.and_eq_true, Bool.and_eq_true] at hx hy
      have u := hx.1.2
      have z := hy.1.2
      have first : w = v := by
        split at u <;> split at z <;>
          simp only [Bool.and_eq_true, beq_iff_eq] at u z <;> cases w <;> cases v <;> grind
      subst v
      exact congrArg (List.cons w) (ih hx.2 hy.2 tail)

/-- Roles distinguish gate/up source layers from other weights. -/
def Segment.role : Segment → Option Nat
  | .other _ => none
  | .fused p => some p.layer

def Segment.items : Segment → List Write
  | .other w => [w]
  | .fused p => [p.gate, p.up]

theorem unique_segments {xs ys : List Segment}
    (shape : xs.map Segment.role = ys.map Segment.role)
    (contents : xs.flatMap Segment.items = ys.flatMap Segment.items) : xs = ys := by
  induction xs generalizing ys with
  | nil => simpa using shape
  | cons a as ih =>
    cases ys with
    | nil => contradiction
    | cons b bs =>
      obtain ⟨role, tail⟩ := List.cons.inj shape
      cases a <;> cases b <;> simp only [Segment.role] at role
      · simp only [List.flatMap_cons, Segment.items, List.singleton_append, List.cons.injEq] at contents
        rw [contents.1, ih tail contents.2]
      · contradiction
      · contradiction
      · rename_i p q
        simp only [List.flatMap_cons, Segment.items, List.cons_append, List.nil_append,
          List.cons.injEq] at contents
        have pq : p = q := by cases p <;> cases q <;> grind
        rw [pq, ih tail contents.2.2]

def Plan.inventory (p : Plan) :=
  (p.segments.map Segment.role, p.writes.map Write.bytes)

theorem deterministic {p q : Plan} (hp : layout p) (hq : layout q)
    (capacity : p.capacity = q.capacity) (same : p.inventory = q.inventory) : p = q := by
  rw [layout, Bool.and_eq_true, Bool.and_eq_true] at hp hq
  obtain ⟨roles, sizes⟩ := Prod.mk.inj same
  have seq := hp.1.2
  rw [capacity] at seq
  have eq := unique_placements seq hq.1.2 sizes
  have parts := unique_segments roles eq
  cases p <;> cases q <;> grind

/-- Any valid recording of the same inventory at a capacity in this band
    would have to use the same, overlapping placements. -/
theorem excludes {p q : Plan} (hp : layout p) (bad : ¬ NoOverwrite p)
    (same : q.inventory = p.inventory)
    (bound : q.capacity < 2 ^ 63) (lo : p.least ≤ q.capacity) (hi : q.capacity < p.past) :
    ¬ Valid q := by
  intro good
  have equal := deterministic good.supplied
    ((layout_band hp _ bound).mpr ⟨lo, hi⟩) rfl same
  have safe := good.intact
  rw [equal] at safe
  exact bad safe

end WeightSync.Preflight
