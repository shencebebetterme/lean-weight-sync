import Std

/-! Whole FP32 tensors, one reused bucket, adjacent gate/up entries.
A bucket is filled completely before any of its callbacks. If a gate view
survives until a later bucket supplies the up projection, every write in that
bucket must be disjoint from the gate interval. No tensor values are needed. -/

namespace WeightSync.Preflight

structure Write where
  bytes : Nat
  bucket : Nat
  offset : Nat
  deriving DecidableEq

structure Pair where
  layer : Nat
  gate : Write
  up : Write
  deriving DecidableEq

inductive Segment where
  | other (item : Write)
  | fused (pair : Pair)
  deriving DecidableEq

structure Plan where
  capacity : Nat
  segments : List Segment
  deriving DecidableEq

def Plan.writes (p : Plan) := p.segments.flatMap fun
  | .other w => [w]
  | .fused pair => [pair.gate, pair.up]

def Plan.pairs (p : Plan) := p.segments.filterMap fun
  | .other _ => none
  | .fused pair => some pair

def Write.stop (w : Write) := w.offset + w.bytes

def Write.contains (w : Write) (i : Nat) : Prop :=
  w.offset ≤ i ∧ i < w.stop

/-- fp32 lengths and offsets are multiples of four, so no alignment gaps. -/
def packed (cap : Nat) : Nat → Nat → List Write → Bool
  | _, _, [] => true
  | k, off, w :: ws =>
    (decide (0 < w.bytes ∧ w.bytes % 4 = 0 ∧ w.bytes ≤ cap) &&
      if off + w.bytes ≤ cap then w.bucket == k && w.offset == off
      else w.bucket == k + 1 && w.offset == 0) &&
      packed cap w.bucket w.stop ws

/-- Even before testing leases, check all recorded bucket numbers and offsets. -/
def layout (p : Plan) : Bool :=
  !p.pairs.isEmpty && packed p.capacity 0 0 p.writes &&
  p.pairs.all fun pair => pair.gate.bytes == pair.up.bytes

theorem packed_in_range {cap k off : Nat} {ws : List Write}
    (h : packed cap k off ws) (w : Write) (hw : w ∈ ws) :
    w.stop ≤ cap ∧ 0 < w.bytes ∧ w.bytes % 4 = 0 := by
  induction ws generalizing k off with
  | nil => contradiction
  | cons a rest ih =>
    simp only [packed, Bool.and_eq_true, decide_eq_true_eq] at h
    rcases List.mem_cons.mp hw with rfl | member
    · obtain ⟨⟨⟨size, aligned, fits⟩, start⟩, _⟩ := h
      refine ⟨?_, size, aligned⟩
      split at start <;> simp only [Bool.and_eq_true, beq_iff_eq] at start <;>
        unfold Write.stop <;> omega
    · exact ih h.2 member

structure Hit where
  layer : Nat
  gateBucket : Nat
  upBucket : Nat
  first : Nat
  stop : Nat
  deriving DecidableEq

def touches (pair : Pair) (w : Write) : Bool :=
  w.bucket == pair.up.bucket &&
  decide (max pair.gate.offset w.offset < min pair.gate.stop w.stop)

def intersections (writes : List Write) (pair : Pair) : List Hit :=
  if pair.gate.bucket = pair.up.bucket then [] else
    (writes.filter (touches pair)).map fun w =>
      ⟨pair.layer, pair.gate.bucket, pair.up.bucket, max pair.gate.offset w.offset,
       min pair.gate.stop w.stop⟩

def Plan.hits (p : Plan) := p.pairs.flatMap (intersections p.writes)

def check (p : Plan) : Bool := layout p && p.hits.isEmpty

/-- This predicate quantifies over all live gate bytes and all writes in
    the next bucket, including writes to unrelated layers. -/
def NoOverwrite (p : Plan) : Prop :=
  ∀ pair ∈ p.pairs, pair.gate.bucket ≠ pair.up.bucket →
    ∀ w ∈ p.writes, w.bucket = pair.up.bucket →
    ∀ i, pair.gate.contains i → ¬ w.contains i

theorem touches_iff {pair : Pair} {w : Write} :
    touches pair w = true ↔ w.bucket = pair.up.bucket ∧
      ∃ i, pair.gate.contains i ∧ w.contains i := by
  simp only [touches, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, Write.contains]
  constructor
  · rintro ⟨eq, hit⟩
    exact ⟨eq, max pair.gate.offset w.offset, by omega⟩
  · rintro ⟨eq, _, _, _⟩
    exact ⟨eq, by omega⟩

theorem no_hits_iff {p : Plan} : p.hits = [] ↔ NoOverwrite p := by
  simp only [Plan.hits, List.flatMap_eq_nil_iff, intersections]
  constructor
  · intro none pair member across w hw id i inside overwritten
    have impossible := none pair member
    rw [ite_eq_right across, List.map_eq_nil_iff] at impossible
    have hit := List.mem_filter.mpr ⟨hw, touches_iff.mpr ⟨id, i, inside, overwritten⟩⟩
    rw [impossible] at hit
    contradiction
  · intro safe pair hp
    split
    · rfl
    · rename_i across
      apply List.map_eq_nil_iff.mpr
      apply List.filter_eq_nil_iff.mpr
      intro w hw hit
      obtain ⟨id, i, inside, overwritten⟩ := touches_iff.mp hit
      exact safe pair hp across w hw id i inside overwritten

/-- A receiver may detach selected gate tensors before it returns the
    bucket. All remaining views must survive until their up callback. -/
def Protected (p : Plan) (detached : Nat → Prop) : Prop :=
  ∀ pair ∈ p.pairs, ¬ detached pair.layer → pair.gate.bucket ≠ pair.up.bucket →
    ∀ w ∈ p.writes, w.bucket = pair.up.bucket →
    ∀ i, pair.gate.contains i → ¬ w.contains i

def Plan.blockers (p : Plan) := (p.hits.map Hit.layer).eraseDups

/-- Characterize exactly which layers require independent storage if
    the order, single buffer, and deferred consumption policy are fixed. -/
theorem protected_iff {p : Plan} {detached : Nat → Prop} :
    Protected p detached ↔ ∀ l ∈ p.blockers, detached l := by
  simp only [Plan.blockers, List.mem_eraseDups, List.mem_map]
  constructor
  · rintro ok _ ⟨hit, member, rfl⟩
    obtain ⟨pair, hp, hitmem⟩ := List.mem_flatMap.mp member
    unfold intersections at hitmem
    split at hitmem
    · contradiction
    · rename_i across
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hitmem
      obtain ⟨member, touch⟩ := List.mem_filter.mp hw
      obtain ⟨id, i, inside, overwritten⟩ := touches_iff.mp touch
      exact Classical.byContradiction fun miss => ok pair hp miss across w member id i inside overwritten
  · intro guarded pair hp miss across w member id i inside overwritten
    apply miss
    apply guarded
    let hit := Hit.mk pair.layer pair.gate.bucket pair.up.bucket
      (max pair.gate.offset w.offset) (min pair.gate.stop w.stop)
    refine ⟨hit, List.mem_flatMap.mpr ⟨pair, hp, ?_⟩, rfl⟩
    rw [intersections, ite_eq_right across]
    exact List.mem_map.mpr ⟨w, List.mem_filter.mpr
      ⟨member, touches_iff.mpr ⟨id, i, inside, overwritten⟩⟩, rfl⟩

structure Valid (p : Plan) : Prop where
  supplied : layout p = true
  within : ∀ w ∈ p.writes, w.stop ≤ p.capacity
  intact : NoOverwrite p

theorem checked_iff {p : Plan} : check p = true ↔ Valid p := by
  rw [check, Bool.and_eq_true, List.isEmpty_iff, no_hits_iff]
  constructor
  · rintro ⟨well, safe⟩
    have seq := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp well).1).2
    exact ⟨well, fun w hw => (packed_in_range seq w hw).1, safe⟩
  · intro valid
    exact ⟨valid.supplied, valid.intact⟩

end WeightSync.Preflight
