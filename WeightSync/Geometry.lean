import WeightSync.Trace

namespace WeightSync

/-- An observed row has one 16-bit word per input coordinate. -/
def WellSized (s : Shape) (m : Matrix) : Prop :=
  m.length = s.height ∧ ∀ row ∈ m, row.length = s.width ∧ ∀ x ∈ row, x < 65536

theorem proper_iff {s : Shape} {m : Matrix} : proper s m = true ↔ WellSized s m := by
  simp [proper, WellSized, List.all_eq_true]

theorem slice_length {s : Shape} {m : Matrix} {rank : Nat}
    (height : m.length = s.height) (bound : rank < s.world) :
    (slice s.blockRows rank m).length = s.blockRows := by
  have hn := Nat.mul_le_mul_right s.blockRows bound
  rw [Nat.succ_mul] at hn
  simp only [slice, List.length_take, List.length_drop, height, Shape.height]
  omega

/-- Slicing each source shard in rank order covers one contiguous prefix.
    This also describes a partial run with a nonzero starting rank. -/
theorem flatten_from (m : Matrix) (size count base : Nat) :
    (List.range' base count).flatMap (fun r => slice size r m) =
      (m.drop (base * size)).take (count * size) := by
  induction count generalizing base with
  | zero => simp
  | succ n ih =>
    rw [List.range'_succ, List.flatMap_cons, ih, Nat.succ_mul n, Nat.add_comm (n * size),
        List.take_add, List.drop_drop, Nat.succ_mul base]
    rfl

theorem flatten_all {s : Shape} {m : Matrix} (h : m.length = s.height) :
    (List.range s.world).flatMap (fun r => slice s.blockRows r m) = m := by
  rw [List.range_eq_range', flatten_from, Nat.zero_mul, List.drop_zero,
      ← show m.length = s.world * s.blockRows from h, List.take_length]

/-- A coordinate in either half of a fused tensor retains its logical source. -/
def RowsAt (s : Shape) (f : Frame) (w : Worker) : Prop :=
  w.fused.length = s.blockRows + s.blockRows ∧
  ∀ p : Part, ∀ i < s.blockRows,
    w.fused[p.offset s + i]? = (f.source p)[w.rank * s.blockRows + i]?

theorem expected_at {s : Shape} {f : Frame} {rank : Nat}
    (gate : f.gate.length = s.height) (bound : rank < s.world) (p : Part)
    (i : Nat) (lt : i < s.blockRows) :
    (expected s f rank)[p.offset s + i]? = (f.source p)[rank * s.blockRows + i]? := by
  have len := slice_length gate bound
  cases p with
  | gate =>
    simp only [Part.offset, Nat.zero_add, expected, Frame.source]
    rw [List.getElem?_append_left (by omega)]
    exact (List.getElem?_take_of_lt lt).trans List.getElem?_drop
  | up =>
    simp only [Part.offset, expected, Frame.source]
    rw [List.getElem?_append_right (by omega), len, Nat.add_sub_cancel_left]
    exact (List.getElem?_take_of_lt lt).trans List.getElem?_drop

/-- Equivalence between a fast contiguous comparison and an independent
    pointwise specification for every local row, with no trailing rows. -/
theorem placement_iff {s : Shape} {f : Frame} {w : Worker}
    (gate : f.gate.length = s.height) (up : f.up.length = s.height)
    (bound : w.rank < s.world) :
    w.fused = expected s f w.rank ↔ RowsAt s f w := by
  have len : (expected s f w.rank).length = s.blockRows + s.blockRows := by
    rw [expected, List.length_append, slice_length gate bound, slice_length up bound]
  constructor
  · intro eq
    exact ⟨eq ▸ len, fun p i lt => by rw [eq, expected_at gate bound p i lt]⟩
  · rintro ⟨h, hrow⟩
    have each (p : Part) (i : Nat) (lt : i < s.blockRows) :
        w.fused[p.offset s + i]? = (expected s f w.rank)[p.offset s + i]? :=
      (hrow p i lt).trans (expected_at gate bound p i lt).symm
    apply List.ext_getElem (h.trans len.symm)
    intro j hj hk
    have raw : w.fused[j]? = (expected s f w.rank)[j]? := by
      by_cases lo : j < s.blockRows
      · simpa [Part.offset] using each .gate j lo
      · have r := each .up (j - s.blockRows) (by omega)
        rwa [Part.offset, Nat.add_sub_cancel' (Nat.le_of_not_gt lo)] at r
    rw [List.getElem?_eq_getElem hj, List.getElem?_eq_getElem hk] at raw
    exact Option.some.inj raw

/-- Project out one local half, before concatenating workers in rank order. -/
def half {α : Type} (s : Shape) (p : Part) (xs : List α) : List α :=
  match p with
  | .gate => xs.take s.blockRows
  | .up => xs.drop s.blockRows

def rebuild (s : Shape) (f : Frame) (p : Part) : Matrix :=
  f.workers.flatMap fun w => half s p w.fused

theorem half_expected {s : Shape} {f : Frame} {rank : Nat}
    (gate : f.gate.length = s.height) (bound : rank < s.world) (p : Part) :
    half s p (expected s f rank) = slice s.blockRows rank (f.source p) := by
  have len := slice_length gate bound
  cases p with
  | gate => simpa only [len, expected, half, Frame.source] using
      (List.take_left (l₁ := slice s.blockRows rank f.gate) (l₂ := slice s.blockRows rank f.up))
  | up => simpa only [len, expected, half, Frame.source] using
      (List.drop_left (l₁ := slice s.blockRows rank f.gate) (l₂ := slice s.blockRows rank f.up))

theorem rank_bound {s : Shape} {f : Frame} {w : Worker}
    (ranks : f.workers.map Worker.rank = List.range s.world) (hw : w ∈ f.workers) :
    w.rank < s.world := List.mem_range.mp (ranks ▸ List.mem_map_of_mem hw)

theorem rank_unique {xs : List Worker} (h : (xs.map Worker.rank).Nodup)
    {u v : Worker} (hu : u ∈ xs) (hv : v ∈ xs) (eq : u.rank = v.rank) : u = v := by
  induction xs with
  | nil => contradiction
  | cons w ws ih =>
    obtain ⟨first, rest⟩ := List.nodup_cons.mp h
    rcases List.mem_cons.mp hu with rfl | tu <;> rcases List.mem_cons.mp hv with rfl | tv
    · rfl
    · exact absurd (List.mem_map.mpr ⟨_, tv, eq.symm⟩) first
    · exact absurd (List.mem_map.mpr ⟨_, tu, eq⟩) first
    · exact ih rest tu tv

/-- No worker-local comparison ever builds a global candidate matrix.
    Joining their halves recovers the exact trainer matrix anyway. -/
theorem rebuild_exact {s : Shape} {f : Frame}
    (ranks : f.workers.map Worker.rank = List.range s.world)
    (gate : f.gate.length = s.height) (up : f.up.length = s.height)
    (placed : ∀ w ∈ f.workers, RowsAt s f w) (p : Part) :
    rebuild s f p = f.source p := by
  have height : (f.source p).length = s.height := by cases p <;> assumption
  have matchLists : f.workers.map (fun w => half s p w.fused) =
      f.workers.map (fun w => slice s.blockRows w.rank (f.source p)) := by
    apply List.map_congr_left
    intro w hw
    have bound := rank_bound ranks hw
    rw [(placement_iff gate up bound).mpr (placed w hw)]
    exact half_expected gate bound p
  calc
    rebuild s f p = (f.workers.map fun w => half s p w.fused).flatten := by
      rfl
    _ = (List.range s.world).flatMap (fun r => slice s.blockRows r (f.source p)) := by
      rw [matchLists, ← ranks, List.flatMap_map]
      rfl
    _ = f.source p := flatten_all height

/-- Every source row, for both matrices, has exactly one worker. Worker
    identity is independent of values, including duplicated or all-zero rows. -/
theorem unique_owner {s : Shape} {f : Frame} (block : 0 < s.blockRows)
    (ranks : f.workers.map Worker.rank = List.range s.world)
    (placed : ∀ w ∈ f.workers, RowsAt s f w) (j : Nat) (hj : j < s.height) :
    ∃ w ∈ f.workers, w.rank = j / s.blockRows ∧
      (∀ p : Part, w.fused[p.offset s + j % s.blockRows]? = (f.source p)[j]?) ∧
      ∀ v ∈ f.workers, v.rank * s.blockRows ≤ j →
        j < (v.rank + 1) * s.blockRows → v = w := by
  have inRanks : j / s.blockRows ∈ f.workers.map Worker.rank := by
    rw [ranks, List.mem_range, Nat.div_lt_iff_lt_mul block]
    exact hj
  obtain ⟨w, hw, eq⟩ := List.mem_map.mp inRanks
  refine ⟨w, hw, eq, ?_, ?_⟩
  · intro p
    rw [(placed w hw).2 p _ (Nat.mod_lt _ block), eq, Nat.mul_comm, Nat.div_add_mod]
  · intro v hv lo hi
    exact rank_unique (ranks ▸ List.nodup_range) hv hw
      ((Nat.div_eq_of_lt_le lo hi).symm.trans eq.symm)

end WeightSync
