import WeightSync.Trace

/-!
A loader call can return before its data is consumed. Model an offer as
a whole-buffer write, and consumption as the actual copy into a materialized
(non-meta) parameter. Each worker offers one gate and one up tensor.
-/

namespace WeightSync.Bucket

structure Lease where
  slot : Nat
  offer : Nat
  consume : Nat
  deriving DecidableEq

structure Events where
  rank : Nat
  gate : Lease
  up : Lease
  deriving DecidableEq

/-- Four different local ticks in a total order. Each copy follows its offer. -/
def ordered (q : Events) : Bool :=
  decide (q.gate.offer < q.gate.consume ∧ q.up.offer < q.up.consume ∧
    q.gate.offer ≠ q.up.offer ∧ q.gate.consume ≠ q.up.consume ∧
    q.gate.offer ≠ q.up.consume ∧ q.gate.consume ≠ q.up.offer)

/-- No outstanding views on the same storage at the instant of a refill. -/
def separate (q : Events) : Bool :=
  decide (q.gate.slot ≠ q.up.slot ∨ q.gate.consume < q.up.offer ∨ q.up.consume < q.gate.offer)

def put {α : Type} (query lease : Lease) (payload : α) (prev : Option α) : Option α :=
  if lease.offer ≤ query.consume ∧ lease.slot = query.slot then some payload else prev

/-- Replay both writes in timestamp order, looking up each slot at its read. -/
def reads {α : Type} (q : Events) (g u : α) : Option α × Option α :=
  let atCopy := fun r =>
    if q.gate.offer < q.up.offer then put r q.up u (put r q.gate g none)
    else put r q.gate g (put r q.up u none)
  (atCopy q.gate, atCopy q.up)

/-- Closed form of the two actual reads. With overlapping leases on a shared
    destination, both reads see whichever payload was offered second. -/
theorem read_values {q : Events} (h : ordered q = true) {α : Type} (g u : α) :
    reads q g u =
      if separate q then (some g, some u)
      else if q.gate.offer < q.up.offer then (some u, some u) else (some g, some g) := by
  simp only [ordered, decide_eq_true_eq] at h
  simp only [reads, put, separate, decide_eq_true_eq]
  grind

def Stable (q : Events) : Prop :=
  ∀ (α : Type) (g u : α), reads q g u = (some g, some u)

/-- Quantification over possible source data is essential. Two equal
    projections mask a collision in every in-sample byte comparison. -/
theorem lifetime_iff {q : Events} (h : ordered q = true) :
    separate q = true ↔ Stable q := by
  constructor
  · intro safe α g u
    rw [read_values h, ite_eq_left safe]
  · intro all
    have two := all Bool false true
    rw [read_values h] at two
    split at two
    · assumption
    · split at two <;> contradiction

/-- Each slot holds a full row-major matrix. The rank's view is selected
    only after replaying writes, using the actual source storage identity. -/
def predicts (s : Shape) (f : Frame) (w : Worker) (q : Events) : Bool :=
  let order := if q.gate.consume < q.up.consume then [Part.gate, Part.up] else [Part.up, Part.gate]
  w.writes.map Copy.part == order &&
  match reads q f.gate f.up with
  | (some g, some u) => w.fused == expected s {f with gate := g, up := u} w.rank
  | _ => false

def explained (t : Trace) (qs : List Events) : Bool :=
  match t.frames with
  | [f] =>
    qs.map Events.rank == f.workers.map Worker.rank &&
    qs.all ordered &&
    (f.workers.zip qs).all fun (w, q) => predicts t.shape f w q
  | _ => false

def check (t : Trace) (qs : List Events) : Bool :=
  explained t qs && qs.all separate

structure Valid (t : Trace) (qs : List Events) : Prop where
  consistent : explained t qs = true
  stable : ∀ q ∈ qs, Stable q

theorem safe_iff {t : Trace} {qs : List Events} : check t qs = true ↔ Valid t qs := by
  have orderedAll (h : explained t qs = true) : ∀ q ∈ qs, ordered q = true := by
    unfold explained at h
    split at h
    · exact List.all_eq_true.mp (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp h).1).2
    · contradiction
  rw [check, Bool.and_eq_true, List.all_eq_true]
  constructor
  · rintro ⟨consistent, safe⟩
    exact ⟨consistent, fun q hq => (lifetime_iff (orderedAll consistent q hq)).mp (safe q hq)⟩
  · intro v
    exact ⟨v.consistent, fun q hq => (lifetime_iff (orderedAll v.consistent q hq)).mpr (v.stable q hq)⟩

end WeightSync.Bucket
