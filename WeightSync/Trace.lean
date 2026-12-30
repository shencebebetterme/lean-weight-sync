import Std

/-!
Replay a barrier-separated sequence of dense BF16 gate and up projections.
The two lists from the trainer are row-major. Each tensor-parallel worker owns
a contiguous block of rows of *each* input. Its local tensor concatenates the
gate block and the up block, in that order, even for reversed delivery.
-/

namespace WeightSync

abbrev Row := List Nat
abbrev Matrix := List Row

structure Shape where
  world : Nat
  blockRows : Nat
  width : Nat
  deriving DecidableEq

inductive Part where
  | gate
  | up
  deriving DecidableEq

/-- One contiguous, full-width copy observed at the loader boundary. -/
structure Copy where
  part : Part
  src : Nat
  dst : Nat
  count : Nat
  deriving DecidableEq

structure Worker where
  rank : Nat
  ack : Nat
  writes : List Copy
  fused : Matrix
  served : Matrix
  holdout : Row
  deriving DecidableEq

/-- Consecutive synthetic token positions use columns selected by basis vectors.
    The additional held-out column is measured in the same batched forward. -/
structure Frame where
  version : Nat
  start : Nat
  stop : Nat
  label : Nat
  inputs : List Nat
  probe : Nat
  gate : Matrix
  up : Matrix
  workers : List Worker
  deriving DecidableEq

structure Trace where
  shape : Shape
  numTokens : Nat
  frames : List Frame
  deriving DecidableEq

def Shape.height (s : Shape) : Nat := s.world * s.blockRows

def Frame.source (f : Frame) : Part → Matrix
  | .gate => f.gate
  | .up => f.up

def Part.offset (s : Shape) : Part → Nat
  | .gate => 0
  | .up => s.blockRows

def slice (count rank : Nat) (xs : Matrix) :=
  (xs.drop (rank * count)).take count

def expected (s : Shape) (f : Frame) (rank : Nat) : Matrix :=
  slice s.blockRows rank f.gate ++ slice s.blockRows rank f.up

def plan (s : Shape) (rank : Nat) : List Copy :=
  [Part.gate, Part.up].map fun p : Part =>
    ⟨p, rank * s.blockRows, p.offset s, s.blockRows⟩

def column (m : Matrix) (j : Nat) : Row := m.map fun r => r[j]?.getD 0

def served (m : Matrix) (xs : List Nat) : Matrix := xs.map (column m)

def proper (s : Shape) (m : Matrix) : Bool :=
  m.length == s.height && m.all fun row =>
    row.length == s.width && row.all fun x => decide (x < 65536)

def layout (s : Shape) (f : Frame) : Bool :=
  proper s f.gate && proper s f.up &&
  (f.probe :: f.inputs).all (· < s.width) &&
  f.workers.map Worker.rank == List.range s.world

def workerOK (s : Shape) (f : Frame) (w : Worker) : Bool :=
  w.ack == f.version &&
  (w.writes == plan s w.rank || w.writes == (plan s w.rank).reverse) &&
  w.fused == expected s f w.rank &&
  w.served == served w.fused f.inputs &&
  w.holdout == column w.fused f.probe

def schedule (n : Nat) : Nat → Nat → List Frame → Bool
  | _, start, [] => start == n
  | lower, start, f :: fs =>
    (decide (lower ≤ f.version) && f.label == f.version && f.start == start &&
     !f.inputs.isEmpty && f.stop == f.start + f.inputs.length) &&
    schedule n (f.version + 1) f.stop fs

def check (t : Trace) : Bool :=
  decide (0 < t.shape.world ∧ 0 < t.shape.blockRows ∧ 0 < t.shape.width ∧ 0 < t.numTokens) &&
  schedule t.numTokens 0 0 t.frames &&
  t.frames.all fun f => layout t.shape f && f.workers.all (workerOK t.shape f)

end WeightSync
