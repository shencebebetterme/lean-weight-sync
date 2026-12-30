import WeightSync.Trace

namespace WeightSync

/-- Overlapping words only. Shape defects fail independently even when
    the common prefix contains no different words. -/
structure Difference where
  version : Nat
  rank : Nat
  part : Part
  sourceRow : Nat
  fusedRow : Nat
  col : Nat
  wanted : Nat
  found : Nat
  previous : Option Nat
  deriving DecidableEq

def workerDiffs (s : Shape) (f : Frame) (prev : Option Frame) (w : Worker) :
    List Difference :=
  if f.gate.length != s.height || f.up.length != s.height then [] else
  ((expected s f w.rank).zip w.fused).zipIdx.flatMap fun ((trainer, resident), dst) =>
    let p := if dst < s.blockRows then Part.gate else Part.up
    let row := w.rank * s.blockRows + (dst - p.offset s)
    (trainer.zip resident).zipIdx.filterMap fun ((wanted, found), j) =>
      if wanted == found then none else
      let previous := prev.bind fun old => ((old.source p)[row]?).bind fun xs => xs[j]?
      some ⟨f.version, w.rank, p, row, dst, j, wanted, found, previous⟩

def changes (s : Shape) : Option Frame → List Frame → List Difference
  | _, [] => []
  | prev, f :: fs => f.workers.flatMap (workerDiffs s f prev) ++ changes s (some f) fs

/-- A report compares observations twice: against the resident tensor and
    against the trainer. They can differ even when every observed output
    is a faithful application of the resident weights. -/
structure Report where
  timeline : Bool
  layout : Bool
  acknowledged : Bool
  copied : Bool
  resident : Bool
  selfConsistent : Bool
  servedMatch : Bool
  holdoutMatch : Bool
  servedWords : Nat
  residentWords : Nat
  differingWords : Nat
  first : Option Difference
  deriving DecidableEq

private def everyWorker (t : Trace) (p : Frame → Worker → Bool) : Bool :=
  t.frames.all fun f => f.workers.all (p f)

private def wordCount (t : Trace) (read : Worker → Matrix) : Nat :=
  (t.frames.flatMap fun f => f.workers.flatMap fun w => (read w).map List.length).sum

def diagnose (t : Trace) : Report :=
  let changed := changes t.shape none t.frames
  { timeline := 0 < t.numTokens && schedule t.numTokens 0 0 t.frames
    layout := 0 < t.shape.world && 0 < t.shape.blockRows && 0 < t.shape.width &&
      t.frames.all (layout t.shape)
    acknowledged := everyWorker t fun f w => w.ack == f.version
    copied := everyWorker t fun _ w =>
      w.writes == plan t.shape w.rank || w.writes == (plan t.shape w.rank).reverse
    resident := everyWorker t fun f w => w.fused == expected t.shape f w.rank
    selfConsistent := everyWorker t fun f w =>
      w.served == served w.fused f.inputs && w.holdout == column w.fused f.probe
    servedMatch := everyWorker t fun f w => w.served == served (expected t.shape f w.rank) f.inputs
    holdoutMatch := everyWorker t fun f w => w.holdout == column (expected t.shape f w.rank) f.probe
    servedWords := wordCount t Worker.served
    residentWords := wordCount t Worker.fused
    differingWords := changed.length
    first := changed.head? }

end WeightSync
