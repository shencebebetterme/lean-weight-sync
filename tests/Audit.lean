import Lean
import WeightSync.Materialized

open Lean in
run_cmd do
  let env ← getEnv
  let mut count : Nat := 0
  for name in env.header.moduleNames, info in env.header.moduleData do
    if (`WeightSync).isPrefixOf name then
      for c in info.constants do
        if c.isAxiom then throwError "axiom in {name}: {c.name}"
        if c.isTheorem then
          count := count + 1
          for dep in ← collectAxioms c.name do
            unless [``propext, ``Classical.choice, ``Quot.sound].contains dep do
              throwError "unexpected axiom {dep} in {c.name}"
  if count == 0 then throwError "no project theorems"
  logInfo m!"Checked {count} theorem declarations."

#print axioms WeightSync.sound
#print axioms WeightSync.complete
#print axioms WeightSync.unique_owner
#print axioms WeightSync.parallel_rows
#print axioms WeightSync.Bucket.lifetime_iff
#print axioms WeightSync.Preflight.checked_iff
#print axioms WeightSync.Preflight.protected_iff
#print axioms WeightSync.Preflight.layout_band
#print axioms WeightSync.Preflight.excludes
#print axioms WeightSync.Release.checked_iff
#print axioms WeightSync.Release.reconstruct
#print axioms WeightSync.Release.no_alias
#print axioms WeightSync.Release.Materialized.exact_words
#print axioms WeightSync.Release.Scan.Shown.different
#print axioms WeightSync.Release.Bound.identifies
#print axioms WeightSync.Release.Materialized.present
