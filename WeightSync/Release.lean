import WeightSync

/-!
Complete scans of selected gate/up projections. A position is relative to
a named physical tensor, in words. In split layout slot 0 names gate and
slot 1 names up. Either fused layout has a single slot.

The file reader observes matching prefixes. The proof of equality of actual
words below has an explicit hypothesis connecting these to the two memories.
There is no inference from equal hashes to equal words.
-/
namespace WeightSync.Release

inductive Layout where
  | split | gateUp | upGate
  deriving DecidableEq

inductive Scalar where
  | bf16 | f16 | f32
  deriving DecidableEq

structure Position where
  slot : Nat
  word : Nat
  deriving DecidableEq

def Position.advance (x : Position) (i : Nat) : Position := ⟨x.slot, x.word + i⟩

/-- n words per half. -/
def Layout.place (fmt : Layout) (n : Nat) (p : Part) (i : Nat) : Position :=
  match fmt, p with
  | .split, .up => ⟨1, i⟩
  | .gateUp, .up | .upGate, .gate => ⟨0, n + i⟩
  | _, _ => ⟨0, i⟩

theorem advance (fmt : Layout) (n : Nat) (p : Part) (a b : Nat) :
    (fmt.place n p a).advance b = fmt.place n p (a + b) := by
  cases fmt <;> cases p <;> simp [Layout.place, Position.advance, Nat.add_assoc]

/-- No two distinct logical words alias, including in reversed fusion. -/
theorem no_alias {fmt : Layout} {n i j : Nat} {p q : Part}
    (hi : i < n) (hj : j < n) (same : fmt.place n p i = fmt.place n q j) :
    p = q ∧ i = j := by
  cases fmt <;> cases p <;> cases q <;> simp [Layout.place] at same ⊢ <;> omega

structure Layer where
  id : Nat
  width : Nat
  blockRows : Nat
  dtype : Scalar

def Layer.size (l : Layer) := l.blockRows * l.width

structure Difference where
  wanted : Nat
  found : Nat
  deriving DecidableEq

structure Scan where
  source : Position
  target : Position
  words : Nat
  matched : Nat
  sourceDigest : Nat
  targetDigest : Nat
  first : Option Difference

structure Pair where
  layer : Nat
  gate : Scan
  up : Scan

def Pair.get (s : Pair) : Part → Scan
  | .gate => s.gate
  | .up => s.up

structure Worker where
  rank : Nat
  ack : Nat
  format : Layout
  pairs : List Pair

structure Update where
  version : Nat
  start : Nat
  stop : Nat
  label : Nat
  trainer : Layout
  workers : List Worker

structure Trace where
  world : Nat
  numTokens : Nat
  layers : List Layer
  updates : List Update

abbrev Scan.Correct (s : Scan) (world : Nat) (u : Update) (w : Worker) (l : Layer) (p : Part) :=
  s.source = u.trainer.place (world * l.size) p (w.rank * l.size) ∧
  s.target = w.format.place l.size p 0 ∧ s.words = l.size ∧
  s.matched = s.words ∧ s.sourceDigest = s.targetDigest ∧ s.first = none

abbrev Pair.Correct (e : Pair) (world : Nat) (u : Update) (w : Worker) (l : Layer) :=
  e.layer = l.id ∧ e.gate.Correct world u w l .gate ∧ e.up.Correct world u w l .up

abbrev Worker.Loaded (w : Worker) (t : Trace) (u : Update) :=
  w.ack = u.version ∧ w.pairs.length = t.layers.length ∧
  ∀ x ∈ t.layers.zip w.pairs, x.2.Correct t.world u w x.1

abbrev Update.Complete (u : Update) (t : Trace) :=
  u.workers.map Worker.rank = List.range t.world ∧ ∀ w ∈ u.workers, w.Loaded t u

abbrev Trace.Proper (t : Trace) :=
  0 < t.world ∧ 0 < t.numTokens ∧ t.layers ≠ [] ∧ (t.layers.map Layer.id).Nodup ∧
    ∀ l ∈ t.layers, 0 < l.size

def ordered (tokens : Nat) : Nat → Nat → List Update → Bool
  | _, start, [] => start == tokens
  | lower, start, u :: us =>
    decide (lower ≤ u.version ∧ u.version = u.label ∧ start = u.start ∧ u.start < u.stop) &&
    ordered tokens (u.version + 1) u.stop us

def check (t : Trace) : Bool :=
  decide t.Proper && ordered t.numTokens 0 0 t.updates &&
    t.updates.all (fun u => decide (u.Complete t))

def Update.covers (u : Update) (i : Nat) := u.start ≤ i ∧ i < u.stop

def Assigned (us : List Update) (i : Nat) : Prop :=
  ∃ u ∈ us, u.covers i ∧ u.label = u.version ∧
    (∀ v ∈ us, v.covers i → v = u) ∧
    ∀ v ∈ us, v.stop ≤ i → v.version < u.version

theorem member_bounds {n lower start : Nat} {us : List Update}
    (h : ordered n lower start us) (u : Update) (hu : u ∈ us) :
    start ≤ u.start ∧ u.start < u.stop ∧ lower ≤ u.version := by
  induction us generalizing lower start with
  | nil => contradiction
  | cons v vs ih =>
    rw [ordered, Bool.and_eq_true, decide_eq_true_eq] at h
    rcases List.mem_cons.mp hu with rfl | rest
    · omega
    · have later := ih h.2 rest
      omega

theorem assigned {n lower start i : Nat} {us : List Update}
    (h : ordered n lower start us) (lo : start ≤ i) (hi : i < n) : Assigned us i := by
  induction us generalizing lower start with
  | nil =>
    simp only [ordered, beq_iff_eq] at h
    omega
  | cons u us ih =>
    rw [ordered, Bool.and_eq_true, decide_eq_true_eq] at h
    by_cases here : i < u.stop
    · refine ⟨u, List.mem_cons_self, ⟨by omega, here⟩, by omega, ?_, ?_⟩
      · intro v hv inside
        rcases List.mem_cons.mp hv with rfl | rest
        · rfl
        · have later := member_bounds h.2 v rest
          unfold Update.covers at inside
          omega
      · intro v hv before
        rcases List.mem_cons.mp hv with rfl | rest
        · omega
        · have later := member_bounds h.2 v rest
          omega
    · obtain ⟨v, hv, active, label, only, earlier⟩ := ih h.2 (by omega)
      refine ⟨v, List.mem_cons_of_mem _ hv, active, label, ?_, ?_⟩
      · intro x hx within
        rcases List.mem_cons.mp hx with rfl | rest
        · exact absurd within.2 here
        · exact only x rest within
      · intro x hx before
        rcases List.mem_cons.mp hx with rfl | rest
        · have later := member_bounds h.2 v hv
          omega
        · exact earlier x rest before

private theorem rank_unique {ws : List Worker} (h : (ws.map Worker.rank).Nodup)
    {w v : Worker} (hw : w ∈ ws) (hv : v ∈ ws) (same : v.rank = w.rank) : v = w := by
  induction ws with
  | nil => contradiction
  | cons a xs ih =>
    obtain ⟨head, tail⟩ := List.nodup_cons.mp h
    rcases List.mem_cons.mp hw with rfl | u <;> rcases List.mem_cons.mp hv with rfl | z
    · rfl
    · exact False.elim (head (List.mem_map.mpr ⟨v, z, same⟩))
    · exact False.elim (head (List.mem_map.mpr ⟨w, u, same.symm⟩))
    · exact ih tail u z

/-- For either logical tensor, a global flat word is covered on exactly one
    TP rank. The checked equal prefix reaches that word at the right two
    physical locations, including any preceding fused half. -/
def Covered (t : Trace) (u : Update) (l : Layer) (i : Nat) : Prop :=
  ∃ w ∈ u.workers, w.ack = u.version ∧ w.rank = i / l.size ∧
    (∀ v ∈ u.workers, v.rank = i / l.size → v = w) ∧
    ∃ e ∈ w.pairs, e.layer = l.id ∧
      ∀ p : Part, let scan := e.get p
        let j := i % l.size
        j < scan.matched ∧
        scan.source.advance j = u.trainer.place (t.world * l.size) p i ∧
        scan.target.advance j = w.format.place l.size p j

theorem covered {t : Trace} {u : Update} (proper : t.Proper) (loaded : u.Complete t)
    (l : Layer) (hl : l ∈ t.layers) (i : Nat) (hi : i < t.world * l.size) :
    Covered t u l i := by
  have pos := proper.2.2.2.2 l hl
  have present := List.mem_range.mpr ((Nat.div_lt_iff_lt_mul pos).mpr hi)
  rw [← loaded.1] at present
  obtain ⟨w, hw, rank⟩ := List.mem_map.mp present
  obtain ⟨ack, size, seen⟩ := loaded.2 w hw
  have mapped := List.map_fst_zip (Nat.le_of_eq size.symm)
  have contains : l ∈ (t.layers.zip w.pairs).map Prod.fst := mapped.symm ▸ hl
  obtain ⟨⟨_, e⟩, member, rfl⟩ := List.mem_map.mp contains
  obtain ⟨id, gate, up⟩ := seen _ member
  refine ⟨w, hw, ack, rank, fun v hv vr => rank_unique
    (loaded.1.symm ▸ List.nodup_range) hw hv (vr.trans rank.symm),
    e, (List.of_mem_zip member).2, id, ?_⟩
  intro p
  rename_i layer
  have exactScan : (e.get p).Correct t.world u w layer p := by
    cases p
    · exact gate
    · exact up
  obtain ⟨src, dst, amount, matched, _, _⟩ := exactScan
  dsimp only
  rw [matched, amount, src, dst, advance, advance, Nat.zero_add]
  have offset : w.rank * layer.size + i % layer.size = i := by
    rw [rank, Nat.mul_comm]
    exact Nat.div_add_mod _ _
  rw [offset]
  exact ⟨Nat.mod_lt _ pos, rfl, rfl⟩

structure Valid (t : Trace) : Prop where
  proper : t.Proper
  timeline : ordered t.numTokens 0 0 t.updates = true
  releases : ∀ u ∈ t.updates, u.Complete t
  tokens : ∀ i < t.numTokens, Assigned t.updates i
  positions : ∀ u ∈ t.updates, ∀ l ∈ t.layers, ∀ i < t.world * l.size, Covered t u l i

theorem checked_iff {t : Trace} : check t = true ↔ Valid t := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true]
  constructor
  · rintro ⟨⟨proper, timeline⟩, all⟩
    exact ⟨proper, timeline, all, fun _ h => assigned timeline (Nat.zero_le _) h,
           fun u hu => covered proper (all u hu)⟩
  · intro h
    exact ⟨⟨h.proper, h.timeline⟩, h.releases⟩

/-- The external reader reports the consecutive equal words it actually saw.
    Both memories are indexed by version and layer, then by physical location.
    Receiver memory additionally has the tensor-parallel rank. -/
abbrev Trainer := Nat → Nat → Position → Nat
abbrev Receiver := Nat → Nat → Nat → Position → Nat

def Observed (t : Trace) (src : Trainer) (dst : Receiver) : Prop :=
  ∀ u ∈ t.updates, ∀ w ∈ u.workers, ∀ e ∈ w.pairs, ∀ p : Part,
    ∀ j < (e.get p).matched,
    src u.version e.layer ((e.get p).source.advance j) =
      dst u.version w.rank e.layer ((e.get p).target.advance j)

theorem reconstruct {t : Trace} (valid : Valid t) {src : Trainer} {dst : Receiver}
    (obs : Observed t src dst) (u : Update) (hu : u ∈ t.updates)
    (l : Layer) (hl : l ∈ t.layers) (p : Part) (i : Nat) (hi : i < t.world * l.size) :
    ∃ w ∈ u.workers, w.rank = i / l.size ∧ w.ack = u.version ∧
      src u.version l.id (u.trainer.place (t.world * l.size) p i) =
      dst u.version w.rank l.id (w.format.place l.size p (i % l.size)) := by
  obtain ⟨w, hw, ack, rank, _, e, he, id, mapped⟩ := valid.positions u hu l hl i hi
  obtain ⟨reached, left, right⟩ := mapped p
  have eq := obs u hu w hw e he p _ reached
  rw [left, right, id] at eq
  exact ⟨w, hw, rank, ack, eq⟩

theorem mismatch_refutes {t : Trace} {u : Update} {w : Worker} {e : Pair} {p : Part}
    {d : Difference} (hu : u ∈ t.updates) (hw : w ∈ u.workers) (he : e ∈ w.pairs)
    (observed : (e.get p).first = some d) : ¬ Valid t := by
  intro valid
  have loaded := (valid.releases u hu).2 w hw
  have mapped := List.map_snd_zip (Nat.le_of_eq loaded.2.1)
  have contains : e ∈ (t.layers.zip w.pairs).map Prod.snd := mapped.symm ▸ he
  obtain ⟨⟨l, _⟩, member, rfl⟩ := List.mem_map.mp contains
  obtain ⟨_, gate, up⟩ := loaded.2.2 _ member
  cases p
  · exact absurd (observed.symm.trans gate.2.2.2.2.2) (by simp)
  · exact absurd (observed.symm.trans up.2.2.2.2.2) (by simp)

/-- A concrete disagreement carries enough information to read one word
    on both sides. Column and physical row are recomputed in the kernel. -/
structure Fault where
  version : Nat
  layer : Nat
  rank : Nat
  part : Part
  sourceRow : Nat
  column : Nat
  trainerRow : Nat
  workerRow : Nat
  wanted : Nat
  found : Nat
  deriving DecidableEq

def fault (u : Update) (w : Worker) (l : Layer) (p : Part) (s : Scan) : Option Fault :=
  s.first.map fun d =>
    ⟨u.version, l.id, w.rank, p,
     w.rank * l.blockRows + s.matched / l.width, s.matched % l.width,
     (s.source.word + s.matched) / l.width, (s.target.word + s.matched) / l.width,
     d.wanted, d.found⟩

def firstFault (t : Trace) : Option Fault :=
  t.updates.findSome? fun u => u.workers.findSome? fun w =>
    (t.layers.zip w.pairs).findSome? fun (l, e) =>
      fault u w l .gate e.gate <|> fault u w l .up e.up

def compared (t : Trace) : Nat :=
  ((t.updates.flatMap Update.workers).flatMap Worker.pairs).foldl
    (fun total e => total + e.gate.words + e.up.words) 0

def different (t : Trace) : Nat :=
  ((t.updates.flatMap Update.workers).flatMap Worker.pairs).foldl
    (fun total e => total + e.gate.first.toList.length + e.up.first.toList.length) 0

def ranks (t : Trace) : Bool :=
  t.updates.all fun u => u.workers.map Worker.rank == List.range t.world

def acknowledged (t : Trace) : Bool :=
  t.updates.all fun u => u.workers.all fun w => w.ack == u.version

/-- Headers of the optional small, concrete BF16 probe must describe the
    selected layer and the same release windows, workers and acknowledgments. -/
def linked (t : Trace) (id : Nat) (probe : WeightSync.Trace) : Bool :=
  t.world == probe.shape.world && t.numTokens == probe.numTokens &&
  (t.layers.any fun l => l.id == id && l.width == probe.shape.width &&
    l.blockRows == probe.shape.blockRows && decide (l.dtype = .bf16)) &&
  (t.updates.all fun u => decide (u.trainer = .split) &&
    u.workers.all fun w => decide (w.format = .gateUp)) &&
  (t.updates.map fun u => (u.version, u.start, u.stop, u.label,
    u.workers.map fun w => (w.rank, w.ack))) ==
  (probe.frames.map fun f => (f.version, f.start, f.stop, f.label,
    f.workers.map fun w => (w.rank, w.ack)))

/-- One logical gate/up identity per (version, layer). The observer computes
    each aggregate independently of TP slicing. Hashing is external. -/
structure Commitment where
  version : Nat
  layer : Nat
  dtype : Scalar
  width : Nat
  intermediate : Nat
  words : Nat
  gateSha256 : Nat
  upSha256 : Nat
  digest : Nat
  workerDigest : Nat
  deriving DecidableEq

def Commitment.key (c : Commitment) :=
  (c.version, c.layer, c.dtype, c.width, c.intermediate, c.words)

def requested (t : Trace) :=
  t.updates.flatMap fun u => t.layers.map fun l =>
    (u.version, l.id, l.dtype, l.width, t.world * l.blockRows, 2 * (t.world * l.size))

structure Bound (t : Trace) (coverage : List Commitment) : Prop where
  valid : Valid t
  exactKeys : coverage.map Commitment.key = requested t
  installed : ∀ c ∈ coverage, c.digest = c.workerDigest

/-- Project a requested version and layer into an independently reconstructed
    receiver identity while preserving dtype, shape and full word count. -/
theorem Bound.identifies {t : Trace} {cs : List Commitment} (h : Bound t cs)
    {u : Update} (hu : u ∈ t.updates) {l : Layer} (hl : l ∈ t.layers) :
    ∃ c ∈ cs, c.version = u.version ∧ c.layer = l.id ∧ c.dtype = l.dtype ∧
      c.width = l.width ∧ c.intermediate = t.world * l.blockRows ∧
      c.words = 2 * (t.world * l.size) ∧ c.digest = c.workerDigest := by
  have key : (u.version, l.id, l.dtype, l.width, t.world * l.blockRows, 2 * (t.world * l.size))
      ∈ requested t := List.mem_flatMap.mpr ⟨u, hu, List.mem_map.mpr ⟨l, hl, rfl⟩⟩
  rw [← h.exactKeys] at key
  obtain ⟨c, hc, eq⟩ := List.mem_map.mp key
  simp only [Commitment.key, Prod.mk.injEq] at eq
  exact ⟨c, hc, eq.1, eq.2.1, eq.2.2.1, eq.2.2.2.1,
    eq.2.2.2.2.1, eq.2.2.2.2.2, h.installed c hc⟩

end WeightSync.Release
