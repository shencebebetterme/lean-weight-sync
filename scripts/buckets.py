"""Independent event replay for the optional one-frame deferred reload profile."""
from verify import array, fields, integer


def parse(data):
    fields(data, "format", "events", "trace")
    for q in array(data["events"], maximum=16):
        fields(q, "rank", "gate", "up")
        integer(q["rank"], 0, 255)
        for part in ("gate", "up"):
            lease = fields(q[part], "slot", "offer", "consume")
            for key in ("slot", "offer", "consume"):
                integer(lease[key])
    return data["trace"], data["events"]


def evaluate(q, frame, block):
    # Replay four events by timestamp. A pending reference observes the
    # latest write to its slot at the time of the real CPU copy.
    steps = []
    for part in ("gate", "up"):
        ref = q[part]
        if ref["offer"] >= ref["consume"]:
            return None
        steps.extend((ref[k], k, part, ref["slot"]) for k in ("offer", "consume"))
    if len({e[0] for e in steps}) < 4:
        return None
    current, used, order = {}, {}, []
    for _, op, part, slot in sorted(steps):
        if op == "offer":
            current[slot] = frame[part]
        else:
            used[part] = current[slot]
            order.append(part)
    start = q["rank"] * block
    return order, used["gate"][start:start+block] + used["up"][start:start+block]


def overlap(q):
    g, u = q["gate"], q["up"]
    return (g["slot"] == u["slot"] and g["consume"] >= u["offer"] and u["consume"] >= g["offer"])


def lease_lean(lease):
    return '⟨{slot}, {offer}, {consume}⟩'.format(**lease)


def proof(t, events, stats):
    explained = False
    if len(t["frames"]) == 1:
        frame = t["frames"][0]
        ws = frame["workers"]
        explained = len(ws) == len(events) and all(
            q["rank"] == w["rank"] and evaluate(q, frame, t["shape"]["blockRows"]) ==
            ([write["part"] for write in w["writes"]], w["fused"])
            for q, w in zip(events, ws))
    overlaps = [q["rank"] for q in events if overlap(q)]
    snapshot = stats["accepted"]
    lifetime = explained and not overlaps
    stats.update(snapshotValid=snapshot, explained=explained, overlaps=overlaps,
                 leasesValid=lifetime, accepted=snapshot and lifetime)
    values = ", ".join(f'⟨{q["rank"]}, {lease_lean(q["gate"])}, {lease_lean(q["up"])}⟩'
                       for q in events)
    source = f"""
def events : List WeightSync.Bucket.Events := [{values}]

theorem explanation : WeightSync.Bucket.explained sample events = {str(explained).lower()} :=
  by decide +kernel

theorem collisions :
    (events.filter (fun q => !WeightSync.Bucket.separate q)).map WeightSync.Bucket.Events.rank =
      {overlaps} := by decide +kernel
"""
    if lifetime:
        source += """
theorem intact : WeightSync.Bucket.Valid sample events :=
  WeightSync.Bucket.safe_iff.mp (by decide +kernel)
"""
    else:
        source += """
theorem broken : ¬ WeightSync.Bucket.Valid sample events := by
  intro h
  have failed : WeightSync.Bucket.check sample events = false := by decide +kernel
  exact Bool.false_ne_true (failed.symm.trans (WeightSync.Bucket.safe_iff.mpr h))
"""
    if stats["accepted"]:
        return source + """
theorem released : WeightSync.Valid sample ∧ WeightSync.Bucket.Valid sample events :=
  ⟨result, intact⟩
"""
    deny = "broken h.2" if snapshot else "refuted h.1"
    return source + f"""
theorem refused : ¬ (WeightSync.Valid sample ∧ WeightSync.Bucket.Valid sample events) :=
  fun h => {deny}
"""
