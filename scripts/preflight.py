"""Parse a homogeneous FP32 tensor order, replay placements, and locate live byte ranges."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from verify import array, fields, integer, require

FORMAT = "weight-sync-plan-v1"
GATE = re.compile(r"(?:[A-Za-z0-9_]+\.)*layers\.(0|[1-9][0-9]*)\.mlp\.gate_proj\.weight")


def parse(order, width):
    seen = set()
    for entry in array(order, 1, 512):
        array(entry, width, width)
        name = entry[0]
        require(type(name) is str and re.fullmatch(r"[A-Za-z0-9_.]{1,256}", name)
                and name not in seen, "invalid or repeated tensor name")
        seen.add(name)
        for x in entry[1:]:
            integer(x)
    pairs = {}
    layers = set()
    for i, row in enumerate(order):
        name = row[0]
        if "gate_proj" in name:
            match = GATE.fullmatch(name)
            require(match is not None and i + 1 < len(order) and
                    order[i+1][0] == name.replace("gate_proj", "up_proj"),
                    "require adjacent layers.N.mlp.gate_proj.weight and up_proj.weight")
            layer = integer(int(match.group(1)))
            require(layer not in layers, "repeated layer number")
            pairs[i] = layer
            layers.add(layer)
        elif "up_proj" in name:
            require(i - 1 in pairs, "unpaired up projection")
    require(0 < len(pairs) <= 64, "need 1..64 fused gate/up pairs")
    return pairs


def pack(order, capacity):
    out = []
    bucket = off = 0
    for name, size in order:
        if off + size > capacity:
            bucket += 1
            off = 0
        out.append([name, size, bucket, off])
        off += size
    return out


def item(row):
    return "⟨%d, %d, %d⟩" % tuple(row[1:])


def pair_lean(i, order, pairs):
    if i in pairs:
        return f".fused ⟨{pairs[i]}, {item(order[i])}, {item(order[i+1])}⟩"
    return f".other {item(order[i])}"


def issue(data):
    fields(data, "format", "bucketBytes", "tensors")
    require(data["format"] == FORMAT, "unexpected plan format")
    cap = integer(data["bucketBytes"], 1)
    order = data["tensors"]
    pairs = parse(order, 4)
    require(sum(order[i][2] != order[i+1][2] for i in pairs) <= 16, "at most 16 cross-bucket pairs")
    layout = (all(0 < row[1] <= cap and row[1] % 4 == 0 for row in order)
              and order == pack([row[:2] for row in order], cap)
              and all(order[i][1] == order[i+1][1] for i in pairs))
    hits = []
    for i, layer in pairs.items():
        _, size, before, offset = order[i]
        after = order[i+1][2]
        if before == after:
            continue
        for _, length, bucket, start in order:
            if bucket != after:
                continue
            lo, hi = max(offset, start), min(offset + size, start + length)
            if lo < hi:
                hits.append(dict(layer=layer, gateBucket=before, upBucket=after, first=lo, stop=hi))
    require(len(hits) <= 128, "at most 128 overlap intervals")
    segments = ",\n    ".join(pair_lean(i, order, pairs) for i in range(len(order)) if i-1 not in pairs)
    literal = ", ".join("⟨{layer}, {gateBucket}, {upBucket}, {first}, {stop}⟩".format(**h)
                        for h in hits)
    stats = dict(accepted=layout and not hits, layout=layout, hits=hits,
                 tensors=len(order), layers=len(pairs), bucketBytes=cap)
    source = f"""import WeightSync.Capacity

namespace Replay
open WeightSync.Preflight
set_option maxRecDepth 64000
set_option maxHeartbeats 32000000

def sample : Plan := ⟨{cap}, [
    {segments}]⟩

theorem diagnostics :
    sample.capacity = {cap} ∧ sample.writes.length = {len(order)} ∧
    sample.pairs.length = {len(pairs)} ∧ layout sample = {str(layout).lower()} ∧
    sample.hits = [{literal}] := by decide +kernel
"""
    if layout:
        least = max(start + length for _, length, _, start in order)
        past = min([1 << 63] + [a[3] + a[1] + b[1] for a, b in zip(order, order[1:])
                                if a[2] != b[2]])
        blockers = list(dict.fromkeys(h["layer"] for h in hits))
        stats.update(leastBytes=least, pastBytes=past, detachLayers=blockers)
        source += f"""
theorem packedLayout : layout sample = true := diagnostics.2.2.2.1

theorem band : sample.least = {least} ∧ sample.past = {past} := by decide +kernel

theorem blockers : sample.blockers = {blockers} := by decide +kernel

theorem guards (detached : Nat → Prop) :
    Protected sample detached ↔ ∀ l ∈ ({blockers} : List Nat), detached l := by
  rw [protected_iff, blockers]
"""
    if stats["accepted"]:
        source += """
theorem checked : check sample = true := by decide +kernel

theorem result : Valid sample := checked_iff.mp checked
"""
    else:
        source += """
theorem rejected : check sample = false := by decide +kernel

theorem refuted : ¬ Valid sample := by
  intro h
  exact Bool.false_ne_true (rejected.symm.trans (checked_iff.mpr h))
"""
        if hits:
            source += """
theorem overlap : ¬ NoOverwrite sample := by
  intro h
  have impossible := no_hits_iff.mpr h
  rw [diagnostics.2.2.2.2] at impossible
  contradiction
"""
    return stats, source + "\nend Replay\n"


def main():
    parser = argparse.ArgumentParser(description="Pack ordered [name, bytes] FP32 rows for replay")
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mib", type=int, required=True)
    args = parser.parse_args()
    try:
        with args.inventory.open("rb") as src:
            raw = src.read(1024 * 1024 + 1)
        require(len(raw) <= 1024 * 1024, "inventory exceeds 1 MiB")
        order = json.loads(raw.decode("utf-8"))
        pairs = parse(order, 2)
        cap = integer(args.mib, 1, 2**30) * (1 << 20)
        require(all(0 < size <= cap and size % 4 == 0 for _, size in order),
                "require positive FP32 sizes fitting a single bucket")
        require(all(order[i][1] == order[i+1][1] for i in pairs), "unequal pair sizes")
        plan = dict(format=FORMAT, bucketBytes=cap, tensors=pack(order, cap))
        issue(plan)  # Check bounds before writing. The verifier issues the actual proof.
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(plan, f, indent=2)
            f.write("\n")
    except (ValueError, OSError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
