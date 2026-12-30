"""Verify a trainer → TP receiver release from pinned local safetensors snapshots."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

from model import record, sequence
from publication import scan_release
from tensor_files import parse
from verify import MAX_INPUT, MAX_PROOF, ROOT, _read, replay, require

LAYOUT = {"split": ".split", "gate_up": ".gateUp", "up_gate": ".upGate"}
SCALAR = {"BF16": ".bf16", "F16": ".f16", "F32": ".f32"}


def boolean(value):
    return str(value).lower()


def scan_term(s):
    diff = "none" if s["first"] is None else "some " + record(*s["first"])
    return record(record(*s["source"]), record(*s["target"]), s["words"], s["matched"],
                  "0x" + s["sourceDigest"], "0x" + s["targetDigest"], diff)


def pair_term(e):
    return record(e["layer"], scan_term(e["gate"]), scan_term(e["up"]))


def worker_term(w):
    return record(w["rank"], w["ack"], LAYOUT[w["layout"]], sequence(w["pairs"], pair_term))


def update_term(u):
    return record(u["version"], u["start"], u["stop"], u["label"], LAYOUT[u["trainer"]],
                  sequence(u["workers"], worker_term))


def commitment_term(c):
    return record(c["version"], c["layer"], SCALAR[c["dtype"]], c["width"], c["intermediate"],
                  c["words"], *("0x" + c[k] for k in ("gateSha256", "upSha256", "digest", "workerDigest")))


def fault_term(d):
    if d is None:
        return "none"
    return "some " + record(d["version"], d["layer"], d["rank"], "." + d["part"],
                            d["sourceRow"], d["column"], d["trainerRow"], d["workerRow"],
                            d["wanted"], d["found"])


def witness(updates):
    for i, u in enumerate(updates):
        for j, w in enumerate(u["workers"]):
            for k, e in enumerate(w["pairs"]):
                for p in ("gate", "up"):
                    if e[p]["first"] is not None:
                        return i, j, k, p, record(*e[p]["first"])
    raise ValueError("missing discrepancy")


def image_term(entry):
    version, rank, layer, slot, words = entry
    return record(version, "none" if rank is None else f"some {rank}", layer, slot, words)


def certificate(doc, updates, stats, manifest, compact, images=None):
    def layer(l):
        return record(l["id"], l["width"], l["intermediate"] // doc["world"], SCALAR[l["dtype"]])
    sample = record(doc["world"], doc["numTokens"], sequence(doc["layers"], layer),
                    sequence(updates, update_term))
    source = f"""-- manifest-sha256 {manifest}
import WeightSync.{"Materialized" if images is not None else "Release"}

namespace Publication
open WeightSync.Release
set_option maxRecDepth 64000
set_option maxHeartbeats 80000000

def sample : Trace := {sample}

def coverage : List Commitment := {sequence(stats["coverage"], commitment_term)}

theorem observations :
    sample.updates.map Update.version = {stats['versions']} ∧
    ordered sample.numTokens 0 0 sample.updates = {boolean(stats['schedule'])} ∧
    ranks sample = {boolean(stats['ranks'])} ∧
    acknowledged sample = {boolean(stats['acknowledged'])} ∧
    compared sample = {stats['comparedWords']} ∧
    different sample = {stats['differentRegions']} ∧
    firstFault sample = {fault_term(stats['first'])} := by decide +kernel

theorem decision : check sample = {boolean(stats['memoryAccepted'])} := by decide +kernel
"""
    if stats["memoryAccepted"]:
        source += """
theorem memory : Valid sample := checked_iff.mp decision

theorem bound : Bound sample coverage :=
  ⟨memory, by decide +kernel, by decide +kernel⟩
"""
    elif stats["first"] is not None:
        i, j, k, part, values = witness(updates)
        source += f"""
def update : Update := sample.updates[{i}]'(by decide +kernel)
def receiver : Worker := update.workers[{j}]'(by decide +kernel)
def pair : Pair := receiver.pairs[{k}]'(by decide +kernel)
def delta : Difference := {values}

theorem divergence :
    (pair.get .{part}).first = some delta ∧ delta.wanted ≠ delta.found ∧
    (pair.get .{part}).matched < (pair.get .{part}).words := by decide +kernel

theorem memory : ¬ Valid sample :=
  mismatch_refutes (t := sample) (u := update) (w := receiver) (e := pair)
    (p := .{part}) (d := delta)
    (List.getElem_mem (l := sample.updates) (n := {i}) (by decide +kernel))
    (List.getElem_mem (l := update.workers) (n := {j}) (by decide +kernel))
    (List.getElem_mem (l := receiver.pairs) (n := {k}) (by decide +kernel))
    divergence.1
"""
    else:
        source += """
theorem memory : ¬ Valid sample :=
  fun h => Bool.false_ne_true (decision.symm.trans (checked_iff.mpr h))
"""
    if images is not None:
        source += f"""
def images : Memory := {sequence(images, image_term)}

theorem concrete : Materialized sample images := by decide +kernel

theorem observed : Observed sample images.source images.target := concrete.observed
"""
        if stats["memoryAccepted"]:
            source += """
theorem exact_words (u : Update) (hu : u ∈ sample.updates)
    (l : Layer) (hl : l ∈ sample.layers) (p : WeightSync.Part)
    (i : Nat) (hi : i < sample.world * l.size) :
    ∃ w ∈ u.workers, w.rank = i / l.size ∧ w.ack = u.version ∧
      images.source u.version l.id (u.trainer.place (sample.world * l.size) p i) =
      images.target u.version w.rank l.id (w.format.place l.size p (i % l.size)) :=
  concrete.exact_words memory u hu l hl p i hi

theorem present (u : Update) (hu : u ∈ sample.updates)
    (l : Layer) (hl : l ∈ sample.layers) (p : WeightSync.Part)
    (i : Nat) (hi : i < sample.world * l.size) :
    ∃ w ∈ u.workers, w.rank = i / l.size ∧ w.ack = u.version ∧
      (∀ v ∈ u.workers, v.rank = i / l.size → v = w) ∧
      ∃ z,
        images.cell u.version none l.id (u.trainer.place (sample.world * l.size) p i) = some z ∧
        images.cell u.version (some w.rank) l.id (w.format.place l.size p (i % l.size)) = some z :=
  concrete.present memory u hu l hl p i hi
"""
        elif stats["first"] is not None:
            i, j, k, part, values = witness(updates)
            source += f"""
def mismatchScan := pair.get .{part}

theorem readback : mismatchScan.FromFiles images update.version receiver.rank pair.layer :=
  (concrete update (List.getElem_mem (l := sample.updates) (n := {i}) (by decide +kernel))
    receiver (List.getElem_mem (l := update.workers) (n := {j}) (by decide +kernel))
    pair (List.getElem_mem (l := receiver.pairs) (n := {k}) (by decide +kernel))).{1 if part == "gate" else 2}

theorem unequal_words :
    (images.tensor update.version none pair.layer mismatchScan.source.slot)[mismatchScan.source.word + mismatchScan.matched]? = some delta.wanted ∧
    (images.tensor update.version (some receiver.rank) pair.layer mismatchScan.target.slot)[mismatchScan.target.word + mismatchScan.matched]? = some delta.found ∧
    delta.wanted ≠ delta.found :=
  Scan.Shown.different readback divergence.1
"""
    if compact is not None:
        raw_hash, body = compact.decode().split("\nimport WeightSync\n", 1)
        layer_id = stats["probeLayer"]
        source += f"""
namespace Probe
{raw_hash}
{body}
end Probe

theorem same_release : linked sample {layer_id} Probe.Replay.sample = true := by decide +kernel

def Approved := Valid sample ∧ WeightSync.Valid Probe.Replay.sample ∧
  linked sample {layer_id} Probe.Replay.sample = true
"""
        if images is not None:
            source += f"""
theorem same_tensors : images.SameProbe {layer_id} Probe.Replay.sample := by decide +kernel
"""
        if stats["accepted"]:
            source += """
theorem result : Approved := ⟨memory, Probe.Replay.result, same_release⟩
"""
        else:
            why = "Probe.Replay.refuted h.2.1" if stats["memoryAccepted"] else "memory h.1"
            source += f"""
theorem refuted : ¬ Approved := fun h => {why}
"""
    return (source + "\nend Publication\n").encode()


def encode(doc):
    return (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode()


def audit(path, write=None, verify=None, pin=None, inline=False):
    require(write is None or verify is None, "choose one output mode")
    require(write is None or not write.exists(), "expected new output directory")
    raw = _read(path, MAX_INPUT)
    manifest = sha256(raw).hexdigest()
    require(pin is None or manifest == pin, "manifest SHA-256 mismatch")
    doc = parse(raw)
    images = [] if inline else None
    stats, updates, trace = scan_release(doc, path.resolve().parent, images)
    stats["inline"] = inline
    files = {}
    stats.update(manifestSha256=manifest, world=doc["world"], layers=[l["id"] for l in doc["layers"]],
                 probeAccepted=None)
    if trace is not None:
        files["weights.json"] = encode(trace)
        report, files["Replay.lean"] = replay(files["weights.json"])
        stats["probeAccepted"] = report["accepted"]
    stats["accepted"] = stats["memoryAccepted"] and stats["probeAccepted"] is not False
    source = certificate(doc, updates, stats, manifest, files.get("Replay.lean"), images)
    require(len(source) <= MAX_PROOF, "release proof too large")
    files["Release.lean"] = source
    stats["artifacts"] = {name: sha256(data).hexdigest() for name, data in files.items()}
    stats["verified"] = True
    files["report.json"] = encode(stats)
    if verify is not None:
        require(verify.is_dir() and not verify.is_symlink(), "expected replay directory")
        require({p.name for p in verify.iterdir()} == files.keys(), "unexpected replay contents")
        for name, expected in files.items():
            file = verify / name
            require(not file.is_symlink() and _read(file, MAX_PROOF) == expected,
                    f"certificate mismatch: {name}")
    result = subprocess.run(
        ["lake", "env", "lean", "--trust=0", "-s64000", "-DwarningAsError=true", "--stdin"],
        input=source, capture_output=True, timeout=300, cwd=ROOT,
        env={**os.environ, "LEAN_NUM_THREADS": os.environ.get("LEAN_NUM_THREADS", "4")})
    require(result.returncode == 0, "kernel replay failed: " +
            (result.stdout + result.stderr).decode("utf-8", "replace")[-2000:])
    if write is not None:
        write.mkdir(mode=0o700)
        for name, data in files.items():
            with (write / name).open("xb") as f:
                f.write(data)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path, metavar="NEW_DIR")
    mode.add_argument("--verify", type=Path, metavar="DIR")
    parser.add_argument("--expect-sha256", help="independently retained manifest digest")
    parser.add_argument("--inline", action="store_true", help="embed and prove all selected words (small inputs)")
    args = parser.parse_args()
    try:
        stats = audit(args.manifest, args.write, args.verify, args.expect_sha256, args.inline)
        print(json.dumps(stats, sort_keys=True))
        return 0 if stats["accepted"] else 1
    except (OSError, ValueError, TypeError, ImportError, KeyError, IndexError, ArithmeticError,
            AttributeError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
