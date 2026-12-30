"""Offline integration tests. Only certificates freshly derived here go to Lean."""
from __future__ import annotations

from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
from model import issue
from verify import replay


def fixture(name):
    return json.loads((EX / f"{name}.json").read_bytes())


def run_cli(*args):
    return subprocess.run([sys.executable, "-E", "-S", ROOT / "scripts/verify.py", *args],
                          cwd=ROOT, capture_output=True, timeout=240)


def kernel_comparison(samples, theorem=""):
    # Compile the fresh proofs together, keeping each Replay namespace private.
    parts = ["import WeightSync"]
    for name, source in samples.items():
        header, body = source.split("\n", 1)
        if header not in ("import WeightSync", "import WeightSync.Capacity"):
            raise AssertionError(header)
        parts += ["namespace " + name, body, "end " + name]
    parts.append(theorem)
    result = subprocess.run(["lake", "env", "lean", "--trust=0", "-DwarningAsError=true", "-s64000",
                             "--stdin"], input="\n".join(parts), text=True, cwd=ROOT,
                            capture_output=True, timeout=300)
    if result.returncode != 0:
        raise AssertionError((result.stdout + result.stderr)[-3000:])


def synthetic(world=3, rows=1, width=3):
    # Construct the local matrix from a global row loop, independently of
    # the slice/concatenate logic in both checkers.
    f = dict(version=0, start=0, stop=2, label=0, inputs=[0, width-1], probe=0,
             gate=[], up=[], workers=[])
    for r in range(world):
        f["workers"].append(dict(rank=r, ack=0, fused=[], served=[[], []], holdout=[],
                                 writes=[dict(part=k, src=r*rows, dst=i*rows, count=rows)
                                         for i, k in enumerate(["gate", "up"])]))
    for i, k in enumerate(["gate", "up"]):
        for j in range(world * rows):
            row = [(i * world * rows + j) * width + c for c in range(width)]
            f[k].append(row)
            w = f["workers"][j // rows]
            w["fused"].append(row.copy())
            w["served"][0].append(row[0])
            w["served"][1].append(row[-1])
            w["holdout"].append(row[0])
    return dict(format="weight-sync-v1", shape=dict(world=world, blockRows=rows, width=width),
                numTokens=2, frames=[f])


class Check(unittest.TestCase):
    def test_cli(self):
        expected = {"baseline": (0, 48, 0), "good": (0, 80, 0), "alternate": (0, 48, 0),
                    "bad": (1, 80, 1), "buckets/direct": (0, 48, 0), "buckets/cloned": (0, 48, 0),
                    "buckets/deferred": (1, 48, 32), "buckets/equal": (1, 48, 0)}
        with TemporaryDirectory() as tmp:
            proof = Path(tmp) / "Proof.lean"
            for name, (exit_code, served, differences) in expected.items():
                with self.subTest(name=name):
                    path = EX / f"{name}.json"
                    out = run_cli(path, "--write", proof)
                    self.assertEqual(out.returncode, exit_code, out.stderr)
                    data = json.loads(out.stdout)
                    self.assertTrue(data["verified"] and data["selfConsistent"])
                    self.assertEqual(data["accepted"], exit_code == 0)
                    self.assertEqual(data["servedWords"], served)
                    self.assertEqual(data["differingWords"], differences)
                    raw = proof.read_bytes()
                    self.assertIn(sha256(path.read_bytes()).hexdigest().encode(), raw)
                    verified = run_cli(path, "--verify", proof)
                    self.assertEqual((verified.returncode, verified.stdout), (exit_code, out.stdout))
                    if name == "bad":
                        self.assertEqual(data["first"], dict(version=8, rank=1, part="up", sourceRow=4,
                                         fusedRow=4, col=1, wanted=15944, found=16072, previous=16072))
                        self.assertTrue(data["servedMatch"] and data["copied"] and data["acknowledged"])
                        self.assertFalse(data["holdoutMatch"] or data["resident"])
                    if name.startswith("buckets/"):
                        self.assertTrue(data["explained"])
                        self.assertEqual(data["overlaps"], [0, 1] if exit_code else [])
                        self.assertEqual(data["snapshotValid"], name != "buckets/deferred")
                    wrong = path if name == "bad" else EX / "bad.json"
                    if name == "bad":
                        wrong = EX / "good.json"
                    forged = b"-- input-sha256 " + sha256(wrong.read_bytes()).hexdigest().encode()
                    proof.write_bytes(forged + b"\n" + raw.split(b"\n", 1)[1])
                    changed = run_cli(wrong, "--verify", proof)
                    self.assertEqual(changed.returncode, 2)
                    self.assertIn(b"certificate mismatch", changed.stderr)
                    proof.unlink()

    def test_replay_boundaries(self):
        raw = (EX / "good.json").read_bytes()
        original, code = replay(raw)
        compact = json.dumps(fixture("good"), separators=(",", ":"), sort_keys=True).encode()
        self.assertNotEqual(compact, raw)
        self.assertRaisesRegex(ValueError, "certificate mismatch", replay, compact, code)
        self.assertRaisesRegex(ValueError, "certificate mismatch", replay, raw, code + b"\n#check True\n")
        fresh, new_code = replay(compact)
        self.assertEqual(original, fresh)
        self.assertEqual(code.split(b"\n", 1)[1], new_code.split(b"\n", 1)[1])
        with TemporaryDirectory() as d:
            old = Path(d) / "already.lean"
            old.write_bytes(code)
            self.assertEqual(run_cli(EX / "good.json", "--write", old).returncode, 2)
            self.assertEqual(old.read_bytes(), code)
            marker = Path(d) / "marker"
            old.write_bytes(code + f'\n#eval IO.FS.writeFile "{marker}" "bad"\n'.encode())
            self.assertEqual(run_cli(EX / "good.json", "--verify", old).returncode, 2)
            self.assertFalse(marker.exists())

    def test_malformed(self):
        raw = (EX / "good.json").read_bytes()
        for sample in (b"null", b"[]", b"{}", b"\xff", raw + b"{}", raw[:-15],
                       raw.replace(b'"rank": 0', b'"rank": 9, "rank": 0'),
                       raw.replace(b'"ack": 7', b'"ack": true'),
                       raw.replace(b'"ack": 7', b'"ack": 7.0'),
                       raw.replace(b'"rank": 0', b'"rank": NaN'),
                       raw.replace(b'"gate",', b'"gate\\n#eval true",'),
                       raw.replace(b'"world": 2', b'"world": 17'),
                       raw.replace(b'"width": 4', b'"width": -4'),
                       raw.replace(b'"src": 0', b'"unknown": 0, "src": 0'),
                       raw.replace(b'15488', b'65536')):
            self.assertNotEqual(sample, raw)
            with self.assertRaises(ValueError):
                replay(sample)
        self.assertRaisesRegex(ValueError, "budget", issue, synthetic(world=8, rows=16, width=32))
        for key, value in (("slot", False), ("offer", -1), ("consume", "two"), ("unknown", 1)):
            obj = fixture("buckets/direct")
            obj["events"][0]["gate"][key] = value
            self.assertRaises(ValueError, issue, obj)

    def test_joint_proofs(self):
        sources = {}
        for name in ("good", "bad", "buckets/direct", "buckets/deferred", "buckets/cloned", "buckets/equal"):
            sources[name.split("/")[-1].capitalize()] = issue(fixture(name))[1]
        kernel_comparison(sources, """
open WeightSync

def visible (t : Trace) := (t.shape, t.numTokens, t.frames.map fun f =>
  (f.version, f.start, f.stop, f.label, f.inputs, f.probe, f.gate, f.up,
   f.workers.map fun w => (w.rank, w.ack, w.writes, w.served)))

theorem masked :
    visible Good.Replay.sample = visible Bad.Replay.sample := by rfl

theorem changed :
    Good.Replay.sample ≠ Bad.Replay.sample := by decide +kernel

theorem cloned_restores_direct :
    Direct.Replay.sample = Cloned.Replay.sample := by decide +kernel

theorem same_lifetimes :
    Deferred.Replay.events = Equal.Replay.events := by decide +kernel

theorem equality_masks_reuse :
    Valid Equal.Replay.sample ∧ ¬ Bucket.Valid Equal.Replay.sample Equal.Replay.events :=
  ⟨Equal.Replay.result, Equal.Replay.broken⟩
""")

    def test_layout_and_mutations(self):
        cases = {}
        for n, b, d in itertools.product((1, 2, 3), (1, 2), (1, 3)):
            ok, src = issue(synthetic(n, b, d))
            self.assertTrue(ok["accepted"])
            cases[f"Shape{n}{b}{d}"] = src
        for fault in range(18):
            t = synthetic()
            f = t["frames"][0]
            w = f["workers"][1]
            if fault == 0:
                w["ack"] = 9
            elif fault == 1:
                w["rank"] = 0
            elif fault == 2:
                w["fused"][0][1] ^= 1
            elif fault == 3:
                w["writes"][1]["dst"] = 0
            elif fault == 4:
                w["writes"][1]["src"] = 0
            elif fault == 5:
                w["writes"][1]["count"] = 2
            elif fault == 6:
                w["writes"].append(w["writes"][0])
            elif fault == 7:
                w["served"][0][0] += 1
            elif fault == 8:
                w["holdout"][1] += 1
            elif fault == 9:
                f["label"] = 1
            elif fault == 10:
                f["start"] = 1
            elif fault == 11:
                f["stop"] = 1
            elif fault == 12:
                f["probe"] = 3
            elif fault == 13:
                f["gate"].pop()
            elif fault == 14:
                f["up"][0].pop()
            elif fault == 15:
                f["workers"].pop()
            elif fault == 16:
                t["numTokens"] = 4
                t["frames"].append({**f, "start": 2, "stop": 4})
            else:
                t["numTokens"], t["frames"] = 0, []
            report, src = issue(t)
            self.assertFalse(report["accepted"])
            cases[f"Fault{fault}"] = src
        kernel_comparison(cases)

    def test_all_event_orders(self):
        # There are 6 admissible interleavings of the four local events.
        cases = {}
        for alias in (True, False):
            for a, b, c, d in itertools.permutations(range(4)):
                if a > b or c > d:
                    continue
                g = dict(slot=0, offer=a, consume=b)
                u = dict(slot=0 if alias else 1, offer=c, consume=d)
                t = synthetic(world=1, rows=1, width=1)
                f = t["frames"][0]
                w = f["workers"][0]
                if b > d:
                    w["writes"].reverse()
                collided = alias and max(a, c) < min(b, d)
                if collided:
                    x = f["up" if a < c else "gate"][0][0]
                    w.update(fused=[[x], [x]], served=[[x, x], [x, x]], holdout=[x, x])
                q = dict(rank=0, gate=g, up=u)
                data = dict(format="weight-sync-buckets-v1", events=[q], trace=t)
                audited, src = issue(data)
                self.assertTrue(audited["explained"])
                self.assertEqual(audited["accepted"], not collided)
                cases[f"Order{len(cases)}"] = src
        self.assertEqual(len(cases), 12)
        for defect in ("alias", "order", "missing", "ties", "rank"):
            data = fixture("buckets/direct")
            q = data["events"][0]
            if defect == "alias":
                q["up"]["offer"] = 1
                q["gate"]["consume"] = 2
            elif defect == "order":
                q["gate"]["slot"] = 1
                q["gate"]["consume"] = 4
            elif defect == "missing":
                data["events"].pop()
            elif defect == "ties":
                q["gate"]["consume"] = q["up"]["offer"]
            else:
                q["rank"] = 1
            report, src = issue(data)
            self.assertFalse(report["accepted"] or report["explained"])
            cases[f"Timing{len(cases)}"] = src
        kernel_comparison(cases)


if __name__ == "__main__":
    unittest.main(verbosity=2)
