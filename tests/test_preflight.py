"""Compare the interval checker to literal per-byte overwrites on tiny buffers."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from test_replay import ROOT, issue, kernel_comparison, run_cli
from preflight import FORMAT, pack

G = "model.layers.2.mlp.gate_proj.weight"
U = "model.layers.2.mlp.up_proj.weight"
MIB = 1 << 20


def tiny(prefix=8, size=8, suffix=4):
    return [["embed", prefix], [G, size], [U, size], ["tail", suffix]]


def candidate(order, cap):
    return dict(format=FORMAT, bucketBytes=cap, tensors=pack(order, cap))


def compile_cli(*args):
    return subprocess.run([sys.executable, "-E", "-S", ROOT / "scripts/preflight.py", *args],
                          cwd=ROOT, capture_output=True, timeout=30)


def overwrite(order, cap):
    owner = [None] * cap
    gate = set()
    up_seen = False
    i = 0
    for name, length in order:
        if i + length > cap:
            if up_seen:
                break
            i = 0
        if name == U:
            up_seen = True
        for _ in range(length):
            owner[i] = name
            if name == G:
                gate.add(i)
            i += 1
    return {b for b in gate if owner[b] != G}


class Preflight(unittest.TestCase):
    def test_inventory_cli(self):
        with TemporaryDirectory() as d:
            source, target = Path(d) / "order.json", Path(d) / "plan.json"
            order = tiny(MIB // 2, MIB // 2, 4)
            source.write_text(json.dumps(order))
            args = source, target, "--mib", "1"
            run = compile_cli(*args)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(target.read_bytes()), candidate(order, MIB))
            self.assertEqual(compile_cli(*args).returncode, 2)
            verified = run_cli(target)
            self.assertEqual(verified.returncode, 1, verified.stderr)
            data = json.loads(verified.stdout)
            self.assertEqual(data["hits"], [dict(layer=2, gateBucket=0, upBucket=1,
                                                  first=MIB // 2, stop=MIB // 2 + 4)])
            self.assertEqual(data["detachLayers"], [2])
            target.unlink()
            for rows in ([], [[G, 8]], [[U, 8], [G, 8]], [["other", 8]],
                         [[G, 8], [U, 8], [G, 8], [U, 8]],
                         [[G, 8], [U, 8], ["base." + G, 8], ["base." + U, 8]],
                         [[G, 8], [U, 4]], [[G, True], [U, 8]], [[G, 8], [U, 8], ["x", 3]],
                         [["x\n#eval 100", 8], [G, 8], [U, 8]], tiny(prefix=MIB+4)):
                source.write_text(json.dumps(rows))
                self.assertEqual(compile_cli(*args).returncode, 2)
                self.assertFalse(target.exists())

    def test_tiny_buffers(self):
        cases = {}
        for x, s, y in itertools.product((4, 8, 12, 16), repeat=3):
            order = tiny(x, s, y)
            for cap in range(max(x, s, y), 40):
                doc = candidate(order, cap)
                report, src = issue(doc)
                removed = overwrite(order, cap)
                self.assertTrue(report["layout"])
                self.assertEqual(report["accepted"], not removed)
                self.assertEqual(removed, {i for hit in report["hits"]
                                           for i in range(hit["first"], hit["stop"])})
                self.assertEqual(report["detachLayers"], [2] if removed else [])
                a, b = report["leastBytes"], report["pastBytes"]
                self.assertLessEqual(a, cap)
                self.assertLess(cap, b)
                for n in range(max(x, s, y), 54):
                    self.assertEqual(pack(order, n) == doc["tensors"], a <= n < b)
                if (x, s, y) in ((8, 8, 4), (4, 16, 8)) and cap % 4 == 0:
                    cases[f"Small{len(cases)}"] = src
        for key, val in ((1, 0), (1, 7), (1, 12), (1, 20), (2, 1), (3, 1)):
            obj = candidate(tiny(), 16)
            obj["tensors"][1][key] = val
            report, src = issue(obj)
            self.assertFalse(report["layout"] or report["accepted"])
            self.assertNotIn("leastBytes", report)
            cases[f"Invalid{len(cases)}"] = src
        many = candidate([["prefix", 4], [G, 16], [U, 16], ["a", 4]], 20)
        report, src = issue(many)
        self.assertEqual(len(report["hits"]), 2)
        self.assertEqual(report["detachLayers"], [2])
        cases["TwoHits"] = src
        kernel_comparison(cases)

    def test_captured_qwen(self):
        expected = {2020: ([], 9), 2021: ([6], 9), 2048: ([6, 27], 9), 4096: ([], 5)}
        inventory = None
        with TemporaryDirectory() as tmp:
            proof = Path(tmp) / "Plan.lean"
            for mib, (layers, count) in expected.items():
                path = ROOT / f"plans/qwen3-4b-{mib}.json"
                recorded = json.loads(path.read_bytes())["tensors"]
                order = [w[:2] for w in recorded]
                if inventory is None:
                    inventory = order
                self.assertEqual(order, inventory)
                self.assertEqual(recorded, pack(order, mib * MIB))
                self.assertEqual(len({w[2] for w in recorded}), count)
                checked = run_cli(path, "--write", proof)
                self.assertEqual(checked.returncode, int(bool(layers)), checked.stderr)
                report = json.loads(checked.stdout)
                self.assertTrue(report["verified"] and report["layout"])
                self.assertEqual(report["detachLayers"], layers)
                self.assertEqual((report["tensors"], report["layers"]), (399, 36))
                for hit in report["hits"]:
                    self.assertEqual(hit["stop"] - hit["first"], 95 * MIB)
                    collisions = [w[0] for w in recorded if w[2] == hit["upBucket"]
                                  and w[3] <= hit["first"] < w[3] + w[1]]
                    self.assertEqual(collisions, [f"model.layers.{hit['layer']+5}.mlp.up_proj.weight"])
                again = run_cli(path, "--verify", proof)
                self.assertEqual((again.returncode, again.stdout), (checked.returncode, checked.stdout))
                proof.unlink()
            joint = subprocess.run([sys.executable, "-E", "-S", ROOT / "scripts/closest.py",
                                    "--write", proof], cwd=ROOT, capture_output=True, timeout=240)
            self.assertEqual(joint.returncode, 0, joint.stderr)
            self.assertIn("theorem closest ", proof.read_text())
            self.assertEqual(json.loads(joint.stdout), dict(verified=True, maximumMiB=2020, budgetMiB=2048))
            for mib in range(1969, 2049):
                report, _ = issue(candidate(inventory, mib * MIB))
                self.assertEqual(report["accepted"], mib <= 2020)


if __name__ == "__main__":
    unittest.main(verbosity=2)
