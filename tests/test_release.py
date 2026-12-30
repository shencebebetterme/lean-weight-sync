"""Offline release tests. Synthetic safetensors are encoded independently of the reader."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples/release"
sys.path.insert(0, str(ROOT / "scripts"))

from accept import audit, certificate
from export_weights import file_ref, weights
from publication import scan_release
from tensor_files import parse


def encode(x):
    return (json.dumps(x, indent=2) + "\n").encode()


def command(name, *args):
    return subprocess.run([sys.executable, "-E", "-B", "-S", ROOT / "scripts" / name, *args],
                          cwd=ROOT, capture_output=True, timeout=360)


def header(blob):
    n, = struct.unpack("<Q", blob[:8])
    return json.loads(blob[8:8+n]), blob[8+n:]


def safetensors(table, body):
    data = json.dumps(table, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    return struct.pack("<Q", len(data)) + data + body


def words(xs, dtype):
    return b"".join(x.to_bytes(4 if dtype == "F32" else 2, "little") for x in xs)


def write_matrices(path, gate, up, width, dtype, layout):
    if layout == "split":
        entries = [("up", up), ("gate", gate)]  # Deliberately not logical order.
    else:
        entries = [("gate_up", gate + up if layout == "gate_up" else up + gate)]
    header = {}
    body = b""
    for role, flat in entries:
        start = len(body)
        body += words(flat, dtype)
        header[f"model.layers.9.mlp.{role}_proj.weight"] = dict(
            dtype=dtype, shape=[len(flat) // width, width], data_offsets=[start, len(body)])
    path.write_bytes(safetensors(header, body))


def dataset(root, src="split", dst="gate_up", dtype="BF16", world=2, fault=None):
    # Six global rows of width three. Include signed zero and nonfinite bit patterns.
    gate = [0, 32768, 65535] + list(range(15))
    up = [65535 - j for j in range(18)]
    if dtype == "F32":
        up[-1] = 0xFFC00001
    trainer = root / "trainer.safetensors"
    write_matrices(trainer, gate, up, 3, dtype, src)
    workers = []
    for rank in range(world):
        indices = [j for j in range(18) if j * world // 18 == rank]
        parts = [[x[j] for j in indices] for x in (gate, up)]
        if fault is not None:
            part, pos = fault
            if pos in indices:
                parts[part][indices.index(pos)] ^= 1
        worker = root / f"worker-{rank}.safetensors"
        write_matrices(worker, *parts, 3, dtype, dst)
        workers.append(dict(rank=rank, ack=900, weights=weights(root, dst, worker)))
    release = dict(version=900, start=0, stop=13, label=900, trainer=weights(root, src, trainer), workers=workers)
    data = dict(format="weight-sync-release-v1", world=world, numTokens=13,
                layers=[dict(id=9, width=3, intermediate=6, dtype=dtype)], releases=[release], probes=None)
    return data, gate, up


def kernel_many(cases, extra=""):
    # Every body originates here. Never forward supplied certificate bytes.
    parts = ["import WeightSync.Materialized"]
    for i, source in enumerate(cases):
        body = source.decode().split("\n", 2)[2]
        parts += [f"namespace Case{i}", body, f"end Case{i}"]
    parts.append(extra)
    result = subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000",
                             "-DwarningAsError=true", "--stdin"], input="\n".join(parts).encode(),
                            cwd=ROOT, capture_output=True, timeout=300)
    if result.returncode:
        raise AssertionError((result.stdout + result.stderr).decode("utf-8", "replace")[-2000:])


class Release(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)

    def write(self, doc):
        path = self.home / "release.json"
        path.write_bytes(encode(doc))
        return path

    def test_pinned_cli(self):
        for name, status, counts in (("good", 0, (128, 6)), ("bad", 1, (128, 6)),
                                     ("split", 0, (2048, 2))):
            with self.subTest(name=name):
                folder = self.home / name
                path = EX / f"{name}.json"
                result = command("accept.py", path, "--write", folder)
                self.assertEqual(result.returncode, status, result.stderr)
                report = json.loads(result.stdout)
                self.assertEqual(report["accepted"], status == 0)
                self.assertEqual(report, parse((folder / "report.json").read_bytes()))
                self.assertEqual((report["comparedWords"], report["stamped"]), counts)
                self.assertTrue(report["verified"] and report["ranks"] and report["acknowledged"])
                pin = sha256(path.read_bytes()).hexdigest()
                for file, digest in report["artifacts"].items():
                    self.assertEqual(sha256((folder / file).read_bytes()).hexdigest(), digest)
                archive = self.home / f"{name}-copy"
                shutil.copytree(EX, archive)
                again = command("accept.py", archive / path.name, "--verify", folder, "--expect-sha256", pin)
                self.assertEqual((again.returncode, again.stdout), (status, result.stdout), again.stderr)
                self.assertEqual(command("accept.py", path, "--write", folder).returncode, 2)
                if name == "split":
                    self.assertFalse((folder / "weights.json").exists())
                    self.assertEqual([x["layer"] for x in report["coverage"]], [0, 1])
                    continue
                normalized = folder / "weights.json"
                self.assertEqual(normalized.read_bytes(), (ROOT / "examples" / path.name).read_bytes())
                check = command("verify.py", normalized, "--verify", folder / "Replay.lean")
                self.assertEqual(check.returncode, status, check.stderr)
                if status == 1:
                    point = report["first"]
                    self.assertEqual([point[k] for k in ("version", "layer", "rank", "part", "sourceRow",
                                     "column", "trainerRow", "workerRow", "wanted", "found")],
                                     [8, 0, 1, "up", 4, 1, 4, 4, 15944, 16072])
                    for side, key in (("trainer", "wanted"), ("worker", "found")):
                        raw = (EX / point[side]["path"]).read_bytes()
                        self.assertEqual(struct.unpack_from("<H", raw, point[side]["byteOffset"])[0], point[key])
                    self.assertNotEqual(report["coverage"][1]["digest"], report["coverage"][1]["workerDigest"])

    def test_concrete_receipts(self):
        for name, theorem in (("good", "present"), ("bad", "unequal_words"), ("split", "present")):
            path = EX / f"{name}.json"
            out = self.home / name
            checked = audit(path, write=out, inline=True)
            self.assertEqual(checked["accepted"], name != "bad")
            proof = (out / "Release.lean").read_text()
            self.assertIn(f"theorem {theorem} ", proof, name)
            self.assertEqual("theorem same_tensors" in proof, name != "split")
            with self.assertRaisesRegex(ValueError, "certificate mismatch"):
                audit(path, verify=out)

    def test_candidate_is_never_executed(self):
        doc, _, _ = dataset(self.home)
        path = self.write(doc)
        bundle = self.home / "proof"
        audit(path, write=bundle, inline=True)
        marker = self.home / "executed"
        for file in bundle.iterdir():
            data = file.read_bytes()
            for edit in (data[:-1], data + f'\n#eval IO.FS.writeFile "{marker}" "x"\n'.encode()):
                file.write_bytes(edit)
                with self.assertRaisesRegex(ValueError, "certificate mismatch"):
                    audit(path, verify=bundle, inline=True)
                self.assertFalse(marker.exists())
            file.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            audit(path, pin="0" * 64)
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "certificate mismatch"):
            audit(path, verify=bundle, inline=True)
        (bundle / "extra.txt").write_text("stray")
        with self.assertRaisesRegex(ValueError, "unexpected replay contents"):
            audit(path, verify=bundle)

    def test_all_layouts_and_inline_word_proof(self):
        layouts = ("split", "gate_up", "up_gate")
        cases = []
        for i, (src, dst, dtype) in enumerate(product(layouts, layouts, ("BF16", "F16", "F32"))):
            world = (1, 2, 3)[(i // 3) % 3]
            doc, gate, up = dataset(self.home, src, dst, dtype, world)
            images = []
            stats, updates, trace = scan_release(doc, self.home, images)
            self.assertTrue(stats["memoryAccepted"])
            self.assertIsNone(trace)
            self.assertEqual(stats["comparedWords"], 36)
            self.assertEqual(stats["comparedBytes"], 36 * (4 if dtype == "F32" else 2))
            c, = stats["coverage"]
            a, b = (sha256(words(x, dtype)).digest() for x in (gate, up))
            wanted = sha256(b"weight-sync-layer-v1\0" + dtype.encode("ascii") + b"\0" +
                            struct.pack("<QQ", 6, 3) + a + b).hexdigest()
            self.assertEqual((c["gateSha256"], c["upSha256"]), (a.hex(), b.hex()))
            self.assertEqual((c["digest"], c["workerDigest"]), (wanted, wanted))
            for shard in c["shards"]:
                start = shard["rank"] * (18 // world)
                self.assertEqual(shard["gateSha256"], sha256(words(gate[start:start+18//world], dtype)).hexdigest())
            cases.append(certificate(doc, updates, stats, sha256(encode(doc)).hexdigest(), None, images))
        kernel_many(cases)

    def test_semantic_failures(self):
        cases = []
        for mut in ("missing", "empty", "reordered", "duplicate", "stale", "old", "gap", "label"):
            doc, _, _ = dataset(self.home)
            u = doc["releases"][0]
            ws = u["workers"]
            if mut == "missing":
                ws.pop(0)
            elif mut == "empty":
                ws.clear()
            elif mut == "reordered":
                ws.reverse()
            elif mut == "duplicate":
                ws[1]["rank"] = 0
            elif mut == "stale":
                ws[1]["ack"] = 899
            elif mut == "old":
                doc["releases"].append({**u, "start": 13, "stop": 16})
                doc["numTokens"] = 16
            elif mut == "gap":
                u["start"] = 1
            else:
                u["label"] = 901
            stats, updates, _ = scan_release(doc, self.home)
            self.assertFalse(stats["memoryAccepted"])
            if mut in ("empty", "missing", "duplicate", "reordered"):
                self.assertFalse(stats["ranks"])
                self.assertEqual(stats["coverage"], [])
            if mut == "stale":
                self.assertFalse(stats["acknowledged"])
                self.assertEqual(stats["differentRegions"], 0)
            cases.append(certificate(doc, updates, stats, sha256(encode(doc)).hexdigest(), None))
        kernel_many(cases)

    def test_precise_mismatch_and_independent_probe_failure(self):
        cases = []
        for i, (src, dst, part, pos) in enumerate([
                ("split", "gate_up", 0, 0), ("gate_up", "split", 1, 4),
                ("up_gate", "up_gate", 1, 17), ("split", "split", 0, 11)]):
            dtype = "F32" if i == 2 else "BF16"
            data, _, _ = dataset(self.home, src, dst, dtype, 2, (part, pos))
            images = []
            with patch("tensor_files.CHUNK_BYTES", 8):
                stats, updates, _ = scan_release(data, self.home, images)
            self.assertFalse(stats["memoryAccepted"])
            point = stats["first"]
            rank = pos // 9
            self.assertEqual((point["rank"], point["sourceRow"], point["column"]), (rank, pos // 3, pos % 3))
            self.assertEqual(point["part"], ("gate", "up")[part])
            self.assertEqual(point["wanted"] ^ point["found"], 1)
            self.assertEqual(stats["comparedWords"], 36)
            for role, key in (("worker", "found"), ("trainer", "wanted")):
                x = point[role]
                buf = (self.home / x["path"]).read_bytes()
                self.assertEqual(struct.unpack_from("<I" if dtype == "F32" else "<H", buf, x["byteOffset"])[0],
                                 point[key])
            cases.append(certificate(data, updates, stats, sha256(encode(data)).hexdigest(), None, images))
        kernel_many(cases)
        root = self.home / "measured"
        shutil.copytree(EX, root)
        doc = parse((root / "good.json").read_bytes())
        probes = root / "probes-good.json"
        rows = parse(probes.read_bytes())
        rows["frames"][0]["workers"][0]["holdout"][0] ^= 1
        probes.write_bytes(encode(rows))
        doc["probes"] = file_ref(root, probes)
        p = root / "edited.json"
        p.write_bytes(encode(doc))
        result = audit(p, inline=True)
        self.assertTrue(result["memoryAccepted"])
        self.assertFalse(result["probeAccepted"] or result["accepted"])

    def test_rebind_receipts_and_hf_index(self):
        root = self.home / "archive"
        shutil.copytree(EX, root)
        for name in ("good", "bad", "split"):
            original = (root / f"{name}.json").read_bytes()
            doc = parse(original)
            for frame in doc["releases"]:
                if name == "split":
                    weight_map = {}
                    for entry in frame["trainer"].pop("files"):
                        table, _ = header((root / entry["path"]).read_bytes())
                        for key in table.keys() - {"__metadata__"}:
                            weight_map[key] = entry["path"]
                    # Unselected entries are neither required nor opened.
                    weight_map["lm_head.weight"] = "unused.safetensors"
                    index = root / "model.safetensors.index.json"
                    index.write_bytes(encode(dict(weight_map=weight_map)))
                    frame["trainer"]["index"] = index.name
                else:
                    frame["trainer"]["files"] = [e["path"] for e in frame["trainer"]["files"]]
                for worker in frame["workers"]:
                    files = worker["weights"]["files"]
                    worker["weights"]["files"] = [e["path"] for e in files]
            if doc["probes"] is not None:
                doc["probes"] = doc["probes"]["path"]
            inventory = self.write(doc)
            if name == "good":
                self.assertEqual(inventory.read_bytes(), (ROOT / "docs/inventory.json").read_bytes())
            pinned = root / f"{name}-bound.json"
            result = command("pin_release.py", inventory, pinned)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(pinned.read_bytes(), original)
            self.assertEqual(command("pin_release.py", inventory, pinned).returncode, 2)
        for invalid in ("../outside.safetensors", "missing.safetensors", None, 12):
            weight_map["model.layers.0.mlp.up_proj.weight"] = invalid
            index.write_bytes(encode(dict(weight_map=weight_map)))
            refused = root / "refused.json"
            self.assertEqual(command("pin_release.py", inventory, refused).returncode, 2)
            self.assertFalse(refused.exists())

    def test_reject_bad_storage_even_with_a_fresh_pin(self):
        doc, _, _ = dataset(self.home)
        spec = doc["releases"][0]["trainer"]
        trainer = self.home / spec["files"][0]["path"]
        raw = trainer.read_bytes()
        table, body = header(raw)
        up, gate = table
        trainer.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            scan_release(doc, self.home)

        invalid = {
            "short": raw[:5],
            "truncated": raw[:-1],
            "trailing": raw + b"x",
            "length": struct.pack("<Q", 2**64-1) + raw[8:],
            "overlap": safetensors({**table, gate: table[up]}, body),
            "gap": safetensors({**table, gate: {**table[gate], "data_offsets": [37, 73]}}, body + b"x"),
            "dtype": safetensors({**table, gate: {**table[gate], "dtype": "I16"}}, body),
            "shape": safetensors({**table, gate: {**table[gate], "shape": [3, 6]}}, body),
            "offset": safetensors({**table, gate: {**table[gate], "data_offsets": [0, 33]}}, body),
            "name": safetensors({"wrong": table[up], gate: table[gate]}, body),
            "metadata": safetensors({**table, "__metadata__": {"weight_sync": "{}"}}, body),
            "alias": safetensors({**table, "model.layers.9.mlp.gate_up_proj.weight":
                                   {"shape": [0], "data_offsets": [72, 72], "dtype": "BF16"}}, body),
        }
        # Same-length replacement keeps the header and all offsets well formed.
        invalid["duplicate"] = safetensors({"xxxx": table[up], "yyyy": table[gate]}, body).replace(
            b'"yyyy"', b'"xxxx"')
        for name, broken in invalid.items():
            with self.subTest(fault=name):
                trainer.write_bytes(broken)
                spec["files"] = [file_ref(self.home, trainer)]
                with self.assertRaises(ValueError):
                    scan_release(doc, self.home)
        trainer.write_bytes(raw[:-2])
        spec["files"] = [file_ref(self.home, trainer)]
        empty = self.home / "refused"
        result = command("accept.py", self.write(doc), "--write", empty)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(empty.exists())

    def test_paths_shards_and_rank_bindings(self):
        doc, _, _ = dataset(self.home)
        spec = doc["releases"][0]["trainer"]
        ref = spec["files"][0]
        path = self.home / ref["path"]
        (self.home / "link.safetensors").symlink_to(path)
        for name in ("../trainer.safetensors", "/dev/null", "x//y", "link.safetensors", "https://x"):
            spec["files"] = [dict(ref, path=name)]
            with self.assertRaises(ValueError):
                scan_release(doc, self.home)
        for alias in ("alias", "copy"):
            other = self.home / f"{alias}.safetensors"
            if alias == "alias":
                other.hardlink_to(path)
            else:
                shutil.copyfile(path, other)
            spec["files"] = [ref, file_ref(self.home, other)]
            with self.assertRaisesRegex(ValueError, "a single file|duplicate tensor"):
                scan_release(doc, self.home)
        doc = parse((EX / "good.json").read_bytes())
        doc["probes"] = None
        for mut in ("rank", "version", "ack", "duplicate"):
            edited = deepcopy(doc)
            u = edited["releases"][0]
            if mut == "rank":
                u["workers"][0]["rank"] = 1
            elif mut == "version":
                u["version"] += 1
            elif mut == "ack":
                u["workers"][1]["ack"] -= 1
            else:
                u["workers"][1]["weights"] = u["workers"][0]["weights"]
            with self.assertRaisesRegex(ValueError, "metadata mismatch|a single file"):
                scan_release(edited, EX)

    def test_domain_and_resource_guards(self):
        doc, _, _ = dataset(self.home)
        for key, bad in (("world", 0), ("world", 4), ("numTokens", True), ("format", "invalid"),
                         ("layers", []), ("layers", doc["layers"] * 2), ("extra", 0), ("releases", [])):
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                scan_release({**doc, key: bad}, self.home)
        doc["layers"][0]["width"] = 1024
        with self.assertRaisesRegex(ValueError, "inline mode"):
            scan_release(doc, self.home, [])
        for data in (b'{"k":0,"k":1}', b'{"k":NaN}', b'{"k":0.5}'):
            with self.assertRaises(ValueError):
                parse(data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
