"""Check both full-sized observations after the optional local CPU capture."""
from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from accept import audit


class Scale(unittest.TestCase):
    root = None

    def test_complete_layer_and_final_word(self):
        if self.root is None:
            self.skipTest("run scripts/check.sh --live to generate the large files")
        with self.assertRaisesRegex(ValueError, "inline mode"):
            audit(self.root / "good.json", inline=True)
        for name in ("good", "bad"):
            expected = name == "good"
            result = audit(self.root / f"{name}.json")
            self.assertTrue(result["verified"] and result["ranks"] and result["acknowledged"])
            self.assertEqual(result["accepted"], expected)
            self.assertEqual(result["stamped"], 5)
            self.assertEqual(result["comparedWords"], 49_807_360)
            self.assertEqual(result["comparedBytes"], 95 << 20)
            self.assertEqual(result["differentRegions"], 0 if expected else 1)
            c, = result["coverage"]
            self.assertEqual((c["version"], c["layer"], c["width"], c["intermediate"]), (21, 6, 2560, 9728))
            self.assertEqual([e["rank"] for e in c["shards"]], list(range(4)))
            self.assertEqual(c["workerDigest"] == c["digest"], expected)
            if expected:
                self.assertIsNone(result["first"])
                passing = c
            else:
                self.assertEqual(c["digest"], passing["digest"])
                self.assertEqual(c["shards"][:3], passing["shards"][:3])
                delta = result["first"]
                self.assertEqual([delta[k] for k in ("part", "rank", "sourceRow", "workerRow", "column")],
                                 ["up", 3, 9727, 4863, 2559])
                self.assertEqual(delta["wanted"] ^ delta["found"], 1)
                for role, key in (("trainer", "wanted"), ("worker", "found")):
                    ref = delta[role]
                    path = self.root / ref["path"]
                    with path.open("rb") as f:
                        f.seek(ref["byteOffset"])
                        self.assertEqual(struct.unpack("<H", f.read(2))[0], delta[key])
                    if role == "worker":
                        self.assertEqual(ref["byteOffset"] + 2, path.stat().st_size)


if __name__ == "__main__":
    Scale.root = Path(sys.argv.pop(1))
    unittest.main(verbosity=2)
