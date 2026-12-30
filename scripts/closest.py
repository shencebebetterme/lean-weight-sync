"""Prove the closest non-overwriting whole-MiB choice at or below 2048 for the supplied inventory."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

from preflight import issue
from verify import ROOT, MAX_INPUT, _object, _invalid_number, _read, require

CLAIM = """
open WeightSync.Preflight
set_option maxRecDepth 64000
set_option maxHeartbeats 64000000

theorem endpoint : N2020.Replay.sample.capacity = 2020 * 1048576 ∧
    Valid N2020.Replay.sample := ⟨by decide +kernel, N2020.Replay.result⟩

theorem same1 : N2020.Replay.sample.inventory = N2021.Replay.sample.inventory := by decide +kernel
theorem same2 : N2020.Replay.sample.inventory = N2048.Replay.sample.inventory := by decide +kernel

theorem closest (m : Nat) (lo : 2020 < m) (hi : m ≤ 2048) (p : Plan)
    (eq : p.capacity = m * 1048576)
    (same : p.inventory = N2020.Replay.sample.inventory) : ¬ Valid p := by
  by_cases small : m ≤ 2025
  · apply excludes N2021.Replay.packedLayout N2021.Replay.overlap (same.trans same1)
    · omega
    · rw [N2021.Replay.band.1]
      omega
    · rw [N2021.Replay.band.2]
      omega
  · apply excludes N2048.Replay.packedLayout N2048.Replay.overlap (same.trans same2)
    · omega
    · rw [N2048.Replay.band.1]
      omega
    · rw [N2048.Replay.band.2]
      omega
"""


def certificate():
    source = "import WeightSync.Capacity\n"
    for m in (2020, 2021, 2048):
        raw = _read(ROOT / "plans" / f"qwen3-4b-{m}.json", MAX_INPUT)
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                         parse_constant=_invalid_number, parse_float=_invalid_number)
        stats, body = issue(doc)
        require(stats["layout"] and stats["bucketBytes"] == m * (1 << 20),
                "unexpected packing or capacity")
        source += f"\n-- input-sha256 {sha256(raw).hexdigest()}\nnamespace N{m}\n"
        source += body.removeprefix("import WeightSync.Capacity\n")
        source += f"end N{m}\n"
    return (source + CLAIM).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, metavar="NEW.lean")
    args = parser.parse_args()
    try:
        source = certificate()
        result = subprocess.run(
            ["lake", "env", "lean", "--trust=0", "-s64000", "-DwarningAsError=true", "--stdin"],
            cwd=ROOT, input=source, capture_output=True, timeout=180,
            env={**os.environ, "LEAN_NUM_THREADS": os.environ.get("LEAN_NUM_THREADS", "4")},
        )
        require(result.returncode == 0, "kernel replay failed: " +
                (result.stdout + result.stderr).decode("utf-8", "replace")[-2000:])
        if args.write is not None:
            with args.write.open("xb") as f:
                f.write(source)
        print(json.dumps(dict(verified=True, maximumMiB=2020, budgetMiB=2048)))
    except (ValueError, OSError, RecursionError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
