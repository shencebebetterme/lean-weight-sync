"""Issue or verify a Lean certificate for one bounded JSON recording.

Only regenerated source from the local model is run. A supplied certificate is
data used for byte comparison, never code passed to the Lean process.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
MAX_INPUT = 4 * 1024 * 1024
MAX_PROOF = 16 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(obj, *names):
    require(type(obj) is dict and obj.keys() == set(names), "expected fields " + ", ".join(names))
    return obj


def integer(x, low=0, high=2**63 - 1):
    require(type(x) is int and low <= x <= high, f"expected integer in [{low}, {high}]")
    return x


def array(x, minimum=0, maximum=4096):
    require(type(x) is list and minimum <= len(x) <= maximum, f"expected {minimum}..{maximum} entries")
    return x


def _object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def _invalid_number(_):
    raise ValueError("expected a finite integer")


def _read(path, limit):
    require(stat.S_ISREG(path.stat().st_mode), "expected regular file")
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    require(len(data) <= limit, "file too large")
    return data


def replay(raw, candidate=None):
    from model import issue

    prefix = f"-- input-sha256 {sha256(raw).hexdigest()}\n".encode("ascii")
    if candidate is not None:
        require(candidate.startswith(prefix), "certificate mismatch: input changed")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                      parse_constant=_invalid_number, parse_float=_invalid_number)
    require(type(data) is dict, "expected object")
    report, body = issue(data)
    require(type(report.get("accepted")) is bool, "ambiguous verdict")
    source = prefix + body.encode("utf-8")
    require(len(source) <= MAX_PROOF, "certificate too large")
    if candidate is not None:
        require(candidate == source, "certificate mismatch: proof changed")
    result = subprocess.run(
        ["lake", "env", "lean", "--trust=0", "-s64000", "-DwarningAsError=true", "--stdin"],
        cwd=ROOT, input=source, capture_output=True, timeout=180,
        env={**os.environ, "LEAN_NUM_THREADS": os.environ.get("LEAN_NUM_THREADS", "4")},
    )
    require(result.returncode == 0, "kernel replay failed: " +
            (result.stdout + result.stderr).decode("utf-8", "replace")[-2000:])
    return dict(report, verified=True), source


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("trace", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path, metavar="NEW.lean")
    mode.add_argument("--verify", type=Path, metavar="PROOF.lean")
    args = parser.parse_args()
    try:
        raw = _read(args.trace, MAX_INPUT)
        proof = _read(args.verify, MAX_PROOF) if args.verify is not None else None
        report, fresh = replay(raw, proof)
        output = json.dumps(report, sort_keys=True, allow_nan=False)
        if args.write is not None:
            with args.write.open("xb") as f:
                f.write(fresh)
        print(output)
        return 0 if report["accepted"] else 1
    except (OSError, ValueError, ImportError, TypeError, KeyError, IndexError, ArithmeticError,
            AttributeError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.modules.setdefault("verify", sys.modules[__name__])
    raise SystemExit(main())
