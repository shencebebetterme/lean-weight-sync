"""Strict weight-sync-v1 parsing, location diagnostics and Lean replay source."""
from __future__ import annotations

import buckets
from verify import array, fields, integer, require

PARTS = ("gate", "up")
FLAGS = ("timeline", "layout", "acknowledged", "copied", "resident", "selfConsistent",
         "servedMatch", "holdoutMatch")
COUNTS = ("servedWords", "residentWords", "differingWords")


def validate(t):
    fields(t, "format", "shape", "numTokens", "frames")
    require(t["format"] == "weight-sync-v1", "unsupported recording")
    shape = fields(t["shape"], "world", "blockRows", "width")
    integer(shape["world"], 0, 16)
    integer(shape["blockRows"], 0, 64)
    integer(shape["width"], 0, 128)
    integer(t["numTokens"])
    budget = 0

    def row(xs):
        nonlocal budget
        budget += 1 + len(array(xs, maximum=128))
        for x in xs:
            integer(x, 0, 65535)

    def matrix(m):
        for xs in array(m, maximum=1024):
            row(xs)

    for f in array(t["frames"], maximum=32):
        fields(f, "version", "start", "stop", "label", "inputs", "probe", "gate", "up", "workers")
        for key in ("version", "start", "stop", "label", "probe"):
            integer(f[key])
        for col in array(f["inputs"], maximum=64):
            integer(col)
        matrix(f["gate"])
        matrix(f["up"])
        for w in array(f["workers"], maximum=16):
            fields(w, "rank", "ack", "writes", "fused", "served", "holdout")
            integer(w["rank"], 0, 255)
            integer(w["ack"])
            for c in array(w["writes"], maximum=8):
                fields(c, "part", "src", "dst", "count")
                require(c["part"] in PARTS, "unknown projection")
                for key in ("src", "dst", "count"):
                    integer(c[key])
            matrix(w["fused"])
            matrix(w["served"])
            row(w["holdout"])
            budget += (len(f["inputs"]) + 1) * max(2 * shape["blockRows"], len(w["fused"]))
    require(budget <= 8192, "exceeds the replay budget")


def select(m, j):
    return [r[j] if j < len(r) else 0 for r in m]


def report(t):
    """Reconstruct the two logical parts without consulting copy descriptors."""
    s = t["shape"]
    n, b, d = s["world"], s["blockRows"], s["width"]
    stats = dict.fromkeys(FLAGS, True)
    stats.update(timeline=t["numTokens"] > 0, layout=min(n, b, d) > 0,
                 servedWords=0, residentWords=0, differingWords=0, first=None)
    lower = start = 0
    previous = None
    for f in t["frames"]:
        cols, probe = f["inputs"], f["probe"]
        stats["timeline"] &= (lower <= f["version"] == f["label"] and start == f["start"] and
                              bool(cols) and f["stop"] == f["start"] + len(cols))
        lower, start = f["version"] + 1, f["stop"]
        stats["layout"] &= all(len(f[p]) == n * b and all(len(r) == d for r in f[p]) for p in PARTS)
        stats["layout"] &= max([probe] + cols) < d
        stats["layout"] &= [w["rank"] for w in f["workers"]] == list(range(n))
        for w in f["workers"]:
            rank, actual = w["rank"], w["fused"]
            stats["acknowledged"] &= w["ack"] == f["version"]
            plan = [dict(part=p, src=rank*b, dst=i*b, count=b) for i, p in enumerate(PARTS)]
            stats["copied"] &= w["writes"] in (plan, plan[::-1])
            target = [r for p in PARTS for r in f[p][rank*b:(rank+1)*b]]
            stats["resident"] &= actual == target
            stats["selfConsistent"] &= (w["served"] == [select(actual, c) for c in cols] and
                                        w["holdout"] == select(actual, probe))
            stats["servedMatch"] &= w["served"] == [select(target, c) for c in cols]
            stats["holdoutMatch"] &= w["holdout"] == select(target, probe)
            stats["servedWords"] += sum(map(len, w["served"]))
            stats["residentWords"] += sum(map(len, actual))
            if len(f["gate"]) != n * b or len(f["up"]) != n * b:
                continue  # the join no longer has unambiguous source offsets
            for dst, (a, z) in enumerate(zip(target, actual)):
                for j, (x, y) in enumerate(zip(a, z)):
                    if x == y:
                        continue
                    stats["differingWords"] += 1
                    if stats["first"] is None:
                        part = PARTS[int(dst >= b)]
                        src = rank*b + (dst - b if dst >= b else dst)
                        old = previous[part] if previous is not None else []
                        earlier = old[src][j] if src < len(old) and j < len(old[src]) else None
                        stats["first"] = dict(version=f["version"], rank=rank, part=part,
                                              sourceRow=src, fusedRow=dst, col=j,
                                              wanted=x, found=y, previous=earlier)
        previous = f
    stats["timeline"] &= start == t["numTokens"]
    stats["accepted"] = all(stats[k] for k in FLAGS[:6])
    return stats


def record(*args):
    return "⟨" + ", ".join(map(str, args)) + "⟩"


def sequence(values, render):
    return "[" + ",\n    ".join(render(x) for x in values) + "]"


def copy_literal(c):
    return record("." + c["part"], c["src"], c["dst"], c["count"])


def worker_literal(w):
    return record(w["rank"], w["ack"], sequence(w["writes"], copy_literal),
                  w["fused"], w["served"], w["holdout"])


def frame_literal(f):
    return record(f["version"], f["start"], f["stop"], f["label"], f["inputs"], f["probe"],
                  f["gate"], f["up"], sequence(f["workers"], worker_literal))


def difference_literal(d):
    if d is None:
        return "none"
    previous = "none" if d["previous"] is None else f'some {d["previous"]}'
    return "some " + record(d["version"], d["rank"], "." + d["part"], d["sourceRow"],
                            d["fusedRow"], d["col"], d["wanted"], d["found"], previous)


POSITIVE = """
theorem checked : WeightSync.check sample = true := by decide +kernel

theorem result : WeightSync.Valid sample := WeightSync.sound checked
"""

NEGATIVE = """
theorem rejected : WeightSync.check sample = false := by decide +kernel

theorem refuted : ¬ WeightSync.Valid sample := by
  intro h
  exact Bool.false_ne_true (rejected.symm.trans (WeightSync.complete h))
"""


def issue(data):
    if data.get("format") == "weight-sync-plan-v1":
        from preflight import issue as plan
        return plan(data)
    events = None
    if data.get("format") == "weight-sync-buckets-v1":
        data, events = buckets.parse(data)
    validate(data)
    stats = report(data)
    # Only checked natural numbers, fixed field order, lists and closed enums
    # enter the Lean program. The supplied strings never become Lean code.
    shape = data["shape"]
    sample = record(record(shape["world"], shape["blockRows"], shape["width"]),
                    data["numTokens"], sequence(data["frames"], frame_literal))
    diagnostic = record(*("true" if stats[k] else "false" for k in FLAGS),
                        *(stats[k] for k in COUNTS), difference_literal(stats["first"]))
    source = f"""import WeightSync

namespace Replay
set_option maxRecDepth 64000
set_option maxHeartbeats 16000000

def sample : WeightSync.Trace := {sample}

theorem diagnostics : WeightSync.diagnose sample = {diagnostic} := by decide +kernel
"""
    source += POSITIVE if stats["accepted"] else NEGATIVE
    if events is not None:
        source += buckets.proof(data, events, stats)
    return stats, source + "\nend Replay\n"
