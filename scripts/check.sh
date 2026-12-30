#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# > 1 )) || [[ $# == 1 && $1 != "--live" && $1 != "--upstream" ]]; then
    echo 'Usage: scripts/check.sh [--live | --upstream]' >&2
    exit 2
fi
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
lake --wfail build
lake env lean --trust=0 -DwarningAsError=true tests/Audit.lean
lake env leanchecker --verbose WeightSync WeightSync.Trace WeightSync.Geometry WeightSync.Timeline \
  WeightSync.Diagnostics WeightSync.Bucket WeightSync.Preflight WeightSync.Capacity \
  WeightSync.Release WeightSync.Materialized
python3 -E -S tests/test_replay.py
python3 -E -S tests/test_preflight.py
python3 -E -S tests/test_release.py
if (( $# == 1 )); then
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    transport=()
    if [[ $1 == --upstream ]]; then
        transport=(--verl "${VERL_SOURCE:?Set VERL_SOURCE to the pinned verl transfer module}")
        "${PYTHON:-.venv/bin/python}" scripts/capture_plan.py "$tmp/plans" "${transport[@]}" \
            --config "${QWEN_CONFIG:?Set QWEN_CONFIG to the pinned Qwen3-4B config}"
        diff -r plans "$tmp/plans"
    fi
    "${PYTHON:-.venv/bin/python}" scripts/capture.py "$tmp/records" --buckets "$tmp/records/buckets" "${transport[@]}"
    "${PYTHON:-.venv/bin/python}" scripts/capture_release.py "$tmp/records/release"
    diff -r examples "$tmp/records"
    "${PYTHON:-.venv/bin/python}" scripts/capture_scale.py "$tmp/scale"
    python3 -E -S tests/test_scale.py "$tmp/scale"
fi
