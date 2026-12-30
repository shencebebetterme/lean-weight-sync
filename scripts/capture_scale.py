"""Capture one Qwen3-4B-size BF16 MLP and a last-word fault, without downloading weights."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", DO_NOT_TRACK="1")

import torch
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP

from export_weights import snapshot_layers

WIDTH, HEIGHT, WORLD = 2560, 9728, 4


def write(root, name, manifest):
    with (root / name).open("x", encoding="utf-8") as target:
        json.dump(manifest, target, indent=2)
        target.write("\n")


@torch.no_grad()
def capture(root):
    torch.manual_seed(381)
    config = Qwen3Config(hidden_size=WIDTH, intermediate_size=HEIGHT, hidden_act="silu")
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        module = Qwen3MLP(config).eval()
    finally:
        torch.set_default_dtype(previous)
    gate, up = module.gate_proj.weight, module.up_proj.weight
    trainer = snapshot_layers(root, [(6, (gate, up))], version=21, world=WORLD)
    workers = []
    for rank in range(WORLD):
        fused = torch.cat([t.chunk(WORLD)[rank] for t in (gate, up)])
        workers.append(snapshot_layers(root, [(6, fused)], rank=rank, version=21, world=WORLD, layout="gate_up"))
    release = dict(version=21, start=0, stop=1, label=21, trainer=trainer, workers=workers)
    manifest = dict(format="weight-sync-release-v1", world=WORLD, numTokens=1,
                    layers=[dict(id=6, width=WIDTH, intermediate=HEIGHT, dtype="BF16")],
                    releases=[release], probes=None)
    write(root, "good.json", manifest)
    # Alter the last raw word of the last TP rank. Keep the release tag.
    fused.view(torch.int16)[-1, -1].bitwise_xor_(1)
    fault = root / "fault"
    fault.mkdir()
    changed = snapshot_layers(fault, [(6, fused)], rank=rank, version=21, world=WORLD, layout="gate_up")
    changed["weights"]["files"][0]["path"] = "fault/" + changed["weights"]["files"][0]["path"]
    workers[-1] = changed
    write(root, "bad.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir()
    capture(out)
