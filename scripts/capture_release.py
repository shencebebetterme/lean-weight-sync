"""Capture live Gloo/vLLM publications and independent HF checkpoint inputs."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import tempfile

from capture import (HEIGHT, RUNS, WIDTH, WORLD, apply, dist, distribute, need, observe,
                     receiver, torch, trainer, update, words, worker)
from export_weights import file_ref, save_projection, weights
from safetensors.torch import load_file


def write(path, doc):
    with path.open("x", encoding="utf-8") as target:
        json.dump(doc, target, indent=2)
        target.write("\n")
    return path


def observed_worker(w):
    return {k: w[k] for k in ("rank", "writes", "served", "holdout")}


def snapshot(dest, tensor, version, rank=None):
    """Keep one physical copy when two independent runs produce identical files."""
    path = dest.with_suffix(".repeat") if dest.exists() else dest
    save_projection(path, {0: tensor}, version=version, rank=rank, world=WORLD,
                    layout="split" if rank is None else "gate_up")
    if path != dest:
        need(path.read_bytes() == dest.read_bytes(), "unexpected change between runs")
        path.unlink()


def record(rank, out):
    live = {}
    for case in ("good", "bad"):
        if rank == 0:
            actor, opt = trainer()
        model = receiver()
        old_up = None
        releases, observations, served = [], [], []
        start = 0
        for version, inputs, probe in RUNS[case]:
            source = update(actor, opt) if rank == 0 else None
            trainer_path = out / f"trainer-v{version}.safetensors"
            if rank == 0:
                snapshot(trainer_path, (source["gate"], source["up"]), version)
                saved = load_file(trainer_path)
                for part in ("gate", "up"):
                    need(words(saved[f"model.layers.0.mlp.{part}_proj.weight"]) == words(source[part]),
                         "trainer snapshot differs from the pre-transfer tensor")
            ack, buffers = distribute(rank, version, source)
            stale = case == "bad" and rank == 1 and version == 8
            if stale:
                buffers["up"] = old_up
            old_up = buffers["up"]
            writes = apply(model, buffers, reverse=False)
            dist.barrier()
            # Separate evidence from the resident parameter and CPU forward hook.
            tag = "-stale" if stale else ""
            dest = out / f"tp{rank}{tag}-v{version}.safetensors"
            snapshot(dest, model.mlp.gate_up_proj.weight, ack, rank)
            local, y = observe(model, ack, writes, inputs, probe)
            saved = load_file(dest)["model.layers.0.mlp.gate_up_proj.weight"]
            need(words(saved) == local["fused"], "parameter changed between snapshot and forward")
            peers = [None] * WORLD
            dist.all_gather_object(peers, (local, dest.name))
            if rank != 0:
                continue
            served.extend(y[:-1])
            stop = start + len(y) - 1
            observations.append(dict(version=version, inputs=inputs, probe=probe,
                                     workers=[observed_worker(w) for w, _ in peers]))
            workers = [dict(rank=w["rank"], ack=w["ack"], weights=weights(out, "gate_up", out / path))
                       for w, path in peers]
            releases.append(dict(version=version, start=start, stop=stop, label=ack,
                                 trainer=weights(out, "split", trainer_path), workers=workers))
            start = stop
        if rank == 0:
            live[case] = served
            probes = write(out / f"probes-{case}.json",
                           dict(format="weight-sync-probes-v1", layer=0, frames=observations))
            write(out / f"{case}.json", dict(format="weight-sync-release-v1", world=WORLD,
                  numTokens=start, layers=[dict(id=0, width=WIDTH, intermediate=HEIGHT, dtype="BF16")],
                  releases=releases, probes=file_ref(out, probes)))
    if rank == 0:
        need(live["good"] == live["bad"], "served MLP output changed")


def checkpoint(out):
    """Use real save_pretrained shards and mixed receiver layouts without probe logs."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(412)
    config = LlamaConfig(hidden_size=16, intermediate_size=32, num_attention_heads=2,
                         num_key_value_heads=2, num_hidden_layers=2, vocab_size=32)
    model = LlamaForCausalLM(config).to(torch.float16).eval()
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp, safe_serialization=True, max_shard_size=4096)
        index = json.loads((Path(tmp) / "model.safetensors.index.json").read_bytes())["weight_map"]
        selected = sorted({shard for key, shard in index.items()
                           if key.endswith(("gate_proj.weight", "up_proj.weight"))})
        need(len(selected) > 1, "expected more than one trainer shard")
        paths = []
        for name in selected:
            path = out / name
            path.write_bytes((Path(tmp) / name).read_bytes())
            paths.append(path)
    layers = [dict(id=i, width=16, intermediate=32, dtype="F16") for i in range(2)]
    workers = []
    for rank, layout in enumerate(("split", "up_gate")):
        tensors = {}
        for i, block in enumerate(model.model.layers):
            gate, up = (x.weight.chunk(WORLD)[rank] for x in (block.mlp.gate_proj, block.mlp.up_proj))
            tensors[i] = (gate, up) if layout == "split" else torch.cat((up, gate))
        path = save_projection(out / f"layers-tp{rank}.safetensors", tensors, version=42, world=WORLD,
                               rank=rank, layout=layout)
        workers.append(dict(rank=rank, ack=42, weights=weights(out, layout, path)))
    frame = dict(version=42, start=0, stop=1, label=42, trainer=weights(out, "split", *paths), workers=workers)
    write(out / "split.json", dict(format="weight-sync-release-v1", world=WORLD, numTokens=1,
                                   layers=layers, releases=[frame], probes=None))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    for package, version in (("torch", "2.11.0+cpu"), ("transformers", "4.57.3"),
                             ("vllm", "0.21.0+cpu"), ("safetensors", "0.8.0")):
        need(importlib.metadata.version(package) == version, f"expected {package}=={version}")
    args.output.mkdir()
    out = args.output.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        store = (Path(tmp).resolve() / "rendezvous").as_uri()
        torch.multiprocessing.spawn(worker, (store, out, None, None, record), nprocs=WORLD)
    checkpoint(out)


if __name__ == "__main__":
    main()
