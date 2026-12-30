"""Run the pinned Transformers → Gloo → vLLM CPU handoff on two processes."""
from __future__ import annotations

import argparse
from datetime import timedelta
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile

os.environ.update(HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
                  VLLM_LOGGING_LEVEL="ERROR", GLOO_SOCKET_IFNAME="lo",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

WORLD, WIDTH, HEIGHT = 2, 4, 8
DTYPE = torch.bfloat16
# version, served basis columns, diagnostic basis column
RUNS = {
    "baseline": [(6, [0, 1, 2], 3)],
    "good": [(7, [0, 2, 3, 0], 1), (8, [0], 1)],
    "alternate": [(11, [1], 0), (14, [2, 3], 1)],
    "bad": [(7, [0, 2, 3, 0], 1), (8, [0], 1)],
}


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def words(t):
    need(t.dtype == DTYPE and t.device.type == "cpu", "expected CPU BF16")
    return t.detach().contiguous().view(torch.uint16).int().tolist()


def storage(t):
    return t.untyped_storage().data_ptr()


class Copies(TorchDispatchMode):
    """Measure real view offsets and sizes at aten.copy_ into the live parameter."""

    def __init__(self, layer, buffers):
        super().__init__()
        self.target = storage(layer.weight)
        self.buffers = {storage(buffers[k]): k for k in ("gate", "up")}
        need(len(self.buffers) == 2, "ambiguous trainer storage")
        self.writes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.copy_.default and storage(args[0]) == self.target:
            dst, src = args[:2]
            need(src.shape == dst.shape and src.ndim == 2 and src.size(1) == WIDTH,
                 "expected full-row copies")
            for x in (src, dst):
                need(x.is_contiguous() and x.storage_offset() % WIDTH == 0 and x.dtype == DTYPE,
                     "copy outside the contiguous BF16 profile")
            self.writes.append(dict(part=self.buffers[storage(src)],
                                    src=src.storage_offset() // WIDTH,
                                    dst=dst.storage_offset() // WIDTH,
                                    count=src.size(0)))
        return result


def trainer():
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaMLP

    config = LlamaConfig(hidden_size=WIDTH, intermediate_size=HEIGHT, num_attention_heads=1,
                         num_hidden_layers=2, vocab_size=12)
    mlp = LlamaMLP(config).to(DTYPE)
    initial = torch.arange(1, HEIGHT * WIDTH + 1).reshape(HEIGHT, WIDTH)
    with torch.no_grad():
        mlp.gate_proj.weight.copy_(initial / 64)
        mlp.up_proj.weight.copy_((32 + initial) / 64)
        mlp.down_proj.weight.copy_(torch.eye(WIDTH).repeat(1, 2))
    return mlp, torch.optim.SGD(mlp.parameters(), lr=0.25)


def update(model, opt):
    # A deterministic nonzero SGD step on one input column and one row per
    # projection. Both gradients are computed by autograd before the broadcast.
    opt.zero_grad(set_to_none=True)
    x = torch.eye(WIDTH, dtype=DTYPE)[1]
    loss = sum(layer(x)[4].float().square() for layer in (model.gate_proj, model.up_proj))
    loss.backward()
    opt.step()
    return {k: getattr(model, k + "_proj").weight.detach().clone() for k in ("gate", "up", "down")}


def receiver():
    from vllm.model_executor.models.llama import LlamaMLP, LlamaModel

    # Isolate a single real TP MLP, preserving the original HF-to-fused
    # parameter naming path in LlamaModel.load_weights.
    class OneLayer(torch.nn.Module):
        quant_config = None
        load_weights = LlamaModel.load_weights

    model = OneLayer()
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(DTYPE)
        model.mlp = LlamaMLP(WIDTH, HEIGHT, "silu", prefix="mlp")
    finally:
        torch.set_default_dtype(dtype)
    return model.eval()


def distribute(rank, version, source):
    published = torch.tensor(version if rank == 0 else -1, dtype=torch.int64)
    dist.broadcast(published, src=0)
    buffers = {}
    for part in ("gate", "up", "down"):
        shape = (WIDTH, HEIGHT) if part == "down" else (HEIGHT, WIDTH)
        t = source[part].clone() if rank == 0 else torch.empty(shape, dtype=DTYPE)
        dist.broadcast(t, src=0)
        buffers[part] = t
    return published.item(), buffers


@torch.no_grad()
def apply(model, buffers, reverse):
    from vllm.model_executor.layers.utils import dispatch_cpu_unquantized_gemm

    order = ("up", "gate", "down") if reverse else ("gate", "up", "down")
    layer = model.mlp.gate_up_proj
    with Copies(layer, buffers) as copies:
        loaded = model.load_weights(("mlp." + k + "_proj.weight", buffers[k]) for k in order)
    need(loaded == {"mlp.gate_up_proj.weight", "mlp.down_proj.weight"}, "partial load")
    need(len(copies.writes) == 2, "did not intercept both TP copies")
    # Retain the live tensor for subsequent updates and direct readback.
    for projection in (layer, model.mlp.down_proj):
        dispatch_cpu_unquantized_gemm(projection, remove_weight=False)
    return copies.writes


@torch.no_grad()
def observe(model, ack, writes, inputs, probe):
    local = dict(rank=dist.get_rank(), ack=ack, writes=writes)

    def record(module, args, output):
        local.update(fused=words(module.weight), served=words(output[0][:-1]),
                     holdout=words(output[0][-1]))

    handle = model.mlp.gate_up_proj.register_forward_hook(record)
    try:
        y = model.mlp(torch.eye(WIDTH, dtype=DTYPE)[inputs + [probe]])
        need(bool(torch.isfinite(y).all()), "non-finite MLP output")
    finally:
        handle.remove()
    return local, words(y)


def run(rank, out):
    reports = {}
    for name, batches in RUNS.items():
        if rank == 0:
            actor, opt = trainer()
        model = receiver()
        frames, outputs = [], []
        old_up = None
        offset = 0
        for version, inputs, probe in batches:
            source = update(actor, opt) if rank == 0 else None
            ack, buffers = distribute(rank, version, source)
            if name == "bad" and rank == 1 and version == 8:
                # Induce a stale staging-buffer handoff *after* successful
                # communication, before the unmodified vLLM weight loader.
                buffers["up"] = old_up
            old_up = buffers["up"]
            writes = apply(model, buffers, reverse=name == "alternate")
            dist.barrier()
            local, output = observe(model, ack, writes, inputs, probe)
            workers = [None] * WORLD
            dist.all_gather_object(workers, local)
            if rank == 0:
                stop = offset + len(output) - 1
                frames.append(dict(version=version, start=offset, stop=stop, label=ack,
                                   inputs=inputs, probe=probe, gate=words(source["gate"]),
                                   up=words(source["up"]), workers=workers))
                outputs.extend(output[:-1])
                offset = stop
        if rank == 0:
            trace = dict(format="weight-sync-v1",
                         shape=dict(world=WORLD, blockRows=HEIGHT // WORLD, width=WIDTH),
                         numTokens=offset, frames=frames)
            (out / f"{name}.json").write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
            reports[name] = outputs
    if rank == 0:
        need(reports["good"] == reports["bad"], "served MLP outputs differ")


def worker(rank, store, out, buckets, verl, record=run):
    # Different local identifiers request vLLM's torch.distributed fallback
    # instead of the CPU-specific shared memory communicator.
    os.environ["VLLM_DIST_IDENT"] = f"weightsync-{rank}"
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm import distributed as vd

    torch.set_num_threads(1)
    config = VllmConfig(parallel_config=ParallelConfig(
        tensor_parallel_size=WORLD, distributed_executor_backend="mp"))
    with set_current_vllm_config(config):
        vd.init_distributed_environment(WORLD, rank, store, rank, "gloo",
                                        timeout=timedelta(seconds=90))
        try:
            vd.initialize_model_parallel(tensor_model_parallel_size=WORLD, backend="gloo")
            need(vd.get_tensor_model_parallel_rank() == rank, "unexpected TP rank")
            record(rank, out)
            if buckets is not None:
                from capture_buckets import capture_deferred
                if verl is None:
                    capture_deferred(rank, buckets)
                else:
                    from verl_cpu import transport
                    with transport(verl) as module:
                        capture_deferred(rank, buckets, module)
        finally:
            vd.destroy_model_parallel()
            vd.destroy_distributed_environment()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--buckets", type=Path, help="also record direct and deferred reload cases")
    parser.add_argument("--verl", type=Path, help="pinned verl bucketed_weight_transfer.py for --buckets")
    args = parser.parse_args()
    if args.verl and not args.buckets:
        parser.error("--verl requires --buckets")
    for package, version in (("torch", "2.11.0+cpu"), ("transformers", "4.57.3"),
                             ("vllm", "0.21.0+cpu")):
        need(importlib.metadata.version(package) == version, f"expected {package}=={version}")
    args.output.mkdir()
    if args.buckets:
        args.buckets.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        store = (Path(tmp).resolve() / "rendezvous").as_uri()
        buckets = args.buckets.resolve() if args.buckets else None
        torch.multiprocessing.spawn(worker, (store, args.output.resolve(), buckets, args.verl), nprocs=WORLD)


if __name__ == "__main__":
    main()
