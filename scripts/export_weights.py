"""Helpers for a trusted trainer/worker process. The verifier never imports torch."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path


def file_ref(root, path):
    """Make a relocatable input reference. Hash the closed, immutable file."""
    path = Path(path)
    h = sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 << 20), b""):
            h.update(block)
    return {"path": path.resolve().relative_to(Path(root).resolve()).as_posix(), "sha256": h.hexdigest()}


def weights(root, layout, *paths):
    """Reference existing HF files or those produced by save_projection."""
    return {"layout": layout, "files": [file_ref(root, path) for path in paths]}


def save_projection(path, layers, *, version, world, rank=None, layout="split"):
    """Save the named projections without converting dtype or swapping rows.

    Pause updates for the whole snapshot. Pass each layer as a (gate, up)
    tensor pair in split layout, or the live fused tensor in gate_up or
    up_gate layout. The latter two use the same vLLM parameter name.
    """
    import torch
    from safetensors.torch import save

    path = Path(path)
    if type(version) is not int or version < 0 or type(world) is not int or world <= 0:
        raise ValueError("invalid version or world")
    if rank is not None and (type(rank) is not int or not 0 <= rank < world):
        raise ValueError("invalid rank")
    if not layers or layout not in ("split", "gate_up", "up_gate"):
        raise ValueError("invalid layer selection or layout")
    tensors = {}
    for i, projection in layers.items():
        if type(i) is not int or i < 0:
            raise ValueError("expected integer layer ID")
        if layout == "split":
            if type(projection) not in (tuple, list) or len(projection) != 2:
                raise ValueError("provide separate gate and up tensors")
            gate, up = projection
            entries = [("gate", gate), ("up", up)]
        else:
            entries = [("gate_up", projection)]
        for name, x in entries:
            if (not isinstance(x, torch.Tensor) or x.ndim != 2 or
                    x.dtype not in (torch.bfloat16, torch.float16, torch.float32)):
                raise ValueError("expected a BF16, FP16 or FP32 matrix")
            tensors[f"model.layers.{i}.mlp.{name}_proj.weight"] = x.detach().to(
                "cpu", copy=True, memory_format=torch.contiguous_format)
    stamp = json.dumps(dict(version=version, world=world, rank=rank), separators=(",", ":"))
    raw = save(tensors, metadata={"weight_sync": stamp})
    with path.open("xb") as target:
        target.write(raw)
    return path


def snapshot_layers(root, layers, *, version, world, rank=None, layout="split"):
    """Export one layer at a time from a frozen model, returning a manifest fragment.

    layers yields (layer index, physical tensor or split tensor pair). The
    caller must keep the same publication alive for the entire iteration.
    """
    root = Path(root)
    role = "trainer" if rank is None else f"tp{rank}"
    refs = []
    for i, item in layers:
        if type(i) is not int or type(version) is not int or (rank is not None and type(rank) is not int):
            raise ValueError("numeric identity expected")
        path = root / f"{role}-v{version}-layer{i}.safetensors"
        save_projection(path, {i: item}, version=version, world=world, rank=rank, layout=layout)
        refs.append(file_ref(root, path))
    if not 1 <= len(refs) <= 128:
        raise ValueError("expected 1..128 layer files")
    spec = dict(layout=layout, files=refs)
    return spec if rank is None else dict(rank=rank, ack=version, weights=spec)
