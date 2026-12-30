"""Optional integration of a pinned verl transfer module, isolated from the GPU stack.

The public, Apache-2.0 source file is an explicit input to the live experiment.
It is never imported by the offline verifier.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import asyncio
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch
import zmq

REVISION = "f46cf8c2efbc6109a33facfcd563931bbd0764c8"
DIGEST = "c58e06a88c46032d0600baedaf6d65f03fa157db3ed6c0ff09e950e61671a1f1"


async def as_async(items):
    for item in items:
        yield item


def unavailable():
    raise RuntimeError("this experiment supports only the CPU shared-memory path")


@contextmanager
def transport(path):
    """Import the exact upstream module with two small CPU-only dependency adapters."""
    with Path(path).open("rb") as handle:
        raw = handle.read(128 * 1024)
    if sha256(raw).hexdigest() != DIGEST:
        raise RuntimeError(f"expected the pinned bucketed_weight_transfer.py from verl {REVISION}")
    cpu = SimpleNamespace(synchronize=torch.cpu.synchronize, empty_cache=lambda: None)
    device = SimpleNamespace(get_device_id=unavailable, get_device_name=unavailable,
                             get_torch_device=lambda: cpu, is_support_ipc=lambda: False)
    adapters = {"verl.utils.distributed.device": device,
                "verl.utils.misc.py_functional": SimpleNamespace(ensure_async_iterator=as_async)}
    if any(key in sys.modules for key in adapters):
        raise RuntimeError("use the isolated capture environment")
    sys.modules.update(adapters)
    try:
        with tempfile.TemporaryDirectory() as directory:
            # Do not load a neighboring .pyc or import from the original path.
            checked = Path(directory) / "bucketed_weight_transfer.py"
            checked.write_bytes(raw)
            spec = importlib.util.spec_from_file_location("pinned_bucket_transfer", checked)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            yield module
    finally:
        for key in adapters:
            del sys.modules[key]


def stream(upstream, buffers, consume):
    """The sender fills a real 1 MiB SHM buffer, then overwrites offset zero."""
    gate, up = buffers["gate"], buffers["up"]
    payload = [("gate", gate), ("pad", torch.zeros((1 << 20) - gate.nbytes, dtype=torch.uint8)),
               ("up", up)]
    calls = []

    def received(group, last):
        names = [key for key, _ in group]
        if names != (["up"] if last else ["gate", "pad"]):
            raise RuntimeError(f"unexpected bucket contents {names}")
        calls.append(names[0])
        consume(*group[0])

    # Both peers run locally, in different threads. The upstream path exchanges
    # Python objects, so the endpoint must never accept an external peer.
    addr = "inproc://weight-sync"
    with zmq.Context() as context:
        context.setsockopt(zmq.RCVTIMEO, 20000)
        context.setsockopt(zmq.SNDTIMEO, 20000)
        context.setsockopt(zmq.LINGER, 0)
        sender = upstream.BucketedWeightSender(addr, bucket_size_mb=1, use_shm=True)
        receiver = upstream.BucketedWeightReceiver(addr, torch.device("cpu"), use_shm=True)
        sender.zmq_context = receiver.zmq_context = context
        with ThreadPoolExecutor(max_workers=1) as pool:
            sent = pool.submit(asyncio.run, sender.async_send_weights(payload))
            receiver.receive_weights(received)
            sent.result(timeout=30)
    if calls != ["gate", "up"]:
        raise RuntimeError("expected two bucket callbacks")
