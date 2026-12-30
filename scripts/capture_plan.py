"""Run verl's actual whole-tensor FP32 packing over a Qwen3-4B meta model."""
from __future__ import annotations

import argparse
import asyncio
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1")

import torch
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from verl_cpu import transport

QWEN3_CONFIG = "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a"


def record(module, weights, mib):
    class MetadataSender(module.BucketedWeightSender):
        # Keep the sender loop, dtype, storage size, alignment, boundaries
        # and metadata. Substitute meta allocation and a recording sink.
        def _init_socket(self):
            pass

        def _init_buffer(self):
            self.buffer = torch.empty(self.bucket_size, device="meta", dtype=torch.uint8)
            self.records = []
            self.counts = []

        def _request(self, message, *, is_last=False):
            i = len(self.counts)
            meta = message["bucket_meta"]
            for name, x in meta.items():
                if x["dtype"] != torch.float32 or x["handle"] is not None:
                    raise RuntimeError("not a dense FP32 bucket")
                self.records.append([name, x["shape"].numel() * 4, i, x["offset"]])
            self.counts.append(len(meta))

    sender = MetadataSender("inproc://metadata", bucket_size_mb=mib, use_shm=True)
    asyncio.run(sender.async_send_weights(weights))
    print(f"{mib} MiB, tensors per bucket: {sender.counts}")
    return dict(format="weight-sync-plan-v1", bucketBytes=sender.bucket_size, tensors=sender.records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verl", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    for name, version in (("torch", "2.11.0+cpu"), ("transformers", "4.57.3")):
        if importlib.metadata.version(name) != version:
            parser.error(f"expected {name}=={version}")
    raw = args.config.read_bytes()
    if sha256(raw).hexdigest() != QWEN3_CONFIG:
        parser.error("unexpected Qwen3-4B config")
    config = Qwen3Config.from_dict(json.loads(raw))
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config)
    weights = list(model.state_dict().items())
    args.output.mkdir()
    with transport(args.verl) as module:
        for mib in (2020, 2021, 2048, 4096):
            plan = record(module, weights, mib)
            (args.output / f"qwen3-4b-{mib}.json").write_text(
                json.dumps(plan, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
