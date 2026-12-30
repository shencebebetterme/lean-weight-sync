"""Observe reuse of one staging allocation across vLLM's deferred loader."""
import json

from capture import (DTYPE, HEIGHT, WIDTH, WORLD, TorchDispatchMode, apply, dist, distribute,
                     need, receiver, storage, torch, trainer, update, words)

from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload, initialize_layerwise_reload, record_metadata_for_reloading,
)

BLOCK = HEIGHT // WORLD


class Events(TorchDispatchMode):
    """Record offers and real CPU writes. Skip meta-device shape probes."""

    def __init__(self):
        super().__init__()
        self.slots = {}
        self.ticks = iter(range(4))
        self.observed = {}
        self.writes = []
        self.halves = {}
        self.destination = None

    def offer(self, part, view):
        address = storage(view)
        self.observed[part] = dict(slot=self.slots.setdefault(address, len(self.slots)),
                                   offer=next(self.ticks))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func != torch.ops.aten.copy_.default:
            return result
        dst, src = args[:2]
        if dst.is_meta or storage(src) not in self.slots:
            return result
        need(dst.shape == src.shape == (BLOCK, WIDTH), "unexpected chunk")
        for x in (src, dst):
            need(x.dtype == DTYPE and x.is_contiguous() and x.storage_offset() % WIDTH == 0,
                 "expected dense BF16 rows")
        if self.destination is None:
            self.destination = storage(dst)
        need(storage(dst) == self.destination, "multiple merged tensors")
        row = dst.storage_offset() // WIDTH
        part = {0: "gate", BLOCK: "up"}[row]
        event = self.observed[part]
        need(self.slots[storage(src)] == event["slot"], "unexpected staging source")
        need(part not in self.halves, "repeated copy")
        self.halves[part] = words(dst)
        event["consume"] = next(self.ticks)
        self.writes.append(dict(part=part, src=src.storage_offset() // WIDTH, dst=row, count=BLOCK))
        return result


@torch.no_grad()
def handoff(model, buffers, mode, upstream):
    layer = model.mlp.gate_up_proj
    lazy = mode != "direct"
    if lazy:
        initialize_layerwise_reload(layer)
    events = Events()

    def submit(part, stage):
        view = stage.clone() if mode == "cloned" and part == "gate" else stage
        need(torch.equal(view, buffers[part]), "wrong input at loader entry")
        events.offer(part, view)
        with events:
            loaded = model.load_weights([("mlp." + part + "_proj.weight", view)])
        need(loaded == {"mlp.gate_up_proj.weight"}, "loader did not report the expected parameter")
    if upstream is None:
        staging = torch.empty_like(buffers["gate"])
        for part in ("gate", "up"):
            staging.copy_(buffers[part])
            submit(part, staging.view_as(buffers[part]))
    else:
        from verl_cpu import stream
        stream(upstream, buffers, submit)
    if lazy:
        # This isolated linear layer has no attention block needing a ModelConfig.
        finalize_layerwise_reload(layer, None)
    else:
        layer.quant_method.process_weights_after_loading(layer)
    need(len(events.writes) == 2, "missing gate/up materialization")
    # Every column is independently probed after the CPU kernel is prepared.
    output = words(layer(torch.eye(WIDTH, dtype=DTYPE))[0])
    return dict(rank=dist.get_rank(), writes=events.writes,
                fused=events.halves["gate"] + events.halves["up"],
                served=output[:-1], holdout=output[-1]), dict(rank=dist.get_rank(), **events.observed)


def capture_deferred(rank, out, upstream=None):
    for mode in ("direct", "deferred", "cloned", "equal"):
        model = receiver()
        layer = model.mlp.gate_up_proj
        if rank == 0:
            actor, opt = trainer()
        old = update(actor, opt) if rank == 0 else None
        _, initial = distribute(rank, 7, old)
        record_metadata_for_reloading(layer)
        apply(model, initial, reverse=False)
        if mode != "direct":
            layer.quant_method.process_weights_after_loading(layer)
        current = update(actor, opt) if rank == 0 else None
        if rank == 0 and mode == "equal":
            # Tie the sent values to hide the lifetime hazard from content checks.
            current["up"] = current["gate"].clone()
        ack, buffers = distribute(rank, 8, current)
        worker, timing = handoff(model, buffers, mode, upstream)
        worker["ack"] = ack
        ranks = [None] * WORLD
        dist.all_gather_object(ranks, (worker, timing))
        if rank == 0:
            f = dict(version=8, start=0, stop=WIDTH-1, label=ack, inputs=list(range(WIDTH-1)),
                     probe=WIDTH-1, gate=words(current["gate"]), up=words(current["up"]),
                     workers=[w for w, _ in ranks])
            data = dict(format="weight-sync-buckets-v1", events=[q for _, q in ranks],
                        trace=dict(format="weight-sync-v1",
                                   shape=dict(world=WORLD, blockRows=BLOCK, width=WIDTH),
                                   numTokens=WIDTH-1, frames=[f]))
            (out / f"{mode}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
