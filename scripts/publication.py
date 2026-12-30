"""Map release manifests to physical safetensors regions and optional measured probes."""
from __future__ import annotations

from hashlib import sha256
import struct

from tensor_files import (PARTS, SCALARS, archive, checked_file, inspect_pair, parse, read, view)
from verify import MAX_INPUT, array, fields, integer, require


def validate(doc):
    fields(doc, "format", "world", "numTokens", "layers", "releases", "probes")
    require(doc["format"] == "weight-sync-release-v1", "unexpected release format")
    world = integer(doc["world"], 1, 128)
    integer(doc["numTokens"])
    ids = set()
    for layer in array(doc["layers"], 1, 256):
        fields(layer, "id", "width", "intermediate", "dtype")
        i = integer(layer["id"])
        require(i not in ids, "duplicate layer")
        ids.add(i)
        integer(layer["width"], 1, 2**31-1)
        m = integer(layer["intermediate"], 1, 2**31-1)
        require(m % world == 0, "intermediate size must divide evenly across the TP group")
        require(type(layer["dtype"]) is str and layer["dtype"] in SCALARS, "expected BF16, F16 or F32")
    for frame in array(doc["releases"], 1, 64):
        fields(frame, "version", "start", "stop", "label", "trainer", "workers")
        for k in ("version", "start", "stop", "label"):
            integer(frame[k])
        for w in array(frame["workers"], maximum=128):
            fields(w, "rank", "ack", "weights")
            integer(w["rank"], 0, world - 1)
            integer(w["ack"])
    require(sum(len(f["workers"]) for f in doc["releases"]) * len(ids) <= 8192,
            "at most 8192 rank/layer pairs per replay")


def probes(root, doc):
    ref = doc["probes"]
    if ref is None:
        return None, None
    with checked_file(root, ref, set(), MAX_INPUT) as (fd, size):
        obs = fields(parse(read(fd, 0, size)), "format", "layer", "frames")
    require(obs["format"] == "weight-sync-probes-v1", "unexpected probe format")
    i = integer(obs["layer"])
    layer = next((l for l in doc["layers"] if l["id"] == i), None)
    require(layer is not None and layer["dtype"] == "BF16", "probes require a selected BF16 layer")
    shape = dict(world=doc["world"], blockRows=layer["intermediate"] // doc["world"], width=layer["width"])
    count = len(doc["releases"])
    require(count <= 32 and shape["world"] <= 16 and shape["blockRows"] <= 64 and shape["width"] <= 128
            and count * layer["width"] * layer["intermediate"] <= 2048, "probe layer exceeds replay budget")
    array(obs["frames"], count, count)
    for f, r in zip(obs["frames"], doc["releases"], strict=True):
        fields(f, "version", "inputs", "probe", "workers")
        require(integer(f["version"]) == r["version"], "probe version mismatch")
        require(r["trainer"]["layout"] == "split", "probe trainer must be split")
        array(f["workers"], len(r["workers"]), len(r["workers"]))
        for measured, w in zip(f["workers"], r["workers"], strict=True):
            fields(measured, "rank", "writes", "served", "holdout")
            require(integer(measured["rank"]) == w["rank"], "probe rank mismatch")
            require(w["weights"]["layout"] == "gate_up", "probe worker must be physically gate_up")
    return obs, dict(format="weight-sync-v1", shape=shape, numTokens=doc["numTokens"], frames=[])


def rows(x, width):
    """Small BF16 layer only. Read all rows from the actual physical interval."""
    data = read(x.tensor.fd, x.offset, x.words * 2)
    return [list(r) for r in struct.iter_unpack(f"<{width}H", data)]


def layer_digest(layer, gate, up):
    """Canonical full matrix identities independent of rank count and fusion order."""
    tag = b"weight-sync-layer-v1\0" + layer["dtype"].encode("ascii") + b"\0"
    shape = struct.pack("<QQ", layer["intermediate"], layer["width"])
    return sha256(tag + shape + bytes.fromhex(gate) + bytes.fromhex(up)).hexdigest()


def commitment(update, idx, layer, aggregates):
    rows = []
    for w in update["workers"]:
        e = w["pairs"][idx]
        rows.append(dict(rank=w["rank"], layout=w["layout"], gateSha256=e["gate"]["targetDigest"],
                         upSha256=e["up"]["targetDigest"]))
    g, u = (aggregates[p][0].hexdigest() for p in PARTS)
    x, y = (aggregates[p][1].hexdigest() for p in PARTS)
    return dict(version=update["version"], layer=layer["id"], dtype=layer["dtype"], width=layer["width"],
                intermediate=layer["intermediate"], words=2 * layer["width"] * layer["intermediate"],
                gateSha256=g, upSha256=u, digest=layer_digest(layer, g, u),
                workerDigest=layer_digest(layer, x, y), shards=rows)


def compare_layer(trainer, worker, a, b, layer, rank, world, version, stats, aggregate):
    height = layer["intermediate"]
    block = height // world
    parts = {}
    for part in PARTS:
        src = view(trainer, a, layer, part, height, rank * block, block)
        dst = view(worker, b, layer, part, block, 0, block)
        scan = parts[part] = inspect_pair(src, dst, aggregate[part])
        stats["comparedWords"] += scan["words"]
        stats["comparedBytes"] += scan["words"] * SCALARS[layer["dtype"]]
        if scan["first"] is not None:
            stats["differentRegions"] += 1
            if stats["first"] is None:
                n, width = scan["matched"], layer["width"]
                wanted, found = scan["first"]
                stats["first"] = dict(version=version, layer=layer["id"], rank=rank, part=part,
                                      sourceRow=rank*block + n//width, column=n % width,
                                      trainerRow=(src.word+n)//width, workerRow=(dst.word+n)//width,
                                      wanted=wanted, found=found, trainer=src.location(n), worker=dst.location(n))
    return dict(layer=layer["id"], **parts)


def materialize(images, tensors, layout, layers, version, rank, group):
    for layer in layers:
        height = layer["intermediate"] // group
        for part in PARTS if layout == "split" else ("gate",):
            item = view(tensors, layout, layer, part, height, 0, height)
            tensor = item.tensor
            size = SCALARS[tensor.dtype]
            n = tensor.shape[0] * tensor.shape[1]
            raw = read(tensor.fd, tensor.start, n * size)
            words = list(struct.unpack(f"<{n}" + ("H" if size == 2 else "I"), raw))
            images.append((version, rank, layer["id"], item.slot, words))


def scan_release(doc, root, images=None):
    validate(doc)
    if images is not None:
        count = sum(2 * l["width"] * l["intermediate"] for l in doc["layers"])
        require(count * len(doc["releases"]) <= 4096, "inline mode supports 4096 trainer words")
        require(len({u["version"] for u in doc["releases"]}) == len(doc["releases"]) and
                all(len({w["rank"] for w in u["workers"]}) == len(u["workers"]) for u in doc["releases"]),
                "inline mode requires unique versions and ranks")
    obs, trace = probes(root, doc)
    world = doc["world"]
    stats = dict(probeLayer=obs["layer"] if obs is not None else None, schedule=True, ranks=True, acknowledged=True, comparedWords=0,
                 comparedBytes=0, differentRegions=0, first=None, files=0, stamped=0,
                 versions=[], rankIssues=[], staleAcks=[], coverage=[])
    start = lower = 0
    results = []
    for idx, frame in enumerate(doc["releases"]):
        used = set()
        aggregates = [{p: (sha256(), sha256()) for p in PARTS} for _ in doc["layers"]]
        v, a = frame["version"], frame["trainer"]
        stats["versions"].append(v)
        stats["schedule"] &= (frame["start"] == start < frame["stop"] and lower <= v == frame["label"])
        start, lower = frame["stop"], v + 1
        ranks = [w["rank"] for w in frame["workers"]]
        if ranks != list(range(world)):
            stats["ranks"] = False
            stats["rankIssues"].append(dict(version=v, observed=ranks,
                                            missing=sorted(set(range(world)) - set(ranks))))
        requests = {k: frame[k] for k in ("version", "start", "stop", "label")}
        update = dict(requests, trainer=a["layout"], workers=[])
        stamp = dict(version=v, world=world, rank=None)
        with archive(root, a, stamp, used) as (source, tagged):
            stats["stamped"] += tagged
            if images is not None:
                materialize(images, source, a["layout"], doc["layers"], v, None, 1)
            for layer in doc["layers"]:
                # An absent receiver never hides a missing trainer tensor.
                m = layer["intermediate"]
                for part in PARTS:
                    view(source, a["layout"], layer, part, m, 0, m)
                if obs is not None and layer["id"] == obs["layer"]:
                    f = obs["frames"][idx]
                    raw = dict(requests, inputs=f["inputs"], probe=f["probe"])
                    for part in PARTS:
                        raw[part] = rows(view(source, "split", layer, part, m, 0, m), layer["width"])
                    raw["workers"] = []
                    trace["frames"].append(raw)
            for j, w in enumerate(frame["workers"]):
                r, ack, b = w["rank"], w["ack"], w["weights"]
                if ack != v:
                    stats["acknowledged"] = False
                    stats["staleAcks"].append(dict(version=v, rank=r, ack=ack))
                stamp = dict(version=ack, world=world, rank=r)
                with archive(root, b, stamp, used) as (target, tagged):
                    stats["stamped"] += tagged
                    if images is not None:
                        materialize(images, target, b["layout"], doc["layers"], v, r, world)
                    pairs = []
                    for k, layer in enumerate(doc["layers"]):
                        pairs.append(compare_layer(source, target, a["layout"], b["layout"], layer, r,
                                                   world, v, stats, aggregates[k]))
                        if obs is not None and layer["id"] == obs["layer"]:
                            m = layer["intermediate"] // world
                            observed = obs["frames"][idx]["workers"][j]
                            fused = []
                            for p in PARTS:
                                fused += rows(view(target, "gate_up", layer, p, m, 0, m), layer["width"])
                            raw["workers"].append(dict(rank=r, ack=ack, writes=observed["writes"],
                                                       fused=fused, served=observed["served"],
                                                       holdout=observed["holdout"]))
                    update["workers"].append(dict(rank=r, ack=ack, layout=b["layout"], pairs=pairs))
            results.append(update)
            if ranks == list(range(world)):
                stats["coverage"].extend(commitment(update, k, l, aggregates[k])
                                         for k, l in enumerate(doc["layers"]))
        stats["files"] += len(used)
    stats["schedule"] &= start == doc["numTokens"]
    stats["memoryAccepted"] = (stats["schedule"] and stats["ranks"] and stats["acknowledged"]
                               and not stats["differentRegions"])
    return stats, results, trace
