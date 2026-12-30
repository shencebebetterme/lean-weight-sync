"""Bind a trusted release inventory to immutable local files before acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_weights import file_ref
from publication import validate
from tensor_files import LAYOUTS, parse, relative
from verify import MAX_INPUT, _read, array, fields, require


def local(root, name):
    path = relative(root, name)
    require(path.is_file(), "expected regular file")
    return path


def resolve(root, spec, layers):
    """Select the named shards from an HF index without importing the checkpoint."""
    require(type(spec) is dict and spec.get("layout") in LAYOUTS, "expected a supported layout")
    layout = spec["layout"]
    if "index" in spec:
        fields(spec, "layout", "index")
        index = local(root, spec["index"])
        data = parse(_read(index, 16 << 20))
        require(type(data) is dict and type(data.get("weight_map")) is dict, "missing HF weight_map")
        names = set()
        for layer in layers:
            for part in (("gate", "up") if layout == "split" else ("gate_up",)):
                key = f"model.layers.{layer['id']}.mlp.{part}_proj.weight"
                filename = data["weight_map"].get(key)
                require(type(filename) is str and filename and "/" not in filename, f"missing or unsafe shard for {key}")
                names.add((index.parent / filename).relative_to(root).as_posix())
        files = sorted(names)
    else:
        fields(spec, "layout", "files")
        files = spec["files"]
    refs = []
    for name in array(files, 1, 128):
        require(type(name) is str and name.endswith(".safetensors"), "expected an unpinned .safetensors path")
        refs.append(file_ref(root, local(root, name)))
    return dict(layout=layout, files=refs)


def bind(root, doc):
    validate(doc)
    for update in doc["releases"]:
        update["trainer"] = resolve(root, update["trainer"], doc["layers"])
        for worker in update["workers"]:
            worker["weights"] = resolve(root, worker["weights"], doc["layers"])
    if doc["probes"] is not None:
        doc["probes"] = file_ref(root, local(root, doc["probes"]))
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path, help="new manifest; paths are relative to this file")
    args = parser.parse_args()
    try:
        doc = bind(args.output.resolve().parent, parse(_read(args.inventory, MAX_INPUT)))
        data = (json.dumps(doc, indent=2) + "\n").encode()
        require(len(data) <= MAX_INPUT, "bound manifest exceeds 4 MiB")
        with args.output.open("xb") as target:
            target.write(data)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
