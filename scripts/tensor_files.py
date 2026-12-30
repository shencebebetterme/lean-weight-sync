"""Bounded read-only safetensors decoding. No torch, pickle or remote paths."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat

from verify import (_object, _invalid_number, array, fields, integer, require)

HEADER_LIMIT = 16 << 20
CHUNK_BYTES = 4 << 20
SCALARS = {"BF16": 2, "F16": 2, "F32": 4}
SIZES = dict(BOOL=1, U8=1, I8=1, F8_E4M3=1, F8_E5M2=1,
             I16=2, U16=2, I32=4, U32=4, I64=8, U64=8, F64=8, **SCALARS)
LAYOUTS = ("split", "gate_up", "up_gate")
PARTS = ("gate", "up")


def parse(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                      parse_constant=_invalid_number, parse_float=_invalid_number)


def relative(root, name):
    require(type(name) is str and 1 <= len(name) <= 1024, "invalid file reference")
    path = root
    for part in name.split("/"):
        require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,254}", part), "unsafe path component")
        path = path / part
        require(not path.is_symlink(), "symlinks are outside the snapshot profile")
    return path


def identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def checked_file(root, ref, used, limit=None):
    fields(ref, "path", "sha256")
    checksum = ref["sha256"]
    require(type(checksum) is str and re.fullmatch("[0-9a-f]{64}", checksum), "invalid SHA-256")
    path = relative(root, ref["path"])
    require(path.is_file(), "expected regular snapshot file")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_size > 0, "expected nonempty file")
        require(limit is None or info.st_size <= limit, "snapshot file exceeds size limit")
        key = identity(info)[:2]
        require(key not in used, "a single file cannot attest two endpoints in one update")
        used.add(key)
        h = sha256()
        for start in range(0, info.st_size, CHUNK_BYTES):
            h.update(read(fd, start, min(info.st_size - start, CHUNK_BYTES)))
        require(h.hexdigest() == ref["sha256"], f"SHA-256 mismatch for {ref['path']}")
        yield fd, info.st_size
        require(identity(os.fstat(fd)) == identity(path.stat()) == identity(info),
                "snapshot changed during scan")
    finally:
        os.close(fd)


def read(fd, offset, size):
    block = os.pread(fd, size, offset)
    require(len(block) == size, "truncated tensor data")
    return block


@dataclass(frozen=True)
class Tensor:
    fd: int
    start: int
    shape: list
    dtype: str
    path: str
    name: str


def decode(fd, size, path, stamp):
    length = int.from_bytes(read(fd, 0, 8), "little")
    base = length + 8
    require(2 <= length <= HEADER_LIMIT and base <= size, "invalid safetensors header length")
    raw = read(fd, 8, length)
    require(raw.startswith(b"{") and raw.rstrip(b" ").endswith(b"}"), "invalid safetensors header")
    header = parse(raw)
    require(type(header) is dict and 1 <= len(header) <= 100_000, "unexpected safetensors header")
    metadata = header.pop("__metadata__", {})
    require(type(metadata) is dict and all(type(v) is str for v in metadata.values()), "invalid metadata")
    if "weight_sync" in metadata:
        saved = fields(parse(metadata["weight_sync"].encode()), "version", "world", "rank")
        integer(saved["version"])
        integer(saved["world"], 1)
        if saved["rank"] is not None:
            integer(saved["rank"])
        require(saved == stamp, f"weight_sync metadata mismatch for {path}")
    spans, tensors = [], {}
    for name, entry in header.items():
        require(1 <= len(name) <= 1024, "invalid tensor name")
        fields(entry, "dtype", "shape", "data_offsets")
        dtype = entry["dtype"]
        require(type(dtype) is str and dtype in SIZES, "unsupported safetensors dtype")
        shape = array(entry["shape"], maximum=16)
        total = SIZES[dtype]
        for n in shape:
            total *= integer(n)
        a, b = (integer(x) for x in array(entry["data_offsets"], 2, 2))
        require(b - a == total and base + b <= size, "shape, byte length or bounds mismatch")
        spans.append((a, b))
        tensors[name] = Tensor(fd, base + a, shape, dtype, path, name)
    prev = 0
    for a, b in sorted(spans):
        require(a == prev, "holes or overlapping tensor entries")
        prev = b
    require(base + prev == size, "trailing or missing bytes")
    return tensors, "weight_sync" in metadata


@contextmanager
def archive(root, spec, stamp, used):
    fields(spec, "layout", "files")
    layout = spec["layout"]
    require(layout in LAYOUTS, "unknown projection layout")
    tensors, stamped = {}, 0
    with ExitStack() as files:
        for ref in array(spec["files"], 1, 128):
            fd, size = files.enter_context(checked_file(root, ref, used))
            shard, tagged = decode(fd, size, ref["path"], stamp)
            require(tensors.keys().isdisjoint(shard), "duplicate tensor across shards")
            tensors.update(shard)
            stamped += tagged
        yield tensors, stamped


@dataclass(frozen=True)
class View:
    tensor: Tensor
    slot: int
    word: int
    words: int

    @property
    def offset(self):
        return self.tensor.start + self.word * SCALARS[self.tensor.dtype]

    def location(self, word):
        return dict(path=self.tensor.path, name=self.tensor.name,
                    byteOffset=self.offset + word * SCALARS[self.tensor.dtype])


def view(tensors, layout, layer, part, rows, first, count):
    """Select a contiguous interval, counting offsets in physical tensor words."""
    i, d, dtype = layer["id"], layer["width"], layer["dtype"]
    prefix = f"model.layers.{i}.mlp."
    gate, up, fused = (prefix + role + "_proj.weight" for role in ("gate", "up", "gate_up"))
    if layout == "split":
        require(fused not in tensors, "ambiguous split/fused tensor names")
        slot = PARTS.index(part)
        name, n, base = (gate, up)[slot], rows, 0
    else:
        require(gate not in tensors and up not in tensors, "ambiguous fused/split tensor names")
        slot = 0
        name, n = fused, 2 * rows
        base = 0 if layout.startswith(part + "_") else rows
    require(name in tensors, f"missing {name}")
    tensor = tensors[name]
    require(tensor.dtype == dtype and tensor.shape == [n, d], f"wrong shape or dtype for {name}")
    require(0 <= first < first + count <= rows, "invalid TP row range")
    return View(tensor, slot, (base + first) * d, count * d)


def inspect_pair(a, b, aggregate):
    """Hash both complete regions and compare every byte, even after the first failure."""
    require(a.words == b.words and a.tensor.dtype == b.tensor.dtype, "incompatible tensor views")
    width = SCALARS[a.tensor.dtype]
    total = a.words * width
    left, right = sha256(), sha256()
    matched, first = a.words, None
    for start in range(0, total, CHUNK_BYTES):
        length = min(total - start, CHUNK_BYTES)
        x = read(a.tensor.fd, a.offset + start, length)
        y = read(b.tensor.fd, b.offset + start, length)
        left.update(x)
        right.update(y)
        aggregate[0].update(x)
        aggregate[1].update(y)
        if x != y and first is None:
            j = next(i for i, (a0, b0) in enumerate(zip(x, y)) if a0 != b0)
            pos = j - j % width
            matched = (start + pos) // width
            first = [int.from_bytes(z[pos:pos+width], "little") for z in (x, y)]
    return dict(source=[a.slot, a.word], target=[b.slot, b.word], words=a.words, matched=matched,
                sourceDigest=left.hexdigest(), targetDigest=right.hexdigest(), first=first)
