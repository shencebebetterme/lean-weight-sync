# Accept a tensor-parallel weight release

[中文说明](release.zh-CN.md) · [Project overview](../README.md) · [Example inventory](inventory.json)

Use two observations made while the same update is frozen. Read the trainer's gate and up matrices before transfer. On **every** rank, wait for the load to finish, synchronize any asynchronous device work and snapshot the **resident parameter**. Keep serving paused until the last snapshot has closed. This procedure assumes dense, contiguous row ownership within one tensor-parallel group. Each rank owns a block in both halves.

The CLI reads local safetensors with the Python 3.10+ standard library on Linux. Verification needs [Lean](../lean-toolchain). PyTorch and vLLM are only needed for the corresponding captures. All commands start at the repository root.

## Try the complete workflow

```sh
lake --wfail build
d=$(mktemp -d)
cp -R examples/release "$d/raw"
python3 -S scripts/pin_release.py docs/inventory.json "$d/raw/manifest.json"
cmp examples/release/good.json "$d/raw/manifest.json"

# For this exercise use the copy retained in the repository as the expected manifest.
pin=$(sha256sum examples/release/good.json | cut -d' ' -f1)
python3 -S scripts/accept.py "$d/raw/manifest.json" --expect-sha256 "$pin" --inline --write "$d/proof"
python3 -S scripts/accept.py "$d/raw/manifest.json" --expect-sha256 "$pin" --inline --verify "$d/proof"
python3 -S scripts/verify.py "$d/proof/weights.json" --verify "$d/proof/Replay.lean"
cmp examples/good.json "$d/proof/weights.json"
python3 -S scripts/accept.py "$d/raw/split.json"
python3 -S scripts/accept.py "$d/raw/bad.json" --inline --write "$d/failed"   # exit 1
```

Run the command directly and check its exit status. Both verdicts print a JSON report. Use `--write` with a new directory to keep the report and proofs. To recheck them, use the **same** options with `--verify`. Both the input tree and proof directory can move. Reverification rereads the raw files, regenerates all expected bytes and compiles only local regenerated Lean. No submitted code runs.

| Exit | Meaning | Operational response |
| --- | --- | --- |
| 0 | `verified=true` and `accepted=true` | Permit the declared update if the inventory and deployment are trusted |
| 1 | A kernel-checked negative result | Hold the release. Inspect `first`, `schedule`, `rankIssues`, `staleAcks` and `probeAccepted` |
| 2 | Unusable evidence, including truncated files, wrong hashes, contradictions, malformed inputs, proof mismatch or verifier failure | Hold the release and collect coherent evidence |

A missing rank in an otherwise well-formed release with `probes: null` gives 1. A missing **file** or inconsistent probe list gives 2. A changed byte under an old file pin gives 2. If a real worker loaded a different value and its snapshot was correctly pinned, the resulting disagreement gives 1.

## Use your own files

1. Decide independently which model revision, layers, version sequence, TP group and rollout windows must be covered. Enforce that policy when approving the inventory. A manifest covering just one layer can legitimately pass for that layer.
2. Capture the trainer and workers to an immutable, private directory. For a local HF checkpoint, copy the required shard files and index there. Use regular files. For workers, copy the actual parameters after installation. Do not reconstruct receiver snapshots by slicing the trainer.
3. Edit [inventory.json](inventory.json). Replace the layer list, releases and filenames. Normally set `"probes": null`. The optional probe profile requires the measurements described below.
4. Run `python3 -S scripts/pin_release.py INVENTORY.json ROOT/manifest.json`. Paths are relative to **ROOT**, the output directory. The result replaces each file path with `{"path": "...", "sha256": "..."}`. Preserve the complete manifest digest independently, e.g. in a trusted release controller alongside the model identifier, run ID and verifier revision. Pinning evidence is an acquisition step. Do not silently repin files during verification.
5. Run `python3 -S scripts/accept.py ROOT/manifest.json --expect-sha256 EXPECTED --write NEW_PROOF_DIR`. Omit `--inline` on large releases. Archive the whole input tree and proof together, retaining the independent pin elsewhere.

An endpoint in the inventory can use an HF index. The binder reads its `weight_map` and selects the distinct shard basenames for the required names. The proof input binds the resolved **files**. Archive the original index separately if index provenance matters.

```json
{"layout":"split","index":"v42/model.safetensors.index.json"}
```

Alternatively name all relevant shards explicitly. The files may also contain unselected tensors. Every selected name must occur exactly once at each endpoint.

```json
{"layout":"gate_up","files":["v42/tp0-0.safetensors","v42/tp0-1.safetensors"]}
```

### Export from a trusted PyTorch process

Install PyTorch and safetensors in the process environments. Put this repository's `scripts` directory on the capture process's module search path. [export_weights.py](../scripts/export_weights.py) detaches and copies tensors to contiguous CPU storage without changing dtype, swapping rows or undoing packing. `snapshot_layers` writes one new file per layer and returns a pinned JSON fragment. The following snippets belong at the two observation points in your code. Keep each model frozen for the entire iteration.

```python
from pathlib import Path
from export_weights import snapshot_layers

# Trainer process, after the optimizer step, before transfer.
root = Path("/private/run-512")
selected = [0, 1]
trainer = snapshot_layers(
    root,
    ((i, (model.model.layers[i].mlp.gate_proj.weight,
          model.model.layers[i].mlp.up_proj.weight)) for i in selected),
    version=42, world=2,
)
```

```python
# Each rollout process, after loading and device synchronization.
# layers is the worker's own layer sequence. tp_rank is the local TP rank.
from pathlib import Path
from export_weights import snapshot_layers

worker = snapshot_layers(
    Path("/private/run-512"),
    ((i, layers[i].mlp.gate_up_proj.weight) for i in [0, 1]),
    version=received_version, world=2, rank=tp_rank, layout="gate_up",
)
```

Gather the worker fragments in TP rank order. Put `trainer` and the gathered `workers` directly into the release object in a **pinned** manifest. Skip `pin_release.py` for these already pinned fragments. For one file with several layers use `save_projection(path, {0: tensor0, 1: tensor1}, version=42, world=2, rank=0, layout="gate_up")` and then `weights(root, "gate_up", path)`. For a split endpoint pass `(gate, up)` per layer. Use a real readback path exposing the documented row order. If the runtime has replaced a parameter with a packed kernel handle or has quantized it, this profile cannot attest that handle.

For each helper-generated file, `__metadata__.weight_sync` is a JSON string with exactly `version`, `world` and `rank`. A trainer's rank is `null`. A worker's version must match its `ack`. Plain HF shards can omit this tag. `stamped` counts files whose tags were checked. The tags are claims by the capturing process.

## Format and interpretation

The pinned manifest uses `format = "weight-sync-release-v1"`. [good.json](../examples/release/good.json) and [split.json](../examples/release/split.json) are complete examples.

* `world` is the number of ranks and `numTokens` is the number of rollout positions in this trace. Each entry in `layers` has a distinct nonnegative `id`, positive `width` and `intermediate`, and `dtype` in `BF16`, `F16` or `F32`. `intermediate` must be a multiple of `world`. All layers in the manifest are required at every release.
* Each element of `releases` contains `version`, `start`, `stop`, `label`, `trainer` and `workers`. Versions increase strictly. Half-open positions `[start, stop)` partition `[0, numTokens)` without empty windows. Each worker has `rank`, `ack` and `weights`. Require exactly ranks `0..world-1` in order. All acknowledgments and the window label must equal the published version.
* The trainer and every worker independently choose one layout for their selected layers. For a layer of width `D`, use `H=intermediate` for the trainer and `H=intermediate/world` for a worker. All names start with `model.layers.{id}.mlp.`. Use dense row-major little-endian bit patterns. No tolerance or floating-point conversion is applied.

| Layout | Required suffixes | Shape and order |
| --- | --- | --- |
| `split` | `gate_proj.weight`, `up_proj.weight` | Two `[H,D]` tensors |
| `gate_up` | `gate_up_proj.weight` | `[2H,D]`, gate first |
| `up_gate` | `gate_up_proj.weight` | `[2H,D]`, up first |

* `probes` is `null` or one pinned [copy and forward log](../examples/release/probes-good.json). The latter selects a small BF16 layer with split trainer and gate-first workers. Each frame records `version`, basis column indices `inputs`, held-out column `probe` and, per worker, `rank`, `writes`, `served` and `holdout`. The independently measured copy descriptors use row units. The recorder reads the trainer and fused matrices from the files instead of accepting duplicate arrays in the log. This path adds `weights.json` and `Replay.lean` in the original `weight-sync-v1` format. Acceptance requires both proofs.
* Numbers are nonnegative integers up to `2^63-1`. No extra manifest keys or duplicate JSON keys are accepted. Manifest and probe files are each limited to 4 MiB. Up to 128 ranks, 256 layers, 64 releases and 8192 worker/layer pairs over the trace. At most 128 files per endpoint and 16 MiB per safetensors header or HF index. Names in paths consist of letters, digits, underscore, dot and hyphen, starting with a letter, digit or underscore in each component. No absolute paths, symlinks or file reuse between endpoints in an update. The reader checks offsets, byte counts, shapes, supported dtypes and full file coverage including unselected tensors. See [tensor_files.py](../scripts/tensor_files.py) for accepted header types.
* `--inline` accepts at most 4096 selected trainer words over the full trace and needs unique version and worker keys. Probes have additional [size limits](../scripts/publication.py) and the [original recording limits](../scripts/model.py). Kernel replays use a 16 MiB source limit and a timeout. Split large inventories into independently approved groups if required, and check all required groups before release.

## Read the report and proof

`comparedWords` and `comparedBytes` count one logical copy of the compared regions. `differentRegions` counts disagreeing rank/layer/half intervals. `first` is the first wrong word in release, rank, layer, gate-then-up and row-major order. It gives the global logical `sourceRow`, `column`, physical `trainerRow` and `workerRow`, unsigned `wanted` and `found`, plus both filenames, tensor names and absolute file `byteOffset` values. Coordinates start at zero. If the rank list is incomplete there is no aggregate for that release.

For a **passing** release, `coverage` is ordered by version, then by the manifest's layer order. Each entry binds `version`, `layer`, `dtype`, `width`, `intermediate` and `words`. `gateSha256` and `upSha256` hash the trainer's respective complete logical matrices. Each entry of `shards` contains the worker's rank, layout and hashes of its two local matrices. The scanner separately accumulates whole worker matrices by increasing rank. Both aggregate digests use this Python formula, with each argument the lowercase hex digest of a whole role. Never substitute the hash of a list of shard hashes.

```python
from hashlib import sha256
from struct import pack

def identity(dtype, intermediate, width, gate_hex, up_hex):
    return sha256(b"weight-sync-layer-v1\0" + dtype.encode("ascii") + b"\0"
                  + pack("<QQ", intermediate, width)
                  + bytes.fromhex(gate_hex) + bytes.fromhex(up_hex)).hexdigest()
```

`digest` uses trainer bytes and `workerDigest` uses worker bytes. The identity is invariant under fusion and TP count. Join on model/run context, version, layer and identity together. Identical weights can recur under distinct versions. In Lean all SHA-256 fields are natural numbers obtained from the hex strings in printed order. SHA-256 calculation and file binding remain external.

[Release.lean](../WeightSync/Release.lean) proves the Boolean checker equivalent to `Valid`. Every position has a unique versioned window and every logical gate/up word has a unique TP owner. `covered` proves where that word must occur in both physical layouts. `no_alias` separates their slots and offsets. The generated `Publication.bound` proves exact coverage keys and paired identities. `Publication.memory` refutes invalid releases when the evidence fails.

* **Streaming.** The reader pins each complete file and then scans the selected regions in blocks of at most 4 MiB per side, even after detecting a difference. It compares actual bytes and reports the equal prefix and first differing word per region. Kernel-checked geometry plus the `Observed` hypothesis on this external reader yield `reconstruct`. Equality of hashes alone never establishes word equality. File I/O is streamed. Metadata and Lean memory still grow with the number of layers, ranks and releases.
* **Inline.** [Materialized.lean](../WeightSync/Materialized.lean) checks those prefixes against all selected physical arrays in the generated proof. `Publication.present` proves each requested word exists at both addresses with the same value. `unequal_words` proves concrete discrepancies. With probes, `same_tensors` checks the full trainer and receiver arrays against the compact recording. Decoding files to literals and authenticating the measurement still require trust.

## Reproduce the measurements

Use the [CPU environment](../README.md#recapture-locally). The second capture uses about 214 MiB of temporary files. It initializes a Qwen3MLP with BF16 parameters of shape `[9728,2560]` and builds four local TP views. It downloads no weights.

```sh
d=$(mktemp -d)
.venv/bin/python scripts/capture_release.py "$d/live"
diff -r examples/release "$d/live"
.venv/bin/python scripts/capture_scale.py "$d/scale"
python3 -S tests/test_scale.py "$d/scale"
python3 -S scripts/accept.py "$d/scale/bad.json"   # exit 1
```

| Case | Measurements and intervention | Expected result |
| --- | --- | --- |
| `good` | Two local Gloo processes, real SGD on Transformers LlamaMLP, vLLM load, post-barrier readback, copy and forward hooks | Both v7 and v8, 128 BF16 words |
| `bad` | Replace rank 1's v8 up staging buffer with its v7 contents after broadcast | v8, layer 0, up [4,1], 15944 expected, 16072 resident |
| `split` | Sharded F16 `save_pretrained` of a two-layer Llama, local split and reversed fused receiver slices | 2048 words across two layers |
| `scale` | Local TP4 gate-first slices. Flip one bit of the final word on rank 3 under the same version | 49,807,360 words / 95 MiB, fault at up [9727,2559], physical row 4863 |

Only the first two rows run the vLLM receiver. In those runs `ack` echoes the broadcast and `label` comes from rank 0. The resident parameter and hooks are separate observations. The recorder reopens each tensor file with safetensors and checks it against the trainer's pre-transfer tensor or the forward hook's resident readback. The compact recorder uses synthetic positions. The slice-only cases use a single declared test window. These checks cover selected gate and up projections. They leave the down projection, other parameters, scheduler behavior, NCCL/CUDA execution, numerical equivalence of full inference and training quality outside the proof.

Keep the snapshots, logs and proof directory private. Inline proofs and compact recordings contain raw weights. Streaming reports can include sensitive hashes, paths and individual values. Use an immutable snapshot directory owned by the capture service. Local file checks cannot guard against a hostile host, fabricated clocks, omitted updates or a process changing the active weights after collection.
