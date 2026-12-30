# Lean Weight Sync

Check a policy update from the trainer through a tensor-parallel rollout worker, then test whether a reused transfer buffer can silently change a deferred load.

[中文说明](README.zh-CN.md) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory) · [Project index](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-weight-sync)

> **Both ranks returned version 8. All 80 BF16 projection words for the five synthetic inputs matched. One word of the resident up projection still came from version 7.**

The repository includes a two-process Transformers → Gloo → vLLM CPU replay, a deferred-loading experiment with an optional real verl sender and receiver, and a Qwen3-4B packing check that needs no checkpoint. Each has an independent Lean specification.

## Replay offline

Use [Lean 4.35.0](lean-toolchain) and the Python 3.10+ standard library. All paths below start at the repository root.

```sh
lake build
d=$(mktemp -d)
python3 -S scripts/verify.py examples/good.json --write "$d/Good.lean"
python3 -S scripts/verify.py examples/good.json --verify "$d/Good.lean"
python3 -S scripts/verify.py examples/bad.json                 # expected exit 1
python3 -S scripts/verify.py examples/buckets/equal.json       # expected exit 1
python3 -S scripts/verify.py plans/qwen3-4b-2048.json           # expected exit 1
python3 -S scripts/closest.py --write "$d/Closest.lean"
```

Exit 0 means Lean verified acceptance. Exit 1 means Lean verified a counterexample. Exit 2 covers malformed or unsupported data, proof mismatch, file errors and replay failure. A negative certificate can also be saved with `--write`. Use a fresh output path. `--verify` compares exact bytes, including an input SHA-256, and runs only locally regenerated source. Even JSON whitespace changes invalidate the old binding. `verified` describes successful kernel replay. Check `accepted` for the release decision.

## Accept a checkpoint and live TP snapshots

[Bring your own safetensors files](docs/release.md) from HF shards or PyTorch workers. The verifier compares every selected gate/up byte across split or fused BF16, FP16 and FP32 layouts. It returns the first wrong word with global and physical coordinates and file offsets. The default proof checks scan coverage. For small captures, `--inline` also proves equality of the actual words or identifies the unequal pair in the supplied arrays.

```sh
lake build
d=$(mktemp -d)
python3 -S scripts/accept.py examples/release/good.json --inline --write "$d/good"
python3 -S scripts/accept.py examples/release/good.json --inline --verify "$d/good"
python3 -S scripts/accept.py examples/release/split.json
python3 -S scripts/accept.py examples/release/bad.json --inline --write "$d/bad"  # exit 1
```

The first case regenerates [the two-update recording](examples/good.json) from trainer and resident vLLM tensors plus separate copy and forward logs. The [F16 case](examples/release/split.json) reads three HF shards across two layers. The optional live test scans a full 95 MiB BF16 gate/up pair and detects a one-bit change in the last word of rank 3.

## What did the worker actually load?

[The recorder](scripts/capture.py) takes real SGD steps on deterministic BF16 parameters of a Transformers LlamaMLP. It broadcasts the version and gate, up and down projections across two local Gloo processes. Each receiver runs the original [vLLM LlamaModel.load_weights](https://github.com/vllm-project/vllm/blob/ad7125a431e176d4161099480a66f0169609a690/vllm/model_executor/models/llama.py#L436) on a module containing one real vLLM LlamaMLP. The CPU dispatcher keeps the weight accessible. The experiment records `aten.copy_` source and destination offsets, reads back the fused tensor during the forward pass, and measures its outputs on basis vectors after a barrier.

**What the version fields mean.** The harness chooses `version` and broadcasts it before sending the tensors. Each worker returns that received integer as `ack` alongside its observations. Rank 0 uses its own copy as `label`. Neither field independently attests which weights were installed. The separate evidence comes from the trainer's pre-transfer tensors, the actual copies from worker staging buffers, the resident parameter readback and the forward hook. A worker can echo the expected version while loading stale data.

| Recording | Release windows in synthetic positions | Result |
| --- | --- | --- |
| [baseline](examples/baseline.json) | v6 [0,3) | One update, 64 resident words |
| [good](examples/good.json) | v7 [0,4), v8 [4,5) | Two updates, 128 resident words |
| [alternate](examples/alternate.json) | v11 [0,1), v14 [1,3) | Up arrives before gate, nonconsecutive versions |
| [bad](examples/bad.json) | Same windows as good | One stale word on rank 1 |

The negative run deliberately hands rank 1 its old up buffer **after** the successful second broadcast. Both loader calls report the expected parameter names. The v8 up row 4, column 1 contains word `16072` where the trainer has `15944`. The served v8 input selects column 0. A held-out input selects column 1 and exposes the fault. A [joint kernel test](tests/test_replay.py) shows that good and bad agree on all submitted source data, intervals, labels, acknowledgements, copy descriptors and served fused outputs. During capture Python also compares the 20 served outputs of the full MLP across the two runs.

For any accepted trace, [`WeightSync.sound`](WeightSync.lean) proves every recorded position belongs to one release with a strictly higher version than every preceding completed release. Each global row has a unique owner with the same acknowledged version. Both halves of that worker's fused memory match the trainer row for row. The [geometry proof](WeightSync/Geometry.lean) reconstructs each global matrix. `parallel_rows` then recovers the centralized output for **any** common row-local function. `complete` lets a failed Boolean check refute this specification.

## What if the loader returns before the copy?

[The second recorder](scripts/capture_buckets.py) supplies gate and up separately and intercepts copies into materialized tensors, excluding meta-device shape probes. It checks the original values at loader entry and records materialized words immediately after each copy. An independent full basis probe reads the projection after CPU kernel preparation. Each worker records four ordered ticks and local storage identities. The deferred path invokes vLLM's [layerwise reload](https://github.com/vllm-project/vllm/blob/ad7125a431e176d4161099480a66f0169609a690/vllm/model_executor/model_loader/reload/layerwise.py).

| [Recording](examples/buckets) | Staging and consumption | Different resident words | Verdict |
| --- | --- | ---: | --- |
| `direct` | Each copy finishes before refill | 0 / 64 | Accept |
| `deferred` | The up payload overwrites the pending gate view on both ranks | 32 / 64 | Reject |
| `cloned` | Clone gate at handoff, then reload both | 0 / 64 | Accept |
| `equal` | Same lifetime error as deferred, equal gate and up payloads | 0 / 64 | Reject |

[`Bucket.lifetime_iff`](WeightSync/Bucket.lean) proves a precise criterion for two whole-buffer offers and reads. For distinct ticks with each offer before its own read, chronological last-write replay preserves **every possible pair of payloads** exactly when the slots differ or the leases do not overlap. The `equal` case passes the snapshot check. Its leases fail this stronger condition. The verifier separately proves whether the logged copy order and resident tensor follow from the recorded offers.

This is a CPU experiment motivated by [verl issue 9371](https://github.com/verl-project/verl/issues/9371). Our runs use a reduced layer, a pinned vLLM build and controlled refill timing. They do not establish the behavior of another build or deployment.

## Which bucket capacity or layers should change?

All tensors in a bucket are written before its callbacks run. If adjacent gate and up weights land in different buckets and gate remains borrowed until up arrives, **any write** in the up bucket may destroy gate. [The preflight check](WeightSync/Preflight.lean) replays every whole-tensor placement and tests every live gate byte against every write in that bucket.

[The captured plans](plans) use the [Qwen3-4B configuration](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json), a Transformers meta model's full FP32 state-dict order and the actual [verl sender loop](https://github.com/verl-project/verl/blob/f46cf8c2efbc6109a33facfcd563931bbd0764c8/verl/workers/rollout/vllm/utils/bucketed_weight_transfer.py). This measures placement of 399 tensors including 36 gate/up pairs. No Qwen weights are loaded. Layers and buckets are zero-based.

| Capacity | Buckets | Gate layers requiring independent storage | Verdict with one borrowed buffer |
| ---: | ---: | --- | --- |
| 2020 MiB | 9 | None | Accept |
| 2021 MiB | 9 | 6 | Reject |
| 2048 MiB | 9 | 6 and 27 | Reject |
| 4096 MiB | 5 | None | Accept |

At 2048 MiB the up weights of layers 11 and 32 each overwrite a pending 95 MiB gate interval `[2018616320,2118231040)`, in transitions 1→2 and 5→6. `protected_iff` proves that under these fixed scheduling assumptions a set of independently retained gate layers suffices exactly when it includes the reported `detachLayers`. This describes the storage obligation. The small `cloned` experiment exercises one way to meet it.

[`layout_band` and `deterministic`](WeightSync/Capacity.lean) prove an exact interval of capacities keeping a recorded placement and uniqueness at a fixed capacity for the same ordered sizes and layer roles. [`closest.py`](scripts/closest.py) joins three recordings in one Lean proof. **2020 MiB is the largest passing whole-MiB capacity at or below 2048 for this inventory.** The proof checks the endpoint and rules out *every* valid alternative packing from 2021 through 2048. The two failing placement intervals cover 2021–2025 and 2026–2060 MiB. This is a gate/up lifetime result. It says nothing about throughput, peak memory or other fused tensors.

To check a new inventory, preserve the actual send order, including unrelated writes. Provide JSON pairs `[name, bytes]` for dense FP32 tensors. Gate and up must be adjacent, paired and equal-sized. For example, the last four bytes in the next bucket overwrite four bytes of a still-borrowed gate.

```sh
d=$(mktemp -d)
cat > "$d/order.json" <<'JSON'
[["embed",524288],["model.layers.2.mlp.gate_proj.weight",524288],
 ["model.layers.2.mlp.up_proj.weight",524288],["tail",4]]
JSON
python3 -S scripts/preflight.py "$d/order.json" "$d/plan.json" --mib 1
python3 -S scripts/verify.py "$d/plan.json"   # exit 1, layer 2, [524288,524292)
```

## Recapture locally

The optional live environment was tested on Linux x86-64 with CPython 3.13.2, glibc ≥ 2.34, CPU BF16 support, loopback networking and shared memory. The [pinned CPU packages](requirements-vllm.txt) are independent of offline verification. No downloaded checkpoints, cloud keys or GPU are required.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu \
    torch==2.11.0+cpu torchaudio==2.11.0+cpu torchvision==0.26.0+cpu
.venv/bin/python -m pip install --only-binary=:all: -r requirements-vllm.txt
.venv/bin/python -m pip check
d=$(mktemp -d)
.venv/bin/python scripts/capture.py "$d/run" --buckets "$d/run/buckets"
.venv/bin/python scripts/capture_release.py "$d/run/release"
diff -r examples "$d/run"
```

Omit `--buckets` for just the four release recordings. The default bucket experiment uses an explicit reusable CPU tensor. To run the upstream transport and Qwen packing experiments too, fetch the two pinned inputs. Both are SHA-256 checked before use.

```sh
export VERL_SOURCE=.venv/bucketed_weight_transfer.py QWEN_CONFIG=.venv/qwen3-config.json
curl -fLsS https://raw.githubusercontent.com/verl-project/verl/f46cf8c2efbc6109a33facfcd563931bbd0764c8/verl/workers/rollout/vllm/utils/bucketed_weight_transfer.py -o "$VERL_SOURCE"
curl -fLsS https://huggingface.co/Qwen/Qwen3-4B/resolve/1cfa9a7208912126459214e8b04321603b3df60c/config.json -o "$QWEN_CONFIG"
scripts/check.sh --upstream
```

[The CPU adapter](scripts/verl_cpu.py) loads the pinned Apache-2.0 transfer module with CPU device helpers and an async iterator adapter. It runs its sender and receiver in two threads per rank through process-local ZeroMQ and 1 MiB of shared memory. Gate plus padding fills the first bucket. Up refills offset zero. [The separate plan recorder](scripts/capture_plan.py) keeps the sender's packing code and replaces the socket, backing allocation and request sink with metadata-only equivalents.

## Evidence boundary

* `scripts/check.sh` builds Lean, audits project theorem dependencies, runs `leanchecker` and exercises certificates, tampering, malformed data, shape mutations, all admissible two-offer orderings and a per-byte packing oracle. `--live` recaptures all examples byte for byte and exercises the large layer in temporary storage. `--upstream` uses verl for the bucket cases and also recaptures all four plans.
* The [trace types](WeightSync/Trace.lean) use natural numbers for raw 16-bit words. Probes assume exact basis-column behavior. A label is the application version carried by the harness. Inputs model synthetic positions under a barrier, with one stable snapshot per batch. Only gate and up are certified. BF16 arithmetic, the down projection, training convergence, sampling and general concurrent execution are outside the specification.
* The [parser](scripts/model.py) bounds replay size and generates closed Lean literals. The [plan parser](scripts/preflight.py) maps canonical projection names to layer roles. Lean checks those typed inputs and diagnostics with `decide +kernel`. Trust remains in measurement, event completeness, JSON interpretation, role mapping and provenance. A digest binds bytes to a certificate and cannot authenticate the original run.
* The plan model assumes one reused slot, tightly packed positive FP32 sizes, whole tensors that each fit, adjacent gate/up and consumption by the up callback. Different dtype, order, padding, retention, QKV, quantization, CUDA and NCCL need separate evidence. The CLI accepts ≤ 4 MiB of JSON, with smaller per-profile limits including ≤ 512 plan tensors, ≤ 64 pairs and ≤ 16 cross-bucket pairs.

[Apache License 2.0](LICENSE)
