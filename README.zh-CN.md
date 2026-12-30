# Lean Weight Sync

核验强化学习训练端发出的权重是否完整到达张量并行的推理端，并在热更新前判断复用传输缓冲区是否会破坏延迟加载。

[English](README.md) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory) · [项目索引](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-weight-sync)

> **两个 rank 都回报了版本 8，五个合成输入对应的 80 个 BF16 投影输出也全部一致，但推理端 up 投影仍有一个数来自版本 7。**

仓库包含双进程 Transformers → Gloo → vLLM 实验、可接入真实 verl 收发器的延迟加载实验，以及无需下载权重的 Qwen3-4B 分桶检查。三者都可以离线用 Lean 复核。

## 离线复验

在仓库根目录运行。只需 [Lean 4.35.0](lean-toolchain) 和 Python 3.10 及以上版本的标准库。

```sh
lake build
d=$(mktemp -d)
python3 -S scripts/verify.py examples/good.json --write "$d/Good.lean"
python3 -S scripts/verify.py examples/good.json --verify "$d/Good.lean"
python3 -S scripts/verify.py examples/bad.json                 # 预期退出码 1
python3 -S scripts/verify.py examples/buckets/equal.json       # 预期退出码 1
python3 -S scripts/verify.py plans/qwen3-4b-2048.json           # 预期退出码 1
python3 -S scripts/closest.py --write "$d/Closest.lean"
```

退出码 0 表示 Lean 确认满足规范，1 表示 Lean 确认存在反例，2 表示输入不符合要求、证书不匹配、文件出错或复验失败。`verified` 表示内核已完成验证，放行时要看 `accepted`。反例同样支持 `--write`，输出须为新文件。`--verify` 比较包含输入 SHA-256 的完整证书，只运行本地重新生成的源码。修改 JSON 空白也需要重新签发证书。

## 接入自己的训练端和推理端快照

[接入指南](docs/release.zh-CN.md)介绍如何从 HF 分片或 PyTorch 进程导出 safetensors。验收器逐字节比对指定层的 gate/up，支持独立矩阵和两种融合顺序，数据类型可用 BF16、FP16 和 FP32。发现错误时，同时给出全局坐标、物理行列和两个文件的字节偏移。默认用 Lean 核验扫描覆盖范围。小样本还可通过 `--inline` 将实际位模式交给内核，证明逐词一致或给出不相等的两个值。

```sh
lake build
d=$(mktemp -d)
python3 -S scripts/accept.py examples/release/good.json --inline --write "$d/good"
python3 -S scripts/accept.py examples/release/good.json --inline --verify "$d/good"
python3 -S scripts/accept.py examples/release/split.json
python3 -S scripts/accept.py examples/release/bad.json --inline --write "$d/bad"  # 退出码 1
```

首例由训练端与 vLLM 驻留张量、独立的拷贝和前向日志重新生成[两次更新的记录](examples/good.json)。[F16 样例](examples/release/split.json)读取三个 HF 分片中的两层参数。可选的本地测试还会扫描整对 95 MiB 的 BF16 gate/up 权重，定位 rank 3 最末一个数上翻转的一位。

## 推理端实际装进去了哪些权重

[采集器](scripts/capture.py) 在 Transformers 的 LlamaMLP 上对确定性的 BF16 参数执行真实 SGD 更新。两个本机 Gloo 进程广播版本号和 gate、up、down 三个投影。接收端将原版 [vLLM LlamaModel.load_weights](https://github.com/vllm-project/vllm/blob/ad7125a431e176d4161099480a66f0169609a690/vllm/model_executor/models/llama.py#L436) 绑定到只含一个真实 vLLM LlamaMLP 的模块上，配置 CPU 执行路径保留原始参数。采集器拦截 `aten.copy_` 的实际源、目标偏移和长度，在同步屏障后的前向传播中读回融合张量，并用单位基向量测量输出。

**版本字段的来源。** 实验程序指定 `version`，在发送张量之前先广播它。每个 rank 把收到的整数作为 `ack` 随观测结果回传，rank 0 将自己收到的整数用作 `label`。两个字段都不能独立证明安装的是哪个版本。另行核验的证据来自传输前的训练端张量、推理端暂存缓冲区发起的真实拷贝、驻留参数读回和前向钩子。即使加载了旧数据，推理端仍可能回报正确版本号。

| 记录 | 合成位置与版本区间 | 结论 |
| --- | --- | --- |
| [baseline](examples/baseline.json) | v6 [0,3) | 单次更新，64 个驻留权重值通过 |
| [good](examples/good.json) | v7 [0,4)，v8 [4,5) | 两次更新，共 128 个驻留权重值通过 |
| [alternate](examples/alternate.json) | v11 [0,1)，v14 [1,3) | 先传 up，后传 gate，版本号可跳跃 |
| [bad](examples/bad.json) | 与 good 相同 | rank 1 残留一个旧值 |

反例在第二次广播成功后，故意让 rank 1 把旧的 up 缓冲区交给加载器。加载器仍返回预期参数名。v8 的 up 第 4 行第 1 列应为 `15944`，实际为 `16072`，恰好是 v7 的值。索引从 0 开始。v8 服务输入只选中第 0 列，额外探针选中第 1 列才显露差异。[联合内核测试](tests/test_replay.py) 证明 good 与 bad 的源张量、区间、标签、确认版本、拷贝描述和服务输入对应的融合投影输出都相同。采集时 Python 还比对了完整 MLP 的 20 个服务输出值。

对任意通过检查的记录，[`WeightSync.sound`](WeightSync.lean) 证明每个位置只属于一次发布，且该版本高于所有已结束发布的版本。每个全局行有且仅有一个负责的 rank，其确认版本符合标签，融合参数的两个分区均与训练端逐行一致。[矩阵布局证明](WeightSync/Geometry.lean) 从分片重建完整矩阵。`parallel_rows` 进一步证明对各行使用任意相同的逐行函数，结果拼接后与集中计算一致。`complete` 允许通过检查失败证明记录违反规范。

## 加载器返回时，真实的拷贝完成了吗

[第二组实验](scripts/capture_buckets.py) 分别提交 gate 和 up，检查进入加载器时的源值，忽略 meta 设备上的形状探测，只记录向真实参数拷贝的时刻和刚写入的数据。CPU 内核准备完成后，用全部单位基向量独立检测结果。每个 rank 上有四个事件和对应的存储标识。延迟加载使用 vLLM 原版[逐层重载](https://github.com/vllm-project/vllm/blob/ad7125a431e176d4161099480a66f0169609a690/vllm/model_executor/model_loader/reload/layerwise.py)。

| [记录](examples/buckets) | 拷贝与复用行为 | 错误权重值 | 结果 |
| --- | --- | ---: | --- |
| `direct` | 拷贝完成后再复用缓冲区 | 0 / 64 | 通过 |
| `deferred` | 两个 rank 尚未读取 gate，up 就覆盖了同一块内存 | 32 / 64 | 拒绝 |
| `cloned` | 提交时克隆 gate，之后再执行延迟拷贝 | 0 / 64 | 通过 |
| `equal` | 复用顺序与 deferred 相同，故意令 gate 和 up 内容相等 | 0 / 64 | 拒绝 |

[`Bucket.lifetime_iff`](WeightSync/Bucket.lean) 给出充要条件。两次完整缓冲区写入和两次读取有严格时间顺序，且各自先写后读时，对**任意两份载荷**，按时间回放最后一次写入都能读回原值，当且仅当使用不同存储，或两段占用时间互不重叠。`equal` 的数据快照满足要求，缓冲区生命周期仍然有风险。核验器会另行证明事件顺序能否解释实际写入顺序和最终参数。

实验受 [verl 议题 9371](https://github.com/verl-project/verl/issues/9371) 启发，使用缩小的 CPU 层、固定版本 vLLM 和受控的复用时间。结论限于这些可重复条件，不能据此推断其他版本或实际部署状态。

## 应调整分桶大小，还是单独保存部分权重

传输端写完当前桶的全部张量后才会执行接收回调。如果相邻的 gate 和 up 分在两个桶，且 up 到来前仍借用 gate 视图，**后一个桶中的任意一次写入**都可能覆盖 gate。[预检器](WeightSync/Preflight.lean) 复算每个完整张量应落入的桶与偏移，逐一检查所有仍被借用的 gate 字节是否与后一个桶的写入相交。

[现有记录](plans) 来自固定的 [Qwen3-4B 配置](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json)、Transformers meta 模型的完整 FP32 state-dict 顺序和真实的 [verl 发送端循环](https://github.com/verl-project/verl/blob/f46cf8c2efbc6109a33facfcd563931bbd0764c8/verl/workers/rollout/vllm/utils/bucketed_weight_transfer.py)。共计 399 个张量，其中包含 36 对 gate/up。采集只使用布局信息，未加载 Qwen 权重。层号和桶号从 0 开始。

| 桶容量 | 桶数 | 需单独保留 gate 的层 | 单缓冲区借用结果 |
| ---: | ---: | --- | --- |
| 2020 MiB | 9 | 无 | 通过 |
| 2021 MiB | 9 | 6 | 拒绝 |
| 2048 MiB | 9 | 6、27 | 拒绝 |
| 4096 MiB | 5 | 无 | 通过 |

在 2048 MiB 时，桶 1→2 和 5→6 两次切换中，第 11、32 层的 up 各覆盖了仍待使用的 95 MiB gate 区间 `[2018616320,2118231040)`。在顺序、单缓冲区和延迟读取时机固定的条件下，`protected_iff` 证明独立保存的 gate 层集合满足要求，当且仅当它包含诊断报告中的全部 `detachLayers`。小规模的 `cloned` 实验演示了通过克隆满足存储要求的方法。

[`layout_band` 和 `deterministic`](WeightSync/Capacity.lean) 证明保持所有布局不变的精确容量区间，以及在相同顺序、大小、层角色和容量下布局的唯一性。[`closest.py`](scripts/closest.py) 将三份记录合并为一个 Lean 证明。**对这个清单，在 2048 MiB 以内能通过的最大整数 MiB 容量为 2020。** 证明检查 2020 的可行性，并排除 2021 至 2048 的全部候选布局。两段存在覆盖的布局区间分别包含 2021–2025 和 2026–2060 这些整数 MiB。该结论只涉及 gate/up 生命周期，不涉及吞吐量、峰值内存和其他融合权重。

核验新清单时，按实际发送顺序提供所有稠密 FP32 张量的 `[名称, 字节数]`，包括与 gate/up 无关的写入。gate 和 up 必须相邻、成对且大小一致。以下例子中，下一桶末尾的四字节覆盖了仍被借用的 gate。

```sh
d=$(mktemp -d)
cat > "$d/order.json" <<'JSON'
[["embed",524288],["model.layers.2.mlp.gate_proj.weight",524288],
 ["model.layers.2.mlp.up_proj.weight",524288],["tail",4]]
JSON
python3 -S scripts/preflight.py "$d/order.json" "$d/plan.json" --mib 1
python3 -S scripts/verify.py "$d/plan.json"   # 退出码 1，第 2 层，[524288,524292)
```

## 本地重新采集

测试环境为 Linux x86-64、CPython 3.13.2、glibc ≥ 2.34，CPU 支持 BF16，允许本机回环通信和共享内存。离线验证无需安装[固定版本的 CPU 依赖](requirements-vllm.txt)。重新采集也无需下载模型权重、提供云端密钥或使用 GPU。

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

省略 `--buckets` 即只采集四份版本发布记录。默认的分桶实验复用一个 CPU 张量。若要接入上游 verl 收发器并重新采集 Qwen 计划，先下载这两个固定输入。脚本在使用前均校验 SHA-256。

```sh
export VERL_SOURCE=.venv/bucketed_weight_transfer.py QWEN_CONFIG=.venv/qwen3-config.json
curl -fLsS https://raw.githubusercontent.com/verl-project/verl/f46cf8c2efbc6109a33facfcd563931bbd0764c8/verl/workers/rollout/vllm/utils/bucketed_weight_transfer.py -o "$VERL_SOURCE"
curl -fLsS https://huggingface.co/Qwen/Qwen3-4B/resolve/1cfa9a7208912126459214e8b04321603b3df60c/config.json -o "$QWEN_CONFIG"
scripts/check.sh --upstream
```

[CPU 适配器](scripts/verl_cpu.py) 为 Apache-2.0 授权的传输模块提供 CPU 设备辅助函数和异步迭代器。每个 rank 在两个线程中运行上游收发器，使用进程内 ZeroMQ 和 1 MiB 共享内存。gate 加填充占满第一桶，up 从偏移 0 开始覆盖。[独立计划采集器](scripts/capture_plan.py) 保留发送端的装桶逻辑，以元数据记录替换套接字、实际存储分配和消息接收端。

## 验证边界

* `scripts/check.sh` 构建 Lean，检查定理依赖并运行 `leanchecker`，测试证书篡改、畸形输入、布局变异、两次提交的所有合法交错顺序，以及小缓冲区逐字节对照。`--live` 重新采集并逐字节对比全部样例，还在临时目录中验收大层。`--upstream` 对分桶实验接入 verl，并重新采集全部四份计划。
* [类型定义](WeightSync/Trace.lean) 以自然数保存 16 位原始位模式。探针要求单位基输入精确返回对应列。版本号由实验程序传递。位置为合成输入序号，假设屏障后每批次有一份稳定快照。只认证 gate 和 up。BF16 算术、down 投影、训练收敛、实际采样和任意并发执行均在规范之外。
* [解析器](scripts/model.py) 限制重放规模并生成封闭的 Lean 字面量。[计划解析器](scripts/preflight.py) 将约定的投影名称映射为层角色。Lean 用 `decide +kernel` 核实有类型的输入和诊断。采集、事件完整性、JSON 解释、角色映射和来源真实性仍需信任。摘要绑定输入字节与证书，不能证明输入来源真实。
* 计划模型限于单缓冲区复用、紧密排列的正数 FP32 长度、单桶可容纳的完整张量、相邻 gate/up 以及在 up 回调时完成读取。不同数据类型、顺序、填充、持有时间、QKV、量化、CUDA 和 NCCL 需要独立证据。CLI 输入上限为 4 MiB JSON，另有各模式限制。计划最多包含 512 个张量、64 对 gate/up 和 16 对跨桶权重。

[Apache License 2.0](LICENSE)
