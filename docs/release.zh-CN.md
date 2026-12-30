# 验收一次张量并行权重发布

[English](release.md) · [项目概览](../README.zh-CN.md) · [清单模板](inventory.json)

在同一次更新暂停期间采集两端的真实参数。训练端在传输之前读取 gate、up 矩阵。**每个**推理 rank 都要等待加载结束，同步异步设备任务，再读取**实际驻留参数**。所有快照写完前保持参数不变，并暂停对外服务。本规范面向同一个张量并行组，要求每个 rank 在 gate 和 up 上各持有一段连续的完整行。

离线命令在 Linux 上使用 Python 3.10 及以上的标准库和[固定版本的 Lean](../lean-toolchain)。只有采集阶段需要安装相应的 PyTorch 或 vLLM。下列命令都从仓库根目录运行。

## 先用样例走完整流程

```sh
lake --wfail build
d=$(mktemp -d)
cp -R examples/release "$d/raw"
python3 -S scripts/pin_release.py docs/inventory.json "$d/raw/manifest.json"
cmp examples/release/good.json "$d/raw/manifest.json"

# 本次练习用仓库另存的原始清单计算预期摘要
pin=$(sha256sum examples/release/good.json | cut -d' ' -f1)
python3 -S scripts/accept.py "$d/raw/manifest.json" --expect-sha256 "$pin" --inline --write "$d/proof"
python3 -S scripts/accept.py "$d/raw/manifest.json" --expect-sha256 "$pin" --inline --verify "$d/proof"
python3 -S scripts/verify.py "$d/proof/weights.json" --verify "$d/proof/Replay.lean"
cmp examples/good.json "$d/proof/weights.json"
python3 -S scripts/accept.py "$d/raw/split.json"
python3 -S scripts/accept.py "$d/raw/bad.json" --inline --write "$d/failed"   # 退出码 1
```

检查命令的退出码。成功证明放行和拒绝时，标准输出都会给出 JSON 报告。`--write` 要求指定新目录，保留报告与证明。`--verify` 复验时使用相同参数，包括是否启用 `--inline`。输入根目录和证明目录可分别移动。复验会从原始文件重新生成全部产物并逐字节比对，Lean 只编译本地重新生成的源码。

| 退出码 | 含义 | 发布动作 |
| --- | --- | --- |
| 0 | `verified=true` 且 `accepted=true` | 已独立核对部署身份和清单的前提下，可放行本次指定的更新 |
| 1 | Lean 内核已确认反例 | 阻断发布。查看 `first`、`schedule`、`rankIssues`、`staleAcks` 和 `probeAccepted` |
| 2 | 文件截断、摘要不符、标签矛盾、证书变化、复验失败或输入超出支持范围 | 阻断发布，重新获取一致的证据 |

例如，`probes: null` 时，清单缺少一个 rank 但其余信息完整，返回 1。文件缺失或探针日志与清单矛盾，返回 2。文件固定摘要之后有人改动内容，返回 2。若真实推理端参数已经写错，快照忠实保存了这份错误内容且文件摘要正确，返回 1。

## 换成自己的权重

1. 独立确定预期的模型修订、层集合、版本序列、TP 组和推理窗口。审批清单时核对这些要求。只选择一层的清单可以通过，但证明范围也只有一层。
2. 在私有目录保存不可变的两端快照。已有本地 HF 检查点时，复制相关分片及索引文件。使用普通文件。接收端须从各自加载完成的实际参数取样。切分训练端矩阵来代替接收端观测，会丢失加载过程的全部证据。
3. 编辑[模板](inventory.json)，替换层定义、更新序列和文件名。一般选择 `"probes": null`。可选的探针模式需要下文列出的实测信息。
4. 执行 `python3 -S scripts/pin_release.py INVENTORY.json ROOT/manifest.json`。文件名相对于**输出目录 ROOT** 解析。每个路径会变成 `{"path": "...", "sha256": "..."}`。请在另一个受信位置保存最终清单的原始字节摘要，例如在发布控制器中与模型、运行编号、核验器版本一起留存。固定摘要属于采集步骤，复验时重新计算预期摘要会掩盖事后改动。
5. 执行 `python3 -S scripts/accept.py ROOT/manifest.json --expect-sha256 EXPECTED --write NEW_PROOF_DIR`。大规模发布省略 `--inline`。归档整棵输入目录和证明目录，独立保留预期摘要。

清单中的端点支持以下 HF 索引写法。工具按 `weight_map` 找到所需权重对应的分片文件名并去重。最终绑定的是已经解析出的文件。如需保留索引的来源证据，请另行归档索引。

```json
{"layout":"split","index":"v42/model.safetensors.index.json"}
```

也可以直接列出相关分片。文件内允许含有其他张量。每个被选中的张量名在该端点中必须恰好出现一次。

```json
{"layout":"gate_up","files":["v42/tp0-0.safetensors","v42/tp0-1.safetensors"]}
```

### 在自己的 PyTorch 进程中导出

先在采集环境安装 PyTorch 和 safetensors，把本仓的 `scripts` 目录加入采集进程的模块搜索路径。[export_weights.py](../scripts/export_weights.py) 将参数从计算图分离并复制到连续的 CPU 存储，保持原始类型和行顺序。`snapshot_layers` 每层写一个新文件，返回已经包含摘要的清单片段。下列代码放在各自的实测位置，整个迭代期间都须冻结权重。

```python
from pathlib import Path
from export_weights import snapshot_layers

# 训练进程在优化器更新完成后、发送之前执行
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
# 每个推理进程在加载和设备同步完成后执行
# layers 指向该进程自己的层，tp_rank 是本 TP 组内的序号
from pathlib import Path
from export_weights import snapshot_layers

worker = snapshot_layers(
    Path("/private/run-512"),
    ((i, layers[i].mlp.gate_up_proj.weight) for i in [0, 1]),
    version=received_version, world=2, rank=tp_rank, layout="gate_up",
)
```

按 TP rank 升序收集所有 `worker`，将 `trainer` 与 `workers` 直接填入带摘要的发布清单。这条路径无需再运行 `pin_release.py`。如需将多层写入同一个文件，可调用 `save_projection(path, {0: tensor0, 1: tensor1}, version=42, world=2, rank=0, layout="gate_up")`，随后调用 `weights(root, "gate_up", path)`。独立矩阵布局的每层传入 `(gate, up)`。导出时必须能够读到符合下文顺序的实际参数。只剩内核打包句柄或量化缓冲区的情形超出适用范围。

导出工具为每个文件写入 `__metadata__.weight_sync`，其值是含 `version`、`world`、`rank` 三个键的 JSON 字符串。训练端的 `rank` 为 `null`。接收端的版本必须与各自的 `ack` 相符。普通 HF 文件可不带该标签。报告中的 `stamped` 统计已核对标签的文件数。标签仍然是采集进程给出的声明。

## 清单字段和物理布局

已固定摘要的清单使用 `format = "weight-sync-release-v1"`。完整实例见 [good.json](../examples/release/good.json) 和 [split.json](../examples/release/split.json)。

* `world` 为 TP 进程数。`numTokens` 是此次观测中的推理位置总数。`layers` 中每层有唯一的非负 `id`、正整数 `width` 和 `intermediate`，以及 `dtype`，支持 `BF16`、`F16`、`F32`。`intermediate` 必须能被 `world` 整除。每次发布都必须覆盖清单里的每一层。
* `releases` 的每项包含 `version`、`start`、`stop`、`label`、`trainer`、`workers`。版本严格递增，非空半开区间 `[start, stop)` 连续覆盖 `[0, numTokens)`。每个 worker 有 `rank`、`ack`、`weights` 三个字段。按顺序恰好覆盖 `0..world-1`。所有回报版本及窗口标签均须等于发布版本。
* 训练端与各接收端可分别选一种布局，该端点的所有选中层共用它。对于宽度 `D`，训练端取 `H=intermediate`，接收端取 `H=intermediate/world`。张量名称统一以 `model.layers.{id}.mlp.` 开头。按小端、行主序比较原始位模式，不做数值类型转换或容差比较。

| 布局 | 张量后缀 | 形状与排列 |
| --- | --- | --- |
| `split` | `gate_proj.weight`、`up_proj.weight` | 各为 `[H,D]` |
| `gate_up` | `gate_up_proj.weight` | `[2H,D]`，前半段是 gate |
| `up_gate` | `gate_up_proj.weight` | `[2H,D]`，前半段是 up |

* `probes` 可为 `null` 或带摘要的[拷贝与前向观测日志](../examples/release/probes-good.json)。后者适用于小规模 BF16 层，要求训练端分开存储，接收端按 gate 在前融合。每个窗口含 `version`、单位基列序号 `inputs`、留出列 `probe` 和每个进程的 `rank`、`writes`、`served`、`holdout`。实测拷贝区间以行为单位。适配器直接从快照提取训练端矩阵和融合参数，日志无需重复提供。此模式额外输出原有 `weight-sync-v1` 格式的 `weights.json` 和 `Replay.lean`。两项检验必须同时通过。
* 整数范围为 0 至 `2^63-1`。清单拒绝未知键，所有 JSON 拒绝重复键。清单与探针日志各限 4 MiB。上限为 128 个 rank、256 层、64 次发布，整个记录中最多 8192 个 worker 与层的组合。每个端点最多 128 个文件，单个 safetensors 头部或 HF 索引最多 16 MiB。相对路径的每段以英文字母、数字或下划线开头，其余字符还可使用点和短横线。禁止绝对路径、符号链接或同次更新的端点间共用同一文件。读取器核查各张量的偏移、字节数、形状、支持的类型及文件覆盖范围，包含未选中的张量。头部支持的类型见 [tensor_files.py](../scripts/tensor_files.py)。
* `--inline` 模式要求版本、各窗口内的 rank 唯一，训练端所选矩阵合计不超过 4096 个元素。探针还受[接入限制](../scripts/publication.py)和[原有记录限制](../scripts/model.py)约束。生成的 Lean 源码最多 16 MiB，复验有超时限制。超大清单可独立分组审批。实际放行前须确认所有要求的组均已通过。

## 解读报告和证明

`comparedWords` 和 `comparedBytes` 只计被比对区间的一份逻辑长度。`differentRegions` 统计存在差异的 rank、层、投影组合数。`first` 按发布、rank、层、gate 先于 up、矩阵行主序定位首个错误。它给出全局逻辑行 `sourceRow`、列 `column`、物理行 `trainerRow` 和 `workerRow`、无符号原始位模式 `wanted` 和 `found`，以及两端文件名、张量名与从文件开头算起的 `byteOffset`。所有坐标从零开始。缺少 rank 的发布没有完整的层摘要。

**通过验收后**，`coverage` 按版本和清单中的层顺序排列。每项含 `version`、`layer`、`dtype`、`width`、`intermediate` 和 `words`。`gateSha256` 与 `upSha256` 分别是训练端完整逻辑矩阵的摘要。`shards` 中列出各接收端的 rank、布局与两个局部矩阵的摘要。扫描器再按 rank 升序分别累积接收端两张完整逻辑矩阵的字节。两端完整层摘要用同一公式计算，参数为两个完整逻辑矩阵各自的十六进制摘要。对分片摘要拼接后再求摘要会得到不同的值。

```python
from hashlib import sha256
from struct import pack

def identity(dtype, intermediate, width, gate_hex, up_hex):
    return sha256(b"weight-sync-layer-v1\0" + dtype.encode("ascii") + b"\0"
                  + pack("<QQ", intermediate, width)
                  + bytes.fromhex(gate_hex) + bytes.fromhex(up_hex)).hexdigest()
```

`digest` 由训练端内容计算，`workerDigest` 由接收端内容计算。只改变融合顺序或 TP 数量不会改变层摘要。相同权重可能对应不同版本。联表时请同时匹配模型及运行身份、版本、层和摘要。Lean 将每个 SHA-256 字段按原十六进制顺序解释为自然数。摘要计算与文件绑定由外部程序完成。

[Release.lean](../WeightSync/Release.lean) 证明布尔判定与 `Valid` 等价。每个位置只属于一个版本窗口，每个逻辑 gate/up 元素只有一个 TP 归属。`covered` 给出两端对应的物理位置。`no_alias` 排除不同逻辑元素映射到同一个地址。生成的 `Publication.bound` 证明层覆盖键完整、两端摘要记录相等。对于无效更新，`Publication.memory` 可给出反证。

* **流式验收。** 读取器先核对每份文件的完整摘要，再逐段比对所有选中区域，每端单块最多 4 MiB。遇到首处差异后继续读取剩余区域。每段记录相等前缀长度和首个不同的数。`reconstruct` 需要扫描器遵守 `Observed` 假设，再结合内核核对的覆盖关系推出元素相等。无需从摘要相等推导字节相等。文件按块读取，元数据和 Lean 内存开销仍会随层数、rank 数和版本数上升。
* **内联验收。** [Materialized.lean](../WeightSync/Materialized.lean) 对生成证明中所有选中的物理数组逐段核实前缀。`Publication.present` 证明每个需要的值都存在于两端对应地址且相等。`unequal_words` 证明两个实际条目不同。带探针时，`same_tensors` 还会将所有训练端与接收端数组和旧格式记录核对。文件解码成数组、测量来源真实性仍属于信任边界。

## 复现实测

按[本地重新采集](../README.zh-CN.md#本地重新采集)配置 CPU 环境。第二项大层测试约占 214 MiB 临时磁盘，初始化 BF16 的 Qwen3MLP，gate、up 形状均为 `[9728,2560]`，在本机生成四份 TP 视图，无需下载权重。

```sh
d=$(mktemp -d)
.venv/bin/python scripts/capture_release.py "$d/live"
diff -r examples/release "$d/live"
.venv/bin/python scripts/capture_scale.py "$d/scale"
python3 -S tests/test_scale.py "$d/scale"
python3 -S scripts/accept.py "$d/scale/bad.json"   # 退出码 1
```

| 样例 | 采集方式和故障注入 | 结果 |
| --- | --- | --- |
| `good` | 两个 Gloo 进程，Transformers LlamaMLP 真实 SGD，vLLM 加载、屏障后读回、拷贝与前向钩子 | v7 和 v8 均通过，共 128 个 BF16 元素 |
| `bad` | 在广播完成后用 v7 的 up 缓冲区替换 rank 1 接收到的 v8 内容 | v8 第 0 层，up [4,1] 预期 15944，驻留值 16072 |
| `split` | 两层 Llama 的 F16 `save_pretrained` 分片，接收端在本地分别构造独立和逆序融合切片 | 两层共 2048 个元素 |
| `scale` | 本地 TP4、gate 在前的切片，保留版本号并翻转 rank 3 末尾元素的一位 | 共 49,807,360 个元素、95 MiB，错误位于 up [9727,2559]，物理行 4863 |

前两项实际运行 vLLM 接收端。`ack` 回传广播的版本号，`label` 取自 rank 0。驻留参数与钩子提供额外实测。采集器用 safetensors 再次打开各个张量文件，分别核对发送前的训练端参数和前向钩子实测的驻留参数。紧凑记录使用合成位置，后两项切片实验使用一个声明的测试窗口。验收范围仅涵盖选中层的 gate 和 up。down 投影、其他参数、调度器行为、NCCL/CUDA 运行、完整推理数值等价及训练质量均在证明范围外。

请私下保存快照、日志和证明。内联证明和紧凑记录含有原始权重。流式报告也可能暴露敏感的摘要、路径和个别数值。使用可信采集进程拥有的不可变目录。本地文件检查不能排除恶意主机、伪造时序、漏报更新或采集后变更实际权重。
