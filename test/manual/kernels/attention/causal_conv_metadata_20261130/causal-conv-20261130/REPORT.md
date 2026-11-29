> 算子实验阶段的历史报告。最终 serving 结论见 [端到端报告](../causal-conv-e2e-20261130/REPORT.md)：未确认可归因的端到端收益。

# SGLang causal conv1d：偏斜 batch 与元数据开销实验

2026-11-30。三轮成功实验和一轮依赖安装失败；所有临时 GPU Pod 均已删除。

发现一个有实测依据的性能优化候选：GDN eager prefill 的紧凑卷积网格通过 Python 嵌套列表生成块表，固定成本可达数百微秒。仓库的 CUDA Graph 路径已有 NumPy 向量化生成同类表的代码，可以优先评估复用；独立 GPU 建表原型提供另一组对照。

**实验范围与环境**

- 上游提交：`f1016500efcd0f67f5be80ff87bdede6a4025447`，每个下载源文件均记录 SHA256，报告生成时再次校验。
- 每次只分配一张 Secure RTX 4090 24GB，$0.89/h；30GB 临时容器盘，无持久卷。PyTorch 2.9.1+cu128、Triton 3.5.1；最后一轮隔离安装 NumPy 2.2.6。
- 通过 AST 定位并原样提取 Triton kernel、launcher、runtime wrapper 的 Triton 分支和 eager 元数据函数执行。保留函数实现，替换外围导入和最小运行上下文；绕过完整 SGLang 注册表及 OOT 分发。没有启动模型、调度器或完整推理服务。
- 输入使用 token-major 投影结果的转置布局 `[channels, total_tokens]`。性能主对照为 BF16、width=4、4096 通道；首轮另测 8192 通道。

**已有机制和候选的区别**

每个卷积程序处理一条序列的 8 个 token。矩形网格按 batch 中最长序列展开；偏斜 batch 会发射很多立刻返回的程序。合并的 [#43570](https://github.com/sgl-project/sglang/pull/43570) 已经提供紧凑网格，本轮不重新实现它。

当前 eager 路径在矩形块数大于有效块数的 4 倍时，生成 `(seq, chunk)` Python 列表，转为 pinned CPU tensor 后异步 H2D。此表每次 forward 只建一次，由所有 GDN 层复用。实验保持这个复用方式，未将建表成本按层重复计算。

最后一轮对照原样提取 `GDNPrefillGraphMetadata._write_pairs`，在 eager 风格的长度、分配和 H2D 流程中调用，保持同一 4x 阈值。GPU 原型也保持相同阈值、表格式和卷积 kernel。

**正确性证据**

- 基线 72 个路径检查：FP16/BF16、width 2/3/4、fresh/continuation/mixed、乱序唯一缓存槽及 padding。输出与 FP32 PyTorch depthwise convolution 参考在预设容差内一致；矩形与紧凑路径输出逐位相等，整个状态缓存精确一致，包括未使用的槽。最大参考绝对误差 0.015625，来自包含 BF16 的检查，不应表述为与参考逐位一致。
- GPU 原型 60 个检查：24 组表内容检查（含非二次幂 batch 和零长行），另 36 组卷积输出/完整状态缓存检查。全部精确一致。
- 最后一轮 8 个检查：CPU 向量化及 GPU 原型在四组性能形状下的表、卷积输出、完整状态缓存均与当前 CPU 建表路径逐位一致。

**建表耗时：包含分配、构造和 GPU 就绪等待**

每种方案预热后测 100 次，表中为同步完成后的墙钟时间中位数，单位 μs。各项包含相同的最终 CUDA 同步；这是算子准备成本，不是模型 forward 延迟。独立建表计时没有锁定 CPU/GPU 频率，按固定顺序运行；尤其首组 2048/8 的绝对值明显高于前两轮，应结合后面的交错多轮对照判断，不将不同 Pod 或形状的绝对时间直接相减。

| 总 tokens | 请求数 | 分布 | 当前 CPU | CPU 向量化 | GPU 原型 |
|---:|---:|:---|---:|---:|---:|
| 2048 | 8 | moderate | 271.25 | 195.87 | 66.38 |
| 2048 | 32 | skewed | 131.34 | 88.36 | 43.27 |
| 8192 | 32 | moderate | 370.05 | 91.20 | 45.09 |
| 8192 | 128 | skewed | 419.01 | 95.27 | 50.04 |

**24 次卷积调用对照**

每层使用独立输入和状态缓冲区；每个 forward 共用一次元数据。四种方案按固定随机种子打乱顺序，再反向运行；6 轮，每个测量窗口含 12 个 forward。下表是各窗口中位数再取中位数，单位 μs。这里只包含卷积调用，未包含 GEMM、GDN recurrent kernel、调度及采样。

| 总 tokens / 请求数 / 分布 | 矩形网格 | 当前 CPU 建表 | CPU 向量化 | GPU 原型 |
|:---|---:|---:|---:|---:|
| 2048 / 8 / moderate | 1438.37 | 1587.60 | 1540.83 | 1472.53 |
| 2048 / 32 / skewed | 1636.79 | 1605.93 | 1578.57 | 1501.11 |
| 8192 / 32 / moderate | 3771.68 | 4184.61 | 3897.44 | 3829.90 |
| 8192 / 128 / skewed | 23784.46 | 4331.47 | 3993.88 | 3927.76 |

**缓存与阈值的观察**

首轮和复测分别报告热 L2 与先写 256MiB 缓冲后的 kernel 时间；flush 在计时区间外。24 层复测使用独立缓冲区，另有逐层 flush 的控制组，其 flush 时间明确包含在该控制组总耗时中。

以第二轮 8192 tokens、32 请求、中度偏斜为例，矩形块数/紧凑块数约 16.5，超过当前阈值；冷 L2 下两个卷积 kernel 均约 169 μs，但当前建表约 345 μs。在 24 次调用实验中，当前路径约 4115 μs，矩形约 3745 μs。对比 8192 tokens、128 请求、严重偏斜时，冷 L2 kernel 从约 950 μs 降至 174 μs，紧凑网格收益非常明显。因此不能根据空块比例或热缓存 kernel 加速比，直接制定所有 batch 的最优策略。

**候选工作与限制**

优先方向是降低 eager 元数据生成开销，并在现有 benchmark 中补上真实 stride、偏斜长度、建表一次供多层复用和冷/热 L2 的区分。是否复用 NumPy helper、独立提取无 graph 依赖的纯建表 helper，或需要 GPU 版本，应以这些对照和完整服务验证决定。

不建议现在直接改 4x 阈值或提交 GPU 原型。当前原型按 batch/chunk 上界产生特化，并对每条请求重复前缀计算；生产实现还需处理编译缓存、TBO/MIS 路径、CUDA Graph、状态池 stride 及异步 staging buffer 生命周期。当前结果只支持算子准备成本可降低，尚不证明模型 TTFT/吞吐改善。

核查过的邻近工作包括已合并 #43570，以及开放的 [#48398](https://github.com/sgl-project/sglang/pull/48398)（strided Q/K/V）和 [#48240](https://github.com/sgl-project/sglang/pull/48240)（其他 GDN extend host sync）。它们的公开描述与本轮 eager 卷积建表热点不同；正式动手前仍应核对最新 head 和文件改动。算子实验结束当时没有发布 issue、评论、认领、commit 或 PR；现归档至个人 fork 的实验分支。

**资源和失败记录**

第一轮控制器最初未适配当前 runpodctl 返回的 `ssh` 字段，保留原有独立清理进程后重启控制器，并继续使用同一 Pod。CPU 向量化对照的第一次尝试因镜像 PEP 668 包管理策略，在依赖安装阶段失败，没有运行 benchmark；随后将 NumPy 安装到专用目录重跑成功。失败日志和 cleanup 记录均保留。

本地独立 watchdog 在分配后启动，90 分钟到期只删除该实验记录的 Pod；运行时保持机器唤醒。远端镜像未提供 Pod-scoped API key，所以远端自停不能作为有效保障。实际每轮均由本地 controller 在下载结果后删除 Pod，不能把远端 watchdog 描述为已验证可用。

按创建/删除日志估算，四次分配累计 Pod 存活约 6.97 分钟，按 $0.894/h 估算约 $0.104。逐 Pod billing API 尚未生成条目，最终结算以 RunPod 账单为准。最终 Pod、network volume 列表为空，currentSpendPerHr 为 0；本公共归档不包含原始账户与连接记录。

**可复现材料**

- [交互对照图](../causal-conv-20261130/results.html)；[汇总 JSON](../causal-conv-20261130/summary.json)。
- [基线脚本](../causal-conv-20261130/experiment.py)；[GPU 原型与复测](../causal-conv-followup-20261130/experiment.py)；[复用既有 NumPy helper 的对照](../causal-conv-vectorized-r2-20261130/experiment.py)。
- [基线原始数据](../causal-conv-20261130/downloaded/results/performance.json)；[复测原始数据](../causal-conv-followup-20261130/downloaded/results/followup-performance.json)；[最终对照原始数据](../causal-conv-vectorized-r2-20261130/downloaded/results/comparison.json)。
- [资源控制器](../causal-conv-20261130/run_pod.py)；归档保留 source manifest 和下载的上游原文件，排除了连接与账户记录。

重新运行应选择全新的实验目录和独一 Pod 名，复制脚本 payload，再通过 `CONV_LAB_ROOT` / `CONV_LAB_NAME` 启动控制器。不得直接复用已有 cleanup 标记的目录。只上传公开代码和脚本；没有上传私人 notes 或账号 API key。
