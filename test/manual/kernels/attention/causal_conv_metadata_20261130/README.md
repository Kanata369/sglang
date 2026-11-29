# GDN 卷积任务表建表实验归档

本分支保存 2026-11-30 的候选代码、算子实验和真实模型端到端测试。**端到端测试没有确认可归因于候选改动的性能收益，因此仅作个人 fork 的实验归档，不提交上游 PR。**

候选改动已应用到仓库的 [`gdn_backend.py`](../../../../../python/sglang/srt/layers/attention/linear/gdn_backend.py)。它将 eager prefill 紧凑卷积任务表的 Python pair 列表改为 NumPy 向量化构造，保留原有 4x 选择阈值、int32 表布局、pinned-memory/H2D 流程，以及每个 forward 建表一次并供所有 GDN 层复用的方式。GPU 建表原型仅保存在实验脚本中，没有应用到运行时代码。

## 结论与限制

- 单卡 RTX 4090，真实 Qwen3.5-0.8B BF16 模型，完整 SGLang HTTP 服务；每种配置按 A–B–B–A 顺序运行四个全新服务。共 120 个测量窗口、12,160 个请求。
- 保留默认 graph / mixed-chunk 设置时，两类触发候选分支的混合负载吞吐增加约 0.56%–0.83%，平均 TTFT 降低约 1.33%–1.50%。没有触发改动的均匀长度对照也出现吞吐 +0.86%、TTFT −1.72%，所以不能将这些变化归因于候选改动。
- 关闭 prefill CUDA Graph、开启 mixed-chunk 的定向配置没有一致收益。这两个设置同时改变，不能把配置间差异解释为 graph 的单独影响。
- 逐 token 的 serving 输出并未全部相同，原版重复运行也有差异；未启用 deterministic inference，也没有证明完整模型输出完全等价。这里不是模型准确率评测。
- `05-eager_mixed-vectorized` 的诊断计数未更新，15 个窗口的计数记为缺失，而非未执行。性能数据保留，并另存剔除该服务的敏感性检查。
- 算子实验中合成 24 次卷积循环约 7.8% 的改善，不能作为真实模型吞吐收益。

详细说明见[端到端报告](causal-conv-e2e-20261130/REPORT.md)。

## 目录

| 目录 | 内容 | 上游源码 pin |
|---|---|---|
| [causal-conv-20261130](causal-conv-20261130/) | 首轮算子正确性、热/冷 L2、矩形/紧凑网格；算子阶段报告及资源控制器 | `f1016500efcd0f67f5be80ff87bdede6a4025447` |
| [causal-conv-followup-20261130](causal-conv-followup-20261130/) | GPU 建表原型，建表按 forward 共用、独立逐层缓冲的复测 | 同上 |
| [causal-conv-vectorized-r2-20261130](causal-conv-vectorized-r2-20261130/) | 原样复用上游 NumPy helper，对比当前 CPU / 向量化 CPU / GPU 建表 | 同上 |
| [causal-conv-vectorized-20261130](causal-conv-vectorized-20261130/) | PEP 668 导致的依赖安装失败日志；没有 benchmark 结果 | 同上 |
| [causal-conv-e2e-20261130](causal-conv-e2e-20261130/) | 完整服务测试脚本、候选补丁、120 个窗口、逐请求计时和 token、服务日志及配置 | `888fd08012199b28e89bdee100497439c473fbf9` |

分支基于端到端测试的 `888fd08012199b28e89bdee100497439c473fbf9`，没有把两批实验混称为同一版本。归档源码快照与运行过的脚本保持原样；为保留实验来源，没有对它们做格式化或拆分。它们是手动实验材料，没有加入 CI。

主要数据入口：

- [端到端聚合数据](causal-conv-e2e-20261130/analysis.json)、[原始窗口](causal-conv-e2e-20261130/downloaded/results/windows.json)、[输出比较](causal-conv-e2e-20261130/downloaded/results/output-parity.json)。
- [请求完整性及诊断敏感性检查](causal-conv-e2e-20261130/validation.json)。
- [最终算子对比](causal-conv-vectorized-r2-20261130/downloaded/results/comparison.json)、[算子阶段报告](causal-conv-20261130/REPORT.md)。
- [本次服务候选补丁](causal-conv-e2e-20261130/cpu_table.patch)、[补丁 hash](causal-conv-e2e-20261130/patch-manifest.json)。
- [端到端交互图](causal-conv-e2e-20261130/results.html)，下载后可在浏览器打开；没有发布网站。

## 离线检查

在仓库根目录运行以下命令，不需要 GPU，不会创建云资源：

```bash
python3 -I test/manual/kernels/attention/causal_conv_metadata_20261130/verify_archive.py
python3 -I test/manual/kernels/attention/causal_conv_metadata_20261130/causal-conv-e2e-20261130/analyze.py
```

第一条校验归档 SHA256、JSON/Python 语法、运行时模块与实际测过的候选源码是否相同，以及 120 个窗口和 12,160 个请求的完整性。第二条从原始窗口和输出比较重新生成端到端 `analysis.json`。

## 重新运行

以下是需要 GPU 的实验运行说明，归档与离线检查均不会自动执行这些步骤。

1. 端到端环境与模型 pin 在 [plan.json](causal-conv-e2e-20261130/plan.json) 和 [model-pin.json](causal-conv-e2e-20261130/model-pin.json)。官方镜像为 `lmsysorg/sglang@sha256:e053b8831b8cbd7e8dfd32e00c542ce0ab932b7568c6df1815c67946f27c71e4`。
2. 先读仓库 Qwen3.5 cookbook。实验固定 TP=1、context=16384、并发=32、prefill chunk=4096、禁用 prefix/radix cache；使用 greedy、固定输出长度、ignore_eos=True、thinking=False。这是对照实验设置，不是部署或模型质量推荐。
3. 在该镜像内，将端到端目录的 `plan.json` 所列 payload 放到 `/root/conv-lab/`，创建空的 `results/` 和 `source/`，运行 `/opt/sglang/bin/python -u /root/conv-lab/experiment.py`。脚本会下载固定模型版本、核对镜像原始 GDN 模块、逐个启动和关闭服务，并保存数据。
4. 如果使用归档的 `run_pod.py`，需要本机安装并登录 `runpodctl`，SSH 公钥已在账户登记；脚本使用本机默认 ed25519 SSH key。先把 payload 复制到全新目录，设置 `CONV_LAB_ROOT` 和唯一的 `CONV_LAB_NAME`，再运行控制器。不要把归档目录当作新的运行目录，以免覆盖证据。
5. 控制器在结束后下载结果并删除本次 Pod，另有本地超时清理进程。远端 Pod-scoped 自停未验证可用，不能依赖它。运行后仍应查询 Pod 与存储列表确认清理。

此前算子脚本通过 AST 原样提取所需的上游函数并提供最小运行上下文，绕过完整 SGLang 注册表；它们不是服务测试。详情见各阶段报告与 `source-manifest.json`。

## 公开归档范围

保留合成提示词、逐请求输出 token、计时、配置、环境和源码证据。没有包含账号余额、API key、SSH key、公钥清单、SSH 公网 IP/端口连接记录、账户下的 Pod 元数据或私人 notes。报告的本机绝对链接已改为相对链接；summary / validation 移除了账户和 provider 标识，测量结果未改动。展开保存的数据没有再重复提交 tar 包或 Python bytecode。

原始实验的 GPU Pod 均已删除，最终 Pods 与 network volumes 列表为空，计费速率为 0。
