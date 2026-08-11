# Mixtral-Offload 实验与探索总结

> 更新时间：2026-08-03  
> 当前阶段：训练自由专家预取的可预测性刻画基本完成；端到端系统收益验证尚未完成。

## 1. 项目定位

`mixtral-offload` 已从 Mixtral 单模型实验逐步发展为一套跨 MoE 架构的专家预取可预测性分析框架。

当前核心问题不是训练一个跨模型通用的 predictor，而是回答：

> 对同一个 token，源 MoE 层的 gate 输入能否直接用于未来目标层的 router，从而提前预测目标层将要激活的专家？

当前采用的训练自由预测规则为：

```text
TopK(gate_target(h_gate_source))
```

其中：

- `h_gate_source` 是 token 到达源层 MoE gate 时的 hidden state；
- `gate_target` 是未来目标层真实的 router；
- 预测结果与该 token 到达目标层后产生的真实专家路由进行比较。

因此，这组实验本质上测量的是跨层 hidden state 的路由可迁移性，以及它随预取提前量 `ahead` 增大时的衰减规律。

## 2. 实验实现

统一入口为 [`base/run_hidden_state_unified_suite.py`](../base/run_hidden_state_unified_suite.py)，模型加载与多设备逻辑位于 [`base/common_model_runtime.py`](../base/common_model_runtime.py)。

每个推理 step 的处理过程如下：

1. 在所有 MoE gate 上注册 pre-hook，捕获当前 token 的 gate 输入。
2. 对源层 `s` 和目标层 `t=s+ahead`，把源层 hidden state 输入目标层 gate。
3. 得到目标层的预测专家 Top-K。
4. 通过目标层正常 forward 的输出取得真实专家 Top-K。
5. 计算预测集合与真实集合的重合程度。
6. 按 source layer、target layer、ahead、sample 等维度聚合。

为兼容大型模型的 CPU/disk offload，代码还支持从 Accelerate hook 中取得 gate 权重，并通过 `F.linear` 手工计算 router logits。gate 权重会缓存在 CPU，避免反复触发完整的 offloaded gate forward。

当前支持或已适配的模型家族包括：

- DeepSeek-V2-Lite / DeepSeek-V2；
- DeepSeek-V4-Flash；
- Mixtral-8×7B / Mixtral-8×22B；
- Qwen3 MoE；
- 通用 MoE gate 发现路径。

## 3. 数据与主要口径

已完成的主实验使用相同的 ShareGPT 数据源：

```text
ShareGPT_V3_unfiltered_cleaned_split.json
```

主要设置为：

- 样本数：前 50 条；
- 最大输入长度：1024 tokens；
- 每个样本生成：64 tokens；
- 推理精度：BF16；
- 主实验不量化；
- 数据不 shuffle；
- 对话保留到最后一个 user turn；
- 优先使用模型 chat template。

当前默认不启用 `stop_on_eos`，因此完整 run 中每个样本固定记录 64 个推理 step，包括 prefill 末 token 对下一个 token 的预测。

主要指标包括：

- `recall_at_pred_topN`：预测前 N 个专家覆盖真实 Top-K 专家的比例；
- `weighted_recall`：按照真实 router score 加权的召回率；
- `top1_hit`：真实第一专家是否出现在预测集合中；
- `exact_at_topk`：预测集合是否与真实集合完全一致；
- `jaccard_at_topk`：预测集合与真实集合的 Jaccard 相似度；
- `a_star_tau`：recall 不低于阈值 `tau` 时记录到的最大 ahead；
- 每层线性衰减斜率和指数拟合半衰期。

跨模型对比时，各模型使用自身的路由 Top-K，因此不同 `E`、`k` 下的绝对 recall 不是完全同质的指标。主横轴应优先采用：

```text
ahead_norm = ahead / (n_moe_layers - 1)
```

完整协议见 [`prefetch_cross_model_characterization.md`](prefetch_cross_model_characterization.md)。

## 4. 已完成实验

| 模型 | MoE 层数 | 专家数 E | 路由 k | Recall@k，ahead=1 | Recall@k，最大 ahead | 线性斜率（百分点/层） | a*(0.6) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V2-Lite | 26 | 64 | 6 | 0.812 | 0.297 | -1.91 | 5 |
| Qwen3-30B-A3B | 48 | 128 | 8 | 0.872 | 0.239 | -1.02 | 13 |
| Mixtral-8×7B | 32 | 8 | 2 | 0.851 | 0.344 | -1.42 | 8 |
| Mixtral-8×22B | 56 | 8 | 2 | 0.848 | 0.316 | -0.77 | 11 |

上述数字采用各模型完整 ahead 曲线的口径。对应汇总报告包括：

- [`sharegpt50_ds_qwen_mixtral/comparison.md`](../reports/prefetch_characterization/sharegpt50_ds_qwen_mixtral/comparison.md)；
- [`mixtral_8x22b_only/comparison.md`](../reports/prefetch_characterization/mixtral_8x22b_only/comparison.md)。

### 4.1 直接结论

1. **短期专家路由具有较强可预测性。** 四个模型在 `ahead=1` 时的 Recall@model-k 均达到约 81%–87%。
2. **预测能力随 ahead 增大而衰减。** 各模型总体呈较清晰的下降趋势，说明训练自由 gate reuse 更适合短窗口预取。
3. **weighted recall 通常高于集合 recall。** 被漏掉的专家往往具有较低的真实路由权重，因此单纯计算专家集合重合会低估已覆盖的路由质量。
4. **更深模型具有更长的原始层数窗口，但未表现出统一的归一化规律。** Mixtral-8×22B 的每层衰减速度慢于 8×7B，但归一化到总 MoE 深度后，不能直接得出模型规模越大、可用预取窗口占比越大的结论。
5. **不同架构均存在该信号。** 该现象不局限于 Mixtral，在 DeepSeek 和 Qwen MoE 上同样成立。

### 4.2 数据切片稳定性

DeepSeek-V2-Lite 还运行了 ShareGPT 第 50–99 条样本，用于与前 50 条样本对照。

两条 Recall@6 ahead 曲线在 25 个 ahead 上的：

- 平均绝对差：`0.0062`；
- 最大绝对差：`0.0222`，出现在 `ahead=25`。

这说明主要衰减结论对当前两个 50 样本切片较稳定；但它仍不是跨数据集或跨任务稳定性的证明。

## 5. 大模型扩展与系统探索

### 5.1 Mixtral-8×22B

Mixtral-8×22B 使用 5 张 A100、Transformers/Accelerate 自动切分，成功完成 50 个样本：

- 56 个 MoE 层；
- ahead 扫描 `1..55`；
- 共记录 4,928,000 个 source-target-token 预测对；
- 总运行时间约 2,489 秒。

该实验验证了统一采集框架能够扩展到约 281 GB BF16 权重的模型。

### 5.2 完整 DeepSeek-V2

完整 DeepSeek-V2 约 441 GB，实验链包含模型分片下载、7 GPU 加载、有限 CPU spill 和完成后的五模型统一刻画。

探索过程中依次遇到：

1. 55 个 checkpoint shard 的完整性与断点续传；
2. 模型没有完全驻留 CUDA；
3. 对 offloaded gate 直接 forward 时出现 CUDA illegal memory access；
4. 改用 gate 权重手工计算后可继续采集；
5. 最新 run 完成约 12 个样本后，因 GPU 上存在其他显存占用而 OOM。

当前保留了约 270 MB 的压缩原始记录，但没有产生 `metadata.json`、`overall_summary.json` 和正式 model card，因此不能作为已完成结果纳入跨模型表。

相关入口为 [`scripts/run_deepseek_v2_gate_ahead_multigpu.sh`](../scripts/run_deepseek_v2_gate_ahead_multigpu.sh)。

### 5.3 DeepSeek-V4-Flash：Transformers 路径

DeepSeek-V4-Flash 的权重采用 FP4/FP8 表示。A100 的计算能力为 SM80，Transformers 无法直接采用目标量化执行路径，会把权重反量化到 BF16，导致实际内存需求超过 500 GB，并需要大量 CPU/disk offload。

实验过程包括：

- 验证 5 GPU + CPU/disk offload 可以完成模型加载和单 token forward；
- 将最大输入长度从 1024 降到 256，以规避 eager CSA attention 一次申请约 32 GiB 显存；
- 成功进入 43 个 MoE 层、256 个 routed experts、Top-6 的 gate-ahead 采集；
- 第一个样本进度耗时约 24,769 秒，即约 6.9 小时；
- 因吞吐不可接受而手动停止。

这条路径说明实验在功能上可运行，但不适合作为完成 50 样本刻画的现实方案。

### 5.4 DeepSeek-V4-Flash：vLLM 路径

为避免 Transformers 的反量化与 offload 开销，还尝试了 vLLM 0.26：

1. 默认 PyPI wheel 会引入 CUDA 13.0 版本的 PyTorch，与当前 CUDA 12.8 驱动不兼容；
2. 改装 vLLM CUDA 12.9 wheel 后解决运行时版本问题；
3. DeepSeek-V4 必须显式设置 FP8 KV cache；
4. 约 155 GiB 权重能够成功加载；
5. 内存 profiling 阶段进入 DeepGEMM 后失败，报错为不支持当前硬件架构。

结论是官方 vLLM 0.26 的 DeepSeek-V4-Flash 路径不能运行在 A100/SM80 上。可行方向是：

- 使用 H100/B200；
- 等待或采用支持 SM80 的社区实现；
- 保留极慢的 Transformers/offload 路径，仅用于小规模 gate 分析。

详细记录见 [`runs/_vllm_dsv4_flash/RESULT.md`](../runs/_vllm_dsv4_flash/RESULT.md)。

## 6. 当前结果能说明什么

现有结果支持以下判断：

> 同一 token 的 MoE gate 输入在相邻或较近层之间保留了足够的路由相关信息，直接复用未来层 router 就能形成有效的训练自由专家预取信号。

它能够回答：

- 预测是否存在信号；
- 信号在不同模型上有多强；
- recall 随 ahead 如何衰减；
- 一个候选预取窗口大致应处于什么范围。

它尚不能回答：

- 预测专家是否能及时从 CPU/SSD 传到 GPU；
- 错误预取带来的带宽与缓存污染成本；
- 在有限 GPU expert cache 下的真实 hit rate；
- 与 LRU、Belady 或其他 predictor 相比的系统收益；
- 最优 ahead 是否真的等于某个 recall 阈值对应的 `a_star`；
- 端到端 TPOT、吞吐或延迟能改善多少。

因此，当前阶段应被称为**预测层刻画**，而不是已经完成的 MoE offloading 系统优化。

## 7. 统计与实现注意点

### 7.1 Full curve 的支持集变化

`ahead` 越大，可形成该距离的 source-target layer pair 越少。因此 `ahead_summary.csv` 中不同 ahead 的目标层支持集并不相同，full curve 同时混合了：

- 距离增大造成的真实衰减；
- 参与聚合的 source/target layer 发生变化。

### 7.2 Common-support 的样本范围

共同支持集用于固定 target layer 集合，但当前默认：

```text
a_ref = min(max_ahead, n_moe_layers - 1)
```

当实验扫描完整层深时，要求同一个 target 支持 `1..a_ref` 的所有 ahead，通常会把 eligible target 缩减到极少数，完整 horizon 下甚至可能只剩最深层。因此 common-support 适合辅助观察，但不应在未报告 eligible target 数量时单独作为强结论。

后续可考虑：

- 使用固定但较短的 `common_a_max`；
- 在 model card 中明确记录 eligible target 数量和列表；
- 同时报告 full、短窗口 common-support 和逐层分布。

### 7.3 `a_star` 的当前实现

当前实现实际计算：

```text
max { a | R(a) >= tau }
```

尽管函数注释提到 prefix monotonic eligibility，代码并未要求所有更小 ahead 都满足阈值。如果曲线局部反弹，`a_star` 可能高估连续可用窗口。

后续可同时报告：

- `a_star_any`：当前定义；
- `a_star_prefix`：从 ahead=1 开始连续满足阈值的最大位置。

### 7.4 拟合参数的解释

部分模型的指数拟合 `R²` 较低甚至为负，因此指数半衰期只能作为形状描述或外推参数，不能直接解释为真实可达预取深度。当前线性拟合在多数 full curve 上更稳定。

### 7.5 运行产物的一致性

DeepSeek-V2-Lite 的部分 model card 中 `run_dir` 仍记录重命名前的旧路径，但模型、数据和指标字段来自正确 run。正式归档前应重新生成 card，避免路径元数据不一致。

## 8. 建议的下一阶段

下一阶段应把“预测准确”连接到“系统上值得预取”。建议按以下顺序推进：

1. **短窗口稳健性**：增加样本量和数据集，重点评估 ahead `1..8/16`，避免把资源消耗在明显不可用的超远距离上。
2. **缓存价值曲线**：在固定 expert cache 容量下，对比 none、LRU、gate-reuse、oracle/Belady。
3. **错误成本建模**：测量错误预取引发的额外传输、缓存污染和真实 expert eviction。
4. **硬件标定**：测量单层计算槽时 `t_slot` 与单专家传输时间 `t_xfer`，得到能及时完成的最小 ahead 窗口。
5. **端到端 ahead 扫描**：以 TPOT、吞吐、P50/P99 latency 和 PCIe/NVLink 利用率决定 `a_sys_star`。
6. **预测器对照**：将训练自由 gate reuse 作为基线，再与轻量 MLP、历史 token 路由、相邻层复用等方法对比。
7. **执行语义验证**：区分 speculative prefetch、阻塞加载、双缓冲和单缓冲，避免只比较预测层指标。

最终需要验证的系统命题是：

```text
预测收益 × 及时到达概率
>
错误预取传输成本 + 缓存污染成本 + predictor 开销
```

只有该不等式在真实 workload 和硬件上成立，预测层的高 recall 才能转化为 MoE offloading 的端到端收益。

## 9. 当前状态

截至 2026-08-03：

- DeepSeek-V2-Lite、Qwen3-30B-A3B、Mixtral-8×7B、Mixtral-8×22B 的主实验已完成；
- DeepSeek-V2-Lite 的第二数据切片复现实验已完成；
- 完整 DeepSeek-V2 仅有部分原始记录，正式汇总未完成；
- DeepSeek-V4-Flash 的 Transformers 路径功能可行但速度不可接受；
- vLLM 路径受 A100/SM80 架构支持限制；
- 当前没有相关实验进程运行；
- 系统层字段 `p_miss_star`、`t_slot_ms`、`t_xfer_ms`、`a_sys_star` 和 `delta_tpot_idle_pct` 仍为空，代表下一阶段工作。
