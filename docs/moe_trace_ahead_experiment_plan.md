# ForeAct-MoE / MoE Trace Ahead 实验执行手册

## 0. 文档目标

本文档把 [`motivation/故事_final.md`](motivation/故事_final.md) 中的 ForeAct-MoE 候选故事转换为可执行实验。M0–M4 保留为已完成的历史基础；从本次修订开始，主线不再是“GateAhead 是否更准”，而是先验证同一 forecast-driven 动作的边际价值是否会随系统压力改变符号，以及不同动作是否存在可迁移的适用边界。

```text
forecast 是否包含可用信息
→ 在统一资源约束下，不同动作的边际价值是否随系统状态变化
→ 同一动作是否存在显著正/负价值区域
→ 归一化边界能否跨 workload/model 复现
→ 在线 controller 能否逼近各区域最佳固定动作和受约束 oracle
→ 是否能降低真实 offloading 的 stall/TPOT，且收益大于控制开销
```

本文档覆盖三类证据，三者必须分开命名和报告：

1. **Trace-driven characterization**：使用作者 expert-ID trace 和自采 route trace，在统一 forecast、容量、带宽、release-time 与 speculative-transfer 约束下刻画 action-value surface。
2. **Forecast Adapter 消融**：比较 Popularity、History、Transition、GateAhead、learned 或 oracle forecast。GateAhead 是可替换输入信号，不再承担论文核心新颖性。
3. **真实 offloading 执行**：标定成本模型，实现 output-preserving runtime，验证相图、controller 和 simulator 能否转化为真实 TPOT、尾延迟、吞吐与传输收益。

> 边界：作者 trace 只有 expert IDs，没有 hidden state、router logits、route scores、prompt 和硬件时间。它可以支持离散 forecast 与参数化动作价值分析，但不能直接产生 GateAhead、KV pressure 或真实硬件时间。参数化模拟只能报告 normalized layer slots，不能标注为真实 TPOT。

> 数据纪律：M4 的 70-request test 已经释放，只能作为冻结的既有证据。Track A 的坐标、阈值、controller 和 Go/No-Go 决策不得继续在该 test 上开发；开发使用 validation/新 subject，最终边界使用新的 workload/model holdout。

---

## 1. 当前状态与路径

### 1.1 仓库

```text
/mnt/home/slliu/llf/mixtral-offload
```

进入仓库：

```bash
cd /mnt/home/slliu/llf/mixtral-offload
```

### 1.2 当前数据

```text
data/moe_expert_selection_trace/
└── Qwen/
    └── Qwen3-235B-A22B-FP8/
        └── Chinese-SimpleQA/
            └── 中华文化/
                ├── 0.json
                ├── 1.json
                └── ...
```

绝对路径：

```text
/mnt/home/slliu/llf/mixtral-offload/data/moe_expert_selection_trace/Qwen/Qwen3-235B-A22B-FP8/Chinese-SimpleQA/中华文化
```

已验证的 Pilot 数据：

| 项目 | 数值 |
|---|---:|
| request 数 | 50 |
| prefill token 数 | 939 |
| decode token 数 | 6,340 |
| MoE 层数 | 94 |
| routed experts / layer | 128 |
| model top-k | 8 |
| token-layer events | 684,226 |
| expert activations | 5,473,808 |
| 坏文件、缺层或 null | 0 |

48 个 request 达到 128 个 decode token；其余两个分别包含 94 和 102 个 decode token。prefill 长度为 7–63。

### 1.3 可选 GateAhead Forecast Adapter 入口

- 实验入口：[`../base/run_hidden_state_unified_suite.py`](../base/run_hidden_state_unified_suite.py)
- 输出 schema：[`hidden_state_unified_schema.md`](hidden_state_unified_schema.md)
- 跨模型刻画：[`prefetch_cross_model_characterization.md`](prefetch_cross_model_characterization.md)

现有核心规则：

\[
\hat E_{i,t}=\operatorname{TopK}(G_t(h_{i,s})),\qquad t=s+a
\]

作者 trace 不包含公式中的 `h_source`，因此不能替代上述入口。

GateAhead records 可以并行转换到统一 ForecastTicket/event schema，但它只是 forecast-source 消融，不再阻塞 Track A，也不再作为继续系统主线的先决条件。

### 1.4 当前冻结结论与执行分支

M4 已在完整 326-request Qwen Chinese-culture subject 上完成：199 train、57 validation、70 test，参数在 test 释放前冻结，37 项测试通过。所有时间均为 normalized layer slots。

当前冻结结论：

- History retention 是主要收益来源；
- Full manager 明显优于 isolated prefetch；
- B16 主结果没有通过增加总 H2D 相对 LRU 换取收益；
- Transition forecast 只提供较小增量；
- Hybrid 和 layer-adaptive 没有跨 cache regime 稳定改善 normalized TPOT；
- 现有结果支持“forecast quality 不等于 action value”的动机，但尚未证明同一动作价值正负反转。

当前执行分支是 **Track A-first**。旧 M5 GateAhead 接入降为并行 Adapter 工作，不得取代动作价值表面的首要验证。

A0 冻结产物位于 `runs/trace_ahead/foreact_a0_v1/`：

- `M4_TEST_RETIREMENT.json`；
- `A_HOLDOUT_MANIFEST.json`；
- `TRACK_A_PREREGISTRATION.md`；
- `A0_FREEZE_MANIFEST.json`。

---

## 2. 术语与在线信息约束

### 2.1 两类 ahead

必须在代码、图表和论文中区分：

- **layer-ahead**：同一 token 内，从 source layer 预测 target layer，`ahead = target_layer - source_layer`。这是 GateAhead 的 ahead。
- **token-history**：用当前 request 的历史 token 路由预测当前 token。它是辅助信号，不是 layer-ahead。

### 2.2 路由需求

对 request `r`、token `i`、layer `l`：

\[
R_{r,i,l}=\{e_1,\ldots,e_8\}.
\]

缓存对象必须使用二元键：

```text
(layer_id, expert_id)
```

不同 layer 中同号 expert 是不同权重，禁止只用 `expert_id` 作为缓存键。

### 2.3 预测可用时间

为了避免 oracle 泄漏，每种信号只能在真实在线可用后参与决策：

| 信号 | 最早可用时间 |
|---|---|
| Static Popularity | request 开始前 |
| Prefill Popularity | 当前 request prefill 完成后 |
| Last-token / token-history | 上一个 decode token 对应层路由完成后 |
| Cross-layer Transition | 当前 token 的 source router 输出后 |
| GateAhead | 当前 token 的 source gate input 到达后 |
| Oracle | 仅作上界，不属于可部署方法 |

Transition 与 GateAhead 的触发点存在细小差别。系统模拟器必须记录 predictor release time；不能假设所有预测都在 token 开始时可用。

---

## 3. 最终代码与产物布局

按以下结构实现，避免把原始数据、模型参数、预测结果和系统结果混在一起：

```text
mixtral-offload/
├── data/
│   └── moe_expert_selection_trace/          # 原始作者 trace，只读
├── configs/
│   └── trace_ahead/
│       ├── pilot_qwen_zhculture.yaml
│       ├── qwen_zhculture_full.yaml
│       ├── cross_subject.yaml
│       └── cross_model.yaml
├── scripts/
│   ├── index_moe_trace.py
│   ├── split_moe_trace.py
│   ├── evaluate_trace_predictors.py
│   ├── simulate_trace_prefetch.py
│   └── summarize_trace_experiments.py
├── trace_ahead/
│   ├── schema.py
│   ├── loader.py
│   ├── predictors.py
│   ├── calibration.py
│   ├── future_use.py
│   ├── simulator.py
│   ├── policies.py
│   └── metrics.py
└── runs/
    └── trace_ahead/<run_name>/
        ├── config.snapshot.yaml
        ├── environment.json
        ├── dataset_manifest.json
        ├── split_manifest.json
        ├── validation_report.json
        ├── predictor_summary.csv
        ├── target_layer_ahead_summary.csv
        ├── request_summary.csv
        ├── simulator_summary.csv
        ├── bootstrap_ci.csv
        ├── raw_records.jsonl.gz
        └── figures/
```

上述脚本是目标接口；在对应 Milestone 实现前，命令属于执行规范而不是当前已存在接口。

---

## 4. Phase 0：环境与数据验收

### 4.1 环境检查

```bash
cd /mnt/home/slliu/llf/mixtral-offload

which python
python --version
which hf
hf auth whoami
df -h /mnt/home/slliu/llf
```

虚拟环境与 Hugging Face 账号是两个维度。提示符中同时出现 `(kt-env) (kosmo-env)` 只表示嵌套环境，不表示两个 HF 账号同时生效。

### 4.2 当前文件检查

```bash
TRACE_DIR='data/moe_expert_selection_trace/Qwen/Qwen3-235B-A22B-FP8/Chinese-SimpleQA/中华文化'

find "$TRACE_DIR" -maxdepth 1 -type f -name '*.json' | wc -l
du -sh "$TRACE_DIR"
```

Pilot 预期为 50 个 JSON、约 139 MiB。

### 4.3 Schema 验收规则

每个 JSON 必须满足：

1. 顶层是非空 list。
2. `trace[0]` 是 prefill；`trace[1:]` 是 decode。
3. 每个 step 是 layer-id 到 expert matrix 的 dict。
4. layer keys 可以排序成连续 `0..L-1`。
5. 同一模型所有 request 的 `L` 相同。
6. prefill 每层 shape 为 `[input_tokens, top_k]`。
7. decode 每层 shape 为 `[1, top_k]`。
8. 每个 expert ID 满足 `0 <= id < num_experts`。
9. 一个 token 的 top-k 内无重复 expert。
10. 不修改原始 JSON。

目标命令：

```bash
python scripts/index_moe_trace.py \
  --input-dir "$TRACE_DIR" \
  --output runs/trace_ahead/qwen_zhculture_pilot/dataset_manifest.json \
  --strict
```

验收条件：

```text
invalid_json = 0
schema_errors = 0
layer_count = 94
num_experts = 128
top_k = 8
```

---

## 5. Phase 1：数据扩展与冻结

### 5.1 Pilot

当前 50 request 只用于：

- parser 和 schema 开发；
- predictor 正确性测试；
- simulator 单元测试；
- 生成第一批趋势图。

禁止把 Pilot test 结果作为最终论文数字。

### 5.2 完整 subject

`中华文化` 目录共有 326 个 JSON，约 0.877 GiB。使用目录 API 下载可以避免 `hf download --include` 扫描整个十万文件仓库：

```bash
python - <<'PY'
from pathlib import PurePosixPath
from huggingface_hub import HfApi, hf_hub_download

repo = "core12345/MoE_expert_selection_trace"
subject = "Qwen/Qwen3-235B-A22B-FP8/Chinese-SimpleQA/中华文化"
local_dir = "data/moe_expert_selection_trace"

api = HfApi()
files = [
    item.path
    for item in api.list_repo_tree(
        repo_id=repo,
        repo_type="dataset",
        path_in_repo=subject,
        recursive=False,
    )
    if item.path.endswith(".json")
]
files.sort(key=lambda p: int(PurePosixPath(p).stem))

print(f"downloading {len(files)} files")
for index, filename in enumerate(files, 1):
    print(f"[{index}/{len(files)}] {filename}")
    hf_hub_download(
        repo_id=repo,
        repo_type="dataset",
        filename=filename,
        local_dir=local_dir,
    )
PY
```

重复运行会复用已下载文件。

### 5.3 跨 subject 和跨模型

最终数据按照以下顺序扩展：

1. Qwen3-235B / Chinese-SimpleQA / 中华文化完整 subject；
2. Qwen3-235B 的 3–5 个不同领域 subject；
3. 四个模型共同拥有的 MMLU subject 交集；
4. Qwen、DeepSeek、Llama、Kimi 的共同 workload；
5. 资源允许时扩大每个模型的 request 数。

跨模型数据必须先生成 manifest，确认每个模型的 layer 数、expert 数、top-k 和 request 数，禁止硬编码 Qwen 的 `94/128/8`。

### 5.4 数据冻结

每次正式实验记录：

- 数据集 repo 和 revision；
- 相对文件路径列表；
- 每个文件 SHA-256；
- 文件数和总字节数；
- schema 推断结果；
- manifest SHA-256。

manifest 生成后，正式 run 不再隐式扫描目录，必须读取冻结的路径列表。

---

## 6. Phase 2：确定性数据切分

### 6.1 原则

必须按 request 切分，不能按 token 或 token-layer event 随机切分。相邻 token 高度相关，按 token 切分会造成严重泄漏。

### 6.2 Pilot 切分

```text
train      30 requests
validation 10 requests
test       10 requests
```

### 6.3 正式切分

```text
train      60%
validation 20%
test       20%
```

推荐使用相对路径 SHA-256 做固定分桶，而不是依赖 Python `hash()`：

```text
bucket = int(sha256(relative_path).hexdigest(), 16) % 10
0..5 → train
6..7 → validation
8..9 → test
```

目标命令：

```bash
python scripts/split_moe_trace.py \
  --manifest runs/trace_ahead/qwen_zhculture_pilot/dataset_manifest.json \
  --method sha256-bucket \
  --ratios 0.6,0.2,0.2 \
  --output runs/trace_ahead/qwen_zhculture_pilot/split_manifest.json
```

### 6.4 防泄漏规则

- Static Popularity 只用 train。
- Transition table 只用 train。
- 平滑系数、历史窗口、融合权重、calibrator、layer-adaptive ahead 只用 validation。
- test 只运行一次冻结策略。
- Prefill-Popularity 可以使用当前 test request 自身的 prefill，因为它属于在线可用信息。
- Oracle 不能参与任何参数选择。

---

## 7. Phase 3：离散 Predictor

所有 predictor 输出统一为：

```json
{
  "request_id": "...",
  "token_index": 0,
  "release_layer": 10,
  "target_layer": 18,
  "ahead": 8,
  "predicted_experts": [1, 7, 23, 45],
  "scores": [0.8, 0.6, 0.4, 0.3],
  "predictor": "transition",
  "release_time": null,
  "deadline": null
}
```

### 7.1 Baselines

#### Random

从 `0..E-1` 中无放回采样 `prefetch-k` 个 expert。固定随机种子。Random 只用于 sanity check。

#### Static Popularity

在 train 上按 target layer 统计：

\[
P(e\mid l)=\frac{\operatorname{count}(e,l)+\alpha}{N_l+\alpha E}.
\]

#### Prefill Popularity

对当前 request 的 prefill，按 target layer 统计 expert 激活频率。它在 decode 开始前冻结。

#### Last-token

\[
\hat E_{r,i,l}=R_{r,i-1,l}.
\]

第一个 decode token 使用 prefill 最后一个 token 的同层路由，另做“第一个 token 不预测”的消融。

#### Decayed token history

对最近 `w ∈ {1,2,4,8}` 个 token 使用指数衰减：

\[
S(e)=\sum_{j=1}^{w}\lambda^{j-1}\mathbb{1}[e\in R_{i-j,l}].
\]

`w` 和 `lambda` 只在 validation 选择。

### 7.2 Cross-layer Transition

对每个 `(source_layer, target_layer)` 学习 expert 共现：

\[
P(e_t\mid e_s,s,t).
\]

给定 source expert 集合 `E_s`，target expert 得分可采用：

```text
mean:    mean_e_s P(e_t | e_s)
sum:     sum_e_s  P(e_t | e_s)
max:     max_e_s  P(e_t | e_s)
logsum:  sum_e_s log(P(e_t | e_s) + eps)
```

聚合方式和平滑系数在 validation 选择。主结果必须包括论文式 Transition，不得只报告我们改进后的 Hybrid。

### 7.3 Hybrid

融合以下信号：

```text
Static Popularity
 Prefill Popularity
 Decayed token history
 Cross-layer Transition
 GateAhead（仅自采 hidden-state 数据）
```

第一版使用可解释的线性融合：

\[
S(e)=\sum_m w_m\tilde S_m(e),\qquad w_m\ge 0,\quad\sum_m w_m=1.
\]

所有输入 score 先在 validation 上校准或归一化。后续可以加入 logistic regression 或 isotonic calibration，但必须同时报告无训练的简单融合基线。

### 7.4 Oracle

Oracle 直接使用真实 target experts，只表示预取和缓存系统上界。输出、图例和表格中统一写作：

```text
Oracle-Future-Route
```

禁止写作 `GateAhead-Oracle`，以免混淆。

### 7.5 Predictor 扫描空间

Pilot：

```text
ahead      = 1,2,4,8,16
prefetch-k = 1,2,4,8
phase      = decode
```

正式 Qwen run：

```text
ahead      = 1,2,4,8,16,24,32,48
prefetch-k = 1,2,4,8
phase      = decode
```

只评估满足 `source_layer + ahead < num_layers` 的 pair。ahead 曲线应同时报告 full support 和 common target-layer support，避免大 ahead 因支持层变少而产生聚合偏差。

目标命令：

```bash
python scripts/evaluate_trace_predictors.py \
  --config configs/trace_ahead/pilot_qwen_zhculture.yaml \
  --manifest runs/trace_ahead/qwen_zhculture_pilot/dataset_manifest.json \
  --split-manifest runs/trace_ahead/qwen_zhculture_pilot/split_manifest.json \
  --predictors random,static,prefill,last_token,token_history,transition,hybrid,oracle \
  --ahead 1,2,4,8,16 \
  --prefetch-k 1,2,4,8 \
  --phase decode \
  --output-dir runs/trace_ahead/qwen_zhculture_pilot/predictors
```

---

## 8. Phase 4：预测指标与层异质性

### 8.1 主指标

真实 target top-k 为 8，预测预算为 `p`：

\[
\operatorname{Recall@p}=\frac{|P_p\cap R|}{|R|},
\]

\[
\operatorname{Precision@p}=\frac{|P_p\cap R|}{p},
\]

\[
\operatorname{Jaccard}=\frac{|P_p\cap R|}{|P_p\cup R|}.
\]

同时记录：

- Any-hit；
- Exact match（仅 `p=8` 有主要意义）；
- useless prediction ratio；
- predictor latency；
- predictor state/memory。

### 8.2 当前 trace 不支持的指标

作者 trace 没有 route scores，因此：

- 不报告 weighted recall；
- 不报告 true-score entropy；
- 不把 expert 列表顺序默认解释为严格 score rank；
- Top-1 指标只有在额外验证作者保存顺序语义后才能使用。

### 8.3 Ahead 衰减

输出：

```text
ahead_summary.csv
target_layer_ahead_summary.csv
source_target_pair_summary.csv
common_support_ahead_summary.csv
```

计算：

\[
R(a)=\operatorname{mean}\operatorname{Recall@K},
\]

以及阈值深度：

\[
a^*(\tau)=\max\{a:R(a)\ge\tau\}.
\]

### 8.4 层异质性

对每个 target layer，validation 上选择：

```text
best_ahead_accuracy[layer]
best_ahead_timely[layer]
best_prefetch_k[layer]
```

test 比较：

- Uniform-ahead：所有 target layer 使用相同 ahead；
- Layer-adaptive-ahead：逐层冻结 validation 最优 ahead；
- Oracle-ahead：在 test 上知道未来，只作上界。

只有 Layer-adaptive 在 test 上以 paired CI 显著优于 Uniform，才能声称层异质性具有系统价值。

### 8.5 必备图

```text
recall_by_ahead.png
recall_by_ahead_and_prefetch_k.png
target_layer_ahead_heatmap.png
best_ahead_by_target_layer.png
transition_vs_history.png
hybrid_ablation.png
```

---

## 9. Phase 5：Trace-driven 内存模拟器

### 9.1 模拟范围

第一版限定：

- batch size = 1；
- decode-only；
- 每层 routed experts 等大小；
- shared experts 固定驻留，不计入动态 cache；
- 一个 token 的 target MoE 计算必须等待所需 routed experts ready；
- demand load 优先于 prefetch；
- 相同 `(layer, expert)` 的 in-flight copy 合并。

扩展版加入 prefill、连续 batching 和多请求 round-robin。

### 9.2 Simulator 状态

每个 cache entry：

```text
key = (layer_id, expert_id)
size_bytes
resident
in_flight
ready_time
last_used_time
admit_time
predicted_deadline
future_use_probability
next_use_time
```

全局状态：

```text
current_time
cache_capacity_bytes
resident_bytes
copy_engines
copy_queue
bandwidth_bytes_per_s
fixed_copy_latency_s
layer_compute_time[layer]
```

### 9.3 单层事件顺序

```text
1. source gate input/output 到达
2. predictor 在其合法 release time 产生预测
3. policy 计算 FutureUse
4. admission 判断是否接受
5. 接受的 expert 进入 H2D queue
6. 模拟 source 到 target 之间的 layer compute
7. 到达 target layer，查询全部 required experts
8. resident/ready → hit
9. in-flight 但未 ready → 等待并计入 late-prefetch stall
10. 完全未请求 → demand load 并计入 miss stall
11. 执行 target layer
12. 更新 reuse、LRU、FutureUse 和 eviction 状态
```

### 9.4 Timely hit

\[
\operatorname{TimelyHit}(e)=
\mathbb{1}[e\in P]
\mathbb{1}[e\in R]
\mathbb{1}[t_{ready}(e)\le t_{demand}(e)].
\]

区分：

- correct and timely；
- correct but late；
- wrong but transferred；
- predicted but rejected by admission；
- duplicate prediction merged into in-flight copy。

### 9.5 Stall

一个 target layer 所有 required experts ready 后才能开始 MoE 计算：

\[
t_{start}=\max(t_{demand},\max_{e\in R}t_{ready}(e)),
\]

\[
t_{stall}=t_{start}-t_{demand}.
\]

### 9.6 时间模型 A：归一化模拟

在没有 Qwen3-235B 实机标定时，使用 expert-unit 和 layer-slot：

```text
one layer compute = 1 slot
one expert transfer = rho slots
```

扫描：

```text
rho = 0.25,0.5,1,2,4,8
copy_engines = 1,2
queue_depth = 1,2,4,8,unlimited
```

归一化结果回答趋势和策略鲁棒性，不能写成真实毫秒 TPOT。

### 9.7 时间模型 B：硬件标定

真实标定需要：

1. routed expert 权重字节数；
2. pinned CPU 到 GPU 的单 expert copy 时间；
3. 不同并发 copy 数下的有效带宽；
4. 每层 gate、attention、expert compute 时间；
5. predictor latency；
6. demand 与 prefetch 竞争时的 copy queue 行为。

标定命令和硬件信息必须写入 run 目录。作者 trace 上若无法运行 Qwen3-235B，只报告参数化模拟；真实绝对结果放在我们可运行的模型上。

### 9.8 Cache 容量

主扫描使用总 routed expert 权重比例：

```text
cache_fraction = 0.05,0.10,0.20,0.40,0.60
```

同时记录实际 bytes 和 expert-unit 数。跨模型主比较使用 fraction，不能使用相同 expert 个数。

### 9.9 Cache 组织

主结果：全局 cache，key 为 `(layer, expert)`。

消融：

- per-layer 固定 partition；
- global LRU；
- static popular residency；
- global FutureUse-aware cache。

### 9.10 Policies

按以下顺序实现并冻结：

```text
P0 DemandOnly-NoCache
P1 LRU-Demand
P2 LFU/Static-Popularity
P3 LRU + Isolated Prefetch
P4 P3 + Prediction-Aware Admission
P5 P4 + Future-Aware Eviction
P6 P5 + Deadline/Bandwidth Scheduler
P7 Full FutureUse Manager
P8 Oracle-Future-Route
P9 Belady（可实现时）
```

### 9.11 FutureUse

统一表示：

```text
FutureUse(layer, expert) = {
  probability,
  expected_use_time,
  deadline,
  confidence,
  source,
  expiry_time
}
```

Policy 使用它决定：

- residency；
- admission；
- prefetch；
- copy queue priority；
- eviction；
- prediction expiry。

目标命令：

```bash
python scripts/simulate_trace_prefetch.py \
  --config configs/trace_ahead/pilot_qwen_zhculture.yaml \
  --trace-manifest runs/trace_ahead/qwen_zhculture_pilot/dataset_manifest.json \
  --split-manifest runs/trace_ahead/qwen_zhculture_pilot/split_manifest.json \
  --prediction-dir runs/trace_ahead/qwen_zhculture_pilot/predictors \
  --split test \
  --policies demand,lru,static,prefetch,admission,eviction,scheduler,full,oracle \
  --cache-fractions 0.05,0.10,0.20,0.40 \
  --rho 0.25,0.5,1,2,4,8 \
  --copy-engines 1,2 \
  --output-dir runs/trace_ahead/qwen_zhculture_pilot/simulator
```

---

## 10. ForeAct 完整实验矩阵

E0–E6 保留为 M0–M4 已建立的数据、predictor、simulator 和 manager 基础，不再单独承担论文核心结论。当前主线从 E7/Track A 开始：先固定 forecast 比较动作，再验证 forecast source 的增量。禁止用“更换 forecast 的同时更换动作策略”来证明动作选择收益。

### E0：数据质量

目的：证明 trace 可安全回放。

输出：request 数、token 数、layer 数、top-k、expert 范围、坏文件和 shape 异常。

通过条件：正式数据 `schema_errors = 0`；否则隔离异常文件并报告，禁止静默跳过。

### E1：路由基础特征

统计：

- 逐层 expert frequency / entropy；
- prefill 与 decode 分布差异；
- 相邻 token overlap；
- 相隔 `1/2/4/8` token overlap；
- source-target layer overlap；
- reuse distance；
- 每 request 热点稳定性。

目的：确认三类信号确实存在，并决定 predictor 搜索空间。

### E2：离散 Predictor

比较：

```text
Random
Static Popularity
Prefill Popularity
Last-token
Decayed History
Cross-layer Transition
Hybrid
Oracle-Future-Route
```

控制相同 prefetch-k 和相同测试事件。

### E3：Ahead 与层异质性

比较：

```text
Uniform-ahead
Layer-adaptive-ahead
Oracle-ahead
```

回答“不同层是否具有不同最佳预测深度”，并将普通 recall 转换为 timely recall。该实验是 forecast characterization，不再预设 layer-adaptive 必然降低 TPOT；M4 已表明 timely-hit 提升可能无法转化为系统收益。

### E4：相同传输预算下的系统收益

固定每 token 或每时间窗允许的 prefetch bytes，比较：

- timely cache hit；
- demand loads；
- demand stall；
- useless H2D bytes；
- cache pollution。

所有主结论必须有 equal-byte-budget 版本。

### E5：Manager 组件消融

```text
Prefetch only
+ Admission
+ Future-aware Eviction
+ Deadline Scheduler
Full FutureUse
```

回答贡献是否超出“提前发起几个 copy”。M4 结果作为 preliminary evidence；Track A 中必须把这些机制重新整理为状态条件动作计划，而不是把 admission、prefetch、eviction 当作彼此互斥动作。

### E6：信号消融

```text
Prefill only
Token-history only
Transition only
GateAhead only（自采数据）
Prefill + History
Prefill + Transition
Transition + GateAhead
Full Hybrid
```

回答多时间尺度信号是否互补。

### E7 / Track A：Forecast-to-Action Value Surface

固定同一 forecast 和相同 route events，比较：

```text
Demand / LRU
Fixed Retain
Fixed Prefetch
Fixed Admit + Prefetch
Stream-and-Evict
现有 Full Manager（仅作固定组合策略）
Oracle Forecast + Fixed Action
```

原始扫描维度：

- batch/concurrency；
- cache fraction：2% / 5% / 10% / 20% / 40%；
- transfer/compute ratio；
- copy engine 数与 queue depth；
- KV pressure / expert 可用 HBM；
- predictor latency、precision/coverage 与 prefetch budget。

主图不能只使用原始参数网格，必须转换为以下归一化压力坐标：

```text
transfer_pressure = T_xfer / T_usable
capacity_pressure = active_expert_working_set_bytes / expert_HBM_budget_after_KV
volume_pressure = candidate_transfer_bytes / serviceable_bytes_before_deadline
queue_pressure = queued_service_time / remaining_deadline
forecast_quality = calibrated precision / coverage
```

其中：

```text
T_usable = T_target - T_release - T_predict - T_control
```

主要目标是在预先声明的总 H2D 上限、相同 cache 和物理带宽下最小化 normalized demand stall/TPOT。次要结果报告 latency–H2D–memory Pareto frontier。不同 Pareto 点不能写成明确胜负。

Track A 分为两阶段：

1. **A-dev**：仅使用 validation/新开发 subject 选择扫描范围、坐标、阈值和图形协议；
2. **A-holdout**：在未参与开发的新 workload 或模型上冻结复现边界。

M4 test 不参与 A-dev 或 A-holdout。

### E8：跨 workload

固定 forecast、动作定义、归一化坐标和统计协议，在多个 subject 上重复 E7。报告每个 workload、宏平均、符号反转区域及边界漂移，禁止只挑最好 subject。至少一个 workload 必须作为完全未调参的 A-holdout。

### E9：跨模型

对 Qwen、DeepSeek、Llama、Kimi 使用相同协议：

- predictor 曲线主横轴用 normalized ahead，action surface 使用 E7 的 normalized pressure；
- cache 使用相同 fraction；
- 传输使用 normalized `rho`；
- recall 使用模型自己的 top-k；
- 不直接比较不同 workload 的绝对 recall。

除 predictor 指标外，必须检验 E7 的归一化边界能否跨模型保持方向。若只能在每个模型上重新拟合任意边界，则不能声称获得可迁移 phase diagram。

### E10：Forecast Adapter 消融（GateAhead 为可选输入）

这一实验只能在我们的自采 hidden-state 数据上进行。必须满足：

- 相同模型；
- 相同 prompts；
- 相同生成结果；
- 相同 source-target pair；
- 相同 prefetch-k；
- 相同 cache 和传输预算。

比较：

```text
Transition
GateAhead
Transition + GateAhead
Oracle-Future-Route
```

E10 只回答 forecast source 是否改变 action-value surface、oracle gap 或 controller 上限。无论 GateAhead 是否优于 Transition，都不能把 hidden-state prediction 写成核心新颖性。若 GateAhead 没有稳定增量，删除其主结果地位，不影响 Track A 的 Go/No-Go。

### E11 / Track B–D：硬件标定、Controller 与真实执行

优先模型：

1. DeepSeek-V2-Lite；
2. Mixtral-8×7B；
3. Qwen3-30B-A3B；
4. 资源允许时扩展 Mixtral-8×22B。

比较：

```text
baseline offload
LRU
same forecast + Fixed Retain
same forecast + Fixed Prefetch
same forecast + Stream-and-Evict
same forecast + simple regime switch
same forecast + ForeAct controller
Oracle Forecast + Fixed Action
Offline Constrained Action Oracle
```

Track B 先测量 pinned DRAM→HBM、copy engine/queue、compute-copy overlap、cache lookup/victim selection 与 controller 开销；Track C 在小 trace 上实现受约束 action oracle 和在线 controller；只有 Track A 与 Track C 通过 Go 后，Track D 才投入完整策略优化。

最终报告：TTFT、平均/P50/P95/P99 TPOT、throughput、GPU memory、expert/KV footprint、request admission capacity、H2D bytes、copy queue、expert miss stall、predictor/controller overhead 和输出一致性。

---

## 11. 统一指标

### 11.1 Prediction

```text
Recall@K
Precision@K
Jaccard
Exact match
Any-hit
Predictor latency
Predictor memory/state
Calibration error / reliability curve
Coverage at fixed precision
```

Prediction 指标只解释 Forecast Adapter，不作为 ForeAct 主结论。动作比较必须固定 forecast；forecast 比较必须固定动作和资源。

### 11.2 Transfer

```text
Total H2D bytes
Useful prefetch bytes
Useless prefetch bytes
Correct-but-late bytes
Demand-load bytes
Rejected prefetch bytes
In-flight merged bytes
```

### 11.3 Cache

```text
Cache hit rate
Timely hit rate
Admission rejection rate
Cache pollution
Harmful eviction
Residency churn
Reuse distance
```

Harmful eviction 定义为：被 eviction 的 expert 在重新载入前发生使用，且当时存在更晚使用或不再使用的可替代 victim。

### 11.4 Performance

```text
Total simulated time
Demand stall time
Estimated TPOT
P50/P95/P99 token latency
Copy queue occupancy
Throughput
Controller overhead
TTFT（仅真实执行或硬件标定模型）
```

参数化模拟使用 normalized time，不得标注为真实 ms。

### 11.5 Action Value 与边界

```text
Paired marginal stall / normalized TPOT versus state-conditioned baseline
Positive / negative value sign with 95% CI
Best feasible fixed action under preregistered objective
Latency-H2D-memory Pareto membership
Boundary location and holdout drift
Controller regret to best fixed action and constrained oracle
Oracle gap recovered by controller
```

“价值反转”必须指同一 `forecast × action` 的 request-level paired delta 在两个实质区域分别显著为正和负；仅仅最优方法名称不同、timely-hit 改变或处于不同 Pareto 点都不算价值反转。

---

## 12. 公平性与统计规则

### 12.1 公平性

所有方法必须共享：

- 相同 manifest 和 split；
- 相同 request 顺序；
- 相同 cache 容量和初始状态；
- 相同 expert size；
- 相同 H2D 带宽和 copy engines；
- 相同 demand 优先级；
- 相同 prefetch-k 或相同 bytes budget；
- 相同 prediction release-time 语义；
- 相同随机种子。

ForeAct 主张还要求：

- 动作比较使用完全相同的 forecast records；
- 相同 KV reservation 和 expert 可用 HBM；
- 相同物理 bandwidth、copy engines、queue 规则和 demand correctness；
- 相同 speculative-transfer 上限，并报告 total H2D；
- 单一预注册主目标；若报告多目标，只能使用 Pareto 语言；
- A-dev 选择的坐标、阈值和区域定义在 A-holdout 前冻结；
- M4 test 不参与任何新的策略、阈值或 phase-boundary 选择。

### 12.2 统计单位

不能把几十万 token-layer events 当作独立样本。单请求重放的主统计单位为 request；并发重放使用预先固定的 request group 作为统计单位：

1. 每个 request 或固定 concurrent group 内先聚合指标；
2. 对相同 request/group 的策略差做 paired bootstrap；
3. 至少 1,000 次 bootstrap；
4. 报告 mean、median、paired difference 和 95% CI；
5. layer 图设置最小 support，并显示样本量。

Track A 网格包含大量 cell。确认性结论必须预注册主要区域或边界；探索性逐 cell 检验使用多重比较控制，并与未调参 holdout 的方向复现配对报告。不得从同一 test 网格挑出显著 cell 后称为 regime。

### 12.3 随机性

记录：

```text
split seed
random baseline seed
bootstrap seed
simulator tie-break seed
```

正式表格至少使用 3 个 simulator tie-break seeds；如果算法完全确定性，明确标注 deterministic。

---

## 13. 必备图表与主表

### 13.1 图

1. Figure 1：固定 forecast 下的 `action × normalized pressure` value surface；
2. 同一动作相对基线的正/负价值符号图及 95% CI/support；
3. best feasible action map，与 latency–H2D–memory Pareto map 分开；
4. A-dev 边界与新 workload/model holdout 边界叠加；
5. raw parameter 到 normalized pressure 的 collapse/迁移效果；
6. `T_xfer/T_usable` 与 residual stall；
7. useful / useless / late H2D bytes 和 queue delay；
8. Fixed Retain / Fixed Prefetch / Stream-and-Evict / simple switch；
9. 相同 forecast 下 Fixed Action vs ForeAct vs Action Oracle；
10. Belady / Oracle Forecast+Fixed Action / Offline Action Oracle 三上界；
11. controller regret 和 oracle gap recovered；
12. Forecast Adapter 消融，包括 GateAhead vs Transition（解释性）；
13. simulator predicted stall vs real measured stall；
14. 真实 runtime 的 TPOT/throughput–memory trade-off。

### 13.2 表

主表 A：Track A 价值符号、最佳固定动作、H2D 和 support。

主表 B：A-dev → A-holdout 边界迁移与跨 workload/model 泛化。

主表 C：相同 forecast/resource 下 Fixed Action、simple switch、ForeAct 和 constrained oracle。

主表 D：Forecast Adapter accuracy、calibration、开销及对 action surface 的影响。

主表 E：真实 TTFT/TPOT、尾延迟、throughput、H2D、expert/KV memory 和 controller overhead。

每张表必须明确：数据集、split、phase、top-k、ahead、cache fraction、时间模型和是否为 simulation。

---

## 14. Milestones 与验收门

### Historical M0–M4：已完成基础

- **M0**：Parser、manifest、schema validation；
- **M1**：离散 predictor、request-disjoint split、ahead/layer characterization；
- **M2**：Demand/LRU/isolated prefetch/copy queue/timely hit/stall；
- **M3**：Admission、Eviction、Deadline scheduler、History/Transition/Hybrid；
- **M4**：326-request subject，199/57/70 split，validation 冻结后释放 test，37 项测试通过。

M4 的结果只作为 preliminary/frozen evidence，不再承担新策略选择。

### F0：ForeAct 故事与协议冻结

交付：

- `motivation/故事_final.md` 的 Track A 前冻结版；
- 本执行手册的 Track A-first 修订；
- M4 test retirement 声明；
- action、baseline、主目标、资源约束和价值反转定义。

验收：故事、Go/No-Go、图表、指标与数据纪律无 GateAhead-first 冲突。

### F1 / A0：Simulator Capability 与 Action Contract

交付：

- 固定 forecast record / ForecastTicket schema；
- 状态条件 action contract：HBM retain/evict、DRAM bypass/admit+prefetch、可选 Flash bypass/stage；
- Fixed Retain、Fixed Prefetch、Stream-and-Evict 和 Full Manager 的精确定义；
- bounded queue、copy engine、predictor latency、KV reservation、batch/concurrency 的 capability audit；
- raw parameters → normalized pressure 的计算与单元测试。

验收：所有策略共享事件、forecast、release time、容量、带宽和 speculative-transfer 约束；`prefetch=0`、无限 cache、无限 bandwidth 等不变量继续成立。

### F2 / A-dev：动作价值表面开发

交付：

- validation/新开发 subject 上的完整 raw sweep；
- action marginal value、95% CI、support、Pareto map；
- 归一化压力坐标和候选边界；
- 预注册 A-holdout 协议与冻结哈希。

验收：不读取 M4 test 调参；探索性多重比较受控；能够区分符号反转、最佳动作变化和纯 Pareto 交换。

### F3 / A-holdout：Track A 生死门

交付：至少一个未参与开发的新 workload 或模型 holdout。

Go 验收：同一 `forecast × action` 存在显著正/负价值区域，最佳可行动作在统一目标下改变，且归一化边界在 holdout 上方向复现。

No-Go 验收：若简单固定策略几乎全域占优，或反转/边界不能通过 equal-budget、CI 与 holdout，则停止完整 controller 投资，转为负结果或特化问题。

### F4 / Track B：真实成本模型

交付：pinned DRAM→HBM 曲线、copy engine/queue、compute-copy overlap、cache lookup/victim selection、forecast/controller overhead；可选 Flash 标定独立进行。

验收：成本模型在独立测量上的 transfer completion 和 stall 误差达到预注册阈值；阈值必须在运行前写入 run manifest。

### F5 / Track C：Constrained Oracle 与 Controller

交付：Belady residency oracle、Oracle Forecast + Fixed Action、Offline Constrained Action Oracle、simple regime switch、ForeAct controller。

验收：相同 forecast/cache/bandwidth/byte 约束下，controller 稳定优于固定动作或在动态 regime 中接近各区域最佳固定动作，并回收预注册比例的 oracle gap；收益必须扣除 controller overhead。

### F6 / Track D：Output-Preserving Runtime

交付：单 GPU expert paging/cache、真实 release point、异步 copy/demand correction、expert/KV budget、per-request 日志和输出一致性测试。

验收：真实 TPOT/throughput 的方向与 simulator 一致；收益不依赖额外内存或额外传输预算；P95/P99、H2D、memory 和 overhead 完整报告。

### F7 / Track E：可选 Flash 分支

仅当工作集确实超过可用 DRAM，或场景明确限制 DRAM budget 时启动。若 Flash 只扩大可运行容量而不能改善相同 DRAM budget 下的性能/能效，则移出标题和主贡献。

### 并行 Sidecar：Forecast Adapter

GateAhead records 转换、GateAhead vs Transition 和其他 predictor 消融可以在 F1 后并行进行，但不得阻塞 F2/F3，也不得改变 ForeAct 的 Go/No-Go。它只回答 forecast source 如何改变价值表面和 oracle gap。

---

## 15. Go / No-Go 判据

### Track A Go：继续 ForeAct 主线

以下条件必须同时满足：

1. **Sign reversal**：同一 `forecast × action` 相对同一基线，在两个占比可观且相连的区域分别显著改善和恶化 request-level 主指标，95% CI 不跨 0；
2. **Action switch**：在相同资源和单一预注册目标下，最佳可行动作随区域改变，而非只发生 latency/H2D Pareto 交换；
3. **Transferability**：A-dev 的归一化边界至少在一个未调参 workload/model holdout 上方向复现；
4. **Forecast control**：动作比较固定 forecast，不能用更准 predictor 冒充更好 action；
5. **Resource control**：收益不来自更多 HBM、物理带宽或超出上限的 speculative bytes。

### Controller Go：进入完整真实系统

Track A Go 后仍需同时满足：

1. Offline Action Oracle 相对最佳固定动作存在非平凡空间；
2. 在线 controller 在动态状态下稳定回收该空间的一部分；
3. controller/predictor 开销显著小于避免的 stall；
4. 至少两个 workload 或模型上方向一致。

### Paper-level Go

必须再满足：

1. 真实 output-preserving runtime 与 simulator 方向一致；
2. 真实 TPOT/throughput、尾延迟、H2D 和 expert/KV memory 同时完整；
3. 与可运行的同资源 baselines 比较成立；
4. 不能依赖 Flash、额外容量或额外传输字节才能成立。

### No-Go / 转向

任一情况触发主线转向：

- 一个简单固定策略在几乎全部可行区域占优；
- sign reversal 在 equal-budget、request-level CI 或 holdout 上消失；
- 相图只能在每个模型上任意重拟合，不能迁移；
- Oracle Forecast 也不能产生可执行动作价值；
- controller 与简单阈值等价且没有扣除开销后的收益；
- 收益只存在于 normalized simulation，真实 runtime 方向不一致。

GateAhead 是否优于 Transition 不再是 ForeAct Go/No-Go 条件。

---

## 16. 当前实际执行清单

按照以下顺序开展。F3 Go 前不实现完整 controller，F5 Go 前不投入完整 runtime 策略优化。

### A0.1：冻结协议与数据边界

```text
[x] 冻结 M4 报告与参数，不再用 M4 test 调参
[x] 冻结 Track A 前故事
[x] 将执行手册重排为 Track A-first
[x] 写入 M4 artifact SHA-256 和 test retirement manifest
[x] 选择 A-dev 数据与完全未调参的 A-holdout
[x] 预注册主目标、H2D 上限、区域 support 和统计协议
```

### A0.2：Simulator Capability Audit

```text
[ ] batch/concurrency replay
[ ] bounded queue depth
[ ] 1/2 copy engines
[ ] predictor/control latency
[ ] KV reservation / expert HBM opportunity cost
[ ] Fixed Retain
[ ] Fixed Prefetch
[ ] Stream-and-Evict
[ ] 状态条件 action contract
[ ] normalized pressure 输出
[ ] 对应不变量和回归测试
```

缺失 capability 必须先实现和测试，禁止用常量或无限资源静默代替后继续声称覆盖该维度。

### A1：A-dev 最小矩阵

```text
cache fraction = 0.02,0.05,0.10,0.20,0.40
transfer_pressure = 至少 5 个覆盖 <1、≈1、>1 的点
queue depth = 1,4,16,unlimited
copy engines = 1,2
KV pressure = 0 + 至少 2 个非零点
forecast = 同一冻结 History 或 Transition records
actions = LRU, Fixed Retain, Fixed Prefetch, Stream-and-Evict, Full Manager
```

先运行小 support smoke matrix 验证事件与预算，再在 A-dev 上运行完整矩阵。

### A2：A-dev 分析与 A-holdout 冻结

```text
[ ] request/group-level paired deltas
[ ] 95% CI 和多重比较控制
[ ] sign map 与 support map
[ ] best-action map 与 Pareto map 分离
[ ] raw → normalized boundary
[ ] 冻结坐标、阈值、区域和 holdout run manifest
```

### A3：A-holdout 生死实验

```text
[ ] 不重新调参地运行新 workload/model
[ ] 检查 sign reversal
[ ] 检查 best-action switch
[ ] 检查 normalized boundary drift
[ ] 作出 Track A Go / No-Go 决定
```

### 并行 Sidecar：Forecast Adapter

```text
[ ] 转换现有 hidden-state records 到统一 event/ForecastTicket schema
[ ] 相同 prompts/source-target/budget 下比较 Transition 与 GateAhead
[ ] 固定 action 后评估 forecast 对 value surface/oracle gap 的影响
```

Sidecar 不得延迟 A0–A3，也不得使用 M4 test 选择 GateAhead 参数。

---

## 17. 每次 Run 的记录模板

```markdown
# Run: <name>

## Objective

本次实验只回答一个明确问题。

- track / milestone:
- confirmatory or exploratory:
- preregistered hypothesis:

## Data

- repository/revision:
- manifest SHA-256:
- train/validation/test requests:
- phase:
- role: A-dev / A-holdout / hardware / runtime
- test-retirement status:

## Predictor

- method:
- online information:
- ahead:
- prefetch-k:
- fitted on:
- forecast record SHA-256:

## Action

- baseline action:
- evaluated action/action plan:
- feasible-state contract:
- fixed forecast across actions: yes/no

## Simulator

- cache bytes/fraction:
- expert bytes:
- compute time model:
- bandwidth/latency:
- copy engines/queue:
- admission/eviction/scheduler:
- batch/concurrency:
- KV reservation:
- speculative byte cap:
- normalized pressure coordinates:

## Metrics

- primary:
- secondary:
- bootstrap seed/repeats:

## Result

- mean and 95% CI:
- paired delta:
- transfer budget:
- support / region definition:
- Pareto status:
- sign and 95% CI:
- holdout boundary drift:

## Interpretation

- supported claim:
- unsupported claim:
- anomalies:
- leakage/fairness audit:
- next action:
```

---

## 18. 最终论文闭环

最终证据链必须按以下顺序组织：

```text
1. 路由 forecast 确实包含信息，但 prediction recall 不能单独预测系统价值；
2. 在统一 forecast 和资源约束下，同一 forecast-driven action 的边际价值随连续系统压力变化；
3. 若 Track A Go：同一动作存在显著正/负价值区域，且最佳可行动作发生非 Pareto 式切换；
4. 归一化 pressure boundary 在新 workload/model holdout 上方向复现；
5. 受约束 oracle 证明动作选择仍有非平凡可回收空间；
6. ForeAct 使用状态条件 marginal action value 选择驻留、搬运、准入和调度计划；
7. 在相同 forecast、cache、bandwidth 和 speculative-transfer 约束下，ForeAct 优于固定动作或在动态状态下逼近区域最佳策略；
8. 真实 output-preserving runtime 的 TPOT/throughput、尾延迟、H2D、expert/KV memory 和 overhead 与 simulator 方向一致。
```

作者 trace 的正确定位不是替代真实执行或证明 GateAhead 新颖性，而是：

> 在 *Patterns behind Chaos* 提供的大规模 expert-selection 证据上，建立 forecast × action × system-state 的参数化价值表面；再由新的 workload/model holdout 验证边界迁移，并由真实 runtime 验证动作选择能否产生端到端价值。GateAhead、Transition 和 History 都只是可替换 Forecast Adapter。

若 Track A No-Go，最终闭环改写为负结果/characterization：明确报告为什么 forecast-driven prefetch 或动态动作选择在所测单 GPU offloading 区间没有独立系统价值，而不是继续扩展 predictor 或隐藏失败区域。
