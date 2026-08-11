# 故事（Track A 前冻结版）：ForeAct-MoE
## The Value of a Forecast — Characterizing and Exploiting When Routing Prediction Helps Memory-Constrained MoE Inference

> 合并 v1 / v2 评审结论后的候选主线。
> 主线取 v2(forecast-to-action / regime),从 v1 抢救三样硬资产(slack 形式化、跨模型预备数据、逐层异质性)。
> 重新排序:**characterization(相图)是核心贡献,controller 是兑现**。
> 状态：相图假设待 Track A 验证；controller 与系统收益均为待证假设。本文中所有“反转”“边界”和系统收益表述，在 Track A/真实执行完成前都只能作为研究问题，不能作为已有结论。

---

## 0. 一句话定位

许多 forecast-enabled MoE offloading 方法围绕预先选定的动作路径或有限 operating regime 优化，例如预测后预取、热点常驻或流式淘汰；然而，同一 forecast-driven 动作的边际价值可能随 batch、带宽、缓存容量、KV 压力和传输队列改变，甚至改变符号。本文首先检验并刻画“预测 × 动作 × 系统状态 → 边际性能”的价值表面，再据此提出一个把预测当作信息、按当前约束选择可行动作计划的控制器 ForeAct-MoE。

核心句(abstract 首句):

> **A routing forecast is information, not an action. Its value is determined by which memory action it enables under the current execution regime.**

中文:

> 路由预测只是信息,不等于预取。只有在当前瓶颈下选对内存动作,预测才转化为系统收益。

---

## 1. 我们站在谁的肩膀上,以及为什么不能再往那里走

*Patterns behind Chaos*(ISCA 2026)在 235B–1000B MoE 上证明路由存在跨层、跨 token、prefill→decode 的可预测规律,并用于 wafer-scale 任务分配与多 GPU 专家重放置。它回答了"混沌背后是否有规律"——**是**。

**因此以下都不能作为本文新颖性**(截至 2026,均有直接相关工作):

- 用 hidden state / 前层 gate 预测后续专家 → Eliseev-Mazur、HOBBIT、DALI
- 学习式 / 轨迹式专家预测 → Diff-MoE、DuoServe-MoE、ExpertFlow
- 热/温/冷差异化专家缓存 → Diff-MoE、MoE-Infinity
- HBM–DRAM–Flash 三级 + prefill warmup → SliceMoE、FluxMoE
- 专家 cache 与 KV cache 竞争 HBM → WiSP、FluxMoE
- 动态 expert residency → DALI、FluxMoE

> 结论:v1 押注的 "gate-ahead 预测 + 三级缓存" 已是红海。**我们放弃"预测更准"这条主张。**

---

## 2. 文献冲突 = 我们的动机(这是全篇最有力的一段)

前人对"预测预取"给出**看似矛盾**的结论:

- HOBBIT / DALI / Diff-MoE / DuoServe-MoE:在有可隐藏计算窗口的设置里,**预取有收益**;
- WiSP:在 single-stream decode 里,预测预取**不但没用,还因 PCIe 带宽和缓存污染降低性能**;
- Diff-MoE:batch 增大后激活专家集合快速膨胀,通信量增长远快于可隐藏计算;
- FluxMoE:大 batch / 长上下文下选择流式 paging,把 HBM 让给 KV;
- WiSP:低并发下强调 cache-and-reuse 而非 stream-and-evict。

**我们的待验证解释是：这些差异可能来自同一价值函数在不同定义域取值不同：**

```text
预测的系统价值 = f( 预测精度, 可用提前量, 计算/传输重叠窗口,
                    必须传输的总字节, 缓存容量与污染,
                    KV 压力, 当前传输队列 )
```

现有工作尚未在统一资源约束、统一预测输入和统一执行语义下，联合刻画这些因素如何改变不同动作的边际价值。本文把这一缺口作为待验证的研究问题；是否足以构成新颖性，仍需由完整相关工作审查和 Track A 共同确认。

---

## 3. 核心贡献(重新排序:相图第一)

### Contribution 1(核心)—— Forecast-to-Action Regime Characterization
在统一资源约束下系统刻画路由预测在 batch / cache / 带宽 / KV 压力 / 存储层次下的**动作价值表面**，给出：

```text
forecast × action × system regime → marginal performance value
```

目标是用它解释既有工作中看似相反的预取结论，并验证预取、缓存和流式 paging 是否存在可迁移的适用边界。最终论文只有在相关工作审查、跨模型复现和真实执行均成立后才能使用“首次”或“统一解释”。
> 这是最不拥挤、也最像真论文的部分。标题与 abstract 主推这一条。

### Contribution 2(兑现)—— Counterfactual Forecast-to-Action Controller
提出统一 action-value 控制器：同一条预测（ForecastTicket）根据专家当前所在层级选择可行的动作计划，显式计入**残余 stall、队列竞争、污染、内存租金、控制开销**，随连续系统状态改变计划。动作不是六个互斥标签：驻留 HBM 的专家在 retain/evict 间选择，位于 DRAM 的专家在 bypass 或 admit+prefetch 间选择，位于 Flash 的专家在 bypass 或 stage 间选择；传输调度优先级是选定搬运动作后的正交决策。
> 定位为"相图能指导一个自适应控制器"的证明,而非核心主张本身,以规避"这不就是带 cost function 的 cache policy"的质疑。

### Contribution 3(落地)—— Output-Preserving Single-GPU Runtime + Constrained Oracle
在不改路由、不改输出的单 GPU runtime 上实现控制器，与预测式 / 缓存式 / paging 式系统在**相同内存、带宽和 speculative-transfer 约束**下比较；用**受约束 oracle**量化“收益来自更准预测 vs 更好动作选择”。

---

## 4. 目标场景与边界

**核心场景**
- 单 GPU / 单加速器;expert weights 无法全驻 HBM;
- batch 1 到中等 batch(覆盖交互式↔吞吐式的 regime 边界);
- exact inference(不改 router / 不换专家 / 不改输出);
- HBM–CPU DRAM 必选;DRAM–Flash 为**条件性**扩展(不预设它一定有收益);
- KV cache 与 expert cache 共享 HBM,**至少建模其机会成本**。

**不纳入主贡献**(可作正交扩展):新 learned predictor、改路由提局部性、量化/低精度、多 GPU EP / All-to-All、单纯 co-activation bundle copy、单纯加 SSD 层或加缓存容量。

---

## 5. 两个关键形式化(从 v1 抢救 + v2 融合)

**① 传输窗口约束（融合 slack 与真实 release time）**
源层 s、目标层 t 的理论层间窗口为：

```
T_layer_window(s,t) = Σ_{i=s}^{t-1} T_layer,i
```

预测计算、控制路径和排队会消耗这段窗口。令 `T_release` 表示原始在线预测信号可用时刻，则真正可用于搬运的时间为：

```
T_usable = T_target − T_release − T_predict − T_control
```

预取及时完成的必要条件是 `T_usable ≥ T_queue + T_xfer`。相图使用归一化传输压力 `T_xfer / T_usable`，而不是仅使用原始 ahead 或假设预测在 token 开始时已经可用。

**② 反事实动作价值(来自 v2)**
对候选专家 e、可行动作计划 a，相对状态条件基线动作 `a0(e)` 的边际价值为：

```
U(a,e | x) = P_use(e)·ΔStall(a,a0 | x) + ΔFutureTraffic(a,a0 | x)
             − C_queue(a | x) − C_pollution(a | x)
             − C_memory(a | x) − C_control(a | x)
```

- ΔStall:可避免的**残余** demand stall(非二值 timely/late);
- ΔFutureTraffic:保留后减少的重加载字节;
- C_queue / C_pollution / C_memory / C_control:队列竞争 / 污染 / 挤占 expert+KV working set / 预测与控制开销。
其中 `x` 是当前 cache、queue、KV、tier、deadline 和 workload 状态。只执行正边际价值且满足容量、带宽及正确性约束的动作计划。“反事实”在本文中指相对同状态基线动作的受约束差值；若成本模型不能可靠估计该差值，则降级称为 marginal action value，不作因果推断主张。

---

## 6. 系统设计(简版,细节留正文)

```text
多种可替换预测源 ──► Forecast Adapter ──► ForecastTicket
   (popularity / prefill / last-token / transition /            {release, target,
    gate-ahead / learned / oracle上界)                            prob, conf, bytes,
                                                                  tier, expiration}
                                                                        │
在线执行状态 ──► Bottleneck Estimator ──► 连续压力状态                      ▼
   (compute time, H2D/Flash 服务率, copy 队列,              Counterfactual Action Value  U(a,e)
    HBM 占用, KV 下限, miss/污染, prefill/decode)                        │
                                                                        ▼
                              State-Conditioned Action Plan + Transfer Priority
                                                                        │
                                              Tiered Runtime  (HBM ↕ pinned DRAM ↕ [Flash])
                                                                        │
                              Feedback: 命中/完成时刻/被逐对象后续访问/真实 stall → 在线校准
                              任一组件不可靠 → 回退 demand load + routing-aware cache(保证输出正确)
```

下列 regime 仅用于解释和画图；controller 接收连续状态，不依赖人工 regime 标签做正确决策：

| regime | 优先动作 | 被抑制动作 |
|---|---|---|
| Overlap-rich | 精选 prefetch + deadline 调度 | 无预算全量预取 |
| Bandwidth-volume | retention / 减少 reload / bypass | 不减字节的预取 |
| Capacity-thrashing | 严格 admission / 保护 working set | 低置信 speculative admission |
| KV-pressure | 缩小 expert residency / 提高内存租金 | 大量静态 pin |
| Flash-limited | 长提前 Stage / prefill warmup | Flash demand load |

---

## 7. 与最相关三篇的候选边界（需由复现和文献审查确认）

| | 它做了什么 | ForeAct 拟验证的增量 |
|---|---|---|
| **WiSP** | expert+KV 当竞争 working set;低并发 cache-and-reuse | 我们不只做容量分配,而是**同一预测在不同 regime 触发不同动作**并跨 regime 切换 |
| **Diff-MoE** | 大 batch 差异化缓存(全局/局部热) | 它把动作绑定在"缓存分区";我们**在线选择 prefetch/stage/bypass/evict**,含 single-stream 有害区 |
| **DALI** | 动态 workload 决定 CPU/GPU 分工与预取 | 我们拟在统一 forecast 和资源约束下联合比较状态条件的驻留、搬运、准入与调度计划，并用 oracle 检验**动作选择本身**是否产生独立收益 |

---

## 8. 评测(已按可行性砍到能跑)

**先做、决定生死的一步 → Track A（动作价值表面）**

使用真实 route trace 和同一 forecast 重放 demand / LRU / fixed-prefetch / fixed-retain / stream-and-evict。原始扫描维度为 `batch × cache_fraction × transfer/compute × queue × KV_pressure × forecast_quality`，主图转换到可迁移的归一化压力坐标：

- 传输压力：`T_xfer / T_usable`；
- 容量压力：active expert working-set bytes / 扣除 KV 下限后的 expert HBM budget；
- 带宽体量压力：deadline 前候选传输字节 / 同窗口可服务字节；
- 队列压力：queued service time / remaining deadline；
- 预测质量：校准后的 precision/coverage，而不只使用 recall。

所有策略使用相同 route events、forecast、release time、expert HBM 容量、物理带宽/copy engine 和 speculative-transfer 上限。主要比较是在预先声明的总 H2D 上限下最小化 normalized stall/TPOT；同时报告 latency–H2D–memory Pareto frontier。若两个策略只是处于不同 Pareto 点，不称为“胜负反转”。

Track A 的 **Go** 必须同时满足：

1. 同一 `forecast × action` 相对同一基线的 request-level 边际价值，在两个占比可观且相连的区域中分别显著为正和为负（95% CI 不跨 0）；
2. 在相同资源约束和单一预注册目标下，最优可行动作确实随区域改变，而不只是 latency/H2D 交换；
3. 边界至少在一个未参与调参的新 workload 或模型上方向复现。

**No-Go**：某个简单固定策略几乎全域占优；所谓反转在 equal-budget、request-level CI 或 holdout 上消失；或归一化边界无法跨 workload/model 迁移。此时立即转向负结果或明确的特化问题，不投入完整 controller。

数据纪律：已释放的 M4 test 只作为冻结的既有证据，不用于选择 Track A 坐标、阈值或 controller。开发使用 validation/新 subject，最终边界使用新的 workload/model holdout。

**其余 Track(Go 之后)**
- Track B:真机传输/控制成本标定(DRAM→HBM 曲线、copy 队列、overlap、lookup/eviction/controller 开销)→ 喂 U(a,e)。
- Track C:小 trace 上求**受约束 offline action oracle**;实现 controller;固定动作 vs 启发式切换 vs controller,**相同 forecast/cache/byte 预算**。
- Track D：单 GPU output-preserving runtime（真实 prediction release point、异步 copy + demand 纠正、动态 expert/KV 预算、输出一致性）。
- Track E(条件分支):仅当工作集确实超 DRAM 才引入 Flash;收益须来自 staging 而非额外容量,否则降为扩展、移出标题。

**实验矩阵（收敛版）**
- 参数化 Track A：cache 扫描总专家的 2% / 5% / 10% / 20% / 40%，覆盖 batch、transfer/compute、copy queue、KV pressure 和 forecast quality；
- 真机主模型：DeepSeek-V2-Lite + Mixtral-8×7B（资源允许再加 Qwen3-30B-A3B / Mixtral-8×22B）；
- 真机 cache 主点：总专家的 5% / 10% / 20%；
- 真机 baseline 只保 2–3 个能跑的(Eliseev-Mazur、MoE-Infinity、一个 fixed-prefetch),其余降为**算法级 trace-replay**并明说,不用不等价简化冒充全面优越。

**三个受约束 oracle**(回答"预测 vs 动作"哪个是瓶颈)
1. Belady residency oracle(只优化 eviction,带宽/时刻仍现实);
2. Oracle forecast + fixed action(知未来但动作固定);
3. Offline action oracle(容量/release/deadline/copy/KV 下限相同,联合选动作)。

**主要指标**:TTFT、平均+P95/P99 TPOT、throughput、demand stall、H2D/Flash bytes、copy 队列延迟/利用率、harmful eviction、speculative waste、expert/KV footprint、request admission capacity、controller overhead、输出一致性。
> 预测 recall 只作**解释性**指标,不作系统主结论。

**已有预备证据（Motivation 使用，必须标注 preliminary）**：

- 既有 hidden-state characterization 中，跨 4 模型 `ahead=1` Recall@k 约为 0.81–0.87，固定 ahead 下逐层 Recall 约为 0.54–0.92，说明 forecast quality 具有层间异质性；
- M4 单 subject、参数化模拟中，History retention 相对 LRU 在 cache 5%/20% 下分别降低 normalized TPOT 35.35%/4.40%，并降低 H2D 44.17%/9.80%；
- Full Transition manager 相对 isolated Transition prefetch 在 cache 5%/20% 下分别降低 normalized TPOT 35.63%/4.40%，说明“预测后直接预取”与统一管理有显著差别；
- 但 Transition prefetch 在 History retention 上只增加约 1.24%/1.42% normalized TPOT 收益，Hybrid 在大 cache 下表现为 latency/H2D Pareto 交换。

这些结果支持“forecast quality 不等于 action value”的研究动机，但来自单一 Qwen subject、`rho=0.5`、单 copy engine、无限 queue 的 normalized layer-slot 模拟；它们既不是真实硬件 TPOT，也没有证明动作价值发生正负反转。

---

## 9. 最关键的消融

| 消融 | 回答 |
|---|---|
| 同一 forecast:always-prefetch vs always-retain vs ForeAct | 收益是否来自**动作选择** |
| ForeAct + oracle forecast vs real forecast | 瓶颈是**预测还是控制** |
| controller vs offline action oracle | 还剩多少动作选择空间 |
| 去 queue cost / 去 pollution cost / 去 memory rent | 各代价项是否必须建模 |
| 二值 deadline vs 残余 stall value | 迟到但部分完成是否仍有价值 |
| phase-aware vs phase-oblivious | prefill/decode 是否需不同动作 |
| HBM–DRAM vs +Flash | 第三物理层是否独立产生价值 |

**唯一不可省的对比**:

```text
相同预测、相同容量、相同传输预算 → 固定动作策略 vs ForeAct-MoE
```

否则无法证明贡献来自 forecast-to-action,而非更准 predictor 或更多资源。

---

## 10. 绝不能声称

1. 首次发现路由可预测 / 首次用 hidden state 预测专家;
2. 首次三级缓存 / prefill warmup / 专家+KV 联合 / 动态 residency;
3. 一个统一策略在所有 batch 和硬件上总最优;
4. trace 模拟结果等同真实 TPOT;
5. recall 更高就一定端到端更快;
6. 击败 *Patterns behind Chaos* 的 wafer-scale / EP 结果(不同问题);
7. gate-ahead 预测本身是主要创新(它只是可替换输入信号之一)。

---

## 11. 论文叙事结构

- **Introduction**：MoE offloading 依赖预测/缓存/paging → 既有工作在不同设置下报告不同的预取价值 → 我们提出假设：差异来自 forecast、动作与执行约束的交互 → 现有方法通常围绕预定义动作路径或有限 regime 优化 → 我们刻画价值表面并提出按连续状态选择动作计划的 ForeAct。
- **Motivation**：把“同一 predictor 在 overlap-rich vs bandwidth-volume 中是否发生价值反转”作为待验证问题；分析正确预取的污染风险、expert-vs-KV 机会成本，以及 Flash staging 的提前量条件，并用现有预备数据说明 forecast 信号和管理差异确实存在。
- **Characterization（核心）**：价值表面 + 对既有差异的受控解释 + slack 约束 + holdout 边界复现。
- **Design**:Forecast Adapter / Bottleneck Estimator / ForecastTicket / Counterfactual Value / Action Selector / Tiered Runtime / Feedback。
- **Evaluation**:相图 → action oracle gap → 固定动作 baseline → 动态 workload 切换 → 真机 TPOT → expert/KV trade-off →(可选)Flash → overhead / ablation / negative cases。
- **Related Work**:按问题组织(routing characterization / expert prediction / caching-offloading / CPU-GPU orchestration / placement),对 WiSP/Diff-MoE/DALI 逐条划界。

---

## 12. 标题与摘要

**推荐标题(主推 characterization):**
> **The Value of a Forecast: When Routing Prediction Helps Memory-Constrained MoE Inference**

**系统名副标题:**
> *ForeAct-MoE: Regime-Aware Forecast-to-Action Control*

**中文:**
> **预测的价值:内存受限 MoE 推理中路由预测何时有用——ForeAct-MoE 的瓶颈感知动作控制**

**摘要主线:**
1. 内存受限 MoE 推理依赖专家缓存/预取/paging;
2. 路由可预测,但前人对预测预取的收益给出**相反结论**;
3. 我们在统一资源约束下检验这些差异是否源于 forecast、动作与执行状态的交互；
4. 若 Track A 成立，报告 forecast × action × system-state 的价值表面及可迁移边界；
5. ForeAct-MoE 把任意 predictor 输出统一为带 release/deadline/概率的 ForecastTicket，并按状态条件边际价值选择可行的驻留、搬运、准入和调度计划；
6. 相同内存与传输预算下,对固定动作与现有系统比较,并用受约束 oracle 分离"预测 vs 动作"的贡献;
7. 报告真实完成后的性能、流量、内存与 controller overhead。

---

## 13. 最终定位句

**英文:**
> Forecast-enabled MoE offloading methods are commonly optimized around a predefined action pathway or a limited operating regime. We investigate whether the marginal value of the same forecast-driven action changes sign as transfer, capacity, queue, and KV-memory pressures vary. We characterize this forecast × action × system-state value surface under uniform resource constraints and, if transferable boundaries exist, build ForeAct-MoE to select state-feasible residency, movement, admission, and scheduling plans by their marginal value.

**中文:**
> 许多使用路由预测的 MoE offloading 方法围绕预定义动作路径或有限 operating regime 优化。我们检验同一 forecast-driven 动作的边际价值是否会随传输、容量、队列和 KV 内存压力改变符号，并在统一资源约束下刻画 forecast × action × system-state 的价值表面；若边界能够迁移，ForeAct-MoE 将预测视作信息，根据状态条件边际价值选择可行的驻留、搬运、准入与调度计划。

---

## 14. 唯一的下一步

**完成本轮防御性修正后冻结叙事，执行 Track A。**
Track A 要么形成带统计置信区间和 holdout 复现的 Figure 1，为 controller 提供依据；要么尽早证明不存在可迁移的动作价值反转并触发转向。两种结果都比继续润色故事更有价值。
