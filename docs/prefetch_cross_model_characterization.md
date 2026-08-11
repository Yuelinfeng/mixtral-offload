# Cross-Model Prefetch Characterization (Model Card)

目标：对任意 MoE 模型，用同一协议刻画“预取是否值得、多深还准、系统该看多远”，而不是追求一个跨模型共用的 predictor 权重。

Schema 版本：`prefetch_model_card_v1`  
上游输入：`gate_input_ahead_prefetch_v1` run 目录（`run_hidden_state_unified_suite.py`）。

---

## 1. 目录规范

### 1.1 单模型 run（已有）

```text
runs/<run_name>/
  metadata.json
  overall_summary.json
  ahead_summary.csv
  target_layer_ahead_summary.csv
  source_layer_window_summary.csv
  gate_pair_summary.csv
  figures/...
```

### 1.2 刻画产物（本协议新增）

```text
runs/<run_name>/characterization/
  model_card.json          # 单模型卡片（机器可读）
  decay_curve.csv          # ahead, ahead_norm, recall, weighted_recall, support
  decay_fit.json           # 线性/指数拟合参数
  common_support_curve.csv # 共同支持集重算曲线（可选）

reports/prefetch_characterization/<stamp>/
  comparison.csv           # 多模型并排
  comparison.md            # 可读摘要
  overlay_recall_by_ahead_norm.png
  cards/                   # 各 run 的 model_card.json 副本
```

---

## 2. Model card 字段

### 2.1 Identity

| 字段 | 来源 | 说明 |
|------|------|------|
| `schema_version` | 固定 | `prefetch_model_card_v1` |
| `run_dir` | 路径 | 绝对或仓库相对路径 |
| `model_family` | metadata | 如 `deepseek_v2_lite` |
| `model_type` | metadata | 如 `deepseek_v2` / `qwen3_moe` |
| `model_name_or_path` | metadata | |
| `dataset_path` | metadata | 对比时需声明是否同数据 |
| `max_samples` / `max_new_tokens` | metadata | |
| `predictor` | 固定/扩展 | 当前默认 `training_free_gate_reuse`；学习式后填 `mlp_supervised` |
| `capture_point` | metadata | 应为 `gate_input` |
| `prediction_rule` | metadata | 如 `TopK(gate_target(h_gate_source))` |

### 2.2 Architecture scalars

| 字段 | 说明 |
|------|------|
| `n_moe_layers` | MoE/gate 层数 |
| `routed_experts` | 路由专家数 \(E\) |
| `top_k` | 模型路由 top-k |
| `analysis_top_k` | 评估用 top-k（通常 = `top_k`） |
| `hidden_size` | |
| `max_ahead` | 本 run 扫描的最大 ahead |
| `ahead_horizon` | 归一化分母，默认 `n_moe_layers - 1` |

### 2.3 Predictability profile（预测层）

对主指标 `recall@analysis_top_k` 与 `weighted_recall`：

| 字段 | 定义 |
|------|------|
| `R_full[a]` | 全层聚合曲线（`ahead_summary`） |
| `ahead_norm` | `a / ahead_horizon` |
| `R_at_1` / `R_at_max` | 端点 |
| `delta_R` | `R_at_1 - R_at_max` |
| `linear_slope_pp_per_layer` | 线性拟合 \(R \approx R_0 - k a\)，\(k\) 以百分点/层计 |
| `linear_r2` | |
| `exp_half_life_layers` | 指数拟合半衰期（外推参数，勿字面当可达深度） |
| `exp_r2` | |
| `a_star_0_6` / `a_star_0_5` | \(\max\{a: R(a)\ge \tau\}\)；若不存在则为 null |
| `a_star_norm_*` | `a_star / ahead_horizon` |

**共同支持集（推荐主口径）**：

- 取 `a_ref = min(max_ahead, ahead_horizon)`
- 只保留 `target_layer` 使所有 `a ∈ {1..a_ref}` 均可测的目标层
- 在该集合上按 `count` 加权重算 `R_common[a]`，并再拟合一套 `*_common` 字段

### 2.4 Value / system placeholders（缓存层、系统层）

第一版可为空，但字段预留，保证跨模型 schema 稳定：

| 字段 | 状态 | 含义 |
|------|------|------|
| `p_miss_star` | optional | miss 价值交叉点 |
| `t_slot_ms` | optional | 层槽时 |
| `t_xfer_ms` | optional | 单专家传输 |
| `timely_window_W` | optional | \(\lceil k\cdot t_{xfer}/t_{slot}\rceil\) |
| `a_sys_star` | optional | 实测/模拟 TPOT 最优 ahead |
| `delta_tpot_idle_pct` | optional | 相对 none 的 idle speedup |

---

## 3. 跨模型比较规则

1. **同数据优先**：ShareGPT 50 / UltraChat test50 等需在 card 中显式写出；不同数据只能比形状，不能比绝对 recall。
2. **主横轴用 `ahead_norm`**，辅横轴用原始 `ahead`（层）。
3. **主纵轴**：`recall@model_top_k`（各模型自己的 k）；另报 `weighted_recall`。
4. **跨模型标量优先比**：`linear_slope`、`half_life / ahead_horizon`、`a_star_norm(0.6)`、`delta_R`。
5. **不直接比**绝对 `ahead=12` 的 recall（层数不同会混杂）。
6. 学习式 predictor 与训练自由基线分列 `predictor` 字段，禁止混在同一列不标注。

---

## 4. 与现有实验的关系

| 实验 | 填入 card 的哪一层 |
|------|-------------------|
| `gate_input_ahead_prefetch` | 预测层（本协议 v1 已实现） |
| miss 价值曲线 / Belady 对照 | 缓存层（后续） |
| 槽时/传输标定 + ahead 扫描 TPOT | 系统层（后续） |
| G3b idle/cont × dbl/sgl | 执行语义扩展，不进 v1 必填字段 |

---

## 5. 工具

```bash
python scripts/characterize_prefetch_runs.py \
  --run-dir runs/gate_input_ahead_prefetch_sharegpt_50 \
  --run-dir runs/gate_input_ahead_prefetch_sharegpt_50_qwen3_30b_a3b_top8_ahead1_47 \
  --output-dir reports/prefetch_characterization/sharegpt50_ds_vs_qwen \
  --tau 0.6 --tau 0.5
```

每个 `--run-dir` 写入 `<run>/characterization/`；汇总写入 `--output-dir`。
