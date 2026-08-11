# ForeAct-MoE / MoE Trace Ahead

本仓库研究 MoE 推理中的 forecast-driven 数据移动与显存管理。当前主线不再只比较路由预测准确率，而是在统一 forecast、缓存、带宽、copy engine 和 speculative-transfer 约束下，刻画不同动作的边际系统价值，并验证其适用边界能否跨 workload/model 迁移。

## 当前状态

- M0–M4：已完成 parser、离散预测器、trace-driven 模拟器、admission/eviction/deadline scheduler 和冻结测试证据。
- F0 / A0.1：已冻结 Track A-first 故事、数据边界、主目标和 holdout 协议。
- A0.2：正在补齐 Track A 所需的模拟器语义。
- 已完成 P0a：release-time-correct forecast-ready 事件和显式 fixed-action aliases。
- 下一实现切片：真正的 bounded waiting queue、queue wait/occupancy 指标和 demand-priority 回归测试。

当前结果仍属于研究原型和参数化模拟；normalized layer slots 不能表述为真实 TPOT。真实硬件结论需要后续 output-preserving runtime 与硬件标定。

## 目录

- `trace_ahead/`：trace schema、预测器、策略、缓存与事件模拟器。
- `scripts/`：索引/切分 trace、评估预测器、运行模拟和统计分析的命令行入口。
- `configs/trace_ahead/`：pilot、完整 subject 和跨模型/数据集配置。
- `tests/`：模拟器语义与统计不变量的回归测试。
- `base/`：真实模型 GateAhead/hidden-state 实验入口。
- `docs/`：实验执行手册、schema、跨模型刻画和论文故事。
- `runs/trace_ahead/foreact_a0_v1/`：轻量的 Track A 冻结协议、capability audit 和 amendment；大型运行产物不纳入 Git。
- `reports/`：可提交的轻量分析报告。

## 快速验证

环境至少需要 Python 3.10、NumPy 和 PyYAML。仓库当前使用直接设置 `PYTHONPATH` 的方式运行：

```bash
cd /mnt/home/slliu/llf/mixtral-offload
PYTHONPATH=. python3 tests/test_trace_ahead.py
```

查看主要命令入口：

```bash
PYTHONPATH=. python3 scripts/index_moe_trace.py --help
PYTHONPATH=. python3 scripts/split_moe_trace.py --help
PYTHONPATH=. python3 scripts/evaluate_trace_predictors.py --help
PYTHONPATH=. python3 scripts/simulate_trace_prefetch.py --help
PYTHONPATH=. python3 scripts/analyze_simulator_bootstrap.py --help
```

## 实验协议

执行前先阅读：

1. [`docs/moe_trace_ahead_experiment_plan.md`](docs/moe_trace_ahead_experiment_plan.md)：Track A-first 实验执行手册。
2. [`docs/motivation/故事_final.md`](docs/motivation/故事_final.md)：当前候选论文故事与证据边界。
3. [`runs/trace_ahead/foreact_a0_v1/TRACK_A_PREREGISTRATION.md`](runs/trace_ahead/foreact_a0_v1/TRACK_A_PREREGISTRATION.md)：A-dev/A-holdout 预注册协议。
4. [`runs/trace_ahead/foreact_a0_v1/A0_SIMULATOR_CAPABILITY_AUDIT.md`](runs/trace_ahead/foreact_a0_v1/A0_SIMULATOR_CAPABILITY_AUDIT.md)：模拟器能力缺口、实现顺序与验收测试。

核心数据纪律：M4 test 只保留为冻结既有证据，不再用于策略、阈值、边界或 phase 选择；A-holdout 在 A-dev 协议与边界冻结前不得打开。

## 本地数据与产物

`data/`、大部分 `runs/`、模型权重、原始/压缩 prediction records、ShareGPT 数据和本地论文 PDF 默认不进入 Git。运行命令必须在输出目录中保存配置快照、manifest、哈希和硬件/软件环境；需要共享大型产物时应使用独立的 artifact store，而不是强行提交到仓库。
