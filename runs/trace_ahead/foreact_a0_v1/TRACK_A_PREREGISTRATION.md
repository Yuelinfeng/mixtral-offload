# ForeAct Track A preregistration v1

Created: 2026-08-11 UTC

Status: protocol skeleton frozen before simulator capability implementation and before downloading the A-holdout route contents. Capability-dependent numeric details that are explicitly marked `pending A0 audit` must be frozen in a versioned amendment before the first full A-dev sweep; they cannot be selected from A-holdout outcomes.

## 1. Question

Under the same forecast, route events, cache capacity, transfer service, release-time semantics, and speculative-transfer limit:

1. Does the request-level marginal value of the same forecast-driven action become significantly positive in one substantive pressure region and significantly negative in another?
2. Does the best feasible fixed action change under one preregistered objective, rather than merely moving along a latency/H2D Pareto frontier?
3. Do boundaries expressed in normalized pressure coordinates transfer to an unseen workload?

## 2. Data roles

### A-dev

- Model/workload: `Qwen3-235B-A22B-FP8 / Chinese-SimpleQA/中华文化`.
- Requests: the 57-request M4 validation split only.
- Split manifest SHA-256: `af200a8c77ee188b5319aab5bb3e961b70bc7c54d5af3a0750395b08a1a0a72d`.
- Allowed use: implementation checks, coordinate design, region definition, action/budget selection, and exploratory boundary fitting.
- Forbidden use: describing A-dev as unseen confirmation.

The 70-request M4 test split is permanently retired under `M4_TEST_RETIREMENT.json`.

### A-holdout

- Model/workload: `Qwen3-235B-A22B-FP8 / Chinese-SimpleQA/自然与自然科学`.
- Requests: 64 files selected using remote path metadata only; exact rule and list are in `A_HOLDOUT_MANIFEST.json`.
- Route contents were not downloaded or inspected when this protocol was written.
- This holdout tests same-model cross-subject transfer. A later cross-model holdout remains required for paper-level transferability.

## 3. Frozen primary forecast

The primary Track A action comparison uses one fixed Transition forecast:

- model counts: `models/transition_counts_train_full_grid_v1.npz`;
- model SHA-256: `48894eb2d980e0732b3faacc4d7ff95dde39d67b72b323e0d6ae5700920eb0c7`;
- fitted data: the 199-request M4 train split only;
- smoothing/aggregation: alpha `0.1`, aggregation `max`;
- primary policy: uniform `ahead=1`, `prefetch_k=4`;
- primary speculative cap: `B=16` expert-byte units per decode token in a one-token accounting window;
- release semantics: source-router output plus explicitly modeled predictor/control latency.

All primary fixed actions consume identical forecast candidates and confidence values. History, Hybrid, GateAhead, learned predictors, adaptive ahead, and Oracle are secondary Forecast Adapter or ceiling analyses and cannot replace the primary forecast after A-dev outcomes are observed.

For A-holdout, the M4-trained Transition model is applied directly. No Transition table, calibrator, threshold, ahead, or budget may be fitted on holdout routes.

## 4. State-conditioned actions

The A0 capability audit must assign every mechanism to one of these state-feasible plans:

- `LRU`: no speculative action; demand loading with LRU eviction.
- `Fixed Retain`: for forecasted experts already in HBM, apply forecast-derived protection; issue no speculative copy.
- `Fixed Prefetch`: for forecasted nonresident experts, issue copies up to B16 using the frozen queue rule; use the same baseline eviction semantics unless capacity correctness requires a documented victim.
- `Fixed Admit+Prefetch`: apply one frozen admission rule before the same prefetch action.
- `Stream-and-Evict`: load required experts and evict after the frozen consumption/streaming rule; it does not receive privileged future information.
- `Legacy Full Manager`: M4 History retention plus Transition prefetch/admission/eviction/scheduling, reported as a secondary fixed-combination reference because it does not isolate one forecast source.

Admission, copy scheduling, and victim selection are not treated as mutually exclusive top-level actions. Exact transition rules are `pending A0 audit` and must be frozen before the full A-dev sweep.

## 5. Resources and raw matrix

Primary fixed values:

- time model: normalized layer slots;
- expert size: one expert-byte unit;
- cache fractions: `0.02, 0.05, 0.10, 0.20, 0.40`;
- transfer/compute values: `rho=0.25,0.5,1,2,4`, with `8` as sensitivity;
- copy engines: `1,2`;
- queue depths: `1,4,16,unlimited`;
- batch/concurrency targets: `1,2,4,8`;
- static KV-reservation proxy: `0,0.25,0.50` of the declared shared-HBM budget;
- predictor/control latency targets in layer slots: `0,0.25,0.5,1`;
- primary phase: decode.

Batch/concurrency, bounded queue, KV reservation, and predictor latency are `pending A0 audit`. A dimension may be removed only if the audit proves it cannot be modeled correctly; removal must be recorded before A-dev outcomes are used and correspondingly narrows the claim.

The full Cartesian product is not run blindly. A deterministic smoke matrix validates event semantics and invariants. A-dev then uses a versioned, coverage-preserving design selected without M4 test or A-holdout outcomes. The exact design rows and their SHA-256 are frozen before the first confirmatory A-dev analysis.

## 6. Normalized coordinates

The intended coordinates are:

```text
transfer_pressure = (T_queue + T_xfer) / T_usable
T_usable = T_target - T_signal_release - T_predict - T_control
capacity_pressure = active_expert_working_set_bytes / expert_HBM_budget_after_KV
volume_pressure = forecast_candidate_bytes / serviceable_bytes_before_deadline
queue_pressure = queued_service_time / remaining_deadline
forecast_quality = calibrated precision and coverage
```

Division-by-zero, negative slack, working-set window, and aggregation details are `pending A0 audit`. They must be resolved with implementation invariants, not selected by phase-separation quality.

## 7. Primary estimand and constraints

- Statistical unit: request for batch 1; a fixed request group for concurrent replay.
- Baseline: LRU in the identical raw cell.
- Primary estimand: paired relative normalized TPOT, `(action - LRU) / LRU`; negative is better.
- Secondary estimand: paired relative demand stall.
- Feasibility constraint: total H2D must not exceed the preregistered LRU-relative cap in the same raw cell; the primary v1 cap is total H2D `<= LRU`. Infeasible methods remain in traffic/Pareto plots but cannot be the primary winner.
- Resource equality: identical expert HBM, KV reservation, bandwidth, copy engines, queue semantics, demand correctness, forecast records, and B16 speculative cap.
- Multi-objective reporting: latency/H2D/memory Pareto membership is reported separately and is never called dominance or action switching.

## 8. Statistical decision rules

- Paired bootstrap resamples the request or fixed request-group unit.
- Repeats: `10,000` for frozen region summaries; smoke/debug runs may use fewer and cannot support claims.
- Seed: `20260811`.
- Confidence level: `95%`.
- Exploratory cellwise tests: Benjamini-Hochberg FDR `q=0.05`.
- A positive-value cell has a paired relative-TPOT CI strictly below zero; a negative-value cell has a CI strictly above zero.
- A substantive region contains at least three face-adjacent valid cells and at least 5% of valid cells in the frozen A-dev design, with no sign-conflicting significant cell inside the region.
- Sign reversal requires the same action versus LRU to have one substantive positive-value region and one substantive negative-value region.
- Action switching additionally requires different feasible actions to minimize the same primary objective in different substantive regions. A Pareto exchange alone does not qualify.

A-holdout confirmation tests the frozen region-direction predictions and normalized boundary, without refitting. It reports boundary drift and support even when confirmation fails.

## 9. Go / No-Go

Track A Go requires all of:

1. sign reversal for at least one fixed forecast-driven action;
2. non-Pareto best-action switching under the primary constraint/objective;
3. directionally confirmed regions and boundary on A-holdout;
4. no use of additional HBM, bandwidth, or speculative bytes to create the gain.

No-Go is declared if a simple fixed strategy dominates almost all valid cells, reversal disappears after equal-resource/request-level inference, or the normalized boundary fails on holdout. GateAhead performance does not alter this decision.

## 10. Leakage and amendment policy

- No new run may read the M4 test split.
- A-holdout route contents remain sealed until the exact A-dev design, state-action contract, coordinate implementation, regions, and boundary are frozen.
- Every protocol amendment receives a new file/version and states whether any A-dev or A-holdout outcome was visible.
- After A-holdout is opened, no amendment may improve the claimed boundary using those outcomes; failures remain reportable results.
- All simulator outputs must say `normalized layer slots`; none may be labeled measured hardware TPOT.
