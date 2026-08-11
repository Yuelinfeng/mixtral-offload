# A0.2 simulator capability audit

Date: 2026-08-11 UTC

Scope: read-only audit of the current trace-driven simulator against the Track A preregistration. No M4 test route was replayed, no A-holdout route was downloaded, and no policy outcome was inspected.

Baseline test command:

```text
PYTHONPATH=. python3 tests/test_trace_ahead.py
```

Audit-baseline result: 37 tests passed. Two earlier invocations failed before test collection because the repository is not an importable `tests` package and `PYTHONPATH` was not set; neither invocation executed a test.

## Executive decision

The existing simulator is a sound M4 batch-size-one base, but it is **not Track A-ready**. It can already support a small serial smoke comparison over cache, rho, copy engines, fixed prefetch, prediction-only retention, and B16. It cannot yet support the paper-level claims involving concurrency, true queue pressure, KV opportunity cost, release-time-correct prediction latency, stream-and-evict, calibrated forecast quality, or normalized pressure boundaries.

No full A-dev sweep may start until the P0 semantic gaps below are implemented, tested, and frozen in a versioned A0 amendment.

## Capability matrix

| Track A capability | Status | Existing evidence | Blocking issue / required action |
|---|---|---|---|
| Batch/concurrency replay | Missing | `trace_ahead/simulator.py` declares batch-size-one and serially completes each request before the next; cache state alone persists across requests | Implement fixed request-group admission and an interleaved event scheduler. Serial requests must not be relabeled as concurrency. |
| Bounded copy queue | Partial, semantics incompatible | CLI accepts queue depth; `_schedule` rejects when global `len(inflight)` reaches the limit; demand temporarily disables the limit | Current value is a global outstanding-transfer cap including running copies, not waiting queue depth per engine. Split active engines from waiting queue capacity, define demand priority, and report queue wait/occupancy. |
| One/two copy engines | Supported core | Engine arrays and scheduling are explicit; `test_two_copy_engines_parallelize_same_layer_demand` passes | Add bounded-queue and prefetch/demand interaction regressions before Track A. |
| Predictor/control latency | Partial and currently unsafe for Track A | `not_before = now + predictor_latency` delays copy start | Forecast contexts, FutureUse, retention-index refresh, admission, and scheduling decisions are created at `now`, before the forecast is supposed to be available. Introduce a forecast-ready event and prevent all action influence before it fires. |
| Static KV reservation proxy | Missing | Cache capacity is only `floor(num_layers * num_experts * cache_fraction)` | Add declared shared-HBM budget, KV reservation, effective expert capacity, and metadata. Initial claim must say static opportunity-cost proxy, not dynamic KV execution. |
| Dynamic KV pressure | Missing | No token/context-dependent KV state | Defer to runtime or a later validated model; do not claim dynamic KV adaptation from the static proxy. |
| Fixed Prefetch | Supported | `prefetch` policy uses prediction copies with no future-aware admission/eviction; strict byte-budget tests pass | Freeze exact LRU/victim semantics and add an explicit Track A action label in metadata. |
| Fixed Retain from the same forecast | Emulatable but not frozen | `retention_transition` observes predictions and issues no copies; prediction-protection tests pass | Add an explicit `fixed_retain` contract with prefill/history weights zero and no early use before forecast-ready time. |
| Fixed Admit+Prefetch | Partial | `admission` policy exists | Current admission can evict at schedule time before a copy completes. Define reservation/admission timing and ensure it does not create an unpriced empty slot or double eviction. |
| Stream-and-Evict | Missing as a comparable action | `demand` disables cache and therefore reloads on every need | Implement explicit consume-then-evict semantics under the same declared HBM budget and log residency. DemandOnly is a ceiling/baseline, not automatically a fair stream policy. |
| Legacy Full Manager | Supported for M4 reference | History retention, admission, future eviction, stall/deadline scheduling and component tests exist | It combines History and Transition and therefore is secondary, not a same-forecast primary action. |
| State-conditioned action contract | Missing | `PolicySpec` bundles boolean mechanisms by policy name | Introduce explicit feasible actions by current tier/state and log requested, admitted, executed, rejected, and fallback actions. |
| B16 speculative budget | Supported | Per-token-window committed budget and accounting invariants are tested | Keep B16 primary; distinguish committed, scheduled, started, useful, and total H2D in every action. |
| Request-level paired metrics | Supported for serial replay | `request_metrics.csv` attributes transfers by actual start and preserves cross-request cache state | Concurrent replay must aggregate by frozen request group, not reuse serial request attribution unchanged. |
| Forecast calibration | Partial/insufficient | Adaptive layer policy may carry empirical precision; uniform policy clips raw score to [0,1] | The preregistered uniform Transition forecast is not calibrated probability. Same-forecast action comparisons remain valid, but the `forecast_quality` axis requires a frozen A-dev calibrator and holdout-only evaluation. |
| Normalized pressure output | Missing | rho, cache fraction, queue depth, and latency inputs are recorded | Add per-event/aggregate `T_usable`, queue wait, transfer/volume/capacity/queue pressure, support, and edge-case flags. Do not derive boundaries from fields the simulator never logged. |
| Copy/manager CPU overhead | Partial | Python manager timing is logged separately | Predictor timing is prototype CPU cost and is not on the normalized critical path. Track B hardware calibration remains required. |

## Correctness findings that constrain implementation

### 1. Prediction latency must delay information, not only bytes

At source-layer release, the simulator immediately creates contexts and FutureUse records and refreshes retention state. Only the copy receives a future `not_before`. A prediction-only retain policy can therefore protect a resident expert before the predictor has completed. Track A requires:

```text
signal release
→ predictor/control latency
→ forecast-ready event
→ action decision
→ queue/copy service
→ target deadline
```

No admission, retention protection, scheduling, or correctness credit may occur before `forecast_ready_time`.

### 2. Current queue-depth results must be renamed or reimplemented

The existing test is useful as an outstanding-transfer-cap sensitivity, but it is not sufficient for a queue-pressure claim. Track A needs separate values for:

- running transfers, bounded by copy engines;
- waiting speculative transfers, bounded by queue capacity;
- waiting demand transfers or an explicit demand-bypass rule;
- queue wait time and occupancy over time.

Historical M4 results remain valid under their documented `unlimited` setting; this finding changes only future bounded-queue interpretation.

### 3. Same-forecast action isolation is not yet encoded

The primary comparison must use the frozen Transition records for every forecast-driven action. `Legacy Full Manager` uses History retention plus Transition prefetch and cannot be called a same-forecast action. It remains a preliminary/reference row.

### 4. KV pressure starts as a proxy

Before a real runtime, the simulator can only model the opportunity cost of a reserved KV footprint by reducing the expert cache budget. The output must be labeled `static_kv_reservation_proxy`. It cannot support claims about paged-KV allocation, request admission feedback, or context-dependent KV growth.

## Implementation order

### P0: required before any Track A smoke result is interpreted

1. Add forecast-ready events and release-time-correct predictor/control latency.
2. Add explicit Track A action names/contracts and action event logging.
3. Separate running engines from bounded waiting queues; add queue metrics and demand priority tests.
4. Add static KV reservation/effective expert capacity and metadata.
5. Add normalized pressure primitives with edge-case flags.
6. Implement explicit Stream-and-Evict.

### P1: required before the full A-dev matrix

1. Implement deterministic batch/concurrency replay with fixed request groups.
2. Add concurrent-group metrics and invariants.
3. Fit/freeze a validation-only forecast calibrator and report reliability/coverage.
4. Freeze a coverage-preserving design instead of the full Cartesian product.

### P2: after A-dev, before opening A-holdout

1. Freeze region and boundary extraction code plus hashes.
2. Freeze all action, coordinate, support, and multiple-comparison definitions in an A0 amendment.
3. Verify the A-holdout directory is still absent before writing the amendment.

## Tests required for A0 completion

- No FutureUse/action effect before forecast-ready time.
- Predictor latency can turn a timely copy into a late copy without changing the target deadline.
- Queue capacity excludes running engine slots and never drops demand silently.
- One/two-engine schedules contain no same-engine overlap.
- Static KV reservation reduces only effective expert capacity and is reflected in capacity pressure.
- Fixed Retain starts zero speculative copies.
- Fixed Prefetch and Fixed Admit+Prefetch consume identical forecast records/B16 caps.
- Stream-and-Evict cannot retain an expert beyond its frozen consumption boundary.
- Normalized pressure values match hand-computed synthetic traces, including zero/negative-slack flags.
- Concurrent replay is deterministic and request-group accounting sums to global counters.

## Audit outcome

**A0.2 status: not complete; implementation required.**

## Post-audit implementation progress: P0a

Completed at 2026-08-11T04:53:39Z without downloading A-holdout:

- added ordered forecast-ready events;
- `predictor_latency` now delays FutureUse creation, retention protection, admission, scheduling, and copy eligibility together;
- target deadline remains anchored to the original signal time rather than moving with predictor latency;
- forecasts that become ready after their target was consumed cannot protect, prefetch, or receive timely credit;
- added explicit `fixed_retain`, `fixed_prefetch`, `fixed_admit_prefetch`, and `legacy_full_manager` aliases while preserving historical policy names;
- added request/global forecast-ready and late-candidate counters;
- added four regression tests; the suite now passes 41 tests.

Still blocking A0.2 completion: explicit action event logging, true bounded waiting-queue semantics, static KV reservation, normalized pressure fields, explicit Stream-and-Evict, and deterministic concurrency replay.

Immediately safe next implementation slice: separate running copy-engine slots from bounded waiting queues and add queue wait/occupancy metrics plus demand-priority regressions.
