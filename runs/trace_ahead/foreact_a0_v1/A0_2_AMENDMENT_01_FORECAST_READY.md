# A0.2 amendment 01: forecast-ready semantics and fixed-action aliases

Frozen: 2026-08-11T04:53:39Z

## Visibility statement

- M4 test was not replayed or used for this implementation decision.
- A-dev policy outcomes were not run or inspected.
- A-holdout route contents were not downloaded; its local directory was confirmed absent after implementation.
- The change was selected from the predeclared A0 capability audit, not from phase-separation quality.

## Resolved semantic rule

`predictor_latency` now delays information availability, not only transfer start.

```text
signal_time
→ forecast_ready_time = signal_time + predictor_latency
→ create ForecastTicket/FutureUse and permit policy decisions
→ queue/copy service
→ target deadline anchored at signal_time + ahead
```

Before `forecast_ready_time`, a prediction cannot:

- protect a resident expert;
- affect admission or victim selection;
- enter a scheduler or reserve copy service;
- create a prediction context or receive timely-hit credit.

If the target context has already been consumed when the forecast becomes ready, its candidates are counted as late and discarded without policy effect. Pending events from a completed request are removed before the next request.

## Explicit Track A aliases

- `fixed_retain`: prediction-aware future eviction/protection, no speculative copy and no History/Prefill retention manager.
- `fixed_prefetch`: prediction copy with historical prefetch/LRU semantics, no future-aware admission or eviction.
- `fixed_admit_prefetch`: the same prediction copy with future-aware admission enabled.
- `legacy_full_manager`: explicit alias for the historical Full Manager bundle; remains a secondary mixed-signal reference.

Historical policy names and default `predictor_latency=0` behavior remain available for M4 reproduction.

## Verification

Command:

```text
PYTHONPATH=. python3 tests/test_trace_ahead.py
```

Result: 41 tests passed.

New tests cover:

- explicit alias contracts;
- predictor latency turning a timely prefetch into a late prefetch;
- a forecast ready after target consumption producing no retention/prefetch effect;
- rejection of negative predictor latency.

## Frozen file hashes

```text
b3f9b42fd38802c08eed9b7b7644b4b82d06ea740ed91c7521e833c9eef76db7  trace_ahead/policies.py
6a05eae41ee51231ce551eaae0a8bfb2af8d9ed7f81340abf787ea8b98a23754  trace_ahead/simulator.py
b329199680b9bcb7b4fa784f0c36614ffbfc0a619d285cc81834b500044c918a  scripts/simulate_trace_prefetch.py
638c0cde2de7998067030fa88f1d757c16a54e318229a7408d43137549211446  tests/test_trace_ahead.py
7e5df02f056ea23d9b24720ee6e2742d2891a36bc76105f10a8d9ac0bb4aed0a  runs/trace_ahead/foreact_a0_v1/A0_SIMULATOR_CAPABILITY_AUDIT.md
3ddb4c77ace4c0f937a37e3893a276c4c75de1f21298a6fa7aa1af9307ad931f  runs/trace_ahead/foreact_a0_v1/A0_FREEZE_MANIFEST.json
```

## Remaining blockers

This amendment does not complete A0.2. Bounded waiting-queue semantics, queue metrics, static KV reservation, normalized pressure outputs, Stream-and-Evict, explicit action-event logs, and concurrency replay remain pending. No Track A result may be interpreted before the required semantics are frozen.
