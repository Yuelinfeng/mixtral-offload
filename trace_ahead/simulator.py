"""Batch-size-one, decode-only trace-driven offload simulator.

Times are normalized slots: one layer computation costs one slot and one
expert transfer costs ``rho`` slots.  This is deliberately a parameterized
model, not a claim about wall-clock milliseconds.
"""
from __future__ import annotations

import math
import heapq
from bisect import bisect_right
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Any, Iterable, Mapping, Sequence

from .future_use import FutureUse, future_use_from_prediction
from .layer_policy import LayerPolicyEntry, LayerPolicyTable
from .loader import TraceRequest
from .policies import (
    PolicySpec,
    TransferValue,
    admission_score,
    choose_victim,
    policy_spec,
    transfer_value,
)
from .predictors import OraclePredictor
from .retention import OnlineRetentionManager, RetentionHeapIndex


Key = tuple[int, int]
Context = tuple[str, int, int]  # request id, token index, target layer


@dataclass
class Transfer:
    transfer_id: int
    key: Key
    start_time: float
    ready_time: float
    kind: str
    engine_id: int
    not_before: float = 0.0
    contexts: set[Context] = field(default_factory=set)
    used: bool = False
    correct: bool = False
    timely: bool = False


@dataclass(order=True)
class ForecastReadyEvent:
    """A forecast that cannot affect policy before ``ready_time``."""

    ready_time: float
    event_id: int
    signal_time: float = field(compare=False)
    request: TraceRequest = field(compare=False)
    token_index: int = field(compare=False)
    source_layer: int = field(compare=False)


@dataclass
class RequestSimulationResult:
    """One request's contribution while preserving cross-request cache state."""

    request_id: str
    request_index: int
    decode_tokens: int
    start_time: float
    end_time: float
    token_latencies: list[float]
    counters: dict[str, float | int]
    prefetch_transfers: int = 0
    demand_transfer_starts: int = 0
    useful_prefetch_transfers: int = 0
    useless_prefetch_transfers: int = 0
    correct_prefetch_transfers: int = 0


@dataclass
class SimulationResult:
    policy: str
    ahead: int | str
    cache_fraction: float
    cache_capacity_experts: int
    rho: float
    copy_engines: int
    queue_depth: int | None
    predictor: str
    layer_policy: str | None = None
    retention_decay: float | None = None
    retention_prefill_weight: float = 0.0
    retention_history_weight: float = 0.0
    retention_prediction_weight: float = 0.0
    retention_victim_window: int = 0
    retention_index_mode: str = "disabled"
    manager_decisions: int = 0
    manager_candidates_examined: int = 0
    manager_decision_time_ns: int = 0
    manager_max_decision_time_ns: int = 0
    manager_update_events: int = 0
    manager_update_time_ns: int = 0
    manager_max_update_time_ns: int = 0
    prefetch_budget_bytes_per_token: int | None = None
    prefetch_budget_window_tokens: int = 1
    prefetch_budget_bytes_allowed: int = 0
    prefetch_budget_bytes_spent: int = 0
    budget_rejected_prefetches: int = 0
    requests: int = 0
    decode_tokens: int = 0
    total_time: float = 0.0
    demand_stall_time: float = 0.0
    required_experts: int = 0
    cache_hits: int = 0
    timely_hits: int = 0
    late_prefetch_hits: int = 0
    demand_misses: int = 0
    prefetch_transfers: int = 0
    scheduled_prefetch_transfers: int = 0
    unstarted_prefetches_at_end: int = 0
    demand_transfers: int = 0
    useful_prefetch_transfers: int = 0
    useless_prefetch_transfers: int = 0
    correct_prefetch_transfers: int = 0
    correct_but_late_transfers: int = 0
    rejected_prefetches: int = 0
    confidence_rejected_prefetches: int = 0
    deadline_rejected_prefetches: int = 0
    stall_value_rejected_prefetches: int = 0
    stall_value_admitted_prefetches: int = 0
    partial_value_prefetches: int = 0
    estimated_stall_reduction: float = 0.0
    estimated_bandwidth_cost: float = 0.0
    estimated_eviction_cost: float = 0.0
    estimated_net_value: float = 0.0
    prediction_candidates: int = 0
    forecast_ready_events: int = 0
    late_forecast_candidates: int = 0
    merged_inflight: int = 0
    copy_engine_overlap_count: int = 0
    evictions: int = 0
    token_latencies: list[float] = field(default_factory=list)
    request_times: list[float] = field(default_factory=list)
    request_results: list[RequestSimulationResult] = field(default_factory=list)

    def as_dict(self, expert_bytes: int = 1) -> dict[str, Any]:
        total_transfers = self.prefetch_transfers + self.demand_transfers
        total_bytes = total_transfers * expert_bytes
        useful = self.useful_prefetch_transfers * expert_bytes
        return {
            "policy": self.policy,
            "ahead": self.ahead,
            "cache_fraction": self.cache_fraction,
            "cache_capacity_experts": self.cache_capacity_experts,
            "rho": self.rho,
            "copy_engines": self.copy_engines,
            "queue_depth": self.queue_depth if self.queue_depth is not None else "unlimited",
            "predictor": self.predictor,
            "layer_policy": self.layer_policy or "uniform",
            "retention_decay": self.retention_decay if self.retention_decay is not None else "disabled",
            "retention_prefill_weight": self.retention_prefill_weight,
            "retention_history_weight": self.retention_history_weight,
            "retention_prediction_weight": self.retention_prediction_weight,
            "retention_victim_window": self.retention_victim_window,
            "retention_index_mode": self.retention_index_mode,
            "manager_decisions": self.manager_decisions,
            "manager_candidates_examined": self.manager_candidates_examined,
            "manager_candidates_per_decision": (
                self.manager_candidates_examined / self.manager_decisions
                if self.manager_decisions
                else 0.0
            ),
            "manager_decision_time_total_ms": self.manager_decision_time_ns / 1e6,
            "manager_decision_time_us_per_eviction": (
                self.manager_decision_time_ns / self.manager_decisions / 1e3
                if self.manager_decisions
                else 0.0
            ),
            "manager_decision_time_max_us": self.manager_max_decision_time_ns / 1e3,
            "manager_update_events": self.manager_update_events,
            "manager_update_time_total_ms": self.manager_update_time_ns / 1e6,
            "manager_update_time_us_per_event": (
                self.manager_update_time_ns / self.manager_update_events / 1e3
                if self.manager_update_events
                else 0.0
            ),
            "manager_update_time_max_us": self.manager_max_update_time_ns / 1e3,
            "manager_cpu_time_total_ms": (
                self.manager_decision_time_ns + self.manager_update_time_ns
            )
            / 1e6,
            "manager_cpu_time_us_per_decode_token": (
                (self.manager_decision_time_ns + self.manager_update_time_ns)
                / self.decode_tokens
                / 1e3
                if self.decode_tokens
                else 0.0
            ),
            "prefetch_budget_bytes_per_token": (
                self.prefetch_budget_bytes_per_token
                if self.prefetch_budget_bytes_per_token is not None
                else "unlimited"
            ),
            "prefetch_budget_window_tokens": self.prefetch_budget_window_tokens,
            "requests": self.requests,
            "decode_tokens": self.decode_tokens,
            "total_time_normalized": self.total_time,
            "demand_stall_time_normalized": self.demand_stall_time,
            "estimated_tpot_normalized": self.total_time / self.decode_tokens if self.decode_tokens else 0.0,
            "p50_token_latency_normalized": _percentile(self.token_latencies, 0.50),
            "p95_token_latency_normalized": _percentile(self.token_latencies, 0.95),
            "p99_token_latency_normalized": _percentile(self.token_latencies, 0.99),
            "cache_hit_rate": self.cache_hits / max(1, self.required_experts),
            "timely_hit_rate": self.timely_hits / max(1, self.required_experts),
            "late_prefetch_hits": self.late_prefetch_hits,
            "demand_misses": self.demand_misses,
            "total_h2d_bytes": total_bytes,
            "prefetch_h2d_bytes": self.prefetch_transfers * expert_bytes,
            "scheduled_prefetches": self.scheduled_prefetch_transfers,
            "scheduled_prefetch_bytes": self.scheduled_prefetch_transfers * expert_bytes,
            "unstarted_prefetches_at_end": self.unstarted_prefetches_at_end,
            "prefetch_budget_bytes_allowed": self.prefetch_budget_bytes_allowed,
            "prefetch_budget_bytes_spent": self.prefetch_budget_bytes_spent,
            "prefetch_budget_utilization": (
                self.prefetch_budget_bytes_spent / self.prefetch_budget_bytes_allowed
                if self.prefetch_budget_bytes_allowed
                else 0.0
            ),
            "budget_rejected_prefetches": self.budget_rejected_prefetches,
            "demand_load_bytes": self.demand_transfers * expert_bytes,
            "useful_prefetch_bytes": useful,
            "useless_prefetch_bytes": self.useless_prefetch_transfers * expert_bytes,
            "correct_prefetch_bytes": self.correct_prefetch_transfers * expert_bytes,
            "correct_but_late_bytes": self.correct_but_late_transfers * expert_bytes,
            "rejected_prefetches": self.rejected_prefetches,
            "confidence_rejected_prefetches": self.confidence_rejected_prefetches,
            "deadline_rejected_prefetches": self.deadline_rejected_prefetches,
            "stall_value_rejected_prefetches": self.stall_value_rejected_prefetches,
            "stall_value_admitted_prefetches": self.stall_value_admitted_prefetches,
            "partial_value_prefetches": self.partial_value_prefetches,
            "estimated_stall_reduction_normalized": self.estimated_stall_reduction,
            "estimated_bandwidth_cost_normalized": self.estimated_bandwidth_cost,
            "estimated_eviction_cost_normalized": self.estimated_eviction_cost,
            "estimated_net_value_normalized": self.estimated_net_value,
            "prediction_candidates": self.prediction_candidates,
            "forecast_ready_events": self.forecast_ready_events,
            "late_forecast_candidates": self.late_forecast_candidates,
            "inflight_merged": self.merged_inflight,
            "copy_engine_overlap_count": self.copy_engine_overlap_count,
            "evictions": self.evictions,
            "simulation_time_model": "normalized_layer_slot",
        }

    def request_dicts(self, expert_bytes: int = 1) -> list[dict[str, Any]]:
        """Return request-level rows suitable for paired policy comparisons.

        Cache and retention state remain continuous across requests.  Event
        counters are assigned to the request in which the event occurs, while
        H2D transfers are assigned by their actual start time.  Consequently,
        speculative copies that never start consume no request-level bytes.
        """
        common = {
            "policy": self.policy,
            "ahead": self.ahead,
            "cache_fraction": self.cache_fraction,
            "cache_capacity_experts": self.cache_capacity_experts,
            "rho": self.rho,
            "copy_engines": self.copy_engines,
            "queue_depth": self.queue_depth if self.queue_depth is not None else "unlimited",
            "predictor": self.predictor,
            "layer_policy": self.layer_policy or "uniform",
            "retention_decay": self.retention_decay if self.retention_decay is not None else "disabled",
            "retention_prefill_weight": self.retention_prefill_weight,
            "retention_history_weight": self.retention_history_weight,
            "retention_prediction_weight": self.retention_prediction_weight,
            "retention_victim_window": self.retention_victim_window,
            "retention_index_mode": self.retention_index_mode,
            "prefetch_budget_bytes_per_token": (
                self.prefetch_budget_bytes_per_token
                if self.prefetch_budget_bytes_per_token is not None
                else "unlimited"
            ),
            "prefetch_budget_window_tokens": self.prefetch_budget_window_tokens,
        }
        rows: list[dict[str, Any]] = []
        for request in self.request_results:
            required = int(request.counters.get("required_experts", 0))
            total_transfers = request.prefetch_transfers + request.demand_transfer_starts
            row = {
                **common,
                "request_id": request.request_id,
                "request_index": request.request_index,
                "decode_tokens": request.decode_tokens,
                "total_time_normalized": request.end_time - request.start_time,
                "demand_stall_time_normalized": request.counters.get("demand_stall_time", 0.0),
                "estimated_tpot_normalized": (
                    (request.end_time - request.start_time) / request.decode_tokens
                    if request.decode_tokens
                    else 0.0
                ),
                "p50_token_latency_normalized": _percentile(request.token_latencies, 0.50),
                "p95_token_latency_normalized": _percentile(request.token_latencies, 0.95),
                "p99_token_latency_normalized": _percentile(request.token_latencies, 0.99),
                "cache_hit_rate": request.counters.get("cache_hits", 0) / max(1, required),
                "timely_hit_rate": request.counters.get("timely_hits", 0) / max(1, required),
                "total_h2d_bytes": total_transfers * expert_bytes,
                "prefetch_h2d_bytes": request.prefetch_transfers * expert_bytes,
                "scheduled_prefetch_bytes": int(
                    request.counters.get("scheduled_prefetches", 0)
                )
                * expert_bytes,
                "demand_load_bytes": request.demand_transfer_starts * expert_bytes,
                "useful_prefetch_bytes": request.useful_prefetch_transfers * expert_bytes,
                "useless_prefetch_bytes": request.useless_prefetch_transfers * expert_bytes,
                "correct_prefetch_bytes": request.correct_prefetch_transfers * expert_bytes,
                "correct_but_late_bytes": int(
                    request.counters.get("correct_but_late_transfers", 0)
                )
                * expert_bytes,
                "estimated_stall_reduction_normalized": request.counters.get(
                    "estimated_stall_reduction", 0.0
                ),
                "estimated_bandwidth_cost_normalized": request.counters.get(
                    "estimated_bandwidth_cost", 0.0
                ),
                "estimated_eviction_cost_normalized": request.counters.get(
                    "estimated_eviction_cost", 0.0
                ),
                "estimated_net_value_normalized": request.counters.get(
                    "estimated_net_value", 0.0
                ),
                "inflight_merged": request.counters.get("merged_inflight", 0),
                "simulation_time_model": "normalized_layer_slot",
            }
            row.update(request.counters)
            # Keep byte accounting based on actual transfer starts even though
            # the internal event counters use transfer counts.
            row["total_h2d_bytes"] = total_transfers * expert_bytes
            row["prefetch_h2d_bytes"] = request.prefetch_transfers * expert_bytes
            row["demand_load_bytes"] = request.demand_transfer_starts * expert_bytes
            rows.append(row)
        return rows


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    position = (len(values) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return values[lo]
    return values[lo] + (position - lo) * (values[hi] - values[lo])


class TraceSimulator:
    def __init__(
        self,
        *,
        num_layers: int,
        num_experts: int,
        top_k: int,
        policy: str,
        cache_fraction: float,
        rho: float,
        copy_engines: int = 1,
        queue_depth: int | None = None,
        predictor_name: str = "transition",
        prefetch_k: int = 4,
        ahead: int = 1,
        predictor_latency: float = 0.0,
        expert_bytes: int = 1,
        prefetch_budget_bytes_per_token: int | None = None,
        prefetch_budget_window_tokens: int = 1,
        bandwidth_cost_weight: float = 0.0,
        eviction_cost_weight: float = 0.0,
        retention_decay: float = 0.9,
        retention_prefill_weight: float = 1.0,
        retention_history_weight: float = 1.0,
        retention_prediction_weight: float = 0.0,
        retention_victim_window: int = 64,
        retention_index_mode: str = "window_scan",
        prediction_events: Mapping[tuple[str, int, int, int], Mapping[int, tuple[float, ...]]] | None = None,
        layer_policy: LayerPolicyTable | None = None,
    ) -> None:
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.top_k = top_k
        self.spec = policy_spec(policy)
        if layer_policy is not None:
            layer_policy.validate(num_layers)
        effective_prefetch_k = layer_policy.max_prefetch_k if layer_policy is not None else prefetch_k
        if effective_prefetch_k == 0 and self.spec.prefetch:
            # Explicit M2 invariant: disabling prediction reduces a
            # prediction policy to DemandOnly rather than silently retaining
            # a different cache policy.
            self.spec = PolicySpec(policy, False, False, False, False, False)
        self.cache_fraction = cache_fraction
        self.capacity = max(0, int(math.floor(num_layers * num_experts * cache_fraction)))
        self.rho = rho
        self.copy_engines = max(1, copy_engines)
        self.queue_depth = queue_depth
        self.predictor_name = predictor_name
        self.prefetch_k = prefetch_k
        self.ahead = ahead
        if predictor_latency < 0:
            raise ValueError("predictor latency must be non-negative")
        self.predictor_latency = predictor_latency
        self.expert_bytes = expert_bytes
        if prefetch_budget_bytes_per_token is not None and prefetch_budget_bytes_per_token < 0:
            raise ValueError("prefetch byte budget per token must be non-negative")
        if prefetch_budget_window_tokens <= 0:
            raise ValueError("prefetch budget window must contain at least one token")
        self.prefetch_budget_bytes_per_token = prefetch_budget_bytes_per_token
        self.prefetch_budget_window_tokens = prefetch_budget_window_tokens
        self.prefetch_budget_spent_by_window: dict[tuple[str, int], int] = {}
        if bandwidth_cost_weight < 0 or eviction_cost_weight < 0:
            raise ValueError("scheduler cost weights must be non-negative")
        self.bandwidth_cost_weight = bandwidth_cost_weight
        self.eviction_cost_weight = eviction_cost_weight
        self.retention = (
            OnlineRetentionManager(
                num_layers=num_layers,
                decay=retention_decay,
                prefill_weight=retention_prefill_weight,
                history_weight=retention_history_weight,
                prediction_weight=retention_prediction_weight,
            )
            if self.spec.retention_manager
            else None
        )
        self.retention_decay = retention_decay
        self.retention_prefill_weight = retention_prefill_weight
        self.retention_history_weight = retention_history_weight
        self.retention_prediction_weight = retention_prediction_weight
        if retention_index_mode not in {"window_scan", "global_heap"}:
            raise ValueError("retention index mode must be window_scan or global_heap")
        self.retention_index_mode = retention_index_mode
        if retention_victim_window <= 0:
            raise ValueError("retention victim window must be positive")
        self.retention_victim_window = retention_victim_window
        self.retention_index = (
            RetentionHeapIndex(self.retention)
            if self.retention is not None and retention_index_mode == "global_heap"
            else None
        )
        self.prediction_events = prediction_events or {}
        self.layer_policy = layer_policy
        self.release_policy = layer_policy.by_source if layer_policy is not None else {}

        self.now = 0.0
        self.engine_free = [0.0] * self.copy_engines
        self.engine_prefetch: list[list[Transfer]] = [[] for _ in range(self.copy_engines)]
        self.engine_demand: list[list[Transfer]] = [[] for _ in range(self.copy_engines)]
        self.resident: set[Key] = set()
        self.lru_order: OrderedDict[Key, None] = OrderedDict()
        self.future_heap: list[tuple[float, float, float, int, int, int]] = []
        self.future_versions: dict[Key, int] = {}
        self.last_used: dict[Key, float] = {}
        self.inflight: dict[Key, Transfer] = {}
        self.resident_transfer: dict[Key, Transfer] = {}
        self.transfers: list[Transfer] = []
        self.future: dict[Key, FutureUse] = {}
        self.contexts: dict[Context, dict[Key, tuple[float, ...]]] = {}
        self.next_transfer_id = 0
        self.forecast_ready_heap: list[ForecastReadyEvent] = []
        self.next_forecast_event_id = 0
        self.consumed_contexts: set[Context] = set()
        self.protected_keys: set[Key] = set()
        self.eviction_count = 0
        self.manager_decisions = 0
        self.manager_candidates_examined = 0
        self.manager_decision_time_ns = 0
        self.manager_max_decision_time_ns = 0
        self.manager_update_events = 0
        self.manager_update_time_ns = 0
        self.manager_max_update_time_ns = 0

    def _cache_enabled(self) -> bool:
        return self.spec.cache_demand and self.capacity > 0

    def _record_manager_update(self, started_ns: int) -> None:
        elapsed = perf_counter_ns() - started_ns
        self.manager_update_events += 1
        self.manager_update_time_ns += elapsed
        self.manager_max_update_time_ns = max(
            self.manager_max_update_time_ns, elapsed
        )

    def _evict_if_needed(self, future_aware: bool) -> bool:
        while len(self.resident) >= self.capacity > 0:
            if self.retention is not None:
                decision_start = perf_counter_ns()
                if self.retention_index is not None:
                    victim, examined = self.retention_index.choose_victim(
                        self.protected_keys
                    )
                else:
                    candidates: list[Key] = []
                    for key in self.lru_order:
                        if key not in self.resident or key in self.protected_keys:
                            continue
                        candidates.append(key)
                        if len(candidates) >= self.retention_victim_window:
                            break
                    examined = len(candidates)
                    victim = (
                        min(
                            candidates,
                            key=lambda key: (
                                self.retention.value(
                                    key,
                                    future=self.future.get(key),
                                    now=self.now,
                                ).total,
                                self.last_used.get(key, float("-inf")),
                                key,
                            ),
                        )
                        if candidates
                        else None
                    )
                elapsed = perf_counter_ns() - decision_start
                self.manager_decisions += 1
                self.manager_candidates_examined += examined
                self.manager_decision_time_ns += elapsed
                self.manager_max_decision_time_ns = max(
                    self.manager_max_decision_time_ns, elapsed
                )
                if victim is None:
                    return False
            elif future_aware and self.protected_keys:
                candidates = self.resident - self.protected_keys
                if not candidates:
                    return False
                victim = choose_victim(
                    candidates,
                    self.last_used,
                    self.future,
                    now=self.now,
                    future_aware=True,
                )
            elif future_aware:
                victim = self._future_victim()
            else:
                victim = next(
                    (
                        key
                        for key in self.lru_order
                        if key in self.resident and key not in self.protected_keys
                    ),
                    None,
                )
            if victim is None:
                return False
            self.resident.remove(victim)
            if self.retention_index is not None:
                update_start = perf_counter_ns()
                self.retention_index.remove(victim)
                self._record_manager_update(update_start)
            self.lru_order.pop(victim, None)
            self.last_used.pop(victim, None)
            self.resident_transfer.pop(victim, None)
            self.eviction_count += 1
        return True

    def _touch(self, key: Key, now: float) -> None:
        self.last_used[key] = now
        self.lru_order.pop(key, None)
        self.lru_order[key] = None
        if self.retention_index is not None:
            update_start = perf_counter_ns()
            if key in self.retention_index.scores:
                self.retention_index.touch(key, last_used=now)
            elif key in self.resident:
                self.retention_index.add(
                    key,
                    future=self.future.get(key),
                    now=now,
                    last_used=now,
                )
            self._record_manager_update(update_start)
        self._push_future_entry(key)

    def _push_future_entry(self, key: Key) -> None:
        version = self.future_versions.get(key, 0) + 1
        self.future_versions[key] = version
        future = self.future.get(key)
        if future is not None and future.expiry_time is not None and future.expiry_time <= self.now:
            future = None
        heapq.heappush(
            self.future_heap,
            (
                1.0 if future is not None else 0.0,
                admission_score(future, now=self.now),
                self.last_used.get(key, float("-inf")),
                key[0],
                key[1],
                version,
            ),
        )

    def _future_victim(self) -> Key | None:
        # Rebuild occasionally so repeated future-use updates do not make the
        # heap grow without bound.  The heap ordering is equivalent to the
        # explicit FutureUse-aware victim ordering in policies.py.
        if len(self.future_heap) > max(1024, 4 * max(1, len(self.resident))):
            self.future_heap = []
            for key in self.resident:
                self._push_future_entry(key)
        while self.future_heap:
            _, _, _, layer, expert, version = heapq.heappop(self.future_heap)
            key = (layer, expert)
            if key in self.resident and self.future_versions.get(key) == version:
                return key
        return choose_victim(
            self.resident, self.last_used, self.future, now=self.now, future_aware=True
        )

    def _admit(self, key: Key, future_aware: bool) -> bool:
        if not self._cache_enabled():
            return False
        if key in self.resident or key in self.inflight:
            return True
        if not self._evict_if_needed(future_aware):
            return False
        return True

    def _ready(self, key: Key, now: float) -> tuple[bool, float, Transfer | None]:
        if key in self.resident:
            return True, now, self.resident_transfer.get(key)
        transfer = self.inflight.get(key)
        if transfer is None:
            return False, now, None
        if transfer.ready_time <= now:
            self.inflight.pop(key, None)
            if self._cache_enabled() and self.capacity > 0:
                self._evict_if_needed(self.spec.future_eviction)
                self.resident.add(key)
                self.resident_transfer[key] = transfer
                self._touch(key, now)
            return True, transfer.ready_time, transfer
        return False, transfer.ready_time, transfer

    def _retire_completed(self, now: float) -> None:
        """Remove completed copies from in-flight state and admit them to cache."""
        completed = [transfer for transfer in self.inflight.values() if transfer.ready_time <= now]
        for transfer in completed:
            if self.inflight.get(transfer.key) is not transfer:
                continue
            self.inflight.pop(transfer.key, None)
            if self._cache_enabled() and self.capacity > 0:
                self._evict_if_needed(self.spec.future_eviction)
                self.resident.add(transfer.key)
                self.resident_transfer[transfer.key] = transfer
                self._touch(transfer.key, now)

    def _prefetch_priority(self, transfer: Transfer) -> tuple[float, float, int, int, int]:
        future = self.future.get(transfer.key)
        deadline = future.deadline if future is not None and future.deadline is not None else float("inf")
        score = admission_score(future, now=self.now)
        return (deadline, -score, transfer.key[0], transfer.key[1], transfer.transfer_id)

    def _eviction_opportunity_cost(self, key: Key) -> float:
        """Estimate value lost if admitting ``key`` displaces a resident entry."""
        if (
            self.eviction_cost_weight <= 0
            or key in self.resident
            or key in self.inflight
            or len(self.resident) < self.capacity
        ):
            return 0.0
        victim = choose_victim(
            self.resident,
            self.last_used,
            self.future,
            now=self.now,
            future_aware=self.spec.future_eviction,
        )
        victim_future = self.future.get(victim) if victim is not None else None
        if victim_future is None:
            return 0.0
        if (
            victim_future.expiry_time is not None
            and victim_future.expiry_time <= self.now
        ):
            return 0.0
        # Keeping a predicted resident expert can avoid at most one expert-copy
        # interval for this FutureUse record.
        return self.eviction_cost_weight * victim_future.probability * self.rho

    def _engine_fixed_until(self, engine: int) -> float:
        active_prefetch = [
            transfer.ready_time
            for transfer in self.engine_prefetch[engine]
            if transfer.start_time < self.now < transfer.ready_time
            and self.inflight.get(transfer.key) is transfer
        ]
        pending_demand = [
            transfer.ready_time
            for transfer in self.engine_demand[engine]
            if transfer.ready_time > self.now and self.inflight.get(transfer.key) is transfer
        ]
        return max([self.now, *active_prefetch, *pending_demand])

    def _deadline_engine(self, key: Key, future: FutureUse) -> int | None:
        """Choose an engine only when the candidate can still meet its deadline."""
        if future.deadline is None:
            return min(range(self.copy_engines), key=lambda engine: (self.engine_free[engine], engine))
        candidate_priority = (
            future.deadline,
            -admission_score(future, now=self.now),
            key[0],
            key[1],
            self.next_transfer_id,
        )
        choices: list[tuple[float, int]] = []
        for engine in range(self.copy_engines):
            queued = [
                transfer
                for transfer in self.engine_prefetch[engine]
                if transfer.start_time >= self.now and self.inflight.get(transfer.key) is transfer
            ]
            priorities = []
            for transfer in queued:
                queued_future = self.future.get(transfer.key)
                queued_deadline = (
                    queued_future.deadline
                    if queued_future is not None and queued_future.deadline is not None
                    else float("inf")
                )
                priorities.append(
                    (self._prefetch_priority(transfer), False, transfer.not_before, queued_deadline)
                )
            priorities.append(
                (candidate_priority, True, self.now, future.deadline)
            )
            cursor = self._engine_fixed_until(engine)
            candidate_ready = float("inf")
            feasible = True
            for _, is_candidate, not_before, deadline in sorted(priorities, key=lambda item: item[0]):
                cursor = max(cursor, not_before)
                cursor += self.rho
                if cursor > deadline + 1e-12:
                    feasible = False
                if is_candidate:
                    candidate_ready = cursor
            if feasible and candidate_ready <= future.deadline + 1e-12:
                choices.append((candidate_ready, engine))
        return min(choices)[1] if choices else None

    def _stall_projection(
        self,
        engine: int,
        candidate: tuple[Key, FutureUse, float, int] | None = None,
    ) -> list[tuple[Transfer | None, Key, float, TransferValue]]:
        """Greedily project queued copies by expected saved stall per slot."""
        pending: list[tuple[Transfer | None, Key, FutureUse, float, int]] = []
        for transfer in self.engine_prefetch[engine]:
            if transfer.start_time < self.now or self.inflight.get(transfer.key) is not transfer:
                continue
            future = self.future.get(transfer.key)
            if future is None:
                continue
            pending.append(
                (transfer, transfer.key, future, transfer.not_before, transfer.transfer_id)
            )
        if candidate is not None:
            key, future, not_before, transfer_id = candidate
            pending.append((None, key, future, not_before, transfer_id))

        cursor = self._engine_fixed_until(engine)
        projection: list[tuple[Transfer | None, Key, float, TransferValue]] = []
        while pending:
            ranked: list[
                tuple[tuple[float, float, float, int, int, int], int, float, TransferValue]
            ] = []
            for index, (_, key, future, not_before, transfer_id) in enumerate(pending):
                ready = max(cursor, not_before) + self.rho
                value = transfer_value(
                    future,
                    predicted_ready_time=ready,
                    demand_service_time=self.rho,
                )
                deadline = (
                    future.deadline
                    if future.deadline is not None
                    else float("inf")
                )
                ranked.append(
                    (
                        (
                            value.expected_stall_reduction / self.rho,
                            -deadline,
                            future.confidence,
                            -key[0],
                            -key[1],
                            -transfer_id,
                        ),
                        index,
                        ready,
                        value,
                    )
                )
            _, selected, ready, value = max(ranked, key=lambda item: item[0])
            transfer, key, _, not_before, _ = pending.pop(selected)
            cursor = max(cursor, not_before) + self.rho
            projection.append((transfer, key, ready, value))
        return projection

    def _stall_engine(
        self, key: Key, future: FutureUse
    ) -> tuple[int, TransferValue] | None:
        """Choose an engine only if the candidate has positive incremental value."""
        fixed_bandwidth_cost = self.bandwidth_cost_weight * self.rho
        eviction_cost = self._eviction_opportunity_cost(key)
        choices: list[tuple[float, float, int, TransferValue]] = []
        candidate = (key, future, self.now, self.next_transfer_id)
        for engine in range(self.copy_engines):
            baseline = self._stall_projection(engine)
            baseline_total = sum(
                value.expected_stall_reduction for _, _, _, value in baseline
            )
            projected = self._stall_projection(engine, candidate)
            candidate_row = next(row for row in projected if row[0] is None)
            existing_total = sum(
                value.expected_stall_reduction
                for transfer, _, _, value in projected
                if transfer is not None
            )
            queue_opportunity_cost = max(0.0, baseline_total - existing_total)
            candidate_ready = candidate_row[2]
            value = transfer_value(
                future,
                predicted_ready_time=candidate_ready,
                demand_service_time=self.rho,
                bandwidth_cost=fixed_bandwidth_cost + queue_opportunity_cost,
                eviction_cost=eviction_cost,
            )
            choices.append((value.net_value, -candidate_ready, -engine, value))
        best = max(choices, key=lambda item: item[:3])
        if best[0] <= 1e-12:
            return None
        return -best[2], best[3]

    @staticmethod
    def _record_transfer_value(future: FutureUse, value: TransferValue) -> None:
        future.predicted_ready_time = value.predicted_ready_time
        future.demand_ready_time = value.demand_ready_time
        future.expected_stall_reduction = value.expected_stall_reduction
        future.bandwidth_cost = value.bandwidth_cost
        future.eviction_cost = value.eviction_cost
        future.net_value = value.net_value

    def _reschedule_prefetch_engine(self, engine: int) -> None:
        """Reorder not-yet-started speculative copies by deadline and value."""
        if self.spec.stall_scheduler:
            projection = self._stall_projection(engine)
            cursor = self._engine_fixed_until(engine)
            for transfer, key, _, _ in projection:
                assert transfer is not None
                cursor = max(cursor, transfer.not_before)
                transfer.start_time = cursor
                transfer.ready_time = cursor + self.rho
                cursor = transfer.ready_time
                future = self.future.get(key)
                if future is not None:
                    value = transfer_value(
                        future,
                        predicted_ready_time=transfer.ready_time,
                        demand_service_time=self.rho,
                        bandwidth_cost=future.bandwidth_cost,
                        eviction_cost=future.eviction_cost,
                    )
                    self._record_transfer_value(future, value)
            self.engine_free[engine] = max(cursor, self._engine_fixed_until(engine))
            return
        queued = [
            transfer
            for transfer in self.engine_prefetch[engine]
            if transfer.start_time >= self.now and self.inflight.get(transfer.key) is transfer
        ]
        cursor = self._engine_fixed_until(engine)
        for transfer in sorted(queued, key=self._prefetch_priority):
            cursor = max(cursor, transfer.not_before)
            transfer.start_time = cursor
            transfer.ready_time = cursor + self.rho
            cursor = transfer.ready_time
        self.engine_free[engine] = max(cursor, self._engine_fixed_until(engine))

    def _schedule(
        self,
        key: Key,
        *,
        kind: str,
        context: Context | None,
        future: FutureUse | None,
        not_before: float | None = None,
        preferred_engine: int | None = None,
    ) -> Transfer | None:
        if key in self.resident:
            return None
        if key in self.inflight:
            transfer = self.inflight[key]
            if context is not None:
                transfer.contexts.add(context)
            return transfer
        if self.queue_depth is not None and len(self.inflight) >= self.queue_depth:
            return None
        if kind == "demand":
            # Demand may overtake speculative copies that have not started.
            # Running copies remain non-preemptible.
            running_until = []
            for engine_id in range(self.copy_engines):
                self.engine_prefetch[engine_id] = [
                    transfer
                    for transfer in self.engine_prefetch[engine_id]
                    if transfer.ready_time > self.now and self.inflight.get(transfer.key) is transfer
                ]
                active_ready = [
                    transfer.ready_time
                    for transfer in self.engine_prefetch[engine_id]
                    if transfer.start_time < self.now < transfer.ready_time
                ]
                self.engine_demand[engine_id] = [
                    transfer
                    for transfer in self.engine_demand[engine_id]
                    if transfer.ready_time > self.now and self.inflight.get(transfer.key) is transfer
                ]
                demand_ready = [transfer.ready_time for transfer in self.engine_demand[engine_id]]
                running_until.append(max([self.now, *active_ready, *demand_ready]))
            engine = min(range(self.copy_engines), key=lambda i: (running_until[i], i))
            start = running_until[engine]
            for transfer in self.engine_prefetch[engine]:
                if transfer.start_time >= start:
                    transfer.start_time += self.rho
                    transfer.ready_time += self.rho
            self.engine_free[engine] += self.rho
        else:
            engine = (
                preferred_engine
                if preferred_engine is not None
                else min(range(self.copy_engines), key=lambda i: (self.engine_free[i], i))
            )
            start = max(self.now, self.engine_free[engine], not_before if not_before is not None else self.now)
        ready = start + self.rho
        self.engine_free[engine] = max(self.engine_free[engine], ready)
        transfer = Transfer(
            self.next_transfer_id,
            key,
            start,
            ready,
            kind,
            engine,
            not_before=not_before if not_before is not None else self.now,
        )
        self.next_transfer_id += 1
        if context is not None:
            transfer.contexts.add(context)
        self.transfers.append(transfer)
        self.inflight[key] = transfer
        if kind == "prefetch":
            self.engine_prefetch[engine].append(transfer)
            if self.spec.scheduling_enabled:
                self._reschedule_prefetch_engine(engine)
        else:
            self.engine_demand[engine].append(transfer)
        return transfer

    def _promote_for_demand(self, transfer: Transfer) -> None:
        """Move a queued prefetch ahead of other speculative work."""
        if transfer.start_time < self.now:
            return
        engine = transfer.engine_id
        queued = [
            item
            for item in self.engine_prefetch[engine]
            if item.ready_time > self.now and self.inflight.get(item.key) is item
        ]
        self.engine_prefetch[engine] = [item for item in queued if item is not transfer]
        active_ready = [
            item.ready_time
            for item in queued
            if item is not transfer
            if item.start_time < self.now < item.ready_time
        ]
        pending_demand_ready = [
            item.ready_time
            for item in self.engine_demand[engine]
            if item.ready_time > self.now and self.inflight.get(item.key) is item
        ]
        # A promoted prefetch is now part of the demand batch.  It must follow
        # both the non-preemptible running copy and demand copies already
        # queued while iterating over this layer's required experts.
        start = max([self.now, *active_ready, *pending_demand_ready])
        transfer.start_time = start
        transfer.ready_time = start + self.rho
        self.engine_demand[engine].append(transfer)

        # Repack all remaining speculative copies after the promoted demand
        # transfer.  Preserving their current order is sufficient here;
        # scheduler policies will reconsider them at the next release event.
        cursor = transfer.ready_time
        for item in sorted(
            self.engine_prefetch[engine],
            key=lambda value: (value.start_time, value.transfer_id),
        ):
            cursor = max(cursor, item.not_before)
            item.start_time = cursor
            item.ready_time = cursor + self.rho
            cursor = item.ready_time
        self.engine_free[engine] = max(cursor, transfer.ready_time)

    def _prediction_map(
        self, request: TraceRequest, token_index: int, source_layer: int
    ) -> tuple[list[dict[str, Any]], int, int]:
        result: list[dict[str, Any]] = []
        if not self.spec.prediction_enabled:
            return result, 0, 0
        if self.layer_policy is not None:
            entries = self.release_policy.get(source_layer, ())
        else:
            target_layer = source_layer + self.ahead
            entries = (
                LayerPolicyEntry(
                    target_layer=target_layer,
                    source_layer=source_layer,
                    prefetch_k=self.prefetch_k,
                    confidence_threshold=0.0,
                ),
            ) if target_layer < self.num_layers else ()
        candidate_count = 0
        confidence_rejected = 0
        for entry in entries:
            target_layer = entry.target_layer
            if self.predictor_name == "Oracle-Future-Route" or self.spec.name == "oracle":
                experts = request.route(token_index, target_layer)[: entry.prefetch_k]
                scores = tuple(float(entry.prefetch_k - i) for i in range(len(experts)))
            else:
                event = self.prediction_events.get(
                    (request.request_id, token_index, source_layer, target_layer)
                )
                if event is None:
                    continue
                experts = tuple(event.keys())[: entry.prefetch_k]
                scores = tuple(event[expert][0] if event[expert] else 0.0 for expert in experts)
            for expert_id, score in zip(experts, scores):
                candidate_count += 1
                if float(score) < entry.confidence_threshold:
                    confidence_rejected += 1
                    continue
                if self.predictor_name == "Oracle-Future-Route" or self.spec.name == "oracle":
                    probability = 1.0
                else:
                    # Validation-frozen layer policies carry the empirical
                    # precision of their selected candidate set.  Raw router
                    # scores remain the fallback for uniform policies because
                    # they are not calibrated probabilities.
                    validation_precision = entry.validation.get("precision")
                    probability = (
                        float(validation_precision)
                        if validation_precision is not None
                        else min(1.0, max(0.0, float(score)))
                    )
                result.append(
                    {
                        "key": (target_layer, expert_id),
                        "score": float(score),
                        "probability": min(1.0, max(0.0, probability)),
                        "target": target_layer,
                        "ahead": entry.ahead,
                    }
                )
        return result, candidate_count, confidence_rejected

    def _prefetch_budget_window(
        self, request: TraceRequest, token_index: int
    ) -> tuple[tuple[str, int], int]:
        offset = token_index - request.prefill_tokens
        window_index = offset // self.prefetch_budget_window_tokens
        window_start = window_index * self.prefetch_budget_window_tokens
        window_tokens = min(
            self.prefetch_budget_window_tokens,
            request.decode_tokens - window_start,
        )
        bytes_per_token = self.prefetch_budget_bytes_per_token or 0
        return (request.request_id, window_index), bytes_per_token * window_tokens

    def _prefetch_budget_available(
        self, request: TraceRequest, token_index: int
    ) -> bool:
        if self.prefetch_budget_bytes_per_token is None:
            return True
        window, capacity = self._prefetch_budget_window(request, token_index)
        spent = self.prefetch_budget_spent_by_window.get(window, 0)
        return spent + self.expert_bytes <= capacity

    def _spend_prefetch_budget(
        self, request: TraceRequest, token_index: int
    ) -> None:
        if self.prefetch_budget_bytes_per_token is None:
            return
        window, capacity = self._prefetch_budget_window(request, token_index)
        spent = self.prefetch_budget_spent_by_window.get(window, 0) + self.expert_bytes
        if spent > capacity:
            raise AssertionError("prefetch byte budget exceeded")
        self.prefetch_budget_spent_by_window[window] = spent

    def _release_predictions(
        self,
        request: TraceRequest,
        token_index: int,
        source_layer: int,
        result: SimulationResult,
    ) -> None:
        """Queue a forecast; no policy state changes before it is ready."""
        signal_time = self.now
        ready_time = signal_time + self.predictor_latency
        if ready_time <= self.now + 1e-12:
            self._activate_predictions(
                request,
                token_index,
                source_layer,
                signal_time=signal_time,
                result=result,
            )
            return
        heapq.heappush(
            self.forecast_ready_heap,
            ForecastReadyEvent(
                ready_time=ready_time,
                event_id=self.next_forecast_event_id,
                signal_time=signal_time,
                request=request,
                token_index=token_index,
                source_layer=source_layer,
            ),
        )
        self.next_forecast_event_id += 1

    def _advance_to(self, target_time: float, result: SimulationResult) -> None:
        """Advance compute/stall time while activating forecasts in time order."""
        if target_time < self.now - 1e-12:
            raise ValueError("cannot move simulator time backwards")
        while (
            self.forecast_ready_heap
            and self.forecast_ready_heap[0].ready_time <= target_time + 1e-12
        ):
            event = heapq.heappop(self.forecast_ready_heap)
            self.now = max(self.now, event.ready_time)
            self._activate_predictions(
                event.request,
                event.token_index,
                event.source_layer,
                signal_time=event.signal_time,
                result=result,
            )
        self.now = target_time

    def _discard_request_forecasts(self, request_id: str) -> None:
        """Drop forecasts that became ready only after their request completed."""
        if self.forecast_ready_heap:
            self.forecast_ready_heap = [
                event
                for event in self.forecast_ready_heap
                if event.request.request_id != request_id
            ]
            heapq.heapify(self.forecast_ready_heap)
        self.consumed_contexts = {
            context for context in self.consumed_contexts if context[0] != request_id
        }

    def _activate_predictions(
        self,
        request: TraceRequest,
        token_index: int,
        source_layer: int,
        *,
        signal_time: float,
        result: SimulationResult,
    ) -> None:
        self._retire_completed(self.now)
        result.forecast_ready_events += 1
        predictions, candidate_count, confidence_rejected = self._prediction_map(
            request, token_index, source_layer
        )
        result.prediction_candidates += candidate_count
        result.confidence_rejected_prefetches += confidence_rejected
        if self.spec.scheduling_enabled or self.prefetch_budget_bytes_per_token is not None:
            predictions.sort(
                key=lambda item: (
                    int(item["ahead"]),
                    -float(item["probability"]),
                    -float(item["score"]),
                    int(item["target"]),
                    item["key"],
                )
            )
        for item in predictions:
            key: Key = item["key"]
            target_layer = item["target"]
            context = (request.request_id, token_index, target_layer)
            if context in self.consumed_contexts:
                result.late_forecast_candidates += 1
                continue
            score = float(item["score"])
            self.contexts.setdefault(context, {})[key] = (score,)
            deadline = signal_time + int(item["ahead"])
            self.future[key] = future_use_from_prediction(
                layer=key[0],
                expert=key[1],
                score=score,
                probability=float(item["probability"]),
                source=self.predictor_name,
                expected_use_time=deadline,
                deadline=deadline,
                context=context,
            )
            self._push_future_entry(key)
            if self.retention_index is not None:
                update_start = perf_counter_ns()
                self.retention_index.refresh(
                    key, future=self.future[key], now=self.now
                )
                self._record_manager_update(update_start)
            if not self.spec.prefetch:
                # Prediction-only policies use FutureUse for retention and
                # eviction protection without issuing an H2D copy.
                continue
            needs_transfer = key not in self.resident and key not in self.inflight
            if needs_transfer and not self._prefetch_budget_available(request, token_index):
                result.budget_rejected_prefetches += 1
                continue
            preferred_engine = None
            stall_value: TransferValue | None = None
            if self.spec.deadline_scheduler and key not in self.resident and key not in self.inflight:
                preferred_engine = self._deadline_engine(key, self.future[key])
                if preferred_engine is None:
                    result.deadline_rejected_prefetches += 1
                    continue
            elif self.spec.stall_scheduler and key not in self.resident and key not in self.inflight:
                stall_choice = self._stall_engine(key, self.future[key])
                if stall_choice is None:
                    result.stall_value_rejected_prefetches += 1
                    continue
                preferred_engine, stall_value = stall_choice
                self._record_transfer_value(self.future[key], stall_value)
            if not self._admit(key, self.spec.future_admission):
                result.rejected_prefetches += 1
                continue
            transfer_count_before = self.next_transfer_id
            transfer = self._schedule(
                key,
                kind="prefetch",
                context=context,
                future=self.future[key],
                not_before=self.now,
                preferred_engine=preferred_engine,
            )
            if transfer is None and key not in self.resident:
                result.rejected_prefetches += 1
            elif transfer is None:
                # A resident hit still represents a valid timely prediction,
                # but it does not consume additional H2D bytes.
                pass
            elif transfer.kind == "prefetch":
                if self.next_transfer_id > transfer_count_before:
                    self._spend_prefetch_budget(request, token_index)
                    if self.prefetch_budget_bytes_per_token is not None:
                        result.prefetch_budget_bytes_spent += self.expert_bytes
                    result.prefetch_transfers += 1
                    if stall_value is not None:
                        value = self.future[key]
                        result.stall_value_admitted_prefetches += 1
                        if (
                            value.deadline is not None
                            and value.predicted_ready_time is not None
                            and value.predicted_ready_time > value.deadline
                            and value.expected_stall_reduction > 0
                        ):
                            result.partial_value_prefetches += 1
                        result.estimated_stall_reduction += value.expected_stall_reduction
                        result.estimated_bandwidth_cost += value.bandwidth_cost
                        result.estimated_eviction_cost += value.eviction_cost
                        result.estimated_net_value += value.net_value
                else:
                    result.merged_inflight += 1
                if context not in transfer.contexts:
                    transfer.contexts.add(context)
            else:
                result.merged_inflight += 1

    def _demand(self, request: TraceRequest, token_index: int, layer_id: int, result: SimulationResult) -> None:
        self._advance_to(self.now, result)
        required = request.route(token_index, layer_id)
        self.protected_keys = {(layer_id, expert_id) for expert_id in required}
        result.required_experts += len(required)
        demand_time = self.now
        self._retire_completed(demand_time)
        context = (request.request_id, token_index, layer_id)
        predicted_keys = self.contexts.get(context, {})
        self.consumed_contexts.add(context)
        pending: list[tuple[Key, Transfer, bool]] = []
        for expert_id in required:
            key = (layer_id, expert_id)
            predicted = key in predicted_keys
            ready, ready_time, transfer = self._ready(key, demand_time)
            if ready:
                result.cache_hits += 1
                if predicted and ready_time <= demand_time:
                    result.timely_hits += 1
                    if transfer is not None:
                        transfer.used = True
                        transfer.correct = True
                        transfer.timely = True
                self._touch(key, demand_time)
                continue

            if transfer is not None:
                # A late in-flight prefetch is the demand's copy.  Do not
                # double count it as an additional demand transfer.
                self._promote_for_demand(transfer)
                result.demand_misses += 1
                if predicted:
                    result.late_prefetch_hits += 1
                    result.correct_but_late_transfers += 1
                    transfer.correct = True
                pending.append((key, transfer, predicted))
                continue

            result.demand_misses += 1
            demand_transfer = self._schedule(key, kind="demand", context=None, future=None)
            if demand_transfer is None:
                # Queue depth can reject a speculative task but demand always
                # gets a copy-engine slot at the earliest available time.
                saved_depth = self.queue_depth
                self.queue_depth = None
                demand_transfer = self._schedule(key, kind="demand", context=None, future=None)
                self.queue_depth = saved_depth
            assert demand_transfer is not None
            pending.append((key, demand_transfer, predicted))
            # The result owns aggregate counters; keeping this local avoids
            # counting a merged prefetch as a demand transfer.
            result.demand_transfers += 1

        self._advance_to(
            max([demand_time, *(transfer.ready_time for _, transfer, _ in pending)]),
            result,
        )
        self._retire_completed(self.now)
        for key, transfer, predicted in pending:
            transfer.used = True
            if predicted:
                transfer.correct = True
            if key not in self.resident and self._cache_enabled():
                self._evict_if_needed(self.spec.future_eviction)
                self.resident.add(key)
                self.resident_transfer[key] = transfer
                self._touch(key, self.now)
        result.demand_stall_time += self.now - demand_time
        if self.retention is not None:
            update_start = perf_counter_ns()
            self.retention.observe_route(layer_id, required)
            if self.retention_index is not None:
                self.retention_index.refresh_layer(
                    layer_id, futures=self.future, now=self.now
                )
            self._record_manager_update(update_start)
        for key in predicted_keys:
            future = self.future.get(key)
            if future is not None and future.context == context:
                future.retention_active = False
                if self.retention_index is not None:
                    update_start = perf_counter_ns()
                    self.retention_index.refresh(key, future=future, now=self.now)
                    self._record_manager_update(update_start)
        self.protected_keys.clear()
        # Predictions are scoped to exactly one request/token/target event.
        # Expiring both hits and wrong predictions prevents cross-request
        # contamination when token indices repeat.
        self.contexts.pop(context, None)

    def run(self, requests: Iterable[TraceRequest]) -> SimulationResult:
        result = SimulationResult(
            policy=self.spec.name,
            ahead="layer-adaptive" if self.layer_policy is not None else self.ahead,
            cache_fraction=self.cache_fraction,
            cache_capacity_experts=self.capacity,
            rho=self.rho,
            copy_engines=self.copy_engines,
            queue_depth=self.queue_depth,
            predictor=self.predictor_name,
            layer_policy=self.layer_policy.name if self.layer_policy is not None else None,
            retention_decay=self.retention_decay if self.retention is not None else None,
            retention_prefill_weight=(
                self.retention_prefill_weight if self.retention is not None else 0.0
            ),
            retention_history_weight=(
                self.retention_history_weight if self.retention is not None else 0.0
            ),
            retention_prediction_weight=(
                self.retention_prediction_weight if self.retention is not None else 0.0
            ),
            retention_victim_window=(
                self.retention_victim_window if self.retention is not None else 0
            ),
            retention_index_mode=(
                self.retention_index_mode if self.retention is not None else "disabled"
            ),
            prefetch_budget_bytes_per_token=self.prefetch_budget_bytes_per_token,
            prefetch_budget_window_tokens=self.prefetch_budget_window_tokens,
        )
        request_counter_fields = (
            "demand_stall_time",
            "required_experts",
            "cache_hits",
            "timely_hits",
            "late_prefetch_hits",
            "demand_misses",
            "demand_transfers",
            "correct_but_late_transfers",
            "rejected_prefetches",
            "confidence_rejected_prefetches",
            "deadline_rejected_prefetches",
            "stall_value_rejected_prefetches",
            "stall_value_admitted_prefetches",
            "partial_value_prefetches",
            "estimated_stall_reduction",
            "estimated_bandwidth_cost",
            "estimated_eviction_cost",
            "estimated_net_value",
            "prediction_candidates",
            "forecast_ready_events",
            "late_forecast_candidates",
            "merged_inflight",
            "prefetch_budget_bytes_allowed",
            "prefetch_budget_bytes_spent",
            "budget_rejected_prefetches",
        )
        for request_index, request in enumerate(requests):
            result.requests += 1
            if self.retention is not None:
                update_start = perf_counter_ns()
                self.retention.begin_request(request)
                if self.retention_index is not None:
                    self.retention_index.refresh_all(
                        futures=self.future, now=self.now
                    )
                self._record_manager_update(update_start)
            request_start = self.now
            request_token_start = len(result.token_latencies)
            request_decode_start = result.decode_tokens
            request_counter_start = {
                name: getattr(result, name) for name in request_counter_fields
            }
            scheduled_prefetch_start = result.prefetch_transfers
            eviction_start = self.eviction_count
            if (
                self.spec.prefetch
                and self.prefetch_budget_bytes_per_token is not None
            ):
                result.prefetch_budget_bytes_allowed += (
                    request.decode_tokens * self.prefetch_budget_bytes_per_token
                )
            for token_index in range(request.prefill_tokens, request.num_tokens):
                result.decode_tokens += 1
                token_start = self.now
                for layer_id in range(self.num_layers):
                    self._demand(request, token_index, layer_id, result)
                    self._release_predictions(request, token_index, layer_id, result)
                    self._advance_to(self.now + 1.0, result)
                result.token_latencies.append(self.now - token_start)
            self._discard_request_forecasts(request.request_id)
            result.request_times.append(self.now - request_start)
            counters = {
                name: getattr(result, name) - request_counter_start[name]
                for name in request_counter_fields
            }
            counters["scheduled_prefetches"] = (
                result.prefetch_transfers - scheduled_prefetch_start
            )
            counters["evictions"] = self.eviction_count - eviction_start
            result.request_results.append(
                RequestSimulationResult(
                    request_id=request.request_id,
                    request_index=request_index,
                    decode_tokens=result.decode_tokens - request_decode_start,
                    start_time=request_start,
                    end_time=self.now,
                    token_latencies=result.token_latencies[request_token_start:],
                    counters=counters,
                )
            )
        result.total_time = self.now
        result.evictions = self.eviction_count
        result.manager_decisions = self.manager_decisions
        result.manager_candidates_examined = self.manager_candidates_examined
        result.manager_decision_time_ns = self.manager_decision_time_ns
        result.manager_max_decision_time_ns = self.manager_max_decision_time_ns
        result.manager_update_events = self.manager_update_events
        result.manager_update_time_ns = self.manager_update_time_ns
        result.manager_max_update_time_ns = self.manager_max_update_time_ns
        result.scheduled_prefetch_transfers = result.prefetch_transfers
        started_prefetches = [
            transfer
            for transfer in self.transfers
            if transfer.kind == "prefetch" and transfer.start_time < self.now
        ]
        result.prefetch_transfers = len(started_prefetches)
        result.unstarted_prefetches_at_end = (
            result.scheduled_prefetch_transfers - result.prefetch_transfers
        )
        if self.prefetch_budget_bytes_per_token is not None and self.spec.prefetch:
            if result.prefetch_budget_bytes_spent > result.prefetch_budget_bytes_allowed:
                raise AssertionError("aggregate prefetch byte budget exceeded")
            if (
                result.prefetch_budget_bytes_spent
                != result.scheduled_prefetch_transfers * self.expert_bytes
            ):
                raise AssertionError("prefetch budget accounting mismatch")
        # A transfer is useful if it served any actual route; if it was
        # predicted for a route but only became ready after demand, it remains
        # useful-but-late rather than useless.
        result.useful_prefetch_transfers = sum(
            1 for transfer in started_prefetches if transfer.used
        )
        result.useless_prefetch_transfers = sum(
            1 for transfer in started_prefetches if not transfer.used
        )
        result.correct_prefetch_transfers = sum(
            1 for transfer in started_prefetches if transfer.correct
        )
        request_starts = [request.start_time for request in result.request_results]
        for transfer in self.transfers:
            if transfer.start_time >= self.now or not request_starts:
                continue
            request_index = bisect_right(request_starts, transfer.start_time) - 1
            if request_index < 0:
                continue
            request_result = result.request_results[request_index]
            if transfer.start_time >= request_result.end_time:
                continue
            if transfer.kind == "prefetch":
                request_result.prefetch_transfers += 1
                if transfer.used:
                    request_result.useful_prefetch_transfers += 1
                else:
                    request_result.useless_prefetch_transfers += 1
                if transfer.correct:
                    request_result.correct_prefetch_transfers += 1
            else:
                request_result.demand_transfer_starts += 1
        for engine in range(self.copy_engines):
            engine_transfers = sorted(
                (
                    transfer
                    for transfer in self.transfers
                    if transfer.engine_id == engine
                ),
                key=lambda transfer: (transfer.start_time, transfer.transfer_id),
            )
            result.copy_engine_overlap_count += sum(
                1
                for previous, current in zip(engine_transfers, engine_transfers[1:])
                if current.start_time < previous.ready_time - 1e-12
            )
        return result


def load_prediction_events(
    rows: Iterable[Mapping[str, Any]],
    predictor: str,
    ahead: int | Iterable[int] | None,
    layer_policy: LayerPolicyTable | None = None,
) -> dict[tuple[str, int, int, int], dict[int, tuple[float, ...]]]:
    """Index max-k prediction rows for simulator lookup."""
    if ahead is None:
        ahead_values = None
    elif isinstance(ahead, int):
        ahead_values = {ahead}
    else:
        ahead_values = {int(value) for value in ahead}
    selected_layers = layer_policy.by_target if layer_policy is not None else None
    result: dict[tuple[str, int, int, int], dict[int, tuple[float, ...]]] = defaultdict(dict)
    for row in rows:
        row_predictor = str(row.get("predictor", ""))
        if row_predictor != predictor and not (predictor == "oracle" and row_predictor == "Oracle-Future-Route"):
            continue
        if ahead_values is not None and int(row["ahead"]) not in ahead_values:
            continue
        if selected_layers is not None:
            target_layer = int(row["target_layer"])
            selected = selected_layers.get(target_layer)
            if selected is None or int(row["release_layer"]) != selected.source_layer:
                continue
        experts = row.get("predicted_experts", [])
        scores = row.get("scores", [])
        key = (str(row["request_id"]), int(row["token_index"]), int(row["release_layer"]), int(row["target_layer"]))
        for index, expert_id in enumerate(experts):
            score = float(scores[index]) if index < len(scores) else 0.0
            result[key][int(expert_id)] = (score,)
    return result
