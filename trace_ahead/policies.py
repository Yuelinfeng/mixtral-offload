"""Names and policy decisions for the minimal simulator.

The simulator keeps the policy surface explicit so later admission, eviction,
and deadline experiments can be added without changing trace semantics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from .future_use import FutureUse


POLICY_NAMES = (
    "demand",
    "lru",
    "static",
    "prefetch",
    "admission",
    "eviction",
    "retention",
    "retention_transition",
    "retention_prefetch",
    "scheduler",
    "stall_scheduler",
    "full",
    "oracle",
    "fixed_retain",
    "fixed_prefetch",
    "fixed_admit_prefetch",
    "legacy_full_manager",
)


@dataclass(frozen=True)
class PolicySpec:
    name: str
    cache_demand: bool
    prefetch: bool
    future_admission: bool
    future_eviction: bool
    deadline_scheduler: bool
    stall_scheduler: bool = False
    retention_manager: bool = False
    observe_predictions: bool = False

    @property
    def scheduling_enabled(self) -> bool:
        return self.deadline_scheduler or self.stall_scheduler

    @property
    def prediction_enabled(self) -> bool:
        return self.prefetch or self.observe_predictions


@dataclass(frozen=True)
class TransferValue:
    """Continuous value of starting one speculative expert transfer.

    All time fields use the simulator's normalized layer-slot units.  The
    estimate deliberately gives a late prefetch partial credit when it
    finishes before the corresponding demand copy would have finished.
    """

    predicted_ready_time: float
    demand_ready_time: float
    stall_reduction: float
    expected_stall_reduction: float
    bandwidth_cost: float
    eviction_cost: float
    net_value: float

    @property
    def value_per_transfer_slot(self) -> float:
        return self.net_value


def policy_spec(name: str) -> PolicySpec:
    aliases = {
        "demand": PolicySpec("demand", False, False, False, False, False),
        "lru": PolicySpec("lru", True, False, False, False, False),
        "static": PolicySpec("static", True, True, False, False, False),
        "prefetch": PolicySpec("prefetch", True, True, False, False, False),
        "admission": PolicySpec("admission", True, True, True, False, False),
        "eviction": PolicySpec("eviction", True, True, True, True, False),
        "retention": PolicySpec(
            "retention", True, False, False, True, False, False, True
        ),
        "retention_transition": PolicySpec(
            "retention_transition",
            True,
            False,
            False,
            True,
            False,
            False,
            True,
            True,
        ),
        "retention_prefetch": PolicySpec(
            "retention_prefetch", True, True, True, True, False, False, True
        ),
        "scheduler": PolicySpec("scheduler", True, True, True, True, True),
        "stall_scheduler": PolicySpec(
            "stall_scheduler", True, True, True, True, False, True
        ),
        "full": PolicySpec("full", True, True, True, True, False, True),
        "oracle": PolicySpec("oracle", True, True, True, True, True),
        # Track A aliases keep the action contract explicit without changing
        # the historical M0-M4 policy names or their behavior.
        "fixed_retain": PolicySpec(
            "fixed_retain", True, False, False, True, False, False, False, True
        ),
        "fixed_prefetch": PolicySpec(
            "fixed_prefetch", True, True, False, False, False
        ),
        "fixed_admit_prefetch": PolicySpec(
            "fixed_admit_prefetch", True, True, True, False, False
        ),
        "legacy_full_manager": PolicySpec(
            "legacy_full_manager", True, True, True, True, False, True
        ),
    }
    if name not in aliases:
        raise ValueError(f"unknown policy {name!r}; choose from {', '.join(POLICY_NAMES)}")
    return aliases[name]


def transfer_value(
    future: FutureUse,
    *,
    predicted_ready_time: float,
    demand_service_time: float,
    bandwidth_cost: float = 0.0,
    eviction_cost: float = 0.0,
) -> TransferValue:
    """Estimate the continuous net value of one speculative transfer.

    Without prefetch, the expert is assumed to become ready one demand-copy
    service interval after its deadline.  A prefetch finishing after the
    deadline but before that point receives proportional partial credit.
    """
    if demand_service_time <= 0:
        raise ValueError("demand_service_time must be positive")
    deadline = future.deadline
    if deadline is None:
        deadline = future.expected_use_time
    if deadline is None:
        return TransferValue(
            predicted_ready_time,
            predicted_ready_time,
            0.0,
            0.0,
            max(0.0, bandwidth_cost),
            max(0.0, eviction_cost),
            -max(0.0, bandwidth_cost) - max(0.0, eviction_cost),
        )
    demand_ready_time = deadline + demand_service_time
    effective_ready_time = max(deadline, predicted_ready_time)
    stall_reduction = max(0.0, demand_ready_time - effective_ready_time)
    expected_stall_reduction = future.probability * stall_reduction
    safe_bandwidth_cost = max(0.0, bandwidth_cost)
    safe_eviction_cost = max(0.0, eviction_cost)
    return TransferValue(
        predicted_ready_time=predicted_ready_time,
        demand_ready_time=demand_ready_time,
        stall_reduction=stall_reduction,
        expected_stall_reduction=expected_stall_reduction,
        bandwidth_cost=safe_bandwidth_cost,
        eviction_cost=safe_eviction_cost,
        net_value=expected_stall_reduction - safe_bandwidth_cost - safe_eviction_cost,
    )


def admission_score(future: FutureUse | None, *, now: float) -> float:
    if future is None:
        return 0.0
    if future.expiry_time is not None and future.expiry_time <= now:
        return 0.0
    urgency = 1.0
    if future.deadline is not None:
        urgency = 1.0 / max(1.0, future.deadline - now)
    return future.probability * future.confidence * urgency


def choose_victim(
    resident: Iterable[tuple[int, int]],
    last_used: Mapping[tuple[int, int], float],
    future: Mapping[tuple[int, int], FutureUse],
    *,
    now: float,
    future_aware: bool,
) -> tuple[int, int] | None:
    candidates = list(resident)
    if not candidates:
        return None
    if future_aware:
        # Prefer evicting entries with no predicted future use, then lower
        # future value, then older LRU time.  All ties are key-stable.
        def active_future(key: tuple[int, int]) -> FutureUse | None:
            value = future.get(key)
            if value is not None and value.expiry_time is not None and value.expiry_time <= now:
                return None
            return value

        return min(
            candidates,
            key=lambda key: (
                1 if active_future(key) is not None else 0,
                admission_score(active_future(key), now=now),
                last_used.get(key, float("-inf")),
                key,
            ),
        )
    return min(candidates, key=lambda key: (last_used.get(key, float("-inf")), key))
