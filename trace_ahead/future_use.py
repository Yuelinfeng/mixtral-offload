"""Unified FutureUse representation for prediction-aware memory policies."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FutureUse:
    layer: int
    expert: int
    probability: float
    expected_use_time: float | None
    deadline: float | None
    confidence: float
    source: str
    expiry_time: float | None = None
    predicted_ready_time: float | None = None
    demand_ready_time: float | None = None
    expected_stall_reduction: float = 0.0
    bandwidth_cost: float = 0.0
    eviction_cost: float = 0.0
    net_value: float = 0.0
    context: tuple[str, int, int] | None = None
    retention_active: bool = True

    @property
    def key(self) -> tuple[int, int]:
        return (self.layer, self.expert)


def future_use_from_prediction(
    *,
    layer: int,
    expert: int,
    score: float,
    probability: float | None = None,
    source: str,
    expected_use_time: float | None,
    deadline: float | None,
    context: tuple[str, int, int] | None = None,
) -> FutureUse:
    calibrated_probability = float(score) if probability is None else float(probability)
    return FutureUse(
        layer=layer,
        expert=expert,
        probability=min(1.0, max(0.0, calibrated_probability)),
        expected_use_time=expected_use_time,
        deadline=deadline,
        confidence=max(0.0, float(score)),
        source=source,
        expiry_time=deadline,
        context=context,
    )
