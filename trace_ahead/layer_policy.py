"""Frozen per-target-layer prediction policies selected on validation data."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = "trace_ahead_layer_policy_v1"


@dataclass(frozen=True)
class LayerPolicyEntry:
    """Prediction controls for one target layer.

    ``confidence_threshold`` is deliberately predictor-score scoped.  Scores
    from different predictors are not assumed to be calibrated or directly
    comparable; the compiler selects a separate threshold for every layer.
    """

    target_layer: int
    source_layer: int
    prefetch_k: int
    confidence_threshold: float = 0.0
    validation: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ahead(self) -> int:
        return self.target_layer - self.source_layer

    def validate(self, num_layers: int) -> None:
        if not 0 <= self.source_layer < self.target_layer < num_layers:
            raise ValueError(
                "layer policy requires 0 <= source_layer < target_layer < "
                f"num_layers; got source={self.source_layer}, "
                f"target={self.target_layer}, num_layers={num_layers}"
            )
        if self.prefetch_k < 0:
            raise ValueError("layer policy prefetch_k must be non-negative")
        if not math.isfinite(self.confidence_threshold) or self.confidence_threshold < 0:
            raise ValueError("layer policy confidence_threshold must be finite and non-negative")

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_layer": self.target_layer,
            "source_layer": self.source_layer,
            "ahead": self.ahead,
            "prefetch_k": self.prefetch_k,
            "confidence_threshold": self.confidence_threshold,
            "validation": dict(self.validation),
        }


@dataclass(frozen=True)
class LayerPolicyTable:
    name: str
    predictor: str
    selection_split: str
    entries: tuple[LayerPolicyEntry, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self, num_layers: int) -> None:
        targets: set[int] = set()
        for entry in self.entries:
            entry.validate(num_layers)
            if entry.target_layer in targets:
                raise ValueError(f"duplicate target layer in layer policy: {entry.target_layer}")
            targets.add(entry.target_layer)

    @property
    def by_target(self) -> dict[int, LayerPolicyEntry]:
        return {entry.target_layer: entry for entry in self.entries}

    @property
    def by_source(self) -> dict[int, tuple[LayerPolicyEntry, ...]]:
        grouped: dict[int, list[LayerPolicyEntry]] = {}
        for entry in self.entries:
            if entry.prefetch_k <= 0:
                continue
            grouped.setdefault(entry.source_layer, []).append(entry)
        return {
            source: tuple(sorted(values, key=lambda entry: entry.target_layer))
            for source, values in grouped.items()
        }

    @property
    def ahead_values(self) -> tuple[int, ...]:
        return tuple(sorted({entry.ahead for entry in self.entries if entry.prefetch_k > 0}))

    @property
    def max_prefetch_k(self) -> int:
        return max((entry.prefetch_k for entry in self.entries), default=0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "predictor": self.predictor,
            "selection_split": self.selection_split,
            "layers": [entry.as_dict() for entry in sorted(self.entries, key=lambda item: item.target_layer)],
            "metadata": dict(self.metadata),
        }


def layer_policy_from_dict(payload: Mapping[str, Any], *, num_layers: int) -> LayerPolicyTable:
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported layer policy schema {payload.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION!r}"
        )
    raw_layers = payload.get("layers")
    if not isinstance(raw_layers, list):
        raise ValueError("layer policy 'layers' must be a list")
    entries = []
    for raw in raw_layers:
        if not isinstance(raw, Mapping):
            raise ValueError("each layer policy entry must be an object")
        entry = LayerPolicyEntry(
            target_layer=int(raw["target_layer"]),
            source_layer=int(raw["source_layer"]),
            prefetch_k=int(raw.get("prefetch_k", 0)),
            confidence_threshold=float(raw.get("confidence_threshold", 0.0)),
            validation=dict(raw.get("validation") or {}),
        )
        declared_ahead = raw.get("ahead")
        if declared_ahead is not None and int(declared_ahead) != entry.ahead:
            raise ValueError(
                f"target layer {entry.target_layer} declares ahead={declared_ahead}, "
                f"but target-source={entry.ahead}"
            )
        entries.append(entry)
    table = LayerPolicyTable(
        name=str(payload.get("name") or "layer-adaptive"),
        predictor=str(payload.get("predictor") or ""),
        selection_split=str(payload.get("selection_split") or "validation"),
        entries=tuple(entries),
        metadata=dict(payload.get("metadata") or {}),
    )
    table.validate(num_layers)
    return table


def load_layer_policy(path: Path, *, num_layers: int) -> LayerPolicyTable:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("layer policy root must be an object")
    return layer_policy_from_dict(payload, num_layers=num_layers)
