#!/usr/bin/env python3
"""Compile a frozen per-layer prediction policy from validation outputs.

The compiler first selects ``(ahead, prefetch_k)`` for each target layer from
the aggregate validation summary.  It then scans raw validation predictions
and selects a layer-local score threshold that maximizes

    correct_value * true_predictions - incorrect_cost * false_predictions.

The resulting policy never uses test labels and can be replayed unchanged on
the test prediction events.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trace_ahead.layer_policy import LayerPolicyEntry, LayerPolicyTable
from trace_ahead.loader import load_manifest, manifest_shape


def parse_ints(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> Iterable[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def choose_threshold(
    candidates: list[tuple[float, bool]],
    *,
    events: int,
    actual_total: int,
    correct_value: float,
    incorrect_cost: float,
    minimum_precision: float,
) -> dict[str, float] | None:
    """Return the best exact score cutoff, or ``None`` to disable a layer."""
    if not candidates or events <= 0:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    true_count = 0
    false_count = 0
    best: dict[str, float] | None = None
    index = 0
    while index < len(candidates):
        score = candidates[index][0]
        while index < len(candidates) and candidates[index][0] == score:
            if candidates[index][1]:
                true_count += 1
            else:
                false_count += 1
            index += 1
        selected = true_count + false_count
        precision = true_count / selected if selected else 0.0
        if precision < minimum_precision:
            continue
        utility = correct_value * true_count - incorrect_cost * false_count
        candidate = {
            "confidence_threshold": float(score),
            "utility_total": float(utility),
            "utility_per_event": float(utility / events),
            "precision": float(precision),
            "recall": float(true_count / max(1, actual_total)),
            "selected_per_event": float(selected / events),
            "true_per_event": float(true_count / events),
            "false_per_event": float(false_count / events),
        }
        if best is None or (
            candidate["utility_total"],
            -candidate["selected_per_event"],
            candidate["confidence_threshold"],
        ) > (
            best["utility_total"],
            -best["selected_per_event"],
            best["confidence_threshold"],
        ):
            best = candidate
    if best is None or best["utility_total"] <= 0:
        return None
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-manifest", required=True, type=Path)
    parser.add_argument("--target-summary", required=True, type=Path)
    parser.add_argument("--prediction-file", required=True, type=Path)
    parser.add_argument("--predictor", default="transition")
    parser.add_argument("--selection-split", default="validation")
    parser.add_argument("--ahead", required=True, type=parse_ints)
    parser.add_argument("--prefetch-k", required=True, type=parse_ints)
    parser.add_argument("--correct-value", type=float, default=1.0)
    parser.add_argument("--incorrect-cost", type=float, default=1.0)
    parser.add_argument("--minimum-precision", type=float, default=0.5)
    parser.add_argument("--name", default="validation-layer-adaptive")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if any(value <= 0 for value in args.ahead + args.prefetch_k):
        parser.error("ahead and prefetch-k values must be positive")
    if args.correct_value <= 0 or args.incorrect_cost < 0:
        parser.error("correct-value must be positive and incorrect-cost non-negative")
    if not 0.0 <= args.minimum_precision <= 1.0:
        parser.error("minimum-precision must be between zero and one")

    manifest = load_manifest(args.trace_manifest)
    shape = manifest_shape(manifest)
    allowed_ahead = set(args.ahead)
    allowed_k = set(args.prefetch_k)

    with args.target_summary.open(newline="", encoding="utf-8") as fh:
        summary_rows = list(csv.DictReader(fh))
    selected: dict[int, dict[str, Any]] = {}
    for row in summary_rows:
        if row.get("predictor") != args.predictor:
            continue
        target = int(row["target_layer"])
        ahead = int(row["ahead"])
        prefetch_k = int(row["prefetch_k"])
        if ahead not in allowed_ahead or prefetch_k not in allowed_k:
            continue
        if target - ahead < 0:
            continue
        overlap = float(row["mean_overlap"])
        utility = args.correct_value * overlap - args.incorrect_cost * (prefetch_k - overlap)
        candidate = {
            "target_layer": target,
            "source_layer": target - ahead,
            "ahead": ahead,
            "prefetch_k": prefetch_k,
            "unthresholded_utility_per_event": utility,
            "unthresholded_recall": float(row["mean_recall"]),
            "unthresholded_precision": float(row["mean_precision"]),
            "n_events": int(row["n_events"]),
        }
        previous = selected.get(target)
        if previous is None or (
            utility,
            candidate["unthresholded_recall"],
            -prefetch_k,
            -ahead,
        ) > (
            previous["unthresholded_utility_per_event"],
            previous["unthresholded_recall"],
            -previous["prefetch_k"],
            -previous["ahead"],
        ):
            selected[target] = candidate

    candidate_scores: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    event_counts: dict[int, int] = defaultdict(int)
    actual_totals: dict[int, int] = defaultdict(int)
    for row in read_rows(args.prediction_file):
        if row.get("predictor") != args.predictor:
            continue
        target = int(row["target_layer"])
        choice = selected.get(target)
        if choice is None:
            continue
        if int(row["ahead"]) != choice["ahead"]:
            continue
        experts = row.get("predicted_experts") or []
        scores = row.get("scores") or []
        actual = {int(value) for value in row.get("actual_experts") or []}
        event_counts[target] += 1
        actual_totals[target] += len(actual)
        for rank, expert in enumerate(experts[: choice["prefetch_k"]]):
            score = float(scores[rank]) if rank < len(scores) else 0.0
            if not math.isfinite(score):
                continue
            candidate_scores[target].append((score, int(expert) in actual))

    entries: list[LayerPolicyEntry] = []
    disabled_layers: list[int] = []
    for target in range(1, shape.num_layers):
        choice = selected.get(target)
        if choice is None:
            disabled_layers.append(target)
            continue
        threshold = choose_threshold(
            candidate_scores[target],
            events=event_counts[target],
            actual_total=actual_totals[target],
            correct_value=args.correct_value,
            incorrect_cost=args.incorrect_cost,
            minimum_precision=args.minimum_precision,
        )
        if threshold is None:
            disabled_layers.append(target)
            continue
        validation = {**choice, **threshold, "events": event_counts[target]}
        entries.append(
            LayerPolicyEntry(
                target_layer=target,
                source_layer=int(choice["source_layer"]),
                prefetch_k=int(choice["prefetch_k"]),
                confidence_threshold=float(threshold["confidence_threshold"]),
                validation=validation,
            )
        )

    table = LayerPolicyTable(
        name=args.name,
        predictor=args.predictor,
        selection_split=args.selection_split,
        entries=tuple(entries),
        metadata={
            "trace_manifest": str(args.trace_manifest.resolve()),
            "trace_manifest_sha256": sha256_file(args.trace_manifest),
            "target_summary": str(args.target_summary.resolve()),
            "target_summary_sha256": sha256_file(args.target_summary),
            "prediction_file": str(args.prediction_file.resolve()),
            "prediction_file_sha256": sha256_file(args.prediction_file),
            "objective": {
                "type": "candidate_net_value",
                "correct_value": args.correct_value,
                "incorrect_cost": args.incorrect_cost,
                "minimum_precision": args.minimum_precision,
            },
            "candidate_ahead": sorted(allowed_ahead),
            "candidate_prefetch_k": sorted(allowed_k),
            "enabled_layers": len(entries),
            "disabled_layers": disabled_layers,
            "note": "Validation-selected policy; do not refit on test labels.",
        },
    )
    table.validate(shape.num_layers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(table.as_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "enabled_layers": len(entries),
                "disabled_layers": len(disabled_layers),
                "ahead_values": table.ahead_values,
                "max_prefetch_k": table.max_prefetch_k,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
