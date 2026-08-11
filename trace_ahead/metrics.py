"""Request-level prediction and simulation metric helpers."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence


def prediction_metrics(predicted: Sequence[int], actual: Sequence[int], top_k: int | None = None) -> dict[str, float]:
    predicted_set = set(predicted)
    actual_set = set(actual)
    overlap = len(predicted_set & actual_set)
    union = len(predicted_set | actual_set)
    denominator = len(actual_set) if top_k is None else top_k
    return {
        "recall": overlap / denominator if denominator else 0.0,
        "precision": overlap / len(predicted_set) if predicted_set else 0.0,
        "jaccard": overlap / union if union else 1.0,
        "any_hit": 1.0 if overlap else 0.0,
        "exact_match": 1.0 if predicted_set == actual_set else 0.0,
        "useless_prediction": 1.0 if overlap == 0 else 0.0,
        "overlap": float(overlap),
    }


def mean_records(records: Iterable[Mapping[str, Any]], keys: Sequence[str]) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    count = 0
    for record in records:
        count += 1
        for key in keys:
            value = record.get(key)
            if value is not None:
                values[key].append(float(value))
    result: dict[str, float] = {"n_events": float(count)}
    for key in keys:
        result[f"mean_{key}"] = sum(values[key]) / len(values[key]) if values[key] else 0.0
    return result


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] + fraction * (ordered[upper] - ordered[lower]))


def paired_bootstrap(
    request_rows: Sequence[Mapping[str, Any]],
    value_key: str,
    *,
    seed: int = 0,
    repeats: int = 1000,
) -> dict[str, float]:
    """Bootstrap request-level values, returning mean and percentile CI."""
    values = [float(row[value_key]) for row in request_rows if row.get(value_key) is not None]
    if not values:
        return {"mean": 0.0, "median": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_requests": 0.0}
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(max(1, repeats)):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    return {
        "mean": sum(values) / len(values),
        "median": percentile(values, 0.5),
        "ci_low": percentile(means, 0.025),
        "ci_high": percentile(means, 0.975),
        "n_requests": float(len(values)),
    }


def paired_bootstrap_difference(
    baseline_values: Sequence[float],
    candidate_values: Sequence[float],
    *,
    seed: int = 0,
    repeats: int = 1000,
) -> dict[str, float]:
    """Compare aligned request values with a paired bootstrap.

    Differences and relative changes use ``candidate - baseline``.  Negative
    values therefore indicate an improvement for latency, stall, and bytes.
    """
    if len(baseline_values) != len(candidate_values):
        raise ValueError("paired bootstrap inputs must have equal length")
    if not baseline_values:
        return {
            "baseline_mean": 0.0,
            "baseline_median": 0.0,
            "candidate_mean": 0.0,
            "candidate_median": 0.0,
            "mean_difference": 0.0,
            "median_difference": 0.0,
            "difference_ci_low": 0.0,
            "difference_ci_high": 0.0,
            "relative_change_percent": math.nan,
            "relative_ci_low_percent": math.nan,
            "relative_ci_high_percent": math.nan,
            "n_requests": 0.0,
        }

    baseline = [float(value) for value in baseline_values]
    candidate = [float(value) for value in candidate_values]
    differences = [right - left for left, right in zip(baseline, candidate)]
    baseline_mean = sum(baseline) / len(baseline)
    candidate_mean = sum(candidate) / len(candidate)
    rng = random.Random(seed)
    sampled_differences: list[float] = []
    sampled_relative: list[float] = []
    for _ in range(max(1, repeats)):
        indices = [rng.randrange(len(baseline)) for _ in baseline]
        sampled_baseline = sum(baseline[index] for index in indices) / len(indices)
        sampled_candidate = sum(candidate[index] for index in indices) / len(indices)
        sampled_differences.append(sampled_candidate - sampled_baseline)
        if abs(sampled_baseline) > 1e-15:
            sampled_relative.append(
                100.0 * (sampled_candidate - sampled_baseline) / sampled_baseline
            )

    if abs(baseline_mean) > 1e-15:
        relative_change = 100.0 * (candidate_mean - baseline_mean) / baseline_mean
    else:
        relative_change = math.nan
    return {
        "baseline_mean": baseline_mean,
        "baseline_median": percentile(baseline, 0.5),
        "candidate_mean": candidate_mean,
        "candidate_median": percentile(candidate, 0.5),
        "mean_difference": sum(differences) / len(differences),
        "median_difference": percentile(differences, 0.5),
        "difference_ci_low": percentile(sampled_differences, 0.025),
        "difference_ci_high": percentile(sampled_differences, 0.975),
        "relative_change_percent": relative_change,
        "relative_ci_low_percent": (
            percentile(sampled_relative, 0.025) if sampled_relative else math.nan
        ),
        "relative_ci_high_percent": (
            percentile(sampled_relative, 0.975) if sampled_relative else math.nan
        ),
        "n_requests": float(len(baseline)),
    }
