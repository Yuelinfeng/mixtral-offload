#!/usr/bin/env python3
"""Run the normalized batch-size-one trace-driven prefetch simulator."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trace_ahead.loader import iter_requests, load_manifest, manifest_shape
from trace_ahead.layer_policy import load_layer_policy
from trace_ahead.simulator import TraceSimulator, load_prediction_events
from trace_ahead.policies import policy_spec


def parse_ints(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def parse_floats(value: str) -> list[float]:
    return [float(part) for part in value.split(",") if part.strip()]


def parse_queue_depth(value: str) -> list[int | None]:
    result: list[int | None] = []
    for part in value.split(","):
        part = part.strip().lower()
        result.append(None if part in {"unlimited", "inf", "infinity"} else int(part))
    return result


def read_prediction_rows(path: Path) -> Iterable[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--trace-manifest", required=True, type=Path)
    parser.add_argument("--split-manifest", required=True, type=Path)
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--prediction-file", type=Path)
    parser.add_argument("--predictor", default="transition")
    parser.add_argument("--layer-policy-file", type=Path)
    parser.add_argument("--ahead", default="1", type=parse_ints)
    parser.add_argument("--prefetch-k", type=int, default=4)
    parser.add_argument("--policies", required=True, help="comma-separated policy names")
    parser.add_argument("--cache-fractions", required=True, type=parse_floats)
    parser.add_argument("--rho", required=True, type=parse_floats)
    parser.add_argument("--copy-engines", default="1", type=parse_ints)
    parser.add_argument("--queue-depth", default="unlimited", type=parse_queue_depth)
    parser.add_argument("--predictor-latency", type=float, default=0.0)
    parser.add_argument("--expert-bytes", type=int, default=1)
    parser.add_argument("--prefetch-budget-bytes-per-token", type=int)
    parser.add_argument("--prefetch-budget-window-tokens", type=int, default=1)
    parser.add_argument("--bandwidth-cost-weight", type=float, default=0.0)
    parser.add_argument("--eviction-cost-weight", type=float, default=0.0)
    parser.add_argument("--retention-decay", type=float, default=0.9)
    parser.add_argument("--retention-prefill-weight", type=float, default=1.0)
    parser.add_argument("--retention-history-weight", type=float, default=1.0)
    parser.add_argument("--retention-prediction-weight", type=float, default=0.0)
    parser.add_argument("--retention-victim-window", type=int, default=64)
    parser.add_argument(
        "--retention-index-mode",
        choices=("window_scan", "global_heap"),
        default="window_scan",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.prefetch_k < 0 or any(value <= 0 for value in args.ahead):
        parser.error("ahead must be positive and prefetch-k must be non-negative")
    if args.expert_bytes <= 0:
        parser.error("expert-bytes must be positive")
    if (
        args.prefetch_budget_bytes_per_token is not None
        and args.prefetch_budget_bytes_per_token < 0
    ):
        parser.error("prefetch-budget-bytes-per-token must be non-negative")
    if args.prefetch_budget_window_tokens <= 0:
        parser.error("prefetch-budget-window-tokens must be positive")
    if args.predictor_latency < 0:
        parser.error("predictor-latency must be non-negative")
    if args.bandwidth_cost_weight < 0 or args.eviction_cost_weight < 0:
        parser.error("scheduler cost weights must be non-negative")
    if not 0 <= args.retention_decay < 1:
        parser.error("retention-decay must be in [0, 1)")
    if min(
        args.retention_prefill_weight,
        args.retention_history_weight,
        args.retention_prediction_weight,
    ) < 0:
        parser.error("retention weights must be non-negative")
    if args.retention_victim_window <= 0:
        parser.error("retention-victim-window must be positive")

    manifest = load_manifest(args.trace_manifest)
    split_manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    shape = manifest_shape(manifest)
    layer_policy = (
        load_layer_policy(args.layer_policy_file, num_layers=shape.num_layers)
        if args.layer_policy_file is not None
        else None
    )
    if layer_policy is not None and layer_policy.predictor != args.predictor:
        parser.error(
            f"layer policy predictor {layer_policy.predictor!r} does not match "
            f"--predictor {args.predictor!r}"
        )
    requests = list(iter_requests(manifest, split_manifest=split_manifest, split=args.split))
    policies = [value.strip() for value in args.policies.split(",") if value.strip()]

    prediction_file = args.prediction_file
    if prediction_file is None and args.prediction_dir is not None:
        for candidate in (
            args.prediction_dir / f"raw_records_{args.split}.jsonl.gz",
            args.prediction_dir / "prediction_events.jsonl.gz",
            args.prediction_dir / "raw_records.jsonl.gz",
        ):
            if candidate.exists():
                prediction_file = candidate
                break
    prediction_rows: list[dict[str, Any]] = []
    indexed_layer_predictions = None
    if prediction_file is not None:
        if layer_policy is not None:
            # Stream the full predictor grid and retain only the one
            # validation-selected source row per target layer.  Materializing
            # all ahead candidates is unnecessary and scales poorly at M4.
            indexed_layer_predictions = load_prediction_events(
                read_prediction_rows(prediction_file),
                args.predictor,
                layer_policy.ahead_values,
                layer_policy=layer_policy,
            )
        else:
            prediction_rows = list(read_prediction_rows(prediction_file))
    oracle_requested = args.predictor in {"oracle", "Oracle-Future-Route"}
    effective_prefetch_k = layer_policy.max_prefetch_k if layer_policy is not None else args.prefetch_k
    if (
        effective_prefetch_k > 0
        and not oracle_requested
        and prediction_file is None
        and any(policy_spec(policy).prediction_enabled for policy in policies)
    ):
        parser.error("prediction file is required for prediction-based policies")
    effective_predictor = "Oracle-Future-Route" if oracle_requested else args.predictor

    results: list[dict[str, Any]] = []
    request_results: list[dict[str, Any]] = []
    for policy in policies:
        simulation_aheads: list[int | None] = [None] if layer_policy is not None else list(args.ahead)
        for ahead in simulation_aheads:
            indexed_predictions = (
                indexed_layer_predictions
                if indexed_layer_predictions is not None
                else load_prediction_events(prediction_rows, args.predictor, ahead)
            )
            for cache_fraction in args.cache_fractions:
                for rho in args.rho:
                    for copy_engines in args.copy_engines:
                        for queue_depth in args.queue_depth:
                            simulator = TraceSimulator(
                                num_layers=shape.num_layers,
                                num_experts=shape.num_experts,
                                top_k=shape.top_k,
                                policy=policy,
                                cache_fraction=cache_fraction,
                                rho=rho,
                                copy_engines=copy_engines,
                                queue_depth=queue_depth,
                                predictor_name="Oracle-Future-Route" if policy == "oracle" else effective_predictor,
                                prefetch_k=args.prefetch_k,
                                ahead=args.ahead[0] if ahead is None else ahead,
                                predictor_latency=args.predictor_latency,
                                expert_bytes=args.expert_bytes,
                                prefetch_budget_bytes_per_token=(
                                    args.prefetch_budget_bytes_per_token
                                ),
                                prefetch_budget_window_tokens=(
                                    args.prefetch_budget_window_tokens
                                ),
                                bandwidth_cost_weight=args.bandwidth_cost_weight,
                                eviction_cost_weight=args.eviction_cost_weight,
                                retention_decay=args.retention_decay,
                                retention_prefill_weight=args.retention_prefill_weight,
                                retention_history_weight=args.retention_history_weight,
                                retention_prediction_weight=args.retention_prediction_weight,
                                retention_victim_window=args.retention_victim_window,
                                retention_index_mode=args.retention_index_mode,
                                prediction_events=indexed_predictions,
                                layer_policy=layer_policy,
                            )
                            result = simulator.run(requests)
                            results.append(result.as_dict(expert_bytes=args.expert_bytes))
                            request_results.extend(
                                result.request_dicts(expert_bytes=args.expert_bytes)
                            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.config is not None:
        (args.output_dir / "config.snapshot.yaml").write_text(
            args.config.read_text(encoding="utf-8"), encoding="utf-8"
        )
    write_csv(args.output_dir / "simulator_summary.csv", results)
    write_csv(args.output_dir / "request_metrics.csv", request_results)
    metadata = {
        "schema_version": "trace_ahead_simulator_run_v3",
        "config": str(args.config.resolve()) if args.config else None,
        "trace_manifest": str(args.trace_manifest.resolve()),
        "trace_manifest_sha256": sha256_file(args.trace_manifest),
        "split_manifest": str(args.split_manifest.resolve()),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "split": args.split,
        "prediction_file": str(prediction_file.resolve()) if prediction_file else None,
        "prediction_file_sha256": sha256_file(prediction_file) if prediction_file else None,
        "predictor": args.predictor,
        "effective_predictor": effective_predictor,
        "ahead": list(layer_policy.ahead_values) if layer_policy is not None else args.ahead,
        "prefetch_k": args.prefetch_k,
        "effective_max_prefetch_k": effective_prefetch_k,
        "layer_policy_file": str(args.layer_policy_file.resolve()) if args.layer_policy_file else None,
        "layer_policy_file_sha256": sha256_file(args.layer_policy_file) if args.layer_policy_file else None,
        "layer_policy_name": layer_policy.name if layer_policy is not None else None,
        "policies": policies,
        "cache_fractions": args.cache_fractions,
        "rho": args.rho,
        "copy_engines": args.copy_engines,
        "queue_depth": [value if value is not None else "unlimited" for value in args.queue_depth],
        "predictor_latency_normalized": args.predictor_latency,
        "expert_bytes": args.expert_bytes,
        "prefetch_budget_bytes_per_token": args.prefetch_budget_bytes_per_token,
        "prefetch_budget_window_tokens": args.prefetch_budget_window_tokens,
        "prefetch_budget_semantics": "fixed_decode_token_windows_committed_on_schedule",
        "bandwidth_cost_weight": args.bandwidth_cost_weight,
        "eviction_cost_weight": args.eviction_cost_weight,
        "retention_decay": args.retention_decay,
        "retention_prefill_weight": args.retention_prefill_weight,
        "retention_history_weight": args.retention_history_weight,
        "retention_prediction_weight": args.retention_prediction_weight,
        "retention_victim_window": args.retention_victim_window,
        "retention_index_mode": args.retention_index_mode,
        "requests": len(requests),
        "request_metrics_file": "request_metrics.csv",
        "request_metric_transfer_attribution": "actual_start_time",
        "cross_request_cache_state": "continuous",
        "time_model": "normalized_layer_slot",
        "warning": "Normalized simulation; values are not real milliseconds or hardware TPOT.",
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(args.output_dir), "rows": len(results), "requests": len(requests)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
