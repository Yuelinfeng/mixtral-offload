#!/usr/bin/env python3
"""Evaluate discrete trace predictors under a shared event and budget grid."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trace_ahead.loader import iter_requests, load_manifest, manifest_shape
from trace_ahead.metrics import paired_bootstrap, prediction_metrics
from trace_ahead.predictors import Prediction, TransitionPredictor, build_predictors


METRIC_KEYS = ("recall", "precision", "jaccard", "any_hit", "exact_match", "useless_prediction", "overlap")


def csv_write(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_ints(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def parse_weights(value: str) -> dict[str, float]:
    weights: dict[str, float] = {}
    for part in value.split(","):
        if not part.strip():
            continue
        if "=" not in part:
            raise argparse.ArgumentTypeError("hybrid weights must use NAME=VALUE")
        name, raw_weight = part.split("=", 1)
        weights[name.strip()] = float(raw_weight)
    allowed = {"static", "prefill", "token_history", "transition"}
    if not weights or set(weights) - allowed:
        raise argparse.ArgumentTypeError(
            "hybrid weights require static/prefill/token_history/transition names"
        )
    if any(weight < 0 for weight in weights.values()) or not any(weights.values()):
        raise argparse.ArgumentTypeError(
            "hybrid weights must be non-negative with at least one positive value"
        )
    return weights


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--split-manifest", required=True, type=Path)
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--predictors", required=True, help="comma-separated predictor names")
    parser.add_argument("--ahead", required=True, type=parse_ints)
    parser.add_argument("--prefetch-k", required=True, type=parse_ints)
    parser.add_argument("--phase", default="decode", choices=("decode",))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--popularity-alpha", type=float, default=1.0)
    parser.add_argument("--transition-alpha", type=float, default=1.0)
    parser.add_argument("--transition-aggregation", choices=("mean", "sum", "max", "logsum"), default="mean")
    parser.add_argument("--transition-model-in", type=Path)
    parser.add_argument("--transition-model-out", type=Path)
    parser.add_argument("--history-window", type=int, default=4)
    parser.add_argument("--history-decay", type=float, default=0.5)
    parser.add_argument("--hybrid-weights", type=parse_weights)
    parser.add_argument("--write-raw", action="store_true")
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    args = parser.parse_args()
    if any(value <= 0 for value in args.ahead + args.prefetch_k):
        parser.error("ahead and prefetch-k values must be positive")

    config = load_config(args.config)
    manifest = load_manifest(args.manifest)
    split_manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    shape = manifest_shape(manifest)
    requested = [name.strip() for name in args.predictors.split(",") if name.strip()]
    hybrid_transition_active = "hybrid" in requested and (
        args.hybrid_weights is None
        or float(args.hybrid_weights.get("transition", 0.0)) > 0.0
    )
    needs_transition = "transition" in requested or hybrid_transition_active
    if (args.transition_model_in or args.transition_model_out) and not needs_transition:
        parser.error("transition model options require transition or hybrid predictor")
    hybrid_static_active = "hybrid" in requested and (
        args.hybrid_weights is None
        or float(args.hybrid_weights.get("static", 0.0)) > 0.0
    )
    needs_train_routes = (
        "static" in requested
        or hybrid_static_active
        or (needs_transition and args.transition_model_in is None)
    )
    train_request_count = len(split_manifest["splits"]["train"])
    train_requests = (
        list(iter_requests(manifest, split_manifest=split_manifest, split="train"))
        if needs_train_routes
        else []
    )
    eval_requests = list(iter_requests(manifest, split_manifest=split_manifest, split=args.split))
    transition_predictor = None
    transition_model_source = "not_requested"
    if args.transition_model_in is not None:
        transition_predictor = TransitionPredictor.load_counts(
            args.transition_model_in,
            alpha=args.transition_alpha,
            aggregation=args.transition_aggregation,
        )
        transition_model_source = "loaded"
    fit_start = time.perf_counter()
    predictors = build_predictors(
        requested,
        train_requests=train_requests,
        num_layers=shape.num_layers,
        num_experts=shape.num_experts,
        ahead_values=args.ahead,
        random_seed=args.random_seed,
        popularity_alpha=args.popularity_alpha,
        transition_alpha=args.transition_alpha,
        transition_aggregation=args.transition_aggregation,
        history_window=args.history_window,
        history_decay=args.history_decay,
        hybrid_weights=args.hybrid_weights,
        transition_predictor=transition_predictor,
    )
    predictor_build_seconds = time.perf_counter() - fit_start
    if needs_transition and transition_predictor is None:
        transition_model_source = "trained_on_train_split"
    if args.transition_model_out is not None:
        trained = predictors["transition"]
        if not isinstance(trained, TransitionPredictor):
            raise TypeError("internal transition predictor type mismatch")
        trained.save_counts(args.transition_model_out)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.config is not None:
        (args.output_dir / "config.snapshot.yaml").write_text(
            args.config.read_text(encoding="utf-8"), encoding="utf-8"
        )
    raw_fh = None
    raw_path = args.output_dir / f"raw_records_{args.split}.jsonl.gz"
    if args.write_raw:
        raw_fh = gzip.open(raw_path, "wt", encoding="utf-8")

    # Each group stores event sums, per-layer sums, and per-request sums.  We
    # aggregate by request before writing CIs so token-layer events are not
    # incorrectly treated as independent samples.
    totals: dict[tuple[str, int, int], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    layer_totals: dict[tuple[str, int, int, int], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    request_totals: dict[tuple[str, int, int, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    request_counts: dict[tuple[str, int, int, str], int] = defaultdict(int)
    prediction_time: dict[str, float] = defaultdict(float)
    prediction_calls: dict[str, int] = defaultdict(int)

    for request in eval_requests:
        for token_index in range(request.prefill_tokens, request.num_tokens):
            for ahead in args.ahead:
                for source_layer in range(shape.num_layers - ahead):
                    target_layer = source_layer + ahead
                    actual = request.route(token_index, target_layer)
                    for predictor_name in requested:
                        predictor = predictors[predictor_name]
                        max_k = max(args.prefetch_k)
                        start = time.perf_counter()
                        prediction = predictor.predict(
                            request, token_index, source_layer, target_layer, max_k
                        )
                        prediction_time[predictor_name] += time.perf_counter() - start
                        prediction_calls[predictor_name] += 1
                        output_name = "Oracle-Future-Route" if predictor_name == "oracle" else predictor_name
                        raw_row: dict[str, Any] = prediction.as_dict()
                        raw_row["predictor"] = output_name
                        raw_row["phase"] = args.phase
                        raw_row["actual_experts"] = list(actual)
                        raw_row["metrics_by_prefetch_k"] = {}
                        for prefetch_k in args.prefetch_k:
                            metrics = prediction_metrics(prediction.predicted_experts[:prefetch_k], actual, shape.top_k)
                            group = (output_name, ahead, prefetch_k)
                            for key in METRIC_KEYS:
                                totals[group][key] += metrics[key]
                                request_totals[(output_name, ahead, prefetch_k, request.request_id)][key] += metrics[key]
                                layer_totals[(output_name, ahead, prefetch_k, target_layer)][key] += metrics[key]
                            request_counts[(output_name, ahead, prefetch_k, request.request_id)] += 1
                            raw_row["metrics_by_prefetch_k"][str(prefetch_k)] = metrics
                        if raw_fh is not None:
                            raw_fh.write(json.dumps(raw_row, ensure_ascii=False, separators=(",", ":")) + "\n")
    if raw_fh is not None:
        raw_fh.close()

    summary_rows: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    for group, values in sorted(totals.items()):
        predictor_name, ahead, prefetch_k = group
        n_events = sum(1 for key in request_counts if key[:3] == group for _ in [0])
        # request_counts is keyed by request, so use its sum for event count.
        n_events = sum(count for key, count in request_counts.items() if key[:3] == group)
        row = {"predictor": predictor_name, "ahead": ahead, "prefetch_k": prefetch_k, "n_events": n_events}
        row["n_requests"] = sum(1 for key in request_counts if key[:3] == group)
        for key in METRIC_KEYS:
            row[f"mean_{key}"] = values[key] / max(1, n_events)
        row["predictor_latency_total_s"] = prediction_time[predictor_name]
        row["predictor_latency_us_per_event"] = (
            prediction_time[predictor_name] * 1e6 / max(1, prediction_calls[predictor_name])
        )
        summary_rows.append(row)

        group_request_rows = []
        for key, count in sorted(request_counts.items()):
            if key[:3] != group:
                continue
            request_id = key[3]
            request_value = {metric: request_totals[key][metric] / max(1, count) for metric in METRIC_KEYS}
            request_row = {
                "request_id": request_id,
                "predictor": predictor_name,
                "ahead": ahead,
                "prefetch_k": prefetch_k,
                "n_events": count,
                **{f"mean_{metric}": value for metric, value in request_value.items()},
            }
            request_rows.append(request_row)
            group_request_rows.append({"recall": request_row["mean_recall"]})
        ci = paired_bootstrap(
            group_request_rows,
            "recall",
            seed=args.bootstrap_seed + ahead * 100 + prefetch_k,
            repeats=args.bootstrap_repeats,
        )
        bootstrap_rows.append({"predictor": predictor_name, "ahead": ahead, "prefetch_k": prefetch_k, **ci})

    target_rows: list[dict[str, Any]] = []
    for key, values in sorted(layer_totals.items()):
        predictor_name, ahead, prefetch_k, target_layer = key
        n_events = sum(
            count
            for request_key, count in request_counts.items()
            if request_key[:3] == (predictor_name, ahead, prefetch_k)
        )
        # Every target layer has the same number of eligible events for a
        # given split, so calculate the exact layer support from accumulated
        # overlap rather than assuming a fixed request length.
        n_layer_events = sum(
            1
            for request in eval_requests
            for token_index in range(request.prefill_tokens, request.num_tokens)
            if target_layer >= ahead
        )
        target_rows.append(
            {
                "predictor": predictor_name,
                "ahead": ahead,
                "prefetch_k": prefetch_k,
                "target_layer": target_layer,
                "n_events": n_layer_events,
                **{f"mean_{metric}": values[metric] / max(1, n_layer_events) for metric in METRIC_KEYS},
            }
        )

    common_target = max(args.ahead)
    common_rows = [row for row in target_rows if row["target_layer"] >= common_target]
    common_summary: dict[tuple[str, int, int], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in common_rows:
        group = (row["predictor"], row["ahead"], row["prefetch_k"])
        for metric in METRIC_KEYS:
            common_summary[group][metric] += row[f"mean_{metric}"] * row["n_events"]
        common_summary[group]["n_events"] += row["n_events"]
    common_rows_out = []
    for group, values in sorted(common_summary.items()):
        predictor_name, ahead, prefetch_k = group
        n_events = values["n_events"]
        common_rows_out.append(
            {
                "predictor": predictor_name,
                "ahead": ahead,
                "prefetch_k": prefetch_k,
                "common_target_layer_min": common_target,
                "n_events": int(n_events),
                **{f"mean_{metric}": values[metric] / max(1.0, n_events) for metric in METRIC_KEYS},
            }
        )

    csv_write(args.output_dir / "predictor_summary.csv", summary_rows)
    csv_write(args.output_dir / "target_layer_ahead_summary.csv", target_rows)
    csv_write(args.output_dir / "request_summary.csv", request_rows)
    csv_write(args.output_dir / "bootstrap_ci.csv", bootstrap_rows)
    csv_write(args.output_dir / "common_support_ahead_summary.csv", common_rows_out)
    metadata = {
        "schema_version": "trace_ahead_predictor_run_v1",
        "config": config,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "split_manifest": str(args.split_manifest.resolve()),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "split": args.split,
        "phase": args.phase,
        "predictors": requested,
        "ahead": args.ahead,
        "prefetch_k": args.prefetch_k,
        "shape": manifest_shape(manifest).__dict__,
        "train_requests": train_request_count,
        "train_routes_loaded": needs_train_routes,
        "eval_requests": len(eval_requests),
        "raw_records": str(raw_path) if args.write_raw else None,
        "raw_records_sha256": sha256_file(raw_path) if args.write_raw else None,
        "bootstrap_repeats": args.bootstrap_repeats,
        "bootstrap_seed": args.bootstrap_seed,
        "hybrid_weights": args.hybrid_weights,
        "history_window": args.history_window,
        "history_decay": args.history_decay,
        "transition_alpha": args.transition_alpha,
        "transition_aggregation": args.transition_aggregation,
        "transition_model_source": transition_model_source,
        "transition_model_in": str(args.transition_model_in.resolve()) if args.transition_model_in else None,
        "transition_model_in_sha256": sha256_file(args.transition_model_in) if args.transition_model_in else None,
        "transition_model_out": str(args.transition_model_out.resolve()) if args.transition_model_out else None,
        "transition_model_out_sha256": sha256_file(args.transition_model_out) if args.transition_model_out else None,
        "predictor_build_seconds": predictor_build_seconds,
        "weighted_recall_available": False,
        "true_score_entropy_available": False,
        "notes": ["Expert list order is not interpreted as a score rank."],
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(args.output_dir), "train_requests": train_request_count, "eval_requests": len(eval_requests), "rows": len(summary_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
