#!/usr/bin/env python3
"""Paired request-level bootstrap comparisons for normalized simulations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trace_ahead.metrics import paired_bootstrap_difference


DEFAULT_METRICS = (
    "estimated_tpot_normalized",
    "demand_stall_time_normalized",
    "total_h2d_bytes",
    "demand_load_bytes",
    "prefetch_h2d_bytes",
    "cache_hit_rate",
)
DEFAULT_CELL_KEYS = ("cache_fraction", "rho", "copy_engines", "queue_depth")


def parse_named_path(value: str) -> tuple[str, Path, str | None]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, raw_path = value.split("=", 1)
    if not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("expected non-empty NAME=PATH")
    selector = None
    if "::" in raw_path:
        raw_path, selector = raw_path.rsplit("::", 1)
        if not selector:
            raise argparse.ArgumentTypeError("empty policy selector after ::")
    path = Path(raw_path)
    if path.is_dir():
        path = path / "request_metrics.csv"
    return name.strip(), path, selector


def parse_names(value: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in value.split(",") if part.strip())
    if not names:
        raise argparse.ArgumentTypeError("expected at least one comma-separated name")
    return names


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_method_rows(path: Path, policy: str | None) -> list[dict[str, str]]:
    rows = read_rows(path)
    if policy is None:
        return rows
    selected = [row for row in rows if row.get("policy") == policy]
    if not selected:
        raise ValueError(f"no rows with policy {policy!r} in {path}")
    return selected


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def index_rows(
    rows: list[dict[str, str]], cell_keys: tuple[str, ...]
) -> dict[tuple[str, ...], dict[str, dict[str, str]]]:
    indexed: dict[tuple[str, ...], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        cell = tuple(row[key] for key in cell_keys)
        request_id = row["request_id"]
        if request_id in indexed[cell]:
            raise ValueError(
                "each method input must contain one row per request and cell; "
                f"duplicate request {request_id!r} in cell {cell!r}"
            )
        indexed[cell][request_id] = row
    return dict(indexed)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=parse_named_path)
    parser.add_argument(
        "--candidate", required=True, action="append", type=parse_named_path
    )
    parser.add_argument("--metrics", type=parse_names, default=DEFAULT_METRICS)
    parser.add_argument("--cell-keys", type=parse_names, default=DEFAULT_CELL_KEYS)
    parser.add_argument("--repeats", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 1000:
        parser.error("--repeats must be at least 1000")

    baseline_name, baseline_path, _ = args.baseline
    methods = [args.baseline, *args.candidate]
    method_names = [name for name, _, _ in methods]
    if len(method_names) != len(set(method_names)):
        parser.error("method names must be unique")
    for _, path, _ in methods:
        if not path.is_file():
            parser.error(f"request metrics file does not exist: {path}")

    indexed = {
        name: index_rows(read_method_rows(path, policy), args.cell_keys)
        for name, path, policy in methods
    }
    baseline_cells = indexed[baseline_name]
    output_rows: list[dict[str, Any]] = []
    for candidate_index, (candidate_name, _, _) in enumerate(args.candidate):
        candidate_cells = indexed[candidate_name]
        if set(candidate_cells) != set(baseline_cells):
            missing = sorted(set(baseline_cells) - set(candidate_cells))
            extra = sorted(set(candidate_cells) - set(baseline_cells))
            raise ValueError(
                f"cell mismatch for {candidate_name}: missing={missing}, extra={extra}"
            )
        for cell_index, cell in enumerate(sorted(baseline_cells)):
            baseline_requests = baseline_cells[cell]
            candidate_requests = candidate_cells[cell]
            if set(candidate_requests) != set(baseline_requests):
                missing = sorted(set(baseline_requests) - set(candidate_requests))
                extra = sorted(set(candidate_requests) - set(baseline_requests))
                raise ValueError(
                    f"request mismatch for {candidate_name}, cell {cell}: "
                    f"missing={missing}, extra={extra}"
                )
            request_ids = sorted(baseline_requests)
            for metric_index, metric in enumerate(args.metrics):
                baseline_values = [
                    float(baseline_requests[request_id][metric])
                    for request_id in request_ids
                ]
                candidate_values = [
                    float(candidate_requests[request_id][metric])
                    for request_id in request_ids
                ]
                comparison = paired_bootstrap_difference(
                    baseline_values,
                    candidate_values,
                    seed=(
                        args.seed
                        + candidate_index * 1_000_000
                        + cell_index * 10_000
                        + metric_index
                    ),
                    repeats=args.repeats,
                )
                output_rows.append(
                    {
                        "baseline": baseline_name,
                        "candidate": candidate_name,
                        **dict(zip(args.cell_keys, cell)),
                        "metric": metric,
                        **comparison,
                    }
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "paired_bootstrap_ci.csv"
    write_csv(output_path, output_rows)
    metadata = {
        "schema_version": "trace_ahead_simulator_bootstrap_v1",
        "baseline": baseline_name,
        "candidates": [name for name, _, _ in args.candidate],
        "inputs": {
            name: {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "policy_selector": policy,
            }
            for name, path, policy in methods
        },
        "metrics": list(args.metrics),
        "cell_keys": list(args.cell_keys),
        "bootstrap_repeats": args.repeats,
        "bootstrap_seed": args.seed,
        "statistical_unit": "request",
        "pairing_key": "request_id",
        "difference_direction": "candidate_minus_baseline",
        "warning": "Normalized simulation; values are not real milliseconds or hardware TPOT.",
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"output": str(output_path), "rows": len(output_rows)}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
