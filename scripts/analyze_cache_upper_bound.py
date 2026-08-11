#!/usr/bin/env python3
"""Compute LRU and offline-Belady transfer bounds for a frozen trace split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trace_ahead.cache_upper_bound import belady_bound, decode_events, lru_bound
from trace_ahead.loader import iter_requests, load_manifest, manifest_shape


def parse_floats(value: str) -> list[float]:
    return [float(part) for part in value.split(",") if part.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-manifest", required=True, type=Path)
    parser.add_argument("--split-manifest", required=True, type=Path)
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--cache-fractions", required=True, type=parse_floats)
    parser.add_argument("--rho", required=True, type=parse_floats)
    parser.add_argument("--copy-engines", type=int, default=1)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if any(not 0 <= fraction <= 1 for fraction in args.cache_fractions):
        parser.error("cache fractions must be between zero and one")
    if any(value <= 0 for value in args.rho) or args.copy_engines <= 0:
        parser.error("rho and copy-engines must be positive")

    manifest = load_manifest(args.trace_manifest)
    split_manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    shape = manifest_shape(manifest)
    requests = list(
        iter_requests(manifest, split_manifest=split_manifest, split=args.split)
    )
    events = decode_events(requests)
    decode_tokens = sum(request.decode_tokens for request in requests)
    compute_slots = len(events)
    rows: list[dict[str, object]] = []
    for fraction in args.cache_fractions:
        capacity = int(math.floor(shape.num_layers * shape.num_experts * fraction))
        bounds = (lru_bound(events, capacity), belady_bound(events, capacity))
        for bound in bounds:
            for rho in args.rho:
                transfer_slots = bound.misses * rho / args.copy_engines
                rows.append(
                    {
                        "policy": bound.policy,
                        "cache_fraction": fraction,
                        "cache_capacity_experts": capacity,
                        "rho": rho,
                        "copy_engines": args.copy_engines,
                        "requests": len(requests),
                        "decode_tokens": decode_tokens,
                        "layer_events": len(events),
                        "expert_accesses": bound.accesses,
                        "demand_load_experts": bound.misses,
                        "cache_hits": bound.hits,
                        "cache_hit_rate": bound.hit_rate,
                        "evictions": bound.evictions,
                        "transfer_work_normalized": transfer_slots,
                        "optimistic_tpot_lower_bound_normalized": max(
                            compute_slots, transfer_slots
                        ) / max(1, decode_tokens),
                        "serial_tpot_upper_bound_normalized": (
                            compute_slots + transfer_slots
                        ) / max(1, decode_tokens),
                    }
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "cache_upper_bound.csv"
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "schema_version": "trace_ahead_cache_upper_bound_v1",
        "trace_manifest": str(args.trace_manifest.resolve()),
        "trace_manifest_sha256": sha256_file(args.trace_manifest),
        "split_manifest": str(args.split_manifest.resolve()),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "split": args.split,
        "cache_fractions": args.cache_fractions,
        "rho": args.rho,
        "copy_engines": args.copy_engines,
        "requests": len(requests),
        "decode_tokens": decode_tokens,
        "warning": (
            "Belady uses future routes and is an offline transfer-volume bound; "
            "the optimistic TPOT bound assumes perfect compute/transfer overlap."
        ),
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "rows": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
