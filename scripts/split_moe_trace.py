#!/usr/bin/env python3
"""Create a deterministic request-level train/validation/test split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_ratios(value: str) -> tuple[float, float, float]:
    values = tuple(float(x) for x in value.split(","))
    if len(values) != 3 or any(x < 0 for x in values) or abs(sum(values) - 1.0) > 1e-8:
        raise argparse.ArgumentTypeError("ratios must be three non-negative values summing to 1")
    return values  # type: ignore[return-value]


def digest_bucket(relative_path: str) -> int:
    return int(hashlib.sha256(relative_path.encode("utf-8")).hexdigest(), 16) % 10


def split_manifest(manifest: dict[str, Any], method: str, ratios: tuple[float, float, float]) -> dict[str, Any]:
    entries = [entry for entry in manifest["files"] if "error" not in entry]
    names = ("train", "validation", "test")
    splits = {name: [] for name in names}
    assignments: list[dict[str, Any]] = []
    boundaries = (ratios[0], ratios[0] + ratios[1])
    for entry in entries:
        relative_path = entry["relative_path"]
        digest = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()
        if method == "sha256-bucket":
            bucket = int(digest, 16) % 10
            fraction = bucket / 10.0
            split = names[0] if fraction < boundaries[0] else names[1] if fraction < boundaries[1] else names[2]
        elif method == "sha256-rank":
            # Exact counts for small pilot sets while retaining hash-stable ordering.
            split = "pending"
            bucket = None
        else:
            raise ValueError(f"unknown split method: {method}")
        assignments.append({"relative_path": relative_path, "sha256": digest, "bucket": bucket, "split": split})

    if method == "sha256-rank":
        ordered = sorted(assignments, key=lambda x: x["sha256"])
        n = len(ordered)
        cut1 = round(n * ratios[0])
        cut2 = round(n * (ratios[0] + ratios[1]))
        for index, assignment in enumerate(ordered):
            assignment["split"] = names[0] if index < cut1 else names[1] if index < cut2 else names[2]
    for assignment in assignments:
        splits[assignment["split"]].append(assignment["relative_path"])
    for values in splits.values():
        values.sort()
    return {
        "schema_version": "moe_trace_split_manifest_v1",
        "source_manifest": str(Path(manifest["_manifest_path"]).resolve()),
        "method": method,
        "ratios": {name: ratio for name, ratio in zip(names, ratios)},
        "splits": splits,
        "counts": {name: len(values) for name, values in splits.items()},
        "assignments": sorted(assignments, key=lambda x: x["relative_path"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--method", choices=("sha256-bucket", "sha256-rank"), default="sha256-bucket")
    parser.add_argument("--ratios", type=parse_ratios, default=(0.6, 0.2, 0.2))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest["_manifest_path"] = str(args.manifest.resolve())
    result = split_manifest(manifest, args.method, args.ratios)
    result["source_manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "counts": result["counts"], "method": args.method}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
