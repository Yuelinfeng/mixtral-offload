#!/usr/bin/env python3
"""Validate an MoE expert-selection directory and create a frozen manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trace_ahead.schema import SchemaError, TraceShape, validate_trace_payload


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def natural_json_files(input_dir: Path) -> list[Path]:
    files = list(input_dir.glob("*.json"))
    return sorted(files, key=lambda p: (int(p.stem) if p.stem.isdigit() else 10**18, p.name))


def build_manifest(input_dir: Path, output: Path, strict: bool) -> tuple[dict[str, Any], int]:
    files = natural_json_files(input_dir)
    entries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    invalid_json_count = 0
    dataset_shape: TraceShape | None = None
    totals = {"prefill_tokens": 0, "decode_tokens": 0, "token_layer_events": 0, "expert_activations": 0}

    for path in files:
        relative_path = path.relative_to(input_dir).as_posix()
        entry: dict[str, Any] = {
            "request_id": path.stem,
            "relative_path": relative_path,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            shape = validate_trace_payload(payload, source=relative_path, expected=dataset_shape)
            if dataset_shape is None:
                dataset_shape = shape
            for key in totals:
                totals[key] += getattr(shape, key)
            entry["shape"] = {
                "num_layers": shape.num_layers,
                "num_experts": shape.num_experts,
                "top_k": shape.top_k,
                "prefill_tokens": shape.prefill_tokens,
                "decode_tokens": shape.decode_tokens,
                "token_layer_events": shape.token_layer_events,
                "expert_activations": shape.expert_activations,
            }
            entries.append(entry)
        except json.JSONDecodeError as exc:
            invalid_json_count += 1
            error = {"relative_path": relative_path, "error": str(exc)}
            errors.append(error)
            entry["error"] = str(exc)
            entries.append(entry)
        except (OSError, SchemaError, ValueError) as exc:
            error = {"relative_path": relative_path, "error": str(exc)}
            errors.append(error)
            entry["error"] = str(exc)
            entries.append(entry)

    shape_dict: dict[str, Any] = {}
    if dataset_shape is not None:
        shape_dict = {
            "num_layers": dataset_shape.num_layers,
            "num_experts": dataset_shape.num_experts,
            "top_k": dataset_shape.top_k,
            **totals,
        }
    report = {
        "schema_version": "moe_trace_validation_v1",
        "input_dir": str(input_dir.resolve()),
        "file_count": len(files),
        "valid_files": len(files) - len(errors),
        "invalid_json": invalid_json_count,
        "schema_errors": len(errors),
        "errors": errors,
        "shape": shape_dict,
    }
    manifest = {
        "schema_version": "moe_trace_manifest_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir.resolve()),
        "files": entries,
        "shape": shape_dict,
        "dataset": {
            "file_count": len(files),
            "valid_files": len(files) - len(errors),
            **totals,
        },
        "validation_report": report,
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path = output.with_name("validation_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output.with_name("environment.json")).write_text(
        json.dumps(manifest["environment"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest, len(errors)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--strict", action="store_true", help="return non-zero when any file fails validation")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"input directory does not exist: {args.input_dir}")
    manifest, error_count = build_manifest(args.input_dir, args.output, args.strict)
    report = manifest["validation_report"]
    print(json.dumps({"manifest": str(args.output), **report}, ensure_ascii=False, indent=2))
    return 1 if args.strict and error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
