"""Manifest-backed loading of trace requests."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .schema import TraceShape, validate_trace_payload


@dataclass(frozen=True)
class TraceRequest:
    request_id: str
    relative_path: str
    source_path: str
    routes: tuple[tuple[tuple[int, ...], ...], ...]
    prefill_tokens: int
    decode_tokens: int

    @property
    def num_tokens(self) -> int:
        return len(self.routes)

    @property
    def num_layers(self) -> int:
        return len(self.routes[0]) if self.routes else 0

    @property
    def top_k(self) -> int:
        return len(self.routes[0][0]) if self.routes else 0

    def route(self, token_index: int, layer_id: int) -> tuple[int, ...]:
        return self.routes[token_index][layer_id]


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "files" not in data:
        raise ValueError(f"invalid trace manifest: {manifest_path}")
    data["_manifest_path"] = str(manifest_path.resolve())
    return data


def _path_for_entry(manifest: dict[str, Any], entry: dict[str, Any]) -> Path:
    root = Path(manifest["input_dir"])
    if not root.is_absolute():
        root = Path(manifest["_manifest_path"]).parent / root
    return root / entry["relative_path"]


def _payload_to_request(payload: Any, entry: dict[str, Any], path: Path) -> TraceRequest:
    shape = validate_trace_payload(payload, source=str(path))
    prefill_step = payload[0]
    routes: list[tuple[tuple[int, ...], ...]] = []
    for token_index in range(shape.prefill_tokens):
        routes.append(
            tuple(tuple(prefill_step[str(layer_id)][token_index]) for layer_id in range(shape.num_layers))
        )
    for step in payload[1:]:
        routes.append(tuple(tuple(step[str(layer_id)][0]) for layer_id in range(shape.num_layers)))
    return TraceRequest(
        request_id=str(entry.get("request_id", Path(entry["relative_path"]).stem)),
        relative_path=entry["relative_path"],
        source_path=str(path),
        routes=tuple(routes),
        prefill_tokens=shape.prefill_tokens,
        decode_tokens=shape.decode_tokens,
    )


def load_request(manifest: dict[str, Any], entry: dict[str, Any]) -> TraceRequest:
    path = _path_for_entry(manifest, entry)
    with path.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    return _payload_to_request(payload, entry, path)


def iter_requests(
    manifest: dict[str, Any],
    *,
    split_manifest: dict[str, Any] | None = None,
    split: str | None = None,
) -> Iterator[TraceRequest]:
    allowed: set[str] | None = None
    if split_manifest is not None and split is not None:
        allowed = set(split_manifest["splits"][split])
    for entry in manifest["files"]:
        if allowed is not None and entry["relative_path"] not in allowed:
            continue
        yield load_request(manifest, entry)


def manifest_shape(manifest: dict[str, Any]) -> TraceShape:
    shape = manifest.get("shape") or manifest.get("dataset", {}).get("shape")
    if not shape:
        raise ValueError("manifest does not contain a dataset shape")
    return TraceShape(
        num_layers=int(shape["num_layers"]),
        num_experts=int(shape["num_experts"]),
        top_k=int(shape["top_k"]),
        prefill_tokens=int(shape.get("prefill_tokens", 0)),
        decode_tokens=int(shape.get("decode_tokens", 0)),
        token_layer_events=int(shape.get("token_layer_events", 0)),
        expert_activations=int(shape.get("expert_activations", 0)),
    )
