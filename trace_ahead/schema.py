"""Schema validation for author-provided MoE expert-selection traces.

The source files intentionally remain JSON lists.  This module validates the
files and extracts metadata without rewriting them, so a manifest can be used
as a reproducible, read-only dataset boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class SchemaError(ValueError):
    """Raised when a trace does not satisfy the experiment schema."""


@dataclass(frozen=True)
class TraceShape:
    num_layers: int
    num_experts: int
    top_k: int
    prefill_tokens: int
    decode_tokens: int
    token_layer_events: int
    expert_activations: int


def _fail(path: str, message: str) -> None:
    raise SchemaError(f"{path}: {message}")


def _as_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(path, f"expected integer, got {type(value).__name__}")
    return value


def validate_trace_payload(
    payload: Any,
    *,
    source: str = "<trace>",
    expected: TraceShape | None = None,
) -> TraceShape:
    """Validate a trace and return its inferred dimensions.

    A trace is ``[prefill_step, decode_step, ...]``.  Each step maps layer
    ids to a matrix of expert ids.  The prefill matrix has one row per token;
    each decode matrix has exactly one row.
    """
    if not isinstance(payload, list) or not payload:
        _fail(source, "top level must be a non-empty list")
    if not isinstance(payload[0], dict) or not payload[0]:
        _fail(f"{source}[0]", "prefill step must be a non-empty object")

    first_layers = payload[0]
    try:
        layer_ids = sorted(_as_int(int(k), f"{source}[0] layer key") for k in first_layers)
    except (TypeError, ValueError) as exc:
        _fail(f"{source}[0]", f"layer keys must be integers: {exc}")
    if layer_ids != list(range(len(layer_ids))):
        _fail(source, f"layer ids must be continuous 0..L-1, got {layer_ids[:8]}...")

    num_layers = len(layer_ids)
    top_k: int | None = None
    num_experts = 0
    prefill_tokens: int | None = None
    expert_activations = 0

    for step_index, step in enumerate(payload):
        step_path = f"{source}[{step_index}]"
        if not isinstance(step, dict):
            _fail(step_path, "step must be an object")
        try:
            step_ids = sorted(_as_int(int(k), f"{step_path} layer key") for k in step)
        except (TypeError, ValueError) as exc:
            _fail(step_path, f"layer keys must be integers: {exc}")
        if step_ids != layer_ids:
            _fail(step_path, f"layer ids differ from 0..{num_layers - 1}")

        step_token_count: int | None = None
        for layer_id in layer_ids:
            key = str(layer_id)
            matrix = step.get(key, step.get(layer_id))
            layer_path = f"{step_path}[{key}]"
            if not isinstance(matrix, list) or not matrix:
                _fail(layer_path, "layer value must be a non-empty matrix")
            if step_token_count is None:
                step_token_count = len(matrix)
            elif len(matrix) != step_token_count:
                _fail(step_path, "all layer matrices in a step must have equal rows")
            if step_index > 0 and len(matrix) != 1:
                _fail(layer_path, "decode layers must have shape [1, top_k]")

            for row_index, row in enumerate(matrix):
                row_path = f"{layer_path}[{row_index}]"
                if not isinstance(row, list) or not row:
                    _fail(row_path, "row must be a non-empty list")
                if top_k is None:
                    top_k = len(row)
                elif len(row) != top_k:
                    _fail(row_path, f"top-k differs from expected {top_k}")
                values = [_as_int(value, f"{row_path}[{i}]") for i, value in enumerate(row)]
                if len(set(values)) != len(values):
                    _fail(row_path, "top-k row contains duplicate experts")
                for expert_id in values:
                    if expert_id < 0:
                        _fail(row_path, f"expert id must be non-negative, got {expert_id}")
                    num_experts = max(num_experts, expert_id + 1)
                expert_activations += len(values)

        assert step_token_count is not None
        if step_index == 0:
            prefill_tokens = step_token_count

    assert top_k is not None and prefill_tokens is not None
    decode_tokens = len(payload) - 1
    shape = TraceShape(
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        prefill_tokens=prefill_tokens,
        decode_tokens=decode_tokens,
        token_layer_events=(prefill_tokens + decode_tokens) * num_layers,
        expert_activations=expert_activations,
    )
    if expected is not None:
        for field in ("num_layers", "num_experts", "top_k"):
            if getattr(shape, field) != getattr(expected, field):
                _fail(source, f"{field}={getattr(shape, field)} differs from dataset {getattr(expected, field)}")
    return shape
