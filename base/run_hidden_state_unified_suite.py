from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
PREFETCH_DIR = REPO_ROOT / "prefetch"
for path in (BASE_DIR, REPO_ROOT, PREFETCH_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from common_model_runtime import (  # type: ignore
    build_model_input_text,
    first_tensor,
    first_tensor_or_gate_tuple,
    infer_input_device,
    load_model,
    load_tokenizer,
    model_supports_kwarg,
    move_to_device_with_timing,
    print_device_map_summary,
    print_device_summary,
    require_all_cuda,
    sample_next_token,
    synced_perf_counter,
)


DEFAULT_PROMPT = "Explain what a Mixture-of-Experts layer does."
DEFAULT_OUTPUT_DIR = "runs/gate_input_ahead_prefetch"
DEFAULT_AHEAD_OFFSETS = "1-26"
DEFAULT_ANALYSIS_TOP_K = 6
DEFAULT_MAX_SAMPLES = 50

MODEL_FAMILY_GATE_SUFFIXES: dict[str, tuple[str, ...]] = {
    "deepseek_v2_lite": ("mlp.gate",),
    "deepseek_v2": ("mlp.gate",),
    "deepseek_v4_flash": ("mlp.gate", "ffn.gate"),
    "mixtral_8x7b_instruct_v0_1": ("block_sparse_moe.gate",),
    "mixtral_8x22b_instruct_v0_1": ("block_sparse_moe.gate",),
    "qwen3_30b_a3b": ("mlp.gate",),
    "qwen3_6_35b_a3b": ("mlp.gate",),
    "generic_moe": (
        "mlp.gate",
        "mlp.router",
        "ffn.gate",
        "block_sparse_moe.gate",
        "block_sparse_moe.router",
    ),
}

LAYER_PATH_CANDIDATES = (
    ("model", "layers"),
    ("model", "model", "layers"),
    ("transformer", "h"),
    ("transformer", "layers"),
    ("decoder", "layers"),
    ("model", "decoder", "layers"),
    ("base_model", "model", "layers"),
    ("base_model", "layers"),
)

TEXT_KEY_CANDIDATES = (
    "text",
    "prompt",
    "instruction",
    "question",
    "content",
    "input",
)


@dataclass
class PromptSample:
    sample_id: int
    source_index: int
    source_path: str
    kind: str
    text: str | None = None
    messages: list[dict[str, str]] | None = None
    canonical_payload: str = ""
    sample_hash: str = ""
    source_key: str | None = None


@dataclass
class StepCapture:
    sample_id: int
    token_index: int
    phase: str
    generated_token_id: int
    generated_token_text: str
    true_experts: dict[int, list[dict]] = field(default_factory=dict)
    pred_experts: dict[tuple[int, int], list[dict]] = field(default_factory=dict)


class RunningStats:
    def __init__(self, fields: Iterable[str]) -> None:
        self.fields = list(fields)
        self.count = 0
        self.sums = {field: 0.0 for field in self.fields}

    def add(self, row: dict[str, Any]) -> None:
        self.count += 1
        for field in self.fields:
            value = row.get(field)
            if value is None:
                continue
            self.sums[field] += float(value)

    def mean(self, field: str) -> float | None:
        if self.count == 0:
            return None
        return self.sums[field] / self.count

    def as_row(self, prefix: str = "mean_") -> dict[str, float | int | None]:
        row: dict[str, float | int | None] = {"count": self.count}
        for field in self.fields:
            row[f"{prefix}{field}"] = self.mean(field)
        return row


class PrefetchAggregator:
    def __init__(self, *, pred_top_k: int, true_top_k: int, ahead_offsets: list[int]) -> None:
        self.pred_top_k = int(pred_top_k)
        self.true_top_k = int(true_top_k)
        self.ahead_offsets = list(ahead_offsets)

        self.gate_pair_stats = defaultdict(lambda: RunningStats(GATE_PAIR_FIELDS(self.pred_top_k)))
        self.ahead_stats = defaultdict(lambda: RunningStats(GATE_PAIR_FIELDS(self.pred_top_k)))
        self.target_ahead_stats = defaultdict(lambda: RunningStats(GATE_PAIR_FIELDS(self.pred_top_k)))
        self.source_target_stats = defaultdict(lambda: RunningStats(GATE_PAIR_FIELDS(self.pred_top_k)))
        self.sample_rows: list[dict[str, Any]] = []
        self.gate_pair_count = 0

    def add_prediction(
        self,
        *,
        source_layer: int,
        target_layer: int,
        ahead: int,
        row: dict[str, Any],
    ) -> None:
        key = (source_layer, target_layer, ahead)
        enriched = dict(row)
        enriched["source_layer"] = source_layer
        enriched["target_layer"] = target_layer
        enriched["ahead"] = ahead
        self.gate_pair_stats[key].add(enriched)
        self.ahead_stats[ahead].add(enriched)
        self.target_ahead_stats[(target_layer, ahead)].add(enriched)
        self.source_target_stats[(source_layer, target_layer, ahead)].add(enriched)
        self.gate_pair_count += 1

    def add_sample_row(self, row: dict[str, Any]) -> None:
        self.sample_rows.append(row)

    def overall_summary(self) -> dict[str, Any]:
        return {
            "gate_pair_rows": self.gate_pair_count,
            "gate_pair_global": self._global_summary(self.gate_pair_stats.values(), GATE_PAIR_FIELDS(self.pred_top_k)),
            "ahead_global": self._global_summary(self.ahead_stats.values(), GATE_PAIR_FIELDS(self.pred_top_k)),
        }

    def gate_pair_rows(self) -> list[dict[str, Any]]:
        rows = []
        for (source_layer, target_layer, ahead), stats in sorted(self.gate_pair_stats.items()):
            row = {
                "source_layer": source_layer,
                "target_layer": target_layer,
                "ahead": ahead,
                "count": stats.count,
            }
            row.update(stats.as_row())
            rows.append(row)
        return rows

    def ahead_rows(self) -> list[dict[str, Any]]:
        rows = []
        for ahead, stats in sorted(self.ahead_stats.items()):
            row = {"ahead": ahead, "count": stats.count}
            row.update(stats.as_row())
            rows.append(row)
        return rows

    def target_layer_ahead_rows(self) -> list[dict[str, Any]]:
        rows = []
        for (target_layer, ahead), stats in sorted(self.target_ahead_stats.items()):
            row = {
                "target_layer": target_layer,
                "ahead": ahead,
                "source_layer": target_layer - ahead,
                "count": stats.count,
            }
            row.update(stats.as_row())
            rows.append(row)
        return rows

    def source_target_pair_rows(self) -> list[dict[str, Any]]:
        rows = []
        for (source_layer, target_layer, ahead), stats in sorted(self.source_target_stats.items()):
            row = {
                "source_layer": source_layer,
                "target_layer": target_layer,
                "ahead": ahead,
                "count": stats.count,
            }
            row.update(stats.as_row())
            rows.append(row)
        return rows

    def source_layer_window_rows(self) -> list[dict[str, Any]]:
        rows = []
        by_source: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        for key in self.source_target_stats.keys():
            source_layer, target_layer, ahead = key
            by_source[source_layer].append((source_layer, target_layer, ahead))
        for source_layer in sorted(by_source.keys()):
            group_keys = sorted(by_source[source_layer], key=lambda item: (item[2], item[1]))
            merged = RunningStats(GATE_PAIR_FIELDS(self.pred_top_k))
            for group_key in group_keys:
                stats = self.source_target_stats[group_key]
                merged.count += stats.count
                for field in GATE_PAIR_FIELDS(self.pred_top_k):
                    merged.sums[field] += stats.sums[field]
            row = {
                "source_layer": source_layer,
                "valid_target_count": len(group_keys),
                "target_layers": ",".join(str(target_layer) for _, target_layer, _ in group_keys),
                "ahead_offsets": ",".join(str(ahead) for _, _, ahead in group_keys),
                "count": merged.count,
            }
            row.update(merged.as_row())
            rows.append(row)
        return rows

    def _global_summary(self, stats_iter: Iterable[RunningStats], fields: list[str]) -> dict[str, Any]:
        merged = RunningStats(fields)
        for stats in stats_iter:
            merged.count += stats.count
            for field in fields:
                merged.sums[field] += stats.sums[field]
        return merged.as_row()

    def _summary_row(self, stats: RunningStats, fields: list[str]) -> dict[str, Any]:
        row = {"count": stats.count}
        for field in fields:
            row[f"mean_{field}"] = stats.mean(field)
        return row


class RawRecordWriter:
    def __init__(self, output_dir: Path, *, enabled: bool, compression: str) -> None:
        self.enabled = enabled
        self.handle = None
        if not enabled:
            return
        output_dir.mkdir(parents=True, exist_ok=True)
        if compression == "gzip":
            path = output_dir / "gate_input_ahead_prefetch_records.jsonl.gz"
            self.handle = gzip.open(path, "wt", encoding="utf-8", newline="\n")
        else:
            path = output_dir / "gate_input_ahead_prefetch_records.jsonl"
            self.handle = path.open("w", encoding="utf-8", newline="\n")

    def write(self, record: dict[str, Any]) -> None:
        if self.handle is None:
            return
        self.handle.write(json.dumps(record, ensure_ascii=False))
        self.handle.write("\n")

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None


class GeneratedSampleWriter:
    def __init__(self, output_dir: Path) -> None:
        self.path = output_dir / "generated_samples.jsonl"
        self.handle = self.path.open("w", encoding="utf-8", newline="\n")

    def write(self, record: dict[str, Any]) -> None:
        self.handle.write(json.dumps(record, ensure_ascii=False))
        self.handle.write("\n")

    def close(self) -> None:
        self.handle.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Gate-input ahead-prefetch experiment: capture h_gate at source layer "
            "and call each future target gate directly."
        )
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("DEEPSEEK_V2_LITE_MODEL_PATH")
        or os.environ.get("DEEPSEEK_MODEL_PATH")
        or os.environ.get("MIXTRAL_MODEL_PATH")
        or os.environ.get("QWEN3_30B_A3B_MODEL_PATH")
        or os.environ.get("QWEN3_6_35B_A3B_MODEL_PATH"),
        help="Local path or HF repo id.",
    )
    parser.add_argument(
        "--model-family",
        choices=[
            "auto",
            "deepseek_v2_lite",
            "deepseek_v2",
            "deepseek_v4_flash",
            "mixtral_8x7b_instruct_v0_1",
            "mixtral_8x22b_instruct_v0_1",
            "qwen3_30b_a3b",
            "qwen3_6_35b_a3b",
            "generic_moe",
        ],
        default="auto",
        help="Optional model-family override for gate discovery and metadata.",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--prompt-file-encoding", default="utf-8")
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument(
        "--dataset-format",
        choices=["auto", "jsonl", "json", "txt"],
        default="auto",
    )
    parser.add_argument(
        "--dataset-text-key",
        default="auto",
        help="Preferred text key for JSON/JSONL records.",
    )
    parser.add_argument("--dataset-encoding", default="utf-8")
    parser.add_argument("--dataset-start-index", type=int, default=0)
    parser.add_argument("--dataset-stride", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=DEFAULT_MAX_SAMPLES)
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--ahead-offsets",
        default=DEFAULT_AHEAD_OFFSETS,
        help="Future gate offsets to predict, for example 1-6 or 1,2,5,10.",
    )
    parser.add_argument(
        "--analysis-top-k-max",
        type=int,
        default=DEFAULT_ANALYSIS_TOP_K,
        help="Maximum predicted expert rank used for prefetch recall curves.",
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--quantization",
        choices=["pretrained", "bnb4", "none"],
        default="bnb4",
    )
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument(
        "--multi-gpu",
        action="store_true",
        help=(
            "Shard the model across all visible CUDA devices with device_map=auto. "
            "Use CUDA_VISIBLE_DEVICES to select which GPUs participate."
        ),
    )
    parser.add_argument(
        "--gpu-memory",
        default="20GiB",
        help="Per-GPU max_memory for accelerate, e.g. 72GiB or comma list matching visible devices.",
    )
    parser.add_argument("--cpu-memory", default="64GiB")
    parser.add_argument(
        "--allow-cpu-spill",
        action="store_true",
        help="With --multi-gpu, allow leftover modules in --cpu-memory (no disk offload).",
    )
    parser.add_argument("--offload-folder", default="offload/gate_input_ahead_prefetch")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="bf16")
    parser.add_argument("--attn-implementation", default="auto")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--no-trust-remote-code", dest="trust_remote_code", action="store_false")
    parser.add_argument(
        "--disable-qwen-router-aux-loss",
        dest="disable_qwen_router_aux_loss",
        action="store_true",
        help="Patch Qwen3 MoE router auxiliary loss out of the forward pass when needed.",
    )
    parser.add_argument(
        "--enable-qwen-router-aux-loss",
        dest="disable_qwen_router_aux_loss",
        action="store_false",
        help="Keep the original Qwen router auxiliary loss path.",
    )
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--require-all-cuda", action="store_true")
    parser.add_argument("--stop-on-eos", action="store_true")
    parser.add_argument("--save-records", action="store_true")
    parser.add_argument("--records-compression", choices=["gzip", "none"], default="gzip")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--report-every", type=int, default=25)
    parser.set_defaults(disable_qwen_router_aux_loss=True)
    args = parser.parse_args()

    if not args.model_path:
        parser.error("Set --model-path or the corresponding environment variable.")
    if args.dataset_start_index < 0:
        parser.error("--dataset-start-index must be non-negative.")
    if args.dataset_stride <= 0:
        parser.error("--dataset-stride must be positive.")
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive when set.")
    if args.max_input_tokens is not None and args.max_input_tokens <= 0:
        parser.error("--max-input-tokens must be positive.")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive.")
    if args.analysis_top_k_max <= 0:
        parser.error("--analysis-top-k-max must be positive.")
    if args.temperature < 0.0:
        parser.error("--temperature must be non-negative.")
    if not 0.0 < args.top_p <= 1.0:
        parser.error("--top-p must be in (0, 1].")
    if args.cpu_offload and args.quantization != "none":
        parser.error("--cpu-offload is intended for --quantization none.")
    if args.cpu_offload and args.require_all_cuda:
        parser.error("--cpu-offload cannot be combined with --require-all-cuda.")
    if args.multi_gpu and args.cpu_offload:
        parser.error("--multi-gpu cannot be combined with --cpu-offload.")
    if args.multi_gpu and args.quantization not in {"none", "pretrained"}:
        parser.error("--multi-gpu currently supports --quantization none|pretrained.")
    if args.report_every <= 0:
        parser.error("--report-every must be positive.")

    args.ahead_offsets = parse_int_list(args.ahead_offsets, allow_zero=False)
    return args


def main() -> None:
    args = parse_args()

    import torch

    if not args.device.startswith("cuda"):
        raise SystemExit("This script is intended for CUDA inference; use --device cuda:N.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available.")

    device = torch.device(args.device)
    print(f"cuda_device: {torch.cuda.get_device_name(device)}")
    print(f"model_path: {args.model_path}")
    print("capture_point: gate_input")
    print(f"ahead_offsets: {','.join(str(v) for v in args.ahead_offsets)}")

    tokenizer = load_tokenizer(args)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    family_hint = infer_model_family(args.model_family, None, args.model_path)
    qwen_router_aux_loss_disabled = False
    if family_hint in {"qwen3_30b_a3b", "qwen3_6_35b_a3b"}:
        qwen_router_aux_loss_disabled = patch_qwen_router_aux_loss_if_needed(args)
        print(f"disable_qwen_router_aux_loss: {qwen_router_aux_loss_disabled}")

    prompt_count = count_prompt_samples(args)
    if prompt_count <= 0:
        raise SystemExit("No prompts were loaded.")
    print(f"prompt_count: {prompt_count}")
    prompt_samples = iter_prompt_samples(args)

    model = load_model(args, device)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    print_device_summary(model)
    print_device_map_summary(model)
    if args.require_all_cuda:
        require_all_cuda(model)

    config = getattr(model, "config", None)
    family = infer_model_family(args.model_family, config, args.model_path)
    layer_modules = resolve_layer_modules(model)
    gate_modules = discover_gate_modules(model, layer_modules, family=family, config=config)
    all_layer_ids = sorted(layer_modules.keys())
    gate_layer_ids = sorted(gate_modules.keys())
    if not gate_layer_ids:
        raise RuntimeError("No MoE gate modules were found in the model.")

    target_layers = gate_layer_ids

    hidden_size = int(getattr(config, "hidden_size", 0) or 0)
    routed_experts = infer_int_attr(config, ("n_routed_experts", "num_local_experts", "num_experts"))
    top_k = infer_int_attr(config, ("num_experts_per_tok", "top_k"))
    if top_k <= 0:
        raise RuntimeError("Could not infer model top-k from config.")
    if routed_experts <= 0:
        routed_experts = None  # type: ignore[assignment]
    analysis_top_k = int(args.analysis_top_k_max)

    print(f"model_family: {family}")
    print(f"gate_layers: {format_layer_spec(gate_layer_ids)}")
    print(f"target_layers: {format_layer_spec(target_layers)}")
    print(f"top_k: {top_k}")
    print(f"analysis_top_k: {analysis_top_k}")
    print(f"routed_experts: {routed_experts}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recorder = GateInputPrefetchRecorder(
        gate_modules=gate_modules,
        target_layers=target_layers,
        gate_layer_ids=gate_layer_ids,
        ahead_offsets=args.ahead_offsets,
        model_top_k=top_k,
        analysis_top_k=analysis_top_k,
        routed_experts=routed_experts,
        torch_module=torch,
    )
    recorder.register()

    aggregator = PrefetchAggregator(
        pred_top_k=analysis_top_k,
        true_top_k=top_k,
        ahead_offsets=args.ahead_offsets,
    )
    raw_writer = RawRecordWriter(output_dir, enabled=args.save_records, compression=args.records_compression)
    generated_writer = GeneratedSampleWriter(output_dir)

    total_start_s = synced_perf_counter(torch, device)
    processed_samples = 0
    skipped_samples = 0

    try:
        for sample in prompt_samples:
            if args.max_samples is not None and processed_samples >= args.max_samples:
                break
            try:
                sample_summary = run_one_sample(
                    args=args,
                    sample=sample,
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    input_device=infer_input_device(model, device),
                    torch_module=torch,
                    recorder=recorder,
                    aggregator=aggregator,
                    raw_writer=raw_writer,
                    generated_writer=generated_writer,
                )
            except RuntimeError:
                raise
            except Exception as exc:
                skipped_samples += 1
                print(f"sample={sample.sample_id} skipped error={type(exc).__name__}: {exc}")
                continue

            aggregator.add_sample_row(sample_summary)
            processed_samples += 1
            if processed_samples % args.report_every == 0 or processed_samples == 1:
                elapsed_s = synced_perf_counter(torch, device) - total_start_s
                print(
                    "progress: "
                    f"samples={processed_samples} "
                    f"elapsed_s={elapsed_s:.1f} "
                    f"gate_pairs={aggregator.gate_pair_count}"
                )
    finally:
        recorder.close()
        raw_writer.close()
        generated_writer.close()

    total_end_s = synced_perf_counter(torch, device)
    write_outputs(
        args=args,
        model=model,
        output_dir=output_dir,
        family=family,
        target_layers=target_layers,
        all_layer_ids=all_layer_ids,
        gate_layer_ids=gate_layer_ids,
        hidden_size=hidden_size,
        routed_experts=routed_experts,
        top_k=top_k,
        processed_samples=processed_samples,
        skipped_samples=skipped_samples,
        total_runtime_s=total_end_s - total_start_s,
        aggregator=aggregator,
    )

    if not args.no_plots:
        write_plots(
            output_dir=output_dir,
            aggregator=aggregator,
            top_k=analysis_top_k,
        )

    print(f"processed_samples: {processed_samples}")
    print(f"skipped_samples: {skipped_samples}")
    print(f"gate_pair_rows: {aggregator.gate_pair_count}")
    print(f"wrote: {output_dir}")


def run_one_sample(
    *,
    args: argparse.Namespace,
    sample: PromptSample,
    model,
    tokenizer,
    device,
    input_device,
    torch_module,
    recorder: "GateInputPrefetchRecorder",
    aggregator: PrefetchAggregator,
    raw_writer: RawRecordWriter,
    generated_writer: GeneratedSampleWriter,
) -> dict[str, Any]:
    gate_pair_before = aggregator.gate_pair_count
    model_input_text, prompt_hash = build_model_input_text_for_sample(
        tokenizer,
        sample,
        use_chat_template=not args.no_chat_template,
    )
    tokenize_kwargs = {"return_tensors": "pt"}
    if args.max_input_tokens is not None:
        tokenize_kwargs.update({"truncation": True, "max_length": int(args.max_input_tokens)})
    encoded = tokenizer(model_input_text, **tokenize_kwargs)
    transfer_events: list[dict[str, Any]] = []
    input_ids = move_to_device_with_timing("input_ids", encoded["input_ids"], input_device, torch_module, transfer_events)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = move_to_device_with_timing("attention_mask", attention_mask, input_device, torch_module, transfer_events)
    prompt_len = int(input_ids.shape[1])
    supports_cache_position = model_supports_kwarg(model, "cache_position")
    supports_position_ids = model_supports_kwarg(model, "position_ids")

    generated_ids: list[int] = []
    decode_forward_latencies_s: list[float] = []
    sample_start_s = synced_perf_counter(torch_module, device)

    with torch_module.inference_mode():
        position_ids = torch_module.arange(prompt_len, device=input_device).unsqueeze(0)
        prefill_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "use_cache": True,
        }
        if attention_mask is not None:
            prefill_kwargs["attention_mask"] = attention_mask
        if supports_position_ids:
            prefill_kwargs["position_ids"] = position_ids
        if supports_cache_position:
            prefill_kwargs["cache_position"] = torch_module.arange(prompt_len, device=input_device)

        recorder.begin_step(sample_id=sample.sample_id, token_index=0, phase="prefill")
        prefill_forward_start_s = synced_perf_counter(torch_module, device)
        outputs = model(**prefill_kwargs)
        prefill_forward_end_s = synced_perf_counter(torch_module, device)
        next_token = sample_next_token(outputs.logits[:, -1, :], args, torch_module)
        next_token_id = int(next_token.item())
        next_token_text = tokenizer.decode([next_token_id], skip_special_tokens=False)
        capture = recorder.finish_step(generated_token_id=next_token_id, generated_token_text=next_token_text)
        process_capture(
            capture=capture,
            aggregator=aggregator,
            raw_writer=raw_writer,
        )
        generated_ids.append(next_token_id)
        token_ready_s = prefill_forward_end_s

        past_key_values = getattr(outputs, "past_key_values", None)
        if args.stop_on_eos and tokenizer.eos_token_id is not None and next_token_id == int(tokenizer.eos_token_id):
            generated_writer.write(
                build_generated_sample_row(
                    sample=sample,
                    prompt_hash=prompt_hash,
                    prompt_text=model_input_text,
                    generated_ids=generated_ids,
                    generated_text=decode_generated_text(tokenizer, generated_ids),
                )
            )
            return build_sample_summary(
                sample=sample,
                prompt_hash=prompt_hash,
                prompt_text=model_input_text,
                generated_ids=generated_ids,
                generated_text=decode_generated_text(tokenizer, generated_ids),
                prompt_len=prompt_len,
                total_runtime_s=token_ready_s - sample_start_s,
                decode_forward_latencies_s=decode_forward_latencies_s,
                gate_pair_rows=aggregator.gate_pair_count - gate_pair_before,
            )

        current_token = next_token
        for token_index in range(1, args.max_new_tokens):
            position = prompt_len + token_index - 1
            decode_kwargs: dict[str, Any] = {
                "input_ids": current_token.reshape(1, 1).to(input_device),
                "past_key_values": past_key_values,
                "use_cache": True,
            }
            if attention_mask is not None:
                decode_kwargs["attention_mask"] = torch_module.ones(
                    (1, position + 1),
                    dtype=torch_module.long,
                    device=input_device,
                )
            if supports_position_ids:
                decode_kwargs["position_ids"] = torch_module.tensor([[position]], dtype=torch_module.long, device=input_device)
            if supports_cache_position:
                decode_kwargs["cache_position"] = torch_module.arange(position, position + 1, device=input_device)

            recorder.begin_step(sample_id=sample.sample_id, token_index=token_index, phase="decode")
            decode_start_s = synced_perf_counter(torch_module, device)
            outputs = model(**decode_kwargs)
            past_key_values = getattr(outputs, "past_key_values", None)
            decode_end_s = synced_perf_counter(torch_module, device)
            next_token = sample_next_token(outputs.logits[:, -1, :], args, torch_module)
            next_token_id = int(next_token.item())
            next_token_text = tokenizer.decode([next_token_id], skip_special_tokens=False)
            capture = recorder.finish_step(
                generated_token_id=next_token_id,
                generated_token_text=next_token_text,
            )
            process_capture(
                capture=capture,
                aggregator=aggregator,
                raw_writer=raw_writer,
            )
            generated_ids.append(next_token_id)
            decode_forward_latencies_s.append(decode_end_s - decode_start_s)
            current_token = next_token
            if args.stop_on_eos and tokenizer.eos_token_id is not None and next_token_id == int(tokenizer.eos_token_id):
                break

    generated_text = decode_generated_text(tokenizer, generated_ids)
    generated_writer.write(
        build_generated_sample_row(
            sample=sample,
            prompt_hash=prompt_hash,
            prompt_text=model_input_text,
            generated_ids=generated_ids,
            generated_text=generated_text,
        )
    )
    total_end_s = synced_perf_counter(torch_module, device)
    return build_sample_summary(
        sample=sample,
        prompt_hash=prompt_hash,
        prompt_text=model_input_text,
        generated_ids=generated_ids,
        generated_text=generated_text,
        prompt_len=prompt_len,
        total_runtime_s=total_end_s - sample_start_s,
        decode_forward_latencies_s=decode_forward_latencies_s,
        gate_pair_rows=aggregator.gate_pair_count - gate_pair_before,
    )


def process_capture(
    *,
    capture: StepCapture,
    aggregator: PrefetchAggregator,
    raw_writer: RawRecordWriter,
) -> None:
    for (source_layer, target_layer), pred_experts in sorted(capture.pred_experts.items()):
        true_experts = capture.true_experts.get(target_layer)
        if true_experts is None:
            continue
        ahead = target_layer - source_layer
        metrics = compute_prediction_metrics(
            true_experts=true_experts,
            pred_experts=pred_experts,
            top_k=aggregator.pred_top_k,
        )
        aggregator.add_prediction(
            source_layer=source_layer,
            target_layer=target_layer,
            ahead=ahead,
            row=metrics,
        )
        raw_writer.write(
            {
                "record_type": "gate_input_ahead_prefetch",
                "sample_id": capture.sample_id,
                "token_index": capture.token_index,
                "phase": capture.phase,
                "generated_token_id": capture.generated_token_id,
                "generated_token_text": capture.generated_token_text,
                "source_layer": source_layer,
                "target_layer": target_layer,
                "ahead": ahead,
                "capture_point": "gate_input",
                "prediction": {
                    "pred_experts": pred_experts,
                    "true_experts": true_experts,
                    "metrics": metrics,
                },
            }
        )


class GateInputPrefetchRecorder:
    def __init__(
        self,
        *,
        gate_modules: dict[int, Any],
        target_layers: list[int],
        gate_layer_ids: list[int],
        ahead_offsets: list[int],
        model_top_k: int,
        analysis_top_k: int,
        routed_experts: int | None,
        torch_module,
    ) -> None:
        self.gate_modules = dict(gate_modules)
        self.target_layers = sorted(set(target_layers))
        self.gate_layer_ids = sorted(set(gate_layer_ids))
        self.ahead_offsets = list(ahead_offsets)
        self.model_top_k = int(model_top_k)
        self.analysis_top_k = int(analysis_top_k)
        self.routed_experts = routed_experts
        self.torch = torch_module
        self.handles = []
        self.active = False
        self.sample_id = 0
        self.token_index = 0
        self.phase = "decode"
        self.generated_token_id = 0
        self.generated_token_text = ""
        self.prediction_eval_depth = 0
        self.true_experts: dict[int, list[dict]] = {}
        self.pred_experts: dict[tuple[int, int], list[dict]] = {}

    def register(self) -> None:
        for layer_id in self.gate_layer_ids:
            gate = self.gate_modules[layer_id]
            self.handles.append(gate.register_forward_pre_hook(self._make_gate_input_hook(layer_id)))
            if layer_id in self.target_layers:
                self.handles.append(gate.register_forward_hook(self._make_gate_output_hook(layer_id)))

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def begin_step(self, *, sample_id: int, token_index: int, phase: str) -> None:
        self.active = True
        self.sample_id = int(sample_id)
        self.token_index = int(token_index)
        self.phase = str(phase)
        self.generated_token_id = -1
        self.generated_token_text = ""
        self.true_experts = {}
        self.pred_experts = {}

    def finish_step(self, *, generated_token_id: int, generated_token_text: str) -> StepCapture:
        if not self.active:
            raise RuntimeError("Recorder is not active.")
        self.generated_token_id = int(generated_token_id)
        self.generated_token_text = str(generated_token_text)
        missing = [layer_id for layer_id in self.target_layers if layer_id not in self.true_experts]
        if missing:
            raise RuntimeError(
                f"Missing true route records for layers: {', '.join(str(v) for v in missing[:10])}"
            )
        capture = StepCapture(
            sample_id=self.sample_id,
            token_index=self.token_index,
            phase=self.phase,
            generated_token_id=self.generated_token_id,
            generated_token_text=self.generated_token_text,
            true_experts={k: list(v) for k, v in self.true_experts.items()},
            pred_experts={k: list(v) for k, v in self.pred_experts.items()},
        )
        self.active = False
        return capture

    def _make_gate_input_hook(self, layer_id: int):
        def hook(_module, inputs):
            if not self.active or self.prediction_eval_depth:
                return
            hidden = normalize_hidden_slice(first_tensor(inputs, self.torch), self.torch)
            self._predict_from_hidden(source_layer=layer_id, hidden=hidden)

        return hook

    def _predict_from_hidden(self, *, source_layer: int, hidden) -> None:
        for ahead in self.ahead_offsets:
            target_layer = source_layer + int(ahead)
            if target_layer not in self.target_layers:
                continue
            gate = self.gate_modules.get(target_layer)
            if gate is None:
                continue
            with self._prediction_guard():
                pred = evaluate_gate_topk(
                    gate=gate,
                    hidden=hidden,
                    top_k=self.analysis_top_k,
                    routed_experts=self.routed_experts,
                    torch_module=self.torch,
                    layer_id=target_layer,
                )
            self.pred_experts[(source_layer, target_layer)] = pred

    def _make_gate_output_hook(self, layer_id: int):
        def hook(_module, _inputs, output):
            if not self.active or self.prediction_eval_depth:
                return
            experts = evaluate_gate_output(
                gate_output=output,
                top_k=self.model_top_k,
                routed_experts=self.routed_experts,
                torch_module=self.torch,
                layer_id=layer_id,
            )
            self.true_experts[layer_id] = experts

        return hook

    def _prediction_guard(self):
        class Guard:
            def __init__(self, recorder: "GateInputPrefetchRecorder") -> None:
                self.recorder = recorder

            def __enter__(self):
                self.recorder.prediction_eval_depth += 1
                return self

            def __exit__(self, exc_type, exc, tb):
                self.recorder.prediction_eval_depth -= 1
                return False

        return Guard(self)


def run_prompts_loader(path: Path, *, encoding: str, dataset_format: str, dataset_text_key: str, start_index: int, stride: int) -> Iterable[PromptSample]:
    suffixes = [suffix.lower() for suffix in path.suffixes]
    fmt = dataset_format
    if fmt == "auto":
        if ".jsonl" in suffixes or path.suffix.lower() == ".json":
            fmt = "jsonl" if ".jsonl" in suffixes else "json"
        else:
            fmt = "txt"

    if path.is_dir():
        files = sorted(
            [child for child in path.rglob("*") if child.is_file() and child.suffix.lower() in {".jsonl", ".json", ".txt", ".gz"}],
            key=lambda p: str(p),
        )
        source_index = 0
        sample_id = 0
        for child in files:
            child_fmt = dataset_format if dataset_format != "auto" else infer_dataset_format(child)
            record_count = count_file_records(child, encoding=encoding, dataset_format=child_fmt)
            for item in iter_samples_from_file(
                child,
                encoding=encoding,
                dataset_format=child_fmt,
                dataset_text_key=dataset_text_key,
                start_index=start_index,
                stride=stride,
                source_index_base=source_index,
                sample_id_base=sample_id,
            ):
                yield item
            source_index += record_count
            sample_id += record_count
        return

    yield from iter_samples_from_file(
        path,
        encoding=encoding,
        dataset_format=fmt,
        dataset_text_key=dataset_text_key,
        start_index=start_index,
        stride=stride,
        source_index_base=0,
        sample_id_base=0,
    )


def iter_prompt_samples(args: argparse.Namespace) -> Iterable[PromptSample]:
    if args.dataset_path:
        yield from run_prompts_loader(
            Path(args.dataset_path),
            encoding=args.dataset_encoding,
            dataset_format=args.dataset_format,
            dataset_text_key=args.dataset_text_key,
            start_index=args.dataset_start_index,
            stride=args.dataset_stride,
        )
        return

    if args.prompt_file:
        text = Path(args.prompt_file).read_text(encoding=args.prompt_file_encoding)
        text = normalize_text(text)
        canonical = json.dumps({"kind": "text", "text": text}, ensure_ascii=False, sort_keys=True)
        yield PromptSample(
            sample_id=0,
            source_index=0,
            source_path=str(Path(args.prompt_file).resolve()),
            kind="text",
            text=text,
            canonical_payload=canonical,
            sample_hash=sha256_text(canonical),
            source_key=Path(args.prompt_file).name,
        )
        return

    text = normalize_text(args.prompt)
    canonical = json.dumps({"kind": "text", "text": text}, ensure_ascii=False, sort_keys=True)
    yield PromptSample(
        sample_id=0,
        source_index=0,
        source_path="<prompt>",
        kind="text",
        text=text,
        canonical_payload=canonical,
        sample_hash=sha256_text(canonical),
        source_key="prompt",
    )


def count_prompt_samples(args: argparse.Namespace) -> int:
    count = 0
    for _ in iter_prompt_samples(args):
        count += 1
    return count


def infer_dataset_format(path: Path) -> str:
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if ".jsonl" in suffixes:
        return "jsonl"
    if path.suffix.lower() == ".json":
        return "json"
    return "txt"


def count_file_records(path: Path, *, encoding: str, dataset_format: str) -> int:
    count = 0
    for _ in iter_samples_from_file(
        path,
        encoding=encoding,
        dataset_format=dataset_format,
        dataset_text_key="auto",
        start_index=0,
        stride=1,
        source_index_base=0,
        sample_id_base=0,
        count_only=True,
    ):
        count += 1
    return count


def iter_samples_from_file(
    path: Path,
    *,
    encoding: str,
    dataset_format: str,
    dataset_text_key: str,
    start_index: int,
    stride: int,
    source_index_base: int,
    sample_id_base: int,
    count_only: bool = False,
) -> Iterable[PromptSample]:
    global_index = source_index_base
    emitted_index = 0
    if dataset_format == "json":
        raw = path.read_text(encoding=encoding)
        payload = json.loads(raw)
        if isinstance(payload, dict) and "data" in payload and isinstance(payload["data"], list):
            iterable = payload["data"]
        elif isinstance(payload, list):
            iterable = payload
        else:
            iterable = [payload]
        for obj in iterable:
            maybe = normalize_prompt_record(
                obj,
                dataset_text_key=dataset_text_key,
                source_path=str(path.resolve()),
                source_index=global_index,
                sample_id=sample_id_base + emitted_index,
            )
            if maybe is not None:
                if global_index >= start_index and (global_index - start_index) % stride == 0:
                    emitted_index += 1
                    yield maybe
            global_index += 1
        return

    with open_text(path, encoding=encoding) as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if dataset_format == "txt":
                if global_index >= start_index and (global_index - start_index) % stride == 0:
                    text = normalize_text(line)
                    canonical = json.dumps({"kind": "text", "text": text}, ensure_ascii=False, sort_keys=True)
                    yield PromptSample(
                        sample_id=sample_id_base + emitted_index,
                        source_index=global_index,
                        source_path=str(path.resolve()),
                        kind="text",
                        text=text,
                        canonical_payload=canonical,
                        sample_hash=sha256_text(canonical),
                        source_key=f"{path.name}:{global_index}",
                    )
                    emitted_index += 1
                global_index += 1
                continue

            obj = json.loads(line)
            maybe = normalize_prompt_record(
                obj,
                dataset_text_key=dataset_text_key,
                source_path=str(path.resolve()),
                source_index=global_index,
                sample_id=sample_id_base + emitted_index,
            )
            if maybe is not None:
                if global_index >= start_index and (global_index - start_index) % stride == 0:
                    emitted_index += 1
                    yield maybe
            global_index += 1


def normalize_prompt_record(
    obj: Any,
    *,
    dataset_text_key: str,
    source_path: str,
    source_index: int,
    sample_id: int,
) -> PromptSample | None:
    if isinstance(obj, str):
        text = normalize_text(obj)
        canonical = json.dumps({"kind": "text", "text": text}, ensure_ascii=False, sort_keys=True)
        return PromptSample(
            sample_id=sample_id,
            source_index=source_index,
            source_path=source_path,
            kind="text",
            text=text,
            canonical_payload=canonical,
            sample_hash=sha256_text(canonical),
        )

    if not isinstance(obj, dict):
        return None

    if dataset_text_key != "auto" and dataset_text_key in obj and isinstance(obj[dataset_text_key], str):
        text = normalize_text(obj[dataset_text_key])
        canonical = json.dumps({"kind": "text", "text": text}, ensure_ascii=False, sort_keys=True)
        return PromptSample(
            sample_id=sample_id,
            source_index=source_index,
            source_path=source_path,
            kind="text",
            text=text,
            canonical_payload=canonical,
            sample_hash=sha256_text(canonical),
            source_key=dataset_text_key,
        )

    for key in ("messages", "conversations", "data"):
        value = obj.get(key)
        if isinstance(value, list) and value:
            messages = normalize_chat_messages(value)
            if not messages:
                continue
            messages = truncate_messages_to_last_user(messages)
            canonical = json.dumps({"kind": "messages", "messages": messages}, ensure_ascii=False, sort_keys=True)
            return PromptSample(
                sample_id=sample_id,
                source_index=source_index,
                source_path=source_path,
                kind="messages",
                messages=messages,
                canonical_payload=canonical,
                sample_hash=sha256_text(canonical),
                source_key=key,
            )

    for key in TEXT_KEY_CANDIDATES:
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            text = normalize_text(value)
            canonical = json.dumps({"kind": "text", "text": text}, ensure_ascii=False, sort_keys=True)
            return PromptSample(
                sample_id=sample_id,
                source_index=source_index,
                source_path=source_path,
                kind="text",
                text=text,
                canonical_payload=canonical,
                sample_hash=sha256_text(canonical),
                source_key=key,
            )

    return None


def normalize_chat_messages(value: list[Any]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for item in value:
        if isinstance(item, str):
            item = {"role": "user", "content": item}
        if not isinstance(item, dict):
            continue
        role = normalize_role(
            item.get("role")
            or item.get("from")
            or item.get("speaker")
            or item.get("type")
        )
        content = (
            item.get("content")
            or item.get("value")
            or item.get("text")
            or item.get("message")
            or item.get("utterance")
            or ""
        )
        if not isinstance(content, str):
            content = str(content)
        content = normalize_text(content)
        if not content:
            continue
        messages.append({"role": role, "content": content})
    return messages


def open_text(path: Path, *, encoding: str):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding=encoding)
    return path.open("r", encoding=encoding)


def truncate_messages_to_last_user(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    last_user = None
    for idx, message in enumerate(messages):
        if message.get("role") == "user":
            last_user = idx
    if last_user is None:
        return messages
    return messages[: last_user + 1]


def normalize_role(role: Any) -> str:
    value = str(role or "").strip().lower()
    mapping = {
        "human": "user",
        "user": "user",
        "prompt": "user",
        "instruction": "user",
        "input": "user",
        "assistant": "assistant",
        "gpt": "assistant",
        "bot": "assistant",
        "output": "assistant",
        "system": "system",
    }
    return mapping.get(value, value or "user")


def normalize_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def build_model_input_text_for_sample(tokenizer, sample: PromptSample, *, use_chat_template: bool) -> tuple[str, str]:
    if sample.kind == "messages" and sample.messages:
        if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
            try:
                prompt = tokenizer.apply_chat_template(
                    sample.messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return prompt, sha256_text(prompt)
            except Exception:
                pass
        prompt = render_messages_plain(sample.messages)
        return prompt, sha256_text(prompt)

    text = sample.text or ""
    prompt = build_model_input_text(tokenizer, text, use_chat_template=use_chat_template)
    return prompt, sha256_text(prompt)


def render_messages_plain(messages: list[dict[str, str]]) -> str:
    parts = []
    for message in messages:
        parts.append(f"{message.get('role', 'user')}: {message.get('content', '')}")
    return "\n".join(parts)


def decode_generated_text(tokenizer, generated_ids: list[int]) -> str:
    if not generated_ids:
        return ""
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def format_layer_spec(layer_ids: Iterable[int]) -> str:
    values = sorted({int(v) for v in layer_ids})
    if not values:
        return ""
    ranges = []
    start = prev = values[0]
    for value in values[1:]:
        if value == prev + 1:
            prev = value
            continue
        ranges.append((start, prev))
        start = prev = value
    ranges.append((start, prev))
    return ",".join(f"{a}-{b}" if a != b else f"{a}" for a, b in ranges)


def parse_int_list(value: str, *, allow_zero: bool) -> list[int]:
    result = []
    for part in str(value).split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            left, right = item.split("-", 1)
            start = int(left.strip())
            end = int(right.strip())
            step = 1 if end >= start else -1
            for v in range(start, end + step, step):
                if not allow_zero and v == 0:
                    raise ValueError("Zero is not allowed in this list.")
                result.append(v)
        else:
            v = int(item)
            if not allow_zero and v == 0:
                raise ValueError("Zero is not allowed in this list.")
            result.append(v)
    return sorted(dict.fromkeys(result))


def resolve_layer_modules(model) -> dict[int, Any]:
    container = None
    for path in LAYER_PATH_CANDIDATES:
        obj = get_attr_path(model, path)
        if obj is None:
            continue
        try:
            layers = list(obj)
        except TypeError:
            continue
        if layers and all(hasattr(layer, "forward") for layer in layers):
            container = layers
            break
    if container is None:
        raise RuntimeError("Could not resolve transformer layer modules.")
    return {idx: module for idx, module in enumerate(container)}


def discover_gate_modules(model, layer_modules: dict[int, Any], *, family: str, config) -> dict[int, Any]:
    gates: dict[int, Any] = {}
    first_dense = infer_first_moe_layer(config, family)
    for layer_id, layer in layer_modules.items():
        if layer_id < first_dense:
            continue
        gate = discover_gate_module(model, layer_id, layer, family=family)
        if gate is not None:
            annotate_gate_routing_attrs(gate, config=config, family=family)
            gates[layer_id] = gate
    return gates


def annotate_gate_routing_attrs(gate, *, config, family: str) -> None:
    """Attach routing metadata used by evaluate_gate_topk_from_weight."""
    scoring = getattr(gate, "scoring_func", None) or getattr(config, "scoring_func", None)
    if scoring is None and family == "deepseek_v4_flash":
        scoring = "sqrtsoftplus"
    if scoring is not None and not hasattr(gate, "scoring_func"):
        gate.scoring_func = str(scoring)

    topk_method = getattr(gate, "topk_method", None) or getattr(config, "topk_method", None)
    if topk_method is None and family == "deepseek_v4_flash":
        topk_method = "noaux_tc"
    if topk_method is not None and not hasattr(gate, "topk_method"):
        gate.topk_method = str(topk_method)

    if not hasattr(gate, "norm_topk_prob"):
        gate.norm_topk_prob = bool(getattr(config, "norm_topk_prob", False))
    if not hasattr(gate, "top_k"):
        top_k = getattr(gate, "top_k", None) or getattr(config, "num_experts_per_tok", None)
        if top_k is not None:
            gate.top_k = int(top_k)


def discover_gate_module(model, layer_id: int, layer_module, *, family: str) -> Any | None:
    suffixes = MODEL_FAMILY_GATE_SUFFIXES.get(family, MODEL_FAMILY_GATE_SUFFIXES["generic_moe"])
    for suffix in suffixes:
        candidate = get_attr_path(layer_module, tuple(suffix.split(".")))
        if candidate is not None and hasattr(candidate, "forward"):
            return candidate
    candidates = []
    layer_suffixes = tuple(f"layers.{layer_id}.{suffix}" for suffix in suffixes)
    for name, module in model.named_modules():
        if any(name.endswith(suffix) for suffix in layer_suffixes):
            candidates.append((name, module))
    if len(candidates) == 1:
        return candidates[0][1]
    if candidates:
        candidates.sort(key=lambda item: len(item[0]))
        return candidates[0][1]
    return None


def infer_first_moe_layer(config, family: str) -> int:
    if family in {"deepseek_v2_lite", "deepseek_v2"}:
        return max(0, infer_int_attr(config, ("first_k_dense_replace",)))
    return 0


def patch_qwen_router_aux_loss_if_needed(args: argparse.Namespace) -> bool:
    if not getattr(args, "disable_qwen_router_aux_loss", False):
        return False

    modeling_modules = []
    for module_path in (
        "transformers.models.qwen3_moe.modeling_qwen3_moe",
        "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
    ):
        try:
            modeling_modules.append(__import__(module_path, fromlist=["load_balancing_loss_func"]))
        except Exception:
            continue
    if not modeling_modules:
        return False

    def like_zero(value):
        if hasattr(value, "new_zeros"):
            return value.new_zeros(())
        if isinstance(value, (list, tuple)):
            for item in value:
                zero = like_zero(item)
                if zero is not None:
                    return zero
        return None

    def _zero_qwen_router_aux_loss(*fn_args, **fn_kwargs):
        gate_logits = fn_kwargs.get("gate_logits")
        if gate_logits is None and fn_args:
            gate_logits = fn_args[0]
        zero = like_zero(gate_logits)
        if zero is not None:
            return zero
        return 0.0

    patched = False
    for qwen_moe_modeling in modeling_modules:
        current = getattr(qwen_moe_modeling, "load_balancing_loss_func", None)
        if current is None:
            continue
        if getattr(current, "__name__", "") == "_zero_qwen_router_aux_loss":
            patched = True
            continue
        qwen_moe_modeling.load_balancing_loss_func = _zero_qwen_router_aux_loss
        patched = True
    return patched


def infer_model_family(explicit: str, config, model_path: str) -> str:
    if explicit != "auto":
        return explicit
    text = f"{getattr(config, 'model_type', '')} {model_path}".lower()
    if "deepseek" in text:
        if "v4" in text or "deepseek_v4" in text:
            return "deepseek_v4_flash"
        if "lite" in text:
            return "deepseek_v2_lite"
        return "deepseek_v2"
    if "mixtral" in text:
        if "8x22" in text or "8-x-22" in text:
            return "mixtral_8x22b_instruct_v0_1"
        return "mixtral_8x7b_instruct_v0_1"
    if "qwen" in text:
        if "30b" in text and "a3b" in text:
            return "qwen3_30b_a3b"
        return "qwen3_6_35b_a3b"
    return "generic_moe"


def infer_int_attr(config, names: tuple[str, ...]) -> int:
    if config is None:
        return 0
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            try:
                return int(value)
            except Exception:
                continue
    return 0


def module_device(module):
    for tensor in module.parameters(recurse=True):
        if tensor.device.type != "meta":
            return tensor.device
    for tensor in module.buffers(recurse=True):
        if tensor.device.type != "meta":
            return tensor.device
    # Accelerate offload keeps weights on meta; use hook execution device.
    hook = getattr(module, "_hf_hook", None)
    exec_device = getattr(hook, "execution_device", None) if hook is not None else None
    if exec_device is not None:
        import torch

        return torch.device(exec_device)
    return None


def normalize_hidden_slice(value, torch_module):
    tensor = first_tensor(value, torch_module)
    if tensor is None:
        raise RuntimeError("Hook input did not contain a tensor.")
    return select_last_token_hidden(tensor.detach())


def select_last_token_hidden(hidden):
    if hidden.ndim == 1:
        return hidden.view(1, 1, -1)
    if hidden.ndim == 2:
        return hidden[-1:, :].unsqueeze(0)
    if hidden.ndim >= 3:
        return hidden[:, -1:, :]
    raise RuntimeError(f"Unexpected hidden ndim={hidden.ndim}.")


def select_last_token_rows(tensor):
    if tensor.ndim == 0:
        raise RuntimeError("Tensor was scalar; expected token-shaped gate output.")
    if tensor.ndim == 1:
        return tensor.view(1, -1)
    if tensor.ndim == 2:
        return tensor[-1:, :]
    last_dim = int(tensor.shape[-1])
    return tensor.reshape(-1, last_dim)[-1:, :]


def ensure_hidden_on_module_device(hidden, module, torch_module):
    device = module_device(module)
    if device is None:
        return hidden
    if hidden.device == device:
        return hidden
    return hidden.to(device)


_GATE_WEIGHT_CACHE: dict[int, object] = {}


def resolve_gate_weight_tensor(gate, torch_module):
    """Materialize gate.weight even under Accelerate meta/CPU offload; cache on CPU."""
    cache_key = id(gate)
    cached = _GATE_WEIGHT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    weight = getattr(gate, "weight", None)
    if weight is None:
        return None

    tensor = None
    if getattr(weight, "device", None) is not None and weight.device.type != "meta":
        tensor = weight.detach()
    else:
        hook = getattr(gate, "_hf_hook", None)
        weights_map = getattr(hook, "weights_map", None) if hook is not None else None
        if weights_map is not None:
            for key in ("weight",):
                try:
                    tensor = weights_map[key]
                    break
                except Exception:
                    continue
    if tensor is None:
        return None
    out = tensor.detach().float().contiguous().cpu()
    _GATE_WEIGHT_CACHE[cache_key] = out
    return out


def apply_gate_score_fn(logits, scoring_func: str, torch_module):
    import torch.nn.functional as F

    name = str(scoring_func or "softmax").lower()
    if name == "softmax":
        return torch_module.softmax(logits, dim=-1, dtype=torch_module.float32)
    if name == "sigmoid":
        return torch_module.sigmoid(logits)
    if name in {"sqrtsoftplus", "sqrt_softplus", "softplus_sqrt"}:
        return F.softplus(logits).sqrt()
    raise RuntimeError(f"Unsupported scoring_func={scoring_func}.")


def resolve_gate_correction_bias(gate, *, num_experts: int, device, torch_module):
    for attr in ("e_score_correction_bias", "bias"):
        bias = getattr(gate, attr, None)
        if bias is None:
            continue
        if getattr(bias, "device", None) is not None and bias.device.type == "meta":
            hook = getattr(gate, "_hf_hook", None)
            weights_map = getattr(hook, "weights_map", None) if hook is not None else None
            if weights_map is not None:
                try:
                    bias = weights_map[attr]
                except Exception:
                    bias = None
        if bias is None:
            continue
        tensor = bias.detach().to(device=device, dtype=torch_module.float32).reshape(-1)
        if int(tensor.numel()) != int(num_experts):
            raise RuntimeError(
                f"Gate bias width mismatch: expected {num_experts}, got {int(tensor.numel())}."
            )
        return tensor
    return None


def evaluate_gate_topk_from_weight(
    *,
    gate,
    weight,
    hidden,
    top_k: int,
    routed_experts: int | None,
    torch_module,
    layer_id: int,
) -> list[dict]:
    import torch.nn.functional as F

    rows = select_last_token_hidden(hidden.detach()).reshape(-1, hidden.shape[-1]).float()
    # Run matmul on the hidden's device when CUDA; otherwise CPU.
    device = rows.device
    weight_dev = weight.to(device=device, dtype=torch_module.float32)
    rows = rows.to(device=device, dtype=torch_module.float32)
    logits = F.linear(rows, weight_dev, None)
    if routed_experts is not None and int(logits.shape[-1]) != int(routed_experts):
        raise RuntimeError(
            f"Expected routed_experts={routed_experts} at layer {layer_id}, got {int(logits.shape[-1])}."
        )

    scoring_func = getattr(gate, "scoring_func", "softmax")
    scores = apply_gate_score_fn(logits, scoring_func, torch_module)

    topk_method = getattr(gate, "topk_method", None)
    model_top_k = int(getattr(gate, "top_k", top_k) or top_k)
    actual_k = min(int(top_k), int(scores.shape[-1]), model_top_k)
    select_scores = scores
    if topk_method == "noaux_tc":
        bias = resolve_gate_correction_bias(
            gate, num_experts=int(scores.shape[-1]), device=device, torch_module=torch_module
        )
        if bias is not None:
            select_scores = scores + bias

    if topk_method in {None, "greedy", "gready", "noaux_tc"}:
        _, topk_idx = torch_module.topk(select_scores, k=actual_k, dim=-1, sorted=True)
        topk_weight = scores.gather(-1, topk_idx)
    elif topk_method == "group_limited_greedy":
        n_group = int(getattr(gate, "n_group"))
        topk_group = int(getattr(gate, "topk_group"))
        bsz_seq = int(select_scores.shape[0])
        group_scores = select_scores.view(bsz_seq, n_group, -1).max(dim=-1).values
        group_idx = torch_module.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
        group_mask = torch_module.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(bsz_seq, n_group, int(select_scores.shape[-1]) // n_group)
            .reshape(bsz_seq, -1)
        )
        tmp_scores = select_scores.masked_fill(~score_mask.bool(), 0.0)
        _, topk_idx = torch_module.topk(tmp_scores, k=actual_k, dim=-1, sorted=True)
        topk_weight = scores.gather(-1, topk_idx)
    else:
        raise RuntimeError(f"Unsupported topk_method={topk_method} at layer {layer_id}.")

    if actual_k > 1 and (
        bool(getattr(gate, "norm_topk_prob", False)) or str(scoring_func).lower() != "softmax"
    ):
        denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
        topk_weight = topk_weight / denominator

    # Analysis uses probability mass / relative scores; do not apply routed_scaling_factor
    # (it is an execution-time scale for expert outputs, not a ranking signal).
    expert_ids = topk_idx[0].detach().cpu().tolist()
    route_scores = topk_weight[0].detach().cpu().tolist()
    return [
        {"expert_id": int(expert_ids[i]), "route_score": float(route_scores[i])}
        for i in range(len(expert_ids))
    ]


def evaluate_gate_topk(*, gate, hidden, top_k: int, routed_experts: int | None, torch_module, layer_id: int) -> list[dict]:
    weight = resolve_gate_weight_tensor(gate, torch_module)
    if weight is not None:
        return evaluate_gate_topk_from_weight(
            gate=gate,
            weight=weight,
            hidden=hidden,
            top_k=top_k,
            routed_experts=routed_experts,
            torch_module=torch_module,
            layer_id=layer_id,
        )

    hidden = ensure_hidden_on_module_device(hidden, gate, torch_module)
    if hidden.is_cuda:
        torch_module.cuda.synchronize(hidden.device)
    with torch_module.no_grad():
        output = gate(hidden)
    if hidden.is_cuda:
        torch_module.cuda.synchronize(hidden.device)
    return extract_gate_topk(
        gate_output=output,
        top_k=top_k,
        routed_experts=routed_experts,
        torch_module=torch_module,
        layer_id=layer_id,
    )


def evaluate_gate_output(*, gate_output, top_k: int, routed_experts: int | None, torch_module, layer_id: int) -> list[dict]:
    return extract_gate_topk(
        gate_output=gate_output,
        top_k=top_k,
        routed_experts=routed_experts,
        torch_module=torch_module,
        layer_id=layer_id,
    )


def extract_router_logits_candidate(gate_output, torch_module):
    if torch_module.is_tensor(gate_output):
        return gate_output if gate_output.is_floating_point() else None
    if isinstance(gate_output, dict):
        candidate = gate_output.get("router_logits")
        if torch_module.is_tensor(candidate) and candidate.is_floating_point():
            return candidate
    if isinstance(gate_output, (tuple, list)) and gate_output:
        candidate = gate_output[0]
        if torch_module.is_tensor(candidate) and candidate.is_floating_point():
            return candidate
    return None


def extract_selected_experts_from_router_tuple(gate_output, torch_module, *, top_k: int, layer_id: int):
    """Handle DeepSeek-V4 style gate returns: (logits, weights, indices)."""
    if not isinstance(gate_output, (tuple, list)) or len(gate_output) < 2:
        return None
    weights = None
    indices = None
    if len(gate_output) >= 3:
        maybe_w, maybe_i = gate_output[1], gate_output[2]
        if (
            torch_module.is_tensor(maybe_w)
            and maybe_w.is_floating_point()
            and torch_module.is_tensor(maybe_i)
            and not maybe_i.is_floating_point()
        ):
            weights, indices = maybe_w, maybe_i
    if weights is None or indices is None:
        maybe_i, maybe_w = gate_output[0], gate_output[1]
        if (
            torch_module.is_tensor(maybe_i)
            and not maybe_i.is_floating_point()
            and torch_module.is_tensor(maybe_w)
            and maybe_w.is_floating_point()
        ):
            indices, weights = maybe_i, maybe_w
    if weights is None or indices is None:
        return None
    idx, weight = prepare_gate_topk_tensors(
        layer_id=layer_id,
        topk_idx=indices,
        topk_weight=weights,
        top_k=top_k,
    )
    actual_k = min(int(top_k), int(idx.shape[-1]))
    order = torch_module.argsort(weight[0], descending=True)
    keep = order[:actual_k]
    expert_ids = idx[0, keep].detach().cpu().tolist()
    route_scores = weight[0, keep].detach().cpu().tolist()
    return [
        {"expert_id": int(expert_ids[i]), "route_score": float(route_scores[i])}
        for i in range(len(expert_ids))
    ]


def extract_gate_topk(*, gate_output, top_k: int, routed_experts: int | None, torch_module, layer_id: int) -> list[dict]:
    selected = extract_selected_experts_from_router_tuple(
        gate_output, torch_module, top_k=top_k, layer_id=layer_id
    )
    if selected is not None:
        return selected

    raw_logits = extract_router_logits_candidate(gate_output, torch_module)
    if raw_logits is not None:
        logits = select_last_token_rows(raw_logits.detach().float())
        if routed_experts is not None and int(logits.shape[-1]) != int(routed_experts):
            raise RuntimeError(
                f"Expected routed_experts={routed_experts} at layer {layer_id}, got {int(logits.shape[-1])}."
            )
        actual_k = min(int(top_k), int(logits.shape[-1]))
        probs = torch_module.softmax(logits, dim=-1)
        scores, experts = torch_module.topk(probs, k=actual_k, dim=-1)
        expert_ids = experts[0].detach().cpu().tolist()
        route_scores = scores[0].detach().cpu().tolist()
        return [
            {"expert_id": int(expert_ids[i]), "route_score": float(route_scores[i])}
            for i in range(len(expert_ids))
        ]

    gate_value = first_tensor_or_gate_tuple(gate_output, torch_module)
    if isinstance(gate_value, tuple):
        topk_idx, topk_weight = gate_value
        idx, weight = prepare_gate_topk_tensors(
            layer_id=layer_id,
            topk_idx=topk_idx,
            topk_weight=topk_weight,
            top_k=top_k,
        )
        actual_k = min(int(top_k), int(idx.shape[-1]))
        order = torch_module.argsort(weight[0], descending=True)
        keep = order[:actual_k]
        expert_ids = idx[0, keep].detach().cpu().tolist()
        route_scores = weight[0, keep].detach().cpu().tolist()
        return [
            {"expert_id": int(expert_ids[i]), "route_score": float(route_scores[i])}
            for i in range(len(expert_ids))
        ]

    if gate_value is None:
        raise RuntimeError(f"Router output for layer {layer_id} did not contain a tensor.")
    if not gate_value.is_floating_point():
        raise RuntimeError(f"Router output for layer {layer_id} was not a floating gate tensor.")
    logits = select_last_token_rows(gate_value.detach().float())
    if routed_experts is not None and int(logits.shape[-1]) != int(routed_experts):
        raise RuntimeError(
            f"Expected routed_experts={routed_experts} at layer {layer_id}, got {int(logits.shape[-1])}."
        )
    actual_k = min(int(top_k), int(logits.shape[-1]))
    probs = torch_module.softmax(logits, dim=-1)
    scores, experts = torch_module.topk(probs, k=actual_k, dim=-1)
    expert_ids = experts[0].detach().cpu().tolist()
    route_scores = scores[0].detach().cpu().tolist()
    return [
        {"expert_id": int(expert_ids[i]), "route_score": float(route_scores[i])}
        for i in range(len(expert_ids))
    ]


def prepare_gate_topk_tensors(*, layer_id: int, topk_idx, topk_weight, top_k: int):
    if topk_idx.ndim == 0 or topk_weight.ndim == 0:
        raise RuntimeError(f"Gate output for layer {layer_id} was scalar.")
    if int(topk_idx.shape[-1]) != int(topk_weight.shape[-1]):
        raise RuntimeError(
            f"Gate output shape mismatch at layer {layer_id}: {tuple(topk_idx.shape)} vs {tuple(topk_weight.shape)}"
        )
    gate_top_k = int(topk_idx.shape[-1])
    idx = select_last_token_rows(topk_idx.detach())
    weight = select_last_token_rows(topk_weight.detach().float())
    if int(idx.shape[-1]) != gate_top_k or int(weight.shape[-1]) != gate_top_k:
        raise RuntimeError(
            f"Unexpected top-k width at layer {layer_id}: {tuple(idx.shape)} vs {tuple(weight.shape)}"
        )
    return idx, weight


def compute_prediction_metrics(*, true_experts: list[dict], pred_experts: list[dict], top_k: int) -> dict[str, Any]:
    true_ids = [int(item["expert_id"]) for item in true_experts]
    pred_ids = [int(item["expert_id"]) for item in pred_experts]
    true_scores = {int(item["expert_id"]): float(item["route_score"]) for item in true_experts}
    overlap = set(true_ids) & set(pred_ids)
    union = set(true_ids) | set(pred_ids)
    metrics: dict[str, Any] = {}
    for pred_k in range(1, top_k + 1):
        metrics[f"recall_at_pred_top{pred_k}"] = overlap_count(true_ids, pred_ids[:pred_k]) / max(1, len(true_ids))
        metrics[f"weighted_recall_at_pred_top{pred_k}"] = weighted_recall(
            true_experts=true_experts,
            pred_experts=pred_experts[:pred_k],
        )
    metrics["weighted_recall"] = metrics[f"weighted_recall_at_pred_top{top_k}"]
    metrics["top1_hit"] = bool(true_ids) and true_ids[0] in pred_ids
    metrics["exact_at_topk"] = set(pred_ids) == set(true_ids)
    metrics["jaccard_at_topk"] = len(overlap) / max(1, len(union))
    metrics["true_top1_score"] = float(true_experts[0]["route_score"]) if true_experts else None
    metrics["true_score_entropy"] = entropy_from_true_experts(true_experts)
    return metrics


def overlap_count(true_ids: list[int], pred_ids: list[int]) -> float:
    return float(len(set(true_ids) & set(pred_ids)))


def weighted_recall(*, true_experts: list[dict], pred_experts: list[dict]) -> float:
    true_scores = {int(item["expert_id"]): float(item["route_score"]) for item in true_experts}
    pred_ids = {int(item["expert_id"]) for item in pred_experts}
    total = sum(true_scores.values())
    if total <= 0.0:
        return 0.0
    hit = sum(score for expert_id, score in true_scores.items() if expert_id in pred_ids)
    return hit / total


def entropy_from_true_experts(true_experts: list[dict]) -> float | None:
    scores = [float(item["route_score"]) for item in true_experts]
    total = sum(scores)
    if total <= 0.0:
        return None
    probs = [score / total for score in scores if score > 0.0]
    entropy = 0.0
    for prob in probs:
        entropy -= prob * math.log(prob + 1e-12)
    return entropy


def build_sample_summary(
    *,
    sample: PromptSample,
    prompt_hash: str,
    prompt_text: str,
    generated_ids: list[int],
    generated_text: str,
    prompt_len: int,
    total_runtime_s: float,
    decode_forward_latencies_s: list[float],
    gate_pair_rows: int,
) -> dict[str, Any]:
    avg_decode_ms = (sum(decode_forward_latencies_s) / max(1, len(decode_forward_latencies_s))) * 1000.0
    return {
        "sample_id": sample.sample_id,
        "source_index": sample.source_index,
        "source_path": sample.source_path,
        "source_key": sample.source_key,
        "sample_hash": sample.sample_hash,
        "prompt_hash": prompt_hash,
        "kind": sample.kind,
        "input_tokens": prompt_len,
        "generated_tokens": len(generated_ids),
        "total_runtime_s": total_runtime_s,
        "avg_decode_ms": avg_decode_ms,
        "gate_pair_rows": gate_pair_rows,
        "generated_text": generated_text,
        "prompt_preview": prompt_text[:120],
    }


def build_generated_sample_row(
    *,
    sample: PromptSample,
    prompt_hash: str,
    prompt_text: str,
    generated_ids: list[int],
    generated_text: str,
) -> dict[str, Any]:
    return {
        "sample_id": sample.sample_id,
        "source_index": sample.source_index,
        "source_path": sample.source_path,
        "source_key": sample.source_key,
        "sample_hash": sample.sample_hash,
        "prompt_hash": prompt_hash,
        "prompt_text": prompt_text,
        "generated_ids": generated_ids,
        "generated_text": generated_text,
    }


def write_outputs(
    *,
    args: argparse.Namespace,
    model,
    output_dir: Path,
    family: str,
    target_layers: list[int],
    all_layer_ids: list[int],
    gate_layer_ids: list[int],
    hidden_size: int,
    routed_experts: int | None,
    top_k: int,
    processed_samples: int,
    skipped_samples: int,
    total_runtime_s: float,
    aggregator: PrefetchAggregator,
) -> None:
    config = getattr(model, "config", None)
    metadata = {
        "schema_version": "gate_input_ahead_prefetch_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": "run_hidden_state_unified_suite.py",
        "model_name_or_path": args.model_path,
        "model_family": family,
        "model_type": getattr(config, "model_type", None),
        "dtype": args.dtype,
        "device": args.device,
        "quantization": args.quantization,
        "cpu_offload": bool(args.cpu_offload),
        "multi_gpu": bool(getattr(args, "multi_gpu", False)),
        "allow_cpu_spill": bool(getattr(args, "allow_cpu_spill", False)),
        "gpu_memory": args.gpu_memory,
        "cpu_memory": args.cpu_memory,
        "dataset_path": args.dataset_path,
        "dataset_format": args.dataset_format,
        "dataset_text_key": args.dataset_text_key,
        "dataset_start_index": args.dataset_start_index,
        "dataset_stride": args.dataset_stride,
        "max_samples": args.max_samples,
        "processed_samples": processed_samples,
        "skipped_samples": skipped_samples,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "target_layers": format_layer_spec(target_layers),
        "all_layers": format_layer_spec(all_layer_ids),
        "gate_layers": format_layer_spec(gate_layer_ids),
        "ahead_offsets": args.ahead_offsets,
        "analysis_top_k_max": args.analysis_top_k_max,
        "top_k": top_k,
        "routed_experts": routed_experts,
        "hidden_size": hidden_size,
        "experiment": "gate_input_ahead_prefetch",
        "capture_point": "gate_input",
        "prediction_rule": "TopK(gate_target(h_gate_source))",
        "disable_qwen_router_aux_loss": bool(args.disable_qwen_router_aux_loss),
        "no_chat_template": bool(args.no_chat_template),
        "save_records": bool(args.save_records),
        "records_compression": args.records_compression,
        "total_runtime_s": total_runtime_s,
        "gate_pair_rows": aggregator.gate_pair_count,
        "prompt_data_spec": "docs/ultrachat_hidden_state_data_usage_spec.md",
    }
    write_json(output_dir / "metadata.json", metadata)
    write_json(output_dir / "overall_summary.json", aggregator.overall_summary())
    write_csv(output_dir / "gate_pair_summary.csv", aggregator.gate_pair_rows())
    write_csv(output_dir / "ahead_summary.csv", aggregator.ahead_rows())
    write_csv(output_dir / "target_layer_ahead_summary.csv", aggregator.target_layer_ahead_rows())
    write_csv(output_dir / "source_layer_window_summary.csv", aggregator.source_layer_window_rows())
    write_csv(output_dir / "source_target_pair_summary.csv", aggregator.source_target_pair_rows())
    write_csv(output_dir / "sample_summary.csv", aggregator.sample_rows)


def write_plots(*, output_dir: Path, aggregator: PrefetchAggregator, top_k: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    ahead_rows = aggregator.ahead_rows()
    if ahead_rows:
        aheads = [int(row["ahead"]) for row in ahead_rows]
        recall = [float_or_nan(row.get(f"mean_recall_at_pred_top{top_k}")) for row in ahead_rows]
        weighted = [float_or_nan(row.get("mean_weighted_recall")) for row in ahead_rows]
        plot_line(
            x=aheads,
            ys=[recall, weighted],
            labels=[f"recall@top{top_k}", "weighted recall"],
            title="Gate prediction by ahead",
            xlabel="Ahead",
            ylabel="Score",
            path=figures_dir / "gate_recall_by_ahead.png",
        )
        recall_by_top_k = [
            [
                float_or_nan(row.get(f"mean_recall_at_pred_top{pred_k}"))
                for row in ahead_rows
            ]
            for pred_k in range(1, top_k + 1)
        ]
        plot_line(
            x=aheads,
            ys=recall_by_top_k,
            labels=[f"prefetch top-{pred_k}" for pred_k in range(1, top_k + 1)],
            title="Gate prefetch recall by ahead and prefetch top-k",
            xlabel="Ahead",
            ylabel="Recall",
            path=figures_dir / "gate_recall_top1_to_top6_by_ahead.png",
        )
        weighted_recall_by_top_k = [
            [
                float_or_nan(row.get(f"mean_weighted_recall_at_pred_top{pred_k}"))
                for row in ahead_rows
            ]
            for pred_k in range(1, top_k + 1)
        ]
        plot_line(
            x=aheads,
            ys=weighted_recall_by_top_k,
            labels=[f"prefetch top-{pred_k}" for pred_k in range(1, top_k + 1)],
            title="Gate weighted recall by ahead and prefetch top-k",
            xlabel="Ahead",
            ylabel="Weighted recall",
            path=figures_dir / "gate_weighted_recall_top1_to_top6_by_ahead.png",
        )
        plot_target_layer_recall_by_ahead(
            rows=aggregator.target_layer_ahead_rows(),
            top_k=top_k,
            path=figures_dir / "gate_recall_by_target_layer_ahead_topk.png",
        )

def plot_line(*, x: list[float], ys: list[list[float]], labels: list[str], title: str, xlabel: str, ylabel: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    for y, label in zip(ys, labels):
        ax.plot(x, y, marker="o", linewidth=2.0, label=label)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    if len(labels) > 1:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_target_layer_recall_by_ahead(*, rows: list[dict[str, Any]], top_k: int, path: Path) -> None:
    import matplotlib.pyplot as plt

    by_ahead: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        ahead = int(row["ahead"])
        target_layer = int(row["target_layer"])
        recall = float_or_nan(row.get(f"mean_recall_at_pred_top{top_k}"))
        by_ahead[ahead].append((target_layer, recall))

    if not by_ahead:
        return

    fig, ax = plt.subplots(figsize=(12, 7))
    for ahead in sorted(by_ahead.keys()):
        pairs = sorted(by_ahead[ahead], key=lambda item: item[0])
        x = [target_layer for target_layer, _ in pairs]
        y = [recall for _, recall in pairs]
        ax.plot(x, y, marker="o", linewidth=1.5, markersize=3.0, label=f"ahead={ahead}")

    ax.set_title(f"Gate recall@top{top_k} by target layer and ahead")
    ax.set_xlabel("Target layer ID")
    ax.set_ylabel(f"recall@top{top_k}")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def float_or_nan(value: Any) -> float:
    if value is None:
        return float("nan")
    return float(value)


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = collect_fieldnames(rows)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(serialize_row(row))


def collect_fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    preferred = []
    for key in ("sample_id", "source_index", "source_path", "source_key", "sample_hash", "prompt_hash", "kind", "phase", "token_index", "generated_token_id", "generated_token_text", "source_layer", "target_layer", "ahead", "count"):
        preferred.append(key)
    union = []
    seen = set()
    for key in preferred:
        if key not in seen:
            union.append(key)
            seen.add(key)
    for row in rows:
        for key in row.keys():
            if key not in seen:
                union.append(key)
                seen.add(key)
    return union


def serialize_row(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, (dict, list)):
            out[key] = json.dumps(value, ensure_ascii=False)
        elif isinstance(value, bool):
            out[key] = "true" if value else "false"
        elif value is None:
            out[key] = ""
        else:
            out[key] = value
    return out


def get_attr_path(obj: Any, path: tuple[str, ...]) -> Any | None:
    current = obj
    for part in path:
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current


def GATE_PAIR_FIELDS(top_k: int) -> list[str]:
    fields = []
    for pred_k in range(1, top_k + 1):
        fields.append(f"recall_at_pred_top{pred_k}")
        fields.append(f"weighted_recall_at_pred_top{pred_k}")
    fields += ["weighted_recall", "top1_hit", "exact_at_topk", "jaccard_at_topk", "true_top1_score", "true_score_entropy"]
    return fields


if __name__ == "__main__":
    main()
