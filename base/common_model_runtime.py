from __future__ import annotations

import inspect
import time
from pathlib import Path


def load_tokenizer(args):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=bool(getattr(args, "trust_remote_code", True)),
        local_files_only=bool(getattr(args, "local_files_only", False)),
        use_fast=True,
    )


def load_model(args, device):
    import torch
    from transformers import AutoModelForCausalLM

    dtype = dtype_from_arg(args.dtype)
    kwargs = {
        "trust_remote_code": bool(getattr(args, "trust_remote_code", True)),
        "local_files_only": bool(getattr(args, "local_files_only", False)),
        "low_cpu_mem_usage": True,
    }
    if getattr(args, "cpu_offload", False) and getattr(args, "multi_gpu", False):
        raise ValueError("--cpu-offload and --multi-gpu cannot be combined.")
    if getattr(args, "cpu_offload", False):
        offload_folder = Path(args.offload_folder)
        offload_folder.mkdir(parents=True, exist_ok=True)
        kwargs.update(
            {
                "device_map": "auto",
                "max_memory": {
                    cuda_device_index(device): args.gpu_memory,
                    "cpu": args.cpu_memory,
                },
                "offload_folder": str(offload_folder),
                "offload_state_dict": True,
            }
        )
    elif getattr(args, "multi_gpu", False):
        # Shard across all visible CUDA devices (respect CUDA_VISIBLE_DEVICES).
        n_visible = torch.cuda.device_count()
        if n_visible < 2:
            raise ValueError(
                "--multi-gpu requires at least 2 visible CUDA devices; "
                f"got device_count={n_visible}."
            )
        mem_arg = str(args.gpu_memory)
        if "," in mem_arg:
            parts = [p.strip() for p in mem_arg.split(",") if p.strip()]
            if len(parts) != n_visible:
                raise ValueError(
                    f"--gpu-memory comma list length ({len(parts)}) must match "
                    f"visible CUDA device count ({n_visible})."
                )
            max_memory = {i: parts[i] for i in range(n_visible)}
        else:
            max_memory = {i: mem_arg for i in range(n_visible)}
        # Optional CPU spill for oversized MoE models (not full --cpu-offload).
        if getattr(args, "allow_cpu_spill", False):
            cpu_mem = str(getattr(args, "cpu_memory", "") or "").strip()
            if not cpu_mem or cpu_mem.lower() in {"0", "0gib", "0gb", "none"}:
                raise ValueError("--allow-cpu-spill requires a positive --cpu-memory.")
            max_memory["cpu"] = cpu_mem
        kwargs.update(
            {
                "device_map": "auto",
                "max_memory": max_memory,
            }
        )
        # MoE checkpoints that rewrite expert packing often need a disk offload
        # folder even when max_memory includes CPU (Accelerate may still spill).
        if getattr(args, "allow_cpu_spill", False):
            offload_folder = Path(
                getattr(args, "offload_folder", None)
                or Path(getattr(args, "output_dir", "runs/tmp")) / "_hf_offload"
            )
            offload_folder.mkdir(parents=True, exist_ok=True)
            kwargs["offload_folder"] = str(offload_folder)
            kwargs["offload_state_dict"] = True
    else:
        kwargs["device_map"] = {"": cuda_device_index(device)}

    # Transformers >=5 prefers `dtype`; older releases use `torch_dtype`.
    dtype_value = "auto" if dtype is None else dtype
    # Probe once: prefer `dtype` on modern transformers.
    use_legacy_torch_dtype = False
    try:
        sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
        use_legacy_torch_dtype = "dtype" not in sig.parameters and "torch_dtype" in sig.parameters
    except Exception:
        use_legacy_torch_dtype = False
    if use_legacy_torch_dtype:
        kwargs["torch_dtype"] = dtype_value
    else:
        kwargs["dtype"] = dtype_value

    if getattr(args, "attn_implementation", "auto") not in {None, "", "auto"}:
        kwargs["attn_implementation"] = args.attn_implementation

    if getattr(args, "quantization", "none") == "bnb4":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype or torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    try:
        return AutoModelForCausalLM.from_pretrained(args.model_path, **kwargs)
    except TypeError as exc:
        msg = str(exc)
        if "unexpected keyword argument 'dtype'" in msg:
            kwargs.pop("dtype", None)
            kwargs["torch_dtype"] = dtype_value
            return AutoModelForCausalLM.from_pretrained(args.model_path, **kwargs)
        if "unexpected keyword argument 'torch_dtype'" in msg:
            kwargs.pop("torch_dtype", None)
            kwargs["dtype"] = dtype_value
            return AutoModelForCausalLM.from_pretrained(args.model_path, **kwargs)
        if "attn_implementation" not in msg:
            raise
        kwargs.pop("attn_implementation", None)
        return AutoModelForCausalLM.from_pretrained(args.model_path, **kwargs)


def require_all_cuda(model) -> None:
    bad = []
    for name, tensor in model.named_parameters():
        if tensor.device.type != "cuda":
            bad.append((name, str(tensor.device)))
    for name, tensor in model.named_buffers():
        if "inv_freq" in name and tensor.numel() < 10000:
            continue
        if tensor.device.type != "cuda":
            bad.append((name, str(tensor.device)))
    if bad:
        print("non_cuda_tensors:")
        for name, device in bad[:20]:
            print(f"  {name}: {device}")
        raise SystemExit("Model is not fully resident on CUDA.")


def build_model_input_text(tokenizer, prompt: str, *, use_chat_template: bool) -> str:
    if not use_chat_template or not hasattr(tokenizer, "apply_chat_template"):
        return prompt
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return prompt


def sample_next_token(logits, args, torch_module):
    if args.temperature <= 0.0:
        return torch_module.argmax(logits, dim=-1)

    scores = logits.float() / args.temperature
    probs = torch_module.softmax(scores, dim=-1)
    if args.top_p < 1.0:
        probs = apply_top_p(probs, args.top_p, torch_module)
    return torch_module.multinomial(probs, num_samples=1).squeeze(-1)


def apply_top_p(probs, top_p: float, torch_module):
    sorted_probs, sorted_indices = torch_module.sort(probs, descending=True, dim=-1)
    cumulative = torch_module.cumsum(sorted_probs, dim=-1)
    remove = cumulative > top_p
    remove[:, 1:] = remove[:, :-1].clone()
    remove[:, 0] = False
    sorted_probs = sorted_probs.masked_fill(remove, 0.0)
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    filtered = torch_module.zeros_like(probs)
    filtered.scatter_(dim=-1, index=sorted_indices, src=sorted_probs)
    return filtered


def first_tensor_or_gate_tuple(output, torch_module):
    gate_pair = find_gate_tensor_pair(output, torch_module)
    if gate_pair is not None:
        return gate_pair
    return first_tensor(output, torch_module)


def first_tensor(output, torch_module):
    if torch_module.is_tensor(output):
        return output
    if isinstance(output, dict):
        for value in output.values():
            found = first_tensor(value, torch_module)
            if found is not None:
                return found
    if isinstance(output, (tuple, list)):
        for value in output:
            found = first_tensor(value, torch_module)
            if found is not None:
                return found
    return None


def find_gate_tensor_pair(value, torch_module):
    if isinstance(value, dict):
        explicit = gate_pair_from_dict(value, torch_module)
        if explicit is not None:
            return explicit
        for child in value.values():
            found = find_gate_tensor_pair(child, torch_module)
            if found is not None:
                return found
        return None

    if isinstance(value, (tuple, list)):
        direct = gate_pair_from_sequence(value, torch_module)
        if direct is not None:
            return direct
        for child in value:
            found = find_gate_tensor_pair(child, torch_module)
            if found is not None:
                return found
    return None


def gate_pair_from_dict(value: dict, torch_module):
    idx_keys = ("topk_idx", "topk_indices", "indices", "expert_ids")
    weight_keys = ("topk_weight", "topk_weights", "weights", "route_scores", "scores")
    for idx_key in idx_keys:
        for weight_key in weight_keys:
            if idx_key in value and weight_key in value:
                idx = value[idx_key]
                weight = value[weight_key]
                if is_gate_tensor_pair(idx, weight, torch_module):
                    return idx, weight
    return None


def gate_pair_from_sequence(values, torch_module):
    for idx in range(len(values)):
        for weight_idx in range(len(values)):
            if idx == weight_idx:
                continue
            maybe_idx = values[idx]
            maybe_weight = values[weight_idx]
            if is_gate_tensor_pair(maybe_idx, maybe_weight, torch_module):
                return maybe_idx, maybe_weight
    return None


def is_gate_tensor_pair(maybe_idx, maybe_weight, torch_module) -> bool:
    if not is_integer_tensor(maybe_idx, torch_module):
        return False
    if not torch_module.is_tensor(maybe_weight) or not maybe_weight.is_floating_point():
        return False
    if maybe_idx.ndim == 0 or maybe_weight.ndim == 0:
        return False
    return tuple(maybe_idx.shape) == tuple(maybe_weight.shape)


def is_integer_tensor(value, torch_module) -> bool:
    if not torch_module.is_tensor(value):
        return False
    integer_dtypes = {
        torch_module.int8,
        torch_module.uint8,
        torch_module.int16,
        torch_module.int32,
        torch_module.int64,
    }
    return value.dtype in integer_dtypes


def model_supports_kwarg(model, name: str) -> bool:
    try:
        return name in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


def dtype_from_arg(name: str):
    import torch

    if name == "auto":
        return None
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name}")


def move_to_device_with_timing(name: str, tensor, device, torch_module, events: list[dict]):
    source_device = str(tensor.device)
    target_device = str(device)
    bytes_ = int(tensor.numel() * tensor.element_size())
    start_s = synced_perf_counter(torch_module, device)
    moved = tensor.to(device)
    end_s = synced_perf_counter(torch_module, device)
    events.append(
        {
            "name": name,
            "source_device": source_device,
            "target_device": target_device,
            "bytes": bytes_,
            "latency_ms": (end_s - start_s) * 1000.0,
        }
    )
    return moved


def synced_perf_counter(torch_module, device) -> float:
    if getattr(device, "type", None) == "cuda" and torch_module.cuda.is_available():
        torch_module.cuda.synchronize(device)
    return time.perf_counter()


def print_device_summary(model) -> None:
    counts: dict[str, int] = {}
    for tensor in list(model.parameters()) + list(model.buffers()):
        key = str(tensor.device)
        counts[key] = counts.get(key, 0) + tensor.numel() * tensor.element_size()
    print("tensor_devices:")
    for name, bytes_ in sorted(counts.items()):
        print(f"  {name}: {bytes_ / 1024 ** 3:.2f} GiB")


def print_device_map_summary(model) -> None:
    device_map = getattr(model, "hf_device_map", None)
    if not device_map:
        return
    counts: dict[str, int] = {}
    for device in device_map.values():
        key = str(device)
        counts[key] = counts.get(key, 0) + 1
    print("hf_device_map:")
    for device, count in sorted(counts.items()):
        print(f"  {device}: {count} modules")


def infer_input_device(model, fallback_device):
    embeddings = None
    if hasattr(model, "get_input_embeddings"):
        embeddings = model.get_input_embeddings()
    if embeddings is not None:
        for tensor in embeddings.parameters(recurse=True):
            return tensor.device
        for tensor in embeddings.buffers(recurse=True):
            return tensor.device
    for tensor in model.parameters():
        return tensor.device
    return fallback_device


def cuda_device_index(device) -> int:
    return 0 if device.index is None else int(device.index)
