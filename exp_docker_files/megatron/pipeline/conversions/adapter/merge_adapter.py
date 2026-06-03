#!/usr/bin/env python3
"""
Merge a HuggingFace PEFT LoRA adapter into the base model weights and save
as a standalone HuggingFace model (safetensors).

This script works entirely on CPU and does NOT require GPU.

Usage::

    python merge_adapter.py \\
        --base-model /path/to/hf_base_model \\
        --adapter /path/to/adapter_dir \\
        --output /path/to/merged_output \\
        [--trust-remote-code]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, Future, as_completed
from pathlib import Path

warnings.filterwarnings("ignore", message=".*pynvml.*deprecated.*")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge HuggingFace PEFT LoRA adapter into base model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--base-model",
        required=True,
        help="HuggingFace base model name or local path.",
    )
    parser.add_argument(
        "--adapter",
        required=True,
        help="Path to the PEFT adapter directory (contains adapter_config.json + adapter_model.safetensors).",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output directory for the merged model.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float32", "bfloat16", "float16"],
        help="Data type for saved merged weights.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of parallel workers for shard processing.  "
        "0 (default) = auto-detect based on CPU count.",
    )
    parser.add_argument(
        "--high-precision",
        action="store_true",
        help="Force float32 intermediate precision when adding LoRA deltas.  "
        "By default, if base weights and save dtype are both bfloat16/float16, "
        "the addition is performed directly in that dtype (faster, negligible error).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_total_start = time.time()

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    save_dtype = dtype_map[args.dtype]
    num_workers = args.workers if args.workers > 0 else min(os.cpu_count() or 4, 8)
    high_precision = args.high_precision
    print(f"Save dtype: {args.dtype}, workers: {num_workers}, high_precision: {high_precision}")

    adapter_dir = Path(args.adapter)
    base_dir = Path(args.base_model)
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load adapter config ──────────────────────────────────────────────
    with open(adapter_dir / "adapter_config.json") as f:
        adapter_cfg = json.load(f)

    lora_r = adapter_cfg["r"]
    lora_alpha = adapter_cfg["lora_alpha"]
    scaling = lora_alpha / lora_r
    print(f"LoRA rank={lora_r}, alpha={lora_alpha}, scaling={scaling}")

    # ── Pre-compute LoRA deltas ──────────────────────────────────────────
    # Compute delta = (lora_B @ lora_A) * scaling in float32, then cast to
    # save_dtype once.  This avoids:
    #   1) repeated .float() conversion of lora_A / lora_B per shard
    #   2) casting the *large* base-weight tensor to float32 just to add a
    #      small delta  (the original code doubled peak memory per tensor)
    print(f"Loading adapter weights and pre-computing deltas ...")
    t0 = time.time()

    adapter_a: dict[str, torch.Tensor] = {}
    adapter_b: dict[str, torch.Tensor] = {}
    prefix = "base_model.model."
    with safe_open(adapter_dir / "adapter_model.safetensors", framework="pt") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            name = key[len(prefix):] if key.startswith(prefix) else key
            if ".lora_A.weight" in name:
                module = name.replace(".lora_A.weight", "")
                adapter_a[module] = tensor
            elif ".lora_B.weight" in name:
                module = name.replace(".lora_B.weight", "")
                adapter_b[module] = tensor

    deltas: dict[str, torch.Tensor] = {}
    for module in adapter_a:
        lora_A = adapter_a[module].float()
        lora_B = adapter_b[module].float()
        deltas[module] = (lora_B @ lora_A) * scaling  # keep float32 for merge precision

    del adapter_a, adapter_b
    print(f"Pre-computed {len(deltas)} LoRA deltas in {time.time() - t0:.1f}s")

    # ── Build shard map ──────────────────────────────────────────────────
    index_file = base_dir / "model.safetensors.index.json"
    single_file = base_dir / "model.safetensors"
    is_sharded = index_file.exists()

    if is_sharded:
        with open(index_file) as f:
            base_index = json.load(f)
        weight_map = base_index["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for key, shard_file in weight_map.items():
            shard_to_keys.setdefault(shard_file, []).append(key)
    else:
        # Single-file model (e.g. Qwen3-0.6B): all keys in one file
        assert single_file.exists(), f"Neither index.json nor model.safetensors found in {base_dir}"
        with safe_open(single_file, framework="pt") as f:
            all_keys = list(f.keys())
        shard_to_keys = {"model.safetensors": all_keys}
        base_index = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in all_keys}}

    num_shards = len(shard_to_keys)
    new_weight_map = {}
    merged_count = 0
    sorted_shards = sorted(shard_to_keys.items())

    # ── Helper: process one shard (read → merge → write) ─────────────────
    def process_shard(
        shard_idx: int,
        shard_file: str,
        keys: list[str],
    ) -> tuple[str, str, list[str], int, float]:
        """Read a shard, apply deltas, write the result. Returns metadata."""
        t0 = time.time()

        # Read
        tensors = {}
        with safe_open(base_dir / shard_file, framework="pt") as f:
            for key in keys:
                tensors[key] = f.get_tensor(key)

        # Apply pre-computed LoRA deltas
        shard_merged = 0
        for key in keys:
            module = key.replace(".weight", "")
            if module in deltas:
                if high_precision or save_dtype == torch.float32:
                    tensors[key] = (tensors[key].float() + deltas[module]).to(save_dtype)
                else:
                    tensors[key] = tensors[key] + deltas[module].to(tensors[key].dtype)
                shard_merged += 1

        # Write
        if is_sharded:
            out_shard = f"model-{shard_idx:05d}-of-{num_shards:05d}.safetensors"
        else:
            out_shard = "model.safetensors"
        save_file(tensors, out_dir / out_shard)

        elapsed = time.time() - t0
        return shard_file, out_shard, keys, shard_merged, elapsed

    # ── Parallel shard processing ────────────────────────────────────────
    futures: dict[Future, int] = {}
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for shard_idx, (shard_file, keys) in enumerate(sorted_shards, 1):
            fut = pool.submit(process_shard, shard_idx, shard_file, keys)
            futures[fut] = shard_idx

        done_count = 0
        for fut in as_completed(futures):
            shard_file, out_shard, keys, shard_merged, elapsed = fut.result()
            merged_count += shard_merged
            for key in keys:
                new_weight_map[key] = out_shard
            done_count += 1
            print(f"Shard {done_count}/{num_shards}: {shard_file} "
                  f"({shard_merged} merged) {elapsed:.1f}s")

    print(f"Merged {merged_count}/{len(deltas)} adapter modules into base weights")

    # ── Write index (only for sharded models) ─────────────────────────────
    if is_sharded:
        new_index = {"metadata": base_index.get("metadata", {}), "weight_map": new_weight_map}
        with open(out_dir / "model.safetensors.index.json", "w") as f:
            json.dump(new_index, f, indent=2)

    # ── Copy non-weight files (config, tokenizer, etc.) ──────────────────
    copy_files = []
    for fname in os.listdir(base_dir):
        if fname.startswith("model-") or fname == "model.safetensors.index.json":
            continue
        if not is_sharded and fname == "model.safetensors":
            continue  # already written as merged output
        src = base_dir / fname
        if src.is_file():
            copy_files.append(fname)

    def _copy_one(fname: str) -> str:
        shutil.copy2(base_dir / fname, out_dir / fname)
        return fname

    with ThreadPoolExecutor(max_workers=min(num_workers, len(copy_files) or 1)) as pool:
        for fname in pool.map(_copy_one, copy_files):
            print(f"Copied {fname}")

    print(f"Done! Total time: {time.time() - t_total_start:.1f}s")


if __name__ == "__main__":
    main()
