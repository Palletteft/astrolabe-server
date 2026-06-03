#!/usr/bin/env python3
"""
Verify that a merged LoRA model produces identical outputs to the base model +
adapter applied at runtime.

Loads both models on CPU, runs a short prompt through each, and compares the
logits. Also performs weight-level sanity checks.

Usage::

    uv run python examples/conversion/adapter/verify_merge.py \\
        --base-model /path/to/hf_base_model \\
        --adapter /path/to/adapter_dir \\
        --merged-model /path/to/merged_model \\
        [--trust-remote-code]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*pynvml.*deprecated.*")

# ANSI colors
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify merged LoRA model correctness",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-model", required=True, help="HuggingFace base model path.")
    parser.add_argument("--adapter", required=True, help="HF PEFT adapter directory.")
    parser.add_argument("--merged-model", required=True, help="Merged model directory.")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def _load_weight_map(model_dir: Path) -> dict[str, str]:
    """Return {weight_key: shard_filename} for sharded or single-file models."""
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.exists():
        with open(index_file) as f:
            return json.load(f)["weight_map"]
    # Single-file model
    single_file = model_dir / "model.safetensors"
    assert single_file.exists(), f"Neither index.json nor model.safetensors found in {model_dir}"
    from safetensors import safe_open
    with safe_open(single_file, framework="pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


# =============================================================================
# Test 1: Weight-level verification
# =============================================================================


def verify_weights(base_dir: Path, adapter_dir: Path, merged_dir: Path) -> bool:
    """
    Recompute expected merged weights from base + adapter and compare against
    the actual merged weights.  Returns True if all checks pass.
    """
    import torch
    from safetensors import safe_open

    print("=" * 60)
    print("Test 1: Weight-level verification")
    print("=" * 60)

    # Load adapter config
    with open(adapter_dir / "adapter_config.json") as f:
        cfg = json.load(f)
    scaling = cfg["lora_alpha"] / cfg["r"]

    # Load adapter weights
    adapter = {}
    with safe_open(adapter_dir / "adapter_model.safetensors", framework="pt") as f:
        for k in f.keys():
            adapter[k] = f.get_tensor(k)

    # Group adapters by module
    prefix = "base_model.model."
    adapter_by_module: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in adapter.items():
        name = key[len(prefix):] if key.startswith(prefix) else key
        if ".lora_A.weight" in name:
            module = name.replace(".lora_A.weight", "")
            adapter_by_module.setdefault(module, {})["lora_A"] = tensor
        elif ".lora_B.weight" in name:
            module = name.replace(".lora_B.weight", "")
            adapter_by_module.setdefault(module, {})["lora_B"] = tensor

    fused_w1_modules = set()
    for module in adapter_by_module:
        if module.endswith(".w1") and module[:-3] + ".w3" not in adapter_by_module:
            fused_w1_modules.add(module)

    # Load weight maps (sharded or single-file)
    base_map = _load_weight_map(base_dir)
    merged_map = _load_weight_map(merged_dir)

    all_pass = True
    checked = 0
    max_diff_overall = 0.0
    errors = []

    # Check all adapter-affected weights
    modules_to_check = []
    for module in adapter_by_module:
        modules_to_check.append(module)
        if module in fused_w1_modules:
            modules_to_check.append(module[:-3] + ".w3")

    for module in modules_to_check:
        weight_key = module + ".weight"
        if weight_key not in base_map or weight_key not in merged_map:
            continue

        # Load base weight
        with safe_open(base_dir / base_map[weight_key], framework="pt") as f:
            base_w = f.get_tensor(weight_key).float()
        # Load merged weight
        with safe_open(merged_dir / merged_map[weight_key], framework="pt") as f:
            merged_w = f.get_tensor(weight_key).float()

        # Compute expected delta
        if module in adapter_by_module and module not in fused_w1_modules:
            lora_A = adapter_by_module[module]["lora_A"].float()
            lora_B = adapter_by_module[module]["lora_B"].float()
            expected = base_w + (lora_B @ lora_A) * scaling
        elif module.endswith(".w3"):
            w1_module = module[:-3] + ".w1"
            if w1_module in fused_w1_modules:
                lora_A = adapter_by_module[w1_module]["lora_A"].float()
                lora_B = adapter_by_module[w1_module]["lora_B"].float()
                out_dim = base_w.shape[0]
                lora_B_w3 = lora_B[out_dim:, :]
                expected = base_w + (lora_B_w3 @ lora_A) * scaling
            else:
                continue
        elif module in fused_w1_modules:
            lora_A = adapter_by_module[module]["lora_A"].float()
            lora_B = adapter_by_module[module]["lora_B"].float()
            out_dim = base_w.shape[0]
            lora_B_w1 = lora_B[:out_dim, :]
            expected = base_w + (lora_B_w1 @ lora_A) * scaling
        else:
            continue

        # Compare (allow bf16 rounding: ~1e-3)
        expected_bf16 = expected.to(torch.bfloat16).float()
        merged_f = merged_w.float()
        diff = (merged_f - expected_bf16).abs().max().item()
        max_diff_overall = max(max_diff_overall, diff)
        checked += 1

        if diff > 0.01:
            errors.append(f"  {RED}FAIL{RESET} {weight_key}: max_diff={diff:.6f}")
            all_pass = False

    # Also verify that unaffected weights are unchanged
    unaffected_modules = set()
    for weight_key in base_map:
        module = weight_key.replace(".weight", "")
        if module not in adapter_by_module and module not in [m[:-3] + ".w3" for m in fused_w1_modules]:
            unaffected_modules.add(weight_key)

    # Spot check a few unaffected weights
    spot_checks = sorted(unaffected_modules)[:5]
    for weight_key in spot_checks:
        if weight_key not in merged_map:
            continue
        with safe_open(base_dir / base_map[weight_key], framework="pt") as f:
            base_w = f.get_tensor(weight_key)
        with safe_open(merged_dir / merged_map[weight_key], framework="pt") as f:
            merged_w = f.get_tensor(weight_key)
        diff = (merged_w.float() - base_w.float()).abs().max().item()
        if diff > 0:
            errors.append(f"  {RED}FAIL{RESET} {weight_key} (unaffected): changed by {diff:.6f}")
            all_pass = False

    print(f"  Checked {checked} adapter-affected weight tensors")
    print(f"  Max diff (vs recomputed expected): {max_diff_overall:.6f}")
    print(f"  Spot-checked {len(spot_checks)} unaffected weights")

    if errors:
        for e in errors:
            print(e)
    else:
        print(f"  {GREEN}PASS{RESET}: All weight checks passed (max_diff={max_diff_overall:.6f})")

    return all_pass


# =============================================================================
# Test 2: Forward pass verification
# =============================================================================


def verify_forward(base_path: str, adapter_path: str, merged_path: str, trust_remote_code: bool) -> bool:
    """
    Run a forward pass through base+adapter (runtime merge) and through the
    statically merged model, then compare logits. Returns True if close enough.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print()
    print("=" * 60)
    print("Test 2: Forward pass verification")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=trust_remote_code)
    test_input = "Hello, how are you today?"
    inputs = tokenizer(test_input, return_tensors="pt")
    print(f"  Test input: \"{test_input}\"")
    print(f"  Token ids: {inputs['input_ids'].tolist()}")

    # ── Merged model forward ─────────────────────────────────────────────
    print("  Loading merged model ...")
    merged_model = AutoModelForCausalLM.from_pretrained(
        merged_path,
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=trust_remote_code,
    )
    merged_model.eval()
    with torch.no_grad():
        merged_out = merged_model(**inputs)
    merged_logits = merged_out.logits
    del merged_model

    # ── Base + adapter manual merge forward ──────────────────────────────
    # We compute this via the same weight-level merge logic in float32 to
    # get a reference, since PeftModel.from_pretrained cannot load the fused
    # adapter directly.
    print("  Loading base model with adapter applied manually ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_path,
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=trust_remote_code,
    )

    # Apply adapter deltas in-place (float32)
    adapter_dir = Path(adapter_path)
    with open(adapter_dir / "adapter_config.json") as f:
        cfg = json.load(f)
    scaling = cfg["lora_alpha"] / cfg["r"]

    from safetensors import safe_open

    adapter_weights = {}
    with safe_open(adapter_dir / "adapter_model.safetensors", framework="pt") as f:
        for k in f.keys():
            adapter_weights[k] = f.get_tensor(k)

    prefix = "base_model.model."
    adapter_by_module: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in adapter_weights.items():
        name = key[len(prefix):] if key.startswith(prefix) else key
        if ".lora_A.weight" in name:
            module = name.replace(".lora_A.weight", "")
            adapter_by_module.setdefault(module, {})["lora_A"] = tensor
        elif ".lora_B.weight" in name:
            module = name.replace(".lora_B.weight", "")
            adapter_by_module.setdefault(module, {})["lora_B"] = tensor

    fused_w1_modules = set()
    for module in adapter_by_module:
        if module.endswith(".w1") and module[:-3] + ".w3" not in adapter_by_module:
            fused_w1_modules.add(module)

    state_dict = base_model.state_dict()
    applied = 0
    for module, parts in adapter_by_module.items():
        lora_A = parts["lora_A"].float()
        lora_B = parts["lora_B"].float()
        weight_key = module + ".weight"

        if module in fused_w1_modules:
            w1_w = state_dict[weight_key].float()
            out_dim = w1_w.shape[0]
            lora_B_w1 = lora_B[:out_dim, :]
            lora_B_w3 = lora_B[out_dim:, :]
            state_dict[weight_key] = w1_w + (lora_B_w1 @ lora_A) * scaling
            applied += 1
            w3_key = weight_key.replace(".w1.weight", ".w3.weight")
            if w3_key in state_dict:
                state_dict[w3_key] = state_dict[w3_key].float() + (lora_B_w3 @ lora_A) * scaling
                applied += 1
        elif weight_key in state_dict:
            delta = (lora_B @ lora_A) * scaling
            state_dict[weight_key] = state_dict[weight_key].float() + delta
            applied += 1

    base_model.load_state_dict(state_dict)
    print(f"  Applied {applied} adapter deltas to base model (float32)")

    base_model.eval()
    with torch.no_grad():
        ref_out = base_model(**inputs)
    ref_logits = ref_out.logits
    del base_model

    # ── Compare logits ───────────────────────────────────────────────────
    # merged_model was loaded in float32, ref was also computed in float32
    # but merged weights were saved as bf16 so there will be rounding diff
    abs_diff = (merged_logits - ref_logits).abs()
    max_diff = abs_diff.max().item()
    mean_diff = abs_diff.mean().item()

    # Check top-1 token agreement
    merged_top1 = merged_logits[0, -1].argmax().item()
    ref_top1 = ref_logits[0, -1].argmax().item()
    top1_match = merged_top1 == ref_top1

    print(f"  Logits shape: {merged_logits.shape}")
    print(f"  Max  logit diff: {max_diff:.6f}")
    print(f"  Mean logit diff: {mean_diff:.6f}")
    print(f"  Top-1 next token: merged={merged_top1}, ref={ref_top1} ({'match' if top1_match else 'MISMATCH'})")

    # bf16 rounding can cause ~0.1 logit diff at most
    passed = max_diff < 1.0 and top1_match
    if passed:
        print(f"  {GREEN}PASS{RESET}: Forward pass outputs match within tolerance")
    else:
        print(f"  {RED}FAIL{RESET}: Forward pass outputs differ beyond tolerance")

    return passed


# =============================================================================
# Test 3: Summary statistics
# =============================================================================


def print_summary(base_dir: Path, adapter_dir: Path, merged_dir: Path) -> None:
    """Print summary of the merge."""
    import torch
    from safetensors import safe_open

    print()
    print("=" * 60)
    print("Summary")
    print("=" * 60)

    with open(adapter_dir / "adapter_config.json") as f:
        cfg = json.load(f)

    merged_map = _load_weight_map(merged_dir)

    num_weights = len(merged_map)
    num_shards = len(set(merged_map.values()))

    # Count changed weights
    base_map = _load_weight_map(base_dir)

    changed = 0
    total_checked = 0
    for weight_key in list(base_map.keys())[:50]:  # spot check first 50
        if weight_key not in merged_map:
            continue
        with safe_open(base_dir / base_map[weight_key], framework="pt") as f:
            base_w = f.get_tensor(weight_key)
        with safe_open(merged_dir / merged_map[weight_key], framework="pt") as f:
            merged_w = f.get_tensor(weight_key)
        total_checked += 1
        if not torch.equal(base_w, merged_w):
            changed += 1

    print(f"  LoRA config: rank={cfg['r']}, alpha={cfg['lora_alpha']}, targets={cfg['target_modules']}")
    print(f"  Merged model: {num_weights} weight tensors in {num_shards} shards")
    print(f"  Spot check: {changed}/{total_checked} weights differ from base (first 50)")


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    args = parse_args()

    base_dir = Path(args.base_model)
    adapter_dir = Path(args.adapter)
    merged_dir = Path(args.merged_model)

    # Test 1: Weight-level
    weight_ok = verify_weights(base_dir, adapter_dir, merged_dir)

    # Test 2: Forward pass
    forward_ok = verify_forward(args.base_model, args.adapter, args.merged_model, args.trust_remote_code)

    # Summary
    print_summary(base_dir, adapter_dir, merged_dir)

    print()
    if weight_ok and forward_ok:
        print(f"{GREEN}All checks passed!{RESET}")
    else:
        print(f"{RED}Some checks failed.{RESET}")
        sys.exit(1)


if __name__ == "__main__":
    main()
