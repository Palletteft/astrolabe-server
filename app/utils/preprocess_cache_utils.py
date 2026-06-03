from __future__ import annotations

from typing import Any, Dict, Optional

import yaml


_QWEN_CANONICAL_TOKENIZER_MODELS = {
    "qwen3": "Qwen/Qwen3-0.6B",
    "qwen2.5": "Qwen/Qwen2.5-7B-Instruct",
}


def normalize_tokenizer_model(tokenizer_spec: Optional[str]) -> Optional[str]:
    if tokenizer_spec is None:
        return None
    value = str(tokenizer_spec).strip()
    if not value:
        return None
    if value.startswith("hf:"):
        value = value[3:]
    return value or None


def derive_tokenizer_family(tokenizer_model: Optional[str]) -> Optional[str]:
    model = normalize_tokenizer_model(tokenizer_model)
    if not model:
        return None
    leaf = model.split("/")[-1].strip().lower()
    if leaf.startswith("qwen2.5"):
        return "qwen2.5"
    if leaf.startswith("qwen3"):
        return "qwen3"
    if "-" in leaf:
        return leaf.split("-", 1)[0]
    return leaf or None


def _looks_like_runtime_model_path(value: Optional[str]) -> bool:
    if value is None:
        return False
    text = str(value).strip()
    if not text:
        return False
    if "{exp_run_id}" in text or "{output_model_name}" in text:
        return True
    return text.startswith("/home/work/llm_auto_verification/experiment_runs/")


def derive_tokenizer_family_from_model_type(model_type: Optional[str]) -> Optional[str]:
    if model_type is None:
        return None
    value = str(model_type).strip().replace("\\", "/").split("/")[-1].lower().replace("-", "_")
    if value.startswith("qwen3") or value.startswith("qwen_3"):
        return "qwen3"
    if value.startswith("qwen2_5") or value.startswith("qwen2.5") or value.startswith("qwen25"):
        return "qwen2.5"
    return None


def _canonicalize_tokenizer_model(tokenizer_model: Optional[str], model_type: Optional[str]) -> Optional[str]:
    family = derive_tokenizer_family(tokenizer_model) or derive_tokenizer_family_from_model_type(model_type)
    if family in _QWEN_CANONICAL_TOKENIZER_MODELS:
        return _QWEN_CANONICAL_TOKENIZER_MODELS[family]
    return normalize_tokenizer_model(tokenizer_model)


def canonical_tokenizer_model_for_model_type(model_type: Optional[str]) -> Optional[str]:
    family = derive_tokenizer_family_from_model_type(model_type)
    if family in _QWEN_CANONICAL_TOKENIZER_MODELS:
        return _QWEN_CANONICAL_TOKENIZER_MODELS[family]
    return None


def extract_l1_runtime_requirements_from_yaml_obj(cfg: Dict[str, Any]) -> Dict[str, Any]:
    paths = cfg.get("paths", {}) or {}
    tokenizer_cfg = cfg.get("tokenizer", {}) or {}
    ds = cfg.get("dataset", {}) or {}
    dk = ds.get("dataset_kwargs", {}) or {}
    model_type = paths.get("model_type")

    tokenizer_model = None
    if tokenizer_cfg.get("tokenizer_model") and not _looks_like_runtime_model_path(tokenizer_cfg.get("tokenizer_model")):
        tokenizer_model = tokenizer_cfg["tokenizer_model"]
    elif paths.get("hf_model") and not _looks_like_runtime_model_path(paths.get("hf_model")):
        tokenizer_model = paths["hf_model"]
    tokenizer_model = _canonicalize_tokenizer_model(tokenizer_model, model_type)

    seq_length = ds.get("seq_length")
    if seq_length is None:
        model_cfg = cfg.get("model", {}) or {}
        seq_length = model_cfg.get("seq_length")

    workers = dk.get("preprocessing_workers")

    return {
        "tokenizer_model": tokenizer_model,
        "tokenizer_family": derive_tokenizer_family(tokenizer_model) or derive_tokenizer_family_from_model_type(model_type),
        "seq_length": int(seq_length) if seq_length is not None else None,
        "preprocessing_workers": int(workers) if workers is not None else None,
    }


def extract_l1_runtime_requirements_from_yaml_text(yaml_text: str) -> Dict[str, Any]:
    cfg = yaml.safe_load(yaml_text) or {}
    if not isinstance(cfg, dict):
        return {
            "tokenizer_model": None,
            "tokenizer_family": None,
            "seq_length": None,
            "preprocessing_workers": None,
        }
    return extract_l1_runtime_requirements_from_yaml_obj(cfg)
