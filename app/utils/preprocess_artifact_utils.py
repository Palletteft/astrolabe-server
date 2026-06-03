from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from app.utils.preprocess_cache_utils import derive_tokenizer_family


_TOKENIZER_FAMILY_BY_PRESET = {
    "qwen3": "qwen3",
    "qwen3_5": "qwen2.5",
    "qwen2.5": "qwen2.5",
    "qwen25": "qwen2.5",
}


def normalize_preprocess_seq_length(seq_length: Optional[int]) -> Optional[int]:
    if seq_length is None:
        return None
    value = int(seq_length)
    if value <= 0:
        raise ValueError(f"seq_length must be positive, got {seq_length!r}")
    return value


def preprocess_seq_tag(seq_length: Optional[int]) -> str:
    normalized = normalize_preprocess_seq_length(seq_length)
    if normalized is None:
        return "seq-default"
    return f"seq{normalized}"


def build_preprocess_artifact_key(
    tokenizer_preset: str,
    config_name: str,
    split_name: str,
    seq_length: Optional[int],
) -> str:
    tp = str(tokenizer_preset or "").strip()
    cfg = str(config_name or "default").strip() or "default"
    split = str(split_name or "default").strip() or "default"
    return f"{tp}:{preprocess_seq_tag(seq_length)}:{cfg}:{split}"


def build_preprocess_s3_output_prefix(
    namespace: str,
    repo_name: str,
    version_seq: str,
    tokenizer_preset: str,
    config_name: str,
    split_name: str,
    seq_length: Optional[int],
) -> str:
    ns = str(namespace or "").strip().strip("/")
    repo = str(repo_name or "").strip().strip("/")
    version = str(version_seq or "main").strip().strip("/") or "main"
    tp = str(tokenizer_preset or "").strip().strip("/")
    cfg = str(config_name or "default").strip().strip("/") or "default"
    split = str(split_name or "default").strip().strip("/") or "default"
    seq_tag = preprocess_seq_tag(seq_length)
    return (
        f"{ns}/{repo}/{version}"
        f"/megatron/{tp}/{seq_tag}/{cfg}/{split}"
    )


def _artifact_timestamp_score(value: Dict[str, Any]) -> float:
    for field in ("updated_at", "finished_at", "started_at"):
        raw = value.get(field)
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    return float("-inf")


def _artifact_tokenizer_family(value: Dict[str, Any]) -> Optional[str]:
    raw_family = str(value.get("tokenizer_family") or "").strip().lower()
    if raw_family:
        return raw_family

    preset = str(value.get("tokenizer_preset") or "").strip().lower()
    if preset in _TOKENIZER_FAMILY_BY_PRESET:
        return _TOKENIZER_FAMILY_BY_PRESET[preset]

    for field in ("tokenizer_model", "tokenizer_spec"):
        family = derive_tokenizer_family(value.get(field))
        if family:
            return family
    return None


def find_best_matching_preprocess_artifact(
    artifacts: Any,
    *,
    config_name: str,
    split_name: str,
    tokenizer_model: Optional[str],
    tokenizer_family: Optional[str],
    seq_length: Optional[int],
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    if not isinstance(artifacts, dict):
        return None, None

    required_config = str(config_name or "default").strip() or "default"
    required_split = str(split_name or "default").strip() or "default"
    required_tokenizer_model = str(tokenizer_model or "").strip()
    required_tokenizer_family = str(tokenizer_family or "").strip().lower()
    required_seq_length = normalize_preprocess_seq_length(seq_length)

    best_key: Optional[str] = None
    best_value: Optional[Dict[str, Any]] = None
    best_rank: Optional[Tuple[float, int, str]] = None

    for raw_key, raw_value in artifacts.items():
        if not isinstance(raw_value, dict):
            continue
        value = dict(raw_value)
        if value.get("artifact_kind") != "compass_sft_l1_cache":
            continue
        if value.get("status") != "ready":
            continue
        if str(value.get("config_name") or "default").strip() != required_config:
            continue
        if str(value.get("split_name") or "default").strip() != required_split:
            continue
        if not value.get("bin_path") or not value.get("idx_path") or not value.get("done_path"):
            continue
        if required_tokenizer_model and str(value.get("tokenizer_model") or "").strip() != required_tokenizer_model:
            continue
        if required_tokenizer_family and _artifact_tokenizer_family(value) != required_tokenizer_family:
            continue

        try:
            row_seq_length = normalize_preprocess_seq_length(value.get("seq_length"))
        except Exception:
            row_seq_length = None
        if required_seq_length is not None and row_seq_length != required_seq_length:
            continue

        canonical_key = None
        try:
            tokenizer_preset = str(value.get("tokenizer_preset") or "").strip()
            if tokenizer_preset:
                canonical_key = build_preprocess_artifact_key(
                    tokenizer_preset,
                    required_config,
                    required_split,
                    row_seq_length,
                )
        except Exception:
            canonical_key = None

        rank = (
            _artifact_timestamp_score(value),
            1 if canonical_key is not None and str(raw_key) == canonical_key else 0,
            str(raw_key),
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_key = str(raw_key)
            best_value = value

    return best_key, best_value
