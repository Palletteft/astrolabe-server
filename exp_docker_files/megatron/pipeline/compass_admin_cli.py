#!/usr/bin/env python3
"""
Compass Admin CLI - 库模块

提供与 Compass Admin API 交互的工具函数，供 megatron_pipeline.py 调用。
不含 AIS 登录逻辑（由容器启动时处理或 step_1/step_5 处理）。
"""

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from urllib.parse import quote, urlencode
from pathlib import Path
from typing import Any, Dict, List, Optional
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from datasets.compass import compass_load_dataset

import logging
import yaml


# =============================================================================
# 环境变量初始化
# =============================================================================

def setup_compass_env():
    """根据 COMPASS_ADMIN_ENV 统一设置 COMPASS_ENDPOINT。"""
    _env = os.environ.get("COMPASS_ADMIN_ENV", "")
    if _env == "live":
        os.environ.setdefault("COMPASS_ENDPOINT", "https://compass.llm.shopee.io/astrolabe")
    else:
        os.environ.setdefault("COMPASS_ENDPOINT", "https://compass.llm.test.shopee.io/astrolabe")
    os.environ.setdefault("COMPASS_ADMIN_API_KEY", "95493055-35ee-4ae0-bc34-8d73cdfcf25f")

setup_compass_env()

# =============================================================================
# 常量
# =============================================================================

COMPASS_ADMIN_ROOT = os.environ["COMPASS_ENDPOINT"].rstrip("/")
COMPASS_ADMIN_API_BASE = COMPASS_ADMIN_ROOT + "/api/v1"

DATA_DIR = Path("/home/work/data")
# DATA_DIR = Path("/tmp/dataset") # local

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
_S3_TEMP_CREDENTIALS_CACHE: Dict[tuple[str, str, str, str], Dict[str, Any]] = {}

_L1_BIN_FILENAME = "tokenized.bin"
_L1_IDX_FILENAME = "tokenized.idx"
_L1_DONE_FILENAME = "compass_tokenized.done"
_L1_VALIDATION_FILENAME = "validation.jsonl"
_L1_TEST_FILENAME = "test.jsonl"
_L1_MANIFEST_FILENAME = "manifest.json"
_MERGED_SFT_CACHE_KIND = "merged_sft_l1_cache"

_CANONICAL_TOKENIZER_MODEL_BY_FAMILY: Dict[str, str] = {
    "qwen3": "Qwen/Qwen3-0.6B",
    "qwen2.5": "Qwen/Qwen2.5-7B-Instruct",
}
_TOKENIZER_PRESET_BY_FAMILY: Dict[str, str] = {
    "qwen3": "qwen3",
    "qwen2.5": "qwen3_5",
}
_TOKENIZER_FAMILY_BY_PRESET: Dict[str, str] = {
    "qwen3": "qwen3",
    "qwen3_5": "qwen2.5",
    "qwen2.5": "qwen2.5",
    "qwen25": "qwen2.5",
}
_TOKENIZER_SPEC_BY_PRESET: Dict[str, str] = {
    "qwen3": "hf:Qwen/Qwen3-0.6B",
    "qwen3_5": "hf:Qwen/Qwen2.5-7B-Instruct",
}
_L1_CONFIG_TEMPLATE_BY_PRESET: Dict[str, str] = {
    "qwen3": "scripts/qwen3/config/qwen3_600m_finetune_full_sft.yaml",
}


def _get_compass_admin_token(*, required_for: Optional[str] = None) -> str:
    token = str(os.environ.get("COMPASS_ADMIN_API_KEY", "")).strip()
    if token:
        return token
    if required_for:
        raise RuntimeError(f"COMPASS_ADMIN_API_KEY is required for {required_for}")
    return ""

# =============================================================================
# 内部工具函数
# =============================================================================

def _merge_jsonl_files(
    file_paths: List[str],
    output_path: str,
    ratios: Optional[List[float]] = None,
) -> str:
    """
    将多个 jsonl 文件按比例采样后合并为一个文件。

    Args:
        file_paths: 要合并的 jsonl 文件路径列表
        output_path: 合并后的输出路径
        ratios: 每个文件的采样比例列表，长度需与 file_paths 一致。
                值为 0~1 之间的浮点数，表示该文件被采样的比例。
                若为 None 则平分（每个文件比例 = 1/文件数）。

    Returns:
        合并后的文件路径
    """
    import random

    n = len(file_paths)
    if n == 0:
        return output_path

    # 默认平分
    if ratios is None:
        ratios = [1.0 / n] * n
    else:
        if len(ratios) != n:
            raise ValueError(f"ratios length ({len(ratios)}) != file_paths length ({n})")

    # 读取每个文件的所有行
    all_file_lines: List[List[str]] = []
    for fp in file_paths:
        with open(fp, "r", encoding="utf-8") as f:
            lines = [line for line in f if line.strip()]
        all_file_lines.append(lines)

    # 计算目标总行数：取所有文件按各自比例反推后的最小值，保证不超采
    # 即 total = min(len(lines_i) / ratio_i)，这样每个文件都能凑够
    total_candidates = []
    for lines, ratio in zip(all_file_lines, ratios):
        if ratio > 0:
            total_candidates.append(len(lines) / ratio)
    total = int(min(total_candidates)) if total_candidates else 0

    # 按比例从每个文件采样
    sampled_lines: List[str] = []
    for lines, ratio in zip(all_file_lines, ratios):
        sample_count = int(total * ratio)
        if sample_count >= len(lines):
            sampled_lines.extend(lines)
        else:
            sampled_lines.extend(random.sample(lines, sample_count))

    # 打乱顺序后写入
    random.shuffle(sampled_lines)
    with open(output_path, "w", encoding="utf-8") as f:
        for line in sampled_lines:
            if not line.endswith("\n"):
                line += "\n"
            f.write(line)

    log.info(f"Merged {n} files -> {output_path}, total {len(sampled_lines)} lines (ratios={ratios})")
    return output_path


def _http_request_url(method: str, url: str, json_data: Optional[Dict] = None) -> Dict:
    """发起 HTTP 请求到指定 Compass Admin URL。"""
    import urllib.request
    import urllib.error

    data = json.dumps(json_data).encode("utf-8") if json_data else None

    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")

    token = _get_compass_admin_token(required_for="Compass experiment pipeline access")
    req.add_header("Authorization", f"Bearer {token}")

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8") if e.fp else ""
        raise RuntimeError(f"HTTP {e.code} error: {error_body}")
    except Exception as e:
        raise RuntimeError(f"Request failed: {e}")


def _http_request(method: str, path: str, json_data: Optional[Dict] = None) -> Dict:
    """发起 HTTP 请求到 Compass Admin /api/v1。"""
    return _http_request_url(method, f"{COMPASS_ADMIN_API_BASE}{path}", json_data=json_data)


# =============================================================================
# 1. get_exp_config
# =============================================================================

def get_exp_config(ais_exp_id: str, ais_run_id: str) -> Dict[str, Any]:
    """
    从 Compass Admin 获取实验运行配置。

    Args:
        ais_exp_id: 实验 ID，来自环境变量 AIP_EXP_ID
        ais_run_id: Run ID，来自环境变量 AIS_RUN_ID

    Returns:
        包含实验配置的 dict，结构如下：
        {
            "data": {
                "training_config_list": "[{\"file_content\": \"...yaml...\"}]",  # JSON 字符串
                "dataset_list": "[{\"repo_name\": \"...\", \"version\": \"...\", ...}]",  # JSON 字符串
                "base_model": {
                    "ais_model_id": "39614",
                    "ais_version_id": "64560",
                },
                "output_model": {
                    "path": "/home/work/exports/model_name",
                    "version_name": "v1.0",
                },
                "ais_project_id": "100476",
            }
        }
    """
    path = f"/experiments/{ais_exp_id}/runs/{ais_run_id}"
    resp = _http_request("GET", path)

    # 解析 JSON 字符串字段
    data = resp.get("data", {})
    if "training_config_list" in data and isinstance(data["training_config_list"], str):
        data["training_config_list"] = json.loads(data["training_config_list"])
    if "dataset_list" in data and isinstance(data["dataset_list"], str):
        data["dataset_list"] = json.loads(data["dataset_list"])

    return resp


# =============================================================================
# 2. update_experiment_run
# =============================================================================

def update_experiment_run(exp_id: str, run_id: str, request: Dict[str, Any]) -> Dict[str, Any]:
    """
    更新 Compass Admin 实验状态。

    Args:
        exp_id: 实验 ID
        run_id: Run ID
        request: 请求体，结构如下：

        # 成功
        {
            "ais_experiment_id": "12345",
            "ais_experiment_run_id": "67890",
            "status": 2,  # 2=成功, 3=失败
            "completed_at": 1743000000,
            "output_models": [{
                "ais_model_id": "39614",
                "ais_model_version": "123456",  # AIS 返回的 version_id
                "checkpoint_step": 0,
            }],
        }

        # 失败
        {
            "ais_experiment_id": "12345",
            "ais_experiment_run_id": "67890",
            "status": 3,
            "completed_at": 1743000000,
        }

    Returns:
        API 响应的 dict
    """
    path = f"/experiments/{exp_id}/runs/{run_id}"
    return _http_request("POST", path, json_data=request)


# =============================================================================
# 3. prepare_datasets
# =============================================================================

# ShareGPT role 名到 OpenAI role 名的映射
_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}


def _convert_sharegpt_to_openai(jsonl_path: str) -> None:
    """
    将 ShareGPT 格式的 jsonl（from/value, conversations）原地转换为
    Compass-Tuning 期望的 OpenAI 格式（role/content, messages）。

    ShareGPT:  {"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
    OpenAI:    {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
    """
    converted_lines = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            # 找到对话列表：可能在 conversations、conversation 或 messages 中
            conv = obj.get("conversations")
            if conv is None:
                conv = obj.get("conversation")
            if conv is None:
                conv = obj.get("messages")
            if not conv:
                # 无法识别的格式，原样保留
                converted_lines.append(line)
                continue

            # 检查是否需要转换（如果已经是 role/content 格式则跳过）
            if conv and isinstance(conv[0], dict) and "role" in conv[0] and "content" in conv[0]:
                # 已经是 OpenAI 格式，只需确保 key 是 messages
                obj["messages"] = conv
                obj.pop("conversations", None)
                obj.pop("conversation", None)
                converted_lines.append(json.dumps(obj, ensure_ascii=False))
                continue

            # 转换 from/value → role/content
            messages = []
            for turn in conv:
                raw_role = turn.get("from", "user")
                role = _ROLE_MAP.get(raw_role, raw_role)
                content = turn.get("value", "")
                messages.append({"role": role, "content": content})

            obj["messages"] = messages
            obj.pop("conversations", None)
            obj.pop("conversation", None)
            converted_lines.append(json.dumps(obj, ensure_ascii=False))

    with open(jsonl_path, "w", encoding="utf-8") as f:
        f.write("\n".join(converted_lines) + "\n")

    log.info(f"Converted {len(converted_lines)} examples to OpenAI format: {jsonl_path}")


def prepare_datasets(
    exp_config: Dict[str, Any],
    data_dir: Path = DATA_DIR,
    task_type: str = "sft",
):
    """
    下载数据集到 data_dir/{repo_name}/{config}_{split}.jsonl。

    SFT 模式：合并所有 jsonl 为一个文件并返回路径 (str)。
    CPT 模式：不合并，返回各数据集路径及比例 (dict)，供逐个分词后
              生成 Megatron data_path 交替格式 [weight, path, weight, path, ...]。

    Args:
        exp_config: get_exp_config 返回的完整 dict
        data_dir: 数据集存放目录，默认为 DATA_DIR（本地调试用）
        task_type: "sft"（默认，合并返回 str）或 "cpt"（不合并返回 dict）

    Returns:
        SFT: 合并后的 jsonl 文件路径 (str)
        CPT: {"paths": [...], "ratios": [...]} (dict)
    """
    data = exp_config.get("data", {})
    dataset_list = data.get("dataset_list", [])

    if not dataset_list:
        return {"paths": [], "ratios": []} if task_type == "cpt" else ""

    data_dir.mkdir(parents=True, exist_ok=True)

    # 收集所有 jsonl 路径及对应的 ratio
    all_jsonl_paths: List[str] = []
    all_ratios: List[Optional[float]] = []

    for ds in dataset_list:
        repo_name = ds.get("repo_name", "")
        version = ds.get("version", "")
        configs = ds.get("configs") or ["default"]
        schema_format = ds.get("schema_format", "")
        ds_ratio = ds.get("ratio", None)  # 该 dataset 的整体比例
        requested_split = str(ds.get("resolved_split") or "").strip() if len(configs) == 1 else ""

        # 为每个 repo 创建一个子目录
        repo_dir_name = repo_name.replace("/", "_")
        repo_dir = data_dir / repo_dir_name
        repo_dir.mkdir(parents=True, exist_ok=True)

        for config in configs:
            dataset = compass_load_dataset(
                repo_name,
                name=config,
                revision=version,
                token=_get_compass_admin_token(required_for="Compass dataset loading"),
            )
            # 判断是否为 DatasetDict
            target_datasets = []
            if isinstance(dataset, dict):
                if requested_split and requested_split in dataset:
                    target_datasets.append((requested_split, dataset[requested_split]))
                    log.info(
                        "Using resolved_split=%s for dataset %s config=%s",
                        requested_split,
                        repo_name,
                        config,
                    )
                elif requested_split:
                    log.warning(
                        "resolved_split=%s not found for dataset %s config=%s; falling back to train/first split",
                        requested_split,
                        repo_name,
                        config,
                    )
                if not target_datasets and "train" in dataset:
                    target_datasets.append(("train", dataset["train"]))
                elif not target_datasets:
                    first_key = list(dataset.keys())[0]
                    target_datasets.append((first_key, dataset[first_key]))
                    log.warning(f"No 'train' split found for {repo_name}, using '{first_key}' instead.")
            else:
                if requested_split and requested_split != "train":
                    log.warning(
                        "resolved_split=%s requested for non-DatasetDict dataset %s config=%s; using train",
                        requested_split,
                        repo_name,
                        config,
                    )
                target_datasets.append(("train", dataset))

            if len(configs) == 1 and target_datasets:
                ds["resolved_split"] = target_datasets[0][0]

            config_suffix = config if config != "default" else "default"
            for split_name, target_dataset in target_datasets:
                save_path = str(repo_dir / f"{config_suffix}_{split_name}.jsonl")
                target_dataset.to_json(save_path)
                log.info(
                    f"Dataset {repo_name} (config={config}, split={split_name}) "
                    f"saved to {save_path} (schema_format={schema_format})")
                # ShareGPT 格式转换为 Compass-Tuning 期望的 OpenAI 格式
                if schema_format in ("sharegpt", "sharegpt_en_thinking", "llamafactory"):
                    _convert_sharegpt_to_openai(save_path)
                all_jsonl_paths.append(save_path)
                all_ratios.append(ds_ratio)

    # ---- CPT 模式：不合并，直接返回各数据集路径+比例 ----
    if task_type == "cpt":
        # 补齐 ratio：全 None 时均分，部分 None 时分摊剩余
        if all(r is None for r in all_ratios):
            n = len(all_ratios)
            ratios = [1.0 / n] * n
        else:
            specified_total = sum(r for r in all_ratios if r is not None)
            unspecified_count = sum(1 for r in all_ratios if r is None)
            remaining = max(0.0, 1.0 - specified_total)
            default_ratio = remaining / unspecified_count if unspecified_count > 0 else 0.0
            ratios = [r if r is not None else default_ratio for r in all_ratios]
        log.info(f"CPT datasets: {len(all_jsonl_paths)} files, ratios={ratios}")
        return {"paths": all_jsonl_paths, "ratios": ratios}

    # ---- SFT 模式：合并为一个文件 ----
    merged_path = str(data_dir / "dataset.jsonl")

    if all(r is None for r in all_ratios):
        # 未指定 ratio：直接拼接所有数据集，保证每条数据都被用到
        import random
        all_lines: List[str] = []
        for fp in all_jsonl_paths:
            with open(fp, "r", encoding="utf-8") as f:
                all_lines.extend(line for line in f if line.strip())
        if len(all_jsonl_paths) > 1:
            shuffle_seed = _merged_sft_cache_shuffle_seed(exp_config)
            if shuffle_seed:
                random.Random(shuffle_seed).shuffle(all_lines)
                log.info(
                    "Final concat: deterministic pre-L1 shuffle seed=%s sources=%d",
                    shuffle_seed,
                    len(all_jsonl_paths),
                )
            else:
                random.shuffle(all_lines)
                log.info("Final concat: random pre-L1 shuffle sources=%d", len(all_jsonl_paths))
        else:
            log.info("Final concat: single source file, skip pre-L1 shuffle")
        with open(merged_path, "w", encoding="utf-8") as f:
            for line in all_lines:
                if not line.endswith("\n"):
                    line += "\n"
                f.write(line)
        log.info(f"Final concat: {len(all_jsonl_paths)} files -> {merged_path}, total {len(all_lines)} lines (no ratio, full concat)")

    else:
        # 有指定 ratio：按比例采样合并
        n = len(all_ratios)
        specified_total = sum(r for r in all_ratios if r is not None)
        unspecified_count = sum(1 for r in all_ratios if r is None)
        remaining = max(0.0, 1.0 - specified_total)
        default_ratio = remaining / unspecified_count if unspecified_count > 0 else 0.0
        ratios = [r if r is not None else default_ratio for r in all_ratios]
        _merge_jsonl_files(all_jsonl_paths, merged_path, ratios=ratios)
        log.info(f"Final merge: {len(all_jsonl_paths)} files -> {merged_path} (ratios={ratios})")

    return merged_path


def _extract_dataset_root_from_exp_config(exp_config: Dict[str, Any]) -> str:
    data = exp_config.get("data", {})
    training_config_list = data.get("training_config_list", [])
    if not isinstance(training_config_list, list) or not training_config_list:
        return ""
    first = training_config_list[0]
    if not isinstance(first, dict):
        return ""
    file_content = str(first.get("file_content") or "").strip()
    if not file_content:
        return ""
    try:
        yaml_cfg = yaml.safe_load(file_content) or {}
    except Exception:
        return ""
    if not isinstance(yaml_cfg, dict):
        return ""
    dataset_cfg = yaml_cfg.get("dataset", {})
    if not isinstance(dataset_cfg, dict):
        return ""
    return str(dataset_cfg.get("dataset_root") or "").strip()


def _extract_training_config_text(exp_config: Dict[str, Any]) -> str:
    data = exp_config.get("data", {})
    training_config_list = data.get("training_config_list", [])
    if not isinstance(training_config_list, list) or not training_config_list:
        return ""
    first = training_config_list[0]
    if not isinstance(first, dict):
        return ""
    return str(first.get("file_content") or "").strip()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _count_jsonl_rows(path: str) -> Optional[int]:
    try:
        count = 0
        last_chunk = b""
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                count += chunk.count(b"\n")
                last_chunk = chunk
        if count == 0:
            return 1 if os.path.getsize(path) > 0 else 0
        if last_chunk and not last_chunk.endswith(b"\n"):
            count += 1
        return count
    except Exception as exc:
        log.warning("Unable to count JSONL rows for %s: %s", path, exc, exc_info=True)
        return None


def _extract_experiment_run_metadata(exp_config: Dict[str, Any]) -> Dict[str, Any]:
    data = exp_config.get("data", {})
    raw = data.get("experiment_run_metadata") or {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _get_merged_sft_cache_descriptor(exp_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    metadata = _extract_experiment_run_metadata(exp_config)
    descriptor = metadata.get("sft_preprocess_cache")
    if not isinstance(descriptor, dict):
        return None
    if descriptor.get("cache_kind") != _MERGED_SFT_CACHE_KIND:
        log.info(
            "Merged SFT cache descriptor ignored: cache_kind=%s",
            descriptor.get("cache_kind"),
        )
        return None
    source_hash = str(descriptor.get("source_hash") or "").strip()
    s3_prefix = str(descriptor.get("s3_prefix") or "").strip().strip("/")
    if not source_hash or not s3_prefix:
        log.info(
            "Merged SFT cache descriptor ignored: source_hash=%s s3_prefix=%s",
            source_hash or None,
            s3_prefix or None,
        )
        return None
    return descriptor


def _merged_sft_cache_shuffle_seed(exp_config: Dict[str, Any]) -> Optional[str]:
    descriptor = _get_merged_sft_cache_descriptor(exp_config)
    if not descriptor:
        return None
    return str(descriptor.get("shuffle_seed") or descriptor.get("source_hash") or "").strip() or None


def _unique_existing_first(paths: List[Path]) -> List[Path]:
    seen: set[str] = set()
    out: List[Path] = []
    for path in paths:
        resolved = path.expanduser().resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        out.append(resolved)
    return out


def _candidate_l1_roots() -> List[Path]:
    """Return possible roots containing run_l1_tokenize.py.

    In the experiment image, pipeline files are copied flat into /home/work while
    Compass-Tuning lives under /opt/Compass-Tuning. In local/server code, the
    minimal vendored runtime lives under astrolabe-server/vendor/compass_tuning_l1.
    """
    here = Path(__file__).resolve()
    candidates: List[Path] = []

    env_root = os.environ.get("COMPASS_L1_TOKENIZE_ROOT")
    if env_root:
        candidates.append(Path(env_root))

    env_script = os.environ.get("COMPASS_L1_TOKENIZE_SCRIPT")
    if env_script:
        candidates.append(Path(env_script).expanduser().resolve().parent)

    candidates.extend([
        here.parent / "vendor" / "compass_tuning_l1",
        here.parent / "compass_tuning_l1",
        Path("/home/work/vendor/compass_tuning_l1"),
        Path("/opt/Compass-Tuning"),
    ])

    for parent in here.parents:
        candidates.append(parent / "vendor" / "compass_tuning_l1")

    return _unique_existing_first(candidates)


def _normalize_tokenizer_model(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.startswith("hf:"):
        text = text[3:]
    return text or None


def _looks_like_runtime_model_path(value: Optional[str]) -> bool:
    if value is None:
        return False
    text = str(value).strip()
    if not text:
        return False
    if "{exp_run_id}" in text or "{output_model_name}" in text:
        return True
    return text.startswith("/home/work/llm_auto_verification/experiment_runs/")


def _derive_tokenizer_family(tokenizer_model: Optional[str], model_type: Optional[str]) -> Optional[str]:
    model = _normalize_tokenizer_model(tokenizer_model)
    if model:
        leaf = model.split("/")[-1].strip().lower()
        if leaf.startswith("qwen2.5"):
            return "qwen2.5"
        if leaf.startswith("qwen3"):
            return "qwen3"
    if model_type is None:
        return None
    value = str(model_type).strip().replace("\\", "/").split("/")[-1].lower().replace("-", "_")
    if value.startswith("qwen3") or value.startswith("qwen_3"):
        return "qwen3"
    if value.startswith("qwen2_5") or value.startswith("qwen2.5") or value.startswith("qwen25"):
        return "qwen2.5"
    return None


def _artifact_tokenizer_family(artifact: Dict[str, Any]) -> Optional[str]:
    raw_family = str(artifact.get("tokenizer_family") or "").strip().lower()
    if raw_family:
        return raw_family

    preset = str(artifact.get("tokenizer_preset") or "").strip().lower()
    if preset in _TOKENIZER_FAMILY_BY_PRESET:
        return _TOKENIZER_FAMILY_BY_PRESET[preset]

    for field in ("tokenizer_model", "tokenizer_spec"):
        family = _derive_tokenizer_family(artifact.get(field), None)
        if family:
            return family
    return None


def _extract_runtime_requirements_from_exp_config(exp_config: Dict[str, Any]) -> Dict[str, Any]:
    file_content = _extract_training_config_text(exp_config)
    if not file_content:
        return {
            "tokenizer_model": None,
            "tokenizer_family": None,
            "seq_length": None,
            "dataset_root": None,
        }
    try:
        cfg = yaml.safe_load(file_content) or {}
    except Exception:
        cfg = {}
    if not isinstance(cfg, dict):
        cfg = {}

    paths = cfg.get("paths", {}) or {}
    tokenizer_cfg = cfg.get("tokenizer", {}) or {}
    dataset_cfg = cfg.get("dataset", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    model_type = paths.get("model_type")

    tokenizer_model = None
    if tokenizer_cfg.get("tokenizer_model") and not _looks_like_runtime_model_path(tokenizer_cfg.get("tokenizer_model")):
        tokenizer_model = tokenizer_cfg.get("tokenizer_model")
    elif paths.get("hf_model") and not _looks_like_runtime_model_path(paths.get("hf_model")):
        tokenizer_model = paths.get("hf_model")

    tokenizer_family = _derive_tokenizer_family(tokenizer_model, model_type)
    if tokenizer_family in _CANONICAL_TOKENIZER_MODEL_BY_FAMILY:
        tokenizer_model = _CANONICAL_TOKENIZER_MODEL_BY_FAMILY[tokenizer_family]
    else:
        tokenizer_model = _normalize_tokenizer_model(tokenizer_model)

    seq_length = dataset_cfg.get("seq_length")
    if seq_length is None:
        seq_length = model_cfg.get("seq_length")
    try:
        seq_length_int = int(seq_length) if seq_length is not None else None
    except Exception:
        seq_length_int = None

    return {
        "tokenizer_model": tokenizer_model,
        "tokenizer_family": tokenizer_family,
        "seq_length": seq_length_int,
        "dataset_root": str(dataset_cfg.get("dataset_root") or "").strip() or None,
    }


def _preprocess_seq_tag(seq_length: int) -> str:
    return f"seq{int(seq_length)}"


def _preprocess_s3_prefix(
    namespace: str,
    repo: str,
    version_seq: str,
    tokenizer_preset: str,
    config_name: str,
    split_name: str,
    seq_length: int,
) -> str:
    return (
        f"{namespace}/{repo}/{version_seq}"
        f"/megatron/{tokenizer_preset}/{_preprocess_seq_tag(seq_length)}/{config_name}/{split_name}"
    )


def _infer_branch_from_version_seq(version_seq: str) -> str:
    text = str(version_seq or "").strip()
    if not text:
        return "main"
    match = re.match(r"^(?P<branch>.+)-v\d+$", text)
    if match:
        branch = str(match.group("branch") or "").strip()
        if branch:
            return branch
    return text


def _resolve_vendored_l1_script_path() -> Path:
    env_script = os.environ.get("COMPASS_L1_TOKENIZE_SCRIPT")
    if env_script:
        return Path(env_script).expanduser().resolve()

    checked: List[str] = []
    for root in _candidate_l1_roots():
        candidate = root / "run_l1_tokenize.py"
        checked.append(str(candidate))
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "L1 tokenize script not found. Checked: " + ", ".join(checked)
    )


def _resolve_vendored_l1_config_path(config_template: str) -> Path:
    template_path = Path(config_template)
    if template_path.is_absolute():
        return template_path

    checked: List[str] = []
    for root in _candidate_l1_roots():
        candidate = root / config_template
        checked.append(str(candidate))
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"L1 tokenize config not found for {config_template!r}. Checked: "
        + ", ".join(checked)
    )


def _run_local_l1_tokenize(
    *,
    raw_data_path: str,
    output_dir: str,
    config_template: str,
    seq_length: int,
) -> None:
    script_path = _resolve_vendored_l1_script_path()
    config_path = _resolve_vendored_l1_config_path(config_template)

    cmd = [
        "python3",
        str(script_path),
        "--config",
        str(config_path),
        "--raw-data",
        raw_data_path,
        "--output-dir",
        output_dir,
        "--seq-length",
        str(int(seq_length)),
    ]
    log.info("Generating local fallback SFT cache: %s", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        cwd=str(script_path.parent),
        text=True,
        capture_output=True,
    )
    if proc.stdout:
        for line in proc.stdout.splitlines():
            log.info("[fallback-l1-stdout] %s", line)
    if proc.stderr:
        for line in proc.stderr.splitlines():
            log.warning("[fallback-l1-stderr] %s", line)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Fallback L1 tokenize failed with exit code {proc.returncode}: {proc.stderr[-500:]}"
        )


def _is_usable_preprocessed_sft_artifact(artifact: Any) -> bool:
    if not isinstance(artifact, dict):
        return False
    if artifact.get("artifact_kind") != "compass_sft_l1_cache":
        return False
    if artifact.get("status") != "ready":
        return False
    return bool(artifact.get("bin_path") and artifact.get("idx_path") and artifact.get("done_path"))


def _artifact_matches_l1_runtime_requirements(
    artifact: Dict[str, Any],
    exp_config: Dict[str, Any],
) -> bool:
    runtime = _extract_runtime_requirements_from_exp_config(exp_config)
    expected_tokenizer_family = str(runtime.get("tokenizer_family") or "").strip().lower()
    expected_seq_length = runtime.get("seq_length")

    if not expected_tokenizer_family:
        log.info("Preprocessed SFT cache not used: runtime tokenizer_family cannot be inferred")
        return False

    artifact_tokenizer_family = _artifact_tokenizer_family(artifact)
    if not artifact_tokenizer_family:
        log.info(
            "Preprocessed SFT cache not used: artifact tokenizer_family cannot be inferred "
            "(tokenizer_preset=%s tokenizer_model=%s tokenizer_spec=%s)",
            artifact.get("tokenizer_preset"),
            artifact.get("tokenizer_model"),
            artifact.get("tokenizer_spec"),
        )
        return False
    if artifact_tokenizer_family != expected_tokenizer_family:
        log.info(
            "Preprocessed SFT cache not used: tokenizer_family mismatch artifact=%s required=%s",
            artifact_tokenizer_family,
            expected_tokenizer_family,
        )
        return False

    if expected_seq_length is None:
        log.info("Preprocessed SFT cache not used: runtime seq_length cannot be inferred")
        return False
    if expected_seq_length is not None:
        try:
            artifact_seq_length = int(artifact.get("seq_length"))
        except Exception:
            artifact_seq_length = None
        if artifact_seq_length != int(expected_seq_length):
            log.info(
                "Preprocessed SFT cache not used: seq_length mismatch artifact=%s required=%s",
                artifact.get("seq_length"),
                expected_seq_length,
            )
            return False
    return True


def _extract_missing_cache_context(exp_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    data = exp_config.get("data", {})
    dataset_list = data.get("dataset_list", [])
    if not isinstance(dataset_list, list) or len(dataset_list) != 1:
        log.info("Fallback L1 cache generation skipped: expected exactly one dataset")
        return None

    dataset_info = dataset_list[0]
    if not isinstance(dataset_info, dict):
        log.info("Fallback L1 cache generation skipped: dataset_list[0] is not an object")
        return None
    artifact = dataset_info.get("preprocess_artifact")
    if _is_usable_preprocessed_sft_artifact(artifact):
        log.info("Fallback L1 cache generation skipped: usable preprocess_artifact already present")
        return None
    if isinstance(artifact, dict):
        log.info(
            "Fallback L1 cache generation will continue: preprocess_artifact is present but not usable "
            "(artifact_kind=%s status=%s has_bin=%s has_idx=%s has_done=%s)",
            artifact.get("artifact_kind"),
            artifact.get("status"),
            bool(artifact.get("bin_path")),
            bool(artifact.get("idx_path")),
            bool(artifact.get("done_path")),
        )

    configs = dataset_info.get("configs")
    if not isinstance(configs, list) or len(configs) != 1:
        log.info("Fallback L1 cache generation skipped: expected exactly one config, got %s", configs)
        return None
    config_name = str(configs[0] or "default").strip() or "default"
    split_name = str(dataset_info.get("resolved_split") or "").strip()
    if not split_name:
        log.info("Fallback L1 cache generation skipped: resolved_split missing")
        return None

    namespace = str(dataset_info.get("namespace") or "").strip()
    repo = str(dataset_info.get("repo") or dataset_info.get("repo_name") or "").strip().strip("/")
    if namespace and repo and "/" not in repo:
        repo_name = repo
    elif "/" in repo:
        ns, repo_name = repo.split("/", 1)
        namespace = namespace or ns.strip()
        repo_name = repo_name.strip()
    else:
        log.info("Fallback L1 cache generation skipped: namespace/repo cannot be inferred")
        return None
    if not namespace or not repo_name:
        log.info("Fallback L1 cache generation skipped: namespace/repo missing")
        return None

    version_seq = str(dataset_info.get("version") or "").strip()
    if not version_seq:
        log.info("Fallback L1 cache generation skipped: version_seq missing")
        return None

    runtime = _extract_runtime_requirements_from_exp_config(exp_config)
    tokenizer_family = str(runtime.get("tokenizer_family") or "").strip()
    tokenizer_model = str(runtime.get("tokenizer_model") or "").strip()
    seq_length = runtime.get("seq_length")
    dataset_root = str(runtime.get("dataset_root") or "").strip()
    if not tokenizer_family or not tokenizer_model or not seq_length or not dataset_root:
        log.info(
            "Fallback L1 cache generation skipped: runtime requirements incomplete "
            "(tokenizer_family=%s tokenizer_model=%s seq_length=%s dataset_root=%s)",
            tokenizer_family,
            tokenizer_model,
            seq_length,
            dataset_root,
        )
        return None

    tokenizer_preset = _TOKENIZER_PRESET_BY_FAMILY.get(tokenizer_family)
    config_template = _L1_CONFIG_TEMPLATE_BY_PRESET.get(tokenizer_preset or "")
    tokenizer_spec = _TOKENIZER_SPEC_BY_PRESET.get(tokenizer_preset or "", f"hf:{tokenizer_model}")
    if not tokenizer_preset or not config_template:
        log.info(
            "Fallback L1 cache generation skipped: unsupported tokenizer_family=%s tokenizer_preset=%s",
            tokenizer_family,
            tokenizer_preset,
        )
        return None

    return {
        "namespace": namespace,
        "repo": repo_name,
        "version_seq": version_seq,
        "config_name": config_name,
        "split_name": split_name,
        "tokenizer_preset": tokenizer_preset,
        "tokenizer_spec": tokenizer_spec,
        "tokenizer_model": tokenizer_model,
        "tokenizer_family": tokenizer_family,
        "seq_length": int(seq_length),
        "dataset_root": dataset_root,
        "config_template": config_template,
    }


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {uri}")
    path = uri[5:]
    bucket, _, key = path.partition("/")
    if not bucket or not key:
        raise ValueError(f"Invalid S3 URI: {uri}")
    return bucket, key


def _extract_namespace_repo_from_s3_uri(uri: str) -> tuple[str, str]:
    _, key = _parse_s3_uri(uri)
    parts = [p for p in key.split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Cannot infer namespace/repo from S3 URI: {uri}")
    return parts[0], parts[1]


def _extract_namespace_repo_from_dataset_info(
    dataset_info: Dict[str, Any],
    artifact: Dict[str, Any],
) -> tuple[str, str]:
    namespace = str(dataset_info.get("namespace") or "").strip()
    repo = str(dataset_info.get("repo") or dataset_info.get("repo_name") or "").strip().strip("/")
    if namespace and repo and "/" not in repo:
        return namespace, repo
    if "/" in repo:
        ns, repo_name = repo.split("/", 1)
        if ns.strip() and repo_name.strip():
            return ns.strip(), repo_name.strip()
    for key in ("bin_path", "idx_path", "done_path", "validation_path", "test_path"):
        uri = artifact.get(key)
        if uri:
            return _extract_namespace_repo_from_s3_uri(str(uri))
    raise ValueError("Cannot infer namespace/repo for preprocessed SFT cache credentials")


def _get_s3_temporary_credentials(
    namespace: str,
    repo: str,
    *,
    purpose: str,
    branch: Optional[str] = None,
) -> Dict[str, Any]:
    cache_key = (purpose, namespace, repo, branch or "")
    cached = _S3_TEMP_CREDENTIALS_CACHE.get(cache_key)
    if cached:
        return cached

    path = (
        f"/api/datasets/{quote(namespace, safe='')}/{quote(repo, safe='')}"
        "/s3/temporary-credentials"
    )
    payload: Dict[str, Any] = {"purpose": purpose}
    if purpose == "write":
        payload["branch"] = branch
    resp = _http_request_url("POST", f"{COMPASS_ADMIN_ROOT}{path}", payload)
    creds = resp.get("data") if isinstance(resp.get("data"), dict) else resp
    if not isinstance(creds, dict):
        raise RuntimeError(
            f"Invalid S3 temporary credentials response for {namespace}/{repo} purpose={purpose}"
        )
    required = ("endpoint_url", "region", "access_key_id", "secret_access_key")
    missing = [k for k in required if not creds.get(k)]
    if missing:
        raise RuntimeError(
            f"S3 temporary credentials response missing {missing} for {namespace}/{repo} purpose={purpose}"
        )
    _S3_TEMP_CREDENTIALS_CACHE[cache_key] = creds
    log.info(
        "Obtained temporary S3 %s credentials for %s/%s endpoint=%s expiration=%s",
        purpose,
        namespace,
        repo,
        creds.get("endpoint_url"),
        creds.get("expiration"),
    )
    return creds


def _get_s3_read_credentials(namespace: str, repo: str) -> Dict[str, Any]:
    return _get_s3_temporary_credentials(namespace, repo, purpose="read")


def _get_s3_write_credentials(namespace: str, repo: str, branch: str) -> Dict[str, Any]:
    return _get_s3_temporary_credentials(namespace, repo, purpose="write", branch=branch)


def _get_merged_cache_s3_credentials(purpose: str) -> Dict[str, Any]:
    cache_key = (purpose, "_preprocess_cache", "sft_l1_merged", "")
    cached = _S3_TEMP_CREDENTIALS_CACHE.get(cache_key)
    if cached:
        return cached

    payload: Dict[str, Any] = {"purpose": purpose}
    resp = _http_request_url(
        "POST",
        f"{COMPASS_ADMIN_ROOT}/api/datasets/preprocess-cache/s3/temporary-credentials",
        payload,
    )
    creds = resp.get("data") if isinstance(resp.get("data"), dict) else resp
    if not isinstance(creds, dict):
        raise RuntimeError(f"Invalid merged cache S3 temporary credentials response for purpose={purpose}")
    required = ("endpoint_url", "bucket", "region", "access_key_id", "secret_access_key")
    missing = [k for k in required if not creds.get(k)]
    if missing:
        raise RuntimeError(
            f"Merged cache S3 temporary credentials response missing {missing} for purpose={purpose}"
        )
    _S3_TEMP_CREDENTIALS_CACHE[cache_key] = creds
    log.info(
        "Obtained temporary S3 %s credentials for merged SFT cache endpoint=%s expiration=%s",
        purpose,
        creds.get("endpoint_url"),
        creds.get("expiration"),
    )
    return creds


def _build_s3_client(credentials: Optional[Dict[str, Any]] = None):
    config = Config(s3={"addressing_style": "path"})
    if not credentials:
        return boto3.client("s3", config=config)
    kwargs = {
        "endpoint_url": credentials["endpoint_url"],
        "region_name": credentials.get("region") or None,
        "aws_access_key_id": credentials["access_key_id"],
        "aws_secret_access_key": credentials["secret_access_key"],
        "config": config,
    }
    session_token = credentials.get("session_token")
    if session_token:
        kwargs["aws_session_token"] = session_token
    return boto3.client("s3", **kwargs)


def _download_s3_uri(
    uri: str,
    dest_path: Path,
    *,
    credentials: Optional[Dict[str, Any]] = None,
) -> None:
    bucket, key = _parse_s3_uri(uri)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    _build_s3_client(credentials).download_file(bucket, key, str(dest_path))


def _upload_s3_uri(
    local_path: Path,
    uri: str,
    *,
    credentials: Dict[str, Any],
) -> None:
    bucket, key = _parse_s3_uri(uri)
    _build_s3_client(credentials).upload_file(str(local_path), bucket, key)


def _s3_uri_exists(
    uri: str,
    *,
    credentials: Dict[str, Any],
) -> bool:
    bucket, key = _parse_s3_uri(uri)
    try:
        _build_s3_client(credentials).head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        code = exc.response.get("Error", {}).get("Code")
        if status == 404 or code in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise


def _read_s3_json_uri(
    uri: str,
    *,
    credentials: Dict[str, Any],
) -> Dict[str, Any]:
    bucket, key = _parse_s3_uri(uri)
    resp = _build_s3_client(credentials).get_object(Bucket=bucket, Key=key)
    body = resp.get("Body")
    raw = body.read() if body is not None else b"{}"
    parsed = json.loads(raw.decode("utf-8"))
    return parsed if isinstance(parsed, dict) else {}


def _register_preprocess_artifact(
    namespace: str,
    repo: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    path = (
        f"/api/datasets/{quote(namespace, safe='')}/{quote(repo, safe='')}"
        "/preprocess-artifacts/register"
    )
    return _http_request_url("POST", f"{COMPASS_ADMIN_ROOT}{path}", payload)


def _lookup_preprocess_artifact_from_backend(
    dataset_info: Dict[str, Any],
    exp_config: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    configs = dataset_info.get("configs")
    if not isinstance(configs, list) or len(configs) != 1:
        log.info(
            "Runtime preprocess lookup skipped for dataset=%s: expected exactly one config, got %s",
            dataset_info.get("repo_name", ""),
            configs,
        )
        return None

    config_name = str(configs[0] or "default").strip() or "default"
    split_name = str(dataset_info.get("resolved_split") or "").strip() or "default"
    version_seq = str(dataset_info.get("version") or "").strip()
    namespace = str(dataset_info.get("namespace") or "").strip()
    repo = str(dataset_info.get("repo") or dataset_info.get("repo_name") or "").strip().strip("/")

    if namespace and repo and "/" not in repo:
        repo_name = repo
    elif "/" in repo:
        ns, repo_name = repo.split("/", 1)
        namespace = namespace or ns.strip()
        repo_name = repo_name.strip()
    else:
        log.info(
            "Runtime preprocess lookup skipped for dataset=%s: namespace/repo cannot be inferred",
            dataset_info.get("repo_name", ""),
        )
        return None

    if not namespace or not repo_name or not version_seq:
        log.info(
            "Runtime preprocess lookup skipped for dataset=%s: namespace=%s repo=%s version=%s",
            dataset_info.get("repo_name", ""),
            namespace,
            repo_name,
            version_seq,
        )
        return None

    runtime = _extract_runtime_requirements_from_exp_config(exp_config)
    runtime_tokenizer_family = str(runtime.get("tokenizer_family") or "").strip().lower()
    runtime_seq_length = runtime.get("seq_length")
    if not runtime_tokenizer_family or runtime_seq_length is None:
        log.info(
            "Runtime preprocess lookup skipped for dataset=%s/%s version=%s config=%s split=%s: "
            "runtime tokenizer_family or seq_length missing (tokenizer_family=%s seq_length=%s)",
            namespace,
            repo_name,
            version_seq,
            config_name,
            split_name,
            runtime_tokenizer_family or None,
            runtime_seq_length,
        )
        return None

    query_params: Dict[str, Any] = {
        "config_name": config_name,
        "split_name": split_name,
        "tokenizer_family": runtime_tokenizer_family,
        "seq_length": int(runtime_seq_length),
    }

    query = urlencode(query_params)
    path = (
        f"/api/datasets/{quote(namespace, safe='')}/{quote(repo_name, safe='')}"
        f"/versions/{quote(version_seq, safe='')}/preprocess-artifacts/match"
    )
    try:
        resp = _http_request_url("GET", f"{COMPASS_ADMIN_ROOT}{path}?{query}")
    except Exception as exc:
        log.warning(
            "Runtime preprocess lookup failed for %s/%s version=%s config=%s split=%s: %s",
            namespace,
            repo_name,
            version_seq,
            config_name,
            split_name,
            exc,
        )
        return None

    artifact = resp.get("artifact") if isinstance(resp, dict) else None
    cache_key = resp.get("cache_key") if isinstance(resp, dict) else None
    if isinstance(artifact, dict):
        if cache_key:
            artifact["cache_key"] = cache_key
        dataset_info["preprocess_artifact"] = artifact
        log.info(
            "Resolved preprocessed SFT cache from backend at runtime for dataset=%s/%s "
            "version=%s cache_key=%s (tokenizer_model=%s tokenizer_family=%s seq_length=%s)",
            namespace,
            repo_name,
            version_seq,
            cache_key,
            artifact.get("tokenizer_model"),
            artifact.get("tokenizer_family"),
            artifact.get("seq_length"),
        )
        return artifact

    log.info(
        "Runtime preprocess lookup found no match for dataset=%s/%s version=%s "
        "config=%s split=%s (required tokenizer_family=%s seq_length=%s)",
        namespace,
        repo_name,
        version_seq,
        config_name,
        split_name,
        query_params.get("tokenizer_family"),
        query_params.get("seq_length"),
    )
    return None


def prepare_missing_preprocessed_sft_cache(exp_config: Dict[str, Any], raw_dataset_path: str) -> bool:
    """Generate a local L1 cache from raw dataset.jsonl, then best-effort upload/register it."""
    context = _extract_missing_cache_context(exp_config)
    if context is None:
        return False
    if not raw_dataset_path or not os.path.exists(raw_dataset_path):
        log.info(
            "Fallback L1 cache generation skipped: raw dataset path missing (%s)",
            raw_dataset_path,
        )
        return False

    dataset_root = Path(str(context["dataset_root"]))
    dataset_root.mkdir(parents=True, exist_ok=True)

    started_at = _utc_now_iso()
    t0 = time.time()
    try:
        _run_local_l1_tokenize(
            raw_data_path=raw_dataset_path,
            output_dir=str(dataset_root),
            config_template=str(context["config_template"]),
            seq_length=int(context["seq_length"]),
        )
    except Exception as exc:
        log.warning(
            "Fallback L1 cache generation failed; training will fall back to runtime L1: %s",
            exc,
            exc_info=True,
        )
        return False
    elapsed_seconds = max(time.time() - t0, 0.0)
    finished_at = _utc_now_iso()

    required_local = {
        "bin_path": dataset_root / _L1_BIN_FILENAME,
        "idx_path": dataset_root / _L1_IDX_FILENAME,
        "done_path": dataset_root / _L1_DONE_FILENAME,
    }
    for path in required_local.values():
        if not path.is_file():
            raise FileNotFoundError(f"Fallback L1 cache generation missing expected file: {path}")
    row_count = _count_jsonl_rows(raw_dataset_path)

    log.info(
        "Prepared local fallback SFT cache for %s/%s config=%s split=%s seq_length=%s rows=%s in %.1fs",
        context["namespace"],
        context["repo"],
        context["config_name"],
        context["split_name"],
        context["seq_length"],
        row_count,
        elapsed_seconds,
    )

    try:
        branch = _infer_branch_from_version_seq(str(context["version_seq"]))
        write_creds = _get_s3_write_credentials(
            str(context["namespace"]),
            str(context["repo"]),
            branch,
        )
        s3_prefix = _preprocess_s3_prefix(
            str(context["namespace"]),
            str(context["repo"]),
            str(context["version_seq"]),
            str(context["tokenizer_preset"]),
            str(context["config_name"]),
            str(context["split_name"]),
            int(context["seq_length"]),
        )
        artifact_paths = {
            "bin_path": f"s3://{write_creds['bucket']}/{s3_prefix}/{_L1_BIN_FILENAME}",
            "idx_path": f"s3://{write_creds['bucket']}/{s3_prefix}/{_L1_IDX_FILENAME}",
            "done_path": f"s3://{write_creds['bucket']}/{s3_prefix}/{_L1_DONE_FILENAME}",
        }
        optional_local = {
            "validation_path": dataset_root / _L1_VALIDATION_FILENAME,
            "test_path": dataset_root / _L1_TEST_FILENAME,
        }
        if optional_local["validation_path"].is_file():
            artifact_paths["validation_path"] = (
                f"s3://{write_creds['bucket']}/{s3_prefix}/{_L1_VALIDATION_FILENAME}"
            )
        if optional_local["test_path"].is_file():
            artifact_paths["test_path"] = f"s3://{write_creds['bucket']}/{s3_prefix}/{_L1_TEST_FILENAME}"

        for key, src_path in required_local.items():
            dest_uri = artifact_paths[key]
            log.info("Uploading fallback SFT cache %s -> %s", src_path, dest_uri)
            _upload_s3_uri(src_path, dest_uri, credentials=write_creds)
        for key, src_path in optional_local.items():
            dest_uri = artifact_paths.get(key)
            if dest_uri:
                log.info("Uploading optional fallback SFT cache %s -> %s", src_path, dest_uri)
                _upload_s3_uri(src_path, str(dest_uri), credentials=write_creds)

        payload = {
            "version_seq": context["version_seq"],
            "tokenizer_preset": context["tokenizer_preset"],
            "tokenizer_spec": context["tokenizer_spec"],
            "tokenizer_model": context["tokenizer_model"],
            "tokenizer_family": context["tokenizer_family"],
            "seq_length": context["seq_length"],
            "config_name": context["config_name"],
            "split_name": context["split_name"],
            "artifact_kind": "compass_sft_l1_cache",
            "impl": "experiment_auto_compass_run_l1_tokenize",
            "config_template": context["config_template"],
            "bin_path": artifact_paths["bin_path"],
            "idx_path": artifact_paths["idx_path"],
            "done_path": artifact_paths["done_path"],
            "validation_path": artifact_paths.get("validation_path"),
            "test_path": artifact_paths.get("test_path"),
            "bin_size_bytes": required_local["bin_path"].stat().st_size,
            "idx_size_bytes": required_local["idx_path"].stat().st_size,
            "done_size_bytes": required_local["done_path"].stat().st_size,
            "validation_size_bytes": optional_local["validation_path"].stat().st_size
            if optional_local["validation_path"].is_file() else None,
            "test_size_bytes": optional_local["test_path"].stat().st_size
            if optional_local["test_path"].is_file() else None,
            "row_count": row_count,
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_seconds": elapsed_seconds,
            "updated_at": finished_at,
        }
        resp = _register_preprocess_artifact(str(context["namespace"]), str(context["repo"]), payload)
        log.info(
            "Registered fallback SFT cache for %s/%s cache_key=%s branch=%s",
            context["namespace"],
            context["repo"],
            resp.get("cache_key") if isinstance(resp, dict) else None,
            branch,
        )
    except Exception as exc:
        log.warning(
            "Fallback L1 cache prepared locally but failed to persist to S3/backend: %s",
            exc,
            exc_info=True,
        )

    return True


def _merged_cache_uri(descriptor: Dict[str, Any], filename: str, credentials: Dict[str, Any]) -> str:
    bucket = str(credentials.get("bucket") or "").strip()
    prefix = str(descriptor.get("s3_prefix") or "").strip().strip("/")
    if not bucket or not prefix:
        raise ValueError("Merged SFT cache descriptor/credentials missing bucket or s3_prefix")
    return f"s3://{bucket}/{prefix}/{filename}"


def _merged_cache_runtime_matches(descriptor: Dict[str, Any], exp_config: Dict[str, Any]) -> bool:
    runtime = _extract_runtime_requirements_from_exp_config(exp_config)
    runtime_family = str(runtime.get("tokenizer_family") or "").strip().lower()
    runtime_seq = runtime.get("seq_length")
    descriptor_family = str(descriptor.get("tokenizer_family") or "").strip().lower()
    try:
        descriptor_seq = int(descriptor.get("seq_length"))
    except Exception:
        descriptor_seq = None
    if not runtime_family or runtime_seq is None:
        log.info(
            "Merged SFT cache skipped: runtime requirements incomplete tokenizer_family=%s seq_length=%s",
            runtime_family or None,
            runtime_seq,
        )
        return False
    if descriptor_family != runtime_family or descriptor_seq != int(runtime_seq):
        log.info(
            "Merged SFT cache skipped: descriptor/runtime mismatch "
            "descriptor_family=%s runtime_family=%s descriptor_seq=%s runtime_seq=%s",
            descriptor_family,
            runtime_family,
            descriptor_seq,
            runtime_seq,
        )
        return False
    return True


def prepare_merged_preprocessed_sft_cache(exp_config: Dict[str, Any]) -> bool:
    """Download an experiment-level merged SFT L1 cache into dataset_root when ready."""
    descriptor = _get_merged_sft_cache_descriptor(exp_config)
    if descriptor is None:
        return False
    source_hash = str(descriptor.get("source_hash") or "").strip()
    s3_prefix = str(descriptor.get("s3_prefix") or "").strip()
    log.info("Checking merged SFT cache: source_hash=%s s3_prefix=%s", source_hash, s3_prefix)

    if not _merged_cache_runtime_matches(descriptor, exp_config):
        return False

    dataset_root = _extract_dataset_root_from_exp_config(exp_config)
    if not dataset_root:
        log.info("Merged SFT cache miss: source_hash=%s reason=missing_dataset_root", source_hash)
        return False

    try:
        credentials = _get_merged_cache_s3_credentials("read")
    except Exception as exc:
        log.warning(
            "Merged SFT cache miss: source_hash=%s reason=credential_failed error=%s",
            source_hash,
            exc,
            exc_info=True,
        )
        return False
    manifest_uri = _merged_cache_uri(descriptor, _L1_MANIFEST_FILENAME, credentials)
    required = {
        _L1_BIN_FILENAME: _merged_cache_uri(descriptor, _L1_BIN_FILENAME, credentials),
        _L1_IDX_FILENAME: _merged_cache_uri(descriptor, _L1_IDX_FILENAME, credentials),
        _L1_DONE_FILENAME: _merged_cache_uri(descriptor, _L1_DONE_FILENAME, credentials),
    }
    optional = {
        _L1_VALIDATION_FILENAME: _merged_cache_uri(descriptor, _L1_VALIDATION_FILENAME, credentials),
        _L1_TEST_FILENAME: _merged_cache_uri(descriptor, _L1_TEST_FILENAME, credentials),
    }

    try:
        if not _s3_uri_exists(manifest_uri, credentials=credentials):
            log.info("Merged SFT cache miss: source_hash=%s reason=manifest_missing manifest=%s", source_hash, manifest_uri)
            return False
        for filename, uri in required.items():
            if not _s3_uri_exists(uri, credentials=credentials):
                log.info(
                    "Merged SFT cache miss: source_hash=%s reason=required_file_missing file=%s uri=%s",
                    source_hash,
                    filename,
                    uri,
                )
                return False

        manifest = _read_s3_json_uri(manifest_uri, credentials=credentials)
        manifest_hash = str(manifest.get("source_hash") or "").strip()
        manifest_family = str(manifest.get("tokenizer_family") or "").strip().lower()
        try:
            manifest_seq = int(manifest.get("seq_length"))
        except Exception:
            manifest_seq = None
        if (
            manifest_hash != source_hash
            or manifest_family != str(descriptor.get("tokenizer_family") or "").strip().lower()
            or manifest_seq != int(descriptor.get("seq_length"))
        ):
            log.info(
                "Merged SFT cache miss: source_hash=%s reason=manifest_mismatch "
                "manifest_hash=%s manifest_family=%s manifest_seq=%s",
                source_hash,
                manifest_hash,
                manifest_family,
                manifest_seq,
            )
            return False
    except Exception as exc:
        log.warning(
            "Merged SFT cache miss: source_hash=%s reason=lookup_failed error=%s",
            source_hash,
            exc,
            exc_info=True,
        )
        return False

    dataset_root_path = Path(dataset_root)
    dataset_root_path.mkdir(parents=True, exist_ok=True)
    downloaded_paths: List[Path] = []
    try:
        for filename, uri in required.items():
            dest = dataset_root_path / filename
            log.info("Downloading merged SFT cache %s -> %s", uri, dest)
            _download_s3_uri(uri, dest, credentials=credentials)
            downloaded_paths.append(dest)

        downloaded_optional: List[str] = []
        for filename, uri in optional.items():
            if _s3_uri_exists(uri, credentials=credentials):
                dest = dataset_root_path / filename
                log.info("Downloading optional merged SFT cache %s -> %s", uri, dest)
                _download_s3_uri(uri, dest, credentials=credentials)
                downloaded_paths.append(dest)
                downloaded_optional.append(filename)

        log.info(
            "Using merged SFT cache: source_hash=%s tokenizer_family=%s seq_length=%s files=%s optional=%s",
            source_hash,
            descriptor.get("tokenizer_family"),
            descriptor.get("seq_length"),
            sorted(required.keys()),
            downloaded_optional,
        )
    except Exception as exc:
        for path in downloaded_paths:
            try:
                if path.exists():
                    path.unlink()
            except Exception:
                log.warning("Failed to clean partially downloaded merged cache file: %s", path, exc_info=True)
        log.warning(
            "Merged SFT cache miss: source_hash=%s reason=download_failed error=%s",
            source_hash,
            exc,
            exc_info=True,
        )
        return False

    log.info("Merged SFT cache prepared in %s", dataset_root_path)
    return True


def prepare_missing_merged_preprocessed_sft_cache(exp_config: Dict[str, Any], raw_dataset_path: str) -> bool:
    """Generate and best-effort persist an experiment-level merged SFT L1 cache."""
    descriptor = _get_merged_sft_cache_descriptor(exp_config)
    if descriptor is None:
        return False
    source_hash = str(descriptor.get("source_hash") or "").strip()
    if not raw_dataset_path or not os.path.exists(raw_dataset_path):
        log.info(
            "Merged SFT fallback cache skipped: source_hash=%s reason=raw_dataset_missing path=%s",
            source_hash,
            raw_dataset_path,
        )
        return False
    if not _merged_cache_runtime_matches(descriptor, exp_config):
        return False

    runtime = _extract_runtime_requirements_from_exp_config(exp_config)
    tokenizer_family = str(runtime.get("tokenizer_family") or "").strip().lower()
    tokenizer_preset = _TOKENIZER_PRESET_BY_FAMILY.get(tokenizer_family)
    config_template = _L1_CONFIG_TEMPLATE_BY_PRESET.get(tokenizer_preset or "")
    seq_length = runtime.get("seq_length")
    dataset_root = str(runtime.get("dataset_root") or "").strip()
    if not tokenizer_preset or not config_template or seq_length is None or not dataset_root:
        log.info(
            "Merged SFT fallback cache skipped: source_hash=%s reason=runtime_incomplete "
            "tokenizer_family=%s tokenizer_preset=%s seq_length=%s dataset_root=%s",
            source_hash,
            tokenizer_family,
            tokenizer_preset,
            seq_length,
            dataset_root,
        )
        return False

    dataset_root_path = Path(dataset_root)
    dataset_root_path.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now_iso()
    t0 = time.time()
    log.info(
        "Preparing merged SFT fallback cache from raw dataset: source_hash=%s dataset_path=%s",
        source_hash,
        raw_dataset_path,
    )
    try:
        _run_local_l1_tokenize(
            raw_data_path=raw_dataset_path,
            output_dir=str(dataset_root_path),
            config_template=str(config_template),
            seq_length=int(seq_length),
        )
    except Exception as exc:
        log.warning(
            "Merged SFT fallback cache generation failed; training will fall back to runtime L1: %s",
            exc,
            exc_info=True,
        )
        return False

    elapsed_seconds = max(time.time() - t0, 0.0)
    finished_at = _utc_now_iso()
    row_count = _count_jsonl_rows(raw_dataset_path)
    required_local = {
        _L1_BIN_FILENAME: dataset_root_path / _L1_BIN_FILENAME,
        _L1_IDX_FILENAME: dataset_root_path / _L1_IDX_FILENAME,
        _L1_DONE_FILENAME: dataset_root_path / _L1_DONE_FILENAME,
    }
    for filename, path in required_local.items():
        if not path.is_file():
            raise FileNotFoundError(f"Merged fallback L1 cache missing expected file {filename}: {path}")

    try:
        credentials = _get_merged_cache_s3_credentials("write")
        artifact_uris = {
            filename: _merged_cache_uri(descriptor, filename, credentials)
            for filename in required_local
        }
        optional_local = {
            _L1_VALIDATION_FILENAME: dataset_root_path / _L1_VALIDATION_FILENAME,
            _L1_TEST_FILENAME: dataset_root_path / _L1_TEST_FILENAME,
        }
        for filename, path in optional_local.items():
            if path.is_file():
                artifact_uris[filename] = _merged_cache_uri(descriptor, filename, credentials)

        upload_order = [_L1_BIN_FILENAME, _L1_IDX_FILENAME, _L1_VALIDATION_FILENAME, _L1_TEST_FILENAME, _L1_DONE_FILENAME]
        for filename in upload_order:
            uri = artifact_uris.get(filename)
            path = required_local.get(filename) or optional_local.get(filename)
            if uri and path and path.is_file():
                log.info(
                    "Uploading merged SFT cache file %s -> %s size_bytes=%s",
                    path,
                    uri,
                    path.stat().st_size,
                )
                _upload_s3_uri(path, uri, credentials=credentials)

        file_sizes = {
            filename: path.stat().st_size
            for filename, path in {**required_local, **optional_local}.items()
            if filename in artifact_uris and path.is_file()
        }
        data = exp_config.get("data", {}) if isinstance(exp_config, dict) else {}
        manifest_path = dataset_root_path / _L1_MANIFEST_FILENAME
        manifest = {
            "cache_kind": _MERGED_SFT_CACHE_KIND,
            "version": descriptor.get("version"),
            "hash_algorithm": "sha256_hex_32",
            "hash_canonicalization": "json.dumps(sort_keys=True,separators=(',', ':'),ensure_ascii=False)",
            "hash_payload": {
                "cache_kind": _MERGED_SFT_CACHE_KIND,
                "version": descriptor.get("version"),
                "tokenizer_family": tokenizer_family,
                "seq_length": int(seq_length),
                "sources": descriptor.get("sources") or [],
            },
            "source_hash": source_hash,
            "source_count": descriptor.get("source_count"),
            "sources": descriptor.get("sources") or [],
            "tokenizer_preset": tokenizer_preset,
            "tokenizer_model": runtime.get("tokenizer_model"),
            "tokenizer_family": tokenizer_family,
            "seq_length": int(seq_length),
            "shuffle_seed": str(descriptor.get("shuffle_seed") or source_hash),
            "shuffle_algorithm": "python_random.Random(seed).shuffle",
            "config_template": config_template,
            "s3_prefix": descriptor.get("s3_prefix"),
            "files": artifact_uris,
            "file_sizes": file_sizes,
            "row_count": row_count,
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_seconds": elapsed_seconds,
            "impl": "experiment_auto_merged_compass_run_l1_tokenize",
            "producer": {
                "ais_project_id": str(data.get("ais_project_id") or os.environ.get("AIP_PROJECT_ID", "") or ""),
                "ais_experiment_id": str(data.get("ais_experiment_id") or os.environ.get("AIP_EXP_ID", "") or ""),
                "ais_experiment_run_id": str(data.get("ais_experiment_run_id") or os.environ.get("AIS_RUN_ID", "") or ""),
            },
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        manifest_uri = _merged_cache_uri(descriptor, _L1_MANIFEST_FILENAME, credentials)
        log.info(
            "Uploading merged SFT cache manifest %s -> %s size_bytes=%s",
            manifest_path,
            manifest_uri,
            manifest_path.stat().st_size,
        )
        _upload_s3_uri(manifest_path, manifest_uri, credentials=credentials)
        log.info(
            "Merged SFT cache ready: source_hash=%s manifest=%s elapsed=%.1fs rows=%s",
            source_hash,
            manifest_uri,
            elapsed_seconds,
            row_count,
        )
    except Exception as exc:
        log.warning(
            "Merged SFT cache prepared locally but failed to persist to S3: source_hash=%s error=%s",
            source_hash,
            exc,
            exc_info=True,
        )

    return True


def prepare_preprocessed_sft_cache(exp_config: Dict[str, Any]) -> bool:
    """Download a matched preprocessed SFT cache into dataset_root when present."""
    data = exp_config.get("data", {})
    dataset_list = data.get("dataset_list", [])
    if not isinstance(dataset_list, list) or len(dataset_list) != 1:
        log.info(
            "Preprocessed SFT cache not used: expected exactly one dataset, got %s",
            len(dataset_list) if isinstance(dataset_list, list) else "invalid",
        )
        return False

    dataset_info = dataset_list[0]
    if not isinstance(dataset_info, dict):
        log.info("Preprocessed SFT cache not used: dataset_list[0] is not an object")
        return False

    artifact = dataset_info.get("preprocess_artifact")
    artifact_from_backend = False
    if not isinstance(artifact, dict):
        artifact = _lookup_preprocess_artifact_from_backend(dataset_info, exp_config)
        artifact_from_backend = isinstance(artifact, dict)
    if not isinstance(artifact, dict):
        log.info(
            "Preprocessed SFT cache not used for dataset=%s config=%s split=%s: "
            "run config had no preprocess_artifact and runtime lookup found no match",
            dataset_info.get("repo_name", ""),
            dataset_info.get("configs"),
            dataset_info.get("resolved_split"),
        )
        return False
    if artifact.get("artifact_kind") != "compass_sft_l1_cache":
        log.info(
            "Preprocessed SFT cache not used: artifact_kind mismatch %s",
            artifact.get("artifact_kind"),
        )
        return False
    if artifact.get("status") != "ready":
        log.info("Preprocessed SFT cache not used: artifact status=%s", artifact.get("status"))
        return False

    required = {
        "bin_path": "tokenized.bin",
        "idx_path": "tokenized.idx",
        "done_path": "compass_tokenized.done",
    }
    if not _is_usable_preprocessed_sft_artifact(artifact):
        for key in required:
            if not artifact.get(key):
                log.warning("Preprocessed SFT cache missing %s, fallback to raw dataset path", key)
                return False

    if not _artifact_matches_l1_runtime_requirements(artifact, exp_config):
        dataset_info.pop("preprocess_artifact", None)
        if not artifact_from_backend:
            replacement = _lookup_preprocess_artifact_from_backend(dataset_info, exp_config)
            if (
                isinstance(replacement, dict)
                and _is_usable_preprocessed_sft_artifact(replacement)
                and _artifact_matches_l1_runtime_requirements(replacement, exp_config)
            ):
                artifact = replacement
            else:
                dataset_info.pop("preprocess_artifact", None)
                return False
        else:
            return False

    dataset_root = _extract_dataset_root_from_exp_config(exp_config)
    if not dataset_root:
        log.warning("Missing dataset_root in training config, fallback to raw dataset path")
        return False

    log.info(
        "Using preprocessed SFT cache for dataset=%s config=%s split=%s "
        "(tokenizer_model=%s tokenizer_family=%s seq_length=%s)",
        dataset_info.get("repo_name", ""),
        artifact.get("config_name"),
        artifact.get("split_name"),
        artifact.get("tokenizer_model"),
        artifact.get("tokenizer_family"),
        artifact.get("seq_length"),
    )

    dataset_root_path = Path(dataset_root)
    dataset_root_path.mkdir(parents=True, exist_ok=True)
    downloaded_paths: list[Path] = []
    try:
        namespace, repo = _extract_namespace_repo_from_dataset_info(dataset_info, artifact)
        credentials = _get_s3_read_credentials(namespace, repo)

        for key, filename in required.items():
            src = str(artifact[key])
            dest = dataset_root_path / filename
            log.info("Downloading preprocessed SFT cache %s -> %s", src, dest)
            _download_s3_uri(src, dest, credentials=credentials)
            downloaded_paths.append(dest)

        optional = {
            "validation_path": "validation.jsonl",
            "test_path": "test.jsonl",
        }
        for key, filename in optional.items():
            src = artifact.get(key)
            if src:
                dest = dataset_root_path / filename
                log.info("Downloading optional preprocessed SFT cache %s -> %s", src, dest)
                _download_s3_uri(str(src), dest, credentials=credentials)
                downloaded_paths.append(dest)
    except Exception as exc:
        for path in downloaded_paths:
            try:
                if path.exists():
                    path.unlink()
            except Exception:
                log.warning("Failed to clean partially downloaded cache file: %s", path, exc_info=True)
        log.warning(
            "Preprocessed SFT cache download failed for dataset=%s config=%s split=%s; "
            "falling back to raw dataset path: %s",
            dataset_info.get("repo_name", ""),
            artifact.get("config_name"),
            artifact.get("split_name"),
            exc,
            exc_info=True,
        )
        dataset_info.pop("preprocess_artifact", None)
        return False

    log.info("Preprocessed SFT cache prepared in %s", dataset_root_path)
    return True


# =============================================================================
# 4. apply_training_config
# =============================================================================

def apply_sft_training_config(exp_config: Dict[str, Any], dataset_path: str, yaml_path: Path) -> None:
    """
    从 exp_config 提取 YAML 内容，直接写入文件。

    Args:
        exp_config: get_exp_config 返回的完整 dict
        dataset_path: prepare_datasets 返回的合并后 jsonl 路径
        yaml_path: 输出路径，如 /home/work/megatron-{exp_id}-{run_id}.yaml
    """
    data = exp_config.get("data", {})
    training_config_list = data.get("training_config_list", [])

    if not training_config_list:
        raise ValueError("training_config_list is empty in exp_config")

    config_item = training_config_list[0]
    file_content = config_item.get("file_content", "")

    if not file_content:
        raise ValueError("file_content is empty in training_config_list[0]")

    # file_content 已是 YAML 格式，直接写入避免 yaml.dump 重新序列化导致的格式不一致
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w") as f:
        f.write(file_content)

    log.info(f"Training YAML config written to {yaml_path}")


# =============================================================================
# 4b. apply_cpt_training_config
# =============================================================================

def apply_cpt_training_config(
    exp_config: Dict[str, Any],
    yaml_path: Path,
) -> None:
    """
    从 exp_config 提取 CPT YAML 内容，直接写入文件。

    路径替换（hf_model / pretrained_checkpoint / data_path）已由后端
    __rewrite_megatron_cpt_config 完成，此处只需写入 file_content。

    Args:
        exp_config: get_exp_config 返回的完整 dict
        yaml_path: 输出路径，如 /home/work/cpt-{exp_id}-{run_id}.yaml
    """
    data = exp_config.get("data", {})
    training_config_list = data.get("training_config_list", [])

    if not training_config_list:
        raise ValueError("training_config_list is empty in exp_config")

    config_item = training_config_list[0]
    file_content = config_item.get("file_content", "")

    if not file_content:
        raise ValueError("file_content is empty in training_config_list[0]")

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w") as f:
        f.write(file_content)

    log.info(f"CPT Training YAML config written to {yaml_path}")


# =============================================================================
# 5. extract_pipeline_args
# =============================================================================

def extract_pipeline_args(exp_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    从 exp_config 提取传给 pipeline 的 AIS 参数。

    Args:
        exp_config: get_exp_config 返回的完整 dict

    Returns:
        {
            "ais_download_model_id": "39614",
            "ais_download_version_id": "64560",
            "ais_upload_model_id": "39614",
            "ais_upload_version_name": "v1.0",
            "ais_project": "100476",
            "hf_model_path": "/home/work/qwen3-8b",   # 用于 convert 脚本
            "output_path": "/home/work/exports/model_name",
        }
    """
    data = exp_config.get("data", {})

    base_model = data.get("base_model", {})

    output_path = data.get("output_model_path", "") or ""
    upload_checkpoints = bool(data.get("upload_checkpoints") or False)

    # 解析 experiment_run_metadata，提取 wandb 配置
    experiment_run_metadata_str = data.get("experiment_run_metadata", "{}")
    experiment_property = {}
    try:
        metadata = json.loads(experiment_run_metadata_str)
        experiment_property = metadata.get("experiment_property", {})
    except (json.JSONDecodeError, TypeError):
        pass

    wandb_api_key = experiment_property.get("wandb_api_key", "")

    result = {
        "ais_download_model_id": base_model.get("ais_model_id", ""),
        "ais_download_version_id": base_model.get("ais_version_id", ""),
        "ais_upload_model_id": base_model.get("ais_model_id", ""),
        "ais_upload_version_name": data.get("output_model_name", ""),
        "ais_project": data.get("ais_project_id", ""),
        "output_path": output_path,
        "upload_checkpoints": upload_checkpoints,
        "wandb_api_key": wandb_api_key,
    }

    return result


# =============================================================================
# 主入口（调试用）
# =============================================================================

if __name__ == "__main__":
    # cfg = get_exp_config("351525", "1616262")
    # print(cfg)
    # rsp = update_experiment_run("351525", "1616262")
    # print(rsp)
    with open("multi_card_example.yaml", "r", encoding="utf-8") as f:
        yaml_str = f.read()
    training_config_list = [
        {
            "file_name": "task.yaml",
            "content": yaml_str,
        }
    ]
    training_config_list_str = json.dumps(training_config_list)
    exp_config = {
            "data": {
                "training_config_list": training_config_list_str,  # JSON 字符串
                "dataset_list": '[{"repo_id": 245, "repo_name": "chen.zhe/safety-2.5k-trainonly", "version": "main-v0001", "configs": ["sharegpt_en_thinking"], "schema_format": "sharegpt"}]',  # JSON 字符串
                "base_model": {
                    "ais_model_id": "39614",
                    "ais_version_id": "64560",
                },
                "output_model": {
                    "path": "/home/work/exports/model_name",
                    "version_name": "v1.0",
                },
                "ais_project_id": "100476",
            }
        }
    pa = prepare_datasets(exp_config)
    print(pa)

    # apply_sft_training_config(exp_config, pa, Path("./example.yaml"))
