"""数据质量评估 - 数据集格式解析服务"""
import json
import logging
from typing import Any, Dict, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.services.dataset.schema_format_detector import infer_schema_format

logger = logging.getLogger(__name__)

# 各格式的默认字段映射
# 语法说明:
#   "field"           — 直接取该字段
#   "field1+field2"   — 拼接两个字段（用换行分隔），用于 alpaca 的 instruction+input
#   "array[role]"     — 从对话数组中提取指定 role 的第一条
#                       array 字段是 [{from/role: "xxx", value/content: "xxx"}, ...] 格式
FORMAT_FIELD_MAPPINGS: Dict[str, Dict[str, Optional[str]]] = {
    "sharegpt": {
        "instruction": "conversations[human]",
        "response": "conversations[gpt]",
        "image": "image",
    },
    "llava": {
        "instruction": "conversations[human]",
        "response": "conversations[gpt]",
        "image": "image",
    },
    "llamafactory": {
        "instruction": "conversations[human]",
        "response": "conversations[gpt]",
        "image": "image",
    },
    "alpaca": {
        "instruction": "instruction+input",
        "response": "output",
        "image": "image",
    },
    "openai": {
        "instruction": "messages[user]",
        "response": "messages[assistant]",
        "image": None,
    },
    "claude": {
        "instruction": "messages[user]",
        "response": "messages[assistant]",
        "image": None,
    },
    "gemini": {
        "instruction": "contents[user]",
        "response": "contents[model]",
        "image": None,
    },
    "preference": {
        "instruction": "chosen[user]",
        "response": "chosen[assistant]",
        "image": None,
    },
}

DEFAULT_FIELD_MAPPING: Dict[str, Optional[str]] = {
    "instruction": "instruction",
    "response": "response",
    "image": None,
}


def _infer_mapping_from_features(features: dict) -> Dict[str, Optional[str]]:
    """For unknown formats, infer a sensible field mapping from feature names."""
    keys = list(features.keys())
    if not keys:
        return dict(DEFAULT_FIELD_MAPPING)

    # If there's a 'text' field (pretrain data), map it directly
    if 'text' in keys:
        return {"text": "text"}

    # If there are 'question' + 'answer' fields (QA datasets like gsm8k)
    if 'question' in keys and 'answer' in keys:
        return {"instruction": "question", "response": "answer"}

    # If there's 'prompt' + 'completion'
    if 'prompt' in keys and 'completion' in keys:
        return {"instruction": "prompt", "response": "completion"}

    # If there's 'input' + 'output'
    if 'input' in keys and 'output' in keys:
        return {"instruction": "input", "response": "output"}

    # Fallback: map all string-type fields as-is
    mapping: Dict[str, Optional[str]] = {}
    for k, v in features.items():
        if isinstance(v, dict) and v.get("dtype") in ("string", "large_string"):
            mapping[k] = k
    return mapping if mapping else dict(DEFAULT_FIELD_MAPPING)


async def resolve_version(
    session: AsyncSession,
    dataset_version_id: Optional[int] = None,
    namespace: Optional[str] = None,
    repo_name: Optional[str] = None,
    version_seq: Optional[str] = None,
) -> tuple[Optional[DatasetVersionTb], Optional[int]]:
    """Resolve a dataset version by ID or by namespace/name/version_seq.
    Returns (version_record, repo_id).
    """
    if dataset_version_id:
        result = await session.execute(
            select(DatasetVersionTb).where(DatasetVersionTb.id == dataset_version_id)
        )
        version = result.scalar_one_or_none()
        return version, version.repo_id if version else None

    if namespace and repo_name:
        # Find repo first
        repo_result = await session.execute(
            select(DatasetRepo).where(
                DatasetRepo.namespace == namespace,
                DatasetRepo.repo_name == repo_name,
            )
        )
        repo = repo_result.scalar_one_or_none()
        if repo is None:
            return None, None

        # Find version
        query = select(DatasetVersionTb).where(DatasetVersionTb.repo_id == repo.id)
        if version_seq:
            query = query.where(DatasetVersionTb.version_seq == version_seq)
        else:
            query = (
                query.order_by(
                    DatasetVersionTb.created_at.desc(), DatasetVersionTb.id.desc()
                ).limit(1)
            )

        ver_result = await session.execute(query)
        version = ver_result.scalar_one_or_none()
        return version, repo.id

    return None, None


async def parse_dataset_format(
    session: AsyncSession,
    dataset_version_id: Optional[int] = None,
    namespace: Optional[str] = None,
    repo_name: Optional[str] = None,
    version_seq: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse dataset version to detect format and suggest field mappings.

    Can look up by dataset_version_id OR by namespace + repo_name + version_seq.
    """
    version, repo_id = await resolve_version(
        session, dataset_version_id, namespace, repo_name, version_seq,
    )
    if version is None:
        raise ValueError("Dataset version not found")

    # Parse all_configs to get features
    all_configs = version.all_configs
    if isinstance(all_configs, str):
        try:
            all_configs = json.loads(all_configs)
        except json.JSONDecodeError:
            all_configs = None

    config = None
    features = {}
    if isinstance(all_configs, list) and all_configs:
        config = all_configs[0]
        features = config.get("features", {}) if config else {}
    elif isinstance(all_configs, dict):
        config = all_configs
        features = config.get("features", {})

    schema_format = getattr(version, "schema_format", None) or None
    if not schema_format:
        schema_format = infer_schema_format(config)
        logger.info("Inferred schema_format=%s for version_id=%d", schema_format, version.id)
    else:
        logger.info("Using DB schema_format=%s for version_id=%d", schema_format, version.id)

    field_mapping = FORMAT_FIELD_MAPPINGS.get(schema_format, DEFAULT_FIELD_MAPPING) if schema_format else DEFAULT_FIELD_MAPPING

    # For unknown format, try to infer from features
    if not schema_format and features:
        field_mapping = _infer_mapping_from_features(features)

    # Detect if dataset has image fields
    has_image = any(k in features for k in ("image", "images")) if features else False

    total_rows = 0
    split_names = []
    config_name = config.get("name", "default") if config else "default"
    if config and isinstance(config.get("splits"), list):
        for split in config["splits"]:
            if isinstance(split, dict):
                total_rows += split.get("num_examples", 0)
                if "name" in split:
                    split_names.append(split["name"])
    if total_rows == 0 and hasattr(version, 'num_rows') and version.num_rows:
        total_rows = version.num_rows

    return {
        "schema_format": schema_format,
        "field_mapping": dict(field_mapping),
        "features": features,
        "total_rows": total_rows,
        "dataset_version_id": version.id,
        "dataset_repo_id": repo_id,
        "config_name": config_name,
        "splits": split_names,
        "has_image": has_image,
    }
