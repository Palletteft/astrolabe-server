from datetime import datetime, timezone, timedelta
import asyncio
import hashlib
import json
import os
import re
import uuid
import logging
from typing import Any, Dict, List, Optional
from pathlib import PurePosixPath
from ruamel.yaml import YAML
import io
from app.services.experiments.megatron_config_validator import MegatronConfigValidator, \
    normalize_megatron_checkpoint_config, nullify_exclusive_train_duration
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.experiment_run import (
    EXPERIMENT_RUN_TS_SENTINEL,
    ExperimentRun,
    ExperimentRunStatus,
    experiment_run_queue_state,
    experiment_run_status_for_api,
    experiment_run_ts_for_api,
    experiment_run_ts_is_pending,
)
from app.infra.db.models.framework import Framework
from app.repositories.experiment_run_repository import ExperimentRunRepository
from app.repositories.experiment_repository import ExperimentRepository
from app.repositories.framework_repository import FrameworkRepository
from app.infra.db.models.model_version import ModelVersion
from app.repositories.model_version_repository import ModelVersionRepository
from app.repositories.model_repo_repository import ModelRepoRepository
from app.repositories.registered_model_repository import RegisteredModelRepository
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.repositories.user_repository import UserRepository
from app.infra.config import settings
from app.core.exceptions import AppException
from app.utils.llama_factory_preflight import collect_llama_factory_preflight_from_yaml_text
from app.utils.preprocess_cache_utils import (
    canonical_tokenizer_model_for_model_type,
    derive_tokenizer_family,
    extract_l1_runtime_requirements_from_yaml_text,
)
from app.utils.preprocess_artifact_utils import find_best_matching_preprocess_artifact
from app.utils.json_utils import get_configs_list_from_all_configs, parse_json_field
from app.schemas.experiment import (
    BaseModelDetail,
    CreateExperimentRunRequest,
    CreateExperimentRunResponse,
    DatasetInfo,
    ExperimentConfigInput,
    ExperimentRunDetail,
    ExperimentRunDetailResponse,
    LlamaFactoryPreflightResult,
    OutputModelInput,
    StopExperimentRunResponse,
    UpdateExperimentRunRequest,
    UpdateExperimentRunResponse,
    UpdateRunNoteResponse,
    ValidateConfigResponse,
    llama_factory_preflight_dict_to_result,
)

logger = logging.getLogger(__name__)
EXPERIMENT_ASYNC_LOG_KEY = "experiment_async_submission"


class ExperimentRunDispatchCommitError(RuntimeError):
    """AIS run was created, but the local queued run could not be marked submitted."""

    def __init__(self, *, run_id: int, ais_run_id: str, reason: Optional[str] = None):
        self.run_id = int(run_id)
        self.ais_run_id = str(ais_run_id)
        self.reason = reason or ""
        message = f"Failed to persist AIS run id after dispatch: run_id={run_id}, ais_run_id={ais_run_id}"
        if self.reason:
            message = f"{message}; reason={self.reason}"
        super().__init__(message)


class ExperimentRunDispatchNonRetryableError(RuntimeError):
    """AIS rejected the run with a deterministic business error; retrying will not help."""


_NON_RETRYABLE_AIS_CREATE_CODES = {"2200106"}
_NON_RETRYABLE_AIS_CREATE_MESSAGE_PARTS = (
    "run name exists",
    "conflicts about run name",
)


def _is_non_retryable_ais_create_error(*, code: object = None, message: str = "", raw: str = "") -> bool:
    code_text = str(code or "").strip()
    combined = f"{message}\n{raw}".lower()
    if code_text in _NON_RETRYABLE_AIS_CREATE_CODES:
        return True
    if any(part in combined for part in _NON_RETRYABLE_AIS_CREATE_MESSAGE_PARTS):
        return True
    match = re.search(r"['\"]?code['\"]?\s*:\s*['\"]?(\d+)['\"]?", raw)
    return bool(match and match.group(1) in _NON_RETRYABLE_AIS_CREATE_CODES)

_SFT_MERGED_CACHE_KIND = "merged_sft_l1_cache"
_SFT_MERGED_CACHE_VERSION = "v1"


def _resolve_preprocessed_sft_split_name(splits: object) -> Optional[str]:
    """Match the raw SFT dataset loader: prefer train, otherwise use the first split."""
    if not isinstance(splits, list):
        return None

    split_names: list[str] = []
    for split in splits:
        if not isinstance(split, dict):
            continue
        split_name = str(split.get("name") or "default").strip() or "default"
        split_names.append(split_name)

    if not split_names:
        return None
    if "train" in split_names:
        return "train"
    return split_names[0]


def _normalise_sft_cache_source_file(file_item: object) -> Dict[str, Any]:
    if not isinstance(file_item, dict):
        return {}
    result: Dict[str, Any] = {}
    for key in ("s3_path", "content_hash", "filename", "type"):
        value = file_item.get(key)
        if value is not None and str(value).strip():
            result[key] = str(value).strip()
    size_bytes = file_item.get("size_bytes")
    if size_bytes is not None:
        try:
            result["size_bytes"] = int(size_bytes)
        except (TypeError, ValueError):
            result["size_bytes"] = str(size_bytes)
    return result


def _extract_sft_cache_source_files(config: Dict[str, Any], split_name: str) -> List[Dict[str, Any]]:
    splits = config.get("splits") or []
    if not isinstance(splits, list):
        return []
    for split in splits:
        if not isinstance(split, dict):
            continue
        name = str(split.get("name") or "default").strip() or "default"
        if name != split_name:
            continue
        files = split.get("files") or split.get("data_files") or []
        if not isinstance(files, list):
            return []
        normalised = [
            file_info
            for file_info in (_normalise_sft_cache_source_file(item) for item in files)
            if file_info.get("s3_path")
        ]
        return normalised
    return []


def _hash_sft_merged_cache_source_payload(payload: Dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def _build_sft_merged_cache_s3_prefix(
    *,
    tokenizer_family: str,
    seq_length: int,
    source_hash: str,
) -> str:
    family = str(tokenizer_family or "").strip().strip("/") or "unknown"
    return (
        f"_preprocess_cache/sft_l1/merged/{_SFT_MERGED_CACHE_VERSION}"
        f"/{family}/seq{int(seq_length)}/{source_hash}"
    )


def _is_llama_factory_style_framework(framework_name: str) -> bool:
    n = (framework_name or "").lower().replace("-", "_")
    return "compass_factory" in n or "llama_factory" in n


_ruamel_yaml = YAML()
_ruamel_yaml.preserve_quotes = True
_ruamel_yaml.width = 4096
# 缩进配置，保证列表缩进和前端输入一致
_ruamel_yaml.indent(mapping=2, sequence=4, offset=2)
# 强制将 None 渲染为字符串 'null'
def represent_none(self, data):
    return self.represent_scalar(u'tag:yaml.org,2002:null', u'null')

_ruamel_yaml.representer.add_representer(type(None), represent_none)

# model_repo_name → paths.model_type 映射（与前端保持一致）
_MEGATRON_MODEL_TYPE_MAP: dict[str, str] = {
    'Qwen3-0.6B': 'qwen3_600m', 'Qwen3-0.6B-Base': 'qwen3_600m',
    'Qwen3-1.7B': 'qwen3_1p7b', 'Qwen3-1.7B-Base': 'qwen3_1p7b',
    'Qwen3-4B': 'qwen3_4b', 'Qwen3-4B-Base': 'qwen3_4b',
    'Qwen3-8B': 'qwen3_8b', 'Qwen3-8B-Base': 'qwen3_8b',
    'Qwen3-14B': 'qwen3_14b', 'Qwen3-14B-Base': 'qwen3_14b',
    'Qwen3-32B': 'qwen3_32b',
    'Qwen3-30B-A3B': 'qwen3_30b_a3b', 'Qwen3-30B-A3B-Base': 'qwen3_30b_a3b',
    'Compass-1.5B': 'compass_v4_1p5b', 'Qwen3-30B-A3B-Instruct-2507': 'qwen3_30b_a3b',
    "compass-v4-dense-base": "compass_v4_1p5b", "Qwen3-4B-Thinking-2507": "qwen3_4b"
}


async def _submit_failure_analysis_task(run_id: int) -> None:
    """Submit a one-shot scheduled task for failure analysis (like dataset analysis pattern)."""
    from app.infra.db.database import AsyncSessionLocal
    from app.infra.dataset_background_environment import scheduled_task_write_env_tag
    from app.services.task_scheduler_service import ScheduledTaskService

    task_name = f"FA-{run_id}"
    try:
        async with AsyncSessionLocal() as session:
            svc = ScheduledTaskService(session)
            submitted = await svc.submit_task(
                task_name=task_name,
                task_function="failure_analysis.run",
                task_type="failure_analysis",
                description=f"Analyze failure for experiment run {run_id}",
                task_payload={"run_id": run_id},
                timeout_seconds=120,
                env_tag=scheduled_task_write_env_tag(),
                created_by="system",
                skip_if_succeeded=True,
            )
            await session.commit()
        if submitted:
            logger.info("failure_analysis scheduled: task_name=%s run_id=%d", task_name, run_id)
        else:
            logger.info("failure_analysis skipped (already succeeded): task_name=%s run_id=%d", task_name, run_id)
    except Exception:
        logger.exception("Failed to submit failure_analysis task for run_id=%d", run_id)


class ExperimentRunService:
    def __init__(self, session: AsyncSession):
        self.session = session

    def _get_megatron_model_type_from_repo(self, repo) -> Optional[str]:
        """从 model_repo 的 metadata 字段获取 megatron_model_type"""
        if not repo or not repo.repo_metadata:
            return None
        try:
            metadata = json.loads(repo.repo_metadata) if isinstance(repo.repo_metadata, str) else repo.repo_metadata
            return metadata.get("megatron_model_type")
        except (json.JSONDecodeError, TypeError):
            return None

    def _extract_output_model_path(self, metadata_str: Optional[str]) -> Optional[str]:
        """从 experiment_run_metadata JSON 字符串中提取 output_model_path"""
        if not metadata_str:
            return None
        try:
            metadata = json.loads(metadata_str)
            return metadata.get("output_model_path")
        except (json.JSONDecodeError, TypeError):
            return None

    @staticmethod
    def _gpu_required_from_metadata(metadata: dict) -> int:
        try:
            gpu_num = int(metadata.get("gpu_num") or 0)
            instances = int(metadata.get("instances") or 1)
        except (TypeError, ValueError):
            return 0
        return max(0, gpu_num) * max(0, instances)

    async def _resolve_creator_team_id(self, creator: str) -> int:
        cleaned = (creator or "").strip()
        if not cleaned:
            return 0
        user_repo = UserRepository(self.session)
        user = await user_repo.get_by_email(cleaned.lower())
        if user is None:
            user = await user_repo.get_by_user_name(cleaned)
        return int(getattr(user, "team_id", None) or 0) if user is not None else 0

    @staticmethod
    def _extract_megatron_sft_runtime_requirements(training_config_list: list[dict]) -> dict[str, object]:
        if not training_config_list:
            return {}
        file_content = str(training_config_list[0].get("file_content") or "").strip()
        if not file_content:
            return {}
        return extract_l1_runtime_requirements_from_yaml_text(file_content)

    @staticmethod
    def _complete_l1_runtime_requirements_from_model_type(
        runtime_requirements: dict[str, object],
        *,
        model_type: Optional[str],
    ) -> dict[str, object]:
        if not model_type:
            return runtime_requirements
        completed = dict(runtime_requirements)
        if not completed.get("tokenizer_model"):
            tokenizer_model = canonical_tokenizer_model_for_model_type(model_type)
            if tokenizer_model:
                completed["tokenizer_model"] = tokenizer_model
        if not completed.get("tokenizer_family"):
            completed["tokenizer_family"] = derive_tokenizer_family(
                str(completed.get("tokenizer_model") or "")
            )
        return completed

    @staticmethod
    def _find_matching_preprocess_artifact(
        version,
        *,
        dataset_label: str,
        config_name: str,
        split_name: str,
        tokenizer_model: Optional[str],
        tokenizer_family: Optional[str],
        seq_length: Optional[int],
    ) -> Optional[dict]:
        if version is None:
            logger.info(
                "Preprocessed SFT cache miss for %s config=%s split=%s: dataset version not found",
                dataset_label,
                config_name,
                split_name,
            )
            return None
        artifacts = getattr(version, "preprocess_artifacts", None)
        if not isinstance(artifacts, dict):
            logger.info(
                "Preprocessed SFT cache miss for %s config=%s split=%s: preprocess_artifacts is not an object",
                dataset_label,
                config_name,
                split_name,
            )
            return None
        required_tokenizer_family = str(tokenizer_family or "").strip().lower()
        if not required_tokenizer_family or seq_length is None:
            logger.info(
                "Preprocessed SFT cache miss for %s config=%s split=%s: "
                "runtime tokenizer_family or seq_length missing (tokenizer_family=%s seq_length=%s)",
                dataset_label,
                config_name,
                split_name,
                required_tokenizer_family or None,
                seq_length,
            )
            return None

        logger.info(
            "Checking preprocessed SFT cache for %s config=%s split=%s "
            "(required tokenizer_family=%s seq_length=%s, artifact_keys=%s)",
            dataset_label,
            config_name,
            split_name,
            required_tokenizer_family,
            seq_length,
            list(artifacts.keys()),
        )

        matched_key, matched_value = find_best_matching_preprocess_artifact(
            artifacts,
            config_name=config_name,
            split_name=split_name,
            tokenizer_model=tokenizer_model,
            tokenizer_family=tokenizer_family,
            seq_length=seq_length,
        )
        if matched_value is not None:
            logger.info(
                "Selected preprocessed artifact %s for %s config=%s split=%s "
                "(tokenizer_model=%s tokenizer_family=%s seq_length=%s updated_at=%s)",
                matched_key,
                dataset_label,
                config_name,
                split_name,
                matched_value.get("tokenizer_model"),
                matched_value.get("tokenizer_family"),
                matched_value.get("seq_length"),
                matched_value.get("updated_at"),
            )
            return matched_value
        logger.info(
            "Preprocessed SFT cache miss for %s config=%s split=%s: no artifact matched",
            dataset_label,
            config_name,
            split_name,
        )
        return None

    async def _build_dataset_list_json(
        self,
        payload: CreateExperimentRunRequest,
        runtime_requirements: dict[str, object],
    ) -> Optional[str]:
        if not payload.dataset_list:
            return None

        ds_version_repo = DatasetVersionTbRepository(self.session)
        ds_repo_repo = DatasetRepoRepository(self.session)
        dataset_dicts = []
        can_try_preprocessed_sft = (
            str(payload.task_type or "").upper() == "SFT"
            and "megatron" in (payload.framework or "").lower()
            and len(payload.dataset_list) == 1
        )
        if str(payload.task_type or "").upper() == "SFT" and "megatron" in (payload.framework or "").lower():
            logger.info(
                "Preprocessed SFT cache eligibility: dataset_count=%s can_try=%s "
                "tokenizer_model=%s tokenizer_family=%s seq_length=%s",
                len(payload.dataset_list),
                can_try_preprocessed_sft,
                runtime_requirements.get("tokenizer_model"),
                runtime_requirements.get("tokenizer_family"),
                runtime_requirements.get("seq_length"),
            )

        for d in payload.dataset_list:
            d_dict = d.model_dump()
            if d_dict.get("ratio") is None:
                d_dict.pop("ratio", None)

            ds_version = None
            ds_repo = None
            if d.repo_id and d.version:
                ds_repo = await ds_repo_repo.get_by_id(int(d.repo_id))
                ds_version = await ds_version_repo.get_by_repo_version_seq(d.repo_id, d.version)
                d_dict["schema_format"] = ds_version.schema_format if ds_version else None
            else:
                d_dict["schema_format"] = None
            if ds_repo is not None:
                d_dict["namespace"] = ds_repo.namespace

            if (
                can_try_preprocessed_sft
                and ds_version is not None
                and isinstance(d.configs, list)
                and len(d.configs) == 1
            ):
                selected_config = str(d.configs[0] or "").strip() or "default"
                config_items = get_configs_list_from_all_configs(
                    parse_json_field(getattr(ds_version, "all_configs", None))
                )
                target_cfg = None
                for cfg in config_items:
                    if not isinstance(cfg, dict):
                        continue
                    cfg_name = str(cfg.get("name") or "default").strip() or "default"
                    if cfg_name == selected_config:
                        target_cfg = cfg
                        break
                if isinstance(target_cfg, dict):
                    splits = target_cfg.get("splits") or []
                    split_name = _resolve_preprocessed_sft_split_name(splits)
                    if split_name:
                        d_dict["resolved_split"] = split_name
                        artifact = self._find_matching_preprocess_artifact(
                            ds_version,
                            dataset_label=str(d.repo_name or d.repo_id),
                            config_name=selected_config,
                            split_name=split_name,
                            tokenizer_model=None,
                            tokenizer_family=str(runtime_requirements.get("tokenizer_family") or "").strip().lower() or None,
                            seq_length=runtime_requirements.get("seq_length"),
                        )
                        if artifact is not None:
                            logger.info(
                                "Matched preprocessed SFT cache for %s config=%s split=%s "
                                "(tokenizer_model=%s tokenizer_family=%s seq_length=%s)",
                                d.repo_name or d.repo_id,
                                selected_config,
                                split_name,
                                artifact.get("tokenizer_model"),
                                artifact.get("tokenizer_family"),
                                artifact.get("seq_length"),
                            )
                            d_dict["preprocess_artifact"] = artifact
                        else:
                            logger.info(
                                "No matching preprocessed SFT cache for %s config=%s split=%s "
                                "(required tokenizer_family=%s seq_length=%s)",
                                d.repo_name or d.repo_id,
                                selected_config,
                                split_name,
                                runtime_requirements.get("tokenizer_family"),
                                runtime_requirements.get("seq_length"),
                            )
                    else:
                        logger.info(
                            "Skip preprocessed SFT cache for %s config=%s: no usable split in metadata (splits=%s)",
                            d.repo_name or d.repo_id,
                            selected_config,
                            len(splits) if isinstance(splits, list) else "invalid",
                        )
                else:
                    logger.info(
                        "Skip preprocessed SFT cache for %s: config %s not found in dataset version",
                        d.repo_name or d.repo_id,
                        selected_config,
                    )
            elif can_try_preprocessed_sft:
                logger.info(
                    "Skip preprocessed SFT cache for %s: version_found=%s configs=%s",
                    d.repo_name or d.repo_id,
                    ds_version is not None,
                    d.configs,
                )

            dataset_dicts.append(d_dict)

        return json.dumps(dataset_dicts)

    async def _build_sft_merged_cache_descriptor(
        self,
        payload: CreateExperimentRunRequest,
        runtime_requirements: dict[str, object],
    ) -> Optional[Dict[str, Any]]:
        """Build an experiment-level cache descriptor for raw-merged SFT sources.

        Dataset-level artifacts stay in ``dataset_versions_tb.preprocess_artifacts``.
        This descriptor is only metadata for an experiment-level merged cache.
        """
        if str(payload.task_type or "").upper() != "SFT" or "megatron" not in (payload.framework or "").lower():
            logger.info(
                "SFT merged cache skipped: reason=unsupported_task task_type=%s framework=%s",
                payload.task_type,
                payload.framework,
            )
            return None
        if not payload.dataset_list:
            logger.info("SFT merged cache skipped: reason=no_dataset")
            return None
        if any(d.ratio is not None for d in payload.dataset_list):
            logger.info("SFT merged cache skipped: reason=ratio_present")
            return None

        tokenizer_family = str(runtime_requirements.get("tokenizer_family") or "").strip().lower()
        seq_length_raw = runtime_requirements.get("seq_length")
        try:
            seq_length = int(seq_length_raw) if seq_length_raw is not None else None
        except (TypeError, ValueError):
            seq_length = None
        if not tokenizer_family or seq_length is None:
            logger.info(
                "SFT merged cache skipped: reason=missing_runtime tokenizer_family=%s seq_length=%s",
                tokenizer_family or None,
                seq_length_raw,
            )
            return None

        ds_version_repo = DatasetVersionTbRepository(self.session)
        ds_repo_repo = DatasetRepoRepository(self.session)
        sources: List[Dict[str, Any]] = []

        for dataset_index, dataset_item in enumerate(payload.dataset_list):
            if not dataset_item.repo_id or not dataset_item.version:
                logger.info(
                    "SFT merged cache skipped: reason=missing_dataset_identity dataset_index=%s repo_id=%s version=%s",
                    dataset_index,
                    dataset_item.repo_id,
                    dataset_item.version,
                )
                return None

            repo = await ds_repo_repo.get_by_id(int(dataset_item.repo_id))
            version = await ds_version_repo.get_by_repo_version_seq(dataset_item.repo_id, dataset_item.version)
            if repo is None or version is None:
                logger.info(
                    "SFT merged cache skipped: reason=dataset_version_not_found dataset_index=%s repo_id=%s version=%s",
                    dataset_index,
                    dataset_item.repo_id,
                    dataset_item.version,
                )
                return None

            config_items = get_configs_list_from_all_configs(
                parse_json_field(getattr(version, "all_configs", None))
            )
            config_map: Dict[str, Dict[str, Any]] = {}
            for cfg in config_items:
                if not isinstance(cfg, dict):
                    continue
                cfg_name = str(cfg.get("name") or "default").strip() or "default"
                config_map[cfg_name] = cfg

            selected_configs = dataset_item.configs or ["default"]
            if not isinstance(selected_configs, list) or not selected_configs:
                logger.info(
                    "SFT merged cache skipped: reason=missing_configs dataset=%s",
                    dataset_item.repo_name or dataset_item.repo_id,
                )
                return None

            for config_index, raw_config_name in enumerate(selected_configs):
                config_name = str(raw_config_name or "default").strip() or "default"
                config = config_map.get(config_name)
                if not isinstance(config, dict):
                    logger.info(
                        "SFT merged cache skipped: reason=config_not_found dataset=%s config=%s",
                        dataset_item.repo_name or dataset_item.repo_id,
                        config_name,
                    )
                    return None

                split_name = _resolve_preprocessed_sft_split_name(config.get("splits") or [])
                if not split_name:
                    logger.info(
                        "SFT merged cache skipped: reason=missing_split dataset=%s config=%s",
                        dataset_item.repo_name or dataset_item.repo_id,
                        config_name,
                    )
                    return None

                files = _extract_sft_cache_source_files(config, split_name)
                if not files:
                    logger.info(
                        "SFT merged cache skipped: reason=missing_source_files dataset=%s config=%s split=%s",
                        dataset_item.repo_name or dataset_item.repo_id,
                        config_name,
                        split_name,
                    )
                    return None

                sources.append({
                    "dataset_index": dataset_index,
                    "config_index": config_index,
                    "repo_id": int(dataset_item.repo_id),
                    "namespace": str(getattr(repo, "namespace", "") or "").strip(),
                    "repo_name": str(getattr(repo, "repo_name", "") or "").strip(),
                    "repo_path": str(dataset_item.repo_name or "").strip(),
                    "version_seq": str(dataset_item.version or "").strip(),
                    "config_name": config_name,
                    "resolved_split": split_name,
                    "schema_format": str(getattr(version, "schema_format", "") or "").strip(),
                    "files": files,
                })

        if len(sources) <= 1:
            logger.info(
                "SFT merged cache skipped: reason=single_source source_count=%s",
                len(sources),
            )
            return None

        hash_payload = {
            "cache_kind": _SFT_MERGED_CACHE_KIND,
            "version": _SFT_MERGED_CACHE_VERSION,
            "tokenizer_family": tokenizer_family,
            "seq_length": seq_length,
            "sources": sources,
        }
        source_hash = _hash_sft_merged_cache_source_payload(hash_payload)
        s3_prefix = _build_sft_merged_cache_s3_prefix(
            tokenizer_family=tokenizer_family,
            seq_length=seq_length,
            source_hash=source_hash,
        )
        descriptor = {
            "cache_kind": _SFT_MERGED_CACHE_KIND,
            "version": _SFT_MERGED_CACHE_VERSION,
            "source_hash": source_hash,
            "source_count": len(sources),
            "sources": sources,
            "tokenizer_family": tokenizer_family,
            "seq_length": seq_length,
            "s3_prefix": s3_prefix,
            "s3_uri_prefix": f"s3://{settings.s3_bucket_name}/{s3_prefix}",
            "shuffle_seed": source_hash,
        }
        logger.info(
            "SFT merged cache descriptor built: source_count=%s source_hash=%s "
            "tokenizer_family=%s seq_length=%s s3_prefix=%s",
            len(sources),
            source_hash,
            tokenizer_family,
            seq_length,
            s3_prefix,
        )
        return descriptor

    @staticmethod
    def _get_base_model_from_snapshot(base_model_snapshot: Optional[str]) -> Optional[BaseModelDetail]:
        """从 base_model_snapshot JSON 中解析基础模型信息"""
        if not base_model_snapshot:
            return None
        try:
            items = json.loads(base_model_snapshot)
            if not isinstance(items, list) or not items:
                return None
            item = items[0]
            if not isinstance(item, dict) or not item.get("id"):
                return None
            return BaseModelDetail(
                registered_model_id=item.get("registered_model_id"),
                registered_model_name=item.get("registered_model_name"),
                ais_model_id=str(item["id"]),
                ais_version_id=None,
                base_model_path=None,
                version_name=item.get("name"),
            )
        except Exception:
            return None

    async def _get_base_model_from_snapshot_with_db(self, base_model_snapshot: Optional[str]) -> Optional[BaseModelDetail]:
        """从 base_model_snapshot 解析 model_version id，查表获取完整信息；新数据直接从 snapshot 读取"""
        if not base_model_snapshot:
            return None
        try:
            items = json.loads(base_model_snapshot)
            if not isinstance(items, list) or not items:
                return None
            item = items[0]
            if not isinstance(item, dict) or not item.get("id"):
                return None
        except Exception:
            return None

        # 新格式 snapshot 已包含完整字段，直接读取
        if item.get("ais_model_id") or item.get("ais_model_version_id") or item.get("base_model_path"):
            return BaseModelDetail(
                registered_model_id=item.get("registered_model_id"),
                registered_model_name=item.get("registered_model_name"),
                ais_model_id=item.get("ais_model_id"),
                ais_version_id=item.get("ais_model_version_id"),
                base_model_path=item.get("base_model_path"),
                version_name=item.get("name"),
            )

        # 兼容旧格式：用 id 查 model_version 表
        mv_repo = ModelVersionRepository(self.session)
        base_mv = await mv_repo.get_by_id(item["id"])
        if base_mv is None:
            return BaseModelDetail(
                registered_model_id=item.get("registered_model_id"),
                registered_model_name=item.get("registered_model_name"),
                ais_model_id=None,
                ais_version_id=None,
                base_model_path=None,
                version_name=item.get("name"),
            )

        registered_model_name = item.get("registered_model_name")
        if base_mv.registered_model_id and not registered_model_name:
            rm_repo = RegisteredModelRepository(self.session)
            registered_model = await rm_repo.get_by_id(base_mv.registered_model_id)
            registered_model_name = registered_model.name if registered_model else None

        return BaseModelDetail(
            registered_model_id=base_mv.registered_model_id or None,
            registered_model_name=registered_model_name,
            ais_model_id=base_mv.ais_model_id,
            ais_version_id=base_mv.ais_model_version,
            base_model_path=base_mv.model_path,
            version_name=base_mv.model_name,
        )

    async def create_experiment_run(
        self, payload: CreateExperimentRunRequest
    ) -> CreateExperimentRunResponse:
        """
        创建实验 Run：
        1. 查找或创建 Experiment
        2. 查找或创建 ExperimentEntrypoint
        3. 创建 ExperimentRun 记录
        4. 预创建输出模型 ModelVersion 记录
        """
        exp_repo = ExperimentRepository(self.session)
        fw_repo = FrameworkRepository(self.session)
        run_repo = ExperimentRunRepository(self.session)
        mv_repo = ModelVersionRepository(self.session)

        logger.info(
            "%s event=create_received run_name=%r ais_project_id=%s ais_experiment_id=%s "
            "creator=%s framework=%s task_type=%s priority=%s",
            EXPERIMENT_ASYNC_LOG_KEY,
            payload.run_name or "",
            payload.ais_project_id,
            payload.ais_experiment_id,
            payload.creator,
            payload.framework,
            payload.task_type,
            payload.priority,
        )

        # 1. 查找 Experiment
        experiment = await exp_repo.get_by_ais_experiment_id(payload.ais_experiment_id)
        if experiment is None:
            raise ValueError(f"Experiment not found: ais_experiment_id={payload.ais_experiment_id}")

        # 2. 查找 Framework
        framework = await fw_repo.get_by_framework_name_and_type(
            framework_name=payload.framework,
            framework_type=payload.task_type,
            version=payload.entry_point_reversion,
        )
        if framework is None:
            raise ValueError(
                f"Framework not found: framework_name={payload.framework}, "
                f"type={payload.task_type}, version={payload.entry_point_reversion}"
            )

        # 3. 构建 metadata JSON
        metadata = {
            "image_address": payload.image_address,
            "suit_id": payload.suit_id,
            "file_system_id": payload.file_system_id,
            "instances": payload.instances,
            "shm": payload.shm,
        }
        if payload.output_model_path:
            metadata["output_model_path"] = payload.output_model_path

        # 解析 GPU 配置（如 "8*H100" → gpu_num=8, gpu_type="H100"）
        _SUIT_GPU_MAP: dict[str, str] = {
            'f4e6e64f-7777-4177-b019-3089446e7efd': '1*H100',
            '8d055858-aca4-4d02-ae6e-cfad8c321705': '2*H100',
            '47ca9a72-815f-4757-ae4a-d9b17b4c0947': '8*H100',
        }
        if payload.suit_id and payload.suit_id in _SUIT_GPU_MAP:
            gpu_label = _SUIT_GPU_MAP[payload.suit_id]
            parts = gpu_label.split('*', 1)
            if len(parts) == 2:
                metadata["gpu_num"] = int(parts[0])
                metadata["gpu_type"] = parts[1]

        # 4. 构建 base_model_snapshot（创建时快照，避免列表页 JOIN model_versions）
        base_model_version_id = None
        model_repo_id = 0
        base_model_snapshot_json = None
        model_repo_name = ""
        base_model_name = ""
        megatron_model_type = None
        base_registered_model_name = None
        if payload.base_model_list:
            base_model_version_id = payload.base_model_list[0].model_id
            logger.info("base_model lookup: model_id=%s from payload", base_model_version_id)
            base_mv = await mv_repo.get_by_id(base_model_version_id)
            logger.info("base_model lookup result: base_mv=%s", base_mv)
            if base_mv:
                model_repo_id = base_mv.model_repo_id
                base_model_name = base_mv.model_name or ""
                repo_repo = ModelRepoRepository(self.session)
                base_repo = await repo_repo.get_by_id(base_mv.model_repo_id)
                model_repo_name = base_repo.model_repo_name if base_repo else ""
                megatron_model_type = self._get_megatron_model_type_from_repo(base_repo)
                if base_mv.registered_model_id:
                    rm_repo = RegisteredModelRepository(self.session)
                    base_registered_model = await rm_repo.get_by_id(base_mv.registered_model_id)
                    base_registered_model_name = base_registered_model.name if base_registered_model else None
                base_model_snapshot_json = json.dumps([{
                    "id": base_mv.id,
                    "name": base_mv.model_name,
                    "registered_model_id": base_mv.registered_model_id,
                    "registered_model_name": base_registered_model_name,
                    "model_repo_id": base_mv.model_repo_id,
                    "model_repo_name": base_repo.model_repo_name if base_repo else None,
                    "ais_model_id": base_mv.ais_model_id,
                    "ais_model_version_id": base_mv.ais_model_version,
                    "base_model_path": base_mv.model_path,
                }])

        # 5. output_model_snapshot：从 request 的 output_models 构建，与之一一对应
        output_model_snapshot_json = None
        if payload.output_models:
            output_model_snapshot_json = json.dumps([
                {
                    "name": om.name,
                    "output_model_path": om.output_model_path,
                    "model_repo_id": model_repo_id,
                    "upload_checkpoints": om.upload_checkpoints,
                }
                for om in payload.output_models
            ])

        # 5.5 compass-factory / LLaMA Factory：训练 YAML 预检（与独立 preflight API 同源）
        if _is_llama_factory_style_framework(payload.framework) and payload.training_config_list:
            raw_yaml = payload.training_config_list[0].file_content or ""
            pf = collect_llama_factory_preflight_from_yaml_text(raw_yaml)
            if pf["errors"]:
                msg = "; ".join(str(e.get("message", e)) for e in pf["errors"])
                raise AppException(msg, status_code=422)

        # 5.6 Megatron 配置校验（仅 megatron 框架）
        if payload.framework and payload.framework.replace("-debug", "") == "megatron":
            if payload.training_config_list:
                validator = MegatronConfigValidator()
                validation_result = validator.validate(
                    training_config_list=payload.training_config_list,
                    task_type=payload.task_type,
                    framework=payload.framework,
                    instances=payload.instances,
                    gpu_per_node=metadata.get("gpu_num"),
                )
                if validation_result.errors:
                    error_msgs = "; ".join(e.message for e in validation_result.errors)
                    raise AppException(
                        message=f"Training config validation failed: {error_msgs}",
                        status_code=422,
                    )

        if payload.auto_eval_config:
            metadata["auto_eval_config"] = payload.auto_eval_config

        # 6.6 获取用户 WandB 配置并存储到 metadata
        wandb_config = payload.wandb_config
        if wandb_config and wandb_config.wandb_api_key:
            metadata["experiment_property"] = wandb_config.model_dump()

        raw_training_config_dicts = [c.model_dump(exclude_none=True) for c in (payload.training_config_list or [])]
        runtime_requirements = (
            self._extract_megatron_sft_runtime_requirements(raw_training_config_dicts)
            if payload.task_type == "SFT" and "megatron" in (payload.framework or "").lower()
            else {}
        )
        if payload.task_type == "SFT" and "megatron" in (payload.framework or "").lower():
            fallback_model_type = (
                megatron_model_type
                or _MEGATRON_MODEL_TYPE_MAP.get(model_repo_name)
                or _MEGATRON_MODEL_TYPE_MAP.get(base_model_name)
                or model_repo_name
                or base_model_name
            )
            runtime_requirements = self._complete_l1_runtime_requirements_from_model_type(
                runtime_requirements,
                model_type=fallback_model_type,
            )
            logger.info(
                "Megatron SFT runtime requirements resolved: tokenizer_model=%s "
                "tokenizer_family=%s seq_length=%s fallback_model_type=%s "
                "model_repo_name=%s base_model_name=%s",
                runtime_requirements.get("tokenizer_model"),
                runtime_requirements.get("tokenizer_family"),
                runtime_requirements.get("seq_length"),
                fallback_model_type,
                model_repo_name,
                base_model_name,
            )

        gpu_required = self._gpu_required_from_metadata(metadata)
        if gpu_required <= 0:
            raise AppException("GPU requirement cannot be resolved from suit_id and instances", status_code=422)

        team_id = await self._resolve_creator_team_id(payload.creator)
        if team_id <= 0:
            raise AppException("Creator must belong to a team before submitting experiments", status_code=400)

        metadata["resource_queue"] = {
            "gpu_required": gpu_required,
            "dispatch_context": {
                "model_repo_name": model_repo_name,
                "megatron_model_type": megatron_model_type,
            },
        }

        # 6. 序列化 training_config 模板。真实 AIS run id 尚未生成，调度提交成功后会再 rewrite。
        training_config_json = json.dumps(raw_training_config_dicts)

        # 6.6 序列化 dataset_list（附带 schema_format，以及单 dataset/subset/split 命中的预处理 artifact）
        dataset_list_json = await self._build_dataset_list_json(payload, runtime_requirements)
        sft_preprocess_cache = await self._build_sft_merged_cache_descriptor(payload, runtime_requirements)
        if sft_preprocess_cache is not None:
            metadata["sft_preprocess_cache"] = sft_preprocess_cache

        # 7. 创建内部 ExperimentRun 队列记录；AIS 提交由 experiment_queue.dispatch 定时任务完成。
        now = datetime.now()
        run = await run_repo.create(ExperimentRun(
            ais_project_id=payload.ais_project_id,
            ais_experiment_id=payload.ais_experiment_id,
            ais_experiment_run_id="",
            experiment_id=experiment.id,
            entrypoint_id=framework.id,
            experiment_run_name=payload.run_name or "",
            run_description=payload.run_description or "",
            dataset_list=dataset_list_json,
            training_config_list=training_config_json,
            base_model_snapshot=base_model_snapshot_json,
            output_model_snapshot=output_model_snapshot_json,
            creator=payload.creator,
            experiment_run_status=int(ExperimentRunStatus.QUEUED),
            started_at=EXPERIMENT_RUN_TS_SENTINEL,
            completed_at=EXPERIMENT_RUN_TS_SENTINEL,
            experiment_run_metadata=json.dumps(metadata),
            team_id=team_id,
            priority=int(payload.priority or 10),
            queued_at=now,
            gpu_allocation_detail=None,
            updated_at=now,
        ))

        logger.info(
            "%s event=queued run_id=%s run_name=%r ais_project_id=%s ais_experiment_id=%s "
            "experiment_id=%s entrypoint_id=%s creator=%s team_id=%s priority=%s gpu_required=%s",
            EXPERIMENT_ASYNC_LOG_KEY,
            run.id,
            run.experiment_run_name,
            run.ais_project_id,
            run.ais_experiment_id,
            run.experiment_id,
            run.entrypoint_id,
            run.creator,
            run.team_id,
            run.priority,
            gpu_required,
        )

        return CreateExperimentRunResponse(
            ais_experiment_id=payload.ais_experiment_id,
            ais_run_id="",
            status=int(ExperimentRunStatus.WAITING),
            output_model_ids=[],
            queue_id=run.id,
            run_id=run.id,
        )

    def _rewrite_training_config(
        self, payload: CreateExperimentRunRequest, ais_run_id: str, model_repo_name: str = "",
        megatron_model_type: Optional[str] = None, wandb_config=None,
    ) -> list[dict]:
        """对 training_config_list 执行 framework 相关的路径重写，返回 dict 列表。"""
        if not payload.training_config_list:
            return []
        # 注入共享存储绝对路径（仅 megatron 框架）
        if "megatron" in payload.framework.lower():
            if payload.task_type == "CPT":
                return self.__rewrite_megatron_cpt_config(
                    payload.training_config_list, ais_run_id, payload.dataset_list or [], model_repo_name,
                    megatron_model_type, wandb_config,
                )
            else:
                return self.__rewrite_megatron_sft_config(
                    payload.training_config_list, ais_run_id, model_repo_name,
                    megatron_model_type, wandb_config,
                )
        # LLaMA Factory / Compass Factory：注入 dataset_dir、dataset、output_dir
        if _is_llama_factory_style_framework(payload.framework):
            output_model_name = ""
            if payload.output_models:
                output_model_name = payload.output_models[0].name
            return self.__rewrite_llama_factory_config(
                payload.training_config_list, ais_run_id, payload.dataset_list or [],
                output_model_name=output_model_name,
            )
        return [c.model_dump(exclude_none=True) for c in payload.training_config_list]

    @staticmethod
    def _json_list(raw: Optional[str]) -> list:
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return []
        return parsed if isinstance(parsed, list) else []

    def _build_create_payload_from_run(self, run: ExperimentRun, framework: Framework) -> tuple[CreateExperimentRunRequest, dict]:
        metadata = json.loads(run.experiment_run_metadata or "{}")
        training_configs = [
            ExperimentConfigInput.model_validate(item)
            for item in self._json_list(run.training_config_list)
            if isinstance(item, dict)
        ]
        datasets = [
            DatasetInfo.model_validate(item)
            for item in self._json_list(run.dataset_list)
            if isinstance(item, dict) and item.get("repo_id") is not None
        ]
        output_models = [
            OutputModelInput.model_validate(item)
            for item in self._json_list(run.output_model_snapshot)
            if isinstance(item, dict) and item.get("name")
        ]
        payload = CreateExperimentRunRequest(
            ais_project_id=run.ais_project_id,
            ais_experiment_id=run.ais_experiment_id,
            framework=framework.framework_name,
            task_type=framework.type,
            entry_point_reversion=framework.version,
            creator=run.creator,
            run_name=run.experiment_run_name,
            run_description=run.run_description,
            image_address=metadata.get("image_address"),
            suit_id=metadata.get("suit_id"),
            file_system_id=metadata.get("file_system_id"),
            instances=metadata.get("instances"),
            shm=metadata.get("shm"),
            output_model_path=metadata.get("output_model_path"),
            dataset_list=datasets,
            output_models=output_models,
            training_config_list=training_configs,
            wandb_config=metadata.get("experiment_property"),
            auto_eval_config=metadata.get("auto_eval_config"),
            priority=run.priority or 10,
        )
        return payload, metadata

    async def dispatch_reserved_run(self, run_id: int) -> str:
        """提交已被调度器预留为 DISPATCHING 的 run 到 AIS。"""
        run_repo = ExperimentRunRepository(self.session)
        fw_repo = FrameworkRepository(self.session)
        run = await run_repo.get_by_id(run_id)
        if run is None:
            raise ValueError(f"ExperimentRun not found: run_id={run_id}")
        if int(run.experiment_run_status) != int(ExperimentRunStatus.DISPATCHING):
            raise ValueError(f"ExperimentRun is not dispatching: run_id={run_id}")
        framework = await fw_repo.get_by_id(run.entrypoint_id)
        if framework is None:
            raise ValueError(f"Framework not found: entrypoint_id={run.entrypoint_id}")

        payload, metadata = self._build_create_payload_from_run(run, framework)
        context = (metadata.get("resource_queue") or {}).get("dispatch_context") or {}
        model_repo_name = str(context.get("model_repo_name") or "")
        megatron_model_type = context.get("megatron_model_type")

        logger.info(
            "%s event=ais_submit_start run_id=%s run_name=%r ais_project_id=%s ais_experiment_id=%s "
            "team_id=%s priority=%s framework=%s task_type=%s entrypoint_id=%s",
            EXPERIMENT_ASYNC_LOG_KEY,
            run.id,
            run.experiment_run_name,
            run.ais_project_id,
            run.ais_experiment_id,
            run.team_id,
            run.priority,
            payload.framework,
            payload.task_type,
            run.entrypoint_id,
        )
        ais_run_id = await self._ais_create_run(payload, framework.entry_point or "", metadata)
        logger.info(
            "%s event=ais_created run_id=%s run_name=%r ais_project_id=%s ais_experiment_id=%s ais_run_id=%s",
            EXPERIMENT_ASYNC_LOG_KEY,
            run.id,
            run.experiment_run_name,
            run.ais_project_id,
            run.ais_experiment_id,
            ais_run_id,
        )

        try:
            training_config_dict = self._rewrite_training_config(
                payload,
                ais_run_id,
                model_repo_name,
                str(megatron_model_type) if megatron_model_type else None,
                payload.wandb_config,
            )

            if _is_llama_factory_style_framework(payload.framework) and training_config_dict:
                for cfg in training_config_dict:
                    fc = cfg.get("file_content", "")
                    if not fc:
                        continue
                    try:
                        y = _ruamel_yaml.load(fc)
                        if isinstance(y, dict) and y.get("output_dir"):
                            metadata["output_model_path"] = y["output_dir"]
                            break
                    except Exception:
                        pass

            training_config_json = json.dumps(training_config_dict)
            metadata_json = json.dumps(metadata)
        except Exception as exc:
            raise ExperimentRunDispatchCommitError(
                run_id=run_id,
                ais_run_id=ais_run_id,
                reason=f"prepare local dispatch data failed: {exc}",
            ) from exc

        try:
            success = await run_repo.mark_dispatch_success(
                run_id=run.id,
                ais_experiment_run_id=ais_run_id,
                training_config_json=training_config_json,
                metadata_json=metadata_json,
            )
        except Exception as exc:
            raise ExperimentRunDispatchCommitError(
                run_id=run_id,
                ais_run_id=ais_run_id,
                reason=f"persist local dispatch data failed: {exc}",
            ) from exc

        if not success:
            raise ExperimentRunDispatchCommitError(
                run_id=run_id,
                ais_run_id=ais_run_id,
                reason="local run state changed before AIS run id could be saved",
            )
        logger.info(
            "%s event=dispatch_persisted run_id=%s run_name=%r ais_project_id=%s ais_experiment_id=%s ais_run_id=%s",
            EXPERIMENT_ASYNC_LOG_KEY,
            run.id,
            run.experiment_run_name,
            run.ais_project_id,
            run.ais_experiment_id,
            ais_run_id,
        )
        return ais_run_id

    async def update_run_note(self, run_id: int, note: str) -> UpdateRunNoteResponse:
        """更新实验 Run 的笔记（存储在 experiment_run_metadata JSON 的 note 字段）"""
        run_repo = ExperimentRunRepository(self.session)
        run = await run_repo.get_by_id(run_id)
        if run is None:
            raise ValueError(f"ExperimentRun not found: run_id={run_id}")

        metadata = json.loads(run.experiment_run_metadata or "{}")
        metadata["note"] = note

        await run_repo.update_by_id(run.id, {
            "experiment_run_metadata": json.dumps(metadata),
        })
        return UpdateRunNoteResponse(run_id=run.id, note=note)

    async def validate_experiment_config(
        self, payload: CreateExperimentRunRequest,
    ) -> ValidateConfigResponse:
        """预览 config rewrite 结果，不创建 AIS run，不落库。"""
        preview_run_id = "__preview__"
        training_config_list = self._rewrite_training_config(payload, preview_run_id)
        llama_pf: LlamaFactoryPreflightResult | None = None
        if _is_llama_factory_style_framework(payload.framework) and payload.training_config_list:
            raw_yaml = payload.training_config_list[0].file_content or ""
            pf = collect_llama_factory_preflight_from_yaml_text(raw_yaml)
            llama_pf = llama_factory_preflight_dict_to_result(pf)
        return ValidateConfigResponse(
            training_config_list=training_config_list,
            llama_factory_preflight=llama_pf,
        )

    @staticmethod
    def __rewrite_llama_factory_config(
        configs: list, ais_run_id: str, dataset_list: list,
        output_model_name: str = "output",
    ) -> list[dict]:
        """LLaMA Factory / Compass Factory 配置重写。

        - dataset_dir  → /home/work/data
        - dataset      → dataset_list 中的 repo_name（与 dataset_info.json key 一致）
        - output_dir   → /home/work/llm_auto_verification/compass_factory_exp/{exp_date}/{ais_run_id}/{output_model_name}
        """
        dataset_names = [d.repo_name for d in dataset_list if d.repo_name]

        result = [c.model_dump(exclude_none=True) for c in configs]
        for config in result:
            file_content = config.get("file_content")
            if not file_content:
                continue

            try:
                yaml_cfg = _ruamel_yaml.load(file_content)
            except Exception:
                continue
            if not isinstance(yaml_cfg, dict):
                continue

            # 1. 注入 dataset_dir
            yaml_cfg["dataset_dir"] = "/home/work/data"

            # 2. 用 dataset_list 的 repo_name 覆盖 dataset 字段
            if dataset_names:
                yaml_cfg["dataset"] = ",".join(dataset_names)

            # 3. 重写 output_dir：用 output_model_name（来自前端预注册的输出模型名）作为目录名
            output_model_name_resolved = output_model_name or "output"

            buf = io.StringIO()
            _ruamel_yaml.dump(yaml_cfg, buf)
            config["file_content"] = buf.getvalue()

            # 全局替换模板变量
            config["file_content"] = config["file_content"].replace("{exp_run_id}", str(ais_run_id))
            config["file_content"] = config["file_content"].replace("{exp_date}", datetime.now().strftime("%Y%m%d"))
            config["file_content"] = config["file_content"].replace("{output_model_name}", output_model_name_resolved)

        return result

    @staticmethod
    def __rewrite_megatron_sft_config(
        configs: list, ais_run_id: str, model_repo_name: str = "",
        megatron_model_type: Optional[str] = None, wandb_config=None,
    ) -> list[dict]:
        """将 YAML file_content 中的数据路径替换为共享存储绝对路径。

        替换规则：
          - paths.hf_model              → {shared_dir}/models/{model_name}
          - paths.pretrained_checkpoint → {shared_dir}/megatron_model/{model_name}_megatron
          - dataset.dataset_root                  → {shared_dir}/models/processed/{model_name}
          - dataset.dataset_kwargs.raw_data_path   → {shared_dir}/datasets/dataset.jsonl
          - checkpoint.save / load      → {shared_dir}/checkpoints/{model_name}_{peft}
        """

        shared_dir = f"/home/work/llm_auto_verification/experiment_runs/{ais_run_id}"
        result = [c.model_dump(exclude_none=True) for c in configs]

        for config in result:
            file_content = config.get("file_content")
            if not file_content:
                continue

            try:
                yaml_cfg = _ruamel_yaml.load(file_content)
            except Exception:
                continue
            if not isinstance(yaml_cfg, dict):
                continue

            normalize_megatron_checkpoint_config(yaml_cfg)
            nullify_exclusive_train_duration(yaml_cfg)

            paths_section = yaml_cfg.get("paths", {})
            if not isinstance(paths_section, dict):
                paths_section = {}

            # 根据 megatron_model_type（优先）或 model_repo_name 映射覆盖 paths.model_type
            if megatron_model_type:
                if hasattr(paths_section, "insert"):
                    paths_section.pop("model_type", None)
                    paths_section.insert(0, "model_type", megatron_model_type)
                else:
                    paths_section["model_type"] = megatron_model_type

            # 用 model_type 或从 hf_model 推断模型名
            model_name = paths_section.get("model_type", "")
            if not model_name:
                hf_model = paths_section.get("hf_model", "")
                model_name = PurePosixPath(hf_model).name if hf_model else "model"

            # 1. paths.hf_model
            paths_section["hf_model"] = f"{shared_dir}/models/{model_name}"

            # 2. paths.pretrained_checkpoint
            paths_section["pretrained_checkpoint"] = f"{shared_dir}/megatron_model/{model_name}_megatron"
            yaml_cfg["paths"] = paths_section

            # 3. dataset.dataset_root / dataset.dataset_kwargs.raw_data_path
            dataset_section = yaml_cfg.get("dataset", {})
            if isinstance(dataset_section, dict):
                dataset_section["dataset_root"] = f"{shared_dir}/models/processed/{model_name}"
                dataset_kwargs = dataset_section.get("dataset_kwargs", {})
                if isinstance(dataset_kwargs, dict):
                    dataset_kwargs["raw_data_path"] = f"{shared_dir}/datasets/dataset.jsonl"
                    dataset_section["dataset_kwargs"] = dataset_kwargs
                yaml_cfg["dataset"] = dataset_section

            # 4. checkpoint.save / load
            ckpt_section = yaml_cfg.get("checkpoint", {})
            if isinstance(ckpt_section, dict):
                peft = paths_section.get("peft", "sft")
                ckpt_subdir = f"{model_name}_{peft}"
                ckpt_section["save"] = f"{shared_dir}/nemo_experiments/{ckpt_subdir}/checkpoints"
                ckpt_section["load"] = f"{shared_dir}/nemo_experiments/{ckpt_subdir}/checkpoints"
                yaml_cfg["checkpoint"] = ckpt_section

            # 5. peft: none 时删掉 peft 配置段，避免 full SFT 时误触发 LoRA override
            peft = paths_section.get("peft", "")
            if peft == "none" and "peft" in yaml_cfg:
                del yaml_cfg["peft"]

            # 6. WandB 配置注入：以提交的 wandb_config 为准
            logger_section = yaml_cfg.get("logger", {})
            if not isinstance(logger_section, dict):
                logger_section = {}
            wandb_keys = ("wandb_entity", "wandb_project", "wandb_exp_name", "wandb_save_dir")
            if wandb_config and wandb_config.wandb_api_key:
                for k in wandb_keys:
                    val = getattr(wandb_config, k, None)
                    if val:
                        logger_section[k] = val
                    else:
                        logger_section.pop(k, None)
            else:
                for k in wandb_keys:
                    logger_section.pop(k, None)
            yaml_cfg["logger"] = logger_section

            stream = io.StringIO()
            _ruamel_yaml.dump(yaml_cfg, stream)
            config["file_content"] = stream.getvalue()

            # 全局替换遗留的模板变量
            config["file_content"] = config["file_content"].replace("{exp_run_id}", ais_run_id)
            config["file_content"] = config["file_content"].replace("{output_model_name}", model_name)

        return result

    @staticmethod
    def __rewrite_megatron_cpt_config(
        configs: list, ais_run_id: str, dataset_list: list,
        model_repo_name: str = "",
        megatron_model_type: Optional[str] = None, wandb_config=None,
    ) -> list[dict]:
        """将 CPT YAML file_content 中的路径替换为共享存储绝对路径。

        替换规则：
          - paths.hf_model              → {shared_dir}/models/{model_name}
          - paths.pretrained_checkpoint → {shared_dir}/megatron_model/{model_name}_megatron
          - dataset.data_path           → 单数据集: {data_prefix}_text_document
                                          多数据集: [weight, path, weight, path, ...]
        """

        shared_dir = f"/home/work/llm_auto_verification/experiment_runs/{ais_run_id}"
        data_prefix = f"{shared_dir}/data/cpt/preprocessed"
        result = [c.model_dump(exclude_none=True) for c in configs]

        for config in result:
            file_content = config.get("file_content")
            if not file_content:
                continue

            try:
                yaml_cfg = _ruamel_yaml.load(file_content)
            except Exception:
                continue
            if not isinstance(yaml_cfg, dict):
                continue

            normalize_megatron_checkpoint_config(yaml_cfg)
            nullify_exclusive_train_duration(yaml_cfg)

            paths_section = yaml_cfg.get("paths", {})
            if not isinstance(paths_section, dict):
                paths_section = {}

            # 根据 megatron_model_type（优先）或 model_repo_name 映射覆盖 paths.model_type
            if megatron_model_type:
                if hasattr(paths_section, "insert"):
                    paths_section.pop("model_type", None)
                    paths_section.insert(0, "model_type", megatron_model_type)
                else:
                    paths_section["model_type"] = megatron_model_type

            model_name = paths_section.get("model_type", "")
            if not model_name:
                hf_model = paths_section.get("hf_model", "")
                model_name = PurePosixPath(hf_model).name if hf_model else "model"

            # 1. paths.hf_model
            paths_section["hf_model"] = f"{shared_dir}/models/{model_name}"

            # 2. paths.pretrained_checkpoint
            paths_section["pretrained_checkpoint"] = f"{shared_dir}/megatron_model/{model_name}_megatron"
            yaml_cfg["paths"] = paths_section

            # 3. dataset.data_path
            dataset_section = yaml_cfg.get("dataset", {})
            if not isinstance(dataset_section, dict):
                dataset_section = {}

            # 收集有 ratio 的数据集
            datasets_with_ratio = [
                d for d in dataset_list if d.ratio is not None
            ] if dataset_list else []

            if len(dataset_list) > 1 and datasets_with_ratio:
                # 多数据集：交替格式 [weight, path, weight, path, ...]
                data_path_list = []
                for i, ds in enumerate(dataset_list):
                    ratio = ds.ratio if ds.ratio is not None else 1.0 / len(dataset_list)
                    data_path_list.append(ratio)
                    data_path_list.append(f"{data_prefix}_{i}_text_document")
                dataset_section["data_path"] = data_path_list
            else:
                # 单数据集
                dataset_section["data_path"] = f"{data_prefix}_text_document"

            yaml_cfg["dataset"] = dataset_section

            # 4. checkpoint.save / load
            ckpt_section = yaml_cfg.get("checkpoint", {})
            if isinstance(ckpt_section, dict):
                ckpt_subdir = f"{model_name}_cpt"
                ckpt_section["save"] = f"{shared_dir}/nemo_experiments/{ckpt_subdir}/checkpoints"
                ckpt_section["load"] = f"{shared_dir}/nemo_experiments/{ckpt_subdir}/checkpoints"
                yaml_cfg["checkpoint"] = ckpt_section

            # 5. WandB 配置注入：以提交的 wandb_config 为准
            logger_section = yaml_cfg.get("logger", {})
            if not isinstance(logger_section, dict):
                logger_section = {}
            wandb_keys = ("wandb_entity", "wandb_project", "wandb_exp_name", "wandb_save_dir")
            if wandb_config and wandb_config.wandb_api_key:
                for k in wandb_keys:
                    val = getattr(wandb_config, k, None)
                    if val:
                        logger_section[k] = val
                    else:
                        logger_section.pop(k, None)
            else:
                for k in wandb_keys:
                    logger_section.pop(k, None)
            yaml_cfg["logger"] = logger_section

            stream = io.StringIO()
            _ruamel_yaml.dump(yaml_cfg, stream)
            config["file_content"] = stream.getvalue()

            # 全局替换遗留的模板变量
            config["file_content"] = config["file_content"].replace("{exp_run_id}", ais_run_id)
            config["file_content"] = config["file_content"].replace("{output_model_name}", model_name)

        return result

    async def _ais_login(self) -> None:
        """执行 ais login 命令"""
        try:
            proc = await asyncio.create_subprocess_exec(
                "ais", "login",
                f"--email={settings.ais_cli_email}",
                f"--token={settings.ais_cli_token}",
                f"--host={settings.ais_cli_host}",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError:
            raise RuntimeError("ais CLI not found. Please install shopee-ais: pip install shopee-ais")
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            err_msg = stderr.decode().strip() or stdout.decode().strip()
            raise RuntimeError(f"ais login failed (exit {proc.returncode}): {err_msg}")
        logger.info("ais login succeeded")

    async def _ais_create_run(
        self, payload: CreateExperimentRunRequest, entrypoint_content: str, metadata: dict
    ) -> str:
        """执行 ais training create run 命令，返回 AIS 平台分配的 run_id"""
        await self._ais_login()

        compass_admin_env = os.environ.get("env", "dev")
        entrypoint_with_env = f"COMPASS_ADMIN_ENV={compass_admin_env} {entrypoint_content}"

        cmd = [
            "ais", "training", "create", "run",
            f"--experiment={payload.ais_experiment_id}",
            f"--project={payload.ais_project_id}",
            f"--run-name={payload.run_name.lower()}",
            f"--run-description={payload.run_description or ''}",
            f"--entrypoint={entrypoint_with_env}",
        ]
        if payload.image_address:
            cmd.append(f"--image-address={payload.image_address}")
        if payload.suit_id:
            cmd.append(f"--suit={payload.suit_id}")
        if payload.file_system_id:
            cmd.append(f"--filesystem={payload.file_system_id}")
        if payload.instances:
            cmd.append(f"--instances={payload.instances}")
        if payload.shm:
            cmd.append(f"--shm={payload.shm}")
        logger.info("ais training create run cmd: %s", " ".join(cmd))
        metadata["ais_run_cmd"] = " ".join(cmd)

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError:
            raise RuntimeError("ais CLI not found. Please install shopee-ais: pip install shopee-ais")
        stdout, stderr = await proc.communicate()
        stdout_str = stdout.decode().strip()

        if proc.returncode != 0:
            err_msg = stderr.decode().strip() or stdout_str
            if _is_non_retryable_ais_create_error(message=err_msg, raw=stdout_str):
                raise ExperimentRunDispatchNonRetryableError(
                    f"ais training create run rejected: {err_msg}"
                )
            raise RuntimeError(f"ais training create run failed (exit {proc.returncode}): {err_msg}")

        # 解析 JSON 输出: {"code":200,"msg":"OK","data":{"experimentId":341433,"runId":1532822}}
        try:
            result = json.loads(stdout_str)
        except json.JSONDecodeError:
            if _is_non_retryable_ais_create_error(message=stdout_str, raw=stdout_str):
                raise ExperimentRunDispatchNonRetryableError(
                    f"ais training create run rejected: {stdout_str}"
                )
            raise RuntimeError(f"ais training create run returned invalid JSON: {stdout_str}")

        if result.get("code") != 200:
            msg = str(result.get("msg") or stdout_str)
            if _is_non_retryable_ais_create_error(code=result.get("code"), message=msg, raw=stdout_str):
                raise ExperimentRunDispatchNonRetryableError(
                    f"ais training create run rejected: {msg}"
                )
            raise RuntimeError(f"ais training create run error: {msg}")

        ais_run_id = result.get("data", {}).get("runId")
        if ais_run_id is None:
            raise RuntimeError(f"ais training create run missing runId in response: {stdout_str}")

        logger.info("ais training create run succeeded, runId=%s", ais_run_id)
        return str(ais_run_id)

    async def get_experiment_run(
        self, ais_experiment_id: str, ais_experiment_run_id: str
    ) -> ExperimentRunDetailResponse:
        """
        根据 ais_experiment_id 和 ais_experiment_run_id 获取实验运行详情。
        """
        run_repo = ExperimentRunRepository(self.session)
        run = await run_repo.get_by_ais_experiment_id_and_run_id(ais_experiment_id, ais_experiment_run_id)

        if run is None:
            return ExperimentRunDetailResponse(
                code=40401,
                message=f"Experiment run not found: ais_experiment_id={ais_experiment_id}, ais_experiment_run_id={ais_experiment_run_id}",
                data=None,
            )

        # 首次被拉取时记录 started_at，并将状态更新为 Running
        if experiment_run_ts_is_pending(run.started_at):
            run.started_at = datetime.now()
            run.experiment_run_status = int(ExperimentRunStatus.RUNNING)
            self.session.add(run)
            await self.session.commit()
            await self.session.refresh(run)

        # 从 experiment_run_metadata 中提取 output_model_path
        output_model_path = self._extract_output_model_path(run.experiment_run_metadata)

        # 从 output_model_snapshot 中提取 output_model_name 和 upload_checkpoints
        output_model_name = None
        upload_checkpoints = None
        if run.output_model_snapshot:
            try:
                snapshot = json.loads(run.output_model_snapshot)
                if isinstance(snapshot, list) and snapshot and isinstance(snapshot[0], dict):
                    output_model_name = snapshot[0].get("name")
                    upload_checkpoints = snapshot[0].get("upload_checkpoints")
            except Exception:
                pass

        # 获取基础模型信息：从 snapshot 解析 model_version id，再查表补全字段
        base_model = await self._get_base_model_from_snapshot_with_db(run.base_model_snapshot)

        # 构造响应数据
        run_detail = ExperimentRunDetail(
            id=run.id,
            ais_project_id=run.ais_project_id,
            ais_experiment_id=run.ais_experiment_id,
            ais_experiment_run_id=run.ais_experiment_run_id,
            experiment_id=run.experiment_id,
            entrypoint_id=run.entrypoint_id,
            dataset_list=run.dataset_list,
            training_config_list=run.training_config_list,
            creator=run.creator,
            experiment_run_status=experiment_run_status_for_api(run.experiment_run_status),
            completed_at=experiment_run_ts_for_api(run.completed_at),
            experiment_run_metadata=run.experiment_run_metadata,
            output_model_path=output_model_path,
            output_model_name=output_model_name,
            upload_checkpoints=upload_checkpoints,
            base_model=base_model,
            created_at=run.created_at,
            updated_at=run.updated_at,
            queue_state=experiment_run_queue_state(run.experiment_run_status),
            queued_at=run.queued_at,
        )

        return ExperimentRunDetailResponse(
            code=0,
            message="success",
            data=run_detail,
        )

    async def update_experiment_run(
        self, ais_experiment_id: str, ais_experiment_run_id: str, payload: UpdateExperimentRunRequest
    ) -> Optional[UpdateExperimentRunResponse]:
        """
        更新实验 Run 状态、完成时间及产出模型 checkpoint 信息。
        通过 ais_experiment_id 和 ais_experiment_run_id 定位 Run。
        返回 None 表示 Run 不存在。
        抛出 ValueError 表示请求参数有误（如 model_id 格式错误或模型不存在）。
        """
        run_repo = ExperimentRunRepository(self.session)

        run = await run_repo.get_by_ais_experiment_id_and_run_id(ais_experiment_id, ais_experiment_run_id)
        if run is None:
            raise ValueError(f"experiment run by ais run id: {ais_experiment_run_id} not found")

        incoming_status = int(payload.status)
        invalid_callback_statuses = {
            int(ExperimentRunStatus.QUEUED),
            int(ExperimentRunStatus.DISPATCHING),
        }
        if incoming_status in invalid_callback_statuses:
            raise ValueError(f"Invalid AIS callback status: {incoming_status}")

        # 若已被手动 Stop（状态=4），不允许 AIS 回调覆盖为其他终态
        if run.experiment_run_status == int(ExperimentRunStatus.STOPPED):
            return UpdateExperimentRunResponse(
                run_id=ais_experiment_run_id,
                status=int(ExperimentRunStatus.STOPPED),
            )

        # 若 FAILED 状态已被手动 stop（is_stopped=True），也不允许 AIS 回调覆盖
        run_metadata = json.loads(run.experiment_run_metadata or "{}")
        if run.experiment_run_status == int(ExperimentRunStatus.FAILED) and run_metadata.get("is_stopped"):
            return UpdateExperimentRunResponse(
                run_id=ais_experiment_run_id,
                status=int(ExperimentRunStatus.FAILED),
            )

        update_data: dict = {"experiment_run_status": incoming_status}
        if payload.completed_at is not None:
            update_data["completed_at"] = datetime.fromtimestamp(payload.completed_at)

        updated_run = await run_repo.update_by_id(run.id, update_data)
        if updated_run is None:
            raise RuntimeError(f"Failed to update ExperimentRun: ais_experiment_id={ais_experiment_id}, ais_experiment_run_id={ais_experiment_run_id}")

        final_mv = None
        if payload.output_models:
            final_mv = await self._create_output_models(run.id, payload)

        if incoming_status == int(ExperimentRunStatus.COMPLETED) and final_mv:
            metadata = json.loads(run.experiment_run_metadata or "{}")
            auto_eval = metadata.get("auto_eval_config")
            if auto_eval:
                try:
                    await self._trigger_auto_eval(run, final_mv, auto_eval)
                except Exception:
                    logger.exception("Auto eval trigger failed for run %s", ais_experiment_run_id)

        if incoming_status == int(ExperimentRunStatus.FAILED):
            # from app.services.experiments.failure_analysis_service import trigger_failure_analysis
            # asyncio.create_task(trigger_failure_analysis(updated_run.id))
            asyncio.create_task(
                _submit_failure_analysis_task(updated_run.id)
            )

        return UpdateExperimentRunResponse(
            run_id=ais_experiment_run_id,
            status=int(updated_run.experiment_run_status),
        )

    async def stop_ais_run_by_ids(
        self,
        *,
        ais_project_id: str,
        ais_experiment_id: str,
        ais_experiment_run_id: str,
    ) -> bool:
        """Best-effort AIS stop by external identifiers."""
        if not ais_project_id or not ais_experiment_id or not ais_experiment_run_id:
            return False
        try:
            await self._ais_login()
            cmd = [
                "ais", "training", "stop", "run",
                f"--project={ais_project_id}",
                f"--experiment={ais_experiment_id}",
                f"--run={ais_experiment_run_id}",
            ]
            logger.info("ais training stop run cmd: %s", " ".join(cmd))
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
            if proc.returncode != 0:
                err_msg = stderr.decode().strip() or stdout.decode().strip()
                logger.warning("ais training stop run failed (exit %s): %s", proc.returncode, err_msg)
                return False
            logger.info("ais training stop run succeeded: ais_run_id=%s", ais_experiment_run_id)
            return True
        except Exception as e:
            logger.warning("ais training stop run error: ais_run_id=%s error=%s", ais_experiment_run_id, e)
            return False

    async def stop_experiment_run(
        self, run_id: int
    ) -> Optional[StopExperimentRunResponse]:
        """
        停止实验 Run：
        1. 通过内部 run_id 查找 Run
        2. 更新 experiment_run_status 为 4 (STOPPED)
        3. 调用 ais training stop run CLI 命令
        """
        run_repo = ExperimentRunRepository(self.session)
        run: Optional[ExperimentRun] = (await self.session.execute(
            select(ExperimentRun).where(ExperimentRun.id == run_id)
        )).scalar_one_or_none()

        if run is None:
            return None

        # 幂等：已停止的不重复操作
        metadata = json.loads(run.experiment_run_metadata or "{}")
        already_stopped = (run.experiment_run_status == int(ExperimentRunStatus.STOPPED)
                           or (run.experiment_run_status == int(ExperimentRunStatus.FAILED) and metadata.get("is_stopped")))
        if already_stopped:
            return StopExperimentRunResponse(
                run_id=str(run.ais_experiment_run_id or run_id),
                status=int(run.experiment_run_status),
                is_stopped=True,
            )

        now = datetime.now(timezone(timedelta(hours=8)))

        if run.experiment_run_status == int(ExperimentRunStatus.DISPATCHING):
            raise AppException(
                "Experiment run is being dispatched to AIS; please retry after dispatch completes",
                status_code=409,
            )

        if run.experiment_run_status == int(ExperimentRunStatus.QUEUED):
            success = await run_repo.cancel_queued_run(run.id)
            if not success:
                raise RuntimeError(f"Failed to cancel queued ExperimentRun: run_id={run_id}")
            return StopExperimentRunResponse(
                run_id=str(run.id),
                status=int(ExperimentRunStatus.STOPPED),
                is_stopped=True,
            )

        if run.experiment_run_status == int(ExperimentRunStatus.FAILED):
            # FAILED → 不改 status，在 metadata 中标记 is_stopped=True
            metadata["is_stopped"] = True
            update_data = {
                "completed_at": now,
                "experiment_run_metadata": json.dumps(metadata, ensure_ascii=False),
                "gpu_allocation_detail": None,
            }
        else:
            # WAITING/RUNNING → STOPPED(4)
            update_data = {
                "experiment_run_status": int(ExperimentRunStatus.STOPPED),
                "completed_at": now,
                "gpu_allocation_detail": None,
            }

        updated_run = await run_repo.update_by_id(run.id, update_data)
        if updated_run is None:
            raise RuntimeError(f"Failed to update ExperimentRun: run_id={run_id}")

        # Call AIS CLI to stop the run (best-effort, don't fail if CLI errors)
        await self.stop_ais_run_by_ids(
            ais_project_id=run.ais_project_id,
            ais_experiment_id=run.ais_experiment_id,
            ais_experiment_run_id=run.ais_experiment_run_id,
        )

        return StopExperimentRunResponse(
            run_id=str(run.ais_experiment_run_id or run_id),
            status=int(updated_run.experiment_run_status),
            is_stopped=True,
        )

    async def _create_output_models(
        self, internal_run_id: int, payload: UpdateExperimentRunRequest
    ):
        """为 output_models 中每条记录新建 ModelVersion。
        checkpoint_step=0 表示最终模型，写入 output_model_snapshot；
        checkpoint_step>0 表示中间 checkpoint，仅创建 ModelVersion 记录。
        """
        mv_repo = ModelVersionRepository(self.session)
        run_repo = ExperimentRunRepository(self.session)
        now = datetime.now()

        # 从 run 的 base_model_snapshot 中取出 base model version id
        run = await run_repo.get_by_id(internal_run_id)
        base_model_version_id = 0
        repo_name = ""
        base_model_name = ""
        model_repo_id = 0
        if run and run.base_model_snapshot:
            try:
                items = json.loads(run.base_model_snapshot)
                if isinstance(items, list) and items and isinstance(items[0], dict):
                    base_model_version_id = items[0].get("id", 0)
                    repo_name = items[0].get("model_repo_name", "")
                    base_model_name = items[0].get("name", "")
                    model_repo_id = items[0].get("model_repo_id", 0)
            except Exception:
                pass

        # 从 existing output_model_snapshot 取出第一条（最终模型的已有快照）
        existing_snapshot: dict = {}
        if run and run.output_model_snapshot:
            try:
                snapshot_list = json.loads(run.output_model_snapshot)
                if isinstance(snapshot_list, list) and snapshot_list and isinstance(snapshot_list[0], dict):
                    existing_snapshot = snapshot_list[0]
            except Exception:
                pass

        # 生成最终模型的名称（仅用于 checkpoint_step=0 的条目）
        final_model_name = existing_snapshot.get("name", "")
        if not final_model_name:
            short_id = uuid.uuid4().hex[:8]
            final_model_name = f"{repo_name}-{base_model_name}-{short_id}"

        registered_model_repo = RegisteredModelRepository(self.session)
        registered_models_by_step = {}
        final_mv = None
        final_registered_model = None
        for item in payload.output_models:
            is_final = item.checkpoint_step == 0
            model_name = final_model_name if is_final else f"{final_model_name}-step{item.checkpoint_step}"
            registered_model = registered_models_by_step.get(item.checkpoint_step)
            if registered_model is None:
                registered_model = await registered_model_repo.get_or_create_for_output_model(
                    ais_project_id=run.ais_project_id if run else "",
                    model_repo_id=model_repo_id,
                    name=model_name,
                    source_experiment_run_id=internal_run_id,
                    base_model_version_id=base_model_version_id,
                    checkpoint_step=item.checkpoint_step,
                    created_by=run.creator if run else "",
                )
                registered_models_by_step[item.checkpoint_step] = registered_model
            mv = await mv_repo.create(ModelVersion(
                ais_project_id=run.ais_project_id if run else "",
                ais_model_id=item.ais_model_id,
                ais_model_version=item.ais_model_version,
                model_repo_id=model_repo_id,
                registered_model_id=registered_model.id,
                experiment_run_id=internal_run_id,
                model_name=model_name,
                model_version=item.ais_model_version,
                model_format=item.model_format or "huggingface",
                checkpoint_step=item.checkpoint_step,
                model_path="",
                base_model_version_id=base_model_version_id,
                creator=run.creator if run else "",
                model_cfg=payload.training_config,
                updated_at=now,
            ))
            if is_final:
                final_mv = mv
                final_registered_model = registered_model

        # 仅用最终模型更新 output_model_snapshot
        if final_mv is not None and final_registered_model is not None:
            new_snapshot = {
                "id": final_mv.id,
                "registered_model_id": final_registered_model.id,
                "registered_model_name": final_registered_model.name,
                "name": final_model_name,
                "model_repo_id": model_repo_id,
                "ais_model_id": final_mv.ais_model_id,
                "ais_model_version_id": final_mv.ais_model_version,
                "base_model_path": final_mv.model_path,
            }
            # merge: 新数据在前，existing 在后覆盖（保留 name 等原有字段）
            merged_snapshot = [{**new_snapshot, **existing_snapshot}]
            await run_repo.update_by_id(internal_run_id, {
                "output_model_snapshot": json.dumps(merged_snapshot),
            })

        return final_mv

    async def _trigger_auto_eval(self, run, final_mv, auto_eval_config: dict):
        """训练完成后自动创建评测任务"""
        from app.infra.db.models.evaluate_task import EVALUATE_TASK_COMPLETED_AT_PENDING, EvaluateTask
        from app.infra.db.models.eval_category import EvalCategory
        from app.services.inference_service import launch_inference
        import time as _time

        task_list = auto_eval_config.get("task_list", [])
        if not task_list:
            logger.warning("Auto eval skipped: empty task_list for run %s", run.ais_experiment_run_id)
            return

        framework_id = auto_eval_config.get("framework_id", 0)
        gpu_count = auto_eval_config.get("gpu_count", 1)
        model_config_params = auto_eval_config.get("model_config_params")
        eval_name = auto_eval_config.get("eval_name") or f"auto-eval-{run.experiment_run_name}"

        model_name = final_mv.model_name
        model_version_id = final_mv.id
        model_repo_id = final_mv.model_repo_id
        ais_project_id = run.ais_project_id

        # 查 eval_category 获取 task_type 和 requires_aenv
        task_type = ""
        requires_aenv = 0
        cat_stmt = select(EvalCategory).where(EvalCategory.task_name.in_(task_list))
        cat_result = await self.session.execute(cat_stmt)
        for cat in cat_result.scalars().all():
            if cat.task_type:
                task_type = cat.task_type
            if cat.requires_aenv:
                requires_aenv = 1

        # 推断 model_type
        mn = model_name.lower()
        if "qwen" in mn:
            model_type = "Qwen3SPGPT"
        elif "deepseek" in mn:
            model_type = "DeepseekSPGPT"
        else:
            model_type = "CompassSPGPT"

        model_config_json = json.dumps(model_config_params) if model_config_params else None
        task_list_str = json.dumps(task_list, ensure_ascii=False)
        alias = f"{model_name}_{int(_time.time())}"

        record = EvaluateTask(
            model_name=model_name,
            model_path="",
            task_list=task_list_str,
            sheet_name="generative",
            model_type=model_type,
            priority="High",
            task_status="Waiting",
            name=eval_name,
            remark=f"Auto eval from experiment run {run.experiment_run_name}",
            creator=(run.creator or "").split("@")[0],
            framework_id=framework_id,
            model_version_id=model_version_id,
            model_repo_id=model_repo_id,
            alias=alias,
            model_config_json=model_config_json,
            completed_at=EVALUATE_TASK_COMPLETED_AT_PENDING,
            task_type=task_type,
            requires_aenv=requires_aenv,
        )
        self.session.add(record)
        await self.session.commit()
        await self.session.refresh(record)

        logger.info("Auto eval task created: id=%d, model=%s, tasks=%s", record.id, model_name, task_list)

        if framework_id and model_version_id:
            try:
                await launch_inference(
                    session=self.session,
                    framework_id=framework_id,
                    model_version_id=model_version_id,
                    ais_project_id=ais_project_id,
                    shm=gpu_count * 30 if gpu_count else 30,
                )
                logger.info("Auto eval inference launched for task %d", record.id)
            except Exception:
                logger.exception("Auto eval inference launch failed for task %d", record.id)
