from datetime import datetime, timezone
import json
import logging
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import unquote, urlparse

from fastapi import HTTPException
import requests
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.data_file import DataFile
from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.infra.db.models.file_upload_task import FileUploadTask
from app.infra.db.models.version_upload_task import (
    VERSION_UPLOAD_TASK_TS_SENTINEL,
    VersionUploadTask,
)
from app.repositories.compass_ais_project_repository import CompassAisProjectRepository
from app.repositories.data_file_repository import DataFileRepository
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.repositories.compass_admin_ais_version_commit_mapping_repository import (
    DsAisVersionCommitMappingRepository,
)
from app.repositories.file_upload_task_repository import FileUploadTaskRepository
from app.repositories.version_upload_task_repository import VersionUploadTaskRepository
from app.schemas.dataset import (
    AppendUploadTaskFileRequest,
    AppendUploadTaskFileResponse,
    CreateUploadTaskRequest,
    CreateUploadTaskResponse,
    FileTaskItem,
    UploadCompleteRequest,
    UploadCompleteResponse,
    UploadTaskResponse,
)
from app.core.middleware import get_request_id_from_context
from app.core.exceptions import AppException
from app.infra.config import settings
from app.infra.s3 import S3_BUCKET_NAME
from app.services.dataset.encode_metrics_sampling import resolve_full_dataset_total_rows_for_encode_aggregate
from app.services.dataset.metadata_auto_parse import infer_modality, merge_auto_parsed_metadata
from app.services.dataset.schema_format_detector import infer_schema_format, infer_scene
from app.utils.json_utils import get_configs_list_from_all_configs, parse_json_field

# Compass 侧 S3 Parquet 上传：显式写入 dataset_repos.storage_mode
_COMPASS_S3_STORAGE_MODE = "compass_s3"
_FILESYSTEM_ROOT_PREFIX = "/home/work/"
_AIS_FILESYSTEM_PAGE_SIZE = 1000


class DatasetUploadService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.logger = logging.getLogger(__name__)

    @staticmethod
    def _incoming_data_verify_report_dict(cfg: Any) -> Dict[str, Any]:
        """上传 config 中的 data_verify_report；不写入 all_configs，仅写入版本表列。"""
        raw = getattr(cfg, "data_verify_report", None)
        if isinstance(raw, dict):
            return dict(raw)
        return {}

    @staticmethod
    def _storage_mode_is_unset(raw: Optional[str]) -> bool:
        return not (raw or "").strip()

    async def _ensure_compass_s3_storage_mode_for_upload(
        self,
        repo_repo: DatasetRepoRepository,
        repo_entity: DatasetRepo,
    ) -> None:
        """SDK/HTTP 上传 Parquet 到 Compass S3 时，保证仓库 storage_mode 为 compass_s3。"""
        if not self._storage_mode_is_unset(getattr(repo_entity, "storage_mode", None)):
            return
        await repo_repo.set_storage_mode_compass_s3_if_unset(repo_entity.id)
        repo_entity.storage_mode = _COMPASS_S3_STORAGE_MODE

    def _log_event(self, event: str, **kwargs: object) -> None:
        payload = {"event": event, "request_id": get_request_id_from_context()}
        payload.update(kwargs)
        self.logger.info(json.dumps(payload, ensure_ascii=False))

    @staticmethod
    def _format_datetime(value: Optional[datetime]) -> Optional[str]:
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat().replace("+00:00", "Z")

    @staticmethod
    def _format_version_upload_task_ts(value: Optional[datetime]) -> Optional[str]:
        """started_at / completed_at：DB 非空，epoch 哨兵对外序列化为 null。"""
        if value is None:
            return None
        v = value.replace(tzinfo=None) if value.tzinfo else value
        if v <= VERSION_UPLOAD_TASK_TS_SENTINEL:
            return None
        return DatasetUploadService._format_datetime(value)

    @staticmethod
    def _normalize_filesystem_reference_path(raw_path: str) -> str:
        s = (raw_path or "").strip()
        if not s:
            return ""
        if s.startswith("file://"):
            parsed = urlparse(s)
            path = unquote(parsed.path or "")
            if path:
                return path
        return s

    @classmethod
    def _derive_filesystem_name_and_relative_path(cls, raw_path: str) -> Tuple[Optional[str], Optional[str]]:
        path = cls._normalize_filesystem_reference_path(raw_path)
        if not path.startswith(_FILESYSTEM_ROOT_PREFIX):
            return None, None
        rest = path[len(_FILESYSTEM_ROOT_PREFIX) :]
        filesystem_name, _, relative_path = rest.partition("/")
        filesystem_name = filesystem_name.strip()
        relative_path = relative_path.strip()
        if not filesystem_name:
            return None, None
        return filesystem_name, relative_path or ""

    @staticmethod
    def _extract_filesystem_name_id_pairs(payload: Any) -> Dict[str, int]:
        out: Dict[str, int] = {}
        queue: List[Tuple[Any, Tuple[str, ...]]] = [(payload, tuple())]
        blocked_keys = {"shardInfo", "relatedFilesystems"}
        while queue:
            cur, path = queue.pop(0)
            if isinstance(cur, list):
                for item in cur:
                    if isinstance(item, (list, dict)):
                        queue.append((item, path + ("[]",)))
                continue
            if not isinstance(cur, dict):
                continue
            if not any(seg in blocked_keys for seg in path):
                name_raw = cur.get("name") or cur.get("filesystem_name") or cur.get("filesystemName")
                id_raw = cur.get("id")
                if name_raw is not None and id_raw is not None:
                    try:
                        fs_id = int(id_raw)
                    except (TypeError, ValueError):
                        fs_id = 0
                    name = str(name_raw).strip()
                    if name and fs_id > 0:
                        out[name] = fs_id
            for key, value in cur.items():
                if key in blocked_keys:
                    continue
                if isinstance(value, (list, dict)):
                    queue.append((value, path + (str(key),)))
        return out

    @staticmethod
    def _extract_filesystem_total_count(payload: Any) -> Optional[int]:
        priority_keys = ("total", "total_count", "totalCount", "count")
        queue: List[Any] = [payload]
        while queue:
            cur = queue.pop(0)
            if isinstance(cur, dict):
                for key in priority_keys:
                    value = cur.get(key)
                    if isinstance(value, int) and value >= 0:
                        return value
                    if isinstance(value, str) and value.strip().isdigit():
                        return int(value.strip())
                for value in cur.values():
                    if isinstance(value, (list, dict)):
                        queue.append(value)
            elif isinstance(cur, list):
                queue.extend(cur)
        return None

    @classmethod
    def _fetch_ais_filesystems_for_project(cls, project_id: int) -> Dict[str, int]:
        token = (settings.ais_token or "").strip()
        if not token:
            return {}
        url = f"https://ais.mlp.shopee.io/api/filesystem/v1/filesystemmanagement/projects/{project_id}/filesystems"
        headers = {"Authorization": f"Bearer {token}"}
        mapping: Dict[str, int] = {}
        page = 1
        total_count: Optional[int] = None
        while True:
            resp = requests.get(
                url,
                headers=headers,
                params={"current": page, "pageSize": _AIS_FILESYSTEM_PAGE_SIZE},
                timeout=20,
            )
            resp.raise_for_status()
            payload = resp.json()
            page_mapping = cls._extract_filesystem_name_id_pairs(payload)
            mapping.update(page_mapping)
            if total_count is None:
                total_count = cls._extract_filesystem_total_count(payload)
            if total_count is not None and len(mapping) >= total_count:
                break
            if not page_mapping or len(page_mapping) < _AIS_FILESYSTEM_PAGE_SIZE:
                break
            page += 1
        return mapping

    @classmethod
    def _enrich_filesystem_reference_config(
        cls,
        config: Dict[str, Any],
        storage_mode: str,
        fs_cache: Dict[int, Dict[str, int]],
    ) -> Dict[str, Any]:
        if storage_mode != "filesystem_reference":
            return config
        delivery_meta = config.get("delivery_meta")
        if not isinstance(delivery_meta, dict):
            return config
        raw_path = (
            delivery_meta.get("jsonl_filesystem_uri")
            or delivery_meta.get("jsonl_canonical_path")
            or delivery_meta.get("filesystem_path")
            or delivery_meta.get("filesystem_uri")
        )
        if not isinstance(raw_path, str) or not raw_path.strip():
            return config
        next_meta = dict(delivery_meta)
        changed = False
        project_raw = next_meta.get("filesystem_ais_project_id")
        project_id: Optional[int] = None
        if isinstance(project_raw, int) and project_raw > 0:
            project_id = project_raw
        elif isinstance(project_raw, str) and project_raw.strip().isdigit():
            project_id = int(project_raw.strip())
        filesystem_name, relative_path = cls._derive_filesystem_name_and_relative_path(raw_path)
        if filesystem_name and next_meta.get("filesystem_name") != filesystem_name:
            next_meta["filesystem_name"] = filesystem_name
            changed = True
        if relative_path is not None and next_meta.get("filesystem_relative_path") != relative_path:
            next_meta["filesystem_relative_path"] = relative_path
            changed = True
        if "ais_project_id" in next_meta:
            next_meta.pop("ais_project_id", None)
            changed = True
        if project_id is not None and next_meta.get("filesystem_id") in (None, "", 0, "0") and filesystem_name:
            mapping = fs_cache.get(project_id)
            if mapping is None:
                try:
                    mapping = cls._fetch_ais_filesystems_for_project(project_id)
                except Exception as err:
                    mapping = {}
                    logging.getLogger(__name__).warning(
                        "failed to fetch AIS filesystem list for project_id=%s: %s", project_id, err
                    )
                fs_cache[project_id] = mapping
            filesystem_id = mapping.get(filesystem_name)
            if filesystem_id is not None:
                next_meta["filesystem_id"] = filesystem_id
                changed = True
        if not changed:
            return config
        next_config = dict(config)
        next_config["delivery_meta"] = next_meta
        return next_config

    @staticmethod
    def _next_version_seq(latest: Optional[DatasetVersionTb], branch: str) -> str:
        """生成新版本号：{branch}-v{自增序列号}"""
        prefix = f"{branch}-v"
        if latest is None or not latest.version_seq:
            return f"{prefix}0001"
        version_seq = latest.version_seq
        if version_seq.startswith(prefix) and version_seq[len(prefix) :].isdigit():
            number = int(version_seq[len(prefix) :]) + 1
            width = max(len(version_seq) - len(prefix), 4)
            return f"{prefix}{number:0{width}d}"
        return f"{prefix}0001"

    @classmethod
    def _get_parent_versions(
        cls,
        namespace: str,
        repo: str,
        parent_versions_input: Optional[Any],
    ) -> Dict[str, Dict[str, Any]]:
        def _normalize_one(raw: Any) -> Dict[str, Any]:
            if not isinstance(raw, dict):
                return {
                    "type": "compass",
                    "namespace": namespace,
                    "repo": repo,
                    "version": str(raw) if raw is not None else "",
                }
            raw_type = str(raw.get("type") or "").lower()
            if raw_type == "compass":
                version = raw.get("version")
                return {
                    "type": "compass",
                    "namespace": str(raw.get("namespace") or namespace),
                    "repo": str(raw.get("repo") or repo),
                    "version": str(version) if version is not None else "",
                }

            if raw_type == "hf":
                data = {"type": "hf"}
                for key in ("path", "config", "branch", "revision", "url"):
                    if raw.get(key) is not None:
                        data[key] = raw.get(key)
                return data

            if raw_type == "external":
                return {"type": "external", "raw": str(raw.get("raw") or json.dumps(raw, ensure_ascii=False))}

            return {"type": "external", "raw": str(raw)}

        if parent_versions_input is None:
            return {}
        if isinstance(parent_versions_input, list):
            values_to_normalize = parent_versions_input
        elif isinstance(parent_versions_input, dict):
            values_to_normalize = list(parent_versions_input.values())
        else:
            return {}

        normalized: Dict[str, Dict[str, Any]] = {}
        for i, value in enumerate(values_to_normalize):
            normalized[str(i)] = _normalize_one(value)

        return normalized

    @staticmethod
    def _build_s3_path(
        bucket: str,
        namespace: str,
        repo_name: str,
        branch: str,
        config_name: str,
        split_name: str,
        content_hash: str,
        filename: str,
    ) -> str:
        """
        拼接待上传文件的目标 S3 路径。
        格式：s3://{bucket}/{namespace}/{repo_name}/{branch}/{config}/{split}/{content_hash}/{filename}
        """
        parts = [
            bucket.strip("/"),
            namespace.strip("/"),
            repo_name.strip("/"),
            branch or "main",
            config_name or "default",
            split_name or "default",
            content_hash,
            filename,
        ]
        return "s3://" + "/".join(p.strip("/") for p in parts if p)

    @staticmethod
    def _sum_split_files_size_bytes(cfg: Dict[str, Any]) -> int:
        n = 0
        for split in cfg.get("splits") or []:
            if not isinstance(split, dict):
                continue
            for file_info in split.get("files") or []:
                if isinstance(file_info, dict):
                    n += int(file_info.get("size_bytes") or 0)
        return n

    @staticmethod
    def _portal_rows_one_config(cfg: Dict[str, Any]) -> int:
        """
        门户/版本 metadata.num_rows：优先 ``data_verify_report`` / ``delivery_meta`` 的 ``dataset_total_rows``
        （与 Parquet 行数可不同，如 filesystem_reference 仅上传抽样），否则回退 config.num_rows。
        """
        full = resolve_full_dataset_total_rows_for_encode_aggregate(cfg)
        if full is not None:
            return int(full)
        return int(cfg.get("num_rows") or 0)

    @staticmethod
    def _portal_size_bytes_one_config(cfg: Dict[str, Any]) -> int:
        """
        门户/版本 size_bytes：若 ``delivery_meta.source_jsonl_total_bytes`` 存在（filesystem_reference 全量 JSONL），
        用其作为该 config 的规模；否则为已上传各 Parquet 文件 ``size_bytes`` 之和。
        """
        dm = cfg.get("delivery_meta")
        if isinstance(dm, dict):
            raw = dm.get("source_jsonl_total_bytes")
            try:
                b = int(raw)
                if b >= 0:
                    return b
            except (TypeError, ValueError):
                pass
        return DatasetUploadService._sum_split_files_size_bytes(cfg)

    def _build_upload_task_response(
        self,
        task: VersionUploadTask,
        failed_files: Optional[int] = None,
    ) -> UploadTaskResponse:
        """将 version_upload_tasks 实体转为 API 响应（不含同步任务信息）。"""
        status = task.status
        if status == "aborted":
            status = "cancelled"
        return UploadTaskResponse(
            id=task.id,
            status=status,
            branch=task.branch,
            version_seq=task.version_seq,
            total_files=task.total_files,
            completed_files=task.completed_files,
            failed_files=failed_files if failed_files is not None else task.failed_files,
            error_message=task.error_message,
            created_by=task.created_by or None,
            created_at=self._format_datetime(task.created_at),
            updated_at=self._format_datetime(task.updated_at),
            started_at=self._format_version_upload_task_ts(task.started_at),
            completed_at=self._format_version_upload_task_ts(task.completed_at),
        )

    async def _resolve_repo_for_upload(
        self,
        namespace: str,
        repo: str,
        payload: CreateUploadTaskRequest,
        created_by: Optional[str] = None,
    ) -> Optional[DatasetRepo]:
        """确保上传目标仓库存在并满足 Parquet 上传前提。"""
        repo_repo = DatasetRepoRepository(self.session)
        repo_entity = await repo_repo.get_by_namespace_repo_name(namespace, repo)
        if repo_entity is None:
            repo_source = (payload.repo_source or "compass").strip() or "compass"
            raw_sm = (getattr(payload, "storage_mode", None) or "").strip().lower()
            if raw_sm == "filesystem_reference":
                initial_storage_mode = "filesystem_reference"
            elif raw_sm in ("", "compass_s3", "local"):
                initial_storage_mode = _COMPASS_S3_STORAGE_MODE
            else:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Invalid storage_mode for new repo: {raw_sm!r}. "
                        "Omit or use filesystem_reference (Energon large JSONL sample upload)."
                    ),
                )
            repo_entity = await repo_repo.create(
                DatasetRepo(
                    namespace=namespace,
                    repo_name=repo,
                    repo_description=payload.description,
                    private=False,
                    created_by=created_by,
                    repo_source=repo_source,
                    storage_mode=initial_storage_mode,
                )
            )
            if repo_entity is None:
                return None
        else:
            await self._ensure_compass_s3_storage_mode_for_upload(repo_repo, repo_entity)

        sm = (getattr(repo_entity, "storage_mode", None) or "").strip().lower()
        if sm == "ais_reference":
            raise HTTPException(
                status_code=409,
                detail=(
                    "storage_mode=ais_reference: this dataset has no Compass-side Parquet storage; "
                    "compass_push_to_hub / Parquet uploads are not supported. Use push-ais-reference for AIS paths."
                ),
            )
        return repo_entity

    async def _append_file_to_upload_task(
        self,
        repo_entity: DatasetRepo,
        task: VersionUploadTask,
        config_name: str,
        namespace: str,
        repo: str,
        file_item: AppendUploadTaskFileRequest,
    ) -> FileTaskItem:
        """向已创建的上传任务追加一个文件，幂等返回文件任务信息。"""
        file_task_repo = FileUploadTaskRepository(self.session)
        existing_task = await file_task_repo.get_by_version_task_id_content_hash_filename(
            task.id, file_item.content_hash, file_item.filename
        )
        if existing_task is not None:
            existing_s3_path = existing_task.s3_path or self._build_s3_path(
                S3_BUCKET_NAME,
                namespace,
                repo,
                task.branch,
                config_name or "default",
                file_item.split_name or "default",
                file_item.content_hash,
                file_item.filename,
            )
            return FileTaskItem(
                content_hash=existing_task.content_hash,
                filename=existing_task.filename,
                status="skipped" if existing_task.status == "skipped" else "pending",
                s3_path=existing_s3_path,
            )

        split_name = file_item.split_name or "default"
        data_file_repo = DataFileRepository(self.session)
        data_file = await data_file_repo.get_by_repo_and_content_hash(repo_entity.id, file_item.content_hash)
        if data_file is not None:
            status = "skipped"
            s3_path_for_db = data_file.s3_path
            s3_path_for_response = data_file.s3_path
        else:
            status = "pending"
            s3_path_for_db = ""
            s3_path_for_response = self._build_s3_path(
                S3_BUCKET_NAME,
                namespace,
                repo,
                task.branch,
                config_name or "default",
                split_name,
                file_item.content_hash,
                file_item.filename,
            )

        await file_task_repo.create(
            FileUploadTask(
                version_task_id=task.id,
                repo_id=repo_entity.id,
                content_hash=file_item.content_hash,
                filename=file_item.filename,
                status=status,
                size_bytes=int(file_item.size_bytes or 0),
                uploaded_bytes=0,
                s3_path=s3_path_for_db or "",
            )
        )
        await VersionUploadTaskRepository(self.session).update_by_id(
            task.id,
            {"total_files": int(task.total_files or 0) + 1},
        )
        return FileTaskItem(
            content_hash=file_item.content_hash,
            filename=file_item.filename,
            status=status,
            s3_path=s3_path_for_response,
        )

    @staticmethod
    def _compute_config_num_rows(config_item: Dict[str, Any]) -> int:
        """计算单个 config 下所有 split 的 num_rows 之和。"""
        total = 0
        for s in config_item.get("splits") or []:
            if isinstance(s, dict):
                total += s.get("num_rows") or s.get("num_examples") or 0
        return total

    @staticmethod
    def _build_all_configs_with_num_rows(merged_configs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        汇总阶段：为每个 config 写入 num_rows，返回 config 数组。
        all_configs 统一为数组格式；版本级总行数只写入 metadata.num_rows。
        """
        result: List[Dict[str, Any]] = []
        for c in merged_configs or []:
            if not isinstance(c, dict):
                continue
            config_copy = dict(c)
            config_num_rows = DatasetUploadService._compute_config_num_rows(config_copy)
            config_copy["num_rows"] = config_num_rows
            result.append(config_copy)
        return result

    @staticmethod
    def _normalize_to_configs_list(all_configs_raw: Any) -> List[Dict[str, Any]]:
        """将 all_configs 规范化为 config 数组（每项含 num_rows），用于比对。"""
        configs = get_configs_list_from_all_configs(all_configs_raw)
        if not configs:
            return []
        result: List[Dict[str, Any]] = []
        for c in configs:
            if not isinstance(c, dict):
                continue
            c_copy = dict(c)
            c_copy["num_rows"] = DatasetUploadService._compute_config_num_rows(c_copy)
            result.append(c_copy)
        return result

    @staticmethod
    def _merge_all_configs(
        latest_all_configs: Optional[List[Dict[str, Any]]],
        incoming_config: Dict[str, Any],
        config_name: str,
        split_name: Optional[str],
    ) -> List[Dict[str, Any]]:
        """
        将客户端上传的单个 config 合并到最新版本的 all_configs.configs。
        - 无最新版本：返回 [incoming_config]
        - 有同名 config 且指定 split_name：只替换该 config 下对应 split，保留其他 splits
        - 有同名 config 且未指定 split_name：替换整个 config
        - 无同名 config：追加
        """
        incoming = dict(incoming_config)
        incoming_name = incoming.get("name") or config_name

        if latest_all_configs is None or len(latest_all_configs) == 0:
            return [incoming]

        configs = [dict(c) if isinstance(c, dict) else c for c in latest_all_configs]
        found_index = None
        for i, c in enumerate(configs):
            if isinstance(c, dict) and c.get("name") == incoming_name:
                found_index = i
                break

        if found_index is None:
            configs.append(incoming)
            return configs

        existing = configs[found_index]
        if not isinstance(existing, dict):
            configs[found_index] = incoming
            return configs

        if split_name:
            existing_splits = existing.get("splits") or []
            if not isinstance(existing_splits, list):
                existing_splits = []
            incoming_splits = incoming.get("splits") or []
            if not isinstance(incoming_splits, list):
                incoming_splits = []
            # 用 incoming 中同名 split 替换 existing 中对应项，其余 split 保留
            split_by_name = {s["name"]: s for s in existing_splits if isinstance(s, dict) and s.get("name")}
            for s in incoming_splits:
                if isinstance(s, dict) and s.get("name"):
                    split_by_name[s["name"]] = s
            order_names = [s.get("name") for s in existing_splits if isinstance(s, dict) and s.get("name")]
            new_splits = [split_by_name[n] for n in order_names if n in split_by_name]
            if not new_splits:
                new_splits = list(split_by_name.values())
            merged = dict(existing)
            merged["splits"] = new_splits
            if "features" in incoming:
                merged["features"] = incoming["features"]
            for _k in (
                "storage_format",
                "record_profile",
                "delivery_meta",
                "verify_key",
                "delivery_blend_index",
            ):
                if _k in incoming:
                    merged[_k] = incoming[_k]
            configs[found_index] = merged
        else:
            configs[found_index] = incoming
        return configs

    @staticmethod
    def _attach_studio_last_upload_to_metadata(
        final_metadata: Dict[str, Any],
        final_all_configs: List[Dict[str, Any]],
        config_name: str,
        split_name: Optional[str],
        incoming_config: Dict[str, Any],
    ) -> None:
        """
        将本次上传对应的 subset/split 写入版本 metadata，供 Data Studio 默认选中预览。
        键：studio_last_upload_config、studio_last_upload_split（与门户 list_rows 的 subset/split 一致）。
        """
        _incoming_name = incoming_config.get("name")
        _incoming_name_str = (
            str(_incoming_name).strip()
            if isinstance(_incoming_name, str)
            else (str(_incoming_name) if _incoming_name is not None else "")
        )
        cfg_name = (config_name or "").strip() or _incoming_name_str
        if not cfg_name:
            return

        cfg_obj: Optional[Dict[str, Any]] = None
        for c in final_all_configs:
            if isinstance(c, dict) and c.get("name") == cfg_name:
                cfg_obj = c
                break
        if cfg_obj is None and final_all_configs:
            tail = final_all_configs[-1]
            if isinstance(tail, dict):
                cfg_obj = tail
                cfg_name = str(tail.get("name") or cfg_name)
        if not cfg_obj or not isinstance(cfg_obj, dict):
            return

        resolved_split: Optional[str] = None
        if split_name and str(split_name).strip():
            resolved_split = str(split_name).strip()
        else:
            inc_splits = incoming_config.get("splits") or []
            if isinstance(inc_splits, list):
                for s in reversed(inc_splits):
                    if isinstance(s, dict) and str(s.get("name") or "").strip():
                        resolved_split = str(s.get("name")).strip()
                        break

        sp_list = cfg_obj.get("splits") or []
        names: List[str] = []
        for s in sp_list:
            if isinstance(s, dict) and s.get("name"):
                names.append(str(s.get("name")))
        if resolved_split is None or resolved_split not in names:
            resolved_split = names[-1] if names else None
        if resolved_split:
            final_metadata["studio_last_upload_config"] = cfg_name
            final_metadata["studio_last_upload_split"] = resolved_split

    @staticmethod
    def _all_configs_equal(a: Any, b: Any) -> bool:
        """比对合并后的 all_configs 与上一版本是否完全相同（忽略键序）。规范化为 config 数组后比较。"""
        list_a = DatasetUploadService._normalize_to_configs_list(a)
        list_b = DatasetUploadService._normalize_to_configs_list(b)

        def _canonical(obj: Any) -> Any:
            if isinstance(obj, dict):
                return sorted((k, _canonical(v)) for k, v in obj.items())
            if isinstance(obj, list):
                return [_canonical(x) for x in obj]
            return obj

        return _canonical(list_a) == _canonical(list_b)

    @staticmethod
    def _cross_config_content_hash_conflict_message(
        all_configs: List[Dict[str, Any]],
    ) -> Optional[str]:
        """
        ``data_files`` 按 (repo_id, content_hash) 唯一，去重后多个 subset 可能共用同一对象键。
        仅当**同一 content_hash** 在合并后的 all_configs 里出现**多于一条不同的 s3_path** 时视为错误
        （例如误把 A subset 的 parquet 与 B subset 的 path 混用）。若多 config 引用同 hash 且 path 完全一致，则允许
        （Energon YAML 中重复 blend、字节相同等合法场景）。
        """
        def _is_valid_s3_path(path: Optional[str]) -> bool:
            return bool(path and path.startswith("s3://") and len(path) > 5)

        hash_to_paths: Dict[str, Set[str]] = {}
        for c in all_configs or []:
            if not isinstance(c, dict):
                continue
            cfg_name = str(c.get("name") or "").strip()
            if not cfg_name:
                continue
            for sp in c.get("splits") or []:
                if not isinstance(sp, dict):
                    continue
                for f in sp.get("files") or []:
                    if not isinstance(f, dict):
                        continue
                    raw_path = f.get("s3_path")
                    spath = str(raw_path) if raw_path is not None else ""
                    if not _is_valid_s3_path(spath):
                        continue
                    h = str(f.get("content_hash") or "").strip()
                    if not h:
                        continue
                    hash_to_paths.setdefault(h, set()).add(spath)

        for h, paths in hash_to_paths.items():
            if len(paths) <= 1:
                continue
            ordered = sorted(paths)
            return (
                f"The same content_hash is referenced with multiple distinct S3 paths (hash={h}): {ordered!r}. "
                "Configs may share one object per hash (deduplication), but must not mix different paths for the same hash."
            )
        return None

    @staticmethod
    def _s3_path_branch_config_mismatch_message(
        all_configs: List[Dict[str, Any]], branch: str
    ) -> Optional[str]:
        """
        约定对象键：``s3://{{bucket}}/{{namespace}}/{{repo}}/{{branch}}/{{config_name}}/{{split}}/{{content_hash}}/{{filename}}``。
        一般要求 ``branch`` 后一段等于 config ``name``。例外：当同一 ``content_hash`` 被**多个 config** 引用且
        全库仅此**一条** s3_path（去重复用对象）时，允许路径段仍为首次上传时的 subset 名（如 ``default``），
        而当前 complete 的 subset 为 ``default_2`` — 与 YAML 中重复数据集、内容完全一致时的行为一致。
        单 config 内路径段与 config 名不一致仍视为错误。找不到 ``branch`` 段则跳过。
        """
        from urllib.parse import urlparse

        def _is_valid_s3_path(path: Optional[str]) -> bool:
            return bool(path and path.startswith("s3://") and len(path) > 5)

        br = (branch or "main").strip().strip("/")
        if not br:
            return None

        hash_to_paths: Dict[str, Set[str]] = {}
        hash_to_cfgs: Dict[str, Set[str]] = {}
        for c in all_configs or []:
            if not isinstance(c, dict):
                continue
            cfg_name = str(c.get("name") or "").strip()
            if not cfg_name:
                continue
            for sp in c.get("splits") or []:
                if not isinstance(sp, dict):
                    continue
                for f in sp.get("files") or []:
                    if not isinstance(f, dict):
                        continue
                    raw_path = f.get("s3_path")
                    spath = str(raw_path) if raw_path is not None else ""
                    if not _is_valid_s3_path(spath):
                        continue
                    h = str(f.get("content_hash") or "").strip()
                    if not h:
                        continue
                    hash_to_paths.setdefault(h, set()).add(spath)
                    hash_to_cfgs.setdefault(h, set()).add(cfg_name)

        for c in all_configs or []:
            if not isinstance(c, dict):
                continue
            cfg_name = str(c.get("name") or "").strip()
            if not cfg_name:
                continue
            for sp in c.get("splits") or []:
                if not isinstance(sp, dict):
                    continue
                for f in sp.get("files") or []:
                    if not isinstance(f, dict):
                        continue
                    raw_path = f.get("s3_path")
                    spath = str(raw_path) if raw_path is not None else ""
                    if not _is_valid_s3_path(spath):
                        continue
                    h = str(f.get("content_hash") or "").strip()
                    if not h:
                        continue
                    try:
                        parts = [p for p in urlparse(spath).path.split("/") if p]
                    except Exception:
                        continue
                    try:
                        idx = parts.index(br)
                    except ValueError:
                        continue
                    if idx + 1 >= len(parts):
                        continue
                    seg = parts[idx + 1]
                    if seg == cfg_name:
                        continue
                    shared_dedup = len(hash_to_cfgs.get(h, set())) >= 2 and len(hash_to_paths.get(h, set())) == 1
                    if shared_dedup:
                        continue
                    return (
                        "S3 path config segment does not match this subset name: "
                        f"path uses {seg!r} after branch {br!r}, but config is {cfg_name!r}. "
                        "If this is not intentional cross-subset reuse of one uploaded object (same content_hash for "
                        "multiple configs), fix the path or upload parquet under the correct config prefix."
                    )
        return None

    @staticmethod
    async def _fail_version_upload_task(
        task_repo: VersionUploadTaskRepository,
        task: VersionUploadTask,
        message: str,
    ) -> None:
        await task_repo.update_by_id(
            task.id,
            {
                "status": "failed",
                "error_message": message,
                "completed_at": datetime.now(timezone.utc),
            },
        )

    async def create_upload_task(
        self,
        namespace: str,
        repo: str,
        payload: CreateUploadTaskRequest,
        created_by: Optional[str] = None,
    ) -> Optional[CreateUploadTaskResponse]:
        """
        创建版本上传任务。
        检查/创建 dataset_repos，创建 version_upload_tasks，为每个文件创建 file_upload_tasks；
        按 repo_id + content_hash 查询 data_files 去重，本仓库已存在则返回 skipped + s3_path，否则 pending。
        若需新建仓库，将 created_by 写入 dataset_repos.created_by。
        """
        repo_entity = await self._resolve_repo_for_upload(namespace, repo, payload, created_by=created_by)
        repo_repo = DatasetRepoRepository(self.session)
        if repo_entity is None:
            return None

        # 2. 按分支生成本批版本号（如 main-v0001）
        branch = payload.branch or "main"
        version_tb_repo = DatasetVersionTbRepository(self.session)
        latest_version = await version_tb_repo.get_latest_by_branch(repo_entity.id, branch)
        version_seq = self._next_version_seq(latest_version, branch)

        # 3. 创建版本上传任务记录（version_upload_tasks），保存 commit_message 和 parent_version_seqs 供完成时写入版本表
        initial_files = payload.files or []
        total_files = len(initial_files)
        task_repo = VersionUploadTaskRepository(self.session)
        # 将 parent_version_seqs 临时保存到 error_details 中（如果提供）
        error_details = None
        if payload.parent_version_seqs:
            error_details = {"parent_version_seqs": payload.parent_version_seqs}
        task = VersionUploadTask(
            repo_id=repo_entity.id,
            version_seq=version_seq,
            branch=branch,
            status="pending",
            total_files=total_files,
            completed_files=0,
            failed_files=0,
            created_by=created_by or "",
            commit_message=payload.commit_message,
            client_version=payload.client_version or "",
            error_details=error_details,
        )
        task = await task_repo.create(task)

        # 4. 按 repo_id + content_hash 去重：本仓库已存在的文件可复用，返回 skipped + 已有 s3_path
        config_name = payload.config_name
        file_tasks_out: List[FileTaskItem] = []
        if initial_files:
            content_hashes = [f.content_hash for f in initial_files]
            data_file_repo = DataFileRepository(self.session)
            existing_files = await data_file_repo.get_by_repo_and_content_hashes(
                repo_entity.id, content_hashes
            )
            existing_by_hash = {f.content_hash: f for f in existing_files}

            file_task_repo = FileUploadTaskRepository(self.session)
            file_task_entities: List[FileUploadTask] = []
            for f in initial_files:
                split_name = f.split_name or "default"
                data_file = existing_by_hash.get(f.content_hash)
                if data_file is not None:
                    status = "skipped"
                    s3_path_for_db = data_file.s3_path
                    s3_path_for_response = data_file.s3_path
                else:
                    status = "pending"
                    s3_path_for_db = ""
                    s3_path_for_response = self._build_s3_path(
                        S3_BUCKET_NAME,
                        namespace,
                        repo,
                        branch,
                        config_name or "default",
                        split_name,
                        f.content_hash,
                        f.filename,
                    )
                file_tasks_out.append(
                    FileTaskItem(
                        content_hash=f.content_hash,
                        filename=f.filename,
                        status=status,
                        s3_path=s3_path_for_response,
                    )
                )
                file_task_entities.append(
                    FileUploadTask(
                        version_task_id=task.id,
                        repo_id=repo_entity.id,
                        content_hash=f.content_hash,
                        filename=f.filename,
                        status=status,
                        size_bytes=int(f.size_bytes or 0),
                        uploaded_bytes=0,
                        s3_path=s3_path_for_db or "",
                    )
                )
            await file_task_repo.create_many(file_task_entities)

        return CreateUploadTaskResponse(
            task_id=task.id,
            version_seq=task.version_seq,
            branch=task.branch,
            config_name=config_name,
            file_tasks=file_tasks_out,
        )

    async def get_upload_task(
        self, namespace: str, repo: str, task_id: int
    ) -> Optional[UploadTaskResponse]:
        """
        查询版本上传任务状态及文件任务统计。
        用于客户端轮询或展示上传进度；校验 namespace/repo 与任务所属仓库一致。
        """
        repo_repo = DatasetRepoRepository(self.session)
        repo_entity = await repo_repo.get_by_namespace_repo_name(namespace, repo)
        if repo_entity is None:
            return None

        task_repo = VersionUploadTaskRepository(self.session)
        task = await task_repo.get_by_id(task_id)
        if task is None or task.repo_id != repo_entity.id:
            return None

        # 统计失败文件数并组装响应
        file_task_repo = FileUploadTaskRepository(self.session)
        file_tasks = await file_task_repo.list_by_version_task_id(task_id, limit=10000)
        failed_files = sum(1 for f in file_tasks if f.status == "failed")
        return self._build_upload_task_response(task, failed_files=failed_files)

    async def append_upload_task_file(
        self,
        namespace: str,
        repo: str,
        task_id: int,
        payload: AppendUploadTaskFileRequest,
    ) -> Optional[AppendUploadTaskFileResponse]:
        """向已有上传任务追加一个文件。"""
        repo_repo = DatasetRepoRepository(self.session)
        repo_entity = await repo_repo.get_by_namespace_repo_name(namespace, repo)
        if repo_entity is None:
            return None

        task_repo = VersionUploadTaskRepository(self.session)
        task = await task_repo.get_by_id(task_id)
        if task is None or task.repo_id != repo_entity.id:
            return None

        file_task = await self._append_file_to_upload_task(
            repo_entity=repo_entity,
            task=task,
            config_name=payload.config_name or "default",
            namespace=namespace,
            repo=repo,
            file_item=payload,
        )
        refreshed_task = await task_repo.get_by_id(task_id)
        if refreshed_task is not None:
            task = refreshed_task
        return AppendUploadTaskFileResponse(task_id=task.id, file_task=file_task)

    async def complete_upload(
        self,
        namespace: str,
        repo: str,
        task_id: int,
        payload: UploadCompleteRequest,
        created_by: Optional[str] = None,
        client_ip: Optional[str] = None,
        user_agent: Optional[str] = None,
        *,
        enqueue_sync_task: Optional[
            Callable[[int, str, int, Optional[str]], Awaitable[None]]
        ] = None,
        auto_sync_project_id: Optional[int] = None,
        schedule_language_detection: Optional[Callable[[int], None]] = None,
        schedule_encode_metrics: Optional[Callable[[int, str], None]] = None,
        schedule_dataset_analysis: Optional[Callable[[int, int, str, str, str, List[str], Optional[str], Optional[str]], None]] = None,
    ) -> Optional[UploadCompleteResponse]:
        """
        完成上传：将单个 config 合并到同一 repo_id+branch 最新版本的 all_configs，
        生成新 version_seq 并插入 dataset_versions_tb；更新 version_upload_tasks / file_upload_tasks；
        成功文件写入 data_files（若尚未存在）。
        当本次上传状态为 success 且调用方传入 enqueue_sync_task 与 auto_sync_project_id 时，
        会自动将「同步到 AIS」任务投递到队列（通常为当前 Token 的 ais_project_id）。
        若 ``metadata_json.delivery_registration`` 为真（Energon ``energon_deliver_to_compass`` 交付登记），
        不投递自动同步（数据已在 Compass，无需再推 AIS）。
        当 final_status 为 success、提供 ``schedule_encode_metrics`` 且 ``metadata_json.delivery_registration``
        为真时，才将 encode 统计任务入队（普通 ``compass_push_to_hub`` 上传不入队，避免与 Energon 交付路径混淆）。
        """
        overall_start = time.perf_counter()

        # 1. 校验仓库与任务存在且归属一致
        repo_repo = DatasetRepoRepository(self.session)
        repo_entity = await repo_repo.get_by_namespace_repo_name(namespace, repo)
        if repo_entity is None:
            return None
        task_repo = VersionUploadTaskRepository(self.session)
        task = await task_repo.get_by_id(task_id)
        if task is None or task.repo_id != repo_entity.id:
            return None

        version_tb_repo = DatasetVersionTbRepository(self.session)
        latest_version = await version_tb_repo.get_latest_by_branch(repo_entity.id, task.branch)

        # 2. 校验 S3 路径：仅接受 s3:// 格式，拒绝客户端误传的本地路径（如 /var/folders/...）
        def _is_valid_s3_path(path: Optional[str]) -> bool:
            return bool(path and path.startswith("s3://") and len(path) > 5)

        # 3. 将客户端上传的单个 config 转为 dict（与 all_configs 中单项结构一致），并过滤非法 s3_path；含 num_rows 供合并与汇总 metadata.num_rows
        incoming_config = {
            "name": payload.config.name,
            "features": payload.config.features,
            "splits": [
                {
                    "name": s.name,
                    "files": [
                        {
                            "filename": f.filename,
                            "s3_path": f.s3_path,
                            "content_hash": f.content_hash,
                            "size_bytes": f.size_bytes,
                            "type": f.type,
                        }
                        for f in s.files
                        if _is_valid_s3_path(f.s3_path)
                    ],
                    **({"num_rows": s.num_rows} if s.num_rows is not None else {}),
                }
                for s in payload.config.splits
            ],
        }
        for _opt in (
            "storage_format",
            "record_profile",
            "delivery_meta",
            "verify_key",
            "delivery_blend_index",
        ):
            v = getattr(payload.config, _opt, None)
            if v is not None:
                incoming_config[_opt] = v

        incoming_verify_merged = DatasetUploadService._incoming_data_verify_report_dict(payload.config)

        report_by_config: Dict[str, Any] = {}
        if latest_version is not None:
            prev = getattr(latest_version, "data_verify_report", None)
            if isinstance(prev, dict):
                report_by_config = dict(prev)
        if incoming_verify_merged:
            report_by_config[payload.config_name] = incoming_verify_merged
        version_data_verify_report: Optional[Dict[str, Any]] = (
            report_by_config if report_by_config else None
        )

        # 4. 合并 config：与同分支最新版本的 all_configs.configs 合并（按 config_name / split_name 规则）
        latest_configs = get_configs_list_from_all_configs(
            latest_version.all_configs if latest_version else None
        )
        merged_configs = self._merge_all_configs(
            latest_configs,
            incoming_config,
            payload.config_name,
            payload.split_name,
        )
        # 汇总阶段：计算每个 config 的 num_rows，得到 all_configs 数组
        final_all_configs = self._build_all_configs_with_num_rows(merged_configs)
        storage_mode = (getattr(repo_entity, "storage_mode", None) or "").strip().lower()
        fs_cache: Dict[int, Dict[str, int]] = {}
        final_all_configs = [
            self._enrich_filesystem_reference_config(c, storage_mode, fs_cache) if isinstance(c, dict) else c
            for c in final_all_configs
        ]

        branch_for_path = (payload.branch or task.branch or "main").strip()
        path_cfg_err = DatasetUploadService._s3_path_branch_config_mismatch_message(
            final_all_configs, branch_for_path
        )
        if path_cfg_err:
            await DatasetUploadService._fail_version_upload_task(
                task_repo, task, path_cfg_err
            )
            raise AppException(path_cfg_err, status_code=400)

        cross_cfg_err = DatasetUploadService._cross_config_content_hash_conflict_message(
            final_all_configs
        )
        if cross_cfg_err:
            await DatasetUploadService._fail_version_upload_task(
                task_repo, task, cross_cfg_err
            )
            raise AppException(cross_cfg_err, status_code=400)

        # 4.1 比对合并结果（文档步骤 9）：若存在上一版本且合并后 all_configs 与上一版本完全相同，则不创建新版本
        if latest_version is not None:
            prev_raw = parse_json_field(latest_version.all_configs)
            if self._all_configs_equal(prev_raw, final_all_configs):
                await DatasetUploadService._fail_version_upload_task(
                    task_repo,
                    task,
                    "No data update, no need to create a new version.",
                )
                raise AppException(
                    "No data update, no need to create a new version.",
                    status_code=400,
                )

        # 5. 门户展示用的版本级总行数/总大小：优先登记的全量 JSONL 行数与体积（filesystem_reference），
        # 否则与各 config.num_rows / 已上传 Parquet 文件 size_bytes 一致。
        portal_total_rows = sum(DatasetUploadService._portal_rows_one_config(c) for c in final_all_configs)
        portal_size_bytes = sum(DatasetUploadService._portal_size_bytes_one_config(c) for c in final_all_configs)

        final_metadata: Dict[str, Any] = dict(payload.metadata_json or {})
        if portal_total_rows >= 0:
            final_metadata["num_rows"] = portal_total_rows
        # 元数据自解析：仅当字段为空时填充 size_categories、modalities、libraries、task_categories、task_l1～l4、tags、pretty_name；language 由后台异步任务检测后写回
        modalities = infer_modality(final_all_configs)
        final_metadata = merge_auto_parsed_metadata(
            final_metadata,
            all_configs=final_all_configs,
            num_rows=portal_total_rows,
            size_bytes=portal_size_bytes or None,
            namespace=namespace,
            repo=repo,
            language_override=None,
        )
        DatasetUploadService._attach_studio_last_upload_to_metadata(
            final_metadata,
            final_all_configs,
            payload.config_name,
            payload.split_name,
            incoming_config,
        )

        parent_version_seqs_dict: Optional[Dict[str, Any]] = None
        if task.error_details and isinstance(task.error_details, dict):
            parent_seqs_input = task.error_details.get("parent_version_seqs")
            parent_version_seqs_dict = parent_seqs_input

        parent_versions = self._get_parent_versions(
            namespace=namespace,
            repo=repo,
            parent_versions_input=parent_version_seqs_dict,
        )
        parent_versions_str = (
            json.dumps(parent_versions, ensure_ascii=False)
            if parent_versions
            else None
        )

        # 根据本版本 config 的 features 自动解析 schema_format 和 scene，不依赖用户传入
        schema_format = infer_schema_format(incoming_config) or ""
        scene = infer_scene(incoming_config) or ""

        # 继承上一版本中未变更 config 的分析报告，避免重复计算。
        # 只保留 final_all_configs 中实际存在且非本次上传 config 的 key，
        # 防止已删除 config 的孤儿 key 被带入新版本。
        inherited_sft_report: Optional[Dict[str, Any]] = None
        inherited_lang_report: Optional[Dict[str, Any]] = None
        if latest_version is not None:
            uploaded_cfg_prefix = f"{payload.config_name}:"
            surviving_cfg_prefixes: set[str] = set()
            for c in final_all_configs:
                cn = c.get("name", "default") if isinstance(c, dict) else "default"
                if cn != payload.config_name:
                    surviving_cfg_prefixes.add(f"{cn}:")

            def _keep(key: str) -> bool:
                return any(key.startswith(p) for p in surviving_cfg_prefixes)

            prev_sft = getattr(latest_version, "sft_stats_report", None)
            if isinstance(prev_sft, dict):
                inherited_sft_report = {
                    k: v for k, v in prev_sft.items() if _keep(k)
                }
            prev_lang = getattr(latest_version, "language_report", None)
            if isinstance(prev_lang, dict):
                inherited_lang_report = {
                    k: v for k, v in prev_lang.items() if _keep(k)
                }

        new_version = DatasetVersionTb(
            repo_id=repo_entity.id,
            version_seq=task.version_seq,
            branch=task.branch,
            all_configs=final_all_configs,
            current_config=(
                (final_all_configs[0]["name"] if final_all_configs else None)
                or (payload.config_name or "")
            ),
            metadata_json=final_metadata if final_metadata else None,
            data_verify_report=version_data_verify_report,
            sft_stats_report=inherited_sft_report or None,
            language_report=inherited_lang_report or None,
            size_bytes=int(portal_size_bytes or 0),
            commit_message=task.commit_message,
            parent_versions=parent_versions_str,
            pipeline_s3_path=payload.pipeline_s3_path or "",
            client_version=(
                (payload.client_version or getattr(task, "client_version", None) or "")
            ),
            created_by=created_by or "",
            client_ip=client_ip or "",
            user_agent=user_agent or "",
            schema_format=schema_format,
            scene=scene,
        )
        version_start = time.perf_counter()
        new_version = await version_tb_repo.create(new_version)
        self._log_event(
            "upload_version_saved",
            repo_id=repo_entity.id,
            version_id=new_version.id,
            elapsed_seconds=round(time.perf_counter() - version_start, 3),
        )

        from app.services.dataset.dataset_portal_service import sync_repo_cache_from_version
        await sync_repo_cache_from_version(self.session, repo_entity.id, new_version)

        if "text" in modalities and schedule_language_detection is not None and schedule_dataset_analysis is None:
            schedule_language_detection(new_version.id)

        # 6. 更新 file_upload_tasks 状态与 s3_path；config 中带合法 s3_path 的视为成功，并写入 data_files（若不存在）
        file_task_repo = FileUploadTaskRepository(self.session)
        file_tasks = await file_task_repo.list_by_version_task_id(task_id, limit=10000)
        status_by_hash = {s.content_hash: s for s in payload.file_statuses}
        content_hash_to_file_info: Dict[str, Dict[str, Any]] = {}
        for split in payload.config.splits:
            for f in split.files:
                if not _is_valid_s3_path(f.s3_path):
                    continue
                content_hash_to_file_info[f.content_hash] = {
                    "filename": f.filename,
                    "s3_path": f.s3_path,
                    "size_bytes": f.size_bytes,
                    "type": f.type,
                }
        data_file_repo = DataFileRepository(self.session)
        data_files_to_create: List[DataFile] = []
        updates: List[Tuple[FileUploadTask, dict]] = []
        for ft in file_tasks:
            st = status_by_hash.get(ft.content_hash)
            if st is None:
                continue
            info = content_hash_to_file_info.get(ft.content_hash)
            # 以 config 中合法 s3_path 为准：config 里已有该文件的合法 S3 路径即视为上传成功，
            # 不依赖客户端 file_statuses（客户端可能误报 failed 并带上本地路径错误信息）
            if info:
                update_dict = {
                    "status": "success",
                    "error_message": None,
                    "s3_path": info["s3_path"],
                    "uploaded_bytes": info.get("size_bytes") or ft.size_bytes or 0,
                }
                existing = await data_file_repo.get_by_repo_and_content_hash(
                    repo_entity.id, ft.content_hash
                )
                if existing is None:
                    data_files_to_create.append(
                        DataFile(
                            repo_id=repo_entity.id,
                            filename=info["filename"],
                            s3_path=info["s3_path"],
                            content_hash=ft.content_hash,
                            size_bytes=info.get("size_bytes") or 0,
                            file_type=info.get("type") or "",
                        )
                    )
            else:
                # config 中无该文件的合法 s3_path，按客户端状态；若客户端标 success 则视为非法路径失败
                status = st.status if st.status != "success" else "failed"
                raw_msg = (
                    st.error_message
                    if st.status != "success"
                    else "invalid s3_path: must be s3://bucket/key, got local or invalid path"
                )
                # 不持久化客户端可能误传的本地路径（如 /var/folders/...），避免回显
                if raw_msg and ("/var/folders" in raw_msg or "No such file or directory" in raw_msg):
                    raw_msg = "upload failed (client reported file error; see client logs)"
                update_dict = {
                    "status": status,
                    "error_message": raw_msg or "upload failed (no valid s3_path in config)",
                }
            updates.append((ft, update_dict))
        if data_files_to_create:
            await data_file_repo.create_many(data_files_to_create)
        if updates:
            await file_task_repo.update_many(updates)

        # 7. 按实际更新的 file_tasks 状态汇总，更新 version_upload_tasks 的 completed_files / failed_files / status
        completed_files = sum(1 for _ft, d in updates if d.get("status") == "success")
        failed_files = sum(1 for _ft, d in updates if d.get("status") == "failed")
        final_status = "success" if failed_files == 0 else "failed"
        await task_repo.update_by_id(
            task.id,
            {
                "status": final_status,
                "completed_files": completed_files,
                "failed_files": failed_files,
                "completed_at": datetime.now(timezone.utc),
            },
        )
        task = await task_repo.get_by_id(task.id)
        if task is None:
            raise RuntimeError("Failed to refresh upload task")

        if final_status == "success":
            await self._ensure_compass_s3_storage_mode_for_upload(repo_repo, repo_entity)

        # 上传成功且可能自动同步：再次校验 project_id 对应「未软删除」的 compass_ais_project（与路由一致，防遗漏调用）
        if (
            final_status == "success"
            and enqueue_sync_task is not None
            and auto_sync_project_id is not None
        ):
            ais_proj_repo = CompassAisProjectRepository(self.session)
            allowed_ais = await ais_proj_repo.get_ais_project_ids()
            try:
                _pid = int(auto_sync_project_id)
            except (TypeError, ValueError):
                auto_sync_project_id = None
            else:
                if _pid not in allowed_ais:
                    auto_sync_project_id = None

        # 上传成功且调用方配置了自动同步：仅当 repo_source 为 compass 且本地存储时投递（与方案§1.1、§二一致）
        # Energon 交付在 metadata_json 中置 delivery_registration，仅登记到 Compass，不自动同步 AIS
        repo_source = (getattr(repo_entity, "repo_source", None) or "").strip().lower()
        storage_mode = (getattr(repo_entity, "storage_mode", None) or "").strip().lower()
        skip_ais_auto_sync = bool(final_metadata.get("delivery_registration"))
        if (
            final_status == "success"
            and enqueue_sync_task is not None
            and auto_sync_project_id is not None
            and repo_source == "compass"
            and storage_mode != "ais_reference"
            and not skip_ais_auto_sync
        ):
            await enqueue_sync_task(
                repo_entity.id,
                new_version.version_seq,
                auto_sync_project_id,
                created_by,
            )
            self._log_event(
                "upload_complete_auto_sync_queued",
                repo_id=repo_entity.id,
                version_seq=new_version.version_seq,
                project_id=auto_sync_project_id,
            )
        elif final_status == "success" and enqueue_sync_task is not None:
            # 未投递自动同步时打日志，便于排查：需 token.ais_project_id 在未软删除的 compass_ais_project 中
            reasons = []
            if auto_sync_project_id is None:
                reasons.append(
                    "token.ais_project_id missing, not in active compass_ais_project, or project soft-deleted"
                )
            if repo_source != "compass":
                reasons.append(f"repo.repo_source={repr(repo_source)} (required: compass)")
            if storage_mode == "ais_reference":
                reasons.append("repo.storage_mode=ais_reference (upload sync N/A)")
            if skip_ais_auto_sync:
                reasons.append("metadata_json.delivery_registration (energon deliver; skip AIS auto-sync)")
            self._log_event(
                "upload_complete_auto_sync_skipped",
                repo_id=repo_entity.id,
                version_seq=new_version.version_seq,
                reason="; ".join(reasons),
            )

        if (
            final_status == "success"
            and schedule_encode_metrics is not None
            and bool(final_metadata.get("delivery_registration"))
        ):
            schedule_encode_metrics(new_version.id, payload.config_name)

        _EXCLUDED_STORAGE_MODES = {"ais_reference", "hdfs_reference", "hive_reference"}
        if (
            final_status == "success"
            and schedule_dataset_analysis is not None
            and repo_source == "compass"
            and storage_mode not in _EXCLUDED_STORAGE_MODES
        ):
            splits = [s.name for s in payload.config.splits]
            schedule_dataset_analysis(
                new_version.id,
                repo_entity.id,
                namespace,
                repo,
                payload.config_name,
                splits,
                scene,
                schema_format,
                new_version.version_seq,
            )

        self._log_event(
            "upload_complete_finished",
            task_id=task.id,
            version_id=new_version.id,
            elapsed_seconds=round(time.perf_counter() - overall_start, 3),
        )

        return UploadCompleteResponse(
            task=self._build_upload_task_response(task, failed_files=failed_files),
            version_seq=new_version.version_seq,
            version_id=new_version.id,
        )

    async def trigger_sync_to_ais(
        self,
        namespace: str,
        repo_name: str,
        version_seq: str,
        project_id: int,
        *,
        enqueue_sync_task: Optional[
            Callable[[int, str, int, Optional[str]], Awaitable[None]]
        ] = None,
    ) -> int:
        """
        用户手动触发「同步到 AIS」：校验上传任务存在且 status=success；可选投递异步任务。
        返回 repo_id 供调用方执行「写到 commit 映射后响应、轮询放后台」流程。
        enqueue_sync_task: 若提供则投递到任务队列 (repo_id, version_seq, project_id, user_email)，用于非主动同步场景（如 Worker）。
        """
        repo_repo = DatasetRepoRepository(self.session)
        repo_entity = await repo_repo.get_by_namespace_repo_name(namespace, repo_name)
        if repo_entity is None:
            raise AppException("Dataset not found", status_code=404)
        task_repo = VersionUploadTaskRepository(self.session)
        task = await task_repo.get_by_repo_version_seq(repo_entity.id, version_seq)
        if task is None:
            raise AppException("Upload task not found for this version", status_code=404)
        if task.status != "success":
            raise AppException(
                "Upload task is not in success status; sync to AIS only applies after upload completed",
                status_code=400,
            )
        commit_mapping_repo = DsAisVersionCommitMappingRepository(self.session)
        existing = await commit_mapping_repo.get_by_repo_version_project(
            repo_entity.id, version_seq, project_id
        )
        if existing and (existing.ais_sync_status or "").lower() == "failed":
            await commit_mapping_repo.set_status_pending_for_retry(existing.id)
            self._log_event(
                "sync_to_ais_retry",
                repo_id=repo_entity.id,
                version_seq=version_seq,
                project_id=project_id,
                commit_mapping_id=existing.id,
            )
        if enqueue_sync_task is not None:
            await enqueue_sync_task(repo_entity.id, version_seq, project_id, None)
        self._log_event(
            "sync_to_ais_triggered",
            repo_id=repo_entity.id,
            version_seq=version_seq,
            task_id=task.id,
            project_id=project_id,
        )
        return repo_entity.id
