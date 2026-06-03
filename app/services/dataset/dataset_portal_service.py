from sqlalchemy import select, func, and_, or_, asc, desc, exists, update, case
from sqlalchemy.ext.asyncio import AsyncSession
import hashlib
import json
import socket
import time

from app.infra.db.models.dataset_repo import (
    DATASET_REPO_LATEST_VERSION_AT_SENTINEL,
    DatasetRepo as DatasetRepoModel,
)
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.repositories.dataset_repo_download_repository import DatasetRepoDownloadRepository
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.schemas.dataset_portal import (
    DatasetDownloaderInfo,
    DatasetRepo,
    DatasetListData,
    DatasetDetail,
    DatasetConfig as DatasetConfigSchema,
    DatasetStats,
    DatasetRowsData,
    coerce_features_map,
)
from app.repositories.compass_admin_ais_version_commit_mapping_repository import (
    DsAisVersionCommitMappingRepository,
)
from app.repositories.compass_admin_ais_repo_mapping_repository import (
    DsAisRepoMappingRepository,
)
from app.infra.db.models.compass_admin_ais_version_commit_mapping import (
    DsAisVersionCommitMapping,
)
from app.infra.config import settings
from app.infra.s3.client import (
    S3_ACCESS_KEY,
    S3_DATASETS_BUCKET_PREFIX,
    S3_SECRET_KEY,
)
from app.infra.s3.retry import (
    S3_RETRY_MAX_ATTEMPTS,
    is_retryable_s3_read_error,
    s3_retry_sleep_seconds,
)
from app.utils.json_utils import get_configs_list_from_all_configs, parse_json_field
from app.services.dataset.preview_rows_cache import (
    get_preview_rows_cache,
    preview_rows_cache_key,
)
from app.services.dataset.encode_metrics_media_decode import (
    fetch_studio_preview_media,
    infer_studio_media_mode_for_field,
)
from app.services.dataset.folder_preview_service import FolderPreviewService
from app.utils.dataset_filter_mapping import (
    expand_language_filter_groups,
    expand_modalities_filter,
    expand_task_filter,
)
from app.services.dataset.metadata_auto_parse import infer_size_categories
from app.services.dataset.upload_service import DatasetUploadService
import pyarrow.parquet as pq
import pyarrow.fs as fs
import logging
import asyncio
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)
_HOSTNAME = socket.gethostname()


class DatasetPreviewReadError(RuntimeError):
    """Raised when Data Studio preview rows cannot be read from parquet storage."""


def _is_retryable_preview_read_error(exc: Exception) -> bool:
    return is_retryable_s3_read_error(exc)


def _preview_retry_sleep_seconds(attempt: int) -> float:
    return s3_retry_sleep_seconds(attempt)


def _has_published_latest_version() -> Any:
    """Only expose repos whose latest version cache points to a real published version."""
    return and_(
        DatasetRepoModel.latest_version_id > 0,
        DatasetRepoModel.latest_version_seq != "",
    )


def _normalize_storage_mode(raw: Optional[str]) -> Optional[str]:
    """API 输出：库中非空则原样返回 storage_mode；NULL 或仅空白则 None。"""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raw = str(raw)
    if not raw.strip():
        return None
    return raw


def _include_ais_commit_link(storage_mode: Optional[str], m: DsAisVersionCommitMapping) -> bool:
    """是否应在详情页展示指向 AIS commit 的链接。"""
    cid = (m.ais_commit_id or "").strip()
    if not cid:
        return False
    if (storage_mode or "").strip().lower() == "ais_reference":
        return True
    return (m.ais_sync_status or "").lower() == "success"


def _json_column_coerce(value: Any) -> Any:
    """部分写入路径下 MySQL JSON 列读回为「再包一层 JSON 的 str」，此处多解一次。"""
    raw = parse_json_field(value)
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        if s[0] in "[{":
            try:
                again = json.loads(s)
                if isinstance(again, (dict, list)):
                    return again
            except (json.JSONDecodeError, TypeError):
                pass
    return raw


def _attach_data_verify_report_to_config(
    config_copy: Dict[str, Any],
    report_by_config_name: Dict[str, Any],
    *,
    sole_report_fallback: bool = False,
) -> None:
    """从版本表 ``data_verify_report`` 按 config name 挂载到详情 config；去掉 all_configs 中历史内嵌键。

    挂载顺序：``name`` → ``delivery_meta.dataset_name``（与 subset 改名后仍能对上旧键）。
    若 ``sole_report_fallback`` 为真且仍未命中，则使用唯一一条报告（单 config + 单键时的旧键残留场景）。
    """
    name = str(config_copy.get("name") or "")
    from_column = report_by_config_name.get(name) if name else None
    if from_column is None and isinstance(config_copy.get("delivery_meta"), dict):
        dn = config_copy["delivery_meta"].get("dataset_name")
        if dn is not None:
            dn_s = str(dn).strip()
            if dn_s:
                from_column = report_by_config_name.get(dn_s)
    if (
        from_column is None
        and sole_report_fallback
        and len(report_by_config_name) == 1
    ):
        sole = next(iter(report_by_config_name.values()))
        if isinstance(sole, dict) and sole:
            from_column = sole
    for embed in ("data_verify", "data_verify_stats", "data_verify_report"):
        config_copy.pop(embed, None)
    if isinstance(from_column, dict) and from_column:
        config_copy["data_verify_report"] = from_column
    else:
        config_copy.pop("data_verify_report", None)


# Data Studio 预览：S3 上 Parquet 顺序读的缓冲与批大小（过大占内存，过小增加请求次数）
_PREVIEW_PARQUET_BUFFER_SIZE = 256 * 1024
_PREVIEW_PARQUET_BATCH_ROWS = 4096


def _to_serializable(value: Any) -> Any:
    # 必须先处理 ndarray：object 列上 .tolist() 可能仍含嵌套 ndarray，需继续递归
    if isinstance(value, np.ndarray):
        return _to_serializable(value.tolist())
    # 覆盖 int64/float32/bool_/bytes_/str_ 等所有 numpy 标量，避免 Pydantic 序列化报错
    if isinstance(value, np.generic):
        return _to_serializable(value.item())
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    return value


def _is_benchmark_metadata(metadata: Optional[Dict[str, Any]]) -> bool:
    """最新版本 metadata 中 benchmark 存在且不为空字符串、空数组时返回 True。"""
    if not metadata or not isinstance(metadata, dict):
        return False
    b = metadata.get("benchmark")
    if b is None:
        return False
    if isinstance(b, str):
        return bool(b.strip())
    if isinstance(b, list):
        return len(b) > 0
    return True


def _metadata_value_to_list(value: Any) -> List[str]:
    """Normalise metadata field to list for set intersection (same-dimension multi-select = union)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [str(x).strip() for x in value if x is not None and str(x).strip()]
    return []


def _metadata_int_num_rows(meta: Dict[str, Any]) -> Optional[int]:
    """版本级 metadata.num_rows（整型）；无法解析时返回 None。"""
    raw = meta.get("num_rows")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _enrich_metadata_for_full_dataset_display(
    metadata: Dict[str, Any],
    configs_with_dvr: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    详情页展示：若 DB 中 ``metadata.num_rows`` 仍为抽样 Parquet 行数，但 config 已挂
    ``data_verify_report.dataset_total_rows`` / ``delivery_meta.dataset_total_rows``（全量），
    则用全量覆盖 ``num_rows`` 并重算 ``size_categories``（不写库；兼容历史版本）。
    """
    cfgs = [c for c in (configs_with_dvr or []) if isinstance(c, dict)]
    if not cfgs:
        return metadata
    portal_rows = sum(DatasetUploadService._portal_rows_one_config(c) for c in cfgs)
    try:
        cur = int(metadata.get("num_rows")) if metadata.get("num_rows") is not None else None
    except (TypeError, ValueError):
        cur = None
    if portal_rows > 0 and (cur is None or portal_rows > cur):
        out = dict(metadata)
        out["num_rows"] = portal_rows
        out["size_categories"] = infer_size_categories(portal_rows)
        return out
    return metadata


def _dataset_repo_list_order_by(sort: str, order: str):
    """列表查询排序子句（全部基于 dataset_repos 列，无需 join）。"""
    sort_key = (sort or "updated_at").strip().lower()
    desc_order = (order or "desc").strip().lower() != "asc"

    if sort_key == "name":
        if desc_order:
            return [
                desc(DatasetRepoModel.namespace),
                desc(DatasetRepoModel.repo_name),
                desc(DatasetRepoModel.id),
            ]
        return [
            asc(DatasetRepoModel.namespace),
            asc(DatasetRepoModel.repo_name),
            asc(DatasetRepoModel.id),
        ]

    if sort_key == "created_at":
        col = DatasetRepoModel.created_at
    elif sort_key == "downloads":
        col = DatasetRepoModel.download_count
    else:
        col = case(
            (
                DatasetRepoModel.latest_version_at
                > DATASET_REPO_LATEST_VERSION_AT_SENTINEL,
                DatasetRepoModel.latest_version_at,
            ),
            else_=func.coalesce(
                DatasetRepoModel.updated_at,
                DatasetRepoModel.created_at,
            ),
        )

    primary = desc(col) if desc_order else asc(col)
    tie = desc(DatasetRepoModel.id) if desc_order else asc(DatasetRepoModel.id)
    return [primary, tie]


async def sync_repo_cache_from_version(
    session: AsyncSession,
    repo_id: int,
    version,
) -> None:
    """Sync repo denormalized cache columns from the given (latest) version.

    Call after creating / updating a version so that list-page queries can
    filter and sort entirely from dataset_repos without joining versions.
    """
    meta = getattr(version, "metadata_json", None)
    if not isinstance(meta, dict):
        meta = {}

    raw_tasks = _metadata_value_to_list(meta.get("task_categories"))
    raw_langs = _metadata_value_to_list(meta.get("language") or meta.get("languages"))
    raw_modalities = _metadata_value_to_list(meta.get("modalities"))

    num_rows = _metadata_int_num_rows(meta)
    if num_rows is not None:
        size_cats = infer_size_categories(num_rows)
    else:
        size_cats = _metadata_value_to_list(meta.get("size_categories"))

    v_upd = getattr(version, "updated_at", None)
    v_created = getattr(version, "created_at", None)
    latest_at = v_upd if v_upd is not None else v_created
    if latest_at is None:
        latest_at = DATASET_REPO_LATEST_VERSION_AT_SENTINEL

    fields = {
        "latest_version_id": version.id,
        "latest_version_seq": version.version_seq,
        "latest_version_author": (getattr(version, "created_by", None) or ""),
        "latest_version_at": latest_at,
        "scene": str(getattr(version, "scene", None) or ""),
        "schema_format": str(getattr(version, "schema_format", None) or ""),
        "is_benchmark": _is_benchmark_metadata(meta),
        "cached_task_categories": ",".join(raw_tasks) if raw_tasks else None,
        "cached_languages": ",".join(raw_langs) if raw_langs else None,
        "cached_modalities": ",".join(raw_modalities) if raw_modalities else None,
        "cached_size_categories": ",".join(size_cats) if size_cats else None,
        "cached_num_rows": num_rows if num_rows is not None else 0,
        "cached_size_bytes": int(getattr(version, "size_bytes", None) or 0),
    }

    from app.infra.db.models.dataset_repo import DatasetRepo as _RepoModel
    await session.execute(
        update(_RepoModel).where(_RepoModel.id == repo_id).values(**fields)
    )
    await session.commit()


class DatasetPortalService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.repo_repository = DatasetRepoRepository(session)
        self.version_repository = DatasetVersionTbRepository(session)
        self.folder_preview_service = FolderPreviewService()

    @staticmethod
    def _build_version_seq_items(versions: List[DatasetVersionTb]) -> List[Dict[str, Any]]:
        return [
            {
                "version_seq": v.version_seq,
                "created_by": v.created_by,
                "created_at": v.created_at,
                "client_version": getattr(v, "client_version", None),
            }
            for v in versions
        ]

    async def list_datasets(
        self,
        page: int = 1,
        page_size: int = 20,
        namespace: Optional[str] = None,
        sort: str = "updated_at",
        order: str = "desc",
        search: Optional[str] = None,
        repo_source: Optional[str] = None,
        storage_mode: Optional[str] = None,
        created_by: Optional[str] = None,
        is_benchmark: Optional[bool] = None,
        task_categories: Optional[str] = None,
        languages: Optional[str] = None,
        modalities: Optional[str] = None,
        size_categories: Optional[str] = None,
        scene: Optional[str] = None,
        schema_format: Optional[str] = None,
        latest_version_author: Optional[str] = None,
    ) -> DatasetListData:
        query = select(DatasetRepoModel)
        conditions = []

        conditions.append(_has_published_latest_version())

        if created_by and created_by.strip():
            email_norm = created_by.strip().lower()
            conditions.append(exists().where(
                DatasetVersionTb.repo_id == DatasetRepoModel.id,
                func.lower(DatasetVersionTb.created_by) == email_norm,
            ))

        if namespace:
            conditions.append(DatasetRepoModel.namespace == namespace)
        if repo_source and repo_source.strip():
            conditions.append(DatasetRepoModel.repo_source == repo_source.strip())

        if storage_mode and storage_mode.strip():
            sm = storage_mode.strip().lower()
            if sm == "local":
                sm = "compass_s3"
            if sm == "compass_s3":
                conditions.append(
                    DatasetRepoModel.storage_mode.in_(["compass_s3", "local"])
                )
            elif sm == "ais_reference":
                conditions.append(DatasetRepoModel.storage_mode == "ais_reference")
            else:
                conditions.append(DatasetRepoModel.storage_mode == sm)

        if search:
            pattern = f"%{search}%"
            conditions.append(or_(
                DatasetRepoModel.namespace.like(pattern),
                DatasetRepoModel.repo_name.like(pattern),
            ))

        # --- Denormalized filter fields (single-table SQL, no version join) ---
        if scene:
            scene_list = [s.strip() for s in scene.split(",") if s.strip()]
            if scene_list:
                conditions.append(or_(
                    *[func.find_in_set(s, DatasetRepoModel.scene) > 0 for s in scene_list]
                ))

        if schema_format:
            sf_list = [s.strip() for s in schema_format.split(",") if s.strip()]
            if sf_list:
                conditions.append(DatasetRepoModel.schema_format.in_(sf_list))

        if is_benchmark:
            conditions.append(DatasetRepoModel.is_benchmark == True)  # noqa: E712

        task_categories_list = expand_task_filter(task_categories)
        if task_categories_list:
            conditions.append(or_(
                *[func.find_in_set(t, DatasetRepoModel.cached_task_categories) > 0
                  for t in task_categories_list]
            ))

        languages_list_groups = expand_language_filter_groups(languages)
        if languages_list_groups:
            for group in languages_list_groups:
                conditions.append(or_(
                    *[func.find_in_set(v, DatasetRepoModel.cached_languages) > 0
                      for v in group]
                ))

        modalities_list = expand_modalities_filter(modalities)
        if modalities_list:
            conditions.append(or_(
                *[func.find_in_set(m, DatasetRepoModel.cached_modalities) > 0
                  for m in modalities_list]
            ))

        size_categories_list = [s.strip() for s in (size_categories or "").split(",") if s.strip()]
        if size_categories_list:
            conditions.append(or_(
                *[func.find_in_set(s, DatasetRepoModel.cached_size_categories) > 0
                  for s in size_categories_list]
            ))

        if latest_version_author and latest_version_author.strip():
            conditions.append(
                DatasetRepoModel.latest_version_author == latest_version_author.strip()
            )

        if conditions:
            query = query.where(and_(*conditions))
        query = query.order_by(*_dataset_repo_list_order_by(sort, order))

        # SQL-level count + pagination — no in-memory filtering
        count_query = select(func.count(DatasetRepoModel.id))
        if conditions:
            count_query = count_query.where(and_(*conditions))
        count_result = await self.session.execute(count_query)
        total = count_result.scalar_one()

        offset = (page - 1) * page_size
        query = query.limit(page_size).offset(offset)
        result = await self.session.execute(query)
        repos = result.scalars().all()

        # Build response entirely from repo columns — zero version-table queries
        items = []
        for repo in repos:
            lva = repo.latest_version_at
            lva_real = lva and lva > DATASET_REPO_LATEST_VERSION_AT_SENTINEL
            version_seqs = (
                [
                    {
                        "version_seq": repo.latest_version_seq,
                        "created_by": repo.latest_version_author or None,
                        "created_at": lva if lva_real else None,
                    }
                ]
                if repo.latest_version_seq
                else []
            )
            repo_dict = {
                "id": repo.id,
                "namespace": repo.namespace,
                "repo_name": repo.repo_name,
                "description": repo.repo_description,
                "private": repo.private,
                "created_by": repo.created_by,
                "created_at": repo.created_at,
                "updated_at": (lva if lva_real else None) or repo.updated_at,
                "repo_source": repo.repo_source,
                "storage_mode": _normalize_storage_mode(getattr(repo, "storage_mode", None)),
                "schema_format": repo.schema_format,
                "scene": repo.scene,
                "version_seqs": version_seqs,
                "is_benchmark": repo.is_benchmark or False,
                "task_categories": repo.cached_task_categories.split(",") if repo.cached_task_categories else None,
                "language": repo.cached_languages.split(",") if repo.cached_languages else None,
                "size_categories": repo.cached_size_categories.split(",") if repo.cached_size_categories else None,
                "modalities": repo.cached_modalities.split(",") if repo.cached_modalities else None,
                "num_rows": getattr(repo, "cached_num_rows", None),
                "size_bytes": getattr(repo, "cached_size_bytes", None),
                "download_count": getattr(repo, "download_count", 0) or 0,
            }
            items.append(DatasetRepo.model_validate(repo_dict))

        return DatasetListData(
            total=total,
            page=page,
            page_size=page_size,
            items=items,
        )

    async def list_authors(self) -> List[str]:
        """Return distinct non-null latest_version_author values, sorted alphabetically."""
        stmt = (
            select(DatasetRepoModel.latest_version_author)
            .where(
                DatasetRepoModel.latest_version_author.isnot(None),
                DatasetRepoModel.latest_version_author != "",
                _has_published_latest_version(),
            )
            .distinct()
            .order_by(DatasetRepoModel.latest_version_author)
        )
        result = await self.session.execute(stmt)
        return [row[0] for row in result.all()]

    async def get_dataset_versions(
        self, namespace: str, name: str
    ) -> Optional[List[Dict[str, Any]]]:
        repo = await self.repo_repository.get_by_namespace_repo_name(namespace, name)
        if repo is None:
            return None

        versions = await self.version_repository.list_by_repo_id(repo.id, limit=1000, offset=0)
        return self._build_version_seq_items(list(versions))

    async def get_dataset_detail(
        self, namespace: str, name: str, version_seq: Optional[str] = None
    ) -> Optional[DatasetDetail]:
        # 获取仓库
        repo = await self.repo_repository.get_by_namespace_repo_name(namespace, name)
        if repo is None:
            return None

        # 根据 version_seq 获取版本，如果没有指定则获取最新版本
        if version_seq:
            version = await self.version_repository.get_by_repo_version_seq(repo.id, version_seq)
        else:
            version = await self.version_repository.get_latest_by_repo_id(repo.id)

        if version is None:
            return None

        all_configs_raw = _json_column_coerce(version.all_configs)
        configs_list = get_configs_list_from_all_configs(all_configs_raw)
        report_by_config_name = _json_column_coerce(version.data_verify_report)
        if not isinstance(report_by_config_name, dict):
            report_by_config_name = {}
        # 处理 configs，移除 splits 中的 files 字段
        processed_configs = []
        for config_data in configs_list:
            if isinstance(config_data, dict):
                config_copy = dict(config_data)
                # 处理 splits，移除 files 字段并计算 num_bytes
                splits = config_copy.get("splits", [])
                processed_splits = []
                for split in splits:
                    if isinstance(split, dict):
                        split_copy = dict(split)
                        files = split_copy.pop("files", [])
                        num_bytes = split_copy.pop("size_bytes", None)
                        if num_bytes is None:
                            num_bytes = sum(f.get("size_bytes", 0) for f in files if isinstance(f, dict))
                        num_rows = split_copy.get("num_rows") or split_copy.get("num_examples")
                        processed_split = {
                            "name": split_copy.get("name", ""),
                            "num_bytes": num_bytes,
                            "num_rows": num_rows,
                        }
                        # 保留其他字段
                        for key in ["shard_lengths", "original_shard_lengths"]:
                            if key in split_copy:
                                processed_split[key] = split_copy[key]
                        processed_splits.append(processed_split)
                    else:
                        processed_splits.append(split)
                config_copy["splits"] = processed_splits
                _attach_data_verify_report_to_config(
                    config_copy,
                    report_by_config_name,
                    sole_report_fallback=len(configs_list) == 1,
                )
                processed_configs.append(config_copy)

        # 与 complete_upload 门户口径一致；须保留 splits.files 才能汇总已上传 Parquet 体积
        configs_for_stats: List[Dict[str, Any]] = []
        for config_data in configs_list:
            if isinstance(config_data, dict):
                cfg = dict(config_data)
                _attach_data_verify_report_to_config(
                    cfg,
                    report_by_config_name,
                    sole_report_fallback=len(configs_list) == 1,
                )
                configs_for_stats.append(cfg)

        configs = [
            DatasetConfigSchema.model_validate(config_data)
            for config_data in processed_configs
        ]

        stats = await self._calculate_stats(version, configs_for_stats)

        metadata = parse_json_field(version.metadata_json) or {}
        if not isinstance(metadata, dict):
            metadata = {}
        metadata = _enrich_metadata_for_full_dataset_display(metadata, processed_configs)
        metadata["version"] = version.version_seq

        # AIS commit 详情页 URL（compass 需同步 success；ais 来源仅登记 commit id 即可）
        ais_sync_urls: List[Dict[str, Any]] = []
        commit_mapping_repo = DsAisVersionCommitMappingRepository(self.session)
        commit_rows = await commit_mapping_repo.list_by_repo_version(
            repo.id, version.version_seq
        )
        ais_base = settings.ais_cli_host.rstrip("/")
        st_mode = _normalize_storage_mode(getattr(repo, "storage_mode", None))
        for m, rm in commit_rows:
            if not _include_ais_commit_link(st_mode, m):
                continue
            url = f"{ais_base}/projects/data/dataset/commit/detail?commitId={m.ais_commit_id}&did={m.ais_dataset_id}&projectId={rm.ais_project_id}&tab=basic-information"
            cid = (m.ais_commit_id or "").strip() or None
            ais_sync_urls.append(
                {
                    "ais_project_id": rm.ais_project_id,
                    "url": url,
                    "ais_commit_id": cid,
                }
            )

        # 仓库级 AIS 数据集入口（did），与 compass_admin_ais_repo_mapping 一致
        ais_dataset_urls: List[Dict[str, Any]] = []
        repo_mapping_repo = DsAisRepoMappingRepository(self.session)
        for rm in await repo_mapping_repo.list_by_repo_id(repo.id):
            did = int(rm.ais_dataset_id)
            pid = int(rm.ais_project_id)
            ds_url = f"{ais_base}/projects/data/dataset/detail?did={did}&projectId={pid}&tab=basic-information"
            dp = getattr(rm, "datasource_path", None)
            ais_dataset_urls.append(
                {
                    "ais_project_id": pid,
                    "ais_dataset_id": did,
                    "url": ds_url,
                    "datasource_path": (dp.strip() if isinstance(dp, str) and dp.strip() else None),
                }
            )

        download_repo = DatasetRepoDownloadRepository(self.session)
        stats_rows = await download_repo.list_downloader_stats_for_repo(repo.id, limit=100)
        download_users = [
            DatasetDownloaderInfo(
                downloader=d,
                download_count=c,
                last_download_at=t,
            )
            for d, c, t in stats_rows
        ]

        pa = _json_column_coerce(getattr(version, "preprocess_artifacts", None))
        preprocess_artifacts: Optional[Dict[str, Any]] = None
        if isinstance(pa, dict) and pa:
            # Soft-deleted BIN artifacts remain in DB for audit, but portal
            # detail should treat them as logically deleted and never expose
            # their S3 paths as usable cache entries.
            active_pa = {
                key: value
                for key, value in pa.items()
                if not (
                    isinstance(value, dict)
                    and str(value.get("status") or "").strip().lower() == "deleted"
                )
            }
            preprocess_artifacts = active_pa or None

        return DatasetDetail.model_validate({
            "id": repo.id,
            "version_id": version.id,
            "namespace": repo.namespace,
            "repo_name": repo.repo_name,
            "description": repo.repo_description,
            "private": repo.private,
            "created_by": repo.created_by,
            "created_at": repo.created_at,
            "updated_at": repo.updated_at,
            "repo_source": repo.repo_source,
            "storage_mode": _normalize_storage_mode(getattr(repo, "storage_mode", None)),
            "download_count": getattr(repo, "download_count", 0) or 0,
            "download_users": download_users,
            "configs": configs,
            "stats": stats,
            "metadata": metadata,
            "version": version.version_seq,
            "pipeline_s3_path": version.pipeline_s3_path,
            "schema_format": getattr(version, "schema_format", None),
            "scene": getattr(version, "scene", None),
            "ais_sync_urls": ais_sync_urls,
            "ais_dataset_urls": ais_dataset_urls,
            "spec": getattr(version, "spec", None),
            "preprocess_artifacts": preprocess_artifacts,
        })

    @staticmethod
    def _normalize_parent_versions(value: Any) -> Dict[str, Dict[str, Any]]:
        def _normalize_one(raw: Any) -> Dict[str, Any]:
            if isinstance(raw, dict):
                raw_type = str(raw.get("type") or "").lower()
                if raw_type == "compass":
                    return {
                        "type": "compass",
                        "namespace": raw.get("namespace"),
                        "repo": raw.get("repo"),
                        "version": raw.get("version"),
                    }
                if raw_type == "hf":
                    data = {"type": "hf"}
                    for key in ("path", "config", "branch", "revision", "url"):
                        if raw.get(key) is not None:
                            data[key] = raw.get(key)
                    return data
                if raw_type == "external":
                    return {"type": "external", "raw": raw.get("raw")}
                # 无 type：按历史数据兜底推断
                if raw.get("path") or raw.get("url"):
                    data = {"type": "hf"}
                    for key in ("path", "config", "branch", "revision", "url"):
                        if raw.get(key) is not None:
                            data[key] = raw.get(key)
                    return data
                if raw.get("version"):
                    return {
                        "type": "compass",
                        "namespace": raw.get("namespace"),
                        "repo": raw.get("repo"),
                        "version": raw.get("version"),
                    }
                return {"type": "external", "raw": json.dumps(raw, ensure_ascii=False)}
            if isinstance(raw, str):
                raw_str = raw.strip()
                if not raw_str:
                    return {"type": "external", "raw": raw_str}
                try:
                    parsed = json.loads(raw_str)
                    if isinstance(parsed, dict):
                        return _normalize_one(parsed)
                except (json.JSONDecodeError, TypeError):
                    pass
                if DatasetPortalService._looks_like_internal_version(raw_str):
                    return {"type": "compass", "namespace": None, "repo": None, "version": raw_str}
                return {"type": "external", "raw": raw_str}
            return {"type": "external", "raw": str(raw)}

        if isinstance(value, dict):
            return {str(i): _normalize_one(v) for i, v in enumerate(value.values())}
        if isinstance(value, list):
            return {str(i): _normalize_one(v) for i, v in enumerate(value)}
        return {}

    @staticmethod
    def _looks_like_internal_version(value: str) -> bool:
        if not isinstance(value, str) or "-v" not in value:
            return False
        suffix = value.rsplit("-v", 1)[-1]
        return suffix.isdigit()

    @staticmethod
    def _parse_external_parent(raw_value: str) -> Dict[str, Any]:
        if not isinstance(raw_value, str):
            return {"raw": raw_value}
        try:
            parsed = json.loads(raw_value)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError):
            pass
        return {"raw": raw_value}

    @staticmethod
    def _lineage_version_metadata(version: DatasetVersionTb) -> Dict[str, Any]:
        """血缘图 internal/target 节点展示用元数据（与 dataset_versions 表一致）。"""
        return {
            "branch": version.branch,
            "created_at": version.created_at.isoformat() if version.created_at else None,
            "client_ip": version.client_ip,
            "user_agent": version.user_agent,
            "created_by": version.created_by,
        }

    async def get_dataset_lineage(
        self,
        namespace: str,
        name: str,
        version: Optional[str] = None,
        max_depth: int = 5,
    ) -> Optional[Dict[str, Any]]:
        repo = await self.repo_repository.get_by_namespace_repo_name(namespace, name)
        if repo is None:
            return None

        if version:
            target_version = await self.version_repository.get_by_repo_version_seq(repo.id, version)
            if target_version is None:
                target_version = await self.version_repository.get_latest_by_branch(repo.id, version)
        else:
            target_version = await self.version_repository.get_latest_by_repo_id(repo.id)
        if target_version is None:
            return None

        def _internal_node_id(ns: str, repo_name: str, version_seq: str) -> str:
            return f"compass:{ns}/{repo_name}:{version_seq}"

        nodes: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, str]] = []
        seen_edges: set[Tuple[str, str]] = set()
        external_node_id_map: Dict[str, str] = {}

        target_node_id = _internal_node_id(namespace, name, target_version.version_seq)
        nodes[target_node_id] = {
            "id": target_node_id,
            "node_type": "target",
            "label": f"{namespace}/{name}@{target_version.version_seq}",
            "namespace": namespace,
            "repo_name": name,
            "version": target_version.version_seq,
            "client_ip": getattr(target_version, "client_ip", None),
            "metadata": self._lineage_version_metadata(target_version),
        }

        queue: List[Tuple[DatasetVersionTb, str, str, int]] = [(target_version, namespace, name, 0)]
        visited_internal_nodes = {target_node_id}
        repo_cache: Dict[Tuple[str, str], Any] = {(namespace, name): repo}
        actual_max_depth = 0

        while queue:
            current_version, current_ns, current_repo_name, depth = queue.pop(0)
            actual_max_depth = max(actual_max_depth, depth)
            if depth >= max_depth:
                continue

            child_node_id = _internal_node_id(current_ns, current_repo_name, current_version.version_seq)
            parent_versions = self._normalize_parent_versions(
                parse_json_field(current_version.parent_versions) or {}
            )
            for parent_obj in parent_versions.values():
                if parent_obj.get("type") == "compass":
                    parent_version_seq = str(parent_obj.get("version") or "")
                    if not parent_version_seq:
                        continue
                    parent_ns = str(parent_obj.get("namespace") or current_ns)
                    parent_repo_name = str(parent_obj.get("repo") or current_repo_name)
                    # 若 version 为 HF 的 JSON（含 url），则作为 external 节点展示 HuggingFace URL
                    try:
                        parsed_version = json.loads(parent_version_seq)
                        if isinstance(parsed_version, dict) and "url" in parsed_version:
                            hf_url = parsed_version.get("url") or parsed_version.get("path") or "external"
                            raw = json.dumps(parent_obj, ensure_ascii=False, sort_keys=True)
                            external_node_id = external_node_id_map.get(raw)
                            if external_node_id is None:
                                external_node_id = f"external:{hashlib.md5(raw.encode('utf-8')).hexdigest()[:16]}"
                                external_node_id_map[raw] = external_node_id
                                nodes[external_node_id] = {
                                    "id": external_node_id,
                                    "node_type": "external",
                                    "label": str(hf_url),
                                    "namespace": None,
                                    "repo_name": None,
                                    "version": None,
                                    "client_ip": None,
                                    "metadata": parsed_version,
                                }
                            edge = (external_node_id, child_node_id)
                            if edge not in seen_edges:
                                seen_edges.add(edge)
                                edges.append({"source": external_node_id, "target": child_node_id, "relation": "parent"})
                            continue
                    except (json.JSONDecodeError, TypeError):
                        pass
                    # 否则按内部节点处理
                    parent_node_id = _internal_node_id(parent_ns, parent_repo_name, parent_version_seq)
                    if parent_node_id not in nodes:
                        nodes[parent_node_id] = {
                            "id": parent_node_id,
                            "node_type": "internal",
                            "label": f"{parent_ns}/{parent_repo_name}@{parent_version_seq}",
                            "namespace": parent_ns,
                            "repo_name": parent_repo_name,
                            "version": parent_version_seq,
                            "client_ip": None,
                            "metadata": None,
                        }
                    edge = (parent_node_id, child_node_id)
                    if edge not in seen_edges:
                        seen_edges.add(edge)
                        edges.append({"source": parent_node_id, "target": child_node_id, "relation": "parent"})

                    if parent_node_id not in visited_internal_nodes:
                        parent_repo = repo_cache.get((parent_ns, parent_repo_name))
                        if parent_repo is None:
                            parent_repo = await self.repo_repository.get_by_namespace_repo_name(parent_ns, parent_repo_name)
                            repo_cache[(parent_ns, parent_repo_name)] = parent_repo
                        parent_version_obj = None
                        if parent_repo is not None:
                            parent_version_obj = await self.version_repository.get_by_repo_version_seq(
                                parent_repo.id, parent_version_seq
                            )
                        if parent_version_obj is not None:
                            visited_internal_nodes.add(parent_node_id)
                            queue.append((parent_version_obj, parent_ns, parent_repo_name, depth + 1))
                            if parent_node_id in nodes:
                                nodes[parent_node_id]["metadata"] = self._lineage_version_metadata(
                                    parent_version_obj
                                )
                                nodes[parent_node_id]["client_ip"] = getattr(
                                    parent_version_obj, "client_ip", None
                                )
                else:
                    raw = json.dumps(parent_obj, ensure_ascii=False, sort_keys=True)
                    external_node_id = external_node_id_map.get(raw)
                    if external_node_id is None:
                        external_node_id = f"external:{hashlib.md5(raw.encode('utf-8')).hexdigest()[:16]}"
                        external_node_id_map[raw] = external_node_id
                        parsed_external = parent_obj if isinstance(parent_obj, dict) else self._parse_external_parent(raw)
                        label = (
                            parsed_external.get("path")
                            or parsed_external.get("url")
                            or parsed_external.get("raw")
                            or "external"
                        )
                        nodes[external_node_id] = {
                            "id": external_node_id,
                            "node_type": "external",
                            "label": str(label),
                            "namespace": None,
                            "repo_name": None,
                            "version": None,
                            "client_ip": None,
                            "metadata": parsed_external,
                        }
                    edge = (external_node_id, child_node_id)
                    if edge not in seen_edges:
                        seen_edges.add(edge)
                        edges.append({"source": external_node_id, "target": child_node_id, "relation": "parent"})

        return {
            "target_node_id": target_node_id,
            "nodes": list(nodes.values()),
            "edges": edges,
            "stats": {
                "node_count": len(nodes),
                "edge_count": len(edges),
                "max_depth": actual_max_depth,
            },
        }

    async def list_rows(
        self,
        namespace: str,
        name: str,
        subset: str,
        split: str,
        offset: int = 0,
        limit: int = 100,
    ) -> Optional[DatasetRowsData]:
        repo = await self.repo_repository.get_by_namespace_repo_name(namespace, name)
        if repo is None:
            return None

        # 查找 subset 的最新版本。先用 current_config 匹配，若找不到再在 all_configs 里找
        version = await self.version_repository.get_by_repo_id_and_current_config(
            repo.id, subset
        )
        if version is None:
            # Fallback: 用 latest version，然后在 all_configs 里找这个 subset
            version = await self.version_repository.get_latest_by_repo_id(repo.id)
            if version is None:
                return None
            all_configs_fallback = get_configs_list_from_all_configs(parse_json_field(version.all_configs))
            found = any(isinstance(c, dict) and c.get("name") == subset for c in all_configs_fallback)
            if not found:
                return None

        cache = await get_preview_rows_cache()
        cache_key = preview_rows_cache_key(
            namespace=namespace,
            repo_name=name,
            subset=subset,
            split=split,
            offset=offset,
            limit=limit,
            version_seq=(version.version_seq or "").strip(),
        )
        if cache is not None:
            cached = await cache.get(cache_key)
            if cached is not None:
                logger.info(
                    "list_rows host=%s namespace=%s name=%s subset=%s split=%s offset=%s limit=%s version_seq=%s rows_count=%s total_rows=%s cached=%s",
                    _HOSTNAME,
                    namespace,
                    name,
                    subset,
                    split,
                    offset,
                    limit,
                    (version.version_seq or "").strip(),
                    len(cached.rows),
                    cached.total_rows,
                    True,
                )
                return cached.model_copy(deep=True)

        all_configs = get_configs_list_from_all_configs(parse_json_field(version.all_configs))
        if not all_configs:
            return None
        config_data: Optional[Dict[str, Any]] = None
        for cfg in all_configs:
            if isinstance(cfg, dict) and cfg.get("name") == subset:
                config_data = cfg
                break
        if config_data is None:
            if len(all_configs) == 1 and isinstance(all_configs[0], dict):
                config_data = all_configs[0]
            else:
                return None

        features_dict = coerce_features_map(config_data.get("features"))

        # 获取 splits 总行数（优先 num_rows，兼容 num_examples）
        total_rows = 0
        splits = config_data.get("splits", [])
        for s in splits:
            if s.get("name") == split:
                total_rows = s.get("num_rows") or s.get("num_examples", 0)
                break

        rows = await self._read_rows_from_s3(config_data, split, offset, limit)

        result = DatasetRowsData(
            config=subset,
            split=split,
            offset=offset,
            limit=limit,
            total_rows=total_rows,
            features=features_dict,
            rows=rows,
            role_limited=False,
        )
        logger.info(
            "list_rows host=%s namespace=%s name=%s subset=%s split=%s offset=%s limit=%s version_seq=%s rows_count=%s total_rows=%s cached=%s",
            _HOSTNAME,
            namespace,
            name,
            subset,
            split,
            offset,
            limit,
            (version.version_seq or "").strip(),
            len(rows),
            total_rows,
            False,
        )
        should_cache = not (total_rows > 0 and offset < total_rows and len(rows) == 0)
        if cache is not None and should_cache:
            await cache.set(cache_key, result.model_copy(deep=True))
        elif cache is not None and not should_cache:
            logger.warning(
                "skip list_rows cache host=%s namespace=%s name=%s subset=%s split=%s offset=%s limit=%s version_seq=%s rows_count=%s total_rows=%s",
                _HOSTNAME,
                namespace,
                name,
                subset,
                split,
                offset,
                limit,
                (version.version_seq or "").strip(),
                len(rows),
                total_rows,
            )
        return result

    async def get_folder_preview_tree(
        self,
        namespace: str,
        name: str,
        subset: str,
        split: str,
    ) -> Optional[List[Dict[str, Any]]]:
        _, config_data = await self._resolve_version_and_config(namespace, name, subset)
        if config_data is None:
            return None
        delivery_meta = config_data.get("delivery_meta")
        if not isinstance(delivery_meta, dict):
            return None
        manifest_s3_path = str(delivery_meta.get("manifest_s3_path") or "").strip()
        if not manifest_s3_path:
            return None
        return await self.folder_preview_service.list_tree(manifest_s3_path)

    async def get_folder_preview_file(
        self,
        namespace: str,
        name: str,
        subset: str,
        split: str,
        file_path: str,
    ) -> Optional[str]:
        _, config_data = await self._resolve_version_and_config(namespace, name, subset)
        if config_data is None:
            return None
        delivery_meta = config_data.get("delivery_meta")
        if not isinstance(delivery_meta, dict):
            return None
        manifest_s3_path = str(delivery_meta.get("manifest_s3_path") or "").strip()
        if not manifest_s3_path:
            return None
        return await self.folder_preview_service.get_text_file_content(manifest_s3_path, file_path)

    async def get_studio_preview_media(
        self,
        namespace: str,
        name: str,
        subset: str,
        split: str,
        row_offset: int,
        field: str,
        media: Optional[str],
        array_index: int,
    ) -> Optional[Tuple[bytes, str]]:
        """
        按 split 内行号拉取单行，再经 delivery_meta（含行级 overlay）取媒体字节。
        ``media`` 为 None 时按列名 + config.record_profile 推断。
        返回 (bytes, content_type)；无数据或配置问题时返回 None。
        """
        repo = await self.repo_repository.get_by_namespace_repo_name(namespace, name)
        if repo is None:
            return None

        version = await self.version_repository.get_by_repo_id_and_current_config(
            repo.id, subset
        )
        if version is None:
            return None

        all_configs = get_configs_list_from_all_configs(parse_json_field(version.all_configs))
        if not all_configs:
            return None
        config_data: Optional[Dict[str, Any]] = None
        for cfg in all_configs:
            if isinstance(cfg, dict) and cfg.get("name") == subset:
                config_data = cfg
                break
        if config_data is None:
            if len(all_configs) == 1 and isinstance(all_configs[0], dict):
                config_data = all_configs[0]
            else:
                return None

        delivery_meta = config_data.get("delivery_meta")
        if not isinstance(delivery_meta, dict) or not delivery_meta:
            return None

        total_rows = 0
        splits = config_data.get("splits", [])
        for s in splits:
            if isinstance(s, dict) and s.get("name") == split:
                total_rows = s.get("num_rows") or s.get("num_examples", 0)
                break

        if total_rows and row_offset >= int(total_rows):
            return None

        rows = await self._read_rows_from_s3(config_data, split, row_offset, 1)
        if not rows:
            return None

        row = rows[0]
        record_profile = config_data.get("record_profile")
        if isinstance(record_profile, str):
            rp: Optional[str] = record_profile
        else:
            rp = None

        resolved_media = (media or "").strip().lower() or None
        if not resolved_media:
            inferred = infer_studio_media_mode_for_field(field, rp)
            if not inferred:
                raise ValueError("cannot_infer_media")
            resolved_media = inferred

        data, content_type = await asyncio.to_thread(
            fetch_studio_preview_media,
            row,
            field,
            delivery_meta,
            media=resolved_media,
            array_index=array_index,
        )
        return (data, content_type)

    async def _resolve_version_and_config(
        self,
        namespace: str,
        name: str,
        subset: str,
    ) -> Tuple[Optional[DatasetVersionTb], Optional[Dict[str, Any]]]:
        repo = await self.repo_repository.get_by_namespace_repo_name(namespace, name)
        if repo is None:
            return None, None

        version = await self.version_repository.get_by_repo_id_and_current_config(
            repo.id, subset
        )
        if version is None:
            version = await self.version_repository.get_latest_by_repo_id(repo.id)
            if version is None:
                return None, None

        all_configs = get_configs_list_from_all_configs(parse_json_field(version.all_configs))
        if not all_configs:
            return version, None

        config_data: Optional[Dict[str, Any]] = None
        for cfg in all_configs:
            if isinstance(cfg, dict) and cfg.get("name") == subset:
                config_data = cfg
                break
        if config_data is None and len(all_configs) == 1 and isinstance(all_configs[0], dict):
            config_data = all_configs[0]
        return version, config_data

    async def _calculate_stats(
        self,
        version: DatasetVersionTb,
        configs_for_scale: Optional[List[Dict[str, Any]]] = None,
    ) -> DatasetStats:
        """
        总行数 / 总大小：与 ``complete_upload`` 门户口径一致，优先登记的全表行数与
        ``delivery_meta.source_jsonl_total_bytes``；否则为各 config / split 与版本 size_bytes。
        """
        if configs_for_scale is not None:
            scale_cfgs = [c for c in configs_for_scale if isinstance(c, dict)]
        else:
            all_raw = get_configs_list_from_all_configs(parse_json_field(version.all_configs))
            scale_cfgs = [c for c in all_raw if isinstance(c, dict)]

        num_configs = len(scale_cfgs)
        total_rows = sum(DatasetUploadService._portal_rows_one_config(c) for c in scale_cfgs)

        computed_size = sum(DatasetUploadService._portal_size_bytes_one_config(c) for c in scale_cfgs)
        total_dataset_size = computed_size if computed_size > 0 else (version.size_bytes or 0)

        return DatasetStats(
            num_configs=num_configs,
            total_rows=total_rows,
            total_dataset_size=total_dataset_size,
        )

    # 流式读取 parquet，支持 offset/limit 分页
    async def _read_rows_from_s3(
            self,
            config_data: Dict[str, Any],
            split: str,
            offset: int,
            limit: int,
    ) -> List[Dict[str, Any]]:
        endpoint = S3_DATASETS_BUCKET_PREFIX
        access_key = S3_ACCESS_KEY
        secret_key = S3_SECRET_KEY

        def _parse_split_files() -> List[Dict[str, str]]:
            splits = config_data.get("splits", [])
            for s in splits:
                if s.get("name") != split:
                    continue
                files = s.get("files", [])
                file_infos = []
                for f in files:
                    s3_path = f.get("s3_path", "")
                    path = s3_path[5:] if s3_path.startswith("s3://") else s3_path
                    parts = path.split("/", 1)
                    if len(parts) != 2:
                        continue
                    bucket, key = parts
                    file_infos.append({
                        "bucket": bucket,
                        "key": key,
                        "file_type": f.get("type") or ("parquet" if key.endswith(".parquet") else "unknown"),
                    })
                return file_infos
            return []

        def _read_parquet(
            file_info: Dict[str, str],
            start: int,
            remaining: int,
            s3: fs.S3FileSystem,
        ) -> Tuple[List[Dict[str, Any]], int]:
            path = f"{file_info['bucket']}/{file_info['key']}"
            for attempt in range(1, S3_RETRY_MAX_ATTEMPTS + 1):
                try:
                    pf = pq.ParquetFile(
                        path,
                        filesystem=s3,
                        buffer_size=_PREVIEW_PARQUET_BUFFER_SIZE,
                    )
                    total_rows_in_file = pf.metadata.num_rows
                    if start >= total_rows_in_file or total_rows_in_file == 0:
                        return [], total_rows_in_file

                    md = pf.metadata
                    num_rg = md.num_row_groups
                    rg_sizes = [md.row_group(i).num_rows for i in range(num_rg)]
                    cum = 0
                    first_rg: Optional[int] = None
                    skip_within_rg = 0
                    for i, n in enumerate(rg_sizes):
                        if start < cum + n:
                            first_rg = i
                            skip_within_rg = start - cum
                            break
                        cum += n
                    if first_rg is None:
                        return [], total_rows_in_file

                    rows_collected: List[Dict[str, Any]] = []
                    rows_to_skip = skip_within_rg
                    rows_needed = remaining
                    batch_size = _PREVIEW_PARQUET_BATCH_ROWS

                    for rg_idx in range(first_rg, num_rg):
                        if rows_needed <= 0:
                            break
                        for batch in pf.iter_batches(
                            batch_size=batch_size,
                            row_groups=[rg_idx],
                        ):
                            n = batch.num_rows
                            if rows_to_skip >= n:
                                rows_to_skip -= n
                                continue
                            slice_start = rows_to_skip
                            take = min(n - slice_start, rows_needed)
                            sub = batch.slice(slice_start, take)
                            for row in sub.to_pylist():
                                rows_collected.append(_to_serializable(row))
                            rows_needed -= take
                            rows_to_skip = 0
                            if rows_needed <= 0:
                                break

                    return rows_collected, total_rows_in_file
                except Exception as e:
                    retryable = _is_retryable_preview_read_error(e)
                    is_last_attempt = attempt >= S3_RETRY_MAX_ATTEMPTS
                    if retryable and not is_last_attempt:
                        delay = _preview_retry_sleep_seconds(attempt)
                        logger.warning(
                            "读取 S3 parquet 文件失败，准备重试 host=%s subset=%s split=%s offset=%s limit=%s path=%s start=%s remaining=%s attempt=%s/%s sleep_seconds=%.2f error=%s",
                            _HOSTNAME,
                            config_data.get("name") or "",
                            split,
                            offset,
                            limit,
                            path,
                            start,
                            remaining,
                            attempt,
                            S3_RETRY_MAX_ATTEMPTS,
                            delay,
                            e,
                        )
                        time.sleep(delay)
                        continue

                    logger.warning(
                        "读取 S3 parquet 文件失败 host=%s subset=%s split=%s offset=%s limit=%s path=%s start=%s remaining=%s attempt=%s/%s retryable=%s error=%s",
                        _HOSTNAME,
                        config_data.get("name") or "",
                        split,
                        offset,
                        limit,
                        path,
                        start,
                        remaining,
                        attempt,
                        S3_RETRY_MAX_ATTEMPTS,
                        retryable,
                        e,
                        exc_info=True,
                    )
                    raise DatasetPreviewReadError(
                        f"failed to read parquet preview rows from {path}: {type(e).__name__}: {e}"
                    ) from e

            raise DatasetPreviewReadError(
                f"failed to read parquet preview rows from {path}: exceeded retry attempts"
            )

        def _read_parquets() -> List[Dict[str, Any]]:
            file_infos = _parse_split_files()
            if not file_infos:
                return []

            s3 = fs.S3FileSystem(
                endpoint_override=endpoint,
                access_key=access_key,
                secret_key=secret_key,
            )
            all_rows: List[Dict[str, Any]] = []
            current_offset = offset
            remaining = limit

            for f in file_infos:
                rows, total = _read_parquet(f, current_offset, remaining, s3)
                current_offset = max(0, current_offset - total)
                all_rows.extend(rows)
                remaining -= len(rows)
                if remaining <= 0:
                    break
            return all_rows

        return await asyncio.to_thread(_read_parquets)
