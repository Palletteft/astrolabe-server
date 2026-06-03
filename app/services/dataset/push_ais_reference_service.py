"""
将 Compass 仓库以 ais_reference 方式推送到 AIS（无 Compass 侧 Parquet）：
- 若尚无 dataset_repos 行则在本服务创建仓库，再与 AIS 对齐。
- 同步：在 **dataset_versions_tb** 写入/更新本 push 对应版本行 → AIS create_dataset（如需）→ pending commit 映射 →
  **同一请求内** AIS create_commit，将返回的 **commit id** 写入映射（**不轮询** AIS commit 状态）→ 回填版本 metadata.ais_commit_url；失败则抛 ValueError。
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.ais import AisDatasetClient
from app.infra.ais.client import AisDatasetClientError
from app.infra.config import settings
from app.infra.db import AsyncSessionLocal
from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.infra.db.models.compass_admin_ais_repo_mapping import DsAisRepoMapping
from app.infra.db.models.compass_admin_ais_version_commit_mapping import (
    DsAisVersionCommitMapping,
)
from app.repositories.compass_ais_project_repository import CompassAisProjectRepository
from app.repositories.compass_admin_ais_repo_mapping_repository import DsAisRepoMappingRepository
from app.repositories.compass_admin_ais_version_commit_mapping_repository import (
    DsAisVersionCommitMappingRepository,
)
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.ais_datasource_resolve import select_dsid_by_longest_prefix
from app.services.dataset.ais_sync_service import (
    _append_sync_from_compass_admin_by,
    run_sync_to_ais_create_commit_record_only,
)
from app.services.dataset.dataset_service import DatasetService
from app.services.dataset.upload_service import DatasetUploadService

logger = logging.getLogger(__name__)

# 与 Parquet 上传（compass_s3）互斥：这些 storage_mode 的已有仓库不得再走 push-ais-reference
_COMPASS_PARQUET_STORAGE_MODES = frozenset({"compass_s3", "local"})

# 登记 ais_reference 时无 Compass Parquet；占位与上传管线一致的 config/split 名，供门户与 get_dataset_* 使用。
AIS_REFERENCE_DEFAULT_ALL_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "default",
        "num_rows": 0,
        "splits": [
            {
                "name": "default",
                "num_rows": 0,
            }
        ],
    }
]


def namespace_slug_from_project_display_name(name: str) -> str:
    """compass_ais_project.project_display_name（ORM 字段 name）→ 默认 namespace（小写、空格→下划线、去非法字符）。"""
    s = (name or "").strip().lower().replace(" ", "_")
    s = re.sub(r"[^a-z0-9_-]", "", s)
    return s or "compass"


async def _parse_repo_path_to_namespace_name(
    session: AsyncSession,
    repo_path: str,
    *,
    auth_ais_project_id: Optional[int],
) -> tuple[str, str]:
    """
    repo_path: ``namespace/repo_name`` 或仅 ``repo_name``。
    仅仓库名时：namespace = Token 绑定 AIS 项目展示名推导 slug；Token 无绑定则为 ``compass``。
    返回已 strip 的 (namespace, repo_name)。
    """
    project_repo = CompassAisProjectRepository(session)
    raw = (repo_path or "").strip()
    if not raw:
        raise ValueError("repo_id is required")

    if "/" in raw:
        try:
            namespace, repo_name = DatasetService.parse_path(raw)
        except ValueError as e:
            raise ValueError(str(e)) from e
    else:
        repo_name = raw
        if auth_ais_project_id is not None:
            tok_proj = await project_repo.get_by_ais_project_id(auth_ais_project_id)
            namespace = (
                namespace_slug_from_project_display_name(tok_proj.name)
                if tok_proj is not None
                else "compass"
            )
        else:
            namespace = "compass"

    namespace = namespace.strip()
    repo_name = repo_name.strip()
    if not namespace or not repo_name:
        raise ValueError("invalid repo path: expected 'namespace/repo_name' or a non-empty repo name")
    return namespace, repo_name


async def _ensure_compass_repo_for_ais_reference(
    session: AsyncSession,
    repo_path: str,
    *,
    auth_ais_project_id: Optional[int],
    expected_namespace_slug: str,
    description: Optional[str],
    user_email: Optional[str],
) -> DatasetRepo:
    """
    若 Compass 尚无 dataset_repos 行则创建（storage_mode=ais_reference），否则返回已有行。
    namespace 必须与本次 ais_project_id 对应项目的展示名 slug 一致。
    """
    namespace, repo_name = await _parse_repo_path_to_namespace_name(
        session, repo_path, auth_ais_project_id=auth_ais_project_id
    )
    exp = (expected_namespace_slug or "").strip().lower()
    if namespace.lower() != exp:
        raise ValueError(
            f"repo.namespace must match AIS project display name for ais_project_id "
            f"(→ {expected_namespace_slug!r}); got {namespace!r}."
        )

    repo_repo = DatasetRepoRepository(session)
    existing = await repo_repo.get_by_namespace_repo_name(namespace, repo_name)
    if existing is not None:
        sm = (getattr(existing, "storage_mode", None) or "").strip().lower()
        if sm in _COMPASS_PARQUET_STORAGE_MODES:
            raise ValueError(
                f"Dataset {namespace}/{repo_name} has storage_mode={existing.storage_mode!r} (Compass Parquet / "
                "legacy local); push-ais-reference is only for ais_reference datasets. "
                "Use Parquet upload (compass_push_to_hub) for this repo, or use a different repo path."
            )
        return existing

    row = DatasetRepo(
        namespace=namespace,
        repo_name=repo_name,
        repo_description=(description or "").strip() or None,
        private=False,
        created_by=user_email,
        repo_source="compass",
        storage_mode="ais_reference",
        download_count=0,
    )
    session.add(row)
    await session.flush()
    await session.refresh(row)
    return row


async def backfill_ais_commit_url_in_version_metadata(
    repo_id: int,
    version_seq: str,
    ais_project_id: int,
) -> None:
    """AIS commit 成功后，将 AIS commit 详情页 URL 写入 dataset_versions_tb.metadata_json。"""
    async with AsyncSessionLocal() as session:
        repo_mapping_repo = DsAisRepoMappingRepository(session)
        commit_mapping_repo = DsAisVersionCommitMappingRepository(session)
        version_repo = DatasetVersionTbRepository(session)
        rm = await repo_mapping_repo.get_by_repo_and_project(repo_id, ais_project_id)
        if rm is None:
            return
        did = int(rm.ais_dataset_id)
        row = await commit_mapping_repo.get_by_repo_version_ais_dataset(repo_id, version_seq, did)
        if row is None or (row.ais_sync_status or "").lower() != "success":
            return
        cid = (row.ais_commit_id or "").strip()
        if not cid:
            return
        ais_base = settings.ais_cli_host.rstrip("/")
        commit_url = (
            f"{ais_base}/projects/data/dataset/commit/detail?"
            f"commitId={cid}&did={did}&projectId={ais_project_id}&tab=basic-information"
        )
        ver = await version_repo.get_by_repo_version_seq(repo_id, version_seq)
        if ver is None:
            return
        meta = dict(ver.metadata_json or {}) if isinstance(ver.metadata_json, dict) else {}
        meta["ais_commit_url"] = commit_url
        await session.execute(
            update(DatasetVersionTb)
            .where(DatasetVersionTb.id == ver.id)
            .values(metadata_json=meta, updated_at=datetime.now(timezone.utc))
        )
        await session.commit()


async def _ensure_version_row_for_push(
    session: AsyncSession,
    *,
    repo_id: int,
    version_seq: str,
    branch: str,
    commit_message: str,
    user_email: Optional[str],
) -> None:
    """在 dataset_versions_tb 同步插入或更新本 push 的版本行（与 AIS 调用同一事务，失败则整单回滚）。"""
    version_repo = DatasetVersionTbRepository(session)
    now = datetime.now(timezone.utc)
    ver = await version_repo.get_by_repo_version_seq(repo_id, version_seq)
    if ver is None:
        ver_row = DatasetVersionTb(
            repo_id=repo_id,
            version_seq=version_seq,
            branch=branch,
            all_configs=list(AIS_REFERENCE_DEFAULT_ALL_CONFIGS),
            current_config="default",
            metadata_json={"num_rows": 0},
            commit_message=commit_message,
            parent_versions="[]",
            created_by=user_email or "",
            created_at=now,
            updated_at=now,
        )
        session.add(ver_row)
    else:
        await session.execute(
            update(DatasetVersionTb)
            .where(DatasetVersionTb.id == ver.id)
            .values(commit_message=commit_message, updated_at=now)
        )
    await session.flush()


async def push_ais_reference_dataset(
    session: AsyncSession,
    *,
    repo_path: str,
    datasource_path: str,
    ais_project_id: int,
    auth_ais_project_id: Optional[int],
    description: Optional[str],
    commit_message: Optional[str],
    user_email: Optional[str],
) -> Dict[str, Any]:
    """
    同步：校验 → **dataset_versions_tb 版本行** → AIS create_dataset（如需）→ pending/更新 commit 映射 → storage_mode →
    commit DB；再 **run_sync_to_ais_create_commit_record_only**（仅 create_commit 并记录 commit id，不轮询）；回填 **ais_commit_url**。
    失败抛 ValueError（由路由转为 400）。
    """
    ds_path = (datasource_path or "").strip()
    if not ds_path:
        raise ValueError("datasource_path is required")

    project_repo = CompassAisProjectRepository(session)
    allowed = await project_repo.get_ais_project_ids()
    if ais_project_id not in allowed:
        raise ValueError(
            f"ais_project_id {ais_project_id} not allowed; configured: {allowed}"
        )

    proj_row = await project_repo.get_by_ais_project_id(ais_project_id)
    if proj_row is None:
        raise ValueError(f"No compass_ais_project row for ais_project_id={ais_project_id}")

    slug = namespace_slug_from_project_display_name(proj_row.name)
    repo = await _ensure_compass_repo_for_ais_reference(
        session,
        repo_path,
        auth_ais_project_id=auth_ais_project_id,
        expected_namespace_slug=slug,
        description=description,
        user_email=user_email,
    )
    repo_id = repo.id

    version_repo = DatasetVersionTbRepository(session)
    repo_mapping_repo = DsAisRepoMappingRepository(session)
    commit_mapping_repo = DsAisVersionCommitMappingRepository(session)
    client = AisDatasetClient(user_identity=user_email)

    try:
        rows = await client.list_project_datasources(ais_project_id)
    except AisDatasetClientError as e:
        logger.exception("list_project_datasources failed: %s", e.message)
        raise ValueError(f"拉取 AIS Data Access 列表失败: {e.message}") from e
    effective_dsid = select_dsid_by_longest_prefix(ds_path, rows)

    branch = "main"
    latest_version = await version_repo.get_latest_by_branch(repo_id, branch)
    vseq = DatasetUploadService._next_version_seq(latest_version, branch)
    desc = (description or repo.repo_description or "").strip()
    cmsg = _append_sync_from_compass_admin_by(
        (commit_message or "Push ais_reference via API").strip(),
        user_email,
    )

    existing_cm = await commit_mapping_repo.get_by_repo_version_project(
        repo_id, vseq, ais_project_id
    )
    if existing_cm is not None and (existing_cm.ais_sync_status or "").lower() == "success":
        raise ValueError(
            f"Already registered: repo_id={repo_id} version_seq={vseq} ais_project_id={ais_project_id}"
        )

    await _ensure_version_row_for_push(
        session,
        repo_id=repo_id,
        version_seq=vseq,
        branch=branch,
        commit_message=cmsg,
        user_email=user_email,
    )

    repo_mapping = await repo_mapping_repo.get_by_repo_and_project(repo_id, ais_project_id)
    ais_name = f"{repo.namespace}-{repo.repo_name}"

    if repo_mapping is None:
        try:
            did = await client.create_dataset(
                name=ais_name,
                description=desc,
                project_id=ais_project_id,
                dsid=int(effective_dsid),
            )
        except AisDatasetClientError as e:
            logger.exception("create_dataset failed: %s", e.message)
            raise ValueError(f"AIS create_dataset failed: {e.message}") from e
        repo_mapping = await repo_mapping_repo.create(
            repo_id=repo_id,
            ais_project_id=ais_project_id,
            ais_dataset_id=did,
            datasource_path=ds_path,
        )
        await session.flush()
    else:
        did = int(repo_mapping.ais_dataset_id)
        await session.execute(
            update(DsAisRepoMapping)
            .where(DsAisRepoMapping.id == repo_mapping.id)
            .values(
                datasource_path=ds_path or "",
                updated_at=datetime.now(timezone.utc),
            )
        )
        await session.flush()

    now = datetime.now(timezone.utc)
    existing_vcm = await commit_mapping_repo.get_by_repo_version_ais_dataset(repo_id, vseq, did)
    if existing_vcm is not None:
        st = (existing_vcm.ais_sync_status or "").lower()
        if st == "success":
            raise ValueError(
                f"Already registered: repo_id={repo_id} version_seq={vseq} ais_project_id={ais_project_id}"
            )
        await session.execute(
            update(DsAisVersionCommitMapping)
            .where(DsAisVersionCommitMapping.id == existing_vcm.id)
            .values(
                commit_path=ds_path or "",
                commit_message=cmsg,
                updated_at=now,
            )
        )
    else:
        await commit_mapping_repo.create_commit_mapping_pending(
            repo_id=repo_id,
            version_seq=vseq,
            ais_dataset_id=did,
            ais_repo_mapping_id=repo_mapping.id,
            commit_path=ds_path,
            commit_message=cmsg,
        )
    await session.flush()

    await session.execute(
        update(DatasetRepo)
        .where(DatasetRepo.id == repo_id)
        .values(
            storage_mode="ais_reference",
            repo_source="compass",
            updated_at=datetime.now(timezone.utc),
        )
    )
    await session.commit()

    latest_ver = await version_repo.get_by_repo_version_seq(repo_id, vseq)
    if latest_ver:
        from app.services.dataset.dataset_portal_service import sync_repo_cache_from_version
        await sync_repo_cache_from_version(session, repo_id, latest_ver)

    await run_sync_to_ais_create_commit_record_only(
        repo_id, vseq, ais_project_id, user_email=user_email
    )

    ais_commit_id_out: Optional[str] = None
    async with AsyncSessionLocal() as verify_session:
        vcm_repo = DsAisVersionCommitMappingRepository(verify_session)
        row = await vcm_repo.get_by_repo_version_ais_dataset(repo_id, vseq, did)
        if row is None:
            raise ValueError("AIS commit mapping missing after create_commit")
        st = (row.ais_sync_status or "").lower()
        if st != "success":
            err = (row.ais_sync_error_message or "").strip() or f"AIS commit status is {row.ais_sync_status!r}"
            raise ValueError(err)
        cid = (row.ais_commit_id or "").strip()
        if not cid:
            raise ValueError("AIS create_commit returned but ais_commit_id is empty")
        ais_commit_id_out = cid

    await backfill_ais_commit_url_in_version_metadata(repo_id, vseq, ais_project_id)

    return {
        "namespace": repo.namespace,
        "repo_name": repo.repo_name,
        "repo_id": repo_id,
        "ais_project_id": ais_project_id,
        "ais_dataset_id": did,
        "ais_commit_id": ais_commit_id_out,
        "version_seq": vseq,
        "datasource_path": ds_path,
        "ais_data_access_id": effective_dsid,
    }
