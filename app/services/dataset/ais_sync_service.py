"""
同步数据集版本到 AIS 的执行逻辑。
供手动触发或后续 Worker 调用：根据 repo_id、version_seq、project_id 执行一次同步。
"""
import asyncio
import logging
from typing import Optional, Tuple

from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.ais import AisDatasetClient
from app.infra.ais.client import AisDatasetClientError
from app.infra.s3 import S3_BUCKET_NAME
from app.infra.db import AsyncSessionLocal
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.repositories.compass_admin_ais_repo_mapping_repository import DsAisRepoMappingRepository
from app.infra.db.models.compass_admin_ais_version_commit_mapping import DsAisVersionCommitMapping
from app.repositories.compass_admin_ais_version_commit_mapping_repository import (
    DsAisVersionCommitMappingRepository,
)


# AIS commit 状态：3 表示完成（见 AIS API 文档）
AIS_COMMIT_STATE_SUCCESS = 3
# 轮询间隔（秒）与最大轮询次数
POLL_INTERVAL_SEC = 5
POLL_MAX_ATTEMPTS = 360  # 约 30 分钟


def _create_commit_need_decompress(dataset_dir: str) -> int:
    """AIS create_commit：S3 路径多为打包上传需解压；hdfs:// 等直路径一般为 0。"""
    return 1 if (dataset_dir or "").strip().lower().startswith("s3://") else 0


def _append_sync_from_compass_admin_by(text: str, user_email: Optional[str]) -> str:
    """将 sync_from_compass_admin_by（上传或主动同步的发起者）追加到文案末尾。"""
    if not user_email or not str(user_email).strip():
        return text or ""
    suffix = f"\n[sync_from_compass_admin_by: {str(user_email).strip()}]"
    return (text or "") + suffix


async def run_sync_to_ais_until_mapping_committed(
    session: AsyncSession,
    repo_id: int,
    version_seq: str,
    project_id: int,
    user_email: Optional[str] = None,
) -> Tuple[bool, bool]:
    """
    执行同步直到 commit 映射写入并 commit；不执行轮询。
    返回 (success, need_background_poll)。success=False 表示 repo/version 不存在；need_background_poll=True 表示需在后台轮询 AIS 状态。
    """
    logger = logging.getLogger(__name__)
    repo_repo = DatasetRepoRepository(session)
    version_repo = DatasetVersionTbRepository(session)
    repo_mapping_repo = DsAisRepoMappingRepository(session)
    commit_mapping_repo = DsAisVersionCommitMappingRepository(session)
    client = AisDatasetClient(user_identity=user_email)

    repo_entity = await repo_repo.get_by_id(repo_id)
    if repo_entity is None:
        logger.warning("run_sync_to_ais_until_mapping_committed: repo_id=%s not found", repo_id)
        return (False, False)
    version_entity = await version_repo.get_by_repo_version_seq(repo_id, version_seq)
    if version_entity is None:
        logger.warning("run_sync_to_ais_until_mapping_committed: version_seq=%s not found for repo_id=%s", version_seq, repo_id)
        return (False, False)

    namespace = repo_entity.namespace
    repo_name = repo_entity.repo_name
    description = repo_entity.repo_description or ""
    commit_message = version_entity.commit_message or ""
    branch = getattr(version_entity, "branch", None) or "main"
    dataset_dir = f"s3://{S3_BUCKET_NAME}/{namespace}/{repo_name}/{branch}"
    ais_name = f"{namespace}-{repo_name}"

    repo_mapping = await repo_mapping_repo.get_by_repo_and_project(repo_id, project_id)
    if repo_mapping is None:
        try:
            did = await client.create_dataset(
                name=ais_name,
                description=_append_sync_from_compass_admin_by(description, user_email),
                project_id=project_id,
            )
        except AisDatasetClientError as e:
            logger.exception("run_sync_to_ais_until_mapping_committed: create_dataset failed: %s", e.message)
            raise
        repo_mapping = await repo_mapping_repo.create(
            repo_id=repo_id,
            ais_project_id=project_id,
            ais_dataset_id=did,
        )
        await session.flush()
    did = repo_mapping.ais_dataset_id

    commit_mapping = await commit_mapping_repo.get_by_repo_version_ais_dataset(
        repo_id, version_seq, did
    )
    if commit_mapping is not None and (commit_mapping.ais_sync_status or "").lower() == "success":
        logger.info("run_sync_to_ais_until_mapping_committed: already synced repo_id=%s version_seq=%s did=%s", repo_id, version_seq, did)
        return (True, False)

    if commit_mapping is not None:
        return (True, True)

    # 先写 commit 映射（ais_commit_id 为空），立即 commit 并返回；create_commit 由后台任务调用，返回后再更新映射并轮询
    await commit_mapping_repo.create_commit_mapping_pending(
        repo_id=repo_id,
        version_seq=version_seq,
        ais_dataset_id=did,
        ais_repo_mapping_id=repo_mapping.id,
        commit_path=dataset_dir,
        commit_message=_append_sync_from_compass_admin_by(commit_message, user_email),
    )
    await session.flush()
    await session.commit()
    return (True, True)


async def run_sync_to_ais_create_commit_record_only(
    repo_id: int,
    version_seq: str,
    project_id: int,
    user_email: Optional[str] = None,
) -> None:
    """
    仅调用 AIS create_commit，将返回的 commit id 写入映射并标记 success；**不**轮询 get_commit_detail。
    供 push-ais-reference 使用（Parquet 同步仍走 run_sync_to_ais / run_sync_to_ais_poll_only）。
    """
    logger = logging.getLogger(__name__)
    async with AsyncSessionLocal() as session:
        repo_mapping_repo = DsAisRepoMappingRepository(session)
        commit_mapping_repo = DsAisVersionCommitMappingRepository(session)
        repo_mapping = await repo_mapping_repo.get_by_repo_and_project(repo_id, project_id)
        if repo_mapping is None:
            raise ValueError("no AIS repo mapping for this project")
        commit_mapping = await commit_mapping_repo.get_by_repo_version_ais_dataset(
            repo_id, version_seq, repo_mapping.ais_dataset_id
        )
        if commit_mapping is None:
            raise ValueError("no AIS commit mapping for this version")
        st = (commit_mapping.ais_sync_status or "").lower()
        cid_existing = (commit_mapping.ais_commit_id or "").strip()
        if st == "success" and cid_existing:
            return
        if cid_existing and st != "success":
            await commit_mapping_repo.update_status_progress(
                commit_mapping.id, "success", progress=100, error_message=None
            )
            await session.commit()
            return

        dataset_dir = commit_mapping.commit_path or ""
        commit_message = commit_mapping.commit_message or ""
        client = AisDatasetClient(user_identity=user_email)
        did = repo_mapping.ais_dataset_id
        try:
            commit_id = await client.create_commit(
                dataset_dir=dataset_dir,
                did=did,
                description=commit_message,
                need_decompress=_create_commit_need_decompress(dataset_dir),
            )
        except AisDatasetClientError as e:
            logger.exception(
                "run_sync_to_ais_create_commit_record_only: create_commit failed: %s", e.message
            )
            await commit_mapping_repo.update_status_progress(
                commit_mapping.id, "failed", error_message=e.message
            )
            await session.commit()
            raise ValueError(f"AIS create_commit failed: {e.message}") from e
        await commit_mapping_repo.update_commit_id(commit_mapping.id, commit_id)
        await commit_mapping_repo.update_status_progress(
            commit_mapping.id, "success", progress=100, error_message=None
        )
        await session.commit()


async def run_sync_to_ais_poll_only(
    repo_id: int,
    version_seq: str,
    project_id: int,
    user_email: Optional[str] = None,
) -> None:
    """
    若 commit 映射的 ais_commit_id 为空则先调用 AIS create_commit 并更新映射，
    再轮询 AIS commit 状态并更新映射（独立 session）。
    供手动 sync-to-ais 的后台轮询等场景使用；**push-ais-reference** 仅落库 commit id、不轮询，见 **run_sync_to_ais_create_commit_record_only**。
    """
    logger = logging.getLogger(__name__)
    logger.info(
        "run_sync_to_ais_poll_only: start repo_id=%s version_seq=%s project_id=%s",
        repo_id,
        version_seq,
        project_id,
    )
    async with AsyncSessionLocal() as session:
        repo_mapping_repo = DsAisRepoMappingRepository(session)
        commit_mapping_repo = DsAisVersionCommitMappingRepository(session)
        repo_mapping = await repo_mapping_repo.get_by_repo_and_project(repo_id, project_id)
        if repo_mapping is None:
            logger.warning("run_sync_to_ais_poll_only: no repo mapping repo_id=%s project_id=%s", repo_id, project_id)
            return
        commit_mapping = await commit_mapping_repo.get_by_repo_version_ais_dataset(
            repo_id, version_seq, repo_mapping.ais_dataset_id
        )
        if commit_mapping is None:
            logger.warning("run_sync_to_ais_poll_only: no commit mapping repo_id=%s version_seq=%s", repo_id, version_seq)
            return
        if (commit_mapping.ais_sync_status or "").lower() == "success":
            return
        client = AisDatasetClient(user_identity=user_email)
        did = repo_mapping.ais_dataset_id

        # 若映射是「先写库、后 create_commit」的占位，则先调 create_commit 再更新 ais_commit_id
        if not (commit_mapping.ais_commit_id or "").strip():
            dataset_dir = commit_mapping.commit_path or ""
            commit_message = commit_mapping.commit_message or ""
            try:
                commit_id = await client.create_commit(
                    dataset_dir=dataset_dir,
                    did=did,
                    description=commit_message,
                    need_decompress=_create_commit_need_decompress(dataset_dir),
                )
            except AisDatasetClientError as e:
                logger.exception("run_sync_to_ais_poll_only: create_commit failed: %s", e.message)
                await commit_mapping_repo.update_status_progress(
                    commit_mapping.id, "failed", error_message=e.message
                )
                await session.commit()
                return
            await commit_mapping_repo.update_commit_id(commit_mapping.id, commit_id)
            await session.commit()
            await session.refresh(commit_mapping)

        await _poll_and_update_commit_status(
            session=session,
            client=client,
            commit_mapping_repo=commit_mapping_repo,
            commit_mapping=commit_mapping,
            did=did,
            project_id=project_id,
            logger=logger,
        )
        await session.commit()


async def run_sync_to_ais(
    session: AsyncSession,
    repo_id: int,
    version_seq: str,
    project_id: int,
    user_email: Optional[str] = None,
) -> None:
    """
    执行一次「同步到 AIS」：
    - 若 compass_admin_ais_repo_mapping 不存在则创建 AIS dataset 并写入映射；
    - 若 compass_admin_ais_version_commit_mapping 已存在且成功则跳过；
    - 若已存在但 pending/running/failed 则仅轮询 GET detail 更新状态；
    - 若不存在则 POST commit、写入映射、轮询 GET detail 直至终态并更新状态。
    """
    logger = logging.getLogger(__name__)
    repo_repo = DatasetRepoRepository(session)
    version_repo = DatasetVersionTbRepository(session)
    repo_mapping_repo = DsAisRepoMappingRepository(session)
    commit_mapping_repo = DsAisVersionCommitMappingRepository(session)
    client = AisDatasetClient(user_identity=user_email)

    repo_entity = await repo_repo.get_by_id(repo_id)
    if repo_entity is None:
        logger.warning("run_sync_to_ais: repo_id=%s not found", repo_id)
        return
    version_entity = await version_repo.get_by_repo_version_seq(repo_id, version_seq)
    if version_entity is None:
        logger.warning("run_sync_to_ais: version_seq=%s not found for repo_id=%s", version_seq, repo_id)
        return

    namespace = repo_entity.namespace
    repo_name = repo_entity.repo_name
    description = repo_entity.repo_description or ""
    commit_message = version_entity.commit_message or ""
    branch = getattr(version_entity, "branch", None) or "main"
    dataset_dir = f"s3://{S3_BUCKET_NAME}/{namespace}/{repo_name}/{branch}"
    ais_name = f"{namespace}-{repo_name}"

    # 1) 获取或创建 repo 映射（AIS dataset）
    repo_mapping = await repo_mapping_repo.get_by_repo_and_project(repo_id, project_id)
    if repo_mapping is None:
        try:
            did = await client.create_dataset(
                name=ais_name,
                description=_append_sync_from_compass_admin_by(description, user_email),
                project_id=project_id,
            )
        except AisDatasetClientError as e:
            logger.exception("run_sync_to_ais: create_dataset failed: %s", e.message)
            raise
        repo_mapping = await repo_mapping_repo.create(
            repo_id=repo_id,
            ais_project_id=project_id,
            ais_dataset_id=did,
        )
        await session.flush()
    did = repo_mapping.ais_dataset_id

    # 2) 判重：已存在且成功则跳过
    commit_mapping = await commit_mapping_repo.get_by_repo_version_ais_dataset(
        repo_id, version_seq, did
    )
    if commit_mapping is not None and (commit_mapping.ais_sync_status or "").lower() == "success":
        logger.info("run_sync_to_ais: already synced repo_id=%s version_seq=%s did=%s", repo_id, version_seq, did)
        return

    # 3) 若存在但 pending/running/failed：仅轮询 GET detail 并更新
    if commit_mapping is not None:
        await _poll_and_update_commit_status(
            session=session,
            client=client,
            commit_mapping_repo=commit_mapping_repo,
            commit_mapping=commit_mapping,
            did=did,
            project_id=project_id,
            logger=logger,
        )
        await session.commit()
        return

    # 4) 不存在：POST commit、插入映射、写库后再轮询（便于前端/其他请求立即查到映射）
    commit_message_with_by = _append_sync_from_compass_admin_by(commit_message, user_email)
    try:
        commit_id = await client.create_commit(
            dataset_dir=dataset_dir,
            did=did,
            description=commit_message_with_by,
            need_decompress=_create_commit_need_decompress(dataset_dir),
        )
    except AisDatasetClientError as e:
        logger.exception("run_sync_to_ais: create_commit failed: %s", e.message)
        raise

    commit_mapping = await commit_mapping_repo.create_commit_mapping(
        repo_id=repo_id,
        version_seq=version_seq,
        ais_dataset_id=did,
        ais_repo_mapping_id=repo_mapping.id,
        ais_commit_id=commit_id,
        commit_path=dataset_dir,
        commit_message=commit_message_with_by,
    )
    await session.flush()
    await session.commit()
    # 映射已落库，再轮询 AIS 状态
    await _poll_and_update_commit_status(
        session=session,
        client=client,
        commit_mapping_repo=commit_mapping_repo,
        commit_mapping=commit_mapping,
        did=did,
        project_id=project_id,
        logger=logger,
    )
    await session.commit()


async def _poll_and_update_commit_status(
    session: AsyncSession,
    client: AisDatasetClient,
    commit_mapping_repo: DsAisVersionCommitMappingRepository,
    commit_mapping: DsAisVersionCommitMapping,
    did: int,
    project_id: int,
    logger: logging.Logger,
) -> None:
    mid = commit_mapping.id
    commit_id = commit_mapping.ais_commit_id
    for attempt in range(POLL_MAX_ATTEMPTS):
        try:
            detail = await client.get_commit_detail(did=did, project_id=project_id, commit_id=commit_id)
        except AisDatasetClientError as e:
            await commit_mapping_repo.update_status_progress(
                mid, "failed", error_message=e.message
            )
            await session.commit()
            logger.warning("run_sync_to_ais: get_commit_detail failed: %s", e.message)
            return
        state = detail.get("state")
        progress = detail.get("progress")
        err_msg = (detail.get("errMsg") or "").strip()
        if progress is not None:
            await commit_mapping_repo.update_status_progress(
                mid, "running", progress=progress, error_message=None
            )
            await session.commit()
        if state == AIS_COMMIT_STATE_SUCCESS:
            await commit_mapping_repo.update_status_progress(
                mid, "success", progress=100, error_message=None
            )
            await session.commit()
            logger.info("run_sync_to_ais: commit done did=%s commitId=%s", did, commit_id)
            return
        if err_msg or (state is not None and state not in (0, 1, 2, 3)):
            await commit_mapping_repo.update_status_progress(
                mid, "failed", progress=progress, error_message=err_msg or f"state={state}"
            )
            await session.commit()
            logger.warning("run_sync_to_ais: commit failed did=%s commitId=%s errMsg=%s state=%s", did, commit_id, err_msg, state)
            return
        await asyncio.sleep(POLL_INTERVAL_SEC)
    await commit_mapping_repo.update_status_progress(
        mid, "failed", progress=progress, error_message="Poll timeout"
    )
    await session.commit()
    logger.warning("run_sync_to_ais: poll timeout did=%s commitId=%s", did, commit_id)


