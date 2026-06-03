"""数据平台版本与 AIS commit 映射表 Repository"""
from datetime import datetime, timezone
from typing import Optional, Sequence
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.compass_admin_ais_repo_mapping import DsAisRepoMapping
from app.infra.db.models.compass_admin_ais_version_commit_mapping import DsAisVersionCommitMapping


class DsAisVersionCommitMappingRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_repo_version_project(
        self, repo_id: int, version_seq: str, ais_project_id: int
    ) -> Optional[DsAisVersionCommitMapping]:
        """根据 repo_id、version_seq、ais_project_id 查询 commit 映射（通过 join compass_admin_ais_repo_mapping）。"""
        stmt = (
            select(DsAisVersionCommitMapping)
            .join(
                DsAisRepoMapping,
                DsAisVersionCommitMapping.ais_repo_mapping_id == DsAisRepoMapping.id,
            )
            .where(
                DsAisVersionCommitMapping.repo_id == repo_id,
                DsAisVersionCommitMapping.version_seq == version_seq,
                DsAisRepoMapping.ais_project_id == ais_project_id,
            )
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_repo_version_ais_dataset(
        self, repo_id: int, version_seq: str, ais_dataset_id: int
    ) -> Optional[DsAisVersionCommitMapping]:
        """根据 repo_id、version_seq、ais_dataset_id 查询 commit 映射（判重用）。"""
        stmt = (
            select(DsAisVersionCommitMapping)
            .join(
                DsAisRepoMapping,
                DsAisVersionCommitMapping.ais_repo_mapping_id == DsAisRepoMapping.id,
            )
            .where(
                DsAisVersionCommitMapping.repo_id == repo_id,
                DsAisVersionCommitMapping.version_seq == version_seq,
                DsAisRepoMapping.ais_dataset_id == ais_dataset_id,
            )
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_repo_version(
        self, repo_id: int, version_seq: str, ais_project_id: Optional[int] = None
    ) -> Sequence[tuple[DsAisVersionCommitMapping, DsAisRepoMapping]]:
        """根据 repo_id、version_seq 查询 commit 映射列表（带 repo_mapping）；可选按 ais_project_id 过滤。返回 (mapping, repo_mapping) 列表。"""
        stmt = (
            select(DsAisVersionCommitMapping, DsAisRepoMapping)
            .join(
                DsAisRepoMapping,
                DsAisVersionCommitMapping.ais_repo_mapping_id == DsAisRepoMapping.id,
            )
            .where(
                DsAisVersionCommitMapping.repo_id == repo_id,
                DsAisVersionCommitMapping.version_seq == version_seq,
            )
        )
        if ais_project_id is not None:
            stmt = stmt.where(DsAisRepoMapping.ais_project_id == ais_project_id)
        result = await self.session.execute(stmt)
        return result.all()

    async def get_latest_by_repo_version(
        self, repo_id: int, version_seq: str
    ) -> Optional[DsAisVersionCommitMapping]:
        """按 repo_id、version_seq 取最新一条 commit 映射（按 updated_at 降序），用于在上传任务响应中展示 AIS 同步状态。"""
        stmt = (
            select(DsAisVersionCommitMapping)
            .where(
                DsAisVersionCommitMapping.repo_id == repo_id,
                DsAisVersionCommitMapping.version_seq == version_seq,
            )
            .order_by(DsAisVersionCommitMapping.updated_at.desc())
            .limit(1)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def create_commit_mapping(
        self,
        repo_id: int,
        version_seq: str,
        ais_dataset_id: int,
        ais_repo_mapping_id: int,
        ais_commit_id: str,
        commit_path: Optional[str],
        commit_message: Optional[str],
    ) -> DsAisVersionCommitMapping:
        """插入一条 version-commit 映射，状态为 running。"""
        now = datetime.now(timezone.utc)
        row = DsAisVersionCommitMapping(
            repo_id=repo_id,
            version_seq=version_seq,
            ais_dataset_id=ais_dataset_id,
            ais_repo_mapping_id=ais_repo_mapping_id,
            ais_commit_id=ais_commit_id,
            commit_path=commit_path or "",
            commit_message=commit_message,
            ais_sync_status="running",
            ais_sync_error_message=None,
            ais_sync_progress=0,
            created_at=now,
            updated_at=now,
        )
        self.session.add(row)
        await self.session.flush()
        await self.session.refresh(row)
        return row

    async def create_commit_mapping_success(
        self,
        repo_id: int,
        version_seq: str,
        ais_dataset_id: int,
        ais_repo_mapping_id: int,
        ais_commit_id: str,
        commit_path: Optional[str],
        commit_message: Optional[str],
    ) -> DsAisVersionCommitMapping:
        """插入一条已成功的 AIS commit 映射（ais_reference 登记等场景）。"""
        now = datetime.now(timezone.utc)
        row = DsAisVersionCommitMapping(
            repo_id=repo_id,
            version_seq=version_seq,
            ais_dataset_id=ais_dataset_id,
            ais_repo_mapping_id=ais_repo_mapping_id,
            ais_commit_id=ais_commit_id,
            commit_path=commit_path or "",
            commit_message=commit_message,
            ais_sync_status="success",
            ais_sync_error_message=None,
            ais_sync_progress=100,
            created_at=now,
            updated_at=now,
        )
        self.session.add(row)
        await self.session.flush()
        await self.session.refresh(row)
        return row

    async def create_commit_mapping_pending(
        self,
        repo_id: int,
        version_seq: str,
        ais_dataset_id: int,
        ais_repo_mapping_id: int,
        commit_path: Optional[str],
        commit_message: Optional[str],
    ) -> DsAisVersionCommitMapping:
        """插入一条「待 create_commit」的映射：ais_commit_id 为空字符串，状态 running；create_commit 返回后再用 update_commit_id 更新。"""
        now = datetime.now(timezone.utc)
        row = DsAisVersionCommitMapping(
            repo_id=repo_id,
            version_seq=version_seq,
            ais_dataset_id=ais_dataset_id,
            ais_repo_mapping_id=ais_repo_mapping_id,
            ais_commit_id="",
            commit_path=commit_path or "",
            commit_message=commit_message,
            ais_sync_status="running",
            ais_sync_error_message=None,
            ais_sync_progress=0,
            created_at=now,
            updated_at=now,
        )
        self.session.add(row)
        await self.session.flush()
        await self.session.refresh(row)
        return row

    async def update_commit_id(self, mapping_id: int, ais_commit_id: str) -> bool:
        """create_commit 返回后更新映射的 ais_commit_id。"""
        result = await self.session.execute(
            update(DsAisVersionCommitMapping)
            .where(DsAisVersionCommitMapping.id == mapping_id)
            .values(ais_commit_id=ais_commit_id, updated_at=datetime.now(timezone.utc))
        )
        return result.rowcount > 0

    async def update_status_progress(
        self,
        mapping_id: int,
        status: str,
        progress: Optional[int] = None,
        error_message: Optional[str] = None,
    ) -> bool:
        """更新 commit 映射的 ais_sync_status、ais_sync_progress、ais_sync_error_message。"""
        values = {"ais_sync_status": status, "updated_at": datetime.now(timezone.utc)}
        if progress is not None:
            values["ais_sync_progress"] = progress
        if error_message is not None:
            values["ais_sync_error_message"] = error_message
        result = await self.session.execute(
            update(DsAisVersionCommitMapping)
            .where(DsAisVersionCommitMapping.id == mapping_id)
            .values(**values)
        )
        return result.rowcount > 0

    async def set_status_pending_for_retry(self, mapping_id: int) -> bool:
        """将指定 commit 映射的 ais_sync_status 置为 pending、清空 ais_sync_error_message，用于失败重试。"""
        result = await self.session.execute(
            update(DsAisVersionCommitMapping)
            .where(DsAisVersionCommitMapping.id == mapping_id)
            .values(ais_sync_status="pending", ais_sync_error_message=None)
        )
        return result.rowcount > 0
