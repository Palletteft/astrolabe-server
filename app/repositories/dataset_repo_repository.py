from typing import List, Optional, Sequence

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_repo_download_event import DatasetRepoDownloadEvent


class DatasetRepoRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, repo_id: int) -> Optional[DatasetRepo]:
        """根据主键ID获取仓库"""
        result = await self.session.execute(
            select(DatasetRepo).where(DatasetRepo.id == repo_id)
        )
        return result.scalar_one_or_none()

    async def get_by_namespace_repo_name(
        self, namespace: str, repo_name: str
    ) -> Optional[DatasetRepo]:
        """根据namespace + repo_name获取仓库"""
        result = await self.session.execute(
            select(DatasetRepo).where(
                DatasetRepo.namespace == namespace,
                DatasetRepo.repo_name == repo_name,
            )
        )
        return result.scalar_one_or_none()

    async def list_repos(
        self,
        namespace: Optional[str] = None,
        repo_name: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[DatasetRepo]:
        """按条件分页查询仓库"""
        query = select(DatasetRepo)
        if namespace is not None:
            query = query.where(DatasetRepo.namespace == namespace)
        if repo_name is not None:
            query = query.where(DatasetRepo.repo_name == repo_name)

        query = query.order_by(DatasetRepo.created_at.desc()).limit(limit).offset(offset)
        result = await self.session.execute(query)
        return result.scalars().all()

    async def list_ids_paginated(self, after_id: int = 0, limit: int = 500) -> List[int]:
        """按主键 id 升序分页，用于全量扫描（如 encode 失败重试）。"""
        result = await self.session.execute(
            select(DatasetRepo.id)
            .where(DatasetRepo.id > after_id)
            .order_by(DatasetRepo.id.asc())
            .limit(limit)
        )
        return [int(r[0]) for r in result.fetchall()]

    async def create(self, repo: DatasetRepo) -> DatasetRepo:
        """创建仓库"""
        self.session.add(repo)
        await self.session.commit()
        await self.session.refresh(repo)
        return repo

    async def update_by_id(self, repo_id: int, update_data: dict) -> Optional[DatasetRepo]:
        """按主键ID更新仓库"""
        repo = await self.get_by_id(repo_id)
        if repo is None:
            return None

        for key, value in update_data.items():
            if hasattr(repo, key):
                setattr(repo, key, value)

        self.session.add(repo)
        await self.session.commit()
        await self.session.refresh(repo)
        return repo

    async def delete_by_id(self, repo_id: int) -> bool:
        """按主键ID删除仓库"""
        repo = await self.get_by_id(repo_id)
        if repo is None:
            return False
        await self.session.delete(repo)
        await self.session.commit()
        return True

    async def set_storage_mode_compass_s3_if_unset(self, repo_id: int) -> None:
        """Parquet 上传链路：storage_mode 为 NULL 或空串时显式写入 compass_s3。"""
        await self.session.execute(
            update(DatasetRepo)
            .where(DatasetRepo.id == repo_id)
            .where(
                or_(
                    DatasetRepo.storage_mode.is_(None),
                    DatasetRepo.storage_mode == "",
                )
            )
            .values(storage_mode="compass_s3")
        )
        await self.session.commit()

    async def sync_latest_version_fields(self, repo_id: int, fields: dict) -> None:
        """Push 新版本后，将高频查询字段同步到 repo 表（调用方负责事务提交）。"""
        await self.session.execute(
            update(DatasetRepo)
            .where(DatasetRepo.id == repo_id)
            .values(**fields)
        )

    async def record_sdk_read_download(
        self,
        namespace: str,
        repo_name: str,
        downloader: Optional[str],
    ) -> None:
        """成功签发 read 凭证后：download_count+1，并写入下载者事件（仓库不存在则跳过）。"""
        ns = (namespace or "").strip()
        rn = (repo_name or "").strip()
        if not ns or not rn:
            return
        repo = await self.get_by_namespace_repo_name(ns, rn)
        if repo is None:
            return
        who = (downloader or "").strip() or "unknown"
        if len(who) > 512:
            who = who[:512]
        await self.session.execute(
            update(DatasetRepo)
            .where(DatasetRepo.id == repo.id)
            .values(
                download_count=func.coalesce(DatasetRepo.download_count, 0) + 1
            )
        )
        self.session.add(DatasetRepoDownloadEvent(repo_id=repo.id, downloader=who))
        await self.session.commit()
