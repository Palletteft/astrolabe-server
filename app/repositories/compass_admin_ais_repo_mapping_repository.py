"""数据平台 repo 与 AIS dataset 映射表 Repository"""
from datetime import datetime, timezone
from typing import Optional, Sequence
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.compass_admin_ais_repo_mapping import DsAisRepoMapping


class DsAisRepoMappingRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_repo_and_project(
        self, repo_id: int, ais_project_id: int
    ) -> Optional[DsAisRepoMapping]:
        """根据 repo_id、ais_project_id 查询映射。"""
        result = await self.session.execute(
            select(DsAisRepoMapping).where(
                DsAisRepoMapping.repo_id == repo_id,
                DsAisRepoMapping.ais_project_id == ais_project_id,
            )
        )
        return result.scalar_one_or_none()

    async def list_by_repo_id(self, repo_id: int) -> Sequence[DsAisRepoMapping]:
        """列出某 Compass 仓库在 AIS 上的全部 (project, dataset) 映射。"""
        result = await self.session.execute(
            select(DsAisRepoMapping)
            .where(DsAisRepoMapping.repo_id == repo_id)
            .order_by(DsAisRepoMapping.ais_project_id.asc())
        )
        return result.scalars().all()

    async def create(
        self,
        repo_id: int,
        ais_project_id: int,
        ais_dataset_id: int,
        datasource_path: Optional[str] = None,
    ) -> DsAisRepoMapping:
        """插入一条 repo 与 AIS dataset 的映射。"""
        now = datetime.now(timezone.utc)
        row = DsAisRepoMapping(
            repo_id=repo_id,
            ais_project_id=ais_project_id,
            ais_dataset_id=ais_dataset_id,
            datasource_path=(datasource_path or ""),
            created_at=now,
            updated_at=now,
        )
        self.session.add(row)
        await self.session.flush()
        await self.session.refresh(row)
        return row
