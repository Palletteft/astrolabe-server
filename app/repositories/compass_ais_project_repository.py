"""compass_ais_project 仓库"""
from typing import Any, Dict, List, Optional, Sequence
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.compass_ais_project import CompassAisProject


class CompassAisProjectRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_all(self, *, include_deleted: bool = False) -> Sequence[CompassAisProject]:
        stmt = select(CompassAisProject).order_by(CompassAisProject.id)
        if not include_deleted:
            stmt = stmt.where(CompassAisProject.is_deleted.is_(False))
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def get_by_id(self, project_id: int) -> Optional[CompassAisProject]:
        result = await self.session.execute(
            select(CompassAisProject).where(CompassAisProject.id == project_id)
        )
        return result.scalar_one_or_none()

    async def get_ais_project_ids(self) -> list[int]:
        """返回未软删除的 AIS 项目 ID 列表（用于校验 Token/同步时允许的 project_id）。"""
        result = await self.session.execute(
            select(CompassAisProject.ais_project_id)
            .where(CompassAisProject.is_deleted.is_(False))
            .order_by(CompassAisProject.id)
        )
        return [int(x) for x in result.scalars().all()]

    async def get_by_ais_project_id(
        self,
        ais_project_id: int,
        *,
        include_deleted: bool = False,
    ) -> Optional[CompassAisProject]:
        """按 AIS 项目 ID 取一条配置（用于展示名 / 推导默认 namespace / 唯一性校验）。"""
        stmt = select(CompassAisProject).where(CompassAisProject.ais_project_id == ais_project_id)
        if not include_deleted:
            stmt = stmt.where(CompassAisProject.is_deleted.is_(False))
        stmt = stmt.limit(1)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def create(
        self,
        name: str,
        ais_project_id: int,
        ais_suit_list: Optional[List[Dict[str, Any]]] = None,
        filesystem_id: Optional[int] = None,
        model_filesystem_name: Optional[str] = None,
    ) -> CompassAisProject:
        project = CompassAisProject(
            name=name,
            ais_project_id=ais_project_id,
            ais_suit_list=ais_suit_list,
            filesystem_id=int(filesystem_id or 0),
            model_filesystem_name=model_filesystem_name or "",
        )
        self.session.add(project)
        await self.session.flush()
        await self.session.refresh(project)
        return project

    async def update(
        self,
        project: CompassAisProject,
        **kwargs: Any,
    ) -> CompassAisProject:
        for key, value in kwargs.items():
            if value is not None and hasattr(project, key):
                setattr(project, key, value)
        await self.session.flush()
        await self.session.refresh(project)
        return project

    async def delete(self, project: CompassAisProject) -> None:
        project.is_deleted = True
        await self.session.flush()
