"""数据质量评估 - Prompt 版本仓库"""
from typing import Optional, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.dq_prompt_version import DqPromptVersion


class DqPromptVersionRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, prompt_id: int) -> Optional[DqPromptVersion]:
        result = await self.session.execute(
            select(DqPromptVersion).where(DqPromptVersion.id == prompt_id)
        )
        return result.scalar_one_or_none()

    async def get_active(self) -> Optional[DqPromptVersion]:
        result = await self.session.execute(
            select(DqPromptVersion).where(DqPromptVersion.is_active == 1)
        )
        return result.scalar_one_or_none()

    async def list_all(self, project_id: int | None = None) -> Sequence[DqPromptVersion]:
        query = select(DqPromptVersion)
        if project_id is not None:
            query = query.where(DqPromptVersion.project_id == project_id)
        query = query.order_by(DqPromptVersion.created_at.desc())
        result = await self.session.execute(query)
        return result.scalars().all()

    async def create(self, obj: DqPromptVersion) -> DqPromptVersion:
        self.session.add(obj)
        await self.session.commit()
        await self.session.refresh(obj)
        return obj

    async def update(self, prompt_id: int, **fields) -> Optional[DqPromptVersion]:
        obj = await self.get_by_id(prompt_id)
        if obj is None:
            return None
        for k, v in fields.items():
            if v is not None:
                setattr(obj, k, v)
        self.session.add(obj)
        await self.session.commit()
        await self.session.refresh(obj)
        return obj

    async def activate(self, prompt_id: int) -> Optional[DqPromptVersion]:
        """Mark this version as active (immutable). Multiple versions can be active."""
        obj = await self.get_by_id(prompt_id)
        if obj is None:
            return None
        obj.is_active = 1
        self.session.add(obj)
        await self.session.commit()
        await self.session.refresh(obj)
        return obj
