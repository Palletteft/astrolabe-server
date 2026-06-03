from typing import Optional, Sequence
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.model_repo import ModelRepo


class ModelRepoRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, model_repo_id: int) -> Optional[ModelRepo]:
        """根据主键ID获取模型仓库"""
        result = await self.session.execute(
            select(ModelRepo).where(ModelRepo.id == model_repo_id)
        )
        return result.scalar_one_or_none()

    async def get_by_name(self, model_repo_name: str) -> Optional[ModelRepo]:
        """根据 model_repo_name 获取模型仓库"""
        result = await self.session.execute(
            select(ModelRepo).where(ModelRepo.model_repo_name == model_repo_name)
        )
        return result.scalar_one_or_none()

    async def get_by_ais_model_repo_id(self, ais_model_repo_id: str) -> Optional[ModelRepo]:
        """根据 ais_model_repo_id 获取模型仓库"""
        result = await self.session.execute(
            select(ModelRepo).where(ModelRepo.ais_model_repo_id == ais_model_repo_id)
        )
        return result.scalar_one_or_none()

    async def list_by_ais_project_id(
        self,
        ais_project_id: str,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[ModelRepo]:
        """按 ais_project_id 分页查询模型仓库"""
        result = await self.session.execute(
            select(ModelRepo)
            .where(ModelRepo.ais_project_id == ais_project_id)
            .order_by(ModelRepo.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def get_by_ids(self, ids: list[int]) -> dict[int, ModelRepo]:
        """批量按主键获取模型仓库，返回 {id: ModelRepo}"""
        if not ids:
            return {}
        result = await self.session.execute(
            select(ModelRepo).where(ModelRepo.id.in_(ids))
        )
        return {repo.id: repo for repo in result.scalars()}

    async def list_all(self, ais_project_id: Optional[str] = None) -> Sequence[ModelRepo]:
        """查询所有模型仓库，可按 ais_project_id 过滤"""
        stmt = select(ModelRepo)
        if ais_project_id:
            stmt = stmt.where(ModelRepo.ais_project_id == ais_project_id)
        result = await self.session.execute(stmt.order_by(ModelRepo.created_at.desc()))
        return result.scalars().all()

    async def create(self, model_repo: ModelRepo) -> ModelRepo:
        """创建模型仓库"""
        self.session.add(model_repo)
        await self.session.commit()
        await self.session.refresh(model_repo)
        return model_repo

    async def update_by_id(self, model_repo_id: int, update_data: dict) -> Optional[ModelRepo]:
        """按主键ID更新模型仓库"""
        model_repo = await self.get_by_id(model_repo_id)
        if model_repo is None:
            return None

        for key, value in update_data.items():
            if hasattr(model_repo, key):
                setattr(model_repo, key, value)

        self.session.add(model_repo)
        await self.session.commit()
        await self.session.refresh(model_repo)
        return model_repo

    async def delete_by_id(self, model_repo_id: int) -> bool:
        """按主键ID删除模型仓库"""
        model_repo = await self.get_by_id(model_repo_id)
        if model_repo is None:
            return False
        await self.session.delete(model_repo)
        await self.session.commit()
        return True
