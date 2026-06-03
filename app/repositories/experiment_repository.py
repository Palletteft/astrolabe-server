from typing import Optional, Sequence
from sqlalchemy import asc, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.experiment import Experiment


class ExperimentRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, experiment_id: int) -> Optional[Experiment]:
        """根据主键ID获取实验"""
        result = await self.session.execute(
            select(Experiment).where(Experiment.id == experiment_id)
        )
        return result.scalar_one_or_none()

    async def get_by_ais_experiment_id(self, ais_experiment_id: str) -> Optional[Experiment]:
        """根据 ais_experiment_id 获取实验"""
        result = await self.session.execute(
            select(Experiment).where(Experiment.ais_experiment_id == ais_experiment_id)
        )
        return result.scalar_one_or_none()

    async def list_by_ais_project_id(
        self,
        ais_project_id: str,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[Experiment]:
        """按 ais_project_id 分页查询实验"""
        result = await self.session.execute(
            select(Experiment)
            .where(Experiment.ais_project_id == ais_project_id)
            .order_by(Experiment.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def list_by_creator(
        self,
        creator: str,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[Experiment]:
        """按创建者分页查询实验"""
        result = await self.session.execute(
            select(Experiment)
            .where(Experiment.creator == creator)
            .order_by(Experiment.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def create(self, experiment: Experiment) -> Experiment:
        """创建实验"""
        self.session.add(experiment)
        await self.session.commit()
        await self.session.refresh(experiment)
        return experiment

    async def update_by_id(self, experiment_id: int, update_data: dict) -> Optional[Experiment]:
        """按主键ID更新实验"""
        experiment = await self.get_by_id(experiment_id)
        if experiment is None:
            return None

        for key, value in update_data.items():
            if hasattr(experiment, key):
                setattr(experiment, key, value)

        self.session.add(experiment)
        await self.session.commit()
        await self.session.refresh(experiment)
        return experiment

    async def delete_by_id(self, experiment_id: int) -> bool:
        """按主键ID删除实验"""
        experiment = await self.get_by_id(experiment_id)
        if experiment is None:
            return False
        await self.session.delete(experiment)
        await self.session.commit()
        return True

    async def count(self, owner: Optional[str] = None) -> int:
        """统计实验总数（可按 owner 过滤）"""
        stmt = select(func.count()).select_from(Experiment)
        if owner:
            stmt = stmt.where(Experiment.creator == owner)
        result = await self.session.execute(stmt)
        return result.scalar_one()

    async def list_all_filtered(self, owner: Optional[str] = None, ais_project_id: Optional[str] = None) -> Sequence[Experiment]:
        """查询所有满足条件的实验（用于跨表字段排序时，在 Python 侧排序分页）"""
        stmt = select(Experiment)
        if owner:
            stmt = stmt.where(Experiment.creator == owner)
        if ais_project_id:
            stmt = stmt.where(Experiment.ais_project_id == ais_project_id)
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def list_paginated(
        self,
        owner: Optional[str],
        page: int,
        page_size: int,
        sort_by: str,
        sort_order: str,
    ) -> Sequence[Experiment]:
        """
        按实验自身字段排序分页查询（sort_by 仅支持 ais_experiment_id / owner）。
        跨表排序字段（completed_at / task_type）由 Service 层处理。
        """
        _col_map = {
            "ais_experiment_id": Experiment.ais_experiment_id,
            "owner": Experiment.creator,
        }
        sort_col = _col_map.get(sort_by, Experiment.created_at)
        order_fn = desc if sort_order == "desc" else asc

        stmt = select(Experiment)
        if owner:
            stmt = stmt.where(Experiment.creator == owner)
        stmt = stmt.order_by(order_fn(sort_col))
        stmt = stmt.limit(page_size).offset((page - 1) * page_size)

        result = await self.session.execute(stmt)
        return result.scalars().all()
