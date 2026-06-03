"""数据质量评估 - 评估任务仓库"""
from datetime import datetime
from typing import Optional, Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.dq_eval_task import DqEvalTask


class DqEvalTaskRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, task_id: int) -> Optional[DqEvalTask]:
        result = await self.session.execute(
            select(DqEvalTask).where(DqEvalTask.id == task_id)
        )
        return result.scalar_one_or_none()

    async def list_tasks(
        self,
        limit: int = 20,
        offset: int = 0,
        project_id: int | None = None,
        dataset_repo_id: int | None = None,
        status: Optional[str] = None,
        creator: Optional[str] = None,
        model: Optional[str] = None,
    ) -> tuple[Sequence[DqEvalTask], int]:
        query = select(DqEvalTask)
        count_query = select(func.count(DqEvalTask.id))

        if project_id is not None:
            query = query.where(DqEvalTask.project_id == project_id)
            count_query = count_query.where(DqEvalTask.project_id == project_id)
        if dataset_repo_id is not None:
            query = query.where(DqEvalTask.dataset_repo_id == dataset_repo_id)
            count_query = count_query.where(DqEvalTask.dataset_repo_id == dataset_repo_id)

        if status:
            if status == "Running":
                running_statuses = [
                    "Uploading", "Submitted", "Processing",
                    "uploading", "submitted", "processing",
                ]
                query = query.where(DqEvalTask.status.in_(running_statuses))
                count_query = count_query.where(DqEvalTask.status.in_(running_statuses))
            else:
                query = query.where(
                    DqEvalTask.status.in_([status, status.lower()])
                )
                count_query = count_query.where(
                    DqEvalTask.status.in_([status, status.lower()])
                )
        if creator:
            query = query.where(DqEvalTask.creator == creator)
            count_query = count_query.where(DqEvalTask.creator == creator)
        if model:
            query = query.where(DqEvalTask.model == model)
            count_query = count_query.where(DqEvalTask.model == model)

        query = query.order_by(DqEvalTask.created_at.desc()).limit(limit).offset(offset)

        result = await self.session.execute(query)
        items = result.scalars().all()

        count_result = await self.session.execute(count_query)
        total = count_result.scalar() or 0

        return items, total

    async def create(self, obj: DqEvalTask) -> DqEvalTask:
        self.session.add(obj)
        await self.session.commit()
        await self.session.refresh(obj)
        return obj

    async def update_by_id(self, task_id: int, update_data: dict) -> Optional[DqEvalTask]:
        obj = await self.get_by_id(task_id)
        if obj is None:
            return None
        for key, value in update_data.items():
            if hasattr(obj, key):
                setattr(obj, key, value)
        self.session.add(obj)
        await self.session.commit()
        await self.session.refresh(obj)
        return obj

    async def get_active_tasks(self) -> Sequence[DqEvalTask]:
        """Get tasks that need status polling (Submitted/Processing)."""
        result = await self.session.execute(
            select(DqEvalTask).where(
                DqEvalTask.status.in_([
                    "Submitted", "Processing", "Uploading",
                    "submitted", "processing", "uploading",
                ])
            )
        )
        return result.scalars().all()
