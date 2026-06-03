"""版本上传任务Repository - 数据访问封装"""
from typing import Optional, Sequence
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.version_upload_task import VersionUploadTask


class VersionUploadTaskRepository:
    """版本上传任务数据访问对象"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, task_id: int) -> Optional[VersionUploadTask]:
        """根据主键ID获取任务"""
        result = await self.session.execute(
            select(VersionUploadTask).where(VersionUploadTask.id == task_id)
        )
        return result.scalar_one_or_none()

    async def get_by_repo_version_seq(
        self, repo_id: int, version_seq: str
    ) -> Optional[VersionUploadTask]:
        """根据repo_id + version_seq获取任务"""
        result = await self.session.execute(
            select(VersionUploadTask).where(
                VersionUploadTask.repo_id == repo_id,
                VersionUploadTask.version_seq == version_seq,
            )
        )
        return result.scalar_one_or_none()

    async def list_by_repo_id(
        self, repo_id: int, limit: int = 100, offset: int = 0
    ) -> Sequence[VersionUploadTask]:
        """按仓库ID分页查询任务"""
        result = await self.session.execute(
            select(VersionUploadTask)
            .where(VersionUploadTask.repo_id == repo_id)
            .order_by(VersionUploadTask.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def list_by_status(
        self, status: str, limit: int = 100
    ) -> Sequence[VersionUploadTask]:
        """按状态查询任务（用于任务调度）"""
        result = await self.session.execute(
            select(VersionUploadTask)
            .where(VersionUploadTask.status == status)
            .order_by(VersionUploadTask.created_at.asc())
            .limit(limit)
        )
        return result.scalars().all()

    async def create(self, task: VersionUploadTask) -> VersionUploadTask:
        """创建任务"""
        self.session.add(task)
        await self.session.commit()
        await self.session.refresh(task)
        return task

    async def update_by_id(
        self, task_id: int, update_data: dict
    ) -> Optional[VersionUploadTask]:
        """按主键ID更新任务"""
        task = await self.get_by_id(task_id)
        if task is None:
            return None

        for key, value in update_data.items():
            if hasattr(task, key):
                setattr(task, key, value)

        self.session.add(task)
        await self.session.commit()
        await self.session.refresh(task)
        return task

    async def delete_by_id(self, task_id: int) -> bool:
        """按主键ID删除任务"""
        task = await self.get_by_id(task_id)
        if task is None:
            return False
        await self.session.delete(task)
        await self.session.commit()
        return True
