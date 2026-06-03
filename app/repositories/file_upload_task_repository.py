"""文件上传任务Repository - 数据访问封装"""
from typing import Optional, Sequence, List, Tuple
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.file_upload_task import FileUploadTask


class FileUploadTaskRepository:
    """文件上传任务数据访问对象"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, task_id: int) -> Optional[FileUploadTask]:
        """根据主键ID获取任务"""
        result = await self.session.execute(
            select(FileUploadTask).where(FileUploadTask.id == task_id)
        )
        return result.scalar_one_or_none()

    async def list_by_version_task_id(
        self, version_task_id: int, limit: int = 1000, offset: int = 0
    ) -> Sequence[FileUploadTask]:
        """按版本任务ID分页查询文件任务"""
        result = await self.session.execute(
            select(FileUploadTask)
            .where(FileUploadTask.version_task_id == version_task_id)
            .order_by(FileUploadTask.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def get_by_version_task_id_content_hash_filename(
        self, version_task_id: int, content_hash: str, filename: str
    ) -> Optional[FileUploadTask]:
        """按上传任务 + content_hash + filename 获取文件任务，用于幂等追加。"""
        result = await self.session.execute(
            select(FileUploadTask).where(
                FileUploadTask.version_task_id == version_task_id,
                FileUploadTask.content_hash == content_hash,
                FileUploadTask.filename == filename,
            )
        )
        return result.scalar_one_or_none()

    async def list_by_status(
        self, status: str, limit: int = 100
    ) -> Sequence[FileUploadTask]:
        """按状态查询任务（用于任务调度）"""
        result = await self.session.execute(
            select(FileUploadTask)
            .where(FileUploadTask.status == status)
            .order_by(FileUploadTask.created_at.asc())
            .limit(limit)
        )
        return result.scalars().all()

    async def count_by_status(
        self, version_task_id: int, status: str
    ) -> int:
        """统计指定版本任务中指定状态的文件任务数"""
        result = await self.session.execute(
            select(func.count(FileUploadTask.id))
            .where(
                FileUploadTask.version_task_id == version_task_id,
                FileUploadTask.status == status,
            )
        )
        return result.scalar() or 0

    async def create(self, task: FileUploadTask) -> FileUploadTask:
        """创建任务"""
        self.session.add(task)
        await self.session.commit()
        await self.session.refresh(task)
        return task

    async def create_many(self, tasks: List[FileUploadTask]) -> None:
        """批量创建任务，仅一次 commit"""
        for task in tasks:
            self.session.add(task)
        await self.session.commit()

    async def update_by_id(
        self, task_id: int, update_data: dict
    ) -> Optional[FileUploadTask]:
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

    async def update_many(
        self, updates: List[Tuple[FileUploadTask, dict]]
    ) -> None:
        """批量更新任务，仅一次 commit"""
        for task, update_data in updates:
            for key, value in update_data.items():
                if hasattr(task, key):
                    setattr(task, key, value)
        await self.session.commit()

    async def delete_by_id(self, task_id: int) -> bool:
        """按主键ID删除任务"""
        task = await self.get_by_id(task_id)
        if task is None:
            return False
        await self.session.delete(task)
        await self.session.commit()
        return True
