"""数据文件Repository - 数据访问封装"""
from typing import Optional, Sequence, List
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.data_file import DataFile


class DataFileRepository:
    """数据文件数据访问对象"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, file_id: int) -> Optional[DataFile]:
        """根据主键ID获取文件"""
        result = await self.session.execute(
            select(DataFile).where(DataFile.id == file_id)
        )
        return result.scalar_one_or_none()

    async def get_by_content_hash(self, content_hash: str) -> Optional[DataFile]:
        """根据 content_hash 获取文件（全局，兼容旧逻辑）"""
        result = await self.session.execute(
            select(DataFile).where(DataFile.content_hash == content_hash)
        )
        return result.scalar_one_or_none()

    async def get_by_repo_and_content_hash(
        self, repo_id: int, content_hash: str
    ) -> Optional[DataFile]:
        """根据 repo_id + content_hash 获取文件（按仓库去重）"""
        result = await self.session.execute(
            select(DataFile).where(
                DataFile.repo_id == repo_id,
                DataFile.content_hash == content_hash,
            )
        )
        return result.scalar_one_or_none()

    async def get_by_content_hashes(
        self, content_hashes: List[str]
    ) -> Sequence[DataFile]:
        """根据 content_hash 列表批量获取文件（全局，兼容旧逻辑）"""
        result = await self.session.execute(
            select(DataFile).where(DataFile.content_hash.in_(content_hashes))
        )
        return result.scalars().all()

    async def get_by_repo_and_content_hashes(
        self, repo_id: int, content_hashes: List[str]
    ) -> Sequence[DataFile]:
        """根据 repo_id + content_hash 列表批量获取本仓库已存在文件（按仓库去重）"""
        if not content_hashes:
            return []
        result = await self.session.execute(
            select(DataFile).where(
                DataFile.repo_id == repo_id,
                DataFile.content_hash.in_(content_hashes),
            )
        )
        return result.scalars().all()

    async def list_by_repo_id(
        self, repo_id: int, limit: int = 100, offset: int = 0
    ) -> Sequence[DataFile]:
        """按仓库ID分页查询文件"""
        result = await self.session.execute(
            select(DataFile)
            .where(DataFile.repo_id == repo_id)
            .order_by(DataFile.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def create(self, file: DataFile) -> DataFile:
        """创建文件记录"""
        self.session.add(file)
        await self.session.commit()
        await self.session.refresh(file)
        return file

    async def create_many(self, files: List[DataFile]) -> None:
        """批量创建文件记录，仅一次 commit"""
        for file in files:
            self.session.add(file)
        await self.session.commit()

    async def update_by_id(
        self, file_id: int, update_data: dict
    ) -> Optional[DataFile]:
        """按主键ID更新文件"""
        file = await self.get_by_id(file_id)
        if file is None:
            return None

        for key, value in update_data.items():
            if hasattr(file, key):
                setattr(file, key, value)

        self.session.add(file)
        await self.session.commit()
        await self.session.refresh(file)
        return file

    async def delete_by_id(self, file_id: int) -> bool:
        """按主键ID删除文件"""
        file = await self.get_by_id(file_id)
        if file is None:
            return False
        await self.session.delete(file)
        await self.session.commit()
        return True
