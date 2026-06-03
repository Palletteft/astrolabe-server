from typing import Optional, Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.document import Document
from app.infra.db.models.document_folder import DocumentFolder


class DocumentFolderRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, folder_id: int) -> Optional[DocumentFolder]:
        result = await self.session.execute(
            select(DocumentFolder).where(DocumentFolder.id == folder_id)
        )
        return result.scalar_one_or_none()

    async def list_by_parent(self, parent_id: Optional[int]) -> Sequence[DocumentFolder]:
        stmt = select(DocumentFolder)
        if parent_id is None:
            stmt = stmt.where(DocumentFolder.parent_id.is_(None))
        else:
            stmt = stmt.where(DocumentFolder.parent_id == parent_id)
        stmt = stmt.order_by(DocumentFolder.name.asc())
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def get_path(self, folder_id: int) -> list[DocumentFolder]:
        """返回从根到当前文件夹的路径（包含自身）"""
        path: list[DocumentFolder] = []
        current_id: Optional[int] = folder_id
        while current_id is not None:
            folder = await self.get_by_id(current_id)
            if folder is None:
                break
            path.append(folder)
            current_id = folder.parent_id
        path.reverse()
        return path

    async def count_documents(self, folder_id: int) -> int:
        latest_subq = (
            select(func.max(Document.id).label("max_id"))
            .where(Document.folder_id == folder_id)
            .group_by(Document.name)
            .subquery()
        )
        result = await self.session.execute(
            select(func.count()).select_from(latest_subq)
        )
        return result.scalar_one()

    async def count_subfolders(self, folder_id: int) -> int:
        result = await self.session.execute(
            select(func.count())
            .select_from(DocumentFolder)
            .where(DocumentFolder.parent_id == folder_id)
        )
        return result.scalar_one()

    async def create(self, folder: DocumentFolder) -> DocumentFolder:
        self.session.add(folder)
        await self.session.commit()
        await self.session.refresh(folder)
        return folder

    async def update_name(self, folder_id: int, name: str) -> Optional[DocumentFolder]:
        folder = await self.get_by_id(folder_id)
        if folder is None:
            return None
        folder.name = name
        self.session.add(folder)
        await self.session.commit()
        await self.session.refresh(folder)
        return folder

    async def delete(self, folder_id: int) -> bool:
        folder = await self.get_by_id(folder_id)
        if folder is None:
            return False
        await self._delete_recursive(folder_id)
        await self.session.delete(folder)
        await self.session.commit()
        return True

    async def _delete_recursive(self, folder_id: int):
        """递归删除子文件夹（不含当前文件夹本身）"""
        children = await self.list_by_parent(folder_id)
        for child in children:
            await self._delete_recursive(child.id)
            await self.session.delete(child)

    async def has_children(self, folder_id: int) -> bool:
        sub_count = await self.count_subfolders(folder_id)
        if sub_count > 0:
            return True
        doc_count = await self.count_documents(folder_id)
        return doc_count > 0

    async def list_folder_ids_with_creator_docs(self, creator: str) -> set[int]:
        """返回所有直接或递归包含指定 creator 文档的文件夹 ID 集合（含祖先文件夹）"""
        # 1) 找到直接包含该 creator 文档的文件夹 ID
        result = await self.session.execute(
            select(Document.folder_id)
            .where(Document.creator == creator, Document.folder_id.isnot(None))
            .distinct()
        )
        direct_ids = set(result.scalars().all())
        if not direct_ids:
            return set()

        # 2) 一次性加载所有文件夹，在内存中向上追溯祖先
        all_folders_result = await self.session.execute(select(DocumentFolder))
        folder_map: dict[int, int | None] = {
            f.id: f.parent_id for f in all_folders_result.scalars().all()
        }

        all_ids: set[int] = set()
        for fid in direct_ids:
            current: int | None = fid
            while current is not None and current not in all_ids:
                all_ids.add(current)
                current = folder_map.get(current)

        return all_ids
