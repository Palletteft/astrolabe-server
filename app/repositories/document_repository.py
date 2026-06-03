from typing import Optional, Sequence

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.document import Document


class DocumentRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, doc_id: int) -> Optional[Document]:
        result = await self.session.execute(
            select(Document).where(Document.id == doc_id)
        )
        return result.scalar_one_or_none()

    async def list_versions_by_name(self, name: str) -> Sequence[Document]:
        """查询同名文档的所有版本，按版本倒序"""
        result = await self.session.execute(
            select(Document)
            .where(Document.name == name)
            .order_by(Document.created_at.desc())
        )
        return result.scalars().all()

    async def list_creators(self) -> list[str]:
        """返回所有文档的去重创建者列表，按字母排序"""
        result = await self.session.execute(
            select(Document.creator).distinct().order_by(Document.creator)
        )
        return list(result.scalars().all())

    async def list_documents(
        self,
        page: int = 1,
        page_size: int = 20,
        search: Optional[str] = None,
        category: Optional[str] = None,
        creator: Optional[str] = None,
        folder_id: Optional[int] = ...,
        bookmarked_names: Optional[list[str]] = None,
    ) -> tuple[Sequence[Document], int]:
        """分页查询文档列表（每个 name 取最新版本）。
        folder_id=... 表示不过滤, folder_id=None 表示根目录, folder_id=<int> 表示指定文件夹。
        bookmarked_names: 若提供，则只返回名称在此列表中的文档（收藏筛选）。
        """
        latest_base = select(func.max(Document.id).label("max_id"))
        if bookmarked_names is None and folder_id is not ...:
            if folder_id is None:
                latest_base = latest_base.where(Document.folder_id.is_(None))
            else:
                latest_base = latest_base.where(Document.folder_id == folder_id)
        if bookmarked_names is not None:
            if not bookmarked_names:
                return [], 0
            latest_base = latest_base.where(Document.name.in_(bookmarked_names))
        latest_subq = latest_base.group_by(Document.name).subquery()

        stmt = select(Document).join(
            latest_subq, Document.id == latest_subq.c.max_id
        )

        filters = []
        if search:
            pattern = f"%{search}%"
            filters.append(
                (Document.name.ilike(pattern))
                | (Document.description.ilike(pattern))
                | (Document.tags.ilike(pattern))
            )
        if category:
            filters.append(Document.type == category)
        if creator:
            filters.append(Document.creator == creator)

        for f in filters:
            stmt = stmt.where(f)

        count_inner = select(Document.id).join(
            latest_subq, Document.id == latest_subq.c.max_id
        )
        for f in filters:
            count_inner = count_inner.where(f)
        count_stmt = select(func.count()).select_from(count_inner.subquery())

        stmt = stmt.order_by(Document.created_at.desc())
        stmt = stmt.offset((page - 1) * page_size).limit(page_size)

        result = await self.session.execute(stmt)
        items = result.scalars().all()

        count_result = await self.session.execute(count_stmt)
        total = count_result.scalar_one()

        return items, total

    async def count_versions(self, name: str) -> int:
        result = await self.session.execute(
            select(func.count()).select_from(Document).where(Document.name == name)
        )
        return result.scalar_one()

    async def exists_name_version(self, name: str, version: str) -> bool:
        result = await self.session.execute(
            select(func.count())
            .select_from(Document)
            .where(Document.name == name, Document.version == version)
        )
        return result.scalar_one() > 0

    async def exists_name(self, name: str) -> bool:
        """检查是否已有同名文档（任何版本）"""
        result = await self.session.execute(
            select(func.count())
            .select_from(Document)
            .where(Document.name == name)
        )
        return result.scalar_one() > 0

    async def create(self, doc: Document) -> Document:
        self.session.add(doc)
        await self.session.commit()
        await self.session.refresh(doc)
        return doc

    async def delete_by_id(self, doc_id: int) -> bool:
        doc = await self.get_by_id(doc_id)
        if doc is None:
            return False
        await self.session.delete(doc)
        await self.session.commit()
        return True

    async def delete_by_name(self, name: str) -> int:
        """删除同名文档的所有版本，返回删除数量"""
        versions = await self.list_versions_by_name(name)
        count = len(versions)
        for v in versions:
            await self.session.delete(v)
        await self.session.commit()
        return count

    async def update_folder(self, doc_id: int, folder_id: Optional[int]) -> Optional[Document]:
        """移动单个文档到指定文件夹（None=根目录）"""
        doc = await self.get_by_id(doc_id)
        if doc is None:
            return None
        doc.folder_id = folder_id
        self.session.add(doc)
        await self.session.commit()
        await self.session.refresh(doc)
        return doc

    async def update_metadata(
        self,
        doc_id: int,
        name: Optional[str] = None,
        description: Optional[str] = None,
        doc_type: Optional[str] = None,
        tags: Optional[str] = None,
    ) -> tuple[Optional[Document], Optional[str]]:
        """更新文档元数据（名称、描述、分类、标签）。
        改名时会同时更新同名文档的所有版本。
        返回 (updated_doc, old_name_if_renamed)。
        """
        doc = await self.get_by_id(doc_id)
        if doc is None:
            return None, None
        old_name: Optional[str] = None
        if name is not None and name != doc.name:
            old_name = doc.name
            # bulk-rename other versions (exclude current doc to avoid conflict with ORM)
            await self.session.execute(
                update(Document)
                .where(Document.name == old_name, Document.id != doc_id)
                .values(name=name)
            )
            doc.name = name
        if description is not None:
            doc.description = description
        if doc_type is not None:
            doc.type = doc_type
        if tags is not None:
            doc.tags = tags
        self.session.add(doc)
        await self.session.commit()
        await self.session.refresh(doc)
        return doc, old_name

    async def move_to_root(self, folder_id: int) -> int:
        """将指定文件夹内（含子文件夹递归）的所有文档移到根目录"""
        from app.repositories.document_folder_repository import DocumentFolderRepository
        folder_repo = DocumentFolderRepository(self.session)

        folder_ids = await self._collect_folder_ids(folder_id, folder_repo)
        if not folder_ids:
            return 0

        stmt = (
            update(Document)
            .where(Document.folder_id.in_(folder_ids))
            .values(folder_id=None)
        )
        result = await self.session.execute(stmt)
        return result.rowcount

    async def _collect_folder_ids(
        self, folder_id: int, folder_repo: "DocumentFolderRepository"
    ) -> list[int]:
        """收集一个文件夹及其所有子文件夹的 ID"""
        ids = [folder_id]
        children = await folder_repo.list_by_parent(folder_id)
        for child in children:
            ids.extend(await self._collect_folder_ids(child.id, folder_repo))
        return ids
