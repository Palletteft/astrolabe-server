"""文档互动 Repository：评论、点赞、收藏"""
from datetime import datetime
from typing import Optional, Sequence

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.document_interaction import (
    DocumentBookmark,
    DocumentComment,
    DocumentLike,
)


class DocumentInteractionRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    # ---- Comments ----

    async def list_comments(self, document_name: str) -> Sequence[DocumentComment]:
        result = await self.session.execute(
            select(DocumentComment)
            .where(DocumentComment.document_name == document_name)
            .order_by(DocumentComment.created_at.asc())
        )
        return result.scalars().all()

    async def get_comment_by_id(self, comment_id: int) -> Optional[DocumentComment]:
        result = await self.session.execute(
            select(DocumentComment).where(DocumentComment.id == comment_id)
        )
        return result.scalar_one_or_none()

    async def create_comment(self, comment: DocumentComment) -> DocumentComment:
        self.session.add(comment)
        await self.session.commit()
        await self.session.refresh(comment)
        return comment

    async def update_comment(self, comment_id: int, content: str) -> Optional[DocumentComment]:
        comment = await self.get_comment_by_id(comment_id)
        if comment is None:
            return None
        comment.content = content
        comment.updated_at = datetime.now()
        self.session.add(comment)
        await self.session.commit()
        await self.session.refresh(comment)
        return comment

    async def delete_comment(self, comment_id: int) -> bool:
        comment = await self.get_comment_by_id(comment_id)
        if comment is None:
            return False
        descendant_ids = await self._collect_descendant_ids(comment_id)
        if descendant_ids:
            await self.session.execute(
                delete(DocumentComment).where(DocumentComment.id.in_(descendant_ids))
            )
        await self.session.delete(comment)
        await self.session.commit()
        return True

    async def _collect_descendant_ids(self, parent_id: int) -> list[int]:
        """递归收集所有子孙评论 ID"""
        result = await self.session.execute(
            select(DocumentComment.id).where(DocumentComment.parent_id == parent_id)
        )
        child_ids = list(result.scalars().all())
        all_ids = list(child_ids)
        for cid in child_ids:
            all_ids.extend(await self._collect_descendant_ids(cid))
        return all_ids

    async def count_comments(self, document_name: str) -> int:
        result = await self.session.execute(
            select(func.count())
            .select_from(DocumentComment)
            .where(DocumentComment.document_name == document_name)
        )
        return result.scalar_one()

    # ---- Likes ----

    async def get_like(self, document_name: str, username: str) -> Optional[DocumentLike]:
        result = await self.session.execute(
            select(DocumentLike).where(
                DocumentLike.document_name == document_name,
                DocumentLike.username == username,
            )
        )
        return result.scalar_one_or_none()

    async def add_like(self, document_name: str, username: str) -> DocumentLike:
        like = DocumentLike(document_name=document_name, username=username)
        self.session.add(like)
        try:
            await self.session.commit()
        except IntegrityError:
            await self.session.rollback()
            return await self.get_like(document_name, username)  # type: ignore[return-value]
        await self.session.refresh(like)
        return like

    async def remove_like(self, document_name: str, username: str) -> bool:
        like = await self.get_like(document_name, username)
        if like is None:
            return False
        await self.session.delete(like)
        await self.session.commit()
        return True

    async def count_likes(self, document_name: str) -> int:
        result = await self.session.execute(
            select(func.count())
            .select_from(DocumentLike)
            .where(DocumentLike.document_name == document_name)
        )
        return result.scalar_one()

    # ---- Bookmarks ----

    async def get_bookmark(self, document_name: str, username: str) -> Optional[DocumentBookmark]:
        result = await self.session.execute(
            select(DocumentBookmark).where(
                DocumentBookmark.document_name == document_name,
                DocumentBookmark.username == username,
            )
        )
        return result.scalar_one_or_none()

    async def add_bookmark(self, document_name: str, username: str) -> DocumentBookmark:
        bookmark = DocumentBookmark(document_name=document_name, username=username)
        self.session.add(bookmark)
        try:
            await self.session.commit()
        except IntegrityError:
            await self.session.rollback()
            return await self.get_bookmark(document_name, username)  # type: ignore[return-value]
        await self.session.refresh(bookmark)
        return bookmark

    async def remove_bookmark(self, document_name: str, username: str) -> bool:
        bookmark = await self.get_bookmark(document_name, username)
        if bookmark is None:
            return False
        await self.session.delete(bookmark)
        await self.session.commit()
        return True

    async def count_bookmarks(self, document_name: str) -> int:
        result = await self.session.execute(
            select(func.count())
            .select_from(DocumentBookmark)
            .where(DocumentBookmark.document_name == document_name)
        )
        return result.scalar_one()

    async def batch_counts(
        self, document_names: list[str]
    ) -> dict[str, tuple[int, int, int]]:
        """Return {name: (like_count, comment_count, bookmark_count)} in 3 queries."""
        if not document_names:
            return {}
        result: dict[str, tuple[int, int, int]] = {n: (0, 0, 0) for n in document_names}

        likes = await self.session.execute(
            select(DocumentLike.document_name, func.count())
            .where(DocumentLike.document_name.in_(document_names))
            .group_by(DocumentLike.document_name)
        )
        for name, cnt in likes:
            l, c, b = result[name]
            result[name] = (cnt, c, b)

        comments = await self.session.execute(
            select(DocumentComment.document_name, func.count())
            .where(DocumentComment.document_name.in_(document_names))
            .group_by(DocumentComment.document_name)
        )
        for name, cnt in comments:
            l, c, b = result[name]
            result[name] = (l, cnt, b)

        bookmarks = await self.session.execute(
            select(DocumentBookmark.document_name, func.count())
            .where(DocumentBookmark.document_name.in_(document_names))
            .group_by(DocumentBookmark.document_name)
        )
        for name, cnt in bookmarks:
            l, c, _ = result[name]
            result[name] = (l, c, cnt)

        return result

    async def list_bookmarked_names(self, username: str) -> list[str]:
        result = await self.session.execute(
            select(DocumentBookmark.document_name)
            .where(DocumentBookmark.username == username)
            .order_by(DocumentBookmark.created_at.desc())
        )
        return list(result.scalars().all())

    # ---- Cascade rename ----

    async def rename_document(self, old_name: str, new_name: str) -> None:
        """文档改名时级联更新三张互动表中的 document_name"""
        if old_name == new_name:
            return
        for model in (DocumentComment, DocumentLike, DocumentBookmark):
            await self.session.execute(
                update(model)
                .where(model.document_name == old_name)
                .values(document_name=new_name)
            )
