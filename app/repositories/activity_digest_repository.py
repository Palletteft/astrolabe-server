"""活动摘要仓库"""
from datetime import date
from typing import Optional, Sequence

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.activity_digest import ActivityDigest


class ActivityDigestRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, digest: ActivityDigest) -> ActivityDigest:
        self.session.add(digest)
        await self.session.commit()
        await self.session.refresh(digest)
        return digest

    async def get_by_id(self, digest_id: int) -> Optional[ActivityDigest]:
        result = await self.session.execute(
            select(ActivityDigest).where(ActivityDigest.id == digest_id)
        )
        return result.scalar_one_or_none()

    async def update_fields(self, digest_id: int, **kwargs) -> Optional[ActivityDigest]:
        digest = await self.get_by_id(digest_id)
        if digest is None:
            return None
        for key, value in kwargs.items():
            if hasattr(digest, key):
                setattr(digest, key, value)
        self.session.add(digest)
        await self.session.commit()
        await self.session.refresh(digest)
        return digest

    async def list_digests(
        self,
        digest_type: Optional[str] = None,
        scope_type: Optional[str] = None,
        scope_key: Optional[str] = None,
        status: Optional[str] = None,
        date_from: Optional[date] = None,
        date_to: Optional[date] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[Sequence[ActivityDigest], int]:
        """分页查询摘要列表，返回 (items, total)。"""
        stmt = select(ActivityDigest)
        count_stmt = select(ActivityDigest.id)

        if digest_type:
            stmt = stmt.where(ActivityDigest.digest_type == digest_type)
            count_stmt = count_stmt.where(ActivityDigest.digest_type == digest_type)
        if scope_type:
            stmt = stmt.where(ActivityDigest.scope_type == scope_type)
            count_stmt = count_stmt.where(ActivityDigest.scope_type == scope_type)
        if scope_key:
            stmt = stmt.where(ActivityDigest.scope_key == scope_key)
            count_stmt = count_stmt.where(ActivityDigest.scope_key == scope_key)
        if status:
            stmt = stmt.where(ActivityDigest.status == status)
            count_stmt = count_stmt.where(ActivityDigest.status == status)
        if date_from:
            stmt = stmt.where(ActivityDigest.date_from >= date_from)
            count_stmt = count_stmt.where(ActivityDigest.date_from >= date_from)
        if date_to:
            stmt = stmt.where(ActivityDigest.date_to <= date_to)
            count_stmt = count_stmt.where(ActivityDigest.date_to <= date_to)

        # total count
        count_result = await self.session.execute(count_stmt)
        total = len(count_result.all())

        # paginated items
        stmt = stmt.order_by(ActivityDigest.created_at.desc()).limit(limit).offset(offset)
        result = await self.session.execute(stmt)
        items = result.scalars().all()
        return items, total

    async def get_latest_by_scope(
        self,
        scope_type: str,
        scope_key: str,
        digest_type: Optional[str] = None,
    ) -> Optional[ActivityDigest]:
        """获取某个用户/团队最新的摘要。"""
        stmt = (
            select(ActivityDigest)
            .where(
                ActivityDigest.scope_type == scope_type,
                ActivityDigest.scope_key == scope_key,
            )
        )
        if digest_type:
            stmt = stmt.where(ActivityDigest.digest_type == digest_type)
        stmt = stmt.order_by(ActivityDigest.created_at.desc()).limit(1)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()
