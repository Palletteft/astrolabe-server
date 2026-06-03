from datetime import datetime
from typing import List, Tuple

from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.dataset_repo_download_event import DatasetRepoDownloadEvent


class DatasetRepoDownloadRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_downloader_stats_for_repo(
        self, repo_id: int, limit: int = 100
    ) -> List[Tuple[str, int, datetime]]:
        """按 downloader 聚合：次数、最近一次时间；按最近活动时间降序。"""
        last_at = func.max(DatasetRepoDownloadEvent.created_at).label("last_download_at")
        stmt = (
            select(
                DatasetRepoDownloadEvent.downloader,
                func.count().label("download_count"),
                last_at,
            )
            .where(DatasetRepoDownloadEvent.repo_id == repo_id)
            .group_by(DatasetRepoDownloadEvent.downloader)
            .order_by(desc(last_at))
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        out: List[Tuple[str, int, datetime]] = []
        for row in result.all():
            out.append((row.downloader, int(row.download_count), row.last_download_at))
        return out
