"""SFT Stats Item Repository"""
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlalchemy import case, func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.sft_stats_item import SftStatsItem


class SftStatsItemRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def upsert_item(
        self,
        *,
        repo_id: int,
        namespace: str,
        repo_name: str,
        version_id: int,
        version_seq: str,
        config_name: str,
        split_name: str,
        status: str = "pending",
    ) -> None:
        """Insert or update a single item (ON DUPLICATE KEY UPDATE)."""
        now = int(time.time())
        await self.session.execute(
            text("""
                INSERT INTO compass_sft_stats_item
                    (repo_id, namespace, repo_name, version_id, version_seq,
                     config_name, split_name, item_status, paused, ctime, mtime)
                VALUES
                    (:repo_id, :namespace, :repo_name, :version_id, :version_seq,
                     :config_name, :split_name, :item_status, 0, :now, :now)
                ON DUPLICATE KEY UPDATE
                    repo_id   = VALUES(repo_id),
                    namespace = VALUES(namespace),
                    repo_name = VALUES(repo_name),
                    version_seq = VALUES(version_seq),
                    item_status = IF(paused, item_status, VALUES(item_status)),
                    mtime     = IF(paused, mtime, VALUES(mtime))
            """),
            {
                "repo_id": repo_id,
                "namespace": namespace,
                "repo_name": repo_name,
                "version_id": version_id,
                "version_seq": version_seq,
                "config_name": config_name,
                "split_name": split_name,
                "item_status": status,
                "now": now,
            },
        )

    async def update_status(
        self,
        version_id: int,
        config_name: str,
        split_name: str,
        *,
        status: str,
        error_message: Optional[str] = None,
        duration_ms: Optional[int] = None,
        increment_retry: bool = False,
    ) -> None:
        """Update item_status and optional fields for a specific item."""
        now = int(time.time())
        values: Dict[str, Any] = {
            "item_status": status,
            "last_attempt_at": now,
            "mtime": now,
        }
        if error_message is not None:
            values["error_message"] = error_message
        if duration_ms is not None:
            values["duration_ms"] = duration_ms
        if status == "success":
            values["error_message"] = None

        stmt = (
            update(SftStatsItem)
            .where(
                SftStatsItem.version_id == version_id,
                SftStatsItem.config_name == config_name,
                SftStatsItem.split_name == split_name,
            )
            .values(**values)
        )
        await self.session.execute(stmt)

        if increment_retry:
            await self.session.execute(
                text("""
                    UPDATE compass_sft_stats_item
                    SET retry_count = retry_count + 1
                    WHERE version_id = :vid AND config_name = :cfg AND split_name = :sp
                """),
                {"vid": version_id, "cfg": config_name, "sp": split_name},
            )

    async def get_paused_keys(self) -> Set[Tuple[int, str, str]]:
        """Return (version_id, config_name, split_name) for rows with paused=1."""
        result = await self.session.execute(
            select(SftStatsItem.version_id, SftStatsItem.config_name, SftStatsItem.split_name).where(
                SftStatsItem.paused == 1
            )
        )
        return {(int(r[0]), str(r[1]), str(r[2])) for r in result.all()}

    async def set_paused(
        self,
        version_id: int,
        config_name: str,
        split_name: str,
        *,
        paused: int,
    ) -> bool:
        """Set paused flag (0/1). Returns True if a row was updated."""
        now = int(time.time())
        res = await self.session.execute(
            update(SftStatsItem)
            .where(
                SftStatsItem.version_id == version_id,
                SftStatsItem.config_name == config_name,
                SftStatsItem.split_name == split_name,
            )
            .values(paused=paused, mtime=now)
        )
        return (res.rowcount or 0) > 0

    async def get_progress_summary(self) -> Dict[str, int]:
        """Return {item_status: count} aggregation over all rows, plus total and paused."""
        result = await self.session.execute(
            select(SftStatsItem.item_status, func.count()).group_by(SftStatsItem.item_status)
        )
        counts: Dict[str, int] = {}
        total = 0
        for status_val, cnt in result.all():
            counts[status_val] = cnt
            total += cnt
        counts["total"] = total
        paused_row = await self.session.execute(
            select(func.count()).select_from(SftStatsItem).where(SftStatsItem.paused == 1)
        )
        counts["paused"] = int(paused_row.scalar() or 0)
        return counts

    async def list_by_status(
        self,
        status: Optional[str] = None,
        repo_id: Optional[int] = None,
        page: int = 1,
        page_size: int = 50,
    ) -> List[SftStatsItem]:
        stmt = select(SftStatsItem)
        if status:
            stmt = stmt.where(SftStatsItem.item_status == status)
        if repo_id is not None:
            stmt = stmt.where(SftStatsItem.repo_id == repo_id)
        stmt = stmt.order_by(SftStatsItem.mtime.desc())
        stmt = stmt.offset((page - 1) * page_size).limit(page_size)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def count_by_status(self, status: Optional[str] = None, repo_id: Optional[int] = None) -> int:
        stmt = select(func.count()).select_from(SftStatsItem)
        if status:
            stmt = stmt.where(SftStatsItem.item_status == status)
        if repo_id is not None:
            stmt = stmt.where(SftStatsItem.repo_id == repo_id)
        result = await self.session.execute(stmt)
        return result.scalar() or 0

    async def list_progress_by_repo(
        self,
        status_filter: Optional[str] = None,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Aggregate item counts per repo. Returns (rows, total_repos)."""
        S = SftStatsItem
        base = (
            select(
                S.repo_id,
                func.max(S.namespace).label("namespace"),
                func.max(S.repo_name).label("repo_name"),
                func.count().label("total"),
                func.sum(case((S.item_status == "pending", 1), else_=0)).label("pending"),
                func.sum(case((S.item_status == "running", 1), else_=0)).label("running"),
                func.sum(case((S.item_status == "success", 1), else_=0)).label("success"),
                func.sum(case((S.item_status == "failed", 1), else_=0)).label("failed"),
                func.sum(case((S.paused == 1, 1), else_=0)).label("paused"),
            )
            .group_by(S.repo_id)
        )

        if status_filter:
            base = base.having(
                func.sum(case((S.item_status == status_filter, 1), else_=0)) > 0
            )

        count_sub = base.subquery()
        total_result = await self.session.execute(
            select(func.count()).select_from(count_sub)
        )
        total_repos = total_result.scalar() or 0

        ordered = base.order_by(
            text("running DESC, pending DESC, failed DESC, total DESC")
        )
        paginated = ordered.offset((page - 1) * page_size).limit(page_size)
        result = await self.session.execute(paginated)

        rows = [
            {
                "repo_id": int(r.repo_id),
                "namespace": r.namespace,
                "repo_name": r.repo_name,
                "total": int(r.total),
                "pending": int(r.pending),
                "running": int(r.running),
                "success": int(r.success),
                "failed": int(r.failed),
                "paused": int(r.paused),
            }
            for r in result.all()
        ]
        return rows, total_repos
