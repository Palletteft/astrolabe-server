from datetime import datetime
from typing import Dict, List, Optional, Sequence

from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only
from app.infra.db.models.dataset_version_tb import DatasetVersionTb


class DatasetVersionTbRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def _latest_version_id_where(self, *criteria) -> Optional[int]:
        """只查主键 id + 排序，避免 ``ORDER BY`` 携带 JSON/TEXT 大字段触发 MySQL sort buffer 溢出。"""
        result = await self.session.execute(
            select(DatasetVersionTb.id)
            .where(*criteria)
            .order_by(DatasetVersionTb.created_at.desc(), DatasetVersionTb.id.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_by_id(self, version_id: int) -> Optional[DatasetVersionTb]:
        """根据主键ID获取版本"""
        result = await self.session.execute(
            select(DatasetVersionTb).where(DatasetVersionTb.id == version_id)
        )
        return result.scalar_one_or_none()

    async def get_by_repo_version_seq(
        self, repo_id: int, version_seq: str
    ) -> Optional[DatasetVersionTb]:
        """根据repo_id + version_seq获取版本"""
        result = await self.session.execute(
            select(DatasetVersionTb).where(
                DatasetVersionTb.repo_id == repo_id,
                DatasetVersionTb.version_seq == version_seq,
            )
        )
        return result.scalar_one_or_none()

    async def list_all_paginated_by_id(
        self, after_id: int = 0, limit: int = 200
    ) -> Sequence[DatasetVersionTb]:
        """按主键 id 分页查询所有版本（用于全表遍历，如 backfill schema_format）。"""
        result = await self.session.execute(
            select(DatasetVersionTb)
            .where(DatasetVersionTb.id > after_id)
            .order_by(DatasetVersionTb.id.asc())
            .limit(limit)
        )
        return result.scalars().all()

    async def list_versions_with_metadata_since_updated(
        self, after_id: int, since: datetime, limit: int = 200
    ) -> Sequence[DatasetVersionTb]:
        """按 id 分页：含 metadata_json、且版本行 updated_at 在 since 之后（用于恢复卡死的 encode running）。"""
        result = await self.session.execute(
            select(DatasetVersionTb)
            .where(
                DatasetVersionTb.id > after_id,
                DatasetVersionTb.metadata_json.isnot(None),
                DatasetVersionTb.updated_at >= since,
            )
            .order_by(DatasetVersionTb.id.asc())
            .limit(limit)
        )
        return result.scalars().all()

    async def list_by_repo_id(
        self, repo_id: int, limit: int = 100, offset: int = 0
    ) -> Sequence[DatasetVersionTb]:
        """按仓库ID分页查询版本（同秒多版本时按 id 降序，顺序稳定）。"""
        result = await self.session.execute(
            select(DatasetVersionTb)
            .where(DatasetVersionTb.repo_id == repo_id)
            .order_by(DatasetVersionTb.created_at.desc(), DatasetVersionTb.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def get_latest_by_repo_id(
        self, repo_id: int
    ) -> Optional[DatasetVersionTb]:
        """获取指定仓库的最新版本（created_at 降序，同秒则 id 更大者更新）。"""
        vid = await self._latest_version_id_where(DatasetVersionTb.repo_id == repo_id)
        if vid is None:
            return None
        return await self.get_by_id(vid)

    async def get_latest_versions_for_repo_ids(
        self, repo_ids: List[int]
    ) -> Dict[int, DatasetVersionTb]:
        """批量获取多个仓库各自的最新版本（1 次查询），返回 repo_id -> 最新版本。
        使用 MAX(id) 而非 MAX(created_at) 作为「最新」判定，避免同一 created_at 的非确定性。"""
        if not repo_ids:
            return {}
        subq = (
            select(
                DatasetVersionTb.repo_id,
                func.max(DatasetVersionTb.id).label("max_id"),
            )
            .where(DatasetVersionTb.repo_id.in_(repo_ids))
            .group_by(DatasetVersionTb.repo_id)
        ).subquery()
        stmt = select(DatasetVersionTb).join(
            subq,
            DatasetVersionTb.id == subq.c.max_id,
        )
        result = await self.session.execute(stmt)
        rows = result.scalars().all()
        return {int(v.repo_id): v for v in rows}

    async def list_versions_for_repo_ids_bounded(
        self,
        repo_ids: List[int],
        limit_per_repo: int = 50,
        max_total: int = 1500,
        *,
        light_columns: bool = False,
    ) -> Dict[int, List[DatasetVersionTb]]:
        """批量获取多个仓库的版本列表（每 repo 最多 limit_per_repo 条，总行数不超过 max_total），
        用于列表页 version_seqs，避免 N 次 list_by_repo_id。返回 repo_id -> [versions]（已按 created_at desc）。
        light_columns=True 时仅查询 version_seqs 所需列（不含 all_configs/metadata），加快列表页请求。"""
        if not repo_ids:
            return {}
        stmt = (
            select(DatasetVersionTb)
            .where(DatasetVersionTb.repo_id.in_(repo_ids))
            .order_by(
                DatasetVersionTb.repo_id,
                DatasetVersionTb.created_at.desc(),
                DatasetVersionTb.id.desc(),
            )
            .limit(max_total)
        )
        if light_columns:
            stmt = stmt.options(
                load_only(
                    DatasetVersionTb.repo_id,
                    DatasetVersionTb.version_seq,
                    DatasetVersionTb.created_by,
                    DatasetVersionTb.created_at,
                    DatasetVersionTb.client_version,
                )
            )
        result = await self.session.execute(stmt)
        rows = result.scalars().all()
        by_repo: Dict[int, List[DatasetVersionTb]] = {rid: [] for rid in repo_ids}
        for v in rows:
            rid = int(v.repo_id)
            if rid in by_repo and len(by_repo[rid]) < limit_per_repo:
                by_repo[rid].append(v)
        return by_repo

    async def get_by_repo_id_and_current_config(
        self, repo_id: int, current_config: str
    ) -> Optional[DatasetVersionTb]:
        """根据 repo_id + current_config 获取版本；同秒多条时取 id 最大。"""
        vid = await self._latest_version_id_where(
            DatasetVersionTb.repo_id == repo_id,
            DatasetVersionTb.current_config == current_config,
        )
        if vid is None:
            return None
        return await self.get_by_id(vid)

    async def get_latest_by_branch(
        self, repo_id: int, branch: str
    ) -> Optional[DatasetVersionTb]:
        """获取指定分支的最新版本。

        须带 ``id`` 次序：MySQL ``created_at`` 常为秒级精度，连续上传可能在同一秒落库；
        仅 ``ORDER BY created_at DESC`` 时「最新一行」不确定，会误把旧版本当合并基准，
        导致 ``complete_upload`` 中「与上一版本 all_configs 相同」判重失效，产生重复版本（内容/commit 相同）。
        """
        vid = await self._latest_version_id_where(
            DatasetVersionTb.repo_id == repo_id,
            DatasetVersionTb.branch == branch,
        )
        if vid is None:
            return None
        return await self.get_by_id(vid)

    async def create(self, version: DatasetVersionTb) -> DatasetVersionTb:
        """创建版本"""
        self.session.add(version)
        await self.session.commit()
        await self.session.refresh(version)
        return version

    async def update_by_id(
        self, version_id: int, update_data: dict
    ) -> Optional[DatasetVersionTb]:
        """按主键ID更新版本"""
        version = await self.get_by_id(version_id)
        if version is None:
            return None

        for key, value in update_data.items():
            if hasattr(version, key):
                setattr(version, key, value)

        self.session.add(version)
        await self.session.commit()
        await self.session.refresh(version)
        return version

    async def merge_json_key(
        self, version_id: int, field: str, key: str, value: object,
    ) -> bool:
        """Atomically merge a single key into a JSON column using SELECT … FOR UPDATE.

        Multiple concurrent callers targeting the same (version_id, field) are
        serialised at the DB row-lock level, preventing read-modify-write races
        that caused analysis results to be silently overwritten.

        Returns True on success, False if the version row does not exist.
        """
        from sqlalchemy import text as sa_text

        row = (
            await self.session.execute(
                select(DatasetVersionTb)
                .where(DatasetVersionTb.id == version_id)
                .with_for_update()
            )
        ).scalar_one_or_none()
        if row is None:
            return False

        existing = getattr(row, field, None)
        merged: dict = dict(existing) if isinstance(existing, dict) else {}
        merged[key] = value
        setattr(row, field, merged)

        self.session.add(row)
        await self.session.commit()
        return True
