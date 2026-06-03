#!/usr/bin/env python3
"""
删除 namespace=mug 下「同一 repo + branch」的重复版本行，仅保留 id 最大的一条（与
DatasetVersionTbRepository.get_latest_versions_for_repo_ids 的 MAX(id) 语义一致）。

会依次处理：
  - compass_dq_eval_tasks（dataset_version_id 指向待删版本）
  - compass_admin_ais_version_commit_mapping（对应 repo_id + version_seq）
  - dataset_versions_tb

最后对 latest_version_id 曾指向已删版本的 dataset_repos 行，按当前 repo 下 MAX(id) 的版本
重算列表页缓存字段（sync_repo_cache_from_version）。

用法（务必先 dry-run）::

    cd astrolabe-server
    uv run python scripts/delete_mug_duplicate_dataset_versions.py --dry-run
    uv run python scripts/delete_mug_duplicate_dataset_versions.py
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from sqlalchemy import and_, delete, func, select, tuple_

_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from app.infra.db.database import AsyncSessionLocal
from app.infra.db.models.compass_admin_ais_version_commit_mapping import (
    DsAisVersionCommitMapping,
)
from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.infra.db.models.dq_eval_task import DqEvalTask
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.dataset_portal_service import sync_repo_cache_from_version


async def _select_mug_repo_ids(session):
    r = await session.execute(select(DatasetRepo.id).where(DatasetRepo.namespace == "mug"))
    return [row[0] for row in r.fetchall()]


async def _versions_to_delete(session, mug_repo_ids: list[int]) -> list[DatasetVersionTb]:
    if not mug_repo_ids:
        return []
    subq = (
        select(
            DatasetVersionTb.repo_id.label("rid"),
            DatasetVersionTb.branch.label("br"),
            func.max(DatasetVersionTb.id).label("max_id"),
        )
        .where(DatasetVersionTb.repo_id.in_(mug_repo_ids))
        .group_by(DatasetVersionTb.repo_id, DatasetVersionTb.branch)
    ).subquery()

    stmt = (
        select(DatasetVersionTb)
        .join(
            subq,
            and_(
                DatasetVersionTb.repo_id == subq.c.rid,
                DatasetVersionTb.branch == subq.c.br,
            ),
        )
        .where(DatasetVersionTb.id != subq.c.max_id)
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def _latest_version_by_max_id(session, repo_id: int) -> DatasetVersionTb | None:
    r = await session.execute(
        select(DatasetVersionTb)
        .where(DatasetVersionTb.repo_id == repo_id)
        .order_by(DatasetVersionTb.id.desc())
        .limit(1)
    )
    return r.scalar_one_or_none()


async def main(*, dry_run: bool) -> None:
    async with AsyncSessionLocal() as session:
        mug_repo_ids = await _select_mug_repo_ids(session)
        to_delete = await _versions_to_delete(session, mug_repo_ids)
        delete_ids = [v.id for v in to_delete]
        pairs = [(v.repo_id, v.version_seq) for v in to_delete]

        print(f"mug repos: {len(mug_repo_ids)}")
        print(f"versions to delete (non-latest per repo_id+branch): {len(delete_ids)}")
        for v in to_delete[:50]:
            print(
                f"  id={v.id} repo_id={v.repo_id} branch={v.branch!r} "
                f"version_seq={v.version_seq!r} created_at={v.created_at}"
            )
        if len(to_delete) > 50:
            print(f"  ... and {len(to_delete) - 50} more")

        if dry_run or not delete_ids:
            return

        repos_before = await session.execute(
            select(DatasetRepo.id, DatasetRepo.latest_version_id).where(
                DatasetRepo.namespace == "mug",
                DatasetRepo.latest_version_id.in_(delete_ids),
            )
        )
        repos_to_resync = {row[0] for row in repos_before.fetchall()}

        await session.execute(
            delete(DqEvalTask).where(DqEvalTask.dataset_version_id.in_(delete_ids))
        )
        if pairs:
            await session.execute(
                delete(DsAisVersionCommitMapping).where(
                    tuple_(DsAisVersionCommitMapping.repo_id, DsAisVersionCommitMapping.version_seq).in_(
                        pairs
                    )
                )
            )
        await session.execute(delete(DatasetVersionTb).where(DatasetVersionTb.id.in_(delete_ids)))
        await session.commit()
        print(f"Deleted {len(delete_ids)} dataset_versions_tb rows.")

    for repo_id in sorted(repos_to_resync):
        async with AsyncSessionLocal() as session:
            ver = await _latest_version_by_max_id(session, repo_id)
            if ver is None:
                print(f"repo_id={repo_id}: no versions left; clear latest_* manually if needed")
                continue
            await sync_repo_cache_from_version(session, repo_id, ver)
            print(f"repo_id={repo_id}: synced cache from version id={ver.id} seq={ver.version_seq!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Delete duplicate mug dataset versions (keep max id per branch)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only list rows that would be deleted",
    )
    args = parser.parse_args()
    asyncio.run(main(dry_run=args.dry_run))
