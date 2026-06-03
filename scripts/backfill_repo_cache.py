#!/usr/bin/env python3
"""
One-time backfill: populate denormalized cache columns on dataset_repos
from each repo's latest version in dataset_versions_tb.

Run when ``dataset_repos`` already has cache columns (see ``scripts/migration/dataset_repos.sql``)::

    uv run python scripts/backfill_repo_cache.py
    uv run python scripts/backfill_repo_cache.py --batch-size 100 --dry-run
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from sqlalchemy import select

from app.infra.db.database import AsyncSessionLocal
from app.infra.db.models.dataset_repo import DatasetRepo
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.dataset_portal_service import sync_repo_cache_from_version


async def main(batch_size: int = 200, dry_run: bool = False) -> None:
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(DatasetRepo.id).order_by(DatasetRepo.id)
        )
        all_ids = [r[0] for r in result.fetchall()]

    print(f"Total repos: {len(all_ids)}")
    updated = 0
    skipped = 0

    for i in range(0, len(all_ids), batch_size):
        chunk = all_ids[i : i + batch_size]
        async with AsyncSessionLocal() as session:
            ver_repo = DatasetVersionTbRepository(session)
            latest_map = await ver_repo.get_latest_versions_for_repo_ids(chunk)

            for repo_id in chunk:
                version = latest_map.get(repo_id)
                if version is None:
                    skipped += 1
                    continue
                if dry_run:
                    print(f"  [DRY-RUN] would sync repo {repo_id} ← version {version.id}")
                    updated += 1
                    continue
                await sync_repo_cache_from_version(session, repo_id, version)
                updated += 1

        done = min(i + batch_size, len(all_ids))
        print(f"  {done}/{len(all_ids)} processed, {updated} updated, {skipped} skipped (no version)")

    print(f"\nDone. Updated: {updated}, Skipped (no version): {skipped}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill dataset_repos cache columns")
    parser.add_argument("--batch-size", type=int, default=200, help="Repos per DB batch")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without writing")
    args = parser.parse_args()
    asyncio.run(main(batch_size=args.batch_size, dry_run=args.dry_run))
