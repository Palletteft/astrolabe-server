#!/usr/bin/env python3
"""
One-time backfill: re-compute modalities for all dataset versions using the
fixed infer_modality (column-name fallback), then sync repo cache.

Bug: _collect_modalities_from_configs only checked column type descriptors
(_type/type/dtype) but not column names.  Columns like "image" with
dtype="string" (storing paths/URLs) were misclassified as text.

Usage::

    uv run python scripts/backfill_modalities.py
    uv run python scripts/backfill_modalities.py --dry-run
    uv run python scripts/backfill_modalities.py --batch-size 100
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from sqlalchemy import select, update

from app.infra.db.database import AsyncSessionLocal
from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.metadata_auto_parse import infer_modality
from app.services.dataset.dataset_portal_service import sync_repo_cache_from_version
from app.utils.json_utils import get_configs_list_from_all_configs


async def backfill_versions(batch_size: int, dry_run: bool) -> set[int]:
    """Re-compute modalities for every version; return repo_ids that changed."""
    affected_repo_ids: set[int] = set()

    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(DatasetVersionTb.id).order_by(DatasetVersionTb.id)
        )
        all_ids = [r[0] for r in result.fetchall()]

    total = len(all_ids)
    print(f"Total versions to scan: {total}")
    updated = 0
    skipped = 0

    for i in range(0, total, batch_size):
        chunk_ids = all_ids[i : i + batch_size]
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(DatasetVersionTb).where(DatasetVersionTb.id.in_(chunk_ids))
            )
            versions = result.scalars().all()

            for ver in versions:
                all_configs = get_configs_list_from_all_configs(ver.all_configs)
                if not all_configs:
                    skipped += 1
                    continue

                new_modalities = infer_modality(all_configs)

                meta = ver.metadata_json if isinstance(ver.metadata_json, dict) else {}
                old_modalities = meta.get("modalities") or []
                if not isinstance(old_modalities, list):
                    old_modalities = [old_modalities] if old_modalities else []

                if set(new_modalities) == set(old_modalities):
                    skipped += 1
                    continue

                merged = list(dict.fromkeys(old_modalities + new_modalities))
                order = ["text", "image", "audio", "video", "tabular", "timeseries", "3d", "geospatial"]
                merged.sort(key=lambda m: order.index(m) if m in order else len(order))

                if dry_run:
                    print(
                        f"  [DRY-RUN] version {ver.id} (repo {ver.repo_id}): "
                        f"{old_modalities} -> {merged}"
                    )
                else:
                    new_meta = dict(meta)
                    new_meta["modalities"] = merged
                    await session.execute(
                        update(DatasetVersionTb)
                        .where(DatasetVersionTb.id == ver.id)
                        .values(metadata_json=new_meta)
                    )

                affected_repo_ids.add(ver.repo_id)
                updated += 1

            if not dry_run:
                await session.commit()

        done = min(i + batch_size, total)
        print(f"  {done}/{total} scanned, {updated} updated, {skipped} unchanged")

    print(f"\nVersions done. Updated: {updated}, Unchanged: {skipped}")
    return affected_repo_ids


async def backfill_repos(affected_repo_ids: set[int], batch_size: int, dry_run: bool) -> None:
    """Re-sync cached_modalities on dataset_repos for affected repos."""
    if not affected_repo_ids:
        print("\nNo repos need cache update.")
        return

    repo_ids = sorted(affected_repo_ids)
    print(f"\nRe-syncing repo cache for {len(repo_ids)} repos...")
    synced = 0

    for i in range(0, len(repo_ids), batch_size):
        chunk = repo_ids[i : i + batch_size]
        async with AsyncSessionLocal() as session:
            ver_repo = DatasetVersionTbRepository(session)
            latest_map = await ver_repo.get_latest_versions_for_repo_ids(chunk)

            for repo_id in chunk:
                version = latest_map.get(repo_id)
                if version is None:
                    continue
                if dry_run:
                    meta = version.metadata_json if isinstance(version.metadata_json, dict) else {}
                    print(
                        f"  [DRY-RUN] repo {repo_id}: "
                        f"cached_modalities <- {meta.get('modalities')}"
                    )
                else:
                    await sync_repo_cache_from_version(session, repo_id, version)
                synced += 1

        done = min(i + batch_size, len(repo_ids))
        print(f"  {done}/{len(repo_ids)} repos synced")

    print(f"Repos done. Synced: {synced}")


async def main(batch_size: int = 200, dry_run: bool = False) -> None:
    if dry_run:
        print("=== DRY RUN MODE (no DB writes) ===\n")

    affected = await backfill_versions(batch_size, dry_run)
    await backfill_repos(affected, batch_size, dry_run)
    print("\nAll done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Backfill modalities: re-infer from all_configs with column-name fallback"
    )
    parser.add_argument("--batch-size", type=int, default=200, help="Records per DB batch")
    parser.add_argument("--dry-run", action="store_true", help="Print changes without writing")
    args = parser.parse_args()
    asyncio.run(main(batch_size=args.batch_size, dry_run=args.dry_run))
