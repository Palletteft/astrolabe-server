"""为历史 ModelVersion 回填 RegisteredModel 归属。"""
from __future__ import annotations

import asyncio

from sqlalchemy import select

from app.infra.db import AsyncSessionLocal
from app.infra.db.models.model_version import ModelVersion
from app.repositories.registered_model_repository import RegisteredModelRepository
from app.repositories.model_version_repository import ModelVersionRepository


async def main() -> None:
    updated_model_versions = 0

    async with AsyncSessionLocal() as session:
        rm_repo = RegisteredModelRepository(session)
        mv_repo = ModelVersionRepository(session)

        result = await session.execute(
            select(ModelVersion)
            .where(ModelVersion.registered_model_id == 0)
            .order_by(ModelVersion.id.asc())
        )
        versions = result.scalars().all()

        for version in versions:
            registered_model = await rm_repo.get_or_create_for_history_seed(
                ais_project_id=version.ais_project_id,
                model_repo_id=version.model_repo_id,
                name=version.model_name,
                source_experiment_run_id=version.experiment_run_id or 0,
                base_model_version_id=version.base_model_version_id or 0,
                checkpoint_step=version.checkpoint_step or 0,
                created_by=version.creator,
            )
            if version.registered_model_id != registered_model.id:
                await mv_repo.update_by_id(version.id, {"registered_model_id": registered_model.id})
                updated_model_versions += 1

        remain_result = await session.execute(
            select(ModelVersion).where(ModelVersion.registered_model_id == 0)
        )
        remaining = len(remain_result.scalars().all())

    print(
        f"model_versions_updated={updated_model_versions} "
        f"remaining_unassigned={remaining}"
    )

    if remaining:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
