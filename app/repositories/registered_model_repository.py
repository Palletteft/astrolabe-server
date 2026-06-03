from typing import Dict, List, Optional, Sequence

from sqlalchemy import asc, desc, exists, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.experiment_run import ExperimentRun
from app.infra.db.models.model_version import ModelVersion
from app.infra.db.models.registered_model import RegisteredModel


class RegisteredModelRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    def _matching_model_version_exists(
        self,
        *,
        model_repo_id: int,
        model_name: Optional[str] = None,
        owner: Optional[str] = None,
        ais_experiment_id: Optional[str] = None,
        experiment_run_id: Optional[int] = None,
    ):
        conditions = [
            ModelVersion.registered_model_id == RegisteredModel.id,
            ModelVersion.model_repo_id == model_repo_id,
        ]
        if owner:
            conditions.append(ModelVersion.creator.startswith(owner))
        if experiment_run_id is not None:
            conditions.append(ModelVersion.experiment_run_id == experiment_run_id)
        if ais_experiment_id:
            conditions.append(ExperimentRun.ais_experiment_id == ais_experiment_id)
        if model_name:
            conditions.append(or_(
                RegisteredModel.name.contains(model_name),
                ModelVersion.model_name.contains(model_name),
            ))

        version_stmt = select(1).select_from(ModelVersion)
        if ais_experiment_id:
            version_stmt = version_stmt.join(
                ExperimentRun,
                ExperimentRun.id == ModelVersion.experiment_run_id,
            )
        return exists(version_stmt.where(*conditions))

    async def get_by_id(self, registered_model_id: int) -> Optional[RegisteredModel]:
        result = await self.session.execute(
            select(RegisteredModel).where(RegisteredModel.id == registered_model_id)
        )
        return result.scalar_one_or_none()

    async def get_by_ids(self, ids: List[int]) -> Dict[int, RegisteredModel]:
        if not ids:
            return {}
        result = await self.session.execute(
            select(RegisteredModel).where(RegisteredModel.id.in_(ids))
        )
        return {item.id: item for item in result.scalars()}

    async def create(self, registered_model: RegisteredModel) -> RegisteredModel:
        self.session.add(registered_model)
        await self.session.commit()
        await self.session.refresh(registered_model)
        return registered_model

    async def get_or_create_for_history_seed(
        self,
        *,
        ais_project_id: str,
        model_repo_id: int,
        name: str,
        source_experiment_run_id: int,
        base_model_version_id: int,
        checkpoint_step: int,
        created_by: str,
    ) -> RegisteredModel:
        stmt = select(RegisteredModel).where(
            RegisteredModel.ais_project_id == ais_project_id,
            RegisteredModel.model_repo_id == model_repo_id,
            RegisteredModel.name == name,
            RegisteredModel.source_experiment_run_id == source_experiment_run_id,
            RegisteredModel.base_model_version_id == base_model_version_id,
            RegisteredModel.checkpoint_step == checkpoint_step,
        )
        result = await self.session.execute(stmt)
        existing = result.scalar_one_or_none()
        if existing is not None:
            return existing
        return await self.create(
            RegisteredModel(
                ais_project_id=ais_project_id,
                model_repo_id=model_repo_id,
                name=name,
                source_experiment_run_id=source_experiment_run_id,
                base_model_version_id=base_model_version_id,
                checkpoint_step=checkpoint_step,
                created_by=created_by,
            )
        )

    async def get_or_create_for_output_model(
        self,
        *,
        ais_project_id: str,
        model_repo_id: int,
        name: str,
        source_experiment_run_id: int,
        base_model_version_id: int,
        checkpoint_step: int,
        created_by: str,
    ) -> RegisteredModel:
        stmt = select(RegisteredModel).where(
            RegisteredModel.ais_project_id == ais_project_id,
            RegisteredModel.model_repo_id == model_repo_id,
            RegisteredModel.name == name,
            RegisteredModel.source_experiment_run_id == source_experiment_run_id,
            RegisteredModel.base_model_version_id == base_model_version_id,
            RegisteredModel.checkpoint_step == checkpoint_step,
        )
        result = await self.session.execute(stmt)
        existing = result.scalar_one_or_none()
        if existing is not None:
            return existing
        return await self.create(
            RegisteredModel(
                ais_project_id=ais_project_id,
                model_repo_id=model_repo_id,
                name=name,
                source_experiment_run_id=source_experiment_run_id,
                base_model_version_id=base_model_version_id,
                checkpoint_step=checkpoint_step,
                created_by=created_by,
            )
        )

    async def count_by_model_repo_id(
        self,
        model_repo_id: int,
        model_name: Optional[str] = None,
        owner: Optional[str] = None,
        ais_experiment_id: Optional[str] = None,
        experiment_run_id: Optional[int] = None,
    ) -> int:
        stmt = select(func.count()).select_from(RegisteredModel).where(
            RegisteredModel.model_repo_id == model_repo_id
        )
        stmt = stmt.where(self._matching_model_version_exists(
            model_repo_id=model_repo_id,
            model_name=model_name,
            owner=owner,
            ais_experiment_id=ais_experiment_id,
            experiment_run_id=experiment_run_id,
        ))
        result = await self.session.execute(stmt)
        return result.scalar_one()

    async def list_by_model_repo_id_paginated(
        self,
        model_repo_id: int,
        page: int = 1,
        page_size: int = 10,
        sort_field: str = "created_at",
        sort_order: str = "desc",
        model_name: Optional[str] = None,
        owner: Optional[str] = None,
        ais_experiment_id: Optional[str] = None,
        experiment_run_id: Optional[int] = None,
    ) -> Sequence[RegisteredModel]:
        latest_created_at = (
            select(func.max(ModelVersion.created_at))
            .where(
                ModelVersion.registered_model_id == RegisteredModel.id,
                ModelVersion.model_repo_id == model_repo_id,
            )
            .correlate(RegisteredModel)
            .scalar_subquery()
        )
        stmt = select(RegisteredModel).where(
            RegisteredModel.model_repo_id == model_repo_id
        )
        stmt = stmt.where(self._matching_model_version_exists(
            model_repo_id=model_repo_id,
            model_name=model_name,
            owner=owner,
            ais_experiment_id=ais_experiment_id,
            experiment_run_id=experiment_run_id,
        ))

        if sort_field == "model_name":
            sort_col = RegisteredModel.name
        else:
            sort_col = latest_created_at
        order_fn = desc if sort_order == "desc" else asc

        stmt = stmt.order_by(order_fn(sort_col), desc(RegisteredModel.id))
        stmt = stmt.limit(page_size).offset((page - 1) * page_size)

        result = await self.session.execute(stmt)
        return result.scalars().all()
