"""模型版本业务逻辑"""
import json
import logging
from collections import defaultdict
from typing import Dict, List, Optional

from sqlalchemy import select as sa_select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.evaluate_task import EvaluateTask
from app.infra.db.models.experiment import Experiment
from app.infra.db.models.experiment_run import ExperimentRun, experiment_run_ts_for_api
from app.infra.db.models.framework import Framework
from app.infra.db.models.model_version import MODEL_VERSION_INFERENCE_IDLE, ModelVersion
from app.repositories.experiment_repository import ExperimentRepository
from app.repositories.experiment_run_repository import ExperimentRunRepository
from app.repositories.framework_repository import FrameworkRepository
from app.repositories.model_version_repository import ModelVersionRepository
from app.repositories.registered_model_repository import RegisteredModelRepository
from app.schemas.model_version import (
    LineageNode,
    ModelDatasetInfo,
    ModelLineage,
    ModelVersionDetail,
    ModelVersionDetailResponse,
    ModelVersionFormatItem,
    RegisteredModelListData,
    RegisteredModelListItem,
    RegisteredModelListResponse,
)

logger = logging.getLogger(__name__)


class ModelVersionService:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_model_versions(
        self,
        model_repo_id: int,
        page: int = 1,
        size: int = 10,
        sort_field: str = "created_at",
        sort_order: str = "desc",
        model_name: Optional[str] = None,
        owner: Optional[str] = None,
        entry_point: Optional[str] = None,
        ais_experiment_id: Optional[str] = None,
        experiment_run_id: Optional[int] = None,
    ) -> RegisteredModelListResponse:
        mv_repo = ModelVersionRepository(self.session)
        rm_repo = RegisteredModelRepository(self.session)
        fw_repo = FrameworkRepository(self.session)

        total = await rm_repo.count_by_model_repo_id(
            model_repo_id,
            model_name,
            owner,
            ais_experiment_id,
            experiment_run_id,
        )
        registered_models = await rm_repo.list_by_model_repo_id_paginated(
            model_repo_id=model_repo_id,
            page=page,
            page_size=size,
            sort_field=sort_field,
            sort_order=sort_order,
            model_name=model_name,
            owner=owner,
            ais_experiment_id=ais_experiment_id,
            experiment_run_id=experiment_run_id,
        )

        if not registered_models:
            return RegisteredModelListResponse(
                data=RegisteredModelListData(total=total, list=[])
            )

        registered_model_ids = [item.id for item in registered_models]
        versions = await mv_repo.list_by_registered_model_ids(registered_model_ids)
        versions_by_registered_model_id: Dict[int, List[ModelVersion]] = defaultdict(list)
        for version in versions:
            versions_by_registered_model_id[version.registered_model_id].append(version)

        primary_versions: Dict[int, ModelVersion] = {
            rm.id: self._pick_primary_version(versions_by_registered_model_id.get(rm.id, []))
            for rm in registered_models
            if versions_by_registered_model_id.get(rm.id)
        }

        if not primary_versions:
            return RegisteredModelListResponse(
                data=RegisteredModelListData(total=0, list=[])
            )

        run_ids = list({v.experiment_run_id for v in primary_versions.values() if v.experiment_run_id})
        runs_result = await self.session.execute(
            sa_select(ExperimentRun).where(ExperimentRun.id.in_(run_ids))
        )
        run_map = {r.id: r for r in runs_result.scalars()}

        exp_ids = list({r.experiment_id for r in run_map.values()})
        exp_map = {}
        if exp_ids:
            exps_result = await self.session.execute(
                sa_select(Experiment).where(Experiment.id.in_(exp_ids))
            )
            exp_map = {e.id: e for e in exps_result.scalars()}

        fw_ids = list({r.entrypoint_id for r in run_map.values() if r.entrypoint_id})
        fw_map = await fw_repo.get_by_ids(fw_ids) if fw_ids else {}

        base_ids = list({v.base_model_version_id for v in primary_versions.values() if v.base_model_version_id})
        base_map = await mv_repo.get_by_ids(base_ids) if base_ids else {}

        mv_ids = [version.id for version in versions]
        completed_mv_ids = set()
        if mv_ids:
            eval_result = await self.session.execute(
                sa_select(EvaluateTask.model_version_id)
                .where(
                    EvaluateTask.model_version_id.in_(mv_ids),
                    EvaluateTask.task_status == "Completed",
                )
                .group_by(EvaluateTask.model_version_id)
            )
            completed_mv_ids = {row[0] for row in eval_result}

        items: List[RegisteredModelListItem] = []
        for registered_model in registered_models:
            group_versions = versions_by_registered_model_id.get(registered_model.id, [])
            primary = primary_versions.get(registered_model.id)
            if not group_versions or primary is None:
                continue

            run = run_map.get(primary.experiment_run_id)
            exp = exp_map.get(run.experiment_id) if run else None
            fw = fw_map.get(run.entrypoint_id) if run else None
            entry_point_name = self._format_entry_point(fw)

            if entry_point and entry_point_name != entry_point:
                total -= 1
                continue

            dataset = self._parse_first_dataset(run.dataset_list if run else None)
            base_mv = base_map.get(primary.base_model_version_id) if primary.base_model_version_id else None

            items.append(RegisteredModelListItem(
                registered_model_id=registered_model.id,
                registered_model_name=registered_model.name,
                primary_version_id=primary.id,
                primary_model_name=primary.model_name,
                checkpoint_step=registered_model.checkpoint_step or 0,
                experiment_name=exp.experiment_name if exp else None,
                experiment_run_id=primary.experiment_run_id or None,
                experiment_run_name=run.experiment_run_name if run else None,
                entry_point=entry_point_name,
                framework_id=fw.id if fw else None,
                framework_version=fw.version if fw else None,
                owner=primary.creator,
                dataset=dataset,
                benchmarks=[],
                created_at=primary.created_at,
                base_model_version_id=primary.base_model_version_id,
                base_model_name=base_mv.model_name if base_mv else None,
                base_model_repo_id=base_mv.model_repo_id if base_mv else None,
                model_ip=primary.model_ip or None,
                inference_status=(
                    None
                    if primary.inference_status == MODEL_VERSION_INFERENCE_IDLE
                    else primary.inference_status
                ),
                ais_inference_exp_run_id=primary.ais_inference_exp_run_id or None,
                formats=[
                    ModelVersionFormatItem(
                        id=version.id,
                        model_name=version.model_name,
                        model_format=version.model_format or "huggingface",
                        checkpoint_step=version.checkpoint_step or 0,
                        ais_project_id=version.ais_project_id or None,
                        ais_model_id=version.ais_model_id or None,
                        ais_model_version=version.ais_model_version or None,
                        created_at=version.created_at,
                        has_completed_eval=version.id in completed_mv_ids,
                    )
                    for version in group_versions
                ],
            ))

        return RegisteredModelListResponse(
            data=RegisteredModelListData(total=total, list=items)
        )

    async def get_model_version_detail(
        self,
        model_repo_id: int,
        model_version_id: int,
    ) -> ModelVersionDetailResponse:
        mv_repo = ModelVersionRepository(self.session)
        run_repo = ExperimentRunRepository(self.session)
        fw_repo = FrameworkRepository(self.session)
        rm_repo = RegisteredModelRepository(self.session)

        # Step 1: 获取模型版本
        version = await mv_repo.get_by_id(model_version_id)
        if version is None or version.model_repo_id != model_repo_id:
            return ModelVersionDetailResponse(
                code=404, message="模型版本不存在或不属于该仓库", data=None
            )

        # Step 2: 获取关联的 ExperimentRun 和 Experiment
        run = await run_repo.get_by_id(version.experiment_run_id) if version.experiment_run_id else None
        exp = None
        fw = None
        if run:
            exp_repo = ExperimentRepository(self.session)
            exp = await exp_repo.get_by_id(run.experiment_id)
            if run.entrypoint_id:
                fw = (await fw_repo.get_by_ids([run.entrypoint_id])).get(run.entrypoint_id)

        # Step 3: 获取 base model 信息
        base_model_name = None
        if version.base_model_version_id:
            base_mv = await mv_repo.get_by_id(version.base_model_version_id)
            if base_mv:
                base_model_name = base_mv.model_name

        # Step 4: 构建血缘图
        lineage = await self._build_lineage(mv_repo, version)

        dataset = self._parse_first_dataset(run.dataset_list if run else None)
        registered_model = (
            await rm_repo.get_by_id(version.registered_model_id)
            if version.registered_model_id
            else None
        )

        detail = ModelVersionDetail(
            id=version.id,
            model_name=version.model_name,
            registered_model_id=registered_model.id if registered_model else None,
            registered_model_name=registered_model.name if registered_model else None,
            model_version=version.model_version or None,
            checkpoint_step=version.checkpoint_step if version.checkpoint_step else None,
            model_path=version.model_path or None,
            model_format=version.model_format or "huggingface",
            experiment_name=exp.experiment_name if exp else None,
            experiment_run_id=run.id if run else None,
            experiment_run_name=run.experiment_run_name if run else None,
            entry_point=self._format_entry_point(fw),
            framework_id=fw.id if fw else None,
            framework_version=fw.version if fw else None,
            owner=version.creator,
            base_model_name=base_model_name,
            base_model_version_id=version.base_model_version_id or None,
            dataset=dataset.repo_name if dataset else None,
            created_at=version.created_at,
            started_at=experiment_run_ts_for_api(run.started_at) if run else None,
            completed_at=experiment_run_ts_for_api(run.completed_at) if run else None,
            model_ip=version.model_ip or None,
            inference_status=(
                None
                if version.inference_status == MODEL_VERSION_INFERENCE_IDLE
                else version.inference_status
            ),
            ais_inference_exp_run_id=version.ais_inference_exp_run_id or None,
            ais_project_id=version.ais_project_id or None,
            ais_model_id=version.ais_model_id or None,
            ais_model_version=version.ais_model_version or None,
            model_lineage=lineage,
            evaluation_results=[],
            model_cfg=version.model_cfg,
        )

        return ModelVersionDetailResponse(data=detail)

    # ─── 内部辅助 ─────────────────────────────────────────────────────────────

    @staticmethod
    def _format_entry_point(fw: Optional[Framework]) -> Optional[str]:
        if fw is None:
            return None
        return "/".join(p for p in [fw.framework_name, fw.type] if p)

    @staticmethod
    def _parse_first_dataset(raw: Optional[str]) -> Optional[ModelDatasetInfo]:
        """解析 dataset_list，取第一个数据集的完整信息"""
        if not raw:
            return None
        try:
            items = json.loads(raw)
            if isinstance(items, list) and items:
                first = items[0]
                if isinstance(first, dict):
                    repo_name = first.get("repo_name") or first.get("dataset_id")
                    configs = first.get("configs")
                    return ModelDatasetInfo(
                        repo_name=repo_name,
                        version=first.get("version"),
                        configs=configs if isinstance(configs, list) else None,
                    )
        except Exception:
            logger.warning("Failed to parse dataset_list: %s", raw)
        return None

    @staticmethod
    def _pick_primary_version(versions: List[ModelVersion]) -> Optional[ModelVersion]:
        if not versions:
            return None

        def sort_key(version: ModelVersion):
            checkpoint_rank = 0 if version.checkpoint_step == 0 else 1
            format_rank = 0 if (version.model_format or "huggingface") == "huggingface" else 1
            return (
                checkpoint_rank,
                format_rank,
                -int(version.created_at.timestamp()),
                -version.id,
            )

        return sorted(versions, key=sort_key)[0]

    async def _build_lineage(
        self,
        mv_repo: ModelVersionRepository,
        current: ModelVersion,
    ) -> ModelLineage:
        """构建血缘图：upstream（base model）+ current + downstream"""
        upstream: List[LineageNode] = []
        downstream_nodes: List[LineageNode] = []
        run_repo = ExperimentRunRepository(self.session)

        # Upstream: base model
        if current.base_model_version_id:
            base_mv = await mv_repo.get_by_id(current.base_model_version_id)
            if base_mv:
                run = await run_repo.get_by_id(current.experiment_run_id) if current.experiment_run_id else None
                dataset = self._parse_first_dataset(run.dataset_list if run else None)

                upstream.append(LineageNode(
                    id=base_mv.id,
                    model_name=base_mv.model_name,
                    type="base",
                    dataset=dataset.repo_name if dataset else None,
                    experiment_run_id=run.id if run else None,
                    experiment_run_name=run.experiment_run_name if run else None,
                ))

        # Current
        current_node = LineageNode(
            id=current.id,
            model_name=current.model_name,
            type="current",
            version=current.model_version,
        )

        # Downstream: 以当前模型版本为 base 的模型
        downstream_mvs = await mv_repo.list_downstream(current.id)
        for dm in downstream_mvs:
            dm_run = await run_repo.get_by_id(dm.experiment_run_id) if dm.experiment_run_id else None
            dm_dataset = self._parse_first_dataset(dm_run.dataset_list if dm_run else None)

            downstream_nodes.append(LineageNode(
                id=dm.id,
                model_name=dm.model_name,
                type="downstream",
                dataset=dm_dataset.repo_name if dm_dataset else None,
                experiment_run_id=dm_run.id if dm_run else None,
                experiment_run_name=dm_run.experiment_run_name if dm_run else None,
            ))

        return ModelLineage(
            upstream=upstream,
            current=current_node,
            downstream=downstream_nodes,
        )
