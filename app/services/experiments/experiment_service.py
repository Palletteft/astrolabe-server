"""实验列表业务逻辑"""
import json as json_mod
import logging
from typing import List, Optional

from sqlalchemy import asc, case, desc, func, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.experiment_run import (
    EXPERIMENT_RUN_TS_SENTINEL,
    ExperimentRun,
    ExperimentRunStatus,
    experiment_run_queue_state,
    experiment_run_status_for_api,
    experiment_run_ts_for_api,
)
from app.infra.db.models.framework import Framework
from app.repositories.framework_repository import FrameworkRepository
from app.repositories.experiment_run_repository import ExperimentRunRepository
from app.schemas.experiment import (
    ExperimentBaseModelItem,
    DatasetInfo,
    ExperimentItem,
    ExperimentListData,
    ExperimentListResponse,
    ExperimentOutputModelItem,
    ExperimentRunFullDetail,
    ExperimentRunFullDetailResponse,
)

logger = logging.getLogger(__name__)


class ExperimentService:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_experiments(
        self,
        owner: Optional[str],
        page: int,
        page_size: int,
        sort_by: str,
        sort_order: str,
        ais_experiment_id: Optional[str] = None,
        ais_project_id: Optional[str] = None,
        dataset_repo_id: Optional[int] = None,
        dataset_version: Optional[str] = None,
        input_model_version_id: Optional[int] = None,
        status: Optional[int] = None,
        experiment_run_name: Optional[str] = None,
        framework: Optional[int] = None,
    ) -> ExperimentListResponse:
        fw_repo = FrameworkRepository(self.session)

        # ── Step 1: 从 compass_experiment_runs 表分页查询 ──────────────────
        base_stmt = select(ExperimentRun)
        count_stmt = select(func.count()).select_from(ExperimentRun)
        if owner:
            base_stmt = base_stmt.where(ExperimentRun.creator == owner)
            count_stmt = count_stmt.where(ExperimentRun.creator == owner)
        if ais_experiment_id:
            base_stmt = base_stmt.where(ExperimentRun.ais_experiment_id == ais_experiment_id)
            count_stmt = count_stmt.where(ExperimentRun.ais_experiment_id == ais_experiment_id)
        if ais_project_id:
            base_stmt = base_stmt.where(ExperimentRun.ais_project_id == ais_project_id)
            count_stmt = count_stmt.where(ExperimentRun.ais_project_id == ais_project_id)
        if dataset_repo_id is not None:
            match_obj: dict = {"repo_id": dataset_repo_id}
            if dataset_version:
                match_obj["version"] = dataset_version
            ds_json = json_mod.dumps(match_obj)
            ds_filter = text(
                "dataset_list IS NOT NULL AND JSON_VALID(dataset_list) AND JSON_CONTAINS(dataset_list, :ds_json)"
            ).bindparams(ds_json=ds_json)
            base_stmt = base_stmt.where(ds_filter)
            count_stmt = count_stmt.where(ds_filter)
        if input_model_version_id is not None:
            model_json = json_mod.dumps({"id": input_model_version_id})
            model_filter = text(
                "base_model_snapshot IS NOT NULL AND JSON_VALID(base_model_snapshot) "
                "AND JSON_CONTAINS(base_model_snapshot, :model_json)"
            ).bindparams(model_json=model_json)
            base_stmt = base_stmt.where(model_filter)
            count_stmt = count_stmt.where(model_filter)
        if status is not None:
            if int(status) == int(ExperimentRunStatus.WAITING):
                waiting_statuses = [
                    int(ExperimentRunStatus.QUEUED),
                    int(ExperimentRunStatus.DISPATCHING),
                    int(ExperimentRunStatus.WAITING),
                ]
                base_stmt = base_stmt.where(ExperimentRun.experiment_run_status.in_(waiting_statuses))
                count_stmt = count_stmt.where(ExperimentRun.experiment_run_status.in_(waiting_statuses))
            else:
                base_stmt = base_stmt.where(ExperimentRun.experiment_run_status == status)
                count_stmt = count_stmt.where(ExperimentRun.experiment_run_status == status)
        if experiment_run_name:
            base_stmt = base_stmt.where(ExperimentRun.experiment_run_name.contains(experiment_run_name))
            count_stmt = count_stmt.where(ExperimentRun.experiment_run_name.contains(experiment_run_name))
        if framework is not None:
            base_stmt = base_stmt.where(ExperimentRun.entrypoint_id == framework)
            count_stmt = count_stmt.where(ExperimentRun.entrypoint_id == framework)

        total = (await self.session.execute(count_stmt)).scalar_one()

        # 排序
        _col_map = {
            "id": ExperimentRun.id,
            "completed_at": ExperimentRun.completed_at,
            "ais_experiment_id": ExperimentRun.ais_experiment_id,
            "owner": ExperimentRun.creator,
            "task_type": ExperimentRun.entrypoint_id,
        }
        sort_col = _col_map.get(sort_by, ExperimentRun.id)
        order_fn = desc if sort_order == "desc" else asc

        # 未完成（epoch 哨兵）与 NULL 排到最后（MySQL 不支持 NULLS LAST，用 CASE 模拟）
        if sort_by == "completed_at":
            null_flag = case(
                (
                    or_(
                        sort_col.is_(None),
                        ExperimentRun.completed_at <= EXPERIMENT_RUN_TS_SENTINEL,
                    ),
                    1,
                ),
                else_=0,
            )
            if sort_order == "desc":
                base_stmt = base_stmt.order_by(null_flag, sort_col.desc(), ExperimentRun.id.desc())
            else:
                base_stmt = base_stmt.order_by(null_flag, sort_col.asc(), ExperimentRun.id.asc())
        else:
            base_stmt = base_stmt.order_by(order_fn(sort_col), ExperimentRun.id.desc())

        base_stmt = base_stmt.limit(page_size).offset((page - 1) * page_size)
        runs = (await self.session.execute(base_stmt)).scalars().all()

        if not runs:
            return ExperimentListResponse(
                data=ExperimentListData(total=total, page=page, page_size=page_size, items=[])
            )

        # ── Step 2: 批量获取 Framework（仅用于 entry_point 展示）─────────
        fw_ids = list({r.entrypoint_id for r in runs if r.entrypoint_id})
        fw_map = await fw_repo.get_by_ids(fw_ids)

        # ── Step 3: 组装列表（base/output model 直接从快照字段读取）──────
        items = [self._build_item(run, fw_map) for run in runs]

        return ExperimentListResponse(
            data=ExperimentListData(total=total, page=page, page_size=page_size, items=items)
        )

    async def list_distinct_owners(self, ais_project_id: str) -> List[str]:
        """获取指定项目下所有不重复的 creator 列表"""
        run_repo = ExperimentRunRepository(self.session)
        return await run_repo.list_distinct_owners(ais_project_id)

    async def list_distinct_frameworks(self, ais_project_id: str) -> List[dict]:
        """获取指定项目下所有不重复的 framework 列表（label + framework_id）"""
        run_repo = ExperimentRunRepository(self.session)
        fw_repo = FrameworkRepository(self.session)
        ep_ids = await run_repo.list_distinct_entrypoint_ids(ais_project_id)
        if not ep_ids:
            return []
        fw_map = await fw_repo.get_by_ids(ep_ids)
        items = []
        for fw in fw_map.values():
            entry_point = self._format_entry_point(fw)
            if entry_point:
                label = f"{entry_point} ({fw.version})" if fw.version else entry_point
                items.append({"label": label, "frameworkId": fw.id})
        items.sort(key=lambda x: x["label"])
        return items

    # ─── 内部辅助 ─────────────────────────────────────────────────────────────

    GPU_SUIT_MAP = {
        'f4e6e64f-7777-4177-b019-3089446e7efd': '1*H100',
        '8d055858-aca4-4d02-ae6e-cfad8c321705': '2*H100',
        '47ca9a72-815f-4757-ae4a-d9b17b4c0947': '8*H100',
    }

    @staticmethod
    def _mask_api_key(api_key: Optional[str]) -> Optional[str]:
        """Mask API key: show first 4 and last 4 chars"""
        if not api_key or len(api_key) < 8:
            return None
        return f"{api_key[:4]}****{api_key[-4:]}"

    async def get_experiment_detail(self, run_id: int) -> ExperimentRunFullDetailResponse:
        fw_repo = FrameworkRepository(self.session)

        # Fetch the run by primary key
        stmt = select(ExperimentRun).where(ExperimentRun.id == run_id)
        run: Optional[ExperimentRun] = (await self.session.execute(stmt)).scalar_one_or_none()
        if not run:
            return ExperimentRunFullDetailResponse(code=1, message="Experiment run not found", data=None)

        # Fetch framework info
        fw: Optional[Framework] = None
        if run.entrypoint_id:
            fw = await fw_repo.get_by_id(run.entrypoint_id)

        # Parse metadata JSON
        metadata = {}
        if run.experiment_run_metadata:
            try:
                metadata = json_mod.loads(run.experiment_run_metadata)
            except Exception:
                pass

        # Parse training_config_list
        training_configs: List[dict] = []
        if run.training_config_list:
            try:
                raw_configs = json_mod.loads(run.training_config_list)
                if isinstance(raw_configs, list):
                    training_configs = [
                        {"file_name": c.get("file_name", ""), "file_content": c.get("file_content", "")}
                        for c in raw_configs if isinstance(c, dict)
                    ]
            except Exception:
                pass

        base_models = self._parse_base_model_snapshot(run.base_model_snapshot)
        output_model = self._parse_output_model_snapshot(run.output_model_snapshot)
        datasets = self._parse_dataset_list(run.dataset_list)

        upload_checkpoints = None
        if run.output_model_snapshot:
            try:
                snapshot = json_mod.loads(run.output_model_snapshot)
                if isinstance(snapshot, list) and snapshot and isinstance(snapshot[0], dict):
                    upload_checkpoints = snapshot[0].get("upload_checkpoints")
            except Exception:
                pass

        suit_id = metadata.get("suit_id")
        gpu_label = self.GPU_SUIT_MAP.get(suit_id) if suit_id else None

        # Mask wandb_api_key before returning
        experiment_property = metadata.get("experiment_property")
        if experiment_property and experiment_property.get("wandb_api_key"):
            experiment_property = dict(experiment_property)
            experiment_property["wandb_api_key"] = self._mask_api_key(
                experiment_property["wandb_api_key"]
            )

        # Parse failure_analysis JSON for detail page
        failure_analysis = None
        if run.failure_analysis:
            try:
                failure_analysis = json_mod.loads(run.failure_analysis)
            except Exception:
                pass

        detail = ExperimentRunFullDetail(
            id=run.id,
            experiment_id=run.ais_experiment_id,
            run_name=run.experiment_run_name,
            run_description=run.run_description,
            entry_point=self._format_entry_point(fw),
            task_type=fw.type if fw else None,
            framework_name=fw.framework_name if fw else None,
            framework_version=fw.version if fw else None,
            image_address=metadata.get("image_address"),
            owner=run.creator,
            ais_project_id=run.ais_project_id,
            ais_experiment_id=run.ais_experiment_id,
            ais_experiment_run_id=run.ais_experiment_run_id,
            gpu_label=gpu_label,
            suit_id=suit_id,
            instances=metadata.get("instances"),
            base_models=base_models,
            output_model=output_model,
            datasets=datasets,
            training_configs=training_configs,
            created_at=run.created_at,
            started_at=experiment_run_ts_for_api(run.started_at),
            completed_at=experiment_run_ts_for_api(run.completed_at),
            status=experiment_run_status_for_api(run.experiment_run_status),
            is_stopped=metadata.get("is_stopped", False),
            ais_link=self._build_ais_link(run),
            experiment_property=experiment_property,
            upload_checkpoints=upload_checkpoints,
            failure_analysis=failure_analysis,
            queue_state=experiment_run_queue_state(run.experiment_run_status),
            queued_at=run.queued_at,
        )

        return ExperimentRunFullDetailResponse(data=detail)

    def _build_item(
        self,
        run: ExperimentRun,
        fw_map: dict,
    ) -> ExperimentItem:
        fw: Optional[Framework] = fw_map.get(run.entrypoint_id) if run.entrypoint_id else None

        base_models = self._parse_base_model_snapshot(run.base_model_snapshot)
        output_model = self._parse_output_model_snapshot(run.output_model_snapshot)
        datasets = self._parse_dataset_list(run.dataset_list)
        resource = self._parse_resource(run.experiment_run_metadata)

        # Extract is_stopped from metadata JSON
        is_stopped = False
        if run.experiment_run_metadata:
            try:
                _meta = json_mod.loads(run.experiment_run_metadata)
                is_stopped = bool(_meta.get("is_stopped", False))
            except Exception:
                pass

        # Extract failure analysis summary from JSON
        failure_analysis_summary = None
        if run.experiment_run_status == 3 and run.failure_analysis:
            try:
                fa = json_mod.loads(run.failure_analysis)
                if fa.get("status") == "done":
                    failure_analysis_summary = fa.get("summary")
            except Exception:
                logger.exception("Failed to parse failure_analysis for run %d", run.id)
        if run.experiment_run_status == 3:
            logger.info(
                "run %d: failure_analysis present=%s, summary=%s",
                run.id, run.failure_analysis is not None, failure_analysis_summary,
            )

        return ExperimentItem(
            id=run.id,
            experiment_id=run.ais_experiment_id,
            ais_experiment_run_id=run.ais_experiment_run_id,
            run_name=run.experiment_run_name,
            run_description=run.run_description,
            entry_point=self._format_entry_point(fw),
            framework_id=fw.id if fw else None,
            framework_version=fw.version if fw else None,
            owner=run.creator,
            resource=resource,
            base_models=base_models,
            datasets=datasets,
            output_model=output_model,
            created_at=run.created_at,
            started_at=experiment_run_ts_for_api(run.started_at),
            completed_at=experiment_run_ts_for_api(run.completed_at),
            status=experiment_run_status_for_api(run.experiment_run_status),
            is_stopped=is_stopped,
            ais_link=self._build_ais_link(run),
            failure_analysis_summary=failure_analysis_summary,
            queue_state=experiment_run_queue_state(run.experiment_run_status),
            queued_at=run.queued_at,
        )

    @staticmethod
    def _build_ais_link(run: ExperimentRun) -> Optional[str]:
        if not run.ais_experiment_run_id or not run.ais_project_id:
            return None
        return (
            f"https://ais.mlp.shopee.io/projects/modeling/experiment/run-detail"
            f"?current=1"
            f"&experimentId={run.ais_experiment_id}"
            f"&nodeName=Training"
            f"&pageSize=10"
            f"&projectId={run.ais_project_id}"
            f"&runId={run.ais_experiment_run_id}"
            f"&tab=logs"
        )

    @staticmethod
    def _format_entry_point(fw: Optional[Framework]) -> Optional[str]:
        """拼接 entry_point 展示名，如 compass-factory/SFT"""
        if fw is None:
            return None
        return "/".join(p for p in [fw.framework_name, fw.type] if p)

    @staticmethod
    def _parse_dataset_list(raw: Optional[str]) -> List[DatasetInfo]:
        """
        解析 dataset_list TEXT 字段（JSON）。
        格式：[{"repo_id": 1, "repo_name": "xxx", "version": "v1.0"}, ...]
        """
        if not raw:
            return []
        try:
            items = json_mod.loads(raw)
            result = []
            for item in (items if isinstance(items, list) else []):
                if isinstance(item, dict):
                    repo_id = item.get("repo_id")
                    if repo_id is None:
                        continue
                    repo_name = item.get("repo_name") or item.get("dataset_id")
                    result.append(DatasetInfo(
                        repo_id=int(repo_id),
                        repo_name=repo_name,
                        version=item.get("version"),
                        configs=item.get("configs"),
                        ratio=item.get("ratio"),
                    ))
            return result
        except Exception:
            logger.warning("Failed to parse dataset_list: %s", raw)
            return []

    @staticmethod
    def _parse_resource(raw: Optional[str]) -> Optional[str]:
        """从 experiment_run_metadata 提取 GPU 资源描述，如 '8 * 8*H100'"""
        if not raw:
            return None
        try:
            meta = json_mod.loads(raw)
            instances = meta.get("instances")
            gpu_num = meta.get("gpu_num")
            gpu_type = meta.get("gpu_type")
            if gpu_num and gpu_type:
                prefix = f"{instances}*" if instances else ""
                return f"{prefix}{gpu_num}*{gpu_type}"
            return None
        except Exception:
            return None

    @staticmethod
    def _parse_base_model_snapshot(raw: Optional[str]) -> List[ExperimentBaseModelItem]:
        """解析 base_model_snapshot JSON 字段"""
        if not raw:
            return []
        try:
            items = json_mod.loads(raw)
            result = []
            for item in (items if isinstance(items, list) else []):
                if isinstance(item, dict) and item.get("id"):
                    result.append(ExperimentBaseModelItem(
                        id=item["id"],
                        name=item.get("name", ""),
                        registered_model_id=item.get("registered_model_id"),
                        registered_model_name=item.get("registered_model_name"),
                        model_repo_id=item.get("model_repo_id"),
                        model_repo_name=item.get("model_repo_name"),
                        ais_model_id=item.get("ais_model_id"),
                        ais_model_version_id=item.get("ais_model_version_id"),
                        base_model_path=item.get("base_model_path"),
                    ))
            return result
        except Exception:
            return []

    @staticmethod
    def _parse_output_model_snapshot(raw: Optional[str]) -> Optional[ExperimentOutputModelItem]:
        """解析 output_model_snapshot JSON 字段，取第一个"""
        if not raw:
            return None
        try:
            items = json_mod.loads(raw)
            if isinstance(items, list) and items:
                item = items[0]
                return ExperimentOutputModelItem(
                    id=item.get("id"),
                    name=item.get("name", ""),
                    registered_model_id=item.get("registered_model_id"),
                    registered_model_name=item.get("registered_model_name"),
                    model_repo_id=item.get("model_repo_id"),
                    ais_model_id=item.get("ais_model_id"),
                    ais_model_version_id=item.get("ais_model_version_id"),
                    base_model_path=item.get("base_model_path"),
                )
            return None
        except Exception:
            return None
