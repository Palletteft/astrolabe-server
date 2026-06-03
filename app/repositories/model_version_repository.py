from typing import Any, Dict, List, Optional, Sequence
from sqlalchemy import asc, case, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.model_version import ModelVersion, INFERENCE_RUNNING
from app.infra.db.models.model_repo import ModelRepo
from app.infra.db.models.experiment_run import ExperimentRun
from app.infra.db.models.framework import Framework
from app.infra.db.models.evaluate_task import EvaluateTask


class ModelVersionRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, model_version_id: int) -> Optional[ModelVersion]:
        """根据主键ID获取模型版本"""
        result = await self.session.execute(
            select(ModelVersion).where(ModelVersion.id == model_version_id)
        )
        return result.scalar_one_or_none()

    async def get_by_ais_model_version(
        self, ais_model_id: str, ais_model_version: str
    ) -> Optional[ModelVersion]:
        """根据 ais_model_id + ais_model_version 获取模型版本"""
        result = await self.session.execute(
            select(ModelVersion).where(
                ModelVersion.ais_model_id == ais_model_id,
                ModelVersion.ais_model_version == ais_model_version,
            )
        )
        return result.scalar_one_or_none()

    async def get_latest_by_model_name(
        self,
        model_name: str,
        ais_project_id: Optional[str] = None,
    ) -> Optional[ModelVersion]:
        """按 model_name 查询最新可用于 AIS 上传注册的模型版本"""
        stmt = select(ModelVersion).where(
            ModelVersion.model_name == model_name,
            ModelVersion.ais_model_id != "",
            ModelVersion.model_repo_id > 0,
        )
        if ais_project_id:
            stmt = stmt.where(ModelVersion.ais_project_id == str(ais_project_id))
        result = await self.session.execute(
            stmt.order_by(ModelVersion.created_at.desc(), ModelVersion.id.desc()).limit(1)
        )
        return result.scalar_one_or_none()

    async def list_by_model_repo_id(
        self,
        model_repo_id: int,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[ModelVersion]:
        """按模型仓库ID分页查询模型版本"""
        result = await self.session.execute(
            select(ModelVersion)
            .where(ModelVersion.model_repo_id == model_repo_id)
            .order_by(ModelVersion.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def list_by_experiment_run_id(
        self,
        experiment_run_id: int,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[ModelVersion]:
        """按实验运行ID分页查询模型版本"""
        result = await self.session.execute(
            select(ModelVersion)
            .where(ModelVersion.experiment_run_id == experiment_run_id)
            .order_by(ModelVersion.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def list_by_registered_model_ids(
        self,
        registered_model_ids: List[int],
    ) -> Sequence[ModelVersion]:
        if not registered_model_ids:
            return []
        result = await self.session.execute(
            select(ModelVersion)
            .where(ModelVersion.registered_model_id.in_(registered_model_ids))
            .order_by(
                ModelVersion.registered_model_id.asc(),
                ModelVersion.created_at.desc(),
                ModelVersion.id.desc(),
            )
        )
        return result.scalars().all()

    async def list_by_creator(
        self,
        creator: str,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[ModelVersion]:
        """按创建者分页查询模型版本"""
        result = await self.session.execute(
            select(ModelVersion)
            .where(ModelVersion.creator == creator)
            .order_by(ModelVersion.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def get_by_ids(self, ids: List[int]) -> Dict[int, ModelVersion]:
        """批量按主键获取模型版本，返回 {id: ModelVersion}"""
        if not ids:
            return {}
        result = await self.session.execute(
            select(ModelVersion).where(ModelVersion.id.in_(ids))
        )
        return {mv.id: mv for mv in result.scalars()}

    async def list_by_experiment_run_ids(
        self, run_ids: List[int]
    ) -> Dict[int, List[ModelVersion]]:
        """批量按 experiment_run_id 获取产出模型，返回 {run_id: [ModelVersion, ...]}"""
        if not run_ids:
            return {}
        result = await self.session.execute(
            select(ModelVersion).where(ModelVersion.experiment_run_id.in_(run_ids))
        )
        mapping: Dict[int, List[ModelVersion]] = {}
        for mv in result.scalars():
            mapping.setdefault(mv.experiment_run_id, []).append(mv)
        return mapping

    async def get_base_model_map_by_run_ids(
        self, run_ids: List[int]
    ) -> Dict[int, ModelVersion]:
        """
        批量获取 base model 信息：
        1. 查出 run_ids 下所有 output model versions
        2. 收集非空的 base_model_version_id
        3. 批量查询 base model versions
        返回 {base_model_version_id: ModelVersion}
        """
        if not run_ids:
            return {}
        result = await self.session.execute(
            select(ModelVersion).where(ModelVersion.experiment_run_id.in_(run_ids))
        )
        base_ids = set()
        for mv in result.scalars():
            if mv.base_model_version_id:
                base_ids.add(mv.base_model_version_id)
        if not base_ids:
            return {}
        return await self.get_by_ids(list(base_ids))

    async def count_by_model_repo_id(
        self,
        model_repo_id: int,
        model_name: Optional[str] = None,
        owner: Optional[str] = None,
    ) -> int:
        """按模型仓库ID统计模型版本数量，支持筛选"""
        stmt = select(func.count()).select_from(ModelVersion).where(
            ModelVersion.model_repo_id == model_repo_id
        )
        if model_name:
            stmt = stmt.where(ModelVersion.model_name.contains(model_name))
        if owner:
            stmt = stmt.where(ModelVersion.creator.startswith(owner))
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
    ) -> Sequence[ModelVersion]:
        """按模型仓库ID分页查询模型版本，支持筛选和排序"""
        _col_map = {
            "created_at": ModelVersion.created_at,
            "model_name": ModelVersion.model_name,
        }
        sort_col = _col_map.get(sort_field, ModelVersion.created_at)
        order_fn = desc if sort_order == "desc" else asc

        stmt = select(ModelVersion).where(
            ModelVersion.model_repo_id == model_repo_id
        )
        if model_name:
            stmt = stmt.where(ModelVersion.model_name.contains(model_name))
        if owner:
            stmt = stmt.where(ModelVersion.creator.startswith(owner))
        stmt = stmt.order_by(order_fn(sort_col))
        stmt = stmt.limit(page_size).offset((page - 1) * page_size)

        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def get_base_model_of_repo(self, model_repo_id: int) -> Optional[ModelVersion]:
        """获取指定 model repo 的 base model（base_model_version_id=0 且 id 最小的记录）"""
        result = await self.session.execute(
            select(ModelVersion)
            .where(
                ModelVersion.model_repo_id == model_repo_id,
                ModelVersion.base_model_version_id == 0,
            )
            .order_by(ModelVersion.id.asc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def list_downstream(self, base_model_version_id: int) -> Sequence[ModelVersion]:
        """查询以指定模型版本为 base 的下游模型"""
        result = await self.session.execute(
            select(ModelVersion).where(
                ModelVersion.base_model_version_id == base_model_version_id
            )
        )
        return result.scalars().all()

    async def create(self, model_version: ModelVersion) -> ModelVersion:
        """创建模型版本"""
        self.session.add(model_version)
        await self.session.commit()
        await self.session.refresh(model_version)
        return model_version

    async def update_by_id(
        self, model_version_id: int, update_data: dict
    ) -> Optional[ModelVersion]:
        """按主键ID更新模型版本"""
        model_version = await self.get_by_id(model_version_id)
        if model_version is None:
            return None

        for key, value in update_data.items():
            if hasattr(model_version, key):
                setattr(model_version, key, value)

        self.session.add(model_version)
        await self.session.commit()
        await self.session.refresh(model_version)
        return model_version

    async def delete_by_id(self, model_version_id: int) -> bool:
        """按主键ID删除模型版本"""
        model_version = await self.get_by_id(model_version_id)
        if model_version is None:
            return False
        await self.session.delete(model_version)
        await self.session.commit()
        return True

    # ─── Stats aggregation (for overview dashboard) ───────────────────────────

    @staticmethod
    def _project_filter(stmt, ais_project_id: Optional[str]):
        """对 ModelVersion 表添加项目筛选条件"""
        if ais_project_id:
            return stmt.where(ModelVersion.ais_project_id == ais_project_id)
        return stmt

    async def get_total_count(self, ais_project_id: Optional[str] = None) -> int:
        """模型版本总数"""
        stmt = select(func.count()).select_from(ModelVersion)
        stmt = self._project_filter(stmt, ais_project_id)
        return (await self.session.execute(stmt)).scalar_one()

    async def get_repo_count(self, ais_project_id: Optional[str] = None) -> int:
        """模型仓库总数"""
        stmt = select(func.count()).select_from(ModelRepo)
        if ais_project_id:
            stmt = stmt.where(ModelRepo.ais_project_id == ais_project_id)
        return (await self.session.execute(stmt)).scalar_one()

    async def get_base_finetuned_counts(self, ais_project_id: Optional[str] = None) -> Dict[str, int]:
        """统计 base model vs fine-tuned model 数量"""
        stmt = select(
            func.sum(case((ModelVersion.base_model_version_id == 0, 1), else_=0)).label("base"),
            func.sum(case((ModelVersion.base_model_version_id != 0, 1), else_=0)).label("finetuned"),
        ).select_from(ModelVersion)
        stmt = self._project_filter(stmt, ais_project_id)
        row = (await self.session.execute(stmt)).one()
        return {
            "base": int(row.base or 0),
            "finetuned": int(row.finetuned or 0),
        }

    async def get_active_inference_count(self, ais_project_id: Optional[str] = None) -> int:
        """正在运行/等待中的推理服务数"""
        stmt = (
            select(func.count()).select_from(ModelVersion)
            .where(ModelVersion.inference_status.in_([0, 1]))
        )
        stmt = self._project_filter(stmt, ais_project_id)
        return (await self.session.execute(stmt)).scalar_one()

    async def get_repo_distribution(self, ais_project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """按模型仓库聚合: [{model_repo_id, model_repo_name, count}]"""
        stmt = (
            select(
                ModelVersion.model_repo_id,
                ModelRepo.model_repo_name,
                func.count().label("count"),
            )
            .join(ModelRepo, ModelVersion.model_repo_id == ModelRepo.id)
        )
        stmt = self._project_filter(stmt, ais_project_id)
        stmt = stmt.group_by(ModelVersion.model_repo_id, ModelRepo.model_repo_name).order_by(func.count().desc())
        rows = await self.session.execute(stmt)
        return [
            {"model_repo_id": r.model_repo_id, "model_repo_name": r.model_repo_name, "count": r.count}
            for r in rows
        ]

    async def get_creator_stats(self, ais_project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """按 creator 聚合: 模型数量、base/finetuned 计数、活跃推理数"""
        stmt = (
            select(
                ModelVersion.creator,
                func.count().label("total"),
                func.sum(case((ModelVersion.base_model_version_id == 0, 1), else_=0)).label("base_models"),
                func.sum(case((ModelVersion.base_model_version_id != 0, 1), else_=0)).label("finetuned_models"),
                func.sum(case((ModelVersion.inference_status.in_([0, 1]), 1), else_=0)).label("inference_active"),
            )
        )
        stmt = self._project_filter(stmt, ais_project_id)
        stmt = stmt.group_by(ModelVersion.creator).order_by(func.count().desc())
        rows = await self.session.execute(stmt)
        return [
            {
                "creator": r.creator,
                "total": r.total,
                "base_models": int(r.base_models or 0),
                "finetuned_models": int(r.finetuned_models or 0),
                "inference_active": int(r.inference_active or 0),
            }
            for r in rows
        ]

    async def get_inference_status_distribution(self, ais_project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """推理状态分布: [{status, count}]"""
        status_label = case(
            (ModelVersion.inference_status == -1, "Idle"),
            (ModelVersion.inference_status == 0, "Waiting"),
            (ModelVersion.inference_status == 1, "Running"),
            (ModelVersion.inference_status == 2, "Failed"),
            (ModelVersion.inference_status == 3, "Stopped"),
            else_="Other",
        )
        stmt = select(status_label.label("status"), func.count().label("count")).select_from(ModelVersion)
        stmt = self._project_filter(stmt, ais_project_id)
        stmt = stmt.group_by(status_label).order_by(func.count().desc())
        rows = await self.session.execute(stmt)
        return [{"status": r.status, "count": r.count} for r in rows]

    async def get_framework_distribution(self, ais_project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """按训练框架/方法聚合: [{entry_point, count}]"""
        entry_point_label = func.concat(Framework.framework_name, "/", Framework.type)
        stmt = (
            select(entry_point_label.label("entry_point"), func.count().label("count"))
            .select_from(ModelVersion)
            .join(ExperimentRun, ModelVersion.experiment_run_id == ExperimentRun.id)
            .join(Framework, ExperimentRun.entrypoint_id == Framework.id)
        )
        stmt = self._project_filter(stmt, ais_project_id)
        stmt = stmt.group_by(entry_point_label).order_by(func.count().desc())
        rows = await self.session.execute(stmt)
        return [{"entry_point": r.entry_point, "count": r.count} for r in rows]

    async def get_eval_coverage(self, ais_project_id: Optional[str] = None) -> Dict[str, int]:
        """评测覆盖率: {evaluated, unevaluated}"""
        mv_stmt = select(
            ModelVersion.id,
            func.count(EvaluateTask.id).label("eval_count"),
        ).outerjoin(EvaluateTask, ModelVersion.id == EvaluateTask.model_version_id)
        if ais_project_id:
            mv_stmt = mv_stmt.where(ModelVersion.ais_project_id == ais_project_id)
        has_eval = mv_stmt.group_by(ModelVersion.id).subquery()
        stmt = select(
            func.sum(case((has_eval.c.eval_count > 0, 1), else_=0)).label("evaluated"),
            func.sum(case((has_eval.c.eval_count == 0, 1), else_=0)).label("unevaluated"),
        ).select_from(has_eval)
        row = (await self.session.execute(stmt)).one()
        return {
            "evaluated": int(row.evaluated or 0),
            "unevaluated": int(row.unevaluated or 0),
        }

    async def get_base_model_popularity(self, ais_project_id: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        """基座模型热度排行: [{base_model_version_id, base_model_name, finetuned_count}]"""
        base_mv = select(ModelVersion).subquery("base_mv")
        stmt = (
            select(
                ModelVersion.base_model_version_id,
                base_mv.c.model_name.label("base_model_name"),
                func.count().label("finetuned_count"),
            )
            .join(base_mv, ModelVersion.base_model_version_id == base_mv.c.id)
            .where(ModelVersion.base_model_version_id != 0)
        )
        stmt = self._project_filter(stmt, ais_project_id)
        stmt = (
            stmt.group_by(ModelVersion.base_model_version_id, base_mv.c.model_name)
            .order_by(func.count().desc())
            .limit(limit)
        )
        rows = await self.session.execute(stmt)
        return [
            {
                "base_model_version_id": r.base_model_version_id,
                "base_model_name": r.base_model_name,
                "finetuned_count": r.finetuned_count,
            }
            for r in rows
        ]

    async def list_active_inference(self) -> Sequence[ModelVersion]:
        """查询所有正在运行推理服务的模型版本（inference_status 为 WAITING 或 RUNNING 且 model_ip 非空）"""
        result = await self.session.execute(
            select(ModelVersion).where(
                ModelVersion.inference_status.in_([0, 1]),
                ModelVersion.model_ip != "",
            )
        )
        return result.scalars().all()

    async def list_running_inference(self) -> Sequence[ModelVersion]:
        """查询所有正在运行推理服务的模型版本（inference_status 为 RUNNING 且 model_ip 非空）"""
        result = await self.session.execute(
            select(ModelVersion).where(
                ModelVersion.inference_status == INFERENCE_RUNNING,
                ModelVersion.model_ip != "",
            )
        )
        return result.scalars().all()

    async def get_creation_trend(
        self, granularity: str = "day", ais_project_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """模型创建趋势: [{date, count}]，按天/周/月聚合"""
        if granularity == "week":
            date_expr = func.date_format(ModelVersion.created_at, "%Y-W%u")
        elif granularity == "month":
            date_expr = func.date_format(ModelVersion.created_at, "%Y-%m")
        else:
            date_expr = func.date(ModelVersion.created_at)
        stmt = (
            select(date_expr.label("date"), func.count().label("count"))
            .select_from(ModelVersion)
        )
        stmt = self._project_filter(stmt, ais_project_id)
        stmt = stmt.group_by(date_expr).order_by(date_expr)
        rows = await self.session.execute(stmt)
        return [{"date": str(r.date), "count": r.count} for r in rows]
