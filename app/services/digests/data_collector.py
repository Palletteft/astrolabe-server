"""活动数据采集器 — 从各表聚合用户/团队在指定日期范围内的活动数据。"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.infra.db.models.evaluate_task import EvaluateTask
from app.infra.db.models.experiment import Experiment
from app.infra.db.models.experiment_run import ExperimentRun, ExperimentRunStatus, experiment_run_ts_for_api
from app.infra.db.models.model_repo import ModelRepo
from app.infra.db.models.model_version import ModelVersion
from app.infra.db.models.user import User
from app.schemas.digest import (
    DatasetActivity,
    EvaluationActivity,
    ExperimentRunActivity,
    ModelActivity,
    PersonalDigestData,
    TeamDigestData,
)

logger = logging.getLogger(__name__)

_STATUS_LABELS = {
    0: "waiting",
    1: "running",
    2: "completed",
    3: "failed",
    4: "stopped",
}


def _dt_str(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return dt.isoformat()


class DataCollector:
    def __init__(self, session: AsyncSession):
        self.session = session

    # ──────────────────────────────────────────────────────────────────────
    #  个人活动数据采集
    # ──────────────────────────────────────────────────────────────────────

    async def collect_personal(
        self,
        user_email: str,
        date_from: date,
        date_to: date,
    ) -> PersonalDigestData:
        """采集单个用户在日期范围内的所有平台活动。"""
        # date_to is inclusive, so we query < date_to + 1 day
        ts_from = datetime.combine(date_from, datetime.min.time())
        ts_to = datetime.combine(date_to + timedelta(days=1), datetime.min.time())

        user_name = await self._get_user_name(user_email)

        datasets = await self._collect_datasets(user_email, user_name, ts_from, ts_to)
        experiment_runs = await self._collect_experiment_runs(user_email, user_name, ts_from, ts_to)
        models = await self._collect_models(user_email, user_name, ts_from, ts_to)
        evaluations = await self._collect_evaluations(user_email, user_name, ts_from, ts_to)

        # 汇总统计
        run_statuses = [r.status for r in experiment_runs]
        summary_stats = {
            "dataset_count": len(datasets),
            "experiment_run_count": len(experiment_runs),
            "experiment_completed": sum(1 for s in run_statuses if s == ExperimentRunStatus.COMPLETED),
            "experiment_failed": sum(1 for s in run_statuses if s == ExperimentRunStatus.FAILED),
            "experiment_running": sum(1 for s in run_statuses if s == ExperimentRunStatus.RUNNING),
            "model_count": len(models),
            "evaluation_count": len(evaluations),
        }

        return PersonalDigestData(
            user_email=user_email,
            user_name=user_name,
            datasets=datasets,
            experiment_runs=experiment_runs,
            models=models,
            evaluations=evaluations,
            summary_stats=summary_stats,
        )

    # ──────────────────────────────────────────────────────────────────────
    #  团队活动数据采集
    # ──────────────────────────────────────────────────────────────────────

    async def collect_team(
        self,
        team_name: str,
        date_from: date,
        date_to: date,
    ) -> TeamDigestData:
        """采集团队所有成员在日期范围内的活动数据。"""
        members_emails = await self._get_team_member_emails(team_name)
        if not members_emails:
            return TeamDigestData(
                team_name=team_name,
                members=[],
                summary_stats={"member_count": 0},
            )

        members: List[PersonalDigestData] = []
        for email in members_emails:
            personal = await self.collect_personal(email, date_from, date_to)
            # 只包含有活动的成员
            if (personal.datasets or personal.experiment_runs
                    or personal.models or personal.evaluations):
                members.append(personal)

        summary_stats = {
            "member_count": len(members_emails),
            "active_member_count": len(members),
            "total_datasets": sum(m.summary_stats.get("dataset_count", 0) for m in members),
            "total_experiment_runs": sum(m.summary_stats.get("experiment_run_count", 0) for m in members),
            "total_completed": sum(m.summary_stats.get("experiment_completed", 0) for m in members),
            "total_failed": sum(m.summary_stats.get("experiment_failed", 0) for m in members),
            "total_models": sum(m.summary_stats.get("model_count", 0) for m in members),
            "total_evaluations": sum(m.summary_stats.get("evaluation_count", 0) for m in members),
        }

        return TeamDigestData(
            team_name=team_name,
            members=members,
            summary_stats=summary_stats,
        )

    # ──────────────────────────────────────────────────────────────────────
    #  获取所有团队名称
    # ──────────────────────────────────────────────────────────────────────

    async def get_all_teams(self) -> List[str]:
        """获取所有不同的团队名称。"""
        stmt = (
            select(User.team)
            .where(
                User.account_status == "active",
                User.team.isnot(None),
                User.team != "",
                User.team != "Others",
            )
            .distinct()
        )
        result = await self.session.execute(stmt)
        return [r[0] for r in result.fetchall() if r[0]]

    async def get_all_active_emails(self) -> List[str]:
        """获取所有活跃用户 email。"""
        stmt = (
            select(User.email)
            .where(User.account_status == "active", User.email != "")
        )
        result = await self.session.execute(stmt)
        return [r[0] for r in result.fetchall() if r[0]]

    # ──────────────────────────────────────────────────────────────────────
    #  内部方法
    # ──────────────────────────────────────────────────────────────────────

    async def _get_user_name(self, email: str) -> str:
        stmt = select(User.user_name).where(User.email == email).limit(1)
        result = await self.session.execute(stmt)
        row = result.first()
        return row[0] if row else ""

    async def _get_team_member_emails(self, team_name: str) -> List[str]:
        stmt = (
            select(User.email)
            .where(User.team == team_name, User.account_status == "active", User.email != "")
        )
        result = await self.session.execute(stmt)
        return [r[0] for r in result.fetchall() if r[0]]

    def _user_match(self, col, email: str, user_name: str):
        """生成 creator 字段匹配条件（兼容 email 和 user_name 两种写法）。"""
        conditions = [func.lower(col) == email.lower()]
        if user_name:
            conditions.append(col == user_name)
        return or_(*conditions) if len(conditions) > 1 else conditions[0]

    async def _collect_datasets(
        self, email: str, user_name: str,
        ts_from: datetime, ts_to: datetime,
    ) -> List[DatasetActivity]:
        stmt = (
            select(
                DatasetVersionTb.id,
                DatasetVersionTb.repo_id,
                DatasetVersionTb.version_seq,
                DatasetVersionTb.size_bytes,
                DatasetVersionTb.created_at,
                DatasetRepo.repo_name,
                DatasetRepo.namespace,
                DatasetRepo.cached_num_rows,
            )
            .join(DatasetRepo, DatasetVersionTb.repo_id == DatasetRepo.id, isouter=True)
            .where(
                self._user_match(DatasetVersionTb.created_by, email, user_name),
                DatasetVersionTb.created_at >= ts_from,
                DatasetVersionTb.created_at < ts_to,
            )
            .order_by(DatasetVersionTb.created_at.desc())
        )
        rows = await self.session.execute(stmt)
        return [
            DatasetActivity(
                repo_id=r.repo_id,
                repo_name=r.repo_name or "",
                namespace=r.namespace or "",
                version_seq=r.version_seq or "",
                size_bytes=r.size_bytes or 0,
                num_rows=r.cached_num_rows or 0,
                created_at=_dt_str(r.created_at),
            )
            for r in rows
        ]

    async def _collect_experiment_runs(
        self, email: str, user_name: str,
        ts_from: datetime, ts_to: datetime,
    ) -> List[ExperimentRunActivity]:
        stmt = (
            select(
                ExperimentRun.id,
                ExperimentRun.experiment_id,
                ExperimentRun.experiment_run_name,
                ExperimentRun.run_description,
                ExperimentRun.experiment_run_status,
                ExperimentRun.started_at,
                ExperimentRun.completed_at,
                ExperimentRun.created_at,
                ExperimentRun.experiment_run_metadata,
                ExperimentRun.dataset_list,
                Experiment.experiment_name,
            )
            .join(Experiment, ExperimentRun.experiment_id == Experiment.id, isouter=True)
            .where(
                self._user_match(ExperimentRun.creator, email, user_name),
                ExperimentRun.created_at >= ts_from,
                ExperimentRun.created_at < ts_to,
            )
            .order_by(ExperimentRun.created_at.desc())
        )
        rows = await self.session.execute(stmt)
        results = []
        for r in rows:
            # Parse metadata for GPU info
            gpu_num = 0
            instances = 1
            resource_spec = ""
            if r.experiment_run_metadata:
                try:
                    meta = json.loads(r.experiment_run_metadata) if isinstance(r.experiment_run_metadata, str) else r.experiment_run_metadata
                    gpu_num = int(meta.get("gpu_num") or 0)
                    instances = int(meta.get("instances") or 1)
                    resource_spec = meta.get("resource_spec") or meta.get("gpu_type") or ""
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass

            # Compute duration and GPU hours
            started = experiment_run_ts_for_api(r.started_at)
            completed = experiment_run_ts_for_api(r.completed_at)
            duration_hours = None
            gpu_hours = None
            if started and completed and completed > started:
                duration_sec = (completed - started).total_seconds()
                duration_hours = round(duration_sec / 3600, 2)
                total_gpus = gpu_num * instances
                if total_gpus > 0:
                    gpu_hours = round(duration_hours * total_gpus, 2)

            # Parse dataset_list
            parsed_datasets = None
            if r.dataset_list:
                try:
                    parsed_datasets = json.loads(r.dataset_list) if isinstance(r.dataset_list, str) else r.dataset_list
                except (json.JSONDecodeError, TypeError):
                    pass

            results.append(ExperimentRunActivity(
                run_id=r.id,
                experiment_id=r.experiment_id,
                experiment_name=r.experiment_name or "",
                run_name=r.experiment_run_name or "",
                run_description=r.run_description or "",
                status=r.experiment_run_status,
                status_label=_STATUS_LABELS.get(r.experiment_run_status, "unknown"),
                started_at=_dt_str(started),
                completed_at=_dt_str(completed),
                created_at=_dt_str(r.created_at),
                gpu_num=gpu_num,
                instances=instances,
                resource_spec=resource_spec,
                duration_hours=duration_hours,
                gpu_hours=gpu_hours,
                dataset_list=parsed_datasets,
            ))
        return results

    async def _collect_models(
        self, email: str, user_name: str,
        ts_from: datetime, ts_to: datetime,
    ) -> List[ModelActivity]:
        stmt = (
            select(
                ModelVersion.id,
                ModelVersion.model_name,
                ModelVersion.model_version,
                ModelVersion.experiment_run_id,
                ModelVersion.created_at,
                ModelRepo.model_repo_name,
            )
            .join(ModelRepo, ModelVersion.model_repo_id == ModelRepo.id, isouter=True)
            .where(
                self._user_match(ModelVersion.creator, email, user_name),
                ModelVersion.created_at >= ts_from,
                ModelVersion.created_at < ts_to,
            )
            .order_by(ModelVersion.created_at.desc())
        )
        rows = await self.session.execute(stmt)
        return [
            ModelActivity(
                model_version_id=r.id,
                model_name=r.model_name or "",
                model_version=r.model_version or "",
                model_repo_name=r.model_repo_name or "",
                experiment_run_id=r.experiment_run_id or 0,
                created_at=_dt_str(r.created_at),
            )
            for r in rows
        ]

    async def _collect_evaluations(
        self, email: str, user_name: str,
        ts_from: datetime, ts_to: datetime,
    ) -> List[EvaluationActivity]:
        stmt = (
            select(
                EvaluateTask.id,
                EvaluateTask.name,
                EvaluateTask.model_name,
                EvaluateTask.task_status,
                EvaluateTask.task_list,
                EvaluateTask.created_at,
                EvaluateTask.completed_at,
            )
            .where(
                self._user_match(EvaluateTask.creator, email, user_name),
                EvaluateTask.created_at >= ts_from,
                EvaluateTask.created_at < ts_to,
            )
            .order_by(EvaluateTask.created_at.desc())
        )
        rows = await self.session.execute(stmt)
        return [
            EvaluationActivity(
                task_id=r.id,
                evaluation_name=r.name or "",
                model_name=r.model_name or "",
                task_status=r.task_status or "",
                task_list=r.task_list,
                created_at=_dt_str(r.created_at),
                completed_at=_dt_str(r.completed_at) if r.completed_at else None,
            )
            for r in rows
        ]
