from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence
from sqlalchemy import and_, case, func, literal_column, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.experiment_run import EXPERIMENT_RUN_TS_SENTINEL, ExperimentRun, ExperimentRunStatus
from app.infra.db.models.evaluate_task import EvaluateTask
from app.infra.db.models.framework import Framework
from app.infra.db.models.model_version import ModelVersion
from app.infra.db.models.user import User

WAITING_LIKE_STATUSES = (
    int(ExperimentRunStatus.DISPATCHING),
    int(ExperimentRunStatus.QUEUED),
    int(ExperimentRunStatus.WAITING),
)
VISIBLE_STATUS_VALUES = (
    int(ExperimentRunStatus.RUNNING),
    int(ExperimentRunStatus.COMPLETED),
    int(ExperimentRunStatus.FAILED),
    int(ExperimentRunStatus.STOPPED),
)
STATUS_KEY_BY_PUBLIC_STATUS = {
    int(ExperimentRunStatus.WAITING): "waiting",
    int(ExperimentRunStatus.RUNNING): "running",
    int(ExperimentRunStatus.COMPLETED): "completed",
    int(ExperimentRunStatus.FAILED): "failed",
    int(ExperimentRunStatus.STOPPED): "stopped",
}


def _public_status_for_stats(status: int) -> int:
    return int(ExperimentRunStatus.WAITING) if int(status) in WAITING_LIKE_STATUSES else int(status)


def _split_gpu_duration_by_day(
    started_at: datetime,
    completed_at: datetime,
    gpu_num: int,
    instances: int,
) -> Dict[str, int]:
    """
    将一个实验的 GPU 时长按实际占用的日历天分摊。
    返回 {date_str: gpu_duration_sec}，例如 {"2026-04-28": 7200, "2026-04-29": 3600}
    """
    result: Dict[str, int] = {}
    if started_at is None or completed_at is None:
        return result
    if started_at >= completed_at or gpu_num <= 0 or instances <= 0:
        return result

    current = datetime(started_at.year, started_at.month, started_at.day)
    end_date = datetime(completed_at.year, completed_at.month, completed_at.day)

    while current <= end_date:
        day_start = current
        day_end = current + timedelta(days=1) - timedelta(seconds=1)

        overlap_start = max(started_at, day_start)
        overlap_end = min(completed_at, day_end)

        if overlap_start <= overlap_end:
            sec = int((overlap_end - overlap_start).total_seconds()) + 1
            date_str = current.strftime("%Y-%m-%d")
            result[date_str] = result.get(date_str, 0) + sec * gpu_num * instances

        current += timedelta(days=1)

    return result


def _as_naive_datetime(value: Optional[datetime]) -> Optional[datetime]:
    if value is None:
        return None
    return value.replace(tzinfo=None) if value.tzinfo else value


def _coerce_positive_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, str):
        value = value.strip().strip('"')
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        return default
    return max(0, parsed)


def _gpu_duration_seconds_for_range(
    *,
    started_at: Optional[datetime],
    completed_at: Optional[datetime],
    status: int,
    gpu_num: Any,
    instances: Any,
    range_start: datetime,
    range_end: datetime,
    now: datetime,
) -> int:
    started = _as_naive_datetime(started_at)
    completed = _as_naive_datetime(completed_at)
    range_start = _as_naive_datetime(range_start) or range_start
    range_end = _as_naive_datetime(range_end) or range_end
    now = _as_naive_datetime(now) or now

    if started is None or started <= EXPERIMENT_RUN_TS_SENTINEL:
        return 0
    if range_end <= range_start:
        return 0

    if completed and completed > EXPERIMENT_RUN_TS_SENTINEL:
        effective_end = completed
    elif int(status) == int(ExperimentRunStatus.RUNNING):
        effective_end = now
    else:
        return 0

    if effective_end <= started:
        return 0

    total_gpus = _coerce_positive_int(gpu_num) * _coerce_positive_int(instances, 1)
    if total_gpus <= 0:
        return 0

    overlap_start = max(started, range_start)
    overlap_end = min(effective_end, range_end)
    if overlap_end <= overlap_start:
        return 0

    return int((overlap_end - overlap_start).total_seconds()) * total_gpus


class ExperimentRunRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, run_id: int) -> Optional[ExperimentRun]:
        """根据主键ID获取实验运行"""
        result = await self.session.execute(
            select(ExperimentRun).where(ExperimentRun.id == run_id)
        )
        return result.scalar_one_or_none()

    async def get_by_experiment_id_and_run_id(
        self, experiment_id: int, run_id: int
    ) -> Optional[ExperimentRun]:
        """根据 experiment_id 和 run_id 获取实验运行"""
        result = await self.session.execute(
            select(ExperimentRun).where(
                ExperimentRun.experiment_id == experiment_id,
                ExperimentRun.id == run_id,
            )
        )
        return result.scalar_one_or_none()

    async def get_by_ais_experiment_run_id(
        self, ais_experiment_run_id: str
    ) -> Optional[ExperimentRun]:
        """根据 ais_experiment_run_id 获取实验运行"""
        result = await self.session.execute(
            select(ExperimentRun).where(
                ExperimentRun.ais_experiment_run_id == ais_experiment_run_id
            )
        )
        return result.scalar_one_or_none()

    async def get_by_ais_experiment_id_and_run_id(
        self, ais_experiment_id: str, ais_experiment_run_id: str
    ) -> Optional[ExperimentRun]:
        """根据 ais_experiment_id 和 ais_experiment_run_id 获取实验运行"""
        result = await self.session.execute(
            select(ExperimentRun).where(
                ExperimentRun.ais_experiment_id == ais_experiment_id,
                ExperimentRun.ais_experiment_run_id == ais_experiment_run_id,
            )
        )
        return result.scalar_one_or_none()

    async def list_by_experiment_id(
        self,
        experiment_id: int,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[ExperimentRun]:
        """按实验ID分页查询实验运行"""
        result = await self.session.execute(
            select(ExperimentRun)
            .where(ExperimentRun.experiment_id == experiment_id)
            .order_by(ExperimentRun.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def list_by_creator(
        self,
        creator: str,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[ExperimentRun]:
        """按创建者分页查询实验运行"""
        result = await self.session.execute(
            select(ExperimentRun)
            .where(ExperimentRun.creator == creator)
            .order_by(ExperimentRun.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def list_by_status(
        self,
        status: int,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[ExperimentRun]:
        """按状态分页查询实验运行"""
        result = await self.session.execute(
            select(ExperimentRun)
            .where(ExperimentRun.experiment_run_status == status)
            .order_by(ExperimentRun.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def list_distinct_owners(self, ais_project_id: str) -> List[str]:
        """获取指定项目下所有不重复的 creator 列表"""
        stmt = (
            select(ExperimentRun.creator)
            .where(ExperimentRun.ais_project_id == ais_project_id)
            .distinct()
            .order_by(ExperimentRun.creator)
        )
        result = await self.session.execute(stmt)
        return [row[0] for row in result.fetchall() if row[0]]

    async def list_distinct_entrypoint_ids(self, ais_project_id: str) -> List[int]:
        """获取指定项目下所有不重复的 entrypoint_id 列表"""
        stmt = (
            select(ExperimentRun.entrypoint_id)
            .where(
                ExperimentRun.ais_project_id == ais_project_id,
                ExperimentRun.entrypoint_id > 0,
            )
            .distinct()
        )
        result = await self.session.execute(stmt)
        return [row[0] for row in result.fetchall()]

    async def create(self, run: ExperimentRun) -> ExperimentRun:
        """创建实验运行"""
        self.session.add(run)
        await self.session.commit()
        await self.session.refresh(run)
        return run

    async def update_by_id(self, run_id: int, update_data: dict) -> Optional[ExperimentRun]:
        """按主键ID更新实验运行"""
        run = await self.get_by_id(run_id)
        if run is None:
            return None

        for key, value in update_data.items():
            if hasattr(run, key):
                setattr(run, key, value)

        self.session.add(run)
        await self.session.commit()
        await self.session.refresh(run)
        return run

    async def list_queued_runs(
        self,
        *,
        ais_project_id: str,
        team_id: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> Sequence[ExperimentRun]:
        """查询等待资源调度的实验，按 priority DESC + FIFO 排序。"""
        stmt = (
            select(ExperimentRun)
            .where(
                ExperimentRun.ais_project_id == str(ais_project_id),
                ExperimentRun.experiment_run_status == int(ExperimentRunStatus.QUEUED),
            )
            .order_by(
                ExperimentRun.priority.desc(),
                ExperimentRun.queued_at.asc(),
                ExperimentRun.id.asc(),
            )
        )
        if team_id is not None:
            stmt = stmt.where(ExperimentRun.team_id == int(team_id))
        if limit is not None:
            stmt = stmt.limit(limit)
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def list_active_resource_runs(
        self,
        *,
        ais_project_id: str,
        team_id: Optional[int] = None,
    ) -> Sequence[ExperimentRun]:
        """查询已经预留或占用资源的实验，用于 quota usage 统计。"""
        stmt = select(ExperimentRun).where(
            ExperimentRun.ais_project_id == str(ais_project_id),
            ExperimentRun.experiment_run_status.in_(
                [
                    int(ExperimentRunStatus.DISPATCHING),
                    int(ExperimentRunStatus.WAITING),
                    int(ExperimentRunStatus.RUNNING),
                ]
            ),
            ExperimentRun.gpu_allocation_detail.is_not(None),
        )
        if team_id is not None:
            stmt = stmt.where(ExperimentRun.team_id == int(team_id))
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def list_non_terminal_runs(
        self,
        *,
        ais_project_id: str,
        team_id: Optional[int] = None,
    ) -> Sequence[ExperimentRun]:
        """查询未终态实验，用于队列/看板计数，不直接用于资源占用统计。"""
        stmt = select(ExperimentRun).where(
            ExperimentRun.ais_project_id == str(ais_project_id),
            ExperimentRun.experiment_run_status.notin_(
                [
                    int(ExperimentRunStatus.COMPLETED),
                    int(ExperimentRunStatus.FAILED),
                    int(ExperimentRunStatus.STOPPED),
                ]
            ),
        )
        if team_id is not None:
            stmt = stmt.where(ExperimentRun.team_id == int(team_id))
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def list_stale_dispatching_runs(
        self,
        *,
        ais_project_id: str,
        stale_before: datetime,
        limit: int = 100,
    ) -> Sequence[ExperimentRun]:
        """查询超时卡在 DISPATCHING 的 run。"""
        result = await self.session.execute(
            select(ExperimentRun)
            .where(
                ExperimentRun.ais_project_id == str(ais_project_id),
                ExperimentRun.experiment_run_status == int(ExperimentRunStatus.DISPATCHING),
                ExperimentRun.updated_at < stale_before,
            )
            .order_by(ExperimentRun.updated_at.asc(), ExperimentRun.id.asc())
            .limit(limit)
        )
        return result.scalars().all()

    async def reserve_queued_run(
        self,
        *,
        run_id: int,
        allocation_json: str,
        metadata_json: str,
    ) -> bool:
        """QUEUED -> DISPATCHING，按状态做并发保护并预留资源。"""
        result = await self.session.execute(
            update(ExperimentRun)
            .where(
                ExperimentRun.id == int(run_id),
                ExperimentRun.experiment_run_status == int(ExperimentRunStatus.QUEUED),
            )
            .values(
                experiment_run_status=int(ExperimentRunStatus.DISPATCHING),
                gpu_allocation_detail=allocation_json,
                experiment_run_metadata=metadata_json,
            )
        )
        await self.session.commit()
        return bool(result.rowcount == 1)

    async def mark_dispatch_success(
        self,
        *,
        run_id: int,
        ais_experiment_run_id: str,
        training_config_json: str,
        metadata_json: str,
    ) -> bool:
        """DISPATCHING -> WAITING，写回 AIS run id 和最终训练配置。"""
        result = await self.session.execute(
            update(ExperimentRun)
            .where(
                ExperimentRun.id == int(run_id),
                ExperimentRun.experiment_run_status == int(ExperimentRunStatus.DISPATCHING),
            )
            .values(
                experiment_run_status=int(ExperimentRunStatus.WAITING),
                ais_experiment_run_id=str(ais_experiment_run_id),
                training_config_list=training_config_json,
                experiment_run_metadata=metadata_json,
            )
        )
        await self.session.commit()
        return bool(result.rowcount == 1)

    async def rollback_dispatch(
        self,
        *,
        run_id: int,
        metadata_json: str,
    ) -> bool:
        """DISPATCHING -> QUEUED，释放预留资源。"""
        result = await self.session.execute(
            update(ExperimentRun)
            .where(
                ExperimentRun.id == int(run_id),
                ExperimentRun.experiment_run_status == int(ExperimentRunStatus.DISPATCHING),
            )
            .values(
                experiment_run_status=int(ExperimentRunStatus.QUEUED),
                gpu_allocation_detail=None,
                experiment_run_metadata=metadata_json,
            )
        )
        await self.session.commit()
        return bool(result.rowcount == 1)

    async def mark_dispatch_commit_failed(
        self,
        *,
        run_id: int,
        metadata_json: str,
    ) -> bool:
        """Compatibility wrapper for the dispatch commit-failure path."""
        return await self.mark_dispatch_failed(run_id=run_id, metadata_json=metadata_json)

    async def mark_dispatch_failed(
        self,
        *,
        run_id: int,
        metadata_json: str,
    ) -> bool:
        """DISPATCHING -> FAILED，释放本地资源占用，避免未知状态重复提交。"""
        result = await self.session.execute(
            update(ExperimentRun)
            .where(
                ExperimentRun.id == int(run_id),
                ExperimentRun.experiment_run_status == int(ExperimentRunStatus.DISPATCHING),
            )
            .values(
                experiment_run_status=int(ExperimentRunStatus.FAILED),
                completed_at=datetime.now(),
                gpu_allocation_detail=None,
                experiment_run_metadata=metadata_json,
            )
        )
        await self.session.commit()
        return bool(result.rowcount == 1)

    async def cancel_queued_run(self, run_id: int) -> bool:
        """取消仍在队列中的 run。"""
        result = await self.session.execute(
            update(ExperimentRun)
            .where(
                ExperimentRun.id == int(run_id),
                ExperimentRun.experiment_run_status == int(ExperimentRunStatus.QUEUED),
            )
            .values(
                experiment_run_status=int(ExperimentRunStatus.STOPPED),
                gpu_allocation_detail=None,
                completed_at=datetime.now(),
            )
        )
        await self.session.commit()
        return bool(result.rowcount == 1)

    async def update_queue_priority(self, run_id: int, priority: int) -> bool:
        """更新 queued run 的排队优先级。"""
        result = await self.session.execute(
            update(ExperimentRun)
            .where(
                ExperimentRun.id == int(run_id),
                ExperimentRun.experiment_run_status == int(ExperimentRunStatus.QUEUED),
            )
            .values(priority=int(priority))
        )
        await self.session.commit()
        return bool(result.rowcount == 1)

    async def get_latest_runs_by_experiment_ids(
        self, experiment_ids: List[int]
    ) -> Dict[int, ExperimentRun]:
        """
        批量获取多个实验各自最新的一条 Run（id 最大 = 最新）。
        返回 {experiment_id: ExperimentRun}。
        """
        if not experiment_ids:
            return {}
        # 按 id DESC 排序，Python 侧取每个 experiment_id 的第一条
        stmt = (
            select(ExperimentRun)
            .where(ExperimentRun.experiment_id.in_(experiment_ids))
            .order_by(ExperimentRun.id.desc())
        )
        rows = await self.session.execute(stmt)
        result: Dict[int, ExperimentRun] = {}
        for run in rows.scalars():
            if run.experiment_id not in result:
                result[run.experiment_id] = run
        return result

    async def delete_by_id(self, run_id: int) -> bool:
        """按主键ID删除实验运行"""
        run = await self.get_by_id(run_id)
        if run is None:
            return False
        await self.session.delete(run)
        await self.session.commit()
        return True

    async def get_project_distribution(self) -> List[Dict[str, Any]]:
        """按 ais_project_id 聚合实验运行数量: [{ais_project_id, count}]"""
        stmt = (
            select(
                ExperimentRun.ais_project_id,
                func.count().label("count"),
            )
            .group_by(ExperimentRun.ais_project_id)
            .order_by(func.count().desc())
        )
        rows = await self.session.execute(stmt)
        return [{"ais_project_id": r.ais_project_id, "count": r.count} for r in rows]

    async def get_gpu_duration_seconds_by_ais_project(
        self,
        *,
        ais_project_ids: Sequence[str],
        range_start: datetime,
        range_end: datetime,
        now: Optional[datetime] = None,
    ) -> Dict[str, int]:
        """Aggregate experiment-run GPU seconds by AIS project over the selected time range."""
        project_ids = [str(project_id) for project_id in ais_project_ids if str(project_id)]
        if not project_ids:
            return {}

        resolved_start = _as_naive_datetime(range_start)
        resolved_end = _as_naive_datetime(range_end)
        resolved_now = _as_naive_datetime(now or datetime.now())
        if resolved_start is None or resolved_end is None or resolved_now is None or resolved_end <= resolved_start:
            return {project_id: 0 for project_id in project_ids}

        gpu_num_col = func.coalesce(
            func.json_extract(ExperimentRun.experiment_run_metadata, text("'$.gpu_num'")),
            literal_column("0"),
        )
        instances_col = func.coalesce(
            func.json_extract(ExperimentRun.experiment_run_metadata, text("'$.instances'")),
            literal_column("1"),
        )
        stmt = (
            select(
                ExperimentRun.ais_project_id,
                ExperimentRun.started_at,
                ExperimentRun.completed_at,
                ExperimentRun.experiment_run_status,
                gpu_num_col.label("gpu_num"),
                instances_col.label("instances"),
            )
            .where(
                ExperimentRun.ais_project_id.in_(project_ids),
                ExperimentRun.started_at > EXPERIMENT_RUN_TS_SENTINEL,
                ExperimentRun.started_at < resolved_end,
                or_(
                    ExperimentRun.completed_at > resolved_start,
                    ExperimentRun.completed_at <= EXPERIMENT_RUN_TS_SENTINEL,
                    ExperimentRun.completed_at.is_(None),
                ),
            )
        )

        rows = await self.session.execute(stmt)
        totals = {project_id: 0 for project_id in project_ids}
        for row in rows:
            project_id = str(row.ais_project_id)
            if project_id not in totals:
                continue
            totals[project_id] += _gpu_duration_seconds_for_range(
                started_at=row.started_at,
                completed_at=row.completed_at,
                status=row.experiment_run_status,
                gpu_num=row.gpu_num,
                instances=row.instances,
                range_start=resolved_start,
                range_end=resolved_end,
                now=resolved_now,
            )
        return totals

    async def get_status_distribution(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """聚合实验运行的状态分布: [{status, count}]"""
        public_status = case(
            (
                ExperimentRun.experiment_run_status.in_(
                    [int(ExperimentRunStatus.QUEUED), int(ExperimentRunStatus.DISPATCHING)]
                ),
                int(ExperimentRunStatus.WAITING),
            ),
            else_=ExperimentRun.experiment_run_status,
        )
        stmt = select(
            public_status.label("status"),
            func.count().label("count"),
        )
        if date_from:
            stmt = stmt.where(ExperimentRun.created_at >= date_from)
        if date_to:
            stmt = stmt.where(ExperimentRun.created_at < date_to)
        stmt = stmt.group_by(public_status)
        rows = await self.session.execute(stmt)
        return [{"status": r.status, "count": r.count} for r in rows]

    async def get_daily_trend(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        按天聚合实验 Run 创建数量，每天各状态计数 + GPU 时长。
        GPU 时长按实际运行时间分摊到各日历天（解决跨天实验问题）。
        返回 [{date, waiting, running, completed, failed, stopped, total, total_gpu_duration_sec}]
        date_from / date_to 格式: "YYYY-MM-DD"
        """
        has_valid_ts = and_(
            ExperimentRun.started_at > EXPERIMENT_RUN_TS_SENTINEL,
            ExperimentRun.completed_at > EXPERIMENT_RUN_TS_SENTINEL,
            ExperimentRun.completed_at >= ExperimentRun.started_at,
        )
        gpu_num_col = func.coalesce(
            func.json_extract(ExperimentRun.experiment_run_metadata, text("'$.gpu_num'")),
            literal_column("0"),
        )
        instances_col = func.coalesce(
            func.json_extract(ExperimentRun.experiment_run_metadata, text("'$.instances'")),
            literal_column("1"),
        )

        stmt = (
            select(
                ExperimentRun.id,
                ExperimentRun.created_at,
                ExperimentRun.started_at,
                ExperimentRun.completed_at,
                ExperimentRun.experiment_run_status,
                gpu_num_col.label("gpu_num"),
                instances_col.label("instances"),
            )
            .where(has_valid_ts)
        )
        if date_from:
            stmt = stmt.where(ExperimentRun.created_at >= date_from)
        if date_to:
            stmt = stmt.where(ExperimentRun.created_at < date_to)

        rows = await self.session.execute(stmt)

        daily: Dict[str, Dict[str, int]] = {}
        for r in rows:
            started = r.started_at
            completed = r.completed_at
            gpu_num = int(r.gpu_num or 0)
            instances = int(r.instances or 1)

            # Count this run in its created_at day
            created_date = str(r.created_at.date())
            if created_date not in daily:
                daily[created_date] = {"waiting": 0, "running": 0, "completed": 0, "failed": 0, "stopped": 0, "total": 0, "total_gpu_duration_sec": 0}

            public_status = _public_status_for_stats(r.experiment_run_status)
            status_key = STATUS_KEY_BY_PUBLIC_STATUS.get(public_status, "stopped")
            daily[created_date][status_key] = daily[created_date].get(status_key, 0) + 1
            daily[created_date]["total"] += 1

            # Split GPU duration across calendar days
            for date_str, gpu_sec in _split_gpu_duration_by_day(started, completed, gpu_num, instances).items():
                if date_str not in daily:
                    daily[date_str] = {"waiting": 0, "running": 0, "completed": 0, "failed": 0, "stopped": 0, "total": 0, "total_gpu_duration_sec": 0}
                daily[date_str]["total_gpu_duration_sec"] += gpu_sec

        return [{"date": d, **counts} for d, counts in sorted(daily.items())]

    async def get_creator_stats(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        按 creator 聚合: 实验数量、各状态计数、总时长(秒)、总GPU时长(秒)。
        总时长 = SUM(TIMESTAMPDIFF(SECOND, started_at, completed_at))（仅两值都非空的行）
        总GPU时长 = SUM(wall_time * gpu_num * instances)，从 experiment_run_metadata JSON 提取
        """
        wall_time_expr = func.timestampdiff(
            literal_column("SECOND"),
            ExperimentRun.started_at,
            ExperimentRun.completed_at,
        )
        has_valid_ts = and_(
            ExperimentRun.started_at > EXPERIMENT_RUN_TS_SENTINEL,
            ExperimentRun.completed_at > EXPERIMENT_RUN_TS_SENTINEL,
            ExperimentRun.completed_at >= ExperimentRun.started_at,
        )
        gpu_num_expr = func.coalesce(
            func.json_extract(ExperimentRun.experiment_run_metadata, text("'$.gpu_num'")),
            literal_column("0"),
        )
        instances_expr = func.coalesce(
            func.json_extract(ExperimentRun.experiment_run_metadata, text("'$.instances'")),
            literal_column("1"),
        )
        stmt = (
            select(
                ExperimentRun.creator,
                func.count().label("total"),
                func.sum(case((ExperimentRun.experiment_run_status.in_(WAITING_LIKE_STATUSES), 1), else_=0)).label("status_0"),
                *[
                    func.sum(case((ExperimentRun.experiment_run_status == s, 1), else_=0)).label(f"status_{s}")
                    for s in VISIBLE_STATUS_VALUES
                ],
                func.sum(
                    case(
                        (has_valid_ts, wall_time_expr),
                        else_=0,
                    )
                ).label("total_duration_sec"),
                func.sum(
                    case(
                        (
                            has_valid_ts,
                            wall_time_expr * gpu_num_expr * instances_expr,
                        ),
                        else_=0,
                    )
                ).label("total_gpu_duration_sec"),
            )
        )
        if date_from:
            stmt = stmt.where(ExperimentRun.created_at >= date_from)
        if date_to:
            stmt = stmt.where(ExperimentRun.created_at < date_to)
        stmt = stmt.group_by(ExperimentRun.creator).order_by(func.count().desc())
        rows = await self.session.execute(stmt)
        return [
            {
                "creator": r.creator,
                "total": r.total,
                "status_0": r.status_0 or 0,
                "status_1": r.status_1 or 0,
                "status_2": r.status_2 or 0,
                "status_3": r.status_3 or 0,
                "status_4": r.status_4 or 0,
                "total_duration_sec": int(r.total_duration_sec or 0),
                "total_gpu_duration_sec": int(r.total_gpu_duration_sec or 0),
            }
            for r in rows
        ]

    async def get_team_stats(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        按 creator 对应的用户 team 聚合，列与 creator stats 保持一致。
        creator 兼容当前写入的 email 和历史可能存在的 user_name。
        未匹配用户或 team 为空时保留为 None，不归到 Others。
        """
        team_expr = func.nullif(User.team, literal_column("''"))
        wall_time_expr = func.timestampdiff(
            literal_column("SECOND"),
            ExperimentRun.started_at,
            ExperimentRun.completed_at,
        )
        has_valid_ts = and_(
            ExperimentRun.started_at > EXPERIMENT_RUN_TS_SENTINEL,
            ExperimentRun.completed_at > EXPERIMENT_RUN_TS_SENTINEL,
            ExperimentRun.completed_at >= ExperimentRun.started_at,
        )
        gpu_num_expr = func.coalesce(
            func.json_extract(ExperimentRun.experiment_run_metadata, text("'$.gpu_num'")),
            literal_column("0"),
        )
        instances_expr = func.coalesce(
            func.json_extract(ExperimentRun.experiment_run_metadata, text("'$.instances'")),
            literal_column("1"),
        )
        stmt = (
            select(
                team_expr.label("team"),
                func.count().label("total"),
                func.sum(case((ExperimentRun.experiment_run_status.in_(WAITING_LIKE_STATUSES), 1), else_=0)).label("status_0"),
                *[
                    func.sum(case((ExperimentRun.experiment_run_status == s, 1), else_=0)).label(f"status_{s}")
                    for s in VISIBLE_STATUS_VALUES
                ],
                func.sum(case((has_valid_ts, wall_time_expr), else_=0)).label("total_duration_sec"),
                func.sum(
                    case(
                        (
                            has_valid_ts,
                            wall_time_expr * gpu_num_expr * instances_expr,
                        ),
                        else_=0,
                    )
                ).label("total_gpu_duration_sec"),
            )
            .join(
                User,
                or_(
                    func.lower(ExperimentRun.creator) == User.email,
                    ExperimentRun.creator == User.user_name,
                ),
                isouter=True,
            )
        )
        if date_from:
            stmt = stmt.where(ExperimentRun.created_at >= date_from)
        if date_to:
            stmt = stmt.where(ExperimentRun.created_at < date_to)
        stmt = stmt.group_by(team_expr).order_by(func.count().desc())
        rows = await self.session.execute(stmt)
        return [
            {
                "team": r.team,
                "total": r.total,
                "status_0": r.status_0 or 0,
                "status_1": r.status_1 or 0,
                "status_2": r.status_2 or 0,
                "status_3": r.status_3 or 0,
                "status_4": r.status_4 or 0,
                "total_duration_sec": int(r.total_duration_sec or 0),
                "total_gpu_duration_sec": int(r.total_gpu_duration_sec or 0),
            }
            for r in rows
        ]

    async def get_framework_stats(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        按 display_name + framework_type 聚合：总 Run 数量 + Completed 数量。
        通过 entrypoint_id LEFT JOIN compass_frameworks 获取 display_name / framework_type。
        """
        stmt = (
            select(
                func.coalesce(Framework.name, literal_column("'(unknown)'")).label("display_name"),
                func.coalesce(func.nullif(Framework.type, literal_column("''")), literal_column("'?'")).label("framework_type"),
                func.count().label("total"),
                func.sum(case((ExperimentRun.experiment_run_status == int(ExperimentRunStatus.COMPLETED), 1), else_=0)).label("completed"),
            )
            .join(Framework, ExperimentRun.entrypoint_id == Framework.id, isouter=True)
        )
        if date_from:
            stmt = stmt.where(ExperimentRun.created_at >= date_from)
        if date_to:
            stmt = stmt.where(ExperimentRun.created_at < date_to)
        stmt = stmt.group_by(Framework.name, Framework.type).order_by(func.count().desc())
        rows = await self.session.execute(stmt)
        return [
            {
                "framework_name": f"{r.display_name} / {r.framework_type}",
                "total": r.total,
                "completed": r.completed or 0,
            }
            for r in rows
        ]

    async def get_model_stats(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        按 base model 聚合：实验数量、各状态计数、总时长(秒)、总GPU时长(秒)。
        model_name 取 base_model_snapshot 第一个元素的 model_repo_name，
        回退到 name，再回退到 '(unknown)'。
        """
        model_name_expr = func.coalesce(
            func.nullif(
                func.json_unquote(func.json_extract(ExperimentRun.base_model_snapshot, text("'$[0].model_repo_name'"))),
                text("'null'"),
            ),
            func.nullif(
                func.json_unquote(func.json_extract(ExperimentRun.base_model_snapshot, text("'$[0].name'"))),
                text("'null'"),
            ),
            literal_column("'(unknown)'"),
        )

        wall_time_expr = func.timestampdiff(
            literal_column("SECOND"),
            ExperimentRun.started_at,
            ExperimentRun.completed_at,
        )
        has_valid_ts = and_(
            ExperimentRun.started_at > EXPERIMENT_RUN_TS_SENTINEL,
            ExperimentRun.completed_at > EXPERIMENT_RUN_TS_SENTINEL,
            ExperimentRun.completed_at >= ExperimentRun.started_at,
        )
        gpu_num_expr = func.coalesce(
            func.json_extract(ExperimentRun.experiment_run_metadata, text("'$.gpu_num'")),
            literal_column("0"),
        )
        instances_expr = func.coalesce(
            func.json_extract(ExperimentRun.experiment_run_metadata, text("'$.instances'")),
            literal_column("1"),
        )

        stmt = select(
            model_name_expr.label("model_name"),
            func.count().label("total"),
            func.sum(case((ExperimentRun.experiment_run_status.in_(WAITING_LIKE_STATUSES), 1), else_=0)).label("status_0"),
            *[
                func.sum(case((ExperimentRun.experiment_run_status == s, 1), else_=0)).label(f"status_{s}")
                for s in VISIBLE_STATUS_VALUES
            ],
            func.sum(case((has_valid_ts, wall_time_expr), else_=0)).label("total_duration_sec"),
            func.sum(
                case((has_valid_ts, wall_time_expr * gpu_num_expr * instances_expr), else_=0)
            ).label("total_gpu_duration_sec"),
        )
        if date_from:
            stmt = stmt.where(ExperimentRun.created_at >= date_from)
        if date_to:
            stmt = stmt.where(ExperimentRun.created_at < date_to)
        stmt = stmt.group_by(model_name_expr).order_by(func.count().desc())
        rows = await self.session.execute(stmt)
        return [
            {
                "model_name": r.model_name,
                "total": r.total,
                "status_0": r.status_0 or 0,
                "status_1": r.status_1 or 0,
                "status_2": r.status_2 or 0,
                "status_3": r.status_3 or 0,
                "status_4": r.status_4 or 0,
                "total_duration_sec": int(r.total_duration_sec or 0),
                "total_gpu_duration_sec": int(r.total_gpu_duration_sec or 0),
            }
            for r in rows
        ]

    async def get_eval_coverage(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> Dict[str, int]:
        """已完成实验的评测覆盖率: {evaluated, unevaluated}"""
        sub = (
            select(
                ExperimentRun.id,
                func.count(EvaluateTask.id).label("eval_count"),
            )
            .outerjoin(ModelVersion, ModelVersion.experiment_run_id == ExperimentRun.id)
            .outerjoin(EvaluateTask, EvaluateTask.model_version_id == ModelVersion.id)
            .where(ExperimentRun.experiment_run_status == 2)
        )
        if date_from:
            sub = sub.where(ExperimentRun.created_at >= date_from)
        if date_to:
            sub = sub.where(ExperimentRun.created_at < date_to)
        sub = sub.group_by(ExperimentRun.id).subquery()
        stmt = select(
            func.sum(case((sub.c.eval_count > 0, 1), else_=0)).label("evaluated"),
            func.sum(case((sub.c.eval_count == 0, 1), else_=0)).label("unevaluated"),
        ).select_from(sub)
        row = (await self.session.execute(stmt)).one()
        return {
            "evaluated": int(row.evaluated or 0),
            "unevaluated": int(row.unevaluated or 0),
        }

    async def get_creator_eval_stats(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """按 creator 聚合已完成实验的评测覆盖"""
        id_name_expr = func.concat(ExperimentRun.id, literal_column("':'"), ExperimentRun.experiment_run_name)
        sub = (
            select(
                ExperimentRun.id.label("run_id"),
                ExperimentRun.creator,
                id_name_expr.label("id_name"),
                func.count(EvaluateTask.id).label("eval_count"),
            )
            .outerjoin(ModelVersion, ModelVersion.experiment_run_id == ExperimentRun.id)
            .outerjoin(EvaluateTask, EvaluateTask.model_version_id == ModelVersion.id)
            .where(ExperimentRun.experiment_run_status == 2)
        )
        if date_from:
            sub = sub.where(ExperimentRun.created_at >= date_from)
        if date_to:
            sub = sub.where(ExperimentRun.created_at < date_to)
        sub = sub.group_by(ExperimentRun.id, ExperimentRun.creator, id_name_expr).subquery()
        stmt = (
            select(
                sub.c.creator,
                func.sum(case((sub.c.eval_count > 0, 1), else_=0)).label("evaluated"),
                func.sum(case((sub.c.eval_count == 0, 1), else_=0)).label("unevaluated"),
                func.group_concat(case((sub.c.eval_count > 0, sub.c.id_name), else_=None)).label("evaluated_runs"),
                func.group_concat(case((sub.c.eval_count == 0, sub.c.id_name), else_=None)).label("unevaluated_runs"),
            )
            .group_by(sub.c.creator)
        )
        rows = await self.session.execute(stmt)
        def _parse_runs(raw: str | None) -> list[dict]:
            if not raw:
                return []
            result = []
            for item in raw.split(","):
                parts = item.split(":", 1)
                result.append({"id": int(parts[0]), "name": parts[1] if len(parts) > 1 else parts[0]})
            return result
        return [
            {
                "creator": r.creator,
                "evaluated": int(r.evaluated or 0),
                "unevaluated": int(r.unevaluated or 0),
                "evaluated_runs": _parse_runs(r.evaluated_runs),
                "unevaluated_runs": _parse_runs(r.unevaluated_runs),
            }
            for r in rows
        ]

    async def get_team_eval_stats(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """按 team 聚合已完成实验的评测覆盖"""
        team_expr = func.nullif(User.team, literal_column("''"))
        id_name_expr = func.concat(ExperimentRun.id, literal_column("':'"), ExperimentRun.experiment_run_name)
        sub = (
            select(
                ExperimentRun.id.label("run_id"),
                team_expr.label("team"),
                id_name_expr.label("id_name"),
                func.count(EvaluateTask.id).label("eval_count"),
            )
            .join(User, or_(func.lower(ExperimentRun.creator) == User.email, ExperimentRun.creator == User.user_name), isouter=True)
            .outerjoin(ModelVersion, ModelVersion.experiment_run_id == ExperimentRun.id)
            .outerjoin(EvaluateTask, EvaluateTask.model_version_id == ModelVersion.id)
            .where(ExperimentRun.experiment_run_status == 2)
        )
        if date_from:
            sub = sub.where(ExperimentRun.created_at >= date_from)
        if date_to:
            sub = sub.where(ExperimentRun.created_at < date_to)
        sub = sub.group_by(ExperimentRun.id, team_expr, id_name_expr).subquery()
        stmt = (
            select(
                sub.c.team,
                func.sum(case((sub.c.eval_count > 0, 1), else_=0)).label("evaluated"),
                func.sum(case((sub.c.eval_count == 0, 1), else_=0)).label("unevaluated"),
                func.group_concat(case((sub.c.eval_count > 0, sub.c.id_name), else_=None)).label("evaluated_runs"),
                func.group_concat(case((sub.c.eval_count == 0, sub.c.id_name), else_=None)).label("unevaluated_runs"),
            )
            .group_by(sub.c.team)
        )
        rows = await self.session.execute(stmt)
        def _parse_runs(raw: str | None) -> list[dict]:
            if not raw:
                return []
            result = []
            for item in raw.split(","):
                parts = item.split(":", 1)
                result.append({"id": int(parts[0]), "name": parts[1] if len(parts) > 1 else parts[0]})
            return result
        return [
            {
                "team": r.team,
                "evaluated": int(r.evaluated or 0),
                "unevaluated": int(r.unevaluated or 0),
                "evaluated_runs": _parse_runs(r.evaluated_runs),
                "unevaluated_runs": _parse_runs(r.unevaluated_runs),
            }
            for r in rows
        ]

    async def get_model_eval_stats(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """按 base model 聚合已完成实验的评测覆盖"""
        model_name_expr = func.coalesce(
            func.nullif(func.json_unquote(func.json_extract(ExperimentRun.base_model_snapshot, text("'$[0].model_repo_name'"))), text("'null'")),
            func.nullif(func.json_unquote(func.json_extract(ExperimentRun.base_model_snapshot, text("'$[0].name'"))), text("'null'")),
            literal_column("'(unknown)'"),
        )
        id_name_expr = func.concat(ExperimentRun.id, literal_column("':'"), ExperimentRun.experiment_run_name)
        sub = (
            select(
                ExperimentRun.id.label("run_id"),
                model_name_expr.label("model_name"),
                id_name_expr.label("id_name"),
                func.count(EvaluateTask.id).label("eval_count"),
            )
            .outerjoin(ModelVersion, ModelVersion.experiment_run_id == ExperimentRun.id)
            .outerjoin(EvaluateTask, EvaluateTask.model_version_id == ModelVersion.id)
            .where(ExperimentRun.experiment_run_status == 2)
        )
        if date_from:
            sub = sub.where(ExperimentRun.created_at >= date_from)
        if date_to:
            sub = sub.where(ExperimentRun.created_at < date_to)
        sub = sub.group_by(ExperimentRun.id, model_name_expr, id_name_expr).subquery()
        stmt = (
            select(
                sub.c.model_name,
                func.sum(case((sub.c.eval_count > 0, 1), else_=0)).label("evaluated"),
                func.sum(case((sub.c.eval_count == 0, 1), else_=0)).label("unevaluated"),
                func.group_concat(case((sub.c.eval_count > 0, sub.c.id_name), else_=None)).label("evaluated_runs"),
                func.group_concat(case((sub.c.eval_count == 0, sub.c.id_name), else_=None)).label("unevaluated_runs"),
            )
            .group_by(sub.c.model_name)
        )
        rows = await self.session.execute(stmt)
        def _parse_runs(raw: str | None) -> list[dict]:
            if not raw:
                return []
            result = []
            for item in raw.split(","):
                parts = item.split(":", 1)
                result.append({"id": int(parts[0]), "name": parts[1] if len(parts) > 1 else parts[0]})
            return result
        return [
            {
                "model_name": r.model_name,
                "evaluated": int(r.evaluated or 0),
                "unevaluated": int(r.unevaluated or 0),
                "evaluated_runs": _parse_runs(r.evaluated_runs),
                "unevaluated_runs": _parse_runs(r.unevaluated_runs),
            }
            for r in rows
        ]
