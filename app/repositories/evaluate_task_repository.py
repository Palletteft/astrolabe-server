"""评测任务仓库 — 聚合统计查询"""
import json
import logging
from collections import Counter
from typing import Any, Dict, List, Optional

from sqlalchemy import case, func, literal_column, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.evaluate_task import EVALUATE_TASK_COMPLETED_AT_PENDING, EvaluateTask
from app.schemas.evaluate import TaskStatus

logger = logging.getLogger(__name__)


class EvaluateTaskRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_status_distribution(self) -> List[Dict[str, Any]]:
        stmt = (
            select(
                EvaluateTask.task_status.label("status"),
                func.count().label("count"),
            )
            .group_by(EvaluateTask.task_status)
        )
        rows = await self.session.execute(stmt)
        return [{"status": r.status or "Unknown", "count": r.count} for r in rows]

    async def get_model_distribution(self) -> List[Dict[str, Any]]:
        stmt = (
            select(
                EvaluateTask.model_name,
                func.count().label("count"),
            )
            .group_by(EvaluateTask.model_name)
            .order_by(func.count().desc())
            .limit(20)
        )
        rows = await self.session.execute(stmt)
        return [{"model_name": r.model_name, "count": r.count} for r in rows]

    async def get_task_frequency(self) -> List[Dict[str, Any]]:
        """解析所有 task_list JSON 字段，统计各 benchmark 出现频率"""
        stmt = select(EvaluateTask.task_list)
        rows = await self.session.execute(stmt)
        counter: Counter = Counter()
        for (task_list_str,) in rows:
            if not task_list_str:
                continue
            try:
                tasks = json.loads(task_list_str)
                if isinstance(tasks, list):
                    for t in tasks:
                        name = t if isinstance(t, str) else (t.get("name") or t.get("task_name") or str(t))
                        counter[name] += 1
            except (json.JSONDecodeError, TypeError):
                continue
        return [
            {"task_name": name, "count": count}
            for name, count in counter.most_common(30)
        ]

    async def get_creation_trend(
        self,
        granularity: str = "day",
        model_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if granularity == "week":
            date_expr = func.date_format(EvaluateTask.created_at, "%x-W%v")
        elif granularity == "month":
            date_expr = func.date_format(EvaluateTask.created_at, "%Y-%m")
        else:
            date_expr = func.date(EvaluateTask.created_at)

        conditions = []
        if model_name:
            conditions.append(EvaluateTask.model_name == model_name)

        stmt = (
            select(
                date_expr.label("date"),
                func.count().label("count"),
            )
            .where(*conditions) if conditions else
            select(
                date_expr.label("date"),
                func.count().label("count"),
            )
        )
        stmt = stmt.group_by(literal_column("date")).order_by(literal_column("date"))

        rows = await self.session.execute(stmt)
        return [{"date": str(r.date), "count": r.count} for r in rows]

    async def get_kpi(self) -> Dict[str, Any]:
        """一次查询获取所有 KPI 指标"""
        stmt = select(
            func.count().label("total"),
            func.sum(case((EvaluateTask.task_status == "Completed", 1), else_=0)).label("completed"),
            func.sum(case((EvaluateTask.task_status == "Running", 1), else_=0)).label("running"),
            func.sum(case((EvaluateTask.task_status == "Failed", 1), else_=0)).label("failed"),
            func.avg(
                case(
                    (
                        EvaluateTask.completed_at > EVALUATE_TASK_COMPLETED_AT_PENDING,
                        func.timestampdiff(
                            literal_column("SECOND"),
                            EvaluateTask.created_at,
                            EvaluateTask.completed_at,
                        ),
                    ),
                    else_=None,
                )
            ).label("avg_duration_sec"),
        )
        row = (await self.session.execute(stmt)).one()
        total = row.total or 0
        completed = int(row.completed or 0)
        failed = int(row.failed or 0)
        done_total = completed + failed
        return {
            "total_tasks": total,
            "completed": completed,
            "running": int(row.running or 0),
            "failed": failed,
            "avg_duration_sec": round(float(row.avg_duration_sec or 0), 1),
            "success_rate": round(completed / done_total * 100, 1) if done_total > 0 else 0,
        }

    async def has_active_tasks_for_model_version(self, model_version_id: int) -> bool:
        """检查指定 model_version_id 是否有未完成的评测任务（Waiting/Running）"""
        active_statuses = (TaskStatus.WAITING.value, TaskStatus.RUNNING.value)
        stmt = (
            select(func.count())
            .select_from(EvaluateTask)
            .where(
                EvaluateTask.model_version_id == model_version_id,
                EvaluateTask.task_status.in_(active_statuses),
            )
        )
        result = await self.session.execute(stmt)
        return result.scalar_one() > 0

    async def get_completed_tasks_for_model_version(
        self, model_version_id: int,
    ) -> List[Dict[str, Any]]:
        """获取指定 model_version_id 的所有已完成评测任务的结果数据"""
        stmt = (
            select(
                EvaluateTask.id,
                EvaluateTask.name,
                EvaluateTask.created_at,
                EvaluateTask.task_result,
            )
            .where(
                EvaluateTask.model_version_id == model_version_id,
                EvaluateTask.task_status == TaskStatus.COMPLETED.value,
            )
            .order_by(EvaluateTask.created_at.desc())
        )
        result = await self.session.execute(stmt)
        return [
            {
                "id": r.id,
                "name": r.name,
                "created_at": r.created_at,
                "task_result": r.task_result,
            }
            for r in result
        ]

    async def get_all_model_names(self) -> List[str]:
        """返回所有出现过的 model_name（去重），用于前端下拉筛选"""
        stmt = (
            select(EvaluateTask.model_name)
            .distinct()
            .order_by(EvaluateTask.model_name)
        )
        rows = await self.session.execute(stmt)
        return [r[0] for r in rows if r[0]]
