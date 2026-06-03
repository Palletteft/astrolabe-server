from typing import Any, Dict, List, Optional, Sequence, Tuple
from sqlalchemy import distinct, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db.models.framework import Framework
from app.infra.db.models.experiment_run import ExperimentRun
from app.infra.db.models.evaluate_task import EvaluateTask


class FrameworkRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, framework_id: int) -> Optional[Framework]:
        """根据主键ID获取框架"""
        result = await self.session.execute(
            select(Framework).where(Framework.id == framework_id)
        )
        return result.scalar_one_or_none()

    async def list_all(
        self,
        page: int = 1,
        page_size: int = 20,
        search: Optional[str] = None,
        type: Optional[str] = None,
        usage: Optional[str] = None,
        framework_name: Optional[str] = None,
        ais_project_id: Optional[str] = None,
        owner: Optional[str] = None,
    ) -> Tuple[Sequence[Framework], int]:
        """分页查询框架列表"""
        stmt = select(Framework)
        count_stmt = select(func.count()).select_from(Framework)

        if search:
            like_pattern = f"%{search}%"
            stmt = stmt.where(Framework.name.like(like_pattern))
            count_stmt = count_stmt.where(Framework.name.like(like_pattern))

        if type:
            stmt = stmt.where(Framework.type == type)
            count_stmt = count_stmt.where(Framework.type == type)

        if usage:
            stmt = stmt.where(Framework.usage == usage)
            count_stmt = count_stmt.where(Framework.usage == usage)

        if framework_name:
            stmt = stmt.where(Framework.framework_name == framework_name)
            count_stmt = count_stmt.where(Framework.framework_name == framework_name)

        if ais_project_id:
            stmt = stmt.where(Framework.ais_project_id == ais_project_id)
            count_stmt = count_stmt.where(Framework.ais_project_id == ais_project_id)

        if owner:
            stmt = stmt.where(Framework.owner == owner)
            count_stmt = count_stmt.where(Framework.owner == owner)

        total_result = await self.session.execute(count_stmt)
        total = total_result.scalar_one()

        offset = (page - 1) * page_size
        stmt = stmt.order_by(Framework.created_at.desc()).limit(page_size).offset(offset)
        result = await self.session.execute(stmt)
        items = result.scalars().all()

        return items, total

    async def list_distinct_framework_names(self, usage: Optional[str] = None) -> List[str]:
        """按 usage 查询去重的 framework_name 列表（一级下拉框）"""
        stmt = select(distinct(Framework.framework_name))
        if usage:
            stmt = stmt.where(Framework.usage == usage)
        stmt = stmt.order_by(Framework.framework_name)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def list_by_usage_and_framework_name(
        self, usage: str, framework_name: str
    ) -> Sequence[Framework]:
        """按 usage + framework_name 查询所有版本（二级下拉框）"""
        result = await self.session.execute(
            select(Framework)
            .where(Framework.usage == usage, Framework.framework_name == framework_name)
            .order_by(Framework.version.desc())
        )
        return result.scalars().all()

    async def list_by_type_and_framework_name(
            self, framework_type: str, framework_name: str
    ) -> Sequence[Framework]:
        result = await self.session.execute(
            select(Framework)
            .where(Framework.type == framework_type, Framework.framework_name == framework_name)
            .order_by(Framework.version.desc())
        )
        return result.scalars().all()

    async def count_by_framework_name(self, framework_name: str) -> int:
        """统计某个 framework_name 的记录数"""
        result = await self.session.execute(
            select(func.count()).select_from(Framework).where(
                Framework.framework_name == framework_name
            )
        )
        return result.scalar_one()

    async def create(self, framework: Framework) -> Framework:
        """创建框架"""
        self.session.add(framework)
        await self.session.commit()
        await self.session.refresh(framework)
        return framework

    async def update_by_id(self, framework_id: int, update_data: dict) -> Optional[Framework]:
        """按主键ID更新框架"""
        framework = await self.get_by_id(framework_id)
        if framework is None:
            return None

        for key, value in update_data.items():
            if hasattr(framework, key):
                setattr(framework, key, value)

        self.session.add(framework)
        await self.session.commit()
        await self.session.refresh(framework)
        return framework

    async def delete_by_id(self, framework_id: int) -> bool:
        """按主键ID删除框架"""
        framework = await self.get_by_id(framework_id)
        if framework is None:
            return False
        await self.session.delete(framework)
        await self.session.commit()
        return True

    async def get_by_framework_name_and_type(
        self,
        framework_name: str,
        framework_type: str,
        version: Optional[str] = None,
    ) -> Optional[Framework]:
        """根据 framework_name + type（+ 可选 version）获取 Framework"""
        query = select(Framework).where(
            Framework.framework_name == framework_name,
            Framework.type == framework_type,
        )
        if version is not None:
            query = query.where(Framework.version == version)
        result = await self.session.execute(query)
        return result.scalar_one_or_none()

    async def get_by_ids(self, ids: List[int]) -> Dict[int, Framework]:
        """批量按主键 ID 获取 Framework，返回 {id: Framework}"""
        if not ids:
            return {}
        result = await self.session.execute(
            select(Framework).where(Framework.id.in_(ids))
        )
        return {fw.id: fw for fw in result.scalars()}

    # ── 统计查询（Overview Dashboard） ────────────────────────────

    async def get_overview_stats(self) -> Dict[str, Any]:
        """框架总览 KPI"""
        total = (await self.session.execute(
            select(func.count()).select_from(Framework)
        )).scalar_one()

        distinct_names = (await self.session.execute(
            select(func.count(distinct(Framework.framework_name)))
        )).scalar_one()

        distinct_types = (await self.session.execute(
            select(func.count(distinct(Framework.type)))
        )).scalar_one()

        return {
            "total_frameworks": total,
            "distinct_names": distinct_names,
            "distinct_types": distinct_types,
        }

    async def get_type_distribution(self) -> List[Dict[str, Any]]:
        """按 type (SFT/CPT/RL) 聚合"""
        stmt = (
            select(Framework.type, func.count().label("count"))
            .group_by(Framework.type)
            .order_by(func.count().desc())
        )
        rows = await self.session.execute(stmt)
        return [{"type": r.type, "count": r.count} for r in rows]

    async def get_usage_distribution(self) -> List[Dict[str, Any]]:
        """按 usage (Training/Inference) 聚合"""
        usage_bucket = func.coalesce(func.nullif(Framework.usage, ""), "Unspecified")
        stmt = (
            select(
                usage_bucket.label("usage"),
                func.count().label("count"),
            )
            .group_by(usage_bucket)
            .order_by(func.count().desc())
        )
        rows = await self.session.execute(stmt)
        return [{"usage": r.usage, "count": r.count} for r in rows]

    async def get_name_distribution(self) -> List[Dict[str, Any]]:
        """按 framework_name 聚合版本数"""
        stmt = (
            select(Framework.framework_name, func.count().label("count"))
            .group_by(Framework.framework_name)
            .order_by(func.count().desc())
        )
        rows = await self.session.execute(stmt)
        return [{"framework_name": r.framework_name, "count": r.count} for r in rows]

    async def get_experiment_run_usage(self) -> List[Dict[str, Any]]:
        """
        统计每个 framework 被多少 experiment_run 使用。
        ExperimentRun.entrypoint_id = Framework.id
        """
        stmt = (
            select(
                Framework.id.label("framework_id"),
                Framework.framework_name,
                Framework.type,
                func.count(ExperimentRun.id).label("run_count"),
            )
            .outerjoin(ExperimentRun, ExperimentRun.entrypoint_id == Framework.id)
            .group_by(Framework.id, Framework.framework_name, Framework.type)
            .order_by(func.count(ExperimentRun.id).desc())
        )
        rows = await self.session.execute(stmt)
        return [
            {
                "framework_id": r.framework_id,
                "framework_name": r.framework_name,
                "type": r.type,
                "run_count": r.run_count,
            }
            for r in rows
        ]

    async def get_eval_task_usage(self) -> List[Dict[str, Any]]:
        """
        统计每个 framework 被多少 evaluate_task 使用。
        EvaluateTask.framework_id = Framework.id
        """
        stmt = (
            select(
                Framework.id.label("framework_id"),
                Framework.framework_name,
                Framework.type,
                func.count(EvaluateTask.id).label("task_count"),
            )
            .outerjoin(EvaluateTask, EvaluateTask.framework_id == Framework.id)
            .group_by(Framework.id, Framework.framework_name, Framework.type)
            .order_by(func.count(EvaluateTask.id).desc())
        )
        rows = await self.session.execute(stmt)
        return [
            {
                "framework_id": r.framework_id,
                "framework_name": r.framework_name,
                "type": r.type,
                "task_count": r.task_count,
            }
            for r in rows
        ]

    async def get_combined_usage(self) -> List[Dict[str, Any]]:
        """
        合并 experiment_run + evaluation_task 统计，
        按 framework_name 聚合（同名可能有多个版本）。
        """
        exp_sub = (
            select(
                ExperimentRun.entrypoint_id.label("fid"),
                func.count().label("cnt"),
            )
            .group_by(ExperimentRun.entrypoint_id)
            .subquery("exp_sub")
        )
        eval_sub = (
            select(
                EvaluateTask.framework_id.label("fid"),
                func.count().label("cnt"),
            )
            .where(EvaluateTask.framework_id.isnot(None))
            .group_by(EvaluateTask.framework_id)
            .subquery("eval_sub")
        )

        stmt = (
            select(
                Framework.framework_name,
                Framework.type,
                Framework.usage,
                func.sum(func.coalesce(exp_sub.c.cnt, 0)).label("experiment_runs"),
                func.sum(func.coalesce(eval_sub.c.cnt, 0)).label("eval_tasks"),
            )
            .outerjoin(exp_sub, exp_sub.c.fid == Framework.id)
            .outerjoin(eval_sub, eval_sub.c.fid == Framework.id)
            .group_by(Framework.framework_name, Framework.type, Framework.usage)
            .order_by(
                (func.sum(func.coalesce(exp_sub.c.cnt, 0))
                 + func.sum(func.coalesce(eval_sub.c.cnt, 0))).desc()
            )
        )
        rows = await self.session.execute(stmt)
        return [
            {
                "framework_name": r.framework_name,
                "type": r.type,
                "usage": r.usage or "Unspecified",
                "experiment_runs": int(r.experiment_runs or 0),
                "eval_tasks": int(r.eval_tasks or 0),
            }
            for r in rows
        ]
