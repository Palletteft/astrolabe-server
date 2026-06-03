"""Scheduled Task Repository"""
import logging
import time
from typing import List, Optional

from sqlalchemy import or_, select, update, delete, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.scheduled_task import ScheduledTask

logger = logging.getLogger(__name__)


class ScheduledTaskRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_all(self) -> List[ScheduledTask]:
        result = await self.session.execute(
            select(ScheduledTask).order_by(ScheduledTask.id.desc())
        )
        return list(result.scalars().all())

    async def get_by_id(self, task_id: int) -> Optional[ScheduledTask]:
        result = await self.session.execute(
            select(ScheduledTask).where(ScheduledTask.id == task_id)
        )
        return result.scalar_one_or_none()

    async def get_by_name(self, task_name: str) -> Optional[ScheduledTask]:
        result = await self.session.execute(
            select(ScheduledTask).where(ScheduledTask.task_name == task_name)
        )
        return result.scalar_one_or_none()

    async def create(self, task: ScheduledTask) -> ScheduledTask:
        self.session.add(task)
        await self.session.flush()
        await self.session.refresh(task)
        return task

    async def update_fields(self, task_id: int, **kwargs) -> bool:
        kwargs["mtime"] = int(time.time())
        result = await self.session.execute(
            update(ScheduledTask).where(ScheduledTask.id == task_id).values(**kwargs)
        )
        return result.rowcount > 0

    async def delete_task(self, task_id: int) -> bool:
        result = await self.session.execute(
            delete(ScheduledTask).where(ScheduledTask.id == task_id)
        )
        return result.rowcount > 0

    async def get_due_tasks(self, now: int, env_tag: str = "") -> List[ScheduledTask]:
        """Query enabled tasks that are due and not already running (unless expired).

        Only returns tasks whose ``COALESCE(env_tag, '')`` exactly matches *env_tag*.
        认领侧应传入 ``scheduler_claim_env_tag()``：仅 ``environment`` 为 test/live 时与库内
        test/live 任务对齐；本地未声明环境时为 ``__local__``，避免误抢共享库任务。
        """
        result = await self.session.execute(
            select(ScheduledTask).where(
                ScheduledTask.enabled == 1,
                ScheduledTask.next_run_at <= now,
                or_(
                    ScheduledTask.last_run_status != "running",
                    ScheduledTask.last_run_at < now - ScheduledTask.timeout_seconds,
                ),
                text("COALESCE(env_tag, '') = :env_tag"),
            ).params(env_tag=env_tag).order_by(ScheduledTask.next_run_at)
        )
        tasks = list(result.scalars().all())

        if not tasks:
            # Diagnostic: find enabled+due rows that ORM should have returned but didn't.
            # Rows that are still within their running-timeout window are legitimately
            # excluded by ORM — only log when we see rows that are past their timeout
            # (staleness > timeout_seconds), which indicates a genuine stale-snapshot bug.
            diag = await self.session.execute(
                text("""
                    SELECT id, task_name, enabled, next_run_at, last_run_status,
                           last_run_at, timeout_seconds, executor_node, env_tag,
                           :now - last_run_at AS staleness_sec
                    FROM compass_admin_scheduled_task
                    WHERE enabled = 1 AND next_run_at <= :now
                      AND COALESCE(env_tag, '') = :env_tag
                      AND last_run_status = 'running'
                      AND last_run_at < :now - timeout_seconds
                """),
                {"now": now, "env_tag": env_tag},
            )
            rows = diag.fetchall()
            if rows:
                logger.warning(
                    "get_due_tasks ORM=0 but raw SQL found %d timed-out running row(s) "
                    "(possible stale snapshot): %s",
                    len(rows),
                    [
                        {
                            "id": r.id,
                            "task": r.task_name,
                            "staleness_sec": r.staleness_sec,
                            "timeout_sec": r.timeout_seconds,
                            "executor_node": r.executor_node,
                            "env_tag": r.env_tag,
                        }
                        for r in rows
                    ],
                )

        return tasks

    async def try_claim_task(self, task_id: int, timeout_seconds: int,
                              executor_node: str = "", env_tag: str = "") -> bool:
        """Atomically claim a task via UPDATE WHERE — acts as a distributed lock.

        Sets *executor_node* on the row so it's easy to trace which host ran the task.
        Only claims tasks whose ``COALESCE(env_tag, '')`` exactly matches *env_tag*.
        """
        now = int(time.time())
        expired_threshold = now - timeout_seconds
        result = await self.session.execute(
            text("""
                UPDATE compass_admin_scheduled_task
                SET last_run_status = 'running', last_run_at = :now, mtime = :now,
                    executor_node = :executor_node
                WHERE id = :tid
                  AND enabled = 1
                  AND (last_run_status != 'running'
                       OR last_run_at < :expired)
                  AND COALESCE(env_tag, '') = :env_tag
            """),
            {"tid": task_id, "now": now, "expired": expired_threshold,
             "executor_node": executor_node, "env_tag": env_tag},
        )
        return result.rowcount > 0

