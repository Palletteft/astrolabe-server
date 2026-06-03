"""Scheduled Task 业务逻辑层"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppException
from app.infra.dataset_background_environment import scheduled_task_write_env_tag
from app.infra.db.models.scheduled_task import ScheduledTask
from app.repositories.scheduled_task_repository import ScheduledTaskRepository
from app.schemas.scheduled_task import (
    CreateScheduledTaskRequest,
    UpdateScheduledTaskRequest,
    ScheduledTaskItem,
)
from app.services.task_registry import get_task_function, list_registered_functions
from app.services.task_scheduler import compute_next_run_at

logger = logging.getLogger(__name__)


class ScheduledTaskService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self._repo = ScheduledTaskRepository(session)

    async def list_tasks(self) -> List[ScheduledTaskItem]:
        rows = await self._repo.list_all()
        return [self._to_item(r) for r in rows]

    async def submit_task(
        self,
        *,
        task_name: str,
        task_function: str,
        task_type: str = "general",
        description: str = "",
        schedule_type: str = "once",
        schedule_value: str = "0",
        task_payload: Optional[Dict[str, Any]] = None,
        timeout_seconds: int = 90,
        env_tag: str = "",
        created_by: str = "system",
        skip_if_succeeded: bool = False,
    ) -> bool:
        """Upsert a task: insert if new, or reset to runnable state if already exists.

        If skip_if_succeeded=True, tasks that already succeeded (enabled=0,
        status='success') or are currently running are left untouched.

        This is the preferred way for internal code to enqueue a task.
        The caller is responsible for committing the session.

        Returns True if a task was actually created or re-enabled, False if
        the call was a no-op due to skip_if_succeeded.
        """
        now = int(time.time())
        existing = await self._repo.get_by_name(task_name)
        if existing is None:
            task = ScheduledTask(
                task_name=task_name,
                task_type=task_type,
                task_description=description or None,
                task_function=task_function,
                schedule_type=schedule_type,
                schedule_value=schedule_value,
                task_payload=task_payload,
                enabled=1,
                timeout_seconds=timeout_seconds,
                max_retries=0,
                last_run_at=0,
                last_run_status="",
                last_run_duration_ms=0,
                next_run_at=now,
                executor_node="",
                env_tag=env_tag or "",
                created_by=created_by,
                ctime=now,
                mtime=now,
            )
            await self._repo.create(task)
            return True
        else:
            if skip_if_succeeded and (
                (existing.enabled == 0 and existing.last_run_status == "success")
                or existing.last_run_status == "running"
            ):
                return False
            await self._repo.update_fields(
                existing.id,
                task_payload=task_payload,
                enabled=1,
                next_run_at=now,
                env_tag=env_tag or "",
                last_run_status="",
                last_error=None,
            )
            return True

    async def create_task(
        self, req: CreateScheduledTaskRequest, requestor: str,
    ) -> ScheduledTaskItem:
        if get_task_function(req.task_function) is None:
            raise AppException(
                f"Unknown task function: {req.task_function}", status_code=400,
            )
        existing = await self._repo.get_by_name(req.task_name)
        if existing is not None:
            raise AppException(
                f"Task name already exists: {req.task_name}", status_code=409,
            )
        now = int(time.time())
        next_run = compute_next_run_at(req.schedule_type, req.schedule_value, now)
        task = ScheduledTask(
            task_name=req.task_name,
            task_type=req.task_type,
            task_description=req.description or None,
            task_function=req.task_function,
            schedule_type=req.schedule_type,
            schedule_value=req.schedule_value,
            task_payload=req.task_payload,
            enabled=req.enabled,
            timeout_seconds=req.timeout_seconds,
            max_retries=req.max_retries,
            last_run_at=0,
            last_run_status="",
            last_run_duration_ms=0,
            next_run_at=next_run if next_run is not None else now,
            executor_node="",
            env_tag=scheduled_task_write_env_tag(),
            created_by=requestor,
            ctime=now,
            mtime=now,
        )
        task = await self._repo.create(task)
        return self._to_item(task)

    async def update_task(
        self, task_id: int, req: UpdateScheduledTaskRequest,
    ) -> ScheduledTaskItem:
        task = await self._repo.get_by_id(task_id)
        if task is None:
            raise AppException("Task not found", status_code=404)

        data = req.model_dump(exclude_unset=True)
        updates: dict = {}
        if "description" in data and data["description"] is not None:
            updates["task_description"] = data.pop("description")
        if "task_payload" in data:
            updates["task_payload"] = data.pop("task_payload")
        for field in (
            "task_type", "schedule_type", "schedule_value",
            "enabled", "timeout_seconds", "max_retries",
        ):
            if field in data and data[field] is not None:
                updates[field] = data[field]

        stype = updates.get("schedule_type", task.schedule_type)
        sval = updates.get("schedule_value", task.schedule_value)
        if "schedule_type" in updates or "schedule_value" in updates:
            nr = compute_next_run_at(stype, sval, int(time.time()))
            updates["next_run_at"] = nr if nr is not None else 0

        if updates:
            await self._repo.update_fields(task_id, **updates)
            await self.session.commit()

        updated = await self._repo.get_by_id(task_id)
        return self._to_item(updated)

    async def delete_task(self, task_id: int) -> None:
        task = await self._repo.get_by_id(task_id)
        if task is None:
            raise AppException("Task not found", status_code=404)
        await self._repo.delete_task(task_id)

    async def trigger_task(self, task_id: int, requestor: str = "") -> None:
        """Re-enable the task and set next_run_at to now so the scheduler picks it up immediately."""
        task = await self._repo.get_by_id(task_id)
        if task is None:
            raise AppException("Task not found", status_code=404)
        if get_task_function(task.task_function) is None:
            raise AppException(
                f"Task function not registered: {task.task_function}", status_code=400,
            )
        if task.last_run_status == "running":
            raise AppException("Task is already running", status_code=409)
        now = int(time.time())
        updates: dict = {
            "enabled": 1,
            "next_run_at": now,
            "last_run_status": "",
            "last_error": None,
        }
        # 历史行 env_tag 为空时，test/live 调度器无法认领；触发重跑时对齐当前写入规则。
        if not (task.env_tag or "").strip():
            updates["env_tag"] = scheduled_task_write_env_tag()
        await self._repo.update_fields(task_id, **updates)
        logger.info(
            "SCHEDULED_TASK_TRACE event=manual_trigger task_name=%s id=%d function=%s "
            "requestor=%s old_next_run_at=%s old_last_run_at=%s old_status=%s "
            "new_next_run_at=%d env_tag=%r",
            task.task_name, task.id, task.task_function,
            requestor or "unknown",
            task.next_run_at, task.last_run_at, task.last_run_status,
            now, updates.get("env_tag", task.env_tag),
        )

    @staticmethod
    def get_registry():
        return list_registered_functions()

    @staticmethod
    def _to_item(t: ScheduledTask) -> ScheduledTaskItem:
        return ScheduledTaskItem(
            id=t.id, task_name=t.task_name, task_type=t.task_type,
            description=t.task_description or "",
            task_function=t.task_function,
            schedule_type=t.schedule_type, schedule_value=t.schedule_value,
            task_payload=t.task_payload,
            enabled=t.enabled, timeout_seconds=t.timeout_seconds,
            max_retries=t.max_retries,
            last_run_at=t.last_run_at if t.last_run_at else None,
            last_run_status=t.last_run_status or None,
            last_run_duration_ms=t.last_run_duration_ms if t.last_run_duration_ms else None,
            last_error=t.last_error, next_run_at=t.next_run_at if t.next_run_at else None,
            executor_node=t.executor_node or None,
            env_tag=t.env_tag or None,
            created_by=t.created_by, ctime=t.ctime, mtime=t.mtime,
        )
