"""Background scheduler loop — runs in the FastAPI lifespan.

Distributed safety
==================
* **Claim lock**: atomic ``UPDATE … WHERE`` in ``try_claim_task`` ensures
  only one replica executes a given task.
* **Heartbeat**: while a task runs, ``_heartbeat_loop`` periodically
  refreshes ``last_run_at``.  If the executor crashes the heartbeat stops,
  ``last_run_at`` goes stale, and another replica can reclaim the task once
  ``last_run_at < now − timeout_seconds`` (checked in ``try_claim_task``).
  No special startup-recovery step is needed.

Supported schedule_type values:
  - "interval": re-run every N seconds (schedule_value = seconds)
  - "cron": re-run on cron schedule (schedule_value = cron expression)
  - "once": run exactly once then auto-disable (schedule_value ignored)
"""
from __future__ import annotations

import asyncio
import logging
import os
import platform
import threading
import time
import traceback
from datetime import datetime
from typing import Any, Dict, Optional

from datetime import timezone as _tz

from app.infra.db import AsyncSessionLocal
from app.infra.dataset_background_environment import scheduler_claim_env_tag
from app.repositories.scheduled_task_repository import ScheduledTaskRepository
from app.services.task_registry import get_task_function

logger = logging.getLogger(__name__)

POLL_INTERVAL_SEC = int(os.environ.get("TASK_SCHEDULER_POLL_INTERVAL", "15"))
_HEARTBEAT_INTERVAL_SEC = 30
_MAX_CONCURRENT_TASKS = int(os.environ.get("TASK_SCHEDULER_MAX_CONCURRENCY", 0)) or 1
_EXECUTOR = platform.node() or "unknown"


def compute_next_run_at(schedule_type: str, schedule_value: str, base_ts: int) -> Optional[int]:
    """Return the next Unix timestamp at which the task should run.

    Returns None for ``schedule_type="once"`` (task should be disabled after execution).
    """
    if schedule_type == "once":
        return None
    if schedule_type == "cron":
        try:
            from croniter import croniter
            it = croniter(schedule_value, datetime.fromtimestamp(base_ts, tz=_tz.utc).replace(tzinfo=None))
            return int(it.get_next(float))
        except Exception:
            logger.warning("Invalid cron expression %r — falling back to 5-min interval", schedule_value)
            return base_ts + 300
    try:
        return base_ts + max(int(schedule_value), 10)
    except (ValueError, TypeError):
        return base_ts + 300


def _heartbeat_thread(task_id: int, task_name: str, stop_event: threading.Event) -> None:
    """Run in a daemon thread: refresh ``last_run_at`` every heartbeat interval.

    Uses a **synchronous** DB session so it is completely independent of the
    asyncio event loop and keeps ticking even when the loop is blocked by
    CPU-intensive task code.
    """
    from sqlalchemy import text as sa_text
    from app.infra.db import SyncSessionLocal

    while not stop_event.wait(timeout=_HEARTBEAT_INTERVAL_SEC):
        try:
            now = int(time.time())
            with SyncSessionLocal() as session:
                session.execute(
                    sa_text("""
                        UPDATE compass_admin_scheduled_task
                        SET last_run_at = :now, mtime = :now
                        WHERE id = :tid AND last_run_status = 'running'
                    """),
                    {"tid": task_id, "now": now},
                )
                session.commit()
        except Exception:
            logger.warning("Heartbeat update failed for task %s (id=%d)", task_name, task_id)


_concurrency_sem: asyncio.Semaphore | None = None
_inflight_task_ids: set[int] = set()


def _get_semaphore() -> asyncio.Semaphore:
    """Lazy-init so the semaphore is created inside the running event loop."""
    global _concurrency_sem
    if _concurrency_sem is None:
        _concurrency_sem = asyncio.Semaphore(_MAX_CONCURRENT_TASKS)
    return _concurrency_sem


async def _execute_one(task_id: int, task_name: str, func_key: str,
                       schedule_type: str, schedule_value: str,
                       task_payload: Optional[Dict[str, Any]] = None):
    """Execute a single task and update its row in compass_admin_scheduled_task."""
    func = get_task_function(func_key)
    if func is None:
        logger.error("Task %s: function %r not in registry — marking as failed", task_name, func_key)
        async with AsyncSessionLocal() as session:
            repo = ScheduledTaskRepository(session)
            await repo.update_fields(
                task_id,
                last_run_status="failed",
                last_error=f"Function {func_key!r} not found in task registry",
            )
            await session.commit()
        _inflight_task_ids.discard(task_id)
        return

    # Start heartbeat BEFORE acquiring the semaphore so the DB row
    # stays fresh while the task is queued, preventing re-claim by
    # other replicas or the next poll cycle.
    stop_event = threading.Event()
    hb_thread = threading.Thread(
        target=_heartbeat_thread, args=(task_id, task_name, stop_event),
        daemon=True, name=f"hb-{task_id}",
    )
    hb_thread.start()

    sem = _get_semaphore()
    start_ms = time.monotonic_ns() // 1_000_000
    status = "success"
    error_msg = None
    try:
        async with sem:
            start_ms = time.monotonic_ns() // 1_000_000
            try:
                await func(task_payload)
            except Exception:
                status = "failed"
                error_msg = traceback.format_exc()[-2000:]
                logger.exception("Task %s failed", task_name)
    finally:
        stop_event.set()
        await asyncio.to_thread(hb_thread.join, 5)
        _inflight_task_ids.discard(task_id)

    duration_ms = (time.monotonic_ns() // 1_000_000) - start_ms
    finished_at = int(time.time())
    next_run = compute_next_run_at(schedule_type, schedule_value, finished_at)

    update_kwargs: Dict[str, Any] = {
        "last_run_status": status,
        "last_run_duration_ms": duration_ms,
        "last_error": error_msg,
    }
    if schedule_type == "once":
        update_kwargs["enabled"] = 0
        update_kwargs["next_run_at"] = 0
    else:
        update_kwargs["next_run_at"] = next_run if next_run is not None else 0

    async with AsyncSessionLocal() as session:
        repo = ScheduledTaskRepository(session)
        await repo.update_fields(task_id, **update_kwargs)
        await session.commit()

    logger.info(
        "SCHEDULED_TASK_TRACE event=finished task_name=%s id=%d function=%s "
        "status=%s finished_at=%d duration_ms=%d next_run_at=%d schedule=%s:%s",
        task_name, task_id, func_key,
        status, finished_at, duration_ms, update_kwargs["next_run_at"],
        schedule_type, schedule_value,
    )
    logger.info("Task %s finished status=%s duration=%dms", task_name, status, duration_ms)


async def start_task_scheduler_loop() -> None:
    """Infinite polling loop — create as asyncio.create_task in lifespan."""
    try:
        import app.services.task_registry  # noqa: ensure example tasks registered
        import app.services.dataset.analysis_task  # noqa: register dataset_analysis.run
        import app.services.dataset.encode_metrics_scheduled_task  # noqa: register encode_metrics.run
        import app.services.dataset.preprocess_bin_task  # noqa: register dataset_preprocess_bin.run
        import app.services.digests.digest_scheduled_task  # noqa: register digest.generate_daily/weekly
        import app.services.experiments.experiment_queue_dispatch_task  # noqa: register experiment_queue.dispatch
        import app.services.experiments.failure_analysis_service  # noqa: register failure_analysis.run
        import app.services.resource_snapshot_task  # noqa: register resource_snapshot.collect
        import app.services.gpu_monitor_task  # noqa: register gpu_monitor.report
    except Exception:
        logger.exception("Task scheduler FAILED to import task modules — loop will not start")
        return

    from app.services.task_registry import list_registered_functions
    registered = list_registered_functions()
    _claim_tag = scheduler_claim_env_tag()
    logger.info(
        "Task scheduler started (poll_interval=%ds, executor=%s, claim_env_tag=%r, max_concurrency=%d, registered_tasks=%s)",
        POLL_INTERVAL_SEC, _EXECUTOR, _claim_tag, _MAX_CONCURRENT_TASKS, [r["key"] for r in registered],
    )

    poll_count = 0
    _IDLE_INFO_EVERY = 40  # ~10 min at 15s interval — prove scheduler is alive without spam

    try:
        while True:
            poll_count += 1
            poll_start = time.monotonic()
            try:
                now = int(time.time())
                claim_tag = scheduler_claim_env_tag()
                async with AsyncSessionLocal() as session:
                    repo = ScheduledTaskRepository(session)
                    due_tasks = await repo.get_due_tasks(now, claim_tag)
                    query_ms = (time.monotonic() - poll_start) * 1000

                    if due_tasks:
                        due_tasks.sort(
                            key=lambda t: (t.task_payload or {}).get("estimated_rows") or float("inf"),
                        )
                        logger.info(
                            "Poll #%d: found %d due task(s) in %.0fms: %s",
                            poll_count, len(due_tasks), query_ms,
                            [(t.id, t.task_name, (t.task_payload or {}).get("estimated_rows")) for t in due_tasks],
                        )
                    else:
                        logger.debug(
                            "Poll #%d: no due tasks (%.0fms, now=%d)",
                            poll_count, query_ms, now,
                        )
                        if poll_count % _IDLE_INFO_EVERY == 0:
                            logger.info(
                                "Task scheduler heartbeat: poll #%d, queue empty",
                                poll_count,
                            )

                    skipped_inflight = 0
                    claimed_this_poll = 0
                    claim_budget = max(_MAX_CONCURRENT_TASKS - len(_inflight_task_ids), 0)
                    for task in due_tasks:
                        if task.id in _inflight_task_ids:
                            skipped_inflight += 1
                            continue
                        if claimed_this_poll >= claim_budget:
                            break
                        claimed = await repo.try_claim_task(
                            task.id, task.timeout_seconds, _EXECUTOR, claim_tag)
                        await session.commit()
                        if claimed:
                            _inflight_task_ids.add(task.id)
                            claimed_this_poll += 1
                            logger.info(
                                "SCHEDULED_TASK_TRACE event=claimed task_name=%s id=%d function=%s "
                                "now=%d next_run_at=%d last_run_at=%d last_run_status=%s "
                                "schedule=%s:%s env_tag=%r executor=%s",
                                task.task_name, task.id, task.task_function,
                                now, task.next_run_at, task.last_run_at, task.last_run_status,
                                task.schedule_type, task.schedule_value, task.env_tag, _EXECUTOR,
                            )
                            logger.info("Claimed task %s (id=%d) — spawning execution (inflight=%d)",
                                        task.task_name, task.id, len(_inflight_task_ids))
                            asyncio.create_task(
                                _execute_one(task.id, task.task_name, task.task_function,
                                             task.schedule_type, task.schedule_value,
                                             task.task_payload)
                            )
                        else:
                            logger.warning("Task %s (id=%d) not claimed — status=%s last_run_at=%s timeout=%ds",
                                           task.task_name, task.id, task.last_run_status,
                                           task.last_run_at, task.timeout_seconds)
                    if skipped_inflight or (len(due_tasks) - skipped_inflight) > claimed_this_poll:
                        deferred = len(due_tasks) - skipped_inflight - claimed_this_poll
                        logger.info("Poll #%d: claimed=%d skipped_inflight=%d deferred=%d (budget=%d)",
                                    poll_count, claimed_this_poll, skipped_inflight, deferred, claim_budget)
            except Exception:
                logger.exception("Task scheduler poll #%d error", poll_count)

            await asyncio.sleep(POLL_INTERVAL_SEC)
    except asyncio.CancelledError:
        logger.info("Task scheduler loop cancelled (shutdown)")
        raise
    except BaseException:
        logger.exception("Task scheduler loop CRASHED with unexpected BaseException")
        raise
