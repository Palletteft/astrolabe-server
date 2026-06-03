"""Scheduled task for dispatching queued experiment runs."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db import AsyncSessionLocal
from app.infra.db.models.experiment_run import ExperimentRun
from app.repositories.experiment_run_repository import ExperimentRunRepository
from app.services.experiments.experiment_resource_allocation_service import ExperimentResourceAllocationService
from app.services.experiments.experiment_run_service import (
    EXPERIMENT_ASYNC_LOG_KEY,
    ExperimentRunDispatchCommitError,
    ExperimentRunDispatchNonRetryableError,
    ExperimentRunService,
)
from app.services.task_registry import register_task

logger = logging.getLogger(__name__)


class DispatchAttemptStatus(str, Enum):
    SUBMITTED = "submitted"
    RESERVE_MISSED = "reserve_missed"
    SUBMIT_FAILED = "submit_failed"


@dataclass(frozen=True)
class DispatchAttemptResult:
    status: DispatchAttemptStatus
    run_id: int
    ais_run_id: Optional[str] = None
    error: Optional[str] = None

    @property
    def submitted(self) -> bool:
        return self.status is DispatchAttemptStatus.SUBMITTED

    @property
    def reserve_missed(self) -> bool:
        return self.status is DispatchAttemptStatus.RESERVE_MISSED

    @property
    def should_stop_queue(self) -> bool:
        return self.status is DispatchAttemptStatus.SUBMIT_FAILED


def _metadata(run: ExperimentRun) -> dict[str, Any]:
    try:
        parsed = json.loads(run.experiment_run_metadata or "{}")
    except (TypeError, ValueError):
        parsed = {}
    return parsed if isinstance(parsed, dict) else {}


def _dump_metadata(metadata: dict[str, Any]) -> str:
    return json.dumps(metadata, ensure_ascii=False)


def _allocation_summary(allocation: list[dict[str, Any]]) -> dict[str, int]:
    summary = {"dedicated_gpu": 0, "shared_gpu": 0, "total_gpu": 0}
    for item in allocation:
        if not isinstance(item, dict):
            continue
        try:
            gpu_count = int(item.get("gpu_count") or 0)
        except (TypeError, ValueError):
            gpu_count = 0
        quota_type = str(item.get("quota_type") or "")
        if quota_type == "dedicated":
            summary["dedicated_gpu"] += gpu_count
        elif quota_type == "shared":
            summary["shared_gpu"] += gpu_count
        summary["total_gpu"] += gpu_count
    return summary


def _mark_dispatch_attempt(metadata: dict[str, Any]) -> dict[str, Any]:
    queue_meta = metadata.setdefault("resource_queue", {})
    if not isinstance(queue_meta, dict):
        queue_meta = {}
        metadata["resource_queue"] = queue_meta
    queue_meta["dispatch_started_at"] = datetime.now().isoformat()
    queue_meta["dispatch_attempts"] = int(queue_meta.get("dispatch_attempts") or 0) + 1
    queue_meta.pop("last_dispatch_error", None)
    return metadata


def _mark_dispatch_error(metadata: dict[str, Any], error: Exception | str) -> dict[str, Any]:
    queue_meta = metadata.setdefault("resource_queue", {})
    if not isinstance(queue_meta, dict):
        queue_meta = {}
        metadata["resource_queue"] = queue_meta
    queue_meta["last_dispatch_error"] = str(error)[:2000]
    queue_meta["last_dispatch_failed_at"] = datetime.now().isoformat()
    return metadata


async def _fail_stale_dispatching(
    *,
    repo: ExperimentRunRepository,
    ais_project_id: str,
    stale_timeout_seconds: int,
) -> int:
    stale_before = datetime.now() - timedelta(seconds=stale_timeout_seconds)
    stale_runs = await repo.list_stale_dispatching_runs(
        ais_project_id=ais_project_id,
        stale_before=stale_before,
    )
    failed = 0
    for run in stale_runs:
        metadata = _mark_dispatch_error(
            _metadata(run),
            "dispatch timeout while AIS state is unknown; marked failed to avoid duplicate submission",
        )
        queue_meta = metadata.setdefault("resource_queue", {})
        if not isinstance(queue_meta, dict):
            queue_meta = {}
            metadata["resource_queue"] = queue_meta
        queue_meta["dispatch_timeout_state_unknown"] = True
        if await repo.mark_dispatch_failed(run_id=run.id, metadata_json=_dump_metadata(metadata)):
            failed += 1
            logger.warning(
                "%s event=stale_failed run_id=%s run_name=%r ais_project_id=%s ais_experiment_id=%s "
                "team_id=%s priority=%s",
                EXPERIMENT_ASYNC_LOG_KEY,
                run.id,
                run.experiment_run_name,
                run.ais_project_id,
                run.ais_experiment_id,
                run.team_id,
                run.priority,
            )
    return failed


async def _reserve_and_submit(
    *,
    session: AsyncSession,
    run: ExperimentRun,
    allocation: list[dict[str, Any]],
) -> DispatchAttemptResult:
    repo = ExperimentRunRepository(session)
    metadata = _mark_dispatch_attempt(_metadata(run))
    allocation_summary = _allocation_summary(allocation)
    logger.info(
        "%s event=reserve_start run_id=%s run_name=%r ais_project_id=%s ais_experiment_id=%s "
        "team_id=%s priority=%s allocation=%s",
        EXPERIMENT_ASYNC_LOG_KEY,
        run.id,
        run.experiment_run_name,
        run.ais_project_id,
        run.ais_experiment_id,
        run.team_id,
        run.priority,
        allocation_summary,
    )
    reserved = await repo.reserve_queued_run(
        run_id=run.id,
        allocation_json=json.dumps(allocation, ensure_ascii=False),
        metadata_json=_dump_metadata(metadata),
    )
    if not reserved:
        logger.info(
            "%s event=reserve_missed run_id=%s run_name=%r ais_project_id=%s ais_experiment_id=%s "
            "team_id=%s priority=%s",
            EXPERIMENT_ASYNC_LOG_KEY,
            run.id,
            run.experiment_run_name,
            run.ais_project_id,
            run.ais_experiment_id,
            run.team_id,
            run.priority,
        )
        return DispatchAttemptResult(
            status=DispatchAttemptStatus.RESERVE_MISSED,
            run_id=run.id,
        )
    logger.info(
        "%s event=reserved run_id=%s run_name=%r ais_project_id=%s ais_experiment_id=%s "
        "team_id=%s priority=%s allocation=%s",
        EXPERIMENT_ASYNC_LOG_KEY,
        run.id,
        run.experiment_run_name,
        run.ais_project_id,
        run.ais_experiment_id,
        run.team_id,
        run.priority,
        allocation_summary,
    )

    try:
        service = ExperimentRunService(session)
        ais_run_id = await service.dispatch_reserved_run(run.id)
        logger.info(
            "%s event=submitted run_id=%s run_name=%r ais_project_id=%s ais_experiment_id=%s ais_run_id=%s "
            "team_id=%s priority=%s",
            EXPERIMENT_ASYNC_LOG_KEY,
            run.id,
            run.experiment_run_name,
            run.ais_project_id,
            run.ais_experiment_id,
            ais_run_id,
            run.team_id,
            run.priority,
        )
        return DispatchAttemptResult(
            status=DispatchAttemptStatus.SUBMITTED,
            run_id=run.id,
            ais_run_id=ais_run_id,
        )
    except ExperimentRunDispatchNonRetryableError as exc:
        logger.warning(
            "%s event=submit_rejected_non_retryable run_id=%s run_name=%r ais_project_id=%s "
            "ais_experiment_id=%s team_id=%s priority=%s error=%s",
            EXPERIMENT_ASYNC_LOG_KEY,
            run.id,
            run.experiment_run_name,
            run.ais_project_id,
            run.ais_experiment_id,
            run.team_id,
            run.priority,
            exc,
        )
        latest = await repo.get_by_id(run.id)
        failed_metadata = _mark_dispatch_error(_metadata(latest or run), exc)
        marked_failed = await repo.mark_dispatch_failed(
            run_id=run.id,
            metadata_json=_dump_metadata(failed_metadata),
        )
        logger.warning(
            "%s event=marked_failed_non_retryable run_id=%s run_name=%r ais_project_id=%s "
            "ais_experiment_id=%s team_id=%s priority=%s marked_failed=%s",
            EXPERIMENT_ASYNC_LOG_KEY,
            run.id,
            run.experiment_run_name,
            run.ais_project_id,
            run.ais_experiment_id,
            run.team_id,
            run.priority,
            marked_failed,
        )
        return DispatchAttemptResult(
            status=DispatchAttemptStatus.SUBMIT_FAILED,
            run_id=run.id,
            error=str(exc),
        )
    except ExperimentRunDispatchCommitError as exc:
        logger.exception(
            "%s event=commit_failed_after_ais_created run_id=%s run_name=%r ais_project_id=%s "
            "ais_experiment_id=%s ais_run_id=%s team_id=%s priority=%s",
            EXPERIMENT_ASYNC_LOG_KEY,
            run.id,
            run.experiment_run_name,
            run.ais_project_id,
            run.ais_experiment_id,
            exc.ais_run_id,
            run.team_id,
            run.priority,
        )
        latest = await repo.get_by_id(run.id)
        rollback_metadata = _mark_dispatch_error(_metadata(latest or run), exc)
        queue_meta = rollback_metadata.setdefault("resource_queue", {})
        if not isinstance(queue_meta, dict):
            queue_meta = {}
            rollback_metadata["resource_queue"] = queue_meta
        queue_meta["dispatch_created_ais_run_id"] = exc.ais_run_id
        marked_failed = await repo.mark_dispatch_failed(
            run_id=run.id,
            metadata_json=_dump_metadata(rollback_metadata),
        )
        if not marked_failed:
            await repo.update_by_id(run.id, {"experiment_run_metadata": _dump_metadata(rollback_metadata)})
        return DispatchAttemptResult(
            status=DispatchAttemptStatus.SUBMIT_FAILED,
            run_id=run.id,
            ais_run_id=exc.ais_run_id,
            error=str(exc),
        )
    except Exception as exc:
        logger.exception(
            "%s event=submit_failed run_id=%s run_name=%r ais_project_id=%s ais_experiment_id=%s "
            "team_id=%s priority=%s",
            EXPERIMENT_ASYNC_LOG_KEY,
            run.id,
            run.experiment_run_name,
            run.ais_project_id,
            run.ais_experiment_id,
            run.team_id,
            run.priority,
        )
        latest = await repo.get_by_id(run.id)
        rollback_metadata = _mark_dispatch_error(_metadata(latest or run), exc)
        rolled_back = await repo.rollback_dispatch(run_id=run.id, metadata_json=_dump_metadata(rollback_metadata))
        logger.warning(
            "%s event=rolled_back_to_queued run_id=%s run_name=%r ais_project_id=%s ais_experiment_id=%s "
            "team_id=%s priority=%s rolled_back=%s",
            EXPERIMENT_ASYNC_LOG_KEY,
            run.id,
            run.experiment_run_name,
            run.ais_project_id,
            run.ais_experiment_id,
            run.team_id,
            run.priority,
            rolled_back,
        )
        return DispatchAttemptResult(
            status=DispatchAttemptStatus.SUBMIT_FAILED,
            run_id=run.id,
            error=str(exc),
        )


async def _dispatch_once(
    *,
    session: AsyncSession,
    ais_project_id: str,
    max_submissions: int,
    stale_timeout_seconds: int,
) -> dict[str, int]:
    repo = ExperimentRunRepository(session)
    resource = ExperimentResourceAllocationService(session)

    logger.info(
        "%s event=dispatch_tick_start ais_project_id=%s max_submissions=%s stale_timeout_seconds=%s",
        EXPERIMENT_ASYNC_LOG_KEY,
        ais_project_id,
        max_submissions,
        stale_timeout_seconds,
    )

    stale_failed = await _fail_stale_dispatching(
        repo=repo,
        ais_project_id=ais_project_id,
        stale_timeout_seconds=stale_timeout_seconds,
    )

    teams = await resource.list_active_teams()
    dedicated_quota_by_team, shared_quota = await resource.load_quota_limits(ais_project_id)
    dedicated_available_by_team: dict[int, int] = {}
    submitted = 0
    reserve_missed = 0
    failed = 0

    for team in teams:
        if submitted >= max_submissions:
            break
        team_id = int(team.id)
        team_dedicated_quota = dedicated_quota_by_team.get(team_id)
        dedicated_total = int(team_dedicated_quota.gpu_quota) if team_dedicated_quota else 0
        active_runs = await repo.list_active_resource_runs(ais_project_id=ais_project_id, team_id=team_id)
        dedicated_used = resource.sum_allocated_gpu(active_runs, quota_type="dedicated", team_id=team_id)
        dedicated_available_by_team[team_id] = max(0, dedicated_total - dedicated_used)

        queued_runs = await repo.list_queued_runs(ais_project_id=ais_project_id, team_id=team_id)
        for run in queued_runs:
            if submitted >= max_submissions:
                break
            required = resource.gpu_required(run)
            if required <= 0 or dedicated_available_by_team[team_id] < required:
                break
            if team_dedicated_quota is None:
                break

            result = await _reserve_and_submit(
                session=session,
                run=run,
                allocation=resource.dedicated_allocation(team_dedicated_quota, required),
            )
            if result.submitted:
                dedicated_available_by_team[team_id] -= required
                submitted += 1
                continue
            if result.reserve_missed:
                reserve_missed += 1
                continue
            failed += 1
            if result.should_stop_queue:
                break

    active_runs = await repo.list_active_resource_runs(ais_project_id=ais_project_id)
    dynamic_shared = await resource.calculate_dynamic_shared_quota(
        ais_project_id=ais_project_id,
        dedicated_quota_by_team=dedicated_quota_by_team,
        shared_quota=shared_quota,
        active_runs=active_runs,
    )
    shared_available = dynamic_shared.available
    logger.info(
        "%s event=shared_quota_calculated ais_project_id=%s source=%s ais_total_quota=%s ais_occupied=%s "
        "dedicated_quota_total=%s dedicated_used=%s shared_quota=%s compass_shared_used=%s "
        "ais_direct_shared_used=%s shared_available=%s",
        EXPERIMENT_ASYNC_LOG_KEY,
        ais_project_id,
        dynamic_shared.source,
        dynamic_shared.ais_total_quota,
        dynamic_shared.ais_occupied,
        dynamic_shared.dedicated_quota_total,
        dynamic_shared.dedicated_used,
        dynamic_shared.total_quota,
        dynamic_shared.compass_shared_used,
        dynamic_shared.ais_direct_used,
        shared_available,
    )
    queued_runs = await repo.list_queued_runs(ais_project_id=ais_project_id)

    for run in queued_runs:
        if submitted >= max_submissions:
            break
        required = resource.gpu_required(run)
        if required <= 0:
            break
        team_id = int(run.team_id or 0)
        team_dedicated_available = max(0, dedicated_available_by_team.get(team_id, 0))
        total_available = team_dedicated_available + shared_available
        if total_available < required:
            break

        dedicated_count = min(team_dedicated_available, required)
        shared_count = required - dedicated_count
        allocation = resource.mixed_allocation(
            dedicated_quota=dedicated_quota_by_team.get(team_id),
            dedicated_count=dedicated_count,
            shared_quota=shared_quota,
            shared_count=shared_count,
        )
        result = await _reserve_and_submit(session=session, run=run, allocation=allocation)
        if result.submitted:
            dedicated_available_by_team[team_id] = team_dedicated_available - dedicated_count
            shared_available -= shared_count
            submitted += 1
            continue
        if result.reserve_missed:
            reserve_missed += 1
            continue
        failed += 1
        if result.should_stop_queue:
            break

    result = {
        "submitted": submitted,
        "reserve_missed": reserve_missed,
        "failed": failed,
        "stale_failed": stale_failed,
    }
    logger.info(
        "%s event=dispatch_tick_done ais_project_id=%s submitted=%s reserve_missed=%s failed=%s stale_failed=%s",
        EXPERIMENT_ASYNC_LOG_KEY,
        ais_project_id,
        submitted,
        reserve_missed,
        failed,
        stale_failed,
    )
    return result


@register_task(
    "experiment_queue.dispatch",
    description="Dispatch queued experiment runs by dedicated/shared GPU quota",
)
async def dispatch_experiment_queue(payload: Optional[dict[str, Any]] = None) -> None:
    payload = payload or {}
    ais_project_id = str(payload.get("ais_project_id") or "100476")
    max_submissions = max(1, int(payload.get("max_submissions") or 10))
    stale_timeout_seconds = max(60, int(payload.get("stale_timeout_seconds") or 600))
    async with AsyncSessionLocal() as session:
        result = await _dispatch_once(
            session=session,
            ais_project_id=ais_project_id,
            max_submissions=max_submissions,
            stale_timeout_seconds=stale_timeout_seconds,
        )
    logger.info("Experiment queue dispatch finished: %s", result)
