"""Experiment queue management APIs."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.compass.client import get_user_email_from_cookie
from app.infra.db import get_session
from app.infra.db.models.user import UserRole
from app.schemas.experiment_queue import (
    QueueActionResponse,
    QueueListResponse,
    QueueSummaryResponse,
    ResourcePoolResponse,
    UpdateQueuePriorityRequest,
)
from app.services.experiments.experiment_queue_service import ExperimentQueueService
from app.services.experiments.experiment_queue_dispatch_task import _dispatch_once
from app.services.user_service import UserService

_ALLOWED_QUEUE_ROLES = {UserRole.ADMIN.value, UserRole.BE.value}


async def require_queue_admin(
    cookie: Annotated[str | None, Header(alias="Cookie")] = None,
    session: AsyncSession = Depends(get_session),
) -> str:
    if not cookie or not cookie.strip():
        raise HTTPException(status_code=401, detail="Missing or empty Cookie header")
    email = await get_user_email_from_cookie(cookie.strip())
    if not email:
        raise HTTPException(status_code=401, detail="Failed to resolve user from Cookie")

    user_role = await UserService(session).get_user_role(email)
    if str(user_role or "") not in _ALLOWED_QUEUE_ROLES:
        raise HTTPException(status_code=403, detail="Only BE/admin users can manage experiment queue")
    return email


router = APIRouter(
    prefix="/api/v1/experiment-queue",
    tags=["ExperimentQueue"],
    dependencies=[Depends(require_queue_admin)],
)


@router.get("/runs", response_model=QueueListResponse)
async def list_experiment_queue(
    ais_project_id: str = Query("100476", description="AIS Project ID"),
    team_id: int | None = Query(None, description="Team ID"),
    include_dispatching: bool = Query(True, description="是否包含正在提交 AIS 的 run"),
    mode: str = Query("queue", description="queue: only queued/dispatching; active: all non-terminal runs"),
    session: AsyncSession = Depends(get_session),
):
    if mode not in {"queue", "active"}:
        raise HTTPException(status_code=400, detail="mode must be queue or active")
    service = ExperimentQueueService(session)
    return await service.list_queue(
        ais_project_id=ais_project_id,
        team_id=team_id,
        include_dispatching=include_dispatching,
        mode=mode,
    )


@router.get("/summary", response_model=QueueSummaryResponse)
async def get_experiment_queue_summary(
    ais_project_id: str = Query("100476", description="AIS Project ID"),
    session: AsyncSession = Depends(get_session),
):
    service = ExperimentQueueService(session)
    return await service.get_summary(ais_project_id=ais_project_id)


@router.get("/resource-pool", response_model=ResourcePoolResponse)
async def get_resource_pool(
    ais_project_id: str = Query("100476", description="AIS Project ID"),
    zone: str = Query("offline-sg12", description="AIS zone"),
    gpu_id: int = Query(8, alias="gpuId", description="GPU id 参数，默认 8"),
    resource_type: str = Query("gpu", alias="type", description="资源类型，默认 gpu"),
    refresh: bool = Query(False, description="是否绕过 AIS realtimejobs 缓存"),
    session: AsyncSession = Depends(get_session),
):
    service = ExperimentQueueService(session)
    return await service.get_resource_pool(
        ais_project_id=ais_project_id,
        zone=zone,
        gpu_id=gpu_id,
        resource_type=resource_type,
        refresh=refresh,
    )


@router.patch("/runs/{run_id}/priority", response_model=QueueActionResponse)
async def update_experiment_queue_priority(
    run_id: int,
    payload: UpdateQueuePriorityRequest,
    session: AsyncSession = Depends(get_session),
):
    service = ExperimentQueueService(session)
    item = await service.update_priority(run_id, payload.priority)
    return QueueActionResponse(data=item)


@router.post("/runs/{run_id}/cancel", response_model=QueueActionResponse)
async def cancel_experiment_queue_run(
    run_id: int,
    session: AsyncSession = Depends(get_session),
):
    service = ExperimentQueueService(session)
    item = await service.cancel(run_id)
    return QueueActionResponse(data=item)


@router.post("/dispatch-now")
async def dispatch_experiment_queue_now(
    ais_project_id: str = Query("100476", description="AIS Project ID"),
    max_submissions: int = Query(20, ge=1, le=100),
    stale_timeout_seconds: int = Query(600, ge=60),
    session: AsyncSession = Depends(get_session),
):
    return {
        "code": 0,
        "message": "success",
        "data": await _dispatch_once(
            session=session,
            ais_project_id=ais_project_id,
            max_submissions=max_submissions,
            stale_timeout_seconds=stale_timeout_seconds,
        ),
    }
