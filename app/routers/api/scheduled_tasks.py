"""Scheduled Tasks API — cookie-auth protected."""
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db import get_session
from app.routers.api.auth import get_requestor_from_cookie
from app.services.task_scheduler_service import ScheduledTaskService
from app.schemas.scheduled_task import (
    CreateScheduledTaskRequest,
    UpdateScheduledTaskRequest,
    ScheduledTaskListResponse,
    ScheduledTaskDetailResponse,
    RegisteredFunctionListResponse,
    TriggerTaskResponse,
)

router = APIRouter(prefix="/api/scheduled-tasks", tags=["Scheduled Tasks"])


@router.get("/registry/functions", response_model=RegisteredFunctionListResponse)
async def list_registered_functions():
    funcs = ScheduledTaskService.get_registry()
    return RegisteredFunctionListResponse(code=0, message="success", data=funcs)


@router.get("", response_model=ScheduledTaskListResponse)
async def list_tasks(session: AsyncSession = Depends(get_session)):
    svc = ScheduledTaskService(session)
    items = await svc.list_tasks()
    return ScheduledTaskListResponse(code=0, message="success", data=items)


@router.post("", response_model=ScheduledTaskDetailResponse)
async def create_task(
    req: CreateScheduledTaskRequest,
    session: AsyncSession = Depends(get_session),
    requestor: str = Depends(get_requestor_from_cookie),
):
    svc = ScheduledTaskService(session)
    item = await svc.create_task(req, requestor)
    await session.commit()
    return ScheduledTaskDetailResponse(code=0, message="success", data=item)


@router.patch("/{task_id}", response_model=ScheduledTaskDetailResponse)
async def update_task(
    task_id: int,
    req: UpdateScheduledTaskRequest,
    session: AsyncSession = Depends(get_session),
):
    svc = ScheduledTaskService(session)
    item = await svc.update_task(task_id, req)
    await session.commit()
    return ScheduledTaskDetailResponse(code=0, message="success", data=item)


@router.delete("/{task_id}", response_model=TriggerTaskResponse)
async def delete_task(
    task_id: int,
    session: AsyncSession = Depends(get_session),
):
    svc = ScheduledTaskService(session)
    await svc.delete_task(task_id)
    await session.commit()
    return TriggerTaskResponse(code=0, message="success")


@router.post("/{task_id}/trigger", response_model=TriggerTaskResponse)
async def trigger_task(
    task_id: int,
    session: AsyncSession = Depends(get_session),
    requestor: str = Depends(get_requestor_from_cookie),
):
    svc = ScheduledTaskService(session)
    await svc.trigger_task(task_id, requestor)
    await session.commit()
    return TriggerTaskResponse(code=0, message="success")
