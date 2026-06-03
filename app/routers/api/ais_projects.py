"""AIS Project 管理接口（compass_ais_project）"""
from typing import Annotated

from fastapi import APIRouter, Body, Depends, Header, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppException
from app.infra.db import get_session
from app.infra.compass.client import get_user_email_from_cookie
from app.services.ais_project_service import AisProjectService
from app.schemas.ais_project import (
    AisProjectDetailResponse,
    AisProjectListResponse,
    CreateAisProjectRequest,
    UpdateAisProjectRequest,
)


router = APIRouter(prefix="/api/ais-projects", tags=["AIS Projects"])


async def _get_requestor(
    cookie: Annotated[str | None, Header(alias="Cookie")] = None,
) -> str:
    if not cookie or not cookie.strip():
        raise HTTPException(status_code=401, detail="Missing or empty Cookie header")
    email = await get_user_email_from_cookie(cookie.strip())
    if not email:
        raise HTTPException(status_code=401, detail="Failed to resolve user from Cookie")
    return email


@router.get(
    "",
    summary="AIS 项目列表（admin / BE，不含已软删除）",
    response_model=AisProjectListResponse,
)
async def list_ais_projects(
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> AisProjectListResponse:
    svc = AisProjectService(session)
    await svc.require_admin_or_be(requestor)
    items = await svc.list_projects()
    return AisProjectListResponse(code=0, message="success", data=items)


@router.post(
    "",
    summary="创建 AIS 项目（admin / BE）",
    response_model=AisProjectDetailResponse,
)
async def create_ais_project(
    requestor: Annotated[str, Depends(_get_requestor)],
    body: CreateAisProjectRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> AisProjectDetailResponse:
    svc = AisProjectService(session)
    await svc.require_admin_or_be(requestor)
    try:
        item = await svc.create_project(
            name=body.name,
            ais_project_id=body.ais_project_id,
            ais_suit_list=body.ais_suit_list,
            filesystem_id=body.filesystem_id,
            model_filesystem_name=body.model_filesystem_name,
        )
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    await session.commit()
    return AisProjectDetailResponse(code=0, message="success", data=item)


@router.patch(
    "/{project_id}",
    summary="更新 AIS 项目（admin / BE）",
    response_model=AisProjectDetailResponse,
)
async def update_ais_project(
    project_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    body: UpdateAisProjectRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> AisProjectDetailResponse:
    svc = AisProjectService(session)
    await svc.require_admin_or_be(requestor)
    try:
        item = await svc.update_project(
            project_id=project_id,
            name=body.name,
            ais_project_id=body.ais_project_id,
            ais_suit_list=body.ais_suit_list,
            filesystem_id=body.filesystem_id,
            model_filesystem_name=body.model_filesystem_name,
            is_deleted=body.is_deleted,
        )
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    await session.commit()
    return AisProjectDetailResponse(code=0, message="success", data=item)


@router.delete(
    "/{project_id}",
    summary="软删除 AIS 项目（admin / BE）",
)
async def delete_ais_project(
    project_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> dict:
    svc = AisProjectService(session)
    await svc.require_admin_or_be(requestor)
    try:
        await svc.delete_project(project_id)
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    await session.commit()
    return {"code": 0, "message": "success"}
