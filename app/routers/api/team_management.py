"""Team and quota management APIs."""
from typing import Annotated, Optional

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppException
from app.infra.compass.client import get_user_email_from_cookie
from app.infra.db import get_session
from app.schemas.team import (
    CreateTeamQuotaRequest,
    CreateTeamRequest,
    TeamDetailResponse,
    TeamListData,
    TeamListResponse,
    TeamQuotaDetailResponse,
    TeamQuotaListData,
    TeamQuotaListResponse,
    UpdateTeamQuotaRequest,
    UpdateTeamRequest,
)
from app.services.team_service import TeamService

router = APIRouter()
teams_router = APIRouter(prefix="/api/teams", tags=["Teams"])
team_quotas_router = APIRouter(prefix="/api/team-quotas", tags=["Team Quotas"])


async def _get_requestor(
    cookie: Annotated[str | None, Header(alias="Cookie")] = None,
) -> str:
    if not cookie or not cookie.strip():
        raise HTTPException(status_code=401, detail="Missing or empty Cookie header")
    email = await get_user_email_from_cookie(cookie.strip())
    if not email:
        raise HTTPException(status_code=401, detail="Failed to resolve user from Cookie")
    return email


def _raise_app_exception(e: AppException) -> None:
    raise HTTPException(status_code=e.status_code, detail=e.message)


@teams_router.get(
    "",
    summary="团队列表（admin / BE）",
    response_model=TeamListResponse,
)
async def list_teams(
    requestor: Annotated[str, Depends(_get_requestor)],
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=200),
    status: Optional[str] = Query(default=None, description="团队状态：active / inactive"),
    search: Optional[str] = Query(default=None, description="按 team_name/display_name/description 模糊搜索"),
    session: AsyncSession = Depends(get_session),
) -> TeamListResponse:
    svc = TeamService(session)
    await svc.require_admin_or_be(requestor)
    try:
        items, total, page, page_size = await svc.list_teams(
            page=page,
            page_size=page_size,
            status=status,
            search=search,
        )
    except AppException as e:
        _raise_app_exception(e)
    return TeamListResponse(
        code=0,
        message="success",
        data=TeamListData(total=total, page=page, page_size=page_size, items=items),
    )


@teams_router.get(
    "/{team_id}",
    summary="团队详情（admin / BE）",
    response_model=TeamDetailResponse,
)
async def get_team(
    team_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> TeamDetailResponse:
    svc = TeamService(session)
    await svc.require_admin_or_be(requestor)
    try:
        item = await svc.get_team(team_id)
    except AppException as e:
        _raise_app_exception(e)
    return TeamDetailResponse(code=0, message="success", data=item)


@teams_router.post(
    "",
    summary="创建团队（admin / BE）",
    response_model=TeamDetailResponse,
)
async def create_team(
    requestor: Annotated[str, Depends(_get_requestor)],
    body: CreateTeamRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> TeamDetailResponse:
    svc = TeamService(session)
    await svc.require_admin_or_be(requestor)
    try:
        item = await svc.create_team(
            team_name=body.team_name,
            display_name=body.display_name,
            description=body.description,
            team_status=body.team_status,
        )
    except AppException as e:
        _raise_app_exception(e)
    await session.commit()
    return TeamDetailResponse(code=0, message="success", data=item)


@teams_router.patch(
    "/{team_id}",
    summary="更新团队（admin / BE）",
    response_model=TeamDetailResponse,
)
async def update_team(
    team_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    body: UpdateTeamRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> TeamDetailResponse:
    svc = TeamService(session)
    await svc.require_admin_or_be(requestor)
    try:
        item = await svc.update_team(
            team_id,
            team_name=body.team_name,
            display_name=body.display_name,
            description=body.description,
            team_status=body.team_status,
        )
    except AppException as e:
        _raise_app_exception(e)
    await session.commit()
    return TeamDetailResponse(code=0, message="success", data=item)


@teams_router.delete(
    "/{team_id}",
    summary="停用团队（admin / BE）",
)
async def delete_team(
    team_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> dict:
    svc = TeamService(session)
    await svc.require_admin_or_be(requestor)
    try:
        await svc.delete_team(team_id)
    except AppException as e:
        _raise_app_exception(e)
    await session.commit()
    return {"code": 0, "message": "success"}


@team_quotas_router.get(
    "",
    summary="团队资源配额列表（admin / BE）",
    response_model=TeamQuotaListResponse,
)
async def list_team_quotas(
    requestor: Annotated[str, Depends(_get_requestor)],
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=200),
    team_id: Optional[int] = Query(default=None, ge=1, description="团队 ID"),
    ais_project_id: Optional[int] = Query(default=None, ge=1, description="AIS 项目 ID"),
    quota_type: Optional[str] = Query(default=None, description="配额类型：dedicated / shared"),
    team_status: Optional[str] = Query(default=None, description="团队状态：active / inactive"),
    session: AsyncSession = Depends(get_session),
) -> TeamQuotaListResponse:
    svc = TeamService(session)
    await svc.require_admin_or_be(requestor)
    try:
        items, total, page, page_size = await svc.list_quotas(
            page=page,
            page_size=page_size,
            team_id=team_id,
            ais_project_id=ais_project_id,
            quota_type=quota_type,
            team_status=team_status,
        )
    except AppException as e:
        _raise_app_exception(e)
    return TeamQuotaListResponse(
        code=0,
        message="success",
        data=TeamQuotaListData(total=total, page=page, page_size=page_size, items=items),
    )


@team_quotas_router.get(
    "/{quota_id}",
    summary="团队资源配额详情（admin / BE）",
    response_model=TeamQuotaDetailResponse,
)
async def get_team_quota(
    quota_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> TeamQuotaDetailResponse:
    svc = TeamService(session)
    await svc.require_admin_or_be(requestor)
    try:
        item = await svc.get_quota(quota_id)
    except AppException as e:
        _raise_app_exception(e)
    return TeamQuotaDetailResponse(code=0, message="success", data=item)


@team_quotas_router.post(
    "",
    summary="创建团队资源配额（admin / BE）",
    response_model=TeamQuotaDetailResponse,
)
async def create_team_quota(
    requestor: Annotated[str, Depends(_get_requestor)],
    body: CreateTeamQuotaRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> TeamQuotaDetailResponse:
    svc = TeamService(session)
    await svc.require_admin_or_be(requestor)
    try:
        item = await svc.create_quota(
            team_id=body.team_id,
            ais_project_id=body.ais_project_id,
            quota_type=body.quota_type,
            gpu_quota=body.gpu_quota,
            fs_quota_tb=body.fs_quota_tb,
            description=body.description,
        )
    except AppException as e:
        _raise_app_exception(e)
    await session.commit()
    return TeamQuotaDetailResponse(code=0, message="success", data=item)


async def _update_team_quota_impl(
    quota_id: int,
    requestor: str,
    body: UpdateTeamQuotaRequest,
    session: AsyncSession,
) -> TeamQuotaDetailResponse:
    svc = TeamService(session)
    await svc.require_admin_or_be(requestor)
    try:
        item = await svc.update_quota(
            quota_id,
            team_id=body.team_id,
            ais_project_id=body.ais_project_id,
            quota_type=body.quota_type,
            gpu_quota=body.gpu_quota,
            fs_quota_tb=body.fs_quota_tb,
            description=body.description,
        )
    except AppException as e:
        _raise_app_exception(e)
    await session.commit()
    return TeamQuotaDetailResponse(code=0, message="success", data=item)


@team_quotas_router.post(
    "/{quota_id}",
    summary="更新团队资源配额（admin / BE）",
    response_model=TeamQuotaDetailResponse,
)
async def update_team_quota(
    quota_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    body: UpdateTeamQuotaRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> TeamQuotaDetailResponse:
    return await _update_team_quota_impl(quota_id, requestor, body, session)


@team_quotas_router.patch(
    "/{quota_id}",
    summary="更新团队资源配额（admin / BE，兼容旧 PATCH）",
    response_model=TeamQuotaDetailResponse,
)
async def patch_team_quota(
    quota_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    body: UpdateTeamQuotaRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> TeamQuotaDetailResponse:
    return await _update_team_quota_impl(quota_id, requestor, body, session)


@team_quotas_router.delete(
    "/{quota_id}",
    summary="删除团队资源配额（admin / BE）",
)
async def delete_team_quota(
    quota_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> dict:
    svc = TeamService(session)
    await svc.require_admin_or_be(requestor)
    try:
        await svc.delete_quota(quota_id)
    except AppException as e:
        _raise_app_exception(e)
    await session.commit()
    return {"code": 0, "message": "success"}


router.include_router(teams_router)
router.include_router(team_quotas_router)
