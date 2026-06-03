"""Auth Token 管理接口（ds_compass_auth_tab，根据 Cookie 解析用户）"""
from typing import Annotated

from fastapi import APIRouter, Body, Depends, Header, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppException
from app.infra.db import get_session
from app.infra.compass.client import get_user_email_from_cookie
from app.repositories.compass_ais_project_repository import CompassAisProjectRepository
from app.services.auth_service import AuthService
from app.services.user_service import UserService
from app.schemas.auth import (
    CreateAuthTokenRequest,
    AuthTokenListResponse,
    CreateAuthTokenDataResponse,
    DeleteAuthTokenResponse,
    WhitelistValidateData,
    WhitelistValidateResponse,
)


router = APIRouter(prefix="/api/auth", tags=["Auth"])


async def get_requestor_from_cookie(
    cookie: Annotated[str | None, Header(alias="Cookie")] = None,
) -> str:
    """从请求头 Cookie 解析当前用户邮箱；解析失败则 401。"""
    if not cookie or not cookie.strip():
        raise HTTPException(status_code=401, detail="Missing or empty Cookie header")
    email = await get_user_email_from_cookie(cookie.strip())
    if not email:
        raise HTTPException(status_code=401, detail="Failed to resolve user from Cookie")
    return email


@router.get(
    "/whitelist/validate",
    summary="校验白名单",
    description="根据请求头 Cookie 解析用户身份，校验该用户邮箱是否在 compass_admin_user 表中且为 active。仅已注册用户可调用创建/删除 Token、获取 Token 列表等接口。",
    response_model=WhitelistValidateResponse,
)
async def validate_auth_whitelist(
    requestor: Annotated[str, Depends(get_requestor_from_cookie)],
    session: AsyncSession = Depends(get_session),
) -> WhitelistValidateResponse:
    service = AuthService(session)
    await service.validate_whitelist(requestor)
    return WhitelistValidateResponse(
        code=0,
        message="success",
        data=WhitelistValidateData(allowed=True),
    )


@router.get(
    "/tokens",
    summary="获取用户 Token 列表",
    description="根据请求头 Cookie 解析当前用户身份，查询 ds_compass_auth_tab 中该用户（requestor）的 Token 列表，仅返回启用状态的（含 api_key）。",
)
async def list_auth_tokens(
    requestor: Annotated[str, Depends(get_requestor_from_cookie)],
    session: AsyncSession = Depends(get_session),
) -> AuthTokenListResponse:
    service = AuthService(session)
    items = await service.list_tokens(requestor)
    return AuthTokenListResponse(code=0, message="success", data=items)


@router.post(
    "/tokens",
    summary="创建 Token",
    description="在 ds_compass_auth_tab 中创建一条鉴权记录。服务端生成 api_key，status_flag 初始为启用。requestor 由服务端根据 Cookie 解析。role 由 compass_admin_user 表中该用户角色自动映射（AE→algorithm，其余→full），前端不传；algorithm 对评测集限制预览与下载。ais_project_id 须为 0 或 compass_ais_project 表中已配置且未软删除的项目 ID。",
)
async def create_auth_token(
    requestor: Annotated[str, Depends(get_requestor_from_cookie)],
    session: AsyncSession = Depends(get_session),
    body: CreateAuthTokenRequest | None = Body(None),
) -> CreateAuthTokenDataResponse:
    name = body.name if body else None
    ais_project_id = body.ais_project_id if body else 0
    user_svc = UserService(session)
    user_role = await user_svc.get_user_role(requestor)
    role = user_svc.map_to_dataset_role(user_role)
    if ais_project_id != 0:
        project_repo = CompassAisProjectRepository(session)
        allowed_ids = await project_repo.get_ais_project_ids()
        if ais_project_id not in allowed_ids:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid ais_project_id: {ais_project_id}. Allowed values (from compass_ais_project): {allowed_ids}. Use 0 for unbound.",
            )
    service = AuthService(session)
    data = await service.create_token(
        requestor=requestor, name=name, ais_project_id=ais_project_id, role=role
    )
    await session.commit()
    return CreateAuthTokenDataResponse(code=0, message="success", data=data)


@router.delete(
    "/tokens/{id}",
    summary="删除 Token",
    description="软删除指定 Token：将 ds_compass_auth_tab 中该记录的 status_flag 更新为禁用。仅允许删除本人创建的 Token。",
)
async def delete_auth_token(
    id: int,
    requestor: Annotated[str, Depends(get_requestor_from_cookie)],
    session: AsyncSession = Depends(get_session),
) -> DeleteAuthTokenResponse:
    service = AuthService(session)
    try:
        await service.delete_token(id, requestor)
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    await session.commit()
    return DeleteAuthTokenResponse(code=0, message="success", data={"id": id})
