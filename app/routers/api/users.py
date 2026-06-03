"""User 管理接口（compass_admin_user）"""
from typing import Annotated, Optional

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppException
from app.infra.db import get_session
from app.infra.compass.client import get_user_email_from_cookie
from app.services.user_service import UserService
from app.schemas.user import (
    CreateUserRequest,
    UpdateUserRequest,
    UserDetailResponse,
    UserListResponse,
    UserValidateData,
    UserValidateResponse,
)
from app.schemas.user_experiment_property import (
    UserExperimentPropertyResponse,
    AddWandbConfigRequest,
)


router = APIRouter(prefix="/api/users", tags=["Users"])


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
    "/validate",
    summary="校验当前用户是否有权限（替代原白名单校验）",
    response_model=UserValidateResponse,
)
async def validate_user(
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> UserValidateResponse:
    svc = UserService(session)
    try:
        user = await svc.validate_access(requestor)
        await svc.update_last_login(requestor)
        await session.commit()
        return UserValidateResponse(
            code=0,
            message="success",
            data=UserValidateData(allowed=True, role=user.user_role),
        )
    except AppException:
        return UserValidateResponse(
            code=0,
            message="success",
            data=UserValidateData(allowed=False, role=None),
        )


@router.get(
    "",
    summary="用户列表（admin / BE）",
    response_model=UserListResponse,
)
async def list_users(
    requestor: Annotated[str, Depends(_get_requestor)],
    status: Optional[str] = Query(default=None, description="按状态过滤：active / inactive"),
    role: Optional[str] = Query(default=None, description="按角色过滤：admin / BE / AE / TE"),
    session: AsyncSession = Depends(get_session),
) -> UserListResponse:
    svc = UserService(session)
    await svc.require_admin_or_be(requestor)
    items = await svc.list_users(status=status, role=role)
    return UserListResponse(code=0, message="success", data=items)


@router.post(
    "",
    summary="创建用户（admin / BE）",
    response_model=UserDetailResponse,
)
async def create_user(
    requestor: Annotated[str, Depends(_get_requestor)],
    body: CreateUserRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> UserDetailResponse:
    svc = UserService(session)
    await svc.require_admin_or_be(requestor)
    try:
        item = await svc.create_user(
            user_name=body.user_name,
            email=body.email,
            role=body.role,
            team=body.team,
            team_id=body.team_id,
            employee_type=body.employee_type,
            scope=body.scope,
        )
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    await session.commit()
    return UserDetailResponse(code=0, message="success", data=item)


@router.patch(
    "/{user_id}",
    summary="更新用户（admin / BE）",
    response_model=UserDetailResponse,
)
async def update_user(
    user_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    body: UpdateUserRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> UserDetailResponse:
    svc = UserService(session)
    await svc.require_admin_or_be(requestor)
    try:
        item = await svc.update_user(
            user_id=user_id,
            role=body.role,
            status=body.status,
            team=body.team,
            team_id=body.team_id,
            employee_type=body.employee_type,
            scope=body.scope,
        )
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    await session.commit()
    return UserDetailResponse(code=0, message="success", data=item)


@router.delete(
    "/{user_id}",
    summary="删除用户（admin / BE）",
)
async def delete_user(
    user_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> dict:
    svc = UserService(session)
    await svc.require_admin_or_be(requestor)
    try:
        await svc.delete_user(user_id)
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    await session.commit()
    return {"code": 0, "message": "success"}


@router.get(
    "/experiment-property",
    summary="获取用户实验属性配置（masked）",
    response_model=UserExperimentPropertyResponse,
)
async def get_user_experiment_property(
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> UserExperimentPropertyResponse:
    svc = UserService(session)
    try:
        item = await svc.get_experiment_property(requestor)
        return UserExperimentPropertyResponse(code=0, message="success", data=item)
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)


@router.post(
    "/experiment-property/wandb-config",
    summary="添加 WandB 配置",
    response_model=UserExperimentPropertyResponse,
)
async def add_wandb_config(
    requestor: Annotated[str, Depends(_get_requestor)],
    body: AddWandbConfigRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> UserExperimentPropertyResponse:
    svc = UserService(session)
    try:
        item = await svc.add_wandb_config(
            email=requestor,
            name=body.name,
            wandb_api_key=body.wandb_api_key,
            wandb_entity=body.wandb_entity,
            wandb_project=body.wandb_project,
            wandb_exp_name=body.wandb_exp_name,
            wandb_save_dir=body.wandb_save_dir,
        )
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    await session.commit()
    return UserExperimentPropertyResponse(code=0, message="success", data=item)


@router.delete(
    "/experiment-property/wandb-config/{config_name}",
    summary="删除指定 WandB 配置",
    response_model=UserExperimentPropertyResponse,
)
async def delete_wandb_config(
    config_name: str,
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> UserExperimentPropertyResponse:
    svc = UserService(session)
    try:
        item = await svc.delete_wandb_config(requestor, config_name)
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    await session.commit()
    return UserExperimentPropertyResponse(code=0, message="success", data=item)


@router.delete(
    "/experiment-property",
    summary="删除用户实验属性配置（清除 wandb 配置）",
    response_model=UserExperimentPropertyResponse,
)
async def delete_user_experiment_property(
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> UserExperimentPropertyResponse:
    svc = UserService(session)
    try:
        item = await svc.delete_experiment_property(requestor)
        return UserExperimentPropertyResponse(code=0, message="success", data=item)
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
