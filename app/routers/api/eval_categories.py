"""Eval Category 管理接口（compass_admin_eval_category）"""
from typing import Annotated

from fastapi import APIRouter, Body, Depends, Header, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppException
from app.infra.db import get_session
from app.infra.compass.client import get_user_email_from_cookie
from app.infra.db.models.eval_category import EvalCategory
from app.schemas.eval_category import (
    CreateEvalCategoryRequest,
    EvalCategoryDetailResponse,
    EvalCategoryItem,
    EvalCategoryListResponse,
    UpdateEvalCategoryRequest,
)
from app.services.user_service import UserService

router = APIRouter(prefix="/api/eval-categories", tags=["Eval Categories"])


async def _get_requestor(
    cookie: Annotated[str | None, Header(alias="Cookie")] = None,
) -> str:
    if not cookie or not cookie.strip():
        raise HTTPException(status_code=401, detail="Missing or empty Cookie header")
    email = await get_user_email_from_cookie(cookie.strip())
    if not email:
        raise HTTPException(status_code=401, detail="Failed to resolve user from Cookie")
    return email


def _to_item(c: EvalCategory) -> EvalCategoryItem:
    return EvalCategoryItem(
        id=c.id,
        l1=c.l1,
        l2=c.l2,
        task_name=c.task_name,
        sheet_list=c.sheet_list,
        status=c.status,
        task_type=c.task_type,
        requires_aenv=c.requires_aenv,
        agent_config=c.agent_config,
    )


@router.get(
    "",
    summary="Eval 分类列表（admin / BE）",
    response_model=EvalCategoryListResponse,
)
async def list_eval_categories(
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> EvalCategoryListResponse:
    user_svc = UserService(session)
    await user_svc.require_admin_or_be(requestor)
    result = await session.execute(select(EvalCategory).order_by(EvalCategory.id))
    items = [_to_item(c) for c in result.scalars().all()]
    return EvalCategoryListResponse(code=0, message="success", data=items)


@router.post(
    "",
    summary="创建 Eval 分类（admin / BE）",
    response_model=EvalCategoryDetailResponse,
)
async def create_eval_category(
    requestor: Annotated[str, Depends(_get_requestor)],
    body: CreateEvalCategoryRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> EvalCategoryDetailResponse:
    user_svc = UserService(session)
    await user_svc.require_admin_or_be(requestor)
    cat = EvalCategory(
        l1=body.l1,
        l2=body.l2,
        task_name=body.task_name,
        sheet_list=body.sheet_list,
        status=body.status,
        task_type=body.task_type,
        requires_aenv=body.requires_aenv,
        agent_config=body.agent_config,
    )
    session.add(cat)
    await session.flush()
    await session.refresh(cat)
    await session.commit()
    return EvalCategoryDetailResponse(code=0, message="success", data=_to_item(cat))


@router.patch(
    "/{category_id}",
    summary="更新 Eval 分类（admin / BE）",
    response_model=EvalCategoryDetailResponse,
)
async def update_eval_category(
    category_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    body: UpdateEvalCategoryRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> EvalCategoryDetailResponse:
    user_svc = UserService(session)
    await user_svc.require_admin_or_be(requestor)
    result = await session.execute(select(EvalCategory).where(EvalCategory.id == category_id))
    cat = result.scalar_one_or_none()
    if cat is None:
        raise HTTPException(status_code=404, detail="Eval category not found")
    update_data = body.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(cat, key, value)
    await session.flush()
    await session.refresh(cat)
    await session.commit()
    return EvalCategoryDetailResponse(code=0, message="success", data=_to_item(cat))


@router.delete(
    "/{category_id}",
    summary="删除 Eval 分类（admin / BE）",
)
async def delete_eval_category(
    category_id: int,
    requestor: Annotated[str, Depends(_get_requestor)],
    session: AsyncSession = Depends(get_session),
) -> dict:
    user_svc = UserService(session)
    await user_svc.require_admin_or_be(requestor)
    result = await session.execute(select(EvalCategory).where(EvalCategory.id == category_id))
    cat = result.scalar_one_or_none()
    if cat is None:
        raise HTTPException(status_code=404, detail="Eval category not found")
    await session.delete(cat)
    await session.commit()
    return {"code": 0, "message": "success"}
