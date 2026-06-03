"""活动摘要 API 路由"""
from datetime import date
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from app.infra.db import AsyncSessionLocal
from app.repositories.activity_digest_repository import ActivityDigestRepository
from app.schemas.digest import (
    DigestDetail,
    DigestItem,
    DigestListResponse,
    GenerateDigestRequest,
    UpdateDigestRequest,
)
from app.services.digests.digest_service import DigestService

no_auth_digests_router = APIRouter(prefix="/api/digests", tags=["digests"])


@no_auth_digests_router.get("", response_model=DigestListResponse)
async def list_digests(
    digest_type: Optional[str] = Query(None, description="daily / weekly"),
    scope_type: Optional[str] = Query(None, description="personal / team"),
    scope_key: Optional[str] = Query(None, description="用户 email 或团队名称"),
    status: Optional[str] = Query(None, description="pending / generating / completed / failed"),
    date_from: Optional[date] = Query(None, description="起始日期"),
    date_to: Optional[date] = Query(None, description="截止日期"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
):
    """分页查询活动摘要列表。"""
    offset = (page - 1) * page_size
    async with AsyncSessionLocal() as session:
        repo = ActivityDigestRepository(session)
        items, total = await repo.list_digests(
            digest_type=digest_type,
            scope_type=scope_type,
            scope_key=scope_key,
            status=status,
            date_from=date_from,
            date_to=date_to,
            limit=page_size,
            offset=offset,
        )

    return DigestListResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=[
            DigestItem(
                id=d.id,
                digest_type=d.digest_type,
                scope_type=d.scope_type,
                scope_key=d.scope_key,
                date_from=d.date_from,
                date_to=d.date_to,
                status=d.status,
                llm_summary=d.llm_summary[:200] if d.llm_summary else None,
                summary_stats=(d.structured_data or {}).get("summary_stats"),
                created_at=d.created_at,
            )
            for d in items
        ],
    )


@no_auth_digests_router.get("/{digest_id}", response_model=DigestDetail)
async def get_digest_detail(digest_id: int):
    """获取单个活动摘要详情。"""
    async with AsyncSessionLocal() as session:
        repo = ActivityDigestRepository(session)
        digest = await repo.get_by_id(digest_id)

    if digest is None:
        raise HTTPException(status_code=404, detail="Digest not found")

    return DigestDetail(
        id=digest.id,
        digest_type=digest.digest_type,
        scope_type=digest.scope_type,
        scope_key=digest.scope_key,
        date_from=digest.date_from,
        date_to=digest.date_to,
        structured_data=digest.structured_data,
        llm_summary=digest.llm_summary,
        user_notes=digest.user_notes,
        status=digest.status,
        error_message=digest.error_message,
        created_at=digest.created_at,
        updated_at=digest.updated_at,
    )


@no_auth_digests_router.post("/generate")
async def generate_digest(req: GenerateDigestRequest):
    """同步生成活动摘要，返回 digest_id 供前端跳转到编辑页。"""
    async with AsyncSessionLocal() as session:
        service = DigestService(session)
        if req.digest_type == "daily":
            if req.scope_key:
                digest = await service.generate_personal_digest(
                    req.scope_key, req.date_from, req.date_to,
                )
            else:
                raise HTTPException(status_code=400, detail="scope_key is required for daily digest")
        else:
            if req.scope_key:
                digest = await service.generate_team_digest(
                    req.scope_key, req.date_from, req.date_to,
                )
            else:
                raise HTTPException(status_code=400, detail="scope_key is required for manual generation")

    return {"digest_id": digest.id, "status": digest.status}


@no_auth_digests_router.put("/{digest_id}")
async def update_digest(digest_id: int, req: UpdateDigestRequest):
    """更新摘要的 llm_summary 和 user_notes。"""
    update_data = {}
    if req.llm_summary is not None:
        update_data["llm_summary"] = req.llm_summary
    if req.user_notes is not None:
        update_data["user_notes"] = req.user_notes

    if not update_data:
        raise HTTPException(status_code=400, detail="No fields to update")

    async with AsyncSessionLocal() as session:
        repo = ActivityDigestRepository(session)
        digest = await repo.update_fields(digest_id, **update_data)

    if digest is None:
        raise HTTPException(status_code=404, detail="Digest not found")

    return {"message": "Updated", "digest_id": digest.id}


@no_auth_digests_router.post("/{digest_id}/send")
async def send_digest(digest_id: int):
    """手动发送摘要到 SeaTalk。"""
    async with AsyncSessionLocal() as session:
        service = DigestService(session)
        try:
            await service.send_digest(digest_id)
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    return {"message": "Sent", "digest_id": digest_id}


@no_auth_digests_router.post("/{digest_id}/regenerate")
async def regenerate_digest(digest_id: int):
    """重新生成摘要（重新采集数据 + LLM 总结），保留 user_notes。"""
    async with AsyncSessionLocal() as session:
        service = DigestService(session)
        try:
            digest = await service.regenerate_digest(digest_id)
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    return {"digest_id": digest.id, "status": digest.status}
