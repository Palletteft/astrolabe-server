from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db import get_session
from app.schemas.framework import (
    FrameworkCreate,
    FrameworkUpdate,
    FrameworkResponse,
    FrameworkListData,
    FrameworkTypeCount,
    FrameworkUsageCount,
    FrameworkNameCount,
    FrameworkCombinedUsage,
    FrameworkStatsData,
    FrameworkStatsResponse,
)
from app.services.framework_service import FrameworkService
from app.repositories.framework_repository import FrameworkRepository

router = APIRouter(prefix="/api/frameworks/web", tags=["Frameworks"])


@router.get(
    "/stats",
    response_model=FrameworkStatsResponse,
    summary="框架统计",
    description="返回框架的聚合统计数据，包括类型/用途分布，以及与 experiment run、evaluation task 的关联使用情况。用于 Overview Dashboard。",
)
async def framework_stats(
    session: AsyncSession = Depends(get_session),
) -> FrameworkStatsResponse:
    repo = FrameworkRepository(session)

    kpi = await repo.get_overview_stats()
    type_dist = await repo.get_type_distribution()
    usage_dist = await repo.get_usage_distribution()
    name_dist = await repo.get_name_distribution()
    combined = await repo.get_combined_usage()

    total_exp_runs = sum(r["experiment_runs"] for r in combined)
    total_eval_tasks = sum(r["eval_tasks"] for r in combined)

    return FrameworkStatsResponse(
        data=FrameworkStatsData(
            **kpi,
            total_experiment_runs=total_exp_runs,
            total_eval_tasks=total_eval_tasks,
            type_distribution=[FrameworkTypeCount(**r) for r in type_dist],
            usage_distribution=[FrameworkUsageCount(**r) for r in usage_dist],
            name_distribution=[FrameworkNameCount(**r) for r in name_dist],
            combined_usage=[FrameworkCombinedUsage(**r) for r in combined],
        )
    )


@router.get("/list")
async def list_frameworks(
    page: int = 1,
    page_size: int = 20,
    search: Optional[str] = None,
    type: Optional[str] = None,
    usage: Optional[str] = None,
    framework_name: Optional[str] = None,
    ais_project_id: Optional[str] = None,
    owner: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
):
    """分页查询框架列表"""
    service = FrameworkService(session)
    items, total = await service.list_frameworks(
        page=page,
        page_size=page_size,
        search=search,
        type=type,
        usage=usage,
        framework_name=framework_name,
        ais_project_id=ais_project_id,
        owner=owner,
    )
    return {
        "code": 0,
        "message": "ok",
        "data": FrameworkListData(
            total=total,
            page=page,
            page_size=page_size,
            items=[FrameworkResponse.model_validate(item, from_attributes=True) for item in items],
        ),
    }


@router.get("/names")
async def list_framework_names(
    usage: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
):
    """获取去重的 framework_name 列表（一级下拉框），按 usage 过滤"""
    service = FrameworkService(session)
    names = await service.list_framework_names(usage=usage)
    return {"code": 0, "message": "ok", "data": names}


@router.get("/versions")
async def list_framework_versions(
    usage: str,
    framework_name: str,
    session: AsyncSession = Depends(get_session),
):
    """获取指定 usage + framework_name 的所有版本（二级下拉框）"""
    service = FrameworkService(session)
    items = await service.list_versions(usage, framework_name)
    return {
        "code": 0,
        "message": "ok",
        "data": [FrameworkResponse.model_validate(item, from_attributes=True) for item in items],
    }


@router.get("/detail/{framework_id}")
async def get_framework_detail(
    framework_id: int,
    session: AsyncSession = Depends(get_session),
):
    """根据ID获取框架详情"""
    service = FrameworkService(session)
    framework = await service.get_framework(framework_id)
    if framework is None:
        raise HTTPException(status_code=404, detail="Framework not found")
    return {
        "code": 0,
        "message": "ok",
        "data": FrameworkResponse.model_validate(framework, from_attributes=True),
    }


@router.post("/create")
async def create_framework(
    payload: FrameworkCreate,
    session: AsyncSession = Depends(get_session),
):
    """创建框架"""
    service = FrameworkService(session)
    framework = await service.create_framework(payload)
    return {
        "code": 0,
        "message": "ok",
        "data": FrameworkResponse.model_validate(framework, from_attributes=True),
    }


@router.put("/{framework_id}")
async def update_framework(
    framework_id: int,
    payload: FrameworkUpdate,
    session: AsyncSession = Depends(get_session),
):
    """更新框架"""
    service = FrameworkService(session)
    framework = await service.update_framework(framework_id, payload)
    if framework is None:
        raise HTTPException(status_code=404, detail="Framework not found")
    return {
        "code": 0,
        "message": "ok",
        "data": FrameworkResponse.model_validate(framework, from_attributes=True),
    }


@router.delete("/{framework_id}")
async def delete_framework(
    framework_id: int,
    session: AsyncSession = Depends(get_session),
):
    """删除框架"""
    service = FrameworkService(session)
    deleted = await service.delete_framework(framework_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Framework not found")
    return {"code": 0, "message": "ok", "data": None}
