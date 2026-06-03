"""Resource Dashboard API — 查询资源用量快照"""

import json
from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select, func, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.database import get_session
from app.infra.db.models.resource_snapshot import ResourceSnapshot

router = APIRouter(prefix="/api/v1/resources", tags=["resources"])

PROJECT_NAMES = {
    123: "Pretrain",
    100497: "LLM-RL",
    100500: "LLM-SFT",
}
RESOURCE_TYPES = ["spfs", "ais_dataset", "ais_model_repo"]


@router.get("/current")
async def get_resource_current(session: AsyncSession = Depends(get_session)):
    """返回每个 project 每种 resource_type 的最新快照"""
    results: dict = {}

    for pid, pname in PROJECT_NAMES.items():
        project_data: dict = {"ais_project_id": pid, "name": pname}
        for rtype in RESOURCE_TYPES:
            stmt = (
                select(ResourceSnapshot)
                .where(ResourceSnapshot.ais_project_id == pid, ResourceSnapshot.resource_type == rtype)
                .order_by(desc(ResourceSnapshot.created_at))
                .limit(1)
            )
            row = (await session.execute(stmt)).scalars().first()
            if row:
                project_data[rtype] = {
                    "data": json.loads(row.snapshot_data),
                    "snapshot_at": row.created_at.isoformat(),
                }
            else:
                project_data[rtype] = None
        results[str(pid)] = project_data

    return {"code": 0, "message": "success", "data": results}


@router.get("/trend")
async def get_resource_trend(
    project_id: int = Query(...),
    resource_type: str = Query("spfs"),
    days: int = Query(30),
    session: AsyncSession = Depends(get_session),
):
    """返回指定 project + resource_type 的历史趋势（每天最后一条快照）"""
    since = datetime.now() - timedelta(days=days)

    stmt = (
        select(ResourceSnapshot)
        .where(
            ResourceSnapshot.ais_project_id == project_id,
            ResourceSnapshot.resource_type == resource_type,
            ResourceSnapshot.created_at >= since,
        )
        .order_by(ResourceSnapshot.created_at)
    )
    rows = (await session.execute(stmt)).scalars().all()

    # 按天聚合：每天取最后一条
    daily: dict[str, dict] = {}
    for row in rows:
        day_key = row.created_at.strftime("%Y-%m-%d")
        data = json.loads(row.snapshot_data)
        if resource_type == "spfs":
            point = {
                "total_capacity_gb": data.get("total_capacity_gb", 0),
                "total_used_gb": data.get("total_used_gb", 0),
                "total_count": data.get("total_count", 0),
            }
        elif resource_type == "ais_dataset":
            point = {
                "total_count": data.get("total_count", 0),
                "total_usage_gb": data.get("total_usage_gb", 0),
                "dataset_usage_gb": data.get("dataset_usage_gb", 0),
                "model_usage_gb": data.get("model_usage_gb", 0),
            }
        elif resource_type == "ais_model_repo":
            point = {"total_count": data.get("total_count", 0)}
        else:
            point = {}
        daily[day_key] = {"date": day_key, **point}

    return {
        "code": 0,
        "message": "success",
        "data": list(daily.values()),
    }
