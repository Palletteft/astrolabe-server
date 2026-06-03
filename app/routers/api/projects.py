"""AIS Project 接口"""
from typing import List, Optional, Any
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db import get_session
from app.repositories.compass_ais_project_repository import CompassAisProjectRepository

router = APIRouter(prefix="/api/projects", tags=["Projects"])


class AisProjectItem(BaseModel):
    id: int
    name: str
    ais_project_id: int
    ais_suit_list: Optional[List[Any]] = None
    filesystem_id: Optional[int] = None
    model_filesystem_name: Optional[str] = None
    is_deleted: bool = False


@router.get("", summary="获取 AIS Project 列表")
async def list_projects(session: AsyncSession = Depends(get_session)):
    repo = CompassAisProjectRepository(session)
    items = await repo.list_all(include_deleted=False)
    return {
        "code": 0,
        "message": "ok",
        "data": [AisProjectItem.model_validate(item, from_attributes=True) for item in items],
    }
