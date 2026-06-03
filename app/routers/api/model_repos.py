"""模型仓库 CRUD API"""
import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db import get_session
from app.infra.db.models.model_repo import ModelRepo
from app.repositories.model_repo_repository import ModelRepoRepository
from app.schemas.model_repo import (
    UpdateModelRepoRequest,
    ModelRepoDetailResponse,
    ModelRepoUpdateResponse,
    ModelRepoResponseItem,
)


token_required_model_repos_router = APIRouter(prefix="/api/v1/model_repos", tags=["ModelRepo"])


def _parse_metadata(metadata_str: Optional[str]) -> Optional[dict]:
    """解析 metadata JSON 字符串"""
    if not metadata_str:
        return None
    try:
        return json.loads(metadata_str)
    except (json.JSONDecodeError, TypeError):
        return None


def _model_repo_to_response(repo: ModelRepo) -> ModelRepoResponseItem:
    """将 ModelRepo 模型转为响应 schema"""
    metadata = _parse_metadata(repo.repo_metadata) if isinstance(repo.repo_metadata, str) else repo.repo_metadata
    return ModelRepoResponseItem(
        id=repo.id,
        ais_project_id=repo.ais_project_id,
        ais_model_repo_id=repo.ais_model_repo_id,
        model_repo_name=repo.model_repo_name,
        model_repo_description=repo.model_repo_description,
        megatron_model_type=metadata.get("megatron_model_type") if metadata else None,
        created_at=repo.created_at,
        updated_at=repo.updated_at,
    )


@token_required_model_repos_router.get("/{model_repo_id}", response_model=ModelRepoDetailResponse)
async def get_model_repo(
    model_repo_id: int,
    session: AsyncSession = Depends(get_session),
):
    """根据 ID 获取模型仓库详情"""
    repo = ModelRepoRepository(session)
    model_repo = await repo.get_by_id(model_repo_id)
    if model_repo is None:
        raise HTTPException(status_code=404, detail="Model repo not found")
    return ModelRepoDetailResponse(data=_model_repo_to_response(model_repo))


@token_required_model_repos_router.put("/{model_repo_id}", response_model=ModelRepoUpdateResponse)
async def update_model_repo(
    model_repo_id: int,
    body: UpdateModelRepoRequest,
    session: AsyncSession = Depends(get_session),
):
    """更新模型仓库"""
    repo_repo = ModelRepoRepository(session)
    model_repo = await repo_repo.get_by_id(model_repo_id)
    if model_repo is None:
        raise HTTPException(status_code=404, detail="Model repo not found")

    update_data = {}
    if body.model_repo_name is not None:
        update_data["model_repo_name"] = body.model_repo_name
    if body.model_repo_description is not None:
        update_data["model_repo_description"] = body.model_repo_description
    if body.megatron_model_type is not None:
        # 更新 metadata 中的 megatron_model_type
        metadata = _parse_metadata(model_repo.repo_metadata) if isinstance(model_repo.repo_metadata, str) else model_repo.repo_metadata
        metadata = dict(metadata) if metadata else {}
        metadata["megatron_model_type"] = body.megatron_model_type
        update_data["repo_metadata"] = json.dumps(metadata)

    if update_data:
        model_repo = await repo_repo.update_by_id(model_repo_id, update_data)

    return ModelRepoUpdateResponse(data=_model_repo_to_response(model_repo))
