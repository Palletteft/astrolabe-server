"""模型仓库 Schema"""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class UpdateModelRepoRequest(BaseModel):
    """更新模型仓库请求"""
    model_repo_name: Optional[str] = None
    model_repo_description: Optional[str] = None
    megatron_model_type: Optional[str] = Field(default=None, description="Megatron 模型类型，存储在 metadata 中")


class ModelRepoResponseItem(BaseModel):
    """模型仓库响应"""
    id: int
    ais_project_id: str
    ais_model_repo_id: str
    model_repo_name: str
    model_repo_description: str
    megatron_model_type: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ModelRepoDetailResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: Optional[ModelRepoResponseItem] = None


class ModelRepoUpdateResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: Optional[ModelRepoResponseItem] = None
