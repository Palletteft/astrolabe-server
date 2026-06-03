"""Eval Category 相关 Schema"""
from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.dataset_portal import BaseResponse


class CreateEvalCategoryRequest(BaseModel):
    l1: str = Field(max_length=255, description="一级分类")
    l2: str = Field(max_length=255, description="二级分类")
    task_name: str = Field(max_length=255, description="任务名称（三级）")
    sheet_list: Optional[str] = Field(default=None, max_length=512, description="归属通道，逗号分隔")
    status: int = Field(default=0, description="0=在分类 API 中返回，非 0 不返回")
    task_type: Optional[str] = Field(default=None, max_length=32, description="agent 或 harness")
    requires_aenv: Optional[int] = Field(default=0, description="是否需要 aenv 环境，0=否 1=是")
    agent_config: Optional[str] = Field(default=None, description="agent 配置 JSON")


class UpdateEvalCategoryRequest(BaseModel):
    l1: Optional[str] = Field(default=None, max_length=255, description="一级分类")
    l2: Optional[str] = Field(default=None, max_length=255, description="二级分类")
    task_name: Optional[str] = Field(default=None, max_length=255, description="任务名称（三级）")
    sheet_list: Optional[str] = Field(default=None, max_length=512, description="归属通道，逗号分隔")
    status: Optional[int] = Field(default=None, description="0=在分类 API 中返回，非 0 不返回")
    task_type: Optional[str] = Field(default=None, max_length=32, description="agent 或 harness")
    requires_aenv: Optional[int] = Field(default=None, description="是否需要 aenv 环境，0=否 1=是")
    agent_config: Optional[str] = Field(default=None, description="agent 配置 JSON")


class EvalCategoryItem(BaseModel):
    id: int
    l1: str
    l2: str
    task_name: str
    sheet_list: Optional[str] = None
    status: int
    task_type: Optional[str] = None
    requires_aenv: Optional[int] = None
    agent_config: Optional[str] = None


class EvalCategoryListResponse(BaseResponse):
    data: List[EvalCategoryItem]


class EvalCategoryDetailResponse(BaseResponse):
    data: EvalCategoryItem
