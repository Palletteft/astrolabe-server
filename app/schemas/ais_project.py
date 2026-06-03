"""AIS Project 相关 Schema"""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.dataset_portal import BaseResponse


class CreateAisProjectRequest(BaseModel):
    name: str = Field(max_length=255, description="项目名称")
    ais_project_id: int = Field(description="AIS 项目 ID")
    ais_suit_list: Optional[List[Dict[str, Any]]] = Field(default=None, description="AIS suit 列表")
    filesystem_id: Optional[int] = Field(default=None, description="文件系统 ID")
    model_filesystem_name: Optional[str] = Field(default=None, max_length=255, description="模型文件系统名称")


class UpdateAisProjectRequest(BaseModel):
    name: Optional[str] = Field(default=None, max_length=255, description="项目名称")
    ais_project_id: Optional[int] = Field(default=None, description="AIS 项目 ID")
    ais_suit_list: Optional[List[Dict[str, Any]]] = Field(default=None, description="AIS suit 列表")
    filesystem_id: Optional[int] = Field(default=None, description="文件系统 ID")
    model_filesystem_name: Optional[str] = Field(default=None, max_length=255, description="模型文件系统名称")
    is_deleted: Optional[bool] = Field(default=None, description="是否软删除（可置 false 恢复）")


class AisProjectItem(BaseModel):
    id: int
    name: str
    ais_project_id: int
    ais_suit_list: Optional[List[Dict[str, Any]]] = None
    filesystem_id: Optional[int] = None
    model_filesystem_name: Optional[str] = None
    is_deleted: bool = Field(default=False, description="是否已软删除")


class AisProjectListResponse(BaseResponse):
    data: List[AisProjectItem]


class AisProjectDetailResponse(BaseResponse):
    data: AisProjectItem
