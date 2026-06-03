"""文档中心文件夹相关 Schema"""
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.dataset_portal import BaseResponse


class DocumentFolderItem(BaseModel):
    id: int = Field(description="文件夹ID")
    name: str = Field(description="文件夹名称")
    parent_id: Optional[int] = Field(default=None, description="父文件夹ID")
    creator: str = Field(description="创建者")
    description: Optional[str] = Field(default=None, description="描述")
    created_at: Optional[datetime] = Field(default=None, description="创建时间")
    updated_at: Optional[datetime] = Field(default=None, description="更新时间")
    document_count: int = Field(default=0, description="文件夹内文档数（去重name）")
    subfolder_count: int = Field(default=0, description="子文件夹数")


class ListFoldersResponse(BaseResponse):
    data: Optional[List[DocumentFolderItem]] = None


class FolderDetailResponse(BaseResponse):
    data: Optional[DocumentFolderItem] = None


class FolderPathResponse(BaseResponse):
    data: Optional[List[DocumentFolderItem]] = None


class CreateFolderRequest(BaseModel):
    name: str = Field(max_length=256, description="文件夹名称")
    parent_id: Optional[int] = Field(default=None, description="父文件夹ID")
    description: Optional[str] = Field(default=None, max_length=256, description="描述")
    creator: str = Field(max_length=128, description="创建者")


class RenameFolderRequest(BaseModel):
    name: str = Field(max_length=256, description="新名称")
