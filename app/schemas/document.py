"""文档中心相关 Schema"""
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.dataset_portal import BaseResponse


class DocumentItem(BaseModel):
    id: int = Field(description="记录ID")
    creator: str = Field(description="创建者")
    name: str = Field(description="文档名称")
    version: str = Field(description="版本号")
    s3_url: Optional[str] = Field(default=None, description="S3 路径")
    description: Optional[str] = Field(default=None, description="描述")
    type: Optional[str] = Field(default=None, description="分类")
    tags: Optional[str] = Field(default=None, description="标签，逗号分隔")
    folder_id: Optional[int] = Field(default=None, description="所属文件夹ID")
    entry_file: Optional[str] = Field(default=None, description="ZIP包入口HTML文件名")
    format: Optional[str] = Field(default=None, description="文件格式: html, markdown, pdf")
    created_at: Optional[datetime] = Field(default=None, description="创建时间")
    updated_at: Optional[datetime] = Field(default=None, description="更新时间")
    total_versions: int = Field(default=1, description="该文档的总版本数")
    like_count: int = Field(default=0, description="点赞数")
    comment_count: int = Field(default=0, description="评论数")
    bookmark_count: int = Field(default=0, description="收藏数")


class ListDocumentsResponse(BaseResponse):
    data: Optional[List[DocumentItem]] = None
    total: Optional[int] = None
    page: Optional[int] = None
    page_size: Optional[int] = None


class DocumentDetailResponse(BaseResponse):
    data: Optional[DocumentItem] = None


class DocumentVersionsResponse(BaseResponse):
    """同名文档的所有版本"""
    data: Optional[List[DocumentItem]] = None


class CreateDocumentResponse(BaseResponse):
    data: Optional[DocumentItem] = None


class DocumentContentResponse(BaseResponse):
    data: Optional[str] = Field(default=None, description="HTML 文档内容")


class UpdateDocumentRequest(BaseModel):
    name: Optional[str] = Field(default=None, description="文档名称")
    description: Optional[str] = Field(default=None, description="描述")
    type: Optional[str] = Field(default=None, description="分类")
    tags: Optional[str] = Field(default=None, description="标签，逗号分隔")
