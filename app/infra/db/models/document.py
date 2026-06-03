"""文档中心表模型"""
from datetime import datetime
from typing import Optional

from sqlalchemy import Column, UniqueConstraint
from sqlalchemy.dialects.mysql import BIGINT
from sqlmodel import Field, SQLModel


class DocumentBase(SQLModel):
    """文档基础字段"""
    creator: str = Field(max_length=128, description="创建者")
    name: str = Field(max_length=256, description="文档名称")
    version: str = Field(max_length=64, description="文档版本")
    s3_url: Optional[str] = Field(default=None, max_length=512, description="S3 存储路径")
    description: Optional[str] = Field(default=None, max_length=256, description="文档描述")
    type: Optional[str] = Field(default=None, max_length=128, description="文档分类")
    tags: Optional[str] = Field(default=None, max_length=256, description="标签，逗号分隔")
    folder_id: Optional[int] = Field(default=None, description="所属文件夹ID，NULL表示根目录")
    entry_file: Optional[str] = Field(default=None, max_length=256, description="ZIP包入口HTML文件名")
    format: Optional[str] = Field(default=None, max_length=32, description="文件格式: html, markdown, pdf")


class Document(DocumentBase, table=True):
    """文档表"""
    __tablename__ = "compass_admin_document"
    __table_args__ = (
        UniqueConstraint("name", "version", name="uq_document_name_version"),
    )

    id: int = Field(
        sa_column=Column(BIGINT, primary_key=True, autoincrement=True),
        description="主键，自增ID",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        description="记录创建时间",
    )
    updated_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column("updated_at", onupdate=datetime.now),
        description="记录最后更新时间",
    )
