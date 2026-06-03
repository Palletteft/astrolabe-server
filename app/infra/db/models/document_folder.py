"""文档中心文件夹表模型"""
from datetime import datetime
from typing import Optional

from sqlalchemy import Column
from sqlalchemy.dialects.mysql import BIGINT
from sqlmodel import Field, SQLModel


class DocumentFolderBase(SQLModel):
    name: str = Field(max_length=256, description="文件夹名称")
    parent_id: Optional[int] = Field(default=None, description="父文件夹ID，NULL表示根目录")
    creator: str = Field(max_length=128, description="创建者")
    description: Optional[str] = Field(default=None, max_length=256, description="文件夹描述")


class DocumentFolder(DocumentFolderBase, table=True):
    __tablename__ = "compass_admin_document_folder"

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
