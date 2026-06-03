"""文档互动表模型：评论、点赞、收藏"""
from datetime import datetime
from typing import Optional

from sqlalchemy import Column, Text, UniqueConstraint
from sqlalchemy.dialects.mysql import BIGINT
from sqlmodel import Field, SQLModel


class DocumentComment(SQLModel, table=True):
    """文档评论表（支持嵌套回复）"""
    __tablename__ = "compass_admin_document_comment"

    id: int = Field(
        sa_column=Column(BIGINT, primary_key=True, autoincrement=True),
        description="主键",
    )
    document_name: str = Field(max_length=256, index=True, description="文档名称")
    parent_id: Optional[int] = Field(
        default=None,
        sa_column=Column(BIGINT, nullable=True),
        description="父评论ID，NULL为顶级评论",
    )
    username: str = Field(max_length=128, description="评论者用户名")
    content: str = Field(sa_column=Column(Text, nullable=False), description="评论内容")
    created_at: datetime = Field(default_factory=datetime.now, description="创建时间")
    updated_at: Optional[datetime] = Field(default=None, description="更新时间")


class DocumentLike(SQLModel, table=True):
    """文档点赞表"""
    __tablename__ = "compass_admin_document_like"
    __table_args__ = (
        UniqueConstraint("document_name", "username", name="uq_doc_like_user"),
    )

    id: int = Field(
        sa_column=Column(BIGINT, primary_key=True, autoincrement=True),
        description="主键",
    )
    document_name: str = Field(max_length=256, index=True, description="文档名称")
    username: str = Field(max_length=128, description="点赞用户")
    created_at: datetime = Field(default_factory=datetime.now, description="创建时间")


class DocumentBookmark(SQLModel, table=True):
    """文档收藏表"""
    __tablename__ = "compass_admin_document_bookmark"
    __table_args__ = (
        UniqueConstraint("document_name", "username", name="uq_doc_bookmark_user"),
    )

    id: int = Field(
        sa_column=Column(BIGINT, primary_key=True, autoincrement=True),
        description="主键",
    )
    document_name: str = Field(max_length=256, index=True, description="文档名称")
    username: str = Field(max_length=128, description="收藏用户")
    created_at: datetime = Field(default_factory=datetime.now, description="创建时间")
