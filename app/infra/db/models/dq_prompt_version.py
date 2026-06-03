"""数据质量评估 - Prompt 版本管理表模型"""
from datetime import datetime
from typing import Optional

from sqlalchemy import Column, Index, Text
from sqlalchemy.dialects.mysql import BIGINT, JSON as MYSQL_JSON
from sqlmodel import Field, SQLModel


class DqPromptVersion(SQLModel, table=True):
    """Prompt 版本表，存储 SFT 数据质量评估的 prompt"""

    __tablename__ = "compass_dq_prompt_versions"
    __table_args__ = (
        Index("idx_is_active", "is_active"),
        Index("idx_project_id", "project_id"),
        Index("idx_prompt_id", "prompt_id"),
    )

    id: int = Field(
        sa_column=Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True),
        description="主键，自增ID",
    )
    project_id: int = Field(description="关联 compass_ais_project.id")
    prompt_id: Optional[str] = Field(default=None, max_length=64, description="Prompt 标识，相同 prompt_id 的记录为同一 prompt 的不同版本")
    scene: int = Field(default=1, description="场景：1=数据质量评估")
    version: str = Field(max_length=32, description="版本号，如 v1.0.0")
    name: str = Field(max_length=128, description="版本名称")
    description: Optional[str] = Field(
        default=None,
        sa_column=Column("description", Text, nullable=True),
        description="版本说明",
    )
    system_prompt: str = Field(
        sa_column=Column("system_prompt", Text, nullable=False),
        description="完整的 system prompt",
    )
    user_prompt: str = Field(
        sa_column=Column("user_prompt", Text, nullable=False),
        description="user prompt 模板，含 {instruction} 和 {response} 占位符",
    )
    tools: Optional[str] = Field(
        default=None,
        sa_column=Column("tools", MYSQL_JSON, nullable=False),
        description="function calling tool schema (数组)",
    )

    is_active: int = Field(default=0, description="是否为当前激活版本 0/1")
    creator: Optional[str] = Field(default=None, max_length=64, description="创建人")
    created_at: datetime = Field(
        default_factory=datetime.now,
        description="记录创建时间",
    )
    updated_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column("updated_at", onupdate=datetime.now),
        description="记录最后更新时间",
    )
