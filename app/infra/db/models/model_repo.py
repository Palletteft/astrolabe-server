"""模型仓库表模型"""
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import Column, String, TIMESTAMP, text, TEXT
from sqlalchemy.dialects.mysql import BIGINT
from sqlmodel import Field, SQLModel


class ModelRepoBase(SQLModel):
    """模型仓库基础字段"""
    ais_project_id: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="外部 AIS 平台项目 ID",
    )
    ais_model_repo_id: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="外部 AIS 平台模型仓库 ID",
    )
    model_repo_name: str = Field(
        default="",
        max_length=1024,
        sa_column=Column(
            String(1024, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="模型仓库名称",
    )
    model_repo_description: str = Field(
        default="",
        max_length=1024,
        sa_column=Column(
            String(1024, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="模型仓库描述",
    )
    repo_metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column("metadata", TEXT, nullable=True),
        description="模型仓库元数据（JSON 格式），用于存储 megatron_model_type 等额外信息",
    )


class ModelRepo(ModelRepoBase, table=True):
    """模型仓库表"""
    __tablename__ = "compass_model_repos"

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Auto-increment primary key for experiment run config (used for internal association)",
        ),
        description="主键，自增ID",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP"),
        ),
        description="记录创建时间",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"),
        ),
        description="记录最后更新时间",
    )
