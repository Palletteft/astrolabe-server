"""逻辑模型（Registered Model）表模型"""
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import Column, Integer, JSON, String, TIMESTAMP, text
from sqlalchemy.dialects.mysql import BIGINT
from sqlmodel import Field, SQLModel


class RegisteredModelBase(SQLModel):
    """逻辑模型基础字段"""
    ais_project_id: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="AIS 项目 ID",
    )
    model_repo_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="模型仓库 ID（逻辑关联 compass_model_repos.id）",
    )
    name: str = Field(
        default="",
        max_length=256,
        sa_column=Column(
            String(256, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="逻辑模型名称",
    )
    source_experiment_run_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="来源实验运行 ID",
    )
    base_model_version_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="基础模型版本 ID",
    )
    checkpoint_step: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default=text("0")),
        description="Checkpoint 步数，0 表示最终模型，>0 表示中间产物",
    )
    created_by: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="创建者",
    )
    metadata_json: Optional[Any] = Field(
        default=None,
        sa_column=Column("metadata", JSON, nullable=True),
        description="预留扩展字段",
    )


class RegisteredModel(RegisteredModelBase, table=True):
    """逻辑模型表"""
    __tablename__ = "compass_registered_models"

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Auto-increment primary key for registered model",
        ),
        description="主键，自增 ID",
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
