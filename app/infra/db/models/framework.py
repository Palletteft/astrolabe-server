"""框架镜像表模型"""
from datetime import datetime

from sqlalchemy import Column, DateTime, Index, String, UniqueConstraint, text
from sqlalchemy.dialects.mysql import BIGINT
from sqlmodel import Field, SQLModel


class FrameworkBase(SQLModel):
    """框架基础字段（列名避开 MySQL 保留字：display_name / framework_type / framework_usage / owner_account）"""

    name: str = Field(
        default="",
        max_length=255,
        sa_column=Column(
            "display_name",
            String(255, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Display name",
        ),
        description="名称",
    )
    version: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Version string, e.g. v1/v2",
        ),
        description="版本，v1/v2...",
    )
    type: str = Field(
        default="",
        max_length=32,
        sa_column=Column(
            "framework_type",
            String(32, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Framework task type: SFT / CPT / RL",
        ),
        description="框架类型: SFT / CPT / RL",
    )
    usage: str = Field(
        default="",
        max_length=32,
        sa_column=Column(
            "framework_usage",
            String(32, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Usage: Training / Inference",
        ),
        description="用途: Training / Inference",
    )
    framework_name: str = Field(
        default="",
        max_length=255,
        sa_column=Column(
            String(255, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Framework name, e.g. llama_factory",
        ),
        description="框架名称，如 llama_factory",
    )
    git: str = Field(
        default="",
        max_length=1024,
        sa_column=Column(
            String(1024, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Git repository URL",
        ),
    )
    image_url: str = Field(
        default="",
        max_length=1024,
        sa_column=Column(
            String(1024, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Framework image URL",
        ),
    )
    commit_id: str = Field(
        default="",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Git commit id used to build the base image",
        ),
    )
    entry_point: str = Field(
        default="",
        sa_column=Column(
            "entry_point",
            String(4096, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Base image entrypoint",
        ),
        description="基础镜像的 entrypoint",
    )
    owner: str = Field(
        default="",
        max_length=255,
        sa_column=Column(
            "owner_account",
            String(255, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Owner account",
        ),
        description="负责人",
    )
    ais_image_id: str = Field(
        default="",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="AIS platform image ID",
        ),
    )
    ais_image_tag: str = Field(
        default="",
        max_length=255,
        sa_column=Column(
            String(255, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="AIS platform image tag",
        ),
    )
    ais_project_id: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="AIS project ID",
        ),
    )


class Framework(FrameworkBase, table=True):
    """框架镜像表"""
    __tablename__ = "compass_frameworks"
    __table_args__ = (
        Index("idx_usage_framework", "framework_usage", "framework_name"),
        UniqueConstraint("framework_name", "version", name="uniq_framework_version"),
        Index("idx_owner", "owner_account"),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key, auto-increment ID",
        ),
        description="主键，自增ID",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            DateTime,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP"),
            comment="Created at",
        ),
        description="记录创建时间",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            DateTime,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"),
            comment="Last updated at",
        ),
        description="记录最后更新时间",
    )
