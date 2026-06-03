"""AIS 项目表（compass_ais_project）"""
from typing import Any, Dict, List, Optional

from sqlalchemy import Column, JSON, String, text
from sqlalchemy.dialects.mysql import BIGINT, TINYINT
from sqlmodel import Field, SQLModel


class CompassAisProject(SQLModel, table=True):
    """AIS 项目表"""

    __tablename__ = "compass_ais_project"

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key; compass_ais_project.id",
        ),
        description="主键",
    )
    # DB 列 project_display_name：避免 MySQL 保留字 name；Python 仍用 name。
    name: str = Field(
        default="",
        max_length=255,
        sa_column=Column(
            "project_display_name",
            String(255, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="AIS project display name in Compass (slug source for namespace)",
        ),
        description="AIS 项目在 Compass 侧的展示名",
    )
    ais_project_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="AIS platform project ID",
        ),
        description="AIS 项目 ID",
    )
    ais_suit_list: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        sa_column=Column(
            "ais_suit_list",
            JSON,
            nullable=True,
            comment="AIS suit list (JSON)",
        ),
        description="AIS suit 列表（JSON）",
    )
    filesystem_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Filesystem ID; 0 when unset",
        ),
        description="文件系统 ID",
    )
    model_filesystem_name: str = Field(
        default="",
        max_length=255,
        sa_column=Column(
            "model_filesystem_name",
            String(255, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Model filesystem name; empty when unset",
        ),
        description="模型文件系统名称",
    )
    is_deleted: bool = Field(
        default=False,
        sa_column=Column(
            "is_deleted",
            TINYINT(1),
            nullable=False,
            server_default=text("0"),
            comment="Soft delete flag; 1=removed from active use",
        ),
        description="是否已删除（软删除，不参与 Token/同步等有效项目集合）",
    )
