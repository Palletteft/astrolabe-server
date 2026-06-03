"""数据平台版本与 AIS commit 映射表（compass_admin_ais_version_commit_mapping）"""
from datetime import datetime
from typing import Optional

from sqlalchemy import Column, Index, Integer, String, TEXT, UniqueConstraint, text
from sqlalchemy.dialects.mysql import BIGINT, TIMESTAMP
from sqlmodel import Field, SQLModel


class DsAisVersionCommitMapping(SQLModel, table=True):
    """数据平台版本与 AIS commit 映射表"""

    __tablename__ = "compass_admin_ais_version_commit_mapping"
    __table_args__ = (
        UniqueConstraint(
            "repo_id",
            "version_seq",
            "ais_dataset_id",
            name="uniq_repo_version_ais_dataset",
        ),
        Index("idx_repo_id", "repo_id"),
        Index("idx_ais_dataset_id", "ais_dataset_id"),
        Index("idx_ais_repo_mapping_id", "ais_repo_mapping_id"),
        Index("idx_version_seq", "version_seq"),
        Index("idx_ais_sync_status", "ais_sync_status"),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key; compass_admin_ais_version_commit_mapping.id",
        ),
        description="主键",
    )
    repo_id: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="数据平台仓库 ID",
    )
    version_seq: str = Field(
        default="",
        max_length=512,
        sa_column=Column(
            String(512, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="数据平台版本号",
    )
    ais_dataset_id: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="AIS dataset id",
    )
    ais_repo_mapping_id: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="compass_admin_ais_repo_mapping.id",
    )
    ais_commit_id: str = Field(
        default="",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="AIS commit id；待 create_commit 时为空串占位",
    )
    commit_path: str = Field(
        default="",
        max_length=512,
        sa_column=Column(
            String(512, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="datasetDir passed when creating commit",
    )
    commit_message: Optional[str] = Field(
        default=None,
        sa_column=Column(
            "commit_message",
            TEXT(collation="utf8mb4_general_ci"),
            nullable=True,
        ),
        description="description passed when creating commit",
    )
    ais_sync_status: str = Field(
        default="pending",
        max_length=50,
        sa_column=Column(
            String(50, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'pending'"),
        ),
        description="Sync task status: pending/running/success/failed/skipped",
    )
    ais_sync_error_message: Optional[str] = Field(
        default=None,
        sa_column=Column(
            "ais_sync_error_message",
            TEXT(collation="utf8mb4_general_ci"),
            nullable=True,
        ),
        description="Error message when sync fails",
    )
    ais_sync_progress: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default=text("0")),
        description="Sync progress 0-100 from GET /dataset/commit/detail",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP(fsp=3),
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP(3)"),
            comment="Row creation time",
        ),
        description="创建时间",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP(fsp=3),
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3)"),
            comment="Last update time",
        ),
        description="最后更新时间",
    )
