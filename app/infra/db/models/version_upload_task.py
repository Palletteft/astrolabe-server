"""版本上传任务表模型"""
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import Column, Index, JSON, String, TEXT, text
from sqlalchemy.dialects.mysql import BIGINT, DATETIME, TIMESTAMP
from sqlmodel import Field, SQLModel

# started_at / completed_at use DATETIME(3): epoch sentinel allowed (TIMESTAMP defaults are validator-sensitive).
VERSION_UPLOAD_TASK_TS_SENTINEL = datetime(1970, 1, 1, 0, 0, 0)


class VersionUploadTaskBase(SQLModel):
    """版本上传任务基础字段"""
    repo_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="关联的仓库ID",
    )
    version_seq: str = Field(
        default="",
        max_length=100,
        sa_column=Column(
            "version_seq",
            String(100, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="版本号",
    )
    branch: str = Field(
        default="main",
        max_length=100,
        sa_column=Column(
            String(100, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'main'"),
        ),
        description="分支名",
    )

    status: str = Field(
        default="pending",
        max_length=50,
        sa_column=Column(
            "task_status",
            String(50, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'pending'"),
        ),
        description="任务状态：pending, running, success, failed, cancelled（列名 task_status，避免 MySQL 保留字 status）",
    )

    total_files: int = Field(
        default=0,
        sa_column=Column("total_files", nullable=False, server_default=text("0")),
        description="总文件数",
    )
    completed_files: int = Field(
        default=0,
        sa_column=Column("completed_files", nullable=False, server_default=text("0")),
        description="已完成文件数",
    )
    failed_files: int = Field(
        default=0,
        sa_column=Column("failed_files", nullable=False, server_default=text("0")),
        description="失败文件数",
    )

    error_message: Optional[str] = Field(
        default=None,
        sa_column=Column("error_message", TEXT(collation="utf8mb4_general_ci"), nullable=True),
        description="错误信息",
    )
    error_details: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column("error_details", JSON, nullable=True),
        description="详细错误信息（JSON格式）",
    )

    created_by: str = Field(
        default="",
        max_length=255,
        sa_column=Column(
            String(255, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="创建者标识",
    )
    commit_message: Optional[str] = Field(
        default=None,
        sa_column=Column("commit_message", TEXT(collation="utf8mb4_general_ci"), nullable=True),
        description="版本提交信息，创建任务时传入，完成时写入 dataset_versions_tb",
    )
    client_version: str = Field(
        default="",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="创建该版本时使用的客户端/SDK 版本，完成上传时写入版本表",
    )


class VersionUploadTask(VersionUploadTaskBase, table=True):
    """版本上传任务表"""
    __tablename__ = "version_upload_tasks"
    __table_args__ = (
        Index("idx_repo_id", "repo_id"),
        Index("idx_repo_version_seq", "repo_id", "version_seq"),
        Index("idx_status", "task_status"),
        Index("idx_created_at", text("created_at DESC")),
        Index("idx_status_created_at", "task_status", text("created_at DESC")),
        Index("idx_repo_created_at", "repo_id", text("created_at DESC")),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key; version_upload_tasks.id",
        ),
        description="主键，自增ID",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP(fsp=3),
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP(3)"),
        ),
        description="任务创建时间",
    )
    started_at: datetime = Field(
        default_factory=lambda: VERSION_UPLOAD_TASK_TS_SENTINEL,
        sa_column=Column(
            DATETIME(fsp=3),
            nullable=False,
            server_default=text("'1970-01-01 00:00:00'"),
        ),
        description="任务开始时间；epoch 表示尚未开始",
    )
    completed_at: datetime = Field(
        default_factory=lambda: VERSION_UPLOAD_TASK_TS_SENTINEL,
        sa_column=Column(
            DATETIME(fsp=3),
            nullable=False,
            server_default=text("'1970-01-01 00:00:00'"),
        ),
        description="任务完成时间；epoch 表示未完成",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP(fsp=3),
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3)"),
        ),
        description="最后更新时间",
    )
