"""文件上传任务表模型"""
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import Column, Index, JSON, String, TEXT, text
from sqlalchemy.dialects.mysql import BIGINT, CHAR, DATETIME, TIMESTAMP
from sqlmodel import Field, SQLModel

# started_at / completed_at use DATETIME(3): epoch sentinel allowed (TIMESTAMP defaults are validator-sensitive).
FILE_UPLOAD_TASK_TS_SENTINEL = datetime(1970, 1, 1, 0, 0, 0)


class FileUploadTaskBase(SQLModel):
    """文件上传任务基础字段"""
    version_task_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="关联的版本任务ID",
    )
    repo_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="关联的仓库ID",
    )

    content_hash: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            CHAR(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="文件内容 hash",
    )
    filename: str = Field(
        default="",
        max_length=1024,
        sa_column=Column(
            String(1024, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="文件名",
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
        description="任务状态：pending, uploading, success, failed, skipped（列名 task_status，避免保留字 status）",
    )

    size_bytes: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="文件大小（字节）",
    )
    uploaded_bytes: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="已上传字节数",
    )
    s3_path: str = Field(
        default="",
        max_length=2048,
        sa_column=Column(
            String(2048, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="S3 路径；待上传为空串",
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


class FileUploadTask(FileUploadTaskBase, table=True):
    """文件上传任务表"""
    __tablename__ = "file_upload_tasks"
    __table_args__ = (
        Index("idx_version_task_id", "version_task_id"),
        Index("idx_repo_id", "repo_id"),
        Index("idx_content_hash", "content_hash"),
        Index("idx_status", "task_status"),
        Index("idx_status_created_at", "task_status", text("created_at DESC")),
        Index("idx_version_task_created_at", "version_task_id", text("created_at DESC")),
        Index("idx_version_task_status", "version_task_id", "task_status"),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key; file_upload_tasks.id",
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
        default_factory=lambda: FILE_UPLOAD_TASK_TS_SENTINEL,
        sa_column=Column(
            DATETIME(fsp=3),
            nullable=False,
            server_default=text("'1970-01-01 00:00:00'"),
        ),
        description="任务开始时间；epoch 表示尚未开始",
    )
    completed_at: datetime = Field(
        default_factory=lambda: FILE_UPLOAD_TASK_TS_SENTINEL,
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
