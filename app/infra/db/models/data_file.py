"""数据文件表模型"""
from datetime import datetime

from sqlalchemy import Column, Index, String, UniqueConstraint, text
from sqlalchemy.dialects.mysql import BIGINT, CHAR, TIMESTAMP
from sqlmodel import Field, SQLModel


class DataFileBase(SQLModel):
    """数据文件基础字段"""
    repo_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="关联的仓库ID",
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
    s3_path: str = Field(
        default="",
        max_length=2048,
        sa_column=Column(
            String(2048, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="S3 完整路径",
    )
    content_hash: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            CHAR(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="文件内容的 Blake3 hash（用于去重）",
    )
    size_bytes: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="文件大小（字节）",
    )
    file_type: str = Field(
        default="",
        max_length=50,
        description="文件类型；未知时为空字符串",
        sa_column=Column(
            String(50, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
    )


class DataFile(DataFileBase, table=True):
    """数据文件表"""
    __tablename__ = "data_files"
    __table_args__ = (
        UniqueConstraint("repo_id", "content_hash", name="uniq_repo_content_hash"),
        Index("idx_repo_id", "repo_id"),
        Index("idx_repo_created_at", "repo_id", text("created_at DESC")),
        Index("idx_filename", "filename", mysql_length=191),
        Index("idx_s3_path", "s3_path", mysql_length=191),
        Index("idx_file_type", "file_type"),
        Index("idx_created_at", text("created_at DESC")),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key; data_files.id",
        ),
        description="主键，自增ID",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        description="文件首次创建时间",
        sa_column=Column(
            TIMESTAMP(fsp=3),
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP(3)"),
        ),
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        description="最后更新时间",
        sa_column=Column(
            TIMESTAMP(fsp=3),
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3)"),
        ),
    )
