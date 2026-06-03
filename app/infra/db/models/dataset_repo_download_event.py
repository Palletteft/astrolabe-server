"""数据集仓库 SDK 读凭证下载事件（用于统计下载者与次数）"""
from datetime import datetime

from sqlalchemy import Column, Index, String, text
from sqlalchemy.dialects.mysql import BIGINT, TIMESTAMP
from sqlmodel import Field, SQLModel


class DatasetRepoDownloadEvent(SQLModel, table=True):
    """每次成功签发 read 临时 S3 凭证记一条；downloader 为 API Token 解析出的 requestor（通常为邮箱）"""

    __tablename__ = "dataset_repo_download_events"
    __table_args__ = (
        Index("idx_repo_id", "repo_id"),
        Index("idx_repo_created", "repo_id", text("created_at DESC")),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key; download event id",
        ),
        description="主键",
    )
    repo_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="dataset_repos.id",
    )
    downloader: str = Field(
        default="",
        max_length=512,
        sa_column=Column(
            String(512, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="下载者标识（auth_requestor，缺省为空串）",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP(fsp=3),
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP(3)"),
        ),
        description="记录时间",
    )
