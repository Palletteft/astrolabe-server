"""SFT 统计子任务进度表模型（compass_sft_stats_item）"""
from typing import Optional

from sqlalchemy import Column, Index, String, Text, UniqueConstraint, text
from sqlalchemy.dialects.mysql import BIGINT, INTEGER, TINYINT
from sqlmodel import Field, SQLModel


class SftStatsItem(SQLModel, table=True):
    """SFT 统计 backfill 子任务，每个 (version_id, config_name, split_name) 唯一一行。"""

    __tablename__ = "compass_sft_stats_item"
    __table_args__ = (
        UniqueConstraint("version_id", "config_name", "split_name", name="uniq_version_config_split"),
        Index("idx_item_status", "item_status"),
        Index("idx_repo", "repo_id"),
        Index("idx_paused", "paused"),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key, auto-increment ID",
        ),
    )
    repo_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Dataset repository ID (dataset_repos.id)",
        ),
    )
    namespace: str = Field(
        default="",
        max_length=255,
        sa_column=Column(
            String(255, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Repository namespace",
        ),
    )
    repo_name: str = Field(
        default="",
        max_length=255,
        sa_column=Column(
            String(255, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Repository name",
        ),
    )
    version_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Version PK (dataset_versions_tb.id)",
        ),
    )
    version_seq: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Version sequence or tag",
        ),
    )
    config_name: str = Field(
        default="default",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'default'"),
            comment="Config name (matches sft_stats_report key)",
        ),
    )
    split_name: str = Field(
        default="default",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'default'"),
            comment="Data split name",
        ),
    )
    item_status: str = Field(
        default="pending",
        max_length=32,
        sa_column=Column(
            "item_status",
            String(32, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'pending'"),
            comment="Sub-task status: pending / running / success / failed",
        ),
        description="pending / running / success / failed",
    )
    error_message: Optional[str] = Field(
        default=None,
        sa_column=Column(
            Text(collation="utf8mb4_general_ci"),
            nullable=True,
            comment="Error detail on failure",
        ),
    )
    last_attempt_at: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Last attempt time (Unix sec); 0 if never attempted",
        ),
    )
    duration_ms: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Last run duration in ms; 0 if no record",
        ),
    )
    retry_count: int = Field(
        default=0,
        sa_column=Column(
            INTEGER(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Retry count",
        ),
    )
    paused: int = Field(
        default=0,
        sa_column=Column(
            TINYINT,
            nullable=False,
            server_default=text("0"),
            comment="1=paused backfill until cleared",
        ),
        description="1 = skip backfill for this item until cleared",
    )
    ctime: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Created at (Unix sec)",
        ),
    )
    mtime: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Last updated at (Unix sec)",
        ),
    )
