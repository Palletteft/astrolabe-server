"""活动摘要表模型（compass_activity_digests）"""
from datetime import date, datetime
from typing import Any, Dict, Optional

from sqlalchemy import Column, DATE, Index, String, Text, text
from sqlalchemy.dialects.mysql import BIGINT, JSON, TIMESTAMP
from sqlmodel import Field, SQLModel


class ActivityDigest(SQLModel, table=True):
    """活动摘要表，存储自动生成的日报/周报"""

    __tablename__ = "compass_admin_activity_digests"
    __table_args__ = (
        Index("idx_scope", "scope_type", "scope_key"),
        Index("idx_digest_type", "digest_type"),
        Index("idx_date_range", "date_from", "date_to"),
        Index("idx_status", "status"),
        Index("idx_created_at", text("created_at DESC")),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key, auto-increment ID",
        ),
    )
    digest_type: str = Field(
        default="daily",
        max_length=16,
        sa_column=Column(
            String(16, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'daily'"),
            comment="Digest type: daily or weekly",
        ),
        description="摘要类型：daily / weekly",
    )
    scope_type: str = Field(
        default="personal",
        max_length=16,
        sa_column=Column(
            String(16, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'personal'"),
            comment="Scope type: personal or team",
        ),
        description="范围类型：personal / team",
    )
    scope_key: str = Field(
        default="",
        max_length=255,
        sa_column=Column(
            String(255, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Scope identifier: user email for personal, team name for team",
        ),
        description="范围标识：个人为 email，团队为 team name",
    )
    date_from: date = Field(
        sa_column=Column(
            DATE,
            nullable=False,
            comment="Report start date (inclusive)",
        ),
        description="报告起始日期（含）",
    )
    date_to: date = Field(
        sa_column=Column(
            DATE,
            nullable=False,
            comment="Report end date (inclusive)",
        ),
        description="报告截止日期（含）",
    )
    structured_data: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column(
            JSON,
            nullable=True,
            comment="Structured activity data (JSON)",
        ),
        description="结构化活动数据（JSON）",
    )
    llm_summary: Optional[str] = Field(
        default=None,
        sa_column=Column(
            Text(collation="utf8mb4_general_ci"),
            nullable=True,
            comment="LLM-generated natural language summary",
        ),
        description="LLM 生成的自然语言总结",
    )
    status: str = Field(
        default="pending",
        max_length=16,
        sa_column=Column(
            String(16, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'pending'"),
            comment="Status: pending, generating, completed, failed",
        ),
        description="状态：pending / generating / completed / failed",
    )
    error_message: Optional[str] = Field(
        default=None,
        sa_column=Column(
            Text(collation="utf8mb4_general_ci"),
            nullable=True,
            comment="Error message on failure",
        ),
        description="失败时的错误信息",
    )
    user_notes: Optional[str] = Field(
        default=None,
        sa_column=Column(
            Text(collation="utf8mb4_general_ci"),
            nullable=True,
            comment="User-appended notes",
        ),
        description="用户追加的备注",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP"),
        ),
        description="创建时间",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"),
        ),
        description="更新时间",
    )
