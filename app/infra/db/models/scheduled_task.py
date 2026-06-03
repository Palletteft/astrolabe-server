"""Scheduled Task 表模型（compass_admin_scheduled_task）"""
from typing import Any, Dict, Optional

from sqlalchemy import Column, Index, JSON, String, Text, UniqueConstraint, text
from sqlalchemy.dialects.mysql import BIGINT, INTEGER, TINYINT
from sqlmodel import Field, SQLModel


class ScheduledTask(SQLModel, table=True):
    """调度任务定义表"""

    __tablename__ = "compass_admin_scheduled_task"
    __table_args__ = (
        UniqueConstraint("task_name", name="uniq_task_name"),
        Index("idx_enabled_next_run", "enabled", "next_run_at"),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key, auto-increment ID",
        ),
    )
    task_name: str = Field(
        default="",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Unique task identifier",
        ),
        description="Unique task identifier",
    )
    task_type: str = Field(
        default="general",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'general'"),
            comment="Category: data_sync, cleanup, report, etc.",
        ),
    )
    # 属性名与物理列 task_description 一致（避免部分 SQLModel 版本忽略 Column 首参）
    task_description: Optional[str] = Field(
        default=None,
        sa_column=Column(
            Text(collation="utf8mb4_general_ci"),
            nullable=True,
            comment="Human-readable description (nullable TEXT)",
        ),
    )
    task_function: str = Field(
        default="",
        max_length=256,
        sa_column=Column(
            String(256, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Registered function key, e.g. example.hello_world",
        ),
    )
    schedule_type: str = Field(
        default="interval",
        max_length=32,
        sa_column=Column(
            String(32, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'interval'"),
            comment="interval, cron, or once",
        ),
    )
    schedule_value: str = Field(
        default="300",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'300'"),
            comment="Interval seconds, cron expression, or ignored for once",
        ),
    )
    task_payload: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column(JSON, nullable=True, comment="Optional JSON payload passed to task function"),
        description="Optional JSON payload passed to the task function",
    )
    enabled: int = Field(
        default=1,
        sa_column=Column(
            TINYINT,
            nullable=False,
            server_default=text("1"),
            comment="Whether enabled: 0/1",
        ),
    )
    timeout_seconds: int = Field(
        default=90,
        sa_column=Column(
            INTEGER(unsigned=True),
            nullable=False,
            server_default=text("90"),
            comment="Run timeout in seconds",
        ),
    )
    max_retries: int = Field(
        default=0,
        sa_column=Column(
            INTEGER(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Maximum retries",
        ),
    )
    last_run_at: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Last run start (Unix sec); 0 if never started",
        ),
    )
    last_run_status: str = Field(
        default="",
        max_length=32,
        sa_column=Column(
            String(32, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Last run status: empty/running/success/failed, etc.",
        ),
    )
    last_run_duration_ms: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Last run duration in milliseconds",
        ),
    )
    last_error: Optional[str] = Field(
        default=None,
        sa_column=Column(
            Text(collation="utf8mb4_general_ci"),
            nullable=True,
            comment="Error message from last failure",
        ),
    )
    next_run_at: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Next scheduled time (Unix sec); 0 if not scheduled",
        ),
    )
    executor_node: str = Field(
        default="",
        max_length=256,
        sa_column=Column(
            String(256, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Hostname/node that last claimed this task",
        ),
        description="Hostname/node that last claimed this task",
    )
    env_tag: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Environment tag; empty = any executor",
        ),
        description="Environment tag; empty = any executor",
    )
    created_by: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Creator username",
        ),
    )
    ctime: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Created at (Unix sec)",
        ),
    )
    mtime: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Updated at (Unix sec)",
        ),
    )
