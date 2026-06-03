"""W&B-compatible run storage models."""
from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, Column, Index, Integer, String, TIMESTAMP, UniqueConstraint, text
from sqlalchemy.dialects.mysql import BIGINT, DOUBLE, LONGTEXT
from sqlmodel import Field, SQLModel


class WandbRun(SQLModel, table=True):
    """Minimal W&B run metadata persisted by the compatibility API."""

    __tablename__ = "compass_wandb_runs"
    __table_args__ = (
        UniqueConstraint("entity", "project", "run_name", name="uk_wandb_run_identity"),
        Index("idx_wandb_project_updated", "entity", "project", "updated_at"),
    )

    id: int = Field(
        sa_column=Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True),
    )
    entity: str = Field(
        default="",
        max_length=128,
        sa_column=Column(String(128, collation="utf8mb4_general_ci"), nullable=False),
    )
    project: str = Field(
        default="",
        max_length=128,
        sa_column=Column(String(128, collation="utf8mb4_general_ci"), nullable=False),
    )
    run_name: str = Field(
        default="",
        max_length=128,
        sa_column=Column(String(128, collation="utf8mb4_general_ci"), nullable=False),
    )
    display_name: Optional[str] = Field(
        default=None,
        max_length=256,
        sa_column=Column(String(256, collation="utf8mb4_general_ci"), nullable=True),
    )
    description: Optional[str] = Field(
        default=None,
        sa_column=Column(LONGTEXT(collation="utf8mb4_general_ci"), nullable=True),
    )
    notes: Optional[str] = Field(
        default=None,
        sa_column=Column(LONGTEXT(collation="utf8mb4_general_ci"), nullable=True),
    )
    config_json: Optional[str] = Field(
        default=None,
        sa_column=Column(LONGTEXT(collation="utf8mb4_general_ci"), nullable=True),
    )
    summary_json: Optional[str] = Field(
        default=None,
        sa_column=Column(LONGTEXT(collation="utf8mb4_general_ci"), nullable=True),
    )
    sweep_name: Optional[str] = Field(
        default=None,
        max_length=256,
        sa_column=Column(String(256, collation="utf8mb4_general_ci"), nullable=True),
    )
    state: Optional[str] = Field(
        default=None,
        max_length=64,
        sa_column=Column(String(64, collation="utf8mb4_general_ci"), nullable=True),
    )
    tags_json: Optional[str] = Field(
        default=None,
        sa_column=Column(LONGTEXT(collation="utf8mb4_general_ci"), nullable=True),
    )
    uploaded_files_json: Optional[str] = Field(
        default=None,
        sa_column=Column(LONGTEXT(collation="utf8mb4_general_ci"), nullable=True),
    )
    history_line_count: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default=text("0")),
    )
    events_line_count: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default=text("0")),
    )
    log_line_count: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default=text("0")),
    )
    complete: bool = Field(
        default=False,
        sa_column=Column(Boolean, nullable=False, server_default=text("0")),
    )
    exit_code: Optional[int] = Field(
        default=None,
        sa_column=Column(Integer, nullable=True),
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(TIMESTAMP, nullable=False, server_default=text("CURRENT_TIMESTAMP")),
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"),
        ),
    )


class WandbRunFile(SQLModel, table=True):
    """Latest accumulated content for a W&B streamed/uploaded run file."""

    __tablename__ = "compass_wandb_run_files"
    __table_args__ = (
        UniqueConstraint("run_id", "file_name", name="uk_wandb_run_file"),
        Index("idx_wandb_run_file_run_id", "run_id"),
    )

    id: int = Field(
        sa_column=Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True),
    )
    run_id: int = Field(
        sa_column=Column(BIGINT(unsigned=True), nullable=False),
    )
    file_name: str = Field(
        default="",
        max_length=512,
        sa_column=Column(String(512, collation="utf8mb4_general_ci"), nullable=False),
    )
    content: Optional[str] = Field(
        default=None,
        sa_column=Column(LONGTEXT(collation="utf8mb4_general_ci"), nullable=True),
    )
    line_count: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default=text("0")),
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(TIMESTAMP, nullable=False, server_default=text("CURRENT_TIMESTAMP")),
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"),
        ),
    )


class WandbRunMetric(SQLModel, table=True):
    """Normalized metric rows parsed from wandb-history.jsonl."""

    __tablename__ = "compass_wandb_run_metrics"
    __table_args__ = (
        UniqueConstraint("run_id", "row_index", "metric_name", name="uk_wandb_metric_row_name"),
        Index("idx_wandb_metric_run_name_step", "run_id", "metric_name", "step"),
        Index("idx_wandb_metric_run_step", "run_id", "step"),
    )

    id: int = Field(
        sa_column=Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True),
    )
    run_id: int = Field(
        sa_column=Column(BIGINT(unsigned=True), nullable=False),
    )
    row_index: int = Field(
        sa_column=Column(BIGINT(unsigned=True), nullable=False),
    )
    step: Optional[int] = Field(
        default=None,
        sa_column=Column(BIGINT, nullable=True),
    )
    metric_name: str = Field(
        max_length=512,
        sa_column=Column(String(512, collation="utf8mb4_general_ci"), nullable=False),
    )
    metric_value: Optional[float] = Field(
        default=None,
        sa_column=Column(DOUBLE, nullable=True),
    )
    metric_json: Optional[str] = Field(
        default=None,
        sa_column=Column(LONGTEXT(collation="utf8mb4_general_ci"), nullable=True),
    )
    logged_at: Optional[float] = Field(
        default=None,
        sa_column=Column(DOUBLE, nullable=True),
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(TIMESTAMP, nullable=False, server_default=text("CURRENT_TIMESTAMP")),
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"),
        ),
    )
