"""Hive 同步任务表模型"""
from datetime import datetime
from typing import Any, Dict, Optional
from sqlalchemy import Column, Index, Text, text
from sqlalchemy.dialects.mysql import BIGINT, JSON
from sqlmodel import Field, SQLModel


class HiveSyncTask(SQLModel, table=True):
    """Hive 同步任务"""
    __tablename__ = "hive_sync_tasks"
    __table_args__ = (
        Index("idx_hive_sync_status", "status"),
        Index("idx_hive_sync_created", text("created_at DESC")),
    )

    id: int = Field(
        sa_column=Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True),
    )
    namespace: str = Field(max_length=255)
    repo_name: str = Field(max_length=255)
    api_name: str = Field(max_length=512, description="Hive 表名")
    dt: str = Field(max_length=32, description="起始日期")
    partition_keys: Optional[str] = Field(default=None, max_length=512, description="逗号分隔分区键")
    description: Optional[str] = Field(default=None, max_length=1024)

    status: str = Field(max_length=32, default="pending", description="pending/running/done/failed")
    phase: Optional[str] = Field(default=None, max_length=64, description="querying_hive/writing_db/done")
    progress_msg: Optional[str] = Field(default=None, max_length=512)
    result_json: Optional[Dict[str, Any]] = Field(default=None, sa_column=Column(JSON))
    error: Optional[str] = Field(default=None, sa_column=Column(Text))

    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column("updated_at", onupdate=datetime.now),
    )
