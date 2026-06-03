"""实验表模型"""
from datetime import datetime

from sqlalchemy import Column, Index, String, TIMESTAMP, UniqueConstraint, text
from sqlalchemy.dialects.mysql import BIGINT
from sqlmodel import Field, SQLModel


class ExperimentBase(SQLModel):
    """实验基础字段"""
    ais_project_id: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="外部 AIS 平台项目 ID",
    )
    ais_experiment_id: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="外部 AIS 平台实验 ID",
    )
    experiment_name: str = Field(
        default="",
        max_length=1024,
        sa_column=Column(
            String(1024, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="实验名称",
    )
    experiment_description: str = Field(
        default="",
        max_length=1024,
        sa_column=Column(
            String(1024, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="实验描述",
    )
    creator: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="实验负责人",
    )
    file_system_id_list: str = Field(
        default="",
        max_length=256,
        sa_column=Column(
            String(256, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="文件系统ID列表，逗号分隔",
    )


class Experiment(ExperimentBase, table=True):
    """实验表"""
    __tablename__ = "compass_experiments"
    __table_args__ = (
        UniqueConstraint("ais_experiment_id", name="uniq_ais_experiment_id"),
        Index("idx_owner", "creator"),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Auto-increment primary key for experiment (used for internal association)",
        ),
        description="主键，自增ID",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP"),
        ),
        description="记录创建时间",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"),
        ),
        description="记录最后更新时间",
    )
