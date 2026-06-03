"""数据平台 repo 与 AIS dataset 映射表（compass_admin_ais_repo_mapping）"""
from datetime import datetime

from sqlalchemy import Column, Index, String, UniqueConstraint, text
from sqlalchemy.dialects.mysql import BIGINT, TIMESTAMP
from sqlmodel import Field, SQLModel


class DsAisRepoMapping(SQLModel, table=True):
    """数据平台 repo 与 AIS dataset 映射表，一对多"""

    __tablename__ = "compass_admin_ais_repo_mapping"
    __table_args__ = (
        UniqueConstraint("repo_id", "ais_project_id", name="uniq_repo_ais_project"),
        Index("idx_repo_id", "repo_id"),
        Index("idx_ais_project_id", "ais_project_id"),
        Index("idx_ais_dataset_id", "ais_dataset_id"),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key; compass_admin_ais_repo_mapping.id",
        ),
        description="主键",
    )
    repo_id: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="数据平台仓库 ID；references dataset_repos.id",
    )
    ais_project_id: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="AIS 项目 ID",
    )
    ais_dataset_id: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="AIS 数据集 ID",
    )
    datasource_path: str = Field(
        default="",
        max_length=2048,
        sa_column=Column(
            String(2048, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="AIS 侧数据集数据源路径（如 HDFS URI）；无则空串",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP(fsp=3),
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP(3)"),
            comment="Row creation time",
        ),
        description="创建时间",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP(fsp=3),
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3)"),
            comment="Last update time",
        ),
        description="最后更新时间",
    )
