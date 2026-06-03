"""Team and team quota models."""
from datetime import datetime

from sqlalchemy import Column, Index, String, TIMESTAMP, UniqueConstraint, text
from sqlalchemy.dialects.mysql import BIGINT, INTEGER
from sqlmodel import Field, SQLModel


class CompassTeam(SQLModel, table=True):
    """Team table."""

    __tablename__ = "compass_admin_teams"
    __table_args__ = (
        UniqueConstraint("team_name", name="uniq_team_name"),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key",
        ),
        description="主键 ID",
    )
    team_name: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Team identifier",
        ),
        description="团队唯一标识",
    )
    display_name: str = Field(
        default="",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Display name",
        ),
        description="展示名称",
    )
    description: str = Field(
        default="",
        max_length=512,
        sa_column=Column(
            String(512, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Team description",
        ),
        description="团队描述",
    )
    team_status: str = Field(
        default="active",
        max_length=16,
        sa_column=Column(
            String(16, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'active'"),
            comment="Team status: active | inactive",
        ),
        description="团队状态：active / inactive",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP"),
            comment="Created at",
        ),
        description="创建时间",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"),
            comment="Updated at",
        ),
        description="更新时间",
    )


class CompassTeamQuota(SQLModel, table=True):
    """Team resource quota table."""

    __tablename__ = "compass_admin_team_quotas"
    __table_args__ = (
        UniqueConstraint("team_id", "ais_project_id", name="uniq_team_project"),
        Index("idx_ais_project", "ais_project_id"),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key",
        ),
        description="主键 ID",
    )
    team_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Team ID, references compass_admin_teams.id",
        ),
        description="团队 ID",
    )
    ais_project_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="AIS project ID, references compass_ais_project.ais_project_id",
        ),
        description="AIS 项目 ID",
    )
    quota_type: str = Field(
        default="dedicated",
        max_length=16,
        sa_column=Column(
            String(16, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'dedicated'"),
            comment="Quota type: dedicated | shared",
        ),
        description="配额类型：dedicated / shared",
    )
    gpu_quota: int = Field(
        default=0,
        sa_column=Column(
            INTEGER(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="GPU quota count",
        ),
        description="GPU 配额数量",
    )
    fs_quota_tb: int = Field(
        default=0,
        sa_column=Column(
            INTEGER(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Filesystem quota in TB",
        ),
        description="文件系统配额（TB）",
    )
    description: str = Field(
        default="",
        max_length=256,
        sa_column=Column(
            String(256, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Quota description",
        ),
        description="配额描述",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP"),
            comment="Created at",
        ),
        description="创建时间",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"),
            comment="Updated at",
        ),
        description="更新时间",
    )
