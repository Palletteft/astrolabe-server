"""User 表模型（compass_admin_user）"""
from enum import Enum
from typing import Optional

from sqlalchemy import Column, Index, JSON, String, UniqueConstraint, text
from sqlalchemy.dialects.mysql import BIGINT
from sqlmodel import Field, SQLModel


class UserRole(str, Enum):
    ADMIN = "admin"
    BE = "BE"
    AE = "AE"
    TE = "TE"


class UserStatus(str, Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"


class UserBase(SQLModel):
    user_name: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Username used as login identifier",
        ),
        description="用户名，如 ray.yang",
    )
    email: str = Field(
        default="",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="Email address",
        ),
        description="邮箱，如 ray.yang@shopee.com",
    )
    team: Optional[str] = Field(
        default="Others",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=True,
            server_default=text("'Others'"),
            comment="Team name",
        ),
        description="所属团队",
    )
    team_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=True,
            comment="Team ID, references compass_admin_teams.id",
        ),
        description="所属团队 ID",
    )
    employee_type: str = Field(
        default="full_time",
        max_length=16,
        sa_column=Column(
            String(16, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'full_time'"),
            comment="Employee type: full_time or intern",
        ),
        description="员工类型：full_time / intern",
    )
    scope: str = Field(
        default="",
        max_length=512,
        sa_column=Column(
            String(512, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
            comment="User scope",
        ),
        description="用户 Scope",
    )
    # 属性名与物理列名一致，避免部分 SQLModel 版本忽略 Column("...") 首参导致查询 `role`/`status` 列
    user_role: str = Field(
        default=UserRole.AE.value,
        max_length=16,
        sa_column=Column(
            String(16, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'AE'"),
            comment="Role: admin, BE (backend), AE (app engineer), TE (test engineer)",
        ),
        description="角色：admin / BE / AE / TE",
    )
    account_status: str = Field(
        default=UserStatus.ACTIVE.value,
        max_length=16,
        sa_column=Column(
            String(16, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'active'"),
            comment="Status: active or inactive",
        ),
        description="账户状态：active / inactive",
    )


class User(UserBase, table=True):
    __tablename__ = "compass_admin_user"
    __table_args__ = (
        UniqueConstraint("user_name", name="uniq_user_name"),
        UniqueConstraint("email", name="uniq_email"),
        Index("idx_user_role", "user_role"),
        Index("idx_user_status", "account_status"),
        Index("idx_team_id", "team_id"),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key, auto-increment ID",
        ),
        description="主键 ID",
    )
    last_login_at: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Last login time (Unix timestamp, seconds); 0 if never logged in",
        ),
        description="上次登录时间（Unix 时间戳）",
    )
    ctime: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Created at (Unix timestamp, seconds)",
        ),
        description="创建时间（Unix 时间戳）",
    )
    mtime: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="Updated at (Unix timestamp, seconds)",
        ),
        description="更新时间（Unix 时间戳）",
    )
    user_properties: Optional[str] = Field(
        default=None,
        sa_column=Column(
            "user_properties",
            JSON,
            nullable=True,
            comment="User experiment properties JSON (wandb_api_key, etc.)",
        ),
        description="用户实验属性配置（JSON格式，包含wandb_api_key等）",
    )
