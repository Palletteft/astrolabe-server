"""Auth 表模型（对应 ds_compass_auth_tab）"""
from enum import IntEnum
from sqlalchemy import Column, Index, String, text
from sqlalchemy.dialects.mysql import BIGINT
from sqlmodel import Field, SQLModel


class AuthStatus(IntEnum):
    """Auth 状态枚举"""
    DISABLED = 0
    ENABLED = 1


class AuthBase(SQLModel):
    """Auth 基础字段"""
    requestor: str = Field(
        max_length=64,
        default="",
        description="创建者邮箱地址",
    )
    updater: str = Field(
        max_length=64,
        default="",
        description="更新者邮箱地址",
    )
    name: str = Field(
        default="",
        max_length=255,
        description="展示名称（如 key 描述）；列名 display_name",
        sa_column=Column("display_name", String(255), nullable=False, server_default=text("''")),
    )
    employee_code: str = Field(
        default="",
        max_length=100,
        description="SeaTalk employee code，用于 OpenClaw relay 路由",
        sa_column=Column("employee_code", String(100), nullable=False, server_default=text("''")),
    )
    ais_project_id: int = Field(
        default=0,
        description="AIS 项目 ID，同步到 AIS 时使用（LLM=123, MUG=100290, LLM-Auto=100476）；0 表示当前 token 未绑定默认 AIS project",
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
    )
    status_flag: str = Field(
        max_length=64,
        default="",
        description="状态（0=禁用, 1=启用）",
    )
    api_key: str = Field(
        max_length=512,
        default="",
        description="API key",
    )
    role: str = Field(
        default="full",
        max_length=32,
        description="数据集权限角色：full=完整权限，algorithm=算法（对评测集仅可查看前10行、禁止下载）；列名 dataset_role",
        sa_column=Column("dataset_role", String(32), nullable=False, server_default=text("'full'")),
    )


class Auth(AuthBase, table=True):
    """Auth 表（ds_compass_auth_tab）"""
    __tablename__ = "ds_compass_auth_tab"
    __table_args__ = (
        # 按 requestor 查列表并 ORDER BY id DESC
        Index("idx_requestor", "requestor", "id"),
        # 按 api_key + status_flag 鉴权（高频）
        Index("idx_ak_status", "api_key", "status_flag", mysql_length={"api_key": 191}),
    )

    id: int = Field(
        sa_column=Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True),
        description="主键ID",
    )
    ctime: int = Field(
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="创建时间（Unix 时间戳）",
    )
    mtime: int = Field(
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="更新时间（Unix 时间戳）",
    )
    last_used_at: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="最后使用时间（Unix）；0 表示从未使用",
    )
