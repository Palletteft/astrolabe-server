"""Auth Token 相关 Schema（ds_compass_auth_tab）"""
from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.dataset_portal import BaseResponse


class CreateAuthTokenRequest(BaseModel):
    """创建 Token 请求体；requestor 由服务端根据 Cookie 解析；role 由 compass_admin_user 表中用户角色自动映射，前端不传"""
    name: Optional[str] = Field(default=None, max_length=255, description="展示名称（如 key 描述）")
    ais_project_id: int = Field(
        default=0,
        description="AIS 项目 ID，同步到 AIS 时使用；须为 compass_ais_project 表中已配置的项目 ID，0 表示未绑定",
    )


class CreateAuthTokenResponse(BaseModel):
    """创建 Token 成功后的返回；api_key 仅在此接口返回一次"""
    id: int = Field(description="主键 ID，ds_compass_auth_tab.id")
    requestor: str = Field(description="创建者邮箱")
    name: Optional[str] = Field(default=None, description="展示名称")
    ais_project_id: int = Field(description="AIS 项目 ID，同步到 AIS 时使用")
    status_flag: str = Field(description="状态（如 1=启用）", examples=["1"])
    api_key: str = Field(description="API Key，仅创建时返回，请妥善保存")
    ctime: int = Field(description="创建时间（Unix 时间戳）")


class AuthTokenListItem(BaseModel):
    """Token 列表项（含 api_key，用于列表与管理）"""
    id: int = Field(description="主键 ID，ds_compass_auth_tab.id")
    requestor: str = Field(description="创建者邮箱")
    name: Optional[str] = Field(default=None, description="展示名称")
    ais_project_id: int = Field(description="AIS 项目 ID，同步到 AIS 时使用")
    status_flag: str = Field(description="状态（如 0=禁用, 1=启用）")
    api_key: str = Field(description="API Key，ds_compass_auth_tab.api_key")
    role: str = Field(default="full", description="数据集权限：full / algorithm（算法角色对评测集仅前10行、禁止下载）")
    ctime: int = Field(description="创建时间（Unix 时间戳）")
    mtime: int = Field(description="更新时间（Unix 时间戳）")
    last_used_at: Optional[int] = Field(default=None, description="最后使用时间（Unix 时间戳）")


class AuthTokenListResponse(BaseResponse):
    """获取 Token 列表响应"""
    data: List[AuthTokenListItem]


class CreateAuthTokenDataResponse(BaseResponse):
    """创建 Token 成功响应"""
    data: CreateAuthTokenResponse


class DeleteAuthTokenResponse(BaseResponse):
    """删除 Token 成功响应"""
    data: Optional[dict] = None


class WhitelistValidateData(BaseModel):
    """校验白名单响应 data"""
    allowed: bool = Field(description="是否在白名单内")


class WhitelistValidateResponse(BaseResponse):
    """校验白名单响应"""
    data: WhitelistValidateData
