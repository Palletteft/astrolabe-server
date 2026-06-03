"""User 相关 Schema"""
from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.dataset_portal import BaseResponse


class CreateUserRequest(BaseModel):
    user_name: str = Field(max_length=64, description="用户名，如 ray.yang")
    email: str = Field(max_length=128, description="邮箱，如 ray.yang@shopee.com")
    team: str = Field(default="Others", max_length=128, description="所属团队")
    team_id: Optional[int] = Field(default=None, ge=1, description="所属团队 ID")
    employee_type: str = Field(
        default="full_time",
        max_length=16,
        description="员工类型：full_time / intern",
    )
    scope: str = Field(default="", max_length=512, description="用户 Scope")
    role: str = Field(
        default="AE",
        description="角色：admin / BE / AE / TE",
    )


class UpdateUserRequest(BaseModel):
    role: Optional[str] = Field(default=None, description="角色：admin / BE / AE / TE")
    status: Optional[str] = Field(default=None, description="状态：active / inactive")
    team: Optional[str] = Field(default=None, max_length=128, description="所属团队")
    team_id: Optional[int] = Field(default=None, ge=1, description="所属团队 ID")
    employee_type: Optional[str] = Field(default=None, max_length=16, description="员工类型：full_time / intern")
    scope: Optional[str] = Field(default=None, max_length=512, description="用户 Scope")


class UserItem(BaseModel):
    id: int
    user_name: str
    email: str
    team: Optional[str] = None
    team_id: Optional[int] = None
    employee_type: str
    scope: str
    role: str
    status: str
    last_login_at: Optional[int] = None
    ctime: int
    mtime: int


class UserListResponse(BaseResponse):
    data: List[UserItem]


class UserDetailResponse(BaseResponse):
    data: UserItem


class UserValidateData(BaseModel):
    allowed: bool = Field(description="用户是否在用户表中且状态为 active")
    role: Optional[str] = Field(default=None, description="用户角色")


class UserValidateResponse(BaseResponse):
    data: UserValidateData
