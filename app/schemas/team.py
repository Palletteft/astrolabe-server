"""Team and quota schemas."""
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.dataset_portal import BaseResponse


class CreateTeamRequest(BaseModel):
    team_name: str = Field(max_length=64, description="团队唯一标识")
    display_name: str = Field(default="", max_length=128, description="展示名称")
    description: str = Field(default="", max_length=512, description="团队描述")
    team_status: str = Field(default="active", max_length=16, description="团队状态：active / inactive")


class UpdateTeamRequest(BaseModel):
    team_name: Optional[str] = Field(default=None, max_length=64, description="团队唯一标识")
    display_name: Optional[str] = Field(default=None, max_length=128, description="展示名称")
    description: Optional[str] = Field(default=None, max_length=512, description="团队描述")
    team_status: Optional[str] = Field(default=None, max_length=16, description="团队状态：active / inactive")


class TeamItem(BaseModel):
    id: int
    team_name: str
    display_name: str
    description: str
    team_status: str
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class TeamListData(BaseModel):
    total: int
    page: int
    page_size: int
    items: List[TeamItem]


class TeamListResponse(BaseResponse):
    data: TeamListData


class TeamDetailResponse(BaseResponse):
    data: TeamItem


class CreateTeamQuotaRequest(BaseModel):
    team_id: int = Field(ge=1, description="团队 ID")
    ais_project_id: int = Field(ge=1, description="AIS 项目 ID")
    quota_type: str = Field(default="dedicated", max_length=16, description="配额类型：dedicated / shared")
    gpu_quota: int = Field(default=0, ge=0, description="GPU 配额数量")
    fs_quota_tb: int = Field(default=0, ge=0, description="文件系统配额（TB）")
    description: str = Field(default="", max_length=256, description="配额描述")


class UpdateTeamQuotaRequest(BaseModel):
    team_id: Optional[int] = Field(default=None, ge=1, description="团队 ID")
    ais_project_id: Optional[int] = Field(default=None, ge=1, description="AIS 项目 ID")
    quota_type: Optional[str] = Field(default=None, max_length=16, description="配额类型：dedicated / shared")
    gpu_quota: Optional[int] = Field(default=None, ge=0, description="GPU 配额数量")
    fs_quota_tb: Optional[int] = Field(default=None, ge=0, description="文件系统配额（TB）")
    description: Optional[str] = Field(default=None, max_length=256, description="配额描述")


class TeamQuotaItem(BaseModel):
    id: int
    team_id: int
    team_name: Optional[str] = None
    team_display_name: Optional[str] = None
    team_status: Optional[str] = None
    ais_project_id: int
    ais_project_name: Optional[str] = None
    quota_type: str
    gpu_quota: int
    fs_quota_tb: int
    description: str
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class TeamQuotaListData(BaseModel):
    total: int
    page: int
    page_size: int
    items: List[TeamQuotaItem]


class TeamQuotaListResponse(BaseResponse):
    data: TeamQuotaListData


class TeamQuotaDetailResponse(BaseResponse):
    data: TeamQuotaItem
