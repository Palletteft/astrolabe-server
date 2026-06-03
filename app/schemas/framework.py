"""框架相关 Schema"""
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel


class FrameworkCreate(BaseModel):
    """创建框架请求体"""
    name: str
    type: str
    usage: Optional[str] = None
    framework_name: str
    git: Optional[str] = None
    image_url: Optional[str] = None
    commit_id: Optional[str] = None
    entry_point: Optional[str] = None
    owner: Optional[str] = None
    ais_image_id: Optional[str] = None
    ais_image_tag: Optional[str] = None
    ais_project_id: Optional[str] = None


class FrameworkUpdate(BaseModel):
    """更新框架请求体（所有字段可选）"""
    name: Optional[str] = None
    type: Optional[str] = None
    usage: Optional[str] = None
    framework_name: Optional[str] = None
    git: Optional[str] = None
    image_url: Optional[str] = None
    commit_id: Optional[str] = None
    entry_point: Optional[str] = None
    owner: Optional[str] = None
    ais_image_id: Optional[str] = None
    ais_image_tag: Optional[str] = None
    ais_project_id: Optional[str] = None


class FrameworkResponse(BaseModel):
    """框架响应"""
    id: int
    name: str
    version: str
    type: str
    usage: Optional[str] = None
    framework_name: str
    git: Optional[str] = None
    image_url: Optional[str] = None
    commit_id: Optional[str] = None
    entry_point: Optional[str] = None
    owner: Optional[str] = None
    ais_image_id: Optional[str] = None
    ais_image_tag: Optional[str] = None
    ais_project_id: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class FrameworkListData(BaseModel):
    """框架列表分页数据"""
    total: int
    page: int
    page_size: int
    items: List[FrameworkResponse]


# ── 框架统计（Overview Dashboard） ───────────────────────────────

class FrameworkTypeCount(BaseModel):
    type: str
    count: int

class FrameworkUsageCount(BaseModel):
    usage: str
    count: int

class FrameworkNameCount(BaseModel):
    framework_name: str
    count: int

class FrameworkCombinedUsage(BaseModel):
    framework_name: str
    type: str
    usage: str
    experiment_runs: int
    eval_tasks: int

class FrameworkStatsData(BaseModel):
    total_frameworks: int = 0
    distinct_names: int = 0
    distinct_types: int = 0
    total_experiment_runs: int = 0
    total_eval_tasks: int = 0
    type_distribution: List[FrameworkTypeCount] = []
    usage_distribution: List[FrameworkUsageCount] = []
    name_distribution: List[FrameworkNameCount] = []
    combined_usage: List[FrameworkCombinedUsage] = []

class FrameworkStatsResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: Optional[FrameworkStatsData] = None
