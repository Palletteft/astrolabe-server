"""活动摘要相关 Schema"""
from datetime import date, datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# ─── 结构化数据子模型 ───────────────────────────────────────────────────────

class DatasetActivity(BaseModel):
    """数据集上传活动"""
    repo_id: int
    repo_name: str
    namespace: str = ""
    version_seq: str = ""
    size_bytes: int = 0
    num_rows: int = 0
    created_at: Optional[str] = None


class ExperimentRunActivity(BaseModel):
    """实验运行活动"""
    run_id: int
    experiment_id: int
    experiment_name: str = ""
    run_name: str = ""
    run_description: str = ""
    status: int = 0  # 0=waiting, 1=running, 2=completed, 3=failed, 4=stopped
    status_label: str = ""
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    created_at: Optional[str] = None
    gpu_num: int = 0
    instances: int = 1
    resource_spec: str = ""
    duration_hours: Optional[float] = None
    gpu_hours: Optional[float] = None
    dataset_list: Optional[List[Dict[str, Any]]] = None


class ModelActivity(BaseModel):
    """模型产出活动"""
    model_version_id: int
    model_name: str = ""
    model_version: str = ""
    model_repo_name: str = ""
    experiment_run_id: int = 0
    created_at: Optional[str] = None


class EvaluationActivity(BaseModel):
    """评测任务活动"""
    task_id: int
    evaluation_name: str = ""
    model_name: str = ""
    task_status: str = ""
    task_list: Optional[str] = None
    created_at: Optional[str] = None
    completed_at: Optional[str] = None


class PersonalDigestData(BaseModel):
    """个人摘要的结构化数据"""
    user_email: str
    user_name: str = ""
    datasets: List[DatasetActivity] = []
    experiment_runs: List[ExperimentRunActivity] = []
    models: List[ModelActivity] = []
    evaluations: List[EvaluationActivity] = []
    summary_stats: Dict[str, Any] = Field(default_factory=dict)


class TeamDigestData(BaseModel):
    """团队摘要的结构化数据"""
    team_name: str
    members: List[PersonalDigestData] = []
    summary_stats: Dict[str, Any] = Field(default_factory=dict)


# ─── API Response 模型 ─────────────────────────────────────────────────────

class DigestItem(BaseModel):
    """摘要列表项"""
    id: int
    digest_type: str
    scope_type: str
    scope_key: str
    date_from: date
    date_to: date
    status: str
    llm_summary: Optional[str] = None
    summary_stats: Optional[Dict[str, Any]] = None
    created_at: datetime


class DigestDetail(BaseModel):
    """摘要详情"""
    id: int
    digest_type: str
    scope_type: str
    scope_key: str
    date_from: date
    date_to: date
    structured_data: Optional[Dict[str, Any]] = None
    llm_summary: Optional[str] = None
    user_notes: Optional[str] = None
    status: str
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class DigestListResponse(BaseModel):
    """摘要列表响应"""
    total: int
    page: int
    page_size: int
    items: List[DigestItem]


class GenerateDigestRequest(BaseModel):
    """手动触发生成请求"""
    digest_type: Literal["daily", "weekly"] = "daily"
    date_from: date
    date_to: date
    scope_key: Optional[str] = None


class UpdateDigestRequest(BaseModel):
    """更新摘要内容"""
    llm_summary: Optional[str] = None
    user_notes: Optional[str] = None
