"""模型版本相关 Schema"""
from datetime import datetime
from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict, Field


# ─── List Response ───────────────────────────────────────────────────────────

class BenchmarkItem(BaseModel):
    """评估指标"""
    name: str
    score: float


class ModelDatasetInfo(BaseModel):
    """模型列表中的数据集信息"""
    repo_name: Optional[str] = None
    version: Optional[str] = None
    configs: Optional[List[str]] = None


class ModelVersionFormatItem(BaseModel):
    """逻辑模型下的具体格式版本"""
    id: int
    model_name: str
    model_format: str = "huggingface"
    checkpoint_step: int = 0
    ais_project_id: Optional[str] = None
    ais_model_id: Optional[str] = None
    ais_model_version: Optional[str] = None
    created_at: datetime
    has_completed_eval: bool = False

    model_config = ConfigDict(from_attributes=True)


class RegisteredModelListItem(BaseModel):
    """逻辑模型列表单条数据"""
    registered_model_id: int
    registered_model_name: str
    primary_version_id: int
    primary_model_name: str
    checkpoint_step: int = 0
    experiment_name: Optional[str] = None
    experiment_run_id: Optional[int] = None
    experiment_run_name: Optional[str] = None
    entry_point: Optional[str] = None
    framework_id: Optional[int] = None
    framework_version: Optional[str] = None
    owner: str
    dataset: Optional[ModelDatasetInfo] = None
    benchmarks: List[BenchmarkItem] = []
    created_at: datetime
    base_model_version_id: Optional[int] = None
    base_model_name: Optional[str] = None
    base_model_repo_id: Optional[int] = None
    model_ip: Optional[str] = None
    inference_status: Optional[int] = None
    ais_inference_exp_run_id: Optional[str] = None
    formats: List[ModelVersionFormatItem] = []

    model_config = ConfigDict(from_attributes=True)


class RegisteredModelListData(BaseModel):
    """逻辑模型分页列表数据"""
    total: int
    list: List[RegisteredModelListItem]


class RegisteredModelListResponse(BaseModel):
    """逻辑模型列表响应"""
    code: int = 0
    message: str = "success"
    data: RegisteredModelListData


# ─── Detail Response ─────────────────────────────────────────────────────────

class LineageNode(BaseModel):
    """血缘图节点"""
    id: int
    model_name: str
    type: str
    dataset: Optional[str] = None
    version: Optional[str] = None
    experiment_run_id: Optional[int] = None
    experiment_run_name: Optional[str] = None


class ModelLineage(BaseModel):
    """血缘图数据"""
    upstream: List[LineageNode] = []
    current: Optional[LineageNode] = None
    downstream: List[LineageNode] = []


class EvaluationResultItem(BaseModel):
    """评估结果"""
    benchmark_name: str
    score: float
    max_score: Optional[float] = None


class ModelVersionDetail(BaseModel):
    """模型版本详情"""
    id: int
    model_name: str
    registered_model_id: Optional[int] = None
    registered_model_name: Optional[str] = None
    model_version: Optional[str] = None
    checkpoint_step: Optional[int] = None
    model_path: Optional[str] = None
    model_format: str = "huggingface"
    experiment_name: Optional[str] = None
    experiment_run_id: Optional[int] = None
    experiment_run_name: Optional[str] = None
    entry_point: Optional[str] = None
    framework_id: Optional[int] = None
    framework_version: Optional[str] = None
    owner: str
    base_model_name: Optional[str] = None
    base_model_version_id: Optional[int] = None
    dataset: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    # inference 相关字段
    model_ip: Optional[str] = None
    inference_status: Optional[int] = None
    ais_inference_exp_run_id: Optional[str] = None
    ais_project_id: Optional[str] = None
    ais_model_id: Optional[str] = None
    ais_model_version: Optional[str] = None
    model_lineage: ModelLineage
    evaluation_results: List[EvaluationResultItem] = []
    model_cfg: Optional[Any] = None

    model_config = ConfigDict(from_attributes=True)


class ModelVersionDetailResponse(BaseModel):
    """模型版本详情响应"""
    code: int = 0
    message: str = "success"
    data: Optional[ModelVersionDetail] = None


class ModelRegistrationTaskItem(BaseModel):
    """模型注册任务"""
    id: int
    hf_repo_id: str
    ais_model_id: Optional[int] = None
    version_name: str
    status: str
    progress_msg: Optional[str] = None
    error: Optional[str] = None
    ais_model_version_id: Optional[str] = None
    model_repo_id: Optional[int] = None
    registered_model_id: Optional[int] = None
    registered_model_name: Optional[str] = None
    model_version_id: Optional[int] = None
    created_by: Optional[str] = None
    created_at: Optional[datetime] = None


class CreateModelRegistrationTaskData(BaseModel):
    task_id: int


class CreateModelRegistrationTaskResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: CreateModelRegistrationTaskData


class ModelRegistrationTaskListResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: List[ModelRegistrationTaskItem]


class ModelRegistrationTaskDetailResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: ModelRegistrationTaskItem


class ModelRegistrationPrepareUploadRequest(BaseModel):
    """准备本地模型上传所需上下文"""
    model_type: str = Field(description="模型类型，如 Qwen3-8B")
    ais_project_id: Optional[str] = Field(default=None, description="AIS project ID，可选")


class ModelRegistrationRepoResolveData(BaseModel):
    """本地模型上传时解析到的模型仓库"""
    model_type: Optional[str] = None
    canonical_model_type: Optional[str] = None
    model_repo_id: int
    model_repo_name: str
    ais_project_id: str
    ais_model_id: str
    ais_email: str
    ais_token: str
    ais_host: str


class ModelRegistrationRepoResolveResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: ModelRegistrationRepoResolveData


class RegisterUploadedModelRequest(BaseModel):
    """登记已经上传到 AIS 的本地模型"""
    model_repo_id: int = Field(description="compass_model_repos.id")
    ais_model_id: Optional[str] = Field(default=None, description="AIS model repo ID; 默认取 model_repo.ais_model_repo_id")
    ais_model_version_id: str = Field(description="AIS upload 返回的 model version ID")
    version_name: str = Field(description="模型版本名称")
    version_desc: Optional[str] = Field(default=None, description="模型版本描述")
    registered_model_name: Optional[str] = Field(default=None, description="逻辑模型名称，默认取 version_name")
    model_name: Optional[str] = Field(default=None, description="模型版本展示名称，默认取 registered_model_name/version_name")
    model_path: Optional[str] = Field(default=None, description="原始本地 HF 目录或 AIS 路径")
    model_format: str = Field(default="huggingface", description="模型格式")
    base_model_version_id: Optional[int] = None
    checkpoint_step: int = 0
    creator: Optional[str] = Field(default=None, description="模型负责人，不传则使用 API key 对应的 requestor")
    model_cfg: Optional[Any] = Field(default=None, alias="model_config")


class RegisterUploadedModelData(BaseModel):
    model_repo_id: int
    registered_model_id: int
    model_version_id: int
    ais_model_id: str
    ais_model_version_id: str
    created: bool = True


class RegisterUploadedModelResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: RegisterUploadedModelData


# ─── Inference IP Callback ──────────────────────────────────────────────────

class UpdateInferenceIPRequest(BaseModel):
    """推理服务 IP 回调请求"""
    inference_ip: str


class UpdateInferenceIPResponse(BaseModel):
    """推理服务 IP 回调响应"""
    code: int = 0
    message: str = "success"


# ─── Launch Inference ───────────────────────────────────────────────────────

class LaunchInferenceRequest(BaseModel):
    """启动推理服务请求"""
    framework_id: int
    ais_project_id: str
    shm: Optional[int] = None
    gpu_count: Optional[int] = Field(default=None, description="GPU 数量，可选 1, 2, 4, 8, 16 或 32")


class LaunchInferenceResponse(BaseModel):
    """启动推理服务响应"""
    code: int = 0
    message: str = "success"


# ─── Inference Failed Callback ─────────────────────────────────────────────

class InferenceFailedResponse(BaseModel):
    """推理失败回调响应"""
    code: int = 0
    message: str = "success"


# ─── Stop Inference ────────────────────────────────────────────────────────

class StopInferenceResponse(BaseModel):
    """停止推理服务响应"""
    code: int = 0
    message: str = "success"


# ─── Model Stats (for overview dashboard) ─────────────────────────────────────

class ModelRepoCount(BaseModel):
    """按模型仓库聚合"""
    model_repo_id: int
    model_repo_name: str
    count: int


class ModelCreatorStats(BaseModel):
    """按创建者聚合"""
    creator: str
    total: int
    base_models: int = 0
    finetuned_models: int = 0
    inference_active: int = 0


class ModelInferenceStatusCount(BaseModel):
    """推理状态分布"""
    status: Optional[str]
    count: int


class ModelFrameworkCount(BaseModel):
    """按训练框架/方法聚合"""
    entry_point: str
    count: int


class ModelEvalCoverage(BaseModel):
    """评测覆盖率"""
    evaluated: int
    unevaluated: int


class BaseModelPopularity(BaseModel):
    """基座模型热度"""
    base_model_version_id: int
    base_model_name: str
    finetuned_count: int


class ModelTrendPoint(BaseModel):
    """创建趋势中的一个时间点"""
    date: str
    count: int


class ModelStatsData(BaseModel):
    """模型统计数据（Overview Dashboard）"""
    total_models: int
    total_repos: int
    total_base_models: int = 0
    total_finetuned_models: int = 0
    active_inference: int = 0
    repo_distribution: List[ModelRepoCount] = []
    creator_stats: List[ModelCreatorStats] = []
    inference_status_distribution: List[ModelInferenceStatusCount] = []
    framework_distribution: List[ModelFrameworkCount] = []
    eval_coverage: Optional[ModelEvalCoverage] = None
    base_model_popularity: List[BaseModelPopularity] = []


class ModelStatsResponse(BaseModel):
    """模型统计响应"""
    code: int = 0
    message: str = "success"
    data: Optional[ModelStatsData] = None


class ModelTrendResponse(BaseModel):
    """模型创建趋势响应"""
    code: int = 0
    message: str = "success"
    data: Optional[List[ModelTrendPoint]] = None
