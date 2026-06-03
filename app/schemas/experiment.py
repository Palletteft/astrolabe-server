"""实验相关 Schema"""
from datetime import datetime
from enum import IntEnum
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from app.schemas.user_experiment_property import WandbApiKeyConfig


class ExperimentRunStatus(IntEnum):
    DISPATCHING = -2
    QUEUED = -1
    WAITING = 0
    RUNNING = 1
    COMPLETED = 2
    FAILED = 3
    STOPPED = 4


# ─── Get Run Detail Response ─────────────────────────────────────────────────

# ─── Create Request ──────────────────────────────────────────────────────────

class BaseModelInput(BaseModel):
    """创建 Run 时的基础模型"""
    model_id: int


class DatasetInfo(BaseModel):
    """创建 Run 时的数据集"""
    repo_id: int
    repo_name: Optional[str] = None
    version: Optional[str] = None
    configs: Optional[List[str]] = None
    ratio: Optional[float] = None


class OutputModelInput(BaseModel):
    """创建 Run 时预注册的输出模型"""
    name: str
    output_model_path: Optional[str] = None
    upload_checkpoints: Optional[bool] = None


class ExperimentConfigInput(BaseModel):
    """创建 Run 时的训练配置文件"""
    file_name: str
    file_id: Optional[str] = None
    file_content: Optional[str] = None
    file_system_path: Optional[str] = None


class CreateExperimentRunRequest(BaseModel):
    """创建实验 Run 请求体"""
    ais_project_id: str
    ais_experiment_id: str
    framework: str
    task_type: str
    entry_point_reversion: str
    creator: str
    run_name: str
    run_description: Optional[str] = None
    image_address: Optional[str] = None
    suit_id: Optional[str] = None
    file_system_id: Optional[str] = None
    instances: Optional[int] = None
    shm: Optional[int] = None
    output_model_path: Optional[str] = None
    base_model_list: Optional[List[BaseModelInput]] = None
    dataset_list: Optional[List[DatasetInfo]] = None
    output_models: Optional[List[OutputModelInput]] = None
    training_config_list: Optional[List[ExperimentConfigInput]] = None
    wandb_config: Optional[WandbApiKeyConfig] = None
    auto_eval_config: Optional[dict] = Field(default=None, description="自动评测配置，训练完成后自动创建评测任务")
    priority: Optional[int] = Field(default=10, ge=1, le=10, description="排队优先级")

    model_config = ConfigDict(extra="allow")

    @model_validator(mode="after")
    def validate_dataset_ratios(self):
        if self.dataset_list and len(self.dataset_list) > 0:
            is_cpt_megatron = self.task_type == "CPT" and "megatron" in self.framework.lower()
            ratios = [d.ratio for d in self.dataset_list if d.ratio is not None]
            if is_cpt_megatron:
                # For CPT Megatron: if any ratio is set, all must be set and sum to 1
                if len(ratios) > 0:
                    if len(ratios) != len(self.dataset_list):
                        raise ValueError("All datasets must have ratio values, or all must be empty")
                    total = sum(ratios)
                    if abs(total - 1.0) > 0.001:
                        raise ValueError(f"Ratios must sum to 1 (current sum: {total})")
        return self


# ─── Create Response ─────────────────────────────────────────────────────────

class CreateExperimentRunResponse(BaseModel):
    """创建实验 Run 响应"""
    ais_experiment_id: str
    ais_run_id: str = Field(description="AIS Run ID；异步排队阶段为空字符串，调度成功后写回 run 详情")
    status: int
    output_model_ids: List[str] = Field(default_factory=list)
    queue_id: Optional[int] = Field(default=None, description="内部队列记录 ID；异步提交时返回")
    run_id: Optional[int] = Field(default=None, description="内部 ExperimentRun ID；异步提交时可用于详情、停止等接口")


# ─── Get Run Detail Response ─────────────────────────────────────────────────

# ─── Get Run Detail Response ─────────────────────────────────────────────────

class BaseModelDetail(BaseModel):
    """基础模型信息"""
    registered_model_id: Optional[int] = None
    registered_model_name: Optional[str] = None
    ais_model_id: Optional[str] = None
    ais_version_id: Optional[str] = None
    base_model_path: Optional[str] = None
    version_name: Optional[str] = None


class ExperimentRunDetail(BaseModel):
    """实验运行详情，对应 compass_experiment_runs 表"""
    id: int
    ais_project_id: str
    ais_experiment_id: str
    ais_experiment_run_id: str
    experiment_id: int
    entrypoint_id: int
    dataset_list: Optional[str] = None
    training_config_list: Optional[str] = None
    creator: str
    experiment_run_status: int
    completed_at: Optional[datetime] = None
    experiment_run_metadata: Optional[str] = None
    output_model_path: Optional[str] = None  # 从 experiment_run_metadata 中提取
    output_model_name: Optional[str] = None  # 从 output_model_snapshot 中提取
    upload_checkpoints: Optional[bool] = None  # 从 output_model_snapshot 中提取
    base_model: Optional[BaseModelDetail] = None  # 基础模型信息
    created_at: datetime
    updated_at: Optional[datetime] = None
    queue_state: Optional[str] = Field(
        default=None,
        description="排队状态: queued=排队中, dispatching=资源预留并提交 AIS 中, None=非队列态",
    )
    queued_at: Optional[datetime] = Field(default=None, description="入队时间；作为历史记录保留")

    model_config = ConfigDict(from_attributes=True)


class ExperimentRunDetailResponse(BaseModel):
    """实验运行详情响应"""
    code: int = 0
    message: str = "success"
    data: Optional[ExperimentRunDetail] = None


# ─── Update Request ───────────────────────────────────────────────────────────

class OutputModelResult(BaseModel):
    """Update Run 时携带的 checkpoint 模型信息"""
    ais_model_id: str
    ais_model_version: str
    checkpoint_step: int
    model_format: str = "huggingface"

    model_config = ConfigDict(extra="allow")


class UpdateExperimentRunRequest(BaseModel):
    """更新实验 Run 请求体"""
    status: ExperimentRunStatus
    completed_at: Optional[int] = None  # Unix timestamp (秒)
    output_models: Optional[List[OutputModelResult]] = None
    # 请求体中的 "model_config" 字段；因与 Pydantic V2 保留的 model_config 冲突，
    # 使用 alias 映射，代码中通过 payload.training_config 访问
    training_config: Optional[Any] = Field(None, alias="model_config")

    # populate_by_name=True 仅在本类生效，允许同时使用 alias 和属性名赋值
    model_config = ConfigDict(extra="allow", populate_by_name=True)


# ─── Update Response ──────────────────────────────────────────────────────────

class UpdateExperimentRunResponse(BaseModel):
    """更新实验 Run 响应"""
    run_id: str
    status: int

    model_config = ConfigDict(extra="allow")


class StopExperimentRunResponse(BaseModel):
    """停止实验 Run 响应"""
    run_id: str
    status: int
    is_stopped: bool = True


# ─── Experiment List ──────────────────────────────────────────────────────────

class ExperimentBaseModelItem(BaseModel):
    """实验列表中的基础模型信息"""
    id: int
    name: str
    registered_model_id: Optional[int] = None
    registered_model_name: Optional[str] = None
    model_repo_id: Optional[int] = None
    model_repo_name: Optional[str] = None
    ais_model_id: Optional[str] = None
    ais_model_version_id: Optional[str] = None
    base_model_path: Optional[str] = None


class ExperimentOutputModelItem(BaseModel):
    """实验列表中的产出模型信息"""
    id: Optional[int] = None
    name: str
    registered_model_id: Optional[int] = None
    registered_model_name: Optional[str] = None
    model_repo_id: Optional[int] = None
    ais_model_id: Optional[str] = None
    ais_model_version_id: Optional[str] = None
    base_model_path: Optional[str] = None


class ExperimentItem(BaseModel):
    """实验列表单条数据"""
    id: int
    experiment_id: str
    ais_experiment_run_id: Optional[str] = None
    run_name: Optional[str] = None
    run_description: Optional[str] = None
    entry_point: Optional[str] = None
    framework_id: Optional[int] = None
    framework_version: Optional[str] = None
    owner: str
    resource: Optional[str] = None
    base_models: List[ExperimentBaseModelItem] = []
    datasets: List[DatasetInfo] = []
    output_model: Optional[ExperimentOutputModelItem] = None
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    status: int = 0
    is_stopped: bool = False
    ais_link: Optional[str] = None
    failure_analysis_summary: Optional[str] = None
    queue_state: Optional[str] = Field(
        default=None,
        description="排队状态: queued=排队中, dispatching=资源预留并提交 AIS 中, None=非队列态",
    )
    queued_at: Optional[datetime] = Field(default=None, description="入队时间；作为历史记录保留")


class ExperimentListData(BaseModel):
    """分页列表数据"""
    total: int
    page: int
    page_size: int
    items: List[ExperimentItem]


class ExperimentListResponse(BaseModel):
    """实验列表响应（通用包装格式）"""
    code: int = 0
    message: str = "success"
    data: ExperimentListData


# ─── Experiment Options (for dropdown) ───────────────────────────────────────

class ExperimentOptionItem(BaseModel):
    ais_experiment_id: str
    ais_project_id: str
    experiment_name: str
    creator: Optional[str] = None
    created_at: Optional[datetime] = None
    file_system_id_list: Optional[str] = None


class ExperimentOptionsResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: List[ExperimentOptionItem]


# ─── AIS Realtime Experiment Dashboard ───────────────────────────────────────

class AisRealtimeExperimentItem(BaseModel):
    id: int
    parentId: Optional[int] = None
    name: str = ""
    description: Optional[str] = None
    owner: str = ""
    ownerTeam: Optional[str] = None
    entrypoint: Optional[str] = None
    env: List[Dict[str, Any]] = []
    filesystemList: List[Dict[str, Any]] = []
    image: Optional[Dict[str, Any]] = None
    instancesCount: Optional[int] = None
    suitDescription: Optional[str] = None
    startTime: Optional[int] = None
    runTime: Optional[int] = None
    gpuUtilization: Optional[float] = None
    gpuUtilizationWindowSeconds: Optional[int] = None
    gpuUtilizationError: Optional[str] = None
    datasets: List[Dict[str, Any]] = []
    modelPath: List[Any] = []
    outputModels: Optional[Any] = None
    detailError: Optional[str] = None


class AisRealtimeExperimentListData(BaseModel):
    projectId: int
    zone: str
    gpuId: int
    type: str
    gpuUtilizationRange: Optional[str] = None
    total: int
    items: List[AisRealtimeExperimentItem]


class AisRealtimeExperimentListResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: AisRealtimeExperimentListData


class AisRealtimeRunGpuMetricPoint(BaseModel):
    timestamp: int
    value: float


class AisRealtimeRunGpuMetricItem(BaseModel):
    key: str
    title: str
    unit: str = "%"
    value: Optional[float] = None
    summary: Dict[str, Optional[float]] = Field(default_factory=dict)
    points: List[AisRealtimeRunGpuMetricPoint] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class AisRealtimeRunGpuMetricsData(BaseModel):
    projectId: int
    parentId: Optional[int] = None
    runId: int
    runName: str = ""
    gpuUtilizationRange: Optional[str] = None
    windowSeconds: Optional[int] = None
    app: Optional[str] = None
    metrics: List[AisRealtimeRunGpuMetricItem]
    warnings: List[str] = Field(default_factory=list)


class AisRealtimeRunGpuMetricsResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: AisRealtimeRunGpuMetricsData


# ─── Model Repo / Version Options (for dropdown) ─────────────────────────────

class ModelRepoOptionItem(BaseModel):
    id: int
    model_repo_name: str
    megatron_model_type: Optional[str] = None


class ModelRepoOptionsResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: List[ModelRepoOptionItem]


class ModelVersionOptionItem(BaseModel):
    id: int
    model_name: str
    creator: str = ""


class ModelVersionOptionsResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: List[ModelVersionOptionItem]


# ─── Dataset Repo / Version Options (for dropdown) ───────────────────────────

class DatasetRepoOptionItem(BaseModel):
    id: int
    display_name: str  # "namespace/repo_name"


class DatasetRepoOptionsResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: List[DatasetRepoOptionItem]


class DatasetVersionOptionItem(BaseModel):
    id: int
    version_seq: str
    commit_message: Optional[str] = None
    all_configs: List[Dict] = []
    schema_format: Optional[str] = None


class DatasetVersionOptionsResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: List[DatasetVersionOptionItem]


# ─── Full Detail (for detail page) ───────────────────────────────────────────

class ExperimentRunFullDetail(BaseModel):
    """实验运行完整详情（用于前端 detail 页面）"""
    id: int
    experiment_id: str              # ais_experiment_id
    run_name: Optional[str] = None
    run_description: Optional[str] = None
    entry_point: Optional[str] = None
    task_type: Optional[str] = None
    framework_name: Optional[str] = None
    framework_version: Optional[str] = None
    image_address: Optional[str] = None
    owner: str
    ais_project_id: str
    ais_experiment_id: str
    ais_experiment_run_id: str
    gpu_label: Optional[str] = None
    suit_id: Optional[str] = None
    instances: Optional[int] = None
    base_models: List[ExperimentBaseModelItem] = []
    output_model: Optional[ExperimentOutputModelItem] = None
    datasets: List[DatasetInfo] = []
    training_configs: List[Dict[str, Any]] = []
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    status: int = 0
    is_stopped: bool = False
    ais_link: Optional[str] = None
    experiment_property: Optional[Dict[str, Any]] = None  # 存储用户的 wandb 等实验配置
    upload_checkpoints: Optional[bool] = None
    failure_analysis: Optional[Dict[str, Any]] = None
    queue_state: Optional[str] = Field(
        default=None,
        description="排队状态: queued=排队中, dispatching=资源预留并提交 AIS 中, None=非队列态",
    )
    queued_at: Optional[datetime] = Field(default=None, description="入队时间；作为历史记录保留")


class ExperimentRunFullDetailResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: Optional[ExperimentRunFullDetail] = None


# ─── Experiment Monitor (Prometheus proxy) ───────────────────────────────────

class ExperimentMonitorVariables(BaseModel):
    cluster: str
    namespace: str
    app: str
    exp_id: str
    pod_regex: str
    pods: List[str] = []


class ExperimentMonitorMetricPoint(BaseModel):
    timestamp: int
    value: float


class ExperimentMonitorMetricSummary(BaseModel):
    min: Optional[float] = None
    max: Optional[float] = None
    avg: Optional[float] = None
    latest: Optional[float] = None


class ExperimentMonitorMetricSeries(BaseModel):
    key: str
    title: str
    query: str
    legend: Optional[str] = None
    labels: Dict[str, str] = {}
    points: List[ExperimentMonitorMetricPoint] = []
    summary: ExperimentMonitorMetricSummary


class ExperimentMonitorMetric(BaseModel):
    key: str
    title: str
    unit: str
    query: str
    points: List[ExperimentMonitorMetricPoint] = []
    summary: ExperimentMonitorMetricSummary
    series: List[ExperimentMonitorMetricSeries] = []


class ExperimentMonitorMetricsData(BaseModel):
    run_id: int
    variables: ExperimentMonitorVariables
    start: int
    end: int
    step: int
    overall_metrics: List[ExperimentMonitorMetric] = []
    metrics: List[ExperimentMonitorMetric] = []
    instance_metrics: List[ExperimentMonitorMetric] = []
    warnings: List[str] = []


class ExperimentMonitorMetricsResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: ExperimentMonitorMetricsData


# ─── Experiment Stats (for overview dashboard) ───────────────────────────────

class ExperimentStatusCount(BaseModel):
    status: int
    count: int

class ExperimentProjectCount(BaseModel):
    ais_project_id: str
    count: int

class ExperimentDailyTrendPoint(BaseModel):
    date: str
    waiting: int = 0
    running: int = 0
    completed: int = 0
    failed: int = 0
    stopped: int = 0
    total: int = 0
    total_gpu_duration_sec: int = 0

class ExperimentDailyTrendResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: List["ExperimentDailyTrendPoint"] = []


class ExperimentRunRef(BaseModel):
    id: int
    name: str

class ExperimentEvalCoverage(BaseModel):
    evaluated: int = 0
    unevaluated: int = 0

class ExperimentCreatorStats(BaseModel):
    creator: str
    total: int
    status_0: int = 0
    status_1: int = 0
    status_2: int = 0
    status_3: int = 0
    status_4: int = 0
    total_duration_sec: int = 0
    total_gpu_duration_sec: int = 0
    evaluated: int = 0
    unevaluated: int = 0
    evaluated_runs: List[ExperimentRunRef] = []
    unevaluated_runs: List[ExperimentRunRef] = []

class ExperimentTeamStats(BaseModel):
    team: Optional[str] = None
    total: int
    status_0: int = 0
    status_1: int = 0
    status_2: int = 0
    status_3: int = 0
    status_4: int = 0
    total_duration_sec: int = 0
    total_gpu_duration_sec: int = 0
    evaluated: int = 0
    unevaluated: int = 0
    evaluated_runs: List[ExperimentRunRef] = []
    unevaluated_runs: List[ExperimentRunRef] = []

class ExperimentModelStats(BaseModel):
    model_name: str
    total: int
    status_0: int = 0
    status_1: int = 0
    status_2: int = 0
    status_3: int = 0
    status_4: int = 0
    total_duration_sec: int = 0
    total_gpu_duration_sec: int = 0
    evaluated: int = 0
    unevaluated: int = 0
    evaluated_runs: List[ExperimentRunRef] = []
    unevaluated_runs: List[ExperimentRunRef] = []

class ExperimentFrameworkStat(BaseModel):
    framework_name: str
    total: int
    completed: int = 0

class ExperimentStatsData(BaseModel):
    total_runs: int
    total_completed: int = 0
    total_duration_sec: int = 0
    status_distribution: List[ExperimentStatusCount]
    project_distribution: List[ExperimentProjectCount] = []
    creator_stats: List[ExperimentCreatorStats]
    team_stats: List[ExperimentTeamStats] = []
    model_stats: List[ExperimentModelStats] = []
    framework_stats: List[ExperimentFrameworkStat] = []
    eval_coverage: Optional[ExperimentEvalCoverage] = None

class ExperimentStatsResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: Optional[ExperimentStatsData] = None


# ─── Update Run Note ────────────────────────────────────────────────────────

class UpdateRunNoteRequest(BaseModel):
    note: str


class UpdateRunNoteResponse(BaseModel):
    run_id: int
    note: str


# ─── Validate Config ────────────────────────────────────────────────────────


class PreflightIssue(BaseModel):
    """LLaMA Factory 预检单条（与 collect_llama_factory_preflight 字典对齐）"""

    model_config = ConfigDict(extra="ignore")

    severity: Literal["error", "warning", "info"]
    message: str
    field: Optional[str] = None


class LlamaFactoryPreflightResult(BaseModel):
    errors: List[PreflightIssue] = Field(default_factory=list)
    warnings: List[PreflightIssue] = Field(default_factory=list)
    infos: List[PreflightIssue] = Field(default_factory=list)


def llama_factory_preflight_dict_to_result(raw: dict[str, Any]) -> LlamaFactoryPreflightResult:
    """将 ``collect_llama_factory_preflight*`` 的返回转为 API 模型（路由与 ``validate_experiment_config`` 共用）。"""
    return LlamaFactoryPreflightResult(
        errors=[PreflightIssue(**x) for x in raw["errors"]],
        warnings=[PreflightIssue(**x) for x in raw["warnings"]],
        infos=[PreflightIssue(**x) for x in raw["infos"]],
    )


class LlamaFactoryPreflightRequest(BaseModel):
    """POST /preflight/llama-factory 请求体"""

    yaml_text: str = Field(..., description="带 ### 分段头的训练 YAML 全文")


def _coerce_validate_config_preflight_flag(v: Any) -> Any:
    """兼容 JSON bool、1、以及网关/客户端误传的字符串 true。"""
    if v is True or v == 1:
        return True
    if isinstance(v, str) and v.strip().lower() in ("true", "1", "yes"):
        return True
    return v


ValidateConfigPreflightFlag = Annotated[
    Literal[True], BeforeValidator(_coerce_validate_config_preflight_flag)
]


class ValidateConfigLlamaYamlPreflightBody(LlamaFactoryPreflightRequest):
    """POST /runs/validate-config 与同 URL 全量校验互斥的 YAML 预检分支（Union 第一分支）。"""

    model_config = ConfigDict(extra="ignore")

    llama_factory_yaml_preflight_only: ValidateConfigPreflightFlag

    @field_validator("yaml_text")
    @classmethod
    def _yaml_text_nonempty(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("yaml_text must be a string")
        if not v.strip():
            raise ValueError(
                "yaml_text required when llama_factory_yaml_preflight_only is true"
            )
        return v


class ValidateConfigResponse(BaseModel):
    training_config_list: List[dict]
    llama_factory_preflight: Optional[LlamaFactoryPreflightResult] = Field(
        None,
        description="compass-factory / llama 系框架时的 YAML 预检结果",
    )


# ─── Training Config Validation ──────────────────────────────────────────────

class ValidationIssue(BaseModel):
    """校验问题项"""
    code: str = Field(description="规则编号，如 S01, W01, I03")
    message: str = Field(description="校验提示信息")
    field: Optional[str] = Field(None, description="关联的配置字段路径，如 train.train_epochs")
    severity: str = Field(description="严重程度: error / warning / info")


class ValidateTrainingConfigRequest(BaseModel):
    """校验训练配置请求"""
    framework: str = Field(description="训练框架名，如 megatron")
    task_type: str = Field(description="任务类型，如 SFT / CPT")
    training_config_list: List[ExperimentConfigInput] = Field(
        description="训练配置列表，需包含 file_content (YAML 字符串)"
    )
    instances: Optional[int] = Field(default=None, description="节点数量")
    gpu_per_node: Optional[int] = Field(default=None, description="每节点 GPU 数量")


class ValidationResult(BaseModel):
    """校验结果"""
    errors: List[ValidationIssue] = Field(default_factory=list, description="严格约束（阻止创建）")
    warnings: List[ValidationIssue] = Field(default_factory=list, description="宽松约束（警告）")
    infos: List[ValidationIssue] = Field(default_factory=list, description="信息提示")


class ValidateTrainingConfigResponse(BaseModel):
    """校验训练配置响应"""
    code: int = 0
    message: str = "success"
    data: Optional[ValidationResult] = None
