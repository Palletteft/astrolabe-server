"""数据质量评估 - 请求/响应 Schema"""
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ── Base Response ──────────────────────────────────────────────────────────────

class BaseResponse(BaseModel):
    code: int = Field(description="业务状态码，0 表示成功")
    message: str = Field(description="状态描述信息")


# ── Prompt Version ─────────────────────────────────────────────────────────────

class PromptVersionItem(BaseModel):
    id: int
    project_id: int
    prompt_id: Optional[str] = None
    scene: int = 1
    version: str
    name: str
    description: Optional[str] = None
    is_active: int
    creator: Optional[str] = None
    created_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


class PromptVersionDetail(PromptVersionItem):
    system_prompt: str
    user_prompt: str
    tools: Optional[Any] = None


class PromptVersionListResponse(BaseResponse):
    data: Optional[List[PromptVersionItem]] = None


class PromptVersionDetailResponse(BaseResponse):
    data: Optional[PromptVersionDetail] = None


class CreatePromptVersionRequest(BaseModel):
    project_id: int = Field(description="关联项目 ID")
    prompt_id: Optional[str] = Field(default=None, description="Prompt 标识，用于版本分组")
    scene: int = Field(default=1, description="场景：1=数据质量评估，2=模型评估，3=数据合成")
    version: str = Field(description="版本号，如 v1")
    name: str = Field(description="版本名称")
    description: Optional[str] = Field(default=None, description="版本说明")
    system_prompt: str = Field(description="完整的 system prompt")
    user_prompt: str = Field(description="user prompt 模板，含 {instruction} 和 {response} 占位符")
    tools: Any = Field(description="function calling tool schema (数组)")


class UpdatePromptVersionRequest(BaseModel):
    system_prompt: Optional[str] = Field(default=None, description="完整的 system prompt")
    user_prompt: Optional[str] = Field(default=None, description="user prompt 模板")
    tools: Optional[Any] = Field(default=None, description="function calling tool schema (数组)")


# ── Dataset Parse ──────────────────────────────────────────────────────────────

class ParseDatasetRequest(BaseModel):
    dataset_version_id: Optional[int] = Field(default=None, description="数据集版本 ID（与 namespace+name 二选一）")
    namespace: Optional[str] = Field(default=None, description="数据集命名空间")
    name: Optional[str] = Field(default=None, description="数据集名称")
    version_seq: Optional[str] = Field(default=None, description="版本号（如 v0001），不填则取最新")


class FieldMapping(BaseModel):
    instruction: str = Field(description="instruction 字段路径")
    response: str = Field(description="response 字段路径")
    image: Optional[str] = Field(default=None, description="image 字段路径")


class ParseDatasetResponse(BaseResponse):
    data: Optional[Dict[str, Any]] = None
    # data = {
    #   "schema_format": "sharegpt",
    #   "field_mapping": {"instruction": "conversations[human]", ...},
    #   "sample_preview": {...},  # 第一条样本预览
    #   "total_rows": 1000,
    # }


# ── Eval Task ──────────────────────────────────────────────────────────────────

class EvalTaskItem(BaseModel):
    id: int
    project_id: int
    name: str
    dataset_repo_id: int
    dataset_version_id: int
    schema_format: Optional[str] = None
    model: str
    prompt_version_id: int
    sample_count: int
    seed: int
    include_image: int
    batch_id: Optional[str] = None
    input_file_id: Optional[str] = None
    output_file_id: Optional[str] = None
    error_file_id: Optional[str] = None
    weight_config: Optional[Any] = None
    status: str
    progress: int
    total_samples: int
    result_summary: Optional[Any] = None
    token_usage: Optional[Any] = None
    error_message: Optional[str] = None
    creator: Optional[str] = None
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    # Enriched fields (joined from related tables)
    dataset_name: Optional[str] = None
    dataset_version: Optional[str] = None
    prompt_name: Optional[str] = None
    prompt_version: Optional[str] = None

    model_config = {"from_attributes": True}


class EvalTaskListResponse(BaseResponse):
    data: Optional[List[EvalTaskItem]] = None
    total: Optional[int] = None
    page: Optional[int] = None
    page_size: Optional[int] = None


class EvalTaskDetailResponse(BaseResponse):
    data: Optional[EvalTaskItem] = None


class CreateEvalTaskRequest(BaseModel):
    project_id: int = Field(description="关联项目 ID")
    name: str = Field(description="任务名称")
    dataset_repo_id: int
    dataset_version_id: int
    field_mapping: Dict[str, Any] = Field(description="字段映射")
    model: str = Field(description="评估模型名称")
    prompt_version_id: int = Field(description="Prompt 版本 ID")
    sample_count: int = Field(description="抽样数量", ge=1, le=10000)
    seed: int = Field(default=42, description="随机种子")
    include_image: int = Field(default=0, description="是否包含图片 0/1")
    weight_config: Optional[Dict[str, Any]] = Field(default=None, description="各 split 的采样权重 (key: subset/split) + merge_seed")
    creator: Optional[str] = Field(default=None, description="创建者")


# ── Eval Results ───────────────────────────────────────────────────────────────

class EvalResultItem(BaseModel):
    custom_id: str
    dataset: Optional[str] = None
    index: Optional[int] = None
    instruction: Optional[str] = None
    response: Optional[str] = None
    layer1_pass: Optional[bool] = None
    error_type: Optional[str] = None
    error_reason: Optional[str] = None
    modality: Optional[str] = None
    perception: Optional[str] = None
    quality_scores: Optional[Dict[str, Any]] = None
    quality_level: Optional[str] = None
    total_score: Optional[float] = None


class EvalResultsResponse(BaseResponse):
    data: Optional[List[EvalResultItem]] = None
    total: Optional[int] = None
    page: Optional[int] = None
    page_size: Optional[int] = None


# ── Models ─────────────────────────────────────────────────────────────────────

class AvailableModel(BaseModel):
    id: str
    owned_by: Optional[str] = None


class ModelsListResponse(BaseResponse):
    data: Optional[List[AvailableModel]] = None
