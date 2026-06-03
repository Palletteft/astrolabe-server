"""评测任务相关 Schema"""
from collections import OrderedDict
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.dataset_portal import BaseResponse


# ── 模型配置参数 ──────────────────────────────────────────────

class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    top_k: Optional[int] = Field(default=None, description="top_k 采样参数")
    top_p: Optional[float] = Field(default=None, description="top_p 采样参数")
    temperature: Optional[float] = Field(default=None, description="temperature 采样参数")
    max_tokens: Optional[int] = Field(default=None, description="最大生成 token 数")
    repetition_penalty: Optional[float] = Field(default=None, description="重复惩罚系数")
    think_mode: Optional[bool] = Field(default=None, description="是否开启思考模式")
    reasoning_parser: Optional[str] = Field(default=None, description="推理解析器类型，如 qwen3、deepseek，用于 sglang --reasoning-parser 参数")


class TaskStatus(str, Enum):
    WAITING = "Waiting"
    RUNNING = "Running"
    COMPLETED = "Completed"
    FAILED = "Failed"
    STOPPED = "Stopped"


# ── 写入评测任务 ──────────────────────────────────────────────

class WriteEvaluateTaskRequest(BaseModel):
    model_name: str = Field(description="模型名称")
    model_path: Optional[str] = Field(description="模型存储路径或标识")
    task_list: List[Any] = Field(description="任务列表，可以是字符串数组或 JSON 数组")
    sheet_name: str = Field(description="表格名称，用于标识不同任务分组")
    model_type: Optional[str] = Field(default=None, description="模型类型，不填则根据 model_name 自动推断")
    priority: str = Field(description="优先级：High、Medium、Low")
    task_status: Optional[str] = Field(default="Todo", description="任务状态")
    name: Optional[str] = Field(default=None, description="评测名称，可选")
    remark: Optional[str] = Field(default=None, description="备注，可选")
    creator: Optional[str] = Field(default=None, description="创建人，可选")
    model_config_params: Optional[ModelConfig] = Field(default=None, description="模型基础配置参数，可选")
    # AIS inference 相关可选字段
    framework_id: Optional[int] = Field(default=None, description="框架 ID，传入时异步启动推理服务")
    model_version_id: Optional[int] = Field(default=None, description="模型版本 ID")
    model_repo_id: Optional[int] = Field(default=None, description="模型仓库 ID")
    ais_project_id: Optional[str] = Field(default=None, description="AIS 项目 ID")
    instances: Optional[int] = Field(default=None, description="实例数")
    shm: Optional[int] = Field(default=None, description="共享内存大小 (MB)")
    gpu_count: Optional[int] = Field(default=None, description="GPU 数量，可选 1, 2, 4, 8, 16 或 32")
    grader_enabled: Optional[bool] = Field(default=None, description="是否启用 LLM-as-judge grader")
    grader_model: Optional[str] = Field(default=None, description="Grader 模型名称")
    grader_endpoint: Optional[str] = Field(default=None, description="Grader 模型推理地址")
    grader_prompt_id: Optional[int] = Field(default=None, description="Grader prompt version ID")
    grader_model_version_id: Optional[int] = Field(default=None, description="Grader 模型版本 ID，自部署 grader 用")
    grader_dataset_repo_id: Optional[int] = Field(default=None, description="LLM Judge 评测数据集仓库 ID")
    grader_dataset_version_id: Optional[int] = Field(default=None, description="LLM Judge 评测数据集版本 ID")


class WriteEvaluateTaskResponse(BaseResponse):
    data: Optional[dict] = None


# ── 列出评测任务 ──────────────────────────────────────────────

class EvaluateTaskItem(BaseModel):
    id: Optional[int] = Field(description="任务唯一标识")
    model_name: Optional[str] = Field(description="模型名称")
    model_path: Optional[str] = Field(description="模型存储路径或标识")
    task_list: Optional[str] = Field(description="任务列表（JSON 字符串）")
    sheet_name: Optional[str] = Field(description="表格名称")
    model_type: Optional[str] = Field(description="模型类型")
    priority: Optional[str] = Field(description="优先级")
    task_status: Optional[str] = Field(description="任务状态")
    remark: Optional[str] = Field(description="备注")
    name: Optional[str] = Field(default=None, description="评测名称")
    creator: Optional[str] = Field(default=None, description="创建人")
    created_at: Optional[datetime] = Field(default=None, description="创建时间")
    completed_at: Optional[datetime] = Field(default=None, description="评测完成时间")
    model_repo_id: Optional[int] = Field(default=None, description="模型仓库ID")
    model_version_id: Optional[int] = Field(default=None, description="模型版本ID")
    framework_id: Optional[int] = Field(default=None, description="框架ID")
    alias: Optional[str] = Field(default=None, description="任务别名")
    model_config_params: Optional[ModelConfig] = Field(default=None, description="模型配置参数")
    gpu_count: Optional[int] = Field(default=None, description="GPU 数量")
    error_message: Optional[str] = Field(default=None, description="失败时的错误信息")
    grader_enabled: Optional[bool] = Field(default=None, description="是否启用 grader")
    grader_model: Optional[str] = Field(default=None, description="Grader 模型名称")
    grader_endpoint: Optional[str] = Field(default=None, description="Grader 模型推理地址")
    grader_ais_project_id: Optional[str] = Field(default=None, description="Grader 模型 AIS 项目 ID")
    grader_ais_inference_exp_run_id: Optional[str] = Field(default=None, description="Grader 模型 AIS 推理实验运行 ID")
    grader_prompt_id: Optional[int] = Field(default=None, description="Grader prompt version ID")
    grader_model_version_id: Optional[int] = Field(default=None, description="Grader 模型版本 ID")
    grader_prompt_name: Optional[str] = Field(default=None, description="Grader prompt 名称")
    grader_prompt_system: Optional[str] = Field(default=None, description="Grader system prompt 内容")
    grader_prompt_user: Optional[str] = Field(default=None, description="Grader user prompt 模板")
    grader_dataset_repo_id: Optional[int] = Field(default=None, description="LLM Judge 评测数据集仓库 ID")
    grader_dataset_version_id: Optional[int] = Field(default=None, description="LLM Judge 评测数据集版本 ID")
    grader_dataset_display: Optional[str] = Field(default=None, description="LLM Judge 评测数据集展示名 (namespace/repo_name)")
    ais_project_id: Optional[str] = Field(default=None, description="AIS 项目 ID（来自 model_version）")
    ais_inference_exp_run_id: Optional[str] = Field(default=None, description="AIS 推理实验运行 ID（来自 model_version）")
    inference_status: Optional[int] = Field(default=None, description="推理服务状态：0=idle, 1=running, 2=failed")
    task_type: Optional[str] = Field(default=None, description="任务类型：agent 或 harness")
    aenv_instance_id: Optional[str] = Field(default=None, description="aenv 沙箱实例 ID")


class ListEvaluateTasksResponse(BaseResponse):
    data: Optional[List[EvaluateTaskItem]] = None
    total: Optional[int] = None
    page: Optional[int] = None
    page_size: Optional[int] = None


class GetEvaluateTaskDetailResponse(BaseResponse):
    data: Optional[EvaluateTaskItem] = None


class CheckCompletedDuplicateData(BaseModel):
    has_duplicate: bool = Field(description="是否存在参数一致的已完成任务")
    existing_task: Optional[EvaluateTaskItem] = Field(
        default=None,
        description="匹配到的已完成任务（取最近完成的一条）",
    )


class CheckCompletedDuplicateResponse(BaseResponse):
    data: Optional[CheckCompletedDuplicateData] = None


# ── 任务回调 ──────────────────────────────────────────────────

class LowCate2Item(BaseModel):
    name: Optional[str] = Field(default=None, description="二级子分类名称")
    score: Optional[float] = Field(default=None, description="得分")


class LowCate1Item(BaseModel):
    name: Optional[str] = Field(default=None, description="一级子分类名称")
    score: Optional[float] = Field(default=None, description="得分")
    low_cate_2_list: Optional[List[LowCate2Item]] = Field(default=None, description="二级子分类列表")


class TaskMetric(BaseModel):
    metric_name: Optional[str] = Field(default=None, description="指标名称")
    low_cate_1_list: Optional[List[LowCate1Item]] = Field(default=None, description="一级子分类列表")


class EvaluateResult(BaseModel):
    category_l1: Optional[str] = Field(default=None, description="一级分类名称")
    task_name: Optional[str] = Field(default=None, description="任务名称")
    task_result: Optional[List[TaskMetric]] = Field(default=None, description="评测指标列表")
    cost_stats: Optional[Dict[str, Any]] = Field(default=None, description="Token 用量和费用统计")


class TaskCallbackRequest(BaseModel):
    task_id: int = Field(description="任务主键ID")
    task_status: str = Field(description="任务执行状态，例如 success、fail")
    task_detail_s3_url: Optional[List[str]] = Field(default=None, description="任务详情 S3 URL 列表")
    result: Optional[List[EvaluateResult]] = Field(default=None, description="任务评测结果")
    error_message: Optional[str] = Field(default=None, description="失败时的错误信息")


class TaskCallbackResponse(BaseResponse):
    data: Optional[dict] = None


# ── 任务领取 ─────────────────────────────────────────────────

class ClaimTaskData(BaseModel):
    claimed: bool = Field(description="是否成功领取")
    task_id: Optional[int] = Field(default=None, description="任务 ID")
    model_name: Optional[str] = Field(default=None, description="模型名称")
    model_ip: Optional[str] = Field(default=None, description="推理服务 IP")
    task_list: Optional[List[str]] = Field(default=None, description="评测任务列表")
    model_type: Optional[str] = Field(default=None, description="模型类型")
    priority: Optional[str] = Field(default=None, description="优先级")
    model_config_json: Optional[dict] = Field(default=None, description="模型配置")
    alias: Optional[str] = Field(default=None, description="任务别名")
    grader_enabled: Optional[bool] = Field(default=None, description="是否启用 grader")
    grader_model: Optional[str] = Field(default=None, description="Grader 模型名称")
    grader_endpoint: Optional[str] = Field(default=None, description="Grader 模型推理地址")
    grader_prompt_id: Optional[int] = Field(default=None, description="Grader prompt version ID")
    grader_batch_id: Optional[str] = Field(default=None, description="Gateway batch API batch_id（续传用）")
    grader_input_file_id: Optional[str] = Field(default=None, description="Gateway batch API input file id（续传用）")
    grader_dataset_repo_id: Optional[int] = Field(default=None, description="LLM Judge 评测数据集仓库 ID")
    grader_dataset_version_id: Optional[int] = Field(default=None, description="LLM Judge 评测数据集版本 ID")
    task_type: Optional[str] = Field(default=None, description="任务类型：harness 或 agent")
    requires_aenv: Optional[bool] = Field(default=False, description="是否需要 aenv 调度")
    model_version_id: Optional[int] = Field(default=None, description="模型版本 ID")
    agent_config: Optional[dict] = Field(default=None, description="aenv agent 配置")
    task_yamls: Optional[Dict[str, Any]] = Field(default=None, description="动态注册 task（task_name → {yaml, custom_code}）")


class ClaimTaskResponse(BaseResponse):
    data: Optional[ClaimTaskData] = None


# ── Task 自助录入 ────────────────────────────────────────────

class RegisterTaskRequest(BaseModel):
    l1: str = Field(description="一级分类")
    l2: str = Field(description="二级分类")
    task_name: str = Field(description="任务名称")
    task_type: str = Field(default="harness", description="任务类型：harness 或 agent")
    task_yaml: Optional[str] = Field(default=None, description="Harness task YAML 定义（harness 类型必填）")
    dataset_source: Optional[str] = Field(default=None, description="数据集来源: compass / huggingface / local")
    dataset_path: Optional[str] = Field(default=None, description="数据集路径")
    requires_aenv: int = Field(default=0, description="是否需要 aenv 调度")
    agent_config: Optional[str] = Field(default=None, description="agent 配置 JSON")
    sheet_list: Optional[str] = Field(default=None, description="归属表格/通道")
    creator: Optional[str] = Field(default=None, description="录入人")
    custom_code: Optional[str] = Field(default=None, description="自定义 Python 代码（utils.py 内容）")


class RegisterTaskResponse(BaseResponse):
    data: Optional[dict] = None


# ── 心跳续期 ─────────────────────────────────────────────────

class HeartbeatData(BaseModel):
    task_id: int = Field(description="任务 ID")
    updated: bool = Field(description="是否成功更新")


class HeartbeatResponse(BaseResponse):
    data: Optional[HeartbeatData] = None


# ── 查询任务结果 ───────────────────────────────────────────────

class GetTaskResultResponse(BaseResponse):
    data: Optional[dict] = None


# ── 任务详情文件列表 ───────────────────────────────────────────

class TaskFileItem(BaseModel):
    filename: str = Field(description="文件名")
    model_name: str = Field(description="模型名称（S3 key 的第二层目录）")
    s3_path: str = Field(description="完整 s3:// 路径")
    size_bytes: int = Field(description="文件大小（字节）")


class ListTaskFilesResponse(BaseResponse):
    data: Optional[List[TaskFileItem]] = None


# ── 评测分类 ───────────────────────────────────────────────────

class EvalCategoryTask(BaseModel):
    task_name: str = Field(description="任务名称（三级）")
    sheet_list: Optional[str] = Field(
        default=None,
        description="归属表格/通道，逗号分隔（如 compass,generative,agent_eval,post_eval）",
    )


class EvalCategoryL2(BaseModel):
    l2: str = Field(description="二级分类")
    tasks: List[EvalCategoryTask] = Field(description="该二级分类下的任务列表")


class EvalCategoryL1(BaseModel):
    l1: str = Field(description="一级分类")
    children: List[EvalCategoryL2] = Field(description="该一级分类下的二级分类列表")


class ListEvalCategoriesResponse(BaseResponse):
    data: Optional[List[EvalCategoryL1]] = None


class SyncCategoryItem(BaseModel):
    task_name: str = Field(description="任务名称")
    l1: str = Field(description="一级分类")
    l2: str = Field(description="二级分类")
    task_type: Optional[str] = Field(default=None, description="任务类型：agent 或 harness")
    requires_aenv: Optional[bool] = Field(default=False, description="是否需要调度 aenv 环境")
    agent_config: Optional[dict] = Field(default=None, description="agent 配置")


class SyncCategoriesRequest(BaseModel):
    tasks: List[SyncCategoryItem] = Field(description="待同步的任务列表")


class SyncCategoriesResponse(BaseResponse):
    data: Optional[dict] = None


# ── 评测统计（Overview Dashboard） ─────────────────────────────

class EvalStatusCount(BaseModel):
    status: str
    count: int

class EvalTaskFrequency(BaseModel):
    task_name: str
    count: int

class EvalModelCount(BaseModel):
    model_name: str
    count: int

class EvalTrendPoint(BaseModel):
    date: str
    count: int

class EvaluationStatsData(BaseModel):
    total_tasks: int = 0
    completed: int = 0
    running: int = 0
    failed: int = 0
    avg_duration_sec: float = 0
    success_rate: float = 0
    status_distribution: List[EvalStatusCount] = []
    task_frequency: List[EvalTaskFrequency] = []
    model_distribution: List[EvalModelCount] = []
    creation_trend: List[EvalTrendPoint] = []

class EvaluationStatsResponse(BaseResponse):
    data: Optional[EvaluationStatsData] = None


# ── 评测汇总（Evaluation Summary for Model Version Detail） ────

class EvalSummaryMetricScore(BaseModel):
    metric_name: str = Field(description="指标名称")
    score: float = Field(description="聚合得分（该指标所有 leaf score 的均值）")


class EvalSummaryDetailScore(BaseModel):
    name: str = Field(description="子任务名称（去掉 task_name 前缀后的部分）")
    score: float = Field(description="子任务得分")


class EvalSummaryVersion(BaseModel):
    task_id: int = Field(description="评测任务 ID")
    name: Optional[str] = Field(default=None, description="评测名称")
    created_at: datetime = Field(description="创建时间（用于区分版本）")
    metric_scores: List[EvalSummaryMetricScore] = Field(
        default_factory=list, description="各指标的聚合得分",
    )
    detail_scores: List[EvalSummaryDetailScore] = Field(
        default_factory=list,
        description="子任务得分列表（仅特殊情况 3：多 item 且 name 不同时存在）",
    )


class EvalSummaryTask(BaseModel):
    task_name: str = Field(description="任务名称")
    versions: List[EvalSummaryVersion] = Field(
        default_factory=list, description="版本列表，按 created_at 降序排列",
    )


class EvalSummaryL2(BaseModel):
    l2: str = Field(description="二级分类")
    tasks: List[EvalSummaryTask] = Field(
        default_factory=list, description="该 L2 下的任务列表",
    )


class EvalSummaryL1(BaseModel):
    l1: str = Field(description="一级分类")
    children: List[EvalSummaryL2] = Field(
        default_factory=list, description="该 L1 下的 L2 列表",
    )


class EvalSummaryResponse(BaseResponse):
    data: Optional[List[EvalSummaryL1]] = None


# ── Leaderboard ──────────────────────────────────────────────

class LeaderboardBenchmark(BaseModel):
    l1: str
    l2: str
    task_name: str

class LeaderboardModelEntry(BaseModel):
    model_name: str
    model_repo_id: Optional[int] = None
    model_version_id: Optional[int] = None
    scores: Dict[str, float] = Field(default_factory=dict, description="task_name -> score")

class LeaderboardChampion(BaseModel):
    model_name: str
    model_repo_id: Optional[int] = None
    model_version_id: Optional[int] = None
    owner: Optional[str] = None
    avg_score: float
    num_benchmarks: int
    week_label: str = Field(description="如 Apr 21 - Apr 27")
    l1_scores: Dict[str, float] = Field(default_factory=dict, description="l1 -> avg score")

class LeaderboardData(BaseModel):
    champion: Optional[LeaderboardChampion] = None
    benchmarks: List[LeaderboardBenchmark] = []
    models: List[LeaderboardModelEntry] = []

class LeaderboardResponse(BaseResponse):
    data: Optional[LeaderboardData] = None


class TrendPoint(BaseModel):
    model_name: str
    date: str
    score: float

class LeaderboardTrendData(BaseModel):
    points: List[TrendPoint] = []

class LeaderboardTrendResponse(BaseResponse):
    data: Optional[LeaderboardTrendData] = None


def compute_task_scores(
    metrics: List[Dict[str, Any]],
    task_name: str = "",
) -> Tuple[List[EvalSummaryMetricScore], List[EvalSummaryDetailScore]]:
    """
    处理 task_result 列表，按以下规则返回 (metric_scores, detail_scores)：

    Case 1 — 单 item：直接展示该 item 的分数（metric_name + score）
    Case 2 — 多 item 且所有 name 相同：只展示 exact_match 分数，其余 metric 忽略
    Case 3 — 多 item 且 name 不同：展示 exact_match 平均分为主分数，
             同时返回各子任务 (name, score) 作为 detail_scores
    """
    if not metrics:
        return [], []

    # Collect (metric_name, name, score) tuples from all items
    items: List[Tuple[str, str, float]] = []
    for m in metrics:
        metric_name = m.get("metric_name") or "unknown"
        for cate1 in m.get("low_cate_1_list") or []:
            name = cate1.get("name") or ""
            cate2_list = cate1.get("low_cate_2_list") or []
            if cate2_list:
                for cate2 in cate2_list:
                    s = cate2.get("score")
                    if s is not None and not (isinstance(s, float) and s != s):
                        items.append((metric_name, cate2.get("name") or name, float(s)))
            else:
                s = cate1.get("score")
                if s is not None and not (isinstance(s, float) and s != s):
                    items.append((metric_name, name, float(s)))

    if not items:
        return [], []

    # Determine unique names (preserve insertion order)
    unique_names = list(dict.fromkeys(n for _, n, _ in items))

    if len(unique_names) <= 1:
        if len(metrics) == 1:
            # Case 1: single metric item — show it directly
            mn, _, s = items[0]
            return [EvalSummaryMetricScore(metric_name=mn, score=round(s, 6))], []
        else:
            # Case 2: multiple metric items, same name — only show exact_match
            exact = [(mn, n, s) for mn, n, s in items if mn == "exact_match"]
            chosen = exact if exact else items
            _, _, s = chosen[0]
            mn = chosen[0][0]
            return [EvalSummaryMetricScore(metric_name=mn, score=round(s, 6))], []
    else:
        # Case 3: multiple items with different names
        # Use exact_match entries; fall back to all items if none found
        exact = [(mn, n, s) for mn, n, s in items if mn == "exact_match"]
        chosen = exact if exact else items

        detail_scores: List[EvalSummaryDetailScore] = []
        for _, n, s in chosen:
            display = n[len(task_name):].lstrip("_") if task_name and n.startswith(task_name) else n
            detail_scores.append(EvalSummaryDetailScore(name=display or n, score=round(s, 6)))

        avg_score = sum(s for _, _, s in chosen) / len(chosen)
        return [EvalSummaryMetricScore(metric_name="exact_match", score=round(avg_score, 6))], detail_scores


def build_eval_summary_tree(
    tasks_data: List[Dict[str, Any]],
    category_map: Dict[str, Tuple[str, str]],
) -> List[EvalSummaryL1]:
    """
    将评测任务结果聚合为 L1 > L2 > task_name 树形结构。

    tasks_data: 来自 repository 的 [{id, name, created_at, task_result}, ...]
    category_map: task_name -> (l1, l2)
    """
    # task_name -> list of version entries (only for task_names with L1/L2 mapping)
    task_versions: OrderedDict[str, List[Dict[str, Any]]] = OrderedDict()

    for task_row in tasks_data:
        raw = task_row.get("task_result")
        if not raw:
            continue
        import json
        try:
            entries = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(entries, list):
            continue

        for entry in entries:
            tn = (entry.get("task_name") or "").strip()
            if not tn or tn not in category_map:
                continue

            metrics_raw = entry.get("task_result") or []
            metric_scores, detail_scores = compute_task_scores(metrics_raw, tn)
            version_entry = {
                "task_id": task_row["id"],
                "name": task_row["name"],
                "created_at": task_row["created_at"],
                "metric_scores": metric_scores,
                "detail_scores": detail_scores,
            }
            task_versions.setdefault(tn, []).append(version_entry)

    # Build tree: l1 -> l2 -> [task_name]
    tree: OrderedDict[str, OrderedDict[str, List[str]]] = OrderedDict()
    for tn in task_versions:
        l1, l2 = category_map[tn]
        l2_map = tree.setdefault(l1, OrderedDict())
        task_list = l2_map.setdefault(l2, [])
        if tn not in task_list:
            task_list.append(tn)

    result: List[EvalSummaryL1] = []
    for l1, l2_map in tree.items():
        l2_items: List[EvalSummaryL2] = []
        for l2, task_names in l2_map.items():
            task_items: List[EvalSummaryTask] = []
            for tn in task_names:
                versions = task_versions.get(tn, [])
                versions.sort(key=lambda v: v["created_at"], reverse=True)
                task_items.append(EvalSummaryTask(
                    task_name=tn,
                    versions=[
                        EvalSummaryVersion(
                            task_id=v["task_id"],
                            name=v["name"],
                            created_at=v["created_at"],
                            metric_scores=v["metric_scores"],
                            detail_scores=v.get("detail_scores", []),
                        )
                        for v in versions
                    ],
                ))
            l2_items.append(EvalSummaryL2(l2=l2, tasks=task_items))
        result.append(EvalSummaryL1(l1=l1, children=l2_items))

    return result
