import httpx
import json
import asyncio
from typing import Annotated, AsyncGenerator, Literal, Optional, Union

import websockets
import anthropic as anthropic_sdk
from pydantic import BaseModel
from fastapi import APIRouter, Body, Depends, Header, Query, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db import get_session
from app.infra.compass.client import get_user_email_from_cookie
from app.infra.db.models.user import UserRole
from app.infra.config import settings
from app.core.exceptions import AppException
from app.schemas.experiment import (
    AisRealtimeExperimentListResponse,
    AisRealtimeRunGpuMetricsResponse,
    CreateExperimentRunRequest,
    CreateExperimentRunResponse,
    DatasetRepoOptionItem,
    DatasetRepoOptionsResponse,
    DatasetVersionOptionItem,
    DatasetVersionOptionsResponse,
    ExperimentCreatorStats,
    ExperimentEvalCoverage,
    ExperimentFrameworkStat,
    ExperimentModelStats,
    ExperimentTeamStats,
    ExperimentDailyTrendPoint,
    ExperimentDailyTrendResponse,
    ExperimentListResponse,
    ExperimentOptionItem,
    ExperimentOptionsResponse,
    ExperimentProjectCount,
    ExperimentRunDetailResponse,
    ExperimentRunFullDetailResponse,
    ExperimentMonitorMetricsResponse,
    ExperimentStatsData,
    ExperimentStatsResponse,
    ExperimentStatusCount,
    LlamaFactoryPreflightRequest,
    LlamaFactoryPreflightResult,
    ModelRepoOptionItem,
    ModelRepoOptionsResponse,
    ModelVersionOptionItem,
    ModelVersionOptionsResponse,
    StopExperimentRunResponse,
    UpdateExperimentRunRequest,
    UpdateExperimentRunResponse,
    ValidateTrainingConfigRequest,
    ValidateTrainingConfigResponse,
    UpdateRunNoteRequest,
    UpdateRunNoteResponse,
    ValidateConfigLlamaYamlPreflightBody,
    ValidateConfigResponse,
    llama_factory_preflight_dict_to_result,
)
from app.utils.llama_factory_preflight import collect_llama_factory_preflight_from_yaml_text
from app.services.current_resource import get_statistics_current
from app.services.experiments.ais_realtime_experiment_service import (
    AisRealtimeExperimentError,
    collect_ais_realtime_experiment_details,
    collect_ais_realtime_run_gpu_metrics,
)
from app.services.experiments.experiment_run_service import ExperimentRunService
from app.services.experiments.experiment_service import ExperimentService
from app.services.experiments.monitor_service import ExperimentMonitorService
from app.services.experiments.megatron_config_validator import MegatronConfigValidator
from app.services.user_service import UserService
from app.repositories.experiment_repository import ExperimentRepository
from app.repositories.experiment_run_repository import ExperimentRunRepository
from app.repositories.model_repo_repository import ModelRepoRepository
from app.repositories.model_version_repository import ModelVersionRepository
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository

# ─── 实验路由 ─────────────────────────────────────────────────────────────

no_auth_experiments_router = APIRouter(prefix="/api/v1/experiments", tags=["Experiment", "log_io"])
AisGpuMetricType = Literal["Number", "Memory"]
token_required_experiments_router = APIRouter(prefix="/api/v1/experiments", tags=["Experiment", "log_io"])


@no_auth_experiments_router.get("/daily-trend", response_model=ExperimentDailyTrendResponse)
async def experiment_daily_trend(
    date_from: Optional[str] = Query(default=None, description="起始日期 YYYY-MM-DD（含）"),
    date_to: Optional[str] = Query(default=None, description="截止日期 YYYY-MM-DD（含，会自动+1天）"),
    session: AsyncSession = Depends(get_session),
):
    """按天返回各状态实验 Run 数量，用于堆叠柱状图"""
    repo = ExperimentRunRepository(session)
    # date_to is inclusive on the UI side; shift +1 day for the DB query
    db_date_to: Optional[str] = None
    if date_to:
        from datetime import date as _date, timedelta
        db_date_to = str(_date.fromisoformat(date_to) + timedelta(days=1))
    points = await repo.get_daily_trend(date_from=date_from, date_to=db_date_to)
    return ExperimentDailyTrendResponse(data=[ExperimentDailyTrendPoint(**p) for p in points])


@no_auth_experiments_router.get("/stats", response_model=ExperimentStatsResponse)
async def experiment_stats(
    date_from: Optional[str] = Query(default=None, description="起始日期 YYYY-MM-DD（含）"),
    date_to: Optional[str] = Query(default=None, description="截止日期 YYYY-MM-DD（含，会自动+1天）"),
    session: AsyncSession = Depends(get_session),
):
    """返回实验运行统计数据（状态分布 + 项目分布 + 按 creator/team 聚合），用于 Overview Dashboard"""
    repo = ExperimentRunRepository(session)
    db_date_to: Optional[str] = None
    if date_to:
        from datetime import date as _date, timedelta
        db_date_to = str(_date.fromisoformat(date_to) + timedelta(days=1))
    status_rows = await repo.get_status_distribution(date_from=date_from, date_to=db_date_to)
    project_rows = await repo.get_project_distribution()
    creator_rows = await repo.get_creator_stats(date_from=date_from, date_to=db_date_to)
    team_rows = await repo.get_team_stats(date_from=date_from, date_to=db_date_to)
    model_rows = await repo.get_model_stats(date_from=date_from, date_to=db_date_to)
    framework_rows = await repo.get_framework_stats(date_from=date_from, date_to=db_date_to)
    eval_coverage_row = await repo.get_eval_coverage(date_from=date_from, date_to=db_date_to)
    creator_eval_rows = await repo.get_creator_eval_stats(date_from=date_from, date_to=db_date_to)
    team_eval_rows = await repo.get_team_eval_stats(date_from=date_from, date_to=db_date_to)
    model_eval_rows = await repo.get_model_eval_stats(date_from=date_from, date_to=db_date_to)

    total_runs = sum(r["count"] for r in status_rows)
    status_map = {r["status"]: r["count"] for r in status_rows}
    total_completed = status_map.get(2, 0)
    total_duration_sec = sum(r["total_duration_sec"] for r in creator_rows)

    creator_eval_map = {r["creator"]: r for r in creator_eval_rows}
    for cr in creator_rows:
        em = creator_eval_map.get(cr["creator"], {})
        cr["evaluated"] = em.get("evaluated", 0)
        cr["unevaluated"] = em.get("unevaluated", 0)
        cr["evaluated_runs"] = em.get("evaluated_runs", [])
        cr["unevaluated_runs"] = em.get("unevaluated_runs", [])

    team_eval_map = {r["team"]: r for r in team_eval_rows}
    for tr in team_rows:
        em = team_eval_map.get(tr["team"], {})
        tr["evaluated"] = em.get("evaluated", 0)
        tr["unevaluated"] = em.get("unevaluated", 0)
        tr["evaluated_runs"] = em.get("evaluated_runs", [])
        tr["unevaluated_runs"] = em.get("unevaluated_runs", [])

    model_eval_map = {r["model_name"]: r for r in model_eval_rows}
    for mr in model_rows:
        em = model_eval_map.get(mr["model_name"], {})
        mr["evaluated"] = em.get("evaluated", 0)
        mr["unevaluated"] = em.get("unevaluated", 0)
        mr["evaluated_runs"] = em.get("evaluated_runs", [])
        mr["unevaluated_runs"] = em.get("unevaluated_runs", [])

    return ExperimentStatsResponse(
        data=ExperimentStatsData(
            total_runs=total_runs,
            total_completed=total_completed,
            total_duration_sec=total_duration_sec,
            status_distribution=[ExperimentStatusCount(**r) for r in status_rows],
            project_distribution=[ExperimentProjectCount(**r) for r in project_rows],
            creator_stats=[ExperimentCreatorStats(**r) for r in creator_rows],
            team_stats=[ExperimentTeamStats(**r) for r in team_rows],
            model_stats=[ExperimentModelStats(**r) for r in model_rows],
            framework_stats=[ExperimentFrameworkStat(**r) for r in framework_rows],
            eval_coverage=ExperimentEvalCoverage(**eval_coverage_row),
        )
    )


@no_auth_experiments_router.get("/resource-statistics/current", summary="代理 AIS 项目当前资源统计")
async def experiment_resource_statistics_current(
    project_id: Optional[int] = Query(None, alias="projectId", description="AIS Project ID"),
    ais_project_id: Optional[int] = Query(None, description="AIS Project ID"),
    zone: str = Query("offline-sg12"),
    gpu_product_model: str = Query("H100-80GiB", alias="gpuProductModel"),
    gpu_metric_type: AisGpuMetricType = Query("Number", alias="gpuMetricType"),
    ch: str = Query("ais-web"),
):
    """透传 AIS JSON；不传 project 时使用 ``ais_model_upload_project_id``（默认 100476）。"""
    target_project_id = project_id if project_id is not None else ais_project_id
    try:
        return await get_statistics_current(
            project_id=target_project_id,
            zone=zone,
            gpu_product_model=gpu_product_model,
            gpu_metric_type=gpu_metric_type,
            ch=ch,
        )
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=(e.response.text or "")[:4000],
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@no_auth_experiments_router.get(
    "/dashboard/realtime-runs",
    response_model=AisRealtimeExperimentListResponse,
    summary="Dashboard 实时 AIS 实验详情列表",
)
async def list_dashboard_realtime_experiment_runs(
    project_id: int = Query(..., alias="projectId", description="AIS Project ID"),
    zone: str = Query("offline-sg12", description="AIS zone"),
    gpu_id: int = Query(8, alias="gpuId", description="GPU id 参数，默认 8"),
    resource_type: str = Query("gpu", alias="type", description="资源类型，默认 gpu"),
    refresh: bool = Query(False, description="是否绕过 30 分钟缓存并重新拉取 AIS"),
    gpu_utilization_range: Literal["1h", "3h", "6h", "12h", "24h", "3d", "7d", "since_start"] = Query(
        "1h",
        alias="gpuUtilizationRange",
        description="GPU Utilization 查询范围：1h / 3h / 6h / 12h / 24h / 3d / 7d / since_start",
    ),
    session: AsyncSession = Depends(get_session),
):
    """从 AIS realtimejobs 拉取列表，并由服务端逐条查询 run detail 后返回展示字段。"""
    try:
        data = await collect_ais_realtime_experiment_details(
            project_id=project_id,
            zone=zone,
            gpu_id=gpu_id,
            resource_type=resource_type,
            session=session,
            force_refresh=refresh,
            gpu_utilization_range=gpu_utilization_range,
        )
    except AisRealtimeExperimentError as e:
        status_code = e.status_code if e.status_code is not None else 502
        raise HTTPException(status_code=status_code, detail=e.message) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    return AisRealtimeExperimentListResponse(data=data)


@no_auth_experiments_router.post(
    "/dashboard/realtime-runs/{run_id}/stop",
    response_model=StopExperimentRunResponse,
    summary="停止 Dashboard 实时 AIS Run（仅 admin 角色）",
)
async def stop_dashboard_realtime_experiment_run(
    run_id: int,
    project_id: int = Query(..., alias="projectId", description="AIS Project ID"),
    parent_id: int = Query(..., alias="parentId", description="AIS Experiment ID"),
    cookie: Annotated[str | None, Header(alias="Cookie")] = None,
    session: AsyncSession = Depends(get_session),
):
    if not cookie or not cookie.strip():
        raise HTTPException(status_code=401, detail="Missing or empty Cookie header")
    email = await get_user_email_from_cookie(cookie.strip())
    if not email:
        raise HTTPException(status_code=401, detail="Failed to resolve user from Cookie")

    user_svc = UserService(session)
    try:
        await user_svc.require_admin(email)
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)

    service = ExperimentRunService(session)
    stopped = await service.stop_ais_run_by_ids(
        ais_project_id=str(project_id),
        ais_experiment_id=str(parent_id),
        ais_experiment_run_id=str(run_id),
    )
    if not stopped:
        raise HTTPException(status_code=502, detail="Failed to stop AIS realtime run")

    return StopExperimentRunResponse(
        run_id=str(run_id),
        status=4,
        is_stopped=True,
    )


@no_auth_experiments_router.get(
    "/dashboard/realtime-run-gpu-metrics",
    response_model=AisRealtimeRunGpuMetricsResponse,
    summary="Dashboard 实时 AIS 实验 GPU activity metrics",
)
async def get_dashboard_realtime_experiment_run_gpu_metrics(
    project_id: int = Query(..., alias="projectId", description="AIS Project ID"),
    parent_id: Optional[int] = Query(None, alias="parentId", description="AIS Experiment ID"),
    run_id: int = Query(..., alias="runId", description="AIS Run ID"),
    run_name: str = Query("", alias="runName", description="AIS Run name，用于解析 Prometheus pod 前缀"),
    start_time: Optional[int] = Query(None, alias="startTime", description="AIS startTime 毫秒时间戳"),
    gpu_utilization_range: Literal["1h", "3h", "6h", "12h", "24h", "3d", "7d", "since_start"] = Query(
        "1h",
        alias="gpuUtilizationRange",
        description="查询范围：1h / 3h / 6h / 12h / 24h / 3d / 7d / since_start；如果 run 启动时间更晚，会从启动时间开始",
    ),
):
    """按单个 run 查询 GPU Utilization / SM Active / Tensor Core Active / DRAM Active。"""
    try:
        data = await collect_ais_realtime_run_gpu_metrics(
            project_id=project_id,
            parent_id=parent_id,
            run_id=run_id,
            run_name=run_name,
            start_time_ms=start_time,
            gpu_utilization_range=gpu_utilization_range,
        )
    except AisRealtimeExperimentError as e:
        status_code = e.status_code if e.status_code is not None else 502
        raise HTTPException(status_code=status_code, detail=e.message) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    return AisRealtimeRunGpuMetricsResponse(data=data)


@no_auth_experiments_router.get("/options", response_model=ExperimentOptionsResponse)
async def list_experiment_options(
    ais_project_id: Optional[str] = Query(default=None, description="AIS Project ID（筛选条件）"),
    session: AsyncSession = Depends(get_session),
):
    """返回所有实验选项（用于下拉选择），支持按 AIS Project ID 过滤"""
    repo = ExperimentRepository(session)
    experiments = await repo.list_all_filtered(owner=None, ais_project_id=ais_project_id)
    items = [
        ExperimentOptionItem(
            ais_experiment_id=exp.ais_experiment_id,
            ais_project_id=exp.ais_project_id,
            experiment_name=exp.experiment_name,
            creator=exp.creator,
            created_at=exp.created_at,
            file_system_id_list=exp.file_system_id_list,
        )
        for exp in experiments
    ]
    return ExperimentOptionsResponse(data=items)


@no_auth_experiments_router.get("/owners")
async def list_experiment_owners(
    ais_project_id: str = Query(..., description="AIS Project ID（必填）"),
    session: AsyncSession = Depends(get_session),
):
    """获取指定项目下所有不重复的 owner/creator 列表"""
    service = ExperimentService(session)
    owners = await service.list_distinct_owners(ais_project_id)
    return {"code": 0, "message": "ok", "data": owners}


@no_auth_experiments_router.get("/frameworks")
async def list_experiment_frameworks(
    ais_project_id: str = Query(..., description="AIS Project ID（必填）"),
    session: AsyncSession = Depends(get_session),
):
    """获取指定项目下所有不重复的 framework 列表（用于筛选下拉）"""
    service = ExperimentService(session)
    frameworks = await service.list_distinct_frameworks(ais_project_id)
    return {"code": 0, "message": "ok", "data": frameworks}


@no_auth_experiments_router.get("/model-repos", response_model=ModelRepoOptionsResponse)
async def list_model_repo_options(
    ais_project_id: Optional[str] = Query(default=None, description="AIS Project ID（筛选条件）"),
    session: AsyncSession = Depends(get_session),
):
    """返回所有模型仓库选项（用于下拉选择），支持按 AIS Project ID 过滤"""
    repo = ModelRepoRepository(session)
    model_repos = await repo.list_all(ais_project_id=ais_project_id)
    items = []
    for mr in model_repos:
        metadata = None
        if mr.repo_metadata:
            try:
                metadata = json.loads(mr.repo_metadata) if isinstance(mr.repo_metadata, str) else mr.repo_metadata
            except (json.JSONDecodeError, TypeError):
                pass
        items.append(ModelRepoOptionItem(
            id=mr.id,
            model_repo_name=mr.model_repo_name,
            megatron_model_type=metadata.get("megatron_model_type") if metadata else None,
        ))
    return ModelRepoOptionsResponse(data=items)


@no_auth_experiments_router.get("/model-repos/{model_repo_id}/versions", response_model=ModelVersionOptionsResponse)
async def list_model_version_options(
    model_repo_id: int,
    session: AsyncSession = Depends(get_session),
):
    """根据模型仓库ID返回模型版本选项（用于下拉选择）"""
    repo = ModelVersionRepository(session)
    versions = await repo.list_by_model_repo_id(model_repo_id, limit=10000)
    items = [
        ModelVersionOptionItem(id=mv.id, model_name=mv.model_name, creator=mv.creator or "")
        for mv in versions
    ]
    return ModelVersionOptionsResponse(data=items)


@no_auth_experiments_router.get("/dataset-repos", response_model=DatasetRepoOptionsResponse)
async def list_dataset_repo_options(
    session: AsyncSession = Depends(get_session),
):
    """返回所有数据集仓库选项（用于下拉选择）"""
    repo = DatasetRepoRepository(session)
    dataset_repos = await repo.list_repos(limit=500)
    items = [
        DatasetRepoOptionItem(
            id=dr.id,
            display_name=f"{dr.namespace}/{dr.repo_name}",
        )
        for dr in dataset_repos
    ]
    return DatasetRepoOptionsResponse(data=items)


@no_auth_experiments_router.get("/dataset-repos/{repo_id}/versions", response_model=DatasetVersionOptionsResponse)
async def list_dataset_version_options(
    repo_id: int,
    session: AsyncSession = Depends(get_session),
):
    """根据数据集仓库ID返回版本选项（用于下拉选择）"""
    repo = DatasetVersionTbRepository(session)
    versions = await repo.list_by_repo_id(repo_id, limit=500)
    items = [
        DatasetVersionOptionItem(
            id=v.id,
            version_seq=v.version_seq,
            commit_message=v.commit_message,
            all_configs=v.all_configs or [],
            schema_format=v.schema_format,
        )
        for v in versions
    ]
    return DatasetVersionOptionsResponse(data=items)


def _llama_factory_preflight_result(body: LlamaFactoryPreflightRequest) -> LlamaFactoryPreflightResult:
    raw = collect_llama_factory_preflight_from_yaml_text(body.yaml_text)
    return llama_factory_preflight_dict_to_result(raw)


# 推荐：路径不含 /runs/，避免部分网关将 POST /runs/* 与 GET /runs/{id} 绑死导致 405
@no_auth_experiments_router.post(
    "/llama-factory-yaml-preflight",
    response_model=LlamaFactoryPreflightResult,
    tags=["ExperimentRun"],
)
async def llama_factory_yaml_preflight_top_level(body: LlamaFactoryPreflightRequest):
    """LLaMA Factory 训练 YAML 预检（首选路径，网关友好）。"""
    return _llama_factory_preflight_result(body)


@no_auth_experiments_router.post(
    "/runs/validate-config",
    response_model=Union[ValidateConfigResponse, LlamaFactoryPreflightResult],
    tags=["ExperimentRun"],
)
async def validate_experiment_config(
    body: Annotated[
        Union[ValidateConfigLlamaYamlPreflightBody, CreateExperimentRunRequest],
        Body(),
    ],
    session: AsyncSession = Depends(get_session),
):
    """预览 config rewrite（不创建 AIS run，不落库）。

    若 JSON 含 ``llama_factory_yaml_preflight_only: true`` 与 ``yaml_text``，则仅做 LLaMA Factory
    YAML 预检并返回 ``LlamaFactoryPreflightResult``——**URL 与普通 validate-config 完全相同**，
    便于通过仅放行该路径的网关。

    请求体使用 Pydantic ``Union``（**预检模型在前**），由 FastAPI 在框架层解析并生成 OpenAPI ``oneOf``，
    类型与文档更清晰。若某层网关仍按错误 schema 拦截，再考虑改为 ``dict`` + 手写 ``model_validate``。
    """
    if isinstance(body, ValidateConfigLlamaYamlPreflightBody):
        return _llama_factory_preflight_result(
            LlamaFactoryPreflightRequest(yaml_text=body.yaml_text)
        )
    service = ExperimentRunService(session)
    return await service.validate_experiment_config(body)


@no_auth_experiments_router.post(
    "/runs/preflight-llama-factory",
    response_model=LlamaFactoryPreflightResult,
    tags=["ExperimentRun"],
)
async def llama_factory_training_yaml_preflight_under_runs(body: LlamaFactoryPreflightRequest):
    """LLaMA Factory YAML 预检（挂在 /runs/ 下，与网关、validate-config 路径模式一致，避免 404）。"""
    return _llama_factory_preflight_result(body)


@no_auth_experiments_router.post(
    "/preflight/llama-factory",
    response_model=LlamaFactoryPreflightResult,
    tags=["ExperimentRun"],
)
async def llama_factory_training_yaml_preflight(body: LlamaFactoryPreflightRequest):
    """同上，兼容旧路径 POST .../experiments/preflight/llama-factory。"""
    return _llama_factory_preflight_result(body)


@no_auth_experiments_router.get(
    "/runs/{run_id}",
    response_model=ExperimentRunFullDetailResponse,
    tags=["ExperimentRun"],
)
async def get_experiment_run_detail(
    run_id: int,
    session: AsyncSession = Depends(get_session),
):
    """根据内部 run_id 获取实验运行完整详情（用于 detail 页面）"""
    service = ExperimentService(session)
    return await service.get_experiment_detail(run_id)


@no_auth_experiments_router.get(
    "/runs/{run_id}/monitor-metrics",
    response_model=ExperimentMonitorMetricsResponse,
    tags=["ExperimentRun"],
)
async def get_experiment_run_monitor_metrics(
    run_id: int,
    range_seconds: int = Query(default=86400, ge=60, le=604800),
    step: int = Query(default=60, ge=10, le=3600),
    start: int | None = Query(default=None, ge=0),
    end: int | None = Query(default=None, ge=0),
    session: AsyncSession = Depends(get_session),
):
    """查询实验 Run 的 Grafana 对齐监控指标（Prometheus query_range 代理）。"""
    service = ExperimentMonitorService(session)
    try:
        data = await service.get_monitor_metrics(run_id, range_seconds=range_seconds, step=step, start=start, end=end)
    except ValueError as e:
        status_code = 400 if str(e).startswith("Invalid monitor time range") else 404
        raise HTTPException(status_code=status_code, detail=str(e))
    except httpx.HTTPStatusError as e:
        detail = (e.response.text or str(e))[:4000]
        raise HTTPException(status_code=502, detail=detail) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    return ExperimentMonitorMetricsResponse(data=data)


@no_auth_experiments_router.post(
    "/validate-training-config",
    response_model=ValidateTrainingConfigResponse,
    tags=["ExperimentRun"],
)
async def validate_training_config(
    payload: ValidateTrainingConfigRequest,
):
    """校验 Megatron 训练配置，返回错误、警告和提示信息"""
    validator = MegatronConfigValidator()
    result = validator.validate(
        training_config_list=payload.training_config_list,
        task_type=payload.task_type,
        framework=payload.framework,
        instances=payload.instances,
        gpu_per_node=payload.gpu_per_node,
    )
    return ValidateTrainingConfigResponse(data=result)


@no_auth_experiments_router.post(
    "/{ais_experiment_id}/runs",
    response_model=CreateExperimentRunResponse,
    status_code=201,
    tags=["ExperimentRun"],
)
async def create_experiment_run(
    ais_experiment_id: str,
    payload: CreateExperimentRunRequest,
    session: AsyncSession = Depends(get_session),
):
    """创建一个新的训练 Run，同时预注册输出模型记录"""
    service = ExperimentRunService(session)
    try:
        return await service.create_experiment_run(payload)
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@no_auth_experiments_router.post("/{ais_experiment_id}/runs/{ais_experiment_run_id}", response_model=UpdateExperimentRunResponse)
async def update_experiment_run(
    ais_experiment_id: str,
    ais_experiment_run_id: str,
    payload: UpdateExperimentRunRequest,
    session: AsyncSession = Depends(get_session),
):
    """更新训练 Run 的状态、完成时间及产出模型 checkpoint 信息"""
    service = ExperimentRunService(session)
    try:
        result = await service.update_experiment_run(ais_experiment_id, ais_experiment_run_id, payload)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if result is None:
        raise HTTPException(status_code=404, detail=f"ExperimentRun not found: ais_experiment_id={ais_experiment_id}, ais_experiment_run_id={ais_experiment_run_id}")

    return result

@no_auth_experiments_router.post(
    "/runs/{run_id}/stop",
    response_model=StopExperimentRunResponse,
    tags=["ExperimentRun"],
)
async def stop_experiment_run(
    run_id: int,
    session: AsyncSession = Depends(get_session),
):
    """停止实验 Run，将状态设为 Stopped(4) 并调用 AIS CLI 停止训练"""
    service = ExperimentRunService(session)
    try:
        result = await service.stop_experiment_run(run_id)
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    if result is None:
        raise HTTPException(status_code=404, detail=f"ExperimentRun not found: run_id={run_id}")
    return result


@no_auth_experiments_router.post(
    "/runs/{run_id}/reanalyze",
    tags=["ExperimentRun"],
    summary="重新触发失败分析",
)
async def reanalyze_experiment_run(
    run_id: int,
    session: AsyncSession = Depends(get_session),
):
    """将 failure_analysis 重置为 NULL 并重新触发自动分析"""
    from app.infra.dataset_background_environment import scheduled_task_write_env_tag
    from app.repositories.experiment_run_repository import ExperimentRunRepository
    from app.services.task_scheduler_service import ScheduledTaskService

    repo = ExperimentRunRepository(session)
    run = await repo.get_by_id(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"ExperimentRun not found: run_id={run_id}")
    if run.experiment_run_status != 3:
        raise HTTPException(status_code=400, detail="Only FAILED runs can be re-analyzed")

    await repo.update_by_id(run_id, {"failure_analysis": None})

    svc = ScheduledTaskService(session)
    await svc.submit_task(
        task_name=f"FA-{run_id}",
        task_function="failure_analysis.run",
        task_type="failure_analysis",
        description=f"Re-analyze failure for experiment run {run_id}",
        task_payload={"run_id": run_id},
        timeout_seconds=120,
        env_tag=scheduled_task_write_env_tag(),
        created_by="system",
    )
    await session.commit()
    return {"code": 0, "message": "分析已触发"}


@no_auth_experiments_router.post(
    "/runs/{run_id}/note",
    response_model=UpdateRunNoteResponse,
    tags=["ExperimentRun"],
)
async def update_run_note(
    run_id: int,
    payload: UpdateRunNoteRequest,
    session: AsyncSession = Depends(get_session),
):
    """更新实验 Run 的笔记"""
    service = ExperimentRunService(session)
    try:
        return await service.update_run_note(run_id, payload.note)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@no_auth_experiments_router.get(
    "/{ais_experiment_id}/runs/{ais_experiment_run_id}",
    response_model=ExperimentRunDetailResponse,
    tags=["ExperimentRun"],
)
async def get_experiment_run(
    ais_experiment_id: str,
    ais_experiment_run_id: str,
    session: AsyncSession = Depends(get_session),
):
    """根据 ais_experiment_id 和 ais_experiment_run_id 获取实验运行详情"""
    service = ExperimentRunService(session)
    result = await service.get_experiment_run(ais_experiment_id, ais_experiment_run_id)

    if result.code != 0:
        raise HTTPException(status_code=404, detail=result.message)

    return result


@no_auth_experiments_router.get("", response_model=ExperimentListResponse)
async def list_experiments(
    owner: Optional[str] = Query(default=None, description="实验负责人（筛选条件）"),
    ais_experiment_id: Optional[str] = Query(default=None, description="AIS 实验 ID（筛选条件）"),
    ais_project_id: Optional[str] = Query(default=None, description="AIS Project ID（筛选条件）"),
    dataset_repo_id: Optional[int] = Query(default=None, description="数据集 repo_id（精确匹配 dataset_list JSON 中的 repo_id）"),
    dataset_version: Optional[str] = Query(default=None, description="数据集版本（version_seq，精确匹配 dataset_list JSON 中的 version）"),
    input_model_version_id: Optional[int] = Query(default=None, description="Input model version ID（精确匹配 base_model_snapshot JSON 中的 id）"),
    status: Optional[int] = Query(default=None, description="状态筛选：0=Waiting,1=Running,2=Completed,3=Failed,4=Stopped"),
    experiment_run_name: Optional[str] = Query(default=None, description="实验运行名称子串搜索"),
    framework: Optional[int] = Query(default=None, description="Framework ID 筛选（entrypoint_id）"),
    page: int = Query(default=1, ge=1, description="页码，默认 1"),
    page_size: int = Query(default=10, ge=1, le=100, description="每页条数，默认 10"),
    sort_by: Literal["id", "completed_at", "ais_experiment_id", "owner", "task_type"] = Query(
        default="id", description="排序字段"
    ),
    sort_order: Literal["asc", "desc"] = Query(default="desc", description="排序方向"),
    session: AsyncSession = Depends(get_session),
):
    """分页查询实验列表，支持按负责人、实验名、项目 ID、数据集、状态、框架筛选、排序"""
    service = ExperimentService(session)
    return await service.list_experiments(
        owner=owner,
        ais_experiment_id=ais_experiment_id,
        ais_project_id=ais_project_id,
        dataset_repo_id=dataset_repo_id,
        dataset_version=dataset_version,
        input_model_version_id=input_model_version_id,
        status=status,
        experiment_run_name=experiment_run_name,
        framework=framework,
        page=page,
        page_size=page_size,
        sort_by=sort_by,
        sort_order=sort_order,
    )


_ALLOWED_DELETE_ROLES = {UserRole.BE}


@no_auth_experiments_router.delete(
    "/runs/{run_id}",
    tags=["ExperimentRun"],
    summary="删除实验 Run（仅 BE 角色）",
)
async def delete_experiment_run(
    run_id: int,
    cookie: Annotated[str | None, Header(alias="Cookie")] = None,
    session: AsyncSession = Depends(get_session),
):
    if not cookie or not cookie.strip():
        raise HTTPException(status_code=401, detail="Missing or empty Cookie header")
    email = await get_user_email_from_cookie(cookie.strip())
    if not email:
        raise HTTPException(status_code=401, detail="Failed to resolve user from Cookie")

    user_svc = UserService(session)
    user_role = await user_svc.get_user_role(email)
    if user_role not in _ALLOWED_DELETE_ROLES:
        raise HTTPException(status_code=403, detail="Only BE users can delete experiment runs")

    repo = ExperimentRunRepository(session)
    deleted = await repo.delete_by_id(run_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"ExperimentRun not found: run_id={run_id}")
    return {"code": 0, "message": "success", "data": {"run_id": run_id}}


# ─── AIS Pod 实例 + 日志流（experiment detail 失败分析）────────────────────────

@no_auth_experiments_router.get("/pod-instances", summary="查询失败 Run 的 Pod 实例列表")
async def get_pod_instances(
    project_id: str = Query(..., alias="projectId"),
    experiment_id: str = Query(..., alias="experimentId"),
    run_id: str = Query(..., alias="runId"),
    component: str = Query("Training"),
):
    """透传 AIS experiment instances 接口，返回 Pod 列表（含 podName、status 等）。"""
    url = (
        f"{settings.ais_experiment_base_url}/projects/{project_id}"
        f"/experiments/{experiment_id}/runs/{run_id}/instances"
    )
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                url,
                params={"current": 1, "pageSize": 20, "component": component, "ch": "ais-web"},
                headers={"Authorization": f"Bearer {settings.ais_token}"},
            )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text[:2000])
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e))


@no_auth_experiments_router.get("/pod-logs", summary="以 SSE 流式返回 Pod 训练日志")
async def stream_pod_logs(
    project_id: str = Query(..., alias="projectId"),
    experiment_id: str = Query(..., alias="experimentId"),
    pod_name: str = Query(..., alias="podName"),
    cluster: str = Query(None),
    tail_lines: int = Query(1000, alias="tailLines"),
):
    """连接 AIS WebSocket 日志端点，转换为 SSE 流返回给前端。"""
    effective_cluster = cluster or settings.ais_log_cluster
    namespace = f"aip-svc-{project_id}"
    ws_url = (
        f"{settings.ais_log_base_url}/cluster/{effective_cluster}"
        f"/namespace/{namespace}/pod/{pod_name}/logs"
        f"?containerName=all&source=training&objectId={experiment_id}"
        f"&projectId={project_id}&tailLines={tail_lines}&isShowTimestamp=true"
    )

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            async with websockets.connect(
                ws_url,
                additional_headers={"Authorization": f"Bearer {settings.ais_token}"},
                open_timeout=15,
            ) as ws:
                yield f"event: status\ndata: {json.dumps('connected')}\n\n"
                async for message in ws:
                    text = message if isinstance(message, str) else message.decode("utf-8")
                    yield f"event: log\ndata: {json.dumps(text)}\n\n"
                yield f"event: status\ndata: {json.dumps('closed')}\n\n"
        except Exception as e:
            yield f"event: error\ndata: {json.dumps(str(e))}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class AnalyzeLogsRequest(BaseModel):
    logContext: str
    podName: str


_ANALYZE_SYSTEM_PROMPT = """你是一位资深的 ML 训练任务失败分析专家，专注于分布式训练（PyTorch、NCCL、Transformers、Megatron 等）的故障诊断。

你会收到从失败 Pod 日志中自动提取的关键片段（已过滤噪声，仅保留错误上下文与末尾日志）。

请严格按以下 Markdown 格式输出分析，不要输出任何多余内容：

---

## 报错原因

用 **1-2 句话**准确描述失败的根本原因。
> 引用日志中最能证明原因的 1-2 行关键内容（用 blockquote 格式）

## 修复建议

给出 **2-4 条**具体可操作的修复方式或排查步骤，格式如下：
- **[方向标签]** 具体操作描述

方向标签示例：内存、配置、环境、网络、代码、资源、依赖

---

要求：
- 技术术语保持英文，其余用中文
- 建议必须具体（有数值/参数/命令更佳），避免泛泛而谈
- 总字数控制在 350 字以内"""


@no_auth_experiments_router.post("/analyze-logs", summary="调用 LLM 分析 Pod 失败日志（SSE 流式返回）")
async def analyze_pod_logs(payload: AnalyzeLogsRequest):
    """提取关键错误上下文后调用 Compass LLM，流式返回根因分析与修复建议。"""
    user_message = (
        f"Pod 名称：{payload.podName}\n\n"
        "以下是从失败日志中提取的错误上下文（省略行已标注）：\n\n"
        f"```\n{payload.logContext}\n```\n\n"
        "请分析该训练任务的失败原因并给出修复建议。"
    )

    client = anthropic_sdk.Anthropic(
        api_key=settings.compass_llm_api_key,
        base_url=settings.compass_llm_base_url,
    )

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            loop = asyncio.get_event_loop()
            # anthropic SDK 目前为同步 streaming，在线程池中运行
            queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

            def _stream_sync():
                with client.messages.stream(
                    model=settings.compass_llm_model,
                    max_tokens=1024,
                    system=_ANALYZE_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_message}],
                ) as stream:
                    for text in stream.text_stream:
                        loop.call_soon_threadsafe(queue.put_nowait, text)
                loop.call_soon_threadsafe(queue.put_nowait, None)  # sentinel

            loop.run_in_executor(None, _stream_sync)

            while True:
                chunk = await queue.get()
                if chunk is None:
                    break
                yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps(f'[分析失败: {e}]')}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@no_auth_experiments_router.get(
    "/runs/{run_id}/tensorboard/tags",
    tags=["ExperimentRun"],
)
async def get_experiment_run_tensorboard_tags(
    run_id: int,
    session: AsyncSession = Depends(get_session),
):
    """获取实验运行的 TensorBoard scalar tags 列表"""
    from app.infra.db.models.experiment_run import ExperimentRun

    stmt = select(ExperimentRun).where(ExperimentRun.id == run_id)
    run = (await session.execute(stmt)).scalar_one_or_none()
    if not run or not run.ais_experiment_run_id:
        raise HTTPException(status_code=404, detail="Experiment run not found or no AIS run ID")

    url = f"{settings.tb_reader_base_url}/api/tb/{run.ais_experiment_run_id}/tags"
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail="Failed to fetch tensorboard tags")
        return resp.json()


@no_auth_experiments_router.get(
    "/runs/{run_id}/tensorboard/scalars",
    tags=["ExperimentRun"],
)
async def get_experiment_run_tensorboard_scalars(
    run_id: int,
    tag: Optional[list[str]] = Query(None),
    session: AsyncSession = Depends(get_session),
):
    """获取实验运行的 TensorBoard scalar 数据，用于前端绘制训练曲线"""
    from app.infra.db.models.experiment_run import ExperimentRun

    stmt = select(ExperimentRun).where(ExperimentRun.id == run_id)
    run = (await session.execute(stmt)).scalar_one_or_none()
    if not run or not run.ais_experiment_run_id:
        raise HTTPException(status_code=404, detail="Experiment run not found or no AIS run ID")

    params = [("tag", t) for t in (tag or [])]
    url = f"{settings.tb_reader_base_url}/api/tb/{run.ais_experiment_run_id}/scalars"
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(url, params=params)
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail="Failed to fetch tensorboard scalars")
        return resp.json()
