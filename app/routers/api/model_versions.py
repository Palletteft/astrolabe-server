import json
import logging
import os
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select
from app.infra.db import get_session
from app.infra.config import settings
from app.infra.db.models.eval_category import EvalCategory
from app.infra.db.models.evaluate_task import EvaluateTask
from app.infra.db.models.model_version import ModelVersion
from app.repositories.evaluate_task_repository import EvaluateTaskRepository
from app.repositories.model_repo_repository import ModelRepoRepository
from app.repositories.registered_model_repository import RegisteredModelRepository
from app.repositories.model_version_repository import ModelVersionRepository
from app.schemas.evaluate import EvalSummaryResponse, build_eval_summary_tree
from app.schemas.model_version import (
    CreateModelRegistrationTaskData,
    CreateModelRegistrationTaskResponse,
    ModelRegistrationPrepareUploadRequest,
    ModelRegistrationRepoResolveData,
    ModelRegistrationRepoResolveResponse,
    ModelVersionDetailResponse,
    ModelRegistrationTaskDetailResponse,
    ModelRegistrationTaskItem,
    ModelRegistrationTaskListResponse,
    RegisterUploadedModelRequest,
    RegisterUploadedModelResponse,
    RegisterUploadedModelData,
    RegisteredModelListResponse,
    BaseModelPopularity,
    ModelCreatorStats,
    ModelEvalCoverage,
    ModelFrameworkCount,
    ModelInferenceStatusCount,
    ModelRepoCount,
    ModelStatsData,
    ModelStatsResponse,
    ModelTrendPoint,
    ModelTrendResponse,
    UpdateInferenceIPRequest,
    UpdateInferenceIPResponse,
    LaunchInferenceRequest,
    LaunchInferenceResponse,
    InferenceFailedResponse,
    StopInferenceResponse,
)
from app.services.model_version_service import ModelVersionService
from app.services.inference_service import launch_inference
import gspread
from oauth2client.service_account import ServiceAccountCredentials

logger = logging.getLogger(__name__)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
GSHEET_NAME = "Compass-eval Scheduler Platform"

model_versions_router = APIRouter(
    prefix="/api/v1/model_repos/{model_repo_id}/model_versions",
    tags=["ModelVersion"],
)

no_auth_model_versions_router = APIRouter(
    prefix="/api/v1/model_versions",
    tags=["ModelVersion"],
)

token_required_model_versions_router = APIRouter(
    prefix="/api/v1/model_versions",
    tags=["ModelVersion"],
)


@no_auth_model_versions_router.get("/running")
async def list_running_inferences(
    session: AsyncSession = Depends(get_session),
):
    """查询当前正在运行的推理实例（inference_status=1 且 model_ip 非空）"""
    from app.infra.db.models.model_version import ModelVersion
    stmt = (
        select(ModelVersion)
        .where(ModelVersion.inference_status == 1)
        .where(ModelVersion.model_ip != "")
    )
    result = await session.execute(stmt)
    records = result.scalars().all()
    return {
        "code": 0,
        "message": "success",
        "data": [
            {
                "id": r.id,
                "model_name": r.model_name,
                "model_ip": r.model_ip,
            }
            for r in records
        ],
    }


@no_auth_model_versions_router.get("/stats", response_model=ModelStatsResponse)
async def model_version_stats(
    ais_project_id: Optional[str] = Query(None, description="按 ais_project_id 筛选，不传则查全部"),
    session: AsyncSession = Depends(get_session),
):
    """返回模型版本统计数据，用于 Overview Dashboard"""
    repo = ModelVersionRepository(session)
    pid = ais_project_id

    total_models = await repo.get_total_count(pid)
    total_repos = await repo.get_repo_count(pid)
    bf_counts = await repo.get_base_finetuned_counts(pid)
    active_inference = await repo.get_active_inference_count(pid)
    repo_dist = await repo.get_repo_distribution(pid)
    creator_rows = await repo.get_creator_stats(pid)
    inference_dist = await repo.get_inference_status_distribution(pid)
    framework_dist = await repo.get_framework_distribution(pid)
    eval_cov = await repo.get_eval_coverage(pid)
    base_popularity = await repo.get_base_model_popularity(pid)

    return ModelStatsResponse(
        data=ModelStatsData(
            total_models=total_models,
            total_repos=total_repos,
            total_base_models=bf_counts["base"],
            total_finetuned_models=bf_counts["finetuned"],
            active_inference=active_inference,
            repo_distribution=[ModelRepoCount(**r) for r in repo_dist],
            creator_stats=[ModelCreatorStats(**r) for r in creator_rows],
            inference_status_distribution=[ModelInferenceStatusCount(**r) for r in inference_dist],
            framework_distribution=[ModelFrameworkCount(**r) for r in framework_dist],
            eval_coverage=ModelEvalCoverage(**eval_cov),
            base_model_popularity=[BaseModelPopularity(**r) for r in base_popularity],
        )
    )


@no_auth_model_versions_router.get("/stats/trend", response_model=ModelTrendResponse)
async def model_version_trend(
    ais_project_id: Optional[str] = Query(None, description="按 ais_project_id 筛选，不传则查全部"),
    granularity: str = Query("day", description="趋势聚合粒度：day / week / month"),
    session: AsyncSession = Depends(get_session),
):
    """返回模型创建趋势数据（独立接口，切换粒度时无需重查全部统计）"""
    repo = ModelVersionRepository(session)
    trend = await repo.get_creation_trend(granularity, ais_project_id)
    return ModelTrendResponse(data=[ModelTrendPoint(**r) for r in trend])


@model_versions_router.get("", response_model=RegisteredModelListResponse)
async def list_model_versions(
    model_repo_id: int,
    page: int = Query(default=1, ge=1, description="页码，默认1"),
    size: int = Query(default=10, ge=1, le=50, description="每页条数，默认10，最大50"),
    sort: str = Query(default="created_at,desc", description="排序规则，如 created_at,desc"),
    model_name: Optional[str] = Query(default=None, description="模型名称前缀搜索"),
    owner: Optional[str] = Query(default=None, description="负责人前缀筛选"),
    entry_point: Optional[str] = Query(default=None, description="Entry Point筛选"),
    ais_experiment_id: Optional[str] = Query(default=None, description="来源 AIS 实验 ID 筛选"),
    experiment_run_id: Optional[int] = Query(default=None, description="来源实验运行 ID 筛选"),
    session: AsyncSession = Depends(get_session),
):
    """获取指定模型仓库下的模型版本列表"""
    # 校验模型仓库是否存在
    repo = ModelRepoRepository(session)
    model_repo = await repo.get_by_id(model_repo_id)
    if model_repo is None:
        raise HTTPException(status_code=404, detail="模型仓库不存在")

    # 解析排序参数
    sort_parts = sort.split(",")
    sort_field = sort_parts[0] if len(sort_parts) > 0 else "created_at"
    sort_order = sort_parts[1] if len(sort_parts) > 1 else "desc"

    service = ModelVersionService(session)
    return await service.list_model_versions(
        model_repo_id=model_repo_id,
        page=page,
        size=size,
        sort_field=sort_field,
        sort_order=sort_order,
        model_name=model_name,
        owner=owner,
        entry_point=entry_point,
        ais_experiment_id=ais_experiment_id,
        experiment_run_id=experiment_run_id,
    )


@model_versions_router.get(
    "/{model_version_id}",
    response_model=ModelVersionDetailResponse,
)
async def get_model_version_detail(
    model_repo_id: int,
    model_version_id: int,
    session: AsyncSession = Depends(get_session),
):
    """获取模型版本详情（含 Model Lineage、Evaluation Results）"""
    # 校验模型仓库是否存在
    repo = ModelRepoRepository(session)
    model_repo = await repo.get_by_id(model_repo_id)
    if model_repo is None:
        raise HTTPException(status_code=404, detail="模型仓库不存在")

    service = ModelVersionService(session)
    result = await service.get_model_version_detail(model_repo_id, model_version_id)

    if result.code == 404:
        raise HTTPException(status_code=404, detail=result.message)

    return result


@no_auth_model_versions_router.get(
    "/{model_version_id}/eval_summary",
    response_model=EvalSummaryResponse,
    summary="获取模型版本评测汇总",
    description="按 model_version_id 查询所有已完成的评测任务，聚合为 L1/L2/task_name 树形结构，支持多版本（按 created_at 区分）。",
)
async def get_model_version_eval_summary(
    model_version_id: int,
    session: AsyncSession = Depends(get_session),
) -> EvalSummaryResponse:
    eval_repo = EvaluateTaskRepository(session)
    tasks_data = await eval_repo.get_completed_tasks_for_model_version(model_version_id)

    cat_result = await session.execute(
        select(EvalCategory)
        .where(EvalCategory.status == 0)
        .order_by(EvalCategory.l1, EvalCategory.l2, EvalCategory.task_name)
    )
    categories = cat_result.scalars().all()
    category_map = {c.task_name: (c.l1, c.l2) for c in categories}

    tree = build_eval_summary_tree(tasks_data, category_map)
    return EvalSummaryResponse(code=0, message="success", data=tree)


def _get_spreadsheet():
    cred_file = os.path.join(_PROJECT_ROOT, "conf", "token.json")
    creds = ServiceAccountCredentials.from_json_keyfile_name(cred_file)
    return gspread.authorize(creds).open(GSHEET_NAME)

def _write_eval_task_to_gsheet(task: EvaluateTask, inference_ip: str) -> None:
    """将评测任务整行数据（含推理 IP）写入 Google Sheet"""
    try:
        spreadsheet = _get_spreadsheet()
        sheet_name = task.sheet_name or "generative"
        sheets = {ws.title: ws for ws in spreadsheet.worksheets()}

        headers = ["TaskID", "ModelName", "ModelPath", "TaskList", "SheetName",
                   "ModelType", "Priority", "Status", "Remark"]

        alias = task.alias or f"{task.model_name}_{int(__import__('time').time())}"

        # 拼接 ModelName 字段：model=xxx,alias=xxx[,top_k=x,top_p=x,...]
        model_name_parts = [f"model={task.model_name or ''}", f"alias={alias}"]
        if task.model_config_json:
            try:
                cfg = json.loads(task.model_config_json)
                for key in ("top_k", "top_p", "temperature", "repetition_penalty", "max_tokens", "think_mode"):
                    if key in cfg and cfg[key] is not None:
                        model_name_parts.append(f"{key}={cfg[key]}")
            except Exception:
                pass
        model_name_with_alias = ",".join(model_name_parts)

        # 保证 inference_ip 有 http:// 前缀
        if inference_ip and not inference_ip.startswith(("http://", "https://")):
            inference_ip = "http://" + inference_ip
        model_path = (inference_ip + "/v1/chat/completions") if inference_ip else ""

        row = [
            task.id,
            model_name_with_alias,
            model_path,
            ",".join(json.loads(task.task_list)),
            task.sheet_name,
            task.model_type,
            task.priority,
            "Todo",
            task.remark or "",
        ]

        if sheet_name in sheets:
            sheets[sheet_name].append_rows([row], table_range="A1")
        else:
            cols = len(headers) + 5
            ws = spreadsheet.add_worksheet(title=sheet_name, rows=50, cols=cols)
            ws.update([headers, row])

        logger.info("Wrote eval task %s to sheet %s with IP %s alias=%s", task.id, sheet_name, inference_ip, alias)
    except Exception as e:
        logger.error("Failed to write eval task to Google Sheet: %s", e)

@no_auth_model_versions_router.post(
    "/{model_version_id}/inference_ip",
    response_model=UpdateInferenceIPResponse,
    summary="推理服务 IP 回调",
    description="容器启动后回调本接口，将推理服务 IP 回写到 DB 和 Google Sheet。",
)
async def update_inference_ip(
    model_version_id: int,
    body: UpdateInferenceIPRequest,
    session: AsyncSession = Depends(get_session),
) -> UpdateInferenceIPResponse:
    mv_repo = ModelVersionRepository(session)
    mv = await mv_repo.get_by_id(model_version_id)
    if mv is None:
        raise HTTPException(status_code=404, detail="模型版本不存在")

    # 将 IP 拼接到已有端口号前面（launch 时已将端口号存入 model_ip）
    # existing_port = mv.model_ip or ""
    full_addr = body.inference_ip

    # 更新 DB model_ip + inference_status = RUNNING
    from app.services.inference_service import INFERENCE_RUNNING
    await mv_repo.update_by_id(model_version_id, {
        "model_ip": full_addr,
        "inference_status": INFERENCE_RUNNING,
    })
    logger.info("Updated model_ip for model_version_id=%d to %s", model_version_id, full_addr)

    # 从评测任务表查该 model_version_id 对应的任务，更新 model_path 并写入 Google Sheet
    stmt = select(EvaluateTask).where(
        EvaluateTask.model_version_id == model_version_id
    ).order_by(EvaluateTask.created_at.desc())
    result = await session.execute(stmt)
    eval_task = result.scalars().first()
    if eval_task:
        ip_for_path = full_addr
        if ip_for_path and not ip_for_path.startswith(("http://", "https://")):
            ip_for_path = "http://" + ip_for_path
        eval_task.model_path = (ip_for_path + "/v1/chat/completions") if ip_for_path else ""
        session.add(eval_task)
        await session.commit()
        logger.info("Updated model_path for eval task id=%d to %s", eval_task.id, eval_task.model_path)

        # agent 任务：写入或更新 Google Sheet
        if eval_task.task_type == "agent" and not eval_task.requires_aenv and eval_task.model_path:
            try:
                from app.routers.api.evaluations import _get_spreadsheet, SHEET_HEADERS, write_gsheet
                spreadsheet = _get_spreadsheet()
                ws = spreadsheet.worksheet("agent_eval")
                cell = ws.find(str(eval_task.id), in_column=1)
                if cell:
                    ws.update_cell(cell.row, 3, eval_task.model_path)
                    logger.info("Updated Google Sheet agent_eval row %d ModelPath for task %d", cell.row, eval_task.id)
                else:
                    import time as _time
                    import json as _json
                    model_name_parts = [f"model={eval_task.model_name}", f"alias={eval_task.model_name}_{int(_time.time())}"]
                    if eval_task.model_config_json:
                        try:
                            cfg = _json.loads(eval_task.model_config_json)
                            for k, v in cfg.items():
                                model_name_parts.append(f"{k}={v}")
                        except Exception:
                            pass
                    task_list = _json.loads(eval_task.task_list) if eval_task.task_list else []
                    from app.routers.api.evaluations import _AGENT_DEFAULT_BS
                    default_bs = max((_AGENT_DEFAULT_BS.get(t, 16) for t in task_list), default=16)
                    if not any(p.startswith("self_bs=") for p in model_name_parts):
                        model_name_parts.append(f"self_bs={default_bs}")
                    write_gsheet(
                        "agent_eval",
                        [SHEET_HEADERS],
                        [[
                            eval_task.id,
                            ",".join(model_name_parts),
                            eval_task.model_path,
                            ",".join(task_list),
                            "agent_eval",
                            "CompassAgentEval",
                            eval_task.priority,
                            "Todo",
                            eval_task.remark,
                            eval_task.model_version_id,
                        ]],
                    )
                    logger.info("Wrote Google Sheet agent_eval new row for task %d with ModelPath %s", eval_task.id, eval_task.model_path)
            except Exception:
                logger.exception("Failed to write/update Google Sheet for agent task %d", eval_task.id)
    else:
        logger.warning("No eval task found for model_version_id=%d, skipping sheet write", model_version_id)

    return UpdateInferenceIPResponse()


@no_auth_model_versions_router.post(
    "/{model_version_id}/launch_inference",
    response_model=LaunchInferenceResponse,
    summary="启动推理服务",
    description="根据 framework_id 拼接 entrypoint 并异步调用 AIS CLI 启动推理服务。",
)
async def launch_inference_endpoint(
    model_version_id: int,
    body: LaunchInferenceRequest,
    session: AsyncSession = Depends(get_session),
) -> LaunchInferenceResponse:
    mv_repo = ModelVersionRepository(session)
    mv = await mv_repo.get_by_id(model_version_id)
    if mv is None:
        raise HTTPException(status_code=404, detail="模型版本不存在")

    # 检查是否已有进行中的推理任务
    from app.services.inference_service import INFERENCE_WAITING, INFERENCE_RUNNING
    if mv.inference_status in (INFERENCE_WAITING, INFERENCE_RUNNING):
        status_label = "waiting" if mv.inference_status == INFERENCE_WAITING else "running"
        raise HTTPException(
            status_code=409,
            detail=f"该模型版本已有推理任务在 {status_label} 中，请勿重复提交",
        )

    try:
        await launch_inference(
            session=session,
            framework_id=body.framework_id,
            model_version_id=model_version_id,
            ais_project_id=body.ais_project_id,
            shm=body.shm,
            gpu_count=body.gpu_count,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return LaunchInferenceResponse()


@no_auth_model_versions_router.post(
    "/{model_version_id}/stop_inference",
    response_model=StopInferenceResponse,
    summary="停止推理服务",
    description="停止推理服务：将推理状态清除，并尝试调用 AIS CLI 停止对应的实验 Run。",
)
async def stop_inference_endpoint(
    model_version_id: int,
    session: AsyncSession = Depends(get_session),
) -> StopInferenceResponse:
    mv_repo = ModelVersionRepository(session)
    mv = await mv_repo.get_by_id(model_version_id)
    if mv is None:
        raise HTTPException(status_code=404, detail="模型版本不存在")

    from app.services.inference_service import INFERENCE_WAITING, INFERENCE_RUNNING
    if mv.inference_status not in (INFERENCE_WAITING, INFERENCE_RUNNING):
        raise HTTPException(status_code=409, detail="该模型版本没有正在运行的推理服务")

    from app.services.inference_service import stop_inference
    try:
        await stop_inference(session=session, model_version_id=model_version_id)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return StopInferenceResponse()


@no_auth_model_versions_router.post(
    "/{model_version_id}/inference_failed",
    response_model=InferenceFailedResponse,
    summary="推理服务失败回调",
    description="容器异常退出后回调本接口，将推理状态标记为失败。",
)
async def inference_failed_callback(
    model_version_id: int,
    session: AsyncSession = Depends(get_session),
) -> InferenceFailedResponse:
    mv_repo = ModelVersionRepository(session)
    mv = await mv_repo.get_by_id(model_version_id)
    if mv is None:
        raise HTTPException(status_code=404, detail="模型版本不存在")

    from app.services.inference_service import INFERENCE_FAILED
    await mv_repo.update_by_id(model_version_id, {"inference_status": INFERENCE_FAILED, "model_ip": ""})
    logger.info("Marked inference as failed for model_version_id=%d", model_version_id)

    return InferenceFailedResponse()


# ── Model Registration ────────────────────────────────────────────────────────

from pydantic import BaseModel, Field


class CreateModelRegistrationRequest(BaseModel):
    hf_repo_id: str = Field(description="HuggingFace repo ID, e.g. Qwen/Qwen3-8B")
    version_name: str = Field(description="Version name")
    version_desc: Optional[str] = Field(default=None, description="Version description")
    model_format: str = Field(default="huggingface", description="Model format")
    creator: Optional[str] = Field(default=None)


async def _prepare_model_upload(
    session: AsyncSession,
    *,
    model_type: Optional[str] = None,
    ais_project_id: Optional[str] = None,
) -> ModelRegistrationRepoResolveResponse:
    model_name = (model_type or "").strip()
    if not model_name:
        raise HTTPException(status_code=400, detail="model_type is required")

    version_repo = ModelVersionRepository(session)
    source_version = await version_repo.get_latest_by_model_name(
        model_name=model_name,
        ais_project_id=ais_project_id,
    )
    if source_version is None:
        raise HTTPException(status_code=404, detail=f"No model version matched model_type: {model_name}")
    if not source_version.ais_model_id:
        raise HTTPException(status_code=400, detail="Matched model version has empty ais_model_id")
    if not source_version.model_repo_id:
        raise HTTPException(status_code=400, detail="Matched model version has empty model_repo_id")

    repo_repo = ModelRepoRepository(session)
    repo = await repo_repo.get_by_id(source_version.model_repo_id)
    if repo is None:
        raise HTTPException(status_code=404, detail="Model repo not found for matched model version")

    return ModelRegistrationRepoResolveResponse(
        data=ModelRegistrationRepoResolveData(
            model_type=model_name,
            canonical_model_type=model_name,
            model_repo_id=source_version.model_repo_id,
            model_repo_name=repo.model_repo_name,
            ais_project_id=str(source_version.ais_project_id or repo.ais_project_id),
            ais_model_id=str(source_version.ais_model_id),
            ais_email=settings.ais_cli_email,
            ais_token=settings.ais_cli_token,
            ais_host=settings.ais_cli_host,
        )
    )


@no_auth_model_versions_router.post(
    "/registration/prepare_upload",
    response_model=ModelRegistrationRepoResolveResponse,
)
async def prepare_model_upload(
    body: ModelRegistrationPrepareUploadRequest,
    session: AsyncSession = Depends(get_session),
):
    """准备本地模型上传：解析目标模型仓库，并返回 AIS upload 所需上下文。"""
    return await _prepare_model_upload(
        session,
        model_type=body.model_type,
        ais_project_id=body.ais_project_id,
    )


@token_required_model_versions_router.post(
    "/registration/complete_upload",
    response_model=RegisterUploadedModelResponse,
)
async def complete_model_upload(
    body: RegisterUploadedModelRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """完成本地模型上传注册：登记已通过 AIS CLI 上传完成的模型版本。"""
    creator = (body.creator or "").strip() or getattr(request.state, "auth_requestor", "")
    if not creator:
        raise HTTPException(status_code=422, detail="creator is required: either pass it in the request body or use a valid API key")
    repo_repo = ModelRepoRepository(session)
    repo = await repo_repo.get_by_id(body.model_repo_id)
    if repo is None:
        raise HTTPException(status_code=404, detail="Model repo not found")

    ais_model_id = str(body.ais_model_id or repo.ais_model_repo_id or "")
    if not ais_model_id:
        raise HTTPException(status_code=400, detail="ais_model_id is required")

    version_repo = ModelVersionRepository(session)
    existing_version = await version_repo.get_by_ais_model_version(
        ais_model_id,
        body.ais_model_version_id,
    )
    if existing_version is not None:
        return RegisterUploadedModelResponse(
            data=RegisterUploadedModelData(
                model_repo_id=existing_version.model_repo_id,
                registered_model_id=existing_version.registered_model_id,
                model_version_id=existing_version.id,
                ais_model_id=existing_version.ais_model_id,
                ais_model_version_id=existing_version.ais_model_version,
                created=False,
            )
        )

    registered_model_name = body.registered_model_name or body.version_name
    model_name = body.model_name or registered_model_name
    ais_project_id = str(repo.ais_project_id or "")
    model_path = body.model_path or f"ais://model/{ais_model_id}/versions/{body.ais_model_version_id}"

    base_model_version_id = body.base_model_version_id
    if base_model_version_id is None:
        base_mv = await version_repo.get_base_model_of_repo(repo.id)
        if base_mv is not None:
            base_model_version_id = base_mv.id
        else:
            logger.warning("no base model found in model_repo_id=%d, treating as base model", repo.id)
            base_model_version_id = 0

    registered_model_repo = RegisteredModelRepository(session)
    registered_model = await registered_model_repo.get_or_create_for_output_model(
        ais_project_id=ais_project_id,
        model_repo_id=repo.id,
        name=registered_model_name,
        source_experiment_run_id=0,
        base_model_version_id=base_model_version_id,
        checkpoint_step=body.checkpoint_step,
        created_by=creator,
    )

    model_version = await version_repo.create(
        ModelVersion(
            ais_project_id=ais_project_id,
            ais_model_id=ais_model_id,
            ais_model_version=body.ais_model_version_id,
            model_repo_id=repo.id,
            registered_model_id=registered_model.id,
            model_name=model_name,
            model_version=body.version_name,
            checkpoint_step=body.checkpoint_step,
            model_path=model_path,
            model_format=body.model_format or "huggingface",
            base_model_version_id=base_model_version_id,
            creator=creator,
            model_cfg=body.model_cfg,
        )
    )

    return RegisterUploadedModelResponse(
        data=RegisterUploadedModelData(
            model_repo_id=repo.id,
            registered_model_id=registered_model.id,
            model_version_id=model_version.id,
            ais_model_id=ais_model_id,
            ais_model_version_id=body.ais_model_version_id,
            created=True,
        )
    )


async def _build_registration_task_item(session: AsyncSession, task) -> ModelRegistrationTaskItem:
    registered_model_name = None
    if task.registered_model_id:
        rm_repo = RegisteredModelRepository(session)
        registered_model = await rm_repo.get_by_id(task.registered_model_id)
        if registered_model:
            registered_model_name = registered_model.name
    return ModelRegistrationTaskItem(
        id=task.id,
        hf_repo_id=task.hf_repo_id,
        ais_model_id=task.ais_model_id,
        version_name=task.version_name,
        status=task.status,
        progress_msg=task.progress_msg,
        error=task.error,
        ais_model_version_id=task.ais_model_version_id,
        model_repo_id=task.model_repo_id,
        registered_model_id=task.registered_model_id,
        registered_model_name=registered_model_name,
        model_version_id=task.model_version_id,
        created_by=task.created_by,
        created_at=task.created_at,
    )


@no_auth_model_versions_router.post("/registration/tasks", response_model=CreateModelRegistrationTaskResponse)
async def create_registration_task(
    body: CreateModelRegistrationRequest,
    session: AsyncSession = Depends(get_session),
):
    """创建模型注册任务：从 HuggingFace 下载并上传到 AIS。"""
    import asyncio
    from app.infra.db.models.model_registration_task import ModelRegistrationTask
    from app.services.model_registration_service import run_model_registration

    task = ModelRegistrationTask(
        hf_repo_id=body.hf_repo_id,
        ais_model_repo_name=body.hf_repo_id.split("/")[-1] if "/" in body.hf_repo_id else body.hf_repo_id,
        ais_project_id=settings.ais_model_upload_project_id,
        version_name=body.version_name,
        version_desc=body.version_desc,
        status="pending",
        created_by=body.creator,
    )
    session.add(task)
    await session.commit()
    await session.refresh(task)

    asyncio.create_task(run_model_registration(task.id))

    return CreateModelRegistrationTaskResponse(data=CreateModelRegistrationTaskData(task_id=task.id))


@no_auth_model_versions_router.get("/registration/tasks", response_model=ModelRegistrationTaskListResponse)
async def list_registration_tasks(
    session: AsyncSession = Depends(get_session),
):
    from app.infra.db.models.model_registration_task import ModelRegistrationTask

    result = await session.execute(
        select(ModelRegistrationTask).order_by(ModelRegistrationTask.id.desc()).limit(50)
    )
    tasks = result.scalars().all()
    items = [await _build_registration_task_item(session, t) for t in tasks]
    return ModelRegistrationTaskListResponse(data=items)


@no_auth_model_versions_router.get("/registration/tasks/{task_id}", response_model=ModelRegistrationTaskDetailResponse)
async def get_registration_task(
    task_id: int,
    session: AsyncSession = Depends(get_session),
):
    from app.infra.db.models.model_registration_task import ModelRegistrationTask

    task = await session.get(ModelRegistrationTask, task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return ModelRegistrationTaskDetailResponse(data=await _build_registration_task_item(session, task))
