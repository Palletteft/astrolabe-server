import json
import logging
from datetime import datetime
from typing import Annotated, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, Body, Query, UploadFile, File, Form
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.infra.db import get_session, AsyncSessionLocal
from app.infra.config import settings
from app.infra.compass.client import get_user_email_from_cookie
from app.infra.db.models.user import UserRole
from app.services.user_service import UserService
from app.infra.db.models.evaluate_task import EVALUATE_TASK_COMPLETED_AT_PENDING, EvaluateTask
from app.infra.db.models.eval_category import EvalCategory
from app.schemas.evaluate import (
    WriteEvaluateTaskRequest, WriteEvaluateTaskResponse,
    EvaluateTaskItem, ListEvaluateTasksResponse, GetEvaluateTaskDetailResponse,
    CheckCompletedDuplicateResponse, CheckCompletedDuplicateData,
    TaskCallbackRequest, TaskCallbackResponse,
    ClaimTaskData, ClaimTaskResponse,
    RegisterTaskRequest, RegisterTaskResponse,
    HeartbeatData, HeartbeatResponse,
    TaskFileItem, ListTaskFilesResponse,
    GetTaskResultResponse,
    TaskStatus,
    EvalCategoryL1, EvalCategoryL2, EvalCategoryTask, ListEvalCategoriesResponse,
    SyncCategoriesRequest, SyncCategoriesResponse,
    EvalStatusCount, EvalTaskFrequency, EvalModelCount, EvalTrendPoint,
    EvaluationStatsData, EvaluationStatsResponse,
    LeaderboardData, LeaderboardBenchmark, LeaderboardModelEntry, LeaderboardResponse,
    TrendPoint, LeaderboardTrendData, LeaderboardTrendResponse,
    compute_task_scores,
)
from app.repositories.evaluate_task_repository import EvaluateTaskRepository
from app.repositories.model_version_repository import ModelVersionRepository
from app.services.evaluate_task_duplicate import find_completed_duplicate_task
from app.services.inference_service import launch_inference, INFERENCE_WAITING, INFERENCE_RUNNING
from app.infra.s3.client import get_s3_client
import os
import gspread
from fastapi.responses import StreamingResponse, Response
from oauth2client.service_account import ServiceAccountCredentials

logger = logging.getLogger(__name__)

no_auth_evaluations_router = APIRouter(prefix="/api/v1/evaluations", tags=["Evaluations"])
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

GSHEET_NAME = "Compass-eval Scheduler Platform"
SHEET_HEADERS = ["TaskID", "ModelName", "ModelPath", "TaskList", "SheetName", "ModelType", "Priority", "Status", "Remark", "ModelVersionID"]


_REASONING_PARSER_MAP = {
    "qwen": "qwen3",
    "deepseek": "deepseek",
}


def _infer_reasoning_parser(model_config, model_type: str | None) -> str | None:
    if not model_config:
        return None
    if model_config.reasoning_parser:
        return model_config.reasoning_parser
    if not model_config.think_mode:
        return None
    mt = (model_type or "").lower()
    for key, parser in _REASONING_PARSER_MAP.items():
        if key in mt:
            return parser
    return None


def _completed_at_for_api(dt: Optional[datetime]) -> Optional[datetime]:
    """Map DB NOT NULL epoch sentinel to API None."""
    if dt is None:
        return None
    if dt <= EVALUATE_TASK_COMPLETED_AT_PENDING:
        return None
    return dt


def evaluate_task_record_to_item(
    record: EvaluateTask,
    model_ip: str | None = None,
    ais_project_id: str | None = None,
    ais_inference_exp_run_id: str | None = None,
    grader_ais_project_id: str | None = None,
    grader_ais_inference_exp_run_id: str | None = None,
    grader_prompt_name: str | None = None,
    grader_prompt_system: str | None = None,
    grader_prompt_user: str | None = None,
    inference_status: int | None = None,
) -> EvaluateTaskItem:
    from app.schemas.evaluate import ModelConfig as ModelConfigSchema

    return EvaluateTaskItem(
        id=record.id,
        model_name=record.model_name,
        model_path=model_ip or record.model_path,
        task_list=record.task_list,
        sheet_name=record.sheet_name,
        model_type=record.model_type,
        priority=record.priority,
        task_status=record.task_status,
        remark=record.remark,
        name=record.name or None,
        creator=record.creator or None,
        created_at=record.created_at,
        completed_at=_completed_at_for_api(record.completed_at),
        model_repo_id=record.model_repo_id or None,
        model_version_id=record.model_version_id or None,
        framework_id=record.framework_id or None,
        alias=record.alias or None,
        model_config_params=ModelConfigSchema.model_validate_json(record.model_config_json) if record.model_config_json else None,
        error_message=getattr(record, "error_message", None),
        grader_enabled=getattr(record, "grader_enabled", None),
        grader_model=getattr(record, "grader_model", None) or None,
        grader_endpoint=getattr(record, "grader_endpoint", None) or None,
        grader_ais_project_id=grader_ais_project_id,
        grader_ais_inference_exp_run_id=grader_ais_inference_exp_run_id,
        grader_prompt_id=getattr(record, "grader_prompt_id", None) or None,
        grader_model_version_id=getattr(record, "grader_model_version_id", None) or None,
        grader_prompt_name=grader_prompt_name,
        grader_prompt_system=grader_prompt_system,
        grader_prompt_user=grader_prompt_user,
        grader_dataset_repo_id=getattr(record, "grader_dataset_repo_id", 0) or None,
        grader_dataset_version_id=getattr(record, "grader_dataset_version_id", 0) or None,
        ais_project_id=ais_project_id,
        ais_inference_exp_run_id=ais_inference_exp_run_id,
        inference_status=inference_status,
        task_type=getattr(record, "task_type", None) or None,
        aenv_instance_id=getattr(record, "aenv_instance_id", None) or None,
        gpu_count=getattr(record, "gpu_count", None),
    )


def _get_spreadsheet():
    cred_file = os.path.join(_PROJECT_ROOT, "conf", "token.json")
    creds = ServiceAccountCredentials.from_json_keyfile_name(cred_file)
    return gspread.authorize(creds).open(GSHEET_NAME)


@no_auth_evaluations_router.get(
    "/stats",
    response_model=EvaluationStatsResponse,
    summary="评测任务统计",
    description="返回评测任务的聚合统计数据，用于 Overview Dashboard。支持按 granularity 切换趋势粒度，按 model_name 筛选趋势。",
)
async def evaluation_stats(
    granularity: str = "day",
    model_name: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
) -> EvaluationStatsResponse:
    repo = EvaluateTaskRepository(session)

    kpi = await repo.get_kpi()
    status_dist = await repo.get_status_distribution()
    task_freq = await repo.get_task_frequency()
    model_dist = await repo.get_model_distribution()
    trend = await repo.get_creation_trend(granularity=granularity, model_name=model_name)

    return EvaluationStatsResponse(
        code=0,
        message="success",
        data=EvaluationStatsData(
            **kpi,
            status_distribution=[EvalStatusCount(**r) for r in status_dist],
            task_frequency=[EvalTaskFrequency(**r) for r in task_freq],
            model_distribution=[EvalModelCount(**r) for r in model_dist],
            creation_trend=[EvalTrendPoint(**r) for r in trend],
        ),
    )


@no_auth_evaluations_router.get(
    "/model-names",
    summary="评测任务中出现的所有模型名称",
    description="返回去重的 model_name 列表，用于前端趋势筛选下拉框。",
)
async def list_eval_model_names(
    session: AsyncSession = Depends(get_session),
):
    repo = EvaluateTaskRepository(session)
    names = await repo.get_all_model_names()
    return {"code": 0, "message": "success", "data": names}


@no_auth_evaluations_router.post(
    "/check-completed-duplicate",
    response_model=CheckCompletedDuplicateResponse,
    summary="检测是否与已完成任务参数重复",
    description="按模型、任务列表、配置等（忽略名称/备注/创建人）比对，若存在已完成的任务则返回该任务信息，供前端提示用户仍可强制提交。",
)
async def check_completed_evaluate_duplicate(
    body: WriteEvaluateTaskRequest,
    session: AsyncSession = Depends(get_session),
) -> CheckCompletedDuplicateResponse:
    dup = await find_completed_duplicate_task(session, body)
    if dup is None:
        return CheckCompletedDuplicateResponse(
            code=0,
            message="success",
            data=CheckCompletedDuplicateData(has_duplicate=False, existing_task=None),
        )
    return CheckCompletedDuplicateResponse(
        code=0,
        message="success",
        data=CheckCompletedDuplicateData(
            has_duplicate=True,
            existing_task=evaluate_task_record_to_item(dup),
        ),
    )


@no_auth_evaluations_router.post(
    "/write/task",
    response_model=WriteEvaluateTaskResponse,
    summary="写入评测任务",
    description="创建一条评测任务记录，包含模型信息、任务列表、优先级和初始状态。可选传入 framework_id 异步启动推理服务。",
)
async def write_evaluate_task(
    body: WriteEvaluateTaskRequest,
    session: AsyncSession = Depends(get_session),
) -> WriteEvaluateTaskResponse:
    import time
    from app.routers.api.model_versions import _write_eval_task_to_gsheet
    logger.info("write_evaluate_task received: %s", body.model_dump_json())

    # 如果需要推理服务，先做前置校验，避免无效记录入库
    mv = None
    reuse_ip: str | None = None
    if body.framework_id and body.model_version_id:
        if not body.ais_project_id:
            raise HTTPException(status_code=400, detail="启动推理服务需要提供 ais_project_id")
        mv_repo = ModelVersionRepository(session)
        mv = await mv_repo.get_by_id(body.model_version_id)
        if not mv:
            raise HTTPException(status_code=404, detail=f"模型版本不存在: {body.model_version_id}")
        if mv.inference_status in (INFERENCE_WAITING, INFERENCE_RUNNING):
            if mv.model_ip:
                reuse_ip = mv.model_ip

    # Grader 自部署模型前置校验
    grader_mv = None
    grader_reuse_ip: str | None = None
    if body.grader_enabled and body.grader_model_version_id and body.framework_id:
        mv_repo = ModelVersionRepository(session)
        grader_mv = await mv_repo.get_by_id(body.grader_model_version_id)
        if not grader_mv:
            raise HTTPException(status_code=404, detail=f"Grader 模型版本不存在: {body.grader_model_version_id}")
        if grader_mv.inference_status in (INFERENCE_WAITING, INFERENCE_RUNNING) and grader_mv.model_ip:
            grader_reuse_ip = grader_mv.model_ip

    task_list_str = json.dumps(body.task_list, ensure_ascii=False)
    alias = f"{body.model_name}_{int(time.time())}"
    model_config_json = body.model_config_params.model_dump_json(exclude_none=True) if body.model_config_params else None

    # 从 eval_category 查 task_type 和 requires_aenv
    task_type = ""
    requires_aenv = 0
    if body.task_list:
        cat_stmt = select(EvalCategory).where(
            EvalCategory.task_name.in_(body.task_list),
        )
        cat_result = await session.execute(cat_stmt)
        cats = cat_result.scalars().all()
        for cat in cats:
            if cat.task_type:
                task_type = cat.task_type
            if cat.requires_aenv:
                requires_aenv = 1

    # 自动推断 model_type
    model_type = body.model_type
    if not model_type:
        mn = (body.model_name or "").lower()
        if any(k in mn for k in ("gpt", "openai", "o1", "o3", "o4")):
            model_type = "OpenaiSPGPT"
        elif "qwen" in mn:
            model_type = "Qwen3SPGPT"
        elif "deepseek" in mn:
            model_type = "DeepseekSPGPT"
        elif "gemini" in mn:
            model_type = "GeminiSPGPT"
        elif "claude" in mn:
            model_type = "ClaudeSPGPT"
        else:
            model_type = "CompassSPGPT"

    # 写入 DB
    record = EvaluateTask(
        model_name=body.model_name,
        model_path=body.model_path or "",
        task_list=task_list_str,
        sheet_name=body.sheet_name,
        model_type=model_type,
        priority=body.priority,
        task_status=TaskStatus.WAITING.value,
        name=body.name or "",
        remark=body.remark or "",
        creator=(body.creator or "").split("@")[0],
        framework_id=body.framework_id or 0,
        model_version_id=body.model_version_id or 0,
        model_repo_id=body.model_repo_id or 0,
        alias=alias,
        model_config_json=model_config_json,
        completed_at=EVALUATE_TASK_COMPLETED_AT_PENDING,
        grader_enabled=bool(body.grader_enabled) if body.grader_enabled is not None else False,
        grader_model=body.grader_model or "",
        grader_endpoint=body.grader_endpoint or "",
        grader_prompt_id=body.grader_prompt_id or 0,
        grader_model_version_id=body.grader_model_version_id or 0,
        grader_dataset_repo_id=body.grader_dataset_repo_id or 0,
        grader_dataset_version_id=body.grader_dataset_version_id or 0,
        task_type=task_type,
        requires_aenv=requires_aenv,
        gpu_count=body.gpu_count,
    )

    if reuse_ip:
        ip = reuse_ip
        if not ip.startswith(("http://", "https://")):
            ip = "http://" + ip
        record.model_path = ip + "/v1/chat/completions"

    session.add(record)
    await session.commit()
    await session.refresh(record)

    if reuse_ip:
        logger.info("Model version %d inference already running, reusing IP for task %d", body.model_version_id, record.id)
    elif body.framework_id and body.model_version_id:
        inference_error: str | None = None
        try:
            await launch_inference(
                session=session,
                framework_id=body.framework_id,
                model_version_id=body.model_version_id,
                ais_project_id=body.ais_project_id,
                shm=body.shm,
                reasoning_parser=_infer_reasoning_parser(body.model_config_params, body.model_type),
                gpu_count=body.gpu_count,
            )
        except Exception as e:
            inference_error = str(e)
            logger.error("Failed to launch inference for task %d: %s", record.id, e)

        if inference_error:
            return WriteEvaluateTaskResponse(
                code=0,
                message="success",
                data={"id": record.id, "inference_error": inference_error},
            )

    # Grader 自部署模型推理
    grader_inference_error: str | None = None
    if grader_reuse_ip:
        record.grader_endpoint = f"http://{grader_reuse_ip}" if not grader_reuse_ip.startswith("http") else grader_reuse_ip
        session.add(record)
        await session.commit()
        logger.info("Grader model version %d inference already running, reusing IP for task %d", body.grader_model_version_id, record.id)
    elif body.grader_enabled and body.grader_model_version_id and body.framework_id:
        try:
            await launch_inference(
                session=session,
                framework_id=body.framework_id,
                model_version_id=body.grader_model_version_id,
                ais_project_id=body.ais_project_id,
                shm=body.shm,
            )
            logger.info("Launched grader inference for model_version=%d task=%d", body.grader_model_version_id, record.id)
        except Exception as e:
            grader_inference_error = str(e)
            logger.error("Failed to launch grader inference for task %d: %s", record.id, e)

    # 非 aenv 的 agent 任务写 Google Sheet，由算法侧调度执行
    _AGENT_DEFAULT_BS = {
        "bfcl": 8, "taubench": 8, "shoppingbench": 32, "memory": 32,
        "bfcwebsearch": 10, "acebench": 32,
        "browsecomp_en_50": 4, "browsecomp_zh_50": 4, "hle_50": 4,
    }
    if task_type == "agent" and not requires_aenv:
        try:
            agent_model_path = record.model_path
            if not agent_model_path and body.model_version_id:
                mv_repo = ModelVersionRepository(session)
                mv = await mv_repo.get_by_id(body.model_version_id)
                if mv and mv.model_ip:
                    ip = mv.model_ip
                    if not ip.startswith(("http://", "https://")):
                        ip = f"http://{ip}"
                    agent_model_path = f"{ip}/v1/chat/completions"

            if not agent_model_path:
                logger.info("Agent task %d: model_path not ready, deferring Sheet write to IP callback", record.id)
            else:
                import time as _time
                model_name_parts = [f"model={record.model_name}", f"alias={record.model_name}_{int(_time.time())}"]
                if body.model_config_params:
                    cfg = body.model_config_params.model_dump(exclude_none=True)
                    for k, v in cfg.items():
                        model_name_parts.append(f"{k}={v}")
                default_bs = max((_AGENT_DEFAULT_BS.get(t, 16) for t in body.task_list), default=16)
                if not any(p.startswith("self_bs=") for p in model_name_parts):
                    model_name_parts.append(f"self_bs={default_bs}")
                agent_model_name = ",".join(model_name_parts)

                write_gsheet(
                    "agent_eval",
                    [SHEET_HEADERS],
                    [[
                        record.id,
                        agent_model_name,
                        agent_model_path,
                        ",".join(body.task_list),
                        "agent_eval",
                        "CompassAgentEval",
                        record.priority,
                        "Todo",
                        record.remark,
                        record.model_version_id,
                    ]],
                )
            logger.info("Agent task %d written to Google Sheet agent_eval", record.id)
        except Exception as e:
            logger.exception("Failed to write agent task %d to Google Sheet", record.id)

    resp_data: dict = {"id": record.id}
    if grader_inference_error:
        resp_data["grader_inference_error"] = grader_inference_error

    return WriteEvaluateTaskResponse(
        code=0,
        message="success",
        data=resp_data,
    )


@no_auth_evaluations_router.get(
    "/list/tasks",
    response_model=ListEvaluateTasksResponse,
    summary="列出评测任务",
    description="从 DB 读取评测任务记录，按创建时间倒序，支持按 sheet_name、model_name 过滤和分页。"
    "不传 sheet_name、空字符串或 sheet_name=all 表示全部类型；否则与写入任务时一致，例如 generative、agent_eval。",
)
async def list_evaluate_tasks(
    sheet_name: Optional[str] = None,
    page: int = 1,
    page_size: int = 20,
    model_name: Optional[str] = None,
    task_status: Optional[str] = None,
    priority: Optional[str] = None,
    creator: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
) -> ListEvaluateTasksResponse:
    logger.info("list_evaluate_tasks received: sheet_name=%s page=%s page_size=%s", sheet_name, page, page_size)
    from sqlalchemy import func
    conditions: list = []
    if sheet_name is not None and (sn := sheet_name.strip()).lower() not in ("", "all"):
        conditions.append(EvaluateTask.sheet_name == sn)
    if model_name:
        conditions.append(EvaluateTask.model_name.ilike(f"%{model_name}%"))
    if task_status:
        conditions.append(EvaluateTask.task_status == task_status)
    if priority:
        conditions.append(EvaluateTask.priority == priority)
    if creator:
        conditions.append(EvaluateTask.creator == creator)

    count_base = select(func.count()).select_from(EvaluateTask)
    count_stmt = count_base.where(*conditions) if conditions else count_base
    count_result = await session.execute(count_stmt)
    total = count_result.scalar_one()

    stmt = select(EvaluateTask).order_by(EvaluateTask.created_at.desc())
    if conditions:
        stmt = stmt.where(*conditions)
    stmt = stmt.offset((page - 1) * page_size).limit(page_size)
    rows_result = await session.execute(stmt)
    records = rows_result.scalars().all()

    from app.schemas.evaluate import ModelConfig as ModelConfigSchema

    # 批量查询 grader 数据集名称
    from app.infra.db.models.dataset_repo import DatasetRepo
    grader_repo_ids = {r.grader_dataset_repo_id for r in records if getattr(r, "grader_dataset_repo_id", 0)}
    grader_repo_names: dict[int, str] = {}
    if grader_repo_ids:
        ds_stmt = select(DatasetRepo).where(DatasetRepo.id.in_(grader_repo_ids))
        ds_result = await session.execute(ds_stmt)
        for dr in ds_result.scalars().all():
            grader_repo_names[dr.id] = f"{dr.namespace}/{dr.repo_name}"

    # 批量查询 inference_status
    from app.infra.db.models.model_version import ModelVersion
    mv_ids = {r.model_version_id for r in records if r.model_version_id}
    mv_status_map: dict[int, int] = {}
    if mv_ids:
        mv_stmt = select(ModelVersion.id, ModelVersion.inference_status).where(ModelVersion.id.in_(mv_ids))
        mv_result = await session.execute(mv_stmt)
        for mv_id, status in mv_result.all():
            mv_status_map[mv_id] = status

    items = [
        EvaluateTaskItem(
            id=r.id,
            model_name=r.model_name,
            model_path=r.model_path,
            task_list=r.task_list,
            sheet_name=r.sheet_name,
            model_type=r.model_type,
            priority=r.priority,
            task_status=r.task_status,
            remark=r.remark,
            name=r.name or None,
            creator=r.creator or None,
            created_at=r.created_at,
            completed_at=_completed_at_for_api(r.completed_at),
            model_repo_id=r.model_repo_id or None,
            model_version_id=r.model_version_id or None,
            framework_id=r.framework_id or None,
            alias=r.alias or None,
            model_config_params=ModelConfigSchema.model_validate_json(r.model_config_json) if r.model_config_json else None,
            grader_enabled=getattr(r, "grader_enabled", None),
            grader_dataset_display=grader_repo_names.get(getattr(r, "grader_dataset_repo_id", 0)) or None,
            inference_status=mv_status_map.get(r.model_version_id) if r.model_version_id else None,
            gpu_count=getattr(r, "gpu_count", None),
        )
        for r in records
    ]
    return ListEvaluateTasksResponse(code=0, message="success", data=items, total=total, page=page, page_size=page_size)


@no_auth_evaluations_router.get(
    "/task/{task_id}",
    response_model=GetEvaluateTaskDetailResponse,
    summary="查询单个评测任务详情",
    description="根据任务 ID 返回完整任务信息，包括提报参数、状态和模型配置。",
)
async def get_evaluate_task_detail(
    task_id: int,
    session: AsyncSession = Depends(get_session),
) -> GetEvaluateTaskDetailResponse:
    logger.info("get_evaluate_task_detail received: task_id=%s", task_id)
    stmt = select(EvaluateTask).where(EvaluateTask.id == task_id)
    db_result = await session.execute(stmt)
    record = db_result.scalars().first()
    if record is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    model_ip: str | None = None
    ais_project_id: str | None = None
    ais_inference_exp_run_id: str | None = None
    inference_status: int | None = None
    if record.model_version_id:
        mv_repo = ModelVersionRepository(session)
        mv = await mv_repo.get_by_id(record.model_version_id)
        if mv:
            model_ip = mv.model_ip or None
            ais_project_id = mv.ais_project_id or None
            ais_inference_exp_run_id = mv.ais_inference_exp_run_id or None
            inference_status = mv.inference_status

    # 查 grader 的 AIS 信息：优先通过 grader_model_version_id，否则通过 grader_endpoint 匹配 model_ip
    grader_ais_project_id: str | None = None
    grader_ais_inference_exp_run_id: str | None = None
    grader_mvid = getattr(record, "grader_model_version_id", 0) or 0
    grader_ep = getattr(record, "grader_endpoint", "") or ""
    if grader_mvid:
        mv_repo = ModelVersionRepository(session)
        grader_mv = await mv_repo.get_by_id(grader_mvid)
        if grader_mv:
            grader_ais_project_id = grader_mv.ais_project_id or None
            grader_ais_inference_exp_run_id = grader_mv.ais_inference_exp_run_id or None
            # 如果 grader_endpoint 还没填充，从 model_version 获取
            if not grader_ep and grader_mv.model_ip:
                grader_ep = f"http://{grader_mv.model_ip}"
    elif grader_ep:
        from app.infra.db.models.model_version import ModelVersion
        grader_ip = grader_ep.replace("http://", "").replace("https://", "").rstrip("/")
        grader_mv_stmt = select(ModelVersion).where(ModelVersion.model_ip == grader_ip).limit(1)
        grader_mv_result = await session.execute(grader_mv_stmt)
        grader_mv = grader_mv_result.scalars().first()
        if grader_mv:
            grader_ais_project_id = grader_mv.ais_project_id or None
            grader_ais_inference_exp_run_id = grader_mv.ais_inference_exp_run_id or None

    # 查 grader prompt 内容
    grader_prompt_name: str | None = None
    grader_prompt_system: str | None = None
    grader_prompt_user: str | None = None
    grader_pid = getattr(record, "grader_prompt_id", 0) or 0
    if grader_pid:
        from app.infra.db.models.dq_prompt_version import DqPromptVersion
        prompt_stmt = select(DqPromptVersion).where(DqPromptVersion.id == grader_pid)
        prompt_result = await session.execute(prompt_stmt)
        prompt_record = prompt_result.scalars().first()
        if prompt_record:
            grader_prompt_name = prompt_record.name or None
            grader_prompt_system = prompt_record.system_prompt or None
            grader_prompt_user = prompt_record.user_prompt or None

    return GetEvaluateTaskDetailResponse(
        code=0,
        message="success",
        data=evaluate_task_record_to_item(
            record,
            model_ip=model_ip,
            ais_project_id=ais_project_id,
            ais_inference_exp_run_id=ais_inference_exp_run_id,
            grader_ais_project_id=grader_ais_project_id,
            grader_ais_inference_exp_run_id=grader_ais_inference_exp_run_id,
            grader_prompt_name=grader_prompt_name,
            grader_prompt_system=grader_prompt_system,
            grader_prompt_user=grader_prompt_user,
            inference_status=inference_status,
        ),
    )


def write_gsheet(sheet_name, headers, data):
    spreadsheet = _get_spreadsheet()
    sheets = {ws.title: ws for ws in spreadsheet.worksheets()}

    if sheet_name in sheets:
        sheets[sheet_name].append_rows(data, table_range="A1")
    else:
        cols = len(headers[0]) + 5 if headers else 50
        sheet = spreadsheet.add_worksheet(title=sheet_name, rows=50, cols=cols)
        sheet.update(headers + data)


_CALLBACK_STATUS_MAP: dict[str, TaskStatus] = {
    "Todo":   TaskStatus.WAITING,
    "Doing":  TaskStatus.RUNNING,
    "Done":   TaskStatus.COMPLETED,
    # 与 TaskCallbackRequest 文档及 agent_eval 等流水线常见回传一致
    "success": TaskStatus.COMPLETED,
    "Success": TaskStatus.COMPLETED,
    "Error":  TaskStatus.FAILED,
    "fail":   TaskStatus.FAILED,
    "failed": TaskStatus.FAILED,
    "Cancel": TaskStatus.STOPPED,
}


@no_auth_evaluations_router.post(
    "/task/callback",
    response_model=TaskCallbackResponse,
    summary="任务回调",
    description="评测任务执行完毕后，由执行方回调本接口，写入任务状态与评测结果。",
)
async def task_callback(
    body: TaskCallbackRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> TaskCallbackResponse:
    logger.info("task_callback received: %s", body.model_dump_json())
    db_status = _CALLBACK_STATUS_MAP.get(body.task_status) or body.task_status
    result_str = json.dumps([r.model_dump() for r in body.result], ensure_ascii=False) if body.result else "[]"

    stmt = select(EvaluateTask).where(EvaluateTask.id == body.task_id)
    db_result = await session.execute(stmt)
    record = db_result.scalars().first()

    if record is None:
        logger.error("task_callback: no record found for task_id=%s, skipping update", body.task_id)
        return TaskCallbackResponse(
            code=0,
            message="success",
            data={"task_id": body.task_id, "task_status": db_status},
        )

    logger.info("task_callback: updating record id=%s", record.id)
    record.task_status = (
        db_status.value if isinstance(db_status, TaskStatus) else str(db_status)
    )
    record.task_result = result_str
    record.task_detail_s3_url = json.dumps(body.task_detail_s3_url, ensure_ascii=False) if body.task_detail_s3_url else None
    if body.error_message:
        record.error_message = body.error_message[:4000]
    if db_status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
        record.completed_at = datetime.now()
    session.add(record)
    await session.commit()
    logger.info("task_callback: record id=%s updated successfully", record.id)

    # 检查是否需要关闭推理服务
    if db_status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.STOPPED):
        try:
            from app.services.inference_service import maybe_stop_inference_if_idle
            await maybe_stop_inference_if_idle(session, record.model_version_id)
        except Exception:
            logger.exception("Failed to stop idle inference for model_version_id=%d", record.model_version_id)

    return TaskCallbackResponse(
        code=0,
        message="success",
        data={"task_id": body.task_id, "task_status": db_status},
    )


@no_auth_evaluations_router.post(
    "/task/{task_id}/grader-batch",
    summary="回写 grader batch 状态",
    description="eval 服务创建 gateway batch 后回写 batch_id，用于重启后续传。",
)
async def update_grader_batch(
    task_id: int,
    body: dict = Body(...),
    session: AsyncSession = Depends(get_session),
):
    stmt = select(EvaluateTask).where(EvaluateTask.id == task_id)
    db_result = await session.execute(stmt)
    record = db_result.scalars().first()
    if record is None:
        return {"code": 1, "message": f"task {task_id} not found"}
    if "grader_batch_id" in body:
        record.grader_batch_id = body["grader_batch_id"] or ""
    if "grader_input_file_id" in body:
        record.grader_input_file_id = body["grader_input_file_id"] or ""
    session.add(record)
    await session.commit()
    logger.info("update_grader_batch: task_id=%s batch_id=%s", task_id, body.get("grader_batch_id"))
    return {"code": 0, "message": "success"}


@no_auth_evaluations_router.post(
    "/task/claim",
    response_model=ClaimTaskResponse,
    summary="领取评测任务",
    description="原子抢占一个 Waiting 状态的评测任务。多 worker 并发调用时，同一任务只会被一个 worker 领取。无可用任务时返回 claimed=false。",
)
async def claim_task(
    session: AsyncSession = Depends(get_session),
) -> ClaimTaskResponse:
    from sqlalchemy import text as sa_text
    from app.infra.db.models.model_version import ModelVersion

    # 1. 找一个 Waiting 任务
    # 排除不需要 aenv 的 agent 任务（由算法通过 Google Sheet 调度）
    # 放行 requires_aenv=1 的 agent 任务（由 eval 服务提交到 aenv）
    from sqlalchemy import or_
    stmt = (
        select(EvaluateTask)
        .where(
            EvaluateTask.task_status == "Waiting",
            or_(EvaluateTask.task_type != "agent", EvaluateTask.requires_aenv == 1),
        )
        .order_by(
            sa_text("FIELD(priority, 'High', 'Medium', 'Low')"),
            EvaluateTask.created_at.asc(),
        )
        .limit(1)
    )
    result = await session.execute(stmt)
    task = result.scalars().first()

    if task is None:
        return ClaimTaskResponse(code=0, message="success", data=ClaimTaskData(claimed=False))

    # 2. CAS 抢占：只更新仍为 Waiting 的
    cas_stmt = sa_text(
        "UPDATE compass_evaluate_tasks SET task_status = 'Running', updated_at = NOW() "
        "WHERE id = :task_id AND task_status = 'Waiting'"
    )
    cas_result = await session.execute(cas_stmt, {"task_id": task.id})
    await session.commit()

    if cas_result.rowcount == 0:
        return ClaimTaskResponse(code=0, message="success", data=ClaimTaskData(claimed=False))

    # 3. 获取 model_ip
    model_ip = ""
    if task.model_version_id:
        mv_stmt = select(ModelVersion).where(ModelVersion.id == task.model_version_id)
        mv_result = await session.execute(mv_stmt)
        mv = mv_result.scalars().first()
        if mv:
            model_ip = mv.model_ip or ""

    # 4. 解析字段
    task_list = []
    try:
        task_list = json.loads(task.task_list) if task.task_list else []
    except (json.JSONDecodeError, TypeError):
        pass

    model_config = None
    if task.model_config_json:
        try:
            model_config = json.loads(task.model_config_json)
        except (json.JSONDecodeError, TypeError):
            pass

    # 5. 如果是自部署 grader，从 model_version 获取 endpoint
    grader_endpoint = task.grader_endpoint or ""
    grader_mvid = getattr(task, "grader_model_version_id", 0) or 0
    if grader_mvid and not grader_endpoint:
        grader_mv_stmt = select(ModelVersion).where(ModelVersion.id == grader_mvid)
        grader_mv_result = await session.execute(grader_mv_stmt)
        grader_mv = grader_mv_result.scalars().first()
        if grader_mv and grader_mv.model_ip:
            grader_endpoint = f"http://{grader_mv.model_ip}"
            # 持久化 grader_endpoint，下次不再查
            task.grader_endpoint = grader_endpoint
            session.add(task)
            await session.commit()

    # 6. 查 agent_config
    agent_config = {}
    if task.task_type == "agent" and task.requires_aenv and task_list:
        cat_stmt = select(EvalCategory).where(EvalCategory.task_name.in_(task_list))
        cat_result = await session.execute(cat_stmt)
        for cat in cat_result.scalars().all():
            if cat.agent_config:
                try:
                    agent_config = json.loads(cat.agent_config)
                    break
                except (json.JSONDecodeError, TypeError):
                    pass

    # 7. 查动态注册 task 的 YAML + custom_code
    task_yamls = None
    if task_list:
        yaml_stmt = select(EvalCategory.task_name, EvalCategory.task_yaml, EvalCategory.custom_code).where(
            EvalCategory.task_name.in_(task_list),
            EvalCategory.task_yaml.isnot(None),
            EvalCategory.task_yaml != "",
        )
        yaml_rows = (await session.execute(yaml_stmt)).all()
        if yaml_rows:
            task_yamls = {
                row.task_name: {"yaml": row.task_yaml, "custom_code": row.custom_code or None}
                for row in yaml_rows
            }

    logger.info("claim_task: claimed task_id=%s model=%s task_yamls=%s", task.id, task.model_name, list(task_yamls.keys()) if task_yamls else None)

    return ClaimTaskResponse(
        code=0,
        message="success",
        data=ClaimTaskData(
            claimed=True,
            task_id=task.id,
            model_name=task.model_name,
            model_ip=model_ip,
            task_list=task_list,
            model_type=task.model_type,
            priority=task.priority,
            model_config_json=model_config,
            alias=task.alias,
            grader_enabled=task.grader_enabled,
            grader_model=task.grader_model,
            grader_endpoint=grader_endpoint,
            grader_prompt_id=task.grader_prompt_id,
            grader_batch_id=task.grader_batch_id or None,
            grader_input_file_id=task.grader_input_file_id or None,
            grader_dataset_repo_id=task.grader_dataset_repo_id or None,
            grader_dataset_version_id=task.grader_dataset_version_id or None,
            task_type=task.task_type or None,
            requires_aenv=bool(task.requires_aenv),
            model_version_id=task.model_version_id or None,
            agent_config=agent_config or None,
            task_yamls=task_yamls,
        ),
    )


@no_auth_evaluations_router.post(
    "/task/{task_id}/heartbeat",
    response_model=HeartbeatResponse,
    summary="心跳续期",
    description="为 Running 状态的任务刷新 updated_at，防止被超时清理。",
)
async def task_heartbeat(
    task_id: int,
    session: AsyncSession = Depends(get_session),
) -> HeartbeatResponse:
    from sqlalchemy import text as sa_text
    stmt = sa_text(
        "UPDATE compass_evaluate_tasks SET updated_at = NOW() "
        "WHERE id = :task_id AND task_status = 'Running'"
    )
    result = await session.execute(stmt, {"task_id": task_id})
    await session.commit()

    return HeartbeatResponse(
        code=0,
        message="success",
        data=HeartbeatData(task_id=task_id, updated=result.rowcount > 0),
    )


@no_auth_evaluations_router.get(
    "/tasks/agent/running",
    summary="查询 Running 状态的 agent 任务",
    description="供 eval 服务轮询 aenv 任务状态，返回所有 Running 且 task_type=agent 的任务。",
)
async def list_running_agent_tasks(
    session: AsyncSession = Depends(get_session),
):
    stmt = (
        select(EvaluateTask)
        .where(
            EvaluateTask.task_type == "agent",
            EvaluateTask.task_status == "Running",
            EvaluateTask.aenv_instance_id != "",
        )
    )
    result = await session.execute(stmt)
    tasks = result.scalars().all()

    # 批量查 agent_config
    all_task_names = set()
    for t in tasks:
        tl = json.loads(t.task_list) if t.task_list else []
        all_task_names.update(tl)
    agent_config_map = {}
    if all_task_names:
        cat_stmt = select(EvalCategory).where(EvalCategory.task_name.in_(all_task_names))
        cat_result = await session.execute(cat_stmt)
        for cat in cat_result.scalars().all():
            if cat.agent_config:
                try:
                    agent_config_map[cat.task_name] = json.loads(cat.agent_config)
                except (json.JSONDecodeError, TypeError):
                    pass

    data = []
    for t in tasks:
        tl = json.loads(t.task_list) if t.task_list else []
        ac = {}
        for tn in tl:
            if tn in agent_config_map:
                ac = agent_config_map[tn]
                break
        data.append({
            "task_id": t.id,
            "model_name": t.model_name,
            "task_list": tl,
            "aenv_instance_id": t.aenv_instance_id,
            "agent_config": ac,
        })

    return {"code": 0, "message": "success", "data": data}


@no_auth_evaluations_router.post(
    "/task/{task_id}/aenv-instance",
    summary="回写 aenv 实例 ID",
    description="eval 服务提交 agent 任务到 aenv 后，回写 instance_id 用于后续轮询。",
)
async def update_aenv_instance(
    task_id: int,
    body: dict = Body(...),
    session: AsyncSession = Depends(get_session),
):
    from sqlalchemy import text as sa_text
    instance_id = body.get("aenv_instance_id", "")
    stmt = sa_text(
        "UPDATE compass_evaluate_tasks SET aenv_instance_id = :iid, updated_at = NOW() "
        "WHERE id = :tid"
    )
    await session.execute(stmt, {"iid": instance_id, "tid": task_id})
    await session.commit()
    return {"code": 0, "message": "success"}


@no_auth_evaluations_router.get(
    "/task/{task_id}/result",
    response_model=GetTaskResultResponse,
    summary="查询任务评测结果",
    description="根据任务 ID 查询评测结果，原样返回嵌套结构 low_cate_1_list -> low_cate_2_list。",
)
async def get_task_result(
    task_id: int,
    session: AsyncSession = Depends(get_session),
) -> GetTaskResultResponse:
    logger.info("get_task_result received: task_id=%s", task_id)
    stmt = select(EvaluateTask).where(EvaluateTask.id == task_id)
    db_result = await session.execute(stmt)
    record = db_result.scalars().first()
    if record is None:
        raise HTTPException(status_code=404, detail="Task not found")

    result_list: list[dict] = []
    if record.task_result:
        try:
            result_list = json.loads(record.task_result)
        except Exception:
            logger.exception("Failed to parse task_result for task_id=%s", task_id)

    return GetTaskResultResponse(
        code=0,
        message="success",
        data={
            "id": str(record.id),
            "task_status": record.task_status,
            "result": result_list,
        },
    )


EVAL_DETAIL_BUCKET = "eval_task_detail"


@no_auth_evaluations_router.get(
    "/task/{task_id}/files",
    response_model=ListTaskFilesResponse,
    summary="列出任务详情文件",
    description="列出指定 task_id 在 S3 eval_task_detail bucket 下所有文件，key 结构为 {task_id}/{model_name}/{filename}。",
)
async def list_task_files(task_id: str) -> ListTaskFilesResponse:
    logger.info("list_task_files received: task_id=%s", task_id)
    import asyncio
    s3 = get_s3_client()
    prefix = f"{task_id}/"

    def _list():
        paginator = s3.get_paginator("list_objects_v2")
        items: list[TaskFileItem] = []
        for page in paginator.paginate(Bucket=EVAL_DETAIL_BUCKET, Prefix=prefix):
            for obj in page.get("Contents") or []:
                key: str = obj["Key"]
                # key 格式: {task_id}/{model_name}/{filename}
                rest = key[len(prefix):]   # model_name/filename
                if not rest or "/" not in rest:
                    continue
                model_name, filename = rest.split("/", 1)
                if not filename:
                    continue
                items.append(TaskFileItem(
                    filename=filename,
                    model_name=model_name,
                    s3_path=f"s3://{EVAL_DETAIL_BUCKET}/{key}",
                    size_bytes=obj.get("Size", 0),
                ))
        return items

    items = await asyncio.to_thread(_list)
    return ListTaskFilesResponse(code=0, message="success", data=items)


@no_auth_evaluations_router.get(
    "/task/{task_id}/files/{model_name}/{filename:path}/content",
    summary="预览任务详情文件内容",
    description="从 S3 读取文件内容并返回（用于前端 Preview），key 为 {task_id}/{model_name}/{filename}。",
)
async def get_task_file_content(task_id: str, model_name: str, filename: str) -> Response:
    logger.info("get_task_file_content received: task_id=%s model_name=%s filename=%s", task_id, model_name, filename)
    import asyncio
    s3 = get_s3_client()
    key = f"{task_id}/{model_name}/{filename}"

    def _get():
        resp = s3.get_object(Bucket=EVAL_DETAIL_BUCKET, Key=key)
        return resp["Body"].read()

    try:
        data = await asyncio.to_thread(_get)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
    return Response(content=data, media_type="text/plain; charset=utf-8")


@no_auth_evaluations_router.get(
    "/task/{task_id}/files/{model_name}/{filename:path}/download",
    summary="下载任务详情文件",
    description="从 S3 读取文件并以附件形式返回（触发浏览器下载），key 为 {task_id}/{model_name}/{filename}。",
)
async def download_task_file(task_id: str, model_name: str, filename: str) -> StreamingResponse:
    logger.info("download_task_file received: task_id=%s model_name=%s filename=%s", task_id, model_name, filename)
    import asyncio
    s3 = get_s3_client()
    key = f"{task_id}/{model_name}/{filename}"

    def _get():
        resp = s3.get_object(Bucket=EVAL_DETAIL_BUCKET, Key=key)
        return resp["Body"].read()

    try:
        data = await asyncio.to_thread(_get)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
    return StreamingResponse(
        iter([data]),
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@no_auth_evaluations_router.delete(
    "/task/{task_id}",
    summary="删除评测任务",
    description="删除指定评测任务记录。",
)
async def delete_evaluate_task(
    task_id: int,
    session: AsyncSession = Depends(get_session),
):
    logger.info("delete_evaluate_task received: task_id=%s", task_id)
    stmt = select(EvaluateTask).where(EvaluateTask.id == task_id)
    result = await session.execute(stmt)
    record = result.scalars().first()
    if record is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    await session.delete(record)
    await session.commit()
    return {"code": 0, "message": "success", "data": {"id": task_id}}


@no_auth_evaluations_router.post(
    "/task/{task_id}/rerun",
    response_model=WriteEvaluateTaskResponse,
    summary="重跑评测任务",
    description="对 Failed 状态的任务重新生成 alias（时间戳），重置状态为 Todo，触发重跑。",
)
async def rerun_evaluate_task(
    task_id: int,
    session: AsyncSession = Depends(get_session),
) -> WriteEvaluateTaskResponse:
    import time
    logger.info("rerun_evaluate_task received: task_id=%s", task_id)
    stmt = select(EvaluateTask).where(EvaluateTask.id == task_id)
    result = await session.execute(stmt)
    record = result.scalars().first()
    if record is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    record.alias = f"{record.model_name}_{int(time.time())}"
    record.task_status = "Running"
    record.completed_at = EVALUATE_TASK_COMPLETED_AT_PENDING
    session.add(record)
    await session.commit()
    logger.info("Rerun task id=%d, new alias=%s", task_id, record.alias)
    return WriteEvaluateTaskResponse(code=0, message="success", data={"id": record.id, "alias": record.alias})


_ALLOWED_STOP_ROLES = {UserRole.BE, UserRole.ADMIN}


@no_auth_evaluations_router.post(
    "/task/{task_id}/stop",
    summary="停止评测任务",
    description="将 Waiting/Running 状态的评测任务标记为 Stopped。创建者本人或 BE/admin 角色可操作。",
)
async def stop_evaluate_task(
    task_id: int,
    cookie: Annotated[str | None, Header(alias="Cookie")] = None,
    session: AsyncSession = Depends(get_session),
):
    if not cookie or not cookie.strip():
        raise HTTPException(status_code=401, detail="Missing Cookie header")
    email = await get_user_email_from_cookie(cookie.strip())
    if not email:
        raise HTTPException(status_code=401, detail="Failed to resolve user from Cookie")

    stmt = select(EvaluateTask).where(EvaluateTask.id == task_id)
    record = (await session.execute(stmt)).scalars().first()
    if record is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    if record.task_status not in (TaskStatus.WAITING.value, TaskStatus.RUNNING.value):
        raise HTTPException(status_code=400, detail=f"Task {task_id} is {record.task_status}, cannot stop")

    username = email.split("@")[0]
    is_creator = username == record.creator
    user_role = await UserService(session).get_user_role(email)
    if not is_creator and user_role not in _ALLOWED_STOP_ROLES:
        raise HTTPException(status_code=403, detail="Only task creator or BE/admin can stop")

    record.task_status = TaskStatus.STOPPED.value
    record.completed_at = datetime.now()
    session.add(record)
    await session.commit()
    logger.info("Stop task id=%d by user=%s", task_id, username)
    return {"code": 0, "message": "success", "data": {"id": task_id, "status": "Stopped"}}


@no_auth_evaluations_router.get(
    "/dataset-info",
    summary="根据 repo_id 和 version_id 返回数据集元信息",
    description="eval runner 用于解析 grader_dataset_repo_id/grader_dataset_version_id 到 namespace/repo_name/version_seq。",
)
async def get_dataset_info(
    repo_id: int,
    version_id: Optional[int] = None,
    session: AsyncSession = Depends(get_session),
):
    from app.infra.db.models.dataset_repo import DatasetRepo
    from app.infra.db.models.dataset_version_tb import DatasetVersionTb

    stmt = select(DatasetRepo).where(DatasetRepo.id == repo_id)
    result = await session.execute(stmt)
    repo = result.scalars().first()
    if repo is None:
        raise HTTPException(status_code=404, detail=f"Dataset repo {repo_id} not found")

    data = {
        "repo_id": repo.id,
        "namespace": repo.namespace,
        "repo_name": repo.repo_name,
    }

    if version_id:
        v_stmt = select(DatasetVersionTb).where(DatasetVersionTb.id == version_id)
        v_result = await session.execute(v_stmt)
        version = v_result.scalars().first()
        if version:
            data["version_id"] = version.id
            data["version_seq"] = version.version_seq

    return {"code": 0, "message": "success", "data": data}


@no_auth_evaluations_router.get(
    "/categories",
    response_model=ListEvalCategoriesResponse,
    summary="列出评测分类（三级树形结构）",
    description="从 compass_admin_eval_category 表查询分类数据（仅 status=0），返回 l1 -> l2 -> task_name 树形结构；每个任务含可选 sheet_list。",
)
async def list_eval_categories(
    session: AsyncSession = Depends(get_session),
) -> ListEvalCategoriesResponse:
    logger.info("list_eval_categories received")
    stmt = (
        select(EvalCategory)
        .where(EvalCategory.status == 0)
        .order_by(EvalCategory.l1, EvalCategory.l2, EvalCategory.task_name)
    )
    rows_result = await session.execute(stmt)
    records = rows_result.scalars().all()

    from collections import OrderedDict
    l1_map: OrderedDict[str, OrderedDict[str, list[tuple[str, str | None]]]] = OrderedDict()
    for r in records:
        l2_map = l1_map.setdefault(r.l1, OrderedDict())
        task_list = l2_map.setdefault(r.l2, [])
        task_list.append((r.task_name, r.sheet_list))

    tree = [
        EvalCategoryL1(
            l1=l1,
            children=[
                EvalCategoryL2(
                    l2=l2,
                    tasks=[
                        EvalCategoryTask(task_name=tn, sheet_list=sl) for tn, sl in tasks
                    ],
                )
                for l2, tasks in l2_map.items()
            ],
        )
        for l1, l2_map in l1_map.items()
    ]
    return ListEvalCategoriesResponse(code=0, message="success", data=tree)


@no_auth_evaluations_router.post(
    "/categories/sync",
    response_model=SyncCategoriesResponse,
    summary="同步评测分类（只增不减）",
    description="从 task.yaml 同步评测分类到 DB。已存在的 task_name 跳过，新增的插入。",
)
async def sync_eval_categories(
    body: SyncCategoriesRequest,
    session: AsyncSession = Depends(get_session),
) -> SyncCategoriesResponse:
    logger.info("sync_eval_categories received %d tasks", len(body.tasks))

    stmt = select(EvalCategory.task_name)
    result = await session.execute(stmt)
    existing = {row[0] for row in result.all()}

    inserted = 0
    for item in body.tasks:
        if item.task_name in existing:
            continue
        record = EvalCategory(
            l1=item.l1,
            l2=item.l2,
            task_name=item.task_name,
            task_type=item.task_type,
            requires_aenv=1 if item.requires_aenv else 0,
            agent_config=json.dumps(item.agent_config) if item.agent_config else None,
        )
        session.add(record)
        inserted += 1

    if inserted:
        await session.commit()

    logger.info("sync_eval_categories done: %d inserted, %d skipped", inserted, len(body.tasks) - inserted)
    return SyncCategoriesResponse(code=0, message="success", data={"inserted": inserted, "skipped": len(body.tasks) - inserted})


@no_auth_evaluations_router.get(
    "/task/{task_id}/logs",
    summary="查询任务日志",
    description="从 Carbon 日志平台拉取指定 task_id 的日志。",
)
async def get_task_logs(
    task_id: int,
    minutes: int = 60,
    session: AsyncSession = Depends(get_session),
):
    import httpx
    import time as _time

    stmt = select(EvaluateTask).where(EvaluateTask.id == task_id)
    db_result = await session.execute(stmt)
    record = db_result.scalars().first()
    if record is None:
        raise HTTPException(status_code=404, detail="Task not found")

    if record.created_at:
        start_ms = int(record.created_at.timestamp() * 1000)
    else:
        start_ms = int(_time.time() * 1000) - minutes * 60 * 1000

    if record.completed_at and str(record.completed_at) != "1970-01-01 00:00:00":
        end_ms = int(record.completed_at.timestamp() * 1000) + 300_000
    else:
        end_ms = int(_time.time() * 1000)

    payload = {
        "applications": [settings.carbon_application],
        "start_time": str(start_ms),
        "end_time": str(end_ms),
        "query": f'"[task_id:{task_id}]"',
    }

    logs = []
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            async with client.stream(
                "POST",
                settings.carbon_api_url,
                headers={
                    "Content-Type": "application/json",
                    "x-openapi-key": settings.carbon_api_key,
                },
                json=payload,
            ) as resp:
                buffer = ""
                event_type = ""
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        event_type = line[6:].strip()
                    elif line.startswith("data:"):
                        data_str = line[5:].strip()
                        if event_type == "message":
                            try:
                                entry = json.loads(data_str)
                                msg = entry.get("@message", "")
                                ts = entry.get("@timestamp", 0)
                                if msg:
                                    logs.append({"timestamp": ts, "message": msg})
                            except (json.JSONDecodeError, TypeError):
                                pass
                        event_type = ""
    except Exception:
        logger.exception("Failed to fetch logs from Carbon for task_id=%s", task_id)
        raise HTTPException(status_code=502, detail="Failed to fetch logs from log platform")

    logs.sort(key=lambda x: x["timestamp"])
    return {"code": 0, "message": "success", "data": logs}


@no_auth_evaluations_router.get(
    "/leaderboard",
    response_model=LeaderboardResponse,
    summary="评测排行榜",
    description="聚合所有已完成评测任务的分数，按模型×benchmark 展示。",
)
async def leaderboard(
    session: AsyncSession = Depends(get_session),
) -> LeaderboardResponse:
    cat_result = await session.execute(
        select(EvalCategory)
        .where(EvalCategory.status == 0)
        .order_by(EvalCategory.l1, EvalCategory.l2, EvalCategory.task_name)
    )
    categories = cat_result.scalars().all()
    category_map = {c.task_name: (c.l1, c.l2) for c in categories}

    stmt = (
        select(
            EvaluateTask.id,
            EvaluateTask.model_name,
            EvaluateTask.task_list,
            EvaluateTask.task_result,
            EvaluateTask.created_at,
            EvaluateTask.model_repo_id,
            EvaluateTask.model_version_id,
            EvaluateTask.creator,
        )
        .where(EvaluateTask.task_status == "Completed")
        .order_by(EvaluateTask.created_at.desc())
    )
    result = await session.execute(stmt)
    rows = result.all()

    model_scores: dict[str, dict[str, tuple[float, str]]] = {}
    model_ids: dict[str, tuple[int | None, int | None, str | None]] = {}

    for row in rows:
        model_name = row.model_name or "unknown"
        if model_name not in model_ids:
            model_ids[model_name] = (row.model_repo_id or None, row.model_version_id or None, row.creator or None)
        raw = row.task_result
        if not raw:
            continue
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
            all_scores = []
            for m in metrics_raw:
                for cate1 in m.get("low_cate_1_list") or []:
                    s = cate1.get("score")
                    if s is not None and isinstance(s, (int, float)) and s == s and 0 <= float(s) <= 1:
                        all_scores.append(float(s))
            if not all_scores:
                continue

            score = sum(all_scores) / len(all_scores)
            created = row.created_at.isoformat() if row.created_at else ""

            scores = model_scores.setdefault(model_name, {})
            if tn not in scores or created > scores[tn][1]:
                scores[tn] = (score, created)

    benchmarks = []
    for c in categories:
        benchmarks.append(LeaderboardBenchmark(l1=c.l1, l2=c.l2, task_name=c.task_name))
    benchmarks.sort(key=lambda b: (b.l1, b.l2, b.task_name))

    models = []
    for mn, scores in sorted(model_scores.items()):
        repo_id, version_id, _ = model_ids.get(mn, (None, None, None))
        models.append(LeaderboardModelEntry(
            model_name=mn,
            model_repo_id=repo_id,
            model_version_id=version_id,
            scores={tn: round(s * 100, 2) for tn, (s, _) in scores.items()},
        ))

    champion_scores: dict[str, dict[str, float]] = {}
    for row in rows:
        mn = row.model_name or "unknown"
        raw = row.task_result
        if not raw:
            continue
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
            w_scores = []
            for m in metrics_raw:
                for cate1 in m.get("low_cate_1_list") or []:
                    s = cate1.get("score")
                    if s is not None and isinstance(s, (int, float)) and s == s and 0 <= float(s) <= 1:
                        w_scores.append(float(s))
            if w_scores:
                champion_scores.setdefault(mn, {})[tn] = round(sum(w_scores) / len(w_scores) * 100, 2)

    from app.schemas.evaluate import LeaderboardChampion
    from app.infra.db.models.model_version import ModelVersion
    # 批量查 base_model_version_id，判断是否为 base 模型
    all_mv_ids = [vid for _, vid, _ in model_ids.values() if vid]
    base_mv_set: set[int] = set()
    if all_mv_ids:
        mv_stmt = select(ModelVersion.id, ModelVersion.base_model_version_id).where(ModelVersion.id.in_(all_mv_ids))
        mv_result = await session.execute(mv_stmt)
        for mv_row in mv_result.all():
            if not mv_row.base_model_version_id:
                base_mv_set.add(mv_row.id)

    champion = None
    if champion_scores:
        best_mn, best_avg = None, -1.0
        for mn, sc in champion_scores.items():
            _, mv_id, _ = model_ids.get(mn, (None, None, None))
            if mv_id and mv_id in base_mv_set:
                continue
            vals = list(sc.values())
            if vals:
                avg = sum(vals) / len(vals)
                if avg > best_avg:
                    best_avg = avg
                    best_mn = mn
        if best_mn:
            best_sc = champion_scores[best_mn]
            l1_scores: dict[str, list[float]] = {}
            for tn, s in best_sc.items():
                l1 = category_map.get(tn, ("Other",))[0]
                l1_scores.setdefault(l1, []).append(s)
            repo_id, version_id, owner = model_ids.get(best_mn, (None, None, None))
            if not owner and version_id:
                mv_owner_stmt = select(ModelVersion.creator).where(ModelVersion.id == version_id)
                mv_owner_result = await session.execute(mv_owner_stmt)
                mv_owner_row = mv_owner_result.scalar()
                if mv_owner_row:
                    owner = mv_owner_row
            champion = LeaderboardChampion(
                model_name=best_mn,
                model_repo_id=repo_id,
                model_version_id=version_id,
                owner=owner,
                avg_score=round(best_avg, 1),
                num_benchmarks=len(best_sc),
                week_label="All Time",
                l1_scores={l1: round(sum(v) / len(v), 1) for l1, v in l1_scores.items()},
            )

    return LeaderboardResponse(
        code=0,
        message="success",
        data=LeaderboardData(champion=champion, benchmarks=benchmarks, models=models),
    )


@no_auth_evaluations_router.get(
    "/leaderboard/trend",
    response_model=LeaderboardTrendResponse,
    summary="评测趋势数据",
    description="返回模型评测分数随时间的变化趋势。支持按 model_name 或 model_repo_id 过滤。",
)
async def leaderboard_trend(
    model_name: Optional[str] = None,
    model_repo_id: Optional[int] = None,
    days: int = 30,
    session: AsyncSession = Depends(get_session),
) -> LeaderboardTrendResponse:
    from datetime import timedelta as _td

    cat_result = await session.execute(
        select(EvalCategory).where(EvalCategory.status == 0)
    )
    category_map = {c.task_name: (c.l1, c.l2) for c in cat_result.scalars().all()}

    cutoff = datetime.now() - _td(days=days)
    stmt = (
        select(
            EvaluateTask.model_name,
            EvaluateTask.task_result,
            EvaluateTask.created_at,
        )
        .where(
            EvaluateTask.task_status == "Completed",
            EvaluateTask.created_at >= cutoff,
        )
        .order_by(EvaluateTask.created_at.asc())
    )
    if model_name:
        stmt = stmt.where(EvaluateTask.model_name == model_name)
    if model_repo_id:
        stmt = stmt.where(EvaluateTask.model_repo_id == model_repo_id)

    result = await session.execute(stmt)
    rows = result.all()

    points: list[TrendPoint] = []
    for row in rows:
        mn = row.model_name or "unknown"
        raw = row.task_result
        if not raw:
            continue
        try:
            entries = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(entries, list):
            continue

        all_scores: list[float] = []
        for entry in entries:
            tn = (entry.get("task_name") or "").strip()
            if not tn or tn not in category_map:
                continue
            for m in entry.get("task_result") or []:
                for cate1 in m.get("low_cate_1_list") or []:
                    s = cate1.get("score")
                    if s is not None and isinstance(s, (int, float)) and s == s:
                        all_scores.append(float(s))

        if all_scores:
            avg = round(sum(all_scores) / len(all_scores) * 100, 2)
            date_str = row.created_at.strftime("%Y-%m-%d") if row.created_at else ""
            points.append(TrendPoint(model_name=mn, date=date_str, score=avg))

    return LeaderboardTrendResponse(
        code=0, message="success",
        data=LeaderboardTrendData(points=points),
    )


@no_auth_evaluations_router.get(
    "/task/{task_id}/aenv-log",
    summary="读取 aenv 内的 run_task.log（运行中实时查看）",
)
async def get_aenv_log(
    task_id: int,
    lines: int = Query(default=200, ge=10, le=2000),
    session: AsyncSession = Depends(get_session),
):
    stmt = select(EvaluateTask).where(EvaluateTask.id == task_id)
    record = (await session.execute(stmt)).scalars().first()
    if record is None:
        raise HTTPException(status_code=404, detail="Task not found")

    instance_id = getattr(record, "aenv_instance_id", "") or ""
    if not instance_id:
        return {"code": 0, "message": "success", "data": {"log": "", "status": "no_aenv"}}

    task_type = getattr(record, "task_type", "") or ""
    if task_type != "agent":
        return {"code": 0, "message": "success", "data": {"log": "", "status": "not_agent"}}

    # 从 eval_category 查 agent_config 获取 aenv 名和 workdir
    task_list = json.loads(record.task_list) if record.task_list else []
    aenv_env_name = ""
    workdir = "/workspace"
    if task_list:
        cat_stmt = select(EvalCategory).where(EvalCategory.task_name.in_(task_list))
        cats = (await session.execute(cat_stmt)).scalars().all()
        for cat in cats:
            if cat.agent_config:
                try:
                    ac = json.loads(cat.agent_config)
                    aenv_env_name = ac.get("aenv", "").split("@")[0]
                    workdir = ac.get("workdir", "/workspace")
                    if aenv_env_name:
                        break
                except (json.JSONDecodeError, TypeError):
                    pass

    if not aenv_env_name:
        return {"code": 0, "message": "success", "data": {"log": "", "status": "no_aenv_config"}}

    try:
        from aenv import Environment
        env = Environment(aenv_env_name, instance_id=instance_id, ttl="48h")
        await env.initialize()
        result = await env.call_tool(
            "sandbox_execute_command",
            {"command": f"tail -n {lines} {workdir}/records/run_task.log 2>/dev/null || echo '[no log yet]'", "cwd": workdir},
            timeout=10,
        )
        log_text = ""
        if result.content:
            for item in result.content:
                if isinstance(item, dict) and item.get("type") == "text":
                    log_text += item.get("text", "")
        try:
            parsed = json.loads(log_text)
            if isinstance(parsed, dict):
                log_text = parsed.get("stdout", parsed.get("output", log_text))
        except (json.JSONDecodeError, TypeError):
            pass
        return {"code": 0, "message": "success", "data": {"log": log_text, "status": "ok"}}
    except Exception as e:
        logger.warning("Failed to read aenv log for task %d: %s", task_id, e)
        return {"code": 0, "message": "success", "data": {"log": "", "status": f"error: {str(e)[:200]}"}}


# ── Task 自助录入 ────────────────────────────────────────────────


async def _sync_hf_dataset_to_compass(category_id: int, hf_path: str, dataset_name: str | None, session: AsyncSession) -> str:
    """从 HuggingFace 下载数据集并 push 到 Compass，返回 compass repo path"""
    import asyncio
    from datasets import CompassDataset
    from datasets.compass import compass_load_dataset
    token = os.environ.get("COMPASS_ADMIN_API_KEY", "")
    compass_repo = f"compass-dataset/{hf_path.replace('/', '_')}"
    config_name = dataset_name or "default"

    logger.info("sync_hf_to_compass: loading %s (name=%s) via compass SDK (HF fallback)", hf_path, config_name)
    loop = asyncio.get_event_loop()
    hf_ds = await loop.run_in_executor(None, lambda: compass_load_dataset(hf_path, name=dataset_name if dataset_name else None, token=token))

    for split_name, split_ds in hf_ds.items():
        ds = CompassDataset.from_dict(split_ds.to_dict(), features=split_ds.features)
        result = await loop.run_in_executor(None, lambda sn=split_name, d=ds: d.compass_push_to_hub(
            compass_repo, config_name=config_name, split_name=sn,
            commit_message=f"Auto-sync from HuggingFace {hf_path}", token=token,
        ))
        logger.info("sync_hf_to_compass: pushed %s/%s → %s", compass_repo, split_name, result.version_seq)

    cat = (await session.execute(
        select(EvalCategory).where(EvalCategory.id == category_id)
    )).scalar_one_or_none()
    if cat:
        cat.dataset_source = "compass"
        cat.dataset_path = compass_repo
        session.add(cat)
        await session.commit()
        logger.info("sync_hf_to_compass: updated category %d dataset_path=%s", category_id, compass_repo)

    return compass_repo


@no_auth_evaluations_router.post(
    "/register-task",
    response_model=RegisterTaskResponse,
    summary="自助录入 eval task（harness 或 agent）",
)
async def register_task(
    body: RegisterTaskRequest = Body(...),
    session: AsyncSession = Depends(get_session),
) -> RegisterTaskResponse:
    import yaml as _yaml

    # 1. task_name 唯一性校验
    existing = (await session.execute(
        select(EvalCategory).where(EvalCategory.task_name == body.task_name)
    )).scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=409, detail=f"task_name '{body.task_name}' 已存在（ID: {existing.id}）")

    # 2. harness 类型校验
    if body.task_type == "harness":
        if not body.task_yaml:
            raise HTTPException(status_code=400, detail="harness 类型必须填写 task_yaml")
        try:
            loader = _yaml.SafeLoader
            loader.add_constructor("!function", lambda l, n: l.construct_scalar(n))
            parsed = _yaml.load(body.task_yaml, Loader=loader)
        except _yaml.YAMLError as e:
            raise HTTPException(status_code=400, detail=f"YAML 格式错误：{e}")
        if not isinstance(parsed, dict):
            raise HTTPException(status_code=400, detail="YAML 必须是一个字典")
        if "task" not in parsed and "dataset_path" not in parsed:
            raise HTTPException(status_code=400, detail="YAML 缺少 task 或 dataset_path 字段")

    # 3. agent 类型校验
    if body.task_type == "agent":
        if body.agent_config:
            try:
                json.loads(body.agent_config)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="agent_config 必须是合法的 JSON")

    # 4. custom_code 校验
    if body.custom_code:
        try:
            compile(body.custom_code, "<custom_code>", "exec")
        except SyntaxError as e:
            raise HTTPException(status_code=400, detail=f"自定义代码语法错误：第 {e.lineno} 行 - {e.msg}")

    # 5. 写入 DB
    cat = EvalCategory(
        l1=body.l1,
        l2=body.l2,
        task_name=body.task_name,
        task_type=body.task_type,
        task_yaml=body.task_yaml,
        dataset_source=body.dataset_source or "",
        dataset_path=body.dataset_path or "",
        requires_aenv=body.requires_aenv,
        agent_config=body.agent_config or "",
        sheet_list=body.sheet_list,
        creator=(body.creator or "").split("@")[0],
        custom_code=body.custom_code,
    )
    session.add(cat)
    await session.flush()
    await session.refresh(cat)
    await session.commit()

    logger.info("register_task: created eval_category id=%d task_name=%s type=%s", cat.id, cat.task_name, cat.task_type)

    # HF 数据集同步到 Compass（尝试同步，失败不阻塞注册）
    compass_repo = None
    sync_error = None
    if body.dataset_source == "huggingface" and body.dataset_path:
        import yaml as _yaml2
        ds_name = None
        if body.task_yaml:
            try:
                p = _yaml2.safe_load(body.task_yaml)
                ds_name = p.get("dataset_name") if isinstance(p, dict) else None
            except Exception:
                pass
        try:
            compass_repo = await _sync_hf_dataset_to_compass(cat.id, body.dataset_path, ds_name, session)
        except Exception as e:
            sync_error = str(e)[:200]
            logger.warning("register_task: HF sync failed for %s: %s (eval service will fallback to HF)", body.dataset_path, sync_error)

    return RegisterTaskResponse(
        code=0, message="success",
        data={
            "id": cat.id, "task_name": cat.task_name, "task_type": cat.task_type,
            "compass_dataset": compass_repo,
            "sync_warning": f"HF 数据集未同步到 Compass（{sync_error}），评测时将直接从 HuggingFace 加载" if sync_error else None,
        },
    )


@no_auth_evaluations_router.get(
    "/task-yaml/{task_name}",
    summary="获取动态注册 task 的 YAML（eval 服务调用）",
)
async def get_task_yaml(
    task_name: str,
    session: AsyncSession = Depends(get_session),
):
    cat = (await session.execute(
        select(EvalCategory).where(
            EvalCategory.task_name == task_name,
            EvalCategory.status == 0,
        )
    )).scalar_one_or_none()
    if cat is None or not cat.task_yaml:
        raise HTTPException(status_code=404, detail=f"Task '{task_name}' not found or has no YAML")
    return {"code": 0, "message": "success", "data": {"task_name": cat.task_name, "task_yaml": cat.task_yaml, "custom_code": cat.custom_code or None}}


@no_auth_evaluations_router.post(
    "/upload-dataset",
    summary="上传 JSONL 数据集到 Compass",
)
async def upload_dataset(
    file: UploadFile = File(...),
    repo_id: str = Form(..., description="Compass 数据集路径，如 compass-dataset/my_dataset"),
    config_name: str = Form(default="default", description="Config 名称"),
    split_name: str = Form(default="test", description="Split 名称"),
):
    import tempfile
    from datasets import CompassDataset

    if not file.filename or not file.filename.endswith(".jsonl"):
        raise HTTPException(status_code=400, detail="仅支持 .jsonl 文件")

    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        ds = CompassDataset.from_jsonl_auto(tmp_path)
        token = os.environ.get("COMPASS_ADMIN_API_KEY", "")
        result = ds.compass_push_to_hub(
            repo_id,
            config_name=config_name,
            split_name=split_name,
            commit_message=f"Upload {config_name}/{split_name} via eval platform",
            token=token,
        )
        return {
            "code": 0,
            "message": "success",
            "data": {
                "repo_id": repo_id,
                "config_name": config_name,
                "split_name": split_name,
                "version_seq": result.version_seq,
            },
        }
    except Exception as e:
        logger.exception("upload_dataset failed: repo_id=%s config=%s", repo_id, config_name)
        raise HTTPException(status_code=500, detail=f"上传失败：{str(e)[:300]}")
    finally:
        os.unlink(tmp_path)
