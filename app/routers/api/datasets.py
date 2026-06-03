import asyncio
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union
from sqlmodel import select
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db import get_session
from app.infra.config import settings
from app.schemas.dataset import (
    AisSyncStatusItem,
    AppendUploadTaskFileRequest,
    AppendUploadTaskFileResponse,
    CreateUploadTaskRequest,
    CreateUploadTaskResponse,
    PushAisReferenceData,
    PushAisReferenceRequest,
    PushAisReferenceResponse,
    RegisterHdfsDatasetData,
    RegisterHdfsDatasetRequest,
    RegisterHdfsDatasetResponse,
    MatchPreprocessArtifactResponse,
    RegisterPreprocessArtifactRequest,
    RegisterPreprocessArtifactResponse,
    S3TemporaryCredentialsRequest,
    S3TemporaryCredentialsResponse,
    SyncHiveReferenceData,
    SyncHiveReferenceRequest,
    SyncHiveReferenceResponse,
    UploadCompleteRequest,
    UploadCompleteResponse,
    UploadTaskResponse,
)
from app.core.exceptions import AppException
from app.infra.compass.client import get_user_email_from_cookie
from app.infra.db.models.dataset_repo import DatasetRepo
from app.repositories.compass_ais_project_repository import CompassAisProjectRepository
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.compass_admin_ais_version_commit_mapping_repository import DsAisVersionCommitMappingRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.dataset_service import DatasetService
from app.services.dataset.metadata_auto_parse import infer_language_from_s3, infer_modality
from app.services.dataset.upload_service import DatasetUploadService
from app.services.dataset.pipeline_code_service import PipelineCodeService
from app.services.dataset.s3_temp_credentials_service import issue_temporary_s3_credentials
from app.utils.preprocess_artifact_utils import (
    build_preprocess_artifact_key,
    find_best_matching_preprocess_artifact,
)
from app.utils.client_ip import resolve_client_ip_for_dataset_version
from app.infra.dataset_role import is_algorithm_dataset_role
from pydantic import BaseModel

logger = logging.getLogger(__name__)

token_required_api_router = APIRouter(prefix="/api/datasets", tags=["datasets"])
cookie_required_api_router = APIRouter(prefix="/api/datasets", tags=["datasets"])
no_auth_api_router = APIRouter(prefix="/api/datasets", tags=["datasets"])

# 客户端检测此字段后应抛出异常，禁止继续下载（仅 benchmark:compass 类评测集 + algorithm 角色）
DOWNLOAD_DISABLED_MESSAGE = (
    "Download is not allowed for the algorithm role on Compass-tagged benchmark datasets (e.g. benchmark:compass). "
    "Web preview is limited to 10 rows; use a full-role token to download."
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _strip_file_list_for_algorithm_role(result: Dict[str, Any]) -> Dict[str, Any]:
    """算法角色 + benchmark:compass 类评测集：保留 config 信息，但去掉 splits 中的 data_files，并设置 download_disabled 供客户端抛错。"""
    if not result or "splits" not in result:
        return result
    stripped = dict(result)
    stripped["splits"] = []
    for split in result.get("splits", []):
        if isinstance(split, dict):
            s = dict(split)
            s["data_files"] = []
            stripped["splits"].append(s)
        else:
            stripped["splits"].append(split)
    stripped["download_disabled"] = True
    stripped["download_disabled_message"] = DOWNLOAD_DISABLED_MESSAGE
    return stripped


@token_required_api_router.get("/get_dataset_config_info")
async def get_dataset_config_info(
    request: Request,
    path: str = Query(..., description="数据集路径，格式为 namespace/repo"),
    config_name: str = Query(..., description="配置名称"),
    revision: Optional[str] = Query(default=None, description="版本号"),
    session: AsyncSession = Depends(get_session),
) -> Dict[str, Any]:
    try:
        namespace, repo_name = DatasetService.parse_path(path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    service = DatasetService(session)
    result = await service.get_dataset_config_info(
        namespace, repo_name, config_name, revision
    )
    if result is None:
        raise HTTPException(status_code=404, detail="Dataset, version or config not found")

    if is_algorithm_dataset_role(getattr(request.state, "auth_role", "full")):
        if await service.is_algorithm_restricted_benchmark_dataset(namespace, repo_name, revision):
            result = _strip_file_list_for_algorithm_role(result)
    return result

@token_required_api_router.get("/get_dataset_config_names")
async def get_dataset_config_names(
    path: str = Query(..., description="数据集路径，格式为 namespace/repo"),
    revision: Optional[str] = Query(default=None, description="版本号"),
    session: AsyncSession = Depends(get_session),
) -> Dict[str, Any]:
    try:
        namespace, repo_name = DatasetService.parse_path(path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    service = DatasetService(session)
    result = await service.get_dataset_config_names(
        namespace, repo_name, revision
    )
    if result is None:
        raise HTTPException(status_code=404, detail="Dataset or version not found")

    return result

@token_required_api_router.get("/get_dataset_default_config_name")
async def get_dataset_default_config_name(
    path: str = Query(..., description="数据集路径，格式为 namespace/repo"),
    revision: Optional[str] = Query(default=None, description="版本号"),
    session: AsyncSession = Depends(get_session),
) -> Dict[str, Any]:
    try:
        namespace, repo_name = DatasetService.parse_path(path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    service = DatasetService(session)
    result = await service.get_dataset_default_config_name(
        namespace, repo_name, revision
    )
    if result is None:
        raise HTTPException(status_code=404, detail="Dataset or version not found")

    return result

@token_required_api_router.get("/get_dataset_split_names")
async def get_dataset_split_names(
    path: str = Query(..., description="数据集路径，格式为 namespace/repo"),
    config_name: Optional[str] = Query(default=None, description="配置名称"),
    revision: Optional[str] = Query(default=None, description="版本号"),
    session: AsyncSession = Depends(get_session),
) -> Dict[str, Any]:
    try:
        namespace, repo_name = DatasetService.parse_path(path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    service = DatasetService(session)
    result = await service.get_dataset_split_names(
        namespace, repo_name, config_name, revision
    )
    if result is None:
        raise HTTPException(status_code=404, detail="Dataset, version or config not found")

    return result

@token_required_api_router.post(
    "/preprocess-cache/s3/temporary-credentials",
    response_model=S3TemporaryCredentialsResponse,
    summary="签发 merged preprocess cache 的 S3 临时凭证",
    description=(
        "供实验容器读写全局 merged SFT L1 cache。该 cache 不属于单个 dataset，"
        "因此不使用 dataset namespace/repo 作为语义边界。"
    ),
)
async def create_preprocess_cache_s3_temporary_credentials(
    payload: S3TemporaryCredentialsRequest,
):
    try:
        data = issue_temporary_s3_credentials(
            purpose=payload.purpose,
            namespace="_preprocess_cache",
            repo="sft_l1_merged",
            branch="global" if payload.purpose == "write" else None,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return S3TemporaryCredentialsResponse(**data)


@token_required_api_router.post(
    "/{namespace}/{repo}/s3/temporary-credentials",
    response_model=S3TemporaryCredentialsResponse,
    summary="签发 S3 临时凭证",
    description=(
        "按 USS 规则签发临时 AK/SK（AES 封装 + tk 前缀，见 USS Generate Temporary Credentials）；"
        "read/write 对应不同 permission 位。客户端 SDK 应调用本接口而非配置静态 S3 密钥。"
    ),
)
async def create_s3_temporary_credentials(
    request: Request,
    namespace: str,
    repo: str,
    payload: S3TemporaryCredentialsRequest,
    session: AsyncSession = Depends(get_session),
):
    if os.environ.get("TESTING") != "1" and is_algorithm_dataset_role(
        getattr(request.state, "auth_role", "full")
    ):
        ds_check = DatasetService(session)
        if await ds_check.is_algorithm_restricted_benchmark_dataset(namespace, repo, revision=None):
            raise HTTPException(status_code=403, detail=DOWNLOAD_DISABLED_MESSAGE)
    if payload.purpose == "write":
        if not (payload.branch or "").strip():
            raise HTTPException(status_code=400, detail="branch is required when purpose is write")
    try:
        data = issue_temporary_s3_credentials(
            purpose=payload.purpose,
            namespace=namespace,
            repo=repo,
            branch=payload.branch if payload.purpose == "write" else None,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    if payload.purpose == "read":
        repo_repo = DatasetRepoRepository(session)
        downloader = getattr(request.state, "auth_requestor", None)
        await repo_repo.record_sdk_read_download(namespace, repo, downloader)
    return S3TemporaryCredentialsResponse(**data)


@token_required_api_router.post(
    "/{namespace}/{repo}/preprocess-artifacts/register",
    response_model=RegisterPreprocessArtifactResponse,
    summary="注册已生成的 bin/idx 预处理产物",
    description=(
        "供实验侧在本地生成 L1 cache 后回写 dataset_versions_tb.preprocess_artifacts。"
        "服务端按 tokenizer/config/split/seq_length 生成 cache key。"
    ),
)
async def register_preprocess_artifact(
    namespace: str,
    repo: str,
    payload: RegisterPreprocessArtifactRequest,
    session: AsyncSession = Depends(get_session),
):
    repo_repo = DatasetRepoRepository(session)
    repo_row = await repo_repo.get_by_namespace_repo_name(namespace, repo)
    if repo_row is None:
        raise HTTPException(status_code=404, detail="Dataset not found")

    version_repo = DatasetVersionTbRepository(session)
    version = await version_repo.get_by_repo_version_seq(repo_row.id, payload.version_seq.strip())
    if version is None:
        raise HTTPException(status_code=404, detail="Dataset version not found")

    cache_key = build_preprocess_artifact_key(
        payload.tokenizer_preset,
        payload.config_name,
        payload.split_name,
        payload.seq_length,
    )
    artifact_payload = payload.model_dump()
    artifact_payload["status"] = "ready"
    artifact_payload["updated_at"] = artifact_payload.get("updated_at") or _utc_now_iso()

    ok = await version_repo.merge_json_key(version.id, "preprocess_artifacts", cache_key, artifact_payload)
    if not ok:
        raise HTTPException(status_code=404, detail="Dataset version not found during artifact persist")

    return RegisterPreprocessArtifactResponse(version_id=int(version.id), cache_key=cache_key)


@token_required_api_router.get(
    "/{namespace}/{repo}/versions/{version_seq}/preprocess-artifacts/match",
    response_model=MatchPreprocessArtifactResponse,
    summary="按运行时要求匹配预处理产物",
    description=(
        "供实验容器在 run config 未携带 preprocess_artifact 时，"
        "按 config/split/tokenizer/seq_length 回查当前版本的 preprocess_artifacts。"
    ),
)
async def match_preprocess_artifact(
    namespace: str,
    repo: str,
    version_seq: str,
    config_name: str = Query(..., description="subset / config 名"),
    split_name: str = Query(..., description="split 名"),
    tokenizer_model: Optional[str] = Query(default=None, description="规范化 tokenizer model"),
    tokenizer_family: Optional[str] = Query(default=None, description="tokenizer family"),
    seq_length: Optional[int] = Query(default=None, ge=1, description="seq_length"),
    session: AsyncSession = Depends(get_session),
):
    repo_repo = DatasetRepoRepository(session)
    repo_row = await repo_repo.get_by_namespace_repo_name(namespace, repo)
    if repo_row is None:
        raise HTTPException(status_code=404, detail="Dataset not found")

    version_repo = DatasetVersionTbRepository(session)
    version = await version_repo.get_by_repo_version_seq(repo_row.id, version_seq.strip())
    if version is None:
        raise HTTPException(status_code=404, detail="Dataset version not found")

    artifacts = getattr(version, "preprocess_artifacts", None)
    matched_key, matched_artifact = find_best_matching_preprocess_artifact(
        artifacts,
        config_name=config_name,
        split_name=split_name,
        tokenizer_model=tokenizer_model,
        tokenizer_family=tokenizer_family,
        seq_length=seq_length,
    )

    return MatchPreprocessArtifactResponse(
        version_id=int(version.id),
        cache_key=matched_key,
        artifact=matched_artifact,
    )


@token_required_api_router.post(
    "/{namespace}/{repo}/uploads",
    response_model=CreateUploadTaskResponse,
)
async def create_upload_task(
    request: Request,
    namespace: str,
    repo: str,
    payload: CreateUploadTaskRequest,
    session: AsyncSession = Depends(get_session),
):
    """
    创建上传任务。
    服务端创建 version_upload_tasks 与 file_upload_tasks，按 content_hash 去重；
    返回 task_id、version_seq 及每个文件的 status（pending 需上传 / skipped 可复用）与 s3_path。
    若需新建仓库，将鉴权解析出的 requestor 写入 dataset_repos.created_by。
    """
    created_by: Optional[str] = getattr(request.state, "auth_requestor", None)
    upload_service = DatasetUploadService(session)
    response = await upload_service.create_upload_task(
        namespace, repo, payload, created_by=created_by
    )
    if response is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return response


@token_required_api_router.post(
    "/{namespace}/{repo}/uploads/{task_id}/files",
    response_model=AppendUploadTaskFileResponse,
)
async def append_upload_task_file(
    namespace: str,
    repo: str,
    task_id: int,
    payload: AppendUploadTaskFileRequest,
    session: AsyncSession = Depends(get_session),
):
    """向现有上传任务追加一个文件，支持流式逐 shard 上传。"""
    upload_service = DatasetUploadService(session)
    response = await upload_service.append_upload_task_file(namespace, repo, task_id, payload)
    if response is None:
        raise HTTPException(status_code=404, detail="Upload task not found")
    return response


@token_required_api_router.get(
    "/{namespace}/{repo}/uploads/{task_id}",
    response_model=UploadTaskResponse,
)
async def get_upload_task(
    namespace: str,
    repo: str,
    task_id: int,
    session: AsyncSession = Depends(get_session),
):
    """
    查询上传任务状态及文件任务统计。
    用于轮询或展示上传进度（total_files / completed_files / failed_files / status）。
    """
    upload_service = DatasetUploadService(session)
    response = await upload_service.get_upload_task(namespace, repo, task_id)
    if response is None:
        raise HTTPException(status_code=404, detail="Upload task not found")
    return response


@token_required_api_router.post(
    "/{namespace}/{repo}/uploads/{task_id}/complete",
    response_model=UploadCompleteResponse,
)
async def complete_upload(
    request: Request,
    namespace: str,
    repo: str,
    task_id: int,
    payload: UploadCompleteRequest,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    """
    完成上传：提交单个 config 元数据及各文件状态。
    服务端将 config 合并到同分支最新版本 all_configs，写入 dataset_versions_tb，
    并更新 version_upload_tasks / file_upload_tasks，成功文件写入 data_files。
    版本的 created_by 由鉴权中间件根据 token 解析出的 requestor 写入。
    上传成功且当前 Token 的 ais_project_id 在未软删除的 compass_ais_project 允许范围内时，会自动投递「同步到 AIS」任务；
    ``metadata_json.delivery_registration`` 为真时（Energon 交付登记）不投递。
    上传任务最终为 success 且 ``metadata_json.delivery_registration`` 为真（``energon_deliver_to_compass``）
    时，才会将 encode 统计任务**写入** ``compass_admin_scheduled_task``，由全局任务调度器认领执行并写回
    ``encode_metrics``（并发度见 ``TASK_SCHEDULER_MAX_CONCURRENCY`` 等）。普通 ``compass_push_to_hub`` 完成上传不入队。
    """
    created_by: Optional[str] = getattr(request.state, "auth_requestor", None)
    client_ip = resolve_client_ip_for_dataset_version(request)
    user_agent = request.headers.get("User-Agent")
    # 当前 Token 的 AIS 项目 ID，用于上传成功后自动同步到 AIS（仅未软删除且在 compass_ais_project 中配置时投递）
    auth_ais_project_id = getattr(request.state, "auth_ais_project_id", None)
    project_repo = CompassAisProjectRepository(session)
    allowed_ais_project_ids = await project_repo.get_ais_project_ids()
    allowed_set = set(allowed_ais_project_ids)
    if auth_ais_project_id is not None:
        try:
            _aid = int(auth_ais_project_id)
        except (TypeError, ValueError):
            auth_ais_project_id = None
        else:
            auth_ais_project_id = _aid if _aid in allowed_set else None

    async def enqueue_sync_task(
        repo_id: int, version_seq: str, project_id: int, user_email: Optional[str] = None
    ) -> None:
        background_tasks.add_task(
            _run_sync_to_ais_background, repo_id, version_seq, project_id, user_email
        )

    def schedule_language_detection(version_id: int) -> None:
        background_tasks.add_task(_run_language_detection_background, version_id)

    def schedule_encode_metrics(vid: int, cfg_name: str) -> None:
        background_tasks.add_task(_enqueue_encode_metrics_background, vid, cfg_name)

    def schedule_dataset_analysis(
        version_id: int, repo_id: int, ns: str, repo_name: str,
        config_name: str, splits: list, scene: str | None, schema_format: str | None,
        version_seq: str | None = None,
    ) -> None:
        background_tasks.add_task(
            _insert_dataset_analysis_scheduled_task,
            version_id, repo_id, ns, repo_name, config_name, splits, scene, schema_format, version_seq,
        )

    upload_service = DatasetUploadService(session)
    response = await upload_service.complete_upload(
        namespace, repo, task_id, payload, created_by=created_by,
        client_ip=client_ip, user_agent=user_agent,
        enqueue_sync_task=enqueue_sync_task,
        auto_sync_project_id=auth_ais_project_id,
        schedule_language_detection=schedule_language_detection,
        schedule_encode_metrics=schedule_encode_metrics,
        schedule_dataset_analysis=schedule_dataset_analysis,
    )
    if response is None:
        raise HTTPException(status_code=404, detail="Upload task not found")
    return response


class CodeUploadResponse(BaseModel):
    """代码上传响应"""
    dataset_name: str
    message: str
    commit_id: str
    branch: str

@token_required_api_router.post("/{namespace}/{repo}/upload_code", response_model=CodeUploadResponse)
async def upload_dataset_code(
    namespace: str,
    repo: str,
    version: str = Form(..., description="版本号（version_seq）"),
    file: UploadFile = File(...),
    authorization: Optional[str] = Header(None, alias="Authorization"),
):
    dataset_name = f"{namespace}/{repo}"
    zip_content = await file.read()

    # 上传代码
    code_service = PipelineCodeService()
    try:
        commit_id = code_service.upload_code_from_zip(dataset_name, version, zip_content)
        return CodeUploadResponse(
            dataset_name=dataset_name,
            message="Dataset code uploaded to S3 successfully",
            commit_id=commit_id,
            branch="s3",
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload code: {str(e)}")


class SyncToAISRequest(BaseModel):
    """手动触发同步到 AIS 的请求体：指定本次同步目标 AIS project"""
    project_id: int


class SyncToAISResponse(BaseModel):
    """手动触发同步到 AIS 的响应"""
    message: str = "Sync to AIS triggered; task is pending."
    task_id: int = 0
    version_seq: str = ""
    project_id: int = 0


async def _run_sync_to_ais_background(
    repo_id: int, version_seq: str, project_id: int, user_email: Optional[str] = None
) -> None:
    """在独立 session 中执行完整同步到 AIS（供上传完成后的自动同步等场景）。"""
    from app.infra.db import AsyncSessionLocal
    from app.services.dataset.ais_sync_service import run_sync_to_ais
    logger = logging.getLogger(__name__)
    async with AsyncSessionLocal() as session:
        try:
            await run_sync_to_ais(
                session, repo_id, version_seq, project_id, user_email=user_email
            )
        except Exception as e:
            logger.exception("sync to AIS failed: repo_id=%s version_seq=%s project_id=%s: %s", repo_id, version_seq, project_id, e)


async def _run_sync_to_ais_poll_background(
    repo_id: int, version_seq: str, project_id: int, user_email: Optional[str] = None
) -> None:
    """后台仅轮询 AIS commit 状态并更新映射（commit 映射已由请求内写完再响应，供手动 sync-to-ais）。"""
    from app.services.dataset.ais_sync_service import run_sync_to_ais_poll_only
    logger = logging.getLogger(__name__)
    try:
        await run_sync_to_ais_poll_only(repo_id, version_seq, project_id, user_email=user_email)
    except Exception as e:
        logger.exception("sync to AIS poll failed: repo_id=%s version_seq=%s project_id=%s: %s", repo_id, version_seq, project_id, e)


async def _run_language_detection_background(version_id: int) -> None:
    """后台从 S3 抽样文本列做语言检测并写回 version.metadata_json.language，不阻塞 complete。"""
    from app.infra.db import AsyncSessionLocal
    logger = logging.getLogger(__name__)
    async with AsyncSessionLocal() as session:
        try:
            version_repo = DatasetVersionTbRepository(session)
            version = await version_repo.get_by_id(version_id)
            if not version or not version.all_configs:
                return
            all_configs = list(version.all_configs) if isinstance(version.all_configs, list) else []
            modalities = infer_modality(all_configs)
            if "text" not in modalities:
                return
            meta = dict(version.metadata_json or {})
            if meta.get("language"):
                return
            detected = await asyncio.to_thread(infer_language_from_s3, all_configs)
            if not detected:
                return
            meta["language"] = detected
            await version_repo.update_by_id(version_id, {"metadata_json": meta})
            logger.info("language detection done for version_id=%s: %s", version_id, detected)

            version = await version_repo.get_by_id(version_id)
            if version and version.repo_id:
                from app.services.dataset.dataset_portal_service import sync_repo_cache_from_version
                await sync_repo_cache_from_version(session, version.repo_id, version)
        except Exception as e:
            logger.exception("language detection failed for version_id=%s: %s", version_id, e)


async def _enqueue_encode_metrics_background(version_id: int, config_name: str) -> None:
    """上传成功后提交 encode 统计到 ``compass_admin_scheduled_task``（不阻塞 complete）。"""
    from app.services.dataset.encode_metrics_task_runner import enqueue_encode_metrics

    logger = logging.getLogger(__name__)
    try:
        await enqueue_encode_metrics(version_id, config_name)
    except Exception as e:
        logger.exception(
            "encode_metrics enqueue failed for version_id=%s config=%s: %s",
            version_id,
            config_name,
            e,
        )


async def _insert_dataset_analysis_scheduled_task(
    version_id: int,
    repo_id: int,
    namespace: str,
    repo_name: str,
    config_name: str,
    splits: list,
    scene: Optional[str],
    schema_format: Optional[str],
    version_seq: Optional[str] = None,
) -> None:
    """Submit SFT + LANG scheduled tasks for one config of a dataset version."""
    from app.infra.db import AsyncSessionLocal
    from app.services.task_scheduler_service import ScheduledTaskService

    from app.infra.dataset_background_environment import scheduled_task_write_env_tag

    _logger = logging.getLogger(__name__)
    env_tag = scheduled_task_write_env_tag()
    payload = {
        "version_id": version_id,
        "repo_id": repo_id,
        "namespace": namespace,
        "repo_name": repo_name,
        "config_name": config_name,
        "splits": splits,
        "scene": scene,
        "schema_format": schema_format,
        "version_seq": version_seq,
    }

    sft_task_name = f"SFT-{namespace}-{repo_name}-{version_id}-{config_name}"
    lang_task_name = f"LANG-{namespace}-{repo_name}-{version_id}-{config_name}"

    try:
        async with AsyncSessionLocal() as session:
            svc = ScheduledTaskService(session)
            await svc.submit_task(
                task_name=sft_task_name,
                task_function="dataset_analysis.run",
                task_type="dataset_sft_analysis",
                description=f"Analyze {namespace}/{repo_name} config={config_name}",
                task_payload=payload,
                timeout_seconds=90,
                env_tag=env_tag,
                created_by="system",
                skip_if_succeeded=True,
            )
            await svc.submit_task(
                task_name=lang_task_name,
                task_function="dataset_language_detection.run",
                task_type="dataset_language_detection",
                description=f"Lang detect {namespace}/{repo_name} config={config_name}",
                task_payload=payload,
                timeout_seconds=90,
                env_tag=env_tag,
                created_by="system",
                skip_if_succeeded=True,
            )
            await session.commit()
        _logger.info(
            "dataset_analysis scheduled: SFT=%s LANG=%s (version_id=%s config=%s splits=%s)",
            sft_task_name, lang_task_name, version_id, config_name, splits,
        )
    except Exception:
        _logger.exception(
            "Failed to insert dataset_analysis tasks: version_id=%s config=%s",
            version_id, config_name,
        )


@no_auth_api_router.post(
    "/{namespace}/{repo}/versions/{version_seq}/sync-to-ais",
    response_model=SyncToAISResponse,
    summary="手动触发同步到 AIS",
    description="对指定版本的上传任务触发一次「同步到 AIS」异步任务，同步到指定 AIS project。请求体必填 project_id，须为 compass_ais_project 表中已配置的项目 ID。",
)
async def trigger_sync_to_ais(
    request: Request,
    namespace: str,
    repo: str,
    version_seq: str,
    body: SyncToAISRequest,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
) -> SyncToAISResponse:
    project_repo = CompassAisProjectRepository(session)
    allowed_ais_project_ids = await project_repo.get_ais_project_ids()
    if body.project_id not in allowed_ais_project_ids:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid project_id: {body.project_id}. Allowed values (from compass_ais_project): {allowed_ais_project_ids}",
        )
    auth_requestor = getattr(request.state, "auth_requestor", None)

    upload_service = DatasetUploadService(session)
    try:
        repo_id = await upload_service.trigger_sync_to_ais(
            namespace, repo, version_seq,
            project_id=body.project_id,
            enqueue_sync_task=None,
        )
    except AppException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)

    from app.services.dataset.ais_sync_service import run_sync_to_ais_until_mapping_committed
    try:
        success, need_poll = await run_sync_to_ais_until_mapping_committed(
            session, repo_id, version_seq, body.project_id, user_email=auth_requestor
        )
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.exception("sync to AIS until mapping committed failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    await session.commit()
    if need_poll:
        background_tasks.add_task(
            _run_sync_to_ais_poll_background,
            repo_id, version_seq, body.project_id, auth_requestor
        )
    from app.repositories.version_upload_task_repository import VersionUploadTaskRepository
    repo_repo = DatasetRepoRepository(session)
    task_repo = VersionUploadTaskRepository(session)
    repo_entity = await repo_repo.get_by_namespace_repo_name(namespace, repo)
    task_id = 0
    if repo_entity:
        task = await task_repo.get_by_repo_version_seq(repo_entity.id, version_seq)
        if task:
            task_id = task.id
    return SyncToAISResponse(
        message="Sync to AIS triggered; task is pending.",
        task_id=task_id,
        version_seq=version_seq,
        project_id=body.project_id,
    )


def _format_dt(dt: Optional[Any]) -> Optional[str]:
    if dt is None:
        return None
    if hasattr(dt, "isoformat"):
        return dt.isoformat()
    return str(dt)


@no_auth_api_router.get(
    "/{namespace}/{repo}/versions/{version_seq}/sync-status",
    response_model=Union[AisSyncStatusItem, List[AisSyncStatusItem]],
    summary="轮询获取版本同步状态与进度",
)
async def get_version_sync_status(
    namespace: str,
    repo: str,
    version_seq: str,
    project_id: Optional[int] = Query(None, description="AIS 项目 ID，不传则返回该版本在所有 project 下的同步记录列表"),
    session: AsyncSession = Depends(get_session),
) -> Union[AisSyncStatusItem, List[AisSyncStatusItem]]:
    repo_repo = DatasetRepoRepository(session)
    repo_entity = await repo_repo.get_by_namespace_repo_name(namespace, repo)
    if repo_entity is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    commit_mapping_repo = DsAisVersionCommitMappingRepository(session)
    rows = await commit_mapping_repo.list_by_repo_version(
        repo_entity.id, version_seq, ais_project_id=project_id
    )
    items = [
        AisSyncStatusItem(
            ais_project_id=rm.ais_project_id,
            ais_sync_status=m.ais_sync_status or "pending",
            ais_sync_progress=m.ais_sync_progress,
            ais_sync_error_message=m.ais_sync_error_message,
            ais_commit_id=m.ais_commit_id or None,
            updated_at=_format_dt(m.updated_at),
        )
        for m, rm in rows
    ]
    if project_id is not None:
        if not items:
            return AisSyncStatusItem(
                ais_project_id=project_id,
                ais_sync_status="pending",
                ais_sync_progress=None,
                ais_sync_error_message=None,
                ais_commit_id=None,
                updated_at=None,
            )
        return items[0]
    return items


@token_required_api_router.post(
    "/register-hdfs",
    response_model=RegisterHdfsDatasetResponse,
    summary="注册 HDFS 数据集",
    description=(
        "将 HDFS 快照信息注册为 Compass 数据集。"
        "若 namespace/repo_name 不存在则自动创建仓库（storage_mode=hdfs_reference）；"
        "每次调用在 main 分支创建新版本，将压缩后的 HDFS 快照写入 spec 字段。"
        "需要 Bearer Token 鉴权。"
    ),
)
async def register_hdfs_dataset(
    request: Request,
    body: RegisterHdfsDatasetRequest,
    session: AsyncSession = Depends(get_session),
) -> RegisterHdfsDatasetResponse:
    from datetime import datetime, timezone
    from app.infra.db.models.dataset_version_tb import DatasetVersionTb

    created_by: Optional[str] = getattr(request.state, "auth_requestor", None)

    repo_repo = DatasetRepoRepository(session)
    repo = await repo_repo.get_by_namespace_repo_name(body.namespace, body.repo_name)
    if repo is None:
        repo = DatasetRepo(
            namespace=body.namespace,
            repo_name=body.repo_name,
            repo_description=body.description,
            private=False,
            repo_source="compass",
            storage_mode="hdfs_reference",
            download_count=0,
        )
        session.add(repo)
        await session.flush()
        await session.refresh(repo)
    elif body.description and body.description != repo.repo_description:
        repo.repo_description = body.description
        await session.flush()

    version_repo = DatasetVersionTbRepository(session)
    branch = "main"
    latest = await version_repo.get_latest_by_branch(repo.id, branch)
    vseq = DatasetUploadService._next_version_seq(latest, branch)

    spec = dict(body.spec)
    spec.setdefault("source", "HDFS")
    if "mtime" in spec.get("dict", {}) and "datetime" not in spec.get("dict", {}):
        spec["dict"]["datetime"] = spec["dict"].pop("mtime")

    num_rows = spec.get("total_rows", 0)
    num_files = spec.get("num_files", 0)
    total_bytes = spec.get("total_bytes", 0)
    hdfs_path = spec.get("path", "")

    spec_schema = spec.get("schema") or []
    features = {
        col["name"]: {"dtype": col.get("type", "string"), "_type": "Value"}
        for col in spec_schema
    }

    split_entry: dict = {"name": "train", "num_rows": num_rows, "size_bytes": total_bytes}
    if body.sample:
        split_entry["files"] = [{
            "filename": body.sample.filename,
            "s3_path": body.sample.s3_path,
            "content_hash": body.sample.content_hash,
            "size_bytes": body.sample.size_bytes,
            "type": "parquet",
            "is_sample": True,
        }]

    metadata = {
        "num_rows": num_rows,
        "num_files": num_files,
        "source": "hdfs",
    }
    if body.sample:
        metadata["sample_rows"] = body.sample.num_rows

    now = datetime.now(timezone.utc)
    ver = DatasetVersionTb(
        repo_id=repo.id,
        version_seq=vseq,
        branch=branch,
        all_configs=[{
            "name": "default",
            "num_rows": num_rows,
            "features": features,
            "splits": [split_entry],
        }],
        current_config="default",
        metadata_json=metadata,
        size_bytes=int(total_bytes or 0),
        spec=spec,
        schema_format="text",
        scene="CPT",
        commit_message=f"Register HDFS dataset: {hdfs_path}",
        parent_versions="[]",
        created_by=created_by or "",
        created_at=now,
        updated_at=now,
    )
    session.add(ver)
    await session.commit()
    await session.refresh(ver)

    from app.services.dataset.dataset_portal_service import sync_repo_cache_from_version
    await sync_repo_cache_from_version(session, repo.id, ver)

    return RegisterHdfsDatasetResponse(
        data=RegisterHdfsDatasetData(
            namespace=body.namespace,
            repo_name=body.repo_name,
            repo_id=repo.id,
            version_seq=vseq,
        ),
    )


@token_required_api_router.post(
    "/push-ais-reference",
    response_model=PushAisReferenceResponse,
    summary="推送 ais_reference：同步版本表、AIS dataset 与 create_commit 落库",
    description=(
        "若 Compass 尚无该 namespace/repo 的 dataset_repos 行则自动创建；请求内先同步写入 **dataset_versions_tb** 本 push 对应版本行，"
        "再完成 AIS create_dataset（若尚无 ds_ais_repo_mapping）与 pending 映射、storage_mode=ais_reference，"
        "随后在**同一 HTTP 请求内**调用 AIS **create_commit**，将返回的 **commit id** 写入映射并回填版本 **metadata.ais_commit_url**；"
        "**不轮询** AIS commit 处理进度（与 Parquet 同步链路的 poll 不同）。"
        "已有 storage_mode=compass_s3 或 local 的仓库不可调用本接口（与 Parquet 上传互斥）。"
        "若 AIS create_commit 失败，接口返回 400 并带错误说明（映射状态为 failed）。"
        "请求体 repo_id 为 ``namespace/repo_name`` 或仅仓库名；仅仓库名时 namespace 由 Token 绑定 AIS 项目展示名推导，无绑定时为 compass。"
        "version_seq 由服务端按上传逻辑对 main 分支自增生成（与创建上传任务一致）。"
        "仓库 namespace 须与本次 ais_project_id 对应 compass_ais_project 展示名推导的 slug 一致。"
    ),
)
async def push_ais_reference(
    request: Request,
    body: PushAisReferenceRequest,
    session: AsyncSession = Depends(get_session),
) -> PushAisReferenceResponse:
    from app.services.dataset.push_ais_reference_service import push_ais_reference_dataset

    user_email = getattr(request.state, "auth_requestor", None)
    auth_ais_project_id = getattr(request.state, "auth_ais_project_id", None)
    ais_project_id = body.ais_project_id
    if ais_project_id is None:
        ais_project_id = auth_ais_project_id
    if ais_project_id is None:
        raise HTTPException(
            status_code=400,
            detail="ais_project_id is required in request body or on the Compass token (ds_compass_auth_tab.ais_project_id)",
        )
    try:
        data = await push_ais_reference_dataset(
            session,
            repo_path=body.repo_id,
            datasource_path=body.datasource_path,
            ais_project_id=ais_project_id,
            auth_ais_project_id=auth_ais_project_id,
            description=body.description,
            commit_message=body.commit_message,
            user_email=user_email,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    return PushAisReferenceResponse(
        data=PushAisReferenceData.model_validate(data),
    )


@no_auth_api_router.post(
    "/sync-hive-reference",
    summary="提交 Hive 同步任务（异步执行）",
    description="创建同步任务后立即返回 task_id，后台异步执行。通过 GET /sync-hive-reference/status 轮询进度。",
)
async def sync_hive_reference(
    body: SyncHiveReferenceRequest,
    session: AsyncSession = Depends(get_session),
):
    from app.infra.db.models.hive_sync_task import HiveSyncTask
    from app.services.dataset.hive_sync_service import run_hive_sync_task

    # 拒绝重复提交：如果有 pending/running 的任务则不允许
    stmt = select(HiveSyncTask).where(HiveSyncTask.status.in_(["pending", "running"]))
    result = await session.execute(stmt)
    running = result.scalars().first()
    if running:
        raise HTTPException(
            status_code=409,
            detail=f"A sync task is already running (task #{running.id}: {running.namespace}/{running.repo_name})",
        )

    task = HiveSyncTask(
        namespace=body.namespace,
        repo_name=body.repo_name,
        api_name=body.api_name,
        dt=body.dt,
        partition_keys=body.partition_keys,
        description=body.description,
        status="pending",
    )
    session.add(task)
    await session.commit()
    await session.refresh(task)

    asyncio.create_task(run_hive_sync_task(task.id))

    return {"code": 0, "message": "success", "data": {"task_id": task.id}}


@no_auth_api_router.get(
    "/sync-hive-reference/status",
    summary="查询 Hive 同步任务状态",
)
async def sync_hive_reference_status(
    task_id: int = None,
    session: AsyncSession = Depends(get_session),
):
    from app.infra.db.models.hive_sync_task import HiveSyncTask

    if task_id:
        task = await session.get(HiveSyncTask, task_id)
    else:
        # 返回最新的一条任务
        stmt = select(HiveSyncTask).order_by(HiveSyncTask.id.desc()).limit(1)
        result = await session.execute(stmt)
        task = result.scalars().first()

    if not task:
        return {"code": 0, "data": None}

    return {
        "code": 0,
        "data": {
            "task_id": task.id,
            "namespace": task.namespace,
            "repo_name": task.repo_name,
            "api_name": task.api_name,
            "status": task.status,
            "phase": task.phase,
            "progress_msg": task.progress_msg,
            "result": task.result_json,
            "error": task.error,
            "created_at": task.created_at.isoformat() if task.created_at else None,
        },
    }


@no_auth_api_router.delete(
    "/sync-hive-reference/task/{task_id}",
    summary="删除 Hive 同步任务",
)
async def delete_hive_sync_task(
    task_id: int,
    session: AsyncSession = Depends(get_session),
):
    from app.infra.db.models.hive_sync_task import HiveSyncTask

    task = await session.get(HiveSyncTask, task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    await session.delete(task)
    await session.commit()
    return {"code": 0, "message": "deleted"}


@no_auth_api_router.post(
    "/sync-hive-reference/cron",
    summary="定时增量同步所有 Hive reference 数据集",
    description="扫描所有 storage_mode=hive_reference 的 repo，从最新版本的 metadata 中读取 hive_table，以昨天为 dt 增量同步。供外部 cron 调用。",
)
async def sync_hive_reference_cron(
    session: AsyncSession = Depends(get_session),
):
    from datetime import date, timedelta
    from app.services.dataset.hive_sync_service import sync_hive_reference as do_sync

    yesterday = (date.today() - timedelta(days=1)).isoformat()

    stmt = select(DatasetRepo).where(DatasetRepo.storage_mode == "hive_reference")
    result = await session.execute(stmt)
    repos = result.scalars().all()

    results = []
    for repo in repos:
        version_repo = DatasetVersionTbRepository(session)
        latest = await version_repo.get_latest_by_branch(repo.id, "main")
        if not latest or not latest.metadata_json:
            continue
        meta = latest.metadata_json if isinstance(latest.metadata_json, dict) else {}
        api_name = meta.get("hive_table")
        if not api_name:
            continue
        pk = meta.get("partition_keys")

        try:
            data = await do_sync(
                session,
                namespace=repo.namespace,
                repo_name=repo.repo_name,
                api_name=api_name,
                api_version=settings.hive_api_version,
                dt=yesterday,
                partition_keys=pk if isinstance(pk, list) else None,
                created_by="cron",
            )
            results.append({"repo": f"{repo.namespace}/{repo.repo_name}", "status": "ok", **data})
        except Exception as e:
            results.append({"repo": f"{repo.namespace}/{repo.repo_name}", "status": "error", "error": str(e)})

    return {"code": 0, "message": "success", "data": results}
