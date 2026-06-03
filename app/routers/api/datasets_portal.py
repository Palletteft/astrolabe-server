import logging
import os
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession
from app.infra.db import get_session, AsyncSessionLocal
from app.infra.dataset_background_environment import (
    dataset_background_jobs_allowed_by_environment as _sft_backfill_allowed_by_environment,
)
from app.infra.compass.client import get_user_email_from_cookie
from app.services.user_service import UserService
from app.services.dataset.dataset_portal_service import DatasetPortalService
from app.services.dataset.dataset_portal_service import DatasetPreviewReadError
from app.schemas.dataset_portal import (
    DatasetListData,
    DatasetListResponse,
    DatasetAuthorsResponse,
    DatasetVersionsResponse,
    DatasetDetailResponse,
    DatasetRowsResponse,
    FolderPreviewTreeResponse,
    FolderPreviewFileResponse,
    DatasetLineageResponse,
    PipelineTreeResponse,
    PipelineFileResponse,
    DatasetsRoleResponse,
    DatasetsRoleData,
    SftStatsData,
    UpdateDatasetRepoRequest,
    UpdateDatasetRepoResponse,
    SftStatsResponse,
    SftDashboardData,
    SftDashboardItem,
    SftDashboardResponse,
    SftBackfillResponse,
    TurnDistribution,
    TextLengthDistribution,
    LengthDistributionBucket,
    LanguageDashboardSide,
    LanguageDashboardDistribution,
    DatasetOverviewStatsData,
    DatasetOverviewStatsResponse,
    DatasetOverviewLabelCount,
    DatasetOverviewRepoCreatedByStat,
    DatasetOverviewDailyIncrement,
    DatasetVersionCreatorStat,
    DatasetVersionCreatorStatsResponse,
    DatasetDailyTrendPoint,
    DatasetDailyTrendResponse,
    DatasetSceneStat,
    DatasetSceneDistributionResponse,
    DatasetSchemaFormatStat,
    DatasetSchemaFormatDistributionResponse,
    DatasetModalityStat,
    DatasetModalityDistributionResponse,
    PreprocessTokenizerPresetItem,
    PreprocessTokenizerPresetsData,
    PreprocessTokenizerPresetsResponse,
    TriggerPreprocessBinRequest,
    TriggerPreprocessBinResponse,
    TriggerPreprocessBinResult,
    DeletePreprocessBinArtifactRequest,
    DeletePreprocessBinArtifactResponse,
    DeletePreprocessBinArtifactResult,
)
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_overview_repository import COLD_INACTIVE_DAYS, DatasetOverviewRepository
from app.services.dataset.pipeline_code_service import PipelineCodeService
from app.services.dataset.dataset_service import DatasetService
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.utils.json_utils import get_configs_list_from_all_configs, parse_json_field
from app.config.dataset_preprocess_tokenizers import list_preprocess_tokenizer_presets
from app.services.dataset.preprocess_bin_portal import (
    soft_delete_preprocess_bin_artifact,
    submit_preprocess_bin_job,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/datasets/web", tags=["Datasets"])


def _parse_calendar_date_param(value: Optional[str]) -> Optional[date]:
    if value is None or not str(value).strip():
        return None
    raw = str(value).strip()[:10]
    try:
        return datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError:
        return None


def _resolve_creation_trend_bounds(
    creation_trend_from: Optional[str],
    creation_trend_to: Optional[str],
    creation_trend_all: bool,
) -> Tuple[Optional[date], date, bool]:
    """与 SFT 概览时间维度对齐：All Time 无下界；否则闭区间 [from, to]，缺省为近 7 日（含今日）。"""
    today = datetime.utcnow().date()
    date_to = _parse_calendar_date_param(creation_trend_to) or today

    if creation_trend_all:
        return None, date_to, True

    date_from = _parse_calendar_date_param(creation_trend_from)
    if date_from is not None and date_from > date_to:
        date_from, date_to = date_to, date_from

    if date_from is None:
        date_from = date_to - timedelta(days=6)

    return date_from, date_to, False


@router.get(
    "/stats",
    response_model=DatasetOverviewStatsResponse,
    summary="数据集 Overview 统计",
    description=(
        "聚合 dataset_repos：总数、版本数、近 7 日活跃仓库数；"
        "repo_source / storage_mode / AIS project 同步分布；按 repo.created_by 汇总；"
        "与实验联动：dataset_list 引用覆盖、冷数据（无引用且长期无更新）；"
        "模态/样本行/文本 Token/图像与音视频行口径；"
        "新增趋势支持 creation_trend_from / creation_trend_to / creation_trend_all，与 SFT 概览时间维度一致。"
    ),
)
async def dataset_overview_stats(
    session: AsyncSession = Depends(get_session),
    creation_trend_from: Optional[str] = Query(
        None,
        description="增长趋势起始日 YYYY-MM-DD（含）；缺省且非 all 时与近 7 日窗口对齐",
    ),
    creation_trend_to: Optional[str] = Query(
        None,
        description="增长趋势结束日 YYYY-MM-DD（含）；缺省为当前 UTC 日期",
    ),
    creation_trend_all: bool = Query(
        False,
        description="为 True 时不限制起始日（All Time 至 to），与 SFT「All Time」一致",
    ),
) -> DatasetOverviewStatsResponse:
    repo = DatasetOverviewRepository(session)
    total_repos, total_versions, active_repos_7d = await repo.get_totals()
    src_dist = await repo.get_repo_source_distribution()
    mode_dist = await repo.get_storage_mode_distribution()
    ais_sync_dist = await repo.get_ais_project_sync_distribution()
    by_creator = await repo.get_repo_created_by_stats()
    linked = await repo.count_repos_linked_to_experiment_runs()
    cold = await repo.count_cold_repos_vs_experiments(COLD_INACTIVE_DAYS)
    linked_pct = round(100.0 * linked / total_repos, 1) if total_repos else 0.0
    cold_pct = round(100.0 * cold / total_repos, 1) if total_repos else 0.0
    (
        mod_dist,
        total_sample_rows,
        total_text_tokens,
        total_image_sample_rows,
        total_av_sample_rows,
        total_image_tokens,
    ) = await repo.get_volume_and_modality_aggregates()
    t_from, t_to, t_all = _resolve_creation_trend_bounds(
        creation_trend_from,
        creation_trend_to,
        creation_trend_all,
    )
    trend_raw = await repo.get_creation_increment_trend(
        date_from=t_from,
        date_to=t_to,
        all_time=t_all,
    )
    return DatasetOverviewStatsResponse(
        code=0,
        message="success",
        data=DatasetOverviewStatsData(
            total_repos=total_repos,
            total_versions=total_versions,
            active_repos_7d=active_repos_7d,
            repo_source_distribution=[DatasetOverviewLabelCount(**r) for r in src_dist],
            storage_mode_distribution=[DatasetOverviewLabelCount(**r) for r in mode_dist],
            ais_project_sync_distribution=[DatasetOverviewLabelCount(**r) for r in ais_sync_dist],
            repo_created_by_stats=[DatasetOverviewRepoCreatedByStat(**r) for r in by_creator],
            repos_linked_to_experiments=linked,
            repos_linked_to_experiments_pct=linked_pct,
            cold_repos_no_run_idle=cold,
            cold_repos_no_run_idle_pct=cold_pct,
            experiment_cold_stale_days=COLD_INACTIVE_DAYS,
            modality_distribution=[DatasetOverviewLabelCount(**r) for r in mod_dist],
            total_sample_rows=total_sample_rows,
            total_text_tokens=total_text_tokens,
            total_image_sample_rows=total_image_sample_rows,
            total_av_sample_rows=total_av_sample_rows,
            total_image_tokens=total_image_tokens,
            creation_increment_trend=[DatasetOverviewDailyIncrement(**r) for r in trend_raw],
            creation_trend_date_from=None if t_all else t_from.isoformat(),
            creation_trend_date_to=t_to.isoformat(),
            creation_trend_all=t_all,
        ),
    )


@router.get(
    "/version-creator-stats",
    response_model=DatasetVersionCreatorStatsResponse,
    summary="dataset_versions_tb 按 creator 聚合统计",
    description="按 created_by 聚合：Repo 数量、Version 数量、Split 数量、总行数、总大小。支持 date_from/date_to 过滤（格式 YYYY-MM-DD，date_from 含，date_to 不含）。",
)
async def dataset_version_creator_stats(
    session: AsyncSession = Depends(get_session),
    date_from: Optional[str] = Query(None, description="起始日期 YYYY-MM-DD（含）"),
    date_to: Optional[str] = Query(None, description="结束日期 YYYY-MM-DD（不含）"),
) -> DatasetVersionCreatorStatsResponse:
    repo = DatasetOverviewRepository(session)
    stats = await repo.get_version_creator_stats(date_from=date_from, date_to=date_to)
    return DatasetVersionCreatorStatsResponse(
        code=0,
        message="success",
        data=[DatasetVersionCreatorStat(**r) for r in stats],
    )


@router.get(
    "/daily-trend",
    response_model=DatasetDailyTrendResponse,
    summary="dataset repo / version 按日新增趋势",
    description="按日聚合 dataset_repos 和 dataset_versions_tb 新增数量。date_from 含，date_to 不含（YYYY-MM-DD）。",
)
async def dataset_daily_trend(
    session: AsyncSession = Depends(get_session),
    date_from: Optional[str] = Query(None, description="起始日期 YYYY-MM-DD（含）"),
    date_to: Optional[str] = Query(None, description="结束日期 YYYY-MM-DD（不含）"),
) -> DatasetDailyTrendResponse:
    from datetime import datetime as _dt
    today = _dt.utcnow().date()
    d_from = _parse_calendar_date_param(date_from)
    d_to = _parse_calendar_date_param(date_to) or today
    repo = DatasetOverviewRepository(session)
    raw = await repo.get_creation_increment_trend(date_from=d_from, date_to=d_to, all_time=(d_from is None))
    return DatasetDailyTrendResponse(
        code=0,
        message="success",
        data=[DatasetDailyTrendPoint(date=r["date"], new_repos=r["new_repos"], new_versions=r["new_versions"], new_sample_rows=r.get("new_sample_rows", 0)) for r in raw],
    )


@router.get(
    "/scene-distribution",
    response_model=DatasetSceneDistributionResponse,
    summary="dataset 场景标签分布统计",
    description="按 dataset_versions_tb.scene（逗号分隔）聚合各场景标签出现次数。date_from 含，date_to 不含（YYYY-MM-DD）。",
)
async def dataset_scene_distribution(
    session: AsyncSession = Depends(get_session),
    date_from: Optional[str] = Query(None, description="起始日期 YYYY-MM-DD（含）"),
    date_to: Optional[str] = Query(None, description="结束日期 YYYY-MM-DD（不含）"),
) -> DatasetSceneDistributionResponse:
    repo = DatasetOverviewRepository(session)
    stats = await repo.get_scene_distribution(date_from=date_from, date_to=date_to)
    return DatasetSceneDistributionResponse(
        code=0,
        message="success",
        data=[DatasetSceneStat(**r) for r in stats],
    )


@router.get(
    "/schema-format-distribution",
    response_model=DatasetSchemaFormatDistributionResponse,
    summary="dataset schema_format 分布统计",
    description="按 dataset_versions_tb.schema_format 聚合各格式出现次数。date_from / date_to 两端均含（YYYY-MM-DD）。",
)
async def dataset_schema_format_distribution(
    session: AsyncSession = Depends(get_session),
    date_from: Optional[str] = Query(None, description="起始日期 YYYY-MM-DD（含）"),
    date_to: Optional[str] = Query(None, description="结束日期 YYYY-MM-DD（含）"),
) -> DatasetSchemaFormatDistributionResponse:
    repo = DatasetOverviewRepository(session)
    stats = await repo.get_schema_format_distribution(date_from=date_from, date_to=date_to)
    return DatasetSchemaFormatDistributionResponse(
        code=0,
        message="success",
        data=[DatasetSchemaFormatStat(**r) for r in stats],
    )


@router.get(
    "/modality-distribution",
    response_model=DatasetModalityDistributionResponse,
    summary="dataset modality 分布统计",
    description="按 dataset_versions_tb.metadata->modalities 聚合各模态出现次数（一个 version 可有多个 modality）。date_from / date_to 两端均含（YYYY-MM-DD）。",
)
async def dataset_modality_distribution(
    session: AsyncSession = Depends(get_session),
    date_from: Optional[str] = Query(None, description="起始日期 YYYY-MM-DD（含）"),
    date_to: Optional[str] = Query(None, description="结束日期 YYYY-MM-DD（含）"),
) -> DatasetModalityDistributionResponse:
    repo = DatasetOverviewRepository(session)
    stats = await repo.get_modality_distribution(date_from=date_from, date_to=date_to)
    return DatasetModalityDistributionResponse(
        code=0,
        message="success",
        data=[DatasetModalityStat(**r) for r in stats],
    )


@router.get(
    "/datasets-role",
    response_model=DatasetsRoleResponse,
    summary="获取当前用户的数据集权限角色",
    description="根据 Cookie 解析用户邮箱，若 compass_admin_user 表中角色为 AE 则返回 algorithm（对 benchmark:compass 类评测集：预览≤10行、禁止下载），否则返回 full。",
)
async def get_datasets_role(
    cookie: Annotated[Optional[str], Header(alias="Cookie")] = None,
    session: AsyncSession = Depends(get_session),
) -> DatasetsRoleResponse:
    role = "full"
    if cookie and cookie.strip():
        email = await get_user_email_from_cookie(cookie.strip())
        if email:
            user_svc = UserService(session)
            user_role = await user_svc.get_user_role(email)
            role = user_svc.map_to_dataset_role(user_role)
    return DatasetsRoleResponse(
        code=0,
        message="success",
        data=DatasetsRoleData(role=role),
    )


@router.get("/authors", response_model=DatasetAuthorsResponse, summary="获取所有数据集的 latest_version_author 去重列表")
async def list_dataset_authors(
    session: AsyncSession = Depends(get_session),
) -> DatasetAuthorsResponse:
    service = DatasetPortalService(session)
    authors = await service.list_authors()
    return DatasetAuthorsResponse(code=0, message="success", data=authors)


@router.get("/list", response_model=DatasetListResponse)
async def list_datasets(
    page: int = Query(default=1, ge=1, description="页码，从 1 开始"),
    page_size: int = Query(default=20, ge=1, le=500, description="每页数量，最大 500"),
    search: Optional[str] = Query(default=None, description="模糊搜索，按照规则匹配 namespace、name"),
    namespace: Optional[str] = Query(default=None, description="按 namespace 精确过滤"),
    repo_source: Optional[str] = Query(
        default=None,
        description="按数据来源过滤：compass=自有，huggingface=HF",
    ),
    storage_mode: Optional[str] = Query(
        default=None,
        description="按存储方式过滤：compass_s3=Compass 侧 S3 Parquet；ais_reference=仅 AIS 映射、无 Compass 侧文件",
    ),
    is_benchmark: Optional[bool] = Query(default=None, description="仅返回 benchmark 数据集"),
    task_categories: Optional[str] = Query(default=None, description="按任务类型过滤，逗号分隔，如 SFT,Multimodal"),
    languages: Optional[str] = Query(default=None, description="按语言过滤，逗号分隔，如 Chinese,English"),
    modalities: Optional[str] = Query(default=None, description="按模态过滤，逗号分隔，如 Text,Image"),
    size_categories: Optional[str] = Query(default=None, description="按规模分类过滤，逗号分隔，如 1K-10K,10K-100K"),
    scene: Optional[str] = Query(default=None, description="按场景过滤，逗号分隔，如 SFT,CPT"),
    schema_format: Optional[str] = Query(default=None, description="按 schema 格式过滤，逗号分隔，如 openai,sharegpt"),
    latest_version_author: Optional[str] = Query(default=None, description="按最新版本作者精确过滤"),
    sort: str = Query(
        default="updated_at",
        enum=["name", "created_at", "updated_at", "size", "downloads"],
    ),
    order: str = Query(
        default="desc",
        enum=["asc", "desc"],
    ),
    created_by_me: bool = Query(
        default=False,
        description=(
            "If true, return datasets where the current user has uploaded at least one version "
            "(dataset_versions_tb.created_by matches their email). Excludes repos they only created "
            "without uploading. Returns an empty list when not logged in."
        ),
    ),
    cookie: Annotated[Optional[str], Header(alias="Cookie")] = None,
    session: AsyncSession = Depends(get_session),
) -> DatasetListResponse:
    service = DatasetPortalService(session)
    created_by: Optional[str] = None
    if created_by_me:
        created_by = await get_user_email_from_cookie(cookie.strip()) if cookie and cookie.strip() else None
        if not created_by:
            return DatasetListResponse(
                code=0,
                message="success",
                data=DatasetListData(
                    total=0,
                    page=page,
                    page_size=page_size,
                    items=[],
                ),
            )
    try:
        data = await service.list_datasets(
            page=page,
            page_size=page_size,
            namespace=namespace,
            sort=sort,
            order=order,
            search=search,
            repo_source=repo_source,
            storage_mode=storage_mode,
            created_by=created_by,
            is_benchmark=is_benchmark,
            task_categories=task_categories,
            languages=languages,
            modalities=modalities,
            size_categories=size_categories,
            scene=scene,
            schema_format=schema_format,
            latest_version_author=latest_version_author,
        )
        return DatasetListResponse(code=0, message="success", data=data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/versions", response_model=DatasetVersionsResponse)
async def get_dataset_versions(
    namespace: str = Query(..., description="数据集命名空间，如 nyu-mll"),
    name: str = Query(..., description="数据集名称，如 glue"),
    session: AsyncSession = Depends(get_session),
) -> DatasetVersionsResponse:
    service = DatasetPortalService(session)
    versions = await service.get_dataset_versions(namespace, name)
    if versions is None:
        raise HTTPException(
            status_code=404,
            detail={"code": 40401, "message": "Dataset not found"},
        )
    return DatasetVersionsResponse(code=0, message="success", data=versions)

@router.get("/detail", response_model=DatasetDetailResponse)
async def get_dataset_detail(
    namespace: str = Query(..., description="数据集命名空间，如 nyu-mll"),
    name: str = Query(..., description="数据集名称，如 glue"),
    version_seq: Optional[str] = Query(default=None, description="版本号，不指定则返回最新版本"),
    session: AsyncSession = Depends(get_session),
) -> DatasetDetailResponse:
    service = DatasetPortalService(session)
    detail = await service.get_dataset_detail(namespace, name, version_seq=version_seq)
    if detail is None:
        raise HTTPException(
            status_code=404,
            detail={"code": 40401, "message": f"Dataset not found"},
        )
    return DatasetDetailResponse(code=0, message="success", data=detail)

EVAL_MAX_ROWS = 10


@router.get("/list_rows", response_model=DatasetRowsResponse)
async def get_dataset_rows(
    namespace: str = Query(..., description="数据集命名空间，如 nyu-mll"),
    name: str = Query(..., description="数据集名称，如 glue"),
    subset: str = Query(..., description="子数据集名称（subset），如 ax, cola, mnli"),
    split: str = Query(..., description="数据分片名称，如 train, test, validation"),
    offset: int = Query(default=0, ge=0, description="起始偏移量（从 0 开始）"),
    limit: int = Query(default=100, ge=1, le=1000, description="返回行数，最大 1000"),
    cookie: Annotated[Optional[str], Header(alias="Cookie")] = None,
    session: AsyncSession = Depends(get_session),
) -> DatasetRowsResponse:
    effective_offset, effective_limit, role_limited = offset, limit, False
    if cookie and cookie.strip():
        email = await get_user_email_from_cookie(cookie.strip())
        if email:
            user_svc = UserService(session)
            if await user_svc.is_algorithm_user(email):
                ds_svc = DatasetService(session)
                if await ds_svc.is_algorithm_restricted_benchmark_dataset(namespace, name, None):
                    effective_offset = 0
                    effective_limit = EVAL_MAX_ROWS
                    role_limited = True

    service = DatasetPortalService(session)
    try:
        rows_data = await service.list_rows(
            namespace, name, subset, split, effective_offset, effective_limit
        )
    except DatasetPreviewReadError as exc:
        logger.exception(
            "list_rows preview read failed: %s/%s subset=%s split=%s offset=%s limit=%s",
            namespace,
            name,
            subset,
            split,
            effective_offset,
            effective_limit,
        )
        raise HTTPException(
            status_code=500,
            detail={
                "code": 50001,
                "message": "Failed to read dataset preview rows from parquet storage",
                "details": str(exc),
                "error_type": type(exc).__name__,
            },
        ) from exc
    if rows_data is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": 40401,
                "message": f"No data found",
                "details": None,
            },
        )

    if role_limited:
        rows_data = rows_data.model_copy(update={"role_limited": True})

    return DatasetRowsResponse(code=0, message="success", data=rows_data)


@router.get("/folder_preview/tree", response_model=FolderPreviewTreeResponse)
async def get_folder_preview_tree(
    namespace: str = Query(..., description="数据集命名空间"),
    name: str = Query(..., description="数据集名称"),
    subset: str = Query(..., description="子数据集名称（subset）"),
    split: str = Query(..., description="数据分片名称"),
    session: AsyncSession = Depends(get_session),
) -> FolderPreviewTreeResponse:
    service = DatasetPortalService(session)
    tree = await service.get_folder_preview_tree(namespace, name, subset, split)
    if tree is None:
        raise HTTPException(status_code=404, detail="No folder preview available")
    return FolderPreviewTreeResponse(
        code=0,
        message="success",
        data={
            "namespace": namespace,
            "name": name,
            "config": subset,
            "split": split,
            "tree": tree,
        },
    )


@router.get("/folder_preview/file", response_model=FolderPreviewFileResponse)
async def get_folder_preview_file(
    namespace: str = Query(..., description="数据集命名空间"),
    name: str = Query(..., description="数据集名称"),
    subset: str = Query(..., description="子数据集名称（subset）"),
    split: str = Query(..., description="数据分片名称"),
    file_path: str = Query(..., description="文件相对路径"),
    session: AsyncSession = Depends(get_session),
) -> FolderPreviewFileResponse:
    service = DatasetPortalService(session)
    try:
        content = await service.get_folder_preview_file(namespace, name, subset, split, file_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if content is None:
        raise HTTPException(status_code=404, detail="No folder preview file available")
    return FolderPreviewFileResponse(
        code=0,
        message="success",
        data={
            "namespace": namespace,
            "name": name,
            "config": subset,
            "split": split,
            "file_path": file_path,
            "content": content,
        },
    )


@router.get(
    "/preview_media",
    summary="Data Studio 懒加载媒体预览",
    description=(
        "按 split 内行下标与列名，经 config.delivery_meta（含行级 overlay）拉取图片/视频/音频字节。"
        "与 list_rows 使用相同 subset/split；row_offset 与 list_rows 的 offset 语义一致（从 0 起）。"
        "算法角色且为 compass 类评测集时，仅允许 row_offset < 10。"
    ),
    responses={200: {"content": {"application/octet-stream": {}}}},
)
async def get_dataset_preview_media(
    namespace: str = Query(..., description="命名空间"),
    name: str = Query(..., description="数据集名"),
    subset: str = Query(..., description="子集 / config 名"),
    split: str = Query(..., description="split 名"),
    row_offset: int = Query(
        ...,
        ge=0,
        description="该 split 内行下标（0-based），与 list_rows 的 offset + 行号一致",
    ),
    field: str = Query(..., min_length=1, description="列名"),
    media: Optional[str] = Query(
        default=None,
        description="image | video | audio；省略时按列名与 record_profile 推断",
    ),
    array_index: int = Query(default=0, ge=0, le=512, description="列表型单元格中第几个路径"),
    cookie: Annotated[Optional[str], Header(alias="Cookie")] = None,
    session: AsyncSession = Depends(get_session),
) -> Response:
    role_limited = False
    if cookie and cookie.strip():
        email = await get_user_email_from_cookie(cookie.strip())
        if email:
            user_svc = UserService(session)
            if await user_svc.is_algorithm_user(email):
                ds_svc = DatasetService(session)
                if await ds_svc.is_algorithm_restricted_benchmark_dataset(namespace, name, None):
                    role_limited = True

    if role_limited and row_offset >= EVAL_MAX_ROWS:
        raise HTTPException(
            status_code=403,
            detail={
                "code": 40302,
                "message": "Algorithm role: media preview only for the first rows of this benchmark dataset",
            },
        )

    media_norm: Optional[str] = None
    if media is not None and str(media).strip():
        ml = str(media).strip().lower()
        if ml not in ("image", "video", "audio"):
            raise HTTPException(
                status_code=400,
                detail={"code": 40001, "message": "media must be image, video, or audio"},
            )
        media_norm = ml

    service = DatasetPortalService(session)
    try:
        result = await service.get_studio_preview_media(
            namespace,
            name,
            subset,
            split,
            row_offset,
            field,
            media_norm,
            array_index,
        )
    except ValueError as e:
        tag = str(e.args[0]) if e.args else "bad_request"
        if tag == "payload_too_large":
            raise HTTPException(
                status_code=413,
                detail={"code": 41301, "message": "Media exceeds size limit for preview"},
            ) from e
        raise HTTPException(
            status_code=400,
            detail={"code": 40002, "message": tag},
        ) from e
    except Exception as e:
        logger.exception("preview_media failed: %s/%s subset=%s", namespace, name, subset)
        raise HTTPException(
            status_code=502,
            detail={"code": 50201, "message": "Upstream media fetch failed"},
        ) from e

    if result is None:
        raise HTTPException(
            status_code=404,
            detail={"code": 40402, "message": "No preview data for this row or field"},
        )

    body, content_type = result
    return Response(content=body, media_type=content_type)


@router.get("/lineage", response_model=DatasetLineageResponse)
async def get_dataset_lineage(
    namespace: str = Query(..., description="数据集命名空间，如 nyu-mll"),
    name: str = Query(..., description="数据集名称，如 glue"),
    version: Optional[str] = Query(default=None, description="目标版本号；不传则使用最新版本"),
    max_depth: int = Query(default=5, ge=1, le=20, description="向上追溯的最大深度"),
    session: AsyncSession = Depends(get_session),
) -> DatasetLineageResponse:
    service = DatasetPortalService(session)
    data = await service.get_dataset_lineage(
        namespace=namespace,
        name=name,
        version=version,
        max_depth=max_depth,
    )
    if data is None:
        raise HTTPException(
            status_code=404,
            detail={"code": 40401, "message": "Dataset or version not found"},
        )
    return DatasetLineageResponse(code=0, message="success", data=data)

@router.get("/pipeline/tree", response_model=PipelineTreeResponse)
async def get_pipeline_tree(
    pipeline_s3_path: str = Query(..., description="代码快照 S3 路径，如 s3://pipeline_code/ns/repo/v0001"),
    path: str = Query(default="", description="当前目录相对路径，默认为根"),
    max_depth: int = Query(default=3, ge=1, le=6, description="递归深度"),
):
    service = PipelineCodeService()
    try:
        tree = await service.list_tree(
            pipeline_s3_path=pipeline_s3_path,
            path=path,
            max_depth=max_depth,
        )
        return PipelineTreeResponse(
            code=0,
            message="success",
            data={
                "pipeline_s3_path": pipeline_s3_path,
                "path": path or None,
                "tree": tree,
            },
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

@router.get("/pipeline/file", response_model=PipelineFileResponse)
async def get_pipeline_file(
    pipeline_s3_path: str = Query(..., description="代码快照 S3 路径"),
    file_path: str = Query(..., description="文件相对路径，如 main.py"),
):
    service = PipelineCodeService()
    try:
        content = await service.get_file_content(
            pipeline_s3_path=pipeline_s3_path,
            file_path=file_path,
        )
        return PipelineFileResponse(
            code=0,
            message="success",
            data={
                "pipeline_s3_path": pipeline_s3_path,
                "file_path": file_path,
                "content": content,
            },
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


async def _resolve_version_for_config(
    version_repository: DatasetVersionTbRepository,
    version,
    config: str,
    split: str,
):
    """If the resolved version has no files for config/split, fall back to
    the version whose current_config matches the config name."""
    all_configs = get_configs_list_from_all_configs(parse_json_field(version.all_configs))
    has_files = False
    for cfg in all_configs:
        if not isinstance(cfg, dict):
            continue
        if cfg.get("name") != config:
            if not (len(all_configs) == 1):
                continue
        for s in cfg.get("splits", []):
            if s.get("name") == split and (s.get("files") or s.get("data_files")):
                has_files = True
                break
        if has_files:
            break
    if not has_files:
        config_version = await version_repository.get_by_repo_id_and_current_config(
            version.repo_id, config
        )
        if config_version is not None:
            return config_version
    return version


@router.patch(
    "/repo",
    response_model=UpdateDatasetRepoResponse,
    summary="更新数据集仓库信息（如 description）",
)
async def update_dataset_repo(
    namespace: str = Query(..., description="数据集命名空间"),
    name: str = Query(..., description="数据集名称"),
    body: UpdateDatasetRepoRequest = ...,
    session: AsyncSession = Depends(get_session),
) -> UpdateDatasetRepoResponse:
    repo_repository = DatasetRepoRepository(session)
    repo = await repo_repository.get_by_namespace_repo_name(namespace, name)
    if repo is None:
        raise HTTPException(
            status_code=404,
            detail={"code": 40401, "message": "Dataset not found"},
        )
    updated = await repo_repository.update_by_id(
        repo.id, {"repo_description": body.description}
    )
    return UpdateDatasetRepoResponse(
        code=0,
        message="success",
        data={"description": (updated.repo_description if updated else body.description)},
    )


@router.get(
    "/preprocess-tokenizers",
    response_model=PreprocessTokenizerPresetsResponse,
    summary="bin 预处理可选 tokenizer 预设",
    description="白名单列表；提交预处理任务时传返回项中的 id 作为 tokenizer_preset。",
)
async def get_preprocess_tokenizer_presets() -> PreprocessTokenizerPresetsResponse:
    presets = [
        PreprocessTokenizerPresetItem(
            id=p.id,
            label=p.label,
            tokenizer_spec=p.tokenizer_spec,
            description=p.description,
            default_seq_length=p.default_seq_length,
        )
        for p in list_preprocess_tokenizer_presets()
    ]
    return PreprocessTokenizerPresetsResponse(
        code=0,
        message="success",
        data=PreprocessTokenizerPresetsData(presets=presets),
    )


@router.post(
    "/preprocess-bin",
    response_model=TriggerPreprocessBinResponse,
    summary="投递 bin/idx 预处理调度任务",
    description=(
        "调度 Compass-Tuning run_l1_tokenize.py 将 SFT 数据集转换为训练可复用的 L1 cache。"
        "Worker 异步执行：读取 split 下的 parquet/jsonl 源文件并导出原始 OpenAI JSONL → "
        "Compass L1 tokenize → 产物上传 S3 → 写回状态。"
    ),
)
async def trigger_preprocess_bin(
    body: TriggerPreprocessBinRequest,
    cookie: Annotated[Optional[str], Header(alias="Cookie")] = None,
    session: AsyncSession = Depends(get_session),
) -> TriggerPreprocessBinResponse:
    created_by = "portal:anonymous"
    if cookie and cookie.strip():
        email = await get_user_email_from_cookie(cookie.strip())
        if email:
            created_by = email
    try:
        task_name, version_id, splits_scheduled = await submit_preprocess_bin_job(
            session,
            namespace=body.namespace.strip(),
            name=body.name.strip(),
            version_seq=body.version_seq.strip(),
            tokenizer_preset=body.tokenizer_preset.strip(),
            config_name=(body.config_name or "default").strip(),
            splits=body.splits,
            seq_length=body.seq_length,
            force=bool(getattr(body, "force", False)),
            created_by=created_by,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail={"code": 40001, "message": str(e)},
        ) from e
    return TriggerPreprocessBinResponse(
        code=0,
        message="success",
        data=TriggerPreprocessBinResult(
            task_name=task_name,
            version_id=version_id,
            splits_scheduled=splits_scheduled,
        ),
    )


@router.post(
    "/preprocess-bin/delete",
    response_model=DeletePreprocessBinArtifactResponse,
    summary="软删除单条 bin/idx 预处理缓存记录",
    description=(
        "只把 dataset_versions_tb.preprocess_artifacts 中对应 artifact 标记为 deleted；"
        "不会删除 S3 文件。后续详情页和实验缓存匹配均不会再使用 deleted artifact。"
    ),
)
async def delete_preprocess_bin_artifact(
    body: DeletePreprocessBinArtifactRequest,
    cookie: Annotated[Optional[str], Header(alias="Cookie")] = None,
    session: AsyncSession = Depends(get_session),
) -> DeletePreprocessBinArtifactResponse:
    deleted_by = "portal:anonymous"
    if cookie and cookie.strip():
        email = await get_user_email_from_cookie(cookie.strip())
        if email:
            deleted_by = email
    try:
        result = await soft_delete_preprocess_bin_artifact(
            session,
            namespace=body.namespace.strip(),
            name=body.name.strip(),
            version_seq=body.version_seq.strip(),
            cache_key=body.cache_key.strip(),
            deleted_by=deleted_by,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail={"code": 40001, "message": str(e)},
        ) from e
    return DeletePreprocessBinArtifactResponse(
        code=0,
        message="success",
        data=DeletePreprocessBinArtifactResult(**result),
    )


@router.get(
    "/sft-stats",
    response_model=SftStatsResponse,
    summary="SFT 数据集统计",
    description="从 DB 读取已缓存的 SFT 统计数据。若尚未计算，返回 data=null，需通过 backfill 触发计算。",
)
async def get_sft_stats(
    namespace: str = Query(..., description="数据集命名空间"),
    name: str = Query(..., description="数据集名称"),
    config: str = Query(default="default", description="Config 名称"),
    split: str = Query(default="train", description="Split 名称"),
    version_seq: Optional[str] = Query(default=None, description="版本号，不指定则使用最新版本"),
    session: AsyncSession = Depends(get_session),
) -> SftStatsResponse:
    repo_repository = DatasetRepoRepository(session)
    version_repository = DatasetVersionTbRepository(session)

    repo = await repo_repository.get_by_namespace_repo_name(namespace, name)
    if repo is None:
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "Dataset not found"})

    if version_seq:
        version = await version_repository.get_by_repo_version_seq(repo.id, version_seq)
    else:
        version = await version_repository.get_latest_by_repo_id(repo.id)
    if version is None:
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "Version not found"})

    version = await _resolve_version_for_config(version_repository, version, config, split)

    cache_key = f"{config}:{split}"
    cached_report: Optional[Dict[str, Any]] = getattr(version, "sft_stats_report", None)
    if isinstance(cached_report, dict) and cache_key in cached_report:
        try:
            data = SftStatsData.model_validate(cached_report[cache_key])
            return SftStatsResponse(code=0, message="success", data=data)
        except Exception:
            pass

    return SftStatsResponse(
        code=0,
        message="Statistics not computed yet. Please trigger backfill first.",
        data=None,
    )


@router.get(
    "/language-report",
    summary="语种检测报告",
    description="从 DB 读取 FastText 语种检测结果。若尚未计算，返回 data=null。",
)
async def get_language_report(
    namespace: str = Query(..., description="数据集命名空间"),
    name: str = Query(..., description="数据集名称"),
    config: str = Query(default="default", description="Config 名称"),
    split: str = Query(default="train", description="Split 名称"),
    version_seq: Optional[str] = Query(default=None, description="版本号，不指定则使用最新版本"),
    session: AsyncSession = Depends(get_session),
):
    repo_repository = DatasetRepoRepository(session)
    version_repository = DatasetVersionTbRepository(session)

    repo = await repo_repository.get_by_namespace_repo_name(namespace, name)
    if repo is None:
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "Dataset not found"})

    if version_seq:
        version = await version_repository.get_by_repo_version_seq(repo.id, version_seq)
    else:
        version = await version_repository.get_latest_by_repo_id(repo.id)
    if version is None:
        raise HTTPException(status_code=404, detail={"code": 40401, "message": "Version not found"})

    version = await _resolve_version_for_config(version_repository, version, config, split)

    cache_key = f"{config}:{split}"
    report: Optional[Dict[str, Any]] = getattr(version, "language_report", None)
    if isinstance(report, dict) and cache_key in report:
        return {"code": 0, "message": "success", "data": report[cache_key]}

    return {"code": 0, "message": "Language report not computed yet.", "data": None}


# ---------------------------------------------------------------------------
# SFT Dashboard (aggregated view)
# ---------------------------------------------------------------------------

_EXCLUDED_STORAGE_MODES = {"hdfs_reference", "ais_reference"}
_LENGTH_BOUNDARIES_LABELS = [
    "0-50", "50-100", "100-200", "200-500", "500-1000",
    "1000-2000", "2000-5000", "5000-10000", "10000-20000", "20000-50000", "50000+",
]


def _empty_bucket_map() -> Dict[str, int]:
    return {label: 0 for label in _LENGTH_BOUNDARIES_LABELS}


async def _collect_sft_dashboard(session: AsyncSession) -> SftDashboardData:
    from sqlalchemy import select as sa_select, or_
    from app.infra.db.models.dataset_repo import DatasetRepo as DatasetRepoModel

    stmt = sa_select(DatasetRepoModel).where(
        DatasetRepoModel.repo_source == "compass",
        or_(
            DatasetRepoModel.storage_mode.is_(None),
            DatasetRepoModel.storage_mode.notin_(_EXCLUDED_STORAGE_MODES),
        ),
    )
    result = await session.execute(stmt)
    repos = result.scalars().all()
    if not repos:
        return _empty_dashboard()

    repo_map = {r.id: r for r in repos}
    version_repository = DatasetVersionTbRepository(session)
    latest_versions = await version_repository.get_latest_versions_for_repo_ids(
        list(repo_map.keys())
    )

    items: List[SftDashboardItem] = []
    agg_turn_hist: Dict[str, int] = {"1": 0, "2-5": 0, "6-10": 0, "10+": 0}
    agg_input_char = _empty_bucket_map()
    agg_output_char = _empty_bucket_map()
    agg_input_tok = _empty_bucket_map()
    agg_output_tok = _empty_bucket_map()
    total_samples = 0
    total_input_tokens = 0
    total_output_tokens = 0
    dataset_names: set[str] = set()

    agg_lang_input: Dict[str, int] = {}
    agg_lang_output: Dict[str, int] = {}
    agg_lang_input_samples = 0
    agg_lang_output_samples = 0
    agg_lang_input_skipped_short = 0
    agg_lang_input_skipped_low_conf = 0
    agg_lang_output_skipped_short = 0
    agg_lang_output_skipped_low_conf = 0

    for repo_id, version in latest_versions.items():
        scene = getattr(version, "scene", None) or ""
        if scene.strip().lower() != "sft":
            continue
        report = getattr(version, "sft_stats_report", None)
        if not isinstance(report, dict) or not report:
            continue
        repo = repo_map.get(repo_id)
        if repo is None:
            continue

        dataset_names.add(f"{repo.namespace}/{repo.repo_name}")

        all_cfgs = get_configs_list_from_all_configs(
            parse_json_field(version.all_configs)
        )
        valid_keys: set[str] = set()
        for cfg in all_cfgs:
            cn = cfg.get("name", "default") if isinstance(cfg, dict) else "default"
            for sp in (cfg.get("splits") or []) if isinstance(cfg, dict) else []:
                sn = sp.get("name", "default") if isinstance(sp, dict) else "default"
                valid_keys.add(f"{cn}:{sn}")

        meta = getattr(version, "metadata_json", None)
        if not isinstance(meta, dict):
            meta = {}
        version_modalities = meta.get("modalities") or []
        if not isinstance(version_modalities, list):
            version_modalities = []

        lang_report_raw = getattr(version, "language_report", None)
        lang_report: Dict[str, Any] = dict(lang_report_raw) if isinstance(lang_report_raw, dict) else {}

        for cache_key, stats_dict in report.items():
            if not isinstance(stats_dict, dict):
                continue
            if valid_keys and cache_key not in valid_keys:
                continue
            parts = cache_key.split(":", 1)
            cfg_name = parts[0] if len(parts) >= 1 else "default"
            split_name = parts[1] if len(parts) >= 2 else "default"

            ts = stats_dict.get("token_stats", {})
            td = stats_dict.get("turn_distribution", {})
            ld = stats_dict.get("length_distribution", {})
            item_input_tok = [LengthDistributionBucket(range_label=b["range_label"], count=b["count"]) for b in ld.get("input_token_buckets", []) if isinstance(b, dict)]
            item_output_tok = [LengthDistributionBucket(range_label=b["range_label"], count=b["count"]) for b in ld.get("output_token_buckets", []) if isinstance(b, dict)]
            item_input_char = [LengthDistributionBucket(range_label=b["range_label"], count=b["count"]) for b in ld.get("input_char_buckets", []) if isinstance(b, dict)]
            item_output_char = [LengthDistributionBucket(range_label=b["range_label"], count=b["count"]) for b in ld.get("output_char_buckets", []) if isinstance(b, dict)]

            item_lang_input_dist: Dict[str, int] = {}
            item_lang_output_dist: Dict[str, int] = {}
            item_lang_in_samples = 0
            item_lang_out_samples = 0
            item_lang_in_skip_short = 0
            item_lang_in_skip_low = 0
            item_lang_out_skip_short = 0
            item_lang_out_skip_low = 0
            lang_entry = lang_report.get(cache_key)
            if isinstance(lang_entry, dict):
                for side_key, (item_dist, agg_dist) in (
                    ("input", (item_lang_input_dist, agg_lang_input)),
                    ("output", (item_lang_output_dist, agg_lang_output)),
                ):
                    side = lang_entry.get(side_key, {})
                    if not isinstance(side, dict):
                        continue
                    for lc, cnt in (side.get("distribution") or {}).items():
                        if isinstance(cnt, int):
                            item_dist[lc] = item_dist.get(lc, 0) + cnt
                            agg_dist[lc] = agg_dist.get(lc, 0) + cnt
                if isinstance(lang_entry.get("input"), dict):
                    inp = lang_entry["input"]
                    item_lang_in_samples = inp.get("sample_count", 0)
                    item_lang_in_skip_short = inp.get("skipped_short", 0)
                    item_lang_in_skip_low = inp.get("skipped_low_confidence", 0)
                    agg_lang_input_samples += item_lang_in_samples
                    agg_lang_input_skipped_short += item_lang_in_skip_short
                    agg_lang_input_skipped_low_conf += item_lang_in_skip_low
                if isinstance(lang_entry.get("output"), dict):
                    out = lang_entry["output"]
                    item_lang_out_samples = out.get("sample_count", 0)
                    item_lang_out_skip_short = out.get("skipped_short", 0)
                    item_lang_out_skip_low = out.get("skipped_low_confidence", 0)
                    agg_lang_output_samples += item_lang_out_samples
                    agg_lang_output_skipped_short += item_lang_out_skip_short
                    agg_lang_output_skipped_low_conf += item_lang_out_skip_low

            items.append(SftDashboardItem(
                namespace=repo.namespace,
                name=repo.repo_name,
                config=cfg_name,
                split=split_name,
                total_samples=stats_dict.get("total_samples", 0),
                total_input_tokens=ts.get("total_input_tokens", 0),
                total_output_tokens=ts.get("total_output_tokens", 0),
                avg_input_tokens=ts.get("avg_input_tokens", 0),
                avg_output_tokens=ts.get("avg_output_tokens", 0),
                schema_format=stats_dict.get("schema_format"),
                modalities=version_modalities,
                created_by=getattr(version, "created_by", None),
                version_date=version.created_at,
                turn_histogram=td.get("histogram", {}),
                input_token_buckets=item_input_tok,
                output_token_buckets=item_output_tok,
                input_char_buckets=item_input_char,
                output_char_buckets=item_output_char,
                input_lang_distribution=item_lang_input_dist,
                output_lang_distribution=item_lang_output_dist,
                lang_input_samples=item_lang_in_samples,
                lang_output_samples=item_lang_out_samples,
                lang_input_skipped_short=item_lang_in_skip_short,
                lang_input_skipped_low_conf=item_lang_in_skip_low,
                lang_output_skipped_short=item_lang_out_skip_short,
                lang_output_skipped_low_conf=item_lang_out_skip_low,
            ))

            total_samples += stats_dict.get("total_samples", 0)
            total_input_tokens += ts.get("total_input_tokens", 0)
            total_output_tokens += ts.get("total_output_tokens", 0)

            for k, v in td.get("histogram", {}).items():
                agg_turn_hist[k] = agg_turn_hist.get(k, 0) + v

            for b in ld.get("input_char_buckets", []):
                agg_input_char[b["range_label"]] = agg_input_char.get(b["range_label"], 0) + b["count"]
            for b in ld.get("output_char_buckets", []):
                agg_output_char[b["range_label"]] = agg_output_char.get(b["range_label"], 0) + b["count"]
            for b in ld.get("input_token_buckets", []):
                agg_input_tok[b["range_label"]] = agg_input_tok.get(b["range_label"], 0) + b["count"]
            for b in ld.get("output_token_buckets", []):
                agg_output_tok[b["range_label"]] = agg_output_tok.get(b["range_label"], 0) + b["count"]

    total_turns = sum(agg_turn_hist.values())
    weighted_sum = (
        agg_turn_hist.get("1", 0) * 1
        + agg_turn_hist.get("2-5", 0) * 3
        + agg_turn_hist.get("6-10", 0) * 8
        + agg_turn_hist.get("10+", 0) * 15
    )

    turn_dist = TurnDistribution(
        histogram=agg_turn_hist,
        mean=int(round(weighted_sum / total_turns)) if total_turns else 0,
        median=1 if agg_turn_hist.get("1", 0) >= total_turns / 2 else 3,
        p95=10 if agg_turn_hist.get("10+", 0) > total_turns * 0.05 else 5,
        max_turns=15 if agg_turn_hist.get("10+", 0) > 0 else (
            10 if agg_turn_hist.get("6-10", 0) > 0 else (
                5 if agg_turn_hist.get("2-5", 0) > 0 else 1
            )
        ),
    )

    def _to_buckets(m: Dict[str, int]) -> List[LengthDistributionBucket]:
        return [LengthDistributionBucket(range_label=k, count=v) for k, v in m.items()]

    length_dist = TextLengthDistribution(
        input_char_buckets=_to_buckets(agg_input_char),
        output_char_buckets=_to_buckets(agg_output_char),
        input_token_buckets=_to_buckets(agg_input_tok),
        output_token_buckets=_to_buckets(agg_output_tok),
    )

    has_any_lang = agg_lang_input_samples > 0 or agg_lang_output_samples > 0
    lang_dist: Optional[LanguageDashboardDistribution] = None
    if has_any_lang:
        lang_dist = LanguageDashboardDistribution(
            input=LanguageDashboardSide(
                sample_count=agg_lang_input_samples,
                skipped_short=agg_lang_input_skipped_short,
                skipped_low_confidence=agg_lang_input_skipped_low_conf,
                distribution=agg_lang_input,
            ),
            output=LanguageDashboardSide(
                sample_count=agg_lang_output_samples,
                skipped_short=agg_lang_output_skipped_short,
                skipped_low_confidence=agg_lang_output_skipped_low_conf,
                distribution=agg_lang_output,
            ),
        )

    return SftDashboardData(
        total_datasets=len(dataset_names),
        total_samples=total_samples,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        turn_distribution=turn_dist,
        length_distribution=length_dist,
        language_distribution=lang_dist,
        items=items,
    )


def _empty_dashboard() -> SftDashboardData:
    def _zero_buckets() -> List[LengthDistributionBucket]:
        return [LengthDistributionBucket(range_label=lb, count=0) for lb in _LENGTH_BOUNDARIES_LABELS]

    return SftDashboardData(
        total_datasets=0,
        total_samples=0,
        total_input_tokens=0,
        total_output_tokens=0,
        turn_distribution=TurnDistribution(
            histogram={"1": 0, "2-5": 0, "6-10": 0, "10+": 0},
            mean=0, median=0, p95=0, max_turns=0,
        ),
        length_distribution=TextLengthDistribution(
            input_char_buckets=_zero_buckets(),
            output_char_buckets=_zero_buckets(),
            input_token_buckets=_zero_buckets(),
            output_token_buckets=_zero_buckets(),
        ),
        items=[],
    )


@router.get(
    "/sft-dashboard",
    response_model=SftDashboardResponse,
    summary="SFT Dashboard",
    description="聚合所有 SFT 数据集的统计数据，返回汇总 KPI + 轮次/长度分布 + 明细表。",
)
async def get_sft_dashboard(
    session: AsyncSession = Depends(get_session),
) -> SftDashboardResponse:
    try:
        data = await _collect_sft_dashboard(session)
        return SftDashboardResponse(code=0, message="success", data=data)
    except Exception as e:
        logger.exception("Failed to collect SFT dashboard")
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# SFT Stats Backfill — batch insert scheduled tasks for all qualifying datasets
# ---------------------------------------------------------------------------

@router.post(
    "/sft-stats/backfill",
    response_model=SftBackfillResponse,
    summary="回填数据集分析任务",
    description=(
        "扫描所有符合条件的 compass 数据集，为缺少 SFT stats / 语言检测的版本"
        "批量插入 dataset_analysis.run 一次性调度任务。立即返回，任务由 task scheduler 异步执行。"
    ),
)
async def trigger_sft_backfill(
    background_tasks: BackgroundTasks,
    limit: Optional[int] = Query(default=None, ge=1, description="最多插入的任务数量，不传则不限制"),
    repo_id: Optional[int] = Query(default=None, description="指定单个 repo ID，只回填该数据集"),
    session: AsyncSession = Depends(get_session),
) -> SftBackfillResponse:
    from sqlalchemy import select as sa_select, or_, func
    from app.infra.db.models.dataset_repo import DatasetRepo as DatasetRepoModel

    _BACKFILL_EXCLUDED = {"hdfs_reference", "ais_reference", "hive_reference"}

    if repo_id:
        stmt = sa_select(func.count()).select_from(DatasetRepoModel).where(
            DatasetRepoModel.id == repo_id,
        )
    else:
        stmt = sa_select(func.count()).select_from(DatasetRepoModel).where(
            DatasetRepoModel.repo_source == "compass",
            or_(
                DatasetRepoModel.storage_mode.is_(None),
                DatasetRepoModel.storage_mode.notin_(_BACKFILL_EXCLUDED),
            ),
        )
    result = await session.execute(stmt)
    total = result.scalar() or 0

    background_tasks.add_task(
        _backfill_insert_analysis_tasks, _BACKFILL_EXCLUDED,
        max_tasks=limit, target_repo_id=repo_id,
    )

    return SftBackfillResponse(
        code=0,
        message="success",
        data={"status": "started", "total_repos": total, "limit": limit, "repo_id": repo_id},
    )


async def _backfill_insert_analysis_tasks(
    excluded_storage_modes: set,
    *,
    max_tasks: Optional[int] = None,
    target_repo_id: Optional[int] = None,
) -> None:
    """Scan qualifying repos and insert one-time scheduled tasks for uncached analyses."""
    import time as _time
    from sqlalchemy import select as sa_select, or_
    from app.infra.db.models.dataset_repo import DatasetRepo as DatasetRepoModel
    from app.services.task_scheduler_service import ScheduledTaskService

    t_total = _time.monotonic()

    t0 = _time.monotonic()
    async with AsyncSessionLocal() as session:
        if target_repo_id:
            stmt = sa_select(DatasetRepoModel).where(DatasetRepoModel.id == target_repo_id)
        else:
            stmt = sa_select(DatasetRepoModel).where(
                DatasetRepoModel.repo_source == "compass",
                or_(
                    DatasetRepoModel.storage_mode.is_(None),
                    DatasetRepoModel.storage_mode.notin_(excluded_storage_modes),
                ),
            )
        result = await session.execute(stmt)
        repos = result.scalars().all()
        repo_map = {r.id: r for r in repos}
        t_repos = _time.monotonic()
        logger.info("[backfill] loaded %d repos in %.0fms", len(repos), (t_repos - t0) * 1000)

        version_repository = DatasetVersionTbRepository(session)
        all_versions_by_repo = await version_repository.list_versions_for_repo_ids_bounded(
            list(repo_map.keys()),
            limit_per_repo=100,
            max_total=5000,
        )
        t_versions = _time.monotonic()
        total_versions = sum(len(v) for v in all_versions_by_repo.values())
        logger.info("[backfill] loaded %d versions across %d repos in %.0fms",
                    total_versions, len(all_versions_by_repo), (t_versions - t_repos) * 1000)

        latest_by_repo = await version_repository.get_latest_versions_for_repo_ids(
            list(repo_map.keys())
        )
        latest_vid_by_repo: Dict[int, int] = {
            rid: v.id for rid, v in latest_by_repo.items()
        }
        t_latest = _time.monotonic()
        logger.info("[backfill] loaded latest versions for %d repos in %.0fms",
                    len(latest_vid_by_repo), (t_latest - t_versions) * 1000)

    t_db_done = _time.monotonic()
    logger.info("[backfill] DB queries total: %.0fms", (t_db_done - t0) * 1000)

    inserted_full = 0
    inserted_lang = 0
    skipped = 0
    total_inserted = 0
    from app.infra.dataset_background_environment import scheduled_task_write_env_tag

    _env_tag = scheduled_task_write_env_tag()
    t_scan = _time.monotonic()

    _reached_limit = False
    for repo_id, versions in all_versions_by_repo.items():
        if _reached_limit:
            break
        repo = repo_map.get(repo_id)
        if not repo or not versions:
            continue
        for version in versions:
            if _reached_limit:
                break
            version_scene = (getattr(version, "scene", None) or "").strip().lower()
            if version_scene != "sft":
                continue
            all_configs = get_configs_list_from_all_configs(
                parse_json_field(version.all_configs)
            )
            existing_sft: Dict[str, Any] = (
                dict(version.sft_stats_report) if isinstance(version.sft_stats_report, dict) else {}
            )
            existing_lang: Dict[str, Any] = (
                dict(version.language_report) if isinstance(getattr(version, "language_report", None), dict) else {}
            )
            for cfg in all_configs:
                if not isinstance(cfg, dict):
                    continue
                cfg_name = cfg.get("name", "default")

                splits_need_full: List[str] = []
                splits_need_lang: List[str] = []
                split_rows_map: Dict[str, int] = {}
                for sp in cfg.get("splits", []):
                    split_name = sp.get("name", "default")
                    cache_key = f"{cfg_name}:{split_name}"
                    sp_rows = sp.get("num_rows") or sp.get("num_examples") or 0
                    try:
                        split_rows_map[split_name] = int(sp_rows)
                    except (TypeError, ValueError):
                        split_rows_map[split_name] = 0
                    has_sft = cache_key in existing_sft
                    has_lang = cache_key in existing_lang
                    if has_sft and has_lang:
                        skipped += 1
                    elif has_sft and not has_lang:
                        splits_need_lang.append(split_name)
                    else:
                        splits_need_full.append(split_name)

                base_payload = {
                    "version_id": version.id,
                    "repo_id": repo_id,
                    "namespace": repo.namespace,
                    "repo_name": repo.repo_name,
                    "config_name": cfg_name,
                    "scene": getattr(version, "scene", None),
                    "schema_format": getattr(version, "schema_format", None),
                    "version_seq": getattr(version, "version_seq", None),
                }

                if splits_need_full:
                    est_rows_full = sum(split_rows_map.get(s, 0) for s in splits_need_full)
                    task_name = f"SFT-{repo.namespace}-{repo.repo_name}-{version.id}-{cfg_name}"
                    try:
                        async with AsyncSessionLocal() as ws:
                            svc = ScheduledTaskService(ws)
                            created = await svc.submit_task(
                                task_name=task_name,
                                task_function="dataset_analysis.run",
                                task_type="dataset_sft_analysis",
                                description=f"Backfill {repo.namespace}/{repo.repo_name} config={cfg_name}",
                                task_payload={**base_payload, "splits": splits_need_full, "estimated_rows": est_rows_full},
                                timeout_seconds=90,
                                env_tag=_env_tag,
                                created_by="system:backfill",
                                skip_if_succeeded=True,
                            )
                            await ws.commit()
                        if created:
                            inserted_full += 1
                            total_inserted += 1
                    except Exception:
                        logger.exception("[backfill] failed to insert full task %s", task_name)

                if max_tasks and total_inserted >= max_tasks:
                    _reached_limit = True
                    break

                is_latest = version.id == latest_vid_by_repo.get(repo_id)
                if splits_need_lang and is_latest:
                    est_rows_lang = sum(split_rows_map.get(s, 0) for s in splits_need_lang)
                    task_name = f"LANG-{repo.namespace}-{repo.repo_name}-{version.id}-{cfg_name}"
                    try:
                        async with AsyncSessionLocal() as ws:
                            svc = ScheduledTaskService(ws)
                            created = await svc.submit_task(
                                task_name=task_name,
                                task_function="dataset_language_detection.run",
                                task_type="dataset_language_detection",
                                description=f"Lang detect {repo.namespace}/{repo.repo_name} config={cfg_name}",
                                task_payload={**base_payload, "splits": splits_need_lang, "estimated_rows": est_rows_lang},
                                timeout_seconds=90,
                                env_tag=_env_tag,
                                created_by="system:backfill",
                            )
                            await ws.commit()
                        if created:
                            inserted_lang += 1
                            total_inserted += 1
                    except Exception:
                        logger.exception("[backfill] failed to insert lang task %s", task_name)

                if max_tasks and total_inserted >= max_tasks:
                    _reached_limit = True
                    break

    t_end = _time.monotonic()
    logger.info(
        "[backfill] done: inserted_full=%d inserted_lang=%d skipped=%d | "
        "db_query=%.1fs task_insert=%.1fs total=%.1fs",
        inserted_full, inserted_lang, skipped,
        t_db_done - t0, t_end - t_scan, t_end - t_total,
    )
