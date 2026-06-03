"""Experiment resource statistics for the Resource Status dashboard."""
import asyncio
import json
import logging
import math
import re
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Dict, Optional, Sequence

import httpx
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.config import settings
from app.infra.db.models.compass_team import CompassTeam, CompassTeamQuota
from app.infra.db.models.experiment_run import (
    EXPERIMENT_RUN_TS_SENTINEL,
    ExperimentRun,
    ExperimentRunStatus,
)
from app.infra.db.models.user import User
from app.services.current_resource import (
    extract_realtime_jobs_total,
    extract_gpu_metric,
    extract_gpu_number_request_daily_values,
    extract_run_queue_total,
    extract_statistics_daily_values,
    get_realtime_jobs,
    get_run_queues,
    get_statistics,
    get_statistics_current,
)

logger = logging.getLogger(__name__)

_SG_TIMEZONE = timezone(timedelta(hours=8))
_EXPERIMENT_GPU_PROJECT_ID = 100476
_EXPERIMENT_GPU_NAMESPACE = f"aip-svc-{_EXPERIMENT_GPU_PROJECT_ID}"
_EXPERIMENT_PROJECT_STAGE = "Experiments"
_RESOURCE_STAGES: tuple[str, ...] = ("Pretrain", "SFT", "RL")
_REAL_EXPERIMENT_STAGES: tuple[str, ...] = _RESOURCE_STAGES
_EXPERIMENT_INSTANT_USAGE_STAGES: tuple[str, ...] = ("SFT", "RL")
_PROMQL_PREFIX_CHUNK_SIZE = 50

_EXPERIMENT_GPU_ACTIVITY_METRICS: tuple[dict[str, str], ...] = (
    {
        "key": "daily_utilization",
        "title": "GPU Utilization",
        "metric_name": "DCGM_FI_PROF_GR_ENGINE_ACTIVE",
    },
    {
        "key": "sm_activity",
        "title": "SM Active",
        "metric_name": "DCGM_FI_PROF_SM_ACTIVE",
    },
    {
        "key": "tensor_core_activity",
        "title": "Tensor Core Active",
        "metric_name": "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
    },
    {
        "key": "dram_activity",
        "title": "DRAM Active",
        "metric_name": "DCGM_FI_PROF_DRAM_ACTIVE",
    },
)


def _num(value: Any, default: float = 0.0) -> float:
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return default
    return value_float if math.isfinite(value_float) else default


def _round_metric(value: float, digits: int = 3) -> float:
    return round(value, digits)


def _normalize_range(start_date: Optional[date], end_date: Optional[date], days: int) -> tuple[date, date, datetime]:
    now = datetime.now(_SG_TIMEZONE)
    if start_date is None or end_date is None:
        bounded_days = max(1, min(days, 90))
        end_date = now.date()
        start_date = end_date - timedelta(days=bounded_days - 1)
    if start_date > end_date:
        start_date, end_date = end_date, start_date
    if end_date > now.date():
        end_date = now.date()
    if start_date > end_date:
        start_date = end_date
    return start_date, end_date, now


def _date_windows(start_date: date, end_date: date, now: datetime) -> list[tuple[date, datetime, datetime]]:
    windows: list[tuple[date, datetime, datetime]] = []
    cursor = start_date
    today = now.date()
    while cursor <= end_date:
        start_dt = datetime.combine(cursor, time.min, tzinfo=_SG_TIMEZONE)
        end_dt = datetime.combine(cursor, time(23, 59, 59), tzinfo=_SG_TIMEZONE)
        if cursor == today:
            end_dt = min(end_dt, now)
        if start_dt <= end_dt:
            windows.append((cursor, start_dt, end_dt))
        cursor += timedelta(days=1)
    return windows


def _duration_hours(start: datetime, end: datetime) -> float:
    return _round_metric(max(0.0, (end - start).total_seconds() / 3600), 3)


def _promql_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _normalize_lookup_key(value: Any) -> str:
    return str(value or "").strip().lower()


def _normalize_team_key(value: Any) -> str:
    return re.sub(r"[\s_-]+", "", str(value or "").strip()).upper()


def _team_to_stage(value: Any) -> Optional[str]:
    normalized = _normalize_team_key(value)
    if not normalized:
        return None
    if normalized in {"PRETRAIN", "PRETRAINING", "LLMPRETRAIN"}:
        return "Pretrain"
    if "SFT" in normalized:
        return "SFT"
    if normalized in {"RL", "LLMRL", "RLHF"} or normalized.startswith("RL") or normalized.endswith("RL"):
        return "RL"
    return None


def _is_pending_datetime(value: Optional[datetime]) -> bool:
    if value is None:
        return True
    naive = value.replace(tzinfo=None) if value.tzinfo else value
    return naive <= EXPERIMENT_RUN_TS_SENTINEL


def _as_sg_datetime(value: Optional[datetime]) -> Optional[datetime]:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=_SG_TIMEZONE)
    return value.astimezone(_SG_TIMEZONE)


def _parse_run_metadata(run: ExperimentRun) -> dict[str, Any]:
    raw = run.experiment_run_metadata
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("Failed to parse experiment_run_metadata for run_id=%s", run.id)
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _run_requested_gpu(run: ExperimentRun) -> float:
    metadata = _parse_run_metadata(run)
    gpu_num = _num(metadata.get("gpu_num"))
    instances = _num(metadata.get("instances"), 1.0)
    if gpu_num <= 0 or instances <= 0:
        return 0.0
    return gpu_num * instances


def _run_effective_end(run: ExperimentRun, now: datetime) -> Optional[datetime]:
    completed_at = _as_sg_datetime(run.completed_at)
    if completed_at is not None and not _is_pending_datetime(run.completed_at):
        return completed_at
    if int(run.experiment_run_status) == int(ExperimentRunStatus.RUNNING):
        return now
    return None


def _run_execution_window(run: ExperimentRun, now: datetime) -> tuple[Optional[datetime], Optional[datetime]]:
    if _is_pending_datetime(run.started_at):
        return None, None
    started_at = _as_sg_datetime(run.started_at)
    effective_end = _run_effective_end(run, now)
    if started_at is None or effective_end is None or effective_end <= started_at:
        return started_at, None
    return started_at, effective_end


def _run_overlaps_range(
    run: ExperimentRun,
    *,
    range_start: datetime,
    range_end: datetime,
    now: datetime,
) -> bool:
    started_at, effective_end = _run_execution_window(run, now)
    if started_at is None or effective_end is None:
        return False
    return max(started_at, range_start) < min(effective_end, range_end)


def _run_gpu_duration_seconds(
    run: ExperimentRun,
    *,
    range_start: datetime,
    range_end: datetime,
    now: datetime,
) -> int:
    request_gpu = _run_requested_gpu(run)
    if request_gpu <= 0:
        return 0
    started_at, effective_end = _run_execution_window(run, now)
    if started_at is None or effective_end is None:
        return 0
    overlap_start = max(started_at, range_start)
    overlap_end = min(effective_end, range_end)
    if overlap_end <= overlap_start:
        return 0
    return int(round((overlap_end - overlap_start).total_seconds() * request_gpu))


def _run_daily_requested_gpu_seconds(
    run: ExperimentRun,
    *,
    windows: Sequence[tuple[date, datetime, datetime]],
    now: datetime,
) -> dict[date, float]:
    request_gpu = _run_requested_gpu(run)
    if request_gpu <= 0:
        return {}
    started_at, effective_end = _run_execution_window(run, now)
    if started_at is None or effective_end is None or effective_end <= started_at:
        return {}

    result: dict[date, float] = {}
    for day, window_start, window_end in windows:
        overlap_start = max(started_at, window_start)
        overlap_end = min(effective_end, window_end)
        if overlap_end <= overlap_start:
            continue
        result[day] = (overlap_end - overlap_start).total_seconds() * request_gpu
    return result


def _run_pod_prefix(run: ExperimentRun) -> Optional[str]:
    run_name = str(run.experiment_run_name or "").strip().lower()
    run_name = re.sub(r"[^a-z0-9-]+", "-", run_name)
    run_name = re.sub(r"-+", "-", run_name).strip("-")
    if not run_name:
        return None
    ais_run_id = str(run.ais_experiment_run_id or "").strip()
    if ais_run_id and not run_name.endswith(f"-{ais_run_id}"):
        return f"{run_name}-{ais_run_id}"
    return run_name


def _promql_regex_any_prefix(prefixes: Sequence[str]) -> str:
    escaped = [re.escape(prefix) for prefix in sorted({prefix for prefix in prefixes if prefix})]
    if not escaped:
        return ""
    if len(escaped) == 1:
        return _promql_string(f"{escaped[0]}.*")
    return _promql_string(f"({'|'.join(escaped)}).*")


def build_experiment_gpu_activity_query(metric_name: str, namespace: str, pod_prefixes: Sequence[str]) -> str:
    pod_regex = _promql_regex_any_prefix(pod_prefixes)
    if not pod_regex:
        return ""
    return (
        f'{metric_name}{{'
        f'namespace="{_promql_string(namespace)}",'
        f'pod=~"{pod_regex}"'
        f'}} * 100'
    )


def build_experiment_project_gpu_activity_query(metric_name: str, namespace: str) -> str:
    return f'avg({metric_name}{{namespace="{_promql_string(namespace)}"}}) * 100'


def _activity_step_for_range(range_seconds: int) -> int:
    if range_seconds <= 6 * 3600:
        return 60
    if range_seconds <= 24 * 3600:
        return 120
    if range_seconds <= 7 * 24 * 3600:
        return 600
    if range_seconds <= 30 * 24 * 3600:
        return 1800
    return 3600


def _chunked(items: Sequence[str], size: int = _PROMQL_PREFIX_CHUNK_SIZE) -> list[list[str]]:
    return [list(items[index:index + size]) for index in range(0, len(items), size)]


def _empty_daily_points(windows: Sequence[tuple[date, datetime, datetime]]) -> list[Dict[str, Any]]:
    return [
        {
            "date": day.isoformat(),
            "value": 0.0,
            "duration_hours": _duration_hours(window_start, window_end),
        }
        for day, window_start, window_end in windows
    ]


def _daily_points_from_date_values(
    values_by_date: dict[date, float],
    windows: Sequence[tuple[date, datetime, datetime]],
) -> list[Dict[str, Any]]:
    return [
        {
            "date": day.isoformat(),
            "value": _num(values_by_date.get(day)),
            "duration_hours": _duration_hours(window_start, window_end),
        }
        for day, window_start, window_end in windows
    ]


def _parse_ais_statistics_datetime(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_SG_TIMEZONE)
    return parsed.astimezone(_SG_TIMEZONE)


def _finite_float(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _iter_typed_statistics_points(payload: Dict[str, Any]) -> list[tuple[datetime, str, float]]:
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return []

    points: list[tuple[datetime, str, float]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_type = str(row.get("type") or "").strip()
        series = row.get("series")
        if not isinstance(series, list):
            continue
        for point in series:
            if not isinstance(point, dict):
                continue
            point_time = _parse_ais_statistics_datetime(point.get("date"))
            point_type = str(point.get("type") or row_type).strip()
            value = _finite_float(point.get("value"))
            if point_time is None or not point_type or value is None:
                continue
            points.append((point_time, point_type, value))
    return points


def _daily_statistics_values_by_type(payload: Dict[str, Any], metric_type: str) -> dict[date, float]:
    grouped: dict[date, list[float]] = {}
    for point_time, point_type, value in _iter_typed_statistics_points(payload):
        if point_type != metric_type:
            continue
        grouped.setdefault(point_time.date(), []).append(max(0.0, value))

    return {
        day: _round_metric(sum(values) / len(values), 2)
        for day, values in grouped.items()
        if values
    }


def _daily_gpu_memory_utilization_values(payload: Dict[str, Any]) -> dict[date, float]:
    usage_by_time: dict[datetime, float] = {}
    request_by_time: dict[datetime, float] = {}

    for point_time, point_type, value in _iter_typed_statistics_points(payload):
        if point_type == "gpu_memory_usage":
            usage_by_time[point_time] = max(0.0, value)
        elif point_type == "gpu_memory_request":
            request_by_time[point_time] = max(0.0, value)

    grouped: dict[date, list[float]] = {}
    for point_time, usage in usage_by_time.items():
        request = request_by_time.get(point_time)
        if request is None or request <= 0:
            continue
        grouped.setdefault(point_time.date(), []).append(usage / request * 100)

    return {
        day: _round_metric(sum(values) / len(values), 2)
        for day, values in grouped.items()
        if values
    }


def _daily_peak(points: Sequence[Dict[str, Any]]) -> float:
    return max((_num(point.get("value")) for point in points), default=0.0)


def _parse_prometheus_values_by_timestamp(payload: dict[str, Any]) -> tuple[dict[int, list[float]], list[str]]:
    warnings: list[str] = []
    data = payload.get("data") if isinstance(payload, dict) else None
    result = data.get("result") if isinstance(data, dict) else None
    if not isinstance(result, list) or not result:
        return {}, ["Prometheus returned no series."]

    by_timestamp: dict[int, list[float]] = {}
    skipped = 0
    for series in result:
        if not isinstance(series, dict):
            skipped += 1
            continue
        values = series.get("values")
        if not isinstance(values, list):
            skipped += 1
            continue
        for item in values:
            if not isinstance(item, list) or len(item) < 2:
                skipped += 1
                continue
            try:
                timestamp = int(float(item[0]))
                value = float(item[1])
            except (TypeError, ValueError):
                skipped += 1
                continue
            if not math.isfinite(value):
                skipped += 1
                continue
            by_timestamp.setdefault(timestamp, []).append(value)

    if skipped:
        warnings.append(f"Skipped {skipped} invalid Prometheus value(s).")
    if not by_timestamp:
        return {}, warnings + ["Prometheus returned no numeric points."]
    return by_timestamp, warnings


def _parse_prometheus_instant_values(payload: dict[str, Any]) -> tuple[list[float], list[str]]:
    warnings: list[str] = []
    data = payload.get("data") if isinstance(payload, dict) else None
    result = data.get("result") if isinstance(data, dict) else None
    if not isinstance(result, list) or not result:
        return [], ["Prometheus returned no series."]

    values: list[float] = []
    skipped = 0
    for series in result:
        if not isinstance(series, dict):
            skipped += 1
            continue
        item = series.get("value")
        if not isinstance(item, list) or len(item) < 2:
            skipped += 1
            continue
        value = _finite_float(item[1])
        if value is None:
            skipped += 1
            continue
        values.append(value)

    if skipped:
        warnings.append(f"Skipped {skipped} invalid Prometheus value(s).")
    if not values:
        return [], warnings + ["Prometheus returned no numeric points."]
    return values, warnings


def _daily_points_from_values_by_timestamp(
    values_by_timestamp: dict[int, list[float]],
    windows: Sequence[tuple[date, datetime, datetime]],
) -> list[Dict[str, Any]]:
    date_set = {day for day, _, _ in windows}
    grouped: dict[date, list[float]] = {day: [] for day in date_set}
    for timestamp, values in values_by_timestamp.items():
        finite_values = [value for value in values if math.isfinite(value)]
        if not finite_values:
            continue
        point_day = datetime.fromtimestamp(timestamp, _SG_TIMEZONE).date()
        if point_day in date_set:
            grouped.setdefault(point_day, []).append(sum(finite_values) / len(finite_values))

    daily: list[Dict[str, Any]] = []
    for day, window_start, window_end in windows:
        values = grouped.get(day) or []
        daily.append({
            "date": day.isoformat(),
            "value": sum(values) / len(values) if values else 0.0,
            "duration_hours": _duration_hours(window_start, window_end),
        })
    return daily


def _average_from_values_by_timestamp(values_by_timestamp: dict[int, list[float]]) -> float:
    point_means = [
        sum(values) / len(values)
        for values in values_by_timestamp.values()
        if values
    ]
    return sum(point_means) / len(point_means) if point_means else 0.0


async def _post_prometheus_range_query(
    client: httpx.AsyncClient,
    *,
    query: str,
    start: int,
    end: int,
    step: int,
) -> dict[str, Any]:
    base_url = settings.monitor_prometheus_base_url.rstrip("/")
    response = await client.post(
        f"{base_url}/api/v1/query_range",
        data={
            "query": query,
            "start": str(start),
            "end": str(end),
            "step": f"{step}s",
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict) and payload.get("status") == "error":
        error = payload.get("error") or payload.get("errorType") or "Prometheus query failed"
        raise httpx.HTTPStatusError(
            str(error),
            request=response.request,
            response=response,
        )
    return payload


async def _post_prometheus_instant_query(
    client: httpx.AsyncClient,
    *,
    query: str,
) -> dict[str, Any]:
    base_url = settings.monitor_prometheus_base_url.rstrip("/")
    response = await client.post(
        f"{base_url}/api/v1/query",
        data={"query": query},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict) and payload.get("status") == "error":
        error = payload.get("error") or payload.get("errorType") or "Prometheus query failed"
        raise httpx.HTTPStatusError(
            str(error),
            request=response.request,
            response=response,
        )
    return payload


def _empty_experiment_stage_item(
    stage: str,
    *,
    project_id: int,
    namespace: str,
    windows: Sequence[tuple[date, datetime, datetime]],
    gpu_product_model: str,
) -> Dict[str, Any]:
    return {
        "stage": stage,
        "project_id": project_id,
        "namespace": namespace,
        "quota": 0.0,
        "request": 0.0,
        "usage": 0.0,
        "request_rate": 0.0,
        "usage_rate": 0.0,
        "unit": "GPUs",
        "product_model": gpu_product_model,
        "jobs": 0,
        "waiting_jobs": 0,
        "running_jobs": 0,
        "gpu_duration_sec": 0,
        "gpu_hours": 0.0,
        "daily_allocation": _empty_daily_points(windows),
        "peak_allocation": 0.0,
        "daily_utilization": _empty_daily_points(windows),
        "peak_utilization": 0.0,
        "sm_activity": _empty_daily_points(windows),
        "tensor_core_activity": _empty_daily_points(windows),
        "dram_activity": _empty_daily_points(windows),
    }


async def _load_experiment_runs(
    session: AsyncSession,
    *,
    project_id: int,
    range_start: datetime,
    range_end: datetime,
) -> Sequence[ExperimentRun]:
    range_start_naive = range_start.replace(tzinfo=None)
    range_end_naive = range_end.replace(tzinfo=None)
    stmt = (
        select(ExperimentRun)
        .where(
            ExperimentRun.ais_project_id == str(project_id),
            or_(
                ExperimentRun.experiment_run_status.in_(
                    [
                        int(ExperimentRunStatus.QUEUED),
                        int(ExperimentRunStatus.DISPATCHING),
                        int(ExperimentRunStatus.WAITING),
                        int(ExperimentRunStatus.RUNNING),
                    ]
                ),
                (
                    (ExperimentRun.started_at > EXPERIMENT_RUN_TS_SENTINEL)
                    & (ExperimentRun.started_at < range_end_naive)
                    & or_(
                        ExperimentRun.completed_at > range_start_naive,
                        ExperimentRun.completed_at <= EXPERIMENT_RUN_TS_SENTINEL,
                        ExperimentRun.completed_at.is_(None),
                    )
                ),
            ),
        )
    )
    result = await session.execute(stmt)
    return result.scalars().all()


async def _load_users_by_creator(session: AsyncSession, creators: Sequence[str]) -> dict[str, User]:
    creator_keys = sorted({_normalize_lookup_key(creator) for creator in creators if _normalize_lookup_key(creator)})
    if not creator_keys:
        return {}

    stmt = select(User).where(
        or_(
            func.lower(User.email).in_(creator_keys),
            func.lower(User.user_name).in_(creator_keys),
        )
    )
    result = await session.execute(stmt)
    users = result.scalars().all()
    by_creator: dict[str, User] = {}
    for user in users:
        for value in (user.email, user.user_name):
            key = _normalize_lookup_key(value)
            if key:
                by_creator[key] = user
    return by_creator


async def _load_experiment_gpu_quota_by_stage(session: AsyncSession, project_id: int) -> dict[str, float]:
    stmt = (
        select(CompassTeamQuota, CompassTeam)
        .join(CompassTeam, CompassTeam.id == CompassTeamQuota.team_id)
        .where(
            CompassTeamQuota.ais_project_id == project_id,
            CompassTeamQuota.quota_type == "dedicated",
        )
    )
    result = await session.execute(stmt)

    quota_by_stage: dict[str, float] = {"Pretrain": 0.0, "SFT": 0.0, "RL": 0.0}
    for quota, team in result.all():
        stage = _team_to_stage(team.team_name) or _team_to_stage(team.display_name)
        if stage not in _REAL_EXPERIMENT_STAGES:
            continue
        quota_by_stage[stage] += _num(quota.gpu_quota)
    return quota_by_stage


async def _collect_experiment_project_gpu_item(
    *,
    project_id: int,
    namespace: str,
    windows: Sequence[tuple[date, datetime, datetime]],
    range_start: datetime,
    range_end: datetime,
    step: int,
    gpu_product_model: str,
    zone: str,
) -> tuple[Dict[str, Any], list[str]]:
    item = _empty_experiment_stage_item(
        _EXPERIMENT_PROJECT_STAGE,
        project_id=project_id,
        namespace=namespace,
        windows=windows,
        gpu_product_model=gpu_product_model,
    )
    item["daily_allocation"] = _empty_daily_points(windows)
    item["gpu_mem_used_total"] = _empty_daily_points(windows)
    item["gpu_mem_utilization"] = _empty_daily_points(windows)
    item["peak_allocation"] = 0.0
    warnings: list[str] = []

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            current_payload, daily_util_payload, daily_allocation_payload, daily_memory_payload, realtime_payload, waiting_payload = await asyncio.gather(
                get_statistics_current(
                    project_id=project_id,
                    zone=zone,
                    gpu_product_model=gpu_product_model,
                    gpu_metric_type="Number",
                    client=client,
                ),
                get_statistics(
                    project_id=project_id,
                    start=range_start,
                    end=range_end,
                    zone=zone,
                    gpu_product_model=gpu_product_model,
                    gpu_metric_type="Util",
                    resource_type="gpu",
                    client=client,
                ),
                get_statistics(
                    project_id=project_id,
                    start=range_start,
                    end=range_end,
                    zone=zone,
                    gpu_product_model=gpu_product_model,
                    gpu_metric_type="Number",
                    resource_type="gpu",
                    client=client,
                ),
                get_statistics(
                    project_id=project_id,
                    start=range_start,
                    end=range_end,
                    zone=zone,
                    gpu_product_model=gpu_product_model,
                    gpu_metric_type="Memory",
                    resource_type="gpu",
                    client=client,
                ),
                get_realtime_jobs(project_id=project_id, zone=zone, gpu_id=8, resource_type="gpu", client=client),
                get_run_queues(project_id=project_id, status="Waiting", zone=zone, gpu_id=8, resource_type="gpu", client=client),
            )
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            logger.warning("Failed to collect experiment project AIS GPU resources: HTTP %s", status_code)
            warnings.append(f"Experiment project AIS resources unavailable: HTTP {status_code}.")
            return item, warnings
        except httpx.RequestError as exc:
            logger.warning("Failed to collect experiment project AIS GPU resources: %s", exc)
            warnings.append(f"Experiment project AIS resources unavailable: {exc}.")
            return item, warnings

    gpu = extract_gpu_metric(current_payload, "Number")
    quota = _num(gpu.get("quota"))
    request = _num(gpu.get("request"))
    usage = _num(gpu.get("usage"))
    request_rate = _num(gpu.get("requestRate"), request / quota * 100 if quota > 0 else 0.0)
    usage_rate = _num(gpu.get("usageRate"), usage / quota * 100 if quota > 0 else 0.0)
    daily_utilization = _daily_points_from_date_values(extract_statistics_daily_values(daily_util_payload), windows)
    daily_allocation = _daily_points_from_date_values(extract_gpu_number_request_daily_values(daily_allocation_payload), windows)
    daily_memory_usage = _daily_points_from_date_values(
        _daily_statistics_values_by_type(daily_memory_payload, "gpu_memory_usage"),
        windows,
    )
    daily_memory_utilization = _daily_points_from_date_values(
        _daily_gpu_memory_utilization_values(daily_memory_payload),
        windows,
    )

    item.update({
        "quota": _round_metric(quota),
        "request": _round_metric(request),
        "usage": _round_metric(usage),
        "request_rate": _round_metric(request_rate),
        "usage_rate": _round_metric(usage_rate),
        "unit": gpu.get("unit") or "GPUs",
        "product_model": gpu.get("productModel") or gpu_product_model,
        "jobs": extract_realtime_jobs_total(realtime_payload),
        "waiting_jobs": extract_run_queue_total(waiting_payload),
        "running_jobs": extract_realtime_jobs_total(realtime_payload),
        "daily_utilization": daily_utilization,
        "peak_utilization": _round_metric(_daily_peak(daily_utilization), 1),
        "daily_allocation": daily_allocation,
        "peak_allocation": _round_metric(_daily_peak(daily_allocation), 3),
        "gpu_mem_used_total": daily_memory_usage,
        "gpu_mem_utilization": daily_memory_utilization,
    })

    metric_specs = [
        metric_spec
        for metric_spec in _EXPERIMENT_GPU_ACTIVITY_METRICS
        if metric_spec["key"] != "daily_utilization"
    ]
    concurrency = max(1, settings.monitor_query_concurrency)
    semaphore = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)

    async def query_activity(metric_spec: dict[str, str], client: httpx.AsyncClient) -> tuple[str, list[Dict[str, Any]], list[str]]:
        query = build_experiment_project_gpu_activity_query(metric_spec["metric_name"], namespace)
        try:
            async with semaphore:
                payload = await _post_prometheus_range_query(
                    client,
                    query=query,
                    start=int(range_start.timestamp()),
                    end=int(range_end.timestamp()),
                    step=step,
                )
            values_by_timestamp, parse_warnings = _parse_prometheus_values_by_timestamp(payload)
            metric_warnings = [
                f"{metric_spec['title']} {_EXPERIMENT_PROJECT_STAGE}: {warning}"
                for warning in parse_warnings
            ]
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            return metric_spec["key"], _empty_daily_points(windows), [
                f"{metric_spec['title']} {_EXPERIMENT_PROJECT_STAGE}: Prometheus HTTP {status_code}."
            ]
        except httpx.RequestError as exc:
            return metric_spec["key"], _empty_daily_points(windows), [
                f"{metric_spec['title']} {_EXPERIMENT_PROJECT_STAGE}: Prometheus request failed: {exc}."
            ]

        if not values_by_timestamp:
            metric_warnings.append(f"{metric_spec['title']} {_EXPERIMENT_PROJECT_STAGE}: no data for namespace.")
        return metric_spec["key"], _daily_points_from_values_by_timestamp(values_by_timestamp, windows), metric_warnings

    async with httpx.AsyncClient(timeout=settings.monitor_query_timeout_seconds, limits=limits) as client:
        activity_results = await asyncio.gather(*[
            query_activity(metric_spec, client)
            for metric_spec in metric_specs
        ])

    for key, daily_points, metric_warnings in activity_results:
        item[key] = daily_points
        warnings.extend(metric_warnings)

    return item, warnings


async def collect_experiment_gpu_resources(
    session: AsyncSession,
    *,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    days: int = 7,
    gpu_product_model: str = "H100-80GiB",
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Collect Experiment Pretrain/SFT/RL GPU cards from DB runs and Prometheus metrics."""
    project_id = _EXPERIMENT_GPU_PROJECT_ID
    namespace = _EXPERIMENT_GPU_NAMESPACE
    start_date, end_date, resolved_now = _normalize_range(start_date, end_date, days)
    if now is not None:
        resolved_now = now.astimezone(_SG_TIMEZONE) if now.tzinfo else now.replace(tzinfo=_SG_TIMEZONE)
    windows = _date_windows(start_date, end_date, resolved_now)
    range_start = windows[0][1] if windows else datetime.combine(start_date, time.min, tzinfo=_SG_TIMEZONE)
    range_end = windows[-1][2] if windows else datetime.combine(end_date, time.min, tzinfo=_SG_TIMEZONE)

    runs = await _load_experiment_runs(
        session,
        project_id=project_id,
        range_start=range_start,
        range_end=range_end,
    )
    users_by_creator = await _load_users_by_creator(session, [run.creator for run in runs])
    quota_by_stage = await _load_experiment_gpu_quota_by_stage(session, project_id)

    items = {
        stage: _empty_experiment_stage_item(
            stage,
            project_id=project_id,
            namespace=namespace,
            windows=windows,
            gpu_product_model=gpu_product_model,
        )
        for stage in _RESOURCE_STAGES
    }
    pod_prefixes_by_stage: dict[str, set[str]] = {stage: set() for stage in _REAL_EXPERIMENT_STAGES}
    current_pod_prefixes_by_stage: dict[str, set[str]] = {
        stage: set()
        for stage in _EXPERIMENT_INSTANT_USAGE_STAGES
    }
    daily_requested_gpu_seconds_by_stage: dict[str, dict[date, float]] = {
        stage: {day: 0.0 for day, _, _ in windows}
        for stage in _REAL_EXPERIMENT_STAGES
    }
    warnings: list[str] = []
    missing_user_creators: set[str] = set()
    skipped_team_creators: dict[str, str] = {}
    invalid_runtime_run_ids: set[int] = set()

    for run in runs:
        creator_key = _normalize_lookup_key(run.creator)
        user = users_by_creator.get(creator_key)
        if user is None:
            if run.creator:
                missing_user_creators.add(run.creator)
            continue

        stage = _team_to_stage(user.team)
        if stage not in _REAL_EXPERIMENT_STAGES:
            skipped_team_creators[run.creator] = str(user.team or "")
            continue

        item = items[stage]
        status = int(run.experiment_run_status)
        public_status = int(ExperimentRunStatus.WAITING) if status in {
            int(ExperimentRunStatus.QUEUED),
            int(ExperimentRunStatus.DISPATCHING),
        } else status
        if public_status in {int(ExperimentRunStatus.WAITING), int(ExperimentRunStatus.RUNNING)}:
            item["jobs"] += 1
        if public_status == int(ExperimentRunStatus.WAITING):
            item["waiting_jobs"] += 1
            continue
        if public_status == int(ExperimentRunStatus.RUNNING):
            item["running_jobs"] += 1
            item["request"] += _run_requested_gpu(run)
            pod_prefix = _run_pod_prefix(run)
            if stage in current_pod_prefixes_by_stage and pod_prefix:
                current_pod_prefixes_by_stage[stage].add(pod_prefix)

        if public_status in {
            int(ExperimentRunStatus.RUNNING),
            int(ExperimentRunStatus.COMPLETED),
            int(ExperimentRunStatus.FAILED),
            int(ExperimentRunStatus.STOPPED),
        }:
            duration_seconds = _run_gpu_duration_seconds(
                run,
                range_start=range_start,
                range_end=range_end,
                now=resolved_now,
            )
            item["gpu_duration_sec"] += duration_seconds
            for day, gpu_seconds in _run_daily_requested_gpu_seconds(run, windows=windows, now=resolved_now).items():
                daily_requested_gpu_seconds_by_stage[stage][day] += gpu_seconds
            if duration_seconds <= 0 and _is_pending_datetime(run.started_at):
                invalid_runtime_run_ids.add(run.id)
            if _run_overlaps_range(run, range_start=range_start, range_end=range_end, now=resolved_now):
                pod_prefix = _run_pod_prefix(run)
                if pod_prefix:
                    pod_prefixes_by_stage[stage].add(pod_prefix)

    if missing_user_creators:
        examples = ", ".join(sorted(missing_user_creators)[:5])
        logger.warning(
            "Skipped %d experiment creator(s) without compass_admin_user mapping: %s",
            len(missing_user_creators),
            examples,
        )
        warnings.append(f"Skipped {len(missing_user_creators)} creator(s) without user team mapping.")
    if skipped_team_creators:
        examples = ", ".join(
            f"{creator}:{team or '(empty)'}"
            for creator, team in list(sorted(skipped_team_creators.items()))[:5]
        )
        logger.warning(
            "Skipped %d experiment creator(s) outside Pretrain/SFT/RL teams: %s",
            len(skipped_team_creators),
            examples,
        )
        warnings.append(f"Skipped {len(skipped_team_creators)} creator(s) outside Pretrain/SFT/RL teams.")
    if invalid_runtime_run_ids:
        examples = ", ".join(str(run_id) for run_id in sorted(invalid_runtime_run_ids)[:5])
        logger.warning(
            "Skipped GPU hours for %d experiment run(s) with invalid runtime: %s",
            len(invalid_runtime_run_ids),
            examples,
        )
        warnings.append(f"Skipped GPU hours for {len(invalid_runtime_run_ids)} run(s) with invalid runtime.")

    for stage, quota in quota_by_stage.items():
        items[stage]["quota"] = quota
    for stage in _REAL_EXPERIMENT_STAGES:
        item = items[stage]
        quota = _num(item.get("quota"))
        request = _num(item.get("request"))
        item["request_rate"] = request / quota * 100 if quota > 0 else 0.0
        daily_allocation: list[Dict[str, Any]] = []
        requested_gpu_seconds_by_day = daily_requested_gpu_seconds_by_stage.get(stage) or {}
        for day, window_start, window_end in windows:
            window_seconds = max(1.0, (window_end - window_start).total_seconds())
            daily_allocation.append({
                "date": day.isoformat(),
                "value": _round_metric(_num(requested_gpu_seconds_by_day.get(day)) / window_seconds, 2),
                "duration_hours": _duration_hours(window_start, window_end),
            })
        item["daily_allocation"] = daily_allocation
        item["peak_allocation"] = _round_metric(_daily_peak(daily_allocation), 2)

    zone = "offline-sg12"
    range_seconds = max(60, int((range_end - range_start).total_seconds()))
    step = _activity_step_for_range(range_seconds)
    project_task = asyncio.create_task(_collect_experiment_project_gpu_item(
        project_id=project_id,
        namespace=namespace,
        windows=windows,
        range_start=range_start,
        range_end=range_end,
        step=step,
        gpu_product_model=gpu_product_model,
        zone=zone,
    ))
    concurrency = max(1, settings.monitor_query_concurrency)
    semaphore = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)

    async def query_stage_metric(
        stage: str,
        metric_spec: dict[str, str],
        client: httpx.AsyncClient,
    ) -> tuple[str, str, list[Dict[str, Any]], float, list[str]]:
        prefixes = sorted(pod_prefixes_by_stage.get(stage) or [])
        key = metric_spec["key"]
        metric_warnings: list[str] = []
        if not prefixes:
            metric_warnings.append(f"{metric_spec['title']} {stage}: no overlapping pod prefixes.")
            return stage, key, _empty_daily_points(windows), 0.0, metric_warnings

        values_by_timestamp: dict[int, list[float]] = {}

        async def query_prefix_chunk(prefix_chunk: list[str]) -> tuple[dict[int, list[float]], list[str]]:
            query = build_experiment_gpu_activity_query(metric_spec["metric_name"], namespace, prefix_chunk)
            try:
                async with semaphore:
                    payload = await _post_prometheus_range_query(
                        client,
                        query=query,
                        start=int(range_start.timestamp()),
                        end=int(range_end.timestamp()),
                        step=step,
                    )
                chunk_values, parse_warnings = _parse_prometheus_values_by_timestamp(payload)
                return chunk_values, [f"{metric_spec['title']} {stage}: {warning}" for warning in parse_warnings]
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code if exc.response is not None else "unknown"
                return {}, [f"{metric_spec['title']} {stage}: Prometheus HTTP {status_code}."]
            except httpx.RequestError as exc:
                return {}, [f"{metric_spec['title']} {stage}: Prometheus request failed: {exc}."]

        chunk_results = await asyncio.gather(*[
            query_prefix_chunk(prefix_chunk)
            for prefix_chunk in _chunked(prefixes)
        ])
        for chunk_values, chunk_warnings in chunk_results:
            for timestamp, values in chunk_values.items():
                values_by_timestamp.setdefault(timestamp, []).extend(values)
            metric_warnings.extend(chunk_warnings)

        if not values_by_timestamp:
            metric_warnings.append(f"{metric_spec['title']} {stage}: no data for resolved pod prefixes.")
        daily_points = _daily_points_from_values_by_timestamp(values_by_timestamp, windows)
        range_average = _average_from_values_by_timestamp(values_by_timestamp)
        return stage, key, daily_points, range_average, metric_warnings

    async def query_stage_current_usage(
        stage: str,
        metric_spec: dict[str, str],
        client: httpx.AsyncClient,
    ) -> tuple[str, float, list[str]]:
        prefixes = sorted(current_pod_prefixes_by_stage.get(stage) or [])
        if not prefixes:
            return stage, 0.0, []

        values: list[float] = []
        metric_warnings: list[str] = []

        async def query_prefix_chunk(prefix_chunk: list[str]) -> tuple[list[float], list[str]]:
            query = build_experiment_gpu_activity_query(metric_spec["metric_name"], namespace, prefix_chunk)
            try:
                async with semaphore:
                    payload = await _post_prometheus_instant_query(client, query=query)
                chunk_values, parse_warnings = _parse_prometheus_instant_values(payload)
                return chunk_values, [f"Current {metric_spec['title']} {stage}: {warning}" for warning in parse_warnings]
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code if exc.response is not None else "unknown"
                return [], [f"Current {metric_spec['title']} {stage}: Prometheus HTTP {status_code}."]
            except httpx.RequestError as exc:
                return [], [f"Current {metric_spec['title']} {stage}: Prometheus request failed: {exc}."]

        chunk_results = await asyncio.gather(*[
            query_prefix_chunk(prefix_chunk)
            for prefix_chunk in _chunked(prefixes)
        ])
        for chunk_values, chunk_warnings in chunk_results:
            values.extend(chunk_values)
            metric_warnings.extend(chunk_warnings)

        if not values:
            metric_warnings.append(f"Current {metric_spec['title']} {stage}: no data for running pod prefixes.")
            return stage, 0.0, metric_warnings
        return stage, sum(values) / len(values), metric_warnings

    gpu_utilization_metric = next(
        metric_spec
        for metric_spec in _EXPERIMENT_GPU_ACTIVITY_METRICS
        if metric_spec["key"] == "daily_utilization"
    )

    async with httpx.AsyncClient(timeout=settings.monitor_query_timeout_seconds, limits=limits) as client:
        metric_results = await asyncio.gather(*[
            query_stage_metric(stage, metric_spec, client)
            for stage in _REAL_EXPERIMENT_STAGES
            for metric_spec in _EXPERIMENT_GPU_ACTIVITY_METRICS
        ])
        instant_usage_results = await asyncio.gather(*[
            query_stage_current_usage(stage, gpu_utilization_metric, client)
            for stage in _EXPERIMENT_INSTANT_USAGE_STAGES
        ])

    range_usage_rate_by_stage: dict[str, float] = {stage: 0.0 for stage in _REAL_EXPERIMENT_STAGES}
    for stage, key, daily_points, range_average, metric_warnings in metric_results:
        items[stage][key] = daily_points
        if key == "daily_utilization":
            range_usage_rate_by_stage[stage] = range_average
            items[stage]["peak_utilization"] = max((_num(point.get("value")) for point in daily_points), default=0.0)
        warnings.extend(metric_warnings)

    instant_usage_rate_by_stage: dict[str, float] = {stage: 0.0 for stage in _EXPERIMENT_INSTANT_USAGE_STAGES}
    for stage, usage_rate, metric_warnings in instant_usage_results:
        instant_usage_rate_by_stage[stage] = usage_rate
        warnings.extend(metric_warnings)

    for stage in _REAL_EXPERIMENT_STAGES:
        item = items[stage]
        item["usage_rate"] = (
            instant_usage_rate_by_stage.get(stage, 0.0)
            if stage in _EXPERIMENT_INSTANT_USAGE_STAGES
            else range_usage_rate_by_stage.get(stage, 0.0)
        )
        item["usage"] = _num(item.get("request")) * item["usage_rate"] / 100
        item["gpu_hours"] = _num(item.get("gpu_duration_sec")) / 3600
        item["request"] = _round_metric(_num(item.get("request")))
        item["usage"] = _round_metric(_num(item.get("usage")))
        item["request_rate"] = _round_metric(_num(item.get("request_rate")))
        item["usage_rate"] = _round_metric(_num(item.get("usage_rate")))
        item["gpu_hours"] = _round_metric(_num(item.get("gpu_hours")), 2)
        item["peak_utilization"] = _round_metric(_num(item.get("peak_utilization")), 1)

    project_item, project_warnings = await project_task
    warnings.extend(project_warnings)

    return {
        "zone": zone,
        "gpu_product_model": gpu_product_model,
        "project_id": project_id,
        "namespace": namespace,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "step": step,
        "project": project_item,
        "items": [items[stage] for stage in _RESOURCE_STAGES],
        "warnings": warnings,
    }
