"""AIS resource statistics for the dashboard."""
import asyncio
import json
import math
import time as monotonic_time
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Dict, Optional, Sequence

import httpx

from app.infra.config import settings

_AIS_ACCOUNTING_TIMEOUT_SECONDS = 30.0
_MAINLINE_GPU_AVERAGE_PAGE_SIZE = 500
_MAINLINE_GPU_AVERAGE_FIELDS = (
    "id,startTime,endTime,finishTime,finishedTime,completeTime,completedTime,"
    "stopTime,stoppedTime,deleteTime,destroyTime,value,suit,instancesCount"
)
_MAINLINE_GPU_HOURS_CACHE_TTL_SECONDS = 60.0
_SG_TIMEZONE = timezone(timedelta(hours=8))
_mainline_gpu_hours_cache: dict[tuple[Any, ...], tuple[float, int]] = {}
_MAINLINE_GPU_PROJECTS: tuple[dict[str, Any], ...] = (
    {"stage": "Pretrain", "project_id": 123},
    {"stage": "SFT", "project_id": 100500},
    {"stage": "RL", "project_id": 100497},
)
_MAINLINE_GPU_ACTIVITY_METRICS: tuple[dict[str, str], ...] = (
    {
        "key": "tensor_core_activity",
        "title": "Tensor Core Active",
        "metric_name": "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
    },
    {
        "key": "sm_activity",
        "title": "SM Active",
        "metric_name": "DCGM_FI_PROF_SM_ACTIVE",
    },
    {
        "key": "dram_activity",
        "title": "DRAM Active",
        "metric_name": "DCGM_FI_PROF_DRAM_ACTIVE",
    },
)


def _auth_headers(token: Optional[str] = None) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {token if token is not None else settings.ais_cli_token}",
        "Accept": "application/json",
    }


async def _get_ais_json(
    path: str,
    *,
    params: Dict[str, Any],
    bearer_token: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    base = settings.ais_cli_host.rstrip("/")
    url = f"{base}{path}"
    headers = _auth_headers(bearer_token)
    if client is not None:
        resp = await client.get(url, params=params, headers=headers)
    else:
        async with httpx.AsyncClient(timeout=_AIS_ACCOUNTING_TIMEOUT_SECONDS) as local_client:
            resp = await local_client.get(url, params=params, headers=headers)
    resp.raise_for_status()
    return resp.json()


async def get_statistics_current(
    *,
    project_id: Optional[int] = None,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
    gpu_metric_type: str = "Number",
    ch: str = "ais-web",
    bearer_token: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """
    调用 AIS accounting 接口，获取项目当前 GPU 等指标。
    路径为 ``/api/accounting/v1/projects/{id}/statistics/current``
    Token 默认使用 ``settings.ais_cli_token``（与 ais login / CLI 相同）。
    """
    pid = project_id if project_id is not None else settings.ais_model_upload_project_id
    params = {
        "zone": zone,
        "gpuProductModel": gpu_product_model,
        "gpuMetricType": gpu_metric_type,
        "ch": ch,
    }
    return await _get_ais_json(
        f"/api/accounting/v1/projects/{pid}/statistics/current",
        params=params,
        bearer_token=bearer_token,
        client=client,
    )


async def get_statistics(
    *,
    project_id: int,
    start: datetime,
    end: datetime,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
    gpu_metric_type: str = "Util",
    resource_type: str = "gpu",
    bearer_token: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Call AIS accounting ``/statistics`` for a time range."""
    params = {
        "zone": zone,
        "gpuProductModel": gpu_product_model,
        "gpuMetricType": gpu_metric_type,
        "type": resource_type,
        "start": start.isoformat(),
        "end": end.isoformat(),
    }
    return await _get_ais_json(
        f"/api/accounting/v1/projects/{project_id}/statistics",
        params=params,
        bearer_token=bearer_token,
        client=client,
    )


def _ais_utc_time_param(value: datetime) -> str:
    return json.dumps(value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"))


async def get_statistics_average(
    *,
    project_id: int,
    start: datetime,
    end: datetime,
    current: int = 1,
    page_size: int = _MAINLINE_GPU_AVERAGE_PAGE_SIZE,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
    agg_type: str = "max",
    pool_type: str = "gpu",
    tab_type: str = "UsageRequestRate",
    idle: bool = False,
    service_type: str = "experiment",
    ch: str = "ais-web",
    bearer_token: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Call AIS accounting ``/statistics/average`` for experiment-level GPU request usage."""
    start = start.astimezone(_SG_TIMEZONE)
    end = end.astimezone(_SG_TIMEZONE)
    params = {
        "gpuProductModel": gpu_product_model,
        "aggType": agg_type,
        "time[]": [_ais_utc_time_param(start), _ais_utc_time_param(end)],
        "current": current,
        "pageSize": page_size,
        "poolType": pool_type,
        "zone": zone,
        "tabType": tab_type,
        "start": start.replace(microsecond=0).isoformat(),
        "end": end.replace(microsecond=0).isoformat(),
        "idle": str(idle).lower(),
        "serviceType": service_type,
        "fields": _MAINLINE_GPU_AVERAGE_FIELDS,
        "ch": ch,
    }
    return await _get_ais_json(
        f"/api/accounting/v1/projects/{project_id}/statistics/average",
        params=params,
        bearer_token=bearer_token,
        client=client,
    )


async def get_run_queues(
    *,
    project_id: int,
    status: Optional[str] = None,
    zone: str = "offline-sg12",
    gpu_id: Optional[int] = None,
    resource_type: str = "",
    ch: str = "ais-web",
    bearer_token: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Call AIS experiment ``runQueues`` for a project queue count."""
    params = {
        "pageSize": 1,
        "current": 1,
        "orderBy": "",
        "order": "ascend",
        "name": "",
        "type": resource_type,
        "zone": zone,
        "ch": ch,
    }
    if gpu_id is not None:
        params["gpuId"] = gpu_id
    if status:
        params["status"] = status
    return await _get_ais_json(
        f"/api/experiment/v1/projects/{project_id}/runQueues",
        params=params,
        bearer_token=bearer_token if bearer_token is not None else settings.ais_token,
        client=client,
    )


async def get_realtime_jobs(
    *,
    project_id: int,
    zone: str = "offline-sg12",
    gpu_id: int = 8,
    resource_type: str = "gpu",
    bearer_token: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Call AIS experiment ``realtimejobs`` with the dashboard filters."""
    return await _get_ais_json(
        f"/api/experiment/v1/projects/{project_id}/realtimejobs",
        params={
            "zone": zone,
            "gpuId": gpu_id,
            "type": resource_type,
        },
        bearer_token=bearer_token,
        client=client,
    )


async def get_default_project_statistics_current(
    *,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
    gpu_metric_type: str = "Number",
    ch: str = "ais-web",
) -> Dict[str, Any]:
    """
    固定使用 ``settings.ais_model_upload_project_id``（默认 100476），
    直接返回 AIS ``statistics/current`` 的 JSON。
    """
    return await get_statistics_current(
        project_id=None,
        zone=zone,
        gpu_product_model=gpu_product_model,
        gpu_metric_type=gpu_metric_type,
        ch=ch,
    )


def _num(value: Any, default: float = 0.0) -> float:
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return default
    return value_float if value_float == value_float else default


def _round_metric(value: float, digits: int = 3) -> float:
    return round(value, digits)


def _int_metric(value: Any, default: int = 0) -> int:
    return max(0, int(round(_num(value, default))))


def _mainline_gpu_hours_cache_key(
    *,
    source: str,
    project_id: int,
    start_key: Any,
    end_key: Any,
    zone: str,
    gpu_product_model: str,
) -> tuple[Any, ...]:
    return (
        source,
        project_id,
        start_key,
        end_key,
        zone,
        gpu_product_model,
    )


def _get_cached_gpu_duration_seconds(key: tuple[Any, ...]) -> Optional[int]:
    cached = _mainline_gpu_hours_cache.get(key)
    if cached is None:
        return None
    created_at, value = cached
    if monotonic_time.monotonic() - created_at > _MAINLINE_GPU_HOURS_CACHE_TTL_SECONDS:
        _mainline_gpu_hours_cache.pop(key, None)
        return None
    return value


def _set_cached_gpu_duration_seconds(key: tuple[Any, ...], value: int) -> None:
    if len(_mainline_gpu_hours_cache) >= 256:
        oldest_key = min(_mainline_gpu_hours_cache, key=lambda item: _mainline_gpu_hours_cache[item][0])
        _mainline_gpu_hours_cache.pop(oldest_key, None)
    _mainline_gpu_hours_cache[key] = (monotonic_time.monotonic(), value)


def _promql_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _mainline_project_namespace(project_id: int) -> str:
    return f"aip-svc-{project_id}"


def build_mainline_gpu_activity_query(metric_name: str, namespace: str) -> str:
    return f'avg({metric_name}{{namespace="{_promql_string(namespace)}"}}) * 100'


def extract_gpu_metric(payload: Dict[str, Any], metric_type: str = "Number") -> Dict[str, Any]:
    rows = payload.get("data")
    if not isinstance(rows, list) or not rows:
        return {}
    first = rows[0]
    if not isinstance(first, dict):
        return {}
    gpu_rows = first.get("gpu")
    if not isinstance(gpu_rows, list) or not gpu_rows:
        return {}
    for row in gpu_rows:
        if isinstance(row, dict) and row.get("metricType") == metric_type:
            return row
    return next((row for row in gpu_rows if isinstance(row, dict)), {})


def extract_statistics_values(payload: Dict[str, Any]) -> list[float]:
    rows = payload.get("data")
    if not isinstance(rows, list) or not rows:
        return []
    first = rows[0]
    if not isinstance(first, dict):
        return []
    series = first.get("series")
    if not isinstance(series, list):
        return []
    values: list[float] = []
    for point in series:
        if not isinstance(point, dict):
            continue
        values.append(_num(point.get("value")))
    return values


def _parse_statistics_datetime(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_SG_TIMEZONE)
    return parsed.astimezone(_SG_TIMEZONE)


def extract_statistics_daily_values(payload: Dict[str, Any]) -> dict[date, float]:
    rows = payload.get("data")
    if not isinstance(rows, list) or not rows:
        return {}
    first = rows[0]
    if not isinstance(first, dict):
        return {}
    series = first.get("series")
    if not isinstance(series, list):
        return {}

    grouped: dict[date, list[float]] = {}
    for point in series:
        if not isinstance(point, dict):
            continue
        point_time = _parse_statistics_datetime(point.get("date"))
        if point_time is None:
            continue
        grouped.setdefault(point_time.date(), []).append(_num(point.get("value")))

    return {
        day: _summarize_daily_values(values)
        for day, values in grouped.items()
    }


def extract_statistics_average_rows(payload: Dict[str, Any]) -> list[Dict[str, Any]]:
    data = payload.get("data") if isinstance(payload, dict) else None
    rows = data.get("data") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def extract_statistics_average_total(payload: Dict[str, Any]) -> int:
    data = payload.get("data") if isinstance(payload, dict) else None
    info = data.get("info") if isinstance(data, dict) else None
    if isinstance(info, dict):
        return _int_metric(info.get("total"))
    return len(extract_statistics_average_rows(payload))


def extract_average_metric(row: Dict[str, Any], metric_type: str) -> Dict[str, Any]:
    values = row.get("value")
    if not isinstance(values, list):
        return {}
    for item in values:
        if isinstance(item, dict) and item.get("metricType") == metric_type:
            return item
    return {}


def _series_row_hint(row: Dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("metricType", "metric_type", "metricName", "metric_name", "name", "key", "type"):
        value = row.get(key)
        if isinstance(value, str):
            parts.append(value)
    metric = row.get("metric")
    if isinstance(metric, dict):
        for value in metric.values():
            if isinstance(value, str):
                parts.append(value)
    elif isinstance(metric, str):
        parts.append(metric)
    return " ".join(parts).lower()


def _series_point_hint(point: Any) -> str:
    if not isinstance(point, dict):
        return ""
    parts: list[str] = []
    for key in ("metricType", "metric_type", "metricName", "metric_name", "name", "key", "type"):
        value = point.get(key)
        if isinstance(value, str):
            parts.append(value)
    return " ".join(parts).lower()


def _iter_series_rows(obj: Any) -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    if isinstance(obj, dict):
        series = obj.get("series")
        if isinstance(series, list):
            rows.append(obj)
        for value in obj.values():
            rows.extend(_iter_series_rows(value))
    elif isinstance(obj, list):
        for item in obj:
            rows.extend(_iter_series_rows(item))
    return rows


def _parse_series_point(point: Any) -> Optional[tuple[datetime, float]]:
    point_time: Optional[datetime] = None
    value: Any = None
    if isinstance(point, dict):
        value = point.get("value")
        for key in ("date", "time", "timestamp", "ts"):
            candidate = point.get(key)
            if isinstance(candidate, str):
                point_time = _parse_statistics_datetime(candidate)
            else:
                point_time = _parse_epoch_millis(candidate)
            if point_time is not None:
                break
    elif isinstance(point, (list, tuple)) and len(point) >= 2:
        point_time = _parse_epoch_millis(point[0])
        value = point[1]

    if point_time is None:
        return None
    return point_time, max(0.0, _num(value))


def extract_gpu_number_request_points(payload: Dict[str, Any]) -> list[tuple[datetime, float]]:
    """Extract the AIS ``gpu_number_request`` time series from a statistics payload."""
    series_rows = _iter_series_rows(payload)
    typed_points_by_time: dict[datetime, float] = {}
    row_points_by_time: dict[datetime, float] = {}
    fallback_points_by_time: dict[datetime, float] = {}
    fallback_row: Optional[Dict[str, Any]] = series_rows[0] if series_rows else None

    for row in series_rows:
        hint = _series_row_hint(row)
        row_matches = "gpu_number_request" in hint or ("gpu" in hint and "number" in hint and "request" in hint)
        series = row.get("series")
        if not isinstance(series, list):
            continue
        for point in series:
            parsed = _parse_series_point(point)
            if parsed is None:
                continue
            point_time, value = parsed
            point_hint = _series_point_hint(point)
            point_matches = "gpu_number_request" in point_hint or ("gpu" in point_hint and "number" in point_hint and "request" in point_hint)
            if point_matches:
                typed_points_by_time[point_time] = value
            elif row_matches:
                row_points_by_time[point_time] = value
            elif row is fallback_row:
                fallback_points_by_time[point_time] = value

    points_by_time = typed_points_by_time or row_points_by_time or fallback_points_by_time
    return sorted(points_by_time.items(), key=lambda item: item[0])


def extract_gpu_number_request_daily_values(payload: Dict[str, Any]) -> dict[date, float]:
    """Extract daily average requested GPU counts from AIS ``gpu_number_request`` points."""
    grouped: dict[date, list[float]] = {}
    for point_time, value in extract_gpu_number_request_points(payload):
        grouped.setdefault(point_time.date(), []).append(value)

    return {
        day: _summarize_daily_values(values)
        for day, values in grouped.items()
    }


def _infer_series_step_seconds(points: Sequence[tuple[datetime, float]]) -> float:
    diffs = sorted(
        (points[index][0] - points[index - 1][0]).total_seconds()
        for index in range(1, len(points))
        if points[index][0] > points[index - 1][0]
    )
    if not diffs:
        return 60.0
    return diffs[len(diffs) // 2]


def calculate_step_integral_gpu_duration_seconds(
    points: Sequence[tuple[datetime, float]],
    *,
    start: datetime,
    end: datetime,
) -> int:
    """Integrate a GPU request time series as a left-continuous step function."""
    if end <= start or not points:
        return 0

    start = start.astimezone(_SG_TIMEZONE)
    end = end.astimezone(_SG_TIMEZONE)
    normalized = sorted(
        (point_time.astimezone(_SG_TIMEZONE), max(0.0, _num(value)))
        for point_time, value in points
    )
    if not normalized:
        return 0

    step_seconds = _infer_series_step_seconds(normalized)
    first_after_start: Optional[tuple[datetime, float]] = None
    start_value: Optional[float] = None
    steps: list[tuple[datetime, float]] = []

    for point_time, value in normalized:
        if point_time <= start:
            start_value = value
            continue
        if point_time >= end:
            break
        if first_after_start is None:
            first_after_start = (point_time, value)
        steps.append((point_time, value))

    if start_value is not None:
        steps.insert(0, (start, start_value))
    elif first_after_start is not None:
        first_time, first_value = first_after_start
        gap_seconds = (first_time - start).total_seconds()
        if gap_seconds <= max(step_seconds * 1.5, 60.0):
            steps[0] = (start, first_value)

    if not steps:
        return 0

    total_gpu_seconds = 0.0
    for index, (point_time, value) in enumerate(steps):
        segment_start = max(point_time, start)
        segment_end = steps[index + 1][0] if index + 1 < len(steps) else end
        segment_end = min(segment_end, end)
        if segment_end <= segment_start:
            continue
        total_gpu_seconds += value * (segment_end - segment_start).total_seconds()
    return int(round(total_gpu_seconds))


def _parse_epoch_millis(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    try:
        timestamp = float(value)
    except (TypeError, ValueError):
        return None
    if timestamp <= 0:
        return None
    if timestamp > 10_000_000_000:
        timestamp /= 1000
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).astimezone(_SG_TIMEZONE)


def _average_row_start_time(row: Dict[str, Any]) -> Optional[datetime]:
    for key in ("startTime", "start_time", "ctime", "createTime"):
        parsed = _parse_epoch_millis(row.get(key))
        if parsed is not None:
            return parsed
    return None


def _average_row_end_time(row: Dict[str, Any]) -> Optional[datetime]:
    for key in (
        "endTime",
        "finishTime",
        "finishedTime",
        "completeTime",
        "completedTime",
        "stopTime",
        "stoppedTime",
        "deleteTime",
        "destroyTime",
    ):
        parsed = _parse_epoch_millis(row.get(key))
        if parsed is not None:
            return parsed
    return None


def _average_row_requested_gpus(row: Dict[str, Any]) -> float:
    gpu_number = extract_average_metric(row, "GPUNumber")
    request = _num(gpu_number.get("request"), -1) if gpu_number else -1
    if request >= 0:
        return request

    suit = row.get("suit")
    gpu_num = _num(suit.get("gpuNum") if isinstance(suit, dict) else None)
    instances = _num(row.get("instancesCount"), 1)
    return max(0.0, gpu_num * instances)


def calculate_requested_gpu_duration_seconds(
    rows: Sequence[Dict[str, Any]],
    *,
    start: datetime,
    end: datetime,
) -> int:
    if end <= start:
        return 0

    start = start.astimezone(_SG_TIMEZONE)
    end = end.astimezone(_SG_TIMEZONE)
    total_gpu_seconds = 0.0
    for row in rows:
        request_gpus = _average_row_requested_gpus(row)
        if request_gpus <= 0:
            continue
        run_start = _average_row_start_time(row)
        if run_start is None:
            continue
        run_end = _average_row_end_time(row) or end
        overlap_start = max(start, run_start)
        overlap_end = min(end, run_end)
        if overlap_end <= overlap_start:
            continue
        total_gpu_seconds += request_gpus * (overlap_end - overlap_start).total_seconds()

    return int(round(total_gpu_seconds))


async def collect_project_requested_gpu_duration_seconds(
    *,
    project_id: int,
    start: datetime,
    end: datetime,
    cache_start_key: Optional[str] = None,
    cache_end_key: Optional[str] = None,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
    client: Optional[httpx.AsyncClient] = None,
) -> int:
    cache_key = _mainline_gpu_hours_cache_key(
        source="statistics-average",
        project_id=project_id,
        start_key=cache_start_key or start.astimezone(_SG_TIMEZONE).replace(microsecond=0).isoformat(),
        end_key=cache_end_key or end.astimezone(_SG_TIMEZONE).replace(microsecond=0).isoformat(),
        zone=zone,
        gpu_product_model=gpu_product_model,
    )
    cached = _get_cached_gpu_duration_seconds(cache_key)
    if cached is not None:
        return cached

    first_payload = await get_statistics_average(
        project_id=project_id,
        start=start,
        end=end,
        current=1,
        zone=zone,
        gpu_product_model=gpu_product_model,
        client=client,
    )
    rows = extract_statistics_average_rows(first_payload)
    total = extract_statistics_average_total(first_payload)
    if total > len(rows):
        page_count = math.ceil(total / _MAINLINE_GPU_AVERAGE_PAGE_SIZE)
        page_payloads = await asyncio.gather(*[
            get_statistics_average(
                project_id=project_id,
                start=start,
                end=end,
                current=page,
                zone=zone,
                gpu_product_model=gpu_product_model,
                client=client,
            )
            for page in range(2, page_count + 1)
        ])
        for payload in page_payloads:
            rows.extend(extract_statistics_average_rows(payload))

    duration_seconds = calculate_requested_gpu_duration_seconds(rows, start=start, end=end)
    _set_cached_gpu_duration_seconds(cache_key, duration_seconds)
    return duration_seconds


async def collect_project_request_series_gpu_duration_seconds(
    *,
    project_id: int,
    start: datetime,
    end: datetime,
    cache_start_key: Optional[str] = None,
    cache_end_key: Optional[str] = None,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
    client: Optional[httpx.AsyncClient] = None,
) -> int:
    cache_key = _mainline_gpu_hours_cache_key(
        source="gpu-number-request-series",
        project_id=project_id,
        start_key=cache_start_key or start.astimezone(_SG_TIMEZONE).replace(microsecond=0).isoformat(),
        end_key=cache_end_key or end.astimezone(_SG_TIMEZONE).replace(microsecond=0).isoformat(),
        zone=zone,
        gpu_product_model=gpu_product_model,
    )
    cached = _get_cached_gpu_duration_seconds(cache_key)
    if cached is not None:
        return cached

    payload = await get_statistics(
        project_id=project_id,
        start=start,
        end=end,
        zone=zone,
        gpu_product_model=gpu_product_model,
        gpu_metric_type="Number",
        resource_type="gpu",
        client=client,
    )
    points = extract_gpu_number_request_points(payload)
    duration_seconds = calculate_step_integral_gpu_duration_seconds(points, start=start, end=end)
    _set_cached_gpu_duration_seconds(cache_key, duration_seconds)
    return duration_seconds


def extract_run_queue_total(payload: Dict[str, Any]) -> int:
    """Extract total rows from AIS runQueues responses with fallback shapes."""
    total_keys = ("total", "totalCount", "total_count", "count", "recordCount")
    list_keys = ("data", "list", "items", "records", "rows")
    nested_keys = ("pagination", "page", "pageInfo", "pager", "info")

    def read_total(obj: Any) -> Optional[int]:
        if not isinstance(obj, dict):
            return None
        for key in total_keys:
            if key in obj and obj.get(key) is not None:
                return _int_metric(obj.get(key))
        for key in nested_keys:
            nested = obj.get(key)
            if isinstance(nested, dict):
                nested_total = read_total(nested)
                if nested_total is not None:
                    return nested_total
        return None

    for candidate in (payload, payload.get("data") if isinstance(payload, dict) else None):
        total = read_total(candidate)
        if total is not None:
            return total

    data = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(data, list):
        return len(data)
    if isinstance(data, dict):
        for key in list_keys:
            rows = data.get(key)
            if isinstance(rows, list):
                return len(rows)
    return 0


def extract_realtime_jobs_total(payload: Dict[str, Any]) -> int:
    """Match the Experiments dashboard total, which is the realtime row count."""
    if not isinstance(payload, dict):
        return 0
    candidates: list[Any] = []
    data = payload.get("data")
    candidates.append(data)
    candidates.append(payload)

    for candidate in candidates:
        if isinstance(candidate, list):
            return len(candidate)
        if not isinstance(candidate, dict):
            continue
        for key in ("data", "items", "list", "records", "rows"):
            rows = candidate.get(key)
            if isinstance(rows, list):
                return len(rows)
    return 0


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


def _summarize_daily_values(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return _round_metric(sum(values) / len(values), 1)


def _summarize_daily_peak(daily_utilization: Sequence[Dict[str, Any]]) -> float:
    values = [
        _num(point.get("value"))
        for point in daily_utilization
        if isinstance(point, dict)
    ]
    if not values:
        return 0.0
    return _round_metric(max(values), 1)


def _duration_hours(start: datetime, end: datetime) -> float:
    return _round_metric(max(0.0, (end - start).total_seconds() / 3600), 3)


def _normalize_prometheus_range(
    *,
    range_seconds: int,
    start: Optional[int] = None,
    end: Optional[int] = None,
) -> tuple[int, int]:
    resolved_end = int(end if end is not None else datetime.now(_SG_TIMEZONE).timestamp())
    resolved_start = int(start if start is not None else resolved_end - max(1, range_seconds))
    if resolved_start >= resolved_end:
        raise ValueError("Invalid activity time range: start must be before end")
    return resolved_start, resolved_end


def parse_prometheus_range_points(payload: dict[str, Any]) -> tuple[list[Dict[str, Any]], list[str]]:
    warnings: list[str] = []
    data = payload.get("data") if isinstance(payload, dict) else None
    result = data.get("result") if isinstance(data, dict) else None
    if not isinstance(result, list) or not result:
        return [], ["Prometheus returned no series."]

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
        return [], warnings + ["Prometheus returned no numeric points."]

    return [
        {
            "timestamp": timestamp,
            "value": sum(values) / len(values),
        }
        for timestamp, values in sorted(by_timestamp.items())
    ], warnings


def _summarize_activity_points(points: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    values = [
        _num(point.get("value"))
        for point in points
        if isinstance(point, dict) and point.get("value") is not None
    ]
    if not values:
        return {"min": None, "max": None, "avg": None, "latest": None}
    return {
        "min": min(values),
        "max": max(values),
        "avg": sum(values) / len(values),
        "latest": values[-1],
    }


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


async def collect_mainline_gpu_resources(
    *,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    days: int = 7,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
) -> Dict[str, Any]:
    """Collect Mainline Pretrain/SFT/RL GPU current quota, queue, and daily utilization."""
    current_data, queue_data, daily_data = await asyncio.gather(
        collect_mainline_gpu_current_resources(
            zone=zone,
            gpu_product_model=gpu_product_model,
        ),
        collect_mainline_gpu_queue_resources(
            zone=zone,
        ),
        collect_mainline_gpu_daily_utilization(
            start_date=start_date,
            end_date=end_date,
            days=days,
            zone=zone,
            gpu_product_model=gpu_product_model,
        ),
    )

    queue_by_stage = {
        item.get("stage"): item
        for item in queue_data.get("items", [])
        if isinstance(item, dict)
    }
    daily_by_stage = {
        item.get("stage"): item
        for item in daily_data.get("items", [])
        if isinstance(item, dict)
    }
    items: list[Dict[str, Any]] = []
    for current_item in current_data.get("items", []):
        if not isinstance(current_item, dict):
            continue
        daily_item = daily_by_stage.get(current_item.get("stage")) or {}
        queue_item = queue_by_stage.get(current_item.get("stage")) or {}
        item = {
            **current_item,
            "jobs": _int_metric(queue_item.get("jobs")),
            "waiting_jobs": _int_metric(queue_item.get("waiting_jobs")),
            "running_jobs": _int_metric(queue_item.get("running_jobs")),
            "daily_utilization": daily_item.get("daily_utilization") or [],
            "peak_utilization": _num(daily_item.get("peak_utilization")),
        }
        items.append(item)

    return {
        "zone": zone,
        "gpu_product_model": gpu_product_model,
        "start_date": daily_data.get("start_date"),
        "end_date": daily_data.get("end_date"),
        "items": items,
    }


async def collect_mainline_gpu_current_resources(
    *,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
) -> Dict[str, Any]:
    """Collect current GPU quota/request/usage for Mainline cards."""
    async with httpx.AsyncClient(timeout=_AIS_ACCOUNTING_TIMEOUT_SECONDS) as client:
        current_tasks = [
            get_statistics_current(
                project_id=item["project_id"],
                zone=zone,
                gpu_product_model=gpu_product_model,
                gpu_metric_type="Number",
                client=client,
            )
            for item in _MAINLINE_GPU_PROJECTS
        ]
        current_results = await asyncio.gather(*current_tasks, return_exceptions=True)

    current_payloads = [
        result if isinstance(result, dict) else {}
        for result in current_results
    ]

    items: list[Dict[str, Any]] = []
    for project_item, current_payload in zip(_MAINLINE_GPU_PROJECTS, current_payloads):
        gpu = extract_gpu_metric(current_payload, "Number")
        if not gpu:
            continue

        quota = _num(gpu.get("quota"))
        request = _num(gpu.get("request"))
        usage = _num(gpu.get("usage"))
        request_rate = _num(gpu.get("requestRate"), (request / quota * 100) if quota else 0)
        usage_rate = _num(gpu.get("usageRate"), (usage / quota * 100) if quota else 0)

        items.append({
            "stage": project_item["stage"],
            "project_id": project_item["project_id"],
            "quota": _round_metric(quota),
            "request": _round_metric(request),
            "usage": _round_metric(usage),
            "request_rate": _round_metric(request_rate),
            "usage_rate": _round_metric(usage_rate),
            "unit": gpu.get("unit") or "GPUs",
            "product_model": gpu.get("productModel") or gpu_product_model,
        })

    return {
        "zone": zone,
        "gpu_product_model": gpu_product_model,
        "items": items,
    }


async def collect_mainline_gpu_queue_resources(
    *,
    zone: str = "offline-sg12",
    gpu_id: int = 8,
    resource_type: str = "gpu",
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Collect realtime job and waiting queue counts for Mainline cards."""

    async def collect(active_client: httpx.AsyncClient) -> list[Any]:
        queue_tasks: list[Any] = [
            task
            for item in _MAINLINE_GPU_PROJECTS
            for task in (
                get_realtime_jobs(
                    project_id=item["project_id"],
                    zone=zone,
                    gpu_id=gpu_id,
                    resource_type=resource_type,
                    client=active_client,
                ),
                get_run_queues(
                    project_id=item["project_id"],
                    status="Waiting",
                    zone=zone,
                    gpu_id=gpu_id,
                    resource_type=resource_type,
                    client=active_client,
                ),
            )
        ]
        return await asyncio.gather(*queue_tasks, return_exceptions=True)

    if client is not None:
        queue_results = await collect(client)
    else:
        async with httpx.AsyncClient(timeout=_AIS_ACCOUNTING_TIMEOUT_SECONDS) as local_client:
            queue_results = await collect(local_client)

    queue_payloads = [
        result if isinstance(result, dict) else {}
        for result in queue_results
    ]

    items: list[Dict[str, Any]] = []
    queue_index = 0
    for project_item in _MAINLINE_GPU_PROJECTS:
        realtime_payload = queue_payloads[queue_index] if queue_index < len(queue_payloads) else {}
        waiting_payload = queue_payloads[queue_index + 1] if queue_index + 1 < len(queue_payloads) else {}
        queue_index += 2

        active_jobs = extract_realtime_jobs_total(realtime_payload)
        waiting_jobs = extract_run_queue_total(waiting_payload)

        items.append({
            "stage": project_item["stage"],
            "project_id": project_item["project_id"],
            "jobs": active_jobs,
            "waiting_jobs": waiting_jobs,
            "running_jobs": active_jobs,
        })

    return {
        "zone": zone,
        "gpu_id": gpu_id,
        "type": resource_type,
        "items": items,
    }

async def collect_mainline_gpu_daily_utilization(
    *,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    days: int = 7,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
) -> Dict[str, Any]:
    """Collect daily GPU utilization for Mainline cards using one AIS range query per project."""
    start_date, end_date, now = _normalize_range(start_date, end_date, days)
    windows = _date_windows(start_date, end_date, now)
    range_start = windows[0][1] if windows else datetime.combine(start_date, time.min, tzinfo=_SG_TIMEZONE)
    range_end = windows[-1][2] if windows else datetime.combine(end_date, time.min, tzinfo=_SG_TIMEZONE)

    async with httpx.AsyncClient(timeout=_AIS_ACCOUNTING_TIMEOUT_SECONDS) as client:
        daily_results = await asyncio.gather(*[
            get_statistics(
                project_id=item["project_id"],
                start=range_start,
                end=range_end,
                zone=zone,
                gpu_product_model=gpu_product_model,
                gpu_metric_type="Util",
                resource_type="gpu",
                client=client,
            )
            for item in _MAINLINE_GPU_PROJECTS
        ], return_exceptions=True)

    items: list[Dict[str, Any]] = []
    for project_item, daily_result in zip(_MAINLINE_GPU_PROJECTS, daily_results):
        if not isinstance(daily_result, dict):
            continue
        daily_values_by_date = extract_statistics_daily_values(daily_result)
        daily_utilization: list[Dict[str, Any]] = []
        for day, window_start, window_end in windows:
            daily_utilization.append({
                "date": day.isoformat(),
                "value": daily_values_by_date.get(day, 0.0),
                "duration_hours": _duration_hours(window_start, window_end),
            })

        item = {
            "stage": project_item["stage"],
            "project_id": project_item["project_id"],
            "daily_utilization": daily_utilization,
            "peak_utilization": _summarize_daily_peak(daily_utilization),
        }
        items.append(item)

    result = {
        "zone": zone,
        "gpu_product_model": gpu_product_model,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "items": items,
    }
    return result


async def collect_mainline_gpu_daily_allocation(
    *,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    days: int = 7,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
) -> Dict[str, Any]:
    """Collect daily requested GPU counts for Mainline cards from AIS accounting statistics."""
    start_date, end_date, now = _normalize_range(start_date, end_date, days)
    windows = _date_windows(start_date, end_date, now)
    range_start = windows[0][1] if windows else datetime.combine(start_date, time.min, tzinfo=_SG_TIMEZONE)
    range_end = windows[-1][2] if windows else datetime.combine(end_date, time.min, tzinfo=_SG_TIMEZONE)

    async with httpx.AsyncClient(timeout=_AIS_ACCOUNTING_TIMEOUT_SECONDS) as client:
        allocation_results = await asyncio.gather(*[
            get_statistics(
                project_id=item["project_id"],
                start=range_start,
                end=range_end,
                zone=zone,
                gpu_product_model=gpu_product_model,
                gpu_metric_type="Number",
                resource_type="gpu",
                client=client,
            )
            for item in _MAINLINE_GPU_PROJECTS
        ], return_exceptions=True)

    items: list[Dict[str, Any]] = []
    for project_item, allocation_result in zip(_MAINLINE_GPU_PROJECTS, allocation_results):
        if not isinstance(allocation_result, dict):
            continue
        allocation_values_by_date = extract_gpu_number_request_daily_values(allocation_result)
        daily_allocation: list[Dict[str, Any]] = []
        for day, window_start, window_end in windows:
            daily_allocation.append({
                "date": day.isoformat(),
                "value": allocation_values_by_date.get(day, 0.0),
                "duration_hours": _duration_hours(window_start, window_end),
            })

        items.append({
            "stage": project_item["stage"],
            "project_id": project_item["project_id"],
            "daily_allocation": daily_allocation,
            "peak_allocation": _summarize_daily_peak(daily_allocation),
            "unit": "GPUs",
        })

    return {
        "zone": zone,
        "gpu_product_model": gpu_product_model,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "items": items,
    }


async def collect_mainline_gpu_hours_statistics_average(
    *,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    days: int = 7,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
) -> Dict[str, Any]:
    """Collect requested GPU hours for Mainline cards from AIS experiment statistics rows."""
    start_date, end_date, now = _normalize_range(start_date, end_date, days)
    windows = _date_windows(start_date, end_date, now)
    range_start = windows[0][1] if windows else datetime.combine(start_date, time.min, tzinfo=_SG_TIMEZONE)
    range_end = windows[-1][2] if windows else datetime.combine(end_date, time.min, tzinfo=_SG_TIMEZONE)

    async with httpx.AsyncClient(timeout=_AIS_ACCOUNTING_TIMEOUT_SECONDS) as client:
        gpu_duration_results = await asyncio.gather(*[
            collect_project_requested_gpu_duration_seconds(
                project_id=item["project_id"],
                start=range_start,
                end=range_end,
                cache_start_key=start_date.isoformat(),
                cache_end_key=end_date.isoformat(),
                zone=zone,
                gpu_product_model=gpu_product_model,
                client=client,
            )
            for item in _MAINLINE_GPU_PROJECTS
        ], return_exceptions=True)

    items: list[Dict[str, Any]] = []
    for project_item, gpu_duration_result in zip(_MAINLINE_GPU_PROJECTS, gpu_duration_results):
        item: Dict[str, Any] = {
            "stage": project_item["stage"],
            "project_id": project_item["project_id"],
        }
        if isinstance(gpu_duration_result, int):
            item["gpu_duration_sec"] = gpu_duration_result
            item["gpu_hours"] = _round_metric(gpu_duration_result / 3600, 2)
        items.append(item)

    return {
        "zone": zone,
        "gpu_product_model": gpu_product_model,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "method": "statistics_average_experiment_rows",
        "items": items,
    }


async def collect_mainline_gpu_hours_request_series(
    *,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    days: int = 7,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
) -> Dict[str, Any]:
    """Collect requested GPU hours by step-integrating the ``gpu_number_request`` series."""
    start_date, end_date, now = _normalize_range(start_date, end_date, days)
    windows = _date_windows(start_date, end_date, now)
    range_start = windows[0][1] if windows else datetime.combine(start_date, time.min, tzinfo=_SG_TIMEZONE)
    range_end = windows[-1][2] if windows else datetime.combine(end_date, time.min, tzinfo=_SG_TIMEZONE)

    async with httpx.AsyncClient(timeout=_AIS_ACCOUNTING_TIMEOUT_SECONDS) as client:
        gpu_duration_results = await asyncio.gather(*[
            collect_project_request_series_gpu_duration_seconds(
                project_id=item["project_id"],
                start=range_start,
                end=range_end,
                cache_start_key=start_date.isoformat(),
                cache_end_key=end_date.isoformat(),
                zone=zone,
                gpu_product_model=gpu_product_model,
                client=client,
            )
            for item in _MAINLINE_GPU_PROJECTS
        ], return_exceptions=True)

    items: list[Dict[str, Any]] = []
    for project_item, gpu_duration_result in zip(_MAINLINE_GPU_PROJECTS, gpu_duration_results):
        item: Dict[str, Any] = {
            "stage": project_item["stage"],
            "project_id": project_item["project_id"],
        }
        if isinstance(gpu_duration_result, int):
            item["gpu_duration_sec"] = gpu_duration_result
            item["gpu_hours"] = _round_metric(gpu_duration_result / 3600, 2)
        items.append(item)

    return {
        "zone": zone,
        "gpu_product_model": gpu_product_model,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "method": "gpu_number_request_step_integral",
        "items": items,
    }


async def collect_mainline_gpu_hours(
    *,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    days: int = 7,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
) -> Dict[str, Any]:
    """Collect Mainline requested GPU hours using the production dashboard method."""
    return await collect_mainline_gpu_hours_request_series(
        start_date=start_date,
        end_date=end_date,
        days=days,
        zone=zone,
        gpu_product_model=gpu_product_model,
    )


async def collect_mainline_gpu_hours_comparison(
    *,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    days: int = 7,
    zone: str = "offline-sg12",
    gpu_product_model: str = "H100-80GiB",
) -> Dict[str, Any]:
    """Compare experiment-row GPU hours with gpu_number_request step-integral GPU hours."""
    average_data, series_data = await asyncio.gather(
        collect_mainline_gpu_hours_statistics_average(
            start_date=start_date,
            end_date=end_date,
            days=days,
            zone=zone,
            gpu_product_model=gpu_product_model,
        ),
        collect_mainline_gpu_hours_request_series(
            start_date=start_date,
            end_date=end_date,
            days=days,
            zone=zone,
            gpu_product_model=gpu_product_model,
        ),
    )
    average_by_stage = {
        item.get("stage"): item
        for item in average_data.get("items", [])
        if isinstance(item, dict)
    }
    series_by_stage = {
        item.get("stage"): item
        for item in series_data.get("items", [])
        if isinstance(item, dict)
    }

    items: list[Dict[str, Any]] = []
    total_average_hours = 0.0
    total_series_hours = 0.0
    for project_item in _MAINLINE_GPU_PROJECTS:
        stage = project_item["stage"]
        average_item = average_by_stage.get(stage) or {}
        series_item = series_by_stage.get(stage) or {}
        average_hours = average_item.get("gpu_hours")
        series_hours = series_item.get("gpu_hours")
        item: Dict[str, Any] = {
            "stage": stage,
            "project_id": project_item["project_id"],
        }
        if isinstance(average_item.get("gpu_duration_sec"), int):
            item["statistics_average_gpu_duration_sec"] = average_item["gpu_duration_sec"]
        if isinstance(series_item.get("gpu_duration_sec"), int):
            item["request_series_gpu_duration_sec"] = series_item["gpu_duration_sec"]
        if isinstance(average_hours, (int, float)):
            item["statistics_average_gpu_hours"] = _round_metric(_num(average_hours), 2)
            total_average_hours += _num(average_hours)
        if isinstance(series_hours, (int, float)):
            item["request_series_gpu_hours"] = _round_metric(_num(series_hours), 2)
            total_series_hours += _num(series_hours)
        if isinstance(average_hours, (int, float)) and isinstance(series_hours, (int, float)):
            diff_hours = _num(series_hours) - _num(average_hours)
            item["diff_gpu_hours"] = _round_metric(diff_hours, 2)
            item["diff_percent"] = _round_metric(diff_hours / _num(average_hours) * 100, 2) if _num(average_hours) else None
        items.append(item)

    total_diff_hours = total_series_hours - total_average_hours
    total_diff_percent = (
        _round_metric(total_diff_hours / total_average_hours * 100, 2)
        if total_average_hours
        else None
    )
    return {
        "zone": zone,
        "gpu_product_model": gpu_product_model,
        "start_date": average_data.get("start_date") or series_data.get("start_date"),
        "end_date": average_data.get("end_date") or series_data.get("end_date"),
        "methods": {
            "statistics_average": "statistics/average experiment rows using GPUNumber.request and run overlap",
            "request_series": "gpu_number_request series left-step integral",
        },
        "items": items,
        "totals": {
            "statistics_average_gpu_hours": _round_metric(total_average_hours, 2),
            "request_series_gpu_hours": _round_metric(total_series_hours, 2),
            "diff_gpu_hours": _round_metric(total_diff_hours, 2),
            "diff_percent": total_diff_percent,
        },
    }


async def collect_mainline_gpu_activity(
    *,
    range_seconds: int = 3600,
    start: Optional[int] = None,
    end: Optional[int] = None,
    step: int = 60,
) -> Dict[str, Any]:
    """Collect Mainline Pretrain/SFT/RL Tensor Core and SM activity from Prometheus."""
    start, end = _normalize_prometheus_range(range_seconds=range_seconds, start=start, end=end)
    concurrency = max(1, settings.monitor_query_concurrency)
    semaphore = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)

    async def query_stage_metric(
        metric_spec: dict[str, str],
        project_item: dict[str, Any],
        client: httpx.AsyncClient,
    ) -> tuple[Dict[str, Any], list[str]]:
        stage = str(project_item["stage"])
        project_id = int(project_item["project_id"])
        namespace = _mainline_project_namespace(project_id)
        query = build_mainline_gpu_activity_query(metric_spec["metric_name"], namespace)
        warnings: list[str] = []
        points: list[Dict[str, Any]] = []

        try:
            async with semaphore:
                payload = await _post_prometheus_range_query(
                    client,
                    query=query,
                    start=start,
                    end=end,
                    step=step,
                )
            points, parse_warnings = parse_prometheus_range_points(payload)
            if not points:
                warnings.append(f"{metric_spec['title']} {stage}: no data for namespace {namespace}.")
            warnings.extend(f"{metric_spec['title']} {stage}: {warning}" for warning in parse_warnings)
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            warnings.append(f"{metric_spec['title']} {stage}: Prometheus HTTP {status_code}.")
        except httpx.RequestError as exc:
            warnings.append(f"{metric_spec['title']} {stage}: Prometheus request failed: {exc}.")

        return {
            "stage": stage,
            "project_id": project_id,
            "namespace": namespace,
            "query": query,
            "points": points,
            "summary": _summarize_activity_points(points),
        }, warnings

    async def query_metric(metric_spec: dict[str, str], client: httpx.AsyncClient) -> tuple[Dict[str, Any], list[str]]:
        stage_results = await asyncio.gather(*[
            query_stage_metric(metric_spec, project_item, client)
            for project_item in _MAINLINE_GPU_PROJECTS
        ])
        series: list[Dict[str, Any]] = []
        warnings: list[str] = []
        for stage_series, stage_warnings in stage_results:
            series.append(stage_series)
            warnings.extend(stage_warnings)
        return {
            "key": metric_spec["key"],
            "title": metric_spec["title"],
            "unit": "%",
            "series": series,
        }, warnings

    async with httpx.AsyncClient(timeout=settings.monitor_query_timeout_seconds, limits=limits) as client:
        metric_results = await asyncio.gather(*[
            query_metric(metric_spec, client)
            for metric_spec in _MAINLINE_GPU_ACTIVITY_METRICS
        ])

    metrics: list[Dict[str, Any]] = []
    warnings: list[str] = []
    for metric, metric_warnings in metric_results:
        metrics.append(metric)
        warnings.extend(metric_warnings)

    return {
        "start": start,
        "end": end,
        "step": step,
        "metrics": metrics,
        "warnings": warnings,
    }


if __name__ == "__main__":
    import asyncio

    print(asyncio.run(get_statistics_current(project_id=100476)))
