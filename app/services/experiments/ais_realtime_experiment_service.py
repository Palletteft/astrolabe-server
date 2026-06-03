"""AIS realtime experiment detail aggregation for the dashboard."""

import asyncio
import copy
import math
import time
from typing import Any, Dict, Optional

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.config import settings
from app.repositories.user_repository import UserRepository
from app.services.experiments.monitor_service import (
    GPU_METRIC_OVERALL_SPECS,
    MonitorOverallMetricSpec,
    build_overall_monitor_query,
    parse_prometheus_matrix,
    resolve_monitor_app,
    summarize_points,
)

_AIS_TIMEOUT_SECONDS = 30.0
_DETAIL_CONCURRENCY = 8
_GPU_UTILIZATION_CONCURRENCY = 4
_GPU_UTILIZATION_STEP_SECONDS = 60
_GPU_UTILIZATION_MAX_POINTS = 1440
_GPU_UTILIZATION_DEFAULT_RANGE = "1h"
_GPU_UTILIZATION_RANGE_SECONDS_BY_KEY = {
    "1h": 60 * 60,
    "3h": 3 * 60 * 60,
    "6h": 6 * 60 * 60,
    "12h": 12 * 60 * 60,
    "24h": 24 * 60 * 60,
    "3d": 3 * 24 * 60 * 60,
    "7d": 7 * 24 * 60 * 60,
}
_GPU_UTILIZATION_SINCE_START = "since_start"
_GPU_ACTIVITY_METRIC_SPECS: tuple[MonitorOverallMetricSpec, ...] = (
    MonitorOverallMetricSpec(
        key="gpu_utilization",
        title="GPU Utilization",
        unit="%",
        metric_name="DCGM_FI_PROF_GR_ENGINE_ACTIVE",
        include_app=True,
        scale="100",
    ),
    MonitorOverallMetricSpec(
        key="sm_activity",
        title="SM Active",
        unit="%",
        metric_name="DCGM_FI_PROF_SM_ACTIVE",
        include_app=True,
        scale="100",
    ),
    MonitorOverallMetricSpec(
        key="tensor_core_activity",
        title="Tensor Core Active",
        unit="%",
        metric_name="DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
        include_app=True,
        scale="100",
    ),
    MonitorOverallMetricSpec(
        key="dram_activity",
        title="DRAM Active",
        unit="%",
        metric_name="DCGM_FI_PROF_DRAM_ACTIVE",
        include_app=True,
        scale="100",
    ),
)
_CACHE_TTL_SECONDS = 30 * 60
_CACHE_LOCK = asyncio.Lock()
_CACHE: dict[tuple[int, str, int, str, bool, str], tuple[float, Dict[str, Any]]] = {}


class AisRealtimeExperimentError(Exception):
    """Raised when the AIS realtime experiment API returns an invalid response."""

    def __init__(self, message: str, status_code: Optional[int] = None, body: Any = None):
        self.message = message
        self.status_code = status_code
        self.body = body
        super().__init__(message)


def _headers(token: Optional[str] = None) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {token if token is not None else settings.ais_cli_token}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }


def _check_ais_response(resp: httpx.Response) -> Dict[str, Any]:
    try:
        payload = resp.json()
    except ValueError as exc:
        raise AisRealtimeExperimentError(
            f"AIS experiment API returned non-JSON response: HTTP {resp.status_code}",
            status_code=resp.status_code,
            body=resp.text,
        ) from exc

    if resp.status_code != 200:
        message = payload.get("msg") or payload.get("message") or resp.text
        raise AisRealtimeExperimentError(
            message or f"AIS experiment API failed: HTTP {resp.status_code}",
            status_code=resp.status_code,
            body=payload,
        )

    if payload.get("code") != 200:
        message = payload.get("msg") or payload.get("message") or "AIS experiment API failed"
        raise AisRealtimeExperimentError(message, body=payload)

    return payload


def _rows_from_realtime_jobs(payload: Dict[str, Any]) -> list[Dict[str, Any]]:
    data = payload.get("data")
    if not isinstance(data, dict):
        return []
    rows = data.get("data")
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _list_or_empty(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _dict_or_none(value: Any) -> Optional[Dict[str, Any]]:
    return value if isinstance(value, dict) else None


def _int_or_none(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _cache_key(
    project_id: int,
    zone: str,
    gpu_id: int,
    resource_type: str,
    include_gpu_utilization: bool,
    gpu_utilization_range: str,
) -> tuple[int, str, int, str, bool, str]:
    return (project_id, zone, gpu_id, resource_type, include_gpu_utilization, gpu_utilization_range)


async def _get_cached_result(key: tuple[int, str, int, str, bool, str]) -> Optional[Dict[str, Any]]:
    now = time.monotonic()
    async with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is None:
            return None
        expires_at, data = cached
        if expires_at <= now:
            _CACHE.pop(key, None)
            return None
        return copy.deepcopy(data)


async def _set_cached_result(key: tuple[int, str, int, str, bool, str], data: Dict[str, Any]) -> None:
    expires_at = time.monotonic() + _CACHE_TTL_SECONDS
    async with _CACHE_LOCK:
        _CACHE[key] = (expires_at, copy.deepcopy(data))


async def clear_ais_realtime_experiment_cache() -> None:
    """Clear the in-memory realtime experiment cache."""
    async with _CACHE_LOCK:
        _CACHE.clear()


def _select_detail_fields(
    *,
    summary: Dict[str, Any],
    detail: Optional[Dict[str, Any]],
    detail_error: Optional[str] = None,
) -> Dict[str, Any]:
    source = detail if isinstance(detail, dict) else {}
    run_id = _int_or_none(source.get("id")) or _int_or_none(summary.get("id")) or 0
    parent_id = _int_or_none(summary.get("parentId"))
    mode = source.get("mode")
    instances_count = _int_or_none(mode.get("instancesCount")) if isinstance(mode, dict) else None

    item = {
        "id": run_id,
        "parentId": parent_id,
        "name": source.get("name") or summary.get("name") or "",
        "description": (
            source.get("description")
            or source.get("runDescription")
            or source.get("run_description")
            or summary.get("description")
        ),
        "owner": source.get("owner") or summary.get("owner") or "",
        "entrypoint": source.get("entrypoint"),
        "env": _list_or_empty(source.get("env")),
        "filesystemList": _list_or_empty(source.get("filesystemList")),
        "image": _dict_or_none(source.get("image")),
        "instancesCount": instances_count,
        "suitDescription": source.get("suitDescription"),
        "startTime": _int_or_none(source.get("startTime")),
        "runTime": _int_or_none(source.get("runTime")),
        "datasets": _list_or_empty(source.get("datasets")),
        "modelPath": _list_or_empty(source.get("modelPath")),
        "outputModels": source.get("outputModels"),
    }
    if detail_error:
        item["detailError"] = detail_error
    return item


def _extract_pod_names(payload: Any) -> list[str]:
    candidates: Any = payload
    if isinstance(candidates, dict):
        candidates = candidates.get("data", candidates)
    if isinstance(candidates, dict):
        candidates = candidates.get("data") or candidates.get("items") or candidates.get("list") or []
    if not isinstance(candidates, list):
        return []

    pods: list[str] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        pod_name = item.get("podName") or item.get("pod_name") or item.get("name")
        if isinstance(pod_name, str) and pod_name.strip():
            pods.append(pod_name.strip())
    return pods


def _normalize_gpu_utilization_range(value: str) -> str:
    if value == _GPU_UTILIZATION_SINCE_START or value in _GPU_UTILIZATION_RANGE_SECONDS_BY_KEY:
        return value
    return _GPU_UTILIZATION_DEFAULT_RANGE


def _fallback_gpu_utilization_window_seconds(gpu_utilization_range: str) -> int:
    normalized = _normalize_gpu_utilization_range(gpu_utilization_range)
    return _GPU_UTILIZATION_RANGE_SECONDS_BY_KEY.get(normalized, _GPU_UTILIZATION_RANGE_SECONDS_BY_KEY[_GPU_UTILIZATION_DEFAULT_RANGE])


def _resolve_gpu_utilization_window(
    *,
    start_time_ms: Optional[int],
    gpu_utilization_range: str,
) -> tuple[int, int]:
    normalized = _normalize_gpu_utilization_range(gpu_utilization_range)
    now = int(time.time())
    start_epoch = int(start_time_ms / 1000) if start_time_ms and start_time_ms > 0 else None
    end = now

    if normalized == _GPU_UTILIZATION_SINCE_START:
        start = start_epoch if start_epoch is not None else end - _GPU_UTILIZATION_RANGE_SECONDS_BY_KEY[_GPU_UTILIZATION_DEFAULT_RANGE]
    else:
        start = end - _GPU_UTILIZATION_RANGE_SECONDS_BY_KEY[normalized]
        if start_epoch is not None:
            start = max(start, start_epoch)

    if start >= end:
        start = max(0, end - _GPU_UTILIZATION_STEP_SECONDS)
    return start, end


def _gpu_utilization_step_seconds(start: int, end: int) -> int:
    duration = max(_GPU_UTILIZATION_STEP_SECONDS, end - start)
    return max(_GPU_UTILIZATION_STEP_SECONDS, math.ceil(duration / _GPU_UTILIZATION_MAX_POINTS))


def _average_gpu_utilization(payload: dict[str, Any]) -> tuple[Optional[float], list[str]]:
    points, warnings = parse_prometheus_matrix(payload, merge_mode="avg")
    if not points:
        return None, warnings
    summary = summarize_points(points)
    if summary.avg is None or not math.isfinite(summary.avg):
        return None, warnings + ["Prometheus returned no finite average value."]
    return round(summary.avg, 1), warnings


def _round_optional(value: Optional[float], digits: int = 1) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return round(value, digits)


def _metric_payload(
    payload: dict[str, Any],
) -> tuple[Dict[str, Optional[float]], list[Dict[str, float | int]], list[str]]:
    points, warnings = parse_prometheus_matrix(payload, merge_mode="avg")
    if not points:
        return {"min": None, "max": None, "avg": None, "latest": None}, [], warnings
    summary = summarize_points(points)
    return (
        {
            "min": _round_optional(summary.min),
            "max": _round_optional(summary.max),
            "avg": _round_optional(summary.avg),
            "latest": _round_optional(summary.latest),
        },
        [
            {"timestamp": point.timestamp, "value": rounded}
            for point in points
            if (rounded := _round_optional(point.value)) is not None
        ],
        warnings,
    )


async def _post_prometheus_query(
    *,
    client: httpx.AsyncClient,
    query: str,
    start: int,
    end: int,
    step: int,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    base_url = settings.monitor_prometheus_base_url.rstrip("/")
    async with semaphore:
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
        raise AisRealtimeExperimentError(str(error), body=payload)
    return payload


async def _fetch_pod_names(
    *,
    client: httpx.AsyncClient,
    project_id: int,
    parent_id: int,
    run_id: int,
) -> list[str]:
    base = settings.ais_experiment_base_url.rstrip("/")
    url = f"{base}/projects/{project_id}/experiments/{parent_id}/runs/{run_id}/instances"
    response = await client.get(
        url,
        params={"current": 1, "pageSize": 50, "component": "Training", "ch": "ais-web"},
        headers={"Authorization": f"Bearer {settings.ais_token}"},
    )
    response.raise_for_status()
    return _extract_pod_names(response.json())


async def _query_gpu_utilization_for_app(
    *,
    client: httpx.AsyncClient,
    project_id: int,
    app: str,
    start: int,
    end: int,
    step: int,
    semaphore: asyncio.Semaphore,
) -> tuple[Optional[float], list[str]]:
    spec = GPU_METRIC_OVERALL_SPECS[0]
    namespace = f"aip-svc-{project_id}"
    query = build_overall_monitor_query(spec, namespace=namespace, app=app, aggregate="avg")
    payload = await _post_prometheus_query(
        client=client,
        query=query,
        start=start,
        end=end,
        step=step,
        semaphore=semaphore,
    )
    return _average_gpu_utilization(payload)


def _empty_gpu_activity_metrics(warnings: list[str]) -> list[Dict[str, Any]]:
    return [
        {
            "key": spec.key,
            "title": spec.title,
            "unit": spec.unit,
            "value": None,
            "summary": {"min": None, "max": None, "avg": None, "latest": None},
            "points": [],
            "warnings": warnings,
        }
        for spec in _GPU_ACTIVITY_METRIC_SPECS
    ]


async def _query_gpu_activity_metric_for_app(
    *,
    client: httpx.AsyncClient,
    project_id: int,
    app: str,
    spec: MonitorOverallMetricSpec,
    start: int,
    end: int,
    step: int,
    semaphore: asyncio.Semaphore,
) -> Dict[str, Any]:
    namespace = f"aip-svc-{project_id}"
    query = build_overall_monitor_query(spec, namespace=namespace, app=app, aggregate="avg")
    try:
        payload = await _post_prometheus_query(
            client=client,
            query=query,
            start=start,
            end=end,
            step=step,
            semaphore=semaphore,
        )
        summary, points, warnings = _metric_payload(payload)
    except (AisRealtimeExperimentError, httpx.HTTPError) as exc:
        summary = {"min": None, "max": None, "avg": None, "latest": None}
        points = []
        warnings = [str(exc)]

    return {
        "key": spec.key,
        "title": spec.title,
        "unit": spec.unit,
        "value": summary["avg"],
        "summary": summary,
        "points": points,
        "warnings": warnings,
    }


async def _query_gpu_activity_metrics_for_app(
    *,
    client: httpx.AsyncClient,
    project_id: int,
    app: str,
    start: int,
    end: int,
    step: int,
    semaphore: asyncio.Semaphore,
) -> list[Dict[str, Any]]:
    return await asyncio.gather(
        *(
            _query_gpu_activity_metric_for_app(
                client=client,
                project_id=project_id,
                app=app,
                spec=spec,
                start=start,
                end=end,
                step=step,
                semaphore=semaphore,
            )
            for spec in _GPU_ACTIVITY_METRIC_SPECS
        )
    )


def _has_metric_values(metrics: list[Dict[str, Any]]) -> bool:
    return any(isinstance(metric.get("value"), (int, float)) for metric in metrics)


async def _query_run_gpu_utilization(
    *,
    client: httpx.AsyncClient,
    project_id: int,
    parent_id: Optional[int],
    run_id: int,
    run_name: str,
    start_time_ms: Optional[int],
    gpu_utilization_range: str,
    semaphore: asyncio.Semaphore,
) -> Dict[str, Any]:
    start, end = _resolve_gpu_utilization_window(
        start_time_ms=start_time_ms,
        gpu_utilization_range=gpu_utilization_range,
    )
    step = _gpu_utilization_step_seconds(start, end)
    app, warnings = resolve_monitor_app(run_name, [])
    if not app:
        return {
            "gpuUtilization": None,
            "gpuUtilizationWindowSeconds": end - start,
            "gpuUtilizationError": "; ".join(warnings),
        }

    try:
        value, query_warnings = await _query_gpu_utilization_for_app(
            client=client,
            project_id=project_id,
            app=app,
            start=start,
            end=end,
            step=step,
            semaphore=semaphore,
        )
    except (AisRealtimeExperimentError, httpx.HTTPError) as exc:
        value = None
        query_warnings = [str(exc)]

    if value is not None:
        return {
            "gpuUtilization": value,
            "gpuUtilizationWindowSeconds": end - start,
        }

    if parent_id is not None:
        try:
            pods = await _fetch_pod_names(client=client, project_id=project_id, parent_id=parent_id, run_id=run_id)
            fallback_app, fallback_warnings = resolve_monitor_app(run_name, pods)
            if fallback_app and fallback_app != app:
                value, fallback_query_warnings = await _query_gpu_utilization_for_app(
                    client=client,
                    project_id=project_id,
                    app=fallback_app,
                    start=start,
                    end=end,
                    step=step,
                    semaphore=semaphore,
                )
                if value is not None:
                    return {
                        "gpuUtilization": value,
                        "gpuUtilizationWindowSeconds": end - start,
                    }
                query_warnings = [*query_warnings, *fallback_warnings, *fallback_query_warnings]
            else:
                query_warnings = [*query_warnings, *fallback_warnings]
        except (httpx.HTTPError, AisRealtimeExperimentError) as exc:
            query_warnings.append(f"Failed to fetch AIS pod instances: {exc}")

    return {
        "gpuUtilization": None,
        "gpuUtilizationWindowSeconds": end - start,
        "gpuUtilizationError": "; ".join(warning for warning in query_warnings if warning) or "No GPU utilization data.",
    }


async def collect_ais_realtime_run_gpu_metrics(
    *,
    project_id: int,
    parent_id: Optional[int],
    run_id: int,
    run_name: str,
    start_time_ms: Optional[int],
    gpu_utilization_range: str = _GPU_UTILIZATION_DEFAULT_RANGE,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Return run-scoped GPU activity metrics from Prometheus."""

    gpu_utilization_range = _normalize_gpu_utilization_range(gpu_utilization_range)
    start, end = _resolve_gpu_utilization_window(
        start_time_ms=start_time_ms,
        gpu_utilization_range=gpu_utilization_range,
    )
    step = _gpu_utilization_step_seconds(start, end)
    semaphore = asyncio.Semaphore(_GPU_UTILIZATION_CONCURRENCY)

    async def _collect(active_client: httpx.AsyncClient) -> Dict[str, Any]:
        app, resolution_warnings = resolve_monitor_app(run_name, [])
        warnings: list[str] = []
        if not app:
            fallback_resolution_warnings = list(resolution_warnings)
            if parent_id is not None:
                try:
                    pods = await _fetch_pod_names(
                        client=active_client,
                        project_id=project_id,
                        parent_id=parent_id,
                        run_id=run_id,
                    )
                    app, pod_warnings = resolve_monitor_app(run_name, pods)
                    fallback_resolution_warnings = [*fallback_resolution_warnings, *pod_warnings]
                except (httpx.HTTPError, AisRealtimeExperimentError) as exc:
                    fallback_resolution_warnings.append(f"Failed to fetch AIS pod instances: {exc}")
            if not app:
                warnings.extend(fallback_resolution_warnings)

        if not app:
            return {
                "projectId": project_id,
                "parentId": parent_id,
                "runId": run_id,
                "runName": run_name,
                "gpuUtilizationRange": gpu_utilization_range,
                "windowSeconds": end - start,
                "metrics": _empty_gpu_activity_metrics(warnings),
                "warnings": warnings,
            }

        metrics = await _query_gpu_activity_metrics_for_app(
            client=active_client,
            project_id=project_id,
            app=app,
            start=start,
            end=end,
            step=step,
            semaphore=semaphore,
        )

        if not _has_metric_values(metrics):
            warnings.extend(warning for warning in resolution_warnings if warning not in warnings)

        if not _has_metric_values(metrics) and parent_id is not None:
            try:
                pods = await _fetch_pod_names(
                    client=active_client,
                    project_id=project_id,
                    parent_id=parent_id,
                    run_id=run_id,
                )
                fallback_app, fallback_warnings = resolve_monitor_app(run_name, pods)
                warnings = [*warnings, *fallback_warnings]
                if fallback_app and fallback_app != app:
                    fallback_metrics = await _query_gpu_activity_metrics_for_app(
                        client=active_client,
                        project_id=project_id,
                        app=fallback_app,
                        start=start,
                        end=end,
                        step=step,
                        semaphore=semaphore,
                    )
                    if _has_metric_values(fallback_metrics):
                        metrics = fallback_metrics
                        app = fallback_app
                    else:
                        metrics = [
                            {
                                **metric,
                                "warnings": [
                                    *(metric.get("warnings") or []),
                                    *(fallback_metric.get("warnings") or []),
                                ],
                            }
                            for metric, fallback_metric in zip(metrics, fallback_metrics)
                        ]
            except (httpx.HTTPError, AisRealtimeExperimentError) as exc:
                warnings.append(f"Failed to fetch AIS pod instances: {exc}")

        return {
            "projectId": project_id,
            "parentId": parent_id,
            "runId": run_id,
            "runName": run_name,
            "gpuUtilizationRange": gpu_utilization_range,
            "windowSeconds": end - start,
            "app": app,
            "metrics": metrics,
            "warnings": [warning for warning in warnings if warning],
        }

    if client is not None:
        return await _collect(client)

    async with httpx.AsyncClient(timeout=_AIS_TIMEOUT_SECONDS) as local_client:
        return await _collect(local_client)


async def _attach_owner_teams(items: list[Dict[str, Any]], session: AsyncSession) -> None:
    owners = [str(item.get("owner") or "").strip().lower() for item in items]
    team_by_email = await UserRepository(session).get_team_map_by_emails(owners)
    for item in items:
        owner = str(item.get("owner") or "").strip().lower()
        item["ownerTeam"] = team_by_email.get(owner)


async def _fetch_realtime_jobs(
    *,
    client: httpx.AsyncClient,
    project_id: int,
    zone: str,
    gpu_id: int,
    resource_type: str,
    token: Optional[str],
) -> list[Dict[str, Any]]:
    base = settings.ais_cli_host.rstrip("/")
    url = f"{base}/api/experiment/v1/projects/{project_id}/realtimejobs"
    resp = await client.get(
        url,
        params={"zone": zone, "gpuId": gpu_id, "type": resource_type},
        headers=_headers(token),
    )
    return _rows_from_realtime_jobs(_check_ais_response(resp))


async def _fetch_run_detail(
    *,
    client: httpx.AsyncClient,
    project_id: int,
    parent_id: int,
    run_id: int,
    token: Optional[str],
) -> Dict[str, Any]:
    base = settings.ais_cli_host.rstrip("/")
    url = f"{base}/api/experiment/v1/projects/{project_id}/experiments/{parent_id}/runs/{run_id}"
    resp = await client.get(url, headers=_headers(token))
    payload = _check_ais_response(resp)
    data = payload.get("data")
    if not isinstance(data, dict):
        raise AisRealtimeExperimentError("AIS experiment run detail response missing data object", body=payload)
    return data


async def collect_ais_realtime_experiment_details(
    *,
    project_id: int,
    zone: str = "offline-sg12",
    gpu_id: int = 8,
    resource_type: str = "gpu",
    token: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
    session: Optional[AsyncSession] = None,
    force_refresh: bool = False,
    include_gpu_utilization: bool = True,
    gpu_utilization_range: str = _GPU_UTILIZATION_DEFAULT_RANGE,
) -> Dict[str, Any]:
    """List realtime AIS jobs, fetch each run detail, and return dashboard fields."""

    gpu_utilization_range = _normalize_gpu_utilization_range(gpu_utilization_range)
    key = _cache_key(project_id, zone, gpu_id, resource_type, include_gpu_utilization, gpu_utilization_range)
    if not force_refresh:
        cached = await _get_cached_result(key)
        if cached is not None:
            if session is not None:
                await _attach_owner_teams(cached.get("items", []), session)
            return cached

    async def _collect(active_client: httpx.AsyncClient) -> Dict[str, Any]:
        summaries = await _fetch_realtime_jobs(
            client=active_client,
            project_id=project_id,
            zone=zone,
            gpu_id=gpu_id,
            resource_type=resource_type,
            token=token,
        )
        semaphore = asyncio.Semaphore(_DETAIL_CONCURRENCY)
        monitor_semaphore = asyncio.Semaphore(_GPU_UTILIZATION_CONCURRENCY)

        async def load_one(summary: Dict[str, Any]) -> Dict[str, Any]:
            run_id = _int_or_none(summary.get("id"))
            parent_id = _int_or_none(summary.get("parentId"))
            if run_id is None or parent_id is None:
                return _select_detail_fields(
                    summary=summary,
                    detail=None,
                    detail_error="Realtime job is missing id or parentId.",
                )
            try:
                async with semaphore:
                    detail = await _fetch_run_detail(
                        client=active_client,
                        project_id=project_id,
                        parent_id=parent_id,
                        run_id=run_id,
                        token=token,
                    )
            except (AisRealtimeExperimentError, httpx.HTTPError) as exc:
                item = _select_detail_fields(summary=summary, detail=None, detail_error=str(exc))
            else:
                item = _select_detail_fields(summary=summary, detail=detail)

            if include_gpu_utilization:
                try:
                    item.update(
                        await _query_run_gpu_utilization(
                            client=active_client,
                            project_id=project_id,
                            parent_id=parent_id,
                            run_id=run_id,
                            run_name=item.get("name") or "",
                            start_time_ms=_int_or_none(item.get("startTime")),
                            gpu_utilization_range=gpu_utilization_range,
                            semaphore=monitor_semaphore,
                        )
                    )
                except Exception as exc:  # Keep the dashboard list available if monitoring is down.
                    item.update(
                        {
                            "gpuUtilization": None,
                            "gpuUtilizationWindowSeconds": _fallback_gpu_utilization_window_seconds(gpu_utilization_range),
                            "gpuUtilizationError": str(exc),
                        }
                    )
            return item

        items = await asyncio.gather(*(load_one(summary) for summary in summaries))
        if session is not None:
            await _attach_owner_teams(items, session)
        return {
            "projectId": project_id,
            "zone": zone,
            "gpuId": gpu_id,
            "type": resource_type,
            "gpuUtilizationRange": gpu_utilization_range,
            "total": len(items),
            "items": items,
        }

    if client is not None:
        data = await _collect(client)
    else:
        async with httpx.AsyncClient(timeout=_AIS_TIMEOUT_SECONDS) as local_client:
            data = await _collect(local_client)

    await _set_cached_result(key, data)
    return copy.deepcopy(data)
