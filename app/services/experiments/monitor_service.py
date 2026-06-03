import asyncio
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Literal, Optional

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.config import settings
from app.infra.db.models.experiment_run import ExperimentRun
from app.repositories.experiment_run_repository import ExperimentRunRepository
from app.schemas.experiment import (
    ExperimentMonitorMetric,
    ExperimentMonitorMetricPoint,
    ExperimentMonitorMetricSeries,
    ExperimentMonitorMetricSummary,
    ExperimentMonitorMetricsData,
    ExperimentMonitorVariables,
)


AggregateMode = Literal["avg", "max", "min", "sum"]
POD_ROLE_SUFFIX_PATTERN = re.compile(r"-(?:master|worker|chief|launcher|ps)-\d+$")


@dataclass(frozen=True)
class MonitorMetricSpec:
    key: str
    title: str
    unit: str
    metric_name: str
    scale: Optional[str] = None
    aggregate_modes: tuple[AggregateMode, ...] = ("avg", "max", "min")


@dataclass(frozen=True)
class MonitorInstanceMetricSpec:
    key: str
    title: str
    unit: str
    metric_name: str
    legend_fields: tuple[str, ...]
    scale: Optional[str] = None


@dataclass(frozen=True)
class MonitorOverallMetricSpec:
    key: str
    title: str
    unit: str
    metric_name: str
    include_app: bool = False
    scale: Optional[str] = None
    aggregate_modes: tuple[AggregateMode, ...] = ("avg",)


@dataclass(frozen=True)
class MonitorAggregateSpec:
    key: AggregateMode
    title: str


OVERALL_METRIC_SPECS: tuple[MonitorOverallMetricSpec, ...] = (
    MonitorOverallMetricSpec(
        key="average_cluster_gpu_util",
        title="GPU Utilization - Cluster",
        unit="%",
        metric_name="DCGM_FI_PROF_GR_ENGINE_ACTIVE",
        scale="100",
    ),
    MonitorOverallMetricSpec(
        key="cluster_mem_util",
        title="GPU Memory Used - Cluster",
        unit="MiB",
        metric_name="DCGM_FI_DEV_FB_USED",
        aggregate_modes=("sum",),
    ),
)


GPU_METRIC_OVERALL_SPECS: tuple[MonitorOverallMetricSpec, ...] = (
    MonitorOverallMetricSpec(
        key="average_experience_gpu_util",
        title="GPU Utilization - Experiment",
        unit="%",
        metric_name="DCGM_FI_PROF_GR_ENGINE_ACTIVE",
        include_app=True,
        scale="100",
    ),
)


METRIC_SPECS: tuple[MonitorMetricSpec, ...] = (
    MonitorMetricSpec(
        key="gpu_mem_used_total",
        title="GPU Memory Used - Experiment",
        unit="MiB",
        metric_name="DCGM_FI_DEV_FB_USED",
        aggregate_modes=("sum",),
    ),
    MonitorMetricSpec(
        key="gpu_tensor_active_total",
        title="Tensor Core Activity - Experiment",
        unit="%",
        metric_name="DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
        scale="100",
    ),
    MonitorMetricSpec(
        key="gpu_sm_active_total",
        title="SM Activity - Experiment",
        unit="%",
        metric_name="DCGM_FI_PROF_SM_ACTIVE",
        scale="100",
    ),
)

INSTANCE_METRIC_SPECS: tuple[MonitorInstanceMetricSpec, ...] = (
    MonitorInstanceMetricSpec(
        key="gpu_util",
        title="GPU Utilization - Instance",
        unit="%",
        metric_name="DCGM_FI_PROF_GR_ENGINE_ACTIVE",
        legend_fields=("device", "Hostname", "pod"),
        scale="100",
    ),
    MonitorInstanceMetricSpec(
        key="gpu_mem_used",
        title="GPU Memory Used - Instance",
        unit="MiB",
        metric_name="DCGM_FI_DEV_FB_USED",
        legend_fields=("device", "Hostname", "pod"),
    ),
    MonitorInstanceMetricSpec(
        key="gpu_sm_active",
        title="SM Activity - Instance",
        unit="%",
        metric_name="DCGM_FI_PROF_SM_ACTIVE",
        legend_fields=("UUID", "Hostname", "pod"),
        scale="100",
    ),
    MonitorInstanceMetricSpec(
        key="gpu_tensor_active",
        title="Tensor Core Activity - Instance",
        unit="%",
        metric_name="DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
        legend_fields=("device", "Hostname", "pod"),
        scale="100",
    ),
)

AGGREGATE_SPECS: tuple[MonitorAggregateSpec, ...] = (
    MonitorAggregateSpec(key="avg", title="Avg"),
    MonitorAggregateSpec(key="max", title="Max"),
    MonitorAggregateSpec(key="min", title="Min"),
    MonitorAggregateSpec(key="sum", title="Sum"),
)


def _promql_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _promql_regex_prefix(value: str) -> str:
    regex_prefix = re.sub(r"([\\.^$*+?{}\[\]|()])", r"\\\1", value)
    return _promql_string(f"{regex_prefix}.*")


def _strip_pod_role_suffix(name: str) -> str:
    return POD_ROLE_SUFFIX_PATTERN.sub("", name.strip())


def build_monitor_query(
    spec: MonitorMetricSpec,
    *,
    cluster: str,
    namespace: str,
    app: str,
    exp_id: str,
    aggregate: AggregateMode = "avg",
    include_cluster: bool = False,
    include_exp_id: bool = False,
) -> str:
    labels: list[str] = []
    if include_cluster:
        labels.append(f'cluster="{_promql_string(cluster)}"')
    labels.extend(
        [
            f'namespace="{_promql_string(namespace)}"',
            f'pod=~"{_promql_regex_prefix(app)}"',
        ]
    )
    if include_exp_id:
        labels.append(f'exp_id="{_promql_string(exp_id)}"')

    base = f"{aggregate}({spec.metric_name}{{{','.join(labels)}}})"
    if spec.scale:
        return f"{base} * {spec.scale}"
    return base


def build_overall_monitor_query(
    spec: MonitorOverallMetricSpec,
    *,
    namespace: str,
    app: str,
    aggregate: AggregateMode = "avg",
) -> str:
    labels = [f'namespace="{_promql_string(namespace)}"']
    if spec.include_app:
        labels.append(f'pod=~"{_promql_regex_prefix(app)}"')

    base = f"{aggregate}({spec.metric_name}{{{','.join(labels)}}})"
    if spec.scale:
        return f"{base} * {spec.scale}"
    return base


def build_instance_monitor_query(
    spec: MonitorInstanceMetricSpec,
    *,
    namespace: str,
    app: str,
) -> str:
    base = (
        f'{spec.metric_name}{{'
        f'namespace="{_promql_string(namespace)}",'
        f'pod=~"{_promql_regex_prefix(app)}"'
        f'}}'
    )
    if spec.scale:
        return f"{base} * {spec.scale}"
    return base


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


def _common_pod_prefix(pods: list[str]) -> str:
    candidates = [_strip_pod_role_suffix(pod) for pod in pods if pod.strip()]
    candidates = [candidate for candidate in candidates if candidate]
    if not candidates:
        return ""
    if len(candidates) == 1:
        return candidates[0]
    prefix = candidates[0]
    for pod in candidates[1:]:
        while prefix and not pod.startswith(prefix):
            prefix = prefix[:-1]
    return prefix.rstrip("-_.")


def resolve_monitor_app(run_name: Optional[str], pods: list[str]) -> tuple[str, list[str]]:
    warnings: list[str] = []
    raw_candidate = (run_name or "").strip()
    candidate = _strip_pod_role_suffix(raw_candidate) if raw_candidate else ""
    if raw_candidate and candidate and candidate != raw_candidate:
        warnings.append(
            f"Run name '{raw_candidate}' includes a pod role suffix; using app '{candidate}' for monitor query."
        )
    if candidate and (not pods or any(pod.startswith(candidate) for pod in pods)):
        return candidate, warnings

    fallback = _common_pod_prefix(pods)
    if fallback:
        if candidate:
            warnings.append(
                f"Run name '{candidate}' does not match AIS pod names; using pod prefix '{fallback}' for monitor query."
            )
        return fallback, warnings

    if candidate:
        warnings.append("AIS pod names were unavailable; using run name for monitor query.")
        return candidate, warnings
    return "", ["Unable to resolve app variable from run name or AIS pod instances."]


def summarize_points(points: list[ExperimentMonitorMetricPoint]) -> ExperimentMonitorMetricSummary:
    if not points:
        return ExperimentMonitorMetricSummary()
    values = [point.value for point in points]
    return ExperimentMonitorMetricSummary(
        min=min(values),
        max=max(values),
        avg=sum(values) / len(values),
        latest=values[-1],
    )


def resolve_query_window(
    *,
    range_seconds: int,
    start: Optional[int] = None,
    end: Optional[int] = None,
    now: Optional[int] = None,
) -> tuple[int, int]:
    resolved_end = int(end if end is not None else (now if now is not None else time.time()))
    resolved_start = int(start if start is not None else resolved_end - range_seconds)
    if resolved_start >= resolved_end:
        raise ValueError("Invalid monitor time range: start must be before end")
    return resolved_start, resolved_end


def parse_prometheus_matrix(payload: dict[str, Any], *, merge_mode: AggregateMode) -> tuple[list[ExperimentMonitorMetricPoint], list[str]]:
    warnings: list[str] = []
    data = payload.get("data") if isinstance(payload, dict) else None
    result = data.get("result") if isinstance(data, dict) else None
    if not isinstance(result, list) or not result:
        return [], ["Prometheus returned no series."]

    by_timestamp: dict[int, list[float]] = {}
    skipped = 0
    for series in result:
        if not isinstance(series, dict):
            continue
        values = series.get("values")
        if not isinstance(values, list):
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
        warnings.append(f"Skipped {skipped} non-numeric Prometheus value(s).")
    if len(result) > 1:
        warnings.append(f"Prometheus returned {len(result)} series; merged values by timestamp using {merge_mode}.")
    if not by_timestamp:
        return [], warnings + ["Prometheus returned no numeric points."]

    points: list[ExperimentMonitorMetricPoint] = []
    for timestamp in sorted(by_timestamp):
        values = by_timestamp[timestamp]
        if merge_mode == "avg":
            merged = sum(values) / len(values)
        elif merge_mode == "max":
            merged = max(values)
        else:
            merged = min(values)
        points.append(ExperimentMonitorMetricPoint(timestamp=timestamp, value=merged))
    return points, warnings


def _extract_metric_labels(metric: Any) -> dict[str, str]:
    if not isinstance(metric, dict):
        return {}
    labels: dict[str, str] = {}
    for key, value in metric.items():
        if value is None:
            continue
        labels[str(key)] = str(value)
    return labels


def _get_label_value(labels: dict[str, str], field: str) -> str:
    value = labels.get(field)
    if value:
        return value
    lowered = field.lower()
    for key, candidate in labels.items():
        if key.lower() == lowered and candidate:
            return candidate
    return "-"


def render_metric_legend(labels: dict[str, str], fields: tuple[str, ...]) -> str:
    return ",".join(_get_label_value(labels, field) for field in fields)


def parse_prometheus_instance_series(
    payload: dict[str, Any],
    *,
    query: str,
    legend_fields: tuple[str, ...],
) -> tuple[list[ExperimentMonitorMetricSeries], list[str]]:
    warnings: list[str] = []
    data = payload.get("data") if isinstance(payload, dict) else None
    result = data.get("result") if isinstance(data, dict) else None
    if not isinstance(result, list) or not result:
        return [], ["Prometheus returned no series."]

    parsed_series: list[ExperimentMonitorMetricSeries] = []
    skipped = 0
    for index, raw_series in enumerate(result):
        if not isinstance(raw_series, dict):
            skipped += 1
            continue
        labels = _extract_metric_labels(raw_series.get("metric"))
        values = raw_series.get("values")
        if not isinstance(values, list):
            skipped += 1
            continue

        points: list[ExperimentMonitorMetricPoint] = []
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
            points.append(ExperimentMonitorMetricPoint(timestamp=timestamp, value=value))

        if not points:
            warnings.append(f"Series {index + 1} returned no numeric points.")
            continue

        legend = render_metric_legend(labels, legend_fields)
        parsed_series.append(
            ExperimentMonitorMetricSeries(
                key=f"series_{index}",
                title=legend,
                legend=legend,
                labels=labels,
                query=query,
                points=points,
                summary=summarize_points(points),
            )
        )

    if skipped:
        warnings.append(f"Skipped {skipped} invalid Prometheus series value(s).")
    if not parsed_series:
        return [], warnings + ["Prometheus returned no numeric points."]
    return parsed_series, warnings


class ExperimentMonitorService:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_monitor_metrics(
        self,
        run_id: int,
        *,
        range_seconds: int = 86400,
        step: int = 60,
        start: Optional[int] = None,
        end: Optional[int] = None,
    ) -> ExperimentMonitorMetricsData:
        repo = ExperimentRunRepository(self.session)
        run = await repo.get_by_id(run_id)
        if run is None:
            raise ValueError(f"ExperimentRun not found: run_id={run_id}")

        warnings: list[str] = []
        pods: list[str] = []
        try:
            pods = await self._fetch_pod_names(run)
        except httpx.HTTPStatusError as exc:
            warnings.append(f"Failed to fetch AIS pod instances: HTTP {exc.response.status_code}.")
        except httpx.RequestError as exc:
            warnings.append(f"Failed to fetch AIS pod instances: {exc}.")

        app, app_warnings = resolve_monitor_app(run.experiment_run_name, pods)
        warnings.extend(app_warnings)
        if not app:
            raise ValueError("Unable to resolve monitor app variable")

        cluster = settings.monitor_default_cluster
        namespace = f"aip-svc-{run.ais_project_id}"
        exp_id = run.ais_experiment_id
        start, end = resolve_query_window(range_seconds=range_seconds, start=start, end=end)
        variables = ExperimentMonitorVariables(
            cluster=cluster,
            namespace=namespace,
            app=app,
            exp_id=exp_id,
            pod_regex=f"{app}.*",
            pods=pods,
        )

        concurrency = max(1, settings.monitor_query_concurrency)
        semaphore = asyncio.Semaphore(concurrency)
        limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
        async with httpx.AsyncClient(timeout=settings.monitor_query_timeout_seconds, limits=limits) as client:
            metric_results = await asyncio.gather(
                *(
                    self._query_overall_metric(
                        spec,
                        namespace=namespace,
                        app=app,
                        start=start,
                        end=end,
                        step=step,
                        client=client,
                        semaphore=semaphore,
                    )
                    for spec in OVERALL_METRIC_SPECS
                ),
                *(
                    self._query_metric(
                        spec,
                        cluster=cluster,
                        namespace=namespace,
                        app=app,
                        exp_id=exp_id,
                        start=start,
                        end=end,
                        step=step,
                        client=client,
                        semaphore=semaphore,
                    )
                    for spec in METRIC_SPECS
                ),
                *(
                    self._query_overall_metric(
                        spec,
                        namespace=namespace,
                        app=app,
                        start=start,
                        end=end,
                        step=step,
                        client=client,
                        semaphore=semaphore,
                    )
                    for spec in GPU_METRIC_OVERALL_SPECS
                ),
                *(
                    self._query_instance_metric(
                        spec,
                        namespace=namespace,
                        app=app,
                        start=start,
                        end=end,
                        step=step,
                        client=client,
                        semaphore=semaphore,
                    )
                    for spec in INSTANCE_METRIC_SPECS
                ),
            )

        overall_count = len(OVERALL_METRIC_SPECS)
        total_count = len(METRIC_SPECS)
        gpu_overall_count = len(GPU_METRIC_OVERALL_SPECS)
        overall_metrics = [metric for metric, _ in metric_results[:overall_count]]
        metric_start = overall_count
        gpu_overall_start = metric_start + total_count
        instance_start = gpu_overall_start + gpu_overall_count
        gpu_overall_metrics = [metric for metric, _ in metric_results[gpu_overall_start:instance_start]]
        metrics = [metric for metric, _ in metric_results[metric_start:gpu_overall_start]]
        metrics = [*gpu_overall_metrics, *metrics]
        instance_metrics = [metric for metric, _ in metric_results[instance_start:]]
        for _, metric_warnings in metric_results:
            warnings.extend(metric_warnings)

        return ExperimentMonitorMetricsData(
            run_id=run.id,
            variables=variables,
            start=start,
            end=end,
            step=step,
            overall_metrics=overall_metrics,
            metrics=metrics,
            instance_metrics=instance_metrics,
            warnings=warnings,
        )

    async def _query_overall_metric(
        self,
        spec: MonitorOverallMetricSpec,
        *,
        namespace: str,
        app: str,
        start: int,
        end: int,
        step: int,
        client: Optional[httpx.AsyncClient] = None,
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> tuple[ExperimentMonitorMetric, list[str]]:
        aggregate_titles = {item.key: item.title for item in AGGREGATE_SPECS}

        async def query_aggregate(
            aggregate_key: AggregateMode,
        ) -> tuple[ExperimentMonitorMetricSeries, list[str]]:
            aggregate_title = aggregate_titles.get(aggregate_key, aggregate_key.title())
            query = build_overall_monitor_query(
                spec,
                namespace=namespace,
                app=app,
                aggregate=aggregate_key,
            )
            payload = await self._query_prometheus(
                query=query,
                start=start,
                end=end,
                step=step,
                client=client,
                semaphore=semaphore,
            )
            points, parse_warnings = parse_prometheus_matrix(payload, merge_mode=aggregate_key)
            aggregate_warnings: list[str] = []
            if not points:
                aggregate_warnings.append(f"{spec.title} {aggregate_title}: no data for namespace query.")
            aggregate_warnings.extend(f"{spec.title} {aggregate_title}: {warning}" for warning in parse_warnings)
            return (
                ExperimentMonitorMetricSeries(
                    key=aggregate_key,
                    title=aggregate_title,
                    query=query,
                    points=points,
                    summary=summarize_points(points),
                ),
                aggregate_warnings,
            )

        aggregate_results = await asyncio.gather(*(query_aggregate(aggregate) for aggregate in spec.aggregate_modes))
        warnings: list[str] = []
        series: list[ExperimentMonitorMetricSeries] = []
        for aggregate_series, aggregate_warnings in aggregate_results:
            series.append(aggregate_series)
            warnings.extend(aggregate_warnings)

        primary = next((item for item in series if item.key == "avg"), series[0])
        return (
            ExperimentMonitorMetric(
                key=spec.key,
                title=spec.title,
                unit=spec.unit,
                query=primary.query,
                points=primary.points,
                summary=primary.summary,
                series=series,
            ),
            warnings,
        )

    async def _query_metric(
        self,
        spec: MonitorMetricSpec,
        *,
        cluster: str,
        namespace: str,
        app: str,
        exp_id: str,
        start: int,
        end: int,
        step: int,
        client: Optional[httpx.AsyncClient] = None,
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> tuple[ExperimentMonitorMetric, list[str]]:
        aggregate_titles = {item.key: item.title for item in AGGREGATE_SPECS}

        async def query_aggregate(
            aggregate_key: AggregateMode,
        ) -> tuple[ExperimentMonitorMetricSeries, list[str]]:
            aggregate_title = aggregate_titles.get(aggregate_key, aggregate_key.title())
            query = build_monitor_query(
                spec,
                cluster=cluster,
                namespace=namespace,
                app=app,
                exp_id=exp_id,
                aggregate=aggregate_key,
            )
            payload = await self._query_prometheus(
                query=query,
                start=start,
                end=end,
                step=step,
                client=client,
                semaphore=semaphore,
            )
            points, parse_warnings = parse_prometheus_matrix(payload, merge_mode=aggregate_key)
            aggregate_warnings: list[str] = []
            if not points:
                aggregate_warnings.append(f"{spec.title} {aggregate_title}: no data for namespace and pod query.")
            aggregate_warnings.extend(f"{spec.title} {aggregate_title}: {warning}" for warning in parse_warnings)
            return (
                ExperimentMonitorMetricSeries(
                    key=aggregate_key,
                    title=aggregate_title,
                    query=query,
                    points=points,
                    summary=summarize_points(points),
                ),
                aggregate_warnings,
            )

        aggregate_results = await asyncio.gather(*(query_aggregate(aggregate) for aggregate in spec.aggregate_modes))
        warnings: list[str] = []
        series: list[ExperimentMonitorMetricSeries] = []
        for aggregate_series, aggregate_warnings in aggregate_results:
            series.append(aggregate_series)
            warnings.extend(aggregate_warnings)

        primary = next((item for item in series if item.key == "avg"), series[0])
        return (
            ExperimentMonitorMetric(
                key=spec.key,
                title=spec.title,
                unit=spec.unit,
                query=primary.query,
                points=primary.points,
                summary=primary.summary,
                series=series,
            ),
            warnings,
        )

    async def _query_instance_metric(
        self,
        spec: MonitorInstanceMetricSpec,
        *,
        namespace: str,
        app: str,
        start: int,
        end: int,
        step: int,
        client: Optional[httpx.AsyncClient] = None,
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> tuple[ExperimentMonitorMetric, list[str]]:
        query = build_instance_monitor_query(spec, namespace=namespace, app=app)
        payload = await self._query_prometheus(
            query=query,
            start=start,
            end=end,
            step=step,
            client=client,
            semaphore=semaphore,
        )
        series, parse_warnings = parse_prometheus_instance_series(
            payload,
            query=query,
            legend_fields=spec.legend_fields,
        )

        warnings: list[str] = []
        if not series:
            warnings.append(f"{spec.title}: no data for namespace and pod query.")
        warnings.extend(f"{spec.title}: {warning}" for warning in parse_warnings)

        primary = series[0] if series else None
        return (
            ExperimentMonitorMetric(
                key=spec.key,
                title=spec.title,
                unit=spec.unit,
                query=query,
                points=primary.points if primary else [],
                summary=primary.summary if primary else ExperimentMonitorMetricSummary(),
                series=series,
            ),
            warnings,
        )

    async def _fetch_pod_names(self, run: ExperimentRun) -> list[str]:
        url = (
            f"{settings.ais_experiment_base_url}/projects/{run.ais_project_id}"
            f"/experiments/{run.ais_experiment_id}/runs/{run.ais_experiment_run_id}/instances"
        )
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(
                url,
                params={"current": 1, "pageSize": 20, "component": "Training", "ch": "ais-web"},
                headers={"Authorization": f"Bearer {settings.ais_token}"},
            )
        response.raise_for_status()
        return _extract_pod_names(response.json())

    async def _query_prometheus(
        self,
        *,
        query: str,
        start: int,
        end: int,
        step: int,
        client: Optional[httpx.AsyncClient] = None,
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> dict[str, Any]:
        if client is None:
            async with httpx.AsyncClient(timeout=settings.monitor_query_timeout_seconds) as local_client:
                return await self._query_prometheus(
                    query=query,
                    start=start,
                    end=end,
                    step=step,
                    client=local_client,
                    semaphore=semaphore,
                )
        if semaphore is not None:
            async with semaphore:
                return await self._post_prometheus_query(client=client, query=query, start=start, end=end, step=step)
        return await self._post_prometheus_query(client=client, query=query, start=start, end=end, step=step)

    async def _post_prometheus_query(
        self,
        *,
        client: httpx.AsyncClient,
        query: str,
        start: int,
        end: int,
        step: int,
    ) -> dict[str, Any]:
        base_url = settings.monitor_prometheus_base_url.rstrip("/")
        url = f"{base_url}/api/v1/query_range"
        response = await client.post(
            url,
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
