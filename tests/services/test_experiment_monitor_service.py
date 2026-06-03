import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.services.experiments.monitor_service import (
    GPU_METRIC_OVERALL_SPECS,
    INSTANCE_METRIC_SPECS,
    METRIC_SPECS,
    OVERALL_METRIC_SPECS,
    ExperimentMonitorService,
    _extract_pod_names,
    build_instance_monitor_query,
    build_monitor_query,
    build_overall_monitor_query,
    parse_prometheus_instance_series,
    parse_prometheus_matrix,
    resolve_monitor_app,
    resolve_query_window,
)


def test_build_monitor_query_matches_grafana_variables():
    query = build_monitor_query(
        METRIC_SPECS[1],
        cluster="kube-aip-training-soc-my-ytl-live",
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
        exp_id="351525",
    )

    assert query == (
        'avg(DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{'
        'namespace="aip-svc-100476",'
        'pod=~"sft-qwen3-kg7s-1764704.*"}) * 100'
    )


def test_build_monitor_query_supports_max_min_for_aggregate_metrics():
    max_query = build_monitor_query(
        METRIC_SPECS[1],
        cluster="kube-aip-training-soc-my-ytl-live",
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
        exp_id="351525",
        aggregate="max",
    )

    assert max_query == (
        'max(DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{'
        'namespace="aip-svc-100476",'
        'pod=~"sft-qwen3-kg7s-1764704.*"}) * 100'
    )


def test_build_memory_sum_queries_use_total_scope():
    cluster_query = build_overall_monitor_query(
        OVERALL_METRIC_SPECS[1],
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
        aggregate="sum",
    )
    experiment_query = build_monitor_query(
        METRIC_SPECS[0],
        cluster="kube-aip-training-soc-my-ytl-live",
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
        exp_id="351525",
        aggregate="sum",
    )

    assert cluster_query == 'sum(DCGM_FI_DEV_FB_USED{namespace="aip-svc-100476"})'
    assert experiment_query == (
        'sum(DCGM_FI_DEV_FB_USED{'
        'namespace="aip-svc-100476",'
        'pod=~"sft-qwen3-kg7s-1764704.*"})'
    )


def test_build_instance_monitor_query_keeps_raw_series_labels():
    query = build_instance_monitor_query(
        INSTANCE_METRIC_SPECS[0],
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
    )

    assert query == (
        'DCGM_FI_PROF_GR_ENGINE_ACTIVE{'
        'namespace="aip-svc-100476",'
        'pod=~"sft-qwen3-kg7s-1764704.*"} * 100'
    )


def test_build_overall_monitor_query_supports_namespace_and_app_scope():
    cluster_query = build_overall_monitor_query(
        OVERALL_METRIC_SPECS[0],
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
    )
    experiment_query = build_overall_monitor_query(
        GPU_METRIC_OVERALL_SPECS[0],
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
    )

    assert cluster_query == (
        'avg(DCGM_FI_PROF_GR_ENGINE_ACTIVE{'
        'namespace="aip-svc-100476"}) * 100'
    )
    assert build_overall_monitor_query(
        OVERALL_METRIC_SPECS[0],
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
        aggregate="max",
    ) == (
        'max(DCGM_FI_PROF_GR_ENGINE_ACTIVE{'
        'namespace="aip-svc-100476"}) * 100'
    )
    assert build_overall_monitor_query(
        OVERALL_METRIC_SPECS[0],
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
        aggregate="min",
    ) == (
        'min(DCGM_FI_PROF_GR_ENGINE_ACTIVE{'
        'namespace="aip-svc-100476"}) * 100'
    )
    assert experiment_query == (
        'avg(DCGM_FI_PROF_GR_ENGINE_ACTIVE{'
        'namespace="aip-svc-100476",'
        'pod=~"sft-qwen3-kg7s-1764704.*"}) * 100'
    )


def test_extract_pod_names_from_ais_nested_payload():
    payload = {
        "data": {
            "data": [
                {"podName": "sft-qwen3-kg7s-1764704-master-0"},
                {"pod_name": "sft-qwen3-kg7s-1764704-worker-0"},
                {"podName": ""},
                {"other": "ignored"},
            ]
        }
    }

    assert _extract_pod_names(payload) == [
        "sft-qwen3-kg7s-1764704-master-0",
        "sft-qwen3-kg7s-1764704-worker-0",
    ]


def test_resolve_monitor_app_prefers_matching_run_name():
    app, warnings = resolve_monitor_app(
        "sft-qwen3-kg7s-1764704",
        ["sft-qwen3-kg7s-1764704-master-0"],
    )

    assert app == "sft-qwen3-kg7s-1764704"
    assert warnings == []


def test_resolve_monitor_app_strips_role_suffix_from_run_name():
    app, warnings = resolve_monitor_app(
        "sft-qwen3-kg7s-1764704-master-0",
        ["sft-qwen3-kg7s-1764704-master-0"],
    )

    assert app == "sft-qwen3-kg7s-1764704"
    assert any("pod role suffix" in warning for warning in warnings)


def test_resolve_monitor_app_falls_back_to_pod_prefix_when_run_name_mismatches():
    app, warnings = resolve_monitor_app(
        "manual-name",
        [
            "sft-qwen3-kg7s-1764704-master-0",
            "sft-qwen3-kg7s-1764704-worker-0",
        ],
    )

    assert app == "sft-qwen3-kg7s-1764704"
    assert warnings
    assert "manual-name" in warnings[0]


def test_resolve_monitor_app_fallback_strips_single_pod_role_suffix():
    app, warnings = resolve_monitor_app(
        "manual-name",
        ["sft-qwen3-kg7s-1764704-master-0"],
    )

    assert app == "sft-qwen3-kg7s-1764704"
    assert warnings


def test_parse_prometheus_matrix_merges_numeric_values_and_skips_bad_values():
    payload = {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [
                {"metric": {}, "values": [[100, "1.5"], [160, "bad"], [220, "2.5"]]},
                {"metric": {}, "values": [[100, "2.5"], [220, "3.5"]]},
            ],
        },
    }

    points, warnings = parse_prometheus_matrix(payload, merge_mode="avg")

    assert [(p.timestamp, p.value) for p in points] == [(100, 2.0), (220, 3.0)]
    assert any("Skipped 1" in warning for warning in warnings)
    assert any("returned 2 series" in warning for warning in warnings)


def test_parse_prometheus_matrix_empty_result_returns_warning():
    points, warnings = parse_prometheus_matrix({"data": {"result": []}}, merge_mode="avg")

    assert points == []
    assert warnings == ["Prometheus returned no series."]


def test_parse_prometheus_instance_series_preserves_labels_and_legend():
    payload = {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [
                {
                    "metric": {
                        "device": "0",
                        "hostname": "node-a",
                        "pod": "sft-qwen3-kg7s-1764704-master-0",
                    },
                    "values": [[100, "1.5"], [160, "bad"], [220, "2.5"]],
                },
                {
                    "metric": {
                        "device": "1",
                        "Hostname": "node-b",
                        "pod": "sft-qwen3-kg7s-1764704-worker-0",
                    },
                    "values": [[100, "3.5"]],
                },
            ],
        },
    }

    series, warnings = parse_prometheus_instance_series(
        payload,
        query="gpu_query",
        legend_fields=("device", "Hostname", "pod"),
    )

    assert [item.key for item in series] == ["series_0", "series_1"]
    assert series[0].legend == "0,node-a,sft-qwen3-kg7s-1764704-master-0"
    assert series[0].labels["hostname"] == "node-a"
    assert [(point.timestamp, point.value) for point in series[0].points] == [(100, 1.5), (220, 2.5)]
    assert series[1].legend == "1,node-b,sft-qwen3-kg7s-1764704-worker-0"
    assert any("Skipped 1" in warning for warning in warnings)


def test_resolve_query_window_uses_relative_or_absolute_range():
    assert resolve_query_window(range_seconds=3600, now=10000) == (6400, 10000)
    assert resolve_query_window(range_seconds=3600, start=7000, end=9000, now=10000) == (7000, 9000)

    with pytest.raises(ValueError, match="start must be before end"):
        resolve_query_window(range_seconds=3600, start=9000, end=9000, now=10000)


@pytest.mark.asyncio
async def test_query_prometheus_raises_on_http_error():
    service = ExperimentMonitorService(session=MagicMock())
    response = httpx.Response(
        status_code=422,
        text="bad query",
        request=httpx.Request("POST", "http://monitor/api/v1/query_range"),
    )
    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.services.experiments.monitor_service.httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(httpx.HTTPStatusError):
            await service._query_prometheus(query="up", start=1, end=2, step=60)


@pytest.mark.asyncio
async def test_query_prometheus_posts_form_encoded_query():
    service = ExperimentMonitorService(session=MagicMock())
    response = httpx.Response(
        status_code=200,
        json={"status": "success", "data": {"result": []}},
        request=httpx.Request("POST", "http://monitor/api/v1/query_range"),
    )
    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.services.experiments.monitor_service.httpx.AsyncClient", return_value=mock_client):
        payload = await service._query_prometheus(query="up", start=1, end=2, step=60)

    assert payload["status"] == "success"
    call_kwargs = mock_client.post.call_args.kwargs
    assert call_kwargs["data"] == {
        "query": "up",
        "start": "1",
        "end": "2",
        "step": "60s",
    }
    assert call_kwargs["headers"]["Content-Type"] == "application/x-www-form-urlencoded"


@pytest.mark.asyncio
async def test_query_metric_queries_avg_max_min_namespace_pod_series():
    service = ExperimentMonitorService(session=MagicMock())
    service._query_prometheus = AsyncMock(
        side_effect=[
            {"status": "success", "data": {"result": [{"metric": {}, "values": [[100, "12.5"]]}]}},
            {"status": "success", "data": {"result": [{"metric": {}, "values": [[100, "20"]]}]}},
            {"status": "success", "data": {"result": [{"metric": {}, "values": [[100, "3"]]}]}},
        ]
    )

    metric, warnings = await service._query_metric(
        METRIC_SPECS[1],
        cluster="kube-aip-training-soc-my-ytl-live",
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
        exp_id="351525",
        start=1,
        end=2,
        step=60,
    )

    assert metric.query == (
        'avg(DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{'
        'namespace="aip-svc-100476",'
        'pod=~"sft-qwen3-kg7s-1764704.*"}) * 100'
    )
    assert [(point.timestamp, point.value) for point in metric.points] == [(100, 12.5)]
    assert [(series.key, series.summary.latest) for series in metric.series] == [
        ("avg", 12.5),
        ("max", 20.0),
        ("min", 3.0),
    ]
    assert warnings == []
    assert service._query_prometheus.await_count == 3
    queries = [call.kwargs["query"] for call in service._query_prometheus.await_args_list]
    assert queries == [
        'avg(DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{namespace="aip-svc-100476",pod=~"sft-qwen3-kg7s-1764704.*"}) * 100',
        'max(DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{namespace="aip-svc-100476",pod=~"sft-qwen3-kg7s-1764704.*"}) * 100',
        'min(DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{namespace="aip-svc-100476",pod=~"sft-qwen3-kg7s-1764704.*"}) * 100',
    ]


@pytest.mark.asyncio
async def test_query_gpu_metric_overall_metric_supports_avg_max_min_series():
    service = ExperimentMonitorService(session=MagicMock())
    service._query_prometheus = AsyncMock(
        side_effect=[
            {"status": "success", "data": {"result": [{"metric": {}, "values": [[100, "42.5"]]}]}},
            {"status": "success", "data": {"result": [{"metric": {}, "values": [[100, "80"]]}]}},
            {"status": "success", "data": {"result": [{"metric": {}, "values": [[100, "10"]]}]}},
        ]
    )

    metric, warnings = await service._query_overall_metric(
        GPU_METRIC_OVERALL_SPECS[0],
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
        start=1,
        end=2,
        step=60,
    )

    assert metric.title == "GPU Utilization - Experiment"
    assert metric.query == (
        'avg(DCGM_FI_PROF_GR_ENGINE_ACTIVE{'
        'namespace="aip-svc-100476",'
        'pod=~"sft-qwen3-kg7s-1764704.*"}) * 100'
    )
    assert [(point.timestamp, point.value) for point in metric.points] == [(100, 42.5)]
    assert [(series.key, series.summary.latest) for series in metric.series] == [("avg", 42.5)]
    assert warnings == []
    queries = [call.kwargs["query"] for call in service._query_prometheus.await_args_list]
    assert queries == ['avg(DCGM_FI_PROF_GR_ENGINE_ACTIVE{namespace="aip-svc-100476",pod=~"sft-qwen3-kg7s-1764704.*"}) * 100']


@pytest.mark.asyncio
async def test_query_metric_memory_uses_sum_series():
    service = ExperimentMonitorService(session=MagicMock())
    service._query_prometheus = AsyncMock(
        return_value={
            "status": "success",
            "data": {
                "result": [
                    {
                        "metric": {},
                        "values": [[100, "1024"], [160, "2048"]],
                    }
                ]
            },
        }
    )

    metric, warnings = await service._query_metric(
        METRIC_SPECS[0],
        cluster="kube-aip-training-soc-my-ytl-live",
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
        exp_id="351525",
        start=1,
        end=2,
        step=60,
    )

    assert service._query_prometheus.await_count == 1
    assert metric.query == (
        'sum(DCGM_FI_DEV_FB_USED{'
        'namespace="aip-svc-100476",'
        'pod=~"sft-qwen3-kg7s-1764704.*"})'
    )
    assert metric.series[0].key == "sum"
    assert metric.series[0].title == "Sum"
    assert [(point.timestamp, point.value) for point in metric.series[0].points] == [(100, 1024.0), (160, 2048.0)]
    assert warnings == []


@pytest.mark.asyncio
async def test_query_overall_metric_supports_avg_series():
    service = ExperimentMonitorService(session=MagicMock())
    service._query_prometheus = AsyncMock(
        return_value={"status": "success", "data": {"result": [{"metric": {}, "values": [[100, "10"]]}]}}
    )

    metric, warnings = await service._query_overall_metric(
        OVERALL_METRIC_SPECS[0],
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
        start=1,
        end=2,
        step=60,
    )

    assert metric.title == "GPU Utilization - Cluster"
    assert metric.query == 'avg(DCGM_FI_PROF_GR_ENGINE_ACTIVE{namespace="aip-svc-100476"}) * 100'
    assert [(series.key, series.summary.latest) for series in metric.series] == [("avg", 10.0)]
    assert warnings == []
    queries = [call.kwargs["query"] for call in service._query_prometheus.await_args_list]
    assert queries == ['avg(DCGM_FI_PROF_GR_ENGINE_ACTIVE{namespace="aip-svc-100476"}) * 100']


@pytest.mark.asyncio
async def test_query_overall_metric_memory_uses_sum_series():
    service = ExperimentMonitorService(session=MagicMock())
    service._query_prometheus = AsyncMock(
        return_value={
            "status": "success",
            "data": {
                "result": [
                    {
                        "metric": {},
                        "values": [[100, "512"]],
                    }
                ]
            },
        }
    )

    metric, warnings = await service._query_overall_metric(
        OVERALL_METRIC_SPECS[1],
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
        start=1,
        end=2,
        step=60,
    )

    assert service._query_prometheus.await_count == 1
    assert metric.query == 'sum(DCGM_FI_DEV_FB_USED{namespace="aip-svc-100476"})'
    assert metric.series[0].key == "sum"
    assert metric.series[0].title == "Sum"
    assert [(point.timestamp, point.value) for point in metric.series[0].points] == [(100, 512.0)]
    assert warnings == []


@pytest.mark.asyncio
async def test_query_metric_runs_aggregate_queries_concurrently():
    service = ExperimentMonitorService(session=MagicMock())
    started_queries: list[str] = []
    all_started = asyncio.Event()

    async def fake_query_prometheus(**kwargs):
        started_queries.append(kwargs["query"])
        if len(started_queries) == 3:
            all_started.set()
        await asyncio.wait_for(all_started.wait(), timeout=0.5)
        return {"status": "success", "data": {"result": [{"metric": {}, "values": [[100, "1"]]}]}}

    service._query_prometheus = fake_query_prometheus

    metric, warnings = await asyncio.wait_for(
        service._query_metric(
            METRIC_SPECS[1],
            cluster="kube-aip-training-soc-my-ytl-live",
            namespace="aip-svc-100476",
            app="sft-qwen3-kg7s-1764704",
            exp_id="351525",
            start=1,
            end=2,
            step=60,
        ),
        timeout=1,
    )

    assert len(started_queries) == 3
    assert [series.key for series in metric.series] == ["avg", "max", "min"]
    assert warnings == []


@pytest.mark.asyncio
async def test_query_instance_metric_queries_raw_series_with_legend():
    service = ExperimentMonitorService(session=MagicMock())
    service._query_prometheus = AsyncMock(
        return_value={
            "status": "success",
            "data": {
                "result": [
                    {
                        "metric": {
                            "UUID": "GPU-1",
                            "Hostname": "node-a",
                            "pod": "sft-qwen3-kg7s-1764704-master-0",
                        },
                        "values": [[100, "0.12"]],
                    }
                ]
            },
        }
    )

    metric, warnings = await service._query_instance_metric(
        INSTANCE_METRIC_SPECS[2],
        namespace="aip-svc-100476",
        app="sft-qwen3-kg7s-1764704",
        start=1,
        end=2,
        step=60,
    )

    assert metric.query == (
        'DCGM_FI_PROF_SM_ACTIVE{'
        'namespace="aip-svc-100476",'
        'pod=~"sft-qwen3-kg7s-1764704.*"} * 100'
    )
    assert metric.series[0].legend == "GPU-1,node-a,sft-qwen3-kg7s-1764704-master-0"
    assert metric.series[0].labels["UUID"] == "GPU-1"
    assert [(point.timestamp, point.value) for point in metric.series[0].points] == [(100, 0.12)]
    assert warnings == []
