from urllib.parse import parse_qs

import httpx
import pytest

from app.services.experiments.ais_realtime_experiment_service import (
    clear_ais_realtime_experiment_cache,
    collect_ais_realtime_experiment_details,
    collect_ais_realtime_run_gpu_metrics,
)


@pytest.mark.asyncio
async def test_collect_ais_realtime_experiment_details_fetches_and_filters_detail_fields():
    await clear_ais_realtime_experiment_cache()
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/realtimejobs"):
            assert request.url.params["zone"] == "offline-sg12"
            assert request.url.params["gpuId"] == "8"
            assert request.url.params["type"] == "gpu"
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "msg": "OK",
                    "data": {
                        "data": [
                            {
                                "id": 1772734,
                                "name": "run-summary",
                                "owner": "summary-owner@shopee.com",
                                "parentId": 232522,
                            }
                        ]
                    },
                },
            )

        if request.url.path.endswith("/experiments/232522/runs/1772734"):
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "msg": "OK",
                    "data": {
                        "id": 1772734,
                        "name": "run-detail",
                        "description": "Run detail description",
                        "owner": "detail-owner@shopee.com",
                        "entrypoint": "sleep infinity",
                        "env": [{"envKey": "AIS_PVC_MOUNT_NAME", "envValue": "ckpt"}],
                        "filesystemList": [{"id": 1, "name": "data-evaluation"}],
                        "image": {"imageUrl": "harbor.shopeemobile.com/example:v1"},
                        "mode": {"pytorch": {"workers": 4}, "instancesCount": 4},
                        "suitDescription": "GPU: 8* H100(80GiB)",
                        "startTime": 1777601087000,
                        "runTime": 1038145208,
                        "datasets": [{"datasetName": "CompassMax"}],
                        "modelPath": ["/home/work/model"],
                        "outputModels": [{"name": "output"}],
                        "ignoredField": "ignored",
                    },
                },
            )

        return httpx.Response(404, json={"code": 404, "msg": "not found"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        data = await collect_ais_realtime_experiment_details(
            project_id=123,
            client=client,
            include_gpu_utilization=False,
        )

    assert data["projectId"] == 123
    assert data["total"] == 1
    assert len(requests) == 2
    assert data["items"] == [
        {
            "id": 1772734,
            "parentId": 232522,
            "name": "run-detail",
            "description": "Run detail description",
            "owner": "detail-owner@shopee.com",
            "entrypoint": "sleep infinity",
            "env": [{"envKey": "AIS_PVC_MOUNT_NAME", "envValue": "ckpt"}],
            "filesystemList": [{"id": 1, "name": "data-evaluation"}],
            "image": {"imageUrl": "harbor.shopeemobile.com/example:v1"},
            "instancesCount": 4,
            "suitDescription": "GPU: 8* H100(80GiB)",
            "startTime": 1777601087000,
            "runTime": 1038145208,
            "datasets": [{"datasetName": "CompassMax"}],
            "modelPath": ["/home/work/model"],
            "outputModels": [{"name": "output"}],
        }
    ]


@pytest.mark.asyncio
async def test_collect_ais_realtime_experiment_details_uses_30_minute_cache():
    await clear_ais_realtime_experiment_cache()
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        fetch_round = len([r for r in requests if r.url.path.endswith("/realtimejobs")])
        if request.url.path.endswith("/realtimejobs"):
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "msg": "OK",
                    "data": {
                        "data": [
                            {
                                "id": 1772734,
                                "name": f"run-summary-{fetch_round}",
                                "owner": "summary-owner@shopee.com",
                                "parentId": 232522,
                            }
                        ]
                    },
                },
            )

        if request.url.path.endswith("/experiments/232522/runs/1772734"):
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "msg": "OK",
                    "data": {
                        "id": 1772734,
                        "name": f"run-detail-{fetch_round}",
                        "owner": "detail-owner@shopee.com",
                    },
                },
            )

        return httpx.Response(404, json={"code": 404, "msg": "not found"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        first = await collect_ais_realtime_experiment_details(
            project_id=456,
            client=client,
            include_gpu_utilization=False,
        )
        second = await collect_ais_realtime_experiment_details(
            project_id=456,
            client=client,
            include_gpu_utilization=False,
        )
        refreshed = await collect_ais_realtime_experiment_details(
            project_id=456,
            client=client,
            force_refresh=True,
            include_gpu_utilization=False,
        )

    assert len(requests) == 4
    assert first["items"][0]["name"] == "run-detail-1"
    assert second["items"][0]["name"] == "run-detail-1"
    assert refreshed["items"][0]["name"] == "run-detail-2"


@pytest.mark.asyncio
async def test_collect_ais_realtime_experiment_details_adds_gpu_utilization():
    await clear_ais_realtime_experiment_cache()
    queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/realtimejobs"):
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "msg": "OK",
                    "data": {
                        "data": [
                            {
                                "id": 1772734,
                                "name": "run-next-exps",
                                "owner": "summary-owner@shopee.com",
                                "parentId": 232522,
                            }
                        ]
                    },
                },
            )

        if request.url.path.endswith("/experiments/232522/runs/1772734"):
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "msg": "OK",
                    "data": {
                        "id": 1772734,
                        "name": "run-next-exps",
                        "owner": "detail-owner@shopee.com",
                        "startTime": 1777601087000,
                        "runTime": 1038145208,
                    },
                },
            )

        if request.url.path.endswith("/api/v1/query_range"):
            form = parse_qs(request.content.decode())
            query = form["query"][0]
            queries.append(query)
            assert 'namespace="aip-svc-123"' in query
            assert "DCGM_FI_PROF_GR_ENGINE_ACTIVE" in query
            assert "run-next-exps" in query
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "result": [
                            {
                                "metric": {},
                                "values": [[1777601087, "50"], [1777601147, "75"]],
                            }
                        ]
                    },
                },
            )

        return httpx.Response(404, json={"code": 404, "msg": "not found"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        data = await collect_ais_realtime_experiment_details(
            project_id=123,
            client=client,
            force_refresh=True,
        )

    assert queries
    assert data["items"][0]["gpuUtilization"] == 62.5
    assert data["items"][0]["gpuUtilizationWindowSeconds"] > 0
    assert "gpuUtilizationError" not in data["items"][0]


@pytest.mark.asyncio
async def test_collect_ais_realtime_run_gpu_metrics_queries_run_metrics():
    queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/v1/query_range"):
            form = parse_qs(request.content.decode())
            query = form["query"][0]
            queries.append(query)
            assert 'namespace="aip-svc-123"' in query
            assert "run-next-exps" in query
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "result": [
                            {
                                "metric": {},
                                "values": [[1777601087, "40"], [1777601147, "80"]],
                            }
                        ]
                    },
                },
            )

        return httpx.Response(404, json={"code": 404, "msg": "not found"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        data = await collect_ais_realtime_run_gpu_metrics(
            project_id=123,
            parent_id=232522,
            run_id=1772734,
            run_name="run-next-exps",
            start_time_ms=1777601087000,
            gpu_utilization_range="1h",
            client=client,
        )

    assert len(queries) == 4
    assert any("DCGM_FI_PROF_GR_ENGINE_ACTIVE" in query for query in queries)
    assert any("DCGM_FI_PROF_SM_ACTIVE" in query for query in queries)
    assert any("DCGM_FI_PROF_PIPE_TENSOR_ACTIVE" in query for query in queries)
    assert any("DCGM_FI_PROF_DRAM_ACTIVE" in query for query in queries)
    assert data["projectId"] == 123
    assert data["runId"] == 1772734
    assert [metric["key"] for metric in data["metrics"]] == [
        "gpu_utilization",
        "sm_activity",
        "tensor_core_activity",
        "dram_activity",
    ]
    assert data["metrics"][0]["value"] == 60.0
    assert data["metrics"][0]["summary"]["latest"] == 80.0
    assert data["metrics"][0]["points"] == [
        {"timestamp": 1777601087, "value": 40.0},
        {"timestamp": 1777601147, "value": 80.0},
    ]
