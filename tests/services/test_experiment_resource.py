from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import app.services.experiment_resource as er
from app.infra.db.models.experiment_run import EXPERIMENT_RUN_TS_SENTINEL, ExperimentRunStatus


SG = timezone(timedelta(hours=8))


def _run(
    *,
    run_id: int = 1,
    creator: str = "sft@example.com",
    status: ExperimentRunStatus = ExperimentRunStatus.RUNNING,
    started_at: datetime = datetime(2026, 5, 8, 10, 0, tzinfo=SG),
    completed_at: datetime = EXPERIMENT_RUN_TS_SENTINEL,
    metadata: str = '{"gpu_num": 8, "instances": 1}',
    run_name: str = "sft-qwen2-copy",
    ais_run_id: str = "1765168",
):
    return SimpleNamespace(
        id=run_id,
        creator=creator,
        experiment_run_status=int(status),
        started_at=started_at,
        completed_at=completed_at,
        experiment_run_metadata=metadata,
        experiment_run_name=run_name,
        ais_experiment_run_id=ais_run_id,
        ais_project_id="100476",
    )


def test_team_to_stage_normalizes_sft_and_rl_names():
    assert er._team_to_stage("SFT") == "SFT"
    assert er._team_to_stage("llm-sft") == "SFT"
    assert er._team_to_stage("rlhf") == "RL"
    assert er._team_to_stage("pre_train") == "Pretrain"
    assert er._team_to_stage("") is None


def test_run_requested_gpu_and_pod_prefix():
    run = _run(metadata='{"gpu_num": "8", "instances": "2"}', run_name="SFT_Qwen2 Copy")

    assert er._run_requested_gpu(run) == 16
    assert er._run_pod_prefix(run) == "sft-qwen2-copy-1765168"


def test_build_activity_query_uses_namespace_and_pod_regex_without_exp_id():
    query = er.build_experiment_gpu_activity_query(
        "DCGM_FI_PROF_GR_ENGINE_ACTIVE",
        "aip-svc-100476",
        ["run-a-1", "run.b-2"],
    )

    assert 'namespace="aip-svc-100476"' in query
    assert 'pod=~"(' in query
    assert "run\\\\.b\\\\-2" in query
    assert "exp_id" not in query
    assert query.endswith("} * 100")


def test_gpu_duration_seconds_clips_running_and_completed_windows():
    range_start = datetime(2026, 5, 8, 9, 0, tzinfo=SG)
    range_end = datetime(2026, 5, 8, 14, 0, tzinfo=SG)
    now = datetime(2026, 5, 8, 13, 0, tzinfo=SG)

    running = _run(
        started_at=datetime(2026, 5, 8, 10, 0, tzinfo=SG),
        metadata='{"gpu_num": 4, "instances": 2}',
    )
    completed = _run(
        status=ExperimentRunStatus.COMPLETED,
        started_at=datetime(2026, 5, 8, 8, 0, tzinfo=SG),
        completed_at=datetime(2026, 5, 8, 10, 0, tzinfo=SG),
        metadata='{"gpu_num": 2, "instances": 1}',
    )
    waiting = _run(
        status=ExperimentRunStatus.WAITING,
        started_at=EXPERIMENT_RUN_TS_SENTINEL,
        metadata='{"gpu_num": 8, "instances": 1}',
    )

    assert er._run_gpu_duration_seconds(running, range_start=range_start, range_end=range_end, now=now) == 3 * 3600 * 8
    assert er._run_gpu_duration_seconds(completed, range_start=range_start, range_end=range_end, now=now) == 3600 * 2
    assert er._run_gpu_duration_seconds(waiting, range_start=range_start, range_end=range_end, now=now) == 0


def test_prometheus_parser_averages_series_by_timestamp_then_day():
    ts_1 = int(datetime(2026, 5, 8, 12, 0, tzinfo=SG).timestamp())
    ts_2 = int(datetime(2026, 5, 8, 13, 0, tzinfo=SG).timestamp())
    payload = {
        "data": {
            "result": [
                {"values": [[ts_1, "10"], [ts_2, "30"]]},
                {"values": [[ts_1, "30"], [ts_2, "50"], [ts_2 + 60, "nan"]]},
            ]
        }
    }

    values_by_ts, warnings = er._parse_prometheus_values_by_timestamp(payload)
    windows = er._date_windows(date(2026, 5, 8), date(2026, 5, 8), datetime(2026, 5, 8, 14, 0, tzinfo=SG))
    daily = er._daily_points_from_values_by_timestamp(values_by_ts, windows)

    assert warnings == ["Skipped 1 invalid Prometheus value(s)."]
    assert daily == [{"date": "2026-05-08", "value": 30.0, "duration_hours": 14.0}]
    assert er._average_from_values_by_timestamp(values_by_ts) == 30.0


def test_prometheus_instant_parser_averages_current_series():
    payload = {
        "data": {
            "result": [
                {"value": [1770000000, "20"]},
                {"value": [1770000000, "60"]},
                {"value": [1770000000, "nan"]},
            ]
        }
    }

    values, warnings = er._parse_prometheus_instant_values(payload)

    assert values == [20.0, 60.0]
    assert warnings == ["Skipped 1 invalid Prometheus value(s)."]


@pytest.mark.asyncio
async def test_collect_experiment_gpu_resources_groups_runs_and_daily_metrics(monkeypatch):
    selected_now = datetime(2026, 5, 8, 14, 0, tzinfo=SG)
    runs = [
        _run(
            run_id=1,
            creator="sft@example.com",
            status=ExperimentRunStatus.RUNNING,
            metadata='{"gpu_num": 8, "instances": 2}',
            started_at=datetime(2026, 5, 8, 10, 0, tzinfo=SG),
        ),
        _run(
            run_id=2,
            creator="sft@example.com",
            status=ExperimentRunStatus.WAITING,
            metadata='{"gpu_num": 4, "instances": 1}',
            started_at=EXPERIMENT_RUN_TS_SENTINEL,
        ),
        _run(
            run_id=3,
            creator="rl@example.com",
            status=ExperimentRunStatus.RUNNING,
            metadata='{"gpu_num": 2, "instances": 1}',
            started_at=datetime(2026, 5, 8, 11, 0, tzinfo=SG),
        ),
        _run(
            run_id=4,
            creator="unknown@example.com",
            status=ExperimentRunStatus.RUNNING,
            metadata='{"gpu_num": 8, "instances": 1}',
            started_at=datetime(2026, 5, 8, 10, 0, tzinfo=SG),
        ),
    ]

    async def fake_load_runs(*args, **kwargs):
        return runs

    async def fake_load_users(*args, **kwargs):
        return {
            "sft@example.com": SimpleNamespace(team="SFT"),
            "rl@example.com": SimpleNamespace(team="RL"),
        }

    async def fake_load_quota(*args, **kwargs):
        return {"Pretrain": 0.0, "SFT": 20.0, "RL": 4.0}

    ts_1 = int(datetime(2026, 5, 8, 12, 0, tzinfo=SG).timestamp())
    ts_2 = int(datetime(2026, 5, 8, 13, 0, tzinfo=SG).timestamp())

    async def fake_prometheus_query(*args, **kwargs):
        return {"data": {"result": [{"values": [[ts_1, "50"], [ts_2, "100"]]}]}}

    async def fake_prometheus_instant_query(*args, **kwargs):
        return {
            "data": {
                "result": [
                    {"value": [ts_2, "25"]},
                    {"value": [ts_2, "75"]},
                ]
            }
        }

    monkeypatch.setattr(er, "_load_experiment_runs", fake_load_runs)
    monkeypatch.setattr(er, "_load_users_by_creator", fake_load_users)
    monkeypatch.setattr(er, "_load_experiment_gpu_quota_by_stage", fake_load_quota)
    monkeypatch.setattr(er, "_post_prometheus_range_query", fake_prometheus_query)
    monkeypatch.setattr(er, "_post_prometheus_instant_query", fake_prometheus_instant_query)

    data = await er.collect_experiment_gpu_resources(
        SimpleNamespace(),
        start_date=date(2026, 5, 8),
        end_date=date(2026, 5, 8),
        now=selected_now,
    )

    by_stage = {item["stage"]: item for item in data["items"]}
    assert by_stage["Pretrain"]["request"] == 0
    assert by_stage["SFT"]["quota"] == 20
    assert by_stage["SFT"]["request"] == 16
    assert by_stage["SFT"]["request_rate"] == 80
    assert by_stage["SFT"]["jobs"] == 2
    assert by_stage["SFT"]["waiting_jobs"] == 1
    assert by_stage["SFT"]["running_jobs"] == 1
    assert by_stage["SFT"]["gpu_hours"] == 64
    assert by_stage["SFT"]["usage_rate"] == 50
    assert by_stage["SFT"]["usage"] == 8
    assert by_stage["SFT"]["daily_utilization"] == [
        {"date": "2026-05-08", "value": 75.0, "duration_hours": 14.0}
    ]
    assert by_stage["RL"]["request"] == 2
    assert by_stage["RL"]["usage_rate"] == 50
    assert by_stage["RL"]["gpu_hours"] == 6
    assert any("without user team mapping" in warning for warning in data["warnings"])


@pytest.mark.asyncio
async def test_collect_experiment_gpu_resources_zeroes_sft_rl_current_usage_without_running_pods(monkeypatch):
    selected_now = datetime(2026, 5, 8, 14, 0, tzinfo=SG)
    runs = [
        _run(
            run_id=1,
            creator="sft@example.com",
            status=ExperimentRunStatus.COMPLETED,
            metadata='{"gpu_num": 8, "instances": 1}',
            started_at=datetime(2026, 5, 8, 10, 0, tzinfo=SG),
            completed_at=datetime(2026, 5, 8, 12, 0, tzinfo=SG),
        ),
    ]

    async def fake_load_runs(*args, **kwargs):
        return runs

    async def fake_load_users(*args, **kwargs):
        return {"sft@example.com": SimpleNamespace(team="SFT")}

    async def fake_load_quota(*args, **kwargs):
        return {"Pretrain": 0.0, "SFT": 20.0, "RL": 4.0}

    ts = int(datetime(2026, 5, 8, 11, 0, tzinfo=SG).timestamp())

    async def fake_prometheus_query(*args, **kwargs):
        return {"data": {"result": [{"values": [[ts, "70"]]}]}}

    async def fake_prometheus_instant_query(*args, **kwargs):
        raise AssertionError("instant query should not run without current RUNNING pod prefixes")

    monkeypatch.setattr(er, "_load_experiment_runs", fake_load_runs)
    monkeypatch.setattr(er, "_load_users_by_creator", fake_load_users)
    monkeypatch.setattr(er, "_load_experiment_gpu_quota_by_stage", fake_load_quota)
    monkeypatch.setattr(er, "_post_prometheus_range_query", fake_prometheus_query)
    monkeypatch.setattr(er, "_post_prometheus_instant_query", fake_prometheus_instant_query)

    data = await er.collect_experiment_gpu_resources(
        SimpleNamespace(),
        start_date=date(2026, 5, 8),
        end_date=date(2026, 5, 8),
        now=selected_now,
    )

    sft = {item["stage"]: item for item in data["items"]}["SFT"]
    assert sft["request"] == 0
    assert sft["usage_rate"] == 0
    assert sft["usage"] == 0
    assert sft["daily_utilization"] == [
        {"date": "2026-05-08", "value": 70.0, "duration_hours": 14.0}
    ]


@pytest.mark.asyncio
async def test_collect_experiment_project_gpu_item_uses_llm_auto_realtime_jobs(monkeypatch):
    range_start = datetime(2026, 5, 8, 0, 0, tzinfo=SG)
    range_end = datetime(2026, 5, 8, 14, 0, tzinfo=SG)
    windows = er._date_windows(date(2026, 5, 8), date(2026, 5, 8), range_end)

    async def fake_get_statistics_current(*args, **kwargs):
        return {
            "code": 200,
            "data": [
                {
                    "gpu": [
                        {
                            "metricType": "Number",
                            "quota": 100,
                            "request": 80,
                            "usage": 60,
                            "requestRate": 80,
                            "usageRate": 60,
                            "unit": "GPUs",
                            "productModel": "H100-80GiB",
                        }
                    ]
                }
            ],
        }

    async def fake_get_statistics(*args, **kwargs):
        metric_type = kwargs.get("gpu_metric_type")
        if metric_type == "Memory":
            return {
                "code": 200,
                "data": [
                    {
                        "series": [
                            {"date": "2026-05-08T12:00:00+08:00", "type": "gpu_memory_usage", "value": 40},
                            {"date": "2026-05-08T12:00:00+08:00", "type": "gpu_memory_request", "value": 80},
                        ]
                    }
                ],
            }
        if metric_type == "Number":
            return {
                "code": 200,
                "data": [
                    {
                        "type": "gpu_number_request",
                        "series": [{"date": "2026-05-08T12:00:00+08:00", "value": 80}],
                    }
                ],
            }
        return {
            "code": 200,
            "data": [
                {
                    "series": [{"date": "2026-05-08T12:00:00+08:00", "value": 55}],
                }
            ],
        }

    async def fake_get_realtime_jobs(*args, **kwargs):
        assert kwargs["project_id"] == 100476
        assert kwargs["gpu_id"] == 8
        assert kwargs["resource_type"] == "gpu"
        return {"code": 200, "data": {"data": [{"id": idx} for idx in range(23)]}}

    async def fake_get_run_queues(*args, **kwargs):
        assert kwargs["project_id"] == 100476
        assert kwargs["status"] == "Waiting"
        assert kwargs["gpu_id"] == 8
        assert kwargs["resource_type"] == "gpu"
        return {"code": 200, "data": {"total": 4, "data": []}}

    async def fake_prometheus_query(*args, **kwargs):
        return {"data": {"result": []}}

    monkeypatch.setattr(er, "get_statistics_current", fake_get_statistics_current)
    monkeypatch.setattr(er, "get_statistics", fake_get_statistics)
    monkeypatch.setattr(er, "get_realtime_jobs", fake_get_realtime_jobs)
    monkeypatch.setattr(er, "get_run_queues", fake_get_run_queues)
    monkeypatch.setattr(er, "_post_prometheus_range_query", fake_prometheus_query)

    item, _ = await er._collect_experiment_project_gpu_item(
        project_id=100476,
        namespace="aip-svc-100476",
        windows=windows,
        range_start=range_start,
        range_end=range_end,
        step=3600,
        gpu_product_model="H100-80GiB",
        zone="offline-sg12",
    )

    assert item["jobs"] == 23
    assert item["waiting_jobs"] == 4
    assert item["running_jobs"] == 23
