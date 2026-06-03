from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from app.services.current_resource import (
    _date_windows,
    _normalize_range,
    _normalize_prometheus_range,
    _summarize_daily_peak,
    build_mainline_gpu_activity_query,
    calculate_requested_gpu_duration_seconds,
    calculate_step_integral_gpu_duration_seconds,
    collect_mainline_gpu_queue_resources,
    extract_average_metric,
    extract_gpu_metric,
    extract_gpu_number_request_points,
    extract_realtime_jobs_total,
    extract_statistics_average_rows,
    extract_statistics_average_total,
    extract_run_queue_total,
    extract_statistics_daily_values,
    extract_statistics_values,
    parse_prometheus_range_points,
)


SG = timezone(timedelta(hours=8))


def test_extract_gpu_metric_prefers_number_block():
    payload = {
        "code": 200,
        "data": [
            {
                "gpu": [
                    {"metricType": "Memory", "quota": 100},
                    {"metricType": "Number", "quota": 164, "request": 139, "usageRate": 54.612},
                ],
            }
        ],
    }

    metric = extract_gpu_metric(payload, "Number")

    assert metric["quota"] == 164
    assert metric["request"] == 139
    assert metric["usageRate"] == 54.612


def test_extract_statistics_values_reads_minute_series():
    payload = {
        "code": 200,
        "data": [
            {
                "series": [
                    {"date": "2026-05-11T00:05:00+08:00", "value": 43.449},
                    {"date": "2026-05-11T00:06:00+08:00", "value": "43.319"},
                    {"date": "2026-05-11T00:07:00+08:00", "value": None},
                ],
            }
        ],
    }

    assert extract_statistics_values(payload) == [43.449, 43.319, 0.0]


def test_extract_statistics_daily_values_groups_by_sg_date():
    payload = {
        "code": 200,
        "data": [
            {
                "series": [
                    {"date": "2026-05-10T23:55:00+08:00", "value": 40},
                    {"date": "2026-05-11T00:05:00+08:00", "value": 50},
                    {"date": "2026-05-11T00:06:00+08:00", "value": 60},
                    {"date": "bad-date", "value": 90},
                ],
            }
        ],
    }

    daily_values = extract_statistics_daily_values(payload)

    assert daily_values[date(2026, 5, 10)] == 40
    assert daily_values[date(2026, 5, 11)] == 55


def test_extract_statistics_average_rows_and_total():
    payload = {
        "code": 200,
        "data": {
            "data": [
                {"id": "run-1", "value": [{"metricType": "GPUNumber", "request": 8}]},
                {"id": "run-2", "value": []},
            ],
            "info": {"current": 1, "pageSize": 2, "total": 5},
        },
    }

    rows = extract_statistics_average_rows(payload)

    assert [row["id"] for row in rows] == ["run-1", "run-2"]
    assert extract_statistics_average_total(payload) == 5
    assert extract_average_metric(rows[0], "GPUNumber")["request"] == 8


def test_calculate_requested_gpu_duration_seconds_uses_request_and_window_overlap():
    start = datetime(2026, 5, 11, 0, 0, tzinfo=SG)
    end = datetime(2026, 5, 11, 3, 0, tzinfo=SG)
    rows = [
        {
            "startTime": int(datetime(2026, 5, 10, 23, 0, tzinfo=SG).timestamp() * 1000),
            "value": [{"metricType": "GPUNumber", "request": 8}],
        },
        {
            "startTime": int(datetime(2026, 5, 11, 1, 0, tzinfo=SG).timestamp() * 1000),
            "endTime": int(datetime(2026, 5, 11, 2, 0, tzinfo=SG).timestamp() * 1000),
            "value": [{"metricType": "GPUNumber", "request": 4}],
        },
        {
            "startTime": int(datetime(2026, 5, 11, 4, 0, tzinfo=SG).timestamp() * 1000),
            "value": [{"metricType": "GPUNumber", "request": 128}],
        },
    ]

    seconds = calculate_requested_gpu_duration_seconds(rows, start=start, end=end)

    assert seconds == (3 * 3600 * 8) + (1 * 3600 * 4)


def test_calculate_requested_gpu_duration_seconds_falls_back_to_suit_gpu_config():
    start = datetime(2026, 5, 11, 0, 0, tzinfo=SG)
    end = datetime(2026, 5, 11, 2, 0, tzinfo=SG)
    rows = [
        {
            "startTime": int(datetime(2026, 5, 11, 0, 30, tzinfo=SG).timestamp() * 1000),
            "suit": {"gpuNum": 8},
            "instancesCount": 4,
            "value": [],
        },
    ]

    seconds = calculate_requested_gpu_duration_seconds(rows, start=start, end=end)

    assert seconds == int(1.5 * 3600 * 8 * 4)


def test_extract_gpu_number_request_points_prefers_named_series():
    payload = {
        "code": 200,
        "data": [
            {
                "metricName": "gpu_number_usage",
                "series": [
                    {"date": "2026-05-11T00:00:00+08:00", "value": 99},
                ],
            },
            {
                "metricName": "gpu_number_request",
                "series": [
                    {"date": "2026-05-11T00:00:00+08:00", "value": "8"},
                    {"date": "2026-05-11T01:00:00+08:00", "value": 4},
                ],
            },
        ],
    }

    points = extract_gpu_number_request_points(payload)

    assert points == [
        (datetime(2026, 5, 11, 0, 0, tzinfo=SG), 8.0),
        (datetime(2026, 5, 11, 1, 0, tzinfo=SG), 4.0),
    ]


def test_extract_gpu_number_request_points_filters_mixed_point_types():
    payload = {
        "code": 200,
        "data": [
            {
                "series": [
                    {"date": "2026-05-11T00:00:00+08:00", "type": "gpu_number_quota", "value": 780},
                    {"date": "2026-05-11T00:00:00+08:00", "type": "gpu_number_request", "value": 500},
                    {"date": "2026-05-11T00:00:00+08:00", "type": "gpu_number_usage", "value": 300},
                    {"date": "2026-05-11T00:01:00+08:00", "type": "gpu_number_request", "value": 502},
                ],
            },
        ],
    }

    points = extract_gpu_number_request_points(payload)

    assert points == [
        (datetime(2026, 5, 11, 0, 0, tzinfo=SG), 500.0),
        (datetime(2026, 5, 11, 0, 1, tzinfo=SG), 502.0),
    ]


def test_calculate_step_integral_gpu_duration_seconds_uses_left_steps():
    start = datetime(2026, 5, 11, 0, 0, tzinfo=SG)
    end = datetime(2026, 5, 11, 3, 0, tzinfo=SG)
    points = [
        (datetime(2026, 5, 11, 0, 0, tzinfo=SG), 8),
        (datetime(2026, 5, 11, 1, 0, tzinfo=SG), 4),
        (datetime(2026, 5, 11, 2, 0, tzinfo=SG), 10),
    ]

    seconds = calculate_step_integral_gpu_duration_seconds(points, start=start, end=end)

    assert seconds == (8 + 4 + 10) * 3600


def test_calculate_step_integral_gpu_duration_seconds_uses_previous_value_at_range_start():
    start = datetime(2026, 5, 11, 0, 30, tzinfo=SG)
    end = datetime(2026, 5, 11, 2, 0, tzinfo=SG)
    points = [
        (datetime(2026, 5, 11, 0, 0, tzinfo=SG), 8),
        (datetime(2026, 5, 11, 1, 0, tzinfo=SG), 4),
    ]

    seconds = calculate_step_integral_gpu_duration_seconds(points, start=start, end=end)

    assert seconds == int((0.5 * 8 + 1 * 4) * 3600)


def test_extract_run_queue_total_reads_nested_total():
    payload = {
        "code": 200,
        "data": {
            "data": [{"id": i} for i in range(10)],
            "total": 28,
            "current": 1,
            "pageSize": 10,
        },
    }

    assert extract_run_queue_total(payload) == 28


def test_extract_run_queue_total_reads_pagination_total():
    payload = {
        "code": 200,
        "data": {
            "list": [{"id": 1}],
            "pagination": {"totalCount": "4"},
        },
    }

    assert extract_run_queue_total(payload) == 4


def test_extract_run_queue_total_reads_info_total():
    payload = {
        "code": 200,
        "data": {
            "data": [{"id": i} for i in range(10)],
            "info": {
                "current": 1,
                "pageSize": 10,
                "total": 34,
            },
        },
    }

    assert extract_run_queue_total(payload) == 34


def test_extract_run_queue_total_falls_back_to_page_rows():
    payload = {
        "code": 200,
        "data": {
            "records": [{"id": 1}, {"id": 2}, {"id": 3}],
        },
    }

    assert extract_run_queue_total(payload) == 3


def test_extract_realtime_jobs_total_matches_dashboard_rows():
    payload = {
        "code": 200,
        "data": {
            "data": [{"id": 1}, {"id": 2}],
            "total": 10,
        },
    }

    assert extract_realtime_jobs_total(payload) == 2


@pytest.mark.asyncio
async def test_collect_mainline_gpu_queue_resources_uses_realtime_jobs_and_filtered_waiting():
    requests: list[httpx.Request] = []
    realtime_counts = {123: 23, 100500: 7, 100497: 3}
    waiting_counts = {123: 4, 100500: 1, 100497: 0}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        parts = request.url.path.split("/")
        project_id = int(parts[5])

        if request.url.path.endswith("/realtimejobs"):
            assert request.url.params["zone"] == "offline-sg12"
            assert request.url.params["gpuId"] == "8"
            assert request.url.params["type"] == "gpu"
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "data": [{"id": idx} for idx in range(realtime_counts[project_id])],
                    },
                },
            )

        if request.url.path.endswith("/runQueues"):
            assert request.url.params["zone"] == "offline-sg12"
            assert request.url.params["gpuId"] == "8"
            assert request.url.params["type"] == "gpu"
            assert request.url.params["status"] == "Waiting"
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "data": {
                        "data": [],
                        "total": waiting_counts[project_id],
                    },
                },
            )

        return httpx.Response(404, json={"code": 404, "msg": "not found"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        data = await collect_mainline_gpu_queue_resources(client=client)

    assert len(requests) == 6
    assert data["gpu_id"] == 8
    assert data["type"] == "gpu"
    assert data["items"] == [
        {"stage": "Pretrain", "project_id": 123, "jobs": 23, "waiting_jobs": 4, "running_jobs": 23},
        {"stage": "SFT", "project_id": 100500, "jobs": 7, "waiting_jobs": 1, "running_jobs": 7},
        {"stage": "RL", "project_id": 100497, "jobs": 3, "waiting_jobs": 0, "running_jobs": 3},
    ]


def test_summarize_daily_peak_uses_daily_values():
    daily_utilization = [
        {"date": "2026-05-09", "value": 63.1},
        {"date": "2026-05-10", "value": "54"},
        {"date": "2026-05-11", "value": 55.4},
    ]

    assert _summarize_daily_peak(daily_utilization) == 63.1


def test_normalize_range_caps_days_and_future_end():
    start, end, _ = _normalize_range(None, None, 120)

    assert (end - start).days == 89


def test_date_windows_use_today_current_time():
    _, _, now = _normalize_range(date(2026, 5, 11), date(2026, 5, 11), 7)
    windows = _date_windows(now.date(), now.date(), now)

    assert len(windows) == 1
    assert windows[0][1].hour == 0
    assert windows[0][2] == now


def test_build_mainline_gpu_activity_query_uses_namespace_avg():
    query = build_mainline_gpu_activity_query("DCGM_FI_PROF_SM_ACTIVE", 'aip-svc-"100500"')

    assert query == 'avg(DCGM_FI_PROF_SM_ACTIVE{namespace="aip-svc-\\"100500\\""}) * 100'


def test_parse_prometheus_range_points_reads_numeric_matrix():
    payload = {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [
                {"metric": {}, "values": [[1778209200, "0.1"], [1778209260, "0.3"]]},
                {"metric": {}, "values": [[1778209200, "0.2"], [1778209260, "bad"]]},
            ],
        },
    }

    points, warnings = parse_prometheus_range_points(payload)

    assert points == [
        {"timestamp": 1778209200, "value": 0.15000000000000002},
        {"timestamp": 1778209260, "value": 0.3},
    ]
    assert warnings == ["Skipped 1 invalid Prometheus value(s)."]


def test_normalize_prometheus_range_uses_range_seconds():
    start, end = _normalize_prometheus_range(range_seconds=3600, end=1778209200)

    assert start == 1778205600
    assert end == 1778209200
