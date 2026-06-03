from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.infra.db.models.experiment_run import EXPERIMENT_RUN_TS_SENTINEL, ExperimentRunStatus
from app.repositories.experiment_run_repository import (
    ExperimentRunRepository,
    _gpu_duration_seconds_for_range,
)


def test_gpu_duration_seconds_for_range_clips_to_selected_window():
    seconds = _gpu_duration_seconds_for_range(
        started_at=datetime(2026, 5, 10, 23, 0, 0),
        completed_at=datetime(2026, 5, 11, 2, 0, 0),
        status=int(ExperimentRunStatus.COMPLETED),
        gpu_num=8,
        instances=2,
        range_start=datetime(2026, 5, 11, 0, 0, 0),
        range_end=datetime(2026, 5, 11, 1, 0, 0),
        now=datetime(2026, 5, 11, 3, 0, 0),
    )

    assert seconds == 3600 * 8 * 2


def test_gpu_duration_seconds_for_range_counts_running_until_now():
    seconds = _gpu_duration_seconds_for_range(
        started_at=datetime(2026, 5, 11, 0, 30, 0),
        completed_at=EXPERIMENT_RUN_TS_SENTINEL,
        status=int(ExperimentRunStatus.RUNNING),
        gpu_num="4",
        instances="1",
        range_start=datetime(2026, 5, 11, 0, 0, 0),
        range_end=datetime(2026, 5, 11, 3, 0, 0),
        now=datetime(2026, 5, 11, 2, 0, 0),
    )

    assert seconds == 5400 * 4


def test_gpu_duration_seconds_for_range_skips_unstarted_runs():
    seconds = _gpu_duration_seconds_for_range(
        started_at=EXPERIMENT_RUN_TS_SENTINEL,
        completed_at=EXPERIMENT_RUN_TS_SENTINEL,
        status=int(ExperimentRunStatus.WAITING),
        gpu_num=8,
        instances=1,
        range_start=datetime(2026, 5, 11, 0, 0, 0),
        range_end=datetime(2026, 5, 11, 3, 0, 0),
        now=datetime(2026, 5, 11, 2, 0, 0),
    )

    assert seconds == 0


@pytest.mark.asyncio
async def test_get_gpu_duration_seconds_by_ais_project_sums_matching_runs():
    session = AsyncMock()
    session.execute = AsyncMock(return_value=[
        SimpleNamespace(
            ais_project_id="123",
            started_at=datetime(2026, 5, 11, 0, 0, 0),
            completed_at=datetime(2026, 5, 11, 1, 0, 0),
            experiment_run_status=int(ExperimentRunStatus.COMPLETED),
            gpu_num=8,
            instances=1,
        ),
        SimpleNamespace(
            ais_project_id="123",
            started_at=datetime(2026, 5, 11, 1, 0, 0),
            completed_at=EXPERIMENT_RUN_TS_SENTINEL,
            experiment_run_status=int(ExperimentRunStatus.RUNNING),
            gpu_num=2,
            instances=2,
        ),
    ])
    repo = ExperimentRunRepository(session)

    totals = await repo.get_gpu_duration_seconds_by_ais_project(
        ais_project_ids=["123", "100500"],
        range_start=datetime(2026, 5, 11, 0, 0, 0),
        range_end=datetime(2026, 5, 11, 3, 0, 0),
        now=datetime(2026, 5, 11, 2, 0, 0),
    )

    assert totals == {
        "123": (3600 * 8) + (3600 * 2 * 2),
        "100500": 0,
    }
