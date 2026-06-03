"""Unit tests for Compass team repositories."""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.infra.db.models.compass_team import CompassTeam, CompassTeamQuota
from app.repositories.compass_team_repository import (
    CompassTeamQuotaRepository,
    CompassTeamRepository,
)
from tests.conftest import FakeResult


@pytest.mark.asyncio
async def test_get_team_by_name_returns_team():
    team = CompassTeam(
        id=1,
        team_name="sft",
        display_name="SFT",
        team_status="active",
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([team]))
    repo = CompassTeamRepository(session)

    result = await repo.get_by_name("sft")

    assert result == team


@pytest.mark.asyncio
async def test_create_team_persists_team():
    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock()
    repo = CompassTeamRepository(session)

    result = await repo.create(
        team_name="rl",
        display_name="RL",
        description="RL team",
        team_status="active",
    )

    assert result.team_name == "rl"
    assert result.display_name == "RL"
    assert result.description == "RL team"
    assert result.team_status == "active"
    session.add.assert_called_once()
    session.flush.assert_awaited_once()
    session.refresh.assert_awaited_once_with(result)


@pytest.mark.asyncio
async def test_delete_team_marks_inactive():
    team = CompassTeam(id=2, team_name="pretrain", team_status="active")
    session = AsyncMock()
    session.flush = AsyncMock()
    repo = CompassTeamRepository(session)

    await repo.delete(team)

    assert team.team_status == "inactive"
    session.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_quota_by_team_project_returns_quota():
    quota = CompassTeamQuota(
        id=3,
        team_id=1,
        ais_project_id=100,
        quota_type="dedicated",
        gpu_quota=8,
        fs_quota_tb=10,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([quota]))
    repo = CompassTeamQuotaRepository(session)

    result = await repo.get_by_team_project(team_id=1, ais_project_id=100)

    assert result == quota


@pytest.mark.asyncio
async def test_create_quota_persists_quota():
    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock()
    repo = CompassTeamQuotaRepository(session)

    result = await repo.create(
        team_id=1,
        ais_project_id=100,
        quota_type="shared",
        gpu_quota=16,
        fs_quota_tb=20,
        description="shared quota",
    )

    assert result.team_id == 1
    assert result.ais_project_id == 100
    assert result.quota_type == "shared"
    assert result.gpu_quota == 16
    assert result.fs_quota_tb == 20
    assert result.description == "shared quota"
    session.add.assert_called_once()
    session.flush.assert_awaited_once()
    session.refresh.assert_awaited_once_with(result)


@pytest.mark.asyncio
async def test_delete_quota_deletes_row():
    quota = CompassTeamQuota(id=4, team_id=1, ais_project_id=100)
    session = AsyncMock()
    session.delete = AsyncMock()
    session.flush = AsyncMock()
    repo = CompassTeamQuotaRepository(session)

    await repo.delete(quota)

    session.delete.assert_awaited_once_with(quota)
    session.flush.assert_awaited_once()
