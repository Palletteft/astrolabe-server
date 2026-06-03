"""Unit tests for DsAisRepoMappingRepository."""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.infra.db.models.compass_admin_ais_repo_mapping import DsAisRepoMapping
from app.repositories.compass_admin_ais_repo_mapping_repository import DsAisRepoMappingRepository
from tests.conftest import FakeResult


@pytest.mark.asyncio
async def test_get_by_repo_and_project_returns_mapping():
    mapping = DsAisRepoMapping(
        id=1,
        repo_id=10,
        ais_project_id=123,
        ais_dataset_id=692,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([mapping]))
    repo = DsAisRepoMappingRepository(session)

    result = await repo.get_by_repo_and_project(repo_id=10, ais_project_id=123)

    assert result == mapping


@pytest.mark.asyncio
async def test_get_by_repo_and_project_returns_none_when_not_found():
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([]))
    repo = DsAisRepoMappingRepository(session)

    result = await repo.get_by_repo_and_project(repo_id=10, ais_project_id=123)

    assert result is None


@pytest.mark.asyncio
async def test_create_persists_mapping():
    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock()
    repo = DsAisRepoMappingRepository(session)

    result = await repo.create(repo_id=10, ais_project_id=123, ais_dataset_id=692)

    assert result.repo_id == 10
    assert result.ais_project_id == 123
    assert result.ais_dataset_id == 692
    session.add.assert_called_once()
    session.flush.assert_called_once()
    session.refresh.assert_called_once()
