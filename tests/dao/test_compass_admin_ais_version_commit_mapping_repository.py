"""Unit tests for DsAisVersionCommitMappingRepository."""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.infra.db.models.compass_admin_ais_repo_mapping import DsAisRepoMapping
from app.infra.db.models.compass_admin_ais_version_commit_mapping import DsAisVersionCommitMapping
from app.repositories.compass_admin_ais_version_commit_mapping_repository import DsAisVersionCommitMappingRepository
from tests.conftest import FakeResult


def _make_commit_mapping(
    id: int = 1,
    repo_id: int = 1,
    version_seq: str = "main-v0001",
    ais_dataset_id: int = 692,
    ais_repo_mapping_id: int = 10,
    ais_commit_id: str = "abc",
    ais_sync_status: str = "pending",
):
    return DsAisVersionCommitMapping(
        id=id,
        repo_id=repo_id,
        version_seq=version_seq,
        ais_dataset_id=ais_dataset_id,
        ais_repo_mapping_id=ais_repo_mapping_id,
        ais_commit_id=ais_commit_id,
        commit_path="",
        commit_message=None,
        ais_sync_status=ais_sync_status,
        ais_sync_error_message=None,
        ais_sync_progress=0,
    )


def _make_repo_mapping(id: int = 10, repo_id: int = 1, ais_project_id: int = 123, ais_dataset_id: int = 692):
    return DsAisRepoMapping(
        id=id,
        repo_id=repo_id,
        ais_project_id=ais_project_id,
        ais_dataset_id=ais_dataset_id,
    )


@pytest.mark.asyncio
async def test_get_by_repo_version_project_returns_mapping():
    mapping = _make_commit_mapping()
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([mapping]))
    repo = DsAisVersionCommitMappingRepository(session)

    result = await repo.get_by_repo_version_project(repo_id=1, version_seq="main-v0001", ais_project_id=123)

    assert result == mapping


@pytest.mark.asyncio
async def test_get_by_repo_version_ais_dataset_returns_mapping():
    mapping = _make_commit_mapping(ais_dataset_id=692)
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([mapping]))
    repo = DsAisVersionCommitMappingRepository(session)

    result = await repo.get_by_repo_version_ais_dataset(repo_id=1, version_seq="main-v0001", ais_dataset_id=692)

    assert result == mapping
    assert result.ais_dataset_id == 692


@pytest.mark.asyncio
async def test_list_by_repo_version_returns_pairs():
    mapping = _make_commit_mapping()
    repo_mapping = _make_repo_mapping()
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([(mapping, repo_mapping)]))
    repo = DsAisVersionCommitMappingRepository(session)

    result = await repo.list_by_repo_version(repo_id=1, version_seq="main-v0001")

    assert len(result) == 1
    assert result[0][0] == mapping
    assert result[0][1] == repo_mapping


@pytest.mark.asyncio
async def test_list_by_repo_version_with_project_id_filters():
    mapping = _make_commit_mapping()
    repo_mapping = _make_repo_mapping(ais_project_id=123)
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([(mapping, repo_mapping)]))
    repo = DsAisVersionCommitMappingRepository(session)

    result = await repo.list_by_repo_version(repo_id=1, version_seq="main-v0001", ais_project_id=123)

    assert len(result) == 1
    session.execute.assert_called_once()


@pytest.mark.asyncio
async def test_get_latest_by_repo_version_returns_one():
    mapping = _make_commit_mapping(ais_sync_status="success")
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([mapping]))
    repo = DsAisVersionCommitMappingRepository(session)

    result = await repo.get_latest_by_repo_version(repo_id=1, version_seq="main-v0001")

    assert result == mapping
    assert result.ais_sync_status == "success"


@pytest.mark.asyncio
async def test_get_latest_by_repo_version_returns_none_when_empty():
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([]))
    repo = DsAisVersionCommitMappingRepository(session)

    result = await repo.get_latest_by_repo_version(repo_id=1, version_seq="main-v0001")

    assert result is None


@pytest.mark.asyncio
async def test_create_commit_mapping_persists():
    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock()
    repo = DsAisVersionCommitMappingRepository(session)

    result = await repo.create_commit_mapping(
        repo_id=1,
        version_seq="main-v0001",
        ais_dataset_id=692,
        ais_repo_mapping_id=10,
        ais_commit_id="cid123",
        commit_path="s3://datasets/ns/repo/main",
        commit_message="msg",
    )

    assert result.repo_id == 1
    assert result.version_seq == "main-v0001"
    assert result.ais_commit_id == "cid123"
    assert result.ais_sync_status == "running"
    session.add.assert_called_once()
    session.flush.assert_called_once()


@pytest.mark.asyncio
async def test_update_status_progress_updates_row():
    session = AsyncMock()
    session.execute = AsyncMock(return_value=MagicMock(rowcount=1))
    repo = DsAisVersionCommitMappingRepository(session)

    result = await repo.update_status_progress(
        mapping_id=1,
        status="success",
        progress=100,
        error_message=None,
    )

    assert result is True
    session.execute.assert_called_once()


@pytest.mark.asyncio
async def test_set_status_pending_for_retry():
    session = AsyncMock()
    session.execute = AsyncMock(return_value=MagicMock(rowcount=1))
    repo = DsAisVersionCommitMappingRepository(session)

    result = await repo.set_status_pending_for_retry(mapping_id=1)

    assert result is True
    session.execute.assert_called_once()
