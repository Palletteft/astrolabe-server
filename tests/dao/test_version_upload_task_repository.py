"""VersionUploadTaskRepository 单元测试"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.infra.db.models.version_upload_task import VersionUploadTask
from app.repositories.version_upload_task_repository import VersionUploadTaskRepository
from tests.conftest import FakeResult, FakeScalarResult


@pytest.mark.asyncio
async def test_get_by_id_returns_task():
    task = VersionUploadTask(
        id=1,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        status="pending",
        total_files=10,
        completed_files=0,
        failed_files=0,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([task]))
    repo = VersionUploadTaskRepository(session)

    result = await repo.get_by_id(1)

    assert result == task


@pytest.mark.asyncio
async def test_get_by_repo_version_seq_returns_task():
    task = VersionUploadTask(
        id=1,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        status="pending",
        total_files=10,
        completed_files=0,
        failed_files=0,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([task]))
    repo = VersionUploadTaskRepository(session)

    result = await repo.get_by_repo_version_seq(1, "main-v0001")

    assert result == task


@pytest.mark.asyncio
async def test_list_by_repo_id_returns_items():
    task = VersionUploadTask(
        id=1,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        status="pending",
        total_files=10,
        completed_files=0,
        failed_files=0,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([task]))
    repo = VersionUploadTaskRepository(session)

    result = await repo.list_by_repo_id(1, limit=10, offset=0)

    assert list(result) == [task]


@pytest.mark.asyncio
async def test_list_by_status_returns_items():
    task = VersionUploadTask(
        id=1,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        status="pending",
        total_files=10,
        completed_files=0,
        failed_files=0,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([task]))
    repo = VersionUploadTaskRepository(session)

    result = await repo.list_by_status("pending", limit=10)

    assert list(result) == [task]


@pytest.mark.asyncio
async def test_create_persists_task():
    task = VersionUploadTask(
        id=2,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        status="pending",
        total_files=10,
        completed_files=0,
        failed_files=0,
        client_version="compass/1.0.0",
    )
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    repo = VersionUploadTaskRepository(session)

    result = await repo.create(task)

    session.add.assert_called_once_with(task)
    session.commit.assert_awaited()
    session.refresh.assert_awaited_with(task)
    assert result == task
    assert result.client_version == "compass/1.0.0"


@pytest.mark.asyncio
async def test_update_by_id_updates_task():
    task = VersionUploadTask(
        id=3,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        status="pending",
        total_files=10,
        completed_files=0,
        failed_files=0,
    )
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    repo = VersionUploadTaskRepository(session)
    repo.get_by_id = AsyncMock(return_value=task)

    result = await repo.update_by_id(3, {"status": "running", "completed_files": 5})

    assert result == task
    assert task.status == "running"
    assert task.completed_files == 5
    session.add.assert_called_once_with(task)
    session.commit.assert_awaited()
    session.refresh.assert_awaited_with(task)


@pytest.mark.asyncio
async def test_delete_by_id_returns_false_when_missing():
    session = AsyncMock()
    session.delete = AsyncMock()
    session.commit = AsyncMock()
    repo = VersionUploadTaskRepository(session)
    repo.get_by_id = AsyncMock(return_value=None)

    result = await repo.delete_by_id(999)

    assert result is False
    session.delete.assert_not_called()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_by_id_deletes_task():
    task = VersionUploadTask(
        id=4,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        status="pending",
        total_files=10,
        completed_files=0,
        failed_files=0,
    )
    session = AsyncMock()
    session.delete = AsyncMock()
    session.commit = AsyncMock()
    repo = VersionUploadTaskRepository(session)
    repo.get_by_id = AsyncMock(return_value=task)

    result = await repo.delete_by_id(4)

    assert result is True
    session.delete.assert_awaited_with(task)
    session.commit.assert_awaited()
