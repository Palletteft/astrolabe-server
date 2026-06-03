"""FileUploadTaskRepository 单元测试"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.infra.db.models.file_upload_task import FileUploadTask
from app.repositories.file_upload_task_repository import FileUploadTaskRepository
from tests.conftest import FakeResult, FakeScalarResult


@pytest.mark.asyncio
async def test_get_by_id_returns_task():
    task = FileUploadTask(
        id=1,
        version_task_id=1,
        repo_id=1,
        content_hash="a1b2c3d4e5f67890123456789abcdef1234567890abcdef1234567890abcdef",
        filename="test.parquet",
        status="pending",
        size_bytes=1024,
        uploaded_bytes=0,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([task]))
    repo = FileUploadTaskRepository(session)

    result = await repo.get_by_id(1)

    assert result == task


@pytest.mark.asyncio
async def test_list_by_version_task_id_returns_items():
    task = FileUploadTask(
        id=1,
        version_task_id=1,
        repo_id=1,
        content_hash="hash1",
        filename="test.parquet",
        status="pending",
        size_bytes=1024,
        uploaded_bytes=0,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([task]))
    repo = FileUploadTaskRepository(session)

    result = await repo.list_by_version_task_id(1, limit=10, offset=0)

    assert list(result) == [task]


@pytest.mark.asyncio
async def test_list_by_status_returns_items():
    task = FileUploadTask(
        id=1,
        version_task_id=1,
        repo_id=1,
        content_hash="hash1",
        filename="test.parquet",
        status="pending",
        size_bytes=1024,
        uploaded_bytes=0,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([task]))
    repo = FileUploadTaskRepository(session)

    result = await repo.list_by_status("pending", limit=10)

    assert list(result) == [task]


@pytest.mark.asyncio
async def test_count_by_status_returns_count():
    session = AsyncMock()
    session.execute = AsyncMock(return_value=MagicMock(scalar=lambda: 5))
    repo = FileUploadTaskRepository(session)

    result = await repo.count_by_status(1, "success")

    assert result == 5


@pytest.mark.asyncio
async def test_create_persists_task():
    task = FileUploadTask(
        id=2,
        version_task_id=1,
        repo_id=1,
        content_hash="hash1",
        filename="test.parquet",
        status="pending",
        size_bytes=1024,
        uploaded_bytes=0,
    )
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    repo = FileUploadTaskRepository(session)

    result = await repo.create(task)

    session.add.assert_called_once_with(task)
    session.commit.assert_awaited()
    session.refresh.assert_awaited_with(task)
    assert result == task


@pytest.mark.asyncio
async def test_create_many_persists_tasks():
    task1 = FileUploadTask(
        id=1,
        version_task_id=1,
        repo_id=1,
        content_hash="hash1",
        filename="test1.parquet",
        status="pending",
        size_bytes=1024,
        uploaded_bytes=0,
    )
    task2 = FileUploadTask(
        id=2,
        version_task_id=1,
        repo_id=1,
        content_hash="hash2",
        filename="test2.parquet",
        status="pending",
        size_bytes=2048,
        uploaded_bytes=0,
    )
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    repo = FileUploadTaskRepository(session)

    await repo.create_many([task1, task2])

    assert session.add.call_count == 2
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_by_id_updates_task():
    task = FileUploadTask(
        id=3,
        version_task_id=1,
        repo_id=1,
        content_hash="hash1",
        filename="test.parquet",
        status="pending",
        size_bytes=1024,
        uploaded_bytes=0,
    )
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    repo = FileUploadTaskRepository(session)
    repo.get_by_id = AsyncMock(return_value=task)

    result = await repo.update_by_id(3, {"status": "uploading", "uploaded_bytes": 512})

    assert result == task
    assert task.status == "uploading"
    assert task.uploaded_bytes == 512
    session.add.assert_called_once_with(task)
    session.commit.assert_awaited()
    session.refresh.assert_awaited_with(task)


@pytest.mark.asyncio
async def test_update_many_updates_tasks():
    task1 = FileUploadTask(
        id=1,
        version_task_id=1,
        repo_id=1,
        content_hash="hash1",
        filename="test1.parquet",
        status="pending",
        size_bytes=1024,
        uploaded_bytes=0,
    )
    task2 = FileUploadTask(
        id=2,
        version_task_id=1,
        repo_id=1,
        content_hash="hash2",
        filename="test2.parquet",
        status="pending",
        size_bytes=2048,
        uploaded_bytes=0,
    )
    session = AsyncMock()
    session.commit = AsyncMock()
    repo = FileUploadTaskRepository(session)

    await repo.update_many([
        (task1, {"status": "success"}),
        (task2, {"status": "failed", "error_message": "upload failed"}),
    ])

    assert task1.status == "success"
    assert task2.status == "failed"
    assert task2.error_message == "upload failed"
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_by_id_returns_false_when_missing():
    session = AsyncMock()
    session.delete = AsyncMock()
    session.commit = AsyncMock()
    repo = FileUploadTaskRepository(session)
    repo.get_by_id = AsyncMock(return_value=None)

    result = await repo.delete_by_id(999)

    assert result is False
    session.delete.assert_not_called()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_by_id_deletes_task():
    task = FileUploadTask(
        id=4,
        version_task_id=1,
        repo_id=1,
        content_hash="hash1",
        filename="test.parquet",
        status="pending",
        size_bytes=1024,
        uploaded_bytes=0,
    )
    session = AsyncMock()
    session.delete = AsyncMock()
    session.commit = AsyncMock()
    repo = FileUploadTaskRepository(session)
    repo.get_by_id = AsyncMock(return_value=task)

    result = await repo.delete_by_id(4)

    assert result is True
    session.delete.assert_awaited_with(task)
    session.commit.assert_awaited()
