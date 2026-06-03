"""DataFileRepository 单元测试"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.infra.db.models.data_file import DataFile
from app.repositories.data_file_repository import DataFileRepository
from tests.conftest import FakeResult, FakeScalarResult


@pytest.mark.asyncio
async def test_get_by_id_returns_file():
    file = DataFile(
        id=1,
        repo_id=1,
        filename="test.parquet",
        s3_path="s3://bucket/path/test.parquet",
        content_hash="a1b2c3d4e5f67890123456789abcdef1234567890abcdef1234567890abcdef",
        size_bytes=1024,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([file]))
    repo = DataFileRepository(session)

    result = await repo.get_by_id(1)

    assert result == file


@pytest.mark.asyncio
async def test_get_by_content_hash_returns_file():
    file = DataFile(
        id=1,
        repo_id=1,
        filename="test.parquet",
        s3_path="s3://bucket/path/test.parquet",
        content_hash="a1b2c3d4e5f67890123456789abcdef1234567890abcdef1234567890abcdef",
        size_bytes=1024,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([file]))
    repo = DataFileRepository(session)

    result = await repo.get_by_content_hash("a1b2c3d4e5f67890123456789abcdef1234567890abcdef1234567890abcdef")

    assert result == file


@pytest.mark.asyncio
async def test_get_by_content_hashes_returns_files():
    file1 = DataFile(
        id=1,
        repo_id=1,
        filename="test1.parquet",
        s3_path="s3://bucket/path/test1.parquet",
        content_hash="hash1",
        size_bytes=1024,
    )
    file2 = DataFile(
        id=2,
        repo_id=1,
        filename="test2.parquet",
        s3_path="s3://bucket/path/test2.parquet",
        content_hash="hash2",
        size_bytes=2048,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([file1, file2]))
    repo = DataFileRepository(session)

    result = await repo.get_by_content_hashes(["hash1", "hash2"])

    assert list(result) == [file1, file2]


@pytest.mark.asyncio
async def test_get_by_repo_and_content_hash_returns_file():
    file = DataFile(
        id=1,
        repo_id=10,
        filename="test.parquet",
        s3_path="s3://bucket/path/test.parquet",
        content_hash="hash1",
        size_bytes=1024,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([file]))
    repo = DataFileRepository(session)

    result = await repo.get_by_repo_and_content_hash(10, "hash1")

    assert result == file


@pytest.mark.asyncio
async def test_get_by_repo_and_content_hash_returns_none_when_repo_mismatch():
    """不同 repo_id 不命中：按 repo_id + content_hash 去重"""
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([]))
    repo = DataFileRepository(session)

    result = await repo.get_by_repo_and_content_hash(2, "hash1")

    assert result is None


@pytest.mark.asyncio
async def test_get_by_repo_and_content_hashes_returns_files_in_repo():
    file1 = DataFile(
        id=1,
        repo_id=10,
        filename="test1.parquet",
        s3_path="s3://bucket/path/test1.parquet",
        content_hash="hash1",
        size_bytes=1024,
    )
    file2 = DataFile(
        id=2,
        repo_id=10,
        filename="test2.parquet",
        s3_path="s3://bucket/path/test2.parquet",
        content_hash="hash2",
        size_bytes=2048,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([file1, file2]))
    repo = DataFileRepository(session)

    result = await repo.get_by_repo_and_content_hashes(10, ["hash1", "hash2"])

    assert list(result) == [file1, file2]


@pytest.mark.asyncio
async def test_get_by_repo_and_content_hashes_returns_empty_for_empty_list():
    session = AsyncMock()
    repo = DataFileRepository(session)

    result = await repo.get_by_repo_and_content_hashes(1, [])

    assert list(result) == []
    session.execute.assert_not_called()


@pytest.mark.asyncio
async def test_list_by_repo_id_returns_items():
    file = DataFile(
        id=1,
        repo_id=1,
        filename="test.parquet",
        s3_path="s3://bucket/path/test.parquet",
        content_hash="hash1",
        size_bytes=1024,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([file]))
    repo = DataFileRepository(session)

    result = await repo.list_by_repo_id(1, limit=10, offset=0)

    assert list(result) == [file]


@pytest.mark.asyncio
async def test_create_persists_file():
    file = DataFile(
        id=2,
        repo_id=1,
        filename="test.parquet",
        s3_path="s3://bucket/path/test.parquet",
        content_hash="hash1",
        size_bytes=1024,
    )
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    repo = DataFileRepository(session)

    result = await repo.create(file)

    session.add.assert_called_once_with(file)
    session.commit.assert_awaited()
    session.refresh.assert_awaited_with(file)
    assert result == file


@pytest.mark.asyncio
async def test_create_many_persists_files():
    file1 = DataFile(
        id=1,
        repo_id=1,
        filename="test1.parquet",
        s3_path="s3://bucket/path/test1.parquet",
        content_hash="hash1",
        size_bytes=1024,
    )
    file2 = DataFile(
        id=2,
        repo_id=1,
        filename="test2.parquet",
        s3_path="s3://bucket/path/test2.parquet",
        content_hash="hash2",
        size_bytes=2048,
    )
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    repo = DataFileRepository(session)

    await repo.create_many([file1, file2])

    assert session.add.call_count == 2
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_by_id_updates_file():
    file = DataFile(
        id=3,
        repo_id=1,
        filename="test.parquet",
        s3_path="s3://bucket/path/test.parquet",
        content_hash="hash1",
        size_bytes=1024,
        file_type=None,
    )
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    repo = DataFileRepository(session)
    repo.get_by_id = AsyncMock(return_value=file)

    result = await repo.update_by_id(3, {"file_type": "parquet"})

    assert result == file
    assert file.file_type == "parquet"
    session.add.assert_called_once_with(file)
    session.commit.assert_awaited()
    session.refresh.assert_awaited_with(file)


@pytest.mark.asyncio
async def test_delete_by_id_returns_false_when_missing():
    session = AsyncMock()
    session.delete = AsyncMock()
    session.commit = AsyncMock()
    repo = DataFileRepository(session)
    repo.get_by_id = AsyncMock(return_value=None)

    result = await repo.delete_by_id(999)

    assert result is False
    session.delete.assert_not_called()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_by_id_deletes_file():
    file = DataFile(
        id=4,
        repo_id=1,
        filename="test.parquet",
        s3_path="s3://bucket/path/test.parquet",
        content_hash="hash1",
        size_bytes=1024,
    )
    session = AsyncMock()
    session.delete = AsyncMock()
    session.commit = AsyncMock()
    repo = DataFileRepository(session)
    repo.get_by_id = AsyncMock(return_value=file)

    result = await repo.delete_by_id(4)

    assert result is True
    session.delete.assert_awaited_with(file)
    session.commit.assert_awaited()
