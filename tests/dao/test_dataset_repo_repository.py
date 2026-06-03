"""DatasetRepoRepository 单元测试"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.infra.db.models.dataset_repo import DatasetRepo
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from tests.conftest import FakeResult


@pytest.mark.asyncio
async def test_get_by_id_returns_repo():
    repo = DatasetRepo(
        id=1,
        namespace="ns",
        repo_name="name",
        repo_description="test repo",
        private=False,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([repo]))
    repo_repo = DatasetRepoRepository(session)

    result = await repo_repo.get_by_id(1)

    assert result == repo


@pytest.mark.asyncio
async def test_get_by_namespace_repo_name_returns_repo():
    repo = DatasetRepo(
        id=5,
        namespace="ns",
        repo_name="name",
        repo_description="test repo",
        private=False,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([repo]))
    repo_repo = DatasetRepoRepository(session)

    result = await repo_repo.get_by_namespace_repo_name("ns", "name")

    assert result == repo


@pytest.mark.asyncio
async def test_list_repos_returns_items():
    repo = DatasetRepo(
        id=6,
        namespace="ns",
        repo_name="name",
        repo_description="test repo",
        private=False,
    )
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([repo]))
    repo_repo = DatasetRepoRepository(session)

    result = await repo_repo.list_repos(namespace="ns", limit=10, offset=0)

    assert list(result) == [repo]


@pytest.mark.asyncio
async def test_create_persists_repo():
    repo = DatasetRepo(
        id=2,
        namespace="ns",
        repo_name="name",
        repo_description="test repo",
        private=False,
    )
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    repo_repo = DatasetRepoRepository(session)

    result = await repo_repo.create(repo)

    session.add.assert_called_once_with(repo)
    session.commit.assert_awaited()
    session.refresh.assert_awaited_with(repo)
    assert result == repo


@pytest.mark.asyncio
async def test_update_by_id_updates_repo():
    repo = DatasetRepo(
        id=3,
        namespace="ns",
        repo_name="name",
        repo_description=None,
        private=False,
    )
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    repo_repo = DatasetRepoRepository(session)
    repo_repo.get_by_id = AsyncMock(return_value=repo)

    result = await repo_repo.update_by_id(3, {"repo_description": "updated"})

    assert result == repo
    assert repo.repo_description == "updated"
    session.add.assert_called_once_with(repo)
    session.commit.assert_awaited()
    session.refresh.assert_awaited_with(repo)


@pytest.mark.asyncio
async def test_delete_by_id_returns_false_when_missing():
    session = AsyncMock()
    session.delete = AsyncMock()
    session.commit = AsyncMock()
    repo_repo = DatasetRepoRepository(session)
    repo_repo.get_by_id = AsyncMock(return_value=None)

    result = await repo_repo.delete_by_id(999)

    assert result is False
    session.delete.assert_not_called()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_by_id_deletes_repo():
    repo = DatasetRepo(
        id=4,
        namespace="ns",
        repo_name="name",
        repo_description="test repo",
        private=False,
    )
    session = AsyncMock()
    session.delete = AsyncMock()
    session.commit = AsyncMock()
    repo_repo = DatasetRepoRepository(session)
    repo_repo.get_by_id = AsyncMock(return_value=repo)

    result = await repo_repo.delete_by_id(4)

    assert result is True
    session.delete.assert_awaited_with(repo)
    session.commit.assert_awaited()
