from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.dataset.dataset_portal_service import DatasetPortalService


@pytest.mark.asyncio
async def test_list_datasets_excludes_repo_without_published_latest_version():
    session = AsyncMock()
    count_result = SimpleNamespace(scalar_one=lambda: 0)
    repos_result = SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))
    session.execute = AsyncMock(side_effect=[count_result, repos_result])

    service = DatasetPortalService(session)
    data = await service.list_datasets()

    assert data.total == 0
    assert data.items == []

    count_query = session.execute.await_args_list[0].args[0]
    count_sql = str(count_query.compile(compile_kwargs={"literal_binds": True}))
    assert "dataset_repos.latest_version_id > 0" in count_sql
    assert "dataset_repos.latest_version_seq != ''" in count_sql

    list_query = session.execute.await_args_list[1].args[0]
    list_sql = str(list_query.compile(compile_kwargs={"literal_binds": True}))
    assert "dataset_repos.latest_version_id > 0" in list_sql
    assert "dataset_repos.latest_version_seq != ''" in list_sql


@pytest.mark.asyncio
async def test_list_authors_excludes_repo_without_published_latest_version():
    session = AsyncMock()
    result = SimpleNamespace(all=lambda: [("alice@example.com",)])
    session.execute = AsyncMock(return_value=result)

    service = DatasetPortalService(session)
    authors = await service.list_authors()

    assert authors == ["alice@example.com"]

    stmt = session.execute.await_args.args[0]
    sql = str(stmt.compile(compile_kwargs={"literal_binds": True}))
    assert "dataset_repos.latest_version_id > 0" in sql
    assert "dataset_repos.latest_version_seq != ''" in sql
