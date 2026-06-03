"""AuthRepository 单元测试"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.infra.db.models.auth import Auth, AuthStatus
from app.repositories.auth import AuthRepository
from tests.conftest import FakeResult


def _make_auth(
    id: int = 1,
    requestor: str = "user@example.com",
    api_key: str = "test-api-key",
    status_flag: str = "1",
    name: str | None = "my token",
    ctime: int = 1000,
    mtime: int = 1000,
    last_used_at: int | None = None,
) -> Auth:
    return Auth(
        id=id,
        requestor=requestor,
        updater=requestor,
        name=name or "",
        status_flag=status_flag,
        api_key=api_key,
        ctime=ctime,
        mtime=mtime,
        last_used_at=0 if last_used_at is None else last_used_at,
    )


@pytest.mark.asyncio
async def test_get_by_api_key_returns_auth_when_enabled():
    auth = _make_auth(api_key="ak-123", status_flag="1")
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([auth]))
    repo = AuthRepository(session)

    result = await repo.get_by_api_key("ak-123")

    assert result == auth


@pytest.mark.asyncio
async def test_get_by_api_key_returns_none_when_not_found():
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([]))
    repo = AuthRepository(session)

    result = await repo.get_by_api_key("unknown-key")

    assert result is None


@pytest.mark.asyncio
async def test_list_by_requestor_returns_items():
    a1 = _make_auth(id=1, requestor="u@x.com")
    a2 = _make_auth(id=2, requestor="u@x.com")
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([a1, a2]))
    repo = AuthRepository(session)

    result = await repo.list_by_requestor("u@x.com")

    assert result == [a1, a2]


@pytest.mark.asyncio
async def test_list_by_requestor_returns_empty():
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([]))
    repo = AuthRepository(session)

    result = await repo.list_by_requestor("nobody@x.com")

    assert result == []


@pytest.mark.asyncio
async def test_create_persists_auth(monkeypatch):
    monkeypatch.setattr(
        "app.repositories.auth._generate_api_key",
        lambda: "generated-key-xyz",
    )
    fixed_time = 1234567890
    monkeypatch.setattr("app.repositories.auth.time.time", lambda: fixed_time)

    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock(side_effect=lambda row: setattr(row, "id", 1))
    repo = AuthRepository(session)

    result = await repo.create(requestor="creator@x.com", name="CI token")

    session.add.assert_called_once()
    added = session.add.call_args[0][0]
    assert added.requestor == "creator@x.com"
    assert added.updater == "creator@x.com"
    assert added.name == "CI token"
    assert added.status_flag == str(AuthStatus.ENABLED)
    assert added.api_key == "generated-key-xyz"
    assert added.ctime == fixed_time
    assert added.mtime == fixed_time
    session.flush.assert_awaited_once()
    session.refresh.assert_awaited_once()
    assert result.id == 1
    assert result.api_key == "generated-key-xyz"


@pytest.mark.asyncio
async def test_create_without_name(monkeypatch):
    monkeypatch.setattr(
        "app.repositories.auth._generate_api_key",
        lambda: "key-no-name",
    )
    monkeypatch.setattr("app.repositories.auth.time.time", lambda: 999)

    session = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock(side_effect=lambda row: setattr(row, "id", 2))
    repo = AuthRepository(session)

    result = await repo.create(requestor="u@x.com", name=None)

    added = session.add.call_args[0][0]
    assert added.name == ""
    assert result.id == 2


@pytest.mark.asyncio
async def test_update_status_to_disabled_returns_true_when_updated():
    session = AsyncMock()
    mock_result = MagicMock()
    mock_result.rowcount = 1
    session.execute = AsyncMock(return_value=mock_result)
    repo = AuthRepository(session)

    result = await repo.update_status_to_disabled(10)

    assert result is True
    session.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_status_to_disabled_returns_false_when_no_row():
    session = AsyncMock()
    mock_result = MagicMock()
    mock_result.rowcount = 0
    session.execute = AsyncMock(return_value=mock_result)
    repo = AuthRepository(session)

    result = await repo.update_status_to_disabled(999)

    assert result is False


@pytest.mark.asyncio
async def test_get_by_id_returns_auth():
    auth = _make_auth(id=5)
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([auth]))
    repo = AuthRepository(session)

    result = await repo.get_by_id(5)

    assert result == auth


@pytest.mark.asyncio
async def test_get_by_id_returns_none():
    session = AsyncMock()
    session.execute = AsyncMock(return_value=FakeResult([]))
    repo = AuthRepository(session)

    result = await repo.get_by_id(999)

    assert result is None


@pytest.mark.asyncio
async def test_update_last_used_at_calls_execute():
    session = AsyncMock()
    session.execute = AsyncMock()
    repo = AuthRepository(session)

    await repo.update_last_used_at(3)

    session.execute.assert_awaited_once()
