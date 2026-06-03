"""AuthService 单元测试"""
from unittest.mock import AsyncMock

import pytest

from app.core.exceptions import AppException
from app.infra.db.models.auth import Auth
from app.infra.db.models.user import User, UserStatus
from app.repositories.auth import AuthRepository
from app.repositories.user_repository import UserRepository
from app.services.auth_service import AuthService


def _make_active_user(email: str = "user@x.com", role: str = "admin") -> User:
    return User(
        id=1,
        user_name=email.split("@")[0],
        email=email,
        user_role=role,
        account_status=UserStatus.ACTIVE.value,
        last_login_at=0,
        ctime=1000,
        mtime=1000,
    )


# --------------- validate_whitelist ---------------


@pytest.mark.asyncio
async def test_validate_whitelist_passes_when_user_exists(monkeypatch):
    """用户在 compass_admin_user 表中且状态 active 时通过"""
    monkeypatch.setattr(
        UserRepository,
        "get_active_by_email",
        AsyncMock(return_value=_make_active_user()),
    )
    service = AuthService(AsyncMock())
    await service.validate_whitelist("user@x.com")


@pytest.mark.asyncio
async def test_validate_whitelist_passes_case_insensitive(monkeypatch):
    """邮箱会被 lower 后查询"""
    mock = AsyncMock(return_value=_make_active_user())
    monkeypatch.setattr(UserRepository, "get_active_by_email", mock)
    service = AuthService(AsyncMock())
    await service.validate_whitelist("USER@X.COM")
    mock.assert_awaited_with("user@x.com")


@pytest.mark.asyncio
async def test_validate_whitelist_strips_requestor(monkeypatch):
    """requestor 首尾空格会被 strip"""
    mock = AsyncMock(return_value=_make_active_user())
    monkeypatch.setattr(UserRepository, "get_active_by_email", mock)
    service = AuthService(AsyncMock())
    await service.validate_whitelist("  user@x.com  ")
    mock.assert_awaited_with("user@x.com")


@pytest.mark.asyncio
async def test_validate_whitelist_raises_403_when_user_not_found(monkeypatch):
    """用户不在表中时抛出 AppException 403"""
    monkeypatch.setattr(
        UserRepository,
        "get_active_by_email",
        AsyncMock(return_value=None),
    )
    service = AuthService(AsyncMock())
    with pytest.raises(AppException) as exc_info:
        await service.validate_whitelist("other@x.com")
    assert exc_info.value.status_code == 403
    assert "User not in whitelist" in exc_info.value.message


# --------------- list_tokens / create_token / delete_token ---------------


def _make_auth_row(
    id: int = 1,
    requestor: str = "user@example.com",
    api_key: str = "ak-123",
    name: str | None = "my token",
    ctime: int = 1000,
    mtime: int = 1001,
    last_used_at: int | None = 2000,
) -> Auth:
    return Auth(
        id=id,
        requestor=requestor,
        updater=requestor,
        name=name or "",
        status_flag="1",
        api_key=api_key,
        ctime=ctime,
        mtime=mtime,
        last_used_at=0 if last_used_at is None else last_used_at,
    )


@pytest.mark.asyncio
async def test_list_tokens_returns_items(monkeypatch):
    session = AsyncMock()
    row1 = _make_auth_row(id=1, requestor="u@x.com")
    row2 = _make_auth_row(id=2, requestor="u@x.com", name="second")
    monkeypatch.setattr(
        AuthRepository,
        "list_by_requestor",
        AsyncMock(return_value=[row1, row2]),
    )
    service = AuthService(session)

    result = await service.list_tokens("u@x.com")

    assert len(result) == 2
    assert result[0].id == 1
    assert result[0].requestor == "u@x.com"
    assert result[0].api_key == "ak-123"
    assert result[0].name == "my token"
    assert result[0].ctime == 1000
    assert result[0].mtime == 1001
    assert result[0].last_used_at == 2000
    assert result[1].id == 2
    assert result[1].name == "second"


@pytest.mark.asyncio
async def test_list_tokens_returns_empty(monkeypatch):
    session = AsyncMock()
    monkeypatch.setattr(
        AuthRepository,
        "list_by_requestor",
        AsyncMock(return_value=[]),
    )
    service = AuthService(session)

    result = await service.list_tokens("nobody@x.com")

    assert result == []


@pytest.mark.asyncio
async def test_create_token_returns_response(monkeypatch):
    session = AsyncMock()
    created = _make_auth_row(id=10, requestor="c@x.com", api_key="new-key", name="CI")
    monkeypatch.setattr(
        AuthRepository,
        "create",
        AsyncMock(return_value=created),
    )
    service = AuthService(session)

    result = await service.create_token(requestor="c@x.com", name="CI")

    assert result.id == 10
    assert result.requestor == "c@x.com"
    assert result.name == "CI"
    assert result.api_key == "new-key"
    assert result.status_flag == "1"
    assert result.ctime == 1000


@pytest.mark.asyncio
async def test_create_token_without_name(monkeypatch):
    session = AsyncMock()
    created = _make_auth_row(id=1, name=None)
    monkeypatch.setattr(AuthRepository, "create", AsyncMock(return_value=created))
    service = AuthService(session)

    result = await service.create_token(requestor="u@x.com", name=None)

    assert result.name is None


@pytest.mark.asyncio
async def test_delete_token_success(monkeypatch):
    session = AsyncMock()
    auth = _make_auth_row(id=5, requestor="owner@x.com")
    monkeypatch.setattr(AuthRepository, "get_by_id", AsyncMock(return_value=auth))
    monkeypatch.setattr(
        AuthRepository,
        "update_status_to_disabled",
        AsyncMock(return_value=True),
    )
    service = AuthService(session)

    await service.delete_token(5, "owner@x.com")

    AuthRepository.get_by_id.assert_awaited_once_with(5)
    AuthRepository.update_status_to_disabled.assert_awaited_once_with(5)


@pytest.mark.asyncio
async def test_delete_token_raises_404_when_not_found(monkeypatch):
    session = AsyncMock()
    monkeypatch.setattr(AuthRepository, "get_by_id", AsyncMock(return_value=None))
    service = AuthService(session)

    with pytest.raises(AppException) as exc_info:
        await service.delete_token(999, "any@x.com")

    assert exc_info.value.status_code == 404
    assert "Token not found" in exc_info.value.message


@pytest.mark.asyncio
async def test_delete_token_raises_403_when_not_owner(monkeypatch):
    session = AsyncMock()
    auth = _make_auth_row(id=5, requestor="owner@x.com")
    monkeypatch.setattr(AuthRepository, "get_by_id", AsyncMock(return_value=auth))
    update_mock = AsyncMock(return_value=True)
    monkeypatch.setattr(AuthRepository, "update_status_to_disabled", update_mock)
    service = AuthService(session)

    with pytest.raises(AppException) as exc_info:
        await service.delete_token(5, "other@x.com")

    assert exc_info.value.status_code == 403
    assert "Not allowed" in exc_info.value.message
    update_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_token_raises_404_when_update_returns_false(monkeypatch):
    session = AsyncMock()
    auth = _make_auth_row(id=5, requestor="owner@x.com")
    monkeypatch.setattr(AuthRepository, "get_by_id", AsyncMock(return_value=auth))
    monkeypatch.setattr(
        AuthRepository,
        "update_status_to_disabled",
        AsyncMock(return_value=False),
    )
    service = AuthService(session)

    with pytest.raises(AppException) as exc_info:
        await service.delete_token(5, "owner@x.com")

    assert exc_info.value.status_code == 404
    assert "Token not found" in exc_info.value.message
