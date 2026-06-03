"""UserService 单元测试"""
from unittest.mock import AsyncMock

import pytest

from app.core.exceptions import AppException
from app.infra.db.models.compass_team import CompassTeam
from app.infra.db.models.user import User, UserRole, UserStatus
from app.repositories.compass_team_repository import CompassTeamRepository
from app.repositories.user_repository import UserRepository
from app.services.user_service import UserService


def _make_user(
    id: int = 1,
    user_name: str = "ray.yang",
    email: str = "ray.yang@shopee.com",
    role: str = "admin",
    status: str = "active",
    team: str = "Others",
    team_id: int | None = None,
) -> User:
    return User(
        id=id,
        user_name=user_name,
        email=email,
        team=team,
        team_id=team_id,
        user_role=role,
        account_status=status,
        last_login_at=0,
        ctime=1000,
        mtime=1000,
    )


# --------------- validate_access ---------------


@pytest.mark.asyncio
async def test_validate_access_passes(monkeypatch):
    monkeypatch.setattr(
        UserRepository,
        "get_active_by_email",
        AsyncMock(return_value=_make_user()),
    )
    svc = UserService(AsyncMock())
    user = await svc.validate_access("ray.yang@shopee.com")
    assert user.email == "ray.yang@shopee.com"


@pytest.mark.asyncio
async def test_validate_access_raises_403(monkeypatch):
    monkeypatch.setattr(
        UserRepository,
        "get_active_by_email",
        AsyncMock(return_value=None),
    )
    svc = UserService(AsyncMock())
    with pytest.raises(AppException) as exc_info:
        await svc.validate_access("unknown@shopee.com")
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_validate_access_lowercases_email(monkeypatch):
    mock = AsyncMock(return_value=_make_user())
    monkeypatch.setattr(UserRepository, "get_active_by_email", mock)
    svc = UserService(AsyncMock())
    await svc.validate_access("  RAY.YANG@SHOPEE.COM  ")
    mock.assert_awaited_with("ray.yang@shopee.com")


# --------------- get_user_role / map_to_dataset_role ---------------


@pytest.mark.asyncio
async def test_get_user_role_returns_role(monkeypatch):
    monkeypatch.setattr(
        UserRepository,
        "get_active_by_email",
        AsyncMock(return_value=_make_user(role="BE")),
    )
    svc = UserService(AsyncMock())
    assert await svc.get_user_role("ray.yang@shopee.com") == "BE"


@pytest.mark.asyncio
async def test_get_user_role_returns_none_for_unknown(monkeypatch):
    monkeypatch.setattr(
        UserRepository,
        "get_active_by_email",
        AsyncMock(return_value=None),
    )
    svc = UserService(AsyncMock())
    assert await svc.get_user_role("x@y.com") is None


def test_map_to_dataset_role():
    svc = UserService(AsyncMock())
    assert svc.map_to_dataset_role("AE") == "algorithm"
    assert svc.map_to_dataset_role("admin") == "full"
    assert svc.map_to_dataset_role("BE") == "full"
    assert svc.map_to_dataset_role("TE") == "full"
    assert svc.map_to_dataset_role(None) == "full"


# --------------- is_algorithm_user ---------------


@pytest.mark.asyncio
async def test_is_algorithm_user_true(monkeypatch):
    monkeypatch.setattr(
        UserRepository,
        "get_active_by_email",
        AsyncMock(return_value=_make_user(role="AE")),
    )
    svc = UserService(AsyncMock())
    assert await svc.is_algorithm_user("ae@shopee.com") is True


@pytest.mark.asyncio
async def test_is_algorithm_user_false(monkeypatch):
    monkeypatch.setattr(
        UserRepository,
        "get_active_by_email",
        AsyncMock(return_value=_make_user(role="admin")),
    )
    svc = UserService(AsyncMock())
    assert await svc.is_algorithm_user("admin@shopee.com") is False


# --------------- create_user ---------------


@pytest.mark.asyncio
async def test_create_user_success(monkeypatch):
    monkeypatch.setattr(UserRepository, "email_exists", AsyncMock(return_value=False))
    monkeypatch.setattr(UserRepository, "get_by_user_name", AsyncMock(return_value=None))
    monkeypatch.setattr(
        UserRepository,
        "create",
        AsyncMock(return_value=_make_user()),
    )
    svc = UserService(AsyncMock())
    item = await svc.create_user("ray.yang", "ray.yang@shopee.com", "admin")
    assert item.user_name == "ray.yang"


@pytest.mark.asyncio
async def test_create_user_with_team_id_uses_team_table(monkeypatch):
    team = CompassTeam(id=7, team_name="SFT", display_name="SFT", team_status="active")
    create_mock = AsyncMock(return_value=_make_user(team="SFT", team_id=7))
    monkeypatch.setattr(UserRepository, "email_exists", AsyncMock(return_value=False))
    monkeypatch.setattr(UserRepository, "get_by_user_name", AsyncMock(return_value=None))
    monkeypatch.setattr(UserRepository, "create", create_mock)
    monkeypatch.setattr(CompassTeamRepository, "get_by_id", AsyncMock(return_value=team))

    svc = UserService(AsyncMock())
    item = await svc.create_user(
        "ray.yang",
        "ray.yang@shopee.com",
        "admin",
        team="Ignored",
        team_id=7,
    )

    assert item.team == "SFT"
    assert item.team_id == 7
    assert create_mock.await_args.kwargs["team"] == "SFT"
    assert create_mock.await_args.kwargs["team_id"] == 7


@pytest.mark.asyncio
async def test_create_user_duplicate_email(monkeypatch):
    monkeypatch.setattr(UserRepository, "email_exists", AsyncMock(return_value=True))
    svc = UserService(AsyncMock())
    with pytest.raises(AppException) as exc_info:
        await svc.create_user("ray.yang", "ray.yang@shopee.com", "admin")
    assert exc_info.value.status_code == 409


@pytest.mark.asyncio
async def test_create_user_invalid_role(monkeypatch):
    svc = UserService(AsyncMock())
    with pytest.raises(AppException) as exc_info:
        await svc.create_user("ray.yang", "ray.yang@shopee.com", "superadmin")
    assert exc_info.value.status_code == 400


# --------------- update_user ---------------


@pytest.mark.asyncio
async def test_update_user_role(monkeypatch):
    updated = _make_user(role="BE")
    monkeypatch.setattr(UserRepository, "get_by_id", AsyncMock(return_value=_make_user()))
    monkeypatch.setattr(UserRepository, "update_role", AsyncMock(return_value=True))
    monkeypatch.setattr(UserRepository, "get_by_id", AsyncMock(return_value=updated))
    svc = UserService(AsyncMock())
    item = await svc.update_user(1, role="BE")
    assert item.role == "BE"


@pytest.mark.asyncio
async def test_update_user_with_team_id_updates_team_name(monkeypatch):
    team = CompassTeam(id=3, team_name="RL", display_name="RL", team_status="active")
    update_mock = AsyncMock(return_value=True)
    monkeypatch.setattr(
        UserRepository,
        "get_by_id",
        AsyncMock(side_effect=[_make_user(), _make_user(team="RL", team_id=3)]),
    )
    monkeypatch.setattr(UserRepository, "update_profile_fields", update_mock)
    monkeypatch.setattr(CompassTeamRepository, "get_by_id", AsyncMock(return_value=team))

    svc = UserService(AsyncMock())
    item = await svc.update_user(1, team_id=3)

    assert item.team == "RL"
    assert item.team_id == 3
    assert update_mock.await_args.kwargs["team"] == "RL"
    assert update_mock.await_args.kwargs["team_id"] == 3


@pytest.mark.asyncio
async def test_update_user_with_inactive_team_raises_400(monkeypatch):
    team = CompassTeam(id=3, team_name="RL", display_name="RL", team_status="inactive")
    monkeypatch.setattr(UserRepository, "get_by_id", AsyncMock(return_value=_make_user()))
    monkeypatch.setattr(CompassTeamRepository, "get_by_id", AsyncMock(return_value=team))

    svc = UserService(AsyncMock())
    with pytest.raises(AppException) as exc_info:
        await svc.update_user(1, team_id=3)

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_update_user_not_found(monkeypatch):
    monkeypatch.setattr(UserRepository, "get_by_id", AsyncMock(return_value=None))
    svc = UserService(AsyncMock())
    with pytest.raises(AppException) as exc_info:
        await svc.update_user(999, role="admin")
    assert exc_info.value.status_code == 404
