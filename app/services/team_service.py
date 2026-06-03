"""Team and quota business logic."""
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppException
from app.infra.db.models.compass_ais_project import CompassAisProject
from app.infra.db.models.compass_team import CompassTeam, CompassTeamQuota
from app.repositories.compass_ais_project_repository import CompassAisProjectRepository
from app.repositories.compass_team_repository import (
    CompassTeamQuotaRepository,
    CompassTeamRepository,
    TeamQuotaDetailRow,
)
from app.schemas.team import TeamItem, TeamQuotaItem
from app.services.user_service import UserService

_VALID_TEAM_STATUSES = {"active", "inactive"}
_VALID_QUOTA_TYPES = {"dedicated", "shared"}


def _clean_str(value: Optional[str], default: str = "") -> str:
    if value is None:
        return default
    return value.strip()


def _validate_choice(field_name: str, value: str, valid_values: set[str]) -> None:
    if value not in valid_values:
        raise AppException(
            f"Invalid {field_name}: {value}. Valid values: {sorted(valid_values)}",
            status_code=400,
        )


def _validate_non_negative(field_name: str, value: int) -> None:
    if value < 0:
        raise AppException(f"{field_name} must be non-negative", status_code=400)


def _to_team_item(team: CompassTeam) -> TeamItem:
    return TeamItem(
        id=team.id,
        team_name=team.team_name,
        display_name=team.display_name,
        description=team.description,
        team_status=team.team_status,
        created_at=team.created_at,
        updated_at=team.updated_at,
    )


def _to_quota_item(
    quota: CompassTeamQuota,
    team: Optional[CompassTeam] = None,
    project: Optional[CompassAisProject] = None,
) -> TeamQuotaItem:
    return TeamQuotaItem(
        id=quota.id,
        team_id=quota.team_id,
        team_name=team.team_name if team else None,
        team_display_name=team.display_name if team else None,
        team_status=team.team_status if team else None,
        ais_project_id=quota.ais_project_id,
        ais_project_name=project.name if project else None,
        quota_type=quota.quota_type,
        gpu_quota=quota.gpu_quota,
        fs_quota_tb=quota.fs_quota_tb,
        description=quota.description,
        created_at=quota.created_at,
        updated_at=quota.updated_at,
    )


class TeamService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self._team_repo = CompassTeamRepository(session)
        self._quota_repo = CompassTeamQuotaRepository(session)
        self._ais_project_repo = CompassAisProjectRepository(session)
        self._user_svc = UserService(session)

    async def require_admin_or_be(self, email: str) -> None:
        await self._user_svc.require_admin_or_be(email)

    def _normalise_page(self, page: int, page_size: int) -> tuple[int, int]:
        return max(1, page), min(max(1, page_size), 200)

    async def list_teams(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
        search: Optional[str] = None,
    ) -> tuple[list[TeamItem], int, int, int]:
        page, page_size = self._normalise_page(page, page_size)
        status = _clean_str(status) or None
        if status is not None:
            _validate_choice("team_status", status, _VALID_TEAM_STATUSES)
        search = _clean_str(search) or None
        teams, total = await self._team_repo.list_all(
            page=page,
            page_size=page_size,
            status=status,
            search=search,
        )
        return [_to_team_item(t) for t in teams], total, page, page_size

    async def get_team(self, team_id: int) -> TeamItem:
        team = await self._team_repo.get_by_id(team_id)
        if team is None:
            raise AppException("Team not found", status_code=404)
        return _to_team_item(team)

    async def create_team(
        self,
        *,
        team_name: str,
        display_name: str = "",
        description: str = "",
        team_status: str = "active",
    ) -> TeamItem:
        team_name = _clean_str(team_name)
        if not team_name:
            raise AppException("team_name is required", status_code=400)
        team_status = _clean_str(team_status, "active") or "active"
        _validate_choice("team_status", team_status, _VALID_TEAM_STATUSES)

        existing = await self._team_repo.get_by_name(team_name)
        if existing:
            raise AppException(f"Team already exists: {team_name}", status_code=409)

        team = await self._team_repo.create(
            team_name=team_name,
            display_name=_clean_str(display_name),
            description=_clean_str(description),
            team_status=team_status,
        )
        return _to_team_item(team)

    async def update_team(
        self,
        team_id: int,
        *,
        team_name: Optional[str] = None,
        display_name: Optional[str] = None,
        description: Optional[str] = None,
        team_status: Optional[str] = None,
    ) -> TeamItem:
        team = await self._team_repo.get_by_id(team_id)
        if team is None:
            raise AppException("Team not found", status_code=404)

        update_data = {}
        if team_name is not None:
            cleaned_name = _clean_str(team_name)
            if not cleaned_name:
                raise AppException("team_name is required", status_code=400)
            duplicate = await self._team_repo.get_by_name(cleaned_name)
            if duplicate and duplicate.id != team.id:
                raise AppException(f"Team already exists: {cleaned_name}", status_code=409)
            update_data["team_name"] = cleaned_name
        if display_name is not None:
            update_data["display_name"] = _clean_str(display_name)
        if description is not None:
            update_data["description"] = _clean_str(description)
        if team_status is not None:
            cleaned_status = _clean_str(team_status)
            _validate_choice("team_status", cleaned_status, _VALID_TEAM_STATUSES)
            update_data["team_status"] = cleaned_status

        if not update_data:
            return _to_team_item(team)
        updated = await self._team_repo.update(team, **update_data)
        return _to_team_item(updated)

    async def delete_team(self, team_id: int) -> None:
        team = await self._team_repo.get_by_id(team_id)
        if team is None:
            raise AppException("Team not found", status_code=404)
        await self._team_repo.delete(team)

    async def _require_team(self, team_id: int) -> CompassTeam:
        team = await self._team_repo.get_by_id(team_id)
        if team is None:
            raise AppException("Team not found", status_code=400)
        return team

    async def _require_ais_project(self, ais_project_id: int) -> CompassAisProject:
        project = await self._ais_project_repo.get_by_ais_project_id(ais_project_id)
        if project is None:
            raise AppException("AIS project not found", status_code=400)
        return project

    def _row_to_quota_item(self, row: TeamQuotaDetailRow) -> TeamQuotaItem:
        quota, team, project = row
        return _to_quota_item(quota, team, project)

    async def list_quotas(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        team_id: Optional[int] = None,
        ais_project_id: Optional[int] = None,
        quota_type: Optional[str] = None,
        team_status: Optional[str] = None,
    ) -> tuple[list[TeamQuotaItem], int, int, int]:
        page, page_size = self._normalise_page(page, page_size)
        quota_type = _clean_str(quota_type) or None
        if quota_type is not None:
            _validate_choice("quota_type", quota_type, _VALID_QUOTA_TYPES)
        team_status = _clean_str(team_status) or None
        if team_status is not None:
            _validate_choice("team_status", team_status, _VALID_TEAM_STATUSES)

        rows, total = await self._quota_repo.list_details(
            page=page,
            page_size=page_size,
            team_id=team_id,
            ais_project_id=ais_project_id,
            quota_type=quota_type,
            team_status=team_status,
        )
        return [self._row_to_quota_item(row) for row in rows], total, page, page_size

    async def get_quota(self, quota_id: int) -> TeamQuotaItem:
        row = await self._quota_repo.get_detail_by_id(quota_id)
        if row is None:
            raise AppException("Team quota not found", status_code=404)
        return self._row_to_quota_item(row)

    async def create_quota(
        self,
        *,
        team_id: int,
        ais_project_id: int,
        quota_type: str = "dedicated",
        gpu_quota: int = 0,
        fs_quota_tb: int = 0,
        description: str = "",
    ) -> TeamQuotaItem:
        await self._require_team(team_id)
        await self._require_ais_project(ais_project_id)
        quota_type = _clean_str(quota_type, "dedicated") or "dedicated"
        _validate_choice("quota_type", quota_type, _VALID_QUOTA_TYPES)
        _validate_non_negative("gpu_quota", gpu_quota)
        _validate_non_negative("fs_quota_tb", fs_quota_tb)

        existing = await self._quota_repo.get_by_team_project(
            team_id=team_id,
            ais_project_id=ais_project_id,
        )
        if existing:
            raise AppException(
                f"Team quota already exists: team_id={team_id}, ais_project_id={ais_project_id}",
                status_code=409,
            )

        quota = await self._quota_repo.create(
            team_id=team_id,
            ais_project_id=ais_project_id,
            quota_type=quota_type,
            gpu_quota=gpu_quota,
            fs_quota_tb=fs_quota_tb,
            description=_clean_str(description),
        )
        row = await self._quota_repo.get_detail_by_id(quota.id)
        return self._row_to_quota_item(row) if row else _to_quota_item(quota)

    async def update_quota(
        self,
        quota_id: int,
        *,
        team_id: Optional[int] = None,
        ais_project_id: Optional[int] = None,
        quota_type: Optional[str] = None,
        gpu_quota: Optional[int] = None,
        fs_quota_tb: Optional[int] = None,
        description: Optional[str] = None,
    ) -> TeamQuotaItem:
        quota = await self._quota_repo.get_by_id(quota_id)
        if quota is None:
            raise AppException("Team quota not found", status_code=404)

        update_data = {}
        next_team_id = team_id if team_id is not None else quota.team_id
        next_ais_project_id = (
            ais_project_id if ais_project_id is not None else quota.ais_project_id
        )

        if team_id is not None:
            await self._require_team(team_id)
            update_data["team_id"] = team_id
        if ais_project_id is not None:
            await self._require_ais_project(ais_project_id)
            update_data["ais_project_id"] = ais_project_id
        if (next_team_id, next_ais_project_id) != (quota.team_id, quota.ais_project_id):
            duplicate = await self._quota_repo.get_by_team_project(
                team_id=next_team_id,
                ais_project_id=next_ais_project_id,
            )
            if duplicate and duplicate.id != quota.id:
                raise AppException(
                    (
                        "Team quota already exists: "
                        f"team_id={next_team_id}, ais_project_id={next_ais_project_id}"
                    ),
                    status_code=409,
                )

        if quota_type is not None:
            cleaned_type = _clean_str(quota_type)
            _validate_choice("quota_type", cleaned_type, _VALID_QUOTA_TYPES)
            update_data["quota_type"] = cleaned_type
        if gpu_quota is not None:
            _validate_non_negative("gpu_quota", gpu_quota)
            update_data["gpu_quota"] = gpu_quota
        if fs_quota_tb is not None:
            _validate_non_negative("fs_quota_tb", fs_quota_tb)
            update_data["fs_quota_tb"] = fs_quota_tb
        if description is not None:
            update_data["description"] = _clean_str(description)

        if update_data:
            await self._quota_repo.update(quota, **update_data)

        row = await self._quota_repo.get_detail_by_id(quota.id)
        return self._row_to_quota_item(row) if row else _to_quota_item(quota)

    async def delete_quota(self, quota_id: int) -> None:
        quota = await self._quota_repo.get_by_id(quota_id)
        if quota is None:
            raise AppException("Team quota not found", status_code=404)
        await self._quota_repo.delete(quota)
