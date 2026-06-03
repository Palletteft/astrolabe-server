"""Repositories for compass_admin_teams and compass_admin_team_quotas."""
from typing import Optional, Sequence, Tuple

from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.compass_ais_project import CompassAisProject
from app.infra.db.models.compass_team import CompassTeam, CompassTeamQuota

TeamQuotaDetailRow = Tuple[CompassTeamQuota, Optional[CompassTeam], Optional[CompassAisProject]]
_ACTIVE_AIS_PROJECT_JOIN = and_(
    CompassAisProject.ais_project_id == CompassTeamQuota.ais_project_id,
    CompassAisProject.is_deleted.is_(False),
)


class CompassTeamRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, team_id: int) -> Optional[CompassTeam]:
        result = await self.session.execute(
            select(CompassTeam).where(CompassTeam.id == team_id)
        )
        return result.scalar_one_or_none()

    async def get_by_name(self, team_name: str) -> Optional[CompassTeam]:
        result = await self.session.execute(
            select(CompassTeam).where(CompassTeam.team_name == team_name)
        )
        return result.scalar_one_or_none()

    async def list_all(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
        search: Optional[str] = None,
    ) -> tuple[Sequence[CompassTeam], int]:
        stmt = select(CompassTeam)
        count_stmt = select(func.count()).select_from(CompassTeam)

        filters = []
        if status:
            filters.append(CompassTeam.team_status == status)
        if search:
            like_pattern = f"%{search}%"
            filters.append(
                or_(
                    CompassTeam.team_name.like(like_pattern),
                    CompassTeam.display_name.like(like_pattern),
                    CompassTeam.description.like(like_pattern),
                )
            )
        for condition in filters:
            stmt = stmt.where(condition)
            count_stmt = count_stmt.where(condition)

        total_result = await self.session.execute(count_stmt)
        total = int(total_result.scalar_one())

        offset = (page - 1) * page_size
        stmt = stmt.order_by(CompassTeam.id.asc()).limit(page_size).offset(offset)
        result = await self.session.execute(stmt)
        return result.scalars().all(), total

    async def create(
        self,
        *,
        team_name: str,
        display_name: str = "",
        description: str = "",
        team_status: str = "active",
    ) -> CompassTeam:
        team = CompassTeam(
            team_name=team_name,
            display_name=display_name,
            description=description,
            team_status=team_status,
        )
        self.session.add(team)
        await self.session.flush()
        await self.session.refresh(team)
        return team

    async def update(self, team: CompassTeam, **kwargs) -> CompassTeam:
        for key, value in kwargs.items():
            if value is not None and hasattr(team, key):
                setattr(team, key, value)
        await self.session.flush()
        await self.session.refresh(team)
        return team

    async def delete(self, team: CompassTeam) -> None:
        team.team_status = "inactive"
        await self.session.flush()


class CompassTeamQuotaRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    def _apply_filters(
        self,
        stmt,
        *,
        team_id: Optional[int] = None,
        ais_project_id: Optional[int] = None,
        quota_type: Optional[str] = None,
        team_status: Optional[str] = None,
    ):
        if team_id is not None:
            stmt = stmt.where(CompassTeamQuota.team_id == team_id)
        if ais_project_id is not None:
            stmt = stmt.where(CompassTeamQuota.ais_project_id == ais_project_id)
        if quota_type:
            stmt = stmt.where(CompassTeamQuota.quota_type == quota_type)
        if team_status:
            stmt = stmt.where(CompassTeam.team_status == team_status)
        return stmt

    async def get_by_id(self, quota_id: int) -> Optional[CompassTeamQuota]:
        result = await self.session.execute(
            select(CompassTeamQuota).where(CompassTeamQuota.id == quota_id)
        )
        return result.scalar_one_or_none()

    async def get_by_team_project(
        self,
        *,
        team_id: int,
        ais_project_id: int,
    ) -> Optional[CompassTeamQuota]:
        result = await self.session.execute(
            select(CompassTeamQuota).where(
                CompassTeamQuota.team_id == team_id,
                CompassTeamQuota.ais_project_id == ais_project_id,
            )
        )
        return result.scalar_one_or_none()

    async def get_detail_by_id(self, quota_id: int) -> Optional[TeamQuotaDetailRow]:
        stmt = (
            select(CompassTeamQuota, CompassTeam, CompassAisProject)
            .outerjoin(CompassTeam, CompassTeam.id == CompassTeamQuota.team_id)
            .outerjoin(CompassAisProject, _ACTIVE_AIS_PROJECT_JOIN)
            .where(CompassTeamQuota.id == quota_id)
        )
        result = await self.session.execute(stmt)
        rows = result.all()
        return rows[0] if rows else None

    async def list_details(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        team_id: Optional[int] = None,
        ais_project_id: Optional[int] = None,
        quota_type: Optional[str] = None,
        team_status: Optional[str] = None,
    ) -> tuple[Sequence[TeamQuotaDetailRow], int]:
        base_join = (
            select(CompassTeamQuota, CompassTeam, CompassAisProject)
            .outerjoin(CompassTeam, CompassTeam.id == CompassTeamQuota.team_id)
            .outerjoin(CompassAisProject, _ACTIVE_AIS_PROJECT_JOIN)
        )
        count_stmt = (
            select(func.count())
            .select_from(CompassTeamQuota)
            .outerjoin(CompassTeam, CompassTeam.id == CompassTeamQuota.team_id)
        )

        stmt = self._apply_filters(
            base_join,
            team_id=team_id,
            ais_project_id=ais_project_id,
            quota_type=quota_type,
            team_status=team_status,
        )
        count_stmt = self._apply_filters(
            count_stmt,
            team_id=team_id,
            ais_project_id=ais_project_id,
            quota_type=quota_type,
            team_status=team_status,
        )

        total_result = await self.session.execute(count_stmt)
        total = int(total_result.scalar_one())

        offset = (page - 1) * page_size
        stmt = stmt.order_by(CompassTeamQuota.id.asc()).limit(page_size).offset(offset)
        result = await self.session.execute(stmt)
        return result.all(), total

    async def create(
        self,
        *,
        team_id: int,
        ais_project_id: int,
        quota_type: str = "dedicated",
        gpu_quota: int = 0,
        fs_quota_tb: int = 0,
        description: str = "",
    ) -> CompassTeamQuota:
        quota = CompassTeamQuota(
            team_id=team_id,
            ais_project_id=ais_project_id,
            quota_type=quota_type,
            gpu_quota=gpu_quota,
            fs_quota_tb=fs_quota_tb,
            description=description,
        )
        self.session.add(quota)
        await self.session.flush()
        await self.session.refresh(quota)
        return quota

    async def update(self, quota: CompassTeamQuota, **kwargs) -> CompassTeamQuota:
        for key, value in kwargs.items():
            if value is not None and hasattr(quota, key):
                setattr(quota, key, value)
        await self.session.flush()
        await self.session.refresh(quota)
        return quota

    async def delete(self, quota: CompassTeamQuota) -> None:
        await self.session.delete(quota)
        await self.session.flush()
