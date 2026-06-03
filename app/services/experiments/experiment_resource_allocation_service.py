"""GPU quota allocation helpers for queued experiment runs."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.compass_team import CompassTeam, CompassTeamQuota
from app.infra.db.models.experiment_run import ExperimentRun
from app.services.current_resource import extract_gpu_metric, get_statistics_current

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QuotaLimit:
    """A configured quota limit row, not current usage."""

    quota_id: int
    quota_type: str
    team_id: int
    team_name: str
    gpu_quota: int


@dataclass(frozen=True)
class DynamicSharedQuota:
    """Shared pool capacity derived from AIS current quota and Compass allocations."""

    # Dynamic shared pool quota: AIS project total quota minus configured dedicated quotas.
    total_quota: int
    # GPUs allocated from the shared pool by Compass Admin-managed active runs.
    compass_shared_used: int
    # GPUs occupied in AIS but not tracked by Compass Admin shared allocations.
    ais_direct_used: int
    # Shared GPUs still available for new queued runs after Compass and AIS direct usage.
    available: int
    # Total GPU quota reported by AIS for the project.
    ais_total_quota: int
    # Current occupied GPUs reported by AIS: max(request, usage).
    ais_occupied: int
    # Sum of configured dedicated GPU quotas for all teams in this AIS project.
    dedicated_quota_total: int
    # GPUs allocated from dedicated pools by Compass Admin-managed active runs.
    dedicated_used: int
    # Data source marker, e.g. "ais_current" or "ais_unavailable".
    source: str


class ExperimentResourceAllocationService:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_active_teams(self) -> list[CompassTeam]:
        result = await self.session.execute(
            select(CompassTeam)
            .where(CompassTeam.team_status == "active")
            .order_by(CompassTeam.id.asc())
        )
        return list(result.scalars().all())

    # todo 改成两次查询更好，不要用join，并且加一下注释
    async def load_quota_limits(self, ais_project_id: str) -> tuple[dict[int, QuotaLimit], Optional[QuotaLimit]]:
        project_id = int(ais_project_id)
        stmt = (
            select(CompassTeamQuota, CompassTeam)
            .outerjoin(CompassTeam, CompassTeam.id == CompassTeamQuota.team_id)
            .where(CompassTeamQuota.ais_project_id == project_id)
            .order_by(CompassTeamQuota.id.asc())
        )
        result = await self.session.execute(stmt)
        dedicated_quota_by_team: dict[int, QuotaLimit] = {}
        shared_quota: Optional[QuotaLimit] = None
        for quota, team in result.all():
            team_name = ""
            if team is not None:
                team_name = team.display_name or team.team_name or ""
            quota_limit = QuotaLimit(
                quota_id=int(quota.id),
                quota_type=str(quota.quota_type or ""),
                team_id=int(quota.team_id or 0),
                team_name=team_name or ("Shared" if quota.quota_type == "shared" else ""),
                gpu_quota=int(quota.gpu_quota or 0),
            )
            if quota_limit.quota_type == "dedicated":
                dedicated_quota_by_team[quota_limit.team_id] = quota_limit
            elif quota_limit.quota_type == "shared" and quota_limit.team_id == 0:
                shared_quota = quota_limit
        return dedicated_quota_by_team, shared_quota

    @staticmethod
    def _round_non_negative_int(value: Any) -> int:
        try:
            parsed = round(float(value or 0))
        except (TypeError, ValueError):
            return 0
        return max(0, int(parsed))

    async def load_current_ais_gpu_stats(self, ais_project_id: str) -> Optional[tuple[int, int]]:
        """Return (AIS total quota, occupied GPUs) for the project, or None if AIS is unavailable."""
        try:
            payload = await get_statistics_current(
                project_id=int(ais_project_id),
                gpu_metric_type="Number",
            )
            gpu = extract_gpu_metric(payload, "Number")
        except (httpx.HTTPError, TypeError, ValueError) as exc:
            logger.warning(
                "Failed to load AIS current GPU stats for project %s: %s",
                ais_project_id,
                exc,
            )
            return None
        quota = self._round_non_negative_int(gpu.get("quota"))
        request = self._round_non_negative_int(gpu.get("request"))
        usage = self._round_non_negative_int(gpu.get("usage"))
        return quota, max(request, usage)

    async def calculate_dynamic_shared_quota(
        self,
        *,
        ais_project_id: str,
        dedicated_quota_by_team: dict[int, QuotaLimit],
        shared_quota: Optional[QuotaLimit],
        active_runs: Sequence[ExperimentRun],
    ) -> DynamicSharedQuota:
        """Calculate shared availability by subtracting AIS direct usage from project quota.

        Dedicated team quotas remain configured in DB. The shared pool is the remainder of the
        current AIS project quota after dedicated quota limits, then reduced by GPUs already
        occupied in AIS that Compass does not track as dedicated or shared allocations.
        """
        dedicated_quota_total = sum(max(0, int(quota.gpu_quota)) for quota in dedicated_quota_by_team.values())
        dedicated_used = self.sum_allocated_gpu(active_runs, quota_type="dedicated")
        compass_shared_used = self.sum_allocated_gpu(active_runs, quota_type="shared")

        ais_stats = await self.load_current_ais_gpu_stats(ais_project_id)
        if ais_stats is None:
            db_shared_total = max(0, int(shared_quota.gpu_quota)) if shared_quota else 0
            return DynamicSharedQuota(
                total_quota=db_shared_total,
                compass_shared_used=compass_shared_used,
                ais_direct_used=0,
                available=0,
                ais_total_quota=0,
                ais_occupied=0,
                dedicated_quota_total=dedicated_quota_total,
                dedicated_used=dedicated_used,
                source="ais_unavailable",
            )

        ais_total_quota, ais_occupied = ais_stats
        dynamic_shared_total = max(0, ais_total_quota - dedicated_quota_total)
        ais_shared_occupied = max(0, ais_occupied - dedicated_used)
        shared_occupied = max(compass_shared_used, ais_shared_occupied)
        ais_direct_used = max(0, shared_occupied - compass_shared_used)

        return DynamicSharedQuota(
            total_quota=dynamic_shared_total,
            compass_shared_used=compass_shared_used,
            ais_direct_used=ais_direct_used,
            available=max(0, dynamic_shared_total - shared_occupied),
            ais_total_quota=ais_total_quota,
            ais_occupied=ais_occupied,
            dedicated_quota_total=dedicated_quota_total,
            dedicated_used=dedicated_used,
            source="ais_current",
        )

    @staticmethod
    def gpu_required(run: ExperimentRun) -> int:
        try:
            metadata = json.loads(run.experiment_run_metadata or "{}")
        except (TypeError, ValueError):
            return 0
        try:
            gpu_num = int(metadata.get("gpu_num") or 0)
            instances = int(metadata.get("instances") or 1)
        except (TypeError, ValueError):
            return 0
        return max(0, gpu_num) * max(0, instances)

    @staticmethod
    def _allocation_items(run: ExperimentRun) -> list[dict[str, Any]]:
        if not run.gpu_allocation_detail:
            return []
        try:
            parsed = json.loads(run.gpu_allocation_detail)
        except (TypeError, ValueError):
            logger.warning("Invalid gpu_allocation_detail for run_id=%s", run.id)
            return []
        return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []

    @classmethod
    def sum_allocated_gpu(
        cls,
        runs: Sequence[ExperimentRun],
        *,
        quota_type: Optional[str] = None,
        team_id: Optional[int] = None,
    ) -> int:
        total = 0
        for run in runs:
            for item in cls._allocation_items(run):
                if quota_type and item.get("quota_type") != quota_type:
                    continue
                if team_id is not None and int(item.get("team_id") or 0) != int(team_id):
                    continue
                try:
                    total += int(item.get("gpu_count") or 0)
                except (TypeError, ValueError):
                    continue
        return total

    @staticmethod
    def dedicated_allocation(quota_limit: QuotaLimit, gpu_count: int) -> list[dict[str, Any]]:
        return [
            {
                "quota_id": quota_limit.quota_id,
                "quota_type": "dedicated",
                "team_id": quota_limit.team_id,
                "team_name": quota_limit.team_name,
                "gpu_count": int(gpu_count),
            }
        ]

    @staticmethod
    def mixed_allocation(
        *,
        dedicated_quota: Optional[QuotaLimit],
        dedicated_count: int,
        shared_quota: Optional[QuotaLimit],
        shared_count: int,
    ) -> list[dict[str, Any]]:
        detail: list[dict[str, Any]] = []
        if dedicated_quota is not None and dedicated_count > 0:
            detail.extend(ExperimentResourceAllocationService.dedicated_allocation(dedicated_quota, dedicated_count))
        if shared_count > 0:
            detail.append(
                {
                    "quota_id": shared_quota.quota_id if shared_quota else 0,
                    "quota_type": "shared",
                    "team_id": 0,
                    "team_name": shared_quota.team_name if shared_quota else "Shared",
                    "gpu_count": int(shared_count),
                }
            )
        return detail
