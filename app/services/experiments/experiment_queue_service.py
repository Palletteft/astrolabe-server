"""Experiment queue read and management service."""
from __future__ import annotations

import json
import re
from typing import Any, Optional

import httpx
from sqlalchemy import case, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppException
from app.infra.config import settings
from app.infra.db.models.compass_team import CompassTeam
from app.infra.db.models.experiment import Experiment
from app.infra.db.models.experiment_run import (
    ExperimentRun,
    ExperimentRunStatus,
    experiment_run_queue_state,
    experiment_run_status_for_api,
)
from app.repositories.experiment_run_repository import ExperimentRunRepository
from app.schemas.experiment_queue import (
    AisDirectRunItem,
    AisDirectRunListData,
    QuotaSummaryItem,
    QuotaAllocationItem,
    QueueListData,
    QueueListResponse,
    QueueRunItem,
    ResourcePoolData,
    ResourcePoolResponse,
    QueueSummaryData,
    QueueSummaryResponse,
)
from app.services.experiments.ais_realtime_experiment_service import (
    AisRealtimeExperimentError,
    collect_ais_realtime_experiment_details,
)
from app.services.experiments.experiment_resource_allocation_service import ExperimentResourceAllocationService


class ExperimentQueueService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.run_repo = ExperimentRunRepository(session)
        self.resource = ExperimentResourceAllocationService(session)

    async def list_queue(
        self,
        *,
        ais_project_id: str,
        team_id: Optional[int] = None,
        include_dispatching: bool = True,
        mode: str = "queue",
    ) -> QueueListResponse:
        if mode not in {"queue", "active"}:
            raise AppException("Invalid queue list mode", status_code=400)
        stmt = (
            select(ExperimentRun, CompassTeam)
            .outerjoin(CompassTeam, CompassTeam.id == ExperimentRun.team_id)
            .where(
                ExperimentRun.ais_project_id == str(ais_project_id),
            )
        )
        if mode == "active":
            status_rank = case(
                (ExperimentRun.experiment_run_status == int(ExperimentRunStatus.RUNNING), 0),
                (ExperimentRun.experiment_run_status == int(ExperimentRunStatus.WAITING), 1),
                (ExperimentRun.experiment_run_status == int(ExperimentRunStatus.DISPATCHING), 2),
                (ExperimentRun.experiment_run_status == int(ExperimentRunStatus.QUEUED), 3),
                else_=4,
            )
            stmt = stmt.where(
                ExperimentRun.experiment_run_status.notin_(
                    [
                        int(ExperimentRunStatus.COMPLETED),
                        int(ExperimentRunStatus.FAILED),
                        int(ExperimentRunStatus.STOPPED),
                    ]
                )
            ).order_by(
                status_rank,
                ExperimentRun.priority.desc(),
                ExperimentRun.queued_at.asc(),
                ExperimentRun.id.asc(),
            )
        else:
            statuses = [int(ExperimentRunStatus.QUEUED)]
            if include_dispatching:
                statuses.append(int(ExperimentRunStatus.DISPATCHING))
            stmt = stmt.where(
                ExperimentRun.experiment_run_status.in_(statuses)
            ).order_by(
                ExperimentRun.priority.desc(),
                ExperimentRun.queued_at.asc(),
                ExperimentRun.id.asc(),
            )
        if team_id is not None:
            stmt = stmt.where(ExperimentRun.team_id == int(team_id))
        result = await self.session.execute(stmt)
        items: list[QueueRunItem] = []
        for position, (run, team) in enumerate(result.all(), start=1):
            items.append(self._to_queue_item(run, team, position))
        return QueueListResponse(data=QueueListData(total=len(items), items=items))

    async def get_summary(self, *, ais_project_id: str) -> QueueSummaryResponse:
        dedicated_quota_by_team, shared_quota = await self.resource.load_quota_limits(ais_project_id)
        non_terminal_result = await self.session.execute(
            select(ExperimentRun).where(
                ExperimentRun.ais_project_id == str(ais_project_id),
                ExperimentRun.experiment_run_status.notin_(
                    [
                        int(ExperimentRunStatus.COMPLETED),
                        int(ExperimentRunStatus.FAILED),
                        int(ExperimentRunStatus.STOPPED),
                    ]
                ),
            )
        )
        non_terminal_runs = non_terminal_result.scalars().all()
        queued = [r for r in non_terminal_runs if int(r.experiment_run_status) == int(ExperimentRunStatus.QUEUED)]
        dispatching = [r for r in non_terminal_runs if int(r.experiment_run_status) == int(ExperimentRunStatus.DISPATCHING)]

        occupying_runs = await self.run_repo.list_active_resource_runs(ais_project_id=ais_project_id)
        dynamic_shared = await self.resource.calculate_dynamic_shared_quota(
            ais_project_id=ais_project_id,
            dedicated_quota_by_team=dedicated_quota_by_team,
            shared_quota=shared_quota,
            active_runs=occupying_runs,
        )
        shared_used = dynamic_shared.compass_shared_used + dynamic_shared.ais_direct_used
        shared_item = QuotaSummaryItem(
            quota_id=shared_quota.quota_id if shared_quota else None,
            quota_type="shared",
            team_id=0,
            team_name=shared_quota.team_name if shared_quota else "Shared",
            gpu_quota=dynamic_shared.total_quota,
            gpu_used=shared_used,
            gpu_available=dynamic_shared.available,
            gpu_compass_used=dynamic_shared.compass_shared_used,
            gpu_ais_direct_used=dynamic_shared.ais_direct_used,
        )

        dedicated_items: list[QuotaSummaryItem] = []
        for team_id, quota_limit in sorted(dedicated_quota_by_team.items()):
            used = self.resource.sum_allocated_gpu(occupying_runs, quota_type="dedicated", team_id=team_id)
            dedicated_items.append(
                QuotaSummaryItem(
                    quota_id=quota_limit.quota_id,
                    quota_type="dedicated",
                    team_id=team_id,
                    team_name=quota_limit.team_name,
                    gpu_quota=quota_limit.gpu_quota,
                    gpu_used=used,
                    gpu_available=max(0, quota_limit.gpu_quota - used),
                )
            )

        return QueueSummaryResponse(
            data=QueueSummaryData(
                ais_project_id=str(ais_project_id),
                ais_total_quota=dynamic_shared.ais_total_quota if dynamic_shared.source == "ais_current" else None,
                ais_occupied=dynamic_shared.ais_occupied if dynamic_shared.source == "ais_current" else None,
                active_run_count=len(non_terminal_runs),
                queued_run_count=len(queued),
                dispatching_run_count=len(dispatching),
                shared=shared_item,
                dedicated=dedicated_items,
            )
        )

    async def get_resource_pool(
        self,
        *,
        ais_project_id: str,
        zone: str = "offline-sg12",
        gpu_id: int = 8,
        resource_type: str = "gpu",
        refresh: bool = False,
    ) -> ResourcePoolResponse:
        summary = (await self.get_summary(ais_project_id=ais_project_id)).data
        managed = (
            await self.list_queue(
                ais_project_id=ais_project_id,
                include_dispatching=True,
                mode="active",
            )
        ).data

        ais_error: Optional[str] = None
        ais_items: list[dict] = []
        try:
            ais_payload = await collect_ais_realtime_experiment_details(
                project_id=int(ais_project_id),
                zone=zone,
                gpu_id=gpu_id,
                resource_type=resource_type,
                session=self.session,
                force_refresh=refresh,
                include_gpu_utilization=False,
            )
            raw_items = ais_payload.get("items", [])
            if isinstance(raw_items, list):
                ais_items = [item for item in raw_items if isinstance(item, dict)]
        except (AisRealtimeExperimentError, httpx.HTTPError, TypeError, ValueError) as exc:
            ais_error = str(getattr(exc, "message", None) or exc)

        other_items = self._other_ais_runs(
            ais_project_id=str(ais_project_id),
            managed_items=managed.items,
            ais_items=ais_items,
            experiment_names=await self._load_ais_direct_experiment_names(ais_project_id, ais_items),
        )

        return ResourcePoolResponse(
            data=ResourcePoolData(
                summary=summary,
                managed=managed,
                other=AisDirectRunListData(total=len(other_items), items=other_items),
                ais_error=ais_error,
            )
        )

    async def update_priority(self, run_id: int, priority: int) -> QueueRunItem:
        updated = await self.run_repo.update_queue_priority(run_id, priority)
        if not updated:
            raise AppException("Queued experiment run not found", status_code=404)
        return await self._get_item(run_id)

    async def cancel(self, run_id: int) -> QueueRunItem:
        item = await self._get_item(run_id)
        cancelled = await self.run_repo.cancel_queued_run(run_id)
        if not cancelled:
            raise AppException("Only queued experiment runs can be cancelled", status_code=409)
        return item

    async def _get_item(self, run_id: int) -> QueueRunItem:
        result = await self.session.execute(
            select(ExperimentRun, CompassTeam)
            .outerjoin(CompassTeam, CompassTeam.id == ExperimentRun.team_id)
            .where(ExperimentRun.id == int(run_id))
        )
        row = result.first()
        if row is None:
            raise AppException("Experiment run not found", status_code=404)
        return self._to_queue_item(row[0], row[1], 1)

    def _to_queue_item(self, run: ExperimentRun, team: Optional[CompassTeam], position: int) -> QueueRunItem:
        metadata = {}
        try:
            metadata = json.loads(run.experiment_run_metadata or "{}")
        except (TypeError, ValueError):
            metadata = {}
        resource_queue = metadata.get("resource_queue") if isinstance(metadata, dict) else {}
        last_error = None
        if isinstance(resource_queue, dict):
            last_error = resource_queue.get("last_dispatch_error")
        team_name = None
        if team is not None:
            team_name = team.display_name or team.team_name
        queue_state = experiment_run_queue_state(run.experiment_run_status) or "submitted"
        return QueueRunItem(
            run_id=run.id,
            ais_project_id=run.ais_project_id,
            ais_experiment_id=run.ais_experiment_id,
            ais_experiment_run_id=run.ais_experiment_run_id,
            run_name=run.experiment_run_name,
            creator=run.creator,
            team_id=run.team_id,
            team_name=team_name,
            gpu_required=self.resource.gpu_required(run),
            priority=run.priority,
            queued_at=run.queued_at,
            position=position,
            status=int(run.experiment_run_status),
            public_status=experiment_run_status_for_api(run.experiment_run_status),
            queue_state=queue_state,
            allocation=self._allocation_items(run),
            last_dispatch_error=last_error,
        )

    @staticmethod
    def _allocation_items(run: ExperimentRun) -> list[QuotaAllocationItem]:
        if not run.gpu_allocation_detail:
            return []
        try:
            parsed = json.loads(run.gpu_allocation_detail)
        except (TypeError, ValueError):
            return []
        if not isinstance(parsed, list):
            return []
        items: list[QuotaAllocationItem] = []
        for raw in parsed:
            if not isinstance(raw, dict):
                continue
            try:
                gpu_count = int(raw.get("gpu_count") or 0)
                team_id = int(raw.get("team_id") or 0)
            except (TypeError, ValueError):
                continue
            quota_type = str(raw.get("quota_type") or "")
            if gpu_count <= 0 or not quota_type:
                continue
            try:
                quota_id = raw.get("quota_id")
                parsed_quota_id = int(quota_id) if quota_id is not None else None
            except (TypeError, ValueError):
                parsed_quota_id = None
            items.append(
                QuotaAllocationItem(
                    quota_id=parsed_quota_id,
                    quota_type=quota_type,
                    team_id=team_id,
                    team_name=str(raw.get("team_name") or "") or None,
                    gpu_count=max(0, gpu_count),
                )
            )
        return items

    @classmethod
    def _other_ais_runs(
        cls,
        *,
        ais_project_id: str,
        managed_items: list[QueueRunItem],
        ais_items: list[dict],
        experiment_names: dict[str, str],
    ) -> list[AisDirectRunItem]:
        id_keys: set[tuple[str, str]] = set()
        fallback_names: set[str] = set()
        all_names: set[str] = set()

        for item in managed_items:
            normalized_name = cls._normalize_run_name(item.run_name)
            if normalized_name:
                all_names.add(normalized_name)
            if item.ais_experiment_id and item.ais_experiment_run_id:
                id_keys.add((str(item.ais_experiment_id), str(item.ais_experiment_run_id)))
            elif normalized_name:
                fallback_names.add(normalized_name)

        other_items: list[AisDirectRunItem] = []
        for raw in ais_items:
            ais_experiment_id = cls._str_or_empty(raw.get("parentId"))
            ais_run_id = cls._str_or_empty(raw.get("id"))
            run_name = cls._str_or_empty(raw.get("name"))
            normalized_name = cls._normalize_run_name(run_name)
            has_identity = bool(ais_experiment_id and ais_run_id)

            managed_by_id = has_identity and (ais_experiment_id, ais_run_id) in id_keys
            managed_by_name = False
            if not managed_by_id and normalized_name:
                if has_identity:
                    managed_by_name = normalized_name in fallback_names
                else:
                    managed_by_name = normalized_name in all_names
            if managed_by_id or managed_by_name:
                continue

            other_items.append(
                AisDirectRunItem(
                    ais_project_id=str(ais_project_id),
                    ais_experiment_id=ais_experiment_id,
                    experiment_name=experiment_names.get(ais_experiment_id, ""),
                    ais_experiment_run_id=ais_run_id,
                    run_name=run_name,
                    creator=cls._str_or_empty(raw.get("owner")),
                    gpu_required=cls._ais_gpu_required(raw),
                    instances_count=cls._int_or_none(raw.get("instancesCount")),
                    suit_description=(
                        raw.get("suitDescription")
                        if isinstance(raw.get("suitDescription"), str)
                        else None
                    ),
                    start_time=cls._int_or_none(raw.get("startTime")),
                    run_time=cls._int_or_none(raw.get("runTime")),
                    detail_error=raw.get("detailError") if isinstance(raw.get("detailError"), str) else None,
                )
            )
        return other_items

    async def _load_ais_direct_experiment_names(self, ais_project_id: str, ais_items: list[dict]) -> dict[str, str]:
        ais_experiment_ids = {
            self._str_or_empty(item.get("parentId"))
            for item in ais_items
            if self._str_or_empty(item.get("parentId"))
        }
        run_ids_by_experiment = {
            self._str_or_empty(item.get("parentId")): self._str_or_empty(item.get("id"))
            for item in ais_items
            if self._str_or_empty(item.get("parentId")) and self._str_or_empty(item.get("id"))
        }
        if not ais_experiment_ids:
            return {}
        result = await self.session.execute(
            select(Experiment.ais_experiment_id, Experiment.experiment_name).where(
                Experiment.ais_project_id == str(ais_project_id),
                Experiment.ais_experiment_id.in_(ais_experiment_ids),
            )
        )
        rows = result.all()
        names = {
            str(ais_experiment_id): str(experiment_name or "")
            for ais_experiment_id, experiment_name in rows
            if str(experiment_name or "").strip()
        }
        names.update(
            await self._load_missing_ais_experiment_names(
                ais_project_id=ais_project_id,
                ais_experiment_ids=ais_experiment_ids,
                known_ids=set(names.keys()),
                run_ids_by_experiment=run_ids_by_experiment,
            )
        )
        return names

    async def _load_missing_ais_experiment_names(
        self,
        *,
        ais_project_id: str,
        ais_experiment_ids: set[str],
        known_ids: set[str],
        run_ids_by_experiment: dict[str, str],
    ) -> dict[str, str]:
        missing_ids = sorted(ais_experiment_ids - known_ids)
        if not missing_ids:
            return {}

        base = settings.ais_cli_host.rstrip("/")
        headers = {
            "Authorization": f"Bearer {settings.ais_cli_token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        names: dict[str, str] = {}
        async with httpx.AsyncClient(timeout=30.0) as client:
            for ais_experiment_id in missing_ids:
                url = f"{base}/api/experiment/v1/projects/{ais_project_id}/experiments/{ais_experiment_id}"
                try:
                    resp = await client.get(url, headers=headers)
                    if resp.status_code != 200:
                        continue
                    payload = resp.json()
                except (httpx.HTTPError, ValueError):
                    continue
                name = self._extract_ais_experiment_name(payload)
                if not name:
                    run_id = run_ids_by_experiment.get(ais_experiment_id)
                    if run_id:
                        name = await self._load_ais_experiment_name_from_run_detail(
                            client=client,
                            base=base,
                            headers=headers,
                            ais_project_id=ais_project_id,
                            ais_experiment_id=ais_experiment_id,
                            ais_run_id=run_id,
                        )
                if name:
                    names[ais_experiment_id] = name
        return names

    async def _load_ais_experiment_name_from_run_detail(
        self,
        *,
        client: httpx.AsyncClient,
        base: str,
        headers: dict[str, str],
        ais_project_id: str,
        ais_experiment_id: str,
        ais_run_id: str,
    ) -> str:
        url = f"{base}/api/experiment/v1/projects/{ais_project_id}/experiments/{ais_experiment_id}/runs/{ais_run_id}"
        try:
            resp = await client.get(url, headers=headers)
            if resp.status_code != 200:
                return ""
            payload = resp.json()
        except (httpx.HTTPError, ValueError):
            return ""
        return self._extract_ais_experiment_name(payload, allow_plain_name=False)

    @classmethod
    def _extract_ais_experiment_name(cls, payload: Any, *, allow_plain_name: bool = True) -> str:
        if not isinstance(payload, dict):
            return ""
        candidates: list[tuple[Any, bool]] = [(payload, allow_plain_name)]
        data = payload.get("data")
        if isinstance(data, dict):
            candidates.append((data, allow_plain_name))
            nested = data.get("experiment")
            if isinstance(nested, dict):
                candidates.append((nested, True))
        for item, candidate_allows_plain_name in candidates:
            if not isinstance(item, dict):
                continue
            keys = ["experimentName", "experiment_name", "parentName", "parent_name"]
            if candidate_allows_plain_name:
                keys.extend(["name", "title"])
            for key in keys:
                value = cls._str_or_empty(item.get(key)).strip()
                if value:
                    return value
        return ""

    @staticmethod
    def _normalize_run_name(value: str | None) -> str:
        return str(value or "").strip().lower()

    @staticmethod
    def _str_or_empty(value: object) -> str:
        if value is None:
            return ""
        return str(value)

    @staticmethod
    def _int_or_none(value: object) -> Optional[int]:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _ais_gpu_required(cls, raw: dict) -> int:
        instances = cls._int_or_none(raw.get("instancesCount")) or 0
        suit_description = raw.get("suitDescription")
        if not isinstance(suit_description, str):
            return 0
        match = re.search(r"GPU:\s*(\d+)\s*\*", suit_description, flags=re.IGNORECASE)
        if not match:
            return 0
        try:
            per_instance = int(match.group(1))
        except (TypeError, ValueError):
            return 0
        return max(0, instances) * max(0, per_instance)
