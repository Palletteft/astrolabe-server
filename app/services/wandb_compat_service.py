"""Minimal W&B-compatible API surface for SDK logging."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from app.infra.db.models.wandb_run import WandbRun
from app.repositories.wandb_run_repository import WandbRunRepository

_GRAPHQL_OP_RE = re.compile(r"(?m)^(mutation|query)\s+(\w+)\s*[\(\{]")


@dataclass
class GraphQLResult:
    payload: dict[str, Any]
    status_code: int = 200


def _extract_operation_name(query: str) -> Optional[str]:
    match = _GRAPHQL_OP_RE.search(query or "")
    return match.group(2) if match else None


def _input_dict(variables: dict[str, Any]) -> dict[str, Any]:
    nested = variables.get("input")
    if isinstance(nested, dict):
        return nested
    return variables


def _json_list(value: Optional[str]) -> list[Any]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return []
    return parsed if isinstance(parsed, list) else []


def _jsonl_tail(content: Optional[str], limit: int = 20) -> str:
    if not content:
        return "[]"
    rows: list[Any] = []
    for line in content.splitlines()[-limit:]:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return json.dumps(rows, ensure_ascii=False)


class WandbCompatService:
    """Implements the subset of W&B GraphQL and file-stream APIs used by MVP logging."""

    def __init__(self, repo: WandbRunRepository):
        self.repo = repo

    @staticmethod
    def default_identity(requestor: Optional[str]) -> tuple[str, str, str]:
        if requestor:
            username = requestor.split("@", 1)[0] or "compass-user"
            email = requestor if "@" in requestor else f"{username}@compass.local"
            return username, username, email
        return "compass", "compass-user", "compass-user@compass.local"

    async def handle_graphql(
        self,
        body: dict[str, Any],
        *,
        requestor: Optional[str] = None,
    ) -> GraphQLResult:
        query = str(body.get("query") or "")
        variables = body.get("variables") or {}
        if not isinstance(variables, dict):
            variables = {}
        operation_name = body.get("operationName") or _extract_operation_name(query)

        if operation_name in {"Viewer", "ServerFeaturesQuery"} or "viewer" in query or "serverInfo" in query:
            return GraphQLResult(self._viewer_server_info_payload(query, requestor=requestor))

        if operation_name == "UpsertBucket" or "upsertBucket" in query:
            return GraphQLResult(await self._upsert_bucket_payload(variables, requestor=requestor))

        if operation_name == "CreateRunFiles" or "createRunFiles" in query:
            return GraphQLResult(await self._create_run_files_payload(variables, requestor=requestor))

        if operation_name == "RunResumeStatus" or "bucket(name: $name" in query:
            return GraphQLResult(await self._run_resume_status_payload(variables, requestor=requestor))

        if operation_name == "RunStoppedStatus" or "stopped" in query:
            return GraphQLResult(self._run_stopped_status_payload())

        return GraphQLResult(
            {
                "errors": [
                    {
                        "message": (
                            "Unsupported GraphQL operation for Compass W&B MVP: "
                            f"{operation_name or 'unknown'}"
                        )
                    }
                ]
            },
            status_code=400,
        )

    async def record_file_stream(
        self,
        *,
        entity: str,
        project: str,
        run_name: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        await self.repo.record_file_stream(
            entity=entity,
            project=project,
            run_name=run_name,
            body=body,
        )
        return {"limits": {"heartbeat_seconds": 30}}

    async def debug_runs_payload(self, limit: int = 100) -> dict[str, Any]:
        runs = await self.repo.list_runs(limit=limit)
        return {
            "runs": [
                {
                    "entity": run.entity,
                    "project": run.project,
                    "run_id": run.run_name,
                    "display_name": run.display_name,
                    "history_line_count": run.history_line_count,
                    "events_line_count": run.events_line_count,
                    "log_line_count": run.log_line_count,
                    "uploaded_files": _json_list(run.uploaded_files_json),
                    "complete": run.complete,
                    "exit_code": run.exit_code,
                }
                for run in runs
            ]
        }

    async def metrics_payload(
        self,
        *,
        entity: str,
        project: str,
        run_name: str,
        metric_name: Optional[str] = None,
        limit: int = 10000,
        offset: int = 0,
    ) -> Optional[dict[str, Any]]:
        run = await self.repo.get_by_identity(entity, project, run_name)
        if run is None:
            return None
        metric_names = await self.repo.list_metric_names(run.id)
        metrics = await self.repo.list_metrics(
            run.id,
            metric_name=metric_name,
            limit=limit,
            offset=offset,
        )
        return {
            "code": 0,
            "message": "success",
            "data": {
                "run": {
                    "id": run.id,
                    "entity": run.entity,
                    "project": run.project,
                    "run_name": run.run_name,
                    "display_name": run.display_name or run.run_name,
                    "history_line_count": run.history_line_count,
                },
                "metric_names": metric_names,
                "items": [
                    {
                        "row_index": metric.row_index,
                        "step": metric.step,
                        "metric_name": metric.metric_name,
                        "metric_value": metric.metric_value,
                        "metric_json": metric.metric_json,
                        "logged_at": metric.logged_at,
                    }
                    for metric in metrics
                ],
            },
        }

    def _viewer_server_info_payload(
        self,
        query: str,
        *,
        requestor: Optional[str],
    ) -> dict[str, Any]:
        entity, username, email = self.default_identity(requestor)
        data: dict[str, Any] = {}
        if "viewer" in query:
            data["viewer"] = {
                "id": f"compass-user-{username}",
                "entity": entity,
                "username": username,
                "email": email,
                "flags": "{}",
                "teams": {"edges": [{"node": {"name": entity}}]},
            }
        if "serverInfo" in query:
            data["serverInfo"] = {
                "cliVersionInfo": {},
                "latestLocalVersionInfo": {
                    "outOfDate": False,
                    "latestVersionString": None,
                    "versionOnThisInstanceString": "compass-wandb-mvp",
                },
                "features": [],
            }
        return {"data": data}

    async def _upsert_bucket_payload(
        self,
        variables: dict[str, Any],
        *,
        requestor: Optional[str],
    ) -> dict[str, Any]:
        values = _input_dict(variables)
        default_entity, _, _ = self.default_identity(requestor)
        entity = str(values.get("entity") or values.get("entityName") or default_entity)
        project = str(
            values.get("project")
            or values.get("projectName")
            or values.get("modelName")
            or "uncategorized"
        )
        run_name = str(values.get("name") or values.get("run") or values.get("id") or "run")
        tags = values.get("tags")
        run, inserted = await self.repo.upsert_run(
            entity=entity,
            project=project,
            run_name=run_name,
            display_name=values.get("displayName") or values.get("display_name"),
            description=values.get("description"),
            notes=values.get("notes"),
            config_json=values.get("config"),
            summary_json=values.get("summaryMetrics"),
            sweep_name=values.get("sweep") or values.get("sweepName"),
            state=values.get("state"),
            tags=tags if isinstance(tags, list) else None,
        )
        return {
            "data": {
                "upsertBucket": {
                    "bucket": self._bucket_payload(run),
                    "inserted": inserted,
                }
            }
        }

    async def _create_run_files_payload(
        self,
        variables: dict[str, Any],
        *,
        requestor: Optional[str],
    ) -> dict[str, Any]:
        values = _input_dict(variables)
        default_entity, _, _ = self.default_identity(requestor)
        entity = str(values.get("entity") or values.get("entityName") or default_entity)
        project = str(values.get("project") or values.get("projectName") or "uncategorized")
        run_name = str(values.get("run") or values.get("runName") or values.get("name") or "run")
        files = values.get("files") or []
        if not isinstance(files, list):
            files = []

        run = await self.repo.create_run_files(
            entity=entity,
            project=project,
            run_name=run_name,
            files=[str(file_name) for file_name in files],
        )
        return {
            "data": {
                "createRunFiles": {
                    "runID": run.run_name,
                    "uploadHeaders": [],
                    "files": [
                        {"name": str(file_name), "uploadUrl": None}
                        for file_name in files
                    ],
                }
            }
        }

    async def _run_resume_status_payload(
        self,
        variables: dict[str, Any],
        *,
        requestor: Optional[str],
    ) -> dict[str, Any]:
        default_entity, _, _ = self.default_identity(requestor)
        entity = str(variables.get("entity") or variables.get("entityName") or default_entity)
        project = str(variables.get("project") or variables.get("projectName") or "uncategorized")
        run_name = str(variables.get("name") or variables.get("run") or variables.get("runName") or "run")
        run = await self.repo.get_by_identity(entity, project, run_name)
        bucket: Optional[dict[str, Any]] = None
        if run is not None:
            history_tail = await self.repo.get_file_content(run.id, "wandb-history.jsonl")
            events_tail = await self.repo.get_file_content(run.id, "wandb-events.jsonl")
            bucket = {
                "id": run.run_name,
                "name": run.run_name,
                "summaryMetrics": run.summary_json or "{}",
                "displayName": run.display_name or run.run_name,
                "logLineCount": run.log_line_count,
                "historyLineCount": run.history_line_count,
                "eventsLineCount": run.events_line_count,
                "historyTail": _jsonl_tail(history_tail),
                "eventsTail": _jsonl_tail(events_tail),
                "config": run.config_json or "{}",
                "tags": _json_list(run.tags_json),
                "wandbConfig": json.dumps({"t": run.created_at.isoformat()}),
            }
        return {
            "data": {
                "model": {
                    "id": f"{entity}/{project}",
                    "name": project,
                    "entity": {"id": entity, "name": entity},
                    "bucket": bucket,
                }
            }
        }

    @staticmethod
    def _run_stopped_status_payload() -> dict[str, Any]:
        return {"data": {"project": {"run": {"stopped": False}}}}

    @staticmethod
    def _bucket_payload(run: WandbRun) -> dict[str, Any]:
        return {
            "id": run.run_name,
            "name": run.run_name,
            "displayName": run.display_name or run.run_name,
            "description": run.description,
            "config": run.config_json or "{}",
            "sweepName": run.sweep_name,
            "project": {
                "id": f"{run.entity}/{run.project}",
                "name": run.project,
                "entity": {
                    "id": run.entity,
                    "name": run.entity,
                },
            },
            "historyLineCount": run.history_line_count,
        }
