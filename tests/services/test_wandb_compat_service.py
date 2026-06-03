from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import pytest

from app.repositories.wandb_run_repository import history_metric_rows
from app.services.wandb_compat_service import WandbCompatService


@dataclass
class FakeRun:
    id: int
    entity: str
    project: str
    run_name: str
    display_name: Optional[str] = None
    description: Optional[str] = None
    notes: Optional[str] = None
    config_json: Optional[str] = None
    summary_json: Optional[str] = None
    sweep_name: Optional[str] = None
    state: Optional[str] = None
    tags_json: Optional[str] = None
    uploaded_files_json: Optional[str] = None
    history_line_count: int = 0
    events_line_count: int = 0
    log_line_count: int = 0
    complete: bool = False
    exit_code: Optional[int] = None
    created_at: datetime = field(default_factory=lambda: datetime(2026, 1, 1, 0, 0, 0))


class FakeRepo:
    def __init__(self):
        self.runs: dict[tuple[str, str, str], FakeRun] = {}
        self.files: dict[tuple[int, str], str] = {}
        self.metrics = []
        self.next_id = 1

    async def get_by_identity(self, entity: str, project: str, run_name: str):
        return self.runs.get((entity, project, run_name))

    async def upsert_run(self, **kwargs):
        key = (kwargs["entity"], kwargs["project"], kwargs["run_name"])
        inserted = key not in self.runs
        if inserted:
            self.runs[key] = FakeRun(
                id=self.next_id,
                entity=kwargs["entity"],
                project=kwargs["project"],
                run_name=kwargs["run_name"],
            )
            self.next_id += 1
        run = self.runs[key]
        for field_name in (
            "display_name",
            "description",
            "notes",
            "config_json",
            "summary_json",
            "sweep_name",
            "state",
        ):
            value = kwargs.get(field_name)
            if value is not None:
                setattr(run, field_name, value)
        tags = kwargs.get("tags")
        if tags is not None:
            run.tags_json = json.dumps(tags)
        return run, inserted

    async def create_run_files(self, *, entity: str, project: str, run_name: str, files):
        run, _ = await self.upsert_run(entity=entity, project=project, run_name=run_name)
        for file_name in files:
            self.files.setdefault((run.id, file_name), "")
        return run

    async def record_file_stream(self, *, entity: str, project: str, run_name: str, body: dict[str, Any]):
        run, _ = await self.upsert_run(entity=entity, project=project, run_name=run_name)
        run.complete = bool(body.get("complete", run.complete))
        if "exitcode" in body:
            run.exit_code = body["exitcode"]
        uploaded = set(json.loads(run.uploaded_files_json or "[]"))
        uploaded.update(body.get("uploaded", []))
        run.uploaded_files_json = json.dumps(sorted(uploaded))
        for file_name, payload in (body.get("files") or {}).items():
            chunks = payload if isinstance(payload, list) else [payload]
            lines = self.files.get((run.id, file_name), "").splitlines(keepends=True)
            for chunk in chunks:
                content = chunk.get("content", []) if isinstance(chunk, dict) else []
                offset = chunk.get("offset", len(lines)) if isinstance(chunk, dict) else len(lines)
                new_lines = [str(item) for item in content]
                if file_name == "wandb-history.jsonl":
                    end = offset + len(new_lines)
                    self.metrics = [
                        metric
                        for metric in self.metrics
                        if not (metric.run_id == run.id and offset <= metric.row_index < end)
                    ]
                    for index, line in enumerate(new_lines, start=offset):
                        self.metrics.extend(history_metric_rows(run.id, index, line))
                if offset < len(lines):
                    end = offset + len(new_lines)
                    lines = lines[:offset] + new_lines + lines[end:]
                else:
                    lines.extend(new_lines)
            self.files[(run.id, file_name)] = "".join(lines)
            line_count = len(lines)
            if file_name == "wandb-history.jsonl":
                run.history_line_count = line_count
            elif file_name == "wandb-events.jsonl":
                run.events_line_count = line_count
            elif file_name == "output.log":
                run.log_line_count = line_count
            elif file_name == "wandb-summary.json" and lines:
                run.summary_json = lines[-1]
        return run

    async def get_file_content(self, run_id: int, file_name: str):
        return self.files.get((run_id, file_name))

    async def list_metric_names(self, run_id: int):
        return sorted({metric.metric_name for metric in self.metrics if metric.run_id == run_id})

    async def list_metrics(self, run_id: int, *, metric_name=None, limit: int = 10000, offset: int = 0):
        rows = [metric for metric in self.metrics if metric.run_id == run_id]
        if metric_name:
            rows = [metric for metric in rows if metric.metric_name == metric_name]
        rows.sort(key=lambda metric: (metric.row_index, metric.metric_name))
        return rows[offset : offset + limit]

    async def list_runs(self, limit: int = 100):
        return list(self.runs.values())[:limit]


def test_history_metric_rows_extracts_numeric_and_raw_values():
    rows = history_metric_rows(
        42,
        7,
        json.dumps(
            {
                "_step": 3,
                "_timestamp": 1760000000.25,
                "loss": 0.5,
                "answer": "ok",
                "media": {"_type": "image-file", "path": "x.png"},
            }
        ),
    )

    by_name = {row.metric_name: row for row in rows}
    assert sorted(by_name) == ["answer", "loss", "media"]
    assert by_name["loss"].run_id == 42
    assert by_name["loss"].row_index == 7
    assert by_name["loss"].step == 3
    assert by_name["loss"].metric_value == 0.5
    assert by_name["answer"].metric_value is None
    assert by_name["answer"].metric_json == '"ok"'
    assert json.loads(by_name["media"].metric_json) == {"_type": "image-file", "path": "x.png"}


def test_history_metric_rows_ignores_invalid_and_reserved_values():
    assert history_metric_rows(1, 0, "not json") == []
    assert history_metric_rows(1, 0, json.dumps({"_step": 1, "_runtime": 2})) == []


@pytest.mark.asyncio
async def test_viewer_and_server_info_payload():
    service = WandbCompatService(FakeRepo())

    result = await service.handle_graphql(
        {"query": "query Viewer { viewer { id } serverInfo { features { name isEnabled } } }"},
        requestor="alice@example.com",
    )

    assert result.status_code == 200
    assert result.payload["data"]["viewer"]["entity"] == "alice"
    assert result.payload["data"]["viewer"]["email"] == "alice@example.com"
    assert result.payload["data"]["serverInfo"]["features"] == []


@pytest.mark.asyncio
async def test_upsert_bucket_and_create_run_files_skip_signed_upload():
    repo = FakeRepo()
    service = WandbCompatService(repo)

    upsert = await service.handle_graphql(
        {
            "query": "mutation UpsertBucket { upsertBucket(input: {}) { bucket { id } } }",
            "variables": {
                "entity": "team",
                "project": "demo",
                "name": "run-1",
                "displayName": "Run 1",
                "config": "{\"lr\": 0.1}",
            },
        }
    )
    files = await service.handle_graphql(
        {
            "query": "mutation CreateRunFiles { createRunFiles(input: {}) { files { name uploadUrl } } }",
            "variables": {
                "entity": "team",
                "project": "demo",
                "run": "run-1",
                "files": ["wandb-summary.json", "wandb-metadata.json"],
            },
        }
    )

    bucket = upsert.payload["data"]["upsertBucket"]["bucket"]
    assert bucket["displayName"] == "Run 1"
    assert upsert.payload["data"]["upsertBucket"]["inserted"] is True
    assert files.payload["data"]["createRunFiles"]["runID"] == "run-1"
    assert files.payload["data"]["createRunFiles"]["files"] == [
        {"name": "wandb-summary.json", "uploadUrl": None},
        {"name": "wandb-metadata.json", "uploadUrl": None},
    ]


@pytest.mark.asyncio
async def test_file_stream_debug_and_resume_payload():
    repo = FakeRepo()
    service = WandbCompatService(repo)

    response = await service.record_file_stream(
        entity="team",
        project="demo",
        run_name="run-1",
        body={
            "files": {
                "wandb-history.jsonl": {
                    "offset": 0,
                    "content": [
                        "{\"loss\": 0.5, \"accuracy\": 0.9, \"label\": \"ok\", \"_step\": 0, \"_timestamp\": 123.0}\n"
                    ],
                },
                "wandb-summary.json": {"offset": 0, "content": ["{\"loss\": 0.5}"]},
            },
            "uploaded": ["wandb-summary.json"],
            "complete": True,
            "exitcode": 0,
        },
    )
    debug = await service.debug_runs_payload()
    resume = await service.handle_graphql(
        {
            "query": "query RunResumeStatus { model { bucket { historyTail } } }",
            "variables": {"entity": "team", "project": "demo", "name": "run-1"},
        }
    )
    metrics = await service.metrics_payload(
        entity="team",
        project="demo",
        run_name="run-1",
        metric_name="loss",
    )

    assert response == {"limits": {"heartbeat_seconds": 30}}
    assert debug["runs"][0]["history_line_count"] == 1
    assert debug["runs"][0]["complete"] is True
    bucket = resume.payload["data"]["model"]["bucket"]
    assert json.loads(bucket["historyTail"]) == [
        {"loss": 0.5, "accuracy": 0.9, "label": "ok", "_step": 0, "_timestamp": 123.0}
    ]
    assert bucket["summaryMetrics"] == "{\"loss\": 0.5}"
    assert metrics["data"]["metric_names"] == ["accuracy", "label", "loss"]
    assert metrics["data"]["items"] == [
        {
            "row_index": 0,
            "step": 0,
            "metric_name": "loss",
            "metric_value": 0.5,
            "metric_json": "0.5",
            "logged_at": 123.0,
        }
    ]


@pytest.mark.asyncio
async def test_file_stream_metric_offset_overwrite_replaces_rows():
    repo = FakeRepo()
    service = WandbCompatService(repo)

    await service.record_file_stream(
        entity="team",
        project="demo",
        run_name="run-1",
        body={
            "files": {
                "wandb-history.jsonl": {
                    "offset": 0,
                    "content": ["{\"loss\": 0.5, \"_step\": 0}\n"],
                },
            },
        },
    )
    await service.record_file_stream(
        entity="team",
        project="demo",
        run_name="run-1",
        body={
            "files": {
                "wandb-history.jsonl": {
                    "offset": 0,
                    "content": ["{\"loss\": 0.25, \"_step\": 0}\n"],
                },
            },
        },
    )

    metrics = await service.metrics_payload(
        entity="team",
        project="demo",
        run_name="run-1",
        metric_name="loss",
    )

    assert metrics["data"]["items"][0]["metric_value"] == 0.25
    assert len(metrics["data"]["items"]) == 1
