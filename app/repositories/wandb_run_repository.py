"""Persistence helpers for the W&B compatibility API."""
from __future__ import annotations

import json
import math
from typing import Any, Optional, Sequence

from sqlalchemy import delete, distinct, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.wandb_run import WandbRun, WandbRunFile, WandbRunMetric


_HISTORY_RESERVED_KEYS = {"_step", "_timestamp", "_runtime", "_wandb"}


def _json_load_list(value: Optional[str]) -> list[Any]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return []
    return parsed if isinstance(parsed, list) else []


def _safe_json_dumps(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return json.dumps(str(value), ensure_ascii=False)


def _finite_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    as_float = float(value)
    return as_float if math.isfinite(as_float) else None


def _optional_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return None
    return as_float if math.isfinite(as_float) else None


def history_metric_rows(run_id: int, row_index: int, line: str) -> list[WandbRunMetric]:
    """Parse one W&B history JSONL line into normalized metric rows."""
    try:
        history_row = json.loads(line)
    except json.JSONDecodeError:
        return []
    if not isinstance(history_row, dict):
        return []

    step = _optional_int(history_row.get("_step"))
    logged_at = _optional_float(history_row.get("_timestamp"))
    metrics: list[WandbRunMetric] = []
    for key, value in history_row.items():
        metric_name = str(key)
        if (
            not metric_name
            or metric_name in _HISTORY_RESERVED_KEYS
            or metric_name.startswith("_")
        ):
            continue
        metrics.append(
            WandbRunMetric(
                run_id=run_id,
                row_index=row_index,
                step=step,
                metric_name=metric_name,
                metric_value=_finite_float(value),
                metric_json=_safe_json_dumps(value),
                logged_at=logged_at,
            )
        )
    return metrics


class WandbRunRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_identity(
        self,
        entity: str,
        project: str,
        run_name: str,
    ) -> Optional[WandbRun]:
        result = await self.session.execute(
            select(WandbRun).where(
                WandbRun.entity == entity,
                WandbRun.project == project,
                WandbRun.run_name == run_name,
            )
        )
        return result.scalar_one_or_none()

    async def upsert_run(
        self,
        *,
        entity: str,
        project: str,
        run_name: str,
        display_name: Optional[str] = None,
        description: Optional[str] = None,
        notes: Optional[str] = None,
        config_json: Optional[str] = None,
        summary_json: Optional[str] = None,
        sweep_name: Optional[str] = None,
        state: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> tuple[WandbRun, bool]:
        run = await self.get_by_identity(entity, project, run_name)
        inserted = run is None
        if run is None:
            run = WandbRun(entity=entity, project=project, run_name=run_name)
            self.session.add(run)

        if display_name is not None:
            run.display_name = display_name
        if description is not None:
            run.description = description
        if notes is not None:
            run.notes = notes
        if config_json is not None:
            run.config_json = config_json
        if summary_json is not None:
            run.summary_json = summary_json
        if sweep_name is not None:
            run.sweep_name = sweep_name
        if state is not None:
            run.state = state
        if tags is not None:
            run.tags_json = json.dumps(tags, ensure_ascii=False)

        await self.session.commit()
        await self.session.refresh(run)
        return run, inserted

    async def create_run_files(
        self,
        *,
        entity: str,
        project: str,
        run_name: str,
        files: Sequence[str],
    ) -> WandbRun:
        run, _ = await self.upsert_run(
            entity=entity,
            project=project,
            run_name=run_name,
        )
        for file_name in files:
            existing = await self.get_file(run.id, str(file_name))
            if existing is None:
                self.session.add(WandbRunFile(run_id=run.id, file_name=str(file_name), content=""))
        await self.session.commit()
        await self.session.refresh(run)
        return run

    async def get_file(self, run_id: int, file_name: str) -> Optional[WandbRunFile]:
        result = await self.session.execute(
            select(WandbRunFile).where(
                WandbRunFile.run_id == run_id,
                WandbRunFile.file_name == file_name,
            )
        )
        return result.scalar_one_or_none()

    async def get_file_content(self, run_id: int, file_name: str) -> Optional[str]:
        row = await self.get_file(run_id, file_name)
        return row.content if row else None

    async def list_metric_names(self, run_id: int) -> list[str]:
        result = await self.session.execute(
            select(distinct(WandbRunMetric.metric_name))
            .where(WandbRunMetric.run_id == run_id)
            .order_by(WandbRunMetric.metric_name)
        )
        return [str(row[0]) for row in result.all()]

    async def list_metrics(
        self,
        run_id: int,
        *,
        metric_name: Optional[str] = None,
        limit: int = 10000,
        offset: int = 0,
    ) -> Sequence[WandbRunMetric]:
        stmt = select(WandbRunMetric).where(WandbRunMetric.run_id == run_id)
        if metric_name:
            stmt = stmt.where(WandbRunMetric.metric_name == metric_name)
        stmt = (
            stmt.order_by(WandbRunMetric.row_index.asc(), WandbRunMetric.metric_name.asc())
            .limit(limit)
            .offset(offset)
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def record_file_stream(
        self,
        *,
        entity: str,
        project: str,
        run_name: str,
        body: dict[str, Any],
    ) -> WandbRun:
        run, _ = await self.upsert_run(entity=entity, project=project, run_name=run_name)

        if "complete" in body:
            run.complete = bool(body.get("complete"))
        if "exitcode" in body:
            exit_code = body.get("exitcode")
            run.exit_code = int(exit_code) if exit_code is not None else None

        uploaded = set(str(v) for v in _json_load_list(run.uploaded_files_json))
        uploaded.update(str(v) for v in body.get("uploaded", []) if v is not None)
        run.uploaded_files_json = json.dumps(sorted(uploaded), ensure_ascii=False)

        files = body.get("files") or {}
        if isinstance(files, dict):
            for file_name, payload in files.items():
                await self._record_file_payload(run, str(file_name), payload)

        self.session.add(run)
        await self.session.commit()
        await self.session.refresh(run)
        return run

    async def _record_file_payload(
        self,
        run: WandbRun,
        file_name: str,
        payload: Any,
    ) -> None:
        chunks = payload if isinstance(payload, list) else [payload]
        row = await self.get_file(run.id, file_name)
        if row is None:
            row = WandbRunFile(run_id=run.id, file_name=file_name, content="")
            self.session.add(row)

        lines = (row.content or "").splitlines(keepends=True)
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            content = chunk.get("content") or []
            if not isinstance(content, list):
                continue
            offset_raw = chunk.get("offset", len(lines))
            try:
                offset = max(0, int(offset_raw))
            except (TypeError, ValueError):
                offset = len(lines)
            new_lines = [str(item) for item in content]
            if file_name == "wandb-history.jsonl" and new_lines:
                await self._replace_history_metrics(run.id, offset, new_lines)
            if offset < len(lines):
                end = offset + len(new_lines)
                lines = lines[:offset] + new_lines + lines[end:]
            else:
                lines.extend(new_lines)

        row.content = "".join(lines)
        row.line_count = len(lines)
        self.session.add(row)

        if file_name == "wandb-summary.json" and lines:
            run.summary_json = lines[-1]
        elif file_name == "wandb-history.jsonl":
            run.history_line_count = row.line_count
        elif file_name == "wandb-events.jsonl":
            run.events_line_count = row.line_count
        elif file_name == "output.log":
            run.log_line_count = row.line_count

    async def _replace_history_metrics(
        self,
        run_id: int,
        offset: int,
        lines: list[str],
    ) -> None:
        await self.session.execute(
            delete(WandbRunMetric).where(
                WandbRunMetric.run_id == run_id,
                WandbRunMetric.row_index >= offset,
                WandbRunMetric.row_index < offset + len(lines),
            )
        )
        metric_rows: list[WandbRunMetric] = []
        for index, line in enumerate(lines, start=offset):
            metric_rows.extend(history_metric_rows(run_id, index, line))
        if metric_rows:
            self.session.add_all(metric_rows)

    async def list_runs(self, limit: int = 100) -> Sequence[WandbRun]:
        result = await self.session.execute(
            select(WandbRun).order_by(WandbRun.updated_at.desc()).limit(limit)
        )
        return result.scalars().all()
