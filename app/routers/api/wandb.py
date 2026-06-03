"""W&B SDK compatibility endpoints for MVP experiment tracking."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db import get_session
from app.repositories.wandb_run_repository import WandbRunRepository
from app.services.wandb_compat_service import WandbCompatService

token_required_wandb_router = APIRouter(tags=["WandB", "log_io"])


def _service(session: AsyncSession) -> WandbCompatService:
    return WandbCompatService(WandbRunRepository(session))


async def _read_json_object(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")
    return body


def _auth_requestor(request: Request) -> str | None:
    return getattr(request.state, "auth_requestor", None)


@token_required_wandb_router.post("/graphql", include_in_schema=False)
async def wandb_graphql(
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Handle the small GraphQL subset used by W&B login/init/log/finish."""
    service = _service(session)
    result = await service.handle_graphql(
        await _read_json_object(request),
        requestor=_auth_requestor(request),
    )
    return JSONResponse(content=result.payload, status_code=result.status_code)


@token_required_wandb_router.post(
    "/files/{entity}/{project}/{run_name}/file_stream",
    include_in_schema=False,
)
async def wandb_file_stream(
    entity: str,
    project: str,
    run_name: str,
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Receive W&B streaming files such as history, summary, events, and output."""
    service = _service(session)
    payload = await service.record_file_stream(
        entity=entity,
        project=project,
        run_name=run_name,
        body=await _read_json_object(request),
    )
    return JSONResponse(content=payload)


@token_required_wandb_router.get("/debug/runs", include_in_schema=False)
async def wandb_debug_runs(
    limit: int = Query(default=100, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
):
    """Return a compact run snapshot for smoke tests and local debugging."""
    service = _service(session)
    return await service.debug_runs_payload(limit=limit)


@token_required_wandb_router.get("/api/v1/wandb/runs/{entity}/{project}/{run_name}/metrics")
async def wandb_run_metrics(
    entity: str,
    project: str,
    run_name: str,
    metric_name: str | None = Query(default=None),
    limit: int = Query(default=10000, ge=1, le=50000),
    offset: int = Query(default=0, ge=0),
    session: AsyncSession = Depends(get_session),
):
    """Return normalized metrics parsed from W&B history rows."""
    service = _service(session)
    payload = await service.metrics_payload(
        entity=entity,
        project=project,
        run_name=run_name,
        metric_name=metric_name,
        limit=limit,
        offset=offset,
    )
    if payload is None:
        raise HTTPException(status_code=404, detail="W&B run not found")
    return payload
