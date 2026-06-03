import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import httpx

from app.infra.db import get_session
from app.infra.db.models.evaluate_task import EvaluateTask
from app.infra.db.models.model_version import ModelVersion

logger = logging.getLogger(__name__)

no_auth_inference_proxy_router = APIRouter(prefix="/api/v1/inference_proxy", tags=["InferenceProxy"])


@no_auth_inference_proxy_router.api_route(
    "/{task_id}/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE"],
    summary="推理服务代理",
    description="将请求转发到 task 对应的内网推理服务，供 aenv 等外网环境调用。",
)
async def inference_proxy(
    task_id: int,
    path: str,
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    stmt = select(EvaluateTask).where(EvaluateTask.id == task_id)
    result = await session.execute(stmt)
    task = result.scalars().first()
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    model_ip = ""
    if task.model_version_id:
        mv_stmt = select(ModelVersion).where(ModelVersion.id == task.model_version_id)
        mv_result = await session.execute(mv_stmt)
        mv = mv_result.scalars().first()
        if mv and mv.model_ip:
            model_ip = mv.model_ip

    if not model_ip:
        raise HTTPException(status_code=502, detail=f"No model_ip for task {task_id}")

    if not model_ip.startswith(("http://", "https://")):
        model_ip = f"http://{model_ip}"

    target_url = f"{model_ip}/{path}"
    body = await request.body()
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "transfer-encoding")
    }

    async with httpx.AsyncClient(timeout=300) as client:
        resp = await client.request(
            method=request.method,
            url=target_url,
            content=body,
            headers=headers,
        )

    return Response(
        content=resp.content,
        status_code=resp.status_code,
        headers={k: v for k, v in resp.headers.items() if k.lower() not in ("transfer-encoding", "content-encoding", "content-length")},
        media_type=resp.headers.get("content-type"),
    )
