"""Prompt 管理 + Playground API"""
import json
import logging
import re
from typing import Any, Dict, List, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.config import settings
from app.infra.db import get_session
from app.infra.db.models.dq_prompt_version import DqPromptVersion
from app.repositories.dq_prompt_version_repository import DqPromptVersionRepository
from app.schemas.data_quality import (
    CreatePromptVersionRequest,
    UpdatePromptVersionRequest,
    PromptVersionDetail,
    PromptVersionDetailResponse,
    PromptVersionItem,
    PromptVersionListResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/prompts", tags=["Prompts"])


# ── Prompt CRUD (mirrors /data-quality/prompts, new canonical path) ───────────

@router.get("", response_model=PromptVersionListResponse)
async def list_prompts(
    project_id: Optional[int] = None,
    scene: Optional[int] = None,
    session: AsyncSession = Depends(get_session),
) -> PromptVersionListResponse:
    repo = DqPromptVersionRepository(session)
    items = await repo.list_all(project_id=project_id)
    # Filter by scene if provided
    if scene is not None:
        items = [i for i in items if i.scene == scene]
    return PromptVersionListResponse(
        code=0, message="success",
        data=[PromptVersionItem.model_validate(i) for i in items],
    )


@router.get("/{prompt_id}", response_model=PromptVersionDetailResponse)
async def get_prompt(prompt_id: int, session: AsyncSession = Depends(get_session)):
    repo = DqPromptVersionRepository(session)
    obj = await repo.get_by_id(prompt_id)
    if obj is None:
        raise HTTPException(status_code=404, detail="Prompt version not found")
    return PromptVersionDetailResponse(
        code=0, message="success",
        data=PromptVersionDetail.model_validate(obj),
    )


@router.post("", response_model=PromptVersionDetailResponse)
async def create_prompt(body: CreatePromptVersionRequest, session: AsyncSession = Depends(get_session)):
    repo = DqPromptVersionRepository(session)
    obj = DqPromptVersion(
        project_id=body.project_id,
        prompt_id=body.prompt_id,
        scene=body.scene,
        version=body.version,
        name=body.name,
        description=body.description,
        system_prompt=body.system_prompt,
        user_prompt=body.user_prompt,
        tools=body.tools,
        is_active=0,
    )
    created = await repo.create(obj)
    return PromptVersionDetailResponse(
        code=0, message="success",
        data=PromptVersionDetail.model_validate(created),
    )


@router.put("/{prompt_id}", response_model=PromptVersionDetailResponse)
async def update_prompt(prompt_id: int, body: UpdatePromptVersionRequest, session: AsyncSession = Depends(get_session)):
    repo = DqPromptVersionRepository(session)
    obj = await repo.get_by_id(prompt_id)
    if obj is None:
        raise HTTPException(status_code=404, detail="Prompt version not found")
    if obj.is_active == 1:
        raise HTTPException(status_code=400, detail="Published prompt version cannot be modified")
    fields = body.model_dump(exclude_none=True)
    updated = await repo.update(prompt_id, **fields)
    return PromptVersionDetailResponse(
        code=0, message="success",
        data=PromptVersionDetail.model_validate(updated),
    )


@router.put("/{prompt_id}/activate", response_model=PromptVersionDetailResponse)
async def activate_prompt(prompt_id: int, session: AsyncSession = Depends(get_session)):
    repo = DqPromptVersionRepository(session)
    obj = await repo.activate(prompt_id)
    if obj is None:
        raise HTTPException(status_code=404, detail="Prompt version not found")
    return PromptVersionDetailResponse(
        code=0, message="success",
        data=PromptVersionDetail.model_validate(obj),
    )


# ── Playground ────────────────────────────────────────────────────────────────

class PlaygroundRunRequest(BaseModel):
    model: str = Field(description="Model name, e.g. gpt-4o")
    system_prompt: str = Field(description="System prompt text")
    user_prompt: str = Field(description="User prompt template, may contain {variable} placeholders")
    variables: Dict[str, str] = Field(default_factory=dict, description="Variables to substitute into user_prompt")
    tools: Optional[List[Any]] = Field(default=None, description="Function calling tools array")
    temperature: float = Field(default=0, ge=0, le=2)
    max_tokens: int = Field(default=4096, ge=1, le=32768)
    image_base64: Optional[str] = Field(default=None, description="Base64 encoded image data")
    image_media_type: str = Field(default="image/jpeg", description="Image MIME type")


def _needs_provider_header(model: str) -> bool:
    m = model.lower()
    if m.startswith("compass"):
        return False
    if m.startswith("qwen") and not m.startswith("qwen3"):
        return False
    return True


@router.post("/playground/run")
async def playground_run(body: PlaygroundRunRequest):
    """Run a prompt against LLM gateway chat completions (non-streaming)."""
    import time

    # Substitute variables
    rendered = body.user_prompt
    for key, value in body.variables.items():
        rendered = rendered.replace(f"{{{key}}}", value)

    # Build messages
    if body.image_base64:
        user_content: list[dict] = [
            {"type": "image_url", "image_url": {"url": f"data:{body.image_media_type};base64,{body.image_base64}"}},
            {"type": "text", "text": rendered},
        ]
    else:
        user_content = rendered  # type: ignore[assignment]
    messages: list[dict] = [
        {"role": "system", "content": body.system_prompt},
        {"role": "user", "content": user_content},
    ]

    # Build request body — gpt-5+ uses max_completion_tokens instead of max_tokens
    token_key = "max_completion_tokens" if body.model.lower().startswith("gpt-5") else "max_tokens"
    req_body: dict = {
        "model": body.model,
        "messages": messages,
        token_key: body.max_tokens,
    }
    if body.tools:
        req_body["tools"] = body.tools
        # Auto tool_choice for first tool (handles both wrapped and flat formats)
        if isinstance(body.tools, list) and body.tools:
            first_tool = body.tools[0]
            if isinstance(first_tool, dict):
                tool_name = (
                    first_tool.get("function", {}).get("name")
                    or first_tool.get("name")
                    or ""
                )
                if tool_name:
                    req_body["tool_choice"] = {
                        "type": "function",
                        "function": {"name": tool_name},
                    }

    # Headers
    headers: dict = {
        "Authorization": f"Bearer {settings.llm_gateway_api_key}",
        "Content-Type": "application/json",
    }
    if _needs_provider_header(body.model):
        headers["Provider"] = "OpenAI"

    # Call gateway
    logger.info("[playground] Request body: %s", json.dumps(req_body, ensure_ascii=False, default=str))
    start_time = time.time()
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{settings.llm_gateway_base_url}/chat/completions",
            headers=headers,
            json=req_body,
        )
    elapsed_ms = round((time.time() - start_time) * 1000)
    logger.info("[playground] Response status=%d body=%s", resp.status_code, resp.text[:2000])

    if resp.status_code != 200:
        return {
            "code": -1,
            "message": f"Gateway returned {resp.status_code}",
            "data": {"error": resp.text[:1000], "elapsed_ms": elapsed_ms},
        }

    gateway_response = resp.json()
    usage = gateway_response.get("usage", {})

    # Calculate price
    price = None
    try:
        pricing_resp = await _calculate_price(body.model, usage, headers)
        price = pricing_resp
    except Exception as e:
        logger.warning("Failed to calculate price: %s", e)

    return {
        "code": 0,
        "message": "success",
        "data": {
            "response": gateway_response,
            "rendered_prompt": rendered,
            "usage": usage,
            "price": price,
            "elapsed_ms": elapsed_ms,
        },
    }


async def _calculate_price(model: str, usage: dict, headers: dict) -> Optional[dict]:
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            f"{settings.llm_gateway_base_url}/pricing/tokens",
            headers=headers,
            json={"model": model, "usage": usage},
        )
        if resp.status_code == 200:
            return resp.json()
    return None
