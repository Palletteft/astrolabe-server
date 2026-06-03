"""Token 鉴权依赖。"""
import base64
import binascii
import os
from typing import Annotated, Optional

from fastapi import Header, HTTPException, Request

from app.infra.db import AsyncSessionLocal
from app.infra.dataset_role import normalize_dataset_role
from app.repositories.auth import AuthRepository


def _extract_compass_api_key(authorization: str) -> str:
    """Extract Compass API key from Bearer auth or W&B SDK Basic auth."""
    if authorization.startswith("Bearer "):
        return authorization[7:]

    if authorization.startswith("Basic "):
        encoded = authorization[6:].strip()
        try:
            decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=403, detail="Invalid Authorization header format") from exc
        if ":" not in decoded:
            raise HTTPException(status_code=403, detail="Invalid Authorization header format")
        _username, api_key = decoded.split(":", 1)
        if not api_key:
            raise HTTPException(status_code=403, detail="Invalid Authorization header format")
        return api_key

    raise HTTPException(status_code=403, detail="Invalid Authorization header format")


async def require_bearer_auth(
    request: Request,
    authorization: Annotated[Optional[str], Header(alias="Authorization")] = None,
) -> None:
    """
    Token 鉴权依赖。

    支持 Compass 原生 ``Authorization: Bearer <api_key>``，也支持 W&B SDK
    默认发送的 HTTP Basic Auth（username=api，password=<api_key>）。
    校验通过后将 requestor / ais_project_id 挂到 request.state，供上传完成、
    手动同步等接口继续使用。
    """
    if os.environ.get("TESTING") == "1":
        return

    if not authorization:
        raise HTTPException(status_code=403, detail="Missing Compass Api Key")

    token = _extract_compass_api_key(authorization)
    async with AsyncSessionLocal() as session:
        auth_repo = AuthRepository(session)
        auth = await auth_repo.get_by_api_key(token)
        if auth is None:
            raise HTTPException(status_code=403, detail="Invalid token")

        await auth_repo.update_last_used_at(auth.id)
        await session.commit()

        request.state.auth_requestor = auth.requestor
        request.state.auth_ais_project_id = getattr(auth, "ais_project_id", None)
        request.state.auth_role = normalize_dataset_role(getattr(auth, "role", None))
