"""通过 Cookie 调用 Compass 鉴权接口获取当前用户信息"""
from typing import Any, Optional

import httpx

from app.infra.config import settings


COMPASS_AUTH_INFO_PATH = "/compass-api/v1/auth/info"


async def get_user_email_from_cookie(cookie: str) -> Optional[str]:
    """
    将 Cookie 放到请求头，请求 GET {compass_base_url}/compass-api/v1/auth/info，
    解析返回中的 data.user.email 作为当前用户邮箱（requestor）。
    若请求失败或 retcode != 0 或无 email，返回 None。
    """
    url = f"{settings.compass_base_url.rstrip('/')}{COMPASS_AUTH_INFO_PATH}"
    print("url=", url)
    headers = {"Cookie": cookie}
    print(headers)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            body: dict = resp.json()
    except (httpx.HTTPError, ValueError) as _:
        return None
    if body.get("retcode") != 0:
        return None
    data: Optional[dict] = body.get("data")
    if not data or not isinstance(data, dict):
        return None
    user: Optional[dict] = data.get("user")
    if not user or not isinstance(user, dict):
        return None
    email: Any = user.get("email")
    if not email or not isinstance(email, str):
        return None
    return email.strip() or None
