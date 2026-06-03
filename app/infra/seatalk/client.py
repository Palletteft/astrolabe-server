"""SeaTalk Open Platform HTTP 客户端"""
import asyncio
import logging
import time
from typing import Optional

import httpx

from app.infra.config import settings

logger = logging.getLogger(__name__)

_SEATALK_API_BASE = "https://openapi.seatalk.io"
_TOKEN_EXPIRE_SECONDS = 7200
_TOKEN_REFRESH_BUFFER = 60  # 提前 60s 刷新


class SeaTalkClientError(Exception):
    """SeaTalk API 调用异常"""

    def __init__(self, message: str, status_code: Optional[int] = None, body: object = None):
        self.message = message
        self.status_code = status_code
        self.body = body
        super().__init__(message)


class SeaTalkClient:
    """SeaTalk Open Platform 客户端（发消息、获取 access token）"""

    def __init__(self, app_id: Optional[str] = None, app_secret: Optional[str] = None):
        self._app_id = app_id
        self._app_secret = app_secret
        self._access_token: Optional[str] = None
        self._token_expires_at: float = 0.0
        self._token_lock = asyncio.Lock()

    def _is_token_valid(self) -> bool:
        return (
            self._access_token is not None
            and time.monotonic() < self._token_expires_at - _TOKEN_REFRESH_BUFFER
        )

    async def get_app_access_token(self) -> str:
        """获取 app access token，带内存缓存（7200s 过期，提前 60s 刷新）"""
        if self._is_token_valid():
            return self._access_token  # type: ignore[return-value]

        async with self._token_lock:
            # double-check after acquiring lock
            if self._is_token_valid():
                return self._access_token  # type: ignore[return-value]

            url = f"{_SEATALK_API_BASE}/auth/app_access_token"
            app_id = self._app_id or settings.seatalk_app_id
            app_secret = self._app_secret or settings.seatalk_app_secret
            payload = {
                "app_id": app_id,
                "app_secret": app_secret,
            }
            logger.info("SeaTalk: refreshing app_access_token (app_id=%s)", app_id)
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(url, json=payload)

            if resp.status_code != 200:
                raise SeaTalkClientError(
                    f"get_app_access_token failed: HTTP {resp.status_code}",
                    status_code=resp.status_code,
                    body=resp.text,
                )

            data = resp.json()
            token = data.get("app_access_token")
            if not token:
                raise SeaTalkClientError(
                    "get_app_access_token: missing app_access_token in response",
                    body=data,
                )

            self._access_token = token
            self._token_expires_at = time.monotonic() + _TOKEN_EXPIRE_SECONDS
            logger.info("SeaTalk: app_access_token refreshed successfully")
            return self._access_token

    async def get_employee_code_by_email(self, email: str) -> str | None:
        """根据邮箱查询 SeaTalk employee_code，找不到返回 None"""
        token = await self.get_app_access_token()
        url = f"{_SEATALK_API_BASE}/contacts/v2/get_employee_code_with_email"
        payload = {"emails": [email]}
        headers = {"Authorization": f"Bearer {token}"}
        logger.info("SeaTalk: looking up employee_code for email=%s", email)
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code != 200:
            logger.warning(
                "SeaTalk: get_employee_code_with_email failed: HTTP %s body=%s",
                resp.status_code,
                resp.text,
            )
            return None

        data = resp.json()
        logger.info("SeaTalk: get_employee_code response: %s", data)
        results = data.get("results") or data.get("employees") or []
        if results and isinstance(results, list):
            return results[0].get("employee_code")
        return None

    async def send_message_to_bot_user(self, employee_code: str, text: str) -> None:
        """向 SeaTalk 用户发送单聊文本消息"""
        token = await self.get_app_access_token()
        url = f"{_SEATALK_API_BASE}/messaging/v2/single_chat"
        payload = {
            "employee_code": employee_code,
            "message": {
                "tag": "text",
                "text": {"content": text},
            },
        }
        headers = {"Authorization": f"Bearer {token}"}
        logger.info("SeaTalk: sending message to employee_code=%s", employee_code)
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code != 200:
            raise SeaTalkClientError(
                f"send_message_to_bot_user failed: HTTP {resp.status_code}",
                status_code=resp.status_code,
                body=resp.text,
            )
        logger.info("SeaTalk: message sent to employee_code=%s", employee_code)

    async def send_message_to_group(
        self,
        text: str,
        group_id: Optional[str] = None,
    ) -> None:
        """向 SeaTalk 群组发送文本消息。

        Args:
            text: 消息内容
            group_id: 群组 ID，默认使用 settings 中配置的通知群
        """
        token = await self.get_app_access_token()
        gid = group_id or settings.seatalk_notification_group_id
        url = f"{_SEATALK_API_BASE}/messaging/v2/group_chat"
        payload = {
            "group_id": gid,
            "message": {
                "tag": "text",
                "text": {"content": text},
            },
        }
        headers = {"Authorization": f"Bearer {token}"}
        logger.info("SeaTalk: sending group message to group_id=%s", gid)
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code != 200:
            raise SeaTalkClientError(
                f"send_message_to_group failed: HTTP {resp.status_code}",
                status_code=resp.status_code,
                body=resp.text,
            )
        logger.info("SeaTalk: group message sent to group_id=%s", gid)

    async def send_message_to_group_thread(
        self,
        text: str,
        group_id: str,
        thread_id: str,
    ) -> None:
        """向 SeaTalk 群组的指定 thread 中回复文本消息。"""
        token = await self.get_app_access_token()
        url = f"{_SEATALK_API_BASE}/messaging/v2/group_chat"
        payload = {
            "group_id": group_id,
            "message": {
                "tag": "text",
                "text": {"format": 2, "content": text},
                "thread_id": thread_id,
            },
        }
        headers = {"Authorization": f"Bearer {token}"}
        logger.info("SeaTalk: sending thread reply to group_id=%s thread_id=%s", group_id, thread_id)
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code != 200:
            raise SeaTalkClientError(
                f"send_message_to_group_thread failed: HTTP {resp.status_code}",
                status_code=resp.status_code,
                body=resp.text,
            )
        logger.info("SeaTalk: thread reply sent to group_id=%s thread_id=%s", group_id, thread_id)


# 模块级单例
seatalk_client = SeaTalkClient()  # 查询 bot（contacts API）

# GPU Monitor Bot 专用实例（webhook 回调用）
gpu_monitor_bot_client = SeaTalkClient(
    app_id="NjUxNjQ4MzQxNjA5",
    app_secret="jb1tgybVoMxss0OmKuHKV2bxnOOR3dIy",
)
