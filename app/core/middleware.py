import contextvars
import json
import logging
import time
import uuid
from typing import Optional

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.routing import Match

logger = logging.getLogger("app.middleware.logging")

# 需要记录请求/响应内容的路由 tag
LOG_IO_TAG = "log_io"

request_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "request_id", default=None
)


def get_request_id(request: Request) -> Optional[str]:
    return getattr(request.state, "request_id", None)


def get_request_id_from_context() -> Optional[str]:
    return request_id_var.get()


def _should_log_io(request: Request) -> bool:
    """检查当前请求匹配的路由是否带有 log_io tag"""
    for route in request.app.routes:
        match, _ = route.matches(request.scope)
        if match == Match.FULL:
            route_tags = getattr(route, "tags", None) or []
            if LOG_IO_TAG in route_tags:
                return True
    return False


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # 生成或获取 request ID
        # 优先使用客户端传入的 X-Request-ID，如果没有则生成新的
        request_id = request.headers.get("X-Request-ID")
        if not request_id:
            request_id = str(uuid.uuid4())

        # 将 request ID 存储到 request.state 中，方便在应用的其他地方访问
        request.state.request_id = request_id
        token = request_id_var.set(request_id)

        # 记录请求开始时间
        start_time = time.time()

        # 判断是否需要记录 IO
        log_io = _should_log_io(request)

        # 记录请求内容
        if log_io:
            body = await request.body()
            body_text = body.decode("utf-8", errors="replace") if body else ""
            logger.info(
                "[%s] --> %s %s body=%s",
                request_id, request.method, request.url.path, body_text,
            )

        # 处理请求
        response = await call_next(request)

        # 计算处理耗时
        process_time = time.time() - start_time

        # 记录响应内容（SSE 流式响应跳过 body 消费，避免阻塞推送）
        # 用 Content-Type header 判断，比 response.media_type 更可靠
        # （call_next 返回的包装 Response 不一定携带 media_type 属性）
        content_type = response.headers.get("content-type", "")
        is_sse = "text/event-stream" in content_type
        if log_io and not is_sse:
            # 读取响应 body
            response_body = b""
            async for chunk in response.body_iterator:
                response_body += chunk
            response_text = response_body.decode("utf-8", errors="replace")
            logger.info(
                "[%s] <-- %s %s %s %.4fs body=%s",
                request_id, request.method, request.url.path,
                response.status_code, process_time, response_text,
            )
            # 重建响应（body_iterator 已被消费）
            response = Response(
                content=response_body,
                status_code=response.status_code,
                headers=dict(response.headers),
                media_type=response.media_type,
            )
        elif log_io and is_sse:
            logger.info(
                "[%s] <-- %s %s %s %.4fs [SSE stream, body not logged]",
                request_id, request.method, request.url.path,
                response.status_code, process_time,
            )

        # 添加响应头
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = f"{process_time:.4f}"

        request_id_var.reset(token)
        return response
