"""FastAPI应用主入口"""
import logging
import os
from logging.handlers import RotatingFileHandler
from contextlib import asynccontextmanager
from fastapi import FastAPI, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
os.makedirs(_LOG_DIR, exist_ok=True)

_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

_file_handler = RotatingFileHandler(
    os.path.join(_LOG_DIR, "app.log"),
    maxBytes=50 * 1024 * 1024,  # 50 MB per file
    backupCount=5,
    encoding="utf-8",
)
_file_handler.setFormatter(_fmt)

_console_handler = logging.StreamHandler()
_console_handler.setFormatter(_fmt)

logging.basicConfig(
    level=logging.DEBUG,
    handlers=[_console_handler, _file_handler],
)

import asyncio

from app.infra.config import settings
from app.infra.db import init_db, close_db
from app.routers.api import api_router
from app.core.middleware import RequestContextMiddleware
from app.core.exceptions import (
    AppException,
    http_exception_handler,
    validation_exception_handler,
    app_exception_handler,
    global_exception_handler
)
from app.services.inference_service import start_inference_cleanup_loop
from app.services.data_quality.eval_task_service import start_dq_batch_poll_loop
from app.services.dataset.hive_sync_service import start_hive_sync_loop
from app.services.task_scheduler import start_task_scheduler_loop


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    await init_db()
    cleanup_task = asyncio.create_task(start_inference_cleanup_loop())
    dq_poll_task = asyncio.create_task(start_dq_batch_poll_loop())
    hive_sync_task = asyncio.create_task(start_hive_sync_loop())
    task_scheduler_task = asyncio.create_task(start_task_scheduler_loop())

    def _on_scheduler_done(fut: asyncio.Task) -> None:
        if fut.cancelled():
            return
        exc = fut.exception()
        if exc is not None:
            logging.getLogger(__name__).critical(
                "task_scheduler_task DIED with exception: %s", exc, exc_info=exc,
            )
        else:
            logging.getLogger(__name__).critical(
                "task_scheduler_task exited unexpectedly with no exception (returned normally)",
            )

    task_scheduler_task.add_done_callback(_on_scheduler_done)
    yield
    task_scheduler_task.cancel()
    cleanup_task.cancel()
    dq_poll_task.cancel()
    hive_sync_task.cancel()
    try:
        await task_scheduler_task
    except asyncio.CancelledError:
        pass
    await close_db()


# 创建FastAPI应用
app = FastAPI(
    title=settings.app_name,
    description="Astrolabe Server",
    version="0.1.0",
    debug=settings.debug,
    lifespan=lifespan,
)

# 注册 CORS 中间件（必须最先添加，这样它会最先处理请求）
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# 注册其他中间件（注意：后注册的中间件先执行）
app.add_middleware(RequestContextMiddleware)

# 注册异常处理器
app.add_exception_handler(StarletteHTTPException, http_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(AppException, app_exception_handler)
app.add_exception_handler(Exception, global_exception_handler)

# 注册API路由
app.include_router(api_router)

# 注册根路径和健康检查
@app.get("/")
async def root():
    """根路径"""
    return {
        "message": "Welcome to Astrolabe Server",
        "version": "0.1.0",
        "docs": "/astrolabe/docs"
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy"}


@app.get("/astrolabe/health")
async def astrolabe_health_check():
    """部署健康检查"""
    return {"status": "healthy"}
