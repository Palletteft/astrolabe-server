"""摘要定时任务 — 注册到 task_registry，由 task_scheduler 自动调用。"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from app.infra.db import AsyncSessionLocal
from app.services.digests.digest_service import DigestService
from app.services.task_registry import register_task

logger = logging.getLogger(__name__)


@register_task("digest.generate_daily", description="每日个人活动摘要生成")
async def generate_daily_task(payload: Optional[Dict[str, Any]] = None) -> None:
    """定时任务入口：为所有活跃用户生成当天的日报。"""
    logger.info("digest.generate_daily: starting")
    async with AsyncSessionLocal() as session:
        service = DigestService(session)
        count = await service.generate_all_daily()
    logger.info("digest.generate_daily: completed, generated %d digests", count)


@register_task("digest.generate_weekly", description="每周团队活动摘要生成")
async def generate_weekly_task(payload: Optional[Dict[str, Any]] = None) -> None:
    """定时任务入口：为所有团队生成本周周报。"""
    logger.info("digest.generate_weekly: starting")
    async with AsyncSessionLocal() as session:
        service = DigestService(session)
        count = await service.generate_all_weekly()
    logger.info("digest.generate_weekly: completed, generated %d digests", count)
