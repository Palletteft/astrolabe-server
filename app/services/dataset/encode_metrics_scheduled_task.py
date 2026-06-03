"""encode_metrics 接入统一任务调度（compass_admin_scheduled_task）。"""
from __future__ import annotations

import asyncio
import logging
import traceback
from typing import Any, Dict, Optional

from app.infra.dataset_background_environment import dataset_background_jobs_allowed_by_environment
from app.infra.db.database import AsyncSessionLocal
from app.services.dataset.encode_metrics_job import (
    persist_encode_metrics_task_status_session,
    run_encode_metrics_for_version_config,
)
from app.services.task_registry import register_task

logger = logging.getLogger(__name__)


@register_task(
    "encode_metrics.run",
    description="上传完成后异步抽样 Parquet 并写入 data_verify_report[config].encode_metrics",
)
async def run_encode_metrics_scheduled_task(payload: Optional[Dict[str, Any]] = None) -> None:
    if not payload:
        logger.error("[encode_metrics] task invoked without payload")
        return

    version_id = payload.get("version_id")
    config_name = (payload.get("config_name") or "").strip()
    if not version_id or not config_name:
        logger.error("[encode_metrics] payload missing version_id or config_name: %s", payload)
        return

    if not dataset_background_jobs_allowed_by_environment():
        # 交给调度器记 failed + last_error；不入库改 metadata，避免把「未在非 test/live 执行」当成数据集任务失败
        raise ValueError(
            "encode_metrics.run not executed: environment must be test or live "
            "(case-insensitive), or set DATASET_BACKGROUND_JOBS_FORCE_ENABLE=1 for local debugging."
        )

    try:
        async with AsyncSessionLocal() as session:
            await run_encode_metrics_for_version_config(session, int(version_id), config_name)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception(
            "[encode_metrics] job failed version_id=%s config=%s",
            version_id,
            config_name,
        )
        try:
            async with AsyncSessionLocal() as persist_session:
                await persist_encode_metrics_task_status_session(
                    persist_session,
                    int(version_id),
                    config_name,
                    "failed",
                    f"{traceback.format_exc()}"[:8000],
                )
        except Exception:
            logger.exception(
                "[encode_metrics] failed to persist task error status version_id=%s config=%s",
                version_id,
                config_name,
            )
