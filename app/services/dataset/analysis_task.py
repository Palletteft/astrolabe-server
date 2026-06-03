"""Scheduled task entry point for the dataset analysis pipeline.

Registered as ``dataset_analysis.run`` in the task registry. The scheduler
invokes this with a JSON payload containing version/config/split info.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from app.services.task_registry import register_task

logger = logging.getLogger(__name__)


@register_task(
    "dataset_analysis.run",
    description="Run applicable dataset analyzers (SFT stats, language detection, …) for a version+config+split",
)
async def run_dataset_analysis_task(payload: Optional[Dict[str, Any]] = None) -> None:
    if not payload:
        logger.error("[dataset_analysis] task invoked without payload — nothing to do")
        return

    version_id = payload.get("version_id")
    config_name = payload.get("config_name", "default")
    splits = payload.get("splits") or []
    namespace = payload.get("namespace", "?")
    repo_name = payload.get("repo_name", "?")

    if not version_id:
        logger.error("[dataset_analysis] payload missing version_id: %s", payload)
        return

    logger.info(
        "[dataset_analysis] START %s/%s version_id=%s config=%s splits=%s",
        namespace, repo_name, version_id, config_name, splits,
    )
    task_start = time.monotonic()

    from app.services.dataset.analysis.pipeline import run_analysis_pipeline

    for split_name in splits:
        try:
            await run_analysis_pipeline(
                version_id=version_id,
                config_name=config_name,
                split_name=split_name,
            )
        except Exception:
            logger.exception(
                "[dataset_analysis] pipeline FAILED version_id=%s config=%s split=%s",
                version_id, config_name, split_name,
            )

    total_elapsed = time.monotonic() - task_start
    logger.info(
        "[dataset_analysis] FINISH %s/%s version_id=%s config=%s: %d split(s) in %.1fs",
        namespace, repo_name, version_id, config_name, len(splits), total_elapsed,
    )


@register_task(
    "dataset_language_detection.run",
    description="Run FastText language detection only for a version+config+split",
)
async def run_language_detection_task(payload: Optional[Dict[str, Any]] = None) -> None:
    if not payload:
        logger.error("[lang_detect] task invoked without payload — nothing to do")
        return

    version_id = payload.get("version_id")
    config_name = payload.get("config_name", "default")
    splits = payload.get("splits") or []
    namespace = payload.get("namespace", "?")
    repo_name = payload.get("repo_name", "?")

    if not version_id:
        logger.error("[lang_detect] payload missing version_id: %s", payload)
        return

    logger.info(
        "[lang_detect] START %s/%s version_id=%s config=%s splits=%s",
        namespace, repo_name, version_id, config_name, splits,
    )
    task_start = time.monotonic()

    from app.services.dataset.analysis.pipeline import run_analysis_pipeline

    for split_name in splits:
        try:
            await run_analysis_pipeline(
                version_id=version_id,
                config_name=config_name,
                split_name=split_name,
                only_analyzers=["fasttext_language"],
            )
        except Exception:
            logger.exception(
                "[lang_detect] pipeline FAILED version_id=%s config=%s split=%s",
                version_id, config_name, split_name,
            )

    total_elapsed = time.monotonic() - task_start
    logger.info(
        "[lang_detect] FINISH %s/%s version_id=%s: %d split(s) in %.1fs",
        namespace, repo_name, version_id, len(splits), total_elapsed,
    )
