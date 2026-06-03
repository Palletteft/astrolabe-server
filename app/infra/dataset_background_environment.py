"""共享：哪些部署环境可跑较重的数据集后台任务（SFT 回填、encode 统计等）。"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_DATASET_BACKGROUND_ENV_ALLOWED = frozenset({"test", "live"})
_FORCE_ENABLE_VALUES = frozenset({"1", "true", "yes", "on"})

# 未设置 ``environment``/非 test|live 的进程认领调度任务时使用，与 test/live 永不同值，避免误抢共享库任务。
_SCHEDULER_LOCAL_SENTINEL = "__local__"

_scheduled_task_write_env_tag_warned = False


def scheduler_claim_env_tag() -> str:
    """``task_scheduler`` 认领 ``compass_admin_scheduled_task`` 时使用的 env_tag。

    - 仅当进程环境变量 ``environment`` 为 ``test`` 或 ``live``（大小写不敏感）时返回该值，
      与库内 ``env_tag`` 为 test/live 的任务对齐。
    - 其它情况（未设置、本地 dev 等）返回固定哨兵 ``__local__``，**不会**认领
      ``env_tag`` 为 ``test``/``live`` 的任务，避免本地连测试库时误执行线上后台任务。
    """
    v = (os.environ.get("environment") or "").strip().lower()
    if v in _DATASET_BACKGROUND_ENV_ALLOWED:
        return v
    return _SCHEDULER_LOCAL_SENTINEL


def scheduled_task_write_env_tag() -> str:
    """写入 ``compass_admin_scheduled_task.env_tag``，须与将要执行任务的 test/live 实例一致。

    解析顺序：``environment`` → ``SCHEDULED_TASK_TARGET_ENV``；若仍得不到 test/live，
    则默认 ``test`` 并仅首次打 warning（脚本连测试库入队时可设 ``SCHEDULED_TASK_TARGET_ENV=test`` 消除告警）。
    **live** 集群必须在部署上设置 ``environment=live``，勿依赖默认 test。
    """
    global _scheduled_task_write_env_tag_warned
    v = (os.environ.get("environment") or "").strip().lower()
    if v in _DATASET_BACKGROUND_ENV_ALLOWED:
        return v
    t = (os.environ.get("SCHEDULED_TASK_TARGET_ENV") or "").strip().lower()
    if t in _DATASET_BACKGROUND_ENV_ALLOWED:
        return t
    if not _scheduled_task_write_env_tag_warned:
        logger.warning(
            "scheduled_task_write_env_tag: neither environment nor SCHEDULED_TASK_TARGET_ENV is "
            "test/live; defaulting scheduled task env_tag to 'test'. "
            "For live, set environment=live (or SCHEDULED_TASK_TARGET_ENV=live) on the writer process."
        )
        _scheduled_task_write_env_tag_warned = True
    return "test"


def dataset_background_jobs_allowed_by_environment() -> bool:
    """仅当环境变量 ``environment`` 为 ``test`` 或 ``live``（大小写不敏感）时返回 True。

    本地调试：若未设置 ``environment`` 或设为 ``dev``，默认**不会**写入 encode 调度任务等；
    可临时设置 ``DATASET_BACKGROUND_JOBS_FORCE_ENABLE=1``（勿在生产开启）强制允许。
    """
    force = (os.environ.get("DATASET_BACKGROUND_JOBS_FORCE_ENABLE") or "").strip().lower()
    if force in _FORCE_ENABLE_VALUES:
        return True
    v = (os.environ.get("environment") or "").strip().lower()
    return v in _DATASET_BACKGROUND_ENV_ALLOWED
