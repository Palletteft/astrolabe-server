"""encode 统计任务投递到统一调度表 ``compass_admin_scheduled_task``。

``energon_deliver_to_compass`` 完成上传（``metadata_json.delivery_registration``）时由路由调用
``enqueue_encode_metrics``；由 ``task_scheduler`` 轮询认领执行
（见 ``encode_metrics_scheduled_task`` / 注册键 ``encode_metrics.run``）。

满足上述条件并完成 ``complete`` 后写入调度行；``env_tag`` 由 ``scheduled_task_write_env_tag()`` 决定（``test``/``live``），
仅能被对应集群的调度器认领。实际执行 ``encode_metrics.run`` 时仍要求进程 ``environment`` 为 ``test``/``live``
（或 ``DATASET_BACKGROUND_JOBS_FORCE_ENABLE=1``），否则调度行记为失败并在 ``last_error`` 中说明。

``task_name`` 与 SFT 分析任务对齐：``EM-{namespace}-{repo_name}-{version_id}-{config_name}``；
超长时在截断体末尾附加 ``-{sha256(...)[:10]}``，满足 ``task_name`` 128 字符上限且全局唯一。
并发度由环境变量 ``TASK_SCHEDULER_MAX_CONCURRENCY`` 等与全局调度器一致（不再使用每进程 FIFO 单消费者）。
"""
from __future__ import annotations

import hashlib
import logging
import os

from app.infra.db.database import AsyncSessionLocal
from app.infra.dataset_background_environment import scheduled_task_write_env_tag
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.task_scheduler_service import ScheduledTaskService

logger = logging.getLogger(__name__)

_DEFAULT_ENCODE_METRICS_SCHEDULED_TIMEOUT_SEC = 7200
_MAX_SCHEDULED_TASK_NAME_LEN = 128


def encode_metrics_scheduled_task_name(
    *,
    namespace: str,
    repo_name: str,
    version_id: int,
    config_name: str,
) -> str:
    """可读 task_name，与 ``SFT-{ns}-{repo}-{vid}-{cfg}`` 同构；超长时截断 + 短哈希保证唯一。

    ``compass_admin_scheduled_task.task_name`` 最大 128 字符（见模型 ``ScheduledTask``）。
    """
    ns = (namespace or "?").strip().replace("\n", " ").replace("\r", " ")
    rn = (repo_name or "?").strip().replace("\n", " ").replace("\r", " ")
    cn = (config_name or "").strip().replace("\n", " ").replace("\r", " ")
    vid = int(version_id)
    base = f"EM-{ns}-{rn}-{vid}-{cn}"
    if len(base) <= _MAX_SCHEDULED_TASK_NAME_LEN:
        return base
    digest = hashlib.sha256(f"{ns}/{rn}/{vid}/{cn}".encode("utf-8")).hexdigest()[:10]
    suffix = f"-{digest}"
    max_prefix = _MAX_SCHEDULED_TASK_NAME_LEN - len(suffix)
    if max_prefix < 16:
        fallback = f"EM-{vid}-{digest}"
        return fallback[:_MAX_SCHEDULED_TASK_NAME_LEN]
    truncated = base[:max_prefix].rstrip("-")
    return f"{truncated}{suffix}"[:_MAX_SCHEDULED_TASK_NAME_LEN]


async def enqueue_encode_metrics(version_id: int, config_name: str) -> None:
    """写入 / 重置一次性调度任务，由全局调度器执行。"""
    cn = (config_name or "").strip()
    if not cn:
        return

    env_tag = scheduled_task_write_env_tag()
    timeout_seconds = int(
        os.environ.get(
            "ENCODE_METRICS_SCHEDULED_TIMEOUT_SEC",
            str(_DEFAULT_ENCODE_METRICS_SCHEDULED_TIMEOUT_SEC),
        )
    )

    try:
        async with AsyncSessionLocal() as session:
            ver_repo = DatasetVersionTbRepository(session)
            ver = await ver_repo.get_by_id(version_id)
            namespace, repo_name, version_seq, repo_id = "?", "?", None, None
            if ver is not None:
                repo_id = ver.repo_id
                version_seq = ver.version_seq
                repo_repo = DatasetRepoRepository(session)
                repo = await repo_repo.get_by_id(ver.repo_id)
                if repo is not None:
                    namespace, repo_name = repo.namespace, repo.repo_name

            task_name = encode_metrics_scheduled_task_name(
                namespace=namespace,
                repo_name=repo_name,
                version_id=version_id,
                config_name=cn,
            )

            payload = {
                "version_id": version_id,
                "config_name": cn,
                "repo_id": repo_id,
                "namespace": namespace,
                "repo_name": repo_name,
                "version_seq": version_seq,
            }
            svc = ScheduledTaskService(session)
            await svc.submit_task(
                task_name=task_name,
                task_function="encode_metrics.run",
                task_type="dataset_encode_metrics",
                description=f"Encode metrics {namespace}/{repo_name} v{version_id} config={cn}",
                task_payload=payload,
                timeout_seconds=timeout_seconds,
                env_tag=env_tag,
                created_by="system",
            )
            await session.commit()
        logger.info(
            "encode_metrics_task_runner: scheduled task_name=%s version_id=%s config=%s",
            task_name,
            version_id,
            cn,
        )
    except Exception:
        logger.exception(
            "encode_metrics_task_runner: submit_task failed version_id=%s config=%s",
            version_id,
            cn,
        )
