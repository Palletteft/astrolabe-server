"""将「bin 预处理」任务写入 ``compass_admin_scheduled_task``（与 SFT / encode 统计同调度器）。"""
from __future__ import annotations

import hashlib
import logging
from typing import Any, Dict, List, Optional

from app.infra.db import AsyncSessionLocal
from app.infra.dataset_background_environment import scheduler_claim_env_tag
from app.services.task_scheduler_service import ScheduledTaskService

logger = logging.getLogger(__name__)

_MAX_SCHEDULED_TASK_NAME_LEN = 128


def preprocess_bin_scheduled_task_name(
    *,
    namespace: str,
    repo_name: str,
    version_id: int,
    config_name: str,
    tokenizer_preset: str,
    seq_length: Optional[int],
) -> str:
    """满足 task_name ≤128；过长时截断前缀并附加短哈希。"""
    ns = (namespace or "?").strip().replace("\n", " ").replace("\r", " ")
    rn = (repo_name or "?").strip().replace("\n", " ").replace("\r", " ")
    cn = (config_name or "").strip().replace("\n", " ").replace("\r", " ")
    tp = (tokenizer_preset or "").strip().replace("\n", " ").replace("\r", " ")
    seq = f"seq{int(seq_length)}" if seq_length is not None else "seq-default"
    vid = int(version_id)
    base = f"BINP-{ns}-{rn}-{vid}-{cn}-{tp}-{seq}"
    if len(base) <= _MAX_SCHEDULED_TASK_NAME_LEN:
        return base
    digest = hashlib.sha256(f"{ns}/{rn}/{vid}/{cn}/{tp}/{seq}".encode("utf-8")).hexdigest()[:10]
    suffix = f"-{digest}"
    max_prefix = _MAX_SCHEDULED_TASK_NAME_LEN - len(suffix)
    if max_prefix < 16:
        return f"BINP-{vid}-{digest}"[:_MAX_SCHEDULED_TASK_NAME_LEN]
    truncated = base[:max_prefix].rstrip("-")
    return f"{truncated}{suffix}"[:_MAX_SCHEDULED_TASK_NAME_LEN]


async def enqueue_dataset_preprocess_bin_task(
    *,
    version_id: int,
    repo_id: int,
    namespace: str,
    repo_name: str,
    version_seq: Optional[str],
    config_name: str,
    splits: List[str],
    tokenizer_preset: str,
    tokenizer_spec: str,
    seq_length: Optional[int],
    created_by: str,
    timeout_seconds: int = 3600,
) -> str:
    """写入调度表并 commit。返回 task_name。"""
    # Bin preprocess should be runnable in local/dev too, so align the written env_tag
    # with the current scheduler claim tag instead of requiring raw environment=test/live.
    env_tag = scheduler_claim_env_tag()
    task_name = preprocess_bin_scheduled_task_name(
        namespace=namespace,
        repo_name=repo_name,
        version_id=version_id,
        config_name=config_name,
        tokenizer_preset=tokenizer_preset,
        seq_length=seq_length,
    )
    payload: Dict[str, Any] = {
        "version_id": version_id,
        "repo_id": repo_id,
        "namespace": namespace,
        "repo_name": repo_name,
        "version_seq": version_seq,
        "config_name": config_name,
        "splits": splits,
        "tokenizer_preset": tokenizer_preset,
        "tokenizer_spec": tokenizer_spec,
        "seq_length": seq_length,
    }
    async with AsyncSessionLocal() as session:
        svc = ScheduledTaskService(session)
        await svc.submit_task(
            task_name=task_name,
            task_function="dataset_preprocess_bin.run",
            task_type="dataset_preprocess_bin",
            description=(
                f"Preprocess bin {namespace}/{repo_name} v{version_id} "
                f"cfg={config_name} preset={tokenizer_preset} seq={seq_length or 'default'}"
            ),
            task_payload=payload,
            timeout_seconds=timeout_seconds,
            env_tag=env_tag,
            created_by=created_by,
            skip_if_succeeded=False,
        )
        await session.commit()
    logger.info(
        "enqueue_dataset_preprocess_bin_task: task_name=%s version_id=%s config=%s splits=%s preset=%s seq_length=%s",
        task_name,
        version_id,
        config_name,
        splits,
        tokenizer_preset,
        seq_length,
    )
    return task_name
