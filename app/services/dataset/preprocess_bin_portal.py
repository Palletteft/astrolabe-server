"""门户「bin 预处理」入队：校验版本 / config / split，写 queued 状态，投递调度任务。

queued 状态写入使用 ``SELECT … FOR UPDATE`` 加行锁，在内存中一次性合并所有
split 的状态后再写回 + commit，保证多 split 场景下的原子性。
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.dataset_preprocess_tokenizers import get_preprocess_tokenizer_preset
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.preprocess_bin_enqueue import enqueue_dataset_preprocess_bin_task
from app.utils.preprocess_artifact_utils import build_preprocess_artifact_key, normalize_preprocess_seq_length
from app.utils.json_utils import get_configs_list_from_all_configs, parse_json_field

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _split_names_for_config(all_configs: Any, config_name: str) -> List[str]:
    cfgs = get_configs_list_from_all_configs(parse_json_field(all_configs))
    for c in cfgs:
        if not isinstance(c, dict):
            continue
        cn = str(c.get("name") or "default").strip() or "default"
        if cn != config_name:
            continue
        out: List[str] = []
        for sp in c.get("splits") or []:
            if isinstance(sp, dict):
                n = str(sp.get("name") or "default").strip() or "default"
                out.append(n)
        return out
    return []


async def _atomic_merge_queued_splits(
    session: AsyncSession,
    version_id: int,
    keys_and_values: List[Tuple[str, Dict[str, Any]]],
) -> None:
    """一次 SELECT FOR UPDATE + 一次 commit 原子写入所有 split 的 queued 状态。"""
    row = (
        await session.execute(
            select(DatasetVersionTb)
            .where(DatasetVersionTb.id == version_id)
            .with_for_update()
        )
    ).scalar_one_or_none()
    if row is None:
        raise ValueError("Version not found during queued-state persist")

    existing = getattr(row, "preprocess_artifacts", None)
    merged: dict = dict(existing) if isinstance(existing, dict) else {}
    for key, value in keys_and_values:
        merged[key] = value
    row.preprocess_artifacts = merged  # type: ignore[assignment]
    session.add(row)
    await session.commit()


async def soft_delete_preprocess_bin_artifact(
    session: AsyncSession,
    *,
    namespace: str,
    name: str,
    version_seq: str,
    cache_key: str,
    deleted_by: str,
) -> Dict[str, Any]:
    """Soft-delete one dataset-level BIN artifact from ``preprocess_artifacts``.

    S3 objects are intentionally not deleted. A soft-deleted row is treated as
    logically removed because all cache matching paths require ``status=ready``.
    """
    ns = namespace.strip()
    repo_name = name.strip()
    vs = version_seq.strip()
    ck = cache_key.strip()
    if not ck:
        raise ValueError("cache_key is required")

    repo_repo = DatasetRepoRepository(session)
    ver_repo = DatasetVersionTbRepository(session)
    repo = await repo_repo.get_by_namespace_repo_name(ns, repo_name)
    if repo is None:
        raise ValueError("Dataset not found")
    version = await ver_repo.get_by_repo_version_seq(repo.id, vs)
    if version is None:
        raise ValueError("Version not found")

    row = (
        await session.execute(
            select(DatasetVersionTb)
            .where(DatasetVersionTb.id == int(version.id))
            .where(DatasetVersionTb.repo_id == int(repo.id))
            .with_for_update()
        )
    ).scalar_one_or_none()
    if row is None:
        raise ValueError("Version not found during delete")

    existing = getattr(row, "preprocess_artifacts", None)
    artifacts: Dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
    artifact = artifacts.get(ck)
    if not isinstance(artifact, dict):
        raise ValueError(f"Preprocess artifact not found: {ck}")

    artifact_kind = str(artifact.get("artifact_kind") or "").strip()
    if artifact_kind and artifact_kind != "compass_sft_l1_cache":
        raise ValueError(f"Unsupported artifact_kind for delete: {artifact_kind}")

    previous_status = str(artifact.get("status") or "").strip().lower() or None
    now = _utc_now_iso()
    if previous_status == "deleted":
        logger.info(
            "[preprocess_bin] soft delete skipped; artifact already deleted "
            "dataset=%s/%s version_seq=%s version_id=%s cache_key=%s deleted_by=%s deleted_at=%s",
            ns,
            repo_name,
            vs,
            int(version.id),
            ck,
            deleted_by,
            artifact.get("deleted_at") or now,
        )
        return {
            "version_id": int(version.id),
            "cache_key": ck,
            "status": "deleted",
            "previous_status": previous_status,
            "deleted_at": str(artifact.get("deleted_at") or now),
            "already_deleted": True,
        }

    if previous_status in {"queued", "running"}:
        raise ValueError(
            f"Cannot delete artifact while preprocessing is {previous_status}. "
            "Please wait until the task finishes."
        )

    updated = dict(artifact)
    updated["status"] = "deleted"
    updated["previous_status"] = previous_status
    updated["deleted_at"] = now
    updated["deleted_by"] = deleted_by
    updated["delete_reason"] = "manual_delete"
    updated["updated_at"] = now
    artifacts[ck] = updated
    row.preprocess_artifacts = artifacts  # type: ignore[assignment]
    session.add(row)
    await session.commit()

    logger.info(
        "[preprocess_bin] soft deleted artifact dataset=%s/%s version_seq=%s version_id=%s "
        "cache_key=%s previous_status=%s deleted_by=%s bin_path=%s idx_path=%s done_path=%s",
        ns,
        repo_name,
        vs,
        int(version.id),
        ck,
        previous_status,
        deleted_by,
        artifact.get("bin_path"),
        artifact.get("idx_path"),
        artifact.get("done_path"),
    )
    return {
        "version_id": int(version.id),
        "cache_key": ck,
        "status": "deleted",
        "previous_status": previous_status,
        "deleted_at": now,
        "already_deleted": False,
    }


async def submit_preprocess_bin_job(
    session: AsyncSession,
    *,
    namespace: str,
    name: str,
    version_seq: str,
    tokenizer_preset: str,
    config_name: str,
    splits: Optional[List[str]],
    seq_length: Optional[int],
    force: bool = False,
    created_by: str,
) -> Tuple[str, int, List[str]]:
    """返回 (task_name, version_id, splits_scheduled)。失败时抛出 ValueError。"""
    preset = get_preprocess_tokenizer_preset(tokenizer_preset)
    if preset is None:
        raise ValueError(f"Unknown tokenizer_preset: {tokenizer_preset!r}")

    ns = namespace.strip()
    repo_name = name.strip()
    vs = version_seq.strip()
    cfg = (config_name or "default").strip() or "default"

    repo_repo = DatasetRepoRepository(session)
    ver_repo = DatasetVersionTbRepository(session)
    repo = await repo_repo.get_by_namespace_repo_name(ns, repo_name)
    if repo is None:
        raise ValueError("Dataset not found")
    version = await ver_repo.get_by_repo_version_seq(repo.id, vs)
    if version is None:
        raise ValueError("Version not found")

    sf = str(getattr(version, "schema_format", "") or "").strip().lower()
    if sf != "openai":
        raise ValueError(
            f"Only OpenAI schema_format is supported for bin preprocessing (got {sf!r})"
        )

    available = _split_names_for_config(version.all_configs, cfg)
    if not available:
        raise ValueError(f"Config not found or has no splits: {cfg!r}")

    if splits is None or len(splits) == 0:
        use_splits = list(available)
    else:
        use_splits = []
        for s in splits:
            sn = str(s).strip() or "default"
            if sn not in available:
                raise ValueError(f"Split not in config {cfg!r}: {sn!r}")
            use_splits.append(sn)

    tp = preset.id
    ts = preset.tokenizer_spec
    resolved_seq_length = normalize_preprocess_seq_length(
        seq_length if seq_length is not None else preset.default_seq_length
    )
    now = _utc_now_iso()

    if not force:
        existing = getattr(version, "preprocess_artifacts", None)
        existing_map: Dict[str, Any] = existing if isinstance(existing, dict) else {}
        ready_keys: List[str] = []
        for sn in use_splits:
            for key, row in existing_map.items():
                if not isinstance(row, dict):
                    continue
                try:
                    row_seq_length = normalize_preprocess_seq_length(row.get("seq_length"))
                except Exception:
                    row_seq_length = None
                st = str(row.get("status") or "").strip().lower()
                impl = str(row.get("impl") or "").strip().lower()
                bin_path = row.get("bin_path")
                idx_path = row.get("idx_path")
                done_path = row.get("done_path")
                if (
                    st == "ready"
                    and impl in {"compass_run_l1_tokenize", "experiment_auto_compass_run_l1_tokenize"}
                    and str(row.get("tokenizer_preset") or "").strip() == tp
                    and str(row.get("config_name") or "").strip() == cfg
                    and str(row.get("split_name") or "").strip() == sn
                    and normalize_preprocess_seq_length(row_seq_length) == resolved_seq_length
                    and isinstance(bin_path, str) and bin_path.strip()
                    and isinstance(idx_path, str) and idx_path.strip()
                    and isinstance(done_path, str) and done_path.strip()
                ):
                    ready_keys.append(key)
        if ready_keys:
            raise ValueError(
                "Already ready (bin/idx exists) for: "
                + ", ".join(sorted(ready_keys))
                + ". Use force=true to re-run."
            )

    queued_entries: List[Tuple[str, Dict[str, Any]]] = []
    for sn in use_splits:
        cache_key = build_preprocess_artifact_key(tp, cfg, sn, resolved_seq_length)
        queued_entries.append((
            cache_key,
            {
                "status": "queued",
                "tokenizer_preset": tp,
                "tokenizer_spec": ts,
                "seq_length": resolved_seq_length,
                "config_name": cfg,
                "split_name": sn,
                "artifact_kind": "compass_sft_l1_cache",
                "impl": "compass_run_l1_tokenize",
                "updated_at": now,
            },
        ))

    await _atomic_merge_queued_splits(session, int(version.id), queued_entries)

    task_name = await enqueue_dataset_preprocess_bin_task(
        version_id=int(version.id),
        repo_id=int(repo.id),
        namespace=ns,
        repo_name=repo_name,
        version_seq=version.version_seq,
        config_name=cfg,
        splits=use_splits,
        tokenizer_preset=tp,
        tokenizer_spec=ts,
        seq_length=resolved_seq_length,
        created_by=created_by,
    )
    return task_name, int(version.id), use_splits
