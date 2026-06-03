"""上传完成后异步写入 ``data_verify_report[config]['encode_metrics']``。"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import traceback
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.database import AsyncSessionLocal
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.encode_metrics_sampling import (
    compute_encode_aggregate_from_parquet,
    find_config_by_name,
    parquet_uris_from_config,
)
from app.services.encode_metrics import METRICS_SCHEMA_VERSION
from app.utils.json_utils import parse_json_field

logger = logging.getLogger(__name__)

# 写入 metadata_json：按 config 记录 encode 统计异步任务状态与错误（供门户/排障）
ENCODE_METRICS_TASKS_META_KEY = "encode_metrics_tasks"

_AGGREGATE_SCALAR_KEYS = (
    "avg_seq_len",
    "avg_text_str_length",
    "avg_image_tokens",
    "sum_image_tokens",
    "sum_text_token_positions",
    "sum_image_token_positions",
    "avg_text_token_ratio",
    "avg_text_token_len",
    "avg_text_token_len_with_loss",
    "avg_text_token_len_without_loss",
    "avg_image_token_len_with_loss",
    "avg_image_token_len_without_loss",
)


def _coerce_float(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and v.strip():
        try:
            return float(v.strip())
        except ValueError:
            return None
    return None


def _coerce_int(v: Any) -> Optional[int]:
    f = _coerce_float(v)
    if f is None:
        return None
    return int(round(f))


def _normalize_histogram_keys(raw: Dict[Any, Any]) -> Optional[Dict[int, int]]:
    out: Dict[int, int] = {}
    for k, v in raw.items():
        try:
            if isinstance(k, int):
                ik = k
            else:
                s = str(k).strip()
                ik = int(s) if s.lstrip("-").isdigit() else int(float(s))
            iv = int(_coerce_float(v) or 0)
            out[ik] = iv
        except (ValueError, TypeError):
            continue
    return out or None


def build_aggregate_from_data_verify_bucket(bucket: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    从 ``data_verify_report`` 子集已有扁平字段推导 aggregate（Parquet 抽样失败时的兜底）。
    """
    out: Dict[str, Any] = {"schema_version": METRICS_SCHEMA_VERSION}

    ts = _coerce_int(bucket.get("total_samples"))
    if ts is None:
        ts = _coerce_int(bucket.get("dataset_total_rows"))
    if ts is not None:
        out["total_samples"] = ts

    for k in _AGGREGATE_SCALAR_KEYS:
        if k not in bucket:
            continue
        x = _coerce_float(bucket.get(k))
        if x is not None:
            out[k] = x

    hist = bucket.get("min_edge_histogram")
    if hist is None:
        raw_j = bucket.get("min_edge_histogram_json")
        if isinstance(raw_j, str) and raw_j.strip():
            try:
                hist = json.loads(raw_j.strip())
            except (json.JSONDecodeError, TypeError):
                hist = None
    if isinstance(hist, dict) and hist:
        norm = _normalize_histogram_keys(hist)
        if norm:
            out["min_edge_histogram"] = dict(sorted(norm.items()))

    meaningful = {k for k in out if k != "schema_version"}
    if not meaningful:
        return None
    return out


async def persist_encode_metrics_task_status(
    version_repo: DatasetVersionTbRepository,
    version_id: int,
    config_name: str,
    status: str,
    error_message: Optional[str] = None,
) -> None:
    row = await version_repo.get_by_id(version_id)
    if row is None:
        return
    meta_raw = parse_json_field(row.metadata_json)
    meta: Dict[str, Any] = dict(meta_raw if isinstance(meta_raw, dict) else {})
    raw_tasks = meta.get(ENCODE_METRICS_TASKS_META_KEY)
    tasks: Dict[str, Any] = dict(raw_tasks) if isinstance(raw_tasks, dict) else {}
    payload: Dict[str, Any] = {
        "status": status,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if error_message:
        payload["error_message"] = str(error_message)[:8000]
    tasks[config_name] = payload
    meta[ENCODE_METRICS_TASKS_META_KEY] = tasks
    await version_repo.update_by_id(version_id, {"metadata_json": meta})


async def persist_encode_metrics_task_status_session(
    session: AsyncSession,
    version_id: int,
    config_name: str,
    status: str,
    error_message: Optional[str] = None,
) -> None:
    await persist_encode_metrics_task_status(
        DatasetVersionTbRepository(session),
        version_id,
        config_name,
        status,
        error_message,
    )


_STALE_RUNNING_MESSAGE = (
    "The encode statistics task did not finish normally because the server process exited or the service "
    "restarted (e.g. during deployment) while it was running. "
    "The metadata still showed running and was not updated within the threshold, so the task was marked failed. "
    "Re-run via the scheduled task in /management/tasks (encode_metrics.run) or by uploading again if applicable."
)


def _parse_task_updated_at_utc(raw: Any) -> Optional[datetime]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None


async def recover_stale_encode_metrics_running() -> int:
    """将 metadata 中长时间仍为 running 的 encode 项标为 failed（部署杀进程等）。

    **应用启动不再调用**：encode 的调度与超时重认领由 ``compass_admin_scheduled_task`` +
    ``task_scheduler`` 负责。本函数仅保留供运维按需脚本 / 手工修复门户展示用。

    使用 ``ENCODE_METRICS_STALE_RUNNING_SEC``（默认 3600）。仅扫描
    ``ENCODE_METRICS_STALE_LOOKBACK_DAYS``（默认 30）天内更新过的版本行。
    """
    # 通过环境变量方便本地跳过
    if os.environ.get("env", "") == "dev":
        return 0

    stale_sec = int(os.environ.get("ENCODE_METRICS_STALE_RUNNING_SEC", "3600"))
    lookback_days = int(os.environ.get("ENCODE_METRICS_STALE_LOOKBACK_DAYS", "30"))
    threshold = datetime.now(timezone.utc) - timedelta(seconds=stale_sec)
    since_naive = datetime.utcnow() - timedelta(days=lookback_days)

    fixed = 0
    after_id = 0
    page = 200

    while True:
        async with AsyncSessionLocal() as session:
            repo = DatasetVersionTbRepository(session)
            rows = await repo.list_versions_with_metadata_since_updated(
                after_id, since_naive, limit=page
            )
        if not rows:
            break
        after_id = int(rows[-1].id)

        for row in rows:
            meta_raw = parse_json_field(row.metadata_json)
            if not isinstance(meta_raw, dict):
                continue
            tasks = meta_raw.get(ENCODE_METRICS_TASKS_META_KEY)
            if not isinstance(tasks, dict):
                continue
            for cn, blob in list(tasks.items()):
                if not isinstance(cn, str) or not cn.strip():
                    continue
                if not isinstance(blob, dict):
                    continue
                if blob.get("status") != "running":
                    continue
                u = _parse_task_updated_at_utc(blob.get("updated_at"))
                if u is not None and u > threshold:
                    continue
                async with AsyncSessionLocal() as persist_session:
                    await persist_encode_metrics_task_status_session(
                        persist_session,
                        int(row.id),
                        cn.strip(),
                        "failed",
                        _STALE_RUNNING_MESSAGE,
                    )
                fixed += 1
                logger.info(
                    "encode_metrics_job: recovered stale running version_id=%s config=%s",
                    row.id,
                    cn.strip(),
                )

    if fixed:
        logger.info("encode_metrics_job: stale running recovery done, fixed=%s", fixed)
    return fixed


async def run_encode_metrics_for_version_config(
    session: AsyncSession,
    version_id: int,
    config_name: str,
) -> None:
    cn = (config_name or "").strip()
    if not cn:
        return
    version_repo = DatasetVersionTbRepository(session)
    row = await version_repo.get_by_id(version_id)
    if row is None:
        logger.warning("encode_metrics_job: version_id=%s not found", version_id)
        return

    await persist_encode_metrics_task_status(version_repo, version_id, cn, "running")

    raw_prev = row.data_verify_report
    if not isinstance(raw_prev, dict):
        logger.info("encode_metrics_job: no data_verify_report version_id=%s", version_id)
        await persist_encode_metrics_task_status(
            version_repo,
            version_id,
            cn,
            "skipped",
            "data_verify_report 缺失或非对象，无法写入 encode_metrics",
        )
        return
    bucket = raw_prev.get(cn)
    if not isinstance(bucket, dict):
        logger.info(
            "encode_metrics_job: no subset bucket version_id=%s config=%s",
            version_id,
            cn,
        )
        await persist_encode_metrics_task_status(
            version_repo,
            version_id,
            cn,
            "skipped",
            f"data_verify_report 中无 subset「{cn}」桶",
        )
        return

    meta_raw = parse_json_field(row.metadata_json)
    meta: Dict[str, Any] = meta_raw if isinstance(meta_raw, dict) else {}

    aggregate: Optional[Dict[str, Any]] = None
    parquet_path_ok: Optional[bool] = None
    parquet_error_text: Optional[str] = None
    all_cfgs = parse_json_field(row.all_configs)
    cfg = find_config_by_name(all_cfgs, cn)
    if cfg is not None:
        uri_count = len(parquet_uris_from_config(cfg))
        try:
            aggregate = await asyncio.to_thread(
                compute_encode_aggregate_from_parquet,
                config=cfg,
                metadata_json=meta,
                config_name=cn,
            )
            parquet_path_ok = aggregate is not None
        except Exception as e:
            logger.exception(
                "encode_metrics_job: parquet sampling failed version_id=%s config=%s",
                version_id,
                cn,
            )
            aggregate = None
            parquet_path_ok = False
            parquet_error_text = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        if aggregate is None and uri_count == 0:
            logger.warning(
                "encode_metrics_job: no parquet s3 paths in all_configs version_id=%s config=%s",
                version_id,
                cn,
            )
    else:
        logger.warning(
            "encode_metrics_job: config not in all_configs version_id=%s config=%s",
            version_id,
            cn,
        )

    if not aggregate:
        aggregate = build_aggregate_from_data_verify_bucket(bucket)
    if not aggregate:
        bucket_keys = sorted(bucket.keys()) if isinstance(bucket, dict) else []
        skip_msg = (
            f"无法生成 aggregate：parquet_aggregate_ok={parquet_path_ok} "
            f"bucket_keys={bucket_keys[:20]}"
        )
        if parquet_error_text:
            skip_msg = f"{skip_msg}\nParquet 抽样异常:\n{parquet_error_text[:4000]}"
        if cfg is None:
            skip_msg = "all_configs 中找不到该 config；" + skip_msg
        logger.warning(
            "encode_metrics_job: skipped version_id=%s config=%s: "
            "parquet_aggregate_ok=%s bucket_top_level_keys=%s "
            "(无 encode_metrics：多为 S3 Parquet 读失败/空抽样；"
            "Energon 最小 data_verify_report 无 avg_seq_len、total_samples、min_edge_histogram 等时也无法兜底)",
            version_id,
            cn,
            parquet_path_ok,
            bucket_keys[:20],
        )
        await persist_encode_metrics_task_status(
            version_repo, version_id, cn, "skipped", skip_msg[:8000]
        )
        return

    computed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report: Dict[str, Any] = {
        "schema_version": METRICS_SCHEMA_VERSION,
        "computed_at": computed_at,
        "aggregate": aggregate,
    }
    prev = dict(raw_prev)
    b = dict(bucket)
    b["encode_metrics"] = report
    prev[cn] = b

    row_meta = await version_repo.get_by_id(version_id)
    meta2_raw = parse_json_field(row_meta.metadata_json if row_meta else None)
    meta2: Dict[str, Any] = dict(meta2_raw if isinstance(meta2_raw, dict) else {})
    raw_tasks2 = meta2.get(ENCODE_METRICS_TASKS_META_KEY)
    tasks2: Dict[str, Any] = dict(raw_tasks2) if isinstance(raw_tasks2, dict) else {}
    tasks2[cn] = {
        "status": "success",
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    meta2[ENCODE_METRICS_TASKS_META_KEY] = tasks2

    await version_repo.update_by_id(
        version_id,
        {"data_verify_report": prev, "metadata_json": meta2},
    )
    logger.info("encode_metrics_job: written version_id=%s config=%s", version_id, cn)
