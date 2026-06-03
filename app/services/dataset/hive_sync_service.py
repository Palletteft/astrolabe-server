"""Hive 表元数据同步到 Compass Datasets。

通过 DataSuite SDK 查询 Hive 表的按分区统计信息，
写入 dataset_repos + dataset_versions_tb，storage_mode=hive_reference。
支持首次全量同步和增量同步（通过 dt 参数控制）。
"""
from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.infra.config import settings
from app.infra.db import AsyncSessionLocal
from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.infra.db.models.hive_sync_task import HiveSyncTask
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.upload_service import DatasetUploadService

logger = logging.getLogger(__name__)

# 每天凌晨 3 点跑增量同步，间隔检查 1 小时
HIVE_SYNC_CHECK_INTERVAL = 3600
HIVE_SYNC_HOUR = 3


def query_hive_table_stats(api_name: str, api_version: str, dt_start: str, dt_end: str) -> List[Dict[str, Any]]:
    """调用 DataSuite SDK 查询 Hive 表统计信息（同步阻塞，调用方需 run_in_executor）。

    SQL WHERE: grass_date >= dt_start AND grass_date < dt_end
    """
    from dataservice.body import Expressions, Body
    from dataservice.query_configuration import QueryConfiguration
    from dataservice.sdk import Client

    client = (
        Client()
        .create()
        .appKey(settings.hive_app_key)
        .appSecret(settings.hive_app_secret)
        .scope([api_name])
        .systemName(settings.hive_system_name)
        .endUser(settings.hive_end_user)
        .refresh()
    )

    expressions = (
        Expressions()
        .addExpression(parameterName="dt_start", value=dt_start)
        .addExpression(parameterName="dt_end", value=dt_end)
        .getExpressions()
    )
    body = Body(expressions=expressions).__dict__

    query_config = QueryConfiguration(
        apiName=api_name,
        version=api_version,
        enableCache=True,
        queryPattern=QueryConfiguration.QueryPattern.OLAP,
        requestBody=body,
        network=QueryConfiguration.Env.INTRANET,
    )

    rows: List[Dict[str, Any]] = []
    for shard in client.callWithQueryConfig(query_config):
        for row in shard:
            rows.append(dict(row) if not isinstance(row, dict) else row)

    logger.info("Hive query returned %d rows for %s (%s <= grass_date < %s)",
                len(rows), api_name, dt_start, dt_end)
    return rows


def query_hive_sample_rows(api_name: str, api_version: str, grass_date: str, dataset: str) -> List[Dict[str, Any]]:
    """调用 DataSuite SDK 查询 Hive 表采样行数据（同步阻塞）。

    使用与聚合查询相同的 API，参数为 grass_date + dataset，返回原始行。
    """
    from dataservice.body import Expressions, Body
    from dataservice.query_configuration import QueryConfiguration
    from dataservice.sdk import Client

    client = (
        Client()
        .create()
        .appKey(settings.hive_app_key)
        .appSecret(settings.hive_app_secret)
        .scope([api_name])
        .systemName(settings.hive_system_name)
        .endUser(settings.hive_end_user)
        .refresh()
    )

    expressions = (
        Expressions()
        .addExpression(parameterName="grass_date", value=grass_date)
        .addExpression(parameterName="dataset", value=dataset)
        .getExpressions()
    )
    body = Body(expressions=expressions).__dict__

    query_config = QueryConfiguration(
        apiName=api_name,
        version=api_version,
        enableCache=True,
        queryPattern=QueryConfiguration.QueryPattern.OLAP,
        requestBody=body,
        network=QueryConfiguration.Env.INTRANET,
    )

    rows: List[Dict[str, Any]] = []
    for shard in client.callWithQueryConfig(query_config):
        for row in shard:
            r = dict(row) if not isinstance(row, dict) else row
            # DataSuite 可能返回 {"schema":..., "values":...} 结构
            if isinstance(r.get("values"), dict):
                r = r["values"]
            rows.append(r)
            if len(rows) >= settings.hive_sample_limit:
                break
        if len(rows) >= settings.hive_sample_limit:
            break

    logger.info("Hive sample query returned %d rows for %s (grass_date=%s, dataset=%s)",
                len(rows), api_name, grass_date, dataset)
    return rows


def _sample_to_parquet_and_upload(
    rows: List[Dict[str, Any]],
    namespace: str,
    repo_name: str,
    config_name: str,
    split_name: str = "train",
) -> Optional[Dict[str, Any]]:
    """将采样行转为 Parquet 并上传到 S3，返回文件信息 dict（含 s3_path）。"""
    import hashlib
    import tempfile

    import pyarrow as pa
    import pyarrow.parquet as pq

    from app.infra.s3.client import get_s3_client, S3_BUCKET_NAME

    if not rows:
        return None

    try:
        table = pa.Table.from_pylist(rows)
    except Exception as e:
        logger.warning("Failed to convert sample rows to Arrow table: %s", e)
        return None

    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=True) as tmp:
        pq.write_table(table, tmp.name, compression="snappy")
        tmp.seek(0)
        data = tmp.read()

    content_hash = hashlib.blake2b(data, digest_size=32).hexdigest()
    filename = f"{split_name}-00000.parquet"
    safe_config = config_name.replace("/", "_")
    s3_key = f"{namespace}/{repo_name}/main/{safe_config}/{split_name}/{content_hash}/{filename}"
    s3_path = f"s3://{S3_BUCKET_NAME}/{s3_key}"

    try:
        import io
        s3 = get_s3_client()
        s3.upload_fileobj(io.BytesIO(data), S3_BUCKET_NAME, s3_key)
        logger.info("Uploaded sample Parquet to %s (%d bytes, %d rows)", s3_path, len(data), len(rows))
    except Exception as e:
        logger.warning("Failed to upload sample Parquet to S3: %s", e)
        return None

    return {
        "filename": filename,
        "s3_path": s3_path,
        "content_hash": content_hash,
        "size_bytes": len(data),
        "type": "parquet",
    }


import signal
import threading

HIVE_QUERY_TIMEOUT = 600  # 单次查询超时 10 分钟
HIVE_QUERY_MAX_RETRIES = 5


def _query_with_timeout(api_name: str, api_version: str, dt_start: str, dt_end: str) -> List[Dict[str, Any]]:
    """带超时和重试的 Hive 查询。超过 10 分钟未返回则中断重试，最多 5 次。"""
    for attempt in range(1, HIVE_QUERY_MAX_RETRIES + 1):
        result_holder: List[Optional[List[Dict[str, Any]]]] = [None]
        error_holder: List[Optional[Exception]] = [None]

        def run_query():
            try:
                result_holder[0] = query_hive_table_stats(api_name, api_version, dt_start, dt_end)
            except Exception as e:
                error_holder[0] = e

        t = threading.Thread(target=run_query, daemon=True)
        t.start()
        t.join(timeout=HIVE_QUERY_TIMEOUT)

        if t.is_alive():
            logger.warning(
                "Hive query timeout (%ds) for %s..%s, attempt %d/%d",
                HIVE_QUERY_TIMEOUT, dt_start, dt_end, attempt, HIVE_QUERY_MAX_RETRIES,
            )
            continue

        if error_holder[0] is not None:
            logger.warning(
                "Hive query error for %s..%s, attempt %d/%d: %s",
                dt_start, dt_end, attempt, HIVE_QUERY_MAX_RETRIES, error_holder[0],
            )
            continue

        return result_holder[0] or []

    logger.error("Hive query failed after %d attempts for %s..%s", HIVE_QUERY_MAX_RETRIES, dt_start, dt_end)
    return []


def _query_hive_by_day(
    api_name: str,
    api_version: str,
    start_dt: str,
    progress_callback: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """按天分批查询 Hive，每天一次请求，单次超时 10 分钟自动重试（最多 5 次）。

    progress_callback(label, done, total, total_rows) 可选回调用于更新进度。
    """
    from datetime import timedelta as _td

    start_year = int(start_dt[:4])
    start_month = int(start_dt[5:7])
    start_day = int(start_dt[8:10])
    today = date.today()

    current = date(start_year, start_month, start_day)
    all_dates: List[date] = []
    d = current
    while d <= today:
        all_dates.append(d)
        d += _td(days=1)

    all_rows: List[Dict[str, Any]] = []
    total = len(all_dates)

    for idx, d in enumerate(all_dates):
        dt_start = d.isoformat()
        dt_end = (d + _td(days=1)).isoformat()

        rows = _query_with_timeout(api_name, api_version, dt_start, dt_end)

        all_rows.extend(rows)
        label = d.isoformat()
        logger.info("Hive %s: %d rows, cumulative %d", label, len(rows), len(all_rows))

        if progress_callback:
            try:
                progress_callback(label, idx + 1, total, len(all_rows))
            except Exception:
                pass

    return all_rows


def _build_configs_from_hive_rows(
    rows: List[Dict[str, Any]],
    partition_keys: List[str],
) -> List[Dict[str, Any]]:
    """将 Hive 查询结果转换为 all_configs 格式。

    每个 partition_keys 组合对应一个 config，config name 为各 key 值用 "/" 拼接。
    DataSuite 返回的行可能是 {"schema": {...}, "values": {...}} 结构，需先解包 values。
    """
    configs = []
    skip_keys = set(partition_keys) | {"config_name", "num_rows"}

    for raw_row in rows:
        # DataSuite 返回 {"schema": {...}, "values": {...}, "rowNumber": N}，实际数据在 values 里
        row = raw_row.get("values", raw_row) if isinstance(raw_row.get("values"), dict) else raw_row

        # Config name: 按 grass_date/dataset 顺序（dt 在前，便于按日期排序展示）
        grass_date_val = str(row.get("grass_date", "unknown"))
        dataset_val = str(row.get("dataset", "unknown"))
        config_name = f"{grass_date_val}/{dataset_val}"
        num_rows = int(row.get("num_rows", 0))

        hive_stats: Dict[str, Any] = {}
        for k, v in row.items():
            if k in skip_keys:
                continue
            if v is not None:
                hive_stats[k] = v

        configs.append({
            "name": config_name,
            "num_rows": num_rows,
            "features": {},
            "splits": [{"name": "train", "num_rows": num_rows}],
            "hive_stats": hive_stats,
        })

    return configs


async def _update_task(task_id: int, **kwargs: Any) -> None:
    """更新 HiveSyncTask 行的字段。"""
    async with AsyncSessionLocal() as session:
        task = await session.get(HiveSyncTask, task_id)
        if task:
            for k, v in kwargs.items():
                setattr(task, k, v)
            await session.commit()


async def sync_hive_reference(
    session: AsyncSession,
    *,
    namespace: str,
    repo_name: str,
    api_name: str,
    api_version: str,
    dt: str,
    partition_keys: Optional[List[str]] = None,
    description: Optional[str] = None,
    created_by: Optional[str] = None,
    task_id: Optional[int] = None,
) -> Dict[str, Any]:
    """查询 Hive → 创建/更新 repo → 逐月写入版本。

    按月查询 Hive，每查到一个月有数据就立即写入/更新 DB（不等全部月份完成）。
    同一次同步只创建一个版本，后续月份的数据合并到同一版本的 all_configs 中。
    """
    if partition_keys is None:
        partition_keys = ["dataset", "grass_date"]

    from datetime import timedelta as _td

    start_year = int(dt[:4])
    start_month = int(dt[5:7])
    today = date.today()

    # Build list of (month_start, month_end) pairs
    all_months: List[tuple] = []
    y, m = start_year, start_month
    while date(y, m, 1) <= today:
        month_start = date(y, m, 1)
        # Next month
        nm = m + 1
        ny = y
        if nm > 12:
            nm = 1
            ny += 1
        month_end = date(ny, nm, 1)
        all_months.append((month_start, month_end))
        y, m = ny, nm

    total_months = len(all_months)
    if task_id:
        await _update_task(task_id, phase="querying_hive",
                           progress_msg=f"Querying Hive from {dt} ({total_months} months)...")

    # 1. 创建/获取 repo
    repo_repo = DatasetRepoRepository(session)
    repo = await repo_repo.get_by_namespace_repo_name(namespace, repo_name)
    if repo is None:
        repo = DatasetRepo(
            namespace=namespace,
            repo_name=repo_name,
            repo_description=description,
            private=False,
            repo_source="compass",
            storage_mode="hive_reference",
            download_count=0,
        )
        session.add(repo)
        await session.flush()
        await session.refresh(repo)
    elif description and description != repo.repo_description:
        repo.repo_description = description
        await session.flush()

    # 2. 加载已有版本的 configs
    version_repo = DatasetVersionTbRepository(session)
    branch = "main"
    latest = await version_repo.get_latest_by_branch(repo.id, branch)

    merged_configs_map: Dict[str, Dict] = {}
    if latest and latest.all_configs:
        for cfg in latest.all_configs:
            merged_configs_map[cfg["name"]] = cfg

    # 幂等：如果最新版本是 Hive sync 产生的，直接复用它（更新而非新建）
    _is_hive_version = (
        latest is not None
        and isinstance(latest.commit_message, str)
        and latest.commit_message.startswith("Sync from Hive:")
    )
    ver: Optional[DatasetVersionTb] = latest if _is_hive_version else None
    vseq: Optional[str] = latest.version_seq if _is_hive_version and latest else None
    total_new_configs = 0
    months_with_data = 0

    # 3. 逐月查询并即时写入
    # 收集已有 config 的日期前缀，用于跳过整月
    existing_date_prefixes: set = set()
    for cfg_name in merged_configs_map:
        # config name 格式为 grass_date/dataset，取 grass_date 的年月
        dt_part = cfg_name.split("/")[0] if "/" in cfg_name else ""
        if len(dt_part) >= 7:
            existing_date_prefixes.add(dt_part[:7])  # e.g. "2024-01"

    for idx, (month_start, month_end) in enumerate(all_months):
        dt_start = month_start.isoformat()
        dt_end = month_end.isoformat()
        month_key = dt_start[:7]  # e.g. "2024-01"

        # 跳过已有数据的月份（DB 里已有该月的 config 且都有采样文件）
        # 不跳过最近 2 个月，确保增量数据能被检测到
        recent_cutoff = (today.replace(day=1) - _td(days=1)).replace(day=1)
        if month_key in existing_date_prefixes and month_start < recent_cutoff:
            month_cfgs = [v for k, v in merged_configs_map.items() if k.startswith(month_key)]
            all_sampled = month_cfgs and all(
                any(s.get("files") for s in c.get("splits", []))
                for c in month_cfgs
            )
            if all_sampled:
                if task_id:
                    await _update_task(
                        task_id, phase="querying_hive",
                        progress_msg=f"Skipping {month_key} ({idx + 1}/{total_months}), already synced {len(month_cfgs)} configs"
                    )
                continue

        if task_id:
            await _update_task(
                task_id, phase="querying_hive",
                progress_msg=f"Querying {dt_start[:7]} ({idx + 1}/{total_months}), {len(merged_configs_map)} configs so far..."
            )

        rows = await asyncio.to_thread(
            _query_with_timeout, api_name, api_version, dt_start, dt_end
        )

        if not rows:
            continue

        months_with_data += 1
        new_configs = _build_configs_from_hive_rows(rows, partition_keys)
        total_new_configs += len(new_configs)

        # 对每个新 config 采样原始行 → Parquet → S3
        for cfg in new_configs:
            cfg_name = cfg["name"]

            # 跳过已采样过的 config（幂等：已有 files 的不重复采样）
            existing_cfg = merged_configs_map.get(cfg_name)
            if existing_cfg and any(s.get("files") for s in existing_cfg.get("splits", [])):
                cfg["splits"] = existing_cfg["splits"]
                merged_configs_map[cfg_name] = cfg
                continue

            # Config name 格式为 grass_date/dataset
            name_parts = cfg_name.split("/", 1)
            cfg_grass_date = name_parts[0] if len(name_parts) >= 1 else ""
            cfg_dataset = name_parts[1] if len(name_parts) >= 2 else ""

            if cfg_grass_date and cfg_dataset and settings.hive_sample_limit > 0:
                if task_id:
                    await _update_task(
                        task_id, phase="sampling",
                        progress_msg=f"Sampling {cfg_name}: querying {settings.hive_sample_limit} rows..."
                    )
                try:
                    sample_rows = await asyncio.to_thread(
                        query_hive_sample_rows, api_name, settings.hive_sample_api_version, cfg_grass_date, cfg_dataset
                    )
                    if sample_rows:
                        if task_id:
                            await _update_task(
                                task_id, phase="sampling",
                                progress_msg=f"Sampling {cfg_name}: uploading {len(sample_rows)} rows to S3..."
                            )
                        file_info = await asyncio.to_thread(
                            _sample_to_parquet_and_upload,
                            sample_rows, namespace, repo_name, cfg_name,
                        )
                        if file_info:
                            cfg["splits"] = [{
                                "name": "train",
                                "num_rows": cfg.get("num_rows", 0),
                                "files": [file_info],
                            }]
                except Exception as e:
                    logger.warning("Hive sample failed for %s: %s", cfg_name, e)
                    if task_id:
                        await _update_task(
                            task_id, phase="sampling",
                            progress_msg=f"Sampling failed for {cfg_name}: {e}"
                        )

            merged_configs_map[cfg_name] = cfg

        merged_configs = sorted(merged_configs_map.values(), key=lambda c: c["name"], reverse=True)
        total_rows = sum(c.get("num_rows", 0) for c in merged_configs)
        total_tokens = sum(
            c.get("hive_stats", {}).get("total_tokens", 0) for c in merged_configs
        )
        now = datetime.now(timezone.utc)

        metadata: Dict[str, Any] = {
            "num_rows": total_rows,
            "total_tokens": total_tokens,
            "num_configs": len(merged_configs),
            "source": "hive",
            "hive_table": api_name,
            "sync_dt": dt,
            "partition_keys": partition_keys,
        }

        if ver is None:
            # 首次有数据：创建版本
            vseq = DatasetUploadService._next_version_seq(latest, branch)
            ver = DatasetVersionTb(
                repo_id=repo.id,
                version_seq=vseq,
                branch=branch,
                all_configs=merged_configs,
                current_config=merged_configs[0]["name"] if merged_configs else "default",
                metadata_json=metadata,
                schema_format="text",
                scene="CPT",
                commit_message=f"Sync from Hive: {api_name} (dt>={dt})",
                parent_versions="[]",
                created_by=created_by or "",
                created_at=now,
                updated_at=now,
            )
            session.add(ver)
            await session.flush()
            await session.refresh(ver)
            # 更新 repo 的 latest_version 指针
            repo.latest_version_id = ver.id
            repo.latest_version_seq = ver.version_seq
            await session.commit()
            logger.info("Hive sync: created version %s with %d configs from %s",
                        vseq, len(merged_configs), dt_start)
        else:
            # 后续天数：更新同一个版本
            ver.all_configs = merged_configs
            ver.metadata_json = metadata
            ver.updated_at = now
            await session.commit()
            logger.info("Hive sync: updated version %s, now %d configs (added from %s)",
                        vseq, len(merged_configs), dt_start)

        # 同步 repo 缓存（num_rows、latest_version 等到 dataset_repos 表，供列表页展示）
        from app.services.dataset.dataset_portal_service import sync_repo_cache_from_version
        await sync_repo_cache_from_version(session, repo.id, ver)

        if task_id:
            await _update_task(
                task_id, phase="writing_db",
                progress_msg=f"Written {dt_start}: {len(merged_configs)} configs, {total_rows} total rows"
            )

    if ver is None:
        raise ValueError(f"Hive query returned 0 rows for all {total_months} months from {dt}")

    total_rows = sum(c.get("num_rows", 0) for c in merged_configs_map.values())
    total_tokens = sum(
        c.get("hive_stats", {}).get("total_tokens", 0) for c in merged_configs_map.values()
    )

    return {
        "namespace": namespace,
        "repo_name": repo_name,
        "repo_id": repo.id,
        "version_seq": vseq,
        "num_configs": len(merged_configs_map),
        "num_new_configs": total_new_configs,
        "total_rows": total_rows,
        "total_tokens": total_tokens,
        "months_with_data": months_with_data,
    }


async def run_hive_sync_task(task_id: int) -> None:
    """后台执行 Hive 同步任务，更新 HiveSyncTask 状态。"""
    await _update_task(task_id, status="running", phase="querying_hive", progress_msg="Querying Hive table...")

    try:
        async with AsyncSessionLocal() as task_session:
            task = await task_session.get(HiveSyncTask, task_id)
            if not task:
                return

            pk = [k.strip() for k in task.partition_keys.split(",") if k.strip()] if task.partition_keys else None

        async with AsyncSessionLocal() as session:
            result = await sync_hive_reference(
                session,
                namespace=task.namespace,
                repo_name=task.repo_name,
                api_name=task.api_name,
                api_version=settings.hive_api_version,
                dt=task.dt,
                partition_keys=pk,
                description=task.description,
                task_id=task_id,
            )

        await _update_task(
            task_id,
            status="done",
            phase="done",
            progress_msg=f"Done: {result['num_new_configs']} new configs, {result['total_rows']} total rows",
            result_json=result,
        )
        logger.info("Hive sync task %d completed: %s", task_id, result)

    except Exception as e:
        logger.exception("Hive sync task %d failed", task_id)
        await _update_task(task_id, status="failed", phase="done", error=str(e))


async def _run_daily_hive_sync() -> None:
    """扫描所有 hive_reference repo，以昨天为 dt 增量同步。"""
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    logger.info("Starting daily Hive incremental sync (dt=%s)", yesterday)

    async with AsyncSessionLocal() as session:
        stmt = select(DatasetRepo).where(DatasetRepo.storage_mode == "hive_reference")
        result = await session.execute(stmt)
        repos = result.scalars().all()

    for repo in repos:
        async with AsyncSessionLocal() as session:
            try:
                version_repo = DatasetVersionTbRepository(session)
                latest = await version_repo.get_latest_by_branch(repo.id, "main")
                if not latest or not latest.metadata_json:
                    continue
                meta = latest.metadata_json if isinstance(latest.metadata_json, dict) else {}
                api_name = meta.get("hive_table")
                if not api_name:
                    continue
                pk = meta.get("partition_keys")

                data = await sync_hive_reference(
                    session,
                    namespace=repo.namespace,
                    repo_name=repo.repo_name,
                    api_name=api_name,
                    api_version=settings.hive_api_version,
                    dt=yesterday,
                    partition_keys=pk if isinstance(pk, list) else None,
                    created_by="daily-cron",
                )
                logger.info(
                    "Hive daily sync OK: %s/%s -> %d new configs, %d total rows",
                    repo.namespace, repo.repo_name, data["num_new_configs"], data["total_rows"],
                )
            except Exception:
                logger.exception("Hive daily sync FAILED: %s/%s", repo.namespace, repo.repo_name)

    async with AsyncSessionLocal() as session:
        record = HiveSyncTask(
            namespace="*", repo_name="*", api_name="*",
            dt=yesterday, description="daily-cron", status="done",
            progress_msg=f"Scanned {len(repos)} hive_reference repos",
        )
        session.add(record)
        await session.commit()
        logger.info("Hive daily sync record saved to DB (dt=%s)", yesterday)


async def _get_last_daily_sync_date() -> Optional[date]:
    """从 hive_sync_tasks 表查最近一次 daily-cron 成功执行的日期。"""
    async with AsyncSessionLocal() as session:
        stmt = (
            select(HiveSyncTask)
            .where(HiveSyncTask.description == "daily-cron", HiveSyncTask.status == "done")
            .order_by(HiveSyncTask.created_at.desc())
            .limit(1)
        )
        result = await session.execute(stmt)
        task = result.scalars().first()
        if task and task.created_at:
            return task.created_at.date()
    return None


async def start_hive_sync_loop() -> None:
    """启动每日 Hive 增量同步循环，在 FastAPI lifespan 中作为后台协程启动。"""
    logger.info("Hive sync scheduler started (target hour=%d)", HIVE_SYNC_HOUR)
    last_run_date = await _get_last_daily_sync_date()
    logger.info("Hive sync: last daily run date from DB = %s", last_run_date)

    while True:
        try:
            now = datetime.now()
            today = now.date()
            if now.hour >= HIVE_SYNC_HOUR and last_run_date != today:
                last_run_date = today
                await _run_daily_hive_sync()
        except Exception:
            logger.exception("Unexpected error in Hive sync loop")
        await asyncio.sleep(HIVE_SYNC_CHECK_INTERVAL)
