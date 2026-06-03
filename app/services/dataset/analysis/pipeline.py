"""Dataset analysis pipeline runner.

Streams Parquet files from S3 in batches and feeds each to all applicable
``DatasetAnalyzer`` instances — SFT stats, language detection, etc.
Uses a prefetch thread to overlap S3 I/O with analyzer computation.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from typing import Any, Dict, List, Optional, Type

import pyarrow.fs as fs
import pyarrow.parquet as pq

from app.infra.db.database import AsyncSessionLocal
from app.infra.s3.client import S3_ACCESS_KEY, S3_DATASETS_BUCKET_PREFIX, S3_SECRET_KEY
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.analysis.base import (
    AnalysisContext,
    DatasetAnalyzer,
    clear_batch_cache,
    set_batch_cache_value,
)
from app.services.dataset.analysis.fasttext_language_analyzer import FastTextLanguageAnalyzer
from app.services.dataset.analysis.sft_stats_analyzer import SftStatsAnalyzer
from app.services.dataset.schema_format_detector import infer_schema_format, infer_scene
from app.services.dataset.sft_stats_service import normalise_row
from app.utils.json_utils import get_configs_list_from_all_configs, parse_json_field

logger = logging.getLogger(__name__)

ANALYZER_CLASSES: List[Type[DatasetAnalyzer]] = [
    SftStatsAnalyzer,
    FastTextLanguageAnalyzer,
]

_BATCH_SIZE = 8192
_SFT_SUB_BATCH_CHAR_BUDGET = int(
    os.environ.get("DATASET_ANALYSIS_CHAR_BUDGET", str(64 * 1024 * 1024))
)


def _parse_split_files(config_data: Dict[str, Any], split: str) -> List[Dict[str, str]]:
    """Extract (bucket, key) pairs for a given split from config data."""
    splits = config_data.get("splits", [])
    for s in splits:
        if s.get("name") != split:
            continue
        files = s.get("files") or s.get("data_files") or []
        file_infos = []
        for f in files:
            s3_path = f.get("s3_path", "")
            path = s3_path[5:] if s3_path.startswith("s3://") else s3_path
            parts = path.split("/", 1)
            if len(parts) != 2:
                continue
            file_infos.append({"bucket": parts[0], "key": parts[1]})
        return file_infos
    return []


def _merge_required_columns(
    analyzers: List[DatasetAnalyzer],
    schema_format: Optional[str],
    available: List[str],
) -> Optional[List[str]]:
    """Merge required columns from all analyzers. Returns None (= read all) if any analyzer needs all."""
    all_cols: set[str] = set()
    for a in analyzers:
        cols = a.required_columns(schema_format, available)
        if cols is None:
            return None
        all_cols.update(cols)
    result = [c for c in available if c in all_cols]
    return result if result else None


_SENTINEL = object()
_PREFETCH_DEPTH = 1
_BULK_ROW_THRESHOLD = 1_000_000
_OUTPUT_MODE = "all"


def _open_parquet_file(
    s3: fs.S3FileSystem, path: str,
) -> pq.ParquetFile:
    """Open a ParquetFile from S3 (metadata + optional pre-buffer)."""
    return pq.ParquetFile(path, filesystem=s3, pre_buffer=True)


def _prefetch_worker(
    pf: pq.ParquetFile,
    columns: Optional[List[str]],
    queue: Queue,
) -> None:
    """Background thread: read Arrow batches via iter_batches, convert to pylist, push into queue."""
    try:
        for record_batch in pf.iter_batches(batch_size=_BATCH_SIZE, columns=columns):
            t0 = time.monotonic()
            rows = record_batch.to_pylist()
            elapsed_ms = (time.monotonic() - t0) * 1000
            queue.put((rows, elapsed_ms))
    except Exception:
        logger.exception("[analysis] prefetch worker error")
    finally:
        queue.put(_SENTINEL)


def _iter_analysis_sub_batches(
    rows: List[Dict[str, Any]],
    ctx: AnalysisContext,
):
    """Yield analyzer sub-batches, splitting SFT rows by normalized text size."""
    if (
        not rows
        or (ctx.scene or "").strip().lower() != "sft"
        or _SFT_SUB_BATCH_CHAR_BUDGET <= 0
    ):
        yield rows, None
        return

    current_rows: List[Dict[str, Any]] = []
    current_normalized = []
    current_chars = 0

    for row in rows:
        normalised = normalise_row(row, ctx.schema_format, _OUTPUT_MODE)
        row_chars = len(normalised.input_text) + len(normalised.output_text)
        if current_rows and current_chars + row_chars > _SFT_SUB_BATCH_CHAR_BUDGET:
            yield current_rows, current_normalized
            current_rows = []
            current_normalized = []
            current_chars = 0

        current_rows.append(row)
        current_normalized.append(normalised)
        current_chars += row_chars

    if current_rows:
        yield current_rows, current_normalized


def _process_batches(
    rows_iter,
    analyzers: List[DatasetAnalyzer],
    ctx: AnalysisContext,
    fi_idx: int,
    total_files: int,
    start_batch: int = 0,
) -> tuple:
    """Feed row batches to analyzers, return (file_rows, batch_count, pylist_ms, analyze_ms, total_rows_delta)."""
    file_rows = 0
    batch_idx = start_batch
    file_pylist_ms = 0.0
    file_analyze_ms = 0.0

    for rows, conv_ms in rows_iter:
        file_pylist_ms += conv_ms
        raw_batch_rows = len(rows)
        sub_batch_count = 0

        for sub_rows, normalized_rows in _iter_analysis_sub_batches(rows, ctx):
            sub_batch_count += 1
            batch_idx += 1
            batch_rows = len(sub_rows)
            file_rows += batch_rows

            if normalized_rows is not None:
                set_batch_cache_value(ctx, sub_rows, "normalized_rows", normalized_rows)
            else:
                clear_batch_cache(ctx)

            t_an = time.monotonic()
            try:
                for analyzer in analyzers:
                    try:
                        analyzer.process_batch(sub_rows, ctx)
                    except Exception:
                        logger.warning("[analysis] %s.process_batch error on file %d/%d batch %d",
                                       analyzer.name, fi_idx, total_files, batch_idx, exc_info=True)
            finally:
                clear_batch_cache(ctx)

            an_ms = (time.monotonic() - t_an) * 1000
            file_analyze_ms += an_ms

            if batch_idx <= 2 or batch_idx % 50 == 0:
                logger.info(
                    "[analysis] file %d/%d batch %d: %d rows | "
                    "to_pylist=%.0fms analyze=%.0fms | file_rows=%d",
                    fi_idx, total_files, batch_idx, batch_rows,
                    conv_ms if sub_batch_count == 1 else 0.0, an_ms, file_rows,
                )

        if sub_batch_count > 1:
            logger.info(
                "[analysis] file %d/%d split raw batch of %d rows into %d analyzer sub-batches "
                "(char_budget=%d)",
                fi_idx, total_files, raw_batch_rows, sub_batch_count, _SFT_SUB_BATCH_CHAR_BUDGET,
            )

    return file_rows, batch_idx, file_pylist_ms, file_analyze_ms


def _bulk_row_iter(table, batch_size: int):
    """Yield (rows, conv_ms) chunks from an in-memory Arrow Table."""
    for offset in range(0, table.num_rows, batch_size):
        chunk = table.slice(offset, min(batch_size, table.num_rows - offset))
        t0 = time.monotonic()
        rows = chunk.to_pylist()
        conv_ms = (time.monotonic() - t0) * 1000
        yield rows, conv_ms


def _run_pipeline_sync(
    file_infos: List[Dict[str, str]],
    analyzers: List[DatasetAnalyzer],
    ctx: AnalysisContext,
) -> int:
    """Read Parquet from S3, feeding batches to analyzers.

    Strategy:
    - Small / fragmented files (rows <= 200k): ``pf.read()`` — single coalesced
      S3 request instead of per-row-group round-trips.
    - Large files: ``iter_batches`` with a prefetch thread to overlap I/O and
      computation.
    - Next file is pre-opened in background while the current file is processed.
    """
    if not file_infos:
        return 0

    s3 = fs.S3FileSystem(
        endpoint_override=S3_DATASETS_BUCKET_PREFIX,
        access_key=S3_ACCESS_KEY,
        secret_key=S3_SECRET_KEY,
    )

    total_rows = 0
    total_files = len(file_infos)
    pipeline_start = time.monotonic()
    t_s3_total_ms = 0.0
    t_pylist_total_ms = 0.0
    t_analyze_total_ms = 0.0

    columns_cache: Optional[List[str]] = None

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="pq-io") as io_pool:
        first_path = f"{file_infos[0]['bucket']}/{file_infos[0]['key']}"
        next_open_future = io_pool.submit(_open_parquet_file, s3, first_path)

        for fi_idx, fi in enumerate(file_infos, 1):
            path = f"{fi['bucket']}/{fi['key']}"
            file_start = time.monotonic()

            # ── Get pre-opened ParquetFile ──
            t_open = time.monotonic()
            try:
                pf = next_open_future.result()
            except Exception:
                logger.warning("[analysis] failed to open file %d/%d: %s",
                               fi_idx, total_files, path, exc_info=True)
                if fi_idx < total_files:
                    np_ = f"{file_infos[fi_idx]['bucket']}/{file_infos[fi_idx]['key']}"
                    next_open_future = io_pool.submit(_open_parquet_file, s3, np_)
                continue
            open_ms = (time.monotonic() - t_open) * 1000

            num_rg = pf.metadata.num_row_groups
            file_num_rows = pf.metadata.num_rows

            if columns_cache is None:
                available_cols = [f.name for f in pf.schema_arrow]
                columns_cache = _merge_required_columns(analyzers, ctx.schema_format, available_cols)
            columns = columns_cache

            use_bulk = False
            strategy = "bulk" if use_bulk else "stream"
            logger.info("[analysis] file %d/%d: %s rows=%d row_groups=%d open=%.0fms strategy=%s",
                        fi_idx, total_files, path, file_num_rows, num_rg, open_ms, strategy)

            # ── Pre-open next file while processing current ──
            if fi_idx < total_files:
                np_ = f"{file_infos[fi_idx]['bucket']}/{file_infos[fi_idx]['key']}"
                next_open_future = io_pool.submit(_open_parquet_file, s3, np_)

            file_s3_ms = 0.0

            if use_bulk:
                # ── Bulk: single coalesced S3 read ──
                t_read = time.monotonic()
                table = pf.read(columns=columns)
                read_ms = (time.monotonic() - t_read) * 1000
                file_s3_ms = read_ms
                logger.info("[analysis] file %d/%d bulk read done: %d rows in %.0fms",
                            fi_idx, total_files, table.num_rows, read_ms)

                file_rows, batch_count, file_pylist_ms, file_analyze_ms = _process_batches(
                    _bulk_row_iter(table, _BATCH_SIZE),
                    analyzers, ctx, fi_idx, total_files,
                )
                del table
            else:
                # ── Stream: prefetch thread overlaps I/O with computation ──
                prefetch_q: Queue = Queue(maxsize=_PREFETCH_DEPTH)
                pf_future = io_pool.submit(_prefetch_worker, pf, columns, prefetch_q)
                logger.info("[analysis] file %d/%d: streaming started, reading from S3 "
                            "(row_groups=%d, expect first batch after full row-group download)...",
                            fi_idx, total_files, num_rg)

                def _stream_iter():
                    while True:
                        t_wait = time.monotonic()
                        item = prefetch_q.get()
                        wait_ms = (time.monotonic() - t_wait) * 1000
                        if item is _SENTINEL:
                            yield None, wait_ms
                            return
                        rows, conv_ms = item
                        yield (rows, conv_ms), wait_ms

                file_rows = 0
                batch_idx = 0
                file_pylist_ms = 0.0
                file_analyze_ms = 0.0

                for result, wait_ms in _stream_iter():
                    file_s3_ms += wait_ms
                    if result is None:
                        break

                    rows, conv_ms = result
                    file_pylist_ms += conv_ms
                    batch_idx += 1
                    batch_rows = len(rows)
                    file_rows += batch_rows

                    t_an = time.monotonic()
                    for analyzer in analyzers:
                        try:
                            analyzer.process_batch(rows, ctx)
                        except Exception:
                            logger.warning("[analysis] %s.process_batch error on file %d/%d batch %d",
                                           analyzer.name, fi_idx, total_files, batch_idx, exc_info=True)
                    an_ms = (time.monotonic() - t_an) * 1000
                    file_analyze_ms += an_ms

                    if batch_idx <= 2 or batch_idx % 50 == 0:
                        logger.info(
                            "[analysis] file %d/%d batch %d: %d rows | "
                            "wait=%.0fms to_pylist=%.0fms analyze=%.0fms | file_rows=%d",
                            fi_idx, total_files, batch_idx, batch_rows,
                            wait_ms, conv_ms, an_ms, file_rows,
                        )

                pf_future.result()
                batch_count = batch_idx

            total_rows += file_rows
            t_s3_total_ms += file_s3_ms
            t_pylist_total_ms += file_pylist_ms
            t_analyze_total_ms += file_analyze_ms

            file_elapsed = time.monotonic() - file_start
            logger.info(
                "[analysis] file %d/%d done: %d rows in %d batches, %.1fs (%.0f rows/s) | "
                "open=%.0fms s3_read=%.0fms pylist=%.0fms analyze=%.0fms strategy=%s | "
                "cumulative=%d rows",
                fi_idx, total_files, file_rows, batch_count, file_elapsed,
                file_rows / file_elapsed if file_elapsed > 0 else 0,
                open_ms, file_s3_ms, file_pylist_ms, file_analyze_ms, strategy,
                total_rows,
            )

    pipeline_elapsed = time.monotonic() - pipeline_start
    logger.info(
        "[analysis] pipeline done: %d rows from %d files in %.1fs (%.0f rows/s) | "
        "total_s3=%.1fs total_pylist=%.1fs total_analyze=%.1fs",
        total_rows, total_files, pipeline_elapsed,
        total_rows / pipeline_elapsed if pipeline_elapsed > 0 else 0,
        t_s3_total_ms / 1000, t_pylist_total_ms / 1000, t_analyze_total_ms / 1000,
    )
    return total_rows


async def run_analysis_pipeline(
    version_id: int,
    config_name: str,
    split_name: str,
    *,
    only_analyzers: Optional[List[str]] = None,
) -> None:
    """Entry point: load version from DB, determine analyzers, stream & finalize.

    Args:
        only_analyzers: If provided, only run analyzers whose ``name``
            matches one of the given strings.  Used by standalone task
            entries that want to run a single analyzer.
    """
    t_start = time.monotonic()

    async with AsyncSessionLocal() as session:
        version_repo = DatasetVersionTbRepository(session)
        version = await version_repo.get_by_id(version_id)
        if version is None:
            logger.error("[analysis] version %s not found", version_id)
            return

        from app.repositories.dataset_repo_repository import DatasetRepoRepository
        repo_repo = DatasetRepoRepository(session)
        repo = await repo_repo.get_by_id(version.repo_id)
        if repo is None:
            logger.error("[analysis] repo for version %s not found", version_id)
            return
        namespace = repo.namespace
        repo_name = repo.repo_name
        repo_id = repo.id

    all_configs = get_configs_list_from_all_configs(parse_json_field(version.all_configs))
    config_data: Optional[Dict[str, Any]] = None
    for cfg in all_configs:
        if isinstance(cfg, dict) and cfg.get("name") == config_name:
            config_data = cfg
            break
    if config_data is None and len(all_configs) == 1 and isinstance(all_configs[0], dict):
        config_data = all_configs[0]
    if config_data is None:
        logger.warning("[analysis] config %r not found in version %s", config_name, version_id)
        return

    schema_format = infer_schema_format(config_data)
    scene = infer_scene(config_data)
    features = config_data.get("features") or {}
    file_infos = _parse_split_files(config_data, split_name)
    if not file_infos:
        logger.warning("[analysis] no files for config=%s split=%s in version %s",
                        config_name, split_name, version_id)
        return

    ctx = AnalysisContext(
        version_id=version_id,
        repo_id=repo_id,
        namespace=namespace,
        repo_name=repo_name,
        config_name=config_name,
        split_name=split_name,
        scene=scene,
        schema_format=schema_format,
        all_configs=all_configs,
        features=features,
    )

    candidates = [a for a in (cls() for cls in ANALYZER_CLASSES) if a.accepts(ctx)]
    if only_analyzers:
        allowed = set(only_analyzers)
        candidates = [a for a in candidates if a.name in allowed]
    analyzers = candidates
    if not analyzers:
        logger.info("[analysis] no applicable analyzers for %s/%s config=%s split=%s scene=%s (filter=%s)",
                     namespace, repo_name, config_name, split_name, scene, only_analyzers)
        return

    active_names = [a.name for a in analyzers]
    logger.info("[analysis] starting %s/%s v=%s config=%s split=%s analyzers=%s files=%d",
                 namespace, repo_name, version_id, config_name, split_name,
                 active_names, len(file_infos))

    total_rows = await asyncio.to_thread(
        _run_pipeline_sync, file_infos, analyzers, ctx,
    )

    t_finalize_start = time.monotonic()
    for analyzer in analyzers:
        t_af = time.monotonic()
        try:
            await analyzer.finalize(ctx)
            logger.info("[analysis] %s.finalize ok for %s/%s config=%s split=%s (%.1fs)",
                        analyzer.name, namespace, repo_name, config_name, split_name,
                        time.monotonic() - t_af)
        except Exception:
            logger.exception("[analysis] %s.finalize failed for %s/%s config=%s split=%s (%.1fs)",
                             analyzer.name, namespace, repo_name, config_name, split_name,
                             time.monotonic() - t_af)
    t_finalize = time.monotonic() - t_finalize_start

    elapsed = time.monotonic() - t_start
    logger.info("[analysis] done %s/%s config=%s split=%s: %d rows, analyzers=%s, "
                "total=%.1fs (pipeline=%.1fs finalize=%.1fs)",
                 namespace, repo_name, config_name, split_name,
                 total_rows, active_names, elapsed, elapsed - t_finalize, t_finalize)
