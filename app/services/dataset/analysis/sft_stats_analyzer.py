"""SFT Stats analyzer — token counts, turn distribution, text length distribution.

Reuses normalisation and tokenization logic from ``sft_stats_service`` but
implements the ``DatasetAnalyzer`` streaming interface so the pipeline downloads
Parquet data only once.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional

import numpy as np

from app.infra.db.database import AsyncSessionLocal
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.schemas.dataset_portal import (
    SftStatsData,
    SftTokenStats,
    TextLengthDistribution,
    TurnDistribution,
)
from app.services.dataset.analysis.base import (
    AnalysisContext,
    DatasetAnalyzer,
    get_or_set_batch_cache,
)
from app.services.dataset.sft_stats_service import (
    TiktokenAdapter,
    _MP_WORKERS,
    _SCHEMA_COLUMNS,
    _FALLBACK_COLUMNS,
    _build_buckets,
    _tokenize_parallel,
    _turn_histogram,
    normalise_row,
)

logger = logging.getLogger(__name__)

_OUTPUT_MODE = "all"


class _DiskInt64List:
    """Append-only int64 series backed by a temporary binary file."""

    def __init__(self, root_dir: str, name: str) -> None:
        self._path = os.path.join(root_dir, f"{name}.bin")
        self._fh = open(self._path, "wb")
        self._count = 0
        self._sealed = False

    def extend(self, values) -> None:
        if self._sealed:
            raise RuntimeError("cannot append to a sealed disk-backed series")

        if isinstance(values, np.ndarray):
            arr = values.astype(np.int64, copy=False).reshape(-1)
        elif isinstance(values, (list, tuple)):
            if not values:
                return
            arr = np.asarray(values, dtype=np.int64)
        else:
            arr = np.fromiter(values, dtype=np.int64)
            if arr.size == 0:
                return

        arr.tofile(self._fh)
        self._count += int(arr.size)

    def seal(self) -> None:
        if self._sealed:
            return
        self._fh.flush()
        self._fh.close()
        self._sealed = True

    def memmap(self) -> np.memmap:
        self.seal()
        return np.memmap(self._path, dtype=np.int64, mode="r+", shape=(self._count,))

    def __len__(self) -> int:
        return self._count


class _StreamingAccumulator:
    """Disk-backed replacement for the in-memory SFT stats accumulator."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="sft_stats_")
        root_dir = self._tmpdir.name
        self.input_tokens = _DiskInt64List(root_dir, "input_tokens")
        self.output_tokens = _DiskInt64List(root_dir, "output_tokens")
        self.input_chars = _DiskInt64List(root_dir, "input_chars")
        self.output_chars = _DiskInt64List(root_dir, "output_chars")
        self.turns = _DiskInt64List(root_dir, "turns")

    def seal(self) -> None:
        self.input_tokens.seal()
        self.output_tokens.seal()
        self.input_chars.seal()
        self.output_chars.seal()
        self.turns.seal()

    def cleanup(self) -> None:
        self.seal()
        self._tmpdir.cleanup()


def _percentiles_exact(values: np.ndarray) -> Dict[str, int]:
    if len(values) == 0:
        return {"p50": 0, "p90": 0, "p95": 0, "p99": 0}
    overwrite_input = isinstance(values, np.memmap)
    p50, p90, p95, p99 = np.percentile(
        values,
        [50, 90, 95, 99],
        overwrite_input=overwrite_input,
    )
    return {
        "p50": int(p50),
        "p90": int(p90),
        "p95": int(p95),
        "p99": int(p99),
    }


class SftStatsAnalyzer(DatasetAnalyzer):
    """Compute token/turn/length stats for SFT-scene datasets."""

    def __init__(self) -> None:
        self._acc = _StreamingAccumulator()
        self._tokenizer = TiktokenAdapter("cl100k_base")
        self._pool: Optional[ProcessPoolExecutor] = None
        self._batch_count = 0
        self._total_normalise_ms = 0.0
        self._total_tokenize_ms = 0.0
        self._max_input_chars = 0
        self._max_output_chars = 0

    @property
    def name(self) -> str:
        return "sft_stats"

    def accepts(self, ctx: AnalysisContext) -> bool:
        return (ctx.scene or "").strip().lower() == "sft"

    def required_columns(
        self, schema_format: Optional[str], available: List[str],
    ) -> Optional[List[str]]:
        wanted = _SCHEMA_COLUMNS.get(schema_format or "", _FALLBACK_COLUMNS)
        cols = [c for c in wanted if c in available]
        return cols if cols else None

    def process_batch(self, rows: List[Dict[str, Any]], ctx: AnalysisContext) -> None:
        self._batch_count += 1

        t0 = time.monotonic()
        normalised = get_or_set_batch_cache(
            ctx,
            rows,
            "normalized_rows",
            lambda: [normalise_row(r, ctx.schema_format, _OUTPUT_MODE) for r in rows],
        )
        t_normalise = time.monotonic()

        input_texts = [nr.input_text for nr in normalised]
        output_texts = [nr.output_text for nr in normalised]

        all_texts = input_texts + output_texts
        t_pre_tok = time.monotonic()
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=_MP_WORKERS, mp_context=mp.get_context("spawn"))
            logger.info("[sft_stats] created ProcessPoolExecutor with %d workers", _MP_WORKERS)
        all_tok = _tokenize_parallel(all_texts, self._tokenizer, self._pool)
        t_tokenize = time.monotonic()

        in_tok = all_tok[: len(input_texts)]
        out_tok = all_tok[len(input_texts):]

        self._acc.input_tokens.extend(in_tok)
        self._acc.output_tokens.extend(out_tok)
        self._acc.input_chars.extend(len(t) for t in input_texts)
        self._acc.output_chars.extend(len(t) for t in output_texts)
        self._acc.turns.extend(nr.turn_count for nr in normalised)

        normalise_ms = (t_normalise - t0) * 1000
        tokenize_ms = (t_tokenize - t_pre_tok) * 1000
        self._total_normalise_ms += normalise_ms
        self._total_tokenize_ms += tokenize_ms

        batch_max_input = max((len(t) for t in input_texts), default=0)
        batch_max_output = max((len(t) for t in output_texts), default=0)
        self._max_input_chars = max(self._max_input_chars, batch_max_input)
        self._max_output_chars = max(self._max_output_chars, batch_max_output)
        total_chars = sum(len(t) for t in all_texts)

        if self._batch_count <= 2 or self._batch_count % 20 == 0:
            logger.info(
                "[sft_stats] batch %d: %d rows | normalise=%.0fms tokenize=%.0fms | "
                "total_chars=%d max_in=%d max_out=%d | "
                "cumulative: rows=%d normalise=%.1fs tokenize=%.1fs",
                self._batch_count, len(rows),
                normalise_ms, tokenize_ms,
                total_chars, batch_max_input, batch_max_output,
                len(self._acc.turns),
                self._total_normalise_ms / 1000,
                self._total_tokenize_ms / 1000,
            )

    async def finalize(self, ctx: AnalysisContext) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

        self._acc.seal()
        n = len(self._acc.turns)
        logger.info(
            "[sft_stats] finalize start: %s/%s config=%s split=%s | "
            "%d rows, %d batches | normalise=%.1fs tokenize=%.1fs | "
            "max_input_chars=%d max_output_chars=%d",
            ctx.namespace, ctx.repo_name, ctx.config_name, ctx.split_name,
            n, self._batch_count,
            self._total_normalise_ms / 1000,
            self._total_tokenize_ms / 1000,
            self._max_input_chars, self._max_output_chars,
        )
        if n == 0:
            logger.warning("[sft_stats] no rows to finalize for %s/%s config=%s split=%s",
                           ctx.namespace, ctx.repo_name, ctx.config_name, ctx.split_name)
            self._acc.cleanup()
            return

        try:
            t_agg = time.monotonic()

            it = self._acc.input_tokens.memmap()
            try:
                total_input_tokens = int(it.sum())
                avg_input_tokens = round(float(it.mean()), 2)
                percentiles_input = _percentiles_exact(it)
                input_token_buckets = _build_buckets(it)
            finally:
                del it

            ot = self._acc.output_tokens.memmap()
            try:
                total_output_tokens = int(ot.sum())
                avg_output_tokens = round(float(ot.mean()), 2)
                percentiles_output = _percentiles_exact(ot)
                output_token_buckets = _build_buckets(ot)
            finally:
                del ot

            ic = self._acc.input_chars.memmap()
            try:
                input_char_buckets = _build_buckets(ic)
            finally:
                del ic

            oc = self._acc.output_chars.memmap()
            try:
                output_char_buckets = _build_buckets(oc)
            finally:
                del oc

            turns = self._acc.turns.memmap()
            try:
                turn_histogram = _turn_histogram(turns)
                turn_mean = int(round(float(turns.mean())))
                turn_median = int(np.median(turns, overwrite_input=True))
                turn_p95 = int(np.percentile(turns, 95, overwrite_input=True))
                turn_max = int(turns.max())
            finally:
                del turns

            data = SftStatsData(
                namespace=ctx.namespace,
                name=ctx.repo_name,
                config=ctx.config_name,
                split=ctx.split_name,
                version_seq="",
                schema_format=ctx.schema_format,
                tokenizer=self._tokenizer.name,
                total_samples=n,
                token_stats=SftTokenStats(
                    total_input_tokens=total_input_tokens,
                    total_output_tokens=total_output_tokens,
                    avg_input_tokens=avg_input_tokens,
                    avg_output_tokens=avg_output_tokens,
                    percentiles_input=percentiles_input,
                    percentiles_output=percentiles_output,
                ),
                turn_distribution=TurnDistribution(
                    histogram=turn_histogram,
                    mean=turn_mean,
                    median=turn_median,
                    p95=turn_p95,
                    max_turns=turn_max,
                ),
                length_distribution=TextLengthDistribution(
                    input_char_buckets=input_char_buckets,
                    output_char_buckets=output_char_buckets,
                    input_token_buckets=input_token_buckets,
                    output_token_buckets=output_token_buckets,
                ),
            )
            agg_ms = (time.monotonic() - t_agg) * 1000
            logger.info(
                "[sft_stats] aggregation done in %.0fms (total_input_tokens=%d total_output_tokens=%d)",
                agg_ms, total_input_tokens, total_output_tokens,
            )

            cache_key = f"{ctx.config_name}:{ctx.split_name}"
            t_db = time.monotonic()
            async with AsyncSessionLocal() as session:
                repo = DatasetVersionTbRepository(session)
                ok = await repo.merge_json_key(
                    ctx.version_id, "sft_stats_report", cache_key, data.model_dump(mode="json"),
                )
                if not ok:
                    logger.error("[sft_stats] version %s not found during finalize", ctx.version_id)
                    return
            db_ms = (time.monotonic() - t_db) * 1000

            logger.info(
                "[sft_stats] saved %s/%s v=%s config=%s split=%s | "
                "samples=%d agg=%.0fms db_write=%.0fms",
                ctx.namespace, ctx.repo_name, ctx.version_id,
                ctx.config_name, ctx.split_name,
                n, agg_ms, db_ms,
            )
        finally:
            self._acc.cleanup()
