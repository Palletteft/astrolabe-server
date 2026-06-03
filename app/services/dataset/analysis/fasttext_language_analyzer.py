"""FastText-based language detection for SFT datasets.

Detects input / output language distributions using the compressed FastText
``lid.176.ftz`` model.  Designed for speed: all texts are batch-predicted in
a single ``model.predict()`` call per batch, and the model file (~917 KB) is
auto-downloaded on first use.

Also usable as a standalone analyzer (see ``analyzer_names`` filter in the
pipeline runner).
"""
from __future__ import annotations

import logging
import os
import time
import urllib.request
from collections import Counter
from typing import Any, Dict, List, Optional

from app.infra.db.database import AsyncSessionLocal
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.analysis.base import (
    AnalysisContext,
    DatasetAnalyzer,
    get_or_set_batch_cache,
)
from app.services.dataset.sft_stats_service import (
    _FALLBACK_COLUMNS,
    _SCHEMA_COLUMNS,
    normalise_row,
)

logger = logging.getLogger(__name__)

# ── Tunables ────────────────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD = float(os.environ.get("LANG_DETECT_CONFIDENCE", "0.65"))
MIN_TEXT_LENGTH = int(os.environ.get("LANG_DETECT_MIN_LENGTH", "10"))
MAX_TEXT_LENGTH = int(os.environ.get("LANG_DETECT_MAX_LENGTH", "200"))

# ── FastText model management ───────────────────────────────────────────────

_MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
_DEFAULT_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "fasttext")
_MODEL_FILENAME = "lid.176.ftz"

_model_instance = None


def _get_model_path() -> str:
    custom = os.environ.get("FASTTEXT_MODEL_PATH")
    if custom and os.path.isfile(custom):
        return custom

    cache_dir = os.environ.get("FASTTEXT_CACHE_DIR", _DEFAULT_CACHE_DIR)
    model_path = os.path.join(cache_dir, _MODEL_FILENAME)
    if os.path.isfile(model_path):
        return model_path

    os.makedirs(cache_dir, exist_ok=True)
    logger.info("[fasttext_lang] downloading model to %s …", model_path)
    t0 = time.monotonic()
    urllib.request.urlretrieve(_MODEL_URL, model_path)
    logger.info("[fasttext_lang] model downloaded in %.1fs", time.monotonic() - t0)
    return model_path


def _load_model():
    """Return a cached FastText model instance (process-wide singleton)."""
    global _model_instance
    if _model_instance is not None:
        return _model_instance

    import fasttext

    path = _get_model_path()
    t0 = time.monotonic()
    fasttext.FastText.eprint = lambda *_: None  # suppress load warning
    _model_instance = fasttext.load_model(path)
    logger.info("[fasttext_lang] model loaded in %.0fms: %s",
                (time.monotonic() - t0) * 1000, path)
    return _model_instance


# ── Helpers ─────────────────────────────────────────────────────────────────

_OUTPUT_MODE = "all"


def _prepare_text(text: str) -> str:
    """FastText expects single-line input; truncate for speed — first N chars suffice for lang ID."""
    return text[:MAX_TEXT_LENGTH].replace("\n", " ").replace("\r", " ")


def _batch_detect(
    model, texts: List[str],
) -> tuple[Counter, int]:
    """Run FastText predict on a batch; return (lang → count, low_confidence_count)."""
    counts: Counter = Counter()
    if not texts:
        return counts, 0
    prepared = [_prepare_text(t) for t in texts]
    labels, scores = model.predict(prepared)
    low_conf = 0
    for lbl_list, score_list in zip(labels, scores):
        if score_list[0] >= CONFIDENCE_THRESHOLD:
            lang = lbl_list[0].replace("__label__", "")
            counts[lang] += 1
        else:
            low_conf += 1
    return counts, low_conf


# ── Analyzer ────────────────────────────────────────────────────────────────


class FastTextLanguageAnalyzer(DatasetAnalyzer):
    """Detect per-input / per-output language distributions via FastText."""

    def __init__(self) -> None:
        self._input_langs: Counter = Counter()
        self._output_langs: Counter = Counter()
        self._input_counted = 0
        self._output_counted = 0
        self._input_skipped_short = 0
        self._output_skipped_short = 0
        self._input_low_conf = 0
        self._output_low_conf = 0
        self._batch_count = 0
        self._total_detect_ms = 0.0
        self._model = None

    @property
    def name(self) -> str:
        return "fasttext_language"

    def accepts(self, ctx: AnalysisContext) -> bool:
        return (ctx.scene or "").strip().lower() == "sft"

    def required_columns(
        self, schema_format: Optional[str], available: List[str],
    ) -> Optional[List[str]]:
        wanted = _SCHEMA_COLUMNS.get(schema_format or "", _FALLBACK_COLUMNS)
        return [c for c in wanted if c in available] or None

    def process_batch(self, rows: List[Dict[str, Any]], ctx: AnalysisContext) -> None:
        self._batch_count += 1
        if self._model is None:
            self._model = _load_model()

        normalised = get_or_set_batch_cache(
            ctx,
            rows,
            "normalized_rows",
            lambda: [normalise_row(r, ctx.schema_format, _OUTPUT_MODE) for r in rows],
        )

        input_texts: list[str] = []
        output_texts: list[str] = []
        in_skip = 0
        out_skip = 0
        for nr in normalised:
            if len(nr.input_text) >= MIN_TEXT_LENGTH:
                input_texts.append(nr.input_text)
            else:
                in_skip += 1
            if len(nr.output_text) >= MIN_TEXT_LENGTH:
                output_texts.append(nr.output_text)
            else:
                out_skip += 1

        t0 = time.monotonic()
        in_counts, in_low = _batch_detect(self._model, input_texts)
        out_counts, out_low = _batch_detect(self._model, output_texts)
        self._input_langs += in_counts
        self._output_langs += out_counts
        self._input_low_conf += in_low
        self._output_low_conf += out_low
        detect_ms = (time.monotonic() - t0) * 1000
        self._total_detect_ms += detect_ms

        self._input_counted += len(input_texts)
        self._output_counted += len(output_texts)
        self._input_skipped_short += in_skip
        self._output_skipped_short += out_skip

        if self._batch_count <= 2 or self._batch_count % 20 == 0:
            logger.info(
                "[fasttext_lang] batch %d: %d rows | detect=%.0fms | "
                "input=%d output=%d (skipped_short: in=%d out=%d) | "
                "cumulative: input=%d output=%d detect=%.1fs",
                self._batch_count, len(rows), detect_ms,
                len(input_texts), len(output_texts), in_skip, out_skip,
                self._input_counted, self._output_counted,
                self._total_detect_ms / 1000,
            )

    async def finalize(self, ctx: AnalysisContext) -> None:
        logger.info(
            "[fasttext_lang] finalize: %s/%s config=%s split=%s | "
            "input_counted=%d output_counted=%d batches=%d detect=%.1fs",
            ctx.namespace, ctx.repo_name, ctx.config_name, ctx.split_name,
            self._input_counted, self._output_counted,
            self._batch_count, self._total_detect_ms / 1000,
        )

        def _to_distribution(counter: Counter) -> Dict[str, int]:
            return {lang: count for lang, count in counter.most_common()}

        report = {
            "model": _MODEL_FILENAME,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "min_text_length": MIN_TEXT_LENGTH,
            "input": {
                "sample_count": self._input_counted,
                "skipped_short": self._input_skipped_short,
                "skipped_low_confidence": self._input_low_conf,
                "distribution": _to_distribution(self._input_langs),
            },
            "output": {
                "sample_count": self._output_counted,
                "skipped_short": self._output_skipped_short,
                "skipped_low_confidence": self._output_low_conf,
                "distribution": _to_distribution(self._output_langs),
            },
        }

        cache_key = f"{ctx.config_name}:{ctx.split_name}"
        t_db = time.monotonic()
        async with AsyncSessionLocal() as session:
            repo = DatasetVersionTbRepository(session)
            ok = await repo.merge_json_key(
                ctx.version_id, "language_report", cache_key, report,
            )
            if not ok:
                logger.error("[fasttext_lang] version %s not found during finalize",
                             ctx.version_id)
                return
        db_ms = (time.monotonic() - t_db) * 1000

        top_in = list(report["input"]["distribution"].items())[:3]
        top_out = list(report["output"]["distribution"].items())[:3]
        logger.info(
            "[fasttext_lang] saved %s/%s v=%s config=%s split=%s | "
            "top_input=%s top_output=%s db=%.0fms",
            ctx.namespace, ctx.repo_name, ctx.version_id,
            ctx.config_name, ctx.split_name,
            top_in, top_out, db_ms,
        )
