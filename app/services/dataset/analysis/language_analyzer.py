"""Language detection analyzer — sample text from batches, detect languages.

Runs for all datasets that contain text modality. Collects sampled text during
``process_batch`` and runs detection in ``finalize``.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set

from app.infra.db.database import AsyncSessionLocal
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.analysis.base import AnalysisContext, DatasetAnalyzer
from app.services.dataset.metadata_auto_parse import _normalize_feature_type

logger = logging.getLogger(__name__)

_MAX_SAMPLE_TEXTS = 300
_MIN_TEXT_LEN = 3


def _get_text_column_names(features: Dict[str, Any]) -> List[str]:
    if not features or not isinstance(features, dict):
        return []
    return [name for name, spec in features.items() if _normalize_feature_type(spec) == "text"]


class LanguageDetectionAnalyzer(DatasetAnalyzer):
    """Detect languages from sampled text content."""

    def __init__(self) -> None:
        self._sampled_texts: List[str] = []
        self._text_columns: List[str] = []
        self._done_sampling = False
        self._batches_seen = 0

    @property
    def name(self) -> str:
        return "language_detection"

    def accepts(self, ctx: AnalysisContext) -> bool:
        self._text_columns = _get_text_column_names(ctx.features)
        if self._text_columns:
            logger.info("[language] text columns found: %s", self._text_columns)
        return len(self._text_columns) > 0

    def required_columns(
        self, schema_format: Optional[str], available: List[str],
    ) -> Optional[List[str]]:
        cols = [c for c in self._text_columns if c in available]
        return cols if cols else None

    def process_batch(self, rows: List[Dict[str, Any]], ctx: AnalysisContext) -> None:
        self._batches_seen += 1
        if self._done_sampling:
            return
        before = len(self._sampled_texts)
        for row in rows:
            for col in self._text_columns:
                val = row.get(col)
                if not isinstance(val, str):
                    continue
                val = val.strip()
                if len(val) >= _MIN_TEXT_LEN:
                    self._sampled_texts.append(val)
                    if len(self._sampled_texts) >= _MAX_SAMPLE_TEXTS:
                        self._done_sampling = True
                        logger.info("[language] sampling complete: %d texts collected at batch %d",
                                    len(self._sampled_texts), self._batches_seen)
                        return
        if self._batches_seen <= 2:
            logger.info("[language] batch %d: sampled %d texts (total=%d/%d)",
                        self._batches_seen, len(self._sampled_texts) - before,
                        len(self._sampled_texts), _MAX_SAMPLE_TEXTS)

    async def finalize(self, ctx: AnalysisContext) -> None:
        import time as _time
        logger.info("[language] finalize: %d sampled texts from %d batches",
                    len(self._sampled_texts), self._batches_seen)
        if not self._sampled_texts:
            return

        try:
            import langdetect
            from langdetect import LangDetectException
        except ImportError:
            logger.warning("[language] langdetect not installed, skipping")
            return

        t_detect = _time.monotonic()
        seen: Set[str] = set()
        detected: List[str] = []
        for t in self._sampled_texts:
            try:
                lang = langdetect.detect(t)
                if lang and lang not in seen:
                    seen.add(lang)
                    detected.append(lang)
            except LangDetectException:
                continue
        detected = detected[:20]
        detect_ms = (_time.monotonic() - t_detect) * 1000
        logger.info("[language] detection done in %.0fms: %s", detect_ms, detected)

        if not detected:
            return

        t_db = _time.monotonic()
        async with AsyncSessionLocal() as session:
            repo = DatasetVersionTbRepository(session)
            version = await repo.get_by_id(ctx.version_id)
            if version is None:
                return
            meta = dict(version.metadata_json or {})
            if meta.get("language"):
                logger.info("[language] version %s already has language=%s, skipping write",
                            ctx.version_id, meta["language"])
                return
            meta["language"] = detected
            await repo.update_by_id(ctx.version_id, {"metadata_json": meta})

            version = await repo.get_by_id(ctx.version_id)
            if version and version.repo_id:
                from app.services.dataset.dataset_portal_service import sync_repo_cache_from_version
                await sync_repo_cache_from_version(session, version.repo_id, version)
        db_ms = (_time.monotonic() - t_db) * 1000

        logger.info("[language] saved %s/%s v=%s: %s (detect=%.0fms db=%.0fms)",
                     ctx.namespace, ctx.repo_name, ctx.version_id, detected,
                     detect_ms, db_ms)
