"""Dataset analysis pipeline — base classes.

A single scheduled task downloads Parquet from S3 once, then feeds
every batch to all applicable ``DatasetAnalyzer`` instances so that
different analyses (SFT stats, language detection, …) share the same
I/O pass.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, TypeVar

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


@dataclass
class AnalysisContext:
    """Shared context available to every analyzer during a pipeline run."""
    version_id: int
    repo_id: int
    namespace: str
    repo_name: str
    config_name: str
    split_name: str
    scene: Optional[str]
    schema_format: Optional[str]
    all_configs: List[Dict[str, Any]] = field(default_factory=list)
    features: Dict[str, Any] = field(default_factory=dict)
    runtime: Dict[str, Any] = field(default_factory=dict, repr=False)


def _ensure_batch_cache(ctx: AnalysisContext, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    cache = ctx.runtime.get("_batch_cache")
    rows_id = id(rows)
    if not isinstance(cache, dict) or cache.get("rows_id") != rows_id:
        cache = {"rows_id": rows_id}
        ctx.runtime["_batch_cache"] = cache
    return cache


def set_batch_cache_value(
    ctx: AnalysisContext,
    rows: List[Dict[str, Any]],
    key: str,
    value: Any,
) -> None:
    cache = _ensure_batch_cache(ctx, rows)
    cache[key] = value


def get_or_set_batch_cache(
    ctx: AnalysisContext,
    rows: List[Dict[str, Any]],
    key: str,
    factory: Callable[[], _T],
) -> _T:
    cache = _ensure_batch_cache(ctx, rows)
    if key not in cache:
        cache[key] = factory()
    return cache[key]


def clear_batch_cache(ctx: AnalysisContext) -> None:
    ctx.runtime.pop("_batch_cache", None)


class DatasetAnalyzer(ABC):
    """Base class for a pluggable dataset analysis step."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier used in logs and status tracking."""
        ...

    @abstractmethod
    def accepts(self, ctx: AnalysisContext) -> bool:
        """Return True if this analyzer should run for the given dataset."""
        ...

    def required_columns(
        self, schema_format: Optional[str], available: List[str],
    ) -> Optional[List[str]]:
        """Parquet columns this analyzer needs. None = all columns."""
        return None

    @abstractmethod
    def process_batch(self, rows: List[Dict[str, Any]], ctx: AnalysisContext) -> None:
        """Consume one Parquet batch (streaming — must not hold full dataset)."""
        ...

    @abstractmethod
    async def finalize(self, ctx: AnalysisContext) -> None:
        """Persist results after all batches have been processed."""
        ...
