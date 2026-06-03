"""Helpers for retrying transient S3 read failures."""

from __future__ import annotations

from typing import Final

S3_RETRY_MAX_ATTEMPTS: Final[int] = 3
S3_RETRY_BASE_DELAY_SECONDS: Final[float] = 0.2
S3_RETRYABLE_MESSAGE_PATTERNS: Final[tuple[str, ...]] = (
    "toomanyrequest",
    "too many requests",
    "slowdown",
    "throttling",
    "rate exceeded",
    "internal_failure",
    "internalerror",
    "serviceunavailable",
    "gateway timeout",
    "failed to flush response stream",
    "connection reset",
    "broken pipe",
    "readtimeout",
    "connecttimeout",
    "timed out",
    "timeout",
    "remote disconnected",
    "connection closed unexpectedly",
    "unexpected eof",
    " eof",
)


def is_retryable_s3_read_error(exc: Exception) -> bool:
    """Return True when an S3 read failure looks transient and worth retrying."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(pattern in msg for pattern in S3_RETRYABLE_MESSAGE_PATTERNS)


def s3_retry_sleep_seconds(attempt: int) -> float:
    """Compute a short exponential backoff with deterministic jitter."""
    base = S3_RETRY_BASE_DELAY_SECONDS * (2 ** max(0, attempt - 1))
    jitter = 0.05 * attempt
    return min(base + jitter, 1.0)
