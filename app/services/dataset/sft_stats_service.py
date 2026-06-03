"""SFT dataset statistics: token counts, turn distribution, text length distribution.

Reads Parquet files from S3 in streaming fashion, normalises each row by
``schema_format`` into (input_text, output_text, turn_count), then computes
aggregate statistics using a pluggable tokenizer (default tiktoken).
"""
from __future__ import annotations

import asyncio
import json
import logging
import multiprocessing as mp
import os
import time
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pyarrow.fs as fs
import pyarrow.parquet as pq
import tiktoken

from app.infra.s3.client import (
    S3_ACCESS_KEY,
    S3_DATASETS_BUCKET_PREFIX,
    S3_SECRET_KEY,
)
from app.schemas.dataset_portal import (
    LengthDistributionBucket,
    SftStatsData,
    SftTokenStats,
    TextLengthDistribution,
    TurnDistribution,
)
from app.services.dataset.schema_format_detector import infer_schema_format
from app.utils.json_utils import get_configs_list_from_all_configs, parse_json_field

logger = logging.getLogger(__name__)

_BATCH_SIZE = 8192
_OUTPUT_MODE = "all"
_MP_WORKERS = min(8, os.cpu_count() or 4)


# ── Tokenizer adapters ─────────────────────────────────────────────────────

class TokenizerAdapter(ABC):
    @abstractmethod
    def count_tokens(self, text: str) -> int: ...

    def count_tokens_batch(self, texts: List[str]) -> List[int]:
        """Batch token counting. Subclasses can override for better performance."""
        return [self.count_tokens(t) for t in texts]

    @property
    @abstractmethod
    def name(self) -> str: ...


class TiktokenAdapter(TokenizerAdapter):
    _MAX_CHUNK_CHARS = 50_000

    def __init__(self, encoding: str = "cl100k_base"):
        self._encoding = encoding
        self._enc = tiktoken.get_encoding(encoding)

    def _safe_encode_single(self, text: str) -> int:
        """Encode a single text with chunking for very long strings.

        Uses ``except BaseException`` because tiktoken's Rust backend raises
        ``pyo3_runtime.PanicException`` (a BaseException subclass) on stack overflow.
        """
        if len(text) <= self._MAX_CHUNK_CHARS:
            try:
                return len(self._enc.encode_ordinary(text))
            except BaseException:
                return len(text) // 4
        total = 0
        for i in range(0, len(text), self._MAX_CHUNK_CHARS):
            chunk = text[i : i + self._MAX_CHUNK_CHARS]
            try:
                total += len(self._enc.encode_ordinary(chunk))
            except BaseException:
                total += len(chunk) // 4
        return total

    def count_tokens(self, text: str) -> int:
        return self._safe_encode_single(text)

    def count_tokens_batch(self, texts: List[str]) -> List[int]:
        """Use tiktoken's Rust-parallel batch encoding with safety pre-filtering.

        Texts exceeding ``_MAX_CHUNK_CHARS`` are handled individually via
        ``_safe_encode_single`` to avoid Rust StackOverflow panics inside
        the multi-threaded ``encode_ordinary_batch``.  Multiple simultaneous
        panics in Rust worker threads can abort the process before Python's
        ``except BaseException`` has a chance to run.
        """
        if not texts:
            return []

        results: List[int] = [0] * len(texts)
        short_indices: List[int] = []
        short_texts: List[str] = []

        for i, t in enumerate(texts):
            if len(t) > self._MAX_CHUNK_CHARS:
                results[i] = self._safe_encode_single(t)
            else:
                short_indices.append(i)
                short_texts.append(t)

        if short_texts:
            try:
                encoded = self._enc.encode_ordinary_batch(short_texts, num_threads=16)
                for idx, tokens in zip(short_indices, encoded):
                    results[idx] = len(tokens)
            except BaseException:
                for idx, t in zip(short_indices, short_texts):
                    results[idx] = self._safe_encode_single(t)

        return results

    @property
    def name(self) -> str:
        return f"tiktoken:{self._encoding}"


def build_tokenizer(spec: str) -> TokenizerAdapter:
    """Parse a tokenizer spec like ``tiktoken:cl100k_base`` or ``hf:meta-llama/Llama-3-8B``."""
    if spec.startswith("tiktoken:"):
        encoding = spec.split(":", 1)[1]
        return TiktokenAdapter(encoding)
    if spec.startswith("hf:"):
        model_name = spec.split(":", 1)[1]
        return _build_hf_tokenizer(model_name)
    return TiktokenAdapter(spec if spec else "cl100k_base")


def _build_hf_tokenizer(model_name: str) -> TokenizerAdapter:
    """Lazy-import transformers to avoid hard dependency."""
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required for hf tokenizer. Install it with: pip install transformers"
        ) from exc

    class HFTokenizerAdapter(TokenizerAdapter):
        def __init__(self, name_or_path: str):
            self._name = name_or_path
            self._tok = AutoTokenizer.from_pretrained(name_or_path)

        def count_tokens(self, text: str) -> int:
            return len(self._tok.encode(text, add_special_tokens=False))

        @property
        def name(self) -> str:
            return f"hf:{self._name}"

    return HFTokenizerAdapter(model_name)


# ── Multiprocessing tokenization ───────────────────────────────────────────
# Worker function lives in a separate lightweight module so that spawn-mode
# child processes only import tiktoken, not the entire app.* tree.
from app.services.dataset._tokenize_worker import mp_tokenize_chunk as _mp_tokenize_chunk


def _tokenize_parallel(
    texts: List[str],
    tokenizer: TokenizerAdapter,
    pool: ProcessPoolExecutor,
) -> List[int]:
    """Dispatch tokenization to *pool* for TiktokenAdapter; fallback otherwise."""
    if not texts:
        return []
    if not isinstance(tokenizer, TiktokenAdapter):
        return tokenizer.count_tokens_batch(texts)

    n_workers = min(_MP_WORKERS, max(1, len(texts) // 64))
    if n_workers <= 1:
        return tokenizer.count_tokens_batch(texts)

    chunk_size = (len(texts) + n_workers - 1) // n_workers
    chunks = [
        (texts[i : i + chunk_size], tokenizer._encoding, TiktokenAdapter._MAX_CHUNK_CHARS)
        for i in range(0, len(texts), chunk_size)
    ]
    chunk_results = list(pool.map(_mp_tokenize_chunk, chunks))
    return [tok for chunk in chunk_results for tok in chunk]


# ── Row normalisation ──────────────────────────────────────────────────────

@dataclass
class NormalisedRow:
    input_text: str
    output_text: str
    turn_count: int


def _safe_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def _parse_json_column(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except (json.JSONDecodeError, ValueError):
            return v
    return v


def _normalise_openai(row: Dict[str, Any], output_mode: str) -> NormalisedRow:
    """OpenAI / Claude format: messages list with role + content."""
    messages = _parse_json_column(row.get("messages", []))
    if not isinstance(messages, list):
        messages = []

    system_text = _safe_str(row.get("system", ""))

    input_parts: list[str] = []
    output_parts: list[str] = []
    if system_text:
        input_parts.append(system_text)

    assistant_indices: list[int] = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "")
        if role == "assistant":
            assistant_indices.append(i)

    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "")
        content = _safe_str(msg.get("content", ""))
        if role == "system":
            input_parts.append(content)
        elif role == "assistant":
            if output_mode == "last" and i != assistant_indices[-1]:
                input_parts.append(content)
            else:
                output_parts.append(content)
        else:
            input_parts.append(content)

    turns = len(assistant_indices)
    return NormalisedRow(
        input_text="\n".join(input_parts),
        output_text="\n".join(output_parts),
        turn_count=max(turns, 1),
    )


def _normalise_sharegpt(row: Dict[str, Any], output_mode: str) -> NormalisedRow:
    """ShareGPT format: conversations/conversation list with from + value."""
    convs = _parse_json_column(
        row.get("conversations") or row.get("conversation", [])
    )
    if not isinstance(convs, list):
        convs = []

    input_parts: list[str] = []
    output_parts: list[str] = []

    assistant_indices: list[int] = []
    for i, msg in enumerate(convs):
        if not isinstance(msg, dict):
            continue
        role = msg.get("from", "")
        if role in ("gpt", "assistant"):
            assistant_indices.append(i)

    for i, msg in enumerate(convs):
        if not isinstance(msg, dict):
            continue
        role = msg.get("from", "")
        value = _safe_str(msg.get("value", ""))
        if role in ("gpt", "assistant"):
            if output_mode == "last" and i != assistant_indices[-1]:
                input_parts.append(value)
            else:
                output_parts.append(value)
        else:
            input_parts.append(value)

    turns = len(assistant_indices)
    return NormalisedRow(
        input_text="\n".join(input_parts),
        output_text="\n".join(output_parts),
        turn_count=max(turns, 1),
    )


def _normalise_gemini(row: Dict[str, Any], output_mode: str) -> NormalisedRow:
    """Gemini format: contents list with role + parts."""
    contents = _parse_json_column(row.get("contents", []))
    if not isinstance(contents, list):
        contents = []

    input_parts: list[str] = []
    output_parts: list[str] = []
    model_indices: list[int] = []

    for i, item in enumerate(contents):
        if not isinstance(item, dict):
            continue
        if item.get("role") == "model":
            model_indices.append(i)

    for i, item in enumerate(contents):
        if not isinstance(item, dict):
            continue
        role = item.get("role", "user")
        parts = item.get("parts", [])
        text = ""
        if isinstance(parts, list):
            text = " ".join(_safe_str(p.get("text", "")) if isinstance(p, dict) else _safe_str(p) for p in parts)
        elif isinstance(parts, str):
            text = parts

        if role == "model":
            if output_mode == "last" and i != model_indices[-1]:
                input_parts.append(text)
            else:
                output_parts.append(text)
        else:
            input_parts.append(text)

    turns = len(model_indices)
    return NormalisedRow(
        input_text="\n".join(input_parts),
        output_text="\n".join(output_parts),
        turn_count=max(turns, 1),
    )


def _normalise_alpaca(row: Dict[str, Any], _output_mode: str) -> NormalisedRow:
    """Alpaca format: instruction + input + output (single-turn)."""
    instruction = _safe_str(row.get("instruction", ""))
    inp = _safe_str(row.get("input", ""))
    out = _safe_str(row.get("output", ""))
    input_text = f"{instruction}\n{inp}".strip() if inp else instruction
    return NormalisedRow(input_text=input_text, output_text=out, turn_count=1)


def _normalise_fallback(row: Dict[str, Any], _output_mode: str) -> NormalisedRow:
    """Fallback: look for common column names."""
    inp = _safe_str(row.get("input") or row.get("prompt") or row.get("query") or row.get("question") or "")
    out = _safe_str(row.get("output") or row.get("response") or row.get("answer") or row.get("completion") or "")
    return NormalisedRow(input_text=inp, output_text=out, turn_count=1)


_NORMALISERS = {
    "openai": _normalise_openai,
    "claude": _normalise_openai,
    "sharegpt": _normalise_sharegpt,
    "llava": _normalise_sharegpt,
    "gemini": _normalise_gemini,
    "alpaca": _normalise_alpaca,
}


def normalise_row(row: Dict[str, Any], schema_format: Optional[str], output_mode: str) -> NormalisedRow:
    fn = _NORMALISERS.get(schema_format or "", _normalise_fallback)
    return fn(row, output_mode)


# ── Histogram helpers ──────────────────────────────────────────────────────

_LENGTH_BOUNDARIES = [0, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]


def _bucket_label(lo: int, hi: Optional[int]) -> str:
    if hi is None:
        return f"{lo}+"
    return f"{lo}-{hi}"


def _build_buckets(values: np.ndarray, boundaries: List[int] | None = None) -> List[LengthDistributionBucket]:
    if boundaries is None:
        boundaries = _LENGTH_BOUNDARIES
    buckets: list[LengthDistributionBucket] = []
    for idx in range(len(boundaries)):
        lo = boundaries[idx]
        hi = boundaries[idx + 1] if idx + 1 < len(boundaries) else None
        if hi is not None:
            count = int(np.sum((values >= lo) & (values < hi)))
        else:
            count = int(np.sum(values >= lo))
        buckets.append(LengthDistributionBucket(range_label=_bucket_label(lo, hi), count=count))
    return buckets


def _turn_histogram(turns: np.ndarray) -> Dict[str, int]:
    return {
        "1": int(np.sum(turns == 1)),
        "2-5": int(np.sum((turns >= 2) & (turns <= 5))),
        "6-10": int(np.sum((turns >= 6) & (turns <= 10))),
        "10+": int(np.sum(turns > 10)),
    }


# ── S3 Parquet streaming ──────────────────────────────────────────────────

def _parse_split_files(config_data: Dict[str, Any], split: str) -> List[Dict[str, str]]:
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
            bucket, key = parts
            file_infos.append({"bucket": bucket, "key": key})
        return file_infos
    return []


@dataclass
class _Accumulator:
    input_tokens: list[int] = field(default_factory=list)
    output_tokens: list[int] = field(default_factory=list)
    input_chars: list[int] = field(default_factory=list)
    output_chars: list[int] = field(default_factory=list)
    turns: list[int] = field(default_factory=list)


_SCHEMA_COLUMNS: Dict[str, List[str]] = {
    "openai": ["messages", "system"],
    "claude": ["messages", "system"],
    "sharegpt": ["conversations", "conversation"],
    "llava": ["conversations", "conversation"],
    "gemini": ["contents"],
    "alpaca": ["instruction", "input", "output"],
}

_FALLBACK_COLUMNS = ["input", "output", "prompt", "response", "query", "answer", "question", "completion"]


def _select_columns(schema_format: Optional[str], available: List[str]) -> Optional[List[str]]:
    """Return columns to read from parquet, or None to read all."""
    wanted = _SCHEMA_COLUMNS.get(schema_format or "", _FALLBACK_COLUMNS)
    cols = [c for c in wanted if c in available]
    return cols if cols else None


def _process_single_file(
    path: str,
    s3: fs.S3FileSystem,
    schema_format: Optional[str],
    tokenizer: TokenizerAdapter,
    pool: ProcessPoolExecutor,
) -> _Accumulator:
    acc = _Accumulator()
    t_open = time.monotonic()
    try:
        pf = pq.ParquetFile(path, filesystem=s3)
    except Exception:
        logger.warning("Failed to open parquet file %s", path, exc_info=True)
        return acc
    logger.info("[sft-stats] opened %s (%.1fms)", path, (time.monotonic() - t_open) * 1000)

    available_cols = [f.name for f in pf.schema_arrow]
    columns = _select_columns(schema_format, available_cols)
    total_seen = 0
    batch_idx = 0

    for batch in pf.iter_batches(batch_size=_BATCH_SIZE, columns=columns):
        t_batch = time.monotonic()
        rows = batch.to_pylist()
        t_parse = time.monotonic()

        normalised = [normalise_row(r, schema_format, _OUTPUT_MODE) for r in rows]

        input_texts = [nr.input_text for nr in normalised]
        output_texts = [nr.output_text for nr in normalised]
        t_norm = time.monotonic()

        all_texts = input_texts + output_texts
        all_tok = _tokenize_parallel(all_texts, tokenizer, pool)
        in_tok = all_tok[:len(input_texts)]
        out_tok = all_tok[len(input_texts):]
        t_tok = time.monotonic()

        acc.input_tokens.extend(in_tok)
        acc.output_tokens.extend(out_tok)
        acc.input_chars.extend(len(t) for t in input_texts)
        acc.output_chars.extend(len(t) for t in output_texts)
        acc.turns.extend(nr.turn_count for nr in normalised)
        total_seen += len(rows)
        batch_idx += 1

        logger.info(
            "[sft-stats] batch %d: %d rows (total %d) | read=%.0fms parse=%.0fms tokenize=%.0fms",
            batch_idx, len(rows), total_seen,
            (t_parse - t_batch) * 1000,
            (t_norm - t_parse) * 1000,
            (t_tok - t_norm) * 1000,
        )

    return acc


def _stream_and_compute(
    file_infos: List[Dict[str, str]],
    schema_format: Optional[str],
    tokenizer: TokenizerAdapter,
) -> _Accumulator:
    s3 = fs.S3FileSystem(
        endpoint_override=S3_DATASETS_BUCKET_PREFIX,
        access_key=S3_ACCESS_KEY,
        secret_key=S3_SECRET_KEY,
    )
    t_start = time.monotonic()
    logger.info("[sft-stats] starting: %d file(s), schema=%s, workers=%d", len(file_infos), schema_format, _MP_WORKERS)
    acc = _Accumulator()
    total_seen = 0
    with ProcessPoolExecutor(max_workers=_MP_WORKERS, mp_context=mp.get_context("spawn")) as pool:
        for file_idx, fi in enumerate(file_infos, 1):
            path = f"{fi['bucket']}/{fi['key']}"
            logger.info("[sft-stats] file %d/%d: %s", file_idx, len(file_infos), path)
            part = _process_single_file(path, s3, schema_format, tokenizer, pool)
            acc.input_tokens.extend(part.input_tokens)
            acc.output_tokens.extend(part.output_tokens)
            acc.input_chars.extend(part.input_chars)
            acc.output_chars.extend(part.output_chars)
            acc.turns.extend(part.turns)
            total_seen += len(part.turns)
    elapsed = time.monotonic() - t_start
    logger.info("[sft-stats] done: %d rows from %d file(s) in %.1fs", total_seen, len(file_infos), elapsed)
    return acc


def _percentiles(arr: np.ndarray) -> Dict[str, int]:
    if len(arr) == 0:
        return {"p50": 0, "p90": 0, "p95": 0, "p99": 0}
    return {
        "p50": int(np.percentile(arr, 50)),
        "p90": int(np.percentile(arr, 90)),
        "p95": int(np.percentile(arr, 95)),
        "p99": int(np.percentile(arr, 99)),
    }


# ── Public API ─────────────────────────────────────────────────────────────

async def compute_sft_stats(
    version,  # DatasetVersionTb
    namespace: str,
    name: str,
    config_name: str,
    split: str,
    tokenizer_spec: str = "tiktoken:cl100k_base",
) -> SftStatsData:
    all_configs = get_configs_list_from_all_configs(parse_json_field(version.all_configs))
    config_data: Optional[Dict[str, Any]] = None
    for cfg in all_configs:
        if isinstance(cfg, dict) and cfg.get("name") == config_name:
            config_data = cfg
            break
    if config_data is None and len(all_configs) == 1 and isinstance(all_configs[0], dict):
        config_data = all_configs[0]
    if config_data is None:
        raise ValueError(f"Config '{config_name}' not found in dataset {namespace}/{name}")

    schema_format = infer_schema_format(config_data)
    file_infos = _parse_split_files(config_data, split)
    if not file_infos:
        raise ValueError(f"No data files found for split '{split}' in config '{config_name}'")

    tokenizer = build_tokenizer(tokenizer_spec)

    acc = await asyncio.to_thread(
        _stream_and_compute, file_infos, schema_format, tokenizer
    )

    n = len(acc.turns)
    if n == 0:
        raise ValueError("No rows processed; dataset may be empty")

    it = np.array(acc.input_tokens, dtype=np.int64)
    ot = np.array(acc.output_tokens, dtype=np.int64)
    ic = np.array(acc.input_chars, dtype=np.int64)
    oc = np.array(acc.output_chars, dtype=np.int64)
    turns = np.array(acc.turns, dtype=np.int64)

    token_stats = SftTokenStats(
        total_input_tokens=int(it.sum()),
        total_output_tokens=int(ot.sum()),
        avg_input_tokens=round(float(it.mean()), 2),
        avg_output_tokens=round(float(ot.mean()), 2),
        percentiles_input=_percentiles(it),
        percentiles_output=_percentiles(ot),
    )

    turn_dist = TurnDistribution(
        histogram=_turn_histogram(turns),
        mean=int(round(float(turns.mean()))),
        median=int(np.median(turns)),
        p95=int(np.percentile(turns, 95)),
        max_turns=int(turns.max()),
    )

    length_dist = TextLengthDistribution(
        input_char_buckets=_build_buckets(ic),
        output_char_buckets=_build_buckets(oc),
        input_token_buckets=_build_buckets(it),
        output_token_buckets=_build_buckets(ot),
    )

    return SftStatsData(
        namespace=namespace,
        name=name,
        config=config_name,
        split=split,
        version_seq=version.version_seq,
        schema_format=schema_format,
        tokenizer=tokenizer.name,
        total_samples=n,
        token_stats=token_stats,
        turn_distribution=turn_dist,
        length_distribution=length_dist,
    )
