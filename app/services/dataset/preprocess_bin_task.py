"""Dataset SFT L1 cache preprocessing task entry point.

Per-split workflow:
  1. Download source split files (parquet/jsonl) from S3 to a local temp directory
  2. Convert the selected split into raw OpenAI-format JSONL (messages/tools)
  3. Run Compass-Tuning ``run_l1_tokenize.py`` to generate SFT L1 cache files
  4. Upload artifacts back to S3
  5. Update DB preprocess_artifacts status
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pyarrow.parquet as pq

from app.config.dataset_preprocess_tokenizers import get_preprocess_tokenizer_preset
from app.infra.config import settings
from app.infra.db import AsyncSessionLocal
from app.infra.s3.client import S3_BUCKET_NAME, get_s3_client
from app.infra.s3.retry import (
    S3_RETRY_MAX_ATTEMPTS,
    is_retryable_s3_read_error,
    s3_retry_sleep_seconds,
)
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.task_registry import register_task
from app.utils.json_utils import get_configs_list_from_all_configs, parse_json_field
from app.utils.preprocess_artifact_utils import (
    build_preprocess_artifact_key,
    build_preprocess_s3_output_prefix,
    normalize_preprocess_seq_length,
)
from app.utils.preprocess_cache_utils import (
    extract_l1_runtime_requirements_from_yaml_text,
    normalize_tokenizer_model,
)

logger = logging.getLogger(__name__)

_L1_BIN_FILENAME = "tokenized.bin"
_L1_IDX_FILENAME = "tokenized.idx"
_L1_DONE_FILENAME = "compass_tokenized.done"
_L1_VALIDATION_FILENAME = "validation.jsonl"
_L1_TEST_FILENAME = "test.jsonl"
# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


async def _merge_preprocess_status(
    version_id: int,
    cache_key: str,
    payload: Dict[str, Any],
) -> None:
    async with AsyncSessionLocal() as session:
        repo = DatasetVersionTbRepository(session)
        ok = await repo.merge_json_key(version_id, "preprocess_artifacts", cache_key, payload)
        if not ok:
            logger.error("[preprocess_bin] merge_json_key failed version_id=%s key=%s", version_id, cache_key)
        await session.commit()


def _upload_file_to_s3(local_path: str, bucket: str, s3_key: str) -> str:
    """Upload a local file to S3, return s3://bucket/key."""
    s3 = get_s3_client()
    logger.info("[preprocess_bin] uploading %s -> s3://%s/%s", local_path, bucket, s3_key)
    s3.upload_file(local_path, bucket, s3_key)
    return f"s3://{bucket}/{s3_key}"


def _remove_local_files(paths: List[str], *, reason: str) -> None:
    """Best-effort cleanup for intermediate local files that are no longer needed."""
    removed = 0
    for path in paths:
        try:
            os.remove(path)
            removed += 1
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning("[preprocess_bin] failed to remove %s (%s): %s", path, reason, exc)
    if removed:
        logger.info("[preprocess_bin] removed %d local file(s) (%s)", removed, reason)


# ---------------------------------------------------------------------------
# S3 split files → raw OpenAI JSONL
# ---------------------------------------------------------------------------

def _parse_split_files(config_data: Dict[str, Any], split: str) -> List[Dict[str, str]]:
    """Extract file info (bucket, key, type) for a split from the config structure."""
    for s in config_data.get("splits", []):
        if s.get("name") != split:
            continue
        files = s.get("files") or s.get("data_files") or []
        infos: List[Dict[str, str]] = []
        for f in files:
            if not isinstance(f, dict):
                continue
            s3_path = str(f.get("s3_path") or "").strip()
            path = s3_path[5:] if s3_path.startswith("s3://") else s3_path
            parts = path.split("/", 1)
            if len(parts) != 2:
                continue
            ftype = str(f.get("type") or f.get("filename") or "").lower()
            infos.append({"bucket": parts[0], "key": parts[1], "type": ftype})
        return infos
    return []


def _download_s3_files(file_infos: List[Dict[str, str]], dest_dir: str) -> List[str]:
    """Download S3 files to local dest_dir, return list of local paths."""
    s3 = get_s3_client()
    local_paths: List[str] = []
    for i, info in enumerate(file_infos):
        ext = ".parquet" if "parquet" in info.get("type", "") else ""
        if not ext:
            key_lower = info["key"].lower()
            if key_lower.endswith(".parquet"):
                ext = ".parquet"
            elif key_lower.endswith(".jsonl") or key_lower.endswith(".ndjson"):
                ext = ".jsonl"
            elif key_lower.endswith(".json"):
                ext = ".json"
            else:
                ext = ".parquet"
        local_path = os.path.join(dest_dir, f"part_{i:04d}{ext}")
        logger.info("[preprocess_bin] downloading s3://%s/%s -> %s", info["bucket"], info["key"], local_path)
        for attempt in range(1, S3_RETRY_MAX_ATTEMPTS + 1):
            try:
                s3.download_file(info["bucket"], info["key"], local_path)
                break
            except Exception as exc:
                retryable = is_retryable_s3_read_error(exc)
                is_last_attempt = attempt >= S3_RETRY_MAX_ATTEMPTS
                try:
                    if os.path.exists(local_path):
                        os.remove(local_path)
                except OSError as cleanup_exc:
                    logger.warning(
                        "[preprocess_bin] failed to remove partial download %s after attempt %s/%s: %s",
                        local_path,
                        attempt,
                        S3_RETRY_MAX_ATTEMPTS,
                        cleanup_exc,
                    )
                if retryable and not is_last_attempt:
                    delay = s3_retry_sleep_seconds(attempt)
                    logger.warning(
                        "[preprocess_bin] download failed, retrying s3://%s/%s -> %s attempt=%s/%s sleep_seconds=%.2f error=%s",
                        info["bucket"],
                        info["key"],
                        local_path,
                        attempt,
                        S3_RETRY_MAX_ATTEMPTS,
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                    continue
                logger.warning(
                    "[preprocess_bin] download failed s3://%s/%s -> %s attempt=%s/%s retryable=%s error=%s",
                    info["bucket"],
                    info["key"],
                    local_path,
                    attempt,
                    S3_RETRY_MAX_ATTEMPTS,
                    retryable,
                    exc,
                    exc_info=True,
                )
                raise
        local_paths.append(local_path)
    return local_paths


def _parse_json_maybe(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    s = value.strip()
    if not s or s[0] not in "[{":
        return value
    try:
        return json.loads(s)
    except Exception:
        return value


def _normalize_openai_record(obj: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return None
    messages = _parse_json_maybe(obj.get("messages"))
    if not isinstance(messages, list):
        return None
    record: Dict[str, Any] = {"messages": messages}
    tools = _parse_json_maybe(obj.get("tools"))
    if tools is not None:
        record["tools"] = tools
    system = obj.get("system")
    if system is not None:
        record["system"] = system
    return record


def _append_openai_record(fout, obj: Any) -> int:
    record = _normalize_openai_record(obj)
    if record is None:
        return 0
    fout.write(json.dumps(record, ensure_ascii=False))
    fout.write("\n")
    return 1


def _parquet_to_raw_openai_jsonl(parquet_path: str, fout) -> int:
    row_count = 0
    parquet_file = pq.ParquetFile(parquet_path)
    available_cols = list(parquet_file.schema_arrow.names)
    if "messages" not in available_cols:
        raise ValueError(
            f"Parquet {parquet_path} missing required 'messages' column; actual columns: {available_cols}"
        )
    columns = [c for c in ("messages", "tools", "system") if c in available_cols]
    for batch in parquet_file.iter_batches(batch_size=4096, columns=columns):
        for row in batch.to_pylist():
            row_count += _append_openai_record(fout, row)
    return row_count


def _jsonl_to_raw_openai_jsonl(jsonl_path: str, fout) -> int:
    row_count = 0
    with open(jsonl_path, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            row_count += _append_openai_record(fout, obj)
    return row_count


def _json_to_raw_openai_jsonl(json_path: str, fout) -> int:
    row_count = 0
    with open(json_path, "r", encoding="utf-8") as fin:
        obj = json.load(fin)
    if isinstance(obj, list):
        for item in obj:
            row_count += _append_openai_record(fout, item)
    else:
        row_count += _append_openai_record(fout, obj)
    return row_count


def _export_raw_openai_jsonl(source_paths: List[str], output_jsonl: str) -> int:
    row_count = 0
    with open(output_jsonl, "w", encoding="utf-8") as fout:
        for path in source_paths:
            suffix = os.path.splitext(path)[1].lower()
            if suffix == ".parquet":
                row_count += _parquet_to_raw_openai_jsonl(path, fout)
            elif suffix == ".jsonl":
                row_count += _jsonl_to_raw_openai_jsonl(path, fout)
            elif suffix == ".json":
                row_count += _json_to_raw_openai_jsonl(path, fout)
            else:
                raise ValueError(f"Unsupported source file for bin preprocess: {path}")
    logger.info("[preprocess_bin] exported raw OpenAI JSONL -> %s (%d rows)", output_jsonl, row_count)
    return row_count


# ---------------------------------------------------------------------------
# Compass-Tuning subprocess
# ---------------------------------------------------------------------------

_PIPE_COLLECTOR_MAX_LINES = 1000


async def _stream_pipe(pipe: asyncio.StreamReader, tag: str, collector: List[str]) -> None:
    """Read lines from a subprocess pipe and log them in real time.

    Only the last _PIPE_COLLECTOR_MAX_LINES lines are kept in collector
    to bound memory usage for long-running preprocessing jobs.
    """
    while True:
        raw = await pipe.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").rstrip("\n\r")
        collector.append(line)
        if len(collector) > _PIPE_COLLECTOR_MAX_LINES:
            collector.pop(0)
        if tag == "stdout":
            logger.info("[l1-tokenize-stdout] %s", line)
        else:
            logger.warning("[l1-tokenize-stderr] %s", line)


def _project_root() -> str:
    return os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )


def _resolve_compass_l1_script_path() -> str:
    """Resolve vendored Compass L1 tokenize script to an absolute path."""
    script = settings.compass_l1_tokenize_script
    if not os.path.isabs(script):
        script = os.path.join(_project_root(), script)
    return script


def _resolve_compass_l1_config_path(config_path: str, *, script_path: str) -> str:
    """Resolve a preset config path relative to the vendored L1 script root."""
    if os.path.isabs(config_path):
        return config_path
    compass_root = os.path.dirname(os.path.abspath(script_path))
    return os.path.join(compass_root, config_path)


def _load_l1_runtime_requirements(config_path: str) -> Dict[str, Any]:
    script = _resolve_compass_l1_script_path()
    config_abs = _resolve_compass_l1_config_path(config_path, script_path=script)
    with open(config_abs, "r", encoding="utf-8") as f:
        return extract_l1_runtime_requirements_from_yaml_text(f.read())


async def _run_compass_l1_tokenize(
    input_jsonl: str,
    output_dir: str,
    config_path: str,
    seq_length: Optional[int],
) -> Tuple[int, str, str]:
    """Run vendored Compass L1 tokenize script, returns (returncode, stdout, stderr)."""
    script = _resolve_compass_l1_script_path()
    if not os.path.isfile(script):
        raise FileNotFoundError(
            f"Vendored Compass L1 tokenize script not found: {script}. "
            f"Override via env COMPASS_L1_TOKENIZE_SCRIPT or restore vendor/compass_tuning_l1/run_l1_tokenize.py"
        )
    config_abs = _resolve_compass_l1_config_path(config_path, script_path=script)
    if not os.path.isfile(config_abs):
        raise FileNotFoundError(f"Compass-Tuning L1 config not found: {config_abs}")

    cmd = [
        sys.executable, script,
        "--config", config_abs,
        "--raw-data", input_jsonl,
        "--output-dir", output_dir,
    ]
    if seq_length is not None:
        cmd.extend(["--seq-length", str(int(seq_length))])

    logger.info("[preprocess_bin] running Compass L1 tokenize: %s", " ".join(cmd))

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=os.path.dirname(os.path.abspath(script)),
    )

    stdout_lines: List[str] = []
    stderr_lines: List[str] = []
    await asyncio.gather(
        _stream_pipe(proc.stdout, "stdout", stdout_lines),  # type: ignore[arg-type]
        _stream_pipe(proc.stderr, "stderr", stderr_lines),  # type: ignore[arg-type]
    )
    await proc.wait()

    stdout_str = "\n".join(stdout_lines)
    stderr_str = "\n".join(stderr_lines)
    return proc.returncode or 0, stdout_str, stderr_str


# ---------------------------------------------------------------------------
# Task entry point
# ---------------------------------------------------------------------------

@register_task(
    "dataset_preprocess_bin.run",
    description="Dataset SFT L1 cache preprocess via Compass-Tuning run_l1_tokenize.py",
)
async def run_dataset_preprocess_bin_task(task_payload: Optional[Dict[str, Any]] = None) -> None:
    if not task_payload:
        logger.error("[preprocess_bin] empty payload")
        return

    version_id = task_payload.get("version_id")
    config_name = str(task_payload.get("config_name") or "default").strip() or "default"
    splits = task_payload.get("splits") or []
    tokenizer_preset = str(task_payload.get("tokenizer_preset") or "").strip()
    tokenizer_spec = str(task_payload.get("tokenizer_spec") or "").strip()
    seq_length_override = normalize_preprocess_seq_length(task_payload.get("seq_length"))
    namespace = task_payload.get("namespace", "?")
    repo_name = task_payload.get("repo_name", "?")
    version_seq = str(task_payload.get("version_seq") or "main").strip() or "main"

    if not version_id:
        logger.error("[preprocess_bin] missing version_id: %s", task_payload)
        return
    if not isinstance(splits, list) or not splits:
        logger.error("[preprocess_bin] missing splits: %s", task_payload)
        return
    if not tokenizer_preset or not tokenizer_spec:
        logger.error("[preprocess_bin] missing tokenizer fields: %s", task_payload)
        return

    version_id_int = int(version_id)
    preset = get_preprocess_tokenizer_preset(tokenizer_preset)
    if preset is None:
        raise ValueError(f"Unknown tokenizer_preset: {tokenizer_preset!r}")
    l1_config_path = str(preset.l1_config_path or "").strip()
    if not l1_config_path:
        raise ValueError(
            f"Tokenizer preset {tokenizer_preset!r} does not define a Compass L1 config mapping"
        )
    l1_runtime_requirements = _load_l1_runtime_requirements(l1_config_path)
    effective_tokenizer_model = normalize_tokenizer_model(
        l1_runtime_requirements.get("tokenizer_model") or tokenizer_spec
    )
    effective_tokenizer_family = l1_runtime_requirements.get("tokenizer_family")
    effective_seq_length = normalize_preprocess_seq_length(
        seq_length_override
        if seq_length_override is not None
        else l1_runtime_requirements.get("seq_length")
    )

    logger.info(
        "[preprocess_bin] START %s/%s version_id=%s config=%s splits=%s preset=%s config_template=%s tokenizer=%s seq_length=%s",
        namespace,
        repo_name,
        version_id,
        config_name,
        splits,
        tokenizer_preset,
        l1_config_path,
        effective_tokenizer_model,
        effective_seq_length,
    )

    # Load version to get file info
    async with AsyncSessionLocal() as session:
        ver_repo = DatasetVersionTbRepository(session)
        version = await ver_repo.get_by_id(version_id_int)
        if version is None:
            raise ValueError(f"version not found: {version_id_int}")
        schema_format = str(getattr(version, "schema_format", "") or "").strip().lower()
        if schema_format != "openai":
            raise ValueError(
                f"Only OpenAI schema_format is supported for bin preprocessing (got {schema_format!r})"
            )
        all_cfgs = get_configs_list_from_all_configs(parse_json_field(version.all_configs))

    target_cfg: Optional[Dict[str, Any]] = None
    for c in all_cfgs:
        if not isinstance(c, dict):
            continue
        cn = str(c.get("name") or "default").strip() or "default"
        if cn == config_name:
            target_cfg = c
            break
    if target_cfg is None:
        raise ValueError(f"config_name not found in version: {config_name}")

    # Process each split
    base_work_dir = settings.preprocess_work_dir
    os.makedirs(base_work_dir, exist_ok=True)

    normalized_splits = [str(s).strip() or "default" for s in splits]

    for idx, sn in enumerate(normalized_splits):
        cache_key = build_preprocess_artifact_key(
            tokenizer_preset,
            config_name,
            sn,
            effective_seq_length,
        )
        work_dir = tempfile.mkdtemp(prefix=f"preproc_{version_id}_{sn}_", dir=base_work_dir)
        split_started_at = _utc_now_iso()
        split_started_monotonic = time.monotonic()

        try:
            await _merge_preprocess_status(version_id_int, cache_key, {
                "status": "running",
                "tokenizer_preset": tokenizer_preset,
                "tokenizer_spec": tokenizer_spec,
                "tokenizer_model": effective_tokenizer_model,
                "tokenizer_family": effective_tokenizer_family,
                "seq_length": effective_seq_length,
                "config_name": config_name,
                "split_name": sn,
                "artifact_kind": "compass_sft_l1_cache",
                "impl": "compass_run_l1_tokenize",
                "config_template": l1_config_path,
                "started_at": split_started_at,
                "updated_at": _utc_now_iso(),
            })
            await _process_single_split(
                version_id=version_id_int,
                namespace=namespace,
                repo_name=repo_name,
                version_seq=version_seq,
                config_name=config_name,
                config_data=target_cfg,
                split_name=sn,
                    tokenizer_preset=tokenizer_preset,
                    tokenizer_spec=tokenizer_spec,
                    tokenizer_model=effective_tokenizer_model,
                    tokenizer_family=effective_tokenizer_family,
                    seq_length=effective_seq_length,
                    l1_config_path=l1_config_path,
                    cache_key=cache_key,
                work_dir=work_dir,
                started_at=split_started_at,
            )
        except Exception as e:
            err = str(e)[:500]
            logger.exception("[preprocess_bin] failed split=%s version_id=%s", sn, version_id)
            now = _utc_now_iso()
            elapsed_seconds = max(time.monotonic() - split_started_monotonic, 0.0)
            # Mark current failed split and all remaining unprocessed splits as failed
            for remaining_sn in normalized_splits[idx:]:
                remaining_key = build_preprocess_artifact_key(
                    tokenizer_preset,
                    config_name,
                    remaining_sn,
                    effective_seq_length,
                )
                remaining_msg = err if remaining_sn == sn else f"Cancelled due to split {sn!r} failure"
                await _merge_preprocess_status(version_id_int, remaining_key, {
                    "status": "failed",
                    "tokenizer_preset": tokenizer_preset,
                    "tokenizer_spec": tokenizer_spec,
                    "tokenizer_model": effective_tokenizer_model,
                    "tokenizer_family": effective_tokenizer_family,
                    "seq_length": effective_seq_length,
                    "config_name": config_name,
                    "split_name": remaining_sn,
                    "artifact_kind": "compass_sft_l1_cache",
                    "impl": "compass_run_l1_tokenize",
                    "config_template": l1_config_path,
                    "message": remaining_msg,
                    "started_at": split_started_at if remaining_sn == sn else None,
                    "finished_at": now,
                    "elapsed_seconds": elapsed_seconds if remaining_sn == sn else None,
                    "updated_at": now,
                })
            raise
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    logger.info(
        "[preprocess_bin] FINISH %s/%s version_id=%s config=%s (%d split(s))",
        namespace, repo_name, version_id, config_name, len(splits),
    )


async def _process_single_split(
    *,
    version_id: int,
    namespace: str,
    repo_name: str,
    version_seq: str,
    config_name: str,
    config_data: Dict[str, Any],
    split_name: str,
    tokenizer_preset: str,
    tokenizer_spec: str,
    tokenizer_model: Optional[str],
    tokenizer_family: Optional[str],
    seq_length: Optional[int],
    l1_config_path: str,
    cache_key: str,
    work_dir: str,
    started_at: str,
) -> None:
    """Process a single split: download source files → raw OpenAI JSONL → Compass L1 → upload → update status."""
    t_split_start = time.monotonic()

    # 1) Resolve and download source files for this split.
    file_infos = _parse_split_files(config_data, split_name)
    if not file_infos:
        raise ValueError(f"split {split_name!r} has no source files in config {config_name!r}")
    source_dir = os.path.join(work_dir, "source")
    os.makedirs(source_dir, exist_ok=True)
    t0 = time.monotonic()
    local_files = await asyncio.get_event_loop().run_in_executor(
        None,
        _download_s3_files,
        file_infos,
        source_dir,
    )
    logger.info(
        "[preprocess_bin] split=%s: downloaded %d source file(s) in %.1fs",
        split_name,
        len(local_files),
        time.monotonic() - t0,
    )

    # 2) Convert selected split to raw OpenAI JSONL from local parquet/jsonl source files.
    t0 = time.monotonic()
    input_jsonl = os.path.join(work_dir, "input.jsonl")
    row_count = await asyncio.get_event_loop().run_in_executor(
        None,
        _export_raw_openai_jsonl,
        local_files,
        input_jsonl,
    )
    _remove_local_files(local_files, reason=f"raw OpenAI JSONL exported for split={split_name}")

    if row_count == 0:
        raise ValueError(
            f"split {split_name!r}: converted raw JSONL is empty (0 rows), "
            "check if source data contains OpenAI-format messages"
        )

    jsonl_size = os.path.getsize(input_jsonl)
    logger.info(
        "[preprocess_bin] split=%s: raw JSONL export done — %d rows, %.1f MB, %.1fs",
        split_name, row_count, jsonl_size / 1048576, time.monotonic() - t0,
    )

    # 3) Run Compass-Tuning run_l1_tokenize.py
    t0 = time.monotonic()
    output_dir = os.path.join(work_dir, "output", split_name)
    os.makedirs(output_dir, exist_ok=True)
    logger.info("[preprocess_bin] split=%s: starting Compass L1 tokenize ...", split_name)

    returncode, stdout, stderr = await _run_compass_l1_tokenize(
        input_jsonl=input_jsonl,
        output_dir=output_dir,
        config_path=l1_config_path,
        seq_length=seq_length,
    )
    tokenize_elapsed = time.monotonic() - t0
    if returncode != 0:
        raise RuntimeError(
            f"Compass run_l1_tokenize.py exited with code {returncode} after {tokenize_elapsed:.1f}s. "
            f"stderr(last 500): {stderr[-500:]}"
        )
    logger.info("[preprocess_bin] split=%s: Compass L1 tokenize done in %.1fs", split_name, tokenize_elapsed)

    bin_local = os.path.join(output_dir, _L1_BIN_FILENAME)
    idx_local = os.path.join(output_dir, _L1_IDX_FILENAME)
    done_local = os.path.join(output_dir, _L1_DONE_FILENAME)
    validation_local = os.path.join(output_dir, _L1_VALIDATION_FILENAME)
    test_local = os.path.join(output_dir, _L1_TEST_FILENAME)
    required_outputs = [bin_local, idx_local, done_local]
    if not all(os.path.isfile(path) for path in required_outputs):
        raise FileNotFoundError(
            "Compass L1 tokenize did not produce expected output files: "
            f"{required_outputs}. stdout(last 500): {stdout[-500:]}"
        )
    _remove_local_files([input_jsonl], reason=f"compass l1 output ready for split={split_name}")

    bin_size = os.path.getsize(bin_local)
    idx_size = os.path.getsize(idx_local)
    done_size = os.path.getsize(done_local)
    validation_exists = os.path.isfile(validation_local)
    test_exists = os.path.isfile(test_local)
    validation_size = os.path.getsize(validation_local) if validation_exists else 0
    test_size = os.path.getsize(test_local) if test_exists else 0
    logger.info(
        "[preprocess_bin] split=%s: generated tokenized.bin=%.1f MB, tokenized.idx=%.1f KB",
        split_name, bin_size / 1048576, idx_size / 1024,
    )

    # 4) Upload to S3
    t0 = time.monotonic()
    s3_prefix = build_preprocess_s3_output_prefix(
        namespace,
        repo_name,
        version_seq,
        tokenizer_preset,
        config_name,
        split_name,
        seq_length,
    )
    bucket = S3_BUCKET_NAME

    bin_s3_key = f"{s3_prefix}/{_L1_BIN_FILENAME}"
    idx_s3_key = f"{s3_prefix}/{_L1_IDX_FILENAME}"
    done_s3_key = f"{s3_prefix}/{_L1_DONE_FILENAME}"
    validation_s3_key = f"{s3_prefix}/{_L1_VALIDATION_FILENAME}"
    test_s3_key = f"{s3_prefix}/{_L1_TEST_FILENAME}"

    bin_s3_path = await asyncio.get_event_loop().run_in_executor(
        None, _upload_file_to_s3, bin_local, bucket, bin_s3_key,
    )
    idx_s3_path = await asyncio.get_event_loop().run_in_executor(
        None, _upload_file_to_s3, idx_local, bucket, idx_s3_key,
    )
    done_s3_path = await asyncio.get_event_loop().run_in_executor(
        None, _upload_file_to_s3, done_local, bucket, done_s3_key,
    )
    validation_s3_path = None
    if validation_exists:
        validation_s3_path = await asyncio.get_event_loop().run_in_executor(
            None, _upload_file_to_s3, validation_local, bucket, validation_s3_key,
        )
    test_s3_path = None
    if test_exists:
        test_s3_path = await asyncio.get_event_loop().run_in_executor(
            None, _upload_file_to_s3, test_local, bucket, test_s3_key,
        )
    logger.info(
        "[preprocess_bin] split=%s: S3 upload done in %.1fs",
        split_name, time.monotonic() - t0,
    )

    # 5) Update DB
    finished_at = _utc_now_iso()
    elapsed_seconds = max(time.monotonic() - t_split_start, 0.0)
    await _merge_preprocess_status(version_id, cache_key, {
        "status": "ready",
        "tokenizer_preset": tokenizer_preset,
        "tokenizer_spec": tokenizer_spec,
        "tokenizer_model": tokenizer_model,
        "tokenizer_family": tokenizer_family,
        "seq_length": seq_length,
        "config_name": config_name,
        "split_name": split_name,
        "artifact_kind": "compass_sft_l1_cache",
        "impl": "compass_run_l1_tokenize",
        "config_template": l1_config_path,
        "bin_path": bin_s3_path,
        "idx_path": idx_s3_path,
        "done_path": done_s3_path,
        "validation_path": validation_s3_path,
        "test_path": test_s3_path,
        "bin_size_bytes": bin_size,
        "idx_size_bytes": idx_size,
        "done_size_bytes": done_size,
        "validation_size_bytes": validation_size if validation_exists else None,
        "test_size_bytes": test_size if test_exists else None,
        "row_count": row_count,
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_seconds": elapsed_seconds,
        "updated_at": _utc_now_iso(),
    })
    logger.info(
        "[preprocess_bin] split=%s DONE — total %.1fs, bin=%s idx=%s done=%s rows=%d",
        split_name, time.monotonic() - t_split_start, bin_s3_path, idx_s3_path, done_s3_path, row_count,
    )
