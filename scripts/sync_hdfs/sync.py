#!/usr/bin/env python3
"""Incrementally list parquet file metadata from HDFS and write to a local JSONL file.

Supports resume: re-run the same call and it skips already-written records.

Jupyter usage:
    sync("hdfs://D2/projects/llm_algo/hdfs/dev/shikang.ng/.../twentytrillion_v1_5_data_part_selected_ids_with_tokens")
    sync("hdfs://D2/projects/...", output="result.jsonl")
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import boto3
from botocore.config import Config
import pyarrow as pa
import pyarrow.fs as pa_fs
import pyarrow.parquet as pq

S3_ENDPOINT_URL = "https://proxy.uss.s3.sz.shopee.io"
S3_ACCESS_KEY = "50074957"
S3_SECRET_KEY = "WJdtMzJEvcHRbDjJfqMuvMWfJPhWEnZB"
S3_REGION = os.environ.get("S3_REGION", "us-east-1")
S3_BUCKET = "caobo_test"

KNOWN_NAMESPACES = {"D2", "R2"}
PARQUET_PATTERN = re.compile(r'^part-(\d+)-([0-9a-f-]+)-c000$')


def setup_hadoop_env():
    hadoop_home = os.environ.get("HADOOP_HOME")
    if not hadoop_home:
        raise RuntimeError("HADOOP_HOME is not set")
    os.environ["HADOOP_CONF_DIR"] = os.path.join(hadoop_home, "etc", "hadoop")
    os.environ["CLASSPATH"] = subprocess.check_output(
        ["hadoop", "classpath", "--glob"], text=True
    ).strip()
    os.environ["LD_LIBRARY_PATH"] = (
        os.environ.get("LD_LIBRARY_PATH", "") + f":{hadoop_home}/lib/native"
    )


def parse_hdfs_url(url: str) -> tuple[str, str]:
    """Parse 'hdfs://D2/path/to/dir' into (namespace, path)."""
    parsed = urlparse(url)
    if parsed.scheme != "hdfs":
        raise ValueError(f"Expected hdfs:// URL, got '{url}'")
    namespace = parsed.hostname.upper()
    if namespace not in KNOWN_NAMESPACES:
        print(f"Warning: namespace '{namespace}' not in {KNOWN_NAMESPACES}", file=sys.stderr)
    path = parsed.path
    if not path or path == "/":
        raise ValueError(f"No path provided in URL '{url}'")
    return namespace, path


def _load_done_paths(path: str) -> set[str]:
    """Load rel_path values already written to the JSONL file."""
    done = set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("type") == "schema":
                    continue
                done.add(rec["rel_path"])
    except FileNotFoundError:
        pass
    return done


def _get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL,
        region_name=S3_REGION,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        config=Config(s3={"addressing_style": "path"}),
    )


def _upload_to_s3(local_path: str, s3_key: str | None = None) -> str:
    """Upload a local file to the ray_test S3 bucket. Returns the S3 key."""
    s3_key = s3_key or os.path.basename(local_path)
    client = _get_s3_client()
    print(f"Uploading {local_path} → s3://{S3_BUCKET}/{s3_key} ...")
    client.upload_file(local_path, S3_BUCKET, s3_key)
    print(f"Upload complete: s3://{S3_BUCKET}/{s3_key}")
    return s3_key


SAMPLE_TIERS = [
    (4_000,  50),
    (10_000, 30),
    (20_000, 10),
]
SAMPLE_ROWS_FALLBACK = 5
DATASETS_S3_BUCKET = "datasets"


def _calc_rows_per_file(num_files: int) -> int:
    for threshold, rows in SAMPLE_TIERS:
        if num_files <= threshold:
            return rows
    return SAMPLE_ROWS_FALLBACK


def _extract_sample_parquet(hdfs, parquet_paths: list[str], max_rows_per_file: int | None = None) -> str:
    """Read up to *max_rows_per_file* from each parquet file on HDFS.

    If *max_rows_per_file* is None, it is automatically determined based on
    the total number of files (fewer files → more rows per file).

    Uses streaming write (ParquetWriter) to avoid accumulating all samples
    in memory. Each file's sample is written to disk immediately.

    Per file, only row group 0 is read; rows are decoded in small batches via
    ``iter_batches`` until *max_rows_per_file* rows (same semantics as before,
    without loading the entire first row group at once).

    Returns the path to a local temporary parquet file.
    """
    if max_rows_per_file is None:
        max_rows_per_file = _calc_rows_per_file(len(parquet_paths))
    print(f"[sample] {len(parquet_paths)} files, sampling up to {max_rows_per_file} rows per file")

    fd, local_path = tempfile.mkstemp(suffix=".parquet")
    os.close(fd)

    writer: pq.ParquetWriter | None = None
    writer_lock = threading.Lock()
    sampled = 0
    total_rows = 0
    total_files = len(parquet_paths)
    completed = 0

    def _read_one(path: str) -> pa.Table | None:
        try:
            pf = pq.ParquetFile(path, filesystem=hdfs)
            if pf.num_row_groups < 1:
                return None
            max_rows = max_rows_per_file
            if max_rows <= 0:
                return None
            batches: list[pa.RecordBatch] = []
            n = 0
            batch_size = max(1, min(1024, max_rows))
            for batch in pf.iter_batches(
                batch_size=batch_size,
                row_groups=[0],
            ):
                need = max_rows - n
                if need <= 0:
                    break
                take = min(batch.num_rows, need)
                if take < batch.num_rows:
                    batch = batch.slice(0, take)
                batches.append(batch)
                n += take
                if n >= max_rows:
                    break
            if not batches:
                # Row group 0 存在但 0 行（或 iter 未产出 batch）时，与原先 read_row_group(0) 一致
                t0 = pf.read_row_group(0)
                if t0.num_rows > max_rows:
                    t0 = t0.slice(0, max_rows)
                return t0
            return pa.Table.from_batches(batches)
        except Exception as exc:
            print(f"Warning: failed to sample {path}: {exc}", file=sys.stderr)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(_read_one, p): p for p in parquet_paths}
        for future in as_completed(futures):
            table = future.result()
            with writer_lock:
                completed += 1
                if table is not None:
                    if writer is None:
                        writer = pq.ParquetWriter(local_path, table.schema)
                    writer.write_table(table)
                    sampled += 1
                    total_rows += table.num_rows
                    del table
                if completed % 500 == 0 or completed == total_files:
                    print(f"[sample] {completed}/{total_files} files processed, {total_rows} rows so far")

    if writer is not None:
        writer.close()

    if sampled == 0:
        os.remove(local_path)
        raise ValueError("No rows could be read from any file")

    print(f"Extracted sample: {total_rows} rows from {sampled}/{total_files} files → {local_path}")
    return local_path


def _compute_file_hash(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _upload_sample_to_datasets_s3(
    local_path: str, namespace: str, repo_name: str, content_hash: str,
) -> str:
    """Upload sample parquet to the *datasets* S3 bucket. Returns ``s3://`` URI."""
    filename = "sample.parquet"
    s3_key = f"{namespace}/{repo_name}/main/default/train/{content_hash}/{filename}"
    s3_uri = f"s3://{DATASETS_S3_BUCKET}/{s3_key}"
    client = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL,
        region_name=S3_REGION,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        config=Config(s3={"addressing_style": "path"}),
    )
    print(f"Uploading sample → {s3_uri} ...")
    client.upload_file(local_path, DATASETS_S3_BUCKET, s3_key)
    print(f"Sample upload complete: {s3_uri}")
    return s3_uri


def _compress_output(jsonl_path: str, hdfs_path: str) -> str:
    """Read the JSONL working file and produce a compressed JSON file.

    Streams through the JSONL line by line — each record is processed into the
    intermediate compression structures immediately and then discarded, so the
    full ``records`` list is never materialised in memory.
    """
    schema = None
    dir_d: dict[str, str] = {}
    mtime_d: dict[str, str] = {}
    uuid_d: dict[str, str] = {}
    ext_d: dict[str, str] = {}
    counters = {"D": [0], "T": [0], "U": [0], "E": [0]}

    def _id(d: dict, val: str, prefix: str) -> str:
        if val not in d:
            d[val] = f"{prefix}{counters[prefix][0]}"
            counters[prefix][0] += 1
        return d[val]

    groups: dict[tuple, list] = defaultdict(list)
    others: list[str] = []
    total_bytes = 0
    total_rows = 0
    num_files = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("type") == "schema":
                schema = rec["schema"]
                continue

            num_files += 1
            total_bytes += rec["byte_size"]
            total_rows += rec["num_rows"]

            rel = rec["rel_path"]
            dir_part, filename = (rel.rsplit("/", 1) if "/" in rel else ("", rel))

            dot = filename.find(".")
            if dot > 0:
                name_part, extension = filename[:dot], filename[dot:]
            else:
                name_part, extension = filename, ""

            mtime_val = rec.get("mtime") or ""
            m = PARQUET_PATTERN.match(name_part)

            if m:
                dk = _id(dir_d, dir_part, "D")
                uk = _id(uuid_d, m.group(2), "U")
                ek = _id(ext_d, extension, "E") if extension else ""
                mk = _id(mtime_d, mtime_val, "T")
                groups[(dk, uk, ek)].append(
                    f"{m.group(1)}:{rec['byte_size']}:{rec['num_rows']}:{rec['num_row_groups']}:{mk}"
                )
            else:
                dk = _id(dir_d, dir_part, "D")
                ek = _id(ext_d, extension, "E") if extension else ""
                mk = _id(mtime_d, mtime_val, "T")
                others.append(
                    f"{dk}|{name_part}|{ek}|{rec['byte_size']}|{rec['num_rows']}|{rec['num_row_groups']}|{mk}"
                )

    lines: list[str] = []
    for key in sorted(groups, key=lambda x: (int(x[0][1:]) if x[0][1:].isdigit() else 0, x[1], x[2])):
        dk, uk, ek = key
        items = groups[key]
        items.sort(key=lambda x: int(x.split(":")[0]))
        lines.append(f"#{dk}|{uk}|{ek}")
        lines.extend(items)

    if others:
        lines.append("#OTHER")
        lines.extend(others)

    compressed = {
        "source": "HDFS",
        "path": hdfs_path,
        "num_files": num_files,
        "total_bytes": total_bytes,
        "total_rows": total_rows,
        "schema": schema,
        "snapshots": "\n".join(lines),
        "dict": {
            "dir": {v: k for k, v in dir_d.items()},
            "uuid": {v: k for k, v in uuid_d.items()},
            "ext": {v: k for k, v in ext_d.items()},
            "datetime": {v: k for k, v in mtime_d.items()},
        },
    }

    out_path = jsonl_path.rsplit(".", 1)[0] + ".json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(compressed, f, ensure_ascii=False)

    jsonl_size = os.path.getsize(jsonl_path)
    json_size = os.path.getsize(out_path)
    ratio = json_size / jsonl_size * 100 if jsonl_size else 0
    print(f"Compressed {jsonl_size:,} → {json_size:,} bytes ({ratio:.1f}%): {out_path}")
    return out_path


def _default_output_path(hdfs_path: str) -> str:
    dir_name = os.path.basename(hdfs_path.rstrip("/"))
    dir_name = re.sub(r"[^\w.\-]", "_", dir_name)
    return f"{dir_name}.jsonl"


# ── Dataset registration ──────────────────────────────────────────

COMPASS_API_BASE_URL = os.environ.get("COMPASS_API_BASE_URL", "")
COMPASS_API_TOKEN = os.environ.get("COMPASS_API_TOKEN", "")


def register_dataset(
    spec_path: str,
    *,
    api_base_url: str | None = None,
    token: str | None = None,
    namespace: str,
    repo_name: str,
    description: str | None = None,
    sample: dict | None = None,
) -> dict:
    """Register the compressed HDFS snapshot as a Compass dataset.

    Calls POST /api/datasets/register-hdfs on the astrolabe server.

    Instead of loading the spec JSON into a Python dict, the compressed JSON
    file is read as raw bytes and spliced directly into the request body to
    avoid the memory overhead of ``json.load`` → dict → ``json.dumps``.

    Args:
        spec_path:    Path to the compressed JSON file (output of _compress_output).
        api_base_url: Astrolabe API base URL. Falls back to COMPASS_API_BASE_URL env.
        token:        Bearer token for authentication. Falls back to COMPASS_API_TOKEN env.
        namespace:    Dataset namespace.
        repo_name:    Dataset repo name.
        description:  Optional repo description.
        sample:       Optional dict with sample file info
                      (s3_path, content_hash, size_bytes, num_rows, filename).

    Returns:
        Server response dict with namespace, repo_name, repo_id, version_seq.
    """
    import requests as _requests

    base = (api_base_url or COMPASS_API_BASE_URL).rstrip("/")
    if not base:
        raise ValueError(
            "API base URL not set. Pass api_base_url or set COMPASS_API_BASE_URL env var."
        )

    tok = token or COMPASS_API_TOKEN
    if not tok:
        raise ValueError(
            "Token not set. Pass token or set COMPASS_API_TOKEN env var."
        )

    url = f"{base}/api/datasets/register-hdfs"

    with open(spec_path, "rb") as f:
        spec_bytes = f.read()

    parts: list[bytes] = [
        b'{"namespace":',
        json.dumps(namespace).encode(),
        b',"repo_name":',
        json.dumps(repo_name).encode(),
        b',"description":',
        json.dumps(description).encode(),
        b',"spec":',
        spec_bytes,
    ]
    if sample:
        parts.append(b',"sample":')
        parts.append(json.dumps(sample).encode())
    parts.append(b"}")
    body = b"".join(parts)
    del spec_bytes

    resp = _requests.post(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {tok}",
            "Content-Type": "application/json",
        },
        timeout=60,
    )
    del body
    resp.raise_for_status()
    result = resp.json()
    data = result.get("data", result)
    print(
        f"Registered dataset: {data['namespace']}/{data['repo_name']} "
        f"version={data['version_seq']} repo_id={data['repo_id']}"
    )
    return data


# ── Public API (for Jupyter / import) ──────────────────────────────

def sync(
    hdfs_url: str,
    *,
    output: str | None = None,
    workers: int = 8,
    register: tuple[str, str] | None = None,
    api_base_url: str | None = None,
    token: str | None = None,
    description: str | None = None,
) -> str:
    """Scan an HDFS parquet directory and write file list to JSONL with multi-threading.

    Supports resume: re-run the same call and it skips already-written records.

    Args:
        hdfs_url:     Full HDFS URL, e.g. "hdfs://D2/projects/llm_algo/..."
        output:       Local output file path (.jsonl). None = auto-derived from dir name.
        workers:      Number of threads (default 8).
        register:     Optional (namespace, repo_name) tuple. If provided, registers
                      the compressed snapshot as a Compass dataset after upload.
        api_base_url: Astrolabe API base URL (for register). Falls back to env var.
        token:        Bearer token for authentication (for register). Falls back to env var.
        description:  Optional dataset description (for register).

    Returns:
        The output file path.
    """
    namespace, hdfs_path = parse_hdfs_url(hdfs_url)
    output = output or _default_output_path(hdfs_path)

    setup_hadoop_env()

    print(f"Connecting to hdfs://{namespace} ...")
    hdfs = pa_fs.HadoopFileSystem(f"hdfs://{namespace}")

    print(f"Listing files in {hdfs_path} ...")
    all_files = [
        (info.path, info.size, info.mtime)
        for info in hdfs.get_file_info(pa_fs.FileSelector(hdfs_path, recursive=True))
        if info.type == pa_fs.FileType.File and info.path.endswith(".parquet")
    ]
    total = len(all_files)
    all_parquet_paths = [path for path, size, mtime in all_files]
    print(f"Found {total} parquet files")

    done_paths = _load_done_paths(output)
    pending = [
        (path, size, mtime) for path, size, mtime in all_files
        if os.path.relpath(path, hdfs_path) not in done_paths
    ]
    del all_files

    if done_paths:
        print(f"Resuming: {len(done_paths)}/{total} already done, {len(pending)} remaining")
    del done_paths

    if not pending:
        print("All fragments already processed.")
        return output

    schema_meta = pq.read_metadata(pending[0][0], filesystem=hdfs)
    arrow_schema = schema_meta.schema.to_arrow_schema()
    schema = [{"name": f.name, "type": str(f.type)} for f in arrow_schema]

    def process_one(file_path: str, file_size: int, file_mtime):
        meta = pq.read_metadata(file_path, filesystem=hdfs)
        return {
            "rel_path": os.path.relpath(file_path, hdfs_path),
            "num_rows": meta.num_rows,
            "num_row_groups": meta.num_row_groups,
            "byte_size": file_size,
            "mtime": file_mtime.strftime("%Y-%m-%d %H:%M") if file_mtime else None,
        }

    write_lock = threading.Lock()
    completed = total - len(pending)
    total_rows = 0

    with open(output, "a", encoding="utf-8") as f:
        if completed == 0:
            f.write(json.dumps({"type": "schema", "schema": schema}, ensure_ascii=False) + "\n")
            f.flush()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(process_one, path, size, mtime): path
                for path, size, mtime in pending
            }
            del pending

            for future in as_completed(futures):
                record = future.result()
                with write_lock:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    completed += 1
                    total_rows += record["num_rows"]
                    if completed % 20 == 0 or completed == total:
                        print(f"[{completed}/{total}] total_rows so far: {total_rows}")

    print(f"\nDone. Total new rows: {total_rows}, output: {output}")
    compressed_path = _compress_output(output, hdfs_url)
    _upload_to_s3(compressed_path)

    # Extract sample parquet and upload to ray_test (always, alongside json/jsonl)
    sample_local_path = None
    if all_parquet_paths:
        try:
            sample_local_path = _extract_sample_parquet(hdfs, all_parquet_paths)
        except Exception as exc:
            print(f"Warning: sample extraction failed, skipping: {exc}", file=sys.stderr)
            sample_local_path = None

    if register:
        ns, repo = register

        # Upload sample to datasets bucket for Data Preview
        sample_info = None
        if sample_local_path:
            try:
                content_hash = _compute_file_hash(sample_local_path)
                s3_uri = _upload_sample_to_datasets_s3(sample_local_path, ns, repo, content_hash)
                sample_info = {
                    "s3_path": s3_uri,
                    "content_hash": content_hash,
                    "size_bytes": os.path.getsize(sample_local_path),
                    "num_rows": pq.read_metadata(sample_local_path).num_rows,
                    "filename": "sample.parquet",
                }
            except Exception as exc:
                print(f"Warning: sample upload to datasets bucket failed: {exc}", file=sys.stderr)

        register_dataset(
            compressed_path,
            api_base_url=api_base_url,
            token=token,
            namespace=ns,
            repo_name=repo,
            description=description,
            sample=sample_info,
        )

    if sample_local_path:
        os.remove(sample_local_path)

    return output