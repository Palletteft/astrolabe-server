"""
从 Compass S3 上 Parquet 做 reservoir 随机抽样，经 ``compute_sample_metrics`` / ``aggregate_encode_metrics``
得到平台侧 ``encode_metrics`` 聚合结果。

- 行内若已有 ``vision_token_mask`` / ``loss_mask``，按与 **mug-megatron-energon** ``encode_sample`` /
  ``_emit_visualization`` 相同语义统计（两 mask 对齐长度，``seq_len`` 取对齐后长度，等同 ``len(input_ids)``）；
  聚合中 ``sum_text_token_positions`` / ``sum_image_token_positions`` 为各样本 ``text_token_len`` 与
  ``image_token_len_with_loss + image_token_len_without_loss`` 之和，与 Energon 逐位计数一致。
  仅有一侧列时用 Energon 侧常见默认补全（缺 ``loss_mask`` → 全 True；缺 ``vision_token_mask`` → 全 False）。
- 否则用语义列与 ``width``/``height`` 等做**启发式** token 划分（近似真实 mask，供门户量级展示）；
  此时样本上仍有与启发式 mask 一致的 ``*_token_len``，累加和仍写入上述 ``sum_*_positions``。
- ``avg_image_tokens`` = ``sum_image_token_positions / len(Parquet 抽样行)``（每条**抽样**样本平均 vision 位置数，与 Energon 一致）。
- ``aggregate`` 中的 ``total_samples``：若 config 上登记了全表 ``dataset_total_rows``（``data_verify_report`` 或
  ``delivery_meta``，如 ``filesystem_reference`` 大 JSONL），则写**全量逻辑行数**；否则为 Parquet 抽样行数。
- ``sum_image_tokens``（Σ w×h/1024 按图）仍为分辨率启发式，供大盘等沿用，与 mask 口径并存。
- Parquet 任一文件含 mask 列时 **read_all_columns**，避免多文件 schema 不一致时首文件投影丢列。
- 若行内无宽高但有 ``images``/``videos``/``audio``/``mms_vid`` 等且 ``delivery_meta`` 可用（AIS/S3 走 DataToolChain，
  ``dataset_id=mms`` 走 MMS 换链 + HTTP），可按 ``encode_metrics_media_decode`` **真实解码**补分辨率
  （见 ``ENCODE_METRICS_MEDIA_DECODE*``、``MMS_GETVIDEOINFO_URL``、``MMS_API_SECRET``）。
"""
from __future__ import annotations

import json
import logging
import os
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pyarrow.fs as pafs
import pyarrow.parquet as pq

from app.infra.s3.client import S3_ACCESS_KEY, S3_DATASETS_BUCKET_PREFIX, S3_SECRET_KEY
from app.services.encode_metrics import aggregate_encode_metrics, compute_sample_metrics

logger = logging.getLogger(__name__)

MAX_ENCODE_METRICS_SAMPLES = 16_384

_PREFERRED_COLUMNS = (
    "vision_token_mask",
    "loss_mask",
    "input_ids",
    "conversations",
    "text",
    "width",
    "height",
    "images",
    "image",
    "question",
    "answer",
    "caption",
    "instruction",
    "input",
    "output",
    "videos",
    "video",
    "vid",
    "mms_vid",
    "audio",
    "audios",
    # 与 mug UVLM crude 常见键对齐（SIMS-VSI 等常为 ``image`` 单路径）
    "image_path",
    "img_path",
    "exact_path",
)


def _compass_s3_filesystem() -> pafs.S3FileSystem:
    return pafs.S3FileSystem(
        endpoint_override=S3_DATASETS_BUCKET_PREFIX,
        access_key=S3_ACCESS_KEY,
        secret_key=S3_SECRET_KEY,
    )


def _open_parquet_file(uri: str, filesystem: Optional[pafs.S3FileSystem]) -> pq.ParquetFile:
    if filesystem is not None:
        return pq.ParquetFile(uri, filesystem=filesystem)
    if os.path.isabs(uri):
        return pq.ParquetFile(uri)
    return pq.ParquetFile(uri, filesystem=_compass_s3_filesystem())


def s3_uri_to_parquet_uri(s3_path: str) -> Optional[str]:
    p = (s3_path or "").strip()
    if not p.startswith("s3://") or len(p) < 8:
        return None
    rest = p[5:].lstrip("/")
    parts = rest.split("/", 1)
    if len(parts) != 2:
        return None
    return f"{parts[0]}/{parts[1]}"


def parquet_uris_from_config(config: Mapping[str, Any]) -> List[str]:
    out: List[str] = []
    for sp in config.get("splits") or []:
        if not isinstance(sp, dict):
            continue
        for f in sp.get("files") or []:
            if not isinstance(f, dict):
                continue
            s3_path = f.get("s3_path") or ""
            fn = str(f.get("filename") or "")
            ft = str(f.get("type") or "").lower()
            is_pq = ft == "parquet" or fn.endswith(".parquet")
            if not is_pq:
                continue
            sp = str(s3_path).strip()
            # 单测或特殊场景：本地绝对路径 Parquet
            if os.path.isabs(sp) and sp.endswith(".parquet"):
                out.append(sp)
                continue
            u = s3_uri_to_parquet_uri(sp)
            if u:
                out.append(u)
    return out


def _schema_column_pick(schema_names: Sequence[str]) -> Optional[List[str]]:
    names = set(schema_names)
    found = [c for c in _PREFERRED_COLUMNS if c in names]
    return found if found else None


def reservoir_sample_parquet_rows(
    uris: List[str],
    k: int,
    *,
    rng: random.Random,
    filesystem: Optional[pafs.S3FileSystem] = None,
    read_all_columns: bool = False,
) -> List[Dict[str, Any]]:
    if k <= 0 or not uris:
        return []
    reservoir: List[Dict[str, Any]] = []
    seen = 0
    columns: Optional[List[str]] = None
    for uri in uris:
        try:
            pf = _open_parquet_file(uri, filesystem)
        except Exception as e:
            logger.warning("encode_metrics_sampling: open parquet failed uri=%s err=%s", uri, e)
            continue
        if columns is None:
            if read_all_columns:
                columns = None  # iter_batches(columns=None) → 全列
            else:
                pick = _schema_column_pick(pf.schema_arrow.names)
                columns = pick
        try:
            for batch in pf.iter_batches(batch_size=4096, columns=columns):
                for row in batch.to_pylist():
                    seen += 1
                    if len(reservoir) < k:
                        reservoir.append(row)
                    else:
                        j = rng.randrange(seen)
                        if j < k:
                            reservoir[j] = row
        except Exception as e:
            logger.warning("encode_metrics_sampling: iter_batches failed uri=%s err=%s", uri, e)
            continue
    return reservoir


def _to_plain_list(v: Any) -> Optional[List[Any]]:
    if v is None:
        return None
    if hasattr(v, "tolist"):
        try:
            v = v.tolist()
        except Exception:
            return None
    if isinstance(v, memoryview):
        return None
    if isinstance(v, (list, tuple)):
        return list(v)
    return None


# 与 Energon Parquet / Sample 字段常见命名对齐（序：优先匹配靠前）
_VISION_MASK_COLUMN_KEYS = ("vision_token_mask", "vision_token_masks")
_LOSS_MASK_COLUMN_KEYS = ("loss_mask",)


def _row_mask_list(row: Mapping[str, Any], keys: Sequence[str]) -> Optional[List[Any]]:
    for k in keys:
        pl = _to_plain_list(row.get(k))
        if pl and len(pl) > 0:
            return pl
    return None


def parquet_uris_have_mask_columns(
    uris: List[str],
    filesystem: Optional[pafs.S3FileSystem],
) -> bool:
    """任一路径的 schema 中含 vision/loss mask 列则 True（用于强制全列读取）。"""
    want = frozenset(_VISION_MASK_COLUMN_KEYS) | frozenset(_LOSS_MASK_COLUMN_KEYS)
    for uri in uris:
        try:
            pf = _open_parquet_file(uri, filesystem)
        except Exception:
            continue
        names = set(pf.schema_arrow.names)
        if names & want:
            return True
    return False


def _estimate_text_str_length(row: Dict[str, Any]) -> int:
    total = 0
    conv = row.get("conversations")
    if isinstance(conv, str) and conv.strip().startswith("["):
        try:
            conv = json.loads(conv)
        except json.JSONDecodeError:
            conv = None
    if isinstance(conv, (list, tuple)):
        for c in conv:
            if isinstance(c, dict):
                v = c.get("value") or c.get("text") or ""
                total += len(str(v))
    for key in (
        "text",
        "question",
        "answer",
        "caption",
        "instruction",
        "input",
        "output",
        "query",
        "response",
    ):
        v = row.get(key)
        if isinstance(v, str):
            total += len(v)
        elif isinstance(v, (list, tuple)) and v:
            if all(isinstance(x, str) for x in v):
                total += sum(len(x) for x in v)
    return max(total, 0)


def _extract_image_sizes(row: Dict[str, Any]) -> List[Tuple[int, int]]:
    w = row.get("width")
    h = row.get("height")
    if isinstance(w, (int, float)) and isinstance(h, (int, float)):
        wi, hi = int(w), int(h)
        if wi > 0 and hi > 0:
            return [(wi, hi)]
    wl = _to_plain_list(w)
    hl = _to_plain_list(h)
    if wl and hl:
        n = min(len(wl), len(hl))
        out: List[Tuple[int, int]] = []
        for i in range(n):
            try:
                wi, hi = int(wl[i]), int(hl[i])
                if wi > 0 and hi > 0:
                    out.append((wi, hi))
            except (TypeError, ValueError):
                continue
        if out:
            return out
    imgs = row.get("images") or row.get("image")
    if isinstance(imgs, str) and imgs.strip().startswith("["):
        try:
            imgs = json.loads(imgs)
        except json.JSONDecodeError:
            imgs = None
    if isinstance(imgs, (list, tuple)):
        out2: List[Tuple[int, int]] = []
        for im in imgs:
            if not isinstance(im, dict):
                continue
            sz = im.get("size") or im.get("sizes")
            if isinstance(sz, (list, tuple)) and len(sz) >= 2:
                try:
                    wi, hi = int(sz[0]), int(sz[1])
                    if wi > 0 and hi > 0:
                        out2.append((wi, hi))
                except (TypeError, ValueError):
                    continue
        return out2
    return []


def _row_has_media_paths(row: Mapping[str, Any]) -> bool:
    for col in (
        "images",
        "image",
        "image_path",
        "img_path",
        "exact_path",
        "videos",
        "video",
        "vid",
        "mms_vid",
        "audio",
        "audios",
    ):
        v = row.get(col)
        if v is None:
            continue
        if isinstance(v, str) and v.strip():
            return True
        if isinstance(v, (list, tuple)) and len(v) > 0:
            return True
    return False


def _synthetic_masks_from_text_and_images(
    text_str_length: int,
    image_sizes: Sequence[Tuple[int, int]],
    *,
    is_video_task: bool,
) -> Tuple[List[bool], List[bool], int]:
    img_toks = 0
    for w, h in image_sizes:
        img_toks += max(1, int(w * h / 1024))
    txt_toks = max(1, int(text_str_length / 4)) if text_str_length else 1
    seq_len = txt_toks + img_toks
    vm = [False] * txt_toks + [True] * img_toks
    lm = [True] * seq_len
    return vm, lm, seq_len


def row_dict_to_sample_metrics(
    row: Dict[str, Any],
    *,
    delivery_meta: Mapping[str, Any],
    dataset_name: str,
    task_type: str,
    safe_key: str,
    image_sizes_override: Optional[Sequence[Tuple[int, int]]] = None,
) -> Optional[Dict[str, Any]]:
    vm_list = _row_mask_list(row, _VISION_MASK_COLUMN_KEYS)
    lm_list = _row_mask_list(row, _LOSS_MASK_COLUMN_KEYS)
    tt = str(task_type or "").lower()
    is_video = "video" in tt

    def _sizes_for_row() -> List[Tuple[int, int]]:
        if image_sizes_override is not None:
            return [(int(w), int(h)) for w, h in image_sizes_override if w and h]
        return _extract_image_sizes(row)

    # Energon：打包后 len(input_ids)==len(vision_token_mask)==len(loss_mask)；与 encode_sample._emit_visualization 统计一致
    if vm_list is not None:
        vm = vm_list
        lm = lm_list if lm_list is not None and len(lm_list) > 0 else [True] * len(vm)
        n = min(len(vm), len(lm))
        vm, lm = vm[:n], lm[:n]
        text_len = n
        ts = row.get("text_str_length")
        if ts is None:
            ts = _estimate_text_str_length(row)
        try:
            text_str_length = int(ts)
        except (TypeError, ValueError):
            text_str_length = _estimate_text_str_length(row)
        sizes = _sizes_for_row()
        return compute_sample_metrics(
            vision_token_mask=vm,
            loss_mask=lm,
            text_len=text_len,
            text_str_length=text_str_length,
            dataset_name=dataset_name,
            task_type=task_type,
            safe_key=safe_key,
            image_sizes=sizes or None,
            is_video_task=is_video,
        )

    if lm_list is not None:
        lm = lm_list
        vm = [False] * len(lm)
        n = len(vm)
        text_len = n
        ts = row.get("text_str_length")
        if ts is None:
            ts = _estimate_text_str_length(row)
        try:
            text_str_length = int(ts)
        except (TypeError, ValueError):
            text_str_length = _estimate_text_str_length(row)
        sizes = _sizes_for_row()
        return compute_sample_metrics(
            vision_token_mask=vm,
            loss_mask=lm,
            text_len=text_len,
            text_str_length=text_str_length,
            dataset_name=dataset_name,
            task_type=task_type,
            safe_key=safe_key,
            image_sizes=sizes or None,
            is_video_task=is_video,
        )

    text_str_length = _estimate_text_str_length(row)
    sizes = _sizes_for_row()
    vm, lm, text_len = _synthetic_masks_from_text_and_images(
        text_str_length, sizes, is_video_task=is_video
    )
    return compute_sample_metrics(
        vision_token_mask=vm,
        loss_mask=lm,
        text_len=text_len,
        text_str_length=text_str_length,
        dataset_name=dataset_name,
        task_type=task_type,
        safe_key=safe_key,
        image_sizes=sizes or None,
        is_video_task=is_video,
    )


def find_config_by_name(all_configs: Any, config_name: str) -> Optional[Dict[str, Any]]:
    from app.utils.json_utils import get_configs_list_from_all_configs

    cn = (config_name or "").strip()
    if not cn:
        return None
    for c in get_configs_list_from_all_configs(all_configs):
        if not isinstance(c, dict):
            continue
        if str(c.get("name") or "") == cn:
            return c
    return None


def _parse_non_negative_int(v: Any) -> Optional[int]:
    try:
        i = int(v)
        return i if i >= 0 else None
    except (TypeError, ValueError):
        return None


def resolve_full_dataset_total_rows_for_encode_aggregate(config: Mapping[str, Any]) -> Optional[int]:
    """
    全表/全量逻辑行数（与 S3 上 Parquet 行数可不同，如 filesystem_reference 仅上传抽样）。

    优先 ``config.data_verify_report.dataset_total_rows``，其次 ``config.delivery_meta.dataset_total_rows``。
    """
    dvr = config.get("data_verify_report")
    if isinstance(dvr, dict):
        n = _parse_non_negative_int(dvr.get("dataset_total_rows"))
        if n is not None:
            return n
    dm = config.get("delivery_meta")
    if isinstance(dm, dict):
        n = _parse_non_negative_int(dm.get("dataset_total_rows"))
        if n is not None:
            return n
    return None


def resolve_sample_count(metadata_json: Optional[Mapping[str, Any]]) -> int:
    meta = metadata_json or {}
    try:
        n = int(meta.get("data_verify_sample_count") or 1024)
    except (TypeError, ValueError):
        n = 1024
    return max(1, min(n, MAX_ENCODE_METRICS_SAMPLES))


def compute_encode_aggregate_from_parquet(
    *,
    config: Mapping[str, Any],
    metadata_json: Optional[Dict[str, Any]],
    config_name: str,
    rng: Optional[random.Random] = None,
    filesystem: Optional[pafs.S3FileSystem] = None,
) -> Optional[Dict[str, Any]]:
    """
    同步：读 Parquet → 抽样 → per-row ``compute_sample_metrics`` → ``aggregate_encode_metrics``。
    失败或空样本返回 None。
    """
    uris = parquet_uris_from_config(config)
    if not uris:
        logger.info("encode_metrics_sampling: no parquet uris for config=%s", config_name)
        return None
    k = resolve_sample_count(metadata_json)
    rng = rng or random.Random()

    dm = config.get("delivery_meta") if isinstance(config.get("delivery_meta"), dict) else {}
    dn = str((dm or {}).get("dataset_name") or config_name)
    tt = str((dm or {}).get("task_type") or "unknown")

    from app.services.dataset.encode_metrics_media_decode import (
        decode_row_media_sizes,
        delivery_meta_is_text_text_schema,
        delivery_meta_supports_dtc_fetch,
        delivery_meta_supports_mms_fetch,
        media_decode_enabled,
        resolve_media_decode_max_rows,
    )

    do_decode = media_decode_enabled(metadata_json)
    max_decode_rows = resolve_media_decode_max_rows(metadata_json, k)
    decoded_rows_used = 0

    dtc_meta_ok = bool(dm and delivery_meta_supports_dtc_fetch(dm))
    mms_meta_ok = bool(dm and delivery_meta_supports_mms_fetch(dm))
    fetch_meta_ok = dtc_meta_ok or mms_meta_ok

    if do_decode and dtc_meta_ok:
        try:
            import datatoolchain  # noqa: F401
        except ImportError:
            logger.info(
                "encode_metrics_sampling: media decode 需 DataToolChain 但未安装；若仅为 MMS 数据集可改用 dataset_id=mms"
            )
            if not mms_meta_ok:
                do_decode = False

    if do_decode and dm and not fetch_meta_ok:
        if not delivery_meta_is_text_text_schema(dm):
            logger.warning(
                "encode_metrics_sampling: 已开启媒体解码但 delivery_meta 无法拉取媒体（AIS 需整数 dataset_id + 非空 "
                "commit_id；MMS 需 dataset_id=\"mms\"）。snapshot=%s",
                {k: dm.get(k) for k in ("dataset_id", "commit_id", "image_dir")},
            )
        do_decode = False

    # 解码需全列；含 mask 的交付也全列，避免多 Parquet 文件 schema 不一致时首文件列投影丢 mask
    mask_cols_ok = parquet_uris_have_mask_columns(uris, filesystem)
    read_all = bool(do_decode and fetch_meta_ok) or mask_cols_ok
    if read_all:
        logger.info(
            "encode_metrics_sampling: reading full Parquet columns config=%s media_decode=%s mask_columns=%s",
            config_name,
            bool(do_decode and fetch_meta_ok),
            mask_cols_ok,
        )

    try:
        rows = reservoir_sample_parquet_rows(
            uris, k, rng=rng, filesystem=filesystem, read_all_columns=read_all
        )
    except Exception:
        logger.exception("encode_metrics_sampling: reservoir_sample failed config=%s", config_name)
        return None
    if not rows:
        logger.info("encode_metrics_sampling: empty sample config=%s", config_name)
        return None

    samples: List[Dict[str, Any]] = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            continue
        sk = str(r.get("id") or r.get("__index__") or i)
        sizes_parquet = _extract_image_sizes(r)
        override: Optional[List[Tuple[int, int]]] = None
        if (
            do_decode
            and decoded_rows_used < max_decode_rows
            and fetch_meta_ok
            and not sizes_parquet
            and _row_has_media_paths(r)
        ):
            try:
                decoded_sizes = decode_row_media_sizes(r, dm, tt)
                if decoded_sizes:
                    override = decoded_sizes
                    decoded_rows_used += 1
            except Exception as e:
                logger.debug(
                    "encode_metrics_sampling: media decode failed row=%s err=%s",
                    sk,
                    e,
                )
        m = row_dict_to_sample_metrics(
            r,
            delivery_meta=dm,
            dataset_name=dn,
            task_type=tt,
            safe_key=sk,
            image_sizes_override=override,
        )
        if m:
            samples.append(m)
    if not samples:
        return None
    if decoded_rows_used:
        logger.info(
            "encode_metrics_sampling: media decode used for %s/%s rows config=%s",
            decoded_rows_used,
            len(rows),
            config_name,
        )
    elif do_decode and fetch_meta_ok:
        sample_keys = sorted(rows[0].keys()) if rows else []
        any_path = any(_row_has_media_paths(r) for r in rows if isinstance(r, dict))
        logger.warning(
            "encode_metrics_sampling: media decode enabled but no row got decoded sizes config=%s "
            "(sample row keys=%s, any_media_path_column=%s). "
            "Restart the server if you just pulled fixes for video struct parsing. "
            "Otherwise verify DataToolChain token, commit_id, MMS env, decord/opencv, "
            "and that video column structs include path/url/file (Energon/HF Video).",
            config_name,
            sample_keys[:40],
            any_path,
        )
    agg = aggregate_encode_metrics(samples)
    sampled_n = len(samples)
    full_n = resolve_full_dataset_total_rows_for_encode_aggregate(config)
    # 全表行数应 ≥ 抽样行数；若登记缺失或异常则保留「抽样行数」语义，避免误缩。
    if full_n is not None and sampled_n > 0 and full_n >= sampled_n:
        agg["total_samples"] = int(full_n)
    return agg
