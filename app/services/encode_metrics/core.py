# 与 datasets 仓库 ``src/datasets/compass/encode_metrics.py`` 保持同步；修改时请两边一并更新。
"""Compass 多模态 encode 指标（纯 Python）；语义见 datasets 侧模块文档。"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

METRICS_SCHEMA_VERSION = "2"


def _as_bool_mask(seq: Sequence[Any]) -> list[bool]:
    out: list[bool] = []
    for v in seq:
        if isinstance(v, bool):
            out.append(v)
        else:
            out.append(bool(int(v)))
    return out


def compute_sample_metrics(
    *,
    vision_token_mask: Sequence[Any],
    loss_mask: Sequence[Any],
    text_len: int,
    text_str_length: int,
    dataset_name: str,
    task_type: str,
    safe_key: str,
    image_sizes: Sequence[tuple[int, int] | Sequence[int]] | None = None,
    is_video_task: bool = False,
) -> dict[str, Any]:
    vm = _as_bool_mask(vision_token_mask)
    lm = _as_bool_mask(loss_mask)
    n = min(len(vm), len(lm))
    vm, lm = vm[:n], lm[:n]

    text_token_len = sum(1 for v in vm if not v)
    text_token_len_with_loss = sum(1 for v, loss_val in zip(vm, lm, strict=False) if not v and loss_val)
    text_token_len_without_loss = sum(1 for v, loss_val in zip(vm, lm, strict=False) if not v and not loss_val)
    image_token_len_with_loss = sum(1 for v, loss_val in zip(vm, lm, strict=False) if v and loss_val)
    image_token_len_without_loss = sum(1 for v, loss_val in zip(vm, lm, strict=False) if v and not loss_val)

    video_token_len_with_loss = image_token_len_with_loss if is_video_task else 0
    video_token_len_without_loss = image_token_len_without_loss if is_video_task else 0

    sizes: list[list[int]] = []
    if image_sizes:
        for wh in image_sizes:
            if isinstance(wh, (list, tuple)) and len(wh) >= 2:
                sizes.append([int(wh[0]), int(wh[1])])

    return {
        "schema_version": METRICS_SCHEMA_VERSION,
        "safe_key": safe_key,
        "dataset_name": dataset_name,
        "task_type": task_type,
        "text_str_length": int(text_str_length),
        "seq_len": int(text_len),
        "image_sizes": sizes,
        "text_token_len": text_token_len,
        "text_token_len_with_loss": text_token_len_with_loss,
        "text_token_len_without_loss": text_token_len_without_loss,
        "image_token_len_with_loss": image_token_len_with_loss,
        "image_token_len_without_loss": image_token_len_without_loss,
        "video_token_len_with_loss": video_token_len_with_loss,
        "video_token_len_without_loss": video_token_len_without_loss,
        "is_video_task": bool(is_video_task),
    }


def aggregate_encode_metrics(samples: list[Mapping[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {}

    seq_lens = [int(s["seq_len"]) for s in samples if "seq_len" in s]
    avg_seq_len = sum(seq_lens) / len(seq_lens) if seq_lens else 0

    text_str_lengths = [int(s["text_str_length"]) for s in samples if "text_str_length" in s]
    avg_text_str_length = sum(text_str_lengths) / len(text_str_lengths) if text_str_lengths else 0

    # 每样本最多贡献 1 次计数（与 total_samples、Y 轴「Sample count」语义一致）。
    # 视频多帧若按帧累加，单桶会远大于 len(samples)；此处对每样本取各 (w,h) 最短边的最小值再分桶。
    hist_data: defaultdict[int, int] = defaultdict(int)
    for sample in samples:
        per_image_mins: list[int] = []
        if "image_sizes" in sample:
            for wh in sample["image_sizes"]:
                if isinstance(wh, (list, tuple)) and len(wh) >= 2:
                    w, h = int(wh[0]), int(wh[1])
                    per_image_mins.append(min(w, h))
        if not per_image_mins:
            continue
        edge = min(per_image_mins)
        bin_key = (edge // 50) * 50
        hist_data[bin_key] += 1

    image_tokens: list[float] = []
    for sample in samples:
        if "image_sizes" in sample:
            for wh in sample["image_sizes"]:
                if isinstance(wh, (list, tuple)) and len(wh) >= 2:
                    w, h = int(wh[0]), int(wh[1])
                    image_tokens.append((w * h) / 1024)
    sum_image_tokens = sum(image_tokens) if image_tokens else 0.0

    # 与门户文案及 mug-megatron-energon ``encode_sample._emit_visualization`` 一致：用 mask 推出的 text_token_len；
    # 无该字段时再退回 seq_len - Σ(w*h/1024)（旧式，且依赖 image_sizes 非空）。
    ratios: list[float] = []
    for sample in samples:
        if "text_str_length" not in sample:
            continue
        text_str_length = int(sample["text_str_length"])
        if text_str_length <= 0:
            continue
        if "text_token_len" in sample:
            ratios.append(int(sample["text_token_len"]) / text_str_length)
            continue
        if "seq_len" not in sample or "image_sizes" not in sample:
            continue
        seq_len = int(sample["seq_len"])
        total_image_tokens = 0.0
        for wh in sample["image_sizes"]:
            if isinstance(wh, (list, tuple)) and len(wh) >= 2:
                w, h = int(wh[0]), int(wh[1])
                total_image_tokens += (w * h) / 1024
        text_tokens = seq_len - total_image_tokens
        ratios.append(text_tokens / text_str_length)
    avg_ratio = sum(ratios) / len(ratios) if ratios else 0

    text_token_lens = [int(s["text_token_len"]) for s in samples if "text_token_len" in s]
    avg_text_token_len = sum(text_token_lens) / len(text_token_lens) if text_token_lens else 0

    text_token_lens_with_loss = [int(s["text_token_len_with_loss"]) for s in samples if "text_token_len_with_loss" in s]
    avg_text_token_len_with_loss = (
        sum(text_token_lens_with_loss) / len(text_token_lens_with_loss) if text_token_lens_with_loss else 0
    )

    text_token_lens_without_loss = [
        int(s["text_token_len_without_loss"]) for s in samples if "text_token_len_without_loss" in s
    ]
    avg_text_token_len_without_loss = (
        sum(text_token_lens_without_loss) / len(text_token_lens_without_loss) if text_token_lens_without_loss else 0
    )

    image_token_lens_with_loss = [
        int(s["image_token_len_with_loss"]) for s in samples if "image_token_len_with_loss" in s
    ]
    avg_image_token_len_with_loss = (
        sum(image_token_lens_with_loss) / len(image_token_lens_with_loss) if image_token_lens_with_loss else 0
    )

    image_token_lens_without_loss = [
        int(s["image_token_len_without_loss"]) for s in samples if "image_token_len_without_loss" in s
    ]
    avg_image_token_len_without_loss = (
        sum(image_token_lens_without_loss) / len(image_token_lens_without_loss) if image_token_lens_without_loss else 0
    )

    # 与 mug-megatron-energon ``encode_sample._emit_visualization`` 一致：按条样本对 mask 逐位计数后再在抽样上求和。
    sum_text_token_positions = 0
    sum_image_token_positions = 0
    for s in samples:
        if "text_token_len" in s:
            try:
                sum_text_token_positions += int(s["text_token_len"])
            except (TypeError, ValueError):
                pass
        if "image_token_len_with_loss" in s and "image_token_len_without_loss" in s:
            try:
                sum_image_token_positions += int(s["image_token_len_with_loss"]) + int(
                    s["image_token_len_without_loss"]
                )
            except (TypeError, ValueError):
                pass

    # avg_image_tokens：与 Energon 一致，为「每条样本上 vision 位置数」在抽样上的算术平均（非 w*h/1024 按张取均值）。
    n_samples = len(samples)
    avg_image_tokens = (sum_image_token_positions / n_samples) if n_samples else 0.0

    return {
        "schema_version": METRICS_SCHEMA_VERSION,
        "avg_seq_len": avg_seq_len,
        "avg_text_str_length": avg_text_str_length,
        "min_edge_histogram": dict(sorted(hist_data.items())),
        "avg_image_tokens": avg_image_tokens,
        # 抽样内 Σ(w*h)/1024（按张图）；大盘 Image tokens 仍读此字段，与 mask 口径并存
        "sum_image_tokens": sum_image_tokens,
        "sum_text_token_positions": sum_text_token_positions,
        "sum_image_token_positions": sum_image_token_positions,
        "avg_text_token_ratio": avg_ratio,
        # 默认等于 Parquet 抽样行数；服务端 ``compute_encode_aggregate_from_parquet`` 可用登记的全表
        # ``dataset_total_rows`` 覆盖为全量逻辑行数（如 filesystem_reference）。
        "total_samples": len(samples),
        # 不写入 min_edges 原始列表：视频多帧时可达数万整数，入库 JSON 膨胀；门户仅依赖 min_edge_histogram
        "avg_text_token_len": avg_text_token_len,
        "avg_text_token_len_with_loss": avg_text_token_len_with_loss,
        "avg_text_token_len_without_loss": avg_text_token_len_without_loss,
        "avg_image_token_len_with_loss": avg_image_token_len_with_loss,
        "avg_image_token_len_without_loss": avg_image_token_len_without_loss,
    }
