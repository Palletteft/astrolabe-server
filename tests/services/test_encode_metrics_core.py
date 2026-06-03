"""aggregate_encode_metrics：多图样本行与 sum_image_tokens 一致性。"""
from __future__ import annotations

from app.repositories.dataset_overview_repository import _sum_encode_image_tokens_from_dvr
from app.services.encode_metrics.core import aggregate_encode_metrics, compute_sample_metrics


def test_sum_image_tokens_sums_all_images_not_avg_times_samples():
    """两行样本：第一行 2 张图，第二行 1 张图；sum 应为三张图 (w*h/1024) 之和。"""
    samples = [
        {
            "seq_len": 10,
            "text_str_length": 5,
            "image_sizes": [[10, 10], [20, 20]],
        },
        {
            "seq_len": 8,
            "text_str_length": 4,
            "image_sizes": [[10, 10]],
        },
    ]
    agg = aggregate_encode_metrics(samples)
    t1 = (10 * 10) / 1024 + (20 * 20) / 1024
    t2 = (10 * 10) / 1024
    assert abs(agg["sum_image_tokens"] - (t1 + t2)) < 1e-9
    assert agg["total_samples"] == 2
    # 无 mask 衍生字段时 vision 位和为 0，avg_image_tokens 与 Energon 一致为 0（sum_image_tokens 仍为 w*h/1024 按图）
    assert agg["sum_image_token_positions"] == 0
    assert agg["avg_image_tokens"] == 0.0


def test_sum_image_tokens_empty_images():
    assert aggregate_encode_metrics([]) == {}
    agg = aggregate_encode_metrics([{"seq_len": 4, "text_str_length": 2}])
    assert agg.get("sum_image_tokens") == 0.0
    assert agg.get("avg_image_tokens") == 0


def test_sum_image_token_positions_matches_energon_mask_counts():
    """与 encode_sample._emit_visualization：逐位 vision 计数，多 True = 多图/多视觉 token。"""
    s1 = compute_sample_metrics(
        vision_token_mask=[0, 0, 1, 1, 1],
        loss_mask=[1, 1, 1, 1, 0],
        text_len=5,
        text_str_length=10,
        dataset_name="d",
        task_type="caption",
        safe_key="a",
    )
    s2 = compute_sample_metrics(
        vision_token_mask=[1, 1, 0, 0],
        loss_mask=[1, 0, 1, 1],
        text_len=4,
        text_str_length=8,
        dataset_name="d",
        task_type="caption",
        safe_key="b",
    )
    agg = aggregate_encode_metrics([s1, s2])
    img1 = int(s1["image_token_len_with_loss"]) + int(s1["image_token_len_without_loss"])
    img2 = int(s2["image_token_len_with_loss"]) + int(s2["image_token_len_without_loss"])
    assert img1 == 3 and img2 == 2
    assert agg["sum_image_token_positions"] == img1 + img2
    assert agg["sum_text_token_positions"] == int(s1["text_token_len"]) + int(s2["text_token_len"])
    assert agg["avg_image_tokens"] == (img1 + img2) / 2


def test_dvr_prefers_sum_image_token_positions_over_sum_image_tokens():
    dvr = {
        "default": {
            "encode_metrics": {
                "aggregate": {
                    "sum_image_token_positions": 80,
                    "sum_image_tokens": 100.0,
                    "avg_image_tokens": 1.0,
                    "total_samples": 999,
                }
            }
        }
    }
    assert _sum_encode_image_tokens_from_dvr(dvr) == 80


def test_dvr_uses_sum_image_tokens_when_no_mask_sum_key():
    """无 sum_image_token_positions 键时沿用 Σ(w*h/1024)（旧 aggregate）。"""
    dvr = {
        "default": {
            "encode_metrics": {
                "aggregate": {"sum_image_tokens": 100.0, "avg_image_tokens": 1.0, "total_samples": 999}
            }
        }
    }
    assert _sum_encode_image_tokens_from_dvr(dvr) == 100


def test_dvr_legacy_avg_times_samples_when_only_those():
    dvr = {
        "default": {
            "encode_metrics": {"aggregate": {"avg_image_tokens": 2.0, "total_samples": 10}}
        }
    }
    assert _sum_encode_image_tokens_from_dvr(dvr) == 20
