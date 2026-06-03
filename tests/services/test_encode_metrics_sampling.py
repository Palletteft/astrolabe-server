"""encode_metrics_sampling：Parquet 抽样与行 → sample metrics。"""
from __future__ import annotations

import random

import pyarrow as pa
import pyarrow.parquet as pq

from app.services.dataset.encode_metrics_media_decode import (
    _normalize_str_list,
    resolve_media_decode_max_rows,
)
from app.services.dataset.encode_metrics_sampling import (
    compute_encode_aggregate_from_parquet,
    find_config_by_name,
    reservoir_sample_parquet_rows,
    row_dict_to_sample_metrics,
    resolve_sample_count,
)


def test_resolve_media_decode_max_rows_aligns_with_parquet_sample_k():
    assert resolve_media_decode_max_rows({}, 1024) == 1024
    assert resolve_media_decode_max_rows({}, 3000) == 2048
    assert resolve_media_decode_max_rows({"encode_metrics_media_decode_max_rows": 50}, 1024) == 50


def test_resolve_sample_count_caps():
    assert resolve_sample_count({}) == 1024
    assert resolve_sample_count({"data_verify_sample_count": 50}) == 50
    assert resolve_sample_count({"data_verify_sample_count": 999999}) == 16384


def test_find_config_by_name():
    ac = [{"name": "default", "splits": []}, {"name": "260116", "splits": []}]
    assert find_config_by_name(ac, "260116") == ac[1]
    assert find_config_by_name(ac, "missing") is None


def test_row_dict_with_masks():
    vm = [0, 0, 1, 1]
    lm = [1, 1, 1, 0]
    row = {
        "vision_token_mask": vm,
        "loss_mask": lm,
        "text_str_length": 12,
        "width": [100],
        "height": [200],
    }
    m = row_dict_to_sample_metrics(
        row,
        delivery_meta={},
        dataset_name="d",
        task_type="caption",
        safe_key="0",
    )
    assert m["seq_len"] == 4
    assert m["text_token_len"] == 2
    assert m["image_token_len_with_loss"] == 1


def test_row_dict_masks_use_packed_len_not_row_seq_len():
    """Energon：seq_len 与 mask 对齐，忽略 Parquet 里不一致的 seq_len。"""
    row = {
        "vision_token_mask": [0, 0, 1, 1],
        "loss_mask": [1, 1, 1, 0],
        "seq_len": 999,
        "text_str_length": 12,
    }
    m = row_dict_to_sample_metrics(
        row,
        delivery_meta={},
        dataset_name="d",
        task_type="caption",
        safe_key="0",
    )
    assert m["seq_len"] == 4


def test_row_dict_loss_mask_only_defaults_vision_false():
    row = {"loss_mask": [1, 1, 0, 0, 0], "text_str_length": 10}
    m = row_dict_to_sample_metrics(
        row,
        delivery_meta={},
        dataset_name="d",
        task_type="caption",
        safe_key="0",
    )
    assert m["seq_len"] == 5
    assert m["text_token_len"] == 5
    assert m["text_token_len_with_loss"] == 2


def test_reservoir_sample_local_parquet(tmp_path):
    p = tmp_path / "t.parquet"
    table = pa.table(
        {
            "text": ["a" * 40, "b" * 40, "c" * 40],
            "width": [64, 64, 64],
            "height": [64, 64, 64],
        }
    )
    pq.write_table(table, p)
    rng = random.Random(0)
    rows = reservoir_sample_parquet_rows([str(p.resolve())], 2, rng=rng, filesystem=None)
    assert len(rows) == 2


def test_compute_with_absolute_parquet_path(tmp_path):
    """本地绝对路径 + filesystem=None 走 ParquetFile(path)。"""
    p = tmp_path / "one.parquet"
    table = pa.table(
        {
            "text": ["hello " * 10],
            "width": [100],
            "height": [150],
        }
    )
    pq.write_table(table, p)
    abs_path = str(p.resolve())
    cfg = {
        "name": "def",
        "delivery_meta": {"dataset_name": "x", "task_type": "t"},
        "splits": [
            {
                "name": "train",
                "files": [{"s3_path": abs_path, "filename": "one.parquet", "type": "parquet"}],
            }
        ],
    }
    agg = compute_encode_aggregate_from_parquet(
        config=cfg,
        metadata_json={"data_verify_sample_count": 5},
        config_name="def",
        rng=random.Random(0),
        filesystem=None,
    )
    assert agg is not None
    assert agg.get("total_samples") == 1
    assert agg.get("avg_seq_len", 0) > 0


def test_compute_media_decode_override(monkeypatch, tmp_path):
    """无 width/height 但有 images 路径时，服务端解码补尺寸应提高 avg_image_tokens 等。"""
    p = tmp_path / "m.parquet"
    table = pa.table(
        {
            "text": ["hello " * 20],
            "images": ["rel/img.jpg"],
        }
    )
    pq.write_table(table, p)
    abs_path = str(p.resolve())
    cfg = {
        "name": "def",
        "delivery_meta": {
            "dataset_name": "x",
            "task_type": "caption",
            "dataset_id": 9999,
            "commit_id": "abc",
            "image_dir": "prefix/",
        },
        "splits": [
            {
                "name": "train",
                "files": [{"s3_path": abs_path, "filename": "m.parquet", "type": "parquet"}],
            }
        ],
    }

    import sys
    import types

    monkeypatch.setitem(sys.modules, "datatoolchain", types.ModuleType("datatoolchain"))
    monkeypatch.setattr(
        "app.services.dataset.encode_metrics_media_decode.decode_row_media_sizes",
        lambda row, dm, tt, **kw: [(512, 512)],
    )
    monkeypatch.setattr(
        "app.services.dataset.encode_metrics_media_decode.delivery_meta_supports_dtc_fetch",
        lambda dm: True,
    )
    monkeypatch.setattr(
        "app.services.dataset.encode_metrics_media_decode.media_decode_enabled",
        lambda mj: True,
    )
    monkeypatch.setattr(
        "app.services.dataset.encode_metrics_media_decode.resolve_media_decode_max_rows",
        lambda mj, sample_k: 10,
    )

    import app.services.dataset.encode_metrics_sampling as ems

    agg = ems.compute_encode_aggregate_from_parquet(
        config=cfg,
        metadata_json={"data_verify_sample_count": 5, "encode_metrics_media_decode": True},
        config_name="def",
        rng=random.Random(0),
        filesystem=None,
    )
    assert agg is not None
    assert agg.get("avg_image_tokens", 0) > 0
    assert agg.get("min_edge_histogram")


def test_compute_mms_media_decode_without_datatoolchain(monkeypatch, tmp_path):
    """dataset_id=mms 时解码可走 MMS 链路，不要求安装 datatoolchain。"""
    p = tmp_path / "mms.parquet"
    table = pa.table({"text": ["hello " * 20], "mms_vid": ["dummy_vid"]})
    pq.write_table(table, p)
    abs_path = str(p.resolve())
    cfg = {
        "name": "def",
        "delivery_meta": {
            "dataset_name": "x",
            "task_type": "video_chat",
            "dataset_id": "mms",
        },
        "splits": [
            {
                "name": "train",
                "files": [{"s3_path": abs_path, "filename": "mms.parquet", "type": "parquet"}],
            }
        ],
    }
    monkeypatch.setattr(
        "app.services.dataset.encode_metrics_media_decode.decode_row_media_sizes",
        lambda row, dm, tt, **kw: [(1280, 720)],
    )
    monkeypatch.setattr(
        "app.services.dataset.encode_metrics_media_decode.media_decode_enabled",
        lambda mj: True,
    )
    monkeypatch.setattr(
        "app.services.dataset.encode_metrics_media_decode.resolve_media_decode_max_rows",
        lambda mj, sample_k: 10,
    )

    import app.services.dataset.encode_metrics_sampling as ems

    agg = ems.compute_encode_aggregate_from_parquet(
        config=cfg,
        metadata_json={"data_verify_sample_count": 5, "encode_metrics_media_decode": True},
        config_name="def",
        rng=random.Random(0),
        filesystem=None,
    )
    assert agg is not None
    assert agg.get("avg_image_tokens", 0) > 0


def test_normalize_str_list_extracts_hf_video_file_field():
    """Parquet 中 video 列常为 {_type, file, source}，须能抽出相对路径供 DTC 解码。"""
    v = [{"_type": "Video", "file": "media/video_0_1.mp4", "source": "bytes"}]
    assert _normalize_str_list(v) == ["media/video_0_1.mp4"]


def test_normalize_str_list_single_struct_not_wrapped_in_list():
    one = {"_type": "Video", "file": "media/a.mp4", "source": "bytes"}
    assert _normalize_str_list(one) == ["media/a.mp4"]


def test_normalize_str_list_json_array_string():
    s = '[{"_type": "Video", "file": "media/b.mp4", "source": "bytes"}]'
    assert _normalize_str_list(s) == ["media/b.mp4"]


def test_normalize_str_list_video_as_list_of_plain_strings():
    """与门户/导出一致：video 列为若干相对路径字符串（非 struct）。"""
    v = ["train/001252/raw_navigation_camera__1.mp4"]
    assert _normalize_str_list(v) == ["train/001252/raw_navigation_camera__1.mp4"]


def test_resolve_full_dataset_total_rows_prefers_data_verify_report():
    from app.services.dataset.encode_metrics_sampling import (
        resolve_full_dataset_total_rows_for_encode_aggregate,
    )

    cfg = {
        "data_verify_report": {"dataset_total_rows": 10},
        "delivery_meta": {"dataset_total_rows": 99},
    }
    assert resolve_full_dataset_total_rows_for_encode_aggregate(cfg) == 10


def test_build_aggregate_fills_total_samples_from_dataset_total_rows():
    from app.services.dataset.encode_metrics_job import build_aggregate_from_data_verify_bucket

    b = {"dataset_total_rows": 1_000_000, "avg_seq_len": 3.0}
    out = build_aggregate_from_data_verify_bucket(b)
    assert out is not None
    assert out["total_samples"] == 1_000_000
    assert out["avg_seq_len"] == 3.0
