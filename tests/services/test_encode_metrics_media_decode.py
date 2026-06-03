"""encode_metrics_media_decode：视频多后端回退、路径前缀与音频占位尺寸等。"""
from __future__ import annotations

import io
import wave

from app.services.dataset.encode_metrics_media_decode import (
    _audio_pseudo_wh_from_bytes,
    _base_dir_for_media,
    _resolve_item_key_for_storage,
    _video_frame_sizes_from_bytes,
    delivery_meta_supports_dtc_fetch,
    overlay_delivery_meta_from_row,
)


def test_video_frame_sizes_empty_bytes():
    assert _video_frame_sizes_from_bytes(b"", max_frames=4) == []


def test_video_frame_sizes_invalid_bytes_returns_list():
    out = _video_frame_sizes_from_bytes(b"not-a-video-file", max_frames=2)
    assert isinstance(out, list)


def test_video_dir_prefix_for_storage_key():
    dm = {"dataset_id": 1, "commit_id": "abc", "image_dir": "img/root", "video_dir": "clips/hq"}
    assert _base_dir_for_media(dm, "video") == "clips/hq"
    key = _resolve_item_key_for_storage("seg01.mp4", dm, _base_dir_for_media(dm, "video"))
    assert key == "clips/hq/seg01.mp4"


def test_audio_dir_falls_back_to_image_dir():
    dm = {"dataset_id": 1, "commit_id": "abc", "image_dir": "media"}
    assert _base_dir_for_media(dm, "audio") == "media"


def test_delivery_meta_supports_dtc_fetch_using_jsonl_placeholders():
    dm = {"dataset_id": "using_jsonl_value", "commit_id": "using_jsonl_value"}
    assert delivery_meta_supports_dtc_fetch(dm) is True


def test_overlay_delivery_meta_from_row_matches_datasets_semantics():
    base = {
        "dataset_id": "using_jsonl_value",
        "commit_id": "using_jsonl_value",
        "image_dir": None,
    }
    row = {"dataset_id": 7, "commit_id": "deadbeef", "image_dir": "shots/"}
    merged = overlay_delivery_meta_from_row(base, row)
    assert merged["dataset_id"] == 7
    assert merged["commit_id"] == "deadbeef"
    assert merged["image_dir"] == "shots/"


def test_audio_pseudo_wh_one_second_wav():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * 8000)
    data = buf.getvalue()
    wh = _audio_pseudo_wh_from_bytes(data)
    assert wh is not None
    assert wh[0] == 1024
    assert 45 <= wh[1] <= 55
