"""单元测试：数据集元数据自解析（compass_admin_doc/数据集元数据自解析方案.md）"""
import pytest
from app.services.dataset.metadata_auto_parse import (
    infer_size_categories,
    infer_modality,
    infer_task_categories,
    task_categories_to_hierarchy,
    infer_tags,
    default_pretty_name,
    merge_auto_parsed_metadata,
    get_libraries_default,
    _has_translation_column_pair,
)


def test_infer_size_categories():
    assert infer_size_categories(0) == ["n<1K"]
    assert infer_size_categories(500) == ["n<1K"]
    assert infer_size_categories(1000) == ["1K<n<10K"]
    assert infer_size_categories(5000) == ["1K<n<10K"]
    assert infer_size_categories(50_000) == ["10K<n<100K"]
    assert infer_size_categories(500_000) == ["100K<n<1M"]
    assert infer_size_categories(5_000_000) == ["1M<n<10M"]
    assert infer_size_categories(-1) == ["other"]


def test_infer_modality_from_features():
    # 仅文本
    configs = [{"features": {"text": "string", "label": "int64"}}]
    assert set(infer_modality(configs)) == {"text", "tabular"}

    # HF 风格 Image + string
    configs = [{"features": {"image": {"_type": "Image"}, "caption": {"_type": "Value", "dtype": "string"}}}]
    assert set(infer_modality(configs)) == {"image", "text"}

    # 多 config 合并
    configs = [
        {"features": {"audio": {"_type": "Audio"}}},
        {"features": {"text": "string"}},
    ]
    assert set(infer_modality(configs)) == {"audio", "text"}


def test_infer_modality_image_column_with_string_dtype():
    """image 列存储为 string（路径/URL）时仍应识别为 image 模态。"""
    configs = [{"features": {"image": {"dtype": "string"}, "caption": {"dtype": "string"}}}]
    mods = set(infer_modality(configs))
    assert "image" in mods

    configs = [{"features": {"image": {"_type": "Value", "dtype": "string"}, "label": "int64"}}]
    mods = set(infer_modality(configs))
    assert "image" in mods


def test_infer_modality_audio_video_column_with_string_dtype():
    """audio/video 列存储为 string 时仍应识别对应模态。"""
    configs = [{"features": {"audio": {"dtype": "string"}, "text": {"dtype": "string"}}}]
    assert "audio" in set(infer_modality(configs))

    configs = [{"features": {"video": {"dtype": "string"}, "label": "int64"}}]
    assert "video" in set(infer_modality(configs))


def test_infer_modality_mms_vid_column():
    """mms_vid 列应识别为 video 模态。"""
    configs = [{"features": {"mms_vid": {"dtype": "string"}, "text": {"dtype": "string"}}}]
    mods = set(infer_modality(configs))
    assert "video" in mods


def test_infer_modality_hf_image_type_still_works():
    """HF 原生 Image 类型仍然正常识别。"""
    configs = [{"features": {"image": {"_type": "Image"}, "text": {"dtype": "string"}}}]
    assert "image" in set(infer_modality(configs))


def test_get_libraries_default():
    assert get_libraries_default() == ["datasets", "pandas"]


def test_infer_task_categories_text_classification():
    configs = [{"features": {"text": "string", "label": "int64"}}]
    mods = ["text", "tabular"]
    tasks = infer_task_categories(mods, configs)
    assert "text-classification" in tasks


def test_infer_task_categories_qa():
    configs = [{"features": {"question": "string", "context": "string", "answers": "string"}}]
    mods = ["text"]
    tasks = infer_task_categories(mods, configs)
    assert "question-answering" in tasks


def test_has_translation_column_pair_requires_both_columns():
    assert _has_translation_column_pair({"source", "target"}) is True
    assert _has_translation_column_pair({"en", "translation"}) is True
    assert _has_translation_column_pair({"src", "tgt"}) is True
    assert _has_translation_column_pair({"source"}) is False
    assert _has_translation_column_pair({"target"}) is False
    assert _has_translation_column_pair({"translation"}) is False
    assert _has_translation_column_pair({"en"}) is False


def test_infer_task_categories_translation_only_with_column_pairs():
    mods = ["text"]
    assert "translation" in infer_task_categories(
        mods, [{"features": {"source": "string", "target": "string"}}]
    )
    assert "translation" not in infer_task_categories(
        mods, [{"features": {"source": "string", "label": "int64"}}]
    )
    assert "translation" not in infer_task_categories(
        mods,
        [{"features": {"en": "string", "label": "int64"}}],
    )
    # 不再仅凭描述含 translation 命中（须有成对列名）
    assert "translation" not in infer_task_categories(
        mods,
        [{"features": {"en": "string"}}],
        description="translation parallel corpus",
    )


def test_infer_task_categories_translation_in_multi_config_per_config_path():
    """多 config 时走 per-config 合并，translation 也须在成对列下命中。"""
    mods = ["text"]
    configs = [
        {"features": {"text": "string", "label": "int64"}},
        {"features": {"source": "string", "target": "string"}},
    ]
    tasks = infer_task_categories(mods, configs)
    assert "translation" in tasks
    assert "text-classification" in tasks


def test_infer_task_categories_image_caption():
    configs = [{"features": {"image": {"_type": "Image"}, "caption": "string"}}]
    mods = ["image", "text"]
    tasks = infer_task_categories(mods, configs)
    assert "image-to-text" in tasks or "image-classification" not in tasks


def test_task_categories_to_hierarchy():
    h = task_categories_to_hierarchy(["text-classification", "question-answering"])
    assert "Natural Language Processing" in h["task_l1"]
    # L2 为中类（Classification, Question Answering 等），L3/L4 为具体子类与 task id
    assert "Classification" in h["task_l2"]
    assert "Question Answering" in h["task_l2"]
    assert "text-classification" in h["task_l4"]
    assert "question-answering" in h["task_l4"]


def test_infer_tags():
    tags = infer_tags(["text-classification"], ["text"])
    assert "nlp" in tags or "text-classification" in tags
    tags2 = infer_tags(["image-classification"], ["image"])
    assert "computer-vision" in tags2 or "image-classification" in tags2


def test_default_pretty_name():
    assert default_pretty_name("ns", "repo") == "ns/repo"
    assert default_pretty_name("", "repo") == "repo"


def test_merge_auto_parsed_metadata_fills_empty():
    existing = {"num_rows": 5000}
    configs = [{"features": {"text": "string", "label": "int64"}}]
    out = merge_auto_parsed_metadata(existing, configs, num_rows=5000, namespace="ns", repo="r")
    assert out["num_rows"] == 5000
    assert out.get("size_categories") == ["1K<n<10K"]
    assert "text" in (out.get("modalities") or [])
    assert out.get("libraries") == ["datasets", "pandas"]
    assert out.get("task_categories")
    assert out.get("task_l1")
    assert out.get("pretty_name") == "ns/r"


def test_merge_auto_parsed_metadata_does_not_overwrite_user():
    existing = {"modalities": ["custom"], "num_rows": 100}
    configs = [{"features": {"text": "string"}}]
    out = merge_auto_parsed_metadata(existing, configs, num_rows=100, namespace="n", repo="r")
    assert out["modalities"] == ["custom"]
    assert out["num_rows"] == 100


def test_merge_auto_parsed_metadata_language_override():
    existing = {"num_rows": 5000}
    configs = [{"features": {"text": "string", "label": "int64"}}]
    out = merge_auto_parsed_metadata(
        existing, configs, num_rows=5000, namespace="ns", repo="r", language_override=["en", "zh"]
    )
    assert out.get("language") == ["en", "zh"]
