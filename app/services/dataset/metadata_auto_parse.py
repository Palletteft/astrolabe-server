"""
数据集元数据自解析：基于 parquet/schema（all_configs）与 num_rows 自动推断并填充 metadata 字段。
实施位置：服务端 complete 同步；仅用请求体内 features/num_rows，无额外 I/O；
language 可选从 S3 抽样文本列做语言检测（文本模态时）。
设计文档：compass_admin_doc/数据集元数据自解析方案.md
"""
from __future__ import annotations

import io
import logging
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# --- 枚举（以 HF 为基准，可随业务拓展）---

# size_categories: 按 num_rows 区间（上限开区间，label）
SIZE_CATEGORY_BOUNDS: List[Tuple[int, str]] = [
    (1_000, "n<1K"),
    (10_000, "1K<n<10K"),
    (100_000, "10K<n<100K"),
    (1_000_000, "100K<n<1M"),
    (10_000_000, "1M<n<10M"),
    (100_000_000, "10M<n<100M"),
    (1_000_000_000, "100M<n<1B"),
    (10_000_000_000, "1B<n<10B"),
]

# modality: HF 基准
MODALITY_VALUES: List[str] = [
    "text", "image", "audio", "video", "tabular", "timeseries", "3d", "geospatial",
]

# parquet 默认可加载库
LIBRARIES_DEFAULT_PARQUET: List[str] = ["datasets", "pandas"]

# task_category id -> (task_l1, task_l2, task_l3, task_l4)，与 §7.2 一致
# 层级约定：L1=领域，L2=中类（有区分度），L3=L2 或子类，L4=具体 task id
TASK_TO_HIERARCHY: Dict[str, Tuple[str, str, str, str]] = {
    # NLP（L2 按中类：Classification / Question Answering / Similarity & Retrieval / Generation / Token Classification / Feature Extraction / Table 等）
    "text-classification": ("Natural Language Processing", "Classification", "Text Classification", "text-classification"),
    "zero-shot-classification": ("Natural Language Processing", "Classification", "Zero-Shot Classification", "zero-shot-classification"),
    "question-answering": ("Natural Language Processing", "Question Answering", "Extractive QA", "question-answering"),
    "table-question-answering": ("Natural Language Processing", "Question Answering", "Table QA", "table-question-answering"),
    "multiple-choice": ("Natural Language Processing", "Question Answering", "Multiple Choice", "multiple-choice"),
    "sentence-similarity": ("Natural Language Processing", "Similarity & Retrieval", "Sentence Similarity", "sentence-similarity"),
    "text-ranking": ("Natural Language Processing", "Similarity & Retrieval", "Text Ranking", "text-ranking"),
    "text-generation": ("Natural Language Processing", "Text Generation", "Text Generation", "text-generation"),
    "summarization": ("Natural Language Processing", "Text Generation", "Summarization", "summarization"),
    "translation": ("Natural Language Processing", "Text Generation", "Translation", "translation"),
    "token-classification": ("Natural Language Processing", "Token Classification", "Token Classification", "token-classification"),
    "fill-mask": ("Natural Language Processing", "Token Classification", "Fill-Mask", "fill-mask"),
    "feature-extraction": ("Natural Language Processing", "Feature Extraction", "Feature Extraction", "feature-extraction"),
    "table-to-text": ("Natural Language Processing", "Data-to-Text", "Table-to-Text", "table-to-text"),
    # Computer Vision（L2 按中类：Classification / Detection / Segmentation / Generation / VQA 等）
    "image-classification": ("Computer Vision", "Classification", "Image Classification", "image-classification"),
    "zero-shot-image-classification": ("Computer Vision", "Classification", "Zero-Shot Image Classification", "zero-shot-image-classification"),
    "object-detection": ("Computer Vision", "Detection", "Object Detection", "object-detection"),
    "zero-shot-object-detection": ("Computer Vision", "Detection", "Zero-Shot Object Detection", "zero-shot-object-detection"),
    "keypoint-detection": ("Computer Vision", "Detection", "Keypoint Detection", "keypoint-detection"),
    "image-segmentation": ("Computer Vision", "Segmentation", "Image Segmentation", "image-segmentation"),
    "mask-generation": ("Computer Vision", "Segmentation", "Mask Generation", "mask-generation"),
    "depth-estimation": ("Computer Vision", "Dense Prediction", "Depth Estimation", "depth-estimation"),
    "image-to-text": ("Computer Vision", "Image-to-Text", "Image Captioning", "image-to-text"),
    "text-to-image": ("Computer Vision", "Text-to-Image", "Text-to-Image", "text-to-image"),
    "image-to-image": ("Computer Vision", "Image-to-Image", "Image-to-Image", "image-to-image"),
    "unconditional-image-generation": ("Computer Vision", "Generation", "Unconditional Image Generation", "unconditional-image-generation"),
    "image-feature-extraction": ("Computer Vision", "Feature Extraction", "Image Feature Extraction", "image-feature-extraction"),
    "image-to-video": ("Computer Vision", "Video", "Image-to-Video", "image-to-video"),
    "video-classification": ("Computer Vision", "Video", "Video Classification", "video-classification"),
    "video-to-video": ("Computer Vision", "Video", "Video-to-Video", "video-to-video"),
    "text-to-video": ("Computer Vision", "Video", "Text-to-Video", "text-to-video"),
    "text-to-3d": ("Computer Vision", "3D", "Text-to-3D", "text-to-3d"),
    "image-to-3d": ("Computer Vision", "3D", "Image-to-3D", "image-to-3d"),
    # Audio
    "automatic-speech-recognition": ("Audio", "Speech Recognition", "ASR", "automatic-speech-recognition"),
    "text-to-speech": ("Audio", "Speech Synthesis", "TTS", "text-to-speech"),
    "audio-classification": ("Audio", "Classification", "Audio Classification", "audio-classification"),
    "audio-to-audio": ("Audio", "Audio-to-Audio", "Audio-to-Audio", "audio-to-audio"),
    # Tabular
    "tabular-classification": ("Tabular", "Classification", "Tabular Classification", "tabular-classification"),
    "tabular-regression": ("Tabular", "Regression", "Tabular Regression", "tabular-regression"),
    # Multimodal
    "visual-question-answering": ("Multimodal", "Visual QA", "Visual Question Answering", "visual-question-answering"),
    "image-text-to-text": ("Multimodal", "Vision-Language", "Image-Text-to-Text", "image-text-to-text"),
    "video-text-to-text": ("Multimodal", "Vision-Language", "Video-Text-to-Text", "video-text-to-text"),
    "document-question-answering": ("Multimodal", "Document QA", "Document QA", "document-question-answering"),
    "visual-document-retrieval": ("Multimodal", "Retrieval", "Visual Document Retrieval", "visual-document-retrieval"),
    "audio-text-to-text": ("Multimodal", "Audio-Language", "Audio-Text-to-Text", "audio-text-to-text"),
    "any-to-any": ("Multimodal", "Any-to-Any", "Any-to-Any", "any-to-any"),
    # RL
    "reinforcement-learning": ("Reinforcement Learning", "Reinforcement Learning", "Reinforcement Learning", "reinforcement-learning"),
}

# modality 兜底 -> 通用 task（未匹配规则时）
MODALITY_FALLBACK_TASK: Dict[str, str] = {
    "text": "feature-extraction",
    "image": "image-feature-extraction",
    "audio": "audio-classification",
    "video": "video-classification",
    "tabular": "tabular-classification",
}


def _normalize_feature_type(col_spec: Any) -> Optional[str]:
    """从单列 feature 描述推断 HF 模态：Image/Audio/Video/string->text/数值->tabular。"""
    if col_spec is None:
        return None
    if isinstance(col_spec, dict):
        _type_val = col_spec.get("_type") or col_spec.get("type") or ""
        if not isinstance(_type_val, str):
            return "text"
        ft = _type_val.lower()
        if "image" in ft or col_spec.get("_type") == "Image":
            return "image"
        if "audio" in ft or col_spec.get("_type") == "Audio":
            return "audio"
        if "video" in ft or col_spec.get("_type") == "Video":
            return "video"
        dtype = str(col_spec.get("dtype", "")).lower()
        if "string" in dtype or "str" in dtype or ft == "value":
            return "text"
        if "int" in dtype or "float" in dtype or "bool" in dtype:
            return "tabular"
        if "sequence" in ft or "list" in ft:
            inner = col_spec.get("feature") if isinstance(col_spec.get("feature"), dict) else col_spec
            if isinstance(inner, dict):
                return _normalize_feature_type(inner)
            return "text"
        return "text"
    s = str(col_spec).lower()
    if "string" in s or s in ("str", "string", "text"):
        return "text"
    if "int" in s or "float" in s or "bool" in s:
        return "tabular"
    return "text"


_COLUMN_NAME_MODALITY_HINTS: Dict[str, str] = {
    "image": "image",
    "images": "image",
    "img": "image",
    "picture": "image",
    "photo": "image",
    "audio": "audio",
    "sound": "audio",
    "video": "video",
    "videos": "video",
    "mms_vid": "video",
}


def _infer_modality_for_column(col_name: str, col_spec: Any) -> Optional[str]:
    """
    先按列的类型描述推断模态；若类型层面未识别出多媒体模态（返回 text/tabular），
    再用列名做 fallback——常见的 image/audio/video 列存储为 string（路径/URL）时仍应归为对应模态。
    """
    type_modality = _normalize_feature_type(col_spec)
    if type_modality in ("image", "audio", "video"):
        return type_modality
    hint = _COLUMN_NAME_MODALITY_HINTS.get(col_name.strip().lower())
    if hint:
        return hint
    return type_modality


def _collect_modalities_from_configs(all_configs: List[Dict[str, Any]]) -> Set[str]:
    """从 all_configs 中所有 config 的 features 汇总模态集合。"""
    modalities: Set[str] = set()
    for config in all_configs or []:
        features = config.get("features") or {}
        if not isinstance(features, dict):
            continue
        for col_name, col_spec in features.items():
            m = _infer_modality_for_column(col_name, col_spec)
            if m:
                modalities.add(m)
    return modalities


def _get_text_column_names(features: Dict[str, Any]) -> List[str]:
    """从 features 中返回类型为 text（string）的列名。"""
    if not features or not isinstance(features, dict):
        return []
    return [name for name, spec in features.items() if _normalize_feature_type(spec) == "text"]


def infer_language_from_s3(
    all_configs: List[Dict[str, Any]],
    *,
    max_rows: int = 300,
    max_text_per_column: int = 80,
    read_limit_bytes: int = 10 * 1024 * 1024,
) -> List[str]:
    """
    从 all_configs 中取第一个有效的 parquet s3_path，抽样读取行，对文本列做语言检测。
    仅当 modality 含 text 时调用；失败或无法采样时返回空列表，不抛错。
    """
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return []

    first_s3_path: Optional[str] = None
    features: Dict[str, Any] = {}
    for config in all_configs or []:
        for split in config.get("splits") or []:
            for f in split.get("files") or []:
                path = f.get("s3_path") or ""
                if path and path.startswith("s3://") and len(path) > 10:
                    first_s3_path = path
                    features = config.get("features") or {}
                    break
            if first_s3_path:
                break
        if first_s3_path:
            break

    if not first_s3_path or not features:
        return []

    text_cols = _get_text_column_names(features)
    if not text_cols:
        return []

    # s3://bucket/key -> bucket, key
    rest = first_s3_path[5:].lstrip("/")
    parts = rest.split("/", 1)
    if len(parts) != 2:
        return []
    bucket, key = parts[0], parts[1]

    try:
        from app.infra.s3 import get_s3_client
        s3 = get_s3_client()
        resp = s3.get_object(Bucket=bucket, Key=key)
        data = resp["Body"].read(read_limit_bytes)
    except Exception as e:
        logger.warning("language detection: failed to read S3 %s: %s", first_s3_path, e)
        return []

    try:
        table = pq.read_table(io.BytesIO(data))
    except Exception as e:
        logger.warning("language detection: failed to parse parquet %s: %s", first_s3_path, e)
        return []

    # 只保留在 table 中存在的文本列
    table_cols = set(table.schema.names)
    available_text_cols = [c for c in text_cols if c in table_cols]
    if not available_text_cols:
        return []

    # 抽样行，收集文本
    df = table.to_pandas()
    n = min(max_rows, len(df))
    if n == 0:
        return []

    sample = df.head(n)
    texts: List[str] = []
    for col in available_text_cols:
        if col not in sample.columns:
            continue
        ser = sample[col].dropna().astype(str)
        for v in ser.head(max_text_per_column).tolist():
            v = (v or "").strip()
            if len(v) >= 3:  # 过短不检测
                texts.append(v)

    if not texts:
        return []

    try:
        import langdetect
        from langdetect import LangDetectException
    except ImportError:
        return []

    seen: Set[str] = set()
    result: List[str] = []
    for t in texts:
        try:
            lang = langdetect.detect(t)
            if lang and lang not in seen:
                seen.add(lang)
                result.append(lang)
        except LangDetectException:
            continue
    return result[:20]  # 最多返回 20 种语言


def infer_size_categories(num_rows: int, size_bytes: Optional[int] = None) -> List[str]:
    """根据 num_rows（及可选 size_bytes）映射到 HF size_categories。"""
    if num_rows < 0:
        return ["other"]
    for upper_bound, label in SIZE_CATEGORY_BOUNDS:
        if num_rows < upper_bound:
            return [label]
    return ["n>10B"]


def infer_modality(all_configs: List[Dict[str, Any]]) -> List[str]:
    """从 all_configs 的 features 推断 modality 列表（HF 枚举）。"""
    mods = _collect_modalities_from_configs(all_configs)
    if not mods:
        return []
    # 返回排序后的列表，便于一致性与门户展示
    order = ["text", "image", "audio", "video", "tabular", "timeseries", "3d", "geospatial"]
    return [m for m in order if m in mods]


def get_libraries_default() -> List[str]:
    """统一 parquet 时的默认 libraries。"""
    return list(LIBRARIES_DEFAULT_PARQUET)


def _feature_keys_lower(config: Dict[str, Any]) -> Set[str]:
    features = config.get("features") or {}
    if not isinstance(features, dict):
        return set()
    return {str(k).strip().lower() for k in features}


def _all_column_names_lower(all_configs: List[Dict[str, Any]]) -> Set[str]:
    out: Set[str] = set()
    for c in all_configs or []:
        out.update(_feature_keys_lower(c))
    return out


def _has_any(cols: Set[str], *keys: str) -> bool:
    return any(k.strip().lower() in cols for k in keys)


def _has_translation_column_pair(cols: Set[str]) -> bool:
    """
    与 §6.2 translation 规则一致：源列 + 目标列须同时存在（示例：en/translation、source/target、src/tgt）。
    不将「单列名命中」或「描述含 translation」单独视为平行语料。
    """
    pairs = (("en", "translation"), ("source", "target"), ("src", "tgt"))
    return any(a in cols and b in cols for a, b in pairs)


def _infer_tasks_for_one_config(
    config: Dict[str, Any],
    description: Optional[str] = None,
) -> List[str]:
    """
    仅根据单个 config 的 features 推断 task_categories，用于多 config 时按子集分别推断再合并。
    """
    cols = _feature_keys_lower(config)
    if not cols:
        return []
    mods = infer_modality([config])
    mod_set = set(mods or [])
    desc = (description or "").lower()
    tasks: List[str] = []

    if "text" in mod_set:
        if _has_any(cols, "premise", "question") and _has_any(cols, "choice1", "choice2", "choices", "options") and _has_any(cols, "label", "labels"):
            tasks.append("multiple-choice")
        if _has_any(cols, "context", "question") and _has_any(cols, "choices", "options", "answer") and "multiple-choice" not in tasks:
            tasks.append("multiple-choice")
        if _has_any(cols, "question") and _has_any(cols, "passage", "paragraph", "context") and "question-answering" not in tasks:
            tasks.append("question-answering")
        if _has_any(cols, "query") and _has_any(cols, "passage", "answers", "entities") and "question-answering" not in tasks:
            tasks.append("question-answering")
        if _has_any(cols, "sentence1", "premise") and _has_any(cols, "sentence2", "hypothesis") and "sentence-similarity" not in tasks:
            tasks.append("sentence-similarity")
        if _has_any(cols, "text", "sentence", "content", "review") and _has_any(cols, "label", "labels", "category") and "text-classification" not in tasks:
            tasks.append("text-classification")
        if _has_any(cols, "word", "sentence1", "sentence2") and _has_any(cols, "label") and "span1_text" in cols and "text-classification" not in tasks:
            tasks.append("text-classification")
        if _has_any(cols, "text", "span1_index", "span2_index") and _has_any(cols, "label") and "text-classification" not in tasks:
            tasks.append("text-classification")
        if _has_any(cols, "article", "document", "source") and _has_any(cols, "summary", "abstract"):
            tasks.append("summarization")
        if _has_translation_column_pair(cols):
            tasks.append("translation")
        if _has_any(cols, "table") and _has_any(cols, "question", "answer"):
            tasks.append("table-question-answering")
        if _has_any(cols, "candidate_labels") and _has_any(cols, "text"):
            tasks.append("zero-shot-classification")
        if _has_any(cols, "ner_tags", "pos_tags", "labels") and _has_any(cols, "text", "tokens"):
            tasks.append("token-classification")
        if not tasks and _has_any(cols, "text", "sentence", "content", "prompt"):
            tasks.append("feature-extraction")

    if "image" in mod_set or "video" in mod_set:
        if _has_any(cols, "image", "img") and _has_any(cols, "label", "labels"):
            tasks.append("image-classification")
        if _has_any(cols, "image") and _has_any(cols, "question", "answer", "answers"):
            tasks.append("visual-question-answering")
        if not tasks:
            tasks.append("image-feature-extraction" if "image" in mod_set else "video-classification")

    if "audio" in mod_set:
        if _has_any(cols, "audio") and _has_any(cols, "text", "transcription"):
            tasks.append("automatic-speech-recognition")
        if _has_any(cols, "audio") and _has_any(cols, "label", "labels"):
            tasks.append("audio-classification")
        if not tasks:
            tasks.append("audio-classification")

    if "tabular" in mod_set and not tasks:
        if _has_any(cols, "label", "labels", "target") and len(cols) >= 2:
            tasks.append("tabular-classification")
        elif len(cols) >= 2:
            tasks.append("tabular-classification")

    seen: Set[str] = set()
    ordered: List[str] = []
    for t in tasks:
        if t not in seen and t in TASK_TO_HIERARCHY:
            seen.add(t)
            ordered.append(t)
    return ordered


def infer_task_categories(
    modalities: List[str],
    all_configs: List[Dict[str, Any]],
    description: Optional[str] = None,
) -> List[str]:
    """
    基于 §6.2 规则：按 modality 缩小范围，再按列名/结构匹配 task_categories。
    多 config 时先按每个 config 单独推断再合并，使 Super GLUE 等每个子集任务更准确。
    返回 HF task id 列表。
    """
    # 1) 按 config 分别推断再合并（多 config 时更准）
    per_config_tasks: List[str] = []
    for config in all_configs or []:
        per_config_tasks.extend(_infer_tasks_for_one_config(config, description))
    if per_config_tasks:
        seen_ordered: List[str] = []
        for t in per_config_tasks:
            if t not in seen_ordered and t in TASK_TO_HIERARCHY:
                seen_ordered.append(t)
        if seen_ordered:
            return seen_ordered

    # 2) 回退：全量列名推断（单 config 或上面未命中时）
    mod_set = set(m or "" for m in (modalities or []))
    cols = _all_column_names_lower(all_configs)
    desc = (description or "").lower()

    tasks: List[str] = []

    # ----- NLP (modality 含 text) -----
    if "text" in mod_set:
        if _has_any(cols, "text", "sentence", "content", "review") and _has_any(cols, "label", "labels", "category"):
            tasks.append("text-classification")
        if _has_any(cols, "question") and _has_any(cols, "context", "passage", "paragraph"):
            tasks.append("question-answering")
        if _has_any(cols, "article", "document", "source") and _has_any(cols, "summary", "abstract"):
            tasks.append("summarization")
        # translation：须成对列名（§6.2），避免仅有 source/target/src/tgt 等单列误报
        if _has_translation_column_pair(cols):
            tasks.append("translation")
        if _has_any(cols, "ner_tags", "pos_tags", "labels") and _has_any(cols, "text", "tokens"):
            tasks.append("token-classification")
        if _has_any(cols, "text", "prompt") and not _has_any(cols, "label", "labels"):
            if "mask" in desc or any("mask" in c for c in cols):
                tasks.append("fill-mask")
            else:
                tasks.append("text-generation")
        if _has_any(cols, "sentence1", "premise") and _has_any(cols, "sentence2", "hypothesis"):
            tasks.append("sentence-similarity")
        if _has_any(cols, "candidate_labels") and _has_any(cols, "text"):
            tasks.append("zero-shot-classification")
        if _has_any(cols, "table") and _has_any(cols, "question", "answer"):
            tasks.append("table-question-answering")
        if _has_any(cols, "table") and _has_any(cols, "text"):
            tasks.append("table-to-text")
        if _has_any(cols, "query") and (_has_any(cols, "document", "documents", "candidates") or "relevance" in desc):
            tasks.append("text-ranking")
        if _has_any(cols, "context", "question") and _has_any(cols, "choices", "options", "answer"):
            tasks.append("multiple-choice")
        # COPA / Super GLUE 等多选：premise + choice1/choice2 或 choices + label
        if _has_any(cols, "premise", "question") and _has_any(cols, "choice1", "choice2", "choices", "options", "answer") and _has_any(cols, "label", "labels"):
            if "multiple-choice" not in tasks:
                tasks.append("multiple-choice")
        if not tasks and _has_any(cols, "text", "sentence", "content", "prompt"):
            tasks.append("feature-extraction")

    # ----- Computer Vision -----
    if "image" in mod_set or "video" in mod_set:
        if _has_any(cols, "image", "img", "picture") and _has_any(cols, "label", "labels"):
            tasks.append("image-classification")
        if _has_any(cols, "bboxes", "objects", "annotations") and _has_any(cols, "image", "img"):
            tasks.append("object-detection")
        if _has_any(cols, "mask", "segmentation", "label_map") and _has_any(cols, "image"):
            tasks.append("image-segmentation")
        if _has_any(cols, "caption", "description") and _has_any(cols, "image", "img"):
            tasks.append("image-to-text")
        if _has_any(cols, "caption", "prompt", "text") and _has_any(cols, "image"):
            tasks.append("text-to-image")
        if _has_any(cols, "video", "video_path") and _has_any(cols, "label", "labels"):
            tasks.append("video-classification")
        if _has_any(cols, "depth", "depth_map"):
            tasks.append("depth-estimation")
        if _has_any(cols, "keypoints", "poses"):
            tasks.append("keypoint-detection")
        if _has_any(cols, "image") and _has_any(cols, "question", "answer", "answers"):
            tasks.append("visual-question-answering")
        if _has_any(cols, "document") and _has_any(cols, "question", "answer"):
            tasks.append("document-question-answering")
        if not tasks and ("image" in mod_set or "video" in mod_set):
            tasks.append("image-feature-extraction" if "image" in mod_set else "video-classification")

    # ----- Audio -----
    if "audio" in mod_set:
        if _has_any(cols, "audio", "path") and _has_any(cols, "text", "transcription", "sentence"):
            tasks.append("automatic-speech-recognition")
        if _has_any(cols, "text", "sentence") and _has_any(cols, "audio"):
            tasks.append("text-to-speech")
        if _has_any(cols, "audio") and _has_any(cols, "label", "labels"):
            tasks.append("audio-classification")
        if _has_any(cols, "audio") and "audio" in mod_set and not tasks:
            tasks.append("audio-classification")

    # ----- Tabular -----
    if "tabular" in mod_set:
        if _has_any(cols, "label", "labels", "target") and len(cols) >= 2:
            tasks.append("tabular-classification")
        if _has_any(cols, "target") and len(cols) >= 2:
            tasks.append("tabular-regression")
        if not tasks and len(cols) >= 2:
            tasks.append("tabular-classification")

    # ----- Multimodal (text+image / text+audio 等) -----
    if "text" in mod_set and ("image" in mod_set or "audio" in mod_set):
        if _has_any(cols, "image") and _has_any(cols, "question", "answer"):
            if "visual-question-answering" not in tasks:
                tasks.append("visual-question-answering")
        if _has_any(cols, "image") and _has_any(cols, "text") and _has_any(cols, "answer"):
            if "image-text-to-text" not in tasks:
                tasks.append("image-text-to-text")
        if _has_any(cols, "audio") and _has_any(cols, "text"):
            if "audio-text-to-text" not in tasks:
                tasks.append("audio-text-to-text")

    # ----- RL -----
    if _has_any(cols, "state", "observation") and _has_any(cols, "action", "reward", "returns"):
        tasks.append("reinforcement-learning")

    # 去重并保持顺序
    seen: Set[str] = set()
    ordered: List[str] = []
    for t in tasks:
        if t not in seen and t in TASK_TO_HIERARCHY:
            seen.add(t)
            ordered.append(t)

    if not ordered and modalities:
        for m in modalities:
            if m in MODALITY_FALLBACK_TASK:
                fallback = MODALITY_FALLBACK_TASK[m]
                if fallback not in seen:
                    ordered.append(fallback)
                    break

    return ordered


def task_categories_to_hierarchy(task_categories: List[str]) -> Dict[str, List[str]]:
    """
    将 task_categories 映射为 task_l1～task_l4（每项为列表，多任务时去重保留）。
    """
    l1, l2, l3, l4 = [], [], [], []
    seen_l1: Set[str] = set()
    for tc in task_categories or []:
        h = TASK_TO_HIERARCHY.get(tc)
        if not h:
            continue
        a, b, c, d = h
        if a and a not in seen_l1:
            l1.append(a)
            seen_l1.add(a)
        l2.append(b)
        l3.append(c)
        l4.append(d)
    return {
        "task_l1": list(dict.fromkeys(l1)),
        "task_l2": list(dict.fromkeys(l2)),
        "task_l3": list(dict.fromkeys(l3)),
        "task_l4": list(dict.fromkeys(l4)),
    }


def infer_tags(task_categories: List[str], modalities: List[str], description: Optional[str] = None) -> List[str]:
    """由 task_categories、modality 及可选 description 推导 tags（HF 常用 tag 子集）。"""
    tags: Set[str] = set()
    mod_set = set(m.lower() for m in (modalities or []))
    if "text" in mod_set or any("text-" in t for t in (task_categories or [])):
        tags.add("nlp")
    if "image" in mod_set or "video" in mod_set or any("image-" in t or "video-" in t for t in (task_categories or [])):
        tags.add("computer-vision")
    if "audio" in mod_set or any("audio" in t or "speech" in t for t in (task_categories or [])):
        tags.add("speech")
    if "tabular" in mod_set:
        tags.add("tabular")
    for tc in (task_categories or [])[:5]:
        if tc and tc not in tags:
            tags.add(tc)
    return list(tags)


def default_pretty_name(namespace: str, repo: str) -> str:
    """无 dataset card 时占位：namespace/repo。"""
    return f"{namespace}/{repo}".strip("/") or repo or "dataset"


def merge_auto_parsed_metadata(
    existing: Dict[str, Any],
    all_configs: List[Dict[str, Any]],
    num_rows: int,
    size_bytes: Optional[int] = None,
    namespace: str = "",
    repo: str = "",
    language_override: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    在现有 metadata 上合并自解析结果：仅当某 key 不存在或值为空时写入自动推断值。
    - size_categories, modalities, libraries, task_categories, task_l1~l4, tags, pretty_name 由自解析填充；
    - num_rows 由调用方已写入，此处不覆盖；
    - language 可由调用方传入 language_override（如从 S3 抽样检测结果），否则不填。
    """
    out = dict(existing)

    def _set_if_empty(key: str, value: Any) -> None:
        if value is None:
            return
        if key not in out or out[key] is None or (isinstance(out[key], list) and len(out[key]) == 0):
            out[key] = value

    modalities = infer_modality(all_configs)
    _set_if_empty("modalities", modalities if modalities else None)

    _set_if_empty("size_categories", infer_size_categories(num_rows, size_bytes))

    _set_if_empty("libraries", get_libraries_default())

    description = (existing.get("description") or existing.get("summary") or "").strip() or None
    task_categories = infer_task_categories(modalities, all_configs, description)
    _set_if_empty("task_categories", task_categories if task_categories else None)

    if task_categories:
        hierarchy = task_categories_to_hierarchy(task_categories)
        for k, v in hierarchy.items():
            _set_if_empty(k, v if v else None)

    _set_if_empty("tags", infer_tags(task_categories, modalities, description) or None)

    _set_if_empty("pretty_name", default_pretty_name(namespace, repo))

    _set_if_empty("language", language_override if language_override else None)

    return out
