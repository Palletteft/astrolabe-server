"""
根据 config 的 features 结构自动推断对话/指令数据的 schema 格式和场景。
用于 complete_upload 时写入版本表 schema_format 和 scene，无需用户传入。

支持的 schema_format：openai, claude, gemini, sharegpt, alpaca, preference, llava。
支持的 scene：SFT, CPT, RLHF, Evaluation。
"""
from typing import Any, Dict, Optional, Tuple


def _inner_feature_keys(features: Dict[str, Any], top_key: str) -> Optional[Dict[str, Any]]:
    """取 features[top_key] 的内层 feature 描述（HF Sequence 常为 .feature 或直接为 dict）。"""
    col = features.get(top_key)
    if not isinstance(col, dict):
        return None
    inner = col.get("feature") if isinstance(col.get("feature"), dict) else col
    return inner if isinstance(inner, dict) else None


def _features_has(features: Any, *keys: str) -> bool:
    if not isinstance(features, dict):
        return False
    return any(k in features for k in keys)


def _messages_has_parts(features: Dict[str, Any]) -> bool:
    """messages 项是否为 Gemini 风格（parts 而非 content）。"""
    inner = _inner_feature_keys(features, "messages")
    return inner is not None and "parts" in inner


def _features_has_contents(features: Any) -> bool:
    if not isinstance(features, dict):
        return False
    return "contents" in features


def _contents_has_parts(features: Dict[str, Any]) -> bool:
    inner = _inner_feature_keys(features, "contents")
    return inner is not None and "parts" in inner


def _features_has_conversations(features: Any) -> bool:
    return _features_has(features, "conversations", "conversation")


def _features_has_image(features: Any) -> bool:
    """多模态：image 或 images 列。"""
    return _features_has(features, "image", "images")


def infer_schema_format(config: Optional[Dict[str, Any]]) -> Optional[str]:
    """
    根据单个 config 的 features 推断 schema 格式。
    config 形如: {"name": "...", "features": {...}, "splits": [...]}

    规则（按优先级）:
    - chosen + rejected -> preference
    - (image|images) + (conversations|conversation|messages) -> llava
    - conversations/conversation (含或不含 system) -> sharegpt
    - contents 且项含 parts -> gemini
    - messages 且项含 parts -> gemini
    - messages + system -> claude
    - messages -> openai
    - instruction + output -> alpaca
    - 否则返回 None
    """
    if not config or not isinstance(config, dict):
        return None
    features = config.get("features")
    if not features or not isinstance(features, dict):
        return None

    # 1. preference: RLHF 偏好数据
    if "chosen" in features and "rejected" in features:
        return "preference"

    # 2. llava: 多模态图文对话（image + conversations/messages）
    if _features_has_image(features) and (
        _features_has(features, "conversations", "conversation") or "messages" in features
    ):
        return "llava"

    # 3. sharegpt: 多轮对话 (conversations/conversation)，无论有无 system 字段
    if _features_has_conversations(features):
        return "sharegpt"

    # 4. gemini: contents 或 messages 项含 parts
    if _features_has_contents(features) and _contents_has_parts(features):
        return "gemini"
    if "messages" in features and _messages_has_parts(features):
        return "gemini"

    # 5. claude: messages + system
    if "messages" in features and "system" in features:
        return "claude"

    # 6. openai: messages (role/content)
    if "messages" in features:
        return "openai"

    # 7. alpaca: 单轮指令 instruction + output
    if "instruction" in features and "output" in features:
        return "alpaca"

    # 8. text: 纯文本预训练数据（text 为主要内容字段）
    meta_keys = {"text", "id", "dataset", "text_hash", "source", "meta", "metadata",
                 "url", "timestamp", "language", "lang", "grass_date", "input_ids"}
    content_keys = set(features.keys()) - meta_keys
    if "text" in features and len(content_keys) == 0:
        return "text"

    return None


def infer_scene(config: Optional[Dict[str, Any]]) -> Optional[str]:
    """
    根据 config 的 features 推断数据集的使用场景。

    规则：
    - 只有 text 字段（或 text 为主要字段） -> CPT
    - chosen + rejected -> RLHF
    - conversations/messages/instruction 等对话/指令字段 -> SFT
    - prompt + answer/label 等评测字段 -> Evaluation
    - 否则返回 None
    """
    if not config or not isinstance(config, dict):
        return None
    features = config.get("features")
    if not features or not isinstance(features, dict):
        return None

    keys = set(features.keys())

    # CPT: text 是唯一的内容字段（可能伴随 meta 字段如 dataset, text_hash, id 等）
    # 排除含其他内容字段的情况，也排除 text 只是碎片字段之一的情况
    content_keys = keys.intersection({
        "messages", "conversations", "conversation", "instruction", "output",
        "chosen", "rejected", "image", "images", "contents",
        "prompt", "question", "answer", "input", "response",
        "label", "labels", "target", "completion",
    })
    meta_keys = {"text", "id", "dataset", "text_hash", "source", "meta", "metadata",
                 "url", "timestamp", "language", "lang", "grass_date", "input_ids"}
    non_meta_keys = keys - meta_keys
    if "text" in keys and not content_keys and len(non_meta_keys) == 0:
        return "CPT"

    # RLHF: 偏好数据
    if "chosen" in keys and "rejected" in keys:
        return "RLHF"

    # SFT: 对话/指令数据
    if keys.intersection({"messages", "conversations", "conversation", "instruction"}):
        return "SFT"

    return None


def infer_schema_and_scene(config: Optional[Dict[str, Any]]) -> Tuple[Optional[str], Optional[str]]:
    """同时推断 schema_format 和 scene。"""
    return infer_schema_format(config), infer_scene(config)
