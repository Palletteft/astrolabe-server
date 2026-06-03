"""数据质量评估 - Batch JSONL 构建服务"""
import base64
import json
import logging
import re
from typing import Any, Dict, List, Mapping, Optional

from app.infra.db.models.dq_prompt_version import DqPromptVersion

logger = logging.getLogger(__name__)


def resolve_image_base64(
    row: Dict[str, Any],
    image_field: str,
    delivery_meta: Optional[Mapping[str, Any]],
) -> Optional[str]:
    """从数据行中解析图片并返回 base64 编码字符串。

    支持三种图片来源：
    - bytes: HF Image 内嵌二进制，直接编码
    - dict {"bytes": ..., "path": ...}: HF Image struct，优先用 bytes，否则按 path 走 DTC
    - str: 路径引用，用 delivery_meta + DataToolChain 拉取
    """
    raw = row.get(image_field)
    if raw is None:
        return None

    image_bytes: Optional[bytes] = None

    if isinstance(raw, bytes):
        image_bytes = raw
    elif isinstance(raw, (list, tuple)):
        # List of image paths — take the first one
        first = raw[0] if raw else None
        if isinstance(first, bytes) and first:
            image_bytes = first
        elif isinstance(first, str) and first.strip():
            image_bytes = _fetch_image_from_dtc(first.strip(), row, delivery_meta)
    elif isinstance(raw, dict):
        # HF Image struct: {"bytes": b"...", "path": "..."}
        b = raw.get("bytes")
        if isinstance(b, bytes) and b:
            image_bytes = b
        else:
            path = raw.get("path")
            if isinstance(path, str) and path:
                image_bytes = _fetch_image_from_dtc(path, row, delivery_meta)
    elif isinstance(raw, str) and raw.strip():
        image_bytes = _fetch_image_from_dtc(raw.strip(), row, delivery_meta)

    if not image_bytes:
        return None

    return base64.b64encode(image_bytes).decode("ascii")


def _fetch_image_from_dtc(
    item_key: str,
    row: Dict[str, Any],
    delivery_meta: Optional[Mapping[str, Any]],
) -> Optional[bytes]:
    """通过 DataToolChain 按 delivery_meta 拉取图片字节。"""
    if not delivery_meta:
        logger.debug("resolve_image: no delivery_meta, skip DTC fetch for key=%s", item_key[:80])
        return None

    from app.services.dataset.encode_metrics_media_decode import (
        delivery_meta_is_text_text_schema,
        load_media_bytes_from_delivery_meta,
        overlay_delivery_meta_from_row,
    )

    dm = overlay_delivery_meta_from_row(delivery_meta, row)
    if delivery_meta_is_text_text_schema(dm):
        return None

    try:
        return load_media_bytes_from_delivery_meta(item_key, dm, media="image")
    except Exception as e:
        logger.warning("resolve_image: DTC fetch failed key=%s err=%s", item_key[:80], e)
        return None

# Regex to match "array_field[role_value]" syntax
_ARRAY_ROLE_RE = re.compile(r'^(\w+)\[(\w+)\]$')


def extract_field(record: dict, mapping: str) -> str:
    """Extract a value from a data record using field mapping syntax.

    Supported syntax:
        "field"           — direct field access
        "field1+field2"   — concatenate fields (newline-separated, skip empty)
        "array[role]"     — from conversation array, get first item matching role
                            Supports both {from: role, value: text} (ShareGPT)
                            and {role: role, content: text} (OpenAI) formats
    """
    if not mapping:
        return ""

    # Concatenation: "instruction+input"
    if "+" in mapping:
        parts = []
        for field_name in mapping.split("+"):
            val = record.get(field_name.strip(), "")
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
            elif isinstance(val, list):
                joined = "\n".join(str(v) for v in val if v is not None)
                if joined.strip():
                    parts.append(joined.strip())
        return "\n".join(parts)

    # Array role extraction: "conversations[human]"
    m = _ARRAY_ROLE_RE.match(mapping)
    if m:
        array_field, role = m.group(1), m.group(2)
        arr = record.get(array_field, [])
        if isinstance(arr, str):
            try:
                arr = json.loads(arr)
            except (json.JSONDecodeError, ValueError):
                return ""
        if not isinstance(arr, list):
            return ""
        for item in arr:
            if not isinstance(item, dict):
                continue
            # ShareGPT format: {from: "human", value: "..."}
            item_role = item.get("from") or item.get("role") or ""
            if item_role == role:
                text = item.get("value") or item.get("content") or ""
                if isinstance(text, str):
                    # Remove <image> tags
                    return text.replace("<image>\n", "").replace("<image>", "").strip()
                return str(text)
        return ""

    # Simple field: "output"
    val = record.get(mapping, "")
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        return json.dumps(val, ensure_ascii=False)
    return str(val) if val is not None else ""


def build_batch_request(
    custom_id: str,
    model: str,
    system_prompt: str,
    user_prompt_template: str,
    tools: list,
    instruction: str,
    response: str,
    image_base64: Optional[str] = None,
    image_media_type: str = "image/jpeg",
) -> dict:
    """Build a single Batch API request line."""
    # Render user prompt from template
    user_text = user_prompt_template.replace("{instruction}", instruction).replace("{response}", response)

    user_content: List[dict] = []
    if image_base64:
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{image_media_type};base64,{image_base64}"},
        })
    user_content.append({"type": "text", "text": user_text})

    # Extract tool_choice name from first tool (handles both wrapped and flat formats)
    tool_name = "evaluate_sample"
    if tools and isinstance(tools[0], dict):
        tool_name = (
            tools[0].get("function", {}).get("name")  # {"type":"function","function":{"name":"..."}}
            or tools[0].get("name")                     # {"name":"...","parameters":{...}}
            or tool_name
        )

    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": tool_name}},
        },
    }


def build_batch_jsonl(
    samples: List[Dict[str, Any]],
    model: str,
    prompt: DqPromptVersion,
) -> str:
    """Build the complete Batch API input JSONL content."""
    system_prompt = prompt.system_prompt
    user_prompt_template = prompt.user_prompt
    tools = prompt.tools if isinstance(prompt.tools, list) else json.loads(prompt.tools or "[]")

    lines = []
    for sample in samples:
        request = build_batch_request(
            custom_id=sample["custom_id"],
            model=model,
            system_prompt=system_prompt,
            user_prompt_template=user_prompt_template,
            tools=tools,
            instruction=sample.get("instruction", ""),
            response=sample.get("response", ""),
            image_base64=sample.get("image_base64"),
            image_media_type=sample.get("image_media_type", "image/jpeg"),
        )
        lines.append(json.dumps(request, ensure_ascii=False))

    return "\n".join(lines)
