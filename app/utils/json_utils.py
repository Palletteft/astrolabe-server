from typing import Any, Dict, List
import json


def parse_json_field(value: Any) -> Any:
    """解析 JSON 字段：如果是字符串则解析为字典/列表，否则直接返回"""
    if value is None:
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, (dict, list)):
                return parsed
            # JSON 列里常见「JSON 字符串里再套一层 JSON 文本」；继续解包直到 dict/list 或无法解析
            if isinstance(parsed, str):
                return parse_json_field(parsed)
            return value
        except (json.JSONDecodeError, TypeError):
            return value
    # 如果已经是 dict 或 list，直接返回
    if isinstance(value, (dict, list)):
        return value
    return value


def get_configs_list_from_all_configs(all_configs: Any) -> List[Dict[str, Any]]:
    """从 all_configs 解析出 config 数组。

    兼容：JSON 字符串、``{"configs": [...]}``、单 config 对象 ``{"name", "splits", ...}``。
    """
    if all_configs is None:
        return []
    raw = parse_json_field(all_configs)
    if raw is None:
        return []
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, dict):
        nested = raw.get("configs")
        if isinstance(nested, list):
            return [x for x in nested if isinstance(x, dict)]
        if raw.get("name") is not None and isinstance(raw.get("splits"), list):
            return [raw]
    return []
