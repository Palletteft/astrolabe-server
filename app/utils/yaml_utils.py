"""YAML 解析相关工具"""
from typing import Dict, Optional

import yaml


def extract_front_matter(text: str) -> Optional[str]:
    """从文本顶部提取 YAML front matter（--- ... ---）"""
    lines = text.splitlines()
    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if idx >= len(lines) or lines[idx].strip() != "---":
        return None
    end = idx + 1
    while end < len(lines) and lines[end].strip() != "---":
        end += 1
    if end >= len(lines):
        return None
    content = "\n".join(lines[idx + 1 : end]).strip()
    return content or None


def parse_simple_yaml(text: str) -> Dict[str, object]:
    """简易解析器：支持 key: value 与列表，作为降级方案"""
    data: Dict[str, object] = {}
    current_key: Optional[str] = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- "):
            if current_key is None:
                continue
            item = line[2:].strip()
            existing = data.get(current_key)
            if not isinstance(existing, list):
                existing = [] if existing is None else [existing]
            existing.append(item)
            data[current_key] = existing
            continue
        if ":" in line:
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            current_key = key
            if value == "":
                data[key] = []
            elif value.startswith("[") and value.endswith("]"):
                items = [
                    item.strip()
                    for item in value[1:-1].split(",")
                    if item.strip()
                ]
                data[key] = items
            else:
                data[key] = value
    return data


def parse_dataset_card_yaml(text: str) -> Optional[Dict[str, object]]:
    """解析 dataset_card YAML 内容"""
    try:
        parsed = yaml.safe_load(text)
        if isinstance(parsed, dict):
            return parsed
        return None
    except Exception:
        return parse_simple_yaml(text)
