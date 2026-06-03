"""
数据集列表筛选项的语义映射：将前端传入的展示名展开为 metadata 中可能出现的多种取值，
便于与各数据集的 metadata 做匹配（单一事实来源，放后端维护）。
"""

from typing import List, Optional

# 语言：展示名 -> metadata 中可能出现的取值
LANGUAGE_DISPLAY_TO_VARIANTS: dict = {
    "Chinese": ["zh", "zh-CN", "zh-TW", "Chinese", "chinese", "zh-Hans", "zh-Hant"],
    "English": ["en", "en-US", "en-GB", "English", "english"],
    "Indonesian": ["id", "Indonesian", "indonesian"],
    "Thai": ["th", "Thai", "thai"],
    "Vietnamese": ["vi", "Vietnamese", "vietnamese"],
    "Standard Malay": ["ms", "Standard Malay", "Malay", "malay"],
    "Tagalog": ["tl", "fil", "Tagalog", "tagalog"],
    "Portuguese": ["pt", "pt-BR", "pt-PT", "Portuguese", "portuguese"],
    "unknown": ["unknown", "Unknown", ""],
}

# Modalities：展示名 -> metadata 中可能出现的取值
MODALITIES_DISPLAY_TO_VARIANTS: dict = {
    "Text": ["text", "Text", "TEXT"],
    "Video": ["video", "Video", "VIDEO"],
    "Image": ["image", "Image", "IMAGE", "images"],
    "Audio": ["audio", "Audio", "AUDIO"],
    "Multimodal": ["multimodal", "Multimodal", "MULTIMODAL", "multi-modal", "multi_modal"],
}


def _task_display_to_variants(display: str) -> List[str]:
    """从 Task 展示名派生 metadata 可能出现的取值（大小写、下划线、连字符等）。"""
    s = display.strip()
    if not s:
        return []
    lower = s.lower()
    snake = s.replace(" ", "_")
    snake_lower = lower.replace(" ", "_")
    hyphen = s.replace(" ", "-")
    hyphen_lower = lower.replace(" ", "-")
    return list({s, lower, snake, snake_lower, hyphen, hyphen_lower})


def _expand_by_map(csv_string: Optional[str], mapping: dict) -> List[str]:
    """将逗号分隔的展示名按 mapping 展开为取值列表（去重）。"""
    if not csv_string or not csv_string.strip():
        return []
    seen = set()
    for name in (x.strip() for x in csv_string.split(",") if x.strip()):
        if name in mapping:
            for v in mapping[name]:
                if v is not None and str(v).strip() != "":
                    seen.add(str(v).strip())
                elif v == "":
                    seen.add("")
        else:
            seen.add(name)
    return list(seen)


def expand_language_filter(languages_csv: Optional[str]) -> List[str]:
    """将 languages 参数（逗号分隔的展示名）展开为用于匹配 metadata.language 的取值列表（并集用）。"""
    return _expand_by_map(languages_csv, LANGUAGE_DISPLAY_TO_VARIANTS)


def expand_language_filter_groups(languages_csv: Optional[str]) -> List[List[str]]:
    """将 languages 参数按展示名拆成多组，每组为一种语言的取值列表。用于多语言取交集：数据集须同时包含每种选中语言。"""
    if not languages_csv or not languages_csv.strip():
        return []
    groups: List[List[str]] = []
    for name in (x.strip() for x in languages_csv.split(",") if x.strip()):
        if name in LANGUAGE_DISPLAY_TO_VARIANTS:
            variants = [
                str(v).strip()
                for v in LANGUAGE_DISPLAY_TO_VARIANTS[name]
                if v is not None and str(v).strip()
            ]
            if variants:
                groups.append(variants)
        else:
            groups.append([name])
    return groups


def expand_modalities_filter(modalities_csv: Optional[str]) -> List[str]:
    """将 modalities 参数（逗号分隔的展示名）展开为用于匹配 metadata.modalities 的取值列表。"""
    return _expand_by_map(modalities_csv, MODALITIES_DISPLAY_TO_VARIANTS)


def expand_task_filter(task_categories_csv: Optional[str]) -> List[str]:
    """将 task_categories 参数（逗号分隔的展示名）展开为用于匹配 metadata.task_categories 的取值列表。"""
    if not task_categories_csv or not task_categories_csv.strip():
        return []
    seen = set()
    for name in (x.strip() for x in task_categories_csv.split(",") if x.strip()):
        for v in _task_display_to_variants(name):
            seen.add(v)
    return list(seen)
