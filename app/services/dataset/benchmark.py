"""评测集（benchmark）判定：与列表页 is_benchmark 一致。"""
from typing import Any, Dict, Optional

# 算法角色（algorithm）仅对带此类 HF 风格标签的数据集限制预览行数与下载；可扩展更多 benchmark:* 标签
ALGORITHM_RESTRICT_BENCHMARK_TAGS = frozenset({"benchmark:compass"})


def is_benchmark_metadata(metadata: Optional[Dict[str, Any]]) -> bool:
    """metadata.benchmark 存在且非空字符串、非空数组时视为评测集。"""
    if not metadata or not isinstance(metadata, dict):
        return False
    b = metadata.get("benchmark")
    if b is None:
        return False
    if isinstance(b, str):
        return bool(b.strip())
    if isinstance(b, list):
        return len(b) > 0
    return True


def is_algorithm_role_restricted_benchmark(metadata: Optional[Dict[str, Any]]) -> bool:
    """
    算法角色是否应对该数据集限制预览（≤10 行）与禁止下载。
    规则：metadata 中 HF 标签含 benchmark:compass（或同类，见 ALGORITHM_RESTRICT_BENCHMARK_TAGS），
    或 metadata.benchmark 数组/字符串显式包含 compass / benchmark:compass。
    """
    if not metadata or not isinstance(metadata, dict):
        return False
    for key in ("tags", "hf_tags"):
        raw = metadata.get(key)
        if isinstance(raw, list):
            tag_set = {str(x).strip() for x in raw if x is not None}
            if tag_set & ALGORITHM_RESTRICT_BENCHMARK_TAGS:
                return True
        elif isinstance(raw, str) and raw.strip():
            if any(t in raw for t in ALGORITHM_RESTRICT_BENCHMARK_TAGS):
                return True
    b = metadata.get("benchmark")
    if isinstance(b, list):
        for x in b:
            s = str(x).strip().lower()
            if s in ("compass", "benchmark:compass"):
                return True
    elif isinstance(b, str):
        s = b.strip().lower()
        if s in ("compass", "benchmark:compass"):
            return True
    return False
