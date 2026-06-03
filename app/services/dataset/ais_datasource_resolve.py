"""
根据 datasource_path 在 AIS 项目 Data Access 列表中解析 dsid（最长前缀匹配）。
"""
from __future__ import annotations

from typing import Any, Dict, List


def path_under_data_access_prefix(dataset_path: str, access_path: str) -> bool:
    """
    判断 dataset_path 是否落在 access_path 根下（或与之相等）。
    两侧先做 strip、去尾部 `/`，再按「相等或子路径」规则匹配。
    """
    c = (dataset_path or "").strip().rstrip("/")
    p = (access_path or "").strip().rstrip("/")
    if not c or not p:
        return False
    return c == p or c.startswith(p + "/")


def select_dsid_by_longest_prefix(datasource_path: str, entries: List[Dict[str, Any]]) -> int:
    """
    在 AIS GET /datasource 返回的 ``data.data`` 列表中，按与 ``datasource_path`` 的**最长前缀**选出 ``dsid``。

    无匹配时抛出 ValueError（中文说明，提示用户先在 AIS 创建 Data Access）。
    """
    d = (datasource_path or "").strip()
    if not d:
        raise ValueError("datasource_path is required")

    best: tuple[int, int] = (-1, -1)  # (prefix_len, dsid) 用于同长度时稳定择优

    for item in entries:
        if not isinstance(item, dict):
            continue
        apath = (item.get("path") or "").strip()
        if not apath:
            continue
        try:
            dsid = int(item["dsid"])
        except (KeyError, TypeError, ValueError):
            continue
        if dsid < 1:
            continue
        if not path_under_data_access_prefix(d, apath):
            continue
        plen = len(apath.rstrip("/"))
        cand = (plen, dsid)
        if cand > best:
            best = cand

    if best[0] < 0:
        raise ValueError(
            f"无法在 AIS 数据源列表中为路径「{d}」找到匹配的 Data Access（最长前缀匹配）。"
            "请先在 AIS 侧创建能覆盖该路径的 Data Access。"
        )
    return best[1]
