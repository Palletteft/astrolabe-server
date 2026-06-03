"""Unit tests for GET sync-status (获取同步状态) endpoint.

测试从 list_by_repo_version 结果构建 AisSyncStatusItem 列表/单条的逻辑；
与路由 handler 行为一致，不依赖完整 HTTP 与鉴权。
"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.schemas.dataset import AisSyncStatusItem


def _format_dt(dt):
    if dt is None:
        return None
    if hasattr(dt, "isoformat"):
        return dt.isoformat()
    return str(dt)


def _build_sync_status_items(rows, project_id=None):
    """与 get_version_sync_status 中构建 items 的逻辑一致（不再包含 AIS URL，URL 见数据集详情接口）。"""
    items = [
        AisSyncStatusItem(
            ais_project_id=rm.ais_project_id,
            ais_sync_status=m.ais_sync_status or "pending",
            ais_sync_progress=m.ais_sync_progress,
            ais_sync_error_message=m.ais_sync_error_message,
            ais_commit_id=m.ais_commit_id or None,
            updated_at=_format_dt(m.updated_at),
        )
        for m, rm in rows
    ]
    if project_id is not None:
        if not items:
            return AisSyncStatusItem(
                ais_project_id=project_id,
                ais_sync_status="pending",
                ais_sync_progress=None,
                ais_sync_error_message=None,
                ais_commit_id=None,
                updated_at=None,
            )
        return items[0]
    return items


def test_build_sync_status_items_returns_list_when_no_project_id():
    """不传 project_id 时返回列表。"""
    mapping = MagicMock(
        ais_sync_status="success",
        ais_sync_progress=100,
        ais_sync_error_message=None,
        ais_commit_id="cid123",
        ais_dataset_id=5886,
        updated_at=None,
    )
    repo_mapping = MagicMock(ais_project_id=123)
    rows = [(mapping, repo_mapping)]
    result = _build_sync_status_items(rows, project_id=None)
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0].ais_project_id == 123
    assert result[0].ais_sync_status == "success"
    assert result[0].ais_sync_progress == 100
    assert result[0].ais_commit_id == "cid123"


def test_build_sync_status_items_returns_single_when_project_id_given():
    """传 project_id 时返回单条。"""
    mapping = MagicMock(
        ais_sync_status="running",
        ais_sync_progress=50,
        ais_sync_error_message=None,
        ais_commit_id="abc",
        ais_dataset_id=100,
        updated_at=None,
    )
    repo_mapping = MagicMock(ais_project_id=100290)
    rows = [(mapping, repo_mapping)]
    result = _build_sync_status_items(rows, project_id=100290)
    assert isinstance(result, AisSyncStatusItem)
    assert result.ais_project_id == 100290
    assert result.ais_sync_status == "running"
    assert result.ais_sync_progress == 50


def test_build_sync_status_items_returns_empty_item_when_project_id_given_but_empty_rows():
    """传 project_id 但 rows 为空时返回占位单条（不报错）。"""
    result = _build_sync_status_items([], project_id=123)
    assert isinstance(result, AisSyncStatusItem)
    assert result.ais_project_id == 123
    assert result.ais_sync_status == "pending"
    assert result.ais_commit_id is None


def test_build_sync_status_items_multiple_projects():
    """多 project 时返回多条。"""
    rows = [
        (MagicMock(ais_sync_status="success", ais_sync_progress=100, ais_sync_error_message=None, ais_commit_id="c1", ais_dataset_id=5886, updated_at=None), MagicMock(ais_project_id=123)),
        (MagicMock(ais_sync_status="pending", ais_sync_progress=None, ais_sync_error_message=None, ais_commit_id=None, ais_dataset_id=0, updated_at=None), MagicMock(ais_project_id=100290)),
    ]
    result = _build_sync_status_items(rows, project_id=None)
    assert len(result) == 2
    assert result[0].ais_project_id == 123
    assert result[0].ais_sync_status == "success"
    assert result[0].ais_commit_id == "c1"
    assert result[1].ais_project_id == 100290
    assert result[1].ais_sync_status == "pending"
    assert result[1].ais_commit_id is None
