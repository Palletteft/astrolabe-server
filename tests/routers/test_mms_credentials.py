"""MMS /api/v1/mms/credentials：直接加载路由模块，避免经 ``app.routers.api`` 全量导入（依赖 tiktoken 等）。"""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _load_mms_credentials_module():
    path = _ROOT / "app" / "routers" / "api" / "mms_credentials.py"
    spec = importlib.util.spec_from_file_location(
        "app.routers.api.mms_credentials_isolated",
        path,
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_mms_credentials_ok(monkeypatch):
    mod = _load_mms_credentials_module()
    monkeypatch.setattr(
        mod,
        "settings",
        MagicMock(
            mms_api_secret="sec-test",
            mms_getvideoinfo_url="http://inner.example/common/api/v1/media/getvideoinfo",
        ),
    )
    out = mod.get_mms_credentials()
    assert out.api_secret == "sec-test"
    assert "getvideoinfo" in out.getvideoinfo_url


def test_mms_credentials_503_when_secret_missing(monkeypatch):
    mod = _load_mms_credentials_module()
    monkeypatch.setattr(
        mod,
        "settings",
        MagicMock(mms_api_secret="", mms_getvideoinfo_url="http://inner.example/v"),
    )
    with pytest.raises(HTTPException) as ei:
        mod.get_mms_credentials()
    assert ei.value.status_code == 503


def test_mms_credentials_503_when_url_missing(monkeypatch):
    mod = _load_mms_credentials_module()
    monkeypatch.setattr(
        mod,
        "settings",
        MagicMock(mms_api_secret="x", mms_getvideoinfo_url=""),
    )
    with pytest.raises(HTTPException) as ei:
        mod.get_mms_credentials()
    assert ei.value.status_code == 503
