"""GET /api/v1/datatoolchain/auth-token（与 datasets delivery_meta_media 对齐）。"""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _load_module():
    path = _ROOT / "app" / "routers" / "api" / "datatoolchain_auth.py"
    spec = importlib.util.spec_from_file_location(
        "app.routers.api.datatoolchain_auth_isolated",
        path,
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_datatoolchain_auth_token_ok(monkeypatch):
    mod = _load_module()
    monkeypatch.setattr(mod, "settings", MagicMock(datatoolchain_auth_token="tok-abc"))
    out = mod.get_datatoolchain_auth_token()
    assert out.auth_token == "tok-abc"


def test_datatoolchain_auth_token_503_when_empty(monkeypatch):
    mod = _load_module()
    monkeypatch.setattr(mod, "settings", MagicMock(datatoolchain_auth_token=""))
    with pytest.raises(HTTPException) as ei:
        mod.get_datatoolchain_auth_token()
    assert ei.value.status_code == 503
