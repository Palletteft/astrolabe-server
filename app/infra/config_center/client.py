"""
配置中心客户端：获取 compass_datasets_white_list（白名单 + 角色合一配置）。
"""
import json
import logging
import os
from typing import List, Tuple

from app.infra.config import settings

logger = logging.getLogger(__name__)

CONFIG_KEY_WHITELIST = "compass_datasets_white_list"
_env_namespace = None
_ns = None
_dispose = None
_initialized = False


def _init_namespace() -> bool:
    """懒加载：订阅配置中心命名空间。成功返回 True，失败返回 False（将使用环境变量兜底）。"""
    global _ns, _dispose, _initialized
    if _initialized:
        return _ns is not None
    _initialized = True
    try:
        from sccclient import Client as SCCClient
        from sccclient import NamespaceIdentity
        from sccclient.namespace import NamespaceSecret
    except ImportError:
        logger.warning("sccclient not installed, whitelist will use COMPASS_DATASETS_WHITE_LIST env only")
        return False
    try:
        client = SCCClient()
        env = os.getenv("env", "").strip().lower() or os.getenv("environment", "").strip().lower() or "test"
        name = f"{settings.config_center_module}_{env}_default"
        raw_secret = (
            settings.config_center_namespace_secret_live.strip()
            if env == "live"
            else settings.config_center_namespace_secret.strip()
        ) or None
        secret = NamespaceSecret(secret=raw_secret) if raw_secret else None
        _ns, _dispose = client.subscribe(
            NamespaceIdentity(settings.config_center_project, name),
            secret=secret,
        )
        logger.info("Config center subscribed: project=%s name=%s", settings.config_center_project, name)
        return True
    except Exception as e:
        logger.warning("Config center subscribe failed: %s, whitelist will use env fallback", e)
        return False


def _parse_access_list(raw: str | list | None) -> Tuple[List[str], List[str]]:
    """
    解析白名单配置，返回 (白名单邮箱列表, 算法角色邮箱列表)。
    格式： [{"email": "a@x.com", "role": "full"}, {"email": "b@x.com", "role": "algorithm"}]，
    role 缺省为 "full"。
    """
    whitelist: List[str] = []
    eval_emails: List[str] = []
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return whitelist, eval_emails
    arr: list
    if isinstance(raw, list):
        arr = raw
    else:
        try:
            arr = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            logger.warning("Invalid whitelist format (expected JSON array of {email, role}), using empty list")
            return whitelist, eval_emails
    if not isinstance(arr, list):
        return whitelist, eval_emails
    for item in arr:
        if not isinstance(item, dict):
            continue
        email = (item.get("email") or "").strip()
        if not email:
            continue
        role = (item.get("role") or "full").strip().lower()
        whitelist.append(email)
        if role == "algorithm":
            eval_emails.append(email.lower())
    return whitelist, eval_emails


def get_datasets_whitelist_source() -> str:
    """返回当前白名单来源，仅用于测试/可观测：'scc' 配置中心 或 'env' 环境变量。"""
    if _init_namespace() and _ns is not None:
        return "scc"
    return "env"


def get_datasets_whitelist() -> List[str]:
    """
    获取 Token 管理白名单邮箱列表（可创建/管理 API Token）。
    与 get_datasets_eval_emails 共用配置项 compass_datasets_white_list，开白时一并配置角色。
    """
    raw: str | list | None = None
    if _init_namespace() and _ns is not None:
        try:
            raw = _ns.get(CONFIG_KEY_WHITELIST)
        except Exception as e:
            logger.warning("Config center get %s failed: %s", CONFIG_KEY_WHITELIST, e)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = os.getenv("COMPASS_DATASETS_WHITE_LIST", "[]")
    whitelist, _ = _parse_access_list(raw)
    return whitelist


def get_datasets_eval_emails() -> List[str]:
    """
    获取算法角色邮箱列表（对评测集：预览≤10 行、get_dataset_config_info 不返回文件列表、禁止 S3 下载）。
    与 get_datasets_whitelist 共用配置项 compass_datasets_white_list，在开白时通过 role 指定。
    """
    raw: str | list | None = None
    if _init_namespace() and _ns is not None:
        try:
            raw = _ns.get(CONFIG_KEY_WHITELIST)
        except Exception as e:
            logger.warning("Config center get %s failed: %s", CONFIG_KEY_WHITELIST, e)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = os.getenv("COMPASS_DATASETS_WHITE_LIST", "[]")
    _, eval_emails = _parse_access_list(raw)
    return eval_emails
