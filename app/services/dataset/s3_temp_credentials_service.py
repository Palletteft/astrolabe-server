"""为数据集 SDK 签发 USS 临时凭据（非 AWS STS）。

实现与 USS 文档「Generate Temporary Credentials」一致：AES-256-CBC + ``tk`` 前缀临时 AK。
权限通过 USS permission 位区分读/写；文档不支持在凭据内绑定 S3 对象前缀，与历史上
STS SessionPolicy 的按 ``namespace/repo/`` 前缀限制不同，隔离需结合桶策略与业务侧控制。
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, Literal, Optional

from app.infra.s3.client import (
    S3_ACCESS_KEY,
    S3_BUCKET_NAME,
    S3_CLIENT_SESSION_DURATION,
    S3_DATASETS_BUCKET_PREFIX,
    S3_REGION,
    S3_SECRET_KEY,
)
from app.infra.s3.uss_temp_credentials import (
    PERMISSION_READ_ONLY,
    PERMISSION_READ_WRITE,
    generate_uss_temporary_ak_sk,
)

logger = logging.getLogger(__name__)

Purpose = Literal["read", "write"]

_SAFE_SEGMENT = re.compile(r"^[a-zA-Z0-9._-]+$")


def _validate_segment(name: str, value: str) -> str:
    value = value.strip()
    if not value or not _SAFE_SEGMENT.match(value):
        raise ValueError(f"invalid {name}")
    return value


def issue_temporary_s3_credentials(
    *,
    purpose: Purpose,
    namespace: str,
    repo: str,
    branch: Optional[str],
) -> Dict[str, Any]:
    """
    按 USS 规则签发临时 AK/SK。read 使用 ReadOnly(4)；write 使用 ReadWriteOnly(6)，且须传 branch
    （参数仍用于 API 校验与审计语义，permission 位本身不按前缀缩小范围）。
    """
    _validate_segment("namespace", namespace)
    _validate_segment("repo", repo)

    if purpose == "write":
        if not branch or not str(branch).strip():
            raise ValueError("branch is required for write credentials")
        _validate_segment("branch", branch)
        permission = PERMISSION_READ_WRITE
    else:
        permission = PERMISSION_READ_ONLY

    ttl = max(900, min(S3_CLIENT_SESSION_DURATION, 43200))
    try:
        tmp_ak, tmp_sk, expire_at = generate_uss_temporary_ak_sk(
            app_id=S3_ACCESS_KEY,
            app_secret=S3_SECRET_KEY,
            ttl_seconds=ttl,
            permission=permission,
            version="1",
        )
    except Exception as e:
        logger.exception("USS temporary credential generation failed: %s", e)
        raise RuntimeError(f"USS temporary credential error: {e}") from e

    expiration = datetime.fromtimestamp(expire_at, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )

    return {
        "endpoint_url": S3_DATASETS_BUCKET_PREFIX,
        "bucket": S3_BUCKET_NAME,
        "region": S3_REGION,
        "access_key_id": tmp_ak,
        "secret_access_key": tmp_sk,
        "session_token": "",
        "expiration": expiration,
    }
