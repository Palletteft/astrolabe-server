"""HTTP 客户端地址解析（上传完成写入版本表等）。"""

from __future__ import annotations

import re
from typing import Optional

from starlette.requests import Request

# SDK / 浏览器在本地回环连接时可上报本机局域网 IP，避免版本表仅记录 127.0.0.1
COMPASS_CLIENT_ADDRESS_HEADER = "X-Compass-Client-Address"

_SAFE_REPORTED = re.compile(r"^[\w\.\:\-]{1,64}$")


def is_effective_loopback(host: Optional[str]) -> bool:
    """判断对端地址是否为回环（含 IPv4-mapped）。"""
    if not host or not isinstance(host, str):
        return False
    h = host.strip().lower()
    if h in ("127.0.0.1", "::1", "localhost", "0:0:0:0:0:0:0:1"):
        return True
    if h.startswith("::ffff:") and h.rsplit(":", 1)[-1] == "127.0.0.1":
        return True
    if h.startswith("127.") and re.match(r"^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$", h):
        return True
    return False


def sanitize_compass_client_reported_address(value: Optional[str]) -> Optional[str]:
    """
    校验 SDK 通过 X-Compass-Client-Address 上报的地址（与 dataset_versions_tb.client_ip 长度一致）。
    仅允许常见主机名 / IPv4 / IPv6 字符子集，防止注入与超长。
    """
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if not s or len(s) > 64:
        return None
    if not _SAFE_REPORTED.match(s):
        return None
    return s


def effective_peer_ip(request: Request) -> Optional[str]:
    """X-Forwarded-For 首段（若存在），否则 request.client.host。"""
    xff = request.headers.get("X-Forwarded-For", "").strip().split(",")[0].strip()
    if xff:
        return xff
    if request.client:
        return request.client.host
    return None


def resolve_client_ip_for_dataset_version(request: Request) -> Optional[str]:
    """
    写入 dataset_versions.client_ip 时使用的地址。

    当 TCP 对端为回环（本机 SDK 连本机服务）时，无法从连接得到局域网 IP；
    若请求头 X-Compass-Client-Address 为合法值，则采用该值（由可信 SDK 上报）。
    非回环场景忽略该头，降低伪造风险。
    """
    peer = effective_peer_ip(request)
    reported = sanitize_compass_client_reported_address(
        request.headers.get(COMPASS_CLIENT_ADDRESS_HEADER)
    )
    if reported and is_effective_loopback(peer):
        return reported
    return peer
