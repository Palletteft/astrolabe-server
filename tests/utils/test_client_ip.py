"""app.utils.client_ip"""

from starlette.requests import Request

from app.utils.client_ip import (
    COMPASS_CLIENT_ADDRESS_HEADER,
    is_effective_loopback,
    resolve_client_ip_for_dataset_version,
    sanitize_compass_client_reported_address,
)


def _req(client: tuple[str, int] | None, headers: list[tuple[bytes, bytes]]) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/",
        "headers": headers,
        "client": client,
    }
    return Request(scope)


def test_is_effective_loopback() -> None:
    assert is_effective_loopback("127.0.0.1")
    assert is_effective_loopback("::1")
    assert is_effective_loopback("::ffff:127.0.0.1")
    assert not is_effective_loopback("192.168.1.1")
    assert not is_effective_loopback(None)


def test_sanitize_compass_client_reported_address() -> None:
    assert sanitize_compass_client_reported_address(" 192.168.1.10 ") == "192.168.1.10"
    assert sanitize_compass_client_reported_address("a" * 65) is None
    assert sanitize_compass_client_reported_address("evil;rm") is None


def test_resolve_uses_reported_when_peer_loopback() -> None:
    h = [
        (COMPASS_CLIENT_ADDRESS_HEADER.lower().encode(), b"192.168.55.2"),
    ]
    r = _req(("127.0.0.1", 12345), h)
    assert resolve_client_ip_for_dataset_version(r) == "192.168.55.2"


def test_resolve_ignores_reported_when_peer_not_loopback() -> None:
    h = [
        (COMPASS_CLIENT_ADDRESS_HEADER.lower().encode(), b"10.0.0.99"),
    ]
    r = _req(("10.0.0.1", 12345), h)
    assert resolve_client_ip_for_dataset_version(r) == "10.0.0.1"


def test_resolve_xff_loopback_allows_reported() -> None:
    h = [
        (b"x-forwarded-for", b"127.0.0.1"),
        (COMPASS_CLIENT_ADDRESS_HEADER.lower().encode(), b"172.16.0.5"),
    ]
    r = _req(("127.0.0.1", 12345), h)
    assert resolve_client_ip_for_dataset_version(r) == "172.16.0.5"
