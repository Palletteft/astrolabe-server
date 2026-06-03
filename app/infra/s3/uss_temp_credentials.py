"""USS 临时凭据生成（与 USS 文档「Generate Temporary Credentials」一致）。

使用资源所有者 App ID / App Secret：AES-256-CBC、IV=secret 前 16 字节，
明文 ``{permission}##{expire_unix}##{tmp_sk}``，再与 ``{app_id}##{version}##`` 拼接后 base64，
``/`` 替换为 ``@``，临时 Access Key 为 ``tk`` + 编码结果；临时 Secret 为随机 UUID 字符串。
"""
from __future__ import annotations

import base64
import time
import uuid

from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

# 与 USS 文档 Permission 位一致
PERMISSION_ALL = 0
PERMISSION_READ_ONLY = 4
PERMISSION_READ_WRITE = 6


def _pkcs7_pad(data: bytes, block_size: int = 16) -> bytes:
    padder = padding.PKCS7(block_size * 8).padder()
    return padder.update(data) + padder.finalize()


def generate_uss_temporary_ak_sk(
    *,
    app_id: str,
    app_secret: str,
    ttl_seconds: int,
    permission: int,
    version: str = "1",
) -> tuple[str, str, int]:
    """
    返回 ``(temp_access_key_id, temp_secret_access_key, expire_at_unix)``。
    ``temp_access_key_id`` 以 ``tk`` 开头；``expire_at_unix`` 为过期时间 Unix 秒。
    """
    if not version:
        version = "1"
    tmp_sk = str(uuid.uuid4())
    expire_at = int(time.time() + ttl_seconds)
    origin = f"{permission}##{expire_at}##{tmp_sk}"

    secret_b = app_secret.encode("utf-8")
    if len(secret_b) not in (16, 24, 32):
        raise ValueError(
            "app_secret UTF-8 length must be 16, 24, or 32 bytes for AES-128/192/256"
        )

    iv = secret_b[:16]
    cipher = Cipher(algorithms.AES(secret_b), modes.CBC(iv))
    encryptor = cipher.encryptor()
    ciphertext = encryptor.update(_pkcs7_pad(origin.encode("utf-8"))) + encryptor.finalize()

    head = f"{app_id}##{version}##".encode("utf-8")
    blob = base64.b64encode(head + ciphertext).decode("ascii")
    blob = blob.replace("/", "@")
    tmp_ak = f"tk{blob}"
    return tmp_ak, tmp_sk, expire_at
