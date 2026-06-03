"""S3 Client 与配置。

AK/SK、endpoint、桶名、region、临时凭据 TTL 等均来自 ``app.infra.config.settings``（见
``config.py``），可通过对应环境变量覆盖（如 ``S3_ENDPOINT``、``S3_ACCESS_KEY`` 等）。

``S3_DATASETS_BUCKET_PREFIX`` 为历史命名，值与 ``settings.s3_endpoint`` 去尾斜杠后一致。

客户端 SDK 不应持有长期密钥；临时凭据由本服务按 USS 文档算法签发（见 ``uss_temp_credentials``）。
"""
from functools import lru_cache

import boto3
from botocore.config import Config

from app.infra.config import settings

# 模块级导出：与旧代码兼容，值来自 Settings（进程启动时加载）
S3_DATASETS_BUCKET_PREFIX = settings.s3_endpoint.rstrip("/")
S3_BUCKET_NAME = settings.s3_bucket_name
S3_ACCESS_KEY = settings.s3_access_key
S3_SECRET_KEY = settings.s3_secret_key
S3_REGION = settings.s3_region
S3_CLIENT_SESSION_DURATION = settings.s3_client_session_duration


def _explicit_s3_credentials_kwargs() -> dict:
    """为本进程内的 S3 客户端注入模块级长期密钥。"""
    return {
        "aws_access_key_id": settings.s3_access_key,
        "aws_secret_access_key": settings.s3_secret_key,
    }


@lru_cache(maxsize=1)
def get_s3_client():
    """创建并复用 S3 Client 实例（服务端内部访问 S3 使用）。"""
    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint.rstrip("/"),
        region_name=settings.s3_region,
        config=Config(s3={"addressing_style": "path"}),
        **_explicit_s3_credentials_kwargs(),
    )
