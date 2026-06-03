"""S3相关"""
from app.infra.s3.client import (
    S3_ACCESS_KEY,
    S3_BUCKET_NAME,
    S3_DATASETS_BUCKET_PREFIX,
    S3_SECRET_KEY,
    get_s3_client,
)

__all__ = [
    "S3_ACCESS_KEY",
    "S3_BUCKET_NAME",
    "S3_DATASETS_BUCKET_PREFIX",
    "S3_SECRET_KEY",
    "get_s3_client",
]
