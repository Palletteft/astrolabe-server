"""文档中心 Service：S3 上传 / 下载。

单 HTML 存储规则: s3://document_hub/{creator}/{name}-{version}.html
ZIP 包存储规则:   s3://document_hub/{creator}/{name}-{version}/{原始路径}
"""
import asyncio
import io
import logging
import mimetypes
import zipfile

from app.infra.s3.client import get_s3_client
from app.infra.config import settings

logger = logging.getLogger(__name__)

DOCUMENT_HUB_BUCKET = settings.s3_document_hub_bucket

MIME_MAP = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".markdown": "text/markdown; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
    ".csv": "text/csv; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".pdf": "application/pdf",
    ".parquet": "application/octet-stream",
}


def _s3_key(creator: str, name: str, version: str) -> str:
    return f"{creator}/{name}-{version}.html"


def _s3_dir_prefix(creator: str, name: str, version: str) -> str:
    return f"{creator}/{name}-{version}/"


def _s3_url(creator: str, name: str, version: str) -> str:
    return f"s3://{DOCUMENT_HUB_BUCKET}/{_s3_key(creator, name, version)}"


def _s3_dir_url(creator: str, name: str, version: str) -> str:
    return f"s3://{DOCUMENT_HUB_BUCKET}/{_s3_dir_prefix(creator, name, version)}"


def _guess_content_type(filename: str) -> str:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return MIME_MAP.get(ext, mimetypes.guess_type(filename)[0] or "application/octet-stream")


class DocumentService:

    @staticmethod
    async def upload_single_file(
        creator: str,
        name: str,
        version: str,
        content: bytes,
        ext: str = ".html",
    ) -> str:
        key = f"{creator}/{name}-{version}{ext}"
        s3_url = f"s3://{DOCUMENT_HUB_BUCKET}/{key}"
        content_type = MIME_MAP.get(ext, "application/octet-stream")

        def _put():
            s3 = get_s3_client()
            s3.put_object(
                Bucket=DOCUMENT_HUB_BUCKET,
                Key=key,
                Body=content,
                ContentType=content_type,
            )

        await asyncio.to_thread(_put)
        logger.info("Uploaded document to %s", s3_url)
        return s3_url

    @staticmethod
    async def upload_html(
        creator: str,
        name: str,
        version: str,
        content: bytes,
    ) -> str:
        return await DocumentService.upload_single_file(
            creator=creator, name=name, version=version, content=content, ext=".html",
        )

    @staticmethod
    async def upload_zip(
        creator: str,
        name: str,
        version: str,
        zip_bytes: bytes,
    ) -> tuple[str, list[str]]:
        """解压 zip 并上传所有文件到 S3，返回 (s3_dir_url, html_files_list)。"""
        prefix = _s3_dir_prefix(creator, name, version)
        s3_url = _s3_dir_url(creator, name, version)
        html_files: list[str] = []

        def _upload_all():
            s3 = get_s3_client()
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    rel_path = info.filename
                    if rel_path.startswith("__MACOSX") or rel_path.startswith("."):
                        continue
                    data = zf.read(info.filename)
                    key = prefix + rel_path
                    ct = _guess_content_type(rel_path)
                    s3.put_object(
                        Bucket=DOCUMENT_HUB_BUCKET,
                        Key=key,
                        Body=data,
                        ContentType=ct,
                    )
                    if rel_path.lower().endswith((".html", ".htm")):
                        html_files.append(rel_path)

        await asyncio.to_thread(_upload_all)
        logger.info("Uploaded zip (%d files) to %s", len(html_files), s3_url)
        return s3_url, html_files

    @staticmethod
    async def download_single_file(creator: str, name: str, version: str, ext: str = ".html") -> str:
        key = f"{creator}/{name}-{version}{ext}"

        def _get() -> str:
            s3 = get_s3_client()
            resp = s3.get_object(Bucket=DOCUMENT_HUB_BUCKET, Key=key)
            body = resp.get("Body")
            if not body:
                raise RuntimeError("Empty S3 object")
            return body.read().decode("utf-8", errors="replace")

        return await asyncio.to_thread(_get)

    @staticmethod
    async def download_binary_file(creator: str, name: str, version: str, ext: str = ".pdf") -> bytes:
        key = f"{creator}/{name}-{version}{ext}"

        def _get() -> bytes:
            s3 = get_s3_client()
            resp = s3.get_object(Bucket=DOCUMENT_HUB_BUCKET, Key=key)
            body = resp.get("Body")
            if not body:
                raise RuntimeError("Empty S3 object")
            return body.read()

        return await asyncio.to_thread(_get)

    @staticmethod
    async def download_html(creator: str, name: str, version: str) -> str:
        return await DocumentService.download_single_file(creator, name, version, ext=".html")

    @staticmethod
    async def download_text_by_url(s3_url: str) -> str:
        if not s3_url or not s3_url.startswith("s3://"):
            raise ValueError(f"Invalid s3_url: {s3_url}")

        rest = s3_url[5:]
        parts = rest.split("/", 1)
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else ""

        def _get() -> str:
            s3 = get_s3_client()
            resp = s3.get_object(Bucket=bucket, Key=key)
            body = resp.get("Body")
            if not body:
                raise RuntimeError("Empty S3 object")
            return body.read().decode("utf-8", errors="replace")

        return await asyncio.to_thread(_get)

    @staticmethod
    async def download_binary_by_url(s3_url: str) -> bytes:
        if not s3_url or not s3_url.startswith("s3://"):
            raise ValueError(f"Invalid s3_url: {s3_url}")

        rest = s3_url[5:]
        parts = rest.split("/", 1)
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else ""

        def _get() -> bytes:
            s3 = get_s3_client()
            resp = s3.get_object(Bucket=bucket, Key=key)
            body = resp.get("Body")
            if not body:
                raise RuntimeError("Empty S3 object")
            return body.read()

        return await asyncio.to_thread(_get)

    @staticmethod
    async def download_dir_as_zip(s3_dir_url: str) -> bytes:
        """Download an expanded ZIP document directory and package it as a ZIP."""
        if not s3_dir_url or not s3_dir_url.startswith("s3://"):
            raise ValueError(f"Invalid s3_dir_url: {s3_dir_url}")

        rest = s3_dir_url[5:]
        parts = rest.split("/", 1)
        bucket = parts[0]
        base_key = parts[1] if len(parts) > 1 else ""
        if base_key and not base_key.endswith("/"):
            base_key = base_key + "/"

        def _download_zip() -> bytes:
            s3 = get_s3_client()
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
                token = None
                while True:
                    kwargs: dict = {"Bucket": bucket, "Prefix": base_key}
                    if token:
                        kwargs["ContinuationToken"] = token
                    resp = s3.list_objects_v2(**kwargs)
                    for obj in resp.get("Contents", []):
                        key = obj["Key"]
                        if not key.startswith(base_key):
                            continue
                        rel = key[len(base_key) :]
                        if not rel or rel.endswith("/"):
                            continue
                        body = s3.get_object(Bucket=bucket, Key=key).get("Body")
                        if not body:
                            continue
                        zf.writestr(rel, body.read())
                    if not resp.get("IsTruncated"):
                        break
                    token = resp.get("NextContinuationToken")
                    if not token:
                        break
            return buffer.getvalue()

        return await asyncio.to_thread(_download_zip)

    @staticmethod
    async def list_html_relative_paths(s3_dir_url: str) -> list[str]:
        """List .html/.htm paths relative to the ZIP directory prefix (for entry_file inference)."""
        if not s3_dir_url or not s3_dir_url.startswith("s3://"):
            raise ValueError(f"Invalid s3_dir_url: {s3_dir_url}")

        rest = s3_dir_url[5:]
        parts = rest.split("/", 1)
        bucket = parts[0]
        base_key = parts[1] if len(parts) > 1 else ""
        if base_key and not base_key.endswith("/"):
            base_key = base_key + "/"

        def _list() -> list[str]:
            s3 = get_s3_client()
            out: list[str] = []
            token = None
            while True:
                kwargs: dict = {"Bucket": bucket, "Prefix": base_key}
                if token:
                    kwargs["ContinuationToken"] = token
                resp = s3.list_objects_v2(**kwargs)
                for obj in resp.get("Contents", []):
                    key = obj["Key"]
                    if not key.startswith(base_key):
                        continue
                    rel = key[len(base_key) :]
                    if not rel or rel.endswith("/"):
                        continue
                    if "__MACOSX" in rel or rel.startswith("."):
                        continue
                    low = rel.lower()
                    if low.endswith(".html") or low.endswith(".htm"):
                        out.append(rel)
                if not resp.get("IsTruncated"):
                    break
                token = resp.get("NextContinuationToken")
                if not token:
                    break
            return sorted(out)

        return await asyncio.to_thread(_list)

    @staticmethod
    async def download_asset(s3_dir_url: str, asset_path: str) -> tuple[bytes, str]:
        """从 S3 目录下载任意资源文件，返回 (bytes, content_type)。"""
        if not s3_dir_url or not s3_dir_url.startswith("s3://"):
            raise ValueError(f"Invalid s3_dir_url: {s3_dir_url}")

        rest = s3_dir_url[5:]
        parts = rest.split("/", 1)
        bucket = parts[0]
        base_key = parts[1] if len(parts) > 1 else ""
        key = base_key + asset_path

        def _get() -> tuple[bytes, str]:
            s3 = get_s3_client()
            resp = s3.get_object(Bucket=bucket, Key=key)
            body = resp.get("Body")
            if not body:
                raise RuntimeError("Empty S3 object")
            data = body.read()
            ct = resp.get("ContentType", _guess_content_type(asset_path))
            return data, ct

        return await asyncio.to_thread(_get)

    @staticmethod
    async def download_entry_html(s3_dir_url: str, entry_file: str) -> str:
        """从 ZIP 目录中下载入口 HTML。"""
        data, _ = await DocumentService.download_asset(s3_dir_url, entry_file)
        return data.decode("utf-8", errors="replace")

    @staticmethod
    async def delete_by_url(s3_url: str) -> None:
        if not s3_url or not s3_url.startswith("s3://"):
            raise ValueError(f"Invalid s3_url: {s3_url}")
        rest = s3_url[5:]
        parts = rest.split("/", 1)
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else ""

        def _delete():
            s3 = get_s3_client()
            s3.delete_object(Bucket=bucket, Key=key)

        await asyncio.to_thread(_delete)
        logger.info("Deleted document %s", s3_url)

    @staticmethod
    async def delete_html(creator: str, name: str, version: str) -> None:
        key = _s3_key(creator, name, version)

        def _delete():
            s3 = get_s3_client()
            s3.delete_object(Bucket=DOCUMENT_HUB_BUCKET, Key=key)

        await asyncio.to_thread(_delete)
        logger.info("Deleted document s3://%s/%s", DOCUMENT_HUB_BUCKET, key)

    @staticmethod
    async def delete_dir(creator: str, name: str, version: str) -> None:
        """删除 S3 目录下所有文件。"""
        prefix = _s3_dir_prefix(creator, name, version)

        def _delete_all():
            s3 = get_s3_client()
            resp = s3.list_objects_v2(Bucket=DOCUMENT_HUB_BUCKET, Prefix=prefix)
            objects = resp.get("Contents", [])
            if objects:
                s3.delete_objects(
                    Bucket=DOCUMENT_HUB_BUCKET,
                    Delete={"Objects": [{"Key": o["Key"]} for o in objects]},
                )

        await asyncio.to_thread(_delete_all)
        logger.info("Deleted dir s3://%s/%s", DOCUMENT_HUB_BUCKET, prefix)
