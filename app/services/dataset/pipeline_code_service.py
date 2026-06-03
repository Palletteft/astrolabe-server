import logging
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from app.infra.s3 import get_s3_client
from app.infra.config import settings

logger = logging.getLogger(__name__)

PIPELINE_CODE_BUCKET = settings.s3_pipeline_code_bucket


def _s3_client():
    return get_s3_client()

def _parse_pipeline_s3_path(pipeline_s3_path: str) -> tuple[str, str]:
    if not pipeline_s3_path or not pipeline_s3_path.startswith("s3://"):
        raise ValueError("pipeline_s3_path must be like s3://bucket/key/prefix")

    rest = pipeline_s3_path[5:].lstrip("/")  # 去掉 s3:// 前缀
    parts = rest.split("/", 1)
    bucket = parts[0]
    prefix = (parts[1].rstrip("/")) if len(parts) > 1 else ""
    return bucket, prefix

class PipelineCodeService:
    def upload_code_from_zip(
        self, dataset_name: str, version: str, zip_content: bytes
    ) -> str:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            zip_path = temp_path / "code.zip"

            with open(zip_path, "wb") as f:
                f.write(zip_content)

            extract_dir = temp_path / "extracted"
            extract_dir.mkdir()
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(extract_dir)

            s3_prefix = f"{dataset_name}/{version}"
            for file_path in extract_dir.rglob("*"):
                if file_path.is_file():
                    rel = file_path.relative_to(extract_dir)
                    key = f"{s3_prefix}/{rel.as_posix()}"

                    with open(file_path, "rb") as f:
                        _s3_client().put_object(
                            Bucket=PIPELINE_CODE_BUCKET,
                            Key=key,
                            Body=f.read(),
                        )
            return f"s3://{PIPELINE_CODE_BUCKET}/{s3_prefix}"

    def _list_tree_sync(
        self,
        bucket: str,
        s3_prefix: str,
        path: str,
        depth: int,
        max_depth: int,
    ) -> List[Dict[str, Any]]:
        prefix = f"{s3_prefix}/{path}".rstrip("/")
        if prefix:
            prefix = prefix + "/"
        paginator = _s3_client().get_paginator("list_objects_v2")
        nodes: List[Dict[str, Any]] = []
        seen_dirs: set[str] = set()

        for page in paginator.paginate(Bucket=bucket, Prefix=prefix, Delimiter="/"):
            for cp in page.get("CommonPrefixes") or []:
                dir_key = (cp.get("Prefix") or "").rstrip("/")
                if not dir_key or not dir_key.startswith(s3_prefix):
                    continue
                rel = dir_key[len(s3_prefix) :].lstrip("/")
                if not rel or rel in seen_dirs:
                    continue
                seen_dirs.add(rel)
                name = rel.split("/")[-1]
                if depth + 1 < max_depth:
                    children = self._list_tree_sync(
                        bucket=bucket,
                        s3_prefix=s3_prefix,
                        path=rel,
                        depth=depth + 1,
                        max_depth=max_depth,
                    )
                else:
                    children = []
                nodes.append({
                    "name": name,
                    "type": "folder",
                    "path": rel,
                    "children": children,
                    "children_loaded": depth + 1 < max_depth,
                })
            for obj in page.get("Contents") or []:
                key = obj.get("Key") or ""
                if not key or key == prefix.rstrip("/"):
                    continue

                # 只保留当前 prefix 下的直接子文件（key 在 prefix 后不再包含 /）
                suffix = key[len(prefix):] if key.startswith(prefix) else ""
                if not suffix or "/" in suffix:
                    continue
                rel = key[len(s3_prefix) :].lstrip("/")
                nodes.append({
                    "name": suffix,
                    "type": "file",
                    "path": rel,
                })

        return sorted(nodes, key=lambda n: (n.get("type") != "folder", (n.get("name") or "").lower()))

    async def list_tree(
        self,
        pipeline_s3_path: str,
        path: str = "",
        max_depth: int = 3,
    ) -> List[Dict[str, Any]]:
        import asyncio

        bucket, s3_prefix = _parse_pipeline_s3_path(pipeline_s3_path)
        path = (path or "").strip().strip("/")
        return await asyncio.to_thread(
            self._list_tree_sync,
            bucket=bucket,
            s3_prefix=s3_prefix,
            path=path,
            depth=0,
            max_depth=max_depth,
        )

    async def get_file_content(
        self,
        pipeline_s3_path: str,
        file_path: str,
    ) -> str:
        import asyncio

        if not file_path or file_path.strip() != file_path or ".." in file_path:
            raise ValueError("file_path is required and must be a relative path without ..")

        bucket, s3_prefix = _parse_pipeline_s3_path(pipeline_s3_path)
        key = f"{s3_prefix}/{file_path.lstrip('/')}"

        def _get() -> str:
            resp = _s3_client().get_object(Bucket=bucket, Key=key)
            body = resp.get("Body")
            if not body:
                raise RuntimeError("Empty S3 object")
            raw = body.read()
            return raw.decode("utf-8", errors="replace")

        return await asyncio.to_thread(_get)
