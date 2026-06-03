from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

from app.infra.s3 import get_s3_client
from app.services.dataset.pipeline_code_service import _parse_pipeline_s3_path


TEXT_PREVIEW_SUFFIXES = {
    ".md",
    ".txt",
    ".log",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".toml",
    ".csv",
    ".tsv",
    ".py",
    ".sh",
    ".sql",
    ".ini",
    ".cfg",
    ".conf",
    ".def",
}


def _build_tree_from_manifest(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    roots: Dict[str, Dict[str, Any]] = {}
    example_sample_dirs = [
        str(v).strip()
        for v in (manifest.get("example_sample_dirs") or [])
        if str(v).strip()
    ]
    known_subdirs = [
        str(v).strip()
        for v in (manifest.get("known_subdirs") or [])
        if str(v).strip()
    ]
    mirrored = manifest.get("mirrored_demo_files") or []

    def ensure_folder(path_parts: List[str]) -> Dict[str, Any]:
        current = roots
        node: Dict[str, Any] | None = None
        accum: List[str] = []
        for part in path_parts:
            accum.append(part)
            rel = "/".join(accum)
            if part not in current:
                current[part] = {
                    "name": part,
                    "type": "folder",
                    "path": rel,
                    "children": [],
                    "children_loaded": True,
                }
            node = current[part]
            children = node.setdefault("_children_map", {})
            current = children
        assert node is not None
        return node

    for sample_dir in example_sample_dirs:
        sample_node = ensure_folder([sample_dir])
        child_map = sample_node.setdefault("_children_map", {})
        for subdir in known_subdirs:
            if subdir not in child_map:
                child_map[subdir] = {
                    "name": subdir,
                    "type": "folder",
                    "path": f"{sample_dir}/{subdir}",
                    "children": [],
                    "children_loaded": False,
                }

    for item in mirrored:
        if not isinstance(item, dict):
            continue
        path = str(item.get("source_path") or "").strip().strip("/")
        if not path:
            continue
        parts = [p for p in path.split("/") if p]
        if len(parts) < 2:
            continue
        parent = ensure_folder(parts[:-1])
        child_map = parent.setdefault("_children_map", {})
        child_map[parts[-1]] = {
            "name": parts[-1],
            "type": "file",
            "path": path,
        }

    def finalize(node: Dict[str, Any]) -> Dict[str, Any]:
        out = {k: v for k, v in node.items() if k != "_children_map"}
        child_map = node.get("_children_map")
        if isinstance(child_map, dict):
            out["children"] = sorted(
                [finalize(v) for v in child_map.values()],
                key=lambda item: (item.get("type") != "folder", str(item.get("name") or "").lower()),
            )
        return out

    return sorted(
        [finalize(v) for v in roots.values()],
        key=lambda item: (item.get("type") != "folder", str(item.get("name") or "").lower()),
    )


class FolderPreviewService:
    @staticmethod
    def _get_object_json(s3_path: str) -> Dict[str, Any]:
        bucket, key = _parse_pipeline_s3_path(s3_path)
        resp = get_s3_client().get_object(Bucket=bucket, Key=key)
        body = resp.get("Body")
        if not body:
            raise RuntimeError("Empty S3 object")
        raw = body.read()
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Manifest must be a JSON object")
        return parsed

    async def load_manifest(self, manifest_s3_path: str) -> Dict[str, Any]:
        return await asyncio.to_thread(self._get_object_json, manifest_s3_path)

    async def list_tree(self, manifest_s3_path: str) -> List[Dict[str, Any]]:
        manifest = await self.load_manifest(manifest_s3_path)
        return _build_tree_from_manifest(manifest)

    async def get_text_file_content(self, manifest_s3_path: str, file_path: str) -> str:
        file_path = (file_path or "").strip().strip("/")
        if not file_path or ".." in file_path:
            raise ValueError("file_path must be a safe relative path")

        manifest = await self.load_manifest(manifest_s3_path)
        mirrored = manifest.get("mirrored_demo_files") or []
        target_s3: Optional[str] = None
        for item in mirrored:
            if not isinstance(item, dict):
                continue
            if str(item.get("source_path") or "").strip().strip("/") == file_path:
                target_s3 = str(item.get("s3_path") or "").strip()
                break
        if not target_s3:
            raise FileNotFoundError("This file is not mirrored for preview")

        lower = file_path.lower()
        if "." in lower:
            suffix = "." + lower.rsplit(".", 1)[-1]
            if suffix not in TEXT_PREVIEW_SUFFIXES:
                raise ValueError("Only text-like files are supported for inline preview")

        bucket, key = _parse_pipeline_s3_path(target_s3)

        def _read() -> str:
            resp = get_s3_client().get_object(Bucket=bucket, Key=key)
            body = resp.get("Body")
            if not body:
                raise RuntimeError("Empty S3 object")
            raw = body.read()
            return raw.decode("utf-8", errors="replace")

        return await asyncio.to_thread(_read)
