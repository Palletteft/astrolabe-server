#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sqlalchemy import select

from app.infra.db.database import AsyncSessionLocal
from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.infra.s3.client import S3_BUCKET_NAME, get_s3_client
from app.services.dataset.dataset_portal_service import sync_repo_cache_from_version


REPO_ID = "obiwan96/endless-terminals"
REVISION = "main"
VERSION_SEQ = "hf-main-demo"
CURRENT_CONFIG = "default"
REPO_SOURCE = "huggingface"
STORAGE_MODE = "external_manifest"
SCHEMA_FORMAT = "folder_manifest"
FILE_FORMAT = "directory"
SCENE = ""
CREATED_BY = "codex-demo"
DESCRIPTION = (
    "Directory-style Hugging Face dataset demo mirrored into Compass metadata. "
    "This entry stores a manifest plus a few sample files for portal display."
)
S3_PREFIX = "hf-folder-demos/obiwan96/endless-terminals/main"

SAMPLE_COUNT = 2500
EXAMPLE_SAMPLE_DIRS = [
    "task_000000_0033979a",
    "task_000000_003d339f",
    "task_000000_0063591c",
]
KNOWN_DEMO_FILES = [
    "task_000000_0033979a/instruction.md",
    "task_000000_0033979a/task.toml",
]


def _s3_uri(key: str) -> str:
    return f"s3://{S3_BUCKET_NAME}/{key}"


def _to_feature(dtype: str) -> dict[str, str]:
    return {"_type": "Value", "dtype": dtype}


def _build_manifest(mirrored_files: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "repo_id": REPO_ID,
        "revision": REVISION,
        "layout_type": "folder",
        "sample_unit": "task_dir",
        "sample_count": SAMPLE_COUNT,
        "sample_count_source": "Dataset card states 'about 2500 synthetic terminal-use environments'",
        "top_level_sample_glob": "task_*",
        "example_sample_dirs": EXAMPLE_SAMPLE_DIRS,
        "known_entry_files": ["instruction.md", "task.toml"],
        "known_subdirs": ["environment", "solution", "tests"],
        "mirrored_demo_files": mirrored_files,
    }


def _build_all_configs(total_size: int, manifest_s3_path: str, mirrored_files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "name": CURRENT_CONFIG,
            "features": {
                "sample_id": _to_feature("string"),
                "task_dir": _to_feature("string"),
                "entry_type": _to_feature("string"),
                "entry_path": _to_feature("string"),
                "entry_size_bytes": _to_feature("int64"),
                "source_path": _to_feature("string"),
            },
            "splits": [
                {
                    "name": "train",
                    "num_rows": SAMPLE_COUNT,
                    "size_bytes": total_size,
                    "files": [],
                }
            ],
            "num_rows": SAMPLE_COUNT,
            "storage_format": "folder_manifest",
            "record_profile": "directory",
            "delivery_meta": {
                "layout_type": "folder",
                "sample_unit": "task_dir",
                "manifest_s3_path": manifest_s3_path,
                "demo_assets": mirrored_files,
                "source_path": REPO_ID,
                "source_revision": REVISION,
                "example_sample_dirs": EXAMPLE_SAMPLE_DIRS,
            },
        }
    ]


def _build_metadata(total_size: int, manifest_s3_path: str, mirrored_files: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "num_rows": SAMPLE_COUNT,
        "task_categories": ["Agent", "Terminal", "ToolUse"],
        "language": ["English"],
        "modalities": ["Text", "Files"],
        "size_categories": ["1K-10K"],
        "tags": ["huggingface", "folder-dataset", "external-manifest"],
        "layout_type": "folder",
        "sample_unit": "task_dir",
        "preview_mode": "tree",
        "source_url": "https://huggingface.co/datasets/obiwan96/endless-terminals",
        "manifest_s3_path": manifest_s3_path,
        "demo_assets": mirrored_files,
        "hf_repo_id": REPO_ID,
        "hf_revision": REVISION,
        "size_bytes": total_size,
        "example_sample_dirs": EXAMPLE_SAMPLE_DIRS,
    }


async def _upsert_repo_and_version(
    all_configs: list[dict[str, Any]],
    metadata_json: dict[str, Any],
    total_size: int,
) -> tuple[int, int]:
    async with AsyncSessionLocal() as session:
        repo = await session.scalar(
            select(DatasetRepo).where(
                DatasetRepo.namespace == "obiwan96",
                DatasetRepo.repo_name == "endless-terminals",
            )
        )
        if repo is None:
            repo = DatasetRepo(
                namespace="obiwan96",
                repo_name="endless-terminals",
                repo_description=DESCRIPTION,
                private=False,
                created_by=CREATED_BY,
                repo_source=REPO_SOURCE,
                storage_mode=STORAGE_MODE,
            )
            session.add(repo)
            await session.flush()
        else:
            repo.repo_description = DESCRIPTION
            repo.repo_source = REPO_SOURCE
            repo.storage_mode = STORAGE_MODE
            if not repo.created_by:
                repo.created_by = CREATED_BY
            await session.flush()

        version = await session.scalar(
            select(DatasetVersionTb).where(
                DatasetVersionTb.repo_id == repo.id,
                DatasetVersionTb.version_seq == VERSION_SEQ,
            )
        )
        parent_versions = json.dumps(
            [
                {
                    "type": "hf",
                    "path": REPO_ID,
                    "revision": REVISION,
                    "branch": REVISION,
                    "url": "https://huggingface.co/datasets/obiwan96/endless-terminals",
                }
            ],
            ensure_ascii=False,
        )
        if version is None:
            version = DatasetVersionTb(
                repo_id=repo.id,
                version_seq=VERSION_SEQ,
                branch=REVISION,
                all_configs=all_configs,
                current_config=CURRENT_CONFIG,
                metadata_json=metadata_json,
                size_bytes=total_size,
                commit_message="Insert HF folder dataset demo with manifest and mirrored sample files",
                parent_versions=parent_versions,
                pipeline_s3_path="",
                client_version="codex-demo",
                created_by=CREATED_BY,
                client_ip="127.0.0.1",
                user_agent="codex-demo-script",
                schema_format=SCHEMA_FORMAT,
                file_format=FILE_FORMAT,
                scene=SCENE,
            )
            session.add(version)
            await session.flush()
        else:
            version.branch = REVISION
            version.all_configs = all_configs
            version.current_config = CURRENT_CONFIG
            version.metadata_json = metadata_json
            version.size_bytes = total_size
            version.commit_message = "Refresh HF folder dataset demo with manifest and mirrored sample files"
            version.parent_versions = parent_versions
            version.schema_format = SCHEMA_FORMAT
            version.file_format = FILE_FORMAT
            version.scene = SCENE
            await session.flush()

        await session.commit()
        await sync_repo_cache_from_version(session, repo.id, version)
        return repo.id, version.id


def _upload_bytes(key: str, body: bytes, content_type: str) -> None:
    get_s3_client().put_object(
        Bucket=S3_BUCKET_NAME,
        Key=key,
        Body=body,
        ContentType=content_type,
    )


async def _mirror_demo_files() -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    mirrored: list[dict[str, Any]] = []
    with TemporaryDirectory(prefix="hf_folder_demo_") as tmpdir:
        for filename in KNOWN_DEMO_FILES:
            local_path = hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=filename,
                revision=REVISION,
                local_dir=tmpdir,
            )
            target_key = f"{S3_PREFIX}/samples/{filename}"
            size_bytes = Path(local_path).stat().st_size
            _upload_bytes(
                target_key,
                Path(local_path).read_bytes(),
                "application/octet-stream",
            )
            mirrored.append(
                {
                    "source_path": filename,
                    "s3_path": _s3_uri(target_key),
                    "size_bytes": size_bytes,
                }
            )
    return mirrored


async def main() -> None:
    parser = argparse.ArgumentParser(description="Insert HF folder dataset demo into DB and S3")
    parser.add_argument("--dry-run", action="store_true", help="Print planned data without writing DB or S3")
    args = parser.parse_args()

    total_size = 0
    manifest_key = f"{S3_PREFIX}/manifest.json"
    manifest_s3_path = _s3_uri(manifest_key)

    if args.dry_run:
        print(json.dumps(
            {
                "repo_id": REPO_ID,
                "revision": REVISION,
                "task_dir_count": SAMPLE_COUNT,
                "size_bytes": total_size,
                "selected_demo_files": KNOWN_DEMO_FILES,
                "manifest_s3_path": manifest_s3_path,
            },
            ensure_ascii=False,
            indent=2,
        ))
        return

    mirrored_files = await _mirror_demo_files()
    total_size = sum(int(item["size_bytes"]) for item in mirrored_files)
    manifest = _build_manifest(mirrored_files)
    _upload_bytes(
        manifest_key,
        json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
        "application/json",
    )

    all_configs = _build_all_configs(total_size, manifest_s3_path, mirrored_files)
    metadata_json = _build_metadata(total_size, manifest_s3_path, mirrored_files)
    repo_id, version_id = await _upsert_repo_and_version(all_configs, metadata_json, total_size)

    print(json.dumps(
        {
            "repo_id": repo_id,
            "version_id": version_id,
            "dataset": REPO_ID,
            "version_seq": VERSION_SEQ,
            "storage_mode": STORAGE_MODE,
            "manifest_s3_path": manifest_s3_path,
            "mirrored_files": mirrored_files,
            "task_dir_count": SAMPLE_COUNT,
            "size_bytes": total_size,
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    asyncio.run(main())
