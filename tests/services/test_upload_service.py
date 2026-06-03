"""DatasetUploadService 单元测试（基于 dataset_repos / version_upload_tasks / file_upload_tasks / data_files / dataset_versions_tb）"""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.infra.db.models.data_file import DataFile
from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.infra.db.models.file_upload_task import FileUploadTask
from app.infra.db.models.version_upload_task import VersionUploadTask
from app.infra.s3 import S3_BUCKET_NAME
from app.repositories.compass_ais_project_repository import CompassAisProjectRepository
from app.repositories.data_file_repository import DataFileRepository
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.repositories.compass_admin_ais_version_commit_mapping_repository import DsAisVersionCommitMappingRepository
from app.repositories.file_upload_task_repository import FileUploadTaskRepository
from app.repositories.version_upload_task_repository import VersionUploadTaskRepository
from app.schemas.dataset import (
    AppendUploadTaskFileRequest,
    CreateUploadTaskRequest,
    CreateUploadTaskFileItem,
    UploadCompleteRequest,
    UploadConfigSingle,
    UploadSplitSingle,
    UploadFileInConfig,
    UploadFileStatus,
)
from app.core.exceptions import AppException
from app.services.dataset.upload_service import DatasetUploadService
from app.utils.json_utils import get_configs_list_from_all_configs


class _DummyScalarsResult:
    def __init__(self, items):
        self._items = items

    def scalars(self):
        return self

    def all(self):
        return list(self._items)


def _make_repo():
    return DatasetRepo(
        id=1,
        namespace="ns",
        repo_name="repo",
        repo_description=None,
        private=False,
        created_by=None,
    )


def _make_version_upload_task(task_id: int = 1, status: str = "pending", client_version: str | None = None):
    return VersionUploadTask(
        id=task_id,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        status=status,
        total_files=2,
        completed_files=0,
        failed_files=0,
        created_by=None,
        client_version=client_version,
    )


def _make_file_upload_task(version_task_id: int, content_hash: str, status: str = "pending"):
    return MagicMock(
        id=1,
        version_task_id=version_task_id,
        repo_id=1,
        content_hash=content_hash,
        filename="a.parquet",
        status=status,
        size_bytes=100,
        uploaded_bytes=0,
        s3_path=None,
    )


# --------------- create_upload_task ---------------


@pytest.mark.asyncio
async def test_create_upload_task_creates_repo_when_missing(monkeypatch):
    """无仓库时创建 dataset_repos 并创建 version_upload_tasks、file_upload_tasks"""
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock(side_effect=lambda obj: setattr(obj, "id", 1))
    service = DatasetUploadService(session)

    repo_created = _make_repo()
    task_created = _make_version_upload_task()
    task_created.id = 1

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        DatasetRepoRepository,
        "create",
        AsyncMock(return_value=repo_created),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_branch",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "create",
        AsyncMock(return_value=task_created),
    )
    monkeypatch.setattr(
        DataFileRepository,
        "get_by_repo_and_content_hashes",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "create_many",
        AsyncMock(),
    )

    payload = CreateUploadTaskRequest(
        branch="main",
        config_name="default",
        files=[
            CreateUploadTaskFileItem(content_hash="h1", filename="a.parquet", size_bytes=100),
        ],
    )
    response = await service.create_upload_task("ns", "repo", payload)

    assert response is not None
    assert response.task_id == 1
    assert response.version_seq == "main-v0001"
    assert response.branch == "main"
    assert response.config_name == "default"
    assert len(response.file_tasks) == 1
    assert response.file_tasks[0].content_hash == "h1"
    assert response.file_tasks[0].status == "pending"
    assert response.file_tasks[0].s3_path == f"s3://{S3_BUCKET_NAME}/ns/repo/main/default/default/h1/a.parquet"


@pytest.mark.asyncio
async def test_create_upload_task_uses_existing_repo(monkeypatch):
    """有仓库时使用现有 repo_id，不创建新 repo"""
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock(side_effect=lambda obj: setattr(obj, "id", 1))
    service = DatasetUploadService(session)
    repo = _make_repo()
    task_created = _make_version_upload_task()
    task_created.id = 2

    get_repo_called = []
    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(side_effect=lambda ns, r: get_repo_called.append((ns, r)) or repo),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_branch",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "create",
        AsyncMock(return_value=task_created),
    )
    monkeypatch.setattr(
        DataFileRepository,
        "get_by_repo_and_content_hashes",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "create_many",
        AsyncMock(),
    )

    payload = CreateUploadTaskRequest(
        config_name="mrpc",
        files=[
            CreateUploadTaskFileItem(content_hash="h2", filename="b.parquet", size_bytes=200),
        ],
    )
    response = await service.create_upload_task("ns", "repo", payload)

    assert response is not None
    assert get_repo_called == [("ns", "repo")]
    assert response.config_name == "mrpc"
    assert response.file_tasks[0].status == "pending"


@pytest.mark.asyncio
async def test_create_upload_task_marks_skipped_when_data_file_exists(monkeypatch):
    """data_files 中已存在 content_hash 时 file_tasks 返回 skipped 且带 s3_path"""
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock(side_effect=lambda obj: setattr(obj, "id", 1))
    service = DatasetUploadService(session)
    repo = _make_repo()
    task_created = _make_version_upload_task()
    task_created.id = 1
    existing_data_file = DataFile(
        id=1,
        repo_id=1,
        filename="a.parquet",
        s3_path="s3://bucket/ns/repo/main/default/train/h1/a.parquet",
        content_hash="h1",
        size_bytes=100,
        file_type="parquet",
    )

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_branch",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "create",
        AsyncMock(return_value=task_created),
    )
    monkeypatch.setattr(
        DataFileRepository,
        "get_by_repo_and_content_hashes",
        AsyncMock(return_value=[existing_data_file]),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "create_many",
        AsyncMock(),
    )

    payload = CreateUploadTaskRequest(
        config_name="default",
        files=[
            CreateUploadTaskFileItem(content_hash="h1", filename="a.parquet", size_bytes=100),
            CreateUploadTaskFileItem(content_hash="h2", filename="b.parquet", size_bytes=200),
        ],
    )
    response = await service.create_upload_task("ns", "repo", payload)

    assert response is not None
    assert len(response.file_tasks) == 2
    by_hash = {f.content_hash: f for f in response.file_tasks}
    assert by_hash["h1"].status == "skipped"
    assert by_hash["h1"].s3_path == "s3://bucket/ns/repo/main/default/train/h1/a.parquet"
    assert by_hash["h2"].status == "pending"
    assert by_hash["h2"].s3_path == f"s3://{S3_BUCKET_NAME}/ns/repo/main/default/default/h2/b.parquet"


@pytest.mark.asyncio
async def test_create_upload_task_dedup_by_repo_id_content_hash_other_repo_not_skipped(monkeypatch):
    """按 repo_id + content_hash 去重：同一 content_hash 仅在其它 repo 存在时，本 repo 仍为 pending"""
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock(side_effect=lambda obj: setattr(obj, "id", 1))
    service = DatasetUploadService(session)
    repo = _make_repo()  # repo_id=1
    task_created = _make_version_upload_task()
    task_created.id = 1
    # 模拟：get_by_repo_and_content_hashes(repo_id=1, ...) 返回空，即本仓库尚无 h1
    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_branch",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "create",
        AsyncMock(return_value=task_created),
    )
    monkeypatch.setattr(
        DataFileRepository,
        "get_by_repo_and_content_hashes",
        AsyncMock(return_value=[]),  # 本 repo 没有 h1，即使别的 repo 有也不影响
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "create_many",
        AsyncMock(),
    )
    payload = CreateUploadTaskRequest(
        config_name="default",
        files=[CreateUploadTaskFileItem(content_hash="h1", filename="a.parquet", size_bytes=100)],
    )
    response = await service.create_upload_task("ns", "repo", payload)
    assert response is not None
    assert response.file_tasks[0].status == "pending"
    assert "s3://" in (response.file_tasks[0].s3_path or "")


@pytest.mark.asyncio
async def test_create_upload_task_returns_none_when_repo_create_fails(monkeypatch):
    """创建仓库失败时返回 None"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        DatasetRepoRepository,
        "create",
        AsyncMock(return_value=None),
    )

    payload = CreateUploadTaskRequest(
        config_name="default",
        files=[CreateUploadTaskFileItem(content_hash="h1", filename="a.parquet", size_bytes=1)],
    )
    response = await service.create_upload_task("ns", "repo", payload)

    assert response is None


@pytest.mark.asyncio
async def test_create_upload_task_passes_client_version_to_task(monkeypatch):
    """创建任务时将 payload.client_version 写入 VersionUploadTask"""
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock(side_effect=lambda obj: setattr(obj, "id", 1))
    service = DatasetUploadService(session)
    repo = _make_repo()
    created_tasks = []

    async def capture_create(task):
        created_tasks.append(task)
        task.id = 1
        return task

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_branch",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "create",
        AsyncMock(side_effect=capture_create),
    )
    monkeypatch.setattr(
        DataFileRepository,
        "get_by_repo_and_content_hashes",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "create_many",
        AsyncMock(),
    )

    payload = CreateUploadTaskRequest(
        branch="main",
        config_name="default",
        files=[CreateUploadTaskFileItem(content_hash="h1", filename="a.parquet", size_bytes=100)],
        client_version="compass/1.2.0",
    )
    await service.create_upload_task("ns", "repo", payload)

    assert len(created_tasks) == 1
    assert created_tasks[0].client_version == "compass/1.2.0"


@pytest.mark.asyncio
async def test_append_upload_task_file_registers_pending_file(monkeypatch):
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task(task_id=9)

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(side_effect=[task, task]),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "get_by_version_task_id_content_hash_filename",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        DataFileRepository,
        "get_by_repo_and_content_hash",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "create",
        AsyncMock(side_effect=lambda entity: entity),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "update_by_id",
        AsyncMock(return_value=task),
    )

    response = await service.append_upload_task_file(
        "ns",
        "repo",
        9,
        AppendUploadTaskFileRequest(
            content_hash="h-append",
            filename="train-00000.parquet",
            size_bytes=123,
            config_name="default",
            split_name="train",
        ),
    )

    assert response is not None
    assert response.task_id == 9
    assert response.file_task.status == "pending"
    assert response.file_task.s3_path == (
        f"s3://{S3_BUCKET_NAME}/ns/repo/main/default/train/h-append/train-00000.parquet"
    )


# --------------- get_upload_task ---------------


@pytest.mark.asyncio
async def test_get_upload_task_returns_response(monkeypatch):
    """存在任务且 repo 匹配时返回 UploadTaskResponse"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task()
    file_tasks = [
        _make_file_upload_task(1, "h1", "success"),
        _make_file_upload_task(1, "h2", "failed"),
    ]

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(return_value=task),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "list_by_version_task_id",
        AsyncMock(return_value=file_tasks),
    )

    response = await service.get_upload_task("ns", "repo", 1)

    assert response is not None
    assert response.id == 1
    assert response.status == "pending"
    assert response.version_seq == "main-v0001"
    assert response.total_files == 2
    assert response.failed_files == 1


@pytest.mark.asyncio
async def test_get_upload_task_returns_none_when_repo_not_found(monkeypatch):
    session = AsyncMock()
    service = DatasetUploadService(session)
    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=None),
    )

    response = await service.get_upload_task("ns", "repo", 1)
    assert response is None


@pytest.mark.asyncio
async def test_get_upload_task_returns_none_when_task_repo_mismatch(monkeypatch):
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task()
    task.repo_id = 999

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(return_value=task),
    )

    response = await service.get_upload_task("ns", "repo", 1)
    assert response is None


# --------------- portal scale (metadata.num_rows / version.size_bytes) ---------------


def test_portal_rows_one_config_prefers_data_verify_dataset_total_rows():
    """filesystem_reference 等：config.num_rows 为抽样行数时，门户仍以登记的全表行数为准。"""
    cfg = {
        "name": "wiki",
        "num_rows": 271_864,
        "data_verify_report": {"dataset_total_rows": 12_000_000},
    }
    assert DatasetUploadService._portal_rows_one_config(cfg) == 12_000_000


def test_portal_rows_one_config_falls_back_to_num_rows_when_no_report():
    cfg = {"name": "default", "num_rows": 100, "data_verify_report": {}}
    assert DatasetUploadService._portal_rows_one_config(cfg) == 100


def test_portal_size_bytes_one_config_prefers_source_jsonl_total_bytes():
    cfg = {
        "name": "wiki",
        "delivery_meta": {"source_jsonl_total_bytes": 8_000_000_000},
        "splits": [{"name": "train", "files": [{"size_bytes": 50, "filename": "x.parquet"}]}],
    }
    assert DatasetUploadService._portal_size_bytes_one_config(cfg) == 8_000_000_000


def test_portal_size_bytes_one_config_sums_parquet_files_when_no_source_bytes():
    cfg = {
        "name": "default",
        "splits": [
            {
                "name": "train",
                "files": [
                    {"size_bytes": 10, "filename": "a.parquet"},
                    {"size_bytes": 20, "filename": "b.parquet"},
                ],
            }
        ],
    }
    assert DatasetUploadService._portal_size_bytes_one_config(cfg) == 30


# --------------- complete_upload ---------------


def _make_complete_payload(num_rows: int = 100, client_version: str | None = None):
    """构造完成上传请求；num_rows 为 train split 行数，用于校验写入 all_configs 与 metadata.num_rows。"""
    return UploadCompleteRequest(
        branch="main",
        config_name="default",
        config=UploadConfigSingle(
            name="default",
            features={"text": {"dtype": "string"}},
            splits=[
                UploadSplitSingle(
                    name="train",
                    files=[
                        UploadFileInConfig(
                            filename="train.parquet",
                            s3_path="s3://b/ns/repo/main/default/train/h1/train.parquet",
                            content_hash="h1",
                            size_bytes=100,
                            type="parquet",
                        ),
                    ],
                    num_rows=num_rows,
                ),
            ],
        ),
        file_statuses=[
            UploadFileStatus(content_hash="h1", status="success"),
        ],
        client_version=client_version,
    )


@pytest.mark.asyncio
async def test_complete_upload_creates_version_with_merged_config(monkeypatch):
    """完成上传时合并 all_configs 并创建 dataset_versions_tb 记录"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task()
    task.id = 1
    latest_version = None
    created_version = DatasetVersionTb(
        id=10,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        all_configs=[{"name": "default", "features": {}, "splits": [{"name": "train", "files": []}]}],
        current_config="default",
        metadata_json=None,
        size_bytes=100,
        created_by=None,
    )
    file_tasks = [
        _make_file_upload_task(1, "h1", "pending"),
    ]
    file_tasks[0].s3_path = None

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(return_value=task),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_branch",
        AsyncMock(return_value=latest_version),
    )
    created_versions = []

    async def capture_create(version):
        created_versions.append(version)
        created_version.id = 10
        return created_version

    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "create",
        AsyncMock(side_effect=capture_create),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "list_by_version_task_id",
        AsyncMock(return_value=file_tasks),
    )
    monkeypatch.setattr(
        DataFileRepository,
        "get_by_repo_and_content_hash",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        DataFileRepository,
        "create_many",
        AsyncMock(),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "update_many",
        AsyncMock(),
    )
    updated_task = _make_version_upload_task(status="success")
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "update_by_id",
        AsyncMock(return_value=updated_task),
    )
    # complete_upload 会再次 get_by_id 刷新 task，需返回已更新的 task
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(side_effect=[task, updated_task]),
    )

    payload = _make_complete_payload(num_rows=100)
    response = await service.complete_upload("ns", "repo", 1, payload)

    assert response is not None
    assert response.version_seq == "main-v0001"
    assert response.version_id == 10
    assert response.task.status == "success"
    # 上传流程：汇总各 split 的 num_rows 写入 version.metadata_json.num_rows
    assert len(created_versions) == 1
    assert created_versions[0].metadata_json is not None
    assert created_versions[0].metadata_json.get("num_rows") == 100
    # 未传 client_version 时版本记录为空串（列 NOT NULL DEFAULT ''）
    assert created_versions[0].client_version == ""
    # all_configs 为数组格式，每项 config 含 num_rows，split 含 num_rows
    ac = created_versions[0].all_configs
    assert isinstance(ac, list)
    assert len(ac) == 1
    assert ac[0].get("num_rows") == 100
    splits = ac[0].get("splits") or []
    assert len(splits) == 1
    assert splits[0].get("num_rows") == 100


@pytest.mark.asyncio
async def test_complete_upload_calls_enqueue_sync_when_success_and_repo_source_compass(monkeypatch):
    """上传成功且 repo_source=compass、传入 enqueue_sync_task 与 auto_sync_project_id 时，应调用 enqueue_sync_task。"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    repo.repo_source = "compass"
    task = _make_version_upload_task()
    task.id = 1
    latest_version = None
    created_version = DatasetVersionTb(
        id=10,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        all_configs=[{"name": "default", "features": {}, "splits": [{"name": "train", "files": []}]}],
        current_config="default",
        metadata_json=None,
        size_bytes=100,
        created_by="user@x.com",
    )
    file_tasks = [_make_file_upload_task(1, "h1", "pending")]
    file_tasks[0].s3_path = None

    monkeypatch.setattr(DatasetRepoRepository, "get_by_namespace_repo_name", AsyncMock(return_value=repo))
    monkeypatch.setattr(VersionUploadTaskRepository, "get_by_id", AsyncMock(side_effect=[task, _make_version_upload_task(status="success")]))
    monkeypatch.setattr(DatasetVersionTbRepository, "get_latest_by_branch", AsyncMock(return_value=latest_version))
    monkeypatch.setattr(DatasetVersionTbRepository, "create", AsyncMock(return_value=created_version))
    monkeypatch.setattr(FileUploadTaskRepository, "list_by_version_task_id", AsyncMock(return_value=file_tasks))
    monkeypatch.setattr(DataFileRepository, "get_by_repo_and_content_hash", AsyncMock(return_value=None))
    monkeypatch.setattr(DataFileRepository, "create_many", AsyncMock())
    monkeypatch.setattr(FileUploadTaskRepository, "update_many", AsyncMock())
    monkeypatch.setattr(VersionUploadTaskRepository, "update_by_id", AsyncMock())

    monkeypatch.setattr(
        CompassAisProjectRepository,
        "get_ais_project_ids",
        AsyncMock(return_value=[123]),
    )

    enqueue_sync_task = AsyncMock()
    payload = _make_complete_payload(num_rows=100)
    response = await service.complete_upload(
        "ns", "repo", 1, payload,
        created_by="user@x.com",
        enqueue_sync_task=enqueue_sync_task,
        auto_sync_project_id=123,
    )

    assert response is not None
    enqueue_sync_task.assert_called_once()
    call_args = enqueue_sync_task.call_args[0]
    assert call_args[0] == 1
    assert call_args[1] == "main-v0001"
    assert call_args[2] == 123
    assert call_args[3] == "user@x.com"


@pytest.mark.asyncio
async def test_complete_upload_skips_enqueue_sync_when_auto_sync_project_not_active(monkeypatch):
    """Token AIS project 已软删除或不在 compass_ais_project 活跃列表时，不调用 enqueue_sync_task。"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    repo.repo_source = "compass"
    task = _make_version_upload_task()
    task.id = 1
    created_version = DatasetVersionTb(
        id=10,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        all_configs=[{"name": "default", "features": {}, "splits": [{"name": "train", "files": []}]}],
        current_config="default",
        metadata_json=None,
        size_bytes=100,
        created_by="user@x.com",
    )
    file_tasks = [_make_file_upload_task(1, "h1", "pending")]
    file_tasks[0].s3_path = None

    monkeypatch.setattr(DatasetRepoRepository, "get_by_namespace_repo_name", AsyncMock(return_value=repo))
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(side_effect=[task, _make_version_upload_task(status="success")]),
    )
    monkeypatch.setattr(DatasetVersionTbRepository, "get_latest_by_branch", AsyncMock(return_value=None))
    monkeypatch.setattr(DatasetVersionTbRepository, "create", AsyncMock(return_value=created_version))
    monkeypatch.setattr(FileUploadTaskRepository, "list_by_version_task_id", AsyncMock(return_value=file_tasks))
    monkeypatch.setattr(DataFileRepository, "get_by_repo_and_content_hash", AsyncMock(return_value=None))
    monkeypatch.setattr(DataFileRepository, "create_many", AsyncMock())
    monkeypatch.setattr(FileUploadTaskRepository, "update_many", AsyncMock())
    monkeypatch.setattr(VersionUploadTaskRepository, "update_by_id", AsyncMock())
    monkeypatch.setattr(
        CompassAisProjectRepository,
        "get_ais_project_ids",
        AsyncMock(return_value=[456]),
    )

    enqueue_sync_task = AsyncMock()
    response = await service.complete_upload(
        "ns",
        "repo",
        1,
        _make_complete_payload(num_rows=100),
        created_by="user@x.com",
        enqueue_sync_task=enqueue_sync_task,
        auto_sync_project_id=123,
    )

    assert response is not None
    enqueue_sync_task.assert_not_called()


@pytest.mark.asyncio
async def test_complete_upload_skips_enqueue_sync_when_energon_delivery_registration(monkeypatch):
    """Energon energon_deliver_to_compass 在 metadata_json 中标记 delivery_registration，不应自动同步 AIS。"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    repo.repo_source = "compass"
    task = _make_version_upload_task()
    task.id = 1
    latest_version = None
    created_version = DatasetVersionTb(
        id=10,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        all_configs=[{"name": "default", "features": {}, "splits": [{"name": "train", "files": []}]}],
        current_config="default",
        metadata_json=None,
        size_bytes=100,
        created_by="user@x.com",
    )
    file_tasks = [_make_file_upload_task(1, "h1", "pending")]
    file_tasks[0].s3_path = None

    monkeypatch.setattr(DatasetRepoRepository, "get_by_namespace_repo_name", AsyncMock(return_value=repo))
    monkeypatch.setattr(VersionUploadTaskRepository, "get_by_id", AsyncMock(side_effect=[task, _make_version_upload_task(status="success")]))
    monkeypatch.setattr(DatasetVersionTbRepository, "get_latest_by_branch", AsyncMock(return_value=latest_version))
    monkeypatch.setattr(DatasetVersionTbRepository, "create", AsyncMock(return_value=created_version))
    monkeypatch.setattr(FileUploadTaskRepository, "list_by_version_task_id", AsyncMock(return_value=file_tasks))
    monkeypatch.setattr(DataFileRepository, "get_by_repo_and_content_hash", AsyncMock(return_value=None))
    monkeypatch.setattr(DataFileRepository, "create_many", AsyncMock())
    monkeypatch.setattr(FileUploadTaskRepository, "update_many", AsyncMock())
    monkeypatch.setattr(VersionUploadTaskRepository, "update_by_id", AsyncMock())
    monkeypatch.setattr(
        CompassAisProjectRepository,
        "get_ais_project_ids",
        AsyncMock(return_value=[123]),
    )

    enqueue_sync_task = AsyncMock()
    payload = _make_complete_payload(num_rows=100)
    payload.metadata_json = {"delivery_registration": True}
    response = await service.complete_upload(
        "ns", "repo", 1, payload,
        created_by="user@x.com",
        enqueue_sync_task=enqueue_sync_task,
        auto_sync_project_id=123,
    )

    assert response is not None
    enqueue_sync_task.assert_not_called()


@pytest.mark.asyncio
async def test_complete_upload_skips_schedule_encode_metrics_without_delivery_registration(monkeypatch):
    """普通 compass_push_to_hub complete 不应入队 encode_metrics（仅 energon 交付登记才入队）。"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task()
    task.id = 1
    latest_version = None
    created_version = DatasetVersionTb(
        id=10,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        all_configs=[{"name": "default", "features": {}, "splits": [{"name": "train", "files": []}]}],
        current_config="default",
        metadata_json=None,
        size_bytes=100,
        created_by=None,
    )
    file_tasks = [_make_file_upload_task(1, "h1", "pending")]
    file_tasks[0].s3_path = None

    monkeypatch.setattr(DatasetRepoRepository, "get_by_namespace_repo_name", AsyncMock(return_value=repo))
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(side_effect=[task, _make_version_upload_task(status="success")]),
    )
    monkeypatch.setattr(DatasetVersionTbRepository, "get_latest_by_branch", AsyncMock(return_value=latest_version))
    monkeypatch.setattr(DatasetVersionTbRepository, "create", AsyncMock(return_value=created_version))
    monkeypatch.setattr(FileUploadTaskRepository, "list_by_version_task_id", AsyncMock(return_value=file_tasks))
    monkeypatch.setattr(DataFileRepository, "get_by_repo_and_content_hash", AsyncMock(return_value=None))
    monkeypatch.setattr(DataFileRepository, "create_many", AsyncMock())
    monkeypatch.setattr(FileUploadTaskRepository, "update_many", AsyncMock())
    monkeypatch.setattr(VersionUploadTaskRepository, "update_by_id", AsyncMock())

    schedule_encode_metrics = MagicMock()
    payload = _make_complete_payload(num_rows=100)
    response = await service.complete_upload(
        "ns", "repo", 1, payload, schedule_encode_metrics=schedule_encode_metrics
    )

    assert response is not None
    schedule_encode_metrics.assert_not_called()


@pytest.mark.asyncio
async def test_complete_upload_calls_schedule_encode_metrics_when_delivery_registration(monkeypatch):
    """energon_deliver_to_compass 在 metadata_json 置 delivery_registration 时应入队 encode_metrics。"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task()
    task.id = 1
    latest_version = None
    created_version = DatasetVersionTb(
        id=10,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        all_configs=[{"name": "default", "features": {}, "splits": [{"name": "train", "files": []}]}],
        current_config="default",
        metadata_json=None,
        size_bytes=100,
        created_by=None,
    )
    file_tasks = [_make_file_upload_task(1, "h1", "pending")]
    file_tasks[0].s3_path = None

    monkeypatch.setattr(DatasetRepoRepository, "get_by_namespace_repo_name", AsyncMock(return_value=repo))
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(side_effect=[task, _make_version_upload_task(status="success")]),
    )
    monkeypatch.setattr(DatasetVersionTbRepository, "get_latest_by_branch", AsyncMock(return_value=latest_version))
    monkeypatch.setattr(DatasetVersionTbRepository, "create", AsyncMock(return_value=created_version))
    monkeypatch.setattr(FileUploadTaskRepository, "list_by_version_task_id", AsyncMock(return_value=file_tasks))
    monkeypatch.setattr(DataFileRepository, "get_by_repo_and_content_hash", AsyncMock(return_value=None))
    monkeypatch.setattr(DataFileRepository, "create_many", AsyncMock())
    monkeypatch.setattr(FileUploadTaskRepository, "update_many", AsyncMock())
    monkeypatch.setattr(VersionUploadTaskRepository, "update_by_id", AsyncMock())

    schedule_encode_metrics = MagicMock()
    payload = _make_complete_payload(num_rows=100)
    payload.metadata_json = {"delivery_registration": True}
    response = await service.complete_upload(
        "ns", "repo", 1, payload, schedule_encode_metrics=schedule_encode_metrics
    )

    assert response is not None
    schedule_encode_metrics.assert_called_once_with(10, "default")


@pytest.mark.asyncio
async def test_complete_upload_does_not_call_enqueue_sync_when_repo_source_not_compass(monkeypatch):
    """上传成功但 repo_source 非 compass 时，不调用 enqueue_sync_task。"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    repo.repo_source = "huggingface"
    task = _make_version_upload_task()
    task.id = 1
    created_version = DatasetVersionTb(
        id=10,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        all_configs=[{"name": "default", "features": {}, "splits": [{"name": "train", "files": []}]}],
        current_config="default",
        metadata_json=None,
        size_bytes=100,
        created_by=None,
    )
    file_tasks = [_make_file_upload_task(1, "h1", "pending")]
    file_tasks[0].s3_path = None

    monkeypatch.setattr(DatasetRepoRepository, "get_by_namespace_repo_name", AsyncMock(return_value=repo))
    monkeypatch.setattr(VersionUploadTaskRepository, "get_by_id", AsyncMock(side_effect=[task, _make_version_upload_task(status="success")]))
    monkeypatch.setattr(DatasetVersionTbRepository, "get_latest_by_branch", AsyncMock(return_value=None))
    monkeypatch.setattr(DatasetVersionTbRepository, "create", AsyncMock(return_value=created_version))
    monkeypatch.setattr(FileUploadTaskRepository, "list_by_version_task_id", AsyncMock(return_value=file_tasks))
    monkeypatch.setattr(DataFileRepository, "get_by_repo_and_content_hash", AsyncMock(return_value=None))
    monkeypatch.setattr(DataFileRepository, "create_many", AsyncMock())
    monkeypatch.setattr(FileUploadTaskRepository, "update_many", AsyncMock())
    monkeypatch.setattr(VersionUploadTaskRepository, "update_by_id", AsyncMock())
    monkeypatch.setattr(
        CompassAisProjectRepository,
        "get_ais_project_ids",
        AsyncMock(return_value=[123]),
    )

    enqueue_sync_task = AsyncMock()
    response = await service.complete_upload(
        "ns", "repo", 1, _make_complete_payload(),
        enqueue_sync_task=enqueue_sync_task,
        auto_sync_project_id=123,
    )

    assert response is not None
    enqueue_sync_task.assert_not_called()


@pytest.mark.asyncio
async def test_complete_upload_returns_none_when_task_not_found(monkeypatch):
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(return_value=None),
    )

    response = await service.complete_upload("ns", "repo", 999, _make_complete_payload())
    assert response is None


# --------------- trigger_sync_to_ais (手动同步) ---------------


@pytest.mark.asyncio
async def test_trigger_sync_to_ais_calls_enqueue(monkeypatch):
    """手动触发同步：校验通过后调用 enqueue_sync_task。"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task(status="success")
    task.id = 1
    enqueue_sync_task = AsyncMock()
    commit_mapping_repo_get = AsyncMock(return_value=None)

    monkeypatch.setattr(DatasetRepoRepository, "get_by_namespace_repo_name", AsyncMock(return_value=repo))
    monkeypatch.setattr(VersionUploadTaskRepository, "get_by_repo_version_seq", AsyncMock(return_value=task))
    monkeypatch.setattr(DsAisVersionCommitMappingRepository, "get_by_repo_version_project", commit_mapping_repo_get)

    await service.trigger_sync_to_ais(
        "ns", "repo", "main-v0001", project_id=123,
        enqueue_sync_task=enqueue_sync_task,
    )

    enqueue_sync_task.assert_called_once_with(1, "main-v0001", 123, None)


@pytest.mark.asyncio
async def test_trigger_sync_to_ais_raises_when_dataset_not_found(monkeypatch):
    session = AsyncMock()
    service = DatasetUploadService(session)
    monkeypatch.setattr(DatasetRepoRepository, "get_by_namespace_repo_name", AsyncMock(return_value=None))

    with pytest.raises(AppException) as exc_info:
        await service.trigger_sync_to_ais("ns", "repo", "main-v0001", project_id=123)
    assert exc_info.value.status_code == 404
    assert "not found" in exc_info.value.message.lower()


@pytest.mark.asyncio
async def test_trigger_sync_to_ais_raises_when_task_not_found(monkeypatch):
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    monkeypatch.setattr(DatasetRepoRepository, "get_by_namespace_repo_name", AsyncMock(return_value=repo))
    monkeypatch.setattr(VersionUploadTaskRepository, "get_by_repo_version_seq", AsyncMock(return_value=None))

    with pytest.raises(AppException) as exc_info:
        await service.trigger_sync_to_ais("ns", "repo", "main-v0001", project_id=123)
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_trigger_sync_to_ais_raises_when_task_not_success(monkeypatch):
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task(status="running")
    monkeypatch.setattr(DatasetRepoRepository, "get_by_namespace_repo_name", AsyncMock(return_value=repo))
    monkeypatch.setattr(VersionUploadTaskRepository, "get_by_repo_version_seq", AsyncMock(return_value=task))

    with pytest.raises(AppException) as exc_info:
        await service.trigger_sync_to_ais("ns", "repo", "main-v0001", project_id=123)
    assert exc_info.value.status_code == 400
    assert "success" in exc_info.value.message.lower()


@pytest.mark.asyncio
async def test_trigger_sync_to_ais_sets_pending_for_retry_when_existing_failed(monkeypatch):
    """当已存在 failed 的 commit 映射时，调用 set_status_pending_for_retry。"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task(status="success")
    task.id = 1
    existing_mapping = MagicMock(id=99, ais_sync_status="failed")
    enqueue_sync_task = AsyncMock()
    set_status_pending_for_retry = AsyncMock(return_value=True)

    monkeypatch.setattr(DatasetRepoRepository, "get_by_namespace_repo_name", AsyncMock(return_value=repo))
    monkeypatch.setattr(VersionUploadTaskRepository, "get_by_repo_version_seq", AsyncMock(return_value=task))
    monkeypatch.setattr(
        DsAisVersionCommitMappingRepository,
        "get_by_repo_version_project",
        AsyncMock(return_value=existing_mapping),
    )
    monkeypatch.setattr(
        DsAisVersionCommitMappingRepository,
        "set_status_pending_for_retry",
        set_status_pending_for_retry,
    )

    await service.trigger_sync_to_ais(
        "ns", "repo", "main-v0001", project_id=123,
        enqueue_sync_task=enqueue_sync_task,
    )

    set_status_pending_for_retry.assert_called_once_with(99)
    enqueue_sync_task.assert_called_once()


@pytest.mark.asyncio
async def test_complete_upload_writes_client_version_from_payload(monkeypatch):
    """完成上传时请求体带 client_version 则写入版本表"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task()
    task.id = 1
    created_versions = []
    created_version = DatasetVersionTb(
        id=11,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        all_configs=[],
        current_config="default",
        metadata_json=None,
        size_bytes=100,
        created_by=None,
    )

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(return_value=task),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_branch",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "create",
        AsyncMock(side_effect=lambda v: (created_versions.append(v), setattr(created_version, "id", 11), created_version)[2]),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "list_by_version_task_id",
        AsyncMock(return_value=[_make_file_upload_task(1, "h1", "pending")]),
    )
    monkeypatch.setattr(
        DataFileRepository,
        "get_by_repo_and_content_hash",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        DataFileRepository,
        "create_many",
        AsyncMock(),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "update_many",
        AsyncMock(),
    )
    updated_task = _make_version_upload_task(status="success")
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "update_by_id",
        AsyncMock(return_value=updated_task),
    )

    payload = _make_complete_payload(client_version="compass/2.0.0")
    await service.complete_upload("ns", "repo", 1, payload)

    assert len(created_versions) == 1
    assert created_versions[0].client_version == "compass/2.0.0"


@pytest.mark.asyncio
async def test_complete_upload_uses_task_client_version_when_payload_missing(monkeypatch):
    """完成上传时请求体未传 client_version 则使用任务表记录的 client_version"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task(client_version="compass/1.0.0")
    task.id = 1
    created_versions = []
    created_version = DatasetVersionTb(
        id=12,
        repo_id=1,
        version_seq="main-v0001",
        branch="main",
        all_configs=[],
        current_config="default",
        metadata_json=None,
        size_bytes=100,
        created_by=None,
    )

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(return_value=task),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_branch",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "create",
        AsyncMock(side_effect=lambda v: (created_versions.append(v), setattr(created_version, "id", 12), created_version)[2]),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "list_by_version_task_id",
        AsyncMock(return_value=[_make_file_upload_task(1, "h1", "pending")]),
    )
    monkeypatch.setattr(
        DataFileRepository,
        "get_by_repo_and_content_hash",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        DataFileRepository,
        "create_many",
        AsyncMock(),
    )
    monkeypatch.setattr(
        FileUploadTaskRepository,
        "update_many",
        AsyncMock(),
    )
    updated_task = _make_version_upload_task(status="success")
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "update_by_id",
        AsyncMock(return_value=updated_task),
    )

    payload = _make_complete_payload()  # 无 client_version
    await service.complete_upload("ns", "repo", 1, payload)

    assert len(created_versions) == 1
    assert created_versions[0].client_version == "compass/1.0.0"


@pytest.mark.asyncio
async def test_complete_upload_raises_when_no_data_update(monkeypatch):
    """合并后 all_configs 与上一版本完全相同时不创建新版本，任务标记为 failed 并抛出 AppException"""
    payload = _make_complete_payload()
    # 与 complete_upload 中 incoming_config 构建方式一致，保证合并后与上一版本完全相同
    def _is_valid_s3_path(path):
        return bool(path and path.startswith("s3://") and len(path) > 5)
    # 与 complete_upload 中 incoming_config 构建一致（含 num_rows），保证合并后与上一版本完全相同
    incoming_dict = {
        "name": payload.config.name,
        "features": payload.config.features,
        "splits": [
            {
                "name": s.name,
                "files": [
                    {"filename": f.filename, "s3_path": f.s3_path, "content_hash": f.content_hash, "size_bytes": f.size_bytes, "type": f.type}
                    for f in s.files
                    if _is_valid_s3_path(f.s3_path)
                ],
                **({"num_rows": s.num_rows} if s.num_rows is not None else {}),
            }
            for s in payload.config.splits
        ],
    }
    same_config = [incoming_dict]

    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task()
    task.id = 1
    latest_version = MagicMock(spec=DatasetVersionTb)
    latest_version.all_configs = same_config

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(return_value=task),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_branch",
        AsyncMock(return_value=latest_version),
    )
    update_by_id_calls = []

    async def capture_update(task_id, data):
        update_by_id_calls.append((task_id, data))

    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "update_by_id",
        AsyncMock(side_effect=capture_update),
    )

    with pytest.raises(AppException) as exc_info:
        await service.complete_upload("ns", "repo", 1, payload)

    assert exc_info.value.status_code == 400
    assert "No data update" in exc_info.value.message
    assert len(update_by_id_calls) == 1
    assert update_by_id_calls[0][0] == 1
    assert update_by_id_calls[0][1]["status"] == "failed"
    assert "No data update" in (update_by_id_calls[0][1].get("error_message") or "")


@pytest.mark.asyncio
async def test_complete_upload_raises_when_content_hash_shared_across_configs(monkeypatch):
    """合并后同一 content_hash 对应多条不同 s3_path 时拒绝落库（混用路径）。"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task()
    task.id = 1
    task.total_files = 1

    latest_version = MagicMock(spec=DatasetVersionTb)
    latest_version.all_configs = [
        {
            "name": "default",
            "features": {},
            "splits": [
                {
                    "name": "train",
                    "files": [
                        {
                            "filename": "train.parquet",
                            "s3_path": "s3://b/ns/repo/main/default/train/h_same/train.parquet",
                            "content_hash": "h_same",
                            "size_bytes": 100,
                            "type": "parquet",
                        }
                    ],
                    "num_rows": 100,
                }
            ],
        }
    ]

    payload = UploadCompleteRequest(
        branch="main",
        config_name="default_2",
        config=UploadConfigSingle(
            name="default_2",
            features={"text": {"dtype": "string"}},
            splits=[
                UploadSplitSingle(
                    name="train",
                    files=[
                        UploadFileInConfig(
                            filename="train.parquet",
                            # 路径段须为 default_2；与 default 同 content_hash 时由跨 config 哈希校验拒绝
                            s3_path="s3://b/ns/repo/main/default_2/train/h_same/train.parquet",
                            content_hash="h_same",
                            size_bytes=100,
                            type="parquet",
                        ),
                    ],
                    num_rows=100,
                ),
            ],
        ),
        file_statuses=[UploadFileStatus(content_hash="h_same", status="success")],
    )

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(return_value=task),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_branch",
        AsyncMock(return_value=latest_version),
    )
    update_by_id_calls = []

    async def capture_update(task_id, data):
        update_by_id_calls.append((task_id, data))

    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "update_by_id",
        AsyncMock(side_effect=capture_update),
    )
    create_calls = []
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "create",
        AsyncMock(side_effect=lambda v: create_calls.append(v) or v),
    )

    with pytest.raises(AppException) as exc_info:
        await service.complete_upload("ns", "repo", 1, payload)

    assert exc_info.value.status_code == 400
    assert "distinct S3 paths" in exc_info.value.message or "multiple distinct" in exc_info.value.message
    assert "h_same" in exc_info.value.message
    assert len(create_calls) == 0
    assert len(update_by_id_calls) == 1
    assert update_by_id_calls[0][1]["status"] == "failed"
    err = update_by_id_calls[0][1].get("error_message") or ""
    assert "distinct S3 paths" in err or "multiple distinct" in err


def test_cross_config_content_hash_conflict_message_none_when_single_config():
    assert (
        DatasetUploadService._cross_config_content_hash_conflict_message(
            [
                {
                    "name": "default",
                    "splits": [
                        {
                            "name": "train",
                            "files": [
                                {
                                    "s3_path": "s3://b/x",
                                    "content_hash": "aa",
                                }
                            ],
                        }
                    ],
                }
            ]
        )
        is None
    )


def test_cross_config_content_hash_conflict_message_none_when_two_configs_share_path():
    """多 config 共用同一去重对象（同 hash、同 s3_path），合法。"""
    shared_path = "s3://b/ns/repo/main/first/train/hdup/train.parquet"
    assert (
        DatasetUploadService._cross_config_content_hash_conflict_message(
            [
                {
                    "name": "first",
                    "splits": [
                        {
                            "name": "train",
                            "files": [{"s3_path": shared_path, "content_hash": "hdup"}],
                        }
                    ],
                },
                {
                    "name": "first_2",
                    "splits": [
                        {
                            "name": "train",
                            "files": [{"s3_path": shared_path, "content_hash": "hdup"}],
                        }
                    ],
                },
            ]
        )
        is None
    )


def test_get_configs_list_from_all_configs_json_string():
    """DB/驱动以 JSON 字符串返回 all_configs 时须能解析，否则 complete 合并会丢历史 config、判重失效。"""
    cfgs = [{"name": "default", "splits": []}]
    assert get_configs_list_from_all_configs(json.dumps(cfgs)) == cfgs


def test_get_configs_list_from_all_configs_wrapped_configs_key():
    wrapped = {"configs": [{"name": "x", "splits": []}]}
    assert get_configs_list_from_all_configs(wrapped) == wrapped["configs"]


@pytest.mark.asyncio
async def test_complete_upload_raises_when_s3_path_config_segment_wrong(monkeypatch):
    """default_2 的 parquet 仍落在 .../main/default/... 时拒绝。"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task()
    task.id = 1
    task.total_files = 1

    payload = UploadCompleteRequest(
        branch="main",
        config_name="default_2",
        config=UploadConfigSingle(
            name="default_2",
            features={"text": {"dtype": "string"}},
            splits=[
                UploadSplitSingle(
                    name="train",
                    files=[
                        UploadFileInConfig(
                            filename="train.parquet",
                            s3_path="s3://b/ns/repo/main/default/train/h1/train.parquet",
                            content_hash="h1",
                            size_bytes=100,
                            type="parquet",
                        ),
                    ],
                    num_rows=10,
                ),
            ],
        ),
        file_statuses=[UploadFileStatus(content_hash="h1", status="success")],
    )

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(return_value=task),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_branch",
        AsyncMock(return_value=None),
    )
    update_by_id_calls = []

    async def capture_update(task_id, data):
        update_by_id_calls.append((task_id, data))

    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "update_by_id",
        AsyncMock(side_effect=capture_update),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "create",
        AsyncMock(),
    )

    with pytest.raises(AppException) as exc_info:
        await service.complete_upload("ns", "repo", 1, payload)

    assert exc_info.value.status_code == 400
    msg = exc_info.value.message.lower()
    assert "does not match" in msg or "subset" in msg
    assert len(update_by_id_calls) == 1


@pytest.mark.asyncio
async def test_complete_upload_cross_config_hash_when_latest_all_configs_is_json_string(monkeypatch):
    """latest all_configs 为 JSON 字符串时合并后仍能检出多 config 同 content_hash。"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task()
    task.id = 1
    task.total_files = 1

    latest_version = MagicMock(spec=DatasetVersionTb)
    latest_version.all_configs = json.dumps(
        [
            {
                "name": "default",
                "features": {},
                "splits": [
                    {
                        "name": "train",
                        "files": [
                            {
                                "filename": "train.parquet",
                                "s3_path": "s3://b/ns/repo/main/default/train/h_same/train.parquet",
                                "content_hash": "h_same",
                                "size_bytes": 100,
                                "type": "parquet",
                            }
                        ],
                        "num_rows": 100,
                    }
                ],
            }
        ]
    )

    payload = UploadCompleteRequest(
        branch="main",
        config_name="default_2",
        config=UploadConfigSingle(
            name="default_2",
            features={"text": {"dtype": "string"}},
            splits=[
                UploadSplitSingle(
                    name="train",
                    files=[
                        UploadFileInConfig(
                            filename="train.parquet",
                            s3_path="s3://b/ns/repo/main/default_2/train/h_same/train.parquet",
                            content_hash="h_same",
                            size_bytes=100,
                            type="parquet",
                        ),
                    ],
                    num_rows=100,
                ),
            ],
        ),
        file_statuses=[UploadFileStatus(content_hash="h_same", status="success")],
    )

    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "get_by_id",
        AsyncMock(return_value=task),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_branch",
        AsyncMock(return_value=latest_version),
    )
    monkeypatch.setattr(
        VersionUploadTaskRepository,
        "update_by_id",
        AsyncMock(),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "create",
        AsyncMock(),
    )

    with pytest.raises(AppException) as exc_info:
        await service.complete_upload("ns", "repo", 1, payload)

    assert exc_info.value.status_code == 400
    assert "distinct S3 paths" in exc_info.value.message or "multiple distinct" in exc_info.value.message


@pytest.mark.asyncio
async def test_complete_upload_merges_second_subset_with_same_dedup_path(monkeypatch):
    """第二 subset 与第一 subset 同 content_hash、同 s3_path（去重复用）时 complete 成功。"""
    session = AsyncMock()
    service = DatasetUploadService(session)
    repo = _make_repo()
    task = _make_version_upload_task()
    task.id = 1
    shared = "s3://b/ns/repo/main/default/train/hdup/train.parquet"
    latest_version = MagicMock(spec=DatasetVersionTb)
    latest_version.all_configs = [
        {
            "name": "default",
            "features": {"text": {"dtype": "string"}},
            "splits": [
                {
                    "name": "train",
                    "files": [
                        {
                            "filename": "train.parquet",
                            "s3_path": shared,
                            "content_hash": "hdup",
                            "size_bytes": 50,
                            "type": "parquet",
                        }
                    ],
                    "num_rows": 10,
                }
            ],
            "num_rows": 10,
        }
    ]
    created_version = DatasetVersionTb(
        id=11,
        repo_id=1,
        version_seq="main-v0002",
        branch="main",
        all_configs=[],
        current_config="default_2",
        metadata_json=None,
        size_bytes=50,
        created_by=None,
    )
    file_tasks = [_make_file_upload_task(1, "hdup", "pending")]

    monkeypatch.setattr(DatasetRepoRepository, "get_by_namespace_repo_name", AsyncMock(return_value=repo))
    monkeypatch.setattr(VersionUploadTaskRepository, "get_by_id", AsyncMock(side_effect=[task, _make_version_upload_task(status="success")]))
    monkeypatch.setattr(DatasetVersionTbRepository, "get_latest_by_branch", AsyncMock(return_value=latest_version))
    monkeypatch.setattr(DatasetVersionTbRepository, "create", AsyncMock(return_value=created_version))
    monkeypatch.setattr(FileUploadTaskRepository, "list_by_version_task_id", AsyncMock(return_value=file_tasks))
    monkeypatch.setattr(DataFileRepository, "get_by_repo_and_content_hash", AsyncMock(return_value=None))
    monkeypatch.setattr(DataFileRepository, "create_many", AsyncMock())
    monkeypatch.setattr(FileUploadTaskRepository, "update_many", AsyncMock())
    monkeypatch.setattr(VersionUploadTaskRepository, "update_by_id", AsyncMock())

    payload = UploadCompleteRequest(
        branch="main",
        config_name="default_2",
        config=UploadConfigSingle(
            name="default_2",
            features={"text": {"dtype": "string"}},
            splits=[
                UploadSplitSingle(
                    name="train",
                    files=[
                        UploadFileInConfig(
                            filename="train.parquet",
                            s3_path=shared,
                            content_hash="hdup",
                            size_bytes=50,
                            type="parquet",
                        ),
                    ],
                    num_rows=10,
                ),
            ],
        ),
        file_statuses=[UploadFileStatus(content_hash="hdup", status="success")],
    )
    response = await service.complete_upload("ns", "repo", 1, payload)
    assert response is not None
    assert response.version_seq == "main-v0002"


def test_cross_config_content_hash_conflict_message_when_two_configs_same_hash():
    msg = DatasetUploadService._cross_config_content_hash_conflict_message(
        [
            {
                "name": "default",
                "splits": [
                    {
                        "name": "train",
                        "files": [{"s3_path": "s3://b/a", "content_hash": "shared"}],
                    }
                ],
            },
            {
                "name": "default_2",
                "splits": [
                    {
                        "name": "train",
                        "files": [{"s3_path": "s3://b/b", "content_hash": "shared"}],
                    }
                ],
            },
        ]
    )
    assert msg is not None
    assert "shared" in msg and "s3://b/a" in msg and "s3://b/b" in msg


# --------------- _attach_studio_last_upload_to_metadata (static) ---------------


def test_attach_studio_last_upload_uses_split_name():
    md: dict = {}
    final = [{"name": "default", "splits": [{"name": "train"}, {"name": "test"}]}]
    DatasetUploadService._attach_studio_last_upload_to_metadata(
        md,
        final,
        "default",
        "test",
        {"name": "default", "splits": [{"name": "train"}]},
    )
    assert md.get("studio_last_upload_config") == "default"
    assert md.get("studio_last_upload_split") == "test"


def test_attach_studio_last_upload_last_incoming_split_when_no_split_name():
    md: dict = {}
    final = [{"name": "d", "splits": [{"name": "a"}, {"name": "z"}]}]
    DatasetUploadService._attach_studio_last_upload_to_metadata(
        md,
        final,
        "d",
        None,
        {"name": "d", "splits": [{"name": "a", "files": []}, {"name": "z", "files": []}]},
    )
    assert md.get("studio_last_upload_config") == "d"
    assert md.get("studio_last_upload_split") == "z"


def test_attach_studio_last_upload_falls_back_to_last_merged_config():
    md: dict = {}
    final = [
        {"name": "a", "splits": [{"name": "t"}]},
        {"name": "b", "splits": [{"name": "x"}]},
    ]
    DatasetUploadService._attach_studio_last_upload_to_metadata(
        md,
        final,
        "nonexistent",
        None,
        {"name": "nonexistent", "splits": [{"name": "z"}]},
    )
    assert md.get("studio_last_upload_config") == "b"
    assert md.get("studio_last_upload_split") == "x"


# --------------- _merge_all_configs (static) ---------------


def test_merge_all_configs_no_latest():
    """无最新版本时返回仅含当前 config 的数组"""
    merged = DatasetUploadService._merge_all_configs(
        None,
        {"name": "default", "splits": [{"name": "train", "files": []}]},
        "default",
        None,
    )
    assert len(merged) == 1
    assert merged[0]["name"] == "default"


def test_merge_all_configs_new_config_appended():
    """新 config 名时追加到 all_configs"""
    latest = [{"name": "default", "splits": []}]
    incoming = {"name": "mrpc", "splits": []}
    merged = DatasetUploadService._merge_all_configs(latest, incoming, "mrpc", None)
    assert len(merged) == 2
    assert merged[0]["name"] == "default"
    assert merged[1]["name"] == "mrpc"


def test_merge_all_configs_replace_split_when_split_name_given():
    """指定 split_name 时只替换该 config 下对应 split"""
    latest = [
        {
            "name": "default",
            "features": {"a": 1},
            "splits": [
                {"name": "train", "files": []},
                {"name": "validation", "files": []},
            ],
        }
    ]
    incoming = {
        "name": "default",
        "features": {"a": 1},
        "splits": [
            {"name": "validation", "files": [{"filename": "v.parquet", "s3_path": "s3://x", "content_hash": "h", "size_bytes": 1}]},
        ],
    }
    merged = DatasetUploadService._merge_all_configs(
        latest, incoming, "default", "validation"
    )
    assert len(merged) == 1
    assert len(merged[0]["splits"]) == 2
    names = [s["name"] for s in merged[0]["splits"]]
    assert "train" in names
    assert "validation" in names
    val_split = next(s for s in merged[0]["splits"] if s["name"] == "validation")
    assert len(val_split["files"]) == 1
    assert val_split["files"][0]["filename"] == "v.parquet"


def test_merge_all_configs_preserves_num_rows():
    """合并时保留 incoming 中的 num_rows（替换 split 或整个 config）"""
    # 替换指定 split 时，incoming 的 split 带 num_rows 应写入合并结果
    latest = [
        {
            "name": "default",
            "splits": [
                {"name": "train", "files": []},
                {"name": "validation", "files": []},
            ],
        }
    ]
    incoming = {
        "name": "default",
        "splits": [
            {"name": "validation", "files": [], "num_rows": 200},
        ],
    }
    merged = DatasetUploadService._merge_all_configs(
        latest, incoming, "default", "validation"
    )
    val_split = next(s for s in merged[0]["splits"] if s["name"] == "validation")
    assert val_split.get("num_rows") == 200

    # 替换整个 config 时，incoming 的 split 带 num_rows 应写入合并结果
    latest2 = [{"name": "default", "splits": [{"name": "train", "files": []}]}]
    incoming2 = {"name": "default", "splits": [{"name": "train", "files": [], "num_rows": 1000}]}
    merged2 = DatasetUploadService._merge_all_configs(
        latest2, incoming2, "default", None
    )
    assert merged2[0]["splits"][0].get("num_rows") == 1000


def test_merge_all_configs_replace_whole_config_when_no_split_name():
    """未指定 split_name 时替换整个同名 config"""
    latest = [{"name": "default", "splits": [{"name": "train", "files": []}]}]
    incoming = {"name": "default", "splits": [{"name": "validation", "files": []}]}
    merged = DatasetUploadService._merge_all_configs(latest, incoming, "default", None)
    assert len(merged) == 1
    assert len(merged[0]["splits"]) == 1
    assert merged[0]["splits"][0]["name"] == "validation"


def test_all_configs_equal_same():
    """合并结果与上一版本相同时返回 True"""
    a = [{"name": "default", "splits": [{"name": "train", "files": []}]}]
    b = [{"name": "default", "splits": [{"name": "train", "files": []}]}]
    assert DatasetUploadService._all_configs_equal(a, b) is True


def test_all_configs_equal_different_key_order():
    """键顺序不同但内容相同视为相等"""
    a = [{"name": "default", "splits": []}]
    b = [{"splits": [], "name": "default"}]
    assert DatasetUploadService._all_configs_equal(a, b) is True


def test_all_configs_equal_different():
    """内容不同返回 False"""
    a = [{"name": "default", "splits": []}]
    b = [{"name": "default", "splits": [{"name": "train", "files": []}]}]
    assert DatasetUploadService._all_configs_equal(a, b) is False
