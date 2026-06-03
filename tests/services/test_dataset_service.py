"""DatasetService 单元测试（get_dataset_config_info）"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.dataset_service import DatasetService


def _make_repo(
    repo_id: int = 1,
    namespace: str = "ns",
    repo_name: str = "repo",
):
    return DatasetRepo(
        id=repo_id,
        namespace=namespace,
        repo_name=repo_name,
        repo_description=None,
        private=False,
        created_by=None,
    )


def _make_version(
    repo_id: int = 1,
    version_seq: str = "main-v0001",
    all_configs: list = None,
    metadata_json: dict = None,
):
    if all_configs is None:
        all_configs = [
            {
                "name": "default",
                "description": "default config",
                "features": {"text": {"dtype": "string"}},
                "splits": [
                    {
                        "name": "train",
                        "num_examples": 100,
                        "files": [
                            {
                                "filename": "train.parquet",
                                "s3_path": "s3://b/ns/repo/main/default/train/h1/train.parquet",
                                "content_hash": "h1" * 32,
                                "size_bytes": 1000,
                                "type": "parquet",
                            }
                        ],
                    },
                    {
                        "name": "validation",
                        "num_examples": 20,
                        "files": [
                            {
                                "filename": "val.parquet",
                                "s3_path": "s3://b/ns/repo/main/default/validation/h2/val.parquet",
                                "content_hash": "h2" * 32,
                                "size_bytes": 200,
                                "type": "parquet",
                            }
                        ],
                    },
                ],
            }
        ]
    if metadata_json is None:
        metadata_json = {"parent_versions": {"0": "main-v0000"}}
    return MagicMock(
        spec=DatasetVersionTb,
        id=10,
        repo_id=repo_id,
        version_seq=version_seq,
        branch="main",
        all_configs=all_configs,
        metadata_json=metadata_json,
        current_config=None,
        size_bytes=None,
        commit_message=None,
        created_by=None,
    )


# --------------- get_dataset_config_info ---------------


@pytest.mark.asyncio
async def test_get_dataset_config_info_returns_none_when_repo_not_found(monkeypatch):
    """仓库不存在时返回 None"""
    session = AsyncMock()
    service = DatasetService(session)
    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=None),
    )
    result = await service.get_dataset_config_info("ns", "repo", "default", None)
    assert result is None


@pytest.mark.asyncio
async def test_get_dataset_config_info_returns_none_when_version_not_found(monkeypatch):
    """版本不存在时返回 None"""
    session = AsyncMock()
    service = DatasetService(session)
    repo = _make_repo()
    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_repo_id",
        AsyncMock(return_value=None),
    )
    result = await service.get_dataset_config_info("ns", "repo", "default", None)
    assert result is None


@pytest.mark.asyncio
async def test_get_dataset_config_info_returns_none_when_config_not_found(monkeypatch):
    """config 名称不存在时返回 None"""
    session = AsyncMock()
    service = DatasetService(session)
    repo = _make_repo()
    version = _make_version(all_configs=[{"name": "only_config", "splits": []}])
    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_repo_id",
        AsyncMock(return_value=version),
    )
    result = await service.get_dataset_config_info("ns", "repo", "default", None)
    assert result is None


@pytest.mark.asyncio
async def test_get_dataset_config_info_returns_config_with_splits_and_data_files(monkeypatch):
    """成功返回 config 信息，含 splits、data_files、metadata"""
    session = AsyncMock()
    service = DatasetService(session)
    repo = _make_repo()
    version = _make_version()
    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_repo_id",
        AsyncMock(return_value=version),
    )
    result = await service.get_dataset_config_info("ns", "repo", "default", None)
    assert result is not None
    assert result["description"] == "default config"
    assert result["features"] == {"text": {"dtype": "string"}}
    assert result["version_seq"] == "main-v0001"
    assert result["metadata"] == {"parent_versions": {"0": "main-v0000"}}
    assert len(result["splits"]) == 2
    train = next(s for s in result["splits"] if s["name"] == "train")
    assert train["num_bytes"] == 1000
    assert train["num_examples"] == 100
    assert len(train["data_files"]) == 1
    assert train["data_files"][0]["filename"] == "train.parquet"
    assert train["data_files"][0]["s3_path"] == "s3://b/ns/repo/main/default/train/h1/train.parquet"
    assert train["data_files"][0]["content_hash"] == "h1" * 32
    assert train["data_files"][0]["size_bytes"] == 1000
    assert train["data_files"][0]["type"] == "parquet"
    val = next(s for s in result["splits"] if s["name"] == "validation")
    assert val["num_bytes"] == 200
    assert len(val["data_files"]) == 1


@pytest.mark.asyncio
async def test_get_dataset_config_info_includes_energon_delivery_fields(monkeypatch):
    """config 上带有 delivery_meta 等字段时，get_dataset_config_info 应原样透出给 SDK。"""
    session = AsyncMock()
    service = DatasetService(session)
    repo = _make_repo()
    energon_cfg = {
        "name": "260116",
        "description": "energon subset",
        "features": {"text": {"dtype": "string"}},
        "delivery_meta": {"dataset_name": "batch_demo", "task_type": "caption"},
        "record_profile": "multimodal",
        "storage_format": "parquet",
        "verify_key": "batch_demo_caption",
        "delivery_blend_index": 0,
        "splits": [
            {
                "name": "train",
                "num_examples": 10,
                "files": [
                    {
                        "filename": "train.parquet",
                        "s3_path": "s3://b/ns/repo/main/260116/train/h1/train.parquet",
                        "content_hash": "h1" * 32,
                        "size_bytes": 500,
                        "type": "parquet",
                    }
                ],
            },
        ],
    }
    version = _make_version(all_configs=[energon_cfg])
    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_repo_id",
        AsyncMock(return_value=version),
    )
    result = await service.get_dataset_config_info("ns", "repo", "260116", None)
    assert result is not None
    assert result["delivery_meta"]["dataset_name"] == "batch_demo"
    assert result["record_profile"] == "multimodal"
    assert result["storage_format"] == "parquet"
    assert result["verify_key"] == "batch_demo_caption"
    assert result["delivery_blend_index"] == 0


@pytest.mark.asyncio
async def test_get_dataset_config_info_includes_schema_format_from_version(monkeypatch):
    """版本存在 schema_format 时（服务端自动解析），响应中应包含该字段"""
    session = AsyncMock()
    service = DatasetService(session)
    repo = _make_repo()
    version = _make_version()
    version.schema_format = "openai"
    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_latest_by_repo_id",
        AsyncMock(return_value=version),
    )
    result = await service.get_dataset_config_info("ns", "repo", "default", None)
    assert result is not None
    assert result.get("schema_format") == "openai"


@pytest.mark.asyncio
async def test_get_dataset_config_info_uses_revision_when_provided(monkeypatch):
    """传入 revision 时先按 version_seq 查版本"""
    session = AsyncMock()
    service = DatasetService(session)
    repo = _make_repo()
    version = _make_version(version_seq="main-v0002")
    monkeypatch.setattr(
        DatasetRepoRepository,
        "get_by_namespace_repo_name",
        AsyncMock(return_value=repo),
    )
    get_by_seq = AsyncMock(return_value=version)
    monkeypatch.setattr(
        DatasetVersionTbRepository,
        "get_by_repo_version_seq",
        get_by_seq,
    )
    result = await service.get_dataset_config_info("ns", "repo", "default", "main-v0002")
    assert result is not None
    assert result["version_seq"] == "main-v0002"
    get_by_seq.assert_called_once_with(1, "main-v0002")


