"""Unit tests for AIS sync service (run_sync_to_ais)."""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.infra.db.models.dataset_repo import DatasetRepo
from app.infra.db.models.dataset_version_tb import DatasetVersionTb
from app.infra.db.models.compass_admin_ais_repo_mapping import DsAisRepoMapping
from app.infra.db.models.compass_admin_ais_version_commit_mapping import DsAisVersionCommitMapping
from app.services.dataset.ais_sync_service import run_sync_to_ais


def _make_repo(repo_id: int = 1, namespace: str = "ns", repo_name: str = "repo", description: str = ""):
    return MagicMock(
        spec=DatasetRepo,
        id=repo_id,
        namespace=namespace,
        repo_name=repo_name,
        repo_description=description,
    )


def _make_version(repo_id: int = 1, version_seq: str = "main-v0001", branch: str = "main", commit_message: str = "msg"):
    return MagicMock(
        spec=DatasetVersionTb,
        repo_id=repo_id,
        version_seq=version_seq,
        branch=branch,
        commit_message=commit_message,
    )


def _make_repo_mapping(repo_id: int = 1, ais_project_id: int = 123, ais_dataset_id: int = 692, mapping_id: int = 10):
    return MagicMock(
        spec=DsAisRepoMapping,
        id=mapping_id,
        repo_id=repo_id,
        ais_project_id=ais_project_id,
        ais_dataset_id=ais_dataset_id,
    )


def _make_commit_mapping(
    id: int = 1,
    repo_id: int = 1,
    version_seq: str = "main-v0001",
    ais_commit_id: str = "abc",
    ais_sync_status: str = "success",
):
    return MagicMock(
        spec=DsAisVersionCommitMapping,
        id=id,
        repo_id=repo_id,
        version_seq=version_seq,
        ais_commit_id=ais_commit_id,
        ais_sync_status=ais_sync_status,
    )


@pytest.mark.asyncio
async def test_run_sync_to_ais_returns_early_when_repo_not_found(monkeypatch):
    session = AsyncMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()

    repo_repo = MagicMock()
    repo_repo.get_by_id = AsyncMock(return_value=None)
    version_repo = MagicMock()
    repo_mapping_repo = MagicMock()
    commit_mapping_repo = MagicMock()

    def get_repo_repo(s):
        return repo_repo
    def get_version_repo(s):
        return version_repo
    def get_repo_mapping_repo(s):
        return repo_mapping_repo
    def get_commit_mapping_repo(s):
        return commit_mapping_repo

    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DatasetRepoRepository",
        lambda s: repo_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DatasetVersionTbRepository",
        lambda s: version_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DsAisRepoMappingRepository",
        lambda s: repo_mapping_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DsAisVersionCommitMappingRepository",
        lambda s: commit_mapping_repo,
    )

    await run_sync_to_ais(session, repo_id=999, version_seq="v1", project_id=123)

    repo_repo.get_by_id.assert_called_once_with(999)
    version_repo.get_by_repo_version_seq.assert_not_called()


@pytest.mark.asyncio
async def test_run_sync_to_ais_returns_early_when_version_not_found(monkeypatch):
    session = AsyncMock()
    repo_repo = MagicMock()
    repo_repo.get_by_id = AsyncMock(return_value=_make_repo())
    version_repo = MagicMock()
    version_repo.get_by_repo_version_seq = AsyncMock(return_value=None)
    repo_mapping_repo = MagicMock()
    commit_mapping_repo = MagicMock()

    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DatasetRepoRepository",
        lambda s: repo_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DatasetVersionTbRepository",
        lambda s: version_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DsAisRepoMappingRepository",
        lambda s: repo_mapping_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DsAisVersionCommitMappingRepository",
        lambda s: commit_mapping_repo,
    )

    await run_sync_to_ais(session, repo_id=1, version_seq="v1", project_id=123)

    version_repo.get_by_repo_version_seq.assert_called_once_with(1, "v1")
    repo_mapping_repo.get_by_repo_and_project.assert_not_called()


@pytest.mark.asyncio
async def test_run_sync_to_ais_skips_when_commit_mapping_exists_and_success(monkeypatch):
    session = AsyncMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()

    repo_repo = MagicMock()
    repo_repo.get_by_id = AsyncMock(return_value=_make_repo())
    version_repo = MagicMock()
    version_repo.get_by_repo_version_seq = AsyncMock(return_value=_make_version())
    repo_mapping_repo = MagicMock()
    repo_mapping = _make_repo_mapping(ais_dataset_id=692)
    repo_mapping_repo.get_by_repo_and_project = AsyncMock(return_value=repo_mapping)
    commit_mapping_repo = MagicMock()
    commit_mapping = _make_commit_mapping(ais_sync_status="success")
    commit_mapping_repo.get_by_repo_version_ais_dataset = AsyncMock(return_value=commit_mapping)

    mock_client_class = MagicMock()
    create_dataset_mock = AsyncMock()
    mock_client_class.return_value.create_dataset = create_dataset_mock

    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DatasetRepoRepository",
        lambda s: repo_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DatasetVersionTbRepository",
        lambda s: version_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DsAisRepoMappingRepository",
        lambda s: repo_mapping_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DsAisVersionCommitMappingRepository",
        lambda s: commit_mapping_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.AisDatasetClient",
        mock_client_class,
    )

    await run_sync_to_ais(session, repo_id=1, version_seq="main-v0001", project_id=123)

    create_dataset_mock.assert_not_called()
    repo_mapping_repo.create.assert_not_called()
    commit_mapping_repo.create_commit_mapping.assert_not_called()


@pytest.mark.asyncio
async def test_run_sync_to_ais_creates_dataset_and_commit_when_no_mappings(monkeypatch):
    session = AsyncMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()

    repo_repo = MagicMock()
    repo_repo.get_by_id = AsyncMock(return_value=_make_repo(namespace="ns", repo_name="repo"))
    version_repo = MagicMock()
    version_repo.get_by_repo_version_seq = AsyncMock(
        return_value=_make_version(version_seq="main-v0001", branch="main", commit_message="msg")
    )
    repo_mapping_repo = MagicMock()
    repo_mapping_repo.get_by_repo_and_project = AsyncMock(return_value=None)
    new_repo_mapping = _make_repo_mapping(ais_dataset_id=692, mapping_id=10)
    repo_mapping_repo.create = AsyncMock(return_value=new_repo_mapping)

    commit_mapping_repo = MagicMock()
    commit_mapping_repo.get_by_repo_version_ais_dataset = AsyncMock(return_value=None)
    new_commit_mapping = _make_commit_mapping(id=20, ais_commit_id="cid123", ais_sync_status="running")
    commit_mapping_repo.create_commit_mapping = AsyncMock(return_value=new_commit_mapping)
    commit_mapping_repo.update_status_progress = AsyncMock()

    mock_client = MagicMock()
    mock_client.create_dataset = AsyncMock(return_value=692)
    mock_client.create_commit = AsyncMock(return_value="cid123")
    mock_client.get_commit_detail = AsyncMock(return_value={"state": 3, "progress": 100})
    mock_client_class = MagicMock(return_value=mock_client)

    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DatasetRepoRepository",
        lambda s: repo_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DatasetVersionTbRepository",
        lambda s: version_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DsAisRepoMappingRepository",
        lambda s: repo_mapping_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.DsAisVersionCommitMappingRepository",
        lambda s: commit_mapping_repo,
    )
    monkeypatch.setattr(
        "app.services.dataset.ais_sync_service.AisDatasetClient",
        mock_client_class,
    )

    await run_sync_to_ais(session, repo_id=1, version_seq="main-v0001", project_id=123)

    mock_client.create_dataset.assert_called_once()
    call_kw = mock_client.create_dataset.call_args.kwargs
    assert call_kw["name"] == "ns-repo"
    assert call_kw["project_id"] == 123

    repo_mapping_repo.create.assert_called_once_with(
        repo_id=1,
        ais_project_id=123,
        ais_dataset_id=692,
    )

    mock_client.create_commit.assert_called_once()
    assert mock_client.create_commit.call_args.kwargs["did"] == 692
    assert "s3://" in mock_client.create_commit.call_args.kwargs["dataset_dir"]
    assert "ns/repo/main" in mock_client.create_commit.call_args.kwargs["dataset_dir"]

    commit_mapping_repo.create_commit_mapping.assert_called_once()
    assert commit_mapping_repo.create_commit_mapping.call_args.kwargs["ais_commit_id"] == "cid123"

    mock_client.get_commit_detail.assert_called()
    commit_mapping_repo.update_status_progress.assert_called()
    session.commit.assert_called()
