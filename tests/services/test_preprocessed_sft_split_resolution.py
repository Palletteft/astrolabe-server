from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import app.services.experiments.experiment_run_service as experiment_run_service
from app.schemas.experiment import CreateExperimentRunRequest, DatasetInfo
from app.services.experiments.experiment_run_service import (
    ExperimentRunService,
    _hash_sft_merged_cache_source_payload,
    _resolve_preprocessed_sft_split_name,
)


def test_resolve_preprocessed_sft_split_prefers_train():
    assert _resolve_preprocessed_sft_split_name([
        {"name": "validation"},
        {"name": "train"},
        {"name": "test"},
    ]) == "train"


def test_resolve_preprocessed_sft_split_uses_first_without_train():
    assert _resolve_preprocessed_sft_split_name([
        {"name": "dev"},
        {"name": "test"},
    ]) == "dev"


def test_resolve_preprocessed_sft_split_empty_or_invalid():
    assert _resolve_preprocessed_sft_split_name([]) is None
    assert _resolve_preprocessed_sft_split_name([None, "train"]) is None
    assert _resolve_preprocessed_sft_split_name(None) is None


@pytest.mark.asyncio
async def test_build_dataset_list_uses_train_split_for_preprocessed_cache(monkeypatch):
    version = SimpleNamespace(
        schema_format="openai",
        all_configs=[
            {
                "name": "head1000",
                "splits": [
                    {"name": "validation"},
                    {"name": "train"},
                    {"name": "test"},
                ],
            }
        ],
        preprocess_artifacts={
            "qwen3:seq4096:head1000:train": {
                "artifact_kind": "compass_sft_l1_cache",
                "status": "ready",
                "config_name": "head1000",
                "split_name": "train",
                "tokenizer_preset": "qwen3",
                "tokenizer_family": "qwen3",
                "seq_length": 4096,
                "bin_path": "s3://bucket/tokenized.bin",
                "idx_path": "s3://bucket/tokenized.idx",
                "done_path": "s3://bucket/compass_tokenized.done",
            }
        },
    )
    repo = SimpleNamespace(namespace="yuanrong.liu")

    class FakeDatasetVersionRepo:
        def __init__(self, session):
            self.session = session

        async def get_by_repo_version_seq(self, repo_id, version_seq):
            return version

    class FakeDatasetRepoRepo:
        def __init__(self, session):
            self.session = session

        async def get_by_id(self, repo_id):
            return repo

    monkeypatch.setattr(
        experiment_run_service,
        "DatasetVersionTbRepository",
        FakeDatasetVersionRepo,
    )
    monkeypatch.setattr(
        experiment_run_service,
        "DatasetRepoRepository",
        FakeDatasetRepoRepo,
    )

    payload = CreateExperimentRunRequest(
        ais_project_id="100476",
        ais_experiment_id="351525",
        framework="megatron",
        task_type="SFT",
        entry_point_reversion="main",
        creator="tester@example.com",
        run_name="test-run",
        dataset_list=[
            DatasetInfo(
                repo_id=526,
                repo_name="yuanrong.liu/test_env_sft_data",
                version="main-v0001",
                configs=["head1000"],
            )
        ],
    )

    service = ExperimentRunService(session=None)  # type: ignore[arg-type]
    dataset_list_json = await service._build_dataset_list_json(
        payload,
        {
            "tokenizer_family": "qwen3",
            "seq_length": 4096,
        },
    )

    rows = json.loads(dataset_list_json or "[]")
    assert rows[0]["resolved_split"] == "train"
    assert rows[0]["preprocess_artifact"]["split_name"] == "train"


@pytest.mark.asyncio
async def test_build_sft_merged_cache_descriptor_for_multiple_sources(monkeypatch):
    versions = {
        526: SimpleNamespace(
            schema_format="openai",
            all_configs=[
                {
                    "name": "head1000",
                    "splits": [
                        {"name": "validation", "files": [{"s3_path": "s3://bucket/a/val.parquet", "size_bytes": 10}]},
                        {
                            "name": "train",
                            "files": [
                                {
                                    "s3_path": "s3://bucket/a/train.parquet",
                                    "size_bytes": 100,
                                    "content_hash": "hash-a",
                                }
                            ],
                        },
                    ],
                }
            ],
        ),
        527: SimpleNamespace(
            schema_format="sharegpt",
            all_configs=[
                {
                    "name": "default",
                    "splits": [
                        {
                            "name": "dev",
                            "files": [
                                {
                                    "s3_path": "s3://bucket/b/dev.parquet",
                                    "size_bytes": 200,
                                    "content_hash": "hash-b",
                                }
                            ],
                        },
                        {"name": "test", "files": [{"s3_path": "s3://bucket/b/test.parquet", "size_bytes": 20}]},
                    ],
                }
            ],
        ),
    }
    repos = {
        526: SimpleNamespace(namespace="yuanrong.liu", repo_name="test_env_sft_data"),
        527: SimpleNamespace(namespace="xiaowen", repo_name="gateway_qa"),
    }

    class FakeDatasetVersionRepo:
        def __init__(self, session):
            self.session = session

        async def get_by_repo_version_seq(self, repo_id, version_seq):
            return versions[int(repo_id)]

    class FakeDatasetRepoRepo:
        def __init__(self, session):
            self.session = session

        async def get_by_id(self, repo_id):
            return repos[int(repo_id)]

    monkeypatch.setattr(experiment_run_service, "DatasetVersionTbRepository", FakeDatasetVersionRepo)
    monkeypatch.setattr(experiment_run_service, "DatasetRepoRepository", FakeDatasetRepoRepo)

    payload = CreateExperimentRunRequest(
        ais_project_id="100476",
        ais_experiment_id="351525",
        framework="megatron",
        task_type="SFT",
        entry_point_reversion="main",
        creator="tester@example.com",
        run_name="test-run",
        dataset_list=[
            DatasetInfo(
                repo_id=526,
                repo_name="yuanrong.liu/test_env_sft_data",
                version="main-v0001",
                configs=["head1000"],
            ),
            DatasetInfo(
                repo_id=527,
                repo_name="xiaowen/gateway_qa",
                version="main-v0002",
                configs=["default"],
            ),
        ],
    )

    service = ExperimentRunService(session=None)  # type: ignore[arg-type]
    descriptor = await service._build_sft_merged_cache_descriptor(
        payload,
        {"tokenizer_family": "qwen3", "seq_length": 4096},
    )

    assert descriptor is not None
    assert descriptor["cache_kind"] == "merged_sft_l1_cache"
    assert descriptor["source_count"] == 2
    assert descriptor["tokenizer_family"] == "qwen3"
    assert descriptor["seq_length"] == 4096
    assert descriptor["s3_prefix"].startswith("_preprocess_cache/sft_l1/merged/v1/qwen3/seq4096/")
    assert descriptor["sources"][0]["resolved_split"] == "train"
    assert descriptor["sources"][1]["resolved_split"] == "dev"
    assert descriptor["sources"][0]["files"][0]["content_hash"] == "hash-a"


@pytest.mark.asyncio
async def test_sft_merged_cache_descriptor_skips_single_source(monkeypatch):
    version = SimpleNamespace(
        schema_format="openai",
        all_configs=[
            {
                "name": "head1000",
                "splits": [
                    {
                        "name": "train",
                        "files": [{"s3_path": "s3://bucket/a/train.parquet", "size_bytes": 100}],
                    }
                ],
            }
        ],
    )
    repo = SimpleNamespace(namespace="yuanrong.liu", repo_name="test_env_sft_data")

    class FakeDatasetVersionRepo:
        def __init__(self, session):
            self.session = session

        async def get_by_repo_version_seq(self, repo_id, version_seq):
            return version

    class FakeDatasetRepoRepo:
        def __init__(self, session):
            self.session = session

        async def get_by_id(self, repo_id):
            return repo

    monkeypatch.setattr(experiment_run_service, "DatasetVersionTbRepository", FakeDatasetVersionRepo)
    monkeypatch.setattr(experiment_run_service, "DatasetRepoRepository", FakeDatasetRepoRepo)

    payload = CreateExperimentRunRequest(
        ais_project_id="100476",
        ais_experiment_id="351525",
        framework="megatron",
        task_type="SFT",
        entry_point_reversion="main",
        creator="tester@example.com",
        run_name="test-run",
        dataset_list=[
            DatasetInfo(
                repo_id=526,
                repo_name="yuanrong.liu/test_env_sft_data",
                version="main-v0001",
                configs=["head1000"],
            )
        ],
    )

    service = ExperimentRunService(session=None)  # type: ignore[arg-type]
    descriptor = await service._build_sft_merged_cache_descriptor(
        payload,
        {"tokenizer_family": "qwen3", "seq_length": 4096},
    )

    assert descriptor is None


def test_sft_merged_cache_source_hash_is_stable_and_sensitive():
    base_payload = {
        "cache_kind": "merged_sft_l1_cache",
        "version": "v1",
        "tokenizer_family": "qwen3",
        "seq_length": 4096,
        "sources": [
            {"repo_id": 1, "config_name": "a", "resolved_split": "train", "files": [{"s3_path": "s3://b/a"}]},
            {"repo_id": 2, "config_name": "b", "resolved_split": "train", "files": [{"s3_path": "s3://b/b"}]},
        ],
    }
    same_payload = json.loads(json.dumps(base_payload))
    reordered_payload = dict(base_payload)
    reordered_payload["sources"] = list(reversed(base_payload["sources"]))
    seq_changed_payload = dict(base_payload)
    seq_changed_payload["seq_length"] = 8192

    assert _hash_sft_merged_cache_source_payload(base_payload) == _hash_sft_merged_cache_source_payload(same_payload)
    assert _hash_sft_merged_cache_source_payload(base_payload) != _hash_sft_merged_cache_source_payload(reordered_payload)
    assert _hash_sft_merged_cache_source_payload(base_payload) != _hash_sft_merged_cache_source_payload(seq_changed_payload)
