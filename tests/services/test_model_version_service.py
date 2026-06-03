from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.infra.config import settings
from app.infra.db.models.experiment import Experiment
from app.infra.db.models.experiment_run import ExperimentRun
from app.infra.db.models.framework import Framework
from app.infra.db.models.model_repo import ModelRepo
from app.infra.db.models.registered_model import RegisteredModel
from app.infra.db.models.model_version import ModelVersion
from app.repositories.experiment_run_repository import ExperimentRunRepository
from app.repositories.framework_repository import FrameworkRepository
from app.repositories.model_repo_repository import ModelRepoRepository
from app.repositories.model_version_repository import ModelVersionRepository
from app.repositories.registered_model_repository import RegisteredModelRepository
from app.schemas.experiment import ExperimentRunStatus, OutputModelResult, UpdateExperimentRunRequest
from app.schemas.model_version import (
    ModelLineage,
    ModelRegistrationPrepareUploadRequest,
    RegisterUploadedModelRequest,
)
from app.services.experiments.experiment_run_service import ExperimentRunService
from app.services.model_version_service import ModelVersionService
from app.routers.api.model_versions import (
    CreateModelRegistrationRequest,
    complete_model_upload,
    prepare_model_upload,
)


@pytest.mark.asyncio
async def test_list_model_versions_returns_registered_models(monkeypatch):
    session = AsyncMock()
    session.execute = AsyncMock(
        side_effect=[
            SimpleNamespace(
                scalars=lambda: [
                    ExperimentRun(
                        id=101,
                        experiment_id=201,
                        entrypoint_id=301,
                        experiment_run_name="run-1",
                    )
                ]
            ),
            SimpleNamespace(
                scalars=lambda: [
                    Experiment(
                        id=201,
                        experiment_name="exp-1",
                    )
                ]
            ),
            [],
        ]
    )

    monkeypatch.setattr(RegisteredModelRepository, "count_by_model_repo_id", AsyncMock(return_value=1))
    monkeypatch.setattr(
        RegisteredModelRepository,
        "list_by_model_repo_id_paginated",
        AsyncMock(return_value=[
            RegisteredModel(
                id=10,
                ais_project_id="100",
                model_repo_id=11,
                name="harmbench-cls",
                source_experiment_run_id=101,
                base_model_version_id=0,
                created_by="alice",
            )
        ]),
    )
    monkeypatch.setattr(
        ModelVersionRepository,
        "list_by_registered_model_ids",
        AsyncMock(return_value=[
            ModelVersion(
                id=1,
                registered_model_id=10,
                model_repo_id=11,
                experiment_run_id=101,
                model_name="harmbench-cls",
                model_format="huggingface",
                creator="alice",
                base_model_version_id=0,
                created_at=datetime(2026, 4, 24, 10, 0, 0),
            ),
            ModelVersion(
                id=2,
                registered_model_id=10,
                model_repo_id=11,
                experiment_run_id=101,
                model_name="harmbench-cls-megatron",
                model_format="megatron",
                checkpoint_step=10,
                creator="alice",
                base_model_version_id=0,
                created_at=datetime(2026, 4, 24, 9, 0, 0),
            ),
        ]),
    )
    monkeypatch.setattr(
        ModelVersionRepository,
        "get_by_ids",
        AsyncMock(return_value={}),
    )
    monkeypatch.setattr(
        FrameworkRepository,
        "get_by_ids",
        AsyncMock(
            return_value={
                301: Framework(
                    id=301,
                    framework_name="Megatron",
                    type="SFT",
                    version="v1",
                )
            }
        ),
    )

    service = ModelVersionService(session)
    response = await service.list_model_versions(model_repo_id=11)

    assert response.data.list[0].registered_model_name == "harmbench-cls"
    assert response.data.list[0].primary_version_id == 1
    assert response.data.list[0].checkpoint_step == 0
    assert [item.model_format for item in response.data.list[0].formats] == ["huggingface", "megatron"]
    assert [item.checkpoint_step for item in response.data.list[0].formats] == [0, 10]


@pytest.mark.asyncio
async def test_get_model_version_detail_includes_model_format(monkeypatch):
    session = AsyncMock()
    version = ModelVersion(
        id=1,
        model_repo_id=11,
        experiment_run_id=101,
        model_name="Megatron-Model",
        model_format="megatron",
        creator="alice",
        model_cfg={"megatron": {"tp": 4, "pp": 2}},
        created_at=datetime(2026, 4, 24, 10, 0, 0),
    )

    get_by_id = AsyncMock(side_effect=[version])
    monkeypatch.setattr(ModelVersionRepository, "get_by_id", get_by_id)
    monkeypatch.setattr(
        FrameworkRepository,
        "get_by_ids",
        AsyncMock(
            return_value={
                301: Framework(
                    id=301,
                    framework_name="Megatron",
                    type="SFT",
                    version="v1",
                )
            }
        ),
    )

    from app.repositories.experiment_run_repository import ExperimentRunRepository
    from app.repositories.experiment_repository import ExperimentRepository

    monkeypatch.setattr(
        ExperimentRunRepository,
        "get_by_id",
        AsyncMock(
            return_value=ExperimentRun(
                id=101,
                experiment_id=201,
                entrypoint_id=301,
                experiment_run_name="run-1",
            )
        ),
    )
    monkeypatch.setattr(
        ExperimentRepository,
        "get_by_id",
        AsyncMock(return_value=Experiment(id=201, experiment_name="exp-1")),
    )

    service = ModelVersionService(session)
    monkeypatch.setattr(
        service,
        "_build_lineage",
        AsyncMock(return_value=ModelLineage()),
    )

    response = await service.get_model_version_detail(model_repo_id=11, model_version_id=1)

    assert response.data is not None
    assert response.data.model_format == "megatron"


def test_create_model_registration_request_accepts_model_format():
    request = CreateModelRegistrationRequest(
        hf_repo_id="Qwen/Qwen3-8B",
        version_name="v1",
        model_format="megatron",
    )

    assert request.model_format == "megatron"


@pytest.mark.asyncio
async def test_prepare_model_upload_by_model_type(monkeypatch):
    session = AsyncMock()
    source_version = ModelVersion(
        id=1,
        ais_project_id="100476",
        ais_model_id="39614",
        model_repo_id=11,
        model_name="Qwen3-8B",
        model_version="base",
        creator="alice",
    )
    repo = ModelRepo(
        id=11,
        ais_project_id="100476",
        ais_model_repo_id="39614",
        model_repo_name="Qwen3-8B",
    )
    monkeypatch.setattr(
        ModelVersionRepository,
        "get_latest_by_model_name",
        AsyncMock(return_value=source_version),
    )
    monkeypatch.setattr(ModelRepoRepository, "get_by_id", AsyncMock(return_value=repo))

    response = await prepare_model_upload(
        ModelRegistrationPrepareUploadRequest(
            model_type="Qwen3-8B",
            ais_project_id="100476",
        ),
        session=session,
    )

    assert response.data.model_repo_id == 11
    assert response.data.ais_model_id == "39614"
    assert response.data.canonical_model_type == "Qwen3-8B"
    assert response.data.ais_email == settings.ais_cli_email
    assert response.data.ais_token == settings.ais_cli_token
    assert response.data.ais_host == settings.ais_cli_host


@pytest.mark.asyncio
async def test_complete_model_upload_creates_registered_model_and_version(monkeypatch):
    session = AsyncMock()
    repo = ModelRepo(
        id=11,
        ais_project_id="100476",
        ais_model_repo_id="39614",
        model_repo_name="Qwen3-8B",
    )
    registered_model = RegisteredModel(
        id=77,
        ais_project_id="100476",
        model_repo_id=11,
        name="qwen3-8b-local",
        source_experiment_run_id=0,
        base_model_version_id=0,
        checkpoint_step=0,
        created_by="alice",
    )

    monkeypatch.setattr(ModelRepoRepository, "get_by_id", AsyncMock(return_value=repo))
    monkeypatch.setattr(ModelVersionRepository, "get_by_ais_model_version", AsyncMock(return_value=None))
    monkeypatch.setattr(
        RegisteredModelRepository,
        "get_or_create_for_output_model",
        AsyncMock(return_value=registered_model),
    )

    created_versions = []

    async def create_model_version(model_version):
        model_version.id = 88
        created_versions.append(model_version)
        return model_version

    monkeypatch.setattr(ModelVersionRepository, "create", AsyncMock(side_effect=create_model_version))

    response = await complete_model_upload(
        RegisterUploadedModelRequest(
            model_repo_id=11,
            ais_model_version_id="66460",
            version_name="qwen3-8b-local",
            model_path="/tmp/qwen3",
            creator="alice",
            model_cfg={"architectures": ["Qwen3ForCausalLM"]},
        ),
        session=session,
    )

    assert response.data.model_repo_id == 11
    assert response.data.registered_model_id == 77
    assert response.data.model_version_id == 88
    assert response.data.ais_model_id == "39614"
    assert response.data.created is True
    assert created_versions[0].model_cfg == {"architectures": ["Qwen3ForCausalLM"]}
    assert created_versions[0].model_path == "/tmp/qwen3"


@pytest.mark.asyncio
async def test_create_output_models_groups_registered_models_by_checkpoint(monkeypatch):
    run = ExperimentRun(
        id=101,
        ais_project_id="100",
        creator="alice",
        base_model_snapshot='[{"id": 7, "name": "base", "model_repo_id": 11, "model_repo_name": "repo"}]',
        output_model_snapshot='[{"name": "run-output"}]',
    )

    monkeypatch.setattr(ExperimentRunRepository, "get_by_id", AsyncMock(return_value=run))
    update_run = AsyncMock()
    monkeypatch.setattr(ExperimentRunRepository, "update_by_id", update_run)

    async def get_or_create_registered_model(**kwargs):
        registered_model_id = 10 if kwargs["name"] == "run-output" else 11
        return RegisteredModel(
            id=registered_model_id,
            ais_project_id=kwargs["ais_project_id"],
            model_repo_id=kwargs["model_repo_id"],
            name=kwargs["name"],
            source_experiment_run_id=kwargs["source_experiment_run_id"],
            base_model_version_id=kwargs["base_model_version_id"],
            checkpoint_step=kwargs["checkpoint_step"],
            created_by=kwargs["created_by"],
        )

    get_or_create = AsyncMock(side_effect=get_or_create_registered_model)
    monkeypatch.setattr(RegisteredModelRepository, "get_or_create_for_output_model", get_or_create)

    created_versions = []

    async def create_model_version(model_version):
        model_version.id = len(created_versions) + 1
        created_versions.append(model_version)
        return model_version

    monkeypatch.setattr(ModelVersionRepository, "create", AsyncMock(side_effect=create_model_version))

    payload = UpdateExperimentRunRequest(
        status=ExperimentRunStatus.COMPLETED,
        output_models=[
            OutputModelResult(
                ais_model_id="model",
                ais_model_version="hf-final",
                checkpoint_step=0,
                model_format="huggingface",
            ),
            OutputModelResult(
                ais_model_id="model",
                ais_model_version="mg-final",
                checkpoint_step=0,
                model_format="megatron",
            ),
            OutputModelResult(
                ais_model_id="model",
                ais_model_version="hf-step1000",
                checkpoint_step=1000,
                model_format="huggingface",
            ),
        ],
    )

    service = ExperimentRunService(AsyncMock())
    await service._create_output_models(run.id, payload)

    assert [call.kwargs["name"] for call in get_or_create.call_args_list] == [
        "run-output",
        "run-output-step1000",
    ]
    assert [call.kwargs["checkpoint_step"] for call in get_or_create.call_args_list] == [0, 1000]
    assert [version.registered_model_id for version in created_versions] == [10, 10, 11]
    assert [version.model_name for version in created_versions] == [
        "run-output",
        "run-output",
        "run-output-step1000",
    ]
    snapshot = update_run.call_args.args[1]["output_model_snapshot"]
    assert '"registered_model_id": 10' in snapshot
