"""针对 router 分组鉴权的 API 测试。

验证：
1. no_auth 分组：完全免认证，不需要 Bearer token
2. token_required 分组：需要 Bearer token，缺少时返回 403
3. token_required 鉴权通过后，request.state.auth_requestor 可传递到业务层
"""

import base64
import os
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


os.environ.setdefault("TESTING", "1")


@pytest.fixture
async def client() -> AsyncClient:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture(autouse=True)
async def _dispose_engine_after_test():
    yield
    from app.infra.db.database import engine

    await engine.dispose()


def _disable_testing_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TESTING", raising=False)


def _mock_bearer_auth_backend(
    monkeypatch: pytest.MonkeyPatch,
    *,
    requestor: str = "router-grouping@test.com",
    ais_project_id: int = 123,
) -> None:
    import app.core.auth_dependencies as auth_deps

    class FakeSession:
        async def commit(self) -> None:
            return None

    class FakeSessionContext:
        async def __aenter__(self) -> FakeSession:
            return FakeSession()

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            return False

    class FakeAuthRepository:
        def __init__(self, session) -> None:
            self.session = session

        async def get_by_api_key(self, token: str):
            if token == "valid-token":
                return SimpleNamespace(
                    id=1,
                    requestor=requestor,
                    ais_project_id=ais_project_id,
                )
            return None

        async def update_last_used_at(self, auth_id: int) -> None:
            return None

    monkeypatch.setattr(auth_deps, "AsyncSessionLocal", FakeSessionContext)
    monkeypatch.setattr(auth_deps, "AuthRepository", FakeAuthRepository)


@pytest.mark.asyncio
async def test_public_dataset_sync_status_does_not_require_bearer(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """no_auth 分组: sync-status 完全免认证，无 Bearer 也应进入业务逻辑，而不是被 403 拦截。"""
    _disable_testing_bypass(monkeypatch)

    response = await client.get(
        "/api/datasets/nonexistent/repo/versions/main-v0001/sync-status",
        params={"project_id": 123},
    )

    assert response.status_code == 404
    assert response.json()["error"] == "Dataset not found"


@pytest.mark.asyncio
async def test_protected_dataset_upload_requires_bearer(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """token_required 分组: 创建上传任务缺少 Bearer 时应返回 403。"""
    _disable_testing_bypass(monkeypatch)

    payload = {
        "config_name": "default",
        "files": [
            {
                "content_hash": "a" * 64,
                "filename": "train.parquet",
                "size_bytes": 1,
            }
        ],
    }
    response = await client.post("/api/datasets/ns/repo/uploads", json=payload)

    assert response.status_code == 403
    assert response.json()["error"] == "Missing Compass Api Key"


@pytest.mark.asyncio
async def test_protected_dataset_upload_with_valid_bearer_passes_requestor(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """token_required 分组: Bearer 通过后，request.state.auth_requestor 应传递给业务层。"""
    _disable_testing_bypass(monkeypatch)
    _mock_bearer_auth_backend(monkeypatch, requestor="owner@test.com", ais_project_id=123)

    from app.services.dataset.upload_service import DatasetUploadService

    captured: dict[str, str | None] = {}

    async def fake_create_upload_task(self, namespace, repo, payload, created_by=None):
        captured["namespace"] = namespace
        captured["repo"] = repo
        captured["created_by"] = created_by
        return {
            "task_id": 1,
            "version_seq": "main-v0001",
            "branch": "main",
            "config_name": payload.config_name,
            "file_tasks": [
                {
                    "content_hash": payload.files[0].content_hash,
                    "filename": payload.files[0].filename,
                    "status": "pending",
                    "s3_path": "s3://bucket/key",
                }
            ],
        }

    monkeypatch.setattr(DatasetUploadService, "create_upload_task", fake_create_upload_task)

    payload = {
        "config_name": "default",
        "files": [
            {
                "content_hash": "b" * 64,
                "filename": "train.parquet",
                "size_bytes": 1,
            }
        ],
    }
    response = await client.post(
        "/api/datasets/ns/repo/uploads",
        json=payload,
        headers={"Authorization": "Bearer valid-token"},
    )

    assert response.status_code == 200
    assert response.json()["task_id"] == 1
    assert captured == {
        "namespace": "ns",
        "repo": "repo",
        "created_by": "owner@test.com",
    }


@pytest.mark.asyncio
async def test_protected_dataset_upload_accepts_wandb_basic_auth(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """token_required 分组: 兼容 W&B SDK 的 Basic Auth，password 仍使用 Compass API key。"""
    _disable_testing_bypass(monkeypatch)
    _mock_bearer_auth_backend(monkeypatch, requestor="wandb@test.com", ais_project_id=123)

    from app.services.dataset.upload_service import DatasetUploadService

    captured: dict[str, str | None] = {}

    async def fake_create_upload_task(self, namespace, repo, payload, created_by=None):
        captured["created_by"] = created_by
        return {
            "task_id": 2,
            "version_seq": "main-v0001",
            "branch": "main",
            "config_name": payload.config_name,
            "file_tasks": [],
        }

    monkeypatch.setattr(DatasetUploadService, "create_upload_task", fake_create_upload_task)

    encoded = base64.b64encode(b"api:valid-token").decode("ascii")
    response = await client.post(
        "/api/datasets/ns/repo/uploads",
        json={"config_name": "default", "files": []},
        headers={"Authorization": f"Basic {encoded}"},
    )

    assert response.status_code == 200
    assert response.json()["task_id"] == 2
    assert captured["created_by"] == "wandb@test.com"


@pytest.mark.asyncio
async def test_protected_append_upload_file_requires_bearer(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """token_required 分组: 追加上传文件接口缺少 Bearer 时应返回 403。"""
    _disable_testing_bypass(monkeypatch)

    payload = {
        "config_name": "default",
        "split_name": "train",
        "content_hash": "c" * 64,
        "filename": "train-00000.parquet",
        "size_bytes": 1,
    }
    response = await client.post("/api/datasets/ns/repo/uploads/1/files", json=payload)

    assert response.status_code == 403
    assert response.json()["error"] == "Missing Compass Api Key"


@pytest.mark.asyncio
async def test_wandb_graphql_requires_token(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W&B SDK 兼容入口属于 token_required 分组，缺少 token 应被鉴权层拦截。"""
    _disable_testing_bypass(monkeypatch)

    response = await client.post("/graphql", json={"query": "query Viewer { viewer { id } }"})

    assert response.status_code == 403
    assert response.json()["error"] == "Missing Compass Api Key"


@pytest.mark.asyncio
async def test_wandb_metrics_requires_token(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W&B metrics 查询接口也属于 token_required 分组。"""
    _disable_testing_bypass(monkeypatch)

    response = await client.get("/api/v1/wandb/runs/team/demo/run-1/metrics")

    assert response.status_code == 403
    assert response.json()["error"] == "Missing Compass Api Key"


@pytest.mark.asyncio
async def test_public_experiment_options_does_not_require_bearer(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """no_auth 分组: 实验下拉接口完全免认证，无 Bearer 也应可访问。"""
    _disable_testing_bypass(monkeypatch)

    from app.repositories.experiment_repository import ExperimentRepository

    async def fake_list_all_filtered(self, owner=None, ais_project_id=None):
        return []

    monkeypatch.setattr(ExperimentRepository, "list_all_filtered", fake_list_all_filtered)

    response = await client.get("/api/v1/experiments/options")

    assert response.status_code == 200
    assert response.json()["data"] == []


@pytest.mark.asyncio
async def test_public_model_versions_does_not_require_bearer(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """no_auth 分组: model_versions 完全免认证，无 Bearer 也应进入业务逻辑，而不是被 403 拦截。"""
    _disable_testing_bypass(monkeypatch)

    from app.repositories.model_repo_repository import ModelRepoRepository

    async def fake_get_by_id(self, model_repo_id: int):
        return None

    monkeypatch.setattr(ModelRepoRepository, "get_by_id", fake_get_by_id)

    response = await client.get("/api/v1/model_repos/1/model_versions")

    assert response.status_code == 404
    assert response.json()["error"] == "模型仓库不存在"
