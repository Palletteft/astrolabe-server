"""Unit tests for AIS dataset client (create dataset, commit, get commit detail, retry)."""
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.infra.ais.client import AisDatasetClient, AisDatasetClientError


def _resp(status: int, json_body: dict):
    return httpx.Response(status_code=status, json=json_body)


# --------------- _check_response ---------------


def test_check_response_returns_data_on_200_and_code_200():
    client = AisDatasetClient(base_url="http://test", token="tk", user_identity="u@x.com")
    resp = _resp(200, {"code": 200, "msg": "OK", "data": {"id": 123}})
    assert client._check_response(resp) == {"code": 200, "msg": "OK", "data": {"id": 123}}


def test_check_response_raises_on_http_4xx():
    client = AisDatasetClient(base_url="http://test", token="tk", user_identity="u@x.com")
    resp = _resp(404, {"msg": "Not Found"})
    with pytest.raises(AisDatasetClientError) as exc_info:
        client._check_response(resp)
    assert exc_info.value.status_code == 404


def test_check_response_raises_on_http_5xx():
    client = AisDatasetClient(base_url="http://test", token="tk", user_identity="u@x.com")
    resp = _resp(503, {"msg": "Unavailable"})
    with pytest.raises(AisDatasetClientError) as exc_info:
        client._check_response(resp)
    assert exc_info.value.status_code == 503


def test_check_response_raises_on_code_not_200():
    client = AisDatasetClient(base_url="http://test", token="tk", user_identity="u@x.com")
    resp = _resp(200, {"code": 400, "msg": "Bad request"})
    with pytest.raises(AisDatasetClientError) as exc_info:
        client._check_response(resp)
    assert exc_info.value.status_code is None


# --------------- _is_retryable ---------------


def test_is_retryable_5xx_true():
    client = AisDatasetClient(base_url="http://test", token="tk")
    assert client._is_retryable(AisDatasetClientError("x", status_code=500)) is True
    assert client._is_retryable(AisDatasetClientError("x", status_code=503)) is True


def test_is_retryable_4xx_false():
    client = AisDatasetClient(base_url="http://test", token="tk")
    assert client._is_retryable(AisDatasetClientError("x", status_code=400)) is False
    assert client._is_retryable(AisDatasetClientError("x", status_code=404)) is False


def test_is_retryable_connect_error_true():
    client = AisDatasetClient(base_url="http://test", token="tk")
    assert client._is_retryable(httpx.ConnectError("err")) is True
    assert client._is_retryable(httpx.TimeoutException("err")) is True


def test_is_retryable_other_exception_false():
    client = AisDatasetClient(base_url="http://test", token="tk")
    assert client._is_retryable(ValueError("x")) is False


# --------------- create_dataset ---------------


@pytest.mark.asyncio
async def test_create_dataset_sends_correct_payload_and_returns_did(monkeypatch):
    monkeypatch.setattr(
        "app.infra.ais.client.settings",
        MagicMock(ais_dsid=2937, ais_retry_max_attempts=3, ais_retry_delay_sec=0.01),
    )
    client = AisDatasetClient(base_url="http://ais", token="tk", user_identity="u@x.com")
    mock_post = AsyncMock(return_value=_resp(200, {"code": 200, "msg": "OK", "data": {"id": 692}}))
    mock_client = MagicMock()
    mock_client.post = mock_post
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.infra.ais.client.httpx.AsyncClient", return_value=mock_client):
        did = await client.create_dataset(name="ns-repo", description="desc", project_id=123)

    assert did == 692
    mock_post.assert_called_once()
    call_kw = mock_post.call_args.kwargs
    assert call_kw["json"]["name"] == "ns-repo"
    assert call_kw["json"]["description"] == "desc"
    assert call_kw["json"]["dsid"] == 2937
    assert call_kw["json"]["projectId"] == "123"
    assert call_kw["json"]["uploadMethod"] == "upload2AIS"
    assert call_kw["json"]["dataType"] == "llm"
    assert call_kw["json"]["formatId"] == 25
    assert call_kw["json"]["region"] == 2
    assert call_kw["json"]["sharing"] == {"sharingType": 2, "userList": None}
    assert call_kw["headers"]["Authorization"] == "Bearer tk"
    assert call_kw["headers"]["x-user-identity"] == "u@x.com"


@pytest.mark.asyncio
async def test_create_dataset_uses_explicit_dsid_when_passed(monkeypatch):
    monkeypatch.setattr(
        "app.infra.ais.client.settings",
        MagicMock(ais_dsid=2937, ais_retry_max_attempts=3, ais_retry_delay_sec=0.01),
    )
    client = AisDatasetClient(base_url="http://ais", token="tk")
    mock_post = AsyncMock(return_value=_resp(200, {"code": 200, "msg": "OK", "data": {"id": 1}}))
    mock_client = MagicMock()
    mock_client.post = mock_post
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.infra.ais.client.httpx.AsyncClient", return_value=mock_client):
        await client.create_dataset(name="x", description="", project_id=1, dsid=9999)

    assert mock_post.call_args.kwargs["json"]["dsid"] == 9999


@pytest.mark.asyncio
async def test_create_dataset_raises_when_data_id_missing(monkeypatch):
    monkeypatch.setattr(
        "app.infra.ais.client.settings",
        MagicMock(ais_dsid=2937, ais_retry_max_attempts=3, ais_retry_delay_sec=0.01),
    )
    client = AisDatasetClient(base_url="http://ais", token="tk")
    mock_post = AsyncMock(return_value=_resp(200, {"code": 200, "msg": "OK", "data": {}}))
    mock_client = MagicMock()
    mock_client.post = mock_post
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.infra.ais.client.httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(AisDatasetClientError) as exc_info:
            await client.create_dataset(name="x", description="", project_id=123)
    assert "missing data.id" in exc_info.value.message


# --------------- create_commit ---------------


@pytest.mark.asyncio
async def test_create_commit_sends_correct_payload_and_returns_commit_id():
    client = AisDatasetClient(base_url="http://ais", token="tk")
    mock_post = AsyncMock(
        return_value=_resp(200, {"code": 200, "msg": "OK", "data": {"id": "be5b3bc8"}})
    )
    mock_client = MagicMock()
    mock_client.post = mock_post
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.infra.ais.client.httpx.AsyncClient", return_value=mock_client):
        commit_id = await client.create_commit(
            dataset_dir="s3://datasets/ns/repo/main",
            did=692,
            description="commit msg",
        )

    assert commit_id == "be5b3bc8"
    call_kw = mock_post.call_args.kwargs
    assert call_kw["json"]["datasetDir"] == "s3://datasets/ns/repo/main"
    assert call_kw["json"]["did"] == 692
    assert call_kw["json"]["description"] == "commit msg"
    assert call_kw["json"]["needDecomporess"] == 1


@pytest.mark.asyncio
async def test_create_commit_hdfs_path_sets_need_decompress_zero():
    client = AisDatasetClient(base_url="http://ais", token="tk")
    mock_post = AsyncMock(
        return_value=_resp(200, {"code": 200, "msg": "OK", "data": {"id": "c1"}})
    )
    mock_client = MagicMock()
    mock_client.post = mock_post
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.infra.ais.client.httpx.AsyncClient", return_value=mock_client):
        await client.create_commit(
            dataset_dir="hdfs://cluster/data/path",
            did=1,
            description="x",
            need_decompress=0,
        )

    assert mock_post.call_args.kwargs["json"]["needDecomporess"] == 0


# --------------- get_commit_detail ---------------


@pytest.mark.asyncio
async def test_get_commit_detail_returns_data():
    client = AisDatasetClient(base_url="http://ais", token="tk")
    mock_get = AsyncMock(
        return_value=_resp(
            200,
            {
                "code": 200,
                "msg": "OK",
                "data": {
                    "state": 3,
                    "progress": 100,
                    "errMsg": "",
                },
            },
        )
    )
    mock_client = MagicMock()
    mock_client.get = mock_get
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.infra.ais.client.httpx.AsyncClient", return_value=mock_client):
        detail = await client.get_commit_detail(did=692, project_id=123, commit_id="abc")

    assert detail["state"] == 3
    assert detail["progress"] == 100
    call_kw = mock_get.call_args
    assert call_kw[1]["params"]["did"] == 692
    assert call_kw[1]["params"]["projectId"] == 123
    assert call_kw[1]["params"]["commitId"] == "abc"


# --------------- list_project_datasources ---------------


@pytest.mark.asyncio
async def test_list_project_datasources_parses_nested_data(monkeypatch):
    monkeypatch.setattr(
        "app.infra.ais.client.settings",
        MagicMock(ais_retry_max_attempts=3, ais_retry_delay_sec=0.01),
    )
    client = AisDatasetClient(base_url="http://ais/api/mfp-dataset-warehouse", token="tk")
    body = {
        "code": 200,
        "msg": "OK",
        "data": {
            "data": [
                {"name": "a", "dsid": 1, "path": "s3://x/"},
            ],
            "info": {},
        },
    }
    mock_get = AsyncMock(return_value=_resp(200, body))
    mock_client = MagicMock()
    mock_client.get = mock_get
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.infra.ais.client.httpx.AsyncClient", return_value=mock_client):
        rows = await client.list_project_datasources(123)

    assert len(rows) == 1
    assert rows[0]["dsid"] == 1
    mock_get.assert_called_once()
    assert mock_get.call_args.kwargs["params"]["projectId"] == "123"
    assert mock_get.call_args[0][0] == "http://ais/api/mfp-dataset-warehouse/datasource"


# --------------- _with_retry: no retry on non-retryable ---------------


@pytest.mark.asyncio
async def test_with_retry_does_not_retry_on_4xx(monkeypatch):
    monkeypatch.setattr("app.infra.ais.client.settings", MagicMock(ais_retry_max_attempts=2, ais_retry_delay_sec=0.01))
    client = AisDatasetClient(base_url="http://test", token="tk")
    call_count = 0

    async def fail_once():
        nonlocal call_count
        call_count += 1
        raise AisDatasetClientError("bad", status_code=400)

    with pytest.raises(AisDatasetClientError):
        await client._with_retry("test", fail_once)
    assert call_count == 1


@pytest.mark.asyncio
async def test_with_retry_retries_on_5xx_then_succeeds(monkeypatch):
    monkeypatch.setattr("app.infra.ais.client.settings", MagicMock(ais_retry_max_attempts=3, ais_retry_delay_sec=0))
    client = AisDatasetClient(base_url="http://test", token="tk")
    call_count = 0

    async def fail_twice():
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise AisDatasetClientError("server error", status_code=503)
        return 42

    result = await client._with_retry("test", fail_twice)
    assert result == 42
    assert call_count == 3
