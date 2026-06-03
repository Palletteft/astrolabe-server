"""AIS 数据集仓库 API 客户端（mfp-dataset-warehouse）"""
import asyncio
import json
import logging
from typing import Any, Awaitable, Callable, Dict, Optional, TypeVar

import httpx

from app.infra.config import settings

logger = logging.getLogger(__name__)
T = TypeVar("T")

# 用于记录与 AIS 交互的请求/响应的专用 logger，仅输出到控制台
_ais_io_logger = logging.getLogger("app.infra.ais.request_response")
if not _ais_io_logger.handlers:
    _ais_io_logger.setLevel(logging.INFO)
    _ais_io_logger.propagate = False
    _ch = logging.StreamHandler()
    _ch.setFormatter(logging.Formatter("[AIS] %(asctime)s %(message)s"))
    _ais_io_logger.addHandler(_ch)


def _log_request(method: str, url: str, body: Any = None, params: Optional[Dict] = None) -> None:
    """记录发往 AIS 的请求。"""
    msg = [f"AIS Request: {method} {url}"]
    if params:
        msg.append(f" params={json.dumps(params, ensure_ascii=False)}")
    if body is not None:
        msg.append(f" body={json.dumps(body, ensure_ascii=False, default=str)}")
    _ais_io_logger.info("".join(msg))


def _log_response(status_code: int, body_text: str) -> None:
    """记录 AIS 返回的响应。"""
    _ais_io_logger.info("AIS Response: status=%s body=%s", status_code, body_text)


class AisDatasetClientError(Exception):
    """AIS API 调用异常"""
    def __init__(self, message: str, status_code: Optional[int] = None, body: Any = None):
        self.message = message
        self.status_code = status_code
        self.body = body
        super().__init__(message)


class AisDatasetClient:
    """调用 AIS mfp-dataset-warehouse：创建 dataset、提交 commit、查询 commit 详情。"""

    def __init__(
        self,
        base_url: Optional[str] = None,
        token: Optional[str] = None,
        user_identity: Optional[str] = None,
    ):
        self.base_url = (base_url or settings.ais_base_url).rstrip("/")
        self.token = token or settings.ais_token
        self.user_identity = user_identity or settings.ais_default_user_identity

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "x-user-identity": self.user_identity,
            "Content-Type": "application/json",
        }

    def _check_response(self, resp: httpx.Response) -> Dict[str, Any]:
        try:
            data = resp.json()
        except Exception:
            raise AisDatasetClientError(
                f"AIS API non-JSON response: {resp.status_code}",
                status_code=resp.status_code,
                body=resp.text,
            )
        if resp.status_code != 200:
            raise AisDatasetClientError(
                data.get("msg", data.get("message", resp.text)) or f"HTTP {resp.status_code}",
                status_code=resp.status_code,
                body=data,
            )
        if data.get("code") != 200:
            raise AisDatasetClientError(
                data.get("msg", data.get("message", "Unknown error")),
                body=data,
            )
        return data

    def _is_retryable(self, e: BaseException) -> bool:
        """是否可重试：网络/超时/5xx 可重试，4xx 及业务错误不重试。"""
        if isinstance(e, AisDatasetClientError):
            sc = e.status_code
            return sc is not None and 500 <= sc < 600
        if isinstance(e, (httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError)):
            return True
        return False

    async def _with_retry(self, name: str, fn: Callable[[], Awaitable[T]]) -> T:
        """对可重试异常做有限次重试（网络/超时/5xx）。"""
        max_attempts = getattr(settings, "ais_retry_max_attempts", 3) + 1
        delay_sec = getattr(settings, "ais_retry_delay_sec", 2.0)
        last: Optional[BaseException] = None
        for attempt in range(1, max_attempts + 1):
            try:
                return await fn()
            except BaseException as e:
                last = e
                if not self._is_retryable(e) or attempt == max_attempts:
                    raise
                logger.warning(
                    "AIS client %s attempt %s/%s failed (retryable), retrying in %s s: %s",
                    name, attempt, max_attempts, delay_sec, e,
                )
                await asyncio.sleep(delay_sec)
        if last is not None:
            raise last
        raise RuntimeError("unreachable")

    async def create_dataset(
        self,
        name: str,
        description: str,
        project_id: int,
        *,
        format_id: int = 25,
        region: int = 2,
        dsid: Optional[int] = None,
    ) -> int:
        """
        创建 AIS dataset，返回 did。
        name: 数据集名称，建议 namespace-repo_name
        projectId 以字符串形式传给 AIS。
        请求体与 AIS 创建数据集接口约定一致（uploadMethod、sharing、region 等）。
        dsid: AIS 数据源/接入 ID，对应请求体字段 ``dsid``；省略时使用 ``settings.ais_dsid``。
        """
        effective_dsid = int(dsid) if dsid is not None else int(settings.ais_dsid)
        payload = {
            "name": name,
            "description": description or "",
            "dsid": effective_dsid,
            "uploadMethod": "upload2AIS",
            "dataType": "llm",
            "formatId": format_id,
            "region": region,
            "visibility": "public",
            "sharing": {
                "sharingType": 2,
                "userList": None,
            },
            "projectId": str(project_id),
        }

        async def _do() -> int:
            url = f"{self.base_url}/dataset"
            _log_request("POST", url, body=payload)
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    url,
                    json=payload,
                    headers=self._headers(),
                )
            _log_response(resp.status_code, resp.text)
            data = self._check_response(resp)
            did = data.get("data", {}).get("id")
            if did is None:
                raise AisDatasetClientError("AIS create dataset response missing data.id", body=data)
            return int(did)

        return await self._with_retry("create_dataset", _do)

    async def create_commit(
        self,
        dataset_dir: str,
        did: int,
        description: str,
        *,
        format_type: int = 1,
        anno_path: str = "",
        need_decompress: int = 1,
    ) -> str:
        """
        提交一次 commit，返回 commitId（字符串）。
        datasetDir 示例: s3://datasets/{namespace}/{repo_name}/main
        """
        payload = {
            "datasetDir": dataset_dir,
            "did": did,
            "format": format_type,
            "annoPath": anno_path,
            "needDecomporess": need_decompress,
            "description": description or "",
        }

        async def _do() -> str:
            url = f"{self.base_url}/v1/dataset/commit"
            _log_request("POST", url, body=payload)
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    url,
                    json=payload,
                    headers=self._headers(),
                )
            _log_response(resp.status_code, resp.text)
            data = self._check_response(resp)
            commit_id = data.get("data", {}).get("id")
            if commit_id is None:
                raise AisDatasetClientError("AIS create commit response missing data.id", body=data)
            return str(commit_id)

        return await self._with_retry("create_commit", _do)

    async def get_commit_detail(
        self,
        did: int,
        project_id: int,
        commit_id: str,
    ) -> Dict[str, Any]:
        """
        查询 commit 详情，返回 data 对象，含 state、progress、errMsg 等。
        state: 3 表示完成。
        """
        async def _do() -> Dict[str, Any]:
            url = f"{self.base_url}/dataset/commit/detail"
            params = {"did": did, "projectId": project_id, "commitId": commit_id}
            _log_request("GET", url, params=params)
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(
                    url,
                    params=params,
                    headers=self._headers(),
                )
            _log_response(resp.status_code, resp.text)
            data = self._check_response(resp)
            return data.get("data") or {}

        return await self._with_retry("get_commit_detail", _do)

    async def list_project_datasources(self, project_id: int) -> list[Dict[str, Any]]:
        """
        拉取 AIS 项目下 Data Access 列表（用于按 datasource_path 解析 dsid）。

        GET ``{ais_base_url}/datasource?projectId=...``，与
        ``GET /api/mfp-dataset-warehouse/datasource`` 一致；返回 ``data.data`` 数组。
        """
        async def _do() -> list[Dict[str, Any]]:
            url = f"{self.base_url}/datasource"
            params = {"projectId": str(project_id)}
            _log_request("GET", url, params=params)
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(
                    url,
                    params=params,
                    headers=self._headers(),
                )
            _log_response(resp.status_code, resp.text)
            data = self._check_response(resp)
            inner = data.get("data")
            if not isinstance(inner, dict):
                return []
            rows = inner.get("data")
            if not isinstance(rows, list):
                return []
            return [x for x in rows if isinstance(x, dict)]

        return await self._with_retry("list_project_datasources", _do)
