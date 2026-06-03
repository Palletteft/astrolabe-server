"""Model Registration Service — 从 HuggingFace 下载模型并上传到 AIS。"""
from __future__ import annotations

import asyncio
import httpx
import json
import logging
import os
import shutil
import tempfile
from datetime import datetime
from typing import Optional

from app.infra.config import settings
from app.infra.db import AsyncSessionLocal
from app.infra.db.models.model_registration_task import ModelRegistrationTask
from app.infra.db.models.model_repo import ModelRepo
from app.infra.db.models.registered_model import RegisteredModel
from app.infra.db.models.model_version import ModelVersion
from app.repositories.model_repo_repository import ModelRepoRepository
from app.repositories.model_version_repository import ModelVersionRepository
from app.repositories.registered_model_repository import RegisteredModelRepository

logger = logging.getLogger(__name__)

AIS_MODEL_REPO_API = "https://ais.mlp.shopee.io/api/modelRepo/v1/modelrepo/projects/{project_id}/models"
AIS_MODEL_REPO_COOKIES = {
    "ais_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2NvdW50IjoiemhlbmdjaGVuQHNob3BlZS5jb20iLCJleHBpcmVkIjoxNzc3NjA2ODExfQ.kEiQVGlpcB9o21yoSB7PnOMeL2X7_vS-JWmu0YqGOM4",
}


async def _update_task(task_id: int, **kwargs) -> None:
    async with AsyncSessionLocal() as session:
        task = await session.get(ModelRegistrationTask, task_id)
        if task:
            for k, v in kwargs.items():
                setattr(task, k, v)
            task.updated_at = datetime.utcnow()
            await session.commit()


def _find_model_id_by_name(list_data: dict, model_name: str) -> Optional[int]:
    """从 AIS list API 响应中根据 modelName 找到 modelId。"""
    try:
        items = list_data.get("data", {}).get("data", [])
        for item in items:
            if str(item.get("modelName", "")) == model_name:
                return int(item["id"])
    except (KeyError, ValueError, TypeError):
        pass
    return None


async def _create_or_get_ais_model_repo(model_name: str, project_id: int) -> int:
    """通过 AIS HTTP API 创建 model repo，若已存在则直接返回已有 ID。"""
    async with AsyncSessionLocal() as session:
        repo_repo = ModelRepoRepository(session)
        # 先在本地 DB 查是否已有该 model repo
        repo = await repo_repo.get_by_name(model_name)
        if repo is not None:
            logger.info("[Model Registration] Found existing AIS model repo: id=%s", repo.ais_model_repo_id)
            return int(repo.ais_model_repo_id)

    # 本地 DB 没有，调用 AIS HTTP API 创建
    url = AIS_MODEL_REPO_API.format(project_id=project_id)
    payload = {
        "modelName": model_name,
        "moduleType": 1,
        "authority": "public",
        "sharing": {"sharingType": 2, "userList": None},
    }
    headers = {
        "accept": "application/json, text/plain, */*",
        "content-type": "application/json",
        "origin": "https://ais.mlp.shopee.io",
        "referer": f"https://ais.mlp.shopee.io/projects/paas-model-management/paas-model-repo?current=1&modelType=all&pageSize=10&projectId={project_id}",
        "user-agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36",
    }

    async with httpx.AsyncClient(cookies=AIS_MODEL_REPO_COOKIES, timeout=30.0) as client:
        resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code == 409:
            # Model already exists — look it up via list API
            logger.info("[Model Registration] Model repo %s already exists (409), looking up ID...", model_name)
            list_url = f"https://ais.mlp.shopee.io/api/modelRepo/v1/modelrepo/projects/{project_id}/models?current=1&modelType=all&pageSize=50"
            list_resp = await client.get(list_url, headers={k: v for k, v in headers.items() if k not in ("content-type", "origin", "referer")})
            list_resp.raise_for_status()
            list_data = list_resp.json()
            # Find matching model by name
            model_id = _find_model_id_by_name(list_data, model_name)
            if model_id is None:
                raise RuntimeError(f"Model repo {model_name} conflicts but not found in list API response")
            logger.info("[Model Registration] Found existing AIS model repo by list API: id=%d", model_id)
            return model_id

        resp.raise_for_status()
        data = resp.json()

    if data.get("code") != 200:
        raise RuntimeError(f"AIS model repo creation failed: {data}")
    ais_model_id = int(data["data"]["modelId"])
    logger.info("[Model Registration] Created AIS model repo: name=%s, id=%d", model_name, ais_model_id)
    return ais_model_id


async def _ais_login() -> None:
    proc = await asyncio.create_subprocess_exec(
        "ais", "login",
        "--email=zhengchen@shopee.com",
        f"--token={settings.ais_model_upload_token}",
        f"--host={settings.ais_cli_host}",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    stdout_str = stdout.decode().strip()
    stderr_str = stderr.decode().strip()
    if proc.returncode != 0:
        raise RuntimeError(f"ais login failed (exit {proc.returncode}): {stderr_str or stdout_str}")
    logger.info("[Model Registration] AIS login output: %s", stdout_str or "(empty)")


async def _download_from_hf(hf_repo_id: str, local_dir: str, task_id: int) -> None:
    """从 HuggingFace 下载模型到本地目录。"""
    await _update_task(task_id, status="downloading",
                       progress_msg=f"Downloading {hf_repo_id} from HuggingFace...")

    def _download():
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=hf_repo_id, local_dir=local_dir)
        # 删除 HF 缓存目录，避免上传多余文件
        import shutil as _shutil
        cache_dir = os.path.join(local_dir, ".cache")
        if os.path.isdir(cache_dir):
            _shutil.rmtree(cache_dir, ignore_errors=True)
        # 删除 .gitattributes
        git_attr = os.path.join(local_dir, ".gitattributes")
        if os.path.isfile(git_attr):
            os.remove(git_attr)

    await asyncio.to_thread(_download)
    logger.info("[Model Registration] Downloaded %s to %s", hf_repo_id, local_dir)


async def _upload_to_ais(
    ais_model_id: int,
    version_name: str,
    version_desc: str,
    local_dir: str,
    project_id: int,
    task_id: int,
) -> Optional[str]:
    """通过 AIS CLI 上传模型文件，返回 AIS model version ID。"""
    await _update_task(task_id, status="uploading",
                       progress_msg=f"Uploading to AIS model repo {ais_model_id}...")

    await _ais_login()

    cmd = [
        "ais", "model", "upload",
        f"--model_id={ais_model_id}",
        f"--version_name={version_name}",
        f"--version_desc={version_desc}",
        f"--file={local_dir}",
        f"--project={project_id}",
    ]

    logger.info("[Model Registration] Running: %s", " ".join(cmd))
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=7200)  # 2 hours
    except asyncio.TimeoutError:
        proc.kill()
        raise RuntimeError("ais model upload timed out after 2 hours")
    stdout_str = stdout.decode().strip()
    stderr_str = stderr.decode().strip()

    if proc.returncode != 0:
        raise RuntimeError(
            f"ais model upload failed (exit {proc.returncode}): {stderr_str or stdout_str}"
        )

    logger.info("[Model Registration] AIS upload output: %s", stdout_str)

    # AIS CLI 有时 exit code=0 但输出 error
    if "command error" in stdout_str.lower() or "error" in stdout_str.lower()[:20]:
        raise RuntimeError(f"ais model upload returned error: {stdout_str}")

    # 解析 stdout 中的 version ID，如 "successfully create version info. id: 65252"
    import re
    match = re.search(r"successfully create version info[.\s]*id:\s*(\d+)", stdout_str)
    if match:
        ais_version_id = match.group(1)
        logger.info("[Model Registration] Parsed ais_version_id: %s", ais_version_id)
        return ais_version_id

    logger.warning("[Model Registration] Could not parse version_id from AIS output: %s", stdout_str)
    return None


async def run_model_registration(task_id: int) -> None:
    """后台执行完整的模型注册流程。"""
    await _update_task(task_id, status="downloading", progress_msg="Starting...")

    try:
        # 读取任务信息
        async with AsyncSessionLocal() as session:
            task = await session.get(ModelRegistrationTask, task_id)
            if not task:
                return
            hf_repo_id = task.hf_repo_id
            ais_model_repo_name = task.ais_model_repo_name
            version_name = task.version_name
            # AIS version name 只允许字母、数字、连字符，须字母开头，不能连字符结尾
            import re
            ais_version_name = version_name.replace(".", "d").replace("_", "-")
            ais_version_name = re.sub(r'[^A-Za-z0-9-]', '', ais_version_name)
            if ais_version_name and not ais_version_name[0].isalpha():
                ais_version_name = "v-" + ais_version_name
            ais_version_name = ais_version_name.rstrip("-") or "model-version"
            version_desc = task.version_desc or ""
            project_id = task.ais_project_id
            created_by = task.created_by

        # 0. 解析或创建 AIS model repo
        ais_model_id = await _create_or_get_ais_model_repo(ais_model_repo_name, project_id)
        await _update_task(task_id, ais_model_id=ais_model_id)

        # 1. 下载
        tmpdir = tempfile.mkdtemp(prefix="model_reg_")
        try:
            await _download_from_hf(hf_repo_id, tmpdir, task_id)

            # 2. 上传到 AIS
            ais_version_id = await _upload_to_ais(
                ais_model_id, ais_version_name, version_desc, tmpdir, project_id, task_id,
            )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        # 3. 写入 DB
        await _update_task(task_id, status="uploading",
                           progress_msg="Writing to database...")

        async with AsyncSessionLocal() as session:
            # 创建或复用 ModelRepo
            repo_repo = ModelRepoRepository(session)
            repo = await repo_repo.get_by_ais_model_repo_id(str(ais_model_id))
            if repo is None:
                repo = ModelRepo(
                    ais_project_id=str(project_id),
                    ais_model_repo_id=str(ais_model_id),
                    model_repo_name=ais_model_repo_name,
                    model_repo_description=f"Registered from HuggingFace: {hf_repo_id}",
                )
                repo = await repo_repo.create(repo)

            registered_model_repo = RegisteredModelRepository(session)
            registered_model = await registered_model_repo.get_or_create_for_output_model(
                ais_project_id=str(project_id),
                model_repo_id=repo.id,
                name=version_name,
                source_experiment_run_id=0,
                base_model_version_id=0,
                checkpoint_step=0,
                created_by=created_by or "",
            )

            # 创建 ModelVersion
            version_repo = ModelVersionRepository(session)
            from sqlalchemy import text as sa_text
            # 直接用 SQL 插入，避免 ORM 传 None 覆盖 DB 默认值
            insert_result = await session.execute(
                sa_text("""
                    INSERT INTO compass_model_versions
                    (ais_project_id, ais_model_id, ais_model_version, model_repo_id, registered_model_id,
                     model_name, model_version, model_path, model_format, creator)
                    VALUES (:ais_project_id, :ais_model_id, :ais_model_version, :model_repo_id, :registered_model_id,
                            :model_name, :model_version, :model_path, :model_format, :creator)
                """),
                {
                    "ais_project_id": str(project_id),
                    "ais_model_id": str(ais_model_id),
                    "ais_model_version": ais_version_id or "",
                    "model_repo_id": repo.id,
                    "registered_model_id": registered_model.id,
                    "model_name": version_name,
                    "model_version": version_name,
                    "model_path": f"hf://{hf_repo_id}",
                    "model_format": task.model_format or "huggingface",
                    "creator": created_by or "",
                },
            )
            await session.commit()
            mv_id = insert_result.lastrowid

            await _update_task(
                task_id,
                status="done",
                progress_msg=f"Done: model_version_id={mv_id}",
                ais_model_version_id=ais_version_id,
                model_repo_id=repo.id,
                registered_model_id=registered_model.id,
                model_version_id=mv_id,
            )

        logger.info("[Model Registration] Task %d completed: repo=%d, version=%d", task_id, repo.id, mv_id)

    except Exception as e:
        logger.exception("[Model Registration] Task %d failed", task_id)
        await _update_task(task_id, status="failed", error=str(e))
