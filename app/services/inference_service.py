"""推理服务启动 / 停止逻辑"""
import asyncio
import json
import logging
import random
import uuid
from datetime import datetime, timedelta
from typing import NamedTuple, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.config import settings
from app.infra.db import AsyncSessionLocal
from app.infra.db.models.model_version import (
    INFERENCE_WAITING,
    INFERENCE_RUNNING,
    INFERENCE_FAILED,
    INFERENCE_STOPPED,
)
from app.repositories.evaluate_task_repository import EvaluateTaskRepository
from app.repositories.experiment_repository import ExperimentRepository
from app.repositories.framework_repository import FrameworkRepository
from app.repositories.model_version_repository import ModelVersionRepository

logger = logging.getLogger(__name__)

# GPU 数量与 Suit ID 映射
GPU_SUIT_MAP = {
    1: 'f4e6e64f-7777-4177-b019-3089446e7efd',   # 1*H100
    8: '47ca9a72-815f-4757-ae4a-d9b17b4c0947',    # 8*H100
    16: '47ca9a72-815f-4757-ae4a-d9b17b4c0947',   # 8*H100 x2
    32: '47ca9a72-815f-4757-ae4a-d9b17b4c0947',   # 8*H100 x4
}

# GPU 数量与 instances 映射
GPU_INSTANCES_MAP = {
    1: 1,
    2: 2,      # 2 卡 = 1*H100 suit x2
    4: 4,      # 4 卡 = 1*H100 suit x4
    8: 1,      # 8 卡 = 8*H100 suit x1
    16: 2,     # 16 卡 = 8*H100 suit x2
    32: 4,     # 32 卡 = 8*H100 suit x4
}

# 重试机制常量
STOP_MAX_RETRIES = 3
STOP_RETRY_DELAY_SEC = (2, 5, 10)  # 指数退避：2s, 5s, 10s


class InferenceShutdownResult(NamedTuple):
    """stop_inference 返回的结构化结果"""
    success: bool
    model_version_id: int
    ais_cli_succeeded: bool
    state_reset: bool
    error: Optional[str]
    retry_count: int


async def _ais_login() -> None:
    """执行 ais login 命令"""
    proc = await asyncio.create_subprocess_exec(
        "ais", "login",
        f"--email={settings.ais_cli_email}",
        f"--token={settings.ais_cli_token}",
        f"--host={settings.ais_cli_host}",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        err_msg = stderr.decode().strip() or stdout.decode().strip()
        raise RuntimeError(f"ais login failed (exit {proc.returncode}): {err_msg}")
    logger.info("[AIS login] succeeded")


async def launch_inference(
    session: AsyncSession,
    framework_id: int,
    model_version_id: int,
    ais_project_id: str,
    shm: int | None = None,
    reasoning_parser: str | None = None,
    gpu_count: int | None = None,
) -> None:
    """启动推理服务：调用 AIS CLI 创建 training run，将 run ID 直接存入 ModelVersion。"""
    exp_repo = ExperimentRepository(session)
    fw_repo = FrameworkRepository(session)
    mv_repo = ModelVersionRepository(session)

    experiments = await exp_repo.list_by_ais_project_id(ais_project_id, limit=1)
    if not experiments:
        raise RuntimeError(f"No experiment found for ais_project_id={ais_project_id}")
    experiment = experiments[0]
    ais_experiment_id = experiment.ais_experiment_id
    filesystem_ids = experiment.file_system_id_list

    framework = await fw_repo.get_by_id(framework_id)
    if not framework:
        raise RuntimeError(f"Framework not found: {framework_id}")

    mv = await mv_repo.get_by_id(model_version_id)
    if not mv:
        raise RuntimeError(f"ModelVersion not found: {model_version_id}")

    raw_entrypoint = framework.entry_point or ""
    port = random.randint(49152, 60000)
    entrypoint_cmd = (
        raw_entrypoint
        .replace("{model_id}", mv.ais_model_id or "")
        .replace("{version_id}", mv.ais_model_version or "")
        .replace("{model_version_id}", str(model_version_id))
        .replace("{model_name}", mv.model_name or "")
        .replace("{port}", str(port))
        .replace("{tp_num}", str(gpu_count or 1))
    )

    if reasoning_parser:
        parts = entrypoint_cmd.rsplit("||", 1)
        if len(parts) == 2:
            entrypoint_cmd = f"{parts[0].rstrip()} --reasoning-parser {reasoning_parser} ||{parts[1]}"
        else:
            entrypoint_cmd += f" --reasoning-parser {reasoning_parser}"

    run_name = f"inf-{uuid.uuid4().hex[:6]}"
    # 根据 gpu_count 选择 suit 和 instances
    # 1/2/4 卡用 1*H100 suit + 多实例，8 卡用 8*H100 suit + 单实例
    suit_id = GPU_SUIT_MAP.get(gpu_count, GPU_SUIT_MAP[1])
    instances = GPU_INSTANCES_MAP.get(gpu_count, 1)
    cmd = [
        "ais", "training", "create", "run",
        f"--experiment={ais_experiment_id}",
        f"--project={ais_project_id}",
        f"--image-address={framework.image_url or ''}",
        f"--run-name={run_name}",
        f"--instances={instances}",
        f"--suit={suit_id}",
        f"--entrypoint={entrypoint_cmd}",
    ]
    if filesystem_ids:
        cmd.append(f"--filesystem={filesystem_ids}")
    if shm:
        cmd.append(f"--shm={shm}")

    logger.info("Launching AIS inference:\n%s", " ".join(cmd))

    await _ais_login()

    # 更新推理状态为 WAITING，同时将端口号存入 model_ip
    await mv_repo.update_by_id(model_version_id, {
        "inference_status": INFERENCE_WAITING,
    })

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    stdout_str = stdout.decode().strip()
    stderr_str = stderr.decode().strip()

    if stdout_str:
        logger.info("[AIS CLI stdout] %s", stdout_str)
    if stderr_str:
        logger.warning("[AIS CLI stderr] %s", stderr_str)

    if proc.returncode != 0:
        await mv_repo.update_by_id(model_version_id, {"inference_status": INFERENCE_FAILED})
        raise RuntimeError(f"ais training create run failed (exit {proc.returncode}): {stderr_str or stdout_str}")

    # 解析 CLI JSON 输出: {"code":200,"msg":"OK","data":{"experimentId":...,"runId":...}}
    ais_run_id: str | None = None
    try:
        result = json.loads(stdout_str)
        if result.get("code") == 200:
            ais_run_id = str(result["data"]["runId"])
            logger.info("AIS inference run created, runId=%s", ais_run_id)
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        logger.warning("Failed to parse AIS CLI output: %s (output: %s)", e, stdout_str)

    # 将 AIS run ID 直接存入 ModelVersion
    await mv_repo.update_by_id(model_version_id, {
        "ais_inference_exp_run_id": ais_run_id or "",
    })
    logger.info(
        "Inference launched: model_version_id=%d, ais_run_id=%s",
        model_version_id, ais_run_id,
    )


async def stop_inference(
    session: AsyncSession,
    model_version_id: int,
    force: bool = False,
) -> InferenceShutdownResult:
    """停止推理服务：调用 AIS CLI 停止 run，带重试机制，重置 ModelVersion 推理状态。

    Args:
        session: 数据库会话
        model_version_id: 模型版本 ID
        force: 如果为 True，即使 AIS CLI 失败也强制重置状态

    Returns:
        InferenceShutdownResult 结构化结果
    """
    mv_repo = ModelVersionRepository(session)
    exp_repo = ExperimentRepository(session)

    mv = await mv_repo.get_by_id(model_version_id)
    if not mv:
        raise RuntimeError(f"ModelVersion not found: {model_version_id}")

    ais_cli_succeeded = False
    state_reset = False
    last_error = None
    actual_attempt = 0

    # 如果没有 AIS run ID，只重置状态
    if not mv.ais_inference_exp_run_id:
        await mv_repo.update_by_id(model_version_id, {
            "inference_status": INFERENCE_STOPPED,
            "model_ip": "",
        })
        logger.info(
            "No ais_inference_exp_run_id for model_version_id=%d, state reset only",
            model_version_id,
        )
        return InferenceShutdownResult(
            success=True,
            model_version_id=model_version_id,
            ais_cli_succeeded=True,
            state_reset=True,
            error=None,
            retry_count=0,
        )

    # 获取实验 ID
    experiments = await exp_repo.list_by_ais_project_id(mv.ais_project_id, limit=1)
    if not experiments:
        logger.warning(
            "No experiment found for ais_project_id=%s, cannot stop AIS run",
            mv.ais_project_id,
        )
        await mv_repo.update_by_id(model_version_id, {
            "inference_status": INFERENCE_STOPPED,
            "model_ip": "",
        })
        return InferenceShutdownResult(
            success=True,
            model_version_id=model_version_id,
            ais_cli_succeeded=False,
            state_reset=True,
            error="No experiment found",
            retry_count=0,
        )

    ais_experiment_id = experiments[0].ais_experiment_id
    cmd = [
        "ais", "training", "stop", "run",
        f"--project={mv.ais_project_id}",
        f"--experiment={ais_experiment_id}",
        f"--run={mv.ais_inference_exp_run_id}",
    ]

    # 重试循环
    for attempt in range(1, STOP_MAX_RETRIES + 1):
        try:
            await _ais_login()
            logger.info(
                "Stopping AIS inference run (attempt %d/%d): %s",
                attempt, STOP_MAX_RETRIES, " ".join(cmd),
            )
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()

            if proc.returncode == 0:
                ais_cli_succeeded = True
                actual_attempt = attempt
                logger.info(
                    "AIS inference run stopped: ais_run_id=%s (attempt %d)",
                    mv.ais_inference_exp_run_id, attempt,
                )
                break
            else:
                last_error = stderr.decode().strip() or stdout.decode().strip()
                logger.warning(
                    "ais training stop run failed (attempt %d/%d, exit %s): %s",
                    attempt, STOP_MAX_RETRIES, proc.returncode, last_error,
                )
        except Exception as e:
            last_error = str(e)
            logger.warning(
                "Exception during AIS stop (attempt %d/%d): %s",
                attempt, STOP_MAX_RETRIES, e,
            )

        # 指数退避后重试
        if attempt < STOP_MAX_RETRIES:
            delay = STOP_RETRY_DELAY_SEC[attempt - 1]
            logger.info("Retrying in %d seconds...", delay)
            await asyncio.sleep(delay)

    # 重置状态（即使 AIS CLI 失败也重置，防止永久等待）
    try:
        await mv_repo.update_by_id(model_version_id, {
            "inference_status": INFERENCE_STOPPED,
            "model_ip": "",
        })
        state_reset = True
    except Exception as e:
        logger.error("Failed to reset state for model_version_id=%d: %s", model_version_id, e)
        last_error = f"State reset failed: {e}"

    if not ais_cli_succeeded and not force:
        logger.warning(
            "Failed to stop AIS inference run for model_version_id=%d after %d attempts: %s",
            model_version_id, STOP_MAX_RETRIES, last_error,
        )

    return InferenceShutdownResult(
        success=ais_cli_succeeded or force,
        model_version_id=model_version_id,
        ais_cli_succeeded=ais_cli_succeeded,
        state_reset=state_reset,
        error=last_error if not ais_cli_succeeded else None,
        retry_count=actual_attempt if ais_cli_succeeded else STOP_MAX_RETRIES,
    )


async def maybe_stop_inference_if_idle(session: AsyncSession, model_version_id: int) -> bool:
    """检查如果没有活跃评测任务，则关闭推理服务。

    Args:
        session: 数据库会话
        model_version_id: 模型版本 ID

    Returns:
        True 如果推理服务被关闭，False 如果不需要关闭或有活跃任务
    """
    mv_repo = ModelVersionRepository(session)
    eval_repo = EvaluateTaskRepository(session)

    mv = await mv_repo.get_by_id(model_version_id)
    if not mv:
        logger.warning("maybe_stop_inference_if_idle: ModelVersion %d not found", model_version_id)
        return False

    if mv.inference_status not in (INFERENCE_WAITING, INFERENCE_RUNNING):
        return False

    has_active = await eval_repo.has_active_tasks_for_model_version(model_version_id)
    if has_active:
        logger.info(
            "Model version %d (%s) has active eval tasks, skip stopping inference",
            model_version_id, mv.model_name,
        )
        return False

    logger.info(
        "Model version %d (%s) has no active eval tasks, stopping inference",
        model_version_id, mv.model_name,
    )
    result = await stop_inference(session, model_version_id, force=True)
    return result.success


CLEANUP_INTERVAL_SEC = 5 * 60  # 缩短到 5 分钟
IDLE_CLEANUP_THRESHOLD_MINUTES = 30  # 运行超过 30 分钟才清理


async def _cleanup_idle_inference() -> None:
    """单次扫描：关停所有没有活跃评测任务且运行超过 30 分钟的推理服务"""
    async with AsyncSessionLocal() as session:
        mv_repo = ModelVersionRepository(session)
        eval_repo = EvaluateTaskRepository(session)

        # 只查询 RUNNING 状态的推理
        active_mvs = await mv_repo.list_running_inference()
        if not active_mvs:
            logger.info("[Cleanup] No running inference services found, skipping")
            return

        logger.info("[Cleanup] Starting scan, found %d running inference service(s)", len(active_mvs))

        stopped_count = 0
        skipped_young = 0
        skipped_has_tasks = 0
        error_count = 0

        for mv in active_mvs:
            try:
                # 检查是否超过 30 分钟
                now = datetime.now()
                if now - mv.updated_at < timedelta(minutes=IDLE_CLEANUP_THRESHOLD_MINUTES):
                    logger.info(
                        "[Cleanup] Model version %d (%s) running for less than %d min, skip",
                        mv.id, mv.model_name, IDLE_CLEANUP_THRESHOLD_MINUTES,
                    )
                    skipped_young += 1
                    continue

                has_tasks = await eval_repo.has_active_tasks_for_model_version(mv.id)
                if not has_tasks:
                    logger.info(
                        "[Cleanup] Model version %d (%s) idle (> %d min, no active tasks), stopping inference",
                        mv.id, mv.model_name, IDLE_CLEANUP_THRESHOLD_MINUTES,
                    )
                    result = await stop_inference(session=session, model_version_id=mv.id, force=True)
                    logger.info(
                        "[Cleanup] Stop result for model_version_id=%d: success=%s, ais_cli=%s, state_reset=%s, retry_count=%d",
                        mv.id, result.success, result.ais_cli_succeeded, result.state_reset, result.retry_count,
                    )
                    stopped_count += 1
                else:
                    logger.info(
                        "[Cleanup] Model version %d (%s) has active eval tasks, skip",
                        mv.id, mv.model_name,
                    )
                    skipped_has_tasks += 1
            except Exception:
                logger.exception("[Cleanup] Failed to cleanup inference for model_version_id=%d", mv.id)
                error_count += 1

        logger.info(
            "[Cleanup] Scan completed: stopped=%d, skipped_young=%d, skipped_has_tasks=%d, errors=%d",
            stopped_count, skipped_young, skipped_has_tasks, error_count,
        )


async def start_inference_cleanup_loop() -> None:
    """启动无限循环定时任务，应在 FastAPI lifespan 中作为后台协程启动"""
    logger.info("Inference cleanup loop started (interval=%ds, idle_threshold=%d min)",
                CLEANUP_INTERVAL_SEC, IDLE_CLEANUP_THRESHOLD_MINUTES)
    while True:
        await asyncio.sleep(CLEANUP_INTERVAL_SEC)
        try:
            logger.debug("[Cleanup] Wake up, starting scheduled cleanup scan")
            await _cleanup_idle_inference()
        except Exception:
            logger.exception("[Cleanup] Unexpected error in inference cleanup loop")
