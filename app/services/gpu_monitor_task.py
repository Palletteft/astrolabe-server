"""GPU 状态监控 — 每小时通过 SeaTalk 机器人发送告警"""

import logging
import os
from typing import Any, Optional

import httpx

from app.services.task_registry import register_task

logger = logging.getLogger(__name__)

SEATALK_APP_ID = "NjUxNjQ4MzQxNjA5"
SEATALK_APP_SECRET = "jb1tgybVoMxss0OmKuHKV2bxnOOR3dIy"
SEATALK_GROUP_IDS = [
    "ODU5MTYxMjA1ODA3",  # 非非遗手搓编程传承进步协会
    "MjcyMTI4ODQ1OTI4",  # LLM
]
SEATALK_API_BASE = "https://openapi.seatalk.io"

ASTROLABE_BASE = "https://compass.llm.shopee.io/astrolabe/api/v1"

PROJECTS = [
    {"id": 123, "name": "Pretrain", "stage": "Pretrain"},
    {"id": 100500, "name": "SFT", "stage": "SFT"},
    {"id": 100497, "name": "RL", "stage": "RL"},
]


def _format_report_number(value: Any, digits: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if number != number:
        number = 0.0

    rounded = round(number, digits)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.{digits}f}".rstrip("0").rstrip(".")


async def _get_seatalk_token(client: httpx.AsyncClient) -> str:
    resp = await client.post(f"{SEATALK_API_BASE}/auth/app_access_token", json={
        "app_id": SEATALK_APP_ID,
        "app_secret": SEATALK_APP_SECRET,
    })
    resp.raise_for_status()
    return resp.json()["app_access_token"]


async def _send_seatalk_message(client: httpx.AsyncClient, token: str, content: str):
    for group_id in SEATALK_GROUP_IDS:
        resp = await client.post(
            f"{SEATALK_API_BASE}/messaging/v2/group_chat",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "group_id": group_id,
                "message": {
                    "tag": "text",
                    "text": {"format": 1, "content": content},
                },
            },
        )
        resp.raise_for_status()


async def _collect_gpu_status(client: httpx.AsyncClient) -> str:
    # 1. GPU current resources
    gpu_resp = await client.get(f"{ASTROLABE_BASE}/resources/mainline-gpu/current")
    gpu_resp.raise_for_status()
    gpu_items = gpu_resp.json().get("data", {}).get("items", [])
    gpu_by_stage = {it["stage"]: it for it in gpu_items}

    # 2. GPU activity (tensor core + SM)
    activity_resp = await client.get(f"{ASTROLABE_BASE}/resources/mainline-gpu/activity", params={"range_seconds": 3600})
    activity_resp.raise_for_status()
    activity_metrics = activity_resp.json().get("data", {}).get("metrics", [])
    tensor_by_stage = {}
    sm_by_stage = {}
    for m in activity_metrics:
        for s in m.get("series", []):
            pts = s.get("points", [])
            avg = sum(p["value"] for p in pts if isinstance(p.get("value"), (int, float))) / max(len(pts), 1) if pts else 0
            if m["key"] == "tensor_core_activity":
                tensor_by_stage[s["stage"]] = round(avg, 1)
            elif m["key"] == "sm_activity":
                sm_by_stage[s["stage"]] = round(avg, 1)

    # 3. Experiments per project
    lines = []
    lines.append("**GPU Status Report**")
    lines.append("")

    for proj in PROJECTS:
        stage = proj["stage"]
        gpu = gpu_by_stage.get(stage, {})
        quota = gpu.get("quota", 0)
        request = gpu.get("request", 0)
        usage = gpu.get("usage", 0)
        usage_rate = gpu.get("usage_rate", 0)
        tensor_pct = tensor_by_stage.get(stage, 0)
        sm_pct = sm_by_stage.get(stage, 0)

        # Fetch experiments: use AIS realtimejobs for GPU counts + dashboard API for entrypoint
        try:
            # 1) AIS realtimejobs: accurate GPU request per run
            from app.infra.config import settings as _settings
            ais_base = _settings.ais_cli_host.rstrip("/")
            ais_resp = await client.get(
                f"{ais_base}/api/experiment/v1/projects/{proj['id']}/realtimejobs",
                params={"zone": "offline-sg12", "gpuId": 8, "type": "gpu"},
                headers={"Authorization": f"Bearer {_settings.ais_cli_token}", "Accept": "application/json"},
            )
            ais_resp.raise_for_status()
            ais_items = ais_resp.json().get("data", {}).get("data", [])
            gpu_by_run_id = {}
            for ais_it in ais_items:
                rid = ais_it.get("id")
                gpu_req = ais_it.get("value", [{}])[0].get("request", 0) if ais_it.get("value") else 0
                gpu_by_run_id[rid] = gpu_req

            # 2) Dashboard API: get entrypoint info
            exp_resp = await client.get(f"{ASTROLABE_BASE}/experiments/dashboard/realtime-runs", params={
                "projectId": proj["id"], "zone": "offline-sg12", "gpuId": 8, "type": "gpu",
            })
            exp_resp.raise_for_status()
            exp_data = exp_resp.json().get("data", {})
            total_runs = exp_data.get("total", 0)
            items = exp_data.get("items", [])
            sleep_runs = sum(1 for it in items if "sleep" in (it.get("entrypoint") or "").lower())
        except Exception:
            total_runs = 0
            sleep_runs = 0
            items = []
            gpu_by_run_id = {}

        sleep_gpus = 0
        for it in items:
            rid = it.get("id")
            gpu_count = gpu_by_run_id.get(rid, 0)
            if "sleep" in (it.get("entrypoint") or "").lower():
                sleep_gpus += gpu_count

        status_emoji = "🟢" if usage_rate >= 70 else "🟡" if usage_rate >= 40 else "🔴"
        request_text = _format_report_number(request)
        quota_text = _format_report_number(quota)
        usage_text = _format_report_number(usage)
        usage_rate_text = _format_report_number(usage_rate)
        sleep_gpus_text = _format_report_number(sleep_gpus)
        tensor_text = _format_report_number(tensor_pct)
        sm_text = _format_report_number(sm_pct)

        lines.append(f"**{status_emoji} {proj['name']}** (Project {proj['id']})")
        lines.append(f"  Runs: **{total_runs}** total, **{sleep_runs}** sleep")
        lines.append(
            f"  GPU: **{request_text}** / {quota_text} allocated "
            f"(sleep: ~{sleep_gpus_text} GPUs)"
        )
        lines.append(f"  Utilization: **{usage_rate_text}%**")
        lines.append(f"  SM active: **{sm_text}%**")
        lines.append(f"  Tensor active: **{tensor_text}%**")
        lines.append("")

    lines.append("_sleep 不代表 GPU 未工作，而是实验的 entrypoint 是 sleep_")
    return "\n".join(lines)


async def _run_gpu_monitor():
    async with httpx.AsyncClient(timeout=30) as client:
        env = os.getenv("env", "").strip().lower() or os.getenv("environment", "").strip().lower() or "test"
        if env not in ["live"]:
            logger.warning(f"GPU monitor skipped in {env} environment")
            return
        try:
            report = await _collect_gpu_status(client)
            token = await _get_seatalk_token(client)
            await _send_seatalk_message(client, token, report)
            logger.info("GPU monitor report sent to SeaTalk")
        except Exception:
            logger.exception("GPU monitor failed")


@register_task("gpu_monitor.report", description="Hourly GPU status report to SeaTalk group")
async def gpu_monitor_report(payload: Optional[dict[str, Any]] = None):
    await _run_gpu_monitor()

# if __name__ == '__main__':
#     import asyncio
#     async def foo():
#         async with httpx.AsyncClient(timeout=30) as client:
#             report = await _collect_gpu_status(client)
#             print(report)
#
#     os.environ.setdefault("env", "live")
#     asyncio.run(_run_gpu_monitor())
