"""Automatic failure analysis for failed experiment runs.

When an experiment transitions to FAILED, this service:
1. Fetches pod instances from AIS
2. Pulls logs for each pod via WebSocket
3. Extracts error context (Python port of frontend extractErrorContext)
4. Calls Claude for root-cause analysis
5. Persists the results into ExperimentRun.failure_analysis
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import anthropic as anthropic_sdk
import httpx
import websockets

from sqlalchemy import text as sa_text
from app.infra.config import settings
from app.infra.db.database import AsyncSessionLocal
from app.repositories.experiment_run_repository import ExperimentRunRepository
from app.services.task_registry import register_task

logger = logging.getLogger(__name__)

_analysis_semaphore = asyncio.Semaphore(
    int(os.getenv("MAX_CONCURRENT_FAILURE_ANALYSIS", "3"))
)

# ── Error patterns (port of frontend ERROR_PATTERNS) ─────────────────────────

_ERROR_PATTERNS = [
    re.compile(r"traceback \(most recent call last\)", re.IGNORECASE),
    re.compile(r"^\s*File \".*\", line \d+"),
    re.compile(
        r"\b(RuntimeError|ValueError|AssertionError|AttributeError|TypeError"
        r"|ImportError|KeyError|IndexError|MemoryError|OSError|IOError)\b"
    ),
    re.compile(r"\b(oom|out of memory|cuda (error|out of memory)|nccl error)\b", re.IGNORECASE),
    re.compile(r"torch\.distributed\.\w*(Error|Exception)"),
    re.compile(r"\bKilled\b"),
    re.compile(r"SIG(KILL|SEGV|ABRT)"),
    re.compile(r"\bprocess group.*timeout\b", re.IGNORECASE),
    re.compile(r"\bError\b.*:.*\S"),
    re.compile(r"\bFATAL\b", re.IGNORECASE),
    re.compile(r"\bFAILED\b"),
    re.compile(r"\[rank\d+\].*error", re.IGNORECASE),
]

_CONTEXT_BEFORE = 20
_CONTEXT_AFTER = 10
_TAIL_LINES = 80
_MAX_CHARS = 20_000

_ANALYZE_SYSTEM_PROMPT = """你是一位资深的 ML 训练任务失败分析专家，专注于分布式训练（PyTorch、NCCL、Transformers、Megatron 等）的故障诊断。

你会收到从失败 Pod 日志中自动提取的关键片段（已过滤噪声，仅保留错误上下文与末尾日志）。

请严格按以下 Markdown 格式输出分析，不要输出任何多余内容：

---

## 报错原因

用 **1-2 句话**准确描述失败的根本原因。
> 引用日志中最能证明原因的 1-2 行关键内容（用 blockquote 格式）

## 修复建议

给出 **2-4 条**具体可操作的修复方式或排查步骤，格式如下：
- **[方向标签]** 具体操作描述

方向标签示例：内存、配置、环境、网络、代码、资源、依赖

---

要求：
- 技术术语保持英文，其余用中文
- 建议必须具体（有数值/参数/命令更佳），避免泛泛而谈
- 总字数控制在 350 字以内"""


# ── Error context extraction ─────────────────────────────────────────────────

def extract_error_context(lines: List[str]) -> Dict[str, Any]:
    """Port of frontend extractErrorContext — same regex, same window sizes."""
    included: set[int] = set()
    error_windows = 0
    total = len(lines)

    for i, line in enumerate(lines):
        if any(p.search(line) for p in _ERROR_PATTERNS):
            error_windows += 1
            for j in range(max(0, i - _CONTEXT_BEFORE), min(total, i + _CONTEXT_AFTER + 1)):
                included.add(j)

    for i in range(max(0, total - _TAIL_LINES), total):
        included.add(i)

    sorted_idx = sorted(included)
    parts: list[str] = []
    prev = -1
    for idx in sorted_idx:
        if prev >= 0 and idx > prev + 1:
            parts.append(f"... [{idx - prev - 1} lines omitted] ...")
        parts.append(lines[idx])
        prev = idx

    text = "\n".join(parts)
    if len(text) > _MAX_CHARS:
        text = f"... [first {len(text) - _MAX_CHARS} chars truncated] ...\n" + text[len(text) - _MAX_CHARS:]

    return {
        "text": text,
        "totalLines": total,
        "extractedLines": len(sorted_idx),
        "errorWindows": error_windows,
    }


# ── AIS helpers ──────────────────────────────────────────────────────────────

async def _fetch_pod_instances(
    project_id: str, experiment_id: str, run_id: str,
) -> List[Dict[str, Any]]:
    url = (
        f"{settings.ais_experiment_base_url}/projects/{project_id}"
        f"/experiments/{experiment_id}/runs/{run_id}/instances"
    )
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            url,
            params={"current": 1, "pageSize": 20, "component": "Training", "ch": "ais-web"},
            headers={"Authorization": f"Bearer {settings.ais_token}"},
        )
        resp.raise_for_status()
        data = resp.json()
    return data.get("data", {}).get("data", [])


async def _fetch_pod_logs(
    project_id: str, experiment_id: str, pod_name: str, tail_lines: int = 1000,
) -> List[str]:
    """Connect to AIS WebSocket, collect all log lines, return as list."""
    cluster = settings.ais_log_cluster
    namespace = f"aip-svc-{project_id}"
    ws_url = (
        f"{settings.ais_log_base_url}/cluster/{cluster}"
        f"/namespace/{namespace}/pod/{pod_name}/logs"
        f"?containerName=all&source=training&objectId={experiment_id}"
        f"&projectId={project_id}&tailLines={tail_lines}&isShowTimestamp=true"
    )
    lines: list[str] = []

    async def _collect():
        async with websockets.connect(
            ws_url,
            additional_headers={"Authorization": f"Bearer {settings.ais_token}"},
            open_timeout=15,
        ) as ws:
            async for message in ws:
                text = message if isinstance(message, str) else message.decode("utf-8")
                lines.append(text)

    try:
        await asyncio.wait_for(_collect(), timeout=30)
    except asyncio.TimeoutError:
        logger.warning("Log fetch timed out for pod %s (collected %d lines)", pod_name, len(lines))
    except Exception:
        logger.exception("Log fetch failed for pod %s", pod_name)
    return lines


# ── Claude analysis ──────────────────────────────────────────────────────────

def _analyze_with_llm(pod_name: str, error_context: str) -> str:
    """Synchronous Claude call — run in executor from async context."""
    user_message = (
        f"Pod 名称：{pod_name}\n\n"
        "以下是从失败日志中提取的错误上下文（省略行已标注）：\n\n"
        f"```\n{error_context}\n```\n\n"
        "请分析该训练任务的失败原因并给出修复建议。"
    )
    client = anthropic_sdk.Anthropic(
        api_key=settings.compass_llm_api_key,
        base_url=settings.compass_llm_base_url,
    )
    response = client.messages.create(
        model=settings.compass_llm_model,
        max_tokens=1024,
        system=_ANALYZE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text


def _extract_summary(analysis_text: str) -> str:
    """Extract first sentence from '## 报错原因' section as summary."""
    lines = analysis_text.split("\n")
    capture = False
    for line in lines:
        if "报错原因" in line:
            capture = True
            continue
        if capture:
            stripped = line.strip()
            if not stripped or stripped.startswith(">") or stripped.startswith("#"):
                if stripped.startswith(">"):
                    continue
                if stripped.startswith("#"):
                    break
                continue
            return stripped[:500]
    return analysis_text[:200]


# ── Core analysis orchestrator ───────────────────────────────────────────────

async def _analyze_single_pod(
    project_id: str, experiment_id: str, pod: Dict[str, Any],
) -> Dict[str, Any]:
    """Analyze one pod: fetch logs → extract context → call LLM."""
    pod_name = pod["podName"]
    lines = await _fetch_pod_logs(project_id, experiment_id, pod_name)
    if not lines:
        return {"pod_name": pod_name, "error_context": "", "analysis": "", "logs_expired": True}

    extraction = extract_error_context(lines)
    loop = asyncio.get_event_loop()
    analysis = await loop.run_in_executor(None, _analyze_with_llm, pod_name, extraction["text"])

    return {
        "pod_name": pod_name,
        "error_context": extraction["text"],
        "analysis": analysis,
        "logs_expired": False,
    }


async def _run_analysis(run_id: int) -> None:
    """Full analysis pipeline for a single experiment run."""
    async with AsyncSessionLocal() as session:
        repo = ExperimentRunRepository(session)
        run = await repo.get_by_id(run_id)
        if run is None:
            logger.warning("Run %d not found, skipping analysis", run_id)
            return
        if run.experiment_run_status != 3:
            logger.info("Run %d is not FAILED (status=%d), skipping", run_id, run.experiment_run_status)
            return

        # Atomic claim: only proceed if failure_analysis is empty (NULL or '')
        result = await session.execute(
            sa_text(
                "UPDATE compass_experiment_runs "
                "SET failure_analysis = :claiming "
                "WHERE id = :run_id AND (failure_analysis IS NULL OR failure_analysis = '')"
            ),
            {"run_id": run_id, "claiming": json.dumps({"status": "analyzing"})},
        )
        await session.commit()
        if result.rowcount == 0:
            logger.info("Run %d already claimed for analysis, skipping", run_id)
            return

    # Fetch pods and analyze outside the DB session
    try:
        pods = await _fetch_pod_instances(
            run.ais_project_id, run.ais_experiment_id, run.ais_experiment_run_id,
        )
        if not pods:
            raise RuntimeError("No pod instances returned from AIS")

        # Analyze first pod, then rest in parallel
        first_result = await _analyze_single_pod(run.ais_project_id, run.ais_experiment_id, pods[0])
        pod_results = [first_result]

        if len(pods) > 1:
            rest = await asyncio.gather(
                *[_analyze_single_pod(run.ais_project_id, run.ais_experiment_id, p) for p in pods[1:]],
                return_exceptions=True,
            )
            for r in rest:
                if isinstance(r, Exception):
                    logger.warning("Pod analysis failed: %s", r)
                else:
                    pod_results.append(r)

        all_expired = all(r.get("logs_expired") for r in pod_results)
        if all_expired:
            analysis_json = json.dumps({
                "status": "failed",
                "error": "Pod 日志已过期被清理，无法进行失败归因分析。请在实验失败后尽早查看归因结果，避免日志过期。",
                "analyzed_at": datetime.now(timezone.utc).isoformat(),
            }, ensure_ascii=False)
        else:
            for r in pod_results:
                if r.get("logs_expired"):
                    r["analysis"] = "该 Pod 日志已过期被清理，无法分析。"
                r.pop("logs_expired", None)

            first_valid = next((r for r in pod_results if r["analysis"]), None)
            summary = _extract_summary(first_valid["analysis"]) if first_valid else "部分 Pod 日志已过期"
            analysis_json = json.dumps({
                "status": "done",
                "summary": summary,
                "analyzed_at": datetime.now(timezone.utc).isoformat(),
                "pods": pod_results,
            }, ensure_ascii=False)

    except Exception as e:
        logger.exception("Failure analysis failed for run %d", run_id)
        analysis_json = json.dumps({
            "status": "failed",
            "error": str(e)[:1000],
            "analyzed_at": datetime.now(timezone.utc).isoformat(),
        }, ensure_ascii=False)

    # Write results back
    async with AsyncSessionLocal() as session:
        await session.execute(
            sa_text("UPDATE compass_experiment_runs SET failure_analysis = :data WHERE id = :run_id"),
            {"run_id": run_id, "data": analysis_json},
        )
        await session.commit()


async def trigger_failure_analysis(run_id: int) -> None:
    """Entry point — called via asyncio.create_task from status update or scheduled backfill."""
    async with _analysis_semaphore:
        try:
            await _run_analysis(run_id)
        except Exception:
            logger.exception("Unhandled error in failure analysis for run %d", run_id)


# ── Scheduled one-shot task ──────────────────────────────────────────────────

@register_task("failure_analysis.run", description="Analyze failure for a single experiment run")
async def run_failure_analysis_task(payload: Optional[Dict[str, Any]] = None):
    """One-shot task: analyze a single FAILED run. Payload: {"run_id": int}."""
    if not payload or "run_id" not in payload:
        logger.error("failure_analysis.run called without run_id in payload")
        return
    await trigger_failure_analysis(payload["run_id"])
