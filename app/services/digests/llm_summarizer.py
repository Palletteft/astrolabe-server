"""LLM 总结器 — 调用 LLM Gateway 生成自然语言活动总结。"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict

import httpx

from app.infra.config import settings

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_DAILY = """\
你是 Compass 平台的智能助手。请根据下面的 JSON 数据，用中文总结该用户今天在平台上的活动进展。

要求：
1. 先给出一句话的总体概述
2. 按维度分别说明：数据集上传、实验运行（重点关注目标描述和完成/失败状态）、模型产出、评测任务
3. 如果有实验失败，突出说明
4. 如果某个维度没有活动，简单提一句「无相关活动」即可
5. 语言简洁，适合在即时通讯中阅读
6. 不要输出 JSON 格式，只输出自然语言
"""

_SYSTEM_PROMPT_WEEKLY = """\
你是 Compass 平台的智能助手。请根据下面的 JSON 数据，用中文总结该团队本周在平台上的活动进展。

要求：
1. 先给出团队整体概述（活跃人数、总体产出）
2. 按成员逐一总结关键活动（每人 1-2 句话）
3. 突出团队层面的关键成果和需要关注的问题（如实验失败率偏高）
4. 语言简洁，适合作为周报发送
5. 不要输出 JSON 格式，只输出自然语言
"""


async def generate_summary(
    structured_data: Dict[str, Any],
    digest_type: str = "daily",
) -> str:
    """调用 LLM Gateway 生成自然语言总结。

    Args:
        structured_data: PersonalDigestData 或 TeamDigestData 的 dict 表示
        digest_type: "daily" 或 "weekly"

    Returns:
        LLM 生成的自然语言总结文本
    """
    system_prompt = _SYSTEM_PROMPT_DAILY if digest_type == "daily" else _SYSTEM_PROMPT_WEEKLY
    user_content = json.dumps(structured_data, ensure_ascii=False, indent=2)

    # 截断过长的数据，避免超出 token 限制
    if len(user_content) > 30000:
        user_content = user_content[:30000] + "\n... (数据已截断)"

    headers = {
        "Authorization": f"Bearer {settings.llm_gateway_api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": settings.default_llm_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.3,
        "max_tokens": 2000,
    }

    url = f"{settings.llm_gateway_base_url}/chat/completions"
    logger.info("LLM summarizer: calling %s with model=%s", url, settings.default_llm_model)

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(url, json=payload, headers=headers)

    if resp.status_code != 200:
        logger.error("LLM summarizer failed: HTTP %s body=%s", resp.status_code, resp.text[:500])
        raise RuntimeError(f"LLM Gateway returned HTTP {resp.status_code}: {resp.text[:500]}")

    data = resp.json()
    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError("LLM Gateway returned empty choices")

    summary = choices[0].get("message", {}).get("content", "")
    if not summary:
        raise RuntimeError("LLM Gateway returned empty content")

    logger.info("LLM summarizer: generated %d chars summary", len(summary))
    return summary
