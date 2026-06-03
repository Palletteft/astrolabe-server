"""SeaTalk Bot 事件处理：意图识别 + agentic eval task 录入 + aenv 版本管理"""
import json
import logging
import re
from typing import Literal

from app.infra.db import AsyncSessionLocal
from app.infra.seatalk.client import gpu_monitor_bot_client
from app.infra.db.models.eval_category import EvalCategory

logger = logging.getLogger(__name__)

_HELP_KEYWORDS = {"help", "hi", "hello", "你好", "帮助", "?", "？", ""}
_CREATE_KEYWORDS = {"录入", "create", "创建", "录入eval", "create eval", "eval task", "录入 eval task", "创建eval"}
_UPDATE_AENV_KEYWORDS = {"更新aenv", "更新 aenv", "改aenv", "改 aenv", "update aenv", "aenv版本", "aenv 版本"}

_REQUIRED_FIELDS = ("l1", "l2", "task_name")

_HELP_TEXT = """\
Hi! 我是 Compass Admin Bot 🤖

目前支持的功能：
• 录入 agentic eval task — 回复「录入」开始
• 更新 eval aenv 版本 — 回复「更新aenv terminal-bench-v2 1.0.18」

Harness 类型的 task 请在 Compass 平台 Evaluations 页面录入。"""

_TEMPLATE_TEXT = """\
请按以下格式回复（每行一个字段，* 为必填）：

l1: <一级分类, 如 Agent> *
l2: <二级分类, 如 TerminalBench> *
task_name: <任务名称, 如 terminal-bench-v2> *
aenv: <aenv 镜像名@版本, 如 terminal-bench-v2@1.0.17> *
workdir: <工作目录, 如 /home/user/Harbor-new>"""

# 常见拼写错误 → 正确字段名
_FIELD_ALIASES = {
    "tast_type": "task_type",
    "tasktype": "task_type",
    "task_typ": "task_type",
    "taskname": "task_name",
    "task_nam": "task_name",
    "require_aenv": "requires_aenv",
    "requiresaenv": "requires_aenv",
    "requires_env": "requires_aenv",
}


def _strip_mentions(text: str) -> str:
    """去掉 @xxx 提及标记，只保留有效内容。"""
    cleaned = re.sub(r"@\S+", "", text).strip()
    return cleaned


def detect_intent(plain_text: str) -> Literal["help", "create_eval", "parse_eval_task", "update_aenv"]:
    """根据消息文本识别用户意图。"""
    text = _strip_mentions(plain_text).lower().strip()

    if not text or text in _HELP_KEYWORDS:
        return "help"

    for kw in _UPDATE_AENV_KEYWORDS:
        if text.startswith(kw):
            return "update_aenv"

    for kw in _CREATE_KEYWORDS:
        if kw in text:
            return "create_eval"

    if "l1:" in text or "l1：" in text or "task_name:" in text or "task_name：" in text:
        return "parse_eval_task"

    return "help"


def _parse_eval_task_text(text: str) -> tuple[dict, list[str]]:
    """解析用户发送的 key: value 格式文本。"""
    fields: dict = {}
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        sep = ":" if ":" in line else ("：" if "：" in line else None)
        if sep is None:
            continue
        key, _, value = line.partition(sep)
        key = key.strip().lower().replace(" ", "_")
        value = value.strip()
        if not key or not value:
            continue
        # 纠正常见拼写错误
        key = _FIELD_ALIASES.get(key, key)
        fields[key] = value

    result: dict = {}
    for f in ("l1", "l2", "task_name"):
        if f in fields:
            result[f] = fields[f]

    # bot 只录入 agent 类型
    result["task_type"] = "agent"
    result["requires_aenv"] = 1

    # aenv + workdir → agent_config JSON
    agent_cfg = {}
    if "aenv" in fields:
        agent_cfg["aenv"] = fields["aenv"]
    if "workdir" in fields:
        agent_cfg["workdir"] = fields["workdir"]
    if agent_cfg:
        result["agent_config"] = json.dumps(agent_cfg)

    missing = [f for f in _REQUIRED_FIELDS if f not in result]
    if "aenv" not in fields:
        missing.append("aenv")
    return result, missing


async def _reply(group_id: str, thread_id: str, text: str) -> None:
    try:
        await gpu_monitor_bot_client.send_message_to_group_thread(text, group_id, thread_id)
    except Exception:
        logger.exception("Failed to send thread reply to group_id=%s thread_id=%s", group_id, thread_id)


async def handle_help(group_id: str, thread_id: str) -> None:
    await _reply(group_id, thread_id, _HELP_TEXT)


async def handle_create_eval_prompt(group_id: str, thread_id: str) -> None:
    await _reply(group_id, thread_id, _TEMPLATE_TEXT)


async def handle_parse_and_create_eval(group_id: str, thread_id: str, text: str) -> None:
    """解析用户文本，创建 eval category 记录，在 thread 中回复结果。"""
    fields, missing = _parse_eval_task_text(text)
    if missing:
        await _reply(group_id, thread_id, f"❌ 缺少必填字段：{', '.join(missing)}。请补全后重新发送。")
        return

    try:
        cat = EvalCategory(**fields)
    except Exception as e:
        await _reply(group_id, thread_id, f"❌ 参数解析失败：{e}")
        return

    try:
        from sqlalchemy import select

        async with AsyncSessionLocal() as session:
            existing = (await session.execute(
                select(EvalCategory).where(EvalCategory.task_name == cat.task_name)
            )).scalar_one_or_none()
            if existing:
                await _reply(group_id, thread_id,
                    f"⚠️ task_name「{cat.task_name}」已存在（ID: {existing.id}，L1: {existing.l1}，L2: {existing.l2}）。")
                return

            session.add(cat)
            await session.flush()
            await session.refresh(cat)
            await session.commit()

        lines = [f"✅ Eval task 录入成功！ID: {cat.id}"]
        lines.append(f"  L1: {cat.l1}")
        lines.append(f"  L2: {cat.l2}")
        lines.append(f"  Task Name: {cat.task_name}")
        if cat.task_type:
            lines.append(f"  Task Type: {cat.task_type}")
        if cat.requires_aenv:
            lines.append(f"  Requires Aenv: Yes")
        if cat.agent_config:
            lines.append(f"  Agent Config: {cat.agent_config}")
        await _reply(group_id, thread_id, "\n".join(lines))
    except Exception as e:
        logger.exception("Failed to create eval category from bot")
        await _reply(group_id, thread_id, f"❌ 创建失败：{str(e)[:300]}")


def _parse_update_aenv_args(plain_text: str) -> tuple[str, str] | None:
    """从文本中提取 aenv 名称和新版本号。

    支持格式：
      更新aenv terminal-bench-v2 1.0.18
      update aenv terminal-bench-v2@1.0.18
    """
    text = _strip_mentions(plain_text).strip()
    # 去掉开头的关键词
    for kw in sorted(_UPDATE_AENV_KEYWORDS, key=len, reverse=True):
        if text.lower().startswith(kw):
            text = text[len(kw):].strip()
            break

    # 格式1: name@version
    if "@" in text:
        parts = text.split("@", 1)
        name = parts[0].strip()
        version = parts[1].strip()
        if name and version:
            return name, version

    # 格式2: name version
    parts = text.split()
    if len(parts) >= 2:
        return parts[0], parts[1]

    return None


async def handle_update_aenv(group_id: str, thread_id: str, text: str) -> None:
    """更新 eval category 中的 aenv 版本。"""
    parsed = _parse_update_aenv_args(text)
    if not parsed:
        await _reply(group_id, thread_id, "❌ 格式：更新aenv <名称> <新版本>\n例如：更新aenv terminal-bench-v2 1.0.18")
        return

    aenv_name, new_version = parsed
    new_aenv_value = f"{aenv_name}@{new_version}"

    from sqlalchemy import select

    try:
        async with AsyncSessionLocal() as session:
            cats = (await session.execute(
                select(EvalCategory).where(EvalCategory.agent_config.isnot(None))
            )).scalars().all()

            updated = []
            for cat in cats:
                try:
                    ac = json.loads(cat.agent_config)
                except (json.JSONDecodeError, TypeError):
                    continue
                aenv_val = ac.get("aenv", "")
                # 匹配 aenv 名称（@前面的部分）
                current_name = aenv_val.split("@")[0] if "@" in aenv_val else aenv_val
                if current_name != aenv_name:
                    continue
                old_aenv_val = aenv_val
                ac["aenv"] = new_aenv_value
                cat.agent_config = json.dumps(ac)
                session.add(cat)
                updated.append((cat.id, cat.task_name, old_aenv_val))

            if not updated:
                await _reply(group_id, thread_id, f"⚠️ 没有找到使用「{aenv_name}」的 eval category")
                return

            await session.commit()

        lines = [f"✅ 已将 {len(updated)} 条 eval category 的 aenv 更新为 {new_aenv_value}："]
        for cat_id, task_name, old_val in updated:
            lines.append(f"  • {task_name}（ID: {cat_id}）{old_val} → {new_aenv_value}")
        await _reply(group_id, thread_id, "\n".join(lines))
    except Exception:
        logger.exception("Failed to update aenv version via bot")
        await _reply(group_id, thread_id, "❌ 更新失败，请稍后重试")
