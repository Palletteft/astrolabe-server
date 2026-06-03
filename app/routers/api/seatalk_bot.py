"""SeaTalk Bot Webhook 回调端点"""
import hashlib
import hmac
import json
import logging

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request

from app.services.seatalk_bot_handler import (
    detect_intent,
    handle_create_eval_prompt,
    handle_help,
    handle_parse_and_create_eval,
    handle_update_aenv,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/seatalk", tags=["SeaTalk Bot"])

SIGNING_SECRET = "Kt3tJ-DTSVDLYcgzFLSp0nK2yKIMbU2f"

_EVENT_VERIFICATION = "event_verification"
_EVENT_MENTIONED = "new_mentioned_message_received_from_group_chat"
_EVENT_THREAD_MSG = "new_message_received_from_thread"


def _verify_signature(body: bytes, signature: str) -> bool:
    expected = hashlib.sha256(body + SIGNING_SECRET.encode()).hexdigest()
    return hmac.compare_digest(expected, signature)


async def _dispatch_bot_event(
    event_type: str,
    group_id: str,
    thread_id: str,
    plain_text: str,
) -> None:
    """在后台处理 bot 事件（意图识别 + 回复）。"""
    try:
        intent = detect_intent(plain_text)
        logger.info(
            "SeaTalk bot: event=%s group=%s thread=%s intent=%s text=%r",
            event_type, group_id, thread_id, intent, plain_text[:100],
        )

        if intent == "help":
            await handle_help(group_id, thread_id)
        elif intent == "create_eval":
            await handle_create_eval_prompt(group_id, thread_id)
        elif intent == "parse_eval_task":
            await handle_parse_and_create_eval(group_id, thread_id, plain_text)
        elif intent == "update_aenv":
            await handle_update_aenv(group_id, thread_id, plain_text)
    except Exception:
        logger.exception("SeaTalk bot: error handling event")


@router.post("/bot-callback")
async def bot_callback(request: Request, background_tasks: BackgroundTasks):
    body = await request.body()
    signature = request.headers.get("Signature", "")

    if not _verify_signature(body, signature):
        raise HTTPException(status_code=403, detail="Invalid signature")

    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON")

    event_type = data.get("event_type", "")

    # 1. 回调 URL 验证
    if event_type == _EVENT_VERIFICATION:
        event = data.get("event", {})
        challenge = event.get("seatalk_challenge", "")
        logger.info("SeaTalk bot: event_verification challenge=%s", challenge)
        return {"seatalk_challenge": challenge}

    # 2. @提及 / thread 消息
    if event_type in (_EVENT_MENTIONED, _EVENT_THREAD_MSG):
        event = data.get("event", {})
        group_id = event.get("group_id", "")
        message = event.get("message", {})
        message_id = message.get("message_id", "")
        thread_id = message.get("thread_id") or message_id
        text_obj = message.get("text", {})
        plain_text = text_obj.get("plain_text", "")

        if not group_id or not plain_text:
            logger.warning("SeaTalk bot: missing group_id or plain_text in event")
            return {"code": 0}

        background_tasks.add_task(_dispatch_bot_event, event_type, group_id, thread_id, plain_text)
        return {"code": 0}

    logger.info("SeaTalk bot: ignoring event_type=%s", event_type)
    return {"code": 0}
