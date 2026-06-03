"""与「已完成」评测任务参数对齐，用于提交前重复检测。"""
from __future__ import annotations

import json
from typing import Any, Optional, Union

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.evaluate_task import EVALUATE_TASK_COMPLETED_AT_PENDING, EvaluateTask
from app.schemas.evaluate import TaskStatus, WriteEvaluateTaskRequest


def _is_completed_for_duplicate(task_status: Optional[str]) -> bool:
    """与回调实际写入值对齐：除 Completed 外，常见成功态为 success（见 TaskCallbackRequest）。"""
    if not task_status or not str(task_status).strip():
        return False
    s = str(task_status).strip()
    if s == TaskStatus.COMPLETED.value:
        return True
    return s.lower() == "success"


def normalize_task_list_for_compare(raw: Union[str, list[Any], Any]) -> str:
    """任务列表规范化为可比较字符串（字符串列表按字典序排序；['all'] 单独规范）。"""
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return "[]"
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return json.dumps([raw], ensure_ascii=False)
    else:
        data = raw
    if not isinstance(data, list):
        return json.dumps(data, sort_keys=True, ensure_ascii=False)
    if len(data) == 1 and data[0] == "all":
        return json.dumps(["all"], ensure_ascii=False)
    if all(isinstance(x, str) for x in data):
        return json.dumps(sorted(data), ensure_ascii=False)
    return json.dumps(data, sort_keys=True, ensure_ascii=False)


def normalize_model_config_for_compare(
    *,
    params: Any = None,
    json_str: Optional[str] = None,
) -> str:
    """与写入 DB 时 model_config_json 语义对齐（排除 None 字段后排序序列化）。"""
    if params is not None:
        if hasattr(params, "model_dump"):
            obj = params.model_dump(exclude_none=True)
        elif isinstance(params, dict):
            obj = {k: v for k, v in params.items() if v is not None}
        else:
            obj = {}
    elif json_str and json_str.strip():
        try:
            obj = json.loads(json_str)
        except json.JSONDecodeError:
            return json_str.strip()
    else:
        obj = {}
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _norm_path(p: Optional[str]) -> str:
    return (p or "").strip()


def _should_skip_model_path_compare(body: WriteEvaluateTaskRequest, row: EvaluateTask) -> bool:
    """两侧均通过 framework + model_version 走推理时，model_path 会被服务端改写，不参与比较。"""
    return bool(
        body.framework_id
        and body.model_version_id
        and row.framework_id
        and row.model_version_id
    )


def submission_matches_completed_row(body: WriteEvaluateTaskRequest, row: EvaluateTask) -> bool:
    if not _is_completed_for_duplicate(row.task_status):
        return False
    if row.model_name != body.model_name:
        return False
    if row.sheet_name != body.sheet_name:
        return False
    if row.model_type != body.model_type:
        return False
    if row.priority != body.priority:
        return False
    if (row.framework_id or 0) != (body.framework_id or 0):
        return False
    if (row.model_version_id or 0) != (body.model_version_id or 0):
        return False
    if (row.model_repo_id or 0) != (body.model_repo_id or 0):
        return False
    if normalize_task_list_for_compare(body.task_list) != normalize_task_list_for_compare(row.task_list):
        return False
    want_cfg = normalize_model_config_for_compare(params=body.model_config_params)
    got_cfg = normalize_model_config_for_compare(json_str=row.model_config_json)
    if want_cfg != got_cfg:
        return False
    if not _should_skip_model_path_compare(body, row):
        if _norm_path(body.model_path) != _norm_path(row.model_path):
            return False
    return True


async def find_completed_duplicate_task(
    session: AsyncSession,
    body: WriteEvaluateTaskRequest,
) -> Optional[EvaluateTask]:
    """
    查找与当前提交参数一致的「已完成」任务（忽略 name / remark / creator）。
    先在 DB 上做粗筛，再在 Python 中比对 task_list、model_config、model_path。
    """
    completed_cond = or_(
        EvaluateTask.task_status == TaskStatus.COMPLETED.value,
        func.lower(EvaluateTask.task_status) == "success",
    )
    conditions = [
        completed_cond,
        EvaluateTask.completed_at > EVALUATE_TASK_COMPLETED_AT_PENDING,
        EvaluateTask.model_name == body.model_name,
        EvaluateTask.sheet_name == body.sheet_name,
        EvaluateTask.model_type == body.model_type,
        EvaluateTask.priority == body.priority,
        EvaluateTask.framework_id == (body.framework_id if body.framework_id is not None else 0),
        EvaluateTask.model_version_id == (body.model_version_id if body.model_version_id is not None else 0),
        EvaluateTask.model_repo_id == (body.model_repo_id if body.model_repo_id is not None else 0),
    ]

    stmt = (
        select(EvaluateTask)
        .where(*conditions)
        .order_by(EvaluateTask.completed_at.desc())
        .limit(80)
    )
    result = await session.execute(stmt)
    candidates = result.scalars().all()

    for row in candidates:
        if submission_matches_completed_row(body, row):
            return row
    return None
