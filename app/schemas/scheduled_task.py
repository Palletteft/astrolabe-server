"""Scheduled Task 相关 Schema"""
from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.dataset_portal import BaseResponse


class ScheduledTaskItem(BaseModel):
    id: int
    task_name: str
    task_type: str
    description: str
    task_function: str
    schedule_type: str
    schedule_value: str
    task_payload: Optional[dict] = None
    enabled: int
    timeout_seconds: int
    max_retries: int
    last_run_at: Optional[int] = None
    last_run_status: Optional[str] = None
    last_run_duration_ms: Optional[int] = None
    last_error: Optional[str] = None
    next_run_at: Optional[int] = None
    executor_node: Optional[str] = None
    env_tag: Optional[str] = None
    created_by: str
    ctime: int
    mtime: int


class CreateScheduledTaskRequest(BaseModel):
    task_name: str = Field(max_length=128)
    task_type: str = Field(default="general", max_length=64)
    description: str = Field(default="")
    task_function: str = Field(max_length=256)
    schedule_type: str = Field(default="interval", pattern=r"^(interval|cron|once)$")
    schedule_value: str = Field(default="300", max_length=128)
    task_payload: Optional[dict] = None
    enabled: int = Field(default=1, ge=0, le=1)
    timeout_seconds: int = Field(default=90, ge=1)
    max_retries: int = Field(default=0, ge=0)


class UpdateScheduledTaskRequest(BaseModel):
    task_type: Optional[str] = Field(default=None, max_length=64)
    description: Optional[str] = None
    schedule_type: Optional[str] = Field(default=None, pattern=r"^(interval|cron|once)$")
    schedule_value: Optional[str] = Field(default=None, max_length=128)
    task_payload: Optional[dict] = None
    enabled: Optional[int] = Field(default=None, ge=0, le=1)
    timeout_seconds: Optional[int] = Field(default=None, ge=1)
    max_retries: Optional[int] = Field(default=None, ge=0)


class RegisteredFunction(BaseModel):
    key: str
    description: str


class ScheduledTaskListResponse(BaseResponse):
    data: List[ScheduledTaskItem]


class ScheduledTaskDetailResponse(BaseResponse):
    data: ScheduledTaskItem


class RegisteredFunctionListResponse(BaseResponse):
    data: List[RegisteredFunction]


class TriggerTaskResponse(BaseResponse):
    data: Optional[dict] = None
