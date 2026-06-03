"""Experiment queue API schemas."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class QuotaAllocationItem(BaseModel):
    quota_id: Optional[int] = None
    quota_type: str
    team_id: int = 0
    team_name: Optional[str] = None
    gpu_count: int


class QueueRunItem(BaseModel):
    run_id: int
    ais_project_id: str
    ais_experiment_id: str
    ais_experiment_run_id: str = ""
    run_name: str
    creator: str
    team_id: int
    team_name: Optional[str] = None
    gpu_required: int
    priority: int
    queued_at: Optional[datetime] = None
    position: int
    status: int
    public_status: int
    queue_state: str
    allocation: List[QuotaAllocationItem] = Field(default_factory=list)
    last_dispatch_error: Optional[str] = None


class QueueListData(BaseModel):
    total: int
    items: List[QueueRunItem]


class QueueListResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: QueueListData


class AisDirectRunItem(BaseModel):
    ais_project_id: str
    ais_experiment_id: str = ""
    experiment_name: str = ""
    ais_experiment_run_id: str = ""
    run_name: str
    creator: str
    gpu_required: int = 0
    instances_count: Optional[int] = None
    suit_description: Optional[str] = None
    start_time: Optional[int] = None
    run_time: Optional[int] = None
    status: str = "running"
    detail_error: Optional[str] = None


class AisDirectRunListData(BaseModel):
    total: int
    items: List[AisDirectRunItem]


class UpdateQueuePriorityRequest(BaseModel):
    priority: int = Field(ge=1, le=10)


class QueueActionResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: Optional[QueueRunItem] = None


class QuotaSummaryItem(BaseModel):
    quota_id: Optional[int] = None
    quota_type: str
    team_id: int = 0
    team_name: Optional[str] = None
    gpu_quota: int
    gpu_used: int
    gpu_available: int
    gpu_compass_used: Optional[int] = None
    gpu_ais_direct_used: Optional[int] = None


class QueueSummaryData(BaseModel):
    ais_project_id: str
    ais_total_quota: Optional[int] = None
    ais_occupied: Optional[int] = None
    active_run_count: int
    queued_run_count: int
    dispatching_run_count: int
    shared: QuotaSummaryItem
    dedicated: List[QuotaSummaryItem]


class QueueSummaryResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: QueueSummaryData


class ResourcePoolData(BaseModel):
    summary: QueueSummaryData
    managed: QueueListData
    other: AisDirectRunListData
    ais_error: Optional[str] = None


class ResourcePoolResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: ResourcePoolData
