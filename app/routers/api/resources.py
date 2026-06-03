"""Resource dashboard APIs."""
from datetime import date
from typing import Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db import get_session
from app.services.current_resource import (
    collect_mainline_gpu_activity,
    collect_mainline_gpu_current_resources,
    collect_mainline_gpu_daily_allocation,
    collect_mainline_gpu_daily_utilization,
    collect_mainline_gpu_hours,
    collect_mainline_gpu_hours_comparison,
    collect_mainline_gpu_hours_request_series,
    collect_mainline_gpu_hours_statistics_average,
    collect_mainline_gpu_queue_resources,
    collect_mainline_gpu_resources,
)
from app.services.experiment_resource import collect_experiment_gpu_resources

router = APIRouter(prefix="/api/v1/resources", tags=["Resources"])


@router.get("/current", summary="Resource current snapshot fallback")
async def get_resource_current():
    """Return an empty resource snapshot until the SPFS/SPOS resource backend is wired."""
    return {"code": 0, "message": "success", "data": {}}


@router.get("/trend", summary="Resource trend fallback")
async def get_resource_trend(
    project_id: int = Query(..., description="AIS project id"),
    resource_type: str = Query(..., description="Resource type, for example spfs"),
    days: int = Query(30, ge=1, le=90),
):
    """Return an empty trend until the SPFS/SPOS resource backend is wired."""
    _ = (project_id, resource_type, days)
    return {"code": 0, "message": "success", "data": []}


@router.get("/mainline-gpu", summary="Mainline GPU quota and utilization")
async def get_mainline_gpu_resources(
    start_date: Optional[date] = Query(None, description="Start date in YYYY-MM-DD, Asia/Singapore day boundary"),
    end_date: Optional[date] = Query(None, description="End date in YYYY-MM-DD, Asia/Singapore day boundary"),
    days: int = Query(7, ge=1, le=90, description="Fallback number of days when start_date/end_date are omitted"),
):
    try:
        data = await collect_mainline_gpu_resources(
            start_date=start_date,
            end_date=end_date,
            days=days,
        )
        return {"code": 0, "message": "success", "data": data}
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=(e.response.text or "")[:4000],
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/experiment-gpu", summary="Experiment GPU quota and utilization")
async def get_experiment_gpu_resources(
    start_date: Optional[date] = Query(None, description="Start date in YYYY-MM-DD, Asia/Singapore day boundary"),
    end_date: Optional[date] = Query(None, description="End date in YYYY-MM-DD, Asia/Singapore day boundary"),
    days: int = Query(7, ge=1, le=90, description="Fallback number of days when start_date/end_date are omitted"),
    session: AsyncSession = Depends(get_session),
):
    try:
        data = await collect_experiment_gpu_resources(
            session,
            start_date=start_date,
            end_date=end_date,
            days=days,
        )
        return {"code": 0, "message": "success", "data": data}
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=(e.response.text or "")[:4000],
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/mainline-gpu/current", summary="Mainline GPU current quota and utilization")
async def get_mainline_gpu_current_resources():
    try:
        data = await collect_mainline_gpu_current_resources()
        return {"code": 0, "message": "success", "data": data}
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=(e.response.text or "")[:4000],
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/mainline-gpu/queues", summary="Mainline GPU queue counts")
async def get_mainline_gpu_queue_resources():
    try:
        data = await collect_mainline_gpu_queue_resources()
        return {"code": 0, "message": "success", "data": data}
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=(e.response.text or "")[:4000],
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/mainline-gpu/daily-utilization", summary="Mainline GPU daily utilization")
async def get_mainline_gpu_daily_utilization(
    start_date: Optional[date] = Query(None, description="Start date in YYYY-MM-DD, Asia/Singapore day boundary"),
    end_date: Optional[date] = Query(None, description="End date in YYYY-MM-DD, Asia/Singapore day boundary"),
    days: int = Query(7, ge=1, le=90, description="Fallback number of days when start_date/end_date are omitted"),
):
    try:
        data = await collect_mainline_gpu_daily_utilization(
            start_date=start_date,
            end_date=end_date,
            days=days,
        )
        return {"code": 0, "message": "success", "data": data}
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=(e.response.text or "")[:4000],
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/mainline-gpu/daily-allocation", summary="Mainline daily requested GPU counts")
async def get_mainline_gpu_daily_allocation(
    start_date: Optional[date] = Query(None, description="Start date in YYYY-MM-DD, Asia/Singapore day boundary"),
    end_date: Optional[date] = Query(None, description="End date in YYYY-MM-DD, Asia/Singapore day boundary"),
    days: int = Query(7, ge=1, le=90, description="Fallback number of days when start_date/end_date are omitted"),
):
    try:
        data = await collect_mainline_gpu_daily_allocation(
            start_date=start_date,
            end_date=end_date,
            days=days,
        )
        return {"code": 0, "message": "success", "data": data}
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=(e.response.text or "")[:4000],
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/mainline-gpu/gpu-hours", summary="Mainline requested GPU hours from gpu_number_request series")
async def get_mainline_gpu_hours(
    start_date: Optional[date] = Query(None, description="Start date in YYYY-MM-DD, Asia/Singapore day boundary"),
    end_date: Optional[date] = Query(None, description="End date in YYYY-MM-DD, Asia/Singapore day boundary"),
    days: int = Query(7, ge=1, le=90, description="Fallback number of days when start_date/end_date are omitted"),
):
    try:
        data = await collect_mainline_gpu_hours(
            start_date=start_date,
            end_date=end_date,
            days=days,
        )
        return {"code": 0, "message": "success", "data": data}
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=(e.response.text or "")[:4000],
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/mainline-gpu/gpu-hours/statistics-average", summary="Mainline requested GPU hours from statistics/average rows")
async def get_mainline_gpu_hours_statistics_average(
    start_date: Optional[date] = Query(None, description="Start date in YYYY-MM-DD, Asia/Singapore day boundary"),
    end_date: Optional[date] = Query(None, description="End date in YYYY-MM-DD, Asia/Singapore day boundary"),
    days: int = Query(7, ge=1, le=90, description="Fallback number of days when start_date/end_date are omitted"),
):
    try:
        data = await collect_mainline_gpu_hours_statistics_average(
            start_date=start_date,
            end_date=end_date,
            days=days,
        )
        return {"code": 0, "message": "success", "data": data}
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=(e.response.text or "")[:4000],
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/mainline-gpu/gpu-hours/request-series", summary="Mainline requested GPU hours from gpu_number_request series")
async def get_mainline_gpu_hours_request_series(
    start_date: Optional[date] = Query(None, description="Start date in YYYY-MM-DD, Asia/Singapore day boundary"),
    end_date: Optional[date] = Query(None, description="End date in YYYY-MM-DD, Asia/Singapore day boundary"),
    days: int = Query(7, ge=1, le=90, description="Fallback number of days when start_date/end_date are omitted"),
):
    try:
        data = await collect_mainline_gpu_hours_request_series(
            start_date=start_date,
            end_date=end_date,
            days=days,
        )
        return {"code": 0, "message": "success", "data": data}
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=(e.response.text or "")[:4000],
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/mainline-gpu/gpu-hours/compare", summary="Compare Mainline requested GPU hour methods")
async def get_mainline_gpu_hours_compare(
    start_date: Optional[date] = Query(None, description="Start date in YYYY-MM-DD, Asia/Singapore day boundary"),
    end_date: Optional[date] = Query(None, description="End date in YYYY-MM-DD, Asia/Singapore day boundary"),
    days: int = Query(7, ge=1, le=90, description="Fallback number of days when start_date/end_date are omitted"),
):
    try:
        data = await collect_mainline_gpu_hours_comparison(
            start_date=start_date,
            end_date=end_date,
            days=days,
        )
        return {"code": 0, "message": "success", "data": data}
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=(e.response.text or "")[:4000],
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/mainline-gpu/activity", summary="Mainline GPU Tensor Core and SM activity")
async def get_mainline_gpu_activity(
    range_seconds: int = Query(3600, ge=60, le=90 * 24 * 3600, description="Fallback range in seconds when start/end are omitted"),
    start: Optional[int] = Query(None, description="Unix timestamp range start"),
    end: Optional[int] = Query(None, description="Unix timestamp range end"),
    step: int = Query(60, ge=15, le=3600, description="Prometheus query step in seconds"),
):
    try:
        data = await collect_mainline_gpu_activity(
            range_seconds=range_seconds,
            start=start,
            end=end,
            step=step,
        )
        return {"code": 0, "message": "success", "data": data}
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=(e.response.text or "")[:4000],
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
