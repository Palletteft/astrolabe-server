"""定时采集 AIS 资源用量快照（SPFS / Dataset / Model Repo）"""

import asyncio
import json
import logging
from datetime import datetime
from typing import Any, Optional

import httpx

from app.infra.config import settings
from app.infra.db.database import AsyncSessionLocal
from app.infra.db.models.resource_snapshot import ResourceSnapshot
from app.services.task_registry import register_task

logger = logging.getLogger(__name__)

AIS_PROJECT_IDS = [123, 100497, 100500]
AIS_BASE = "https://ais.mlp.shopee.io"
USS_BASE = "https://statics-console.uss.shopee.io"


def _ais_cookies() -> dict[str, str]:
    return {"ais_token": settings.ais_cookie_token}


async def _fetch_filesystems(client: httpx.AsyncClient, project_id: int) -> list[dict]:
    url = f"{AIS_BASE}/api/filesystem/v1/filesystemmanagement/projects/{project_id}/filesystems"
    params = {"current": 1, "pageSize": 500, "projectId": project_id, "showType": "all", "ch": "ais-web"}
    resp = await client.get(url, params=params, cookies=_ais_cookies())
    resp.raise_for_status()
    return resp.json().get("data", {}).get("data", [])


async def _fetch_spfs_usage(client: httpx.AsyncClient, vol: dict) -> Optional[dict]:
    ak = vol.get("spfsAK", "")
    sk = vol.get("spfsSK", "")
    belong = vol.get("spfsBelong", "")
    uuid = vol.get("spfsUUID", "")
    vol_name = vol.get("subVolumeName", "")
    if not (ak and sk and belong and uuid):
        return None
    params = {
        "accountKey": ak, "ak": ak,
        "secretkey": sk, "sk": sk,
        "belong": belong, "uuid": uuid,
        "volumeName": vol_name,
        "current": 1, "pageSize": 10, "description": "",
    }
    try:
        resp = await client.get(
            f"{USS_BASE}/api/v3/spfs/volume/get_volume_list/",
            params=params,
            headers={"Referer": "https://space.shopee.io/"},
            timeout=15,
        )
        resp.raise_for_status()
        items = resp.json().get("data", [])
        if items:
            return items[0]
    except Exception:
        logger.warning("Failed to fetch SPFS usage for vol %s (uuid=%s)", vol.get("name"), uuid)
    return None


async def _collect_spfs(client: httpx.AsyncClient, project_id: int) -> dict:
    filesystems = await _fetch_filesystems(client, project_id)
    spfs_vols = [f for f in filesystems if f.get("underStorage") == "SPFS" and f.get("spfsUUID")]

    seen_uuids: set[str] = set()
    unique_vols: list[dict] = []
    for v in spfs_vols:
        uid = v["spfsUUID"]
        if uid not in seen_uuids:
            seen_uuids.add(uid)
            unique_vols.append(v)

    sem = asyncio.Semaphore(10)

    async def fetch_one(vol: dict) -> dict:
        async with sem:
            usage = await _fetch_spfs_usage(client, vol)
        capacity = usage.get("capacityGB", 0) if usage else 0
        used = usage.get("usedCapacityGB", 0) if usage else 0
        return {
            "name": vol.get("name", ""),
            "uuid": vol.get("spfsUUID", ""),
            "belong": vol.get("spfsBelong", ""),
            "subVolumeName": vol.get("subVolumeName", ""),
            "owner": vol.get("owner", ""),
            "capacityGB": capacity,
            "usedCapacityGB": round(used, 2),
        }

    results = await asyncio.gather(*[fetch_one(v) for v in unique_vols], return_exceptions=True)
    volumes = [r for r in results if isinstance(r, dict)]

    total_cap = sum(v["capacityGB"] for v in volumes)
    total_used = round(sum(v["usedCapacityGB"] for v in volumes), 2)

    return {
        "volumes": volumes,
        "total_count": len(volumes),
        "total_capacity_gb": total_cap,
        "total_used_gb": total_used,
    }


async def _collect_s3_storage_usage(client: httpx.AsyncClient, project_id: int) -> dict:
    """调 AIS storage/usage API 获取 S3 总用量（dataset + model），汇总所有 region"""
    ds_total = 0.0
    model_total = 0.0
    regions_data = []
    for region in (1, 2):
        try:
            params = {"projectId": project_id, "tenantId": 0, "region": region, "ch": "ais-web"}
            resp = await client.get(f"{AIS_BASE}/api/mfp-dataset-warehouse/v1/storage/usage", params=params, cookies=_ais_cookies())
            resp.raise_for_status()
            items = resp.json().get("data", [])
            if items:
                item = items[0]
                ds_total += item.get("datasetUsage", 0)
                model_total += item.get("modelUsage", 0)
                regions_data.append({"region": region, "dataset_gb": item.get("datasetUsage", 0), "model_gb": item.get("modelUsage", 0)})
        except Exception:
            logger.warning("Failed to fetch S3 storage usage for project %d region %d", project_id, region)
    return {
        "dataset_usage_gb": round(ds_total, 2),
        "model_usage_gb": round(model_total, 2),
        "total_usage_gb": round(ds_total + model_total, 2),
        "regions": regions_data,
    }


async def _collect_datasets(client: httpx.AsyncClient, project_id: int) -> dict:
    datasets: list[dict] = []
    page = 1
    page_size = 100
    while True:
        params = {"ch": "ais-web", "current": page, "pageSize": page_size, "projectId": project_id, "type": "all"}
        resp = await client.get(f"{AIS_BASE}/api/mfp-dataset-warehouse/datasets", params=params, cookies=_ais_cookies())
        resp.raise_for_status()
        body = resp.json().get("data", {})
        items = body.get("data", [])
        for it in items:
            datasets.append({
                "did": it.get("did"),
                "name": it.get("name", ""),
                "size": it.get("size", ""),
                "owner": it.get("owner", ""),
                "state": it.get("state"),
                "storagePath": it.get("storagePath", ""),
                "createTime": it.get("createTime"),
                "updateTime": it.get("updateTime"),
            })
        info = body.get("info", {})
        total = info.get("total", 0)
        if not items or page * page_size >= total:
            break
        page += 1

    total_size_gb = 0.0
    for d in datasets:
        raw = d.get("size", "")
        if isinstance(raw, str) and raw:
            try:
                parts = raw.strip().split()
                val = float(parts[0])
                unit = parts[1].upper() if len(parts) > 1 else "B"
                if unit == "TB":
                    val *= 1000
                elif unit == "MB":
                    val /= 1000
                elif unit == "KB":
                    val /= 1000000
                elif unit == "B":
                    val /= 1000000000
                total_size_gb += val
            except (ValueError, IndexError):
                pass

    return {
        "datasets": datasets,
        "total_count": len(datasets),
        "total_size_gb": round(total_size_gb, 2),
    }


async def _collect_model_repos(client: httpx.AsyncClient, project_id: int) -> dict:
    models: list[dict] = []
    page = 1
    page_size = 100
    while True:
        url = f"{AIS_BASE}/api/modelRepo/v1/modelrepo/projects/{project_id}/models"
        params = {"ch": "ais-web", "current": page, "modelType": "all", "moduleType": 1, "pageSize": page_size, "projectId": project_id}
        resp = await client.get(url, params=params, cookies=_ais_cookies())
        resp.raise_for_status()
        body = resp.json().get("data", {})
        items = body.get("data", [])
        if not items:
            break
        for it in items:
            models.append({
                "id": it.get("id"),
                "name": it.get("modelName", ""),
                "owner": it.get("owner", ""),
                "latestVersion": it.get("latestVersion", ""),
                "createTime": it.get("createTime", ""),
                "updateTime": it.get("updateTime", ""),
            })
        info = body.get("info", {})
        total = info.get("total", 0) or body.get("total", 0)
        if not total or page * page_size >= total:
            break
        page += 1

    return {
        "models": models,
        "total_count": len(models),
    }


async def _run_collection():
    async with httpx.AsyncClient(timeout=30) as client:
        async with AsyncSessionLocal() as session:
            now = datetime.now()
            for pid in AIS_PROJECT_IDS:
                logger.info("Collecting resource snapshot for project %d", pid)

                try:
                    spfs = await _collect_spfs(client, pid)
                    session.add(ResourceSnapshot(
                        ais_project_id=pid, resource_type="spfs",
                        snapshot_data=json.dumps(spfs, ensure_ascii=False), created_at=now,
                    ))
                    logger.info("Project %d SPFS: %d volumes, used %.1f GB / %.1f GB",
                                pid, spfs["total_count"], spfs["total_used_gb"], spfs["total_capacity_gb"])
                except Exception:
                    logger.exception("Failed to collect SPFS for project %d", pid)

                try:
                    ds = await _collect_datasets(client, pid)
                    s3_usage = await _collect_s3_storage_usage(client, pid)
                    ds.update(s3_usage)
                    session.add(ResourceSnapshot(
                        ais_project_id=pid, resource_type="ais_dataset",
                        snapshot_data=json.dumps(ds, ensure_ascii=False), created_at=now,
                    ))
                    logger.info("Project %d datasets: %d, S3 usage: dataset=%.1f GB, model=%.1f GB, total=%.1f GB",
                                pid, ds["total_count"], s3_usage["dataset_usage_gb"], s3_usage["model_usage_gb"], s3_usage["total_usage_gb"])
                except Exception:
                    logger.exception("Failed to collect datasets for project %d", pid)

                try:
                    mr = await _collect_model_repos(client, pid)
                    session.add(ResourceSnapshot(
                        ais_project_id=pid, resource_type="ais_model_repo",
                        snapshot_data=json.dumps(mr, ensure_ascii=False), created_at=now,
                    ))
                    logger.info("Project %d model repos: %d", pid, mr["total_count"])
                except Exception:
                    logger.exception("Failed to collect model repos for project %d", pid)

            # 比对上一次快照，检测被删除的 dataset/model repo 并记录存储占用
            for pid in AIS_PROJECT_IDS:
                for rtype in ("ais_dataset", "ais_model_repo"):
                    try:
                        await _detect_deleted_items(session, pid, rtype, now)
                    except Exception:
                        logger.exception("Failed to detect deleted %s for project %d", rtype, pid)

            await session.commit()
            logger.info("Resource snapshots saved for %d projects", len(AIS_PROJECT_IDS))


async def _detect_deleted_items(session, project_id: int, resource_type: str, current_time):
    """比对当前快照和上一次快照，找出被删除的 dataset/model repo，记录其存储占用"""
    from sqlalchemy import select, desc

    stmt = (
        select(ResourceSnapshot)
        .where(ResourceSnapshot.ais_project_id == project_id, ResourceSnapshot.resource_type == resource_type)
        .order_by(desc(ResourceSnapshot.created_at))
        .limit(2)
    )
    rows = (await session.execute(stmt)).scalars().all()
    if len(rows) < 2:
        return

    current_snap = json.loads(rows[0].snapshot_data)
    prev_snap = json.loads(rows[1].snapshot_data)

    if resource_type == "ais_dataset":
        current_ids = {d["did"] for d in current_snap.get("datasets", []) if d.get("did")}
        prev_items = {d["did"]: d for d in prev_snap.get("datasets", []) if d.get("did")}
        deleted = [v for k, v in prev_items.items() if k not in current_ids]
        if deleted:
            existing = current_snap.get("deleted_since_last", [])
            existing.extend([{"did": d["did"], "name": d.get("name", ""), "size": d.get("size", ""), "owner": d.get("owner", ""), "deleted_at": current_time.isoformat()} for d in deleted])
            current_snap["deleted_since_last"] = existing
            rows[0].snapshot_data = json.dumps(current_snap, ensure_ascii=False)
            logger.info("Project %d: %d datasets deleted since last snapshot: %s", project_id, len(deleted), [d.get("name") for d in deleted])

    elif resource_type == "ais_model_repo":
        current_ids = {m["id"] for m in current_snap.get("models", []) if m.get("id")}
        prev_items = {m["id"]: m for m in prev_snap.get("models", []) if m.get("id")}
        deleted = [v for k, v in prev_items.items() if k not in current_ids]
        if deleted:
            existing = current_snap.get("deleted_since_last", [])
            existing.extend([{"id": m["id"], "name": m.get("name", ""), "owner": m.get("owner", ""), "deleted_at": current_time.isoformat()} for m in deleted])
            current_snap["deleted_since_last"] = existing
            rows[0].snapshot_data = json.dumps(current_snap, ensure_ascii=False)
            logger.info("Project %d: %d model repos deleted since last snapshot: %s", project_id, len(deleted), [m.get("name") for m in deleted])


@register_task("resource_snapshot.collect", description="Collect SPFS/Dataset/ModelRepo usage snapshots for AIS projects")
async def collect_resource_snapshots(payload: Optional[dict[str, Any]] = None):
    await _run_collection()
