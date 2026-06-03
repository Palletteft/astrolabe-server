"""数据质量评估 API 路由"""
import json
import logging
import random
from typing import Any, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db import get_session
from app.infra.compass.client import get_user_email_from_cookie
from app.infra.db.models.dq_eval_task import DqEvalTask
from app.infra.db.models.dq_prompt_version import DqPromptVersion
from app.repositories.dq_eval_task_repository import DqEvalTaskRepository
from app.repositories.dq_prompt_version_repository import DqPromptVersionRepository
from app.schemas.data_quality import (
    AvailableModel,
    CreateEvalTaskRequest,
    CreatePromptVersionRequest,
    EvalTaskDetailResponse,
    EvalTaskItem,
    EvalTaskListResponse,
    ModelsListResponse,
    ParseDatasetRequest,
    ParseDatasetResponse,
    PromptVersionDetail,
    PromptVersionDetailResponse,
    PromptVersionItem,
    PromptVersionListResponse,
)
from app.services.data_quality.dataset_parser import parse_dataset_format
from app.services.data_quality.eval_task_service import EvalTaskService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/data-quality", tags=["DataQuality"])


# ── Prompt Version APIs ───────────────────────────────────────────────────────

@router.get("/prompts", response_model=PromptVersionListResponse)
async def list_prompts(
    project_id: Optional[int] = None,
    session: AsyncSession = Depends(get_session),
) -> PromptVersionListResponse:
    repo = DqPromptVersionRepository(session)
    items = await repo.list_all(project_id=project_id)
    return PromptVersionListResponse(
        code=0,
        message="success",
        data=[PromptVersionItem.model_validate(i) for i in items],
    )


@router.get("/prompts/{prompt_id}", response_model=PromptVersionDetailResponse)
async def get_prompt(
    prompt_id: int,
    session: AsyncSession = Depends(get_session),
) -> PromptVersionDetailResponse:
    repo = DqPromptVersionRepository(session)
    obj = await repo.get_by_id(prompt_id)
    if obj is None:
        raise HTTPException(status_code=404, detail=f"Prompt version {prompt_id} not found")
    return PromptVersionDetailResponse(
        code=0,
        message="success",
        data=PromptVersionDetail.model_validate(obj),
    )


@router.post("/prompts", response_model=PromptVersionDetailResponse)
async def create_prompt(
    body: CreatePromptVersionRequest,
    session: AsyncSession = Depends(get_session),
) -> PromptVersionDetailResponse:
    repo = DqPromptVersionRepository(session)
    obj = DqPromptVersion(
        project_id=body.project_id,
        prompt_id=body.prompt_id,
        version=body.version,
        name=body.name,
        description=body.description,
        system_prompt=body.system_prompt,
        user_prompt=body.user_prompt,
        tools=body.tools,
        is_active=0,
    )
    created = await repo.create(obj)
    return PromptVersionDetailResponse(
        code=0,
        message="success",
        data=PromptVersionDetail.model_validate(created),
    )


@router.put("/prompts/{prompt_id}/activate", response_model=PromptVersionDetailResponse)
async def activate_prompt(
    prompt_id: int,
    session: AsyncSession = Depends(get_session),
) -> PromptVersionDetailResponse:
    repo = DqPromptVersionRepository(session)
    obj = await repo.activate(prompt_id)
    if obj is None:
        raise HTTPException(status_code=404, detail=f"Prompt version {prompt_id} not found")
    return PromptVersionDetailResponse(
        code=0,
        message="success",
        data=PromptVersionDetail.model_validate(obj),
    )


# ── Dataset Parse API ─────────────────────────────────────────────────────────

@router.post("/parse-dataset", response_model=ParseDatasetResponse)
async def parse_dataset(
    body: ParseDatasetRequest,
    session: AsyncSession = Depends(get_session),
) -> ParseDatasetResponse:
    try:
        result = await parse_dataset_format(
            session,
            dataset_version_id=body.dataset_version_id,
            namespace=body.namespace,
            repo_name=body.name,
            version_seq=body.version_seq,
        )
        return ParseDatasetResponse(code=0, message="success", data=result)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


# ── Eval Task APIs ────────────────────────────────────────────────────────────

@router.get("/tasks", response_model=EvalTaskListResponse)
async def list_tasks(
    page: int = 1,
    page_size: int = 20,
    project_id: Optional[int] = None,
    dataset_repo_id: Optional[int] = None,
    status: Optional[str] = None,
    creator: Optional[str] = None,
    model: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
) -> EvalTaskListResponse:
    repo = DqEvalTaskRepository(session)
    items, total = await repo.list_tasks(
        limit=page_size,
        offset=(page - 1) * page_size,
        project_id=project_id,
        dataset_repo_id=dataset_repo_id,
        status=status,
        creator=creator,
        model=model,
    )

    # Enrich with dataset name/version
    from app.infra.db.models.dataset_repo import DatasetRepo
    from app.infra.db.models.dataset_version_tb import DatasetVersionTb
    from sqlalchemy import select

    repo_ids = {i.dataset_repo_id for i in items}
    ver_ids = {i.dataset_version_id for i in items}

    repo_map: dict[int, str] = {}
    if repo_ids:
        result = await session.execute(select(DatasetRepo).where(DatasetRepo.id.in_(repo_ids)))
        for r in result.scalars().all():
            repo_map[r.id] = f"{r.namespace}/{r.repo_name}"

    ver_map: dict[int, str] = {}
    if ver_ids:
        result = await session.execute(select(DatasetVersionTb).where(DatasetVersionTb.id.in_(ver_ids)))
        for v in result.scalars().all():
            ver_map[v.id] = v.version_seq or str(v.id)

    prompt_ids = {i.prompt_version_id for i in items if i.prompt_version_id}
    prompt_map: dict[int, DqPromptVersion] = {}
    if prompt_ids:
        result = await session.execute(select(DqPromptVersion).where(DqPromptVersion.id.in_(prompt_ids)))
        for p in result.scalars().all():
            prompt_map[p.id] = p

    enriched = []
    for i in items:
        item = EvalTaskItem.model_validate(i)
        item.dataset_name = repo_map.get(i.dataset_repo_id)
        item.dataset_version = ver_map.get(i.dataset_version_id)
        pv = prompt_map.get(i.prompt_version_id)
        if pv:
            item.prompt_name = pv.name
            item.prompt_version = pv.version
        enriched.append(item)

    return EvalTaskListResponse(
        code=0,
        message="success",
        data=enriched,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/tasks/{task_id}", response_model=EvalTaskDetailResponse)
async def get_task(
    task_id: int,
    session: AsyncSession = Depends(get_session),
) -> EvalTaskDetailResponse:
    repo = DqEvalTaskRepository(session)
    obj = await repo.get_by_id(task_id)
    if obj is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    from app.infra.db.models.dataset_repo import DatasetRepo
    from app.infra.db.models.dataset_version_tb import DatasetVersionTb
    from sqlalchemy import select

    item = EvalTaskItem.model_validate(obj)

    result = await session.execute(select(DatasetRepo).where(DatasetRepo.id == obj.dataset_repo_id))
    repo_obj = result.scalar_one_or_none()
    if repo_obj:
        item.dataset_name = f"{repo_obj.namespace}/{repo_obj.repo_name}"

    result = await session.execute(select(DatasetVersionTb).where(DatasetVersionTb.id == obj.dataset_version_id))
    ver_obj = result.scalar_one_or_none()
    if ver_obj:
        item.dataset_version = ver_obj.version_seq or str(ver_obj.id)

    if obj.prompt_version_id:
        result = await session.execute(select(DqPromptVersion).where(DqPromptVersion.id == obj.prompt_version_id))
        pv_obj = result.scalar_one_or_none()
        if pv_obj:
            item.prompt_name = pv_obj.name
            item.prompt_version = pv_obj.version

    return EvalTaskDetailResponse(
        code=0,
        message="success",
        data=item,
    )


@router.post("/tasks", response_model=EvalTaskDetailResponse)
async def create_task(
    body: CreateEvalTaskRequest,
    request: Request,
    cookie: Optional[str] = Header(None, alias="Cookie"),
    session: AsyncSession = Depends(get_session),
) -> EvalTaskDetailResponse:
    """Create a data quality evaluation task.

    Reads dataset from S3, samples rows, builds batch JSONL, submits to LLM gateway.
    """
    creator_email: Optional[str] = None
    if cookie:
        creator_email = await get_user_email_from_cookie(cookie)

    import random as _random
    from app.services.dataset.dataset_portal_service import DatasetPortalService
    from app.services.data_quality.batch_builder import extract_field, resolve_image_base64
    from app.repositories.dq_prompt_version_repository import DqPromptVersionRepository
    from app.infra.db.models.dataset_repo import DatasetRepo
    from app.infra.db.models.dataset_version_tb import DatasetVersionTb
    from sqlalchemy import select

    svc = EvalTaskService(session)

    # 1. Resolve dataset repo
    repo_result = await session.execute(select(DatasetRepo).where(DatasetRepo.id == body.dataset_repo_id))
    repo_obj = repo_result.scalar_one_or_none()
    if not repo_obj:
        raise HTTPException(status_code=404, detail="Dataset repo not found")
    ds_name = f"{repo_obj.namespace}/{repo_obj.repo_name}"
    namespace, repo_name = repo_obj.namespace, repo_obj.repo_name

    # 2. Resolve dataset version
    ver_result = await session.execute(select(DatasetVersionTb).where(DatasetVersionTb.id == body.dataset_version_id))
    ver_obj = ver_result.scalar_one_or_none()
    if not ver_obj:
        raise HTTPException(status_code=404, detail="Dataset version not found")

    portal_svc = DatasetPortalService(session)

    # Parse all_configs (needed for fallback split detection and delivery_meta)
    import json as _json
    all_configs = ver_obj.all_configs
    if isinstance(all_configs, str):
        try:
            all_configs = _json.loads(all_configs)
        except _json.JSONDecodeError:
            all_configs = []
    if isinstance(all_configs, dict):
        all_configs = [all_configs]
    if not all_configs:
        all_configs = []

    # Extract delivery_meta from first config (for image resolution via DataToolChain)
    delivery_meta = all_configs[0].get("delivery_meta") if all_configs else None

    # 3. Determine which splits to read and their weights
    wc = dict(body.weight_config) if body.weight_config else {}
    merge_seed = int(wc.pop("merge_seed", body.seed)) if "merge_seed" in wc else body.seed

    # split entries: key format "subset/split" -> weight
    split_entries: list[tuple[str, str, float]] = []  # (subset, split, weight)
    if wc:
        for key, weight in wc.items():
            if "/" in key and weight > 0:
                subset_name, split_name = key.split("/", 1)
                split_entries.append((subset_name, split_name, float(weight)))
    else:
        # Fallback: first config, first split
        if not all_configs:
            raise HTTPException(status_code=400, detail="Dataset has no config")
        config = all_configs[0]
        subset_name = config.get("name", "default")
        splits = config.get("splits", [])
        split_name = splits[0].get("name", "train") if splits else "train"
        split_entries.append((subset_name, split_name, 1.0))

    if not split_entries:
        raise HTTPException(status_code=400, detail="No splits selected with positive weight")

    # 4. Read rows from each split
    read_limit = min(body.sample_count * 3, 10000)
    split_rows: list[tuple[list, float]] = []  # (rows, weight)
    for subset_name, split_name, weight in split_entries:
        rows_data = await portal_svc.list_rows(namespace, repo_name, subset_name, split_name, 0, read_limit)
        if rows_data and rows_data.rows:
            split_rows.append((rows_data.rows, weight))
            logger.info("Read %d rows from %s/%s (weight=%.2f)", len(rows_data.rows), subset_name, split_name, weight)

    if not split_rows:
        raise HTTPException(status_code=400, detail="No data rows found in selected splits")

    # 5. Interleave and sample
    if len(split_rows) == 1:
        all_rows = split_rows[0][0]
    else:
        # Interleave multiple splits using weighted round-robin (similar to HF interleave_datasets)
        total_weight = sum(w for _, w in split_rows)
        probabilities = [w / total_weight for _, w in split_rows]
        rng_merge = _random.Random(merge_seed)

        iterators = [iter(rows) for rows, _ in split_rows]
        all_rows = []
        exhausted = set()
        max_rows = sum(len(rows) for rows, _ in split_rows)
        while len(all_rows) < max_rows and len(exhausted) < len(iterators):
            idx = rng_merge.choices(range(len(iterators)), weights=probabilities, k=1)[0]
            if idx in exhausted:
                continue
            try:
                all_rows.append(next(iterators[idx]))
            except StopIteration:
                exhausted.add(idx)

    rng = _random.Random(body.seed)
    rng.shuffle(all_rows)
    sampled_rows = all_rows[:body.sample_count]

    # 6. Extract instruction/response per field_mapping
    field_map = body.field_mapping
    instr_mapping = field_map.get("instruction", "instruction")
    resp_mapping = field_map.get("response", "response")
    # Auto-detect multimodal: check cached_modalities on repo
    _modalities = (repo_obj.cached_modalities or "").lower()
    _has_image = "image" in _modalities
    image_field = field_map.get("image", "image") if _has_image else None

    def _build_samples() -> list:
        result = []
        for i, row in enumerate(sampled_rows):
            instruction = extract_field(row, instr_mapping)
            response = extract_field(row, resp_mapping)
            sample: dict = {
                "custom_id": f"{ds_name}#{i}",
                "instruction": instruction,
                "response": response,
            }
            if image_field:
                img_b64 = resolve_image_base64(row, image_field, delivery_meta)
                if img_b64:
                    sample["image_base64"] = img_b64
            result.append(sample)
        return result

    if image_field:
        import asyncio
        samples = await asyncio.to_thread(_build_samples)
    else:
        samples = _build_samples()

    # 7. Submit batch
    task = await svc.create_and_submit(
        name=body.name,
        project_id=body.project_id,
        dataset_repo_id=body.dataset_repo_id,
        dataset_version_id=body.dataset_version_id,
        schema_format=None,
        field_mapping=body.field_mapping,
        model=body.model,
        prompt_version_id=body.prompt_version_id,
        sample_count=body.sample_count,
        seed=body.seed,
        include_image=1 if _has_image else 0,
        weight_config=body.weight_config,
        creator=body.creator,
        samples=samples,
    )

    return EvalTaskDetailResponse(
        code=0,
        message="success",
        data=EvalTaskItem.model_validate(task),
    )


@router.post("/tasks/{task_id}/cancel")
async def cancel_task(
    task_id: int,
    session: AsyncSession = Depends(get_session),
):
    svc = EvalTaskService(session)
    success = await svc.cancel_task(task_id)
    if not success:
        raise HTTPException(status_code=400, detail="Task cannot be cancelled")
    return {"code": 0, "message": "Task cancelled"}


@router.delete("/tasks/{task_id}")
async def delete_task(
    task_id: int,
    session: AsyncSession = Depends(get_session),
):
    from app.infra.db.models.dq_eval_task import DqEvalTask

    task = await session.get(DqEvalTask, task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    await session.delete(task)
    await session.commit()
    return {"code": 0, "message": "Task deleted"}


# ── Models API ────────────────────────────────────────────────────────────────

@router.get("/models", response_model=ModelsListResponse)
async def list_models(
    session: AsyncSession = Depends(get_session),
) -> ModelsListResponse:
    svc = EvalTaskService(session)
    models = await svc.fetch_available_models()
    return ModelsListResponse(
        code=0,
        message="success",
        data=[AvailableModel(**m) for m in models],
    )


# ── File Content API ──────────────────────────────────────────────────────────

@router.get("/tasks/{task_id}/file/{file_type}")
async def get_file_content(
    task_id: int,
    file_type: str,
    session: AsyncSession = Depends(get_session),
):
    """Download input, output or error file content from LLM gateway.
    file_type: 'input', 'output' or 'error'
    """
    import httpx
    from app.infra.config import settings

    repo = DqEvalTaskRepository(session)
    task = await repo.get_by_id(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")

    if file_type == "input":
        file_id = task.input_file_id
    elif file_type == "output":
        file_id = task.output_file_id
    elif file_type == "error":
        file_id = task.error_file_id
    else:
        raise HTTPException(status_code=400, detail="file_type must be 'input', 'output', or 'error'")

    if not file_id:
        raise HTTPException(status_code=404, detail=f"No {file_type} file id for this task")

    svc = EvalTaskService(session)
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.get(
            f"{settings.llm_gateway_base_url}/files/{file_id}/content",
            headers=svc._auth_headers(task.model),
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Gateway returned {resp.status_code}")

        # Parse JSONL and return as JSON array
        lines = resp.text.strip().split("\n")
        import json
        records = []
        for line in lines:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    records.append({"raw": line})

        return {"code": 0, "message": "success", "data": records, "total": len(records)}


# ── Resolve Image ─────────────────────────────────────────────────────────────

from pydantic import BaseModel


class ResolveImageRequest(BaseModel):
    dataset_repo_id: int
    dataset_version_id: int
    image_field: str = "image"
    image_ref: str


@router.post("/resolve-image")
async def resolve_image(
    body: ResolveImageRequest,
    session: AsyncSession = Depends(get_session),
):
    """Resolve an image reference from a dataset row to base64 bytes via DataToolChain."""
    import asyncio
    import json as _json
    from sqlalchemy import select
    from app.infra.db.models.dataset_version_tb import DatasetVersionTb
    from app.services.data_quality.batch_builder import resolve_image_base64

    ver_result = await session.execute(
        select(DatasetVersionTb).where(DatasetVersionTb.id == body.dataset_version_id)
    )
    ver_obj = ver_result.scalar_one_or_none()
    if not ver_obj:
        raise HTTPException(status_code=404, detail="Dataset version not found")

    all_configs = ver_obj.all_configs
    if isinstance(all_configs, str):
        try:
            all_configs = _json.loads(all_configs)
        except _json.JSONDecodeError:
            all_configs = []
    if isinstance(all_configs, dict):
        all_configs = [all_configs]
    delivery_meta = all_configs[0].get("delivery_meta") if all_configs else None

    # Parse image_ref — could be a JSON dict (HF Image struct) or plain string path
    image_ref_parsed: Any = body.image_ref
    try:
        image_ref_parsed = _json.loads(body.image_ref)
    except (ValueError, _json.JSONDecodeError):
        pass

    row = {body.image_field: image_ref_parsed}

    image_b64 = await asyncio.to_thread(resolve_image_base64, row, body.image_field, delivery_meta)
    if not image_b64:
        raise HTTPException(status_code=404, detail="Could not resolve image")

    return {"code": 0, "message": "success", "data": {"image_base64": image_b64, "media_type": "image/jpeg"}}
