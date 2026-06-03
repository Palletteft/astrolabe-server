"""数据质量评估 - 评估任务服务"""
import asyncio
import io
import json
import logging
import random
import tempfile
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.config import settings
from app.infra.db.models.dq_eval_task import DqEvalTask
from app.infra.db.models.dq_prompt_version import DqPromptVersion
from app.repositories.dq_eval_task_repository import DqEvalTaskRepository
from app.repositories.dq_prompt_version_repository import DqPromptVersionRepository
from app.services.data_quality.batch_builder import build_batch_jsonl

logger = logging.getLogger(__name__)


class EvalTaskService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.task_repo = DqEvalTaskRepository(session)
        self.prompt_repo = DqPromptVersionRepository(session)
        self.gateway_base = settings.llm_gateway_base_url
        self.gateway_key = settings.llm_gateway_api_key

    @staticmethod
    def _needs_provider_header(model: str) -> bool:
        """Compass/Qwen models (except Qwen3) don't need Provider header."""
        m = model.lower()
        if m.startswith("compass"):
            return False
        if m.startswith("qwen") and not m.startswith("qwen3"):
            return False
        return True

    def _headers(self, model: str = "") -> dict:
        h = {
            "Authorization": f"Bearer {self.gateway_key}",
            "Content-Type": "application/json",
        }
        if self._needs_provider_header(model):
            h["Provider"] = "OpenAI"
        return h

    def _auth_headers(self, model: str = "") -> dict:
        """Headers without Content-Type (for multipart uploads)."""
        h = {"Authorization": f"Bearer {self.gateway_key}"}
        if self._needs_provider_header(model):
            h["Provider"] = "OpenAI"
        return h

    async def create_and_submit(
        self,
        name: str,
        project_id: int,
        dataset_repo_id: int,
        dataset_version_id: int,
        schema_format: Optional[str],
        field_mapping: dict,
        model: str,
        prompt_version_id: int,
        sample_count: int,
        seed: int,
        include_image: int,
        weight_config: Optional[dict] = None,
        creator: Optional[str] = None,
        samples: Optional[List[Dict[str, Any]]] = None,
    ) -> DqEvalTask:
        """Create a task record and submit batch to LLM gateway.

        Args:
            samples: Pre-extracted samples with keys: custom_id, instruction, response, image_base64 (optional)
                     If None, caller must provide them separately.
        """
        # Get prompt version
        prompt = await self.prompt_repo.get_by_id(prompt_version_id)
        if prompt is None:
            raise ValueError(f"Prompt version {prompt_version_id} not found")

        # Create task record
        task = DqEvalTask(
            name=name,
            project_id=project_id,
            dataset_repo_id=dataset_repo_id,
            dataset_version_id=dataset_version_id,
            schema_format=schema_format,
            field_mapping=field_mapping,
            model=model,
            prompt_version_id=prompt_version_id,
            sample_count=sample_count,
            seed=seed,
            include_image=include_image,
            weight_config=weight_config,
            status="Uploading",
            total_samples=len(samples) if samples else 0,
            creator=creator,
        )
        task = await self.task_repo.create(task)
        logger.info("Created eval task id=%d, total_samples=%d", task.id, task.total_samples)

        if not samples:
            await self.task_repo.update_by_id(task.id, {"status": "Failed", "error_message": "No samples provided"})
            return task

        # Build batch JSONL
        try:
            jsonl_content = build_batch_jsonl(samples, model, prompt)
        except Exception as e:
            logger.error("Failed to build batch JSONL for task %d: %s", task.id, e)
            await self.task_repo.update_by_id(task.id, {"status": "Failed", "error_message": f"JSONL build error: {e}"})
            return task

        # Submit to LLM gateway
        try:
            batch_id, input_file_id = await self._submit_batch(jsonl_content, task.id, model)
            await self.task_repo.update_by_id(task.id, {"batch_id": batch_id, "input_file_id": input_file_id, "status": "Submitted"})
            logger.info("Submitted batch for task %d, batch_id=%s", task.id, batch_id)
        except Exception as e:
            logger.error("Failed to submit batch for task %d: %s", task.id, e)
            await self.task_repo.update_by_id(task.id, {"status": "Failed", "error_message": f"Batch submit error: {e}"})

        # Refresh and return
        return await self.task_repo.get_by_id(task.id)

    async def _submit_batch(self, jsonl_content: str, task_id: int, model: str = "") -> tuple[str, str]:
        """Upload JSONL file and create a batch via OpenAI Batch API.
        Returns (batch_id, input_file_id)."""
        async with httpx.AsyncClient(timeout=120.0) as client:
            # Step 1: Upload file
            files = {
                "file": (f"dq_task_{task_id}.jsonl", jsonl_content.encode("utf-8"), "application/jsonl"),
                "purpose": (None, "batch"),
            }
            upload_resp = await client.post(
                f"{self.gateway_base}/files",
                headers=self._auth_headers(model),
                files=files,
            )
            if upload_resp.status_code != 200:
                raise RuntimeError(f"File upload failed: {upload_resp.status_code} {upload_resp.text[:500]}")

            file_data = upload_resp.json()
            input_file_id = file_data.get("id")
            if not input_file_id:
                raise RuntimeError(f"File upload returned no ID: {file_data}")

            logger.info("Uploaded batch file: %s", input_file_id)

            # Step 2: Create batch
            batch_resp = await client.post(
                f"{self.gateway_base}/batches",
                headers=self._headers(model),
                json={
                    "input_file_id": input_file_id,
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                    "metadata": {"task_id": str(task_id)},
                },
            )
            if batch_resp.status_code != 200:
                raise RuntimeError(f"Batch creation failed: {batch_resp.status_code} {batch_resp.text[:500]}")

            batch_data = batch_resp.json()
            batch_id = batch_data.get("id")
            if not batch_id:
                raise RuntimeError(f"Batch creation returned no ID: {batch_data}")

            return batch_id, input_file_id

    async def poll_batch_status(self, task: DqEvalTask) -> Optional[Dict[str, Any]]:
        """Check batch status and update task accordingly.

        Returns updated fields dict if status changed, None otherwise.
        """
        if not task.batch_id:
            return None

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(
                f"{self.gateway_base}/batches/{task.batch_id}",
                headers=self._headers(task.model),
            )
            if resp.status_code != 200:
                logger.warning("Failed to poll batch %s: %s", task.batch_id, resp.status_code)
                return None

            batch = resp.json()
            batch_status = batch.get("status", "")
            logger.info("Task %d batch poll: status=%s, request_counts=%s", task.id, batch_status, batch.get("request_counts"))

            updates: Dict[str, Any] = {}

            # Record error_file_id if present
            batch_error_file_id = batch.get("error_file_id") or ""
            if batch_error_file_id:
                updates["error_file_id"] = batch_error_file_id

            # Map batch status to task status
            if batch_status in ("validating", "in_progress"):
                updates["status"] = "Processing"
                counts = batch.get("request_counts", {})
                total = counts.get("total", 0)
                completed = counts.get("completed", 0)
                if total > 0:
                    updates["progress"] = min(99, int(completed / total * 100))

            elif batch_status == "completed":
                fresh_task = await self.task_repo.get_by_id(task.id)
                if fresh_task and fresh_task.status == "Completed":
                    logger.info("Task %d already completed by another pod, skipping", task.id)
                    return None

                updates["status"] = "Completed"
                updates["progress"] = 100
                updates["completed_at"] = datetime.now()
                output_file_id = batch.get("output_file_id") or ""
                request_counts = batch.get("request_counts", {})
                logger.info("Task %d batch completed. output_file_id=%s, request_counts=%s", task.id, output_file_id, request_counts)

                if request_counts.get("failed", 0) > 0 and request_counts.get("completed", 0) == 0:
                    updates["status"] = "Failed"
                    error_fid = batch.get("error_file_id", "")
                    updates["error_message"] = f"All {request_counts['failed']} requests failed."
                    if error_fid:
                        updates["error_file_id"] = error_fid
                elif output_file_id:
                    updates["output_file_id"] = output_file_id
                    try:
                        result_data = await self._download_and_process_results(
                            output_file_id, task
                        )
                        updates["result_summary"] = result_data["summary"]
                        updates["token_usage"] = result_data["token_usage"]
                    except Exception as e:
                        logger.error("Failed to process results for task %d: %s", task.id, e)
                        updates["error_message"] = f"Result processing error: {e}"

            elif batch_status in ("failed", "expired", "cancelled"):
                updates["status"] = "Failed"
                errors = batch.get("errors", {}).get("data", [])
                if errors:
                    updates["error_message"] = json.dumps(errors[:3], ensure_ascii=False)
                else:
                    updates["error_message"] = f"Batch {batch_status}"

            if updates:
                await self.task_repo.update_by_id(task.id, updates)

            return updates if updates else None

    async def _download_and_process_results(
        self, output_file_id: str, task: DqEvalTask
    ) -> Dict[str, Any]:
        """Download batch output file and process results."""
        from app.services.data_quality.result_processor import parse_batch_results_auto

        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.get(
                f"{self.gateway_base}/files/{output_file_id}/content",
                headers=self._auth_headers(task.model),
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Failed to download results: {resp.status_code}")

            jsonl_content = resp.text

        # Get tool schema from prompt version for smart parsing
        prompt = await self.prompt_repo.get_by_id(task.prompt_version_id)
        tool_schema = None
        if prompt and prompt.tools:
            tool_schema = prompt.tools if isinstance(prompt.tools, (list, dict)) else json.loads(prompt.tools)

        result_data = parse_batch_results_auto(jsonl_content, tool_schema)

        # Calculate cost via gateway pricing API
        token_usage = result_data.get("token_usage", {})
        try:
            price = await self._calculate_price(task.model, token_usage)
            token_usage["total_price"] = price
            token_usage["batch_discount"] = 0.5
            token_usage["total_price_after_discount"] = round(price * 0.5, 6)
            result_data["token_usage"] = token_usage
        except Exception as e:
            logger.warning("Failed to calculate price for task %d: %s", task.id, e)

        return result_data

    async def _calculate_price(self, model: str, token_usage: dict) -> float:
        """Call gateway pricing API to calculate token cost."""
        usage_payload: dict = {
            "prompt_tokens": token_usage.get("input_tokens", 0),
            "completion_tokens": token_usage.get("output_tokens", 0),
            "total_tokens": token_usage.get("input_tokens", 0) + token_usage.get("output_tokens", 0),
            "completion_tokens_details": {"accepted_prediction_tokens": 0, "audio_tokens": 0, "reasoning_tokens": 0, "rejected_prediction_tokens": 0},
            "prompt_tokens_details": {"audio_tokens": 0, "cached_tokens": 0},
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{self.gateway_base}/pricing/tokens",
                headers=self._headers(model),
                json={"model": model, "usage": usage_payload},
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Pricing API returned {resp.status_code}: {resp.text[:200]}")
            data = resp.json()
            return data.get("total_price", 0.0)

    async def fetch_available_models(self) -> List[Dict[str, str]]:
        """Fetch available models from LLM gateway."""
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                f"{self.gateway_base}/models",
                headers=self._auth_headers(),
            )
            if resp.status_code != 200:
                logger.warning("Failed to fetch models: %s", resp.status_code)
                return []

            data = resp.json()
            models = data.get("data", [])
            return [{"id": m.get("id", ""), "owned_by": m.get("owned_by", "")} for m in models]

    async def cancel_task(self, task_id: int) -> bool:
        """Cancel a running batch task."""
        task = await self.task_repo.get_by_id(task_id)
        if task is None:
            return False
        if task.status in ("Completed", "Failed", "Cancelled"):
            return False

        if task.batch_id:
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(
                        f"{self.gateway_base}/batches/{task.batch_id}/cancel",
                        headers=self._headers(task.model),
                    )
                    logger.info("Cancel batch %s: %s", task.batch_id, resp.status_code)
            except Exception as e:
                logger.warning("Failed to cancel batch %s: %s", task.batch_id, e)

        await self.task_repo.update_by_id(task_id, {"status": "Cancelled"})
        return True


# ---------------------------------------------------------------------------
# Background batch status polling loop
# ---------------------------------------------------------------------------
POLL_INTERVAL_SEC = 30


async def _poll_active_batches() -> None:
    """Scan all active DQ eval tasks and poll their batch status."""
    from app.infra.db.database import AsyncSessionLocal

    async with AsyncSessionLocal() as session:
        repo = DqEvalTaskRepository(session)
        active_tasks = await repo.get_active_tasks()

        if not active_tasks:
            return

        logger.info("Polling %d active data quality batch(es)", len(active_tasks))

        for task in active_tasks:
            try:
                svc = EvalTaskService(session)
                updates = await svc.poll_batch_status(task)
                if updates:
                    logger.info("Task %d batch status updated: %s", task.id, updates.get("status", ""))
            except Exception:
                logger.exception("Failed to poll batch status for task %d", task.id)


async def start_dq_batch_poll_loop() -> None:
    """Start infinite loop for polling batch status. Launch as background task in FastAPI lifespan."""
    logger.info("Data quality batch poll loop started (interval=%ds)", POLL_INTERVAL_SEC)
    while True:
        try:
            await _poll_active_batches()
        except Exception:
            logger.exception("Unexpected error in DQ batch poll loop")
        await asyncio.sleep(POLL_INTERVAL_SEC)
