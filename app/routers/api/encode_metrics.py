"""JSON 版 encode 指标：单样本计算 + 批次聚合（与 ``datasets.compass.encode_metrics`` 字段对齐）。

门户按 subset 读 ``configs[].data_verify_report.encode_metrics``（上传 complete 成功后后台按 ``metadata_json.data_verify_sample_count``
对 S3 Parquet reservoir 抽样并计算；失败时回退到 ``data_verify_report`` 扁平字段推导）。
本组 ``/api/v1/encode-metrics`` 仅供离线算数调试。
"""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.services.encode_metrics import aggregate_encode_metrics, compute_sample_metrics

router = APIRouter(prefix="/api/v1/encode-metrics", tags=["EncodeMetrics"])


class ComputeSampleRequest(BaseModel):
    vision_token_mask: list[bool | int] = Field(..., description="True 表示 vision token")
    loss_mask: list[bool | int] = Field(..., description="True 表示参与 loss")
    text_len: int = Field(..., description="len(input_ids)")
    text_str_length: int
    dataset_name: str = ""
    task_type: str = ""
    safe_key: str = "sample"
    image_sizes: list[list[int]] | None = None
    is_video_task: bool = False


class AggregateRequest(BaseModel):
    samples: list[dict[str, Any]] = Field(
        ...,
        description="由 compute_sample_metrics 产出或与之字段兼容的 dict 列表",
    )


@router.post("/compute-sample")
def post_compute_sample(body: ComputeSampleRequest) -> dict[str, Any]:
    return compute_sample_metrics(
        vision_token_mask=body.vision_token_mask,
        loss_mask=body.loss_mask,
        text_len=body.text_len,
        text_str_length=body.text_str_length,
        dataset_name=body.dataset_name,
        task_type=body.task_type,
        safe_key=body.safe_key,
        image_sizes=body.image_sizes,
        is_video_task=body.is_video_task,
    )


@router.post("/aggregate")
def post_aggregate(body: AggregateRequest) -> dict[str, Any]:
    return aggregate_encode_metrics(body.samples)
