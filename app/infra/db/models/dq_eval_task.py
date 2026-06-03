"""数据质量评估 - 评估任务表模型"""
from datetime import datetime
from typing import Optional

from sqlalchemy import Column, Index, Text
from sqlalchemy.dialects.mysql import BIGINT, JSON as MYSQL_JSON
from sqlmodel import Field, SQLModel


class DqEvalTask(SQLModel, table=True):
    """数据质量评估任务表，记录每次质量评估的配置、状态和结果"""

    __tablename__ = "compass_dq_eval_tasks"
    __table_args__ = (
        Index("idx_status", "status"),
        Index("idx_creator", "creator"),
        Index("idx_dataset", "dataset_repo_id", "dataset_version_id"),
        Index("idx_created_at", "created_at"),
    )

    id: int = Field(
        sa_column=Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True),
        description="主键，自增ID",
    )
    project_id: int = Field(description="关联 compass_ais_project.id")
    name: str = Field(max_length=255, description="任务名称")

    # 数据集信息
    dataset_repo_id: int = Field(description="关联 dataset_repos.id")
    dataset_version_id: int = Field(description="关联 dataset_versions_tb.id")
    schema_format: Optional[str] = Field(
        default=None, max_length=32, description="数据集格式(sharegpt/alpaca/openai/...)"
    )

    # 字段映射（用户可修改）
    field_mapping: Optional[str] = Field(
        default=None,
        sa_column=Column("field_mapping", MYSQL_JSON, nullable=False),
        description='字段映射 {"instruction":"conversations[human]","response":"conversations[gpt]","image":"image"}',
    )

    # 评估配置
    model: str = Field(max_length=128, description="评估模型名称（如 gpt-4o）")
    prompt_version_id: int = Field(description="关联 compass_dq_prompt_versions.id")
    sample_count: int = Field(description="抽样数量")
    seed: int = Field(default=42, description="抽样随机种子（用于复现）")
    include_image: int = Field(default=0, description="是否包含图片评估 0/1")
    weight_config: Optional[str] = Field(
        default=None,
        sa_column=Column("weight_config", MYSQL_JSON, nullable=True),
        description='各 split 的采样权重 {"default/train":1.0,"other/train":0.5}',
    )

    # Batch API 状态
    batch_id: Optional[str] = Field(
        default=None, max_length=128, description="OpenAI Batch API 返回的 batch_id"
    )
    input_file_id: Optional[str] = Field(
        default=None, max_length=128, description="Batch API input file id"
    )
    output_file_id: Optional[str] = Field(
        default=None, max_length=128, description="Batch API output file id"
    )
    error_file_id: Optional[str] = Field(
        default=None, max_length=128, description="Batch API error file id"
    )
    status: str = Field(
        default="Pending", max_length=32,
        description="Pending/Uploading/Submitted/Processing/Completed/Failed/Cancelled",
    )
    progress: int = Field(default=0, description="完成进度百分比 0-100")
    total_samples: int = Field(default=0, description="总样本数")

    # 结果统计（完成后填充）
    result_summary: Optional[str] = Field(
        default=None,
        sa_column=Column("result_summary", MYSQL_JSON, nullable=True),
        description="结果摘要 JSON",
    )
    result_file_key: Optional[str] = Field(
        default=None, max_length=512, description="S3 上的详细结果文件 key"
    )
    token_usage: Optional[str] = Field(
        default=None,
        sa_column=Column("token_usage", MYSQL_JSON, nullable=True),
        description="Token 消耗统计",
    )
    error_message: Optional[str] = Field(
        default=None,
        sa_column=Column("error_message", Text, nullable=True),
        description="失败原因",
    )

    creator: Optional[str] = Field(default=None, max_length=64, description="创建人邮箱")
    created_at: datetime = Field(
        default_factory=datetime.now,
        description="记录创建时间",
    )
    updated_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column("updated_at", onupdate=datetime.now),
        description="记录最后更新时间",
    )
    completed_at: Optional[datetime] = Field(default=None, description="完成时间")
