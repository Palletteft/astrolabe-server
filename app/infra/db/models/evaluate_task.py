"""评测任务表模型"""
from datetime import datetime
from typing import Optional

from sqlalchemy import Column, DateTime, Index, Integer, String, Text, text
from sqlalchemy.dialects.mysql import BIGINT, TINYINT
from sqlmodel import Field, SQLModel

# DB column completed_at is NOT NULL; use until task reaches a terminal completed state.
EVALUATE_TASK_COMPLETED_AT_PENDING = datetime(1970, 1, 1, 0, 0, 0)


class EvaluateTask(SQLModel, table=True):
    """评测任务表，记录每次通过 /write/task 接口提交的评测任务"""

    __tablename__ = "compass_evaluate_tasks"
    __table_args__ = (
        Index("idx_sheet_name", "sheet_name"),
        Index("idx_priority", "priority"),
        Index("idx_created_at", "created_at"),
    )

    id: int = Field(
        sa_column=Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True),
        description="主键，自增ID",
    )
    model_name: str = Field(
        default="",
        max_length=255,
        sa_column=Column(String(255), nullable=False, server_default=text("''")),
        description="模型名称",
    )
    model_path: str = Field(
        default="",
        max_length=1024,
        sa_column=Column(String(1024), nullable=False, server_default=text("''")),
        description="模型存储路径或标识",
    )
    task_list: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
        description="任务列表（JSON 字符串）",
    )
    sheet_name: str = Field(
        default="",
        max_length=128,
        sa_column=Column(String(128), nullable=False, server_default=text("''")),
        description="表格名称，对应 Google Sheet tab",
    )
    model_type: str = Field(
        default="",
        max_length=128,
        sa_column=Column(String(128), nullable=False, server_default=text("''")),
        description="模型类型",
    )
    priority: str = Field(
        default="Medium",
        max_length=32,
        sa_column=Column(String(32), nullable=False, server_default=text("'Medium'")),
        description="优先级：High / Medium / Low",
    )
    task_status: str = Field(
        default="",
        max_length=64,
        sa_column=Column(String(64), nullable=False, server_default=text("''")),
        description="回调任务状态，例如 success、fail",
    )
    task_result: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
        description="回调评测结果（JSON 字符串）",
    )
    remark: str = Field(
        default="",
        max_length=1024,
        sa_column=Column(String(1024), nullable=False, server_default=text("''")),
        description="备注",
    )
    framework_id: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default=text("0")),
        description="框架ID，仅写 DB",
    )
    model_version_id: int = Field(
        default=0,
        sa_column=Column(BIGINT, nullable=False, server_default=text("0")),
        description="模型版本ID，仅写 DB",
    )
    model_repo_id: int = Field(
        default=0,
        sa_column=Column(BIGINT, nullable=False, server_default=text("0")),
        description="模型仓库ID",
    )
    creator: str = Field(
        default="",
        max_length=64,
        sa_column=Column(String(64), nullable=False, server_default=text("''")),
        description="创建人",
    )
    name: str = Field(
        default="",
        max_length=100,
        sa_column=Column("evaluation_name", String(100), nullable=False, server_default=text("''")),
        description="评测名称；列名 evaluation_name",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(DateTime, nullable=False, server_default=text("CURRENT_TIMESTAMP")),
        description="记录创建时间",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            DateTime,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"),
        ),
        description="记录最后更新时间",
    )
    completed_at: datetime = Field(
        default_factory=lambda: EVALUATE_TASK_COMPLETED_AT_PENDING,
        sa_column=Column(
            DateTime,
            nullable=False,
            server_default=text("'1970-01-01 00:00:00'"),
        ),
        description="评测完成时间；未完成时为 epoch 占位",
    )
    task_detail_s3_url: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
        description="任务详情 S3 URL",
    )
    alias: str = Field(
        default="",
        max_length=64,
        sa_column=Column(String(64), nullable=False, server_default=text("''")),
        description="任务别名，格式为时间戳，model_name+alias 唯一标识一条评测任务",
    )
    model_config_json: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
        description="模型基础配置（JSON 字符串），包含 top_k/top_p/temperature/max_tokens/repetition_penalty/think_mode 等",
    )
    gpu_count: Optional[int] = Field(
        default=None,
        sa_column=Column(Integer, nullable=True),
        description="GPU 数量",
    )
    error_message: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
        description="评测失败时的错误信息",
    )
    grader_enabled: bool = Field(
        default=False,
        sa_column=Column(TINYINT(1), nullable=False, server_default=text("0")),
        description="是否启用 LLM-as-judge grader",
    )
    grader_model: str = Field(
        default="",
        max_length=255,
        sa_column=Column(String(255), nullable=False, server_default=text("''")),
        description="Grader 模型名称",
    )
    grader_endpoint: str = Field(
        default="",
        max_length=512,
        sa_column=Column(String(512), nullable=False, server_default=text("''")),
        description="Grader 模型推理地址 (自部署模型的 IP:port)",
    )
    grader_prompt_id: int = Field(
        default=0,
        sa_column=Column(BIGINT, nullable=False, server_default=text("0")),
        description="Grader prompt version ID (compass_dq_prompt_versions.id)",
    )
    grader_model_version_id: int = Field(
        default=0,
        sa_column=Column(BIGINT, nullable=False, server_default=text("0")),
        description="Grader 模型版本 ID，自部署 grader 用",
    )
    grader_batch_id: str = Field(
        default="",
        max_length=128,
        sa_column=Column(String(128), nullable=False, server_default=text("''")),
        description="Gateway batch API 的 batch_id，用于重启后续传",
    )
    grader_input_file_id: str = Field(
        default="",
        max_length=128,
        sa_column=Column(String(128), nullable=False, server_default=text("''")),
        description="Gateway batch API 的 input file id",
    )
    grader_dataset_repo_id: int = Field(
        default=0,
        sa_column=Column(BIGINT, nullable=False, server_default=text("0")),
        description="LLM Judge 评测数据集仓库 ID",
    )
    grader_dataset_version_id: int = Field(
        default=0,
        sa_column=Column(BIGINT, nullable=False, server_default=text("0")),
        description="LLM Judge 评测数据集版本 ID",
    )
    task_type: str = Field(
        default="",
        max_length=32,
        sa_column=Column(String(32), nullable=False, server_default=text("''")),
        description="任务类型：harness 或 agent",
    )
    requires_aenv: int = Field(
        default=0,
        sa_column=Column(TINYINT(1), nullable=False, server_default=text("0")),
        description="是否需要 aenv 调度，1=是 0=否",
    )
    aenv_instance_id: str = Field(
        default="",
        max_length=255,
        sa_column=Column(String(255), nullable=False, server_default=text("''")),
        description="aenv 实例 ID，agent 任务提交后回写",
    )
