"""模型版本表模型"""
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import Column, Index, Integer, JSON, String, TIMESTAMP, text
from sqlalchemy.dialects.mysql import BIGINT
from sqlmodel import Field, SQLModel

# 推理尚未启动（与 INFERENCE_WAITING=0 区分：0 表示已发起推理、等待就绪）
MODEL_VERSION_INFERENCE_IDLE = -1

# 推理状态常量
INFERENCE_WAITING = 0
INFERENCE_RUNNING = 1
INFERENCE_FAILED = 2
INFERENCE_STOPPED = 3


class ModelVersionBase(SQLModel):
    """模型版本基础字段"""
    ais_project_id: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="外部 AIS 平台项目 ID",
    )
    ais_model_id: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="外部 AIS 平台模型 ID",
    )
    ais_model_version: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="外部 AIS 平台模型版本",
    )
    model_repo_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="模型仓库 ID（逻辑关联 compass_model_repos.id）",
    )
    registered_model_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="逻辑 registered model ID（逻辑关联 compass_registered_models.id）",
    )
    experiment_run_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="实验运行 ID（逻辑关联 compass_experiment_runs.id）",
    )
    model_name: str = Field(
        default="",
        max_length=256,
        sa_column=Column(
            String(256, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="模型名称",
    )
    model_version: str = Field(
        default="",
        max_length=256,
        sa_column=Column(
            String(256, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="模型版本",
    )
    checkpoint_step: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default=text("0")),
        description="Checkpoint 步数",
    )
    model_path: str = Field(
        default="",
        max_length=1024,
        sa_column=Column(
            String(1024, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="模型路径",
    )
    model_format: str = Field(
        default="huggingface",
        max_length=32,
        sa_column=Column(
            String(32, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'huggingface'"),
        ),
        description="模型格式：huggingface / megatron",
    )
    base_model_version_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="基础模型版本 ID（逻辑关联 compass_model_versions.id），0 表示无",
    )
    creator: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="模型负责人",
    )
    model_cfg: Optional[Any] = Field(
        default=None,
        sa_column=Column("model_config", JSON, nullable=True),
        description="模型配置信息（JSON）",
    )
    model_ip: str = Field(
        default="",
        max_length=256,
        sa_column=Column(
            String(256, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="推理服务 IP（可含端口）",
    )
    inference_status: int = Field(
        default=MODEL_VERSION_INFERENCE_IDLE,
        sa_column=Column(
            Integer,
            nullable=False,
            server_default=text(str(MODEL_VERSION_INFERENCE_IDLE)),
            comment="Inference status: -1=not started, 0=waiting, 1=running, 2=failed, 3=stopped",
        ),
        description="推理状态：-1=未启动，0=waiting，1=running，2=failed，3=stopped",
    )
    inference_experiment_run_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="推理服务关联的内部实验 Run ID（无则 0）",
    )
    ais_inference_exp_run_id: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="推理服务对应的 AIS 实验运行 ID",
    )


class ModelVersion(ModelVersionBase, table=True):
    """模型版本表"""
    __tablename__ = "compass_model_versions"
    __table_args__ = (
        Index("idx_name", "model_name"),
        Index("idx_owner", "creator"),
        Index("idx_created_at", text("created_at DESC")),
        Index("idx_base_model_version_id", "base_model_version_id"),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Auto-increment primary key for model (used for internal association)",
        ),
        description="主键，自增ID",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP"),
        ),
        description="记录创建时间",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP,
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"),
        ),
        description="记录最后更新时间",
    )
