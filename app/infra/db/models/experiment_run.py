"""实验运行表模型"""
from datetime import datetime
from enum import IntEnum
from typing import Optional

from sqlalchemy import Column, Index, Integer, String, TEXT, TIMESTAMP, text
from sqlalchemy.dialects.mysql import BIGINT, DATETIME, MEDIUMTEXT
from sqlmodel import Field, SQLModel

# started_at / completed_at use DATETIME (validator / sql_mode friendly; TIMESTAMP defaults flaky on some servers).
EXPERIMENT_RUN_TS_SENTINEL = datetime(1970, 1, 1, 0, 0, 0)


def experiment_run_ts_for_api(dt: Optional[datetime]) -> Optional[datetime]:
    """将 DB 中的 epoch 哨兵序列化为 None（对外表示尚未开始/尚未结束）。"""
    if dt is None:
        return None
    naive = dt.replace(tzinfo=None) if dt.tzinfo else dt
    if naive <= EXPERIMENT_RUN_TS_SENTINEL:
        return None
    return dt


def experiment_run_ts_is_pending(dt: Optional[datetime]) -> bool:
    """是否仍为「未开始」或等价于哨兵（含 None，兼容旧读）。"""
    if dt is None:
        return True
    naive = dt.replace(tzinfo=None) if dt.tzinfo else dt
    return naive <= EXPERIMENT_RUN_TS_SENTINEL


class ExperimentRunStatus(IntEnum):
    DISPATCHING = -2
    QUEUED = -1
    WAITING = 0
    RUNNING = 1
    COMPLETED = 2
    FAILED = 3
    STOPPED = 4


def experiment_run_status_for_api(status: int) -> int:
    """将内部排队状态映射为旧 API 的 waiting 状态。"""
    if int(status) in (int(ExperimentRunStatus.QUEUED), int(ExperimentRunStatus.DISPATCHING)):
        return int(ExperimentRunStatus.WAITING)
    return int(status)


def experiment_run_queue_state(status: int) -> Optional[str]:
    """返回排队专属状态；非队列态返回 None。"""
    if int(status) == int(ExperimentRunStatus.QUEUED):
        return "queued"
    if int(status) == int(ExperimentRunStatus.DISPATCHING):
        return "dispatching"
    return None


class ExperimentRunBase(SQLModel):
    """实验运行基础字段"""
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
    ais_experiment_id: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="外部 AIS 平台实验 ID",
    )
    ais_experiment_run_id: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="外部 AIS 平台实验运行 ID",
    )
    experiment_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="实验 ID（逻辑关联 compass_experiments.id）",
    )
    entrypoint_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="Entrypoint ID（逻辑关联 compass_experiment_entrypoints.id）",
    )
    dataset_list: Optional[str] = Field(
        default=None,
        sa_column=Column("dataset_list", TEXT, nullable=True),
        description="数据集列表",
    )
    training_config_list: Optional[str] = Field(
        default=None,
        sa_column=Column("training_config_list", TEXT, nullable=True),
        description="训练配置列表（包含 .sh、.yaml 等）",
    )
    experiment_run_name: str = Field(
        default="",
        max_length=256,
        sa_column=Column(
            String(256, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="实验运行名称",
    )
    run_description: str = Field(
        default="",
        max_length=1024,
        sa_column=Column(
            String(1024, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="实验运行描述",
    )
    base_model_snapshot: Optional[str] = Field(
        default=None,
        sa_column=Column(
            "base_model_snapshot",
            TEXT(collation="utf8mb4_general_ci"),
            nullable=True,
            comment="Base model snapshot at creation (JSON)",
        ),
        description="创建时的基础模型快照（JSON）",
    )
    output_model_snapshot: Optional[str] = Field(
        default=None,
        sa_column=Column(
            "output_model_snapshot",
            TEXT(collation="utf8mb4_general_ci"),
            nullable=True,
            comment="Output model snapshot at creation (JSON)",
        ),
        description="创建时的产出模型快照（JSON）",
    )
    creator: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="实验运行执行者",
    )
    experiment_run_status: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default=text("0")),
        description="运行状态：-2=dispatching, -1=queued, 0=waiting, 1=running, 2=completed, 3=failed, 4=stopped",
    )
    completed_at: datetime = Field(
        default=EXPERIMENT_RUN_TS_SENTINEL,
        sa_column=Column(
            DATETIME,
            nullable=False,
            server_default=text("'1970-01-01 00:00:00'"),
        ),
        description="实验完成时间（从 AIS 同步）；epoch 表示尚未完成",
    )
    started_at: datetime = Field(
        default=EXPERIMENT_RUN_TS_SENTINEL,
        sa_column=Column(
            DATETIME,
            nullable=False,
            server_default=text("'1970-01-01 00:00:00'"),
        ),
        description="实验开始时间（AIS 首次拉取时记录）；epoch 表示尚未开始",
    )
    experiment_run_metadata: Optional[str] = Field(
        default=None,
        max_length=1024,
        sa_column=Column(
            "experiment_run_metadata",
            TEXT(collation="utf8mb4_general_ci"),
            nullable=True,
        ),
        description="运行元数据，包含镜像地址、套餐、实例数、共享内存、文件系统等",
    )
    failure_analysis: Optional[str] = Field(
        default=None,
        sa_column=Column(
            "failure_analysis",
            MEDIUMTEXT(collation="utf8mb4_general_ci"),
            nullable=True,
            comment="JSON: failure analysis status, summary, and per-pod results",
        ),
        description="失败分析结果（JSON），包含状态、摘要和各 Pod 的错误上下文与分析",
    )
    gpu_allocation_detail: Optional[str] = Field(
        default=None,
        sa_column=Column(
            "gpu_allocation_detail",
            TEXT(collation="utf8mb4_general_ci"),
            nullable=True,
            comment='GPU 分配明细 JSON: [{"quota_id":1,"quota_type":"dedicated","team_name":"SFT","gpu_count":8}]',
        ),
        description="GPU 分配明细 JSON",
    )
    priority: int = Field(
        default=0,
        sa_column=Column(
            Integer,
            nullable=False,
            server_default=text("0"),
            comment="排队优先级 1-10, higher=more urgent, 0=未设置/历史兼容",
        ),
        description="排队优先级",
    )
    queued_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column(
            TIMESTAMP,
            nullable=True,
            comment="入队时间（作为历史记录保留）",
        ),
        description="入队时间（作为历史记录保留）",
    )
    team_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
            comment="team id",
        ),
        description="团队 ID",
    )


class ExperimentRun(ExperimentRunBase, table=True):
    """实验运行表"""
    __tablename__ = "compass_experiment_runs"
    __table_args__ = (
        Index("idx_owner", "creator"),
        Index("idx_completed_at", "completed_at"),
        Index("idx_queue_dispatch", "experiment_run_status", "priority", "queued_at"),
        Index("idx_resource_team_active", "ais_project_id", "team_id", "experiment_run_status"),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Auto-increment primary key for experiment (used for internal association)",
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
