"""评测分类表模型"""

from datetime import datetime
from typing import Optional

from sqlalchemy import Column, DateTime, Integer, String, Text, text
from sqlalchemy.dialects.mysql import BIGINT
from sqlmodel import Field, SQLModel


class EvalCategory(SQLModel, table=True):
    """评测分类表，存储三级分类结构：l1 -> l2 -> task_name"""

    __tablename__ = "compass_admin_eval_category"

    id: int = Field(
        sa_column=Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True),
        description="主键，自增ID",
    )
    l1: str = Field(max_length=255, description="一级分类")
    l2: str = Field(max_length=255, description="二级分类")
    task_name: str = Field(max_length=255, description="任务名称（三级）")
    sheet_list: Optional[str] = Field(
        default=None,
        max_length=512,
        description="归属表格/通道，逗号分隔（如 compass,generative,agent_eval,post_eval）",
    )
    status: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default="0"),
        description="0=在分类 API 中返回，非 0 不返回",
    )
    task_type: str = Field(
        default="",
        max_length=32,
        description="任务类型：agent 或 harness",
    )
    requires_aenv: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default="0"),
        description="是否需要调度 aenv 环境，0=否 1=是",
    )
    agent_config: str = Field(
        default="",
        description="agent 配置 JSON（如 aenv 名称等）",
    )
    task_yaml: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
        description="Harness task YAML（动态注册任务用）",
    )
    dataset_source: str = Field(
        default="",
        sa_column=Column(String(32), nullable=False, server_default=text("''")),
        description="数据集来源: compass/huggingface/local",
    )
    dataset_path: str = Field(
        default="",
        sa_column=Column(String(512), nullable=False, server_default=text("''")),
        description="数据集路径（compass: namespace/repo, HF: path）",
    )
    custom_code: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
        description="自定义 Python 代码（utils.py 内容）",
    )
    creator: str = Field(
        default="",
        sa_column=Column(String(64), nullable=False, server_default=text("''")),
        description="录入人",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(DateTime, nullable=False, server_default=text("CURRENT_TIMESTAMP")),
        description="录入时间",
    )
