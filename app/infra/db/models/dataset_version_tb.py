"""数据集版本表模型"""
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import Column, Index, JSON, TEXT, String, UniqueConstraint, text
from sqlalchemy.dialects.mysql import BIGINT, TIMESTAMP
from sqlmodel import Field, SQLModel


class DatasetVersionTbBase(SQLModel):
    """数据集版本基础字段"""
    repo_id: int = Field(
        default=0,
        sa_column=Column(
            BIGINT(unsigned=True),
            nullable=False,
            server_default=text("0"),
        ),
        description="关联的仓库ID",
    )
    version_seq: str = Field(
        default="",
        max_length=512,
        sa_column=Column(
            "version_seq",
            String(512, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="版本号",
    )
    branch: str = Field(
        default="main",
        max_length=100,
        sa_column=Column(
            String(100, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("'main'"),
        ),
        description="分支名",
    )

    all_configs: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        sa_column=Column("all_configs", JSON, nullable=True),
        description="所有 config 的数组，每项含 name、num_rows、features、splits、files；JSON 列可为 NULL",
    )
    current_config: str = Field(
        default="",
        max_length=255,
        sa_column=Column(
            String(255, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="当前操作的 config 名称",
    )

    metadata_json: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column("metadata", JSON, nullable=True),
        description="数据资产管理平台 portal 上的数据集额外信息",
    )

    data_verify_report: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column("data_verify_report", JSON, nullable=True),
        description="按 config name（subset）索引的校验报告：{ config_name: { ... 合并后的字段含 visualize_html、min_edge_histogram 等 } }",
    )

    sft_stats_report: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column("sft_stats_report", JSON, nullable=True),
        description="SFT 统计报告，按 '{config_name}:{split_name}' 索引",
    )

    language_report: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column("language_report", JSON, nullable=True),
        description="语种检测报告，按 '{config_name}:{split_name}' 索引",
    )

    preprocess_artifacts: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column("preprocess_artifacts", JSON, nullable=True),
        description=(
            "Megatron 类 bin/idx 等预处理产物元数据，"
            "按 '{tokenizer_preset}:seq{seq_length}:{config_name}:{split_name}' 索引"
        ),
    )

    size_bytes: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="数据总大小（字节）",
    )
    commit_message: Optional[str] = Field(
        default=None,
        sa_column=Column("commit_message", TEXT(collation="utf8mb4_general_ci"), nullable=True),
        description="版本提交信息",
    )
    parent_versions: Optional[str] = Field(
        default="[]",
        sa_column=Column(
            "parent_versions",
            TEXT(collation="utf8mb4_general_ci"),
            nullable=True,
        ),
        description="直接父版本信息（JSON 字符串，结构化对象：compass/hf/external）",
    )
    pipeline_s3_path: str = Field(
        default="",
        max_length=256,
        sa_column=Column(
            "pipeline_s3_path",
            String(256, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="代码快照位置：S3 路径 s3://pipeline_code/{dataset_name}/{version}",
    )
    client_version: str = Field(
        default="",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="创建该版本时使用的客户端/SDK 版本",
    )
    created_by: str = Field(
        default="",
        max_length=255,
        sa_column=Column(
            String(255, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="创建者标识",
    )
    client_ip: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description=(
            "上传完成请求的客户端地址：优先 X-Forwarded-For 首段或对端 IP；"
            "若对端为回环且 SDK 带合法 X-Compass-Client-Address，则记录该头（本机开发时常为局域网 IP）"
        ),
    )
    user_agent: str = Field(
        default="",
        max_length=512,
        sa_column=Column(
            String(512, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="上传请求的 User-Agent，供前端展示",
    )
    schema_format: str = Field(
        default="",
        max_length=128,
        sa_column=Column(
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="本版本数据 schema 格式，由服务端根据 config.features 自动解析：openai/sharegpt 等",
    )
    file_format: str = Field(
        default="",
        max_length=128,
        sa_column=Column(
            "file_format",
            String(128, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="本版本数据文件格式（如 parquet、jsonl）",
    )
    spec: Optional[Dict[str, Any]] = Field(
        default=None,
        sa_column=Column(
            "spec",
            JSON,
            nullable=True,
            comment="HDFS dataset spec: path, source, snapshots, dict",
        ),
        description="HDFS 数据集规格信息，含 path、source、snapshots（压缩字符串）、dict（解码字典）",
    )
    scene: str = Field(
        default="",
        max_length=64,
        sa_column=Column(
            String(64, collation="utf8mb4_general_ci"),
            nullable=False,
            server_default=text("''"),
        ),
        description="数据集场景标签，多个用半角逗号分隔",
    )


class DatasetVersionTb(DatasetVersionTbBase, table=True):
    """数据集版本表"""
    __tablename__ = "dataset_versions_tb"
    __table_args__ = (
        UniqueConstraint("repo_id", "version_seq", name="uniq_repo_version_seq"),
        Index("idx_repo_id", "repo_id"),
        Index("idx_branch", "branch"),
        Index("idx_version_seq", "version_seq"),
        Index("idx_created_at", text("created_at DESC")),
        Index(
            "idx_repo_branch_created_id",
            "repo_id",
            "branch",
            text("created_at DESC"),
            text("id DESC"),
        ),
        Index(
            "idx_repo_created_id",
            "repo_id",
            text("created_at DESC"),
            text("id DESC"),
        ),
        Index(
            "idx_repo_current_cfg_created_id",
            "repo_id",
            text("CAST(current_config AS CHAR(255))"),
            text("created_at DESC"),
            text("id DESC"),
        ),
        Index(
            "idx_current_config",
            text("CAST(current_config AS CHAR(255))"),
        ),
        Index(
            "idx_metadata_tags",
            text("CAST(JSON_EXTRACT(metadata, '$.tags') AS CHAR(255))"),
        ),
    )

    id: int = Field(
        sa_column=Column(
            BIGINT(unsigned=True),
            primary_key=True,
            autoincrement=True,
            comment="Primary key; dataset_versions_tb.id",
        ),
        description="主键，自增ID",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP(fsp=3),
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP(3)"),
        ),
        description="版本创建时间",
    )
    updated_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP(fsp=3),
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3)"),
        ),
        description="最后更新时间",
    )
