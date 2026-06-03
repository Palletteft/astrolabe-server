"""仓库表模型"""
from datetime import datetime
from typing import Optional

from sqlalchemy import Column, Index, String, Text, UniqueConstraint, text
from sqlalchemy.dialects.mysql import BIGINT, DATETIME, TIMESTAMP, TINYINT
from sqlmodel import Field, SQLModel

# latest_version_at uses DATETIME(3): wall-clock denormalization; epoch sentinel allowed (TIMESTAMP cannot use 1970-01-01 00:00:00).
DATASET_REPO_LATEST_VERSION_AT_SENTINEL = datetime(1970, 1, 1, 0, 0, 0)


class DatasetRepoBase(SQLModel):
    """仓库基础字段"""
    namespace: str = Field(
        default="",
        max_length=255,
        sa_column=Column(String(255), nullable=False, server_default=text("''")),
        description="命名空间",
    )
    repo_name: str = Field(
        default="",
        max_length=255,
        sa_column=Column(String(255), nullable=False, server_default=text("''")),
        description="仓库名（数据集名）",
    )
    # 属性名与物理列 repo_description 一致（避免部分 SQLModel 版本忽略 Column 首参）
    repo_description: Optional[str] = Field(
        default=None,
        sa_column=Column(Text, nullable=True),
        description="仓库描述",
    )
    private: bool = Field(
        default=False,
        sa_column=Column(TINYINT(1), nullable=False, server_default=text("0")),
        description="是否为私有仓库",
    )
    created_by: str = Field(
        default="",
        max_length=255,
        sa_column=Column(String(255), nullable=False, server_default=text("''")),
        description="创建者标识",
    )
    repo_source: str = Field(
        default="",
        max_length=255,
        sa_column=Column(String(255), nullable=False, server_default=text("''")),
        description="数据来源：compass=自有，huggingface=HF",
    )
    storage_mode: str = Field(
        default="",
        max_length=32,
        sa_column=Column(String(32), nullable=False, server_default=text("''")),
        description="compass_s3=数据在 Compass 管理侧对象存储（S3 Parquet）；ais_reference=无 Compass 侧文件，仅登记 AIS",
    )

    # ------------------------------------------------------------------
    # Denormalized from latest version — synced on every version push.
    # ------------------------------------------------------------------
    latest_version_id: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="最新版本 ID",
    )
    latest_version_seq: str = Field(
        default="",
        max_length=512,
        sa_column=Column(String(512), nullable=False, server_default=text("''")),
        description="最新版本号",
    )
    latest_version_author: str = Field(
        default="",
        max_length=255,
        sa_column=Column(String(255), nullable=False, server_default=text("''")),
        description="最新版本作者",
    )
    latest_version_at: datetime = Field(
        default_factory=lambda: DATASET_REPO_LATEST_VERSION_AT_SENTINEL,
        sa_column=Column(
            DATETIME(fsp=3),
            nullable=False,
            server_default=text("'1970-01-01 00:00:00'"),
        ),
        description="最新版本活动时间（排序用）；epoch 表示未同步",
    )
    scene: str = Field(
        default="",
        max_length=64,
        sa_column=Column(String(64), nullable=False, server_default=text("''")),
        description="最新版本场景标签（冗余自 dataset_versions_tb.scene）",
    )
    schema_format: str = Field(
        default="",
        max_length=128,
        sa_column=Column(String(128), nullable=False, server_default=text("''")),
        description="最新版本 schema 格式（冗余自 dataset_versions_tb.schema_format）",
    )
    is_benchmark: bool = Field(
        default=False,
        sa_column=Column(TINYINT(1), nullable=False, server_default=text("0")),
        description="是否为评测集（冗余自最新版本 metadata.benchmark）",
    )
    cached_task_categories: Optional[str] = Field(
        default=None,
        sa_column=Column("cached_task_categories", Text, nullable=True),
        description="最新版本的任务类型，逗号分隔（冗余自 metadata.task_categories）",
    )
    cached_languages: Optional[str] = Field(
        default=None,
        sa_column=Column("cached_languages", Text, nullable=True),
        description="最新版本的语言，逗号分隔（冗余自 metadata.language）",
    )
    cached_modalities: Optional[str] = Field(
        default=None,
        sa_column=Column("cached_modalities", Text, nullable=True),
        description="最新版本的模态，逗号分隔（冗余自 metadata.modalities）",
    )
    cached_size_categories: Optional[str] = Field(
        default=None,
        sa_column=Column("cached_size_categories", Text, nullable=True),
        description="最新版本的规模分类，逗号分隔",
    )
    cached_num_rows: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="最新版本的总行数（冗余自 metadata.num_rows）",
    )
    cached_size_bytes: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="最新版本的总数据大小（字节，冗余自 dataset_versions_tb.size_bytes）",
    )


class DatasetRepo(DatasetRepoBase, table=True):
    """仓库表"""
    __tablename__ = "dataset_repos"
    __table_args__ = (
        UniqueConstraint("namespace", "repo_name", name="uniq_namespace_repo_name"),
        Index("idx_namespace", "namespace"),
        Index("idx_repo_name", "repo_name"),
        Index("idx_created_at", text("created_at DESC")),
        Index("idx_repo_source", "repo_source"),
        Index("idx_repo_source_id", "repo_source", "id"),
        Index("idx_storage_mode", "storage_mode"),
        Index("idx_scene", "scene"),
        Index("idx_schema_format", "schema_format"),
        Index("idx_is_benchmark", "is_benchmark"),
        Index("idx_latest_version_at", text("latest_version_at DESC")),
    )

    id: int = Field(
        sa_column=Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True),
        description="主键，自增ID",
    )
    created_at: datetime = Field(
        default_factory=datetime.now,
        sa_column=Column(
            TIMESTAMP(fsp=3),
            nullable=False,
            server_default=text("CURRENT_TIMESTAMP(3)"),
        ),
        description="仓库创建时间",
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
    download_count: int = Field(
        default=0,
        sa_column=Column(BIGINT(unsigned=True), nullable=False, server_default=text("0")),
        description="累计下载次数：SDK 成功申请 read 临时 S3 凭证时 +1",
    )
