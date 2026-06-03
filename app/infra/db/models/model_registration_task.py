"""Model Registration Task — 跟踪从 HuggingFace 下载并上传到 AIS 的异步任务。"""
from datetime import datetime
from typing import Optional

from sqlalchemy import Column, TEXT
from sqlmodel import Field, SQLModel


class ModelRegistrationTask(SQLModel, table=True):
    __tablename__ = "model_registration_tasks"

    id: Optional[int] = Field(default=None, primary_key=True)
    hf_repo_id: str = Field(sa_column=Column(TEXT), description="HuggingFace repo ID, e.g. Qwen/Qwen3-8B")
    ais_model_repo_name: str = Field(max_length=256, description="AIS model repo name (derived from hf_repo_id)")
    ais_model_id: Optional[int] = Field(default=None, description="AIS model repo ID (filled after creation)")
    ais_project_id: int = Field(description="AIS project ID")
    version_name: str = Field(max_length=256, description="Model version name")
    version_desc: Optional[str] = Field(default=None, sa_column=Column(TEXT))
    status: str = Field(default="pending", max_length=50, description="pending/downloading/uploading/done/failed")
    progress_msg: Optional[str] = Field(default=None, sa_column=Column(TEXT))
    error: Optional[str] = Field(default=None, sa_column=Column(TEXT))
    # AIS 上传完成后回填
    ais_model_version_id: Optional[str] = Field(default=None, max_length=256)
    model_repo_id: Optional[int] = Field(default=None, description="compass_model_repos.id")
    registered_model_id: Optional[int] = Field(default=None, description="compass_registered_models.id")
    model_version_id: Optional[int] = Field(default=None, description="compass_model_versions.id")
    created_by: Optional[str] = Field(default=None, max_length=128)
    created_at: Optional[datetime] = Field(default_factory=datetime.utcnow)
    updated_at: Optional[datetime] = Field(default_factory=datetime.utcnow)
