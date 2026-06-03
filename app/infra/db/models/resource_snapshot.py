from datetime import datetime
from typing import Optional
from sqlmodel import SQLModel, Field


class ResourceSnapshot(SQLModel, table=True):
    __tablename__ = "compass_resource_snapshots"

    id: Optional[int] = Field(default=None, primary_key=True)
    ais_project_id: int = Field(index=True)
    resource_type: str = Field(max_length=32)
    snapshot_data: str = Field(default="{}")
    created_at: datetime = Field(default_factory=datetime.now)
