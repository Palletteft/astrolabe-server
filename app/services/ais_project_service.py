"""AIS Project 业务逻辑层"""
from typing import Any, Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppException
from app.infra.db.models.compass_ais_project import CompassAisProject
from app.repositories.compass_ais_project_repository import CompassAisProjectRepository
from app.schemas.ais_project import AisProjectItem
from app.services.user_service import UserService


def _to_item(p: CompassAisProject) -> AisProjectItem:
    return AisProjectItem(
        id=p.id,
        name=p.name,
        ais_project_id=p.ais_project_id,
        ais_suit_list=p.ais_suit_list,
        filesystem_id=p.filesystem_id or None,
        model_filesystem_name=p.model_filesystem_name or None,
        is_deleted=bool(p.is_deleted),
    )


class AisProjectService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self._repo = CompassAisProjectRepository(session)
        self._user_svc = UserService(session)

    async def require_admin_or_be(self, email: str) -> None:
        await self._user_svc.require_admin_or_be(email)

    async def list_projects(self) -> List[AisProjectItem]:
        projects = await self._repo.list_all(include_deleted=False)
        return [_to_item(p) for p in projects]

    async def create_project(
        self,
        name: str,
        ais_project_id: int,
        ais_suit_list: Optional[List[Dict[str, Any]]] = None,
        filesystem_id: Optional[int] = None,
        model_filesystem_name: Optional[str] = None,
    ) -> AisProjectItem:
        existing = await self._repo.get_by_ais_project_id(ais_project_id)
        if existing:
            raise AppException(
                f"AIS project ID already exists: {ais_project_id}",
                status_code=409,
            )
        project = await self._repo.create(
            name=name,
            ais_project_id=ais_project_id,
            ais_suit_list=ais_suit_list,
            filesystem_id=filesystem_id,
            model_filesystem_name=model_filesystem_name,
        )
        return _to_item(project)

    async def update_project(
        self,
        project_id: int,
        name: Optional[str] = None,
        ais_project_id: Optional[int] = None,
        ais_suit_list: Optional[List[Dict[str, Any]]] = None,
        filesystem_id: Optional[int] = None,
        model_filesystem_name: Optional[str] = None,
        is_deleted: Optional[bool] = None,
    ) -> AisProjectItem:
        project = await self._repo.get_by_id(project_id)
        if project is None:
            raise AppException("AIS project not found", status_code=404)
        if ais_project_id is not None and ais_project_id != project.ais_project_id:
            dup = await self._repo.get_by_ais_project_id(ais_project_id)
            if dup:
                raise AppException(
                    f"AIS project ID already exists: {ais_project_id}",
                    status_code=409,
                )
        updated = await self._repo.update(
            project,
            name=name,
            ais_project_id=ais_project_id,
            ais_suit_list=ais_suit_list,
            filesystem_id=filesystem_id,
            model_filesystem_name=model_filesystem_name,
            is_deleted=is_deleted,
        )
        return _to_item(updated)

    async def delete_project(self, project_id: int) -> None:
        project = await self._repo.get_by_id(project_id)
        if project is None:
            raise AppException("AIS project not found", status_code=404)
        await self._repo.delete(project)
