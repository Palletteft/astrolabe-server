"""框架业务逻辑层"""
from typing import List, Optional, Tuple, Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.framework import Framework
from app.repositories.framework_repository import FrameworkRepository
from app.schemas.framework import FrameworkCreate, FrameworkUpdate


class FrameworkService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self._repo = FrameworkRepository(session)

    async def get_framework(self, framework_id: int) -> Optional[Framework]:
        return await self._repo.get_by_id(framework_id)

    async def list_frameworks(
        self,
        page: int = 1,
        page_size: int = 20,
        search: Optional[str] = None,
        type: Optional[str] = None,
        usage: Optional[str] = None,
        framework_name: Optional[str] = None,
        ais_project_id: Optional[str] = None,
        owner: Optional[str] = None,
    ) -> Tuple[Sequence[Framework], int]:
        return await self._repo.list_all(
            page=page,
            page_size=page_size,
            search=search,
            type=type,
            usage=usage,
            framework_name=framework_name,
            ais_project_id=ais_project_id,
            owner=owner,
        )

    async def list_framework_names(self, usage: Optional[str] = None) -> List[str]:
        """获取去重的 framework_name 列表（供一级下拉框使用）"""
        return await self._repo.list_distinct_framework_names(usage=usage)

    async def list_versions(self, usage: str, framework_name: str) -> Sequence[Framework]:
        """获取指定 usage + framework_name 的所有版本（供二级下拉框使用）"""
        return await self._repo.list_by_usage_and_framework_name(usage, framework_name)

    async def create_framework(self, data: FrameworkCreate) -> Framework:
        """创建框架，自动分配版本号"""
        count = await self._repo.count_by_framework_name(data.framework_name)
        version = f"v{count + 1}"

        framework = Framework(
            name=data.name or "",
            version=version,
            type=data.type or "",
            usage=data.usage or "",
            framework_name=data.framework_name or "",
            git=data.git or "",
            image_url=data.image_url or "",
            commit_id=data.commit_id or "",
            entry_point=data.entry_point or "",
            owner=data.owner or "",
            ais_image_id=data.ais_image_id or "",
            ais_image_tag=data.ais_image_tag or "",
            ais_project_id=data.ais_project_id or "",
        )
        return await self._repo.create(framework)

    async def update_framework(self, framework_id: int, data: FrameworkUpdate) -> Optional[Framework]:
        update_data = data.model_dump(exclude_unset=True)
        if not update_data:
            return await self._repo.get_by_id(framework_id)
        # ORM 字符串列均为非空；将显式 null 规范为空串
        _str_cols = (
            "name",
            "type",
            "usage",
            "framework_name",
            "git",
            "image_url",
            "commit_id",
            "entry_point",
            "owner",
            "ais_image_id",
            "ais_image_tag",
            "ais_project_id",
        )
        for k in list(update_data.keys()):
            if update_data[k] is None and k in _str_cols:
                update_data[k] = ""
        return await self._repo.update_by_id(framework_id, update_data)

    async def delete_framework(self, framework_id: int) -> bool:
        return await self._repo.delete_by_id(framework_id)
