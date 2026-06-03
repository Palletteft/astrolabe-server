"""Auth Token 业务逻辑层（ds_compass_auth_tab）及用户权限校验"""
from typing import List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppException
from app.infra.dataset_role import normalize_dataset_role
from app.repositories.auth import AuthRepository
from app.repositories.user_repository import UserRepository
from app.schemas.auth import AuthTokenListItem, CreateAuthTokenResponse


class AuthService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self._repo = AuthRepository(session)
        self._user_repo = UserRepository(session)

    async def validate_whitelist(self, requestor: str) -> None:
        """
        校验用户邮箱是否在 compass_admin_user 表中且状态为 active。
        满足则正常返回；不满足则抛出 AppException 403。
        """
        user = await self._user_repo.get_active_by_email(requestor.strip().lower())
        if user is None:
            raise AppException("User not in whitelist", status_code=403)

    async def list_tokens(self, requestor: str) -> List[AuthTokenListItem]:
        """查询该用户（requestor）的 Token 列表，仅返回启用状态的。"""
        rows = await self._repo.list_by_requestor(requestor)
        return [
            AuthTokenListItem(
                id=r.id,
                requestor=r.requestor,
                name=r.name or None,
                ais_project_id=getattr(r, "ais_project_id", 0),
                status_flag=r.status_flag,
                api_key=r.api_key,
                role=normalize_dataset_role(getattr(r, "role", None)),
                ctime=r.ctime,
                mtime=r.mtime,
                last_used_at=r.last_used_at if r.last_used_at else None,
            )
            for r in rows
        ]

    async def create_token(
        self,
        requestor: str,
        name: Optional[str] = None,
        ais_project_id: int = 0,
        role: str = "full",
    ) -> CreateAuthTokenResponse:
        """创建鉴权 Token，返回含 api_key 的响应（仅创建时返回一次）；ais_project_id 用于同步到 AIS；role 为 full 或 algorithm（算法角色对评测集限制预览与下载）。"""
        row = await self._repo.create(
            requestor=requestor, name=name, ais_project_id=ais_project_id, role=role
        )
        return CreateAuthTokenResponse(
            id=row.id,
            requestor=row.requestor,
            name=row.name or None,
            ais_project_id=row.ais_project_id,
            status_flag=row.status_flag,
            api_key=row.api_key,
            ctime=row.ctime,
        )

    async def delete_token(self, auth_id: int, requestor: str) -> None:
        """
        软删除指定 Token（仅允许删除本人创建的）。
        若记录不存在则抛出 AppException 404，非本人则 403。
        """
        auth = await self._repo.get_by_id(auth_id)
        if auth is None:
            raise AppException("Token not found", status_code=404)
        if auth.requestor != requestor:
            raise AppException("Not allowed to delete this token", status_code=403)
        updated = await self._repo.update_status_to_disabled(auth_id)
        if not updated:
            raise AppException("Token not found", status_code=404)
