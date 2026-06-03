import secrets
import time
from typing import List, Optional

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.dataset_role import normalize_dataset_role
from app.infra.db.models.auth import Auth, AuthStatus


def _generate_api_key() -> str:
    """生成用于鉴权的 api_key（仅创建时返回一次）。"""
    return secrets.token_urlsafe(32)


class AuthRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_api_key(self, api_key: str) -> Optional[Auth]:
        result = await self.session.execute(
            select(Auth).where(
                Auth.api_key == api_key,
                Auth.status_flag == str(AuthStatus.ENABLED),  # 只查询启用状态的 token (status_flag = "1")
            )
        )
        return result.scalar_one_or_none()

    async def list_by_requestor(self, requestor: str) -> List[Auth]:
        """查询该用户（requestor）的 Token 列表，仅返回启用状态的。"""
        result = await self.session.execute(
            select(Auth)
            .where(
                Auth.requestor == requestor,
                Auth.status_flag == str(AuthStatus.ENABLED),
            )
            .order_by(Auth.id.desc())
        )
        return list(result.scalars().all())

    async def create(
        self,
        requestor: str,
        name: Optional[str] = None,
        ais_project_id: int = 0,
        role: str = "full",
    ) -> Auth:
        """创建一条鉴权记录：生成 api_key，status_flag 为启用；ais_project_id 用于同步到 AIS；role 为 full 或 algorithm（算法角色对评测集限制预览与下载）。"""
        now = int(time.time())
        api_key = _generate_api_key()
        role_val = normalize_dataset_role(role)
        row = Auth(
            requestor=requestor,
            updater=requestor,
            name=name or "",
            ais_project_id=ais_project_id,
            status_flag=str(AuthStatus.ENABLED),
            api_key=api_key,
            role=role_val,
            ctime=now,
            mtime=now,
        )
        self.session.add(row)
        await self.session.flush()
        await self.session.refresh(row)
        return row

    async def update_status_to_disabled(self, auth_id: int) -> bool:
        """软删除：将 status_flag 更新为禁用，并更新 mtime。返回是否更新了记录。"""
        result = await self.session.execute(
            update(Auth)
            .where(Auth.id == auth_id)
            .values(status_flag=str(AuthStatus.DISABLED), mtime=int(time.time()))
        )
        return result.rowcount > 0

    async def get_by_id(self, auth_id: int) -> Optional[Auth]:
        """按主键查询（用于删除前校验归属）。"""
        result = await self.session.execute(select(Auth).where(Auth.id == auth_id))
        return result.scalar_one_or_none()

    async def update_last_used_at(self, auth_id: int) -> None:
        """更新指定鉴权记录的 last_used_at 为当前 Unix 时间戳。"""
        await self.session.execute(
            update(Auth).where(Auth.id == auth_id).values(last_used_at=int(time.time()))
        )

    async def create_with_employee_code(
        self,
        requestor: str,
        employee_code: str,
        name: Optional[str] = None,
    ) -> Auth:
        """创建鉴权 Token 并绑定 employee_code（供容器管理 relay 使用）。"""
        now = int(time.time())
        api_key = _generate_api_key()
        row = Auth(
            requestor=requestor,
            updater=requestor,
            name=(name or f"relay-{employee_code}"),
            employee_code=employee_code,
            ais_project_id=0,
            status_flag=str(AuthStatus.ENABLED),
            api_key=api_key,
            role="full",
            ctime=now,
            mtime=now,
        )
        self.session.add(row)
        await self.session.flush()
        await self.session.refresh(row)
        return row
