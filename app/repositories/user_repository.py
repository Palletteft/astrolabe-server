"""User 数据访问层（compass_admin_user）"""
import time
from typing import List, Optional

from sqlalchemy import delete, select, update, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.db.models.user import User, UserStatus


class UserRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_email(self, email: str) -> Optional[User]:
        result = await self.session.execute(
            select(User).where(User.email == email)
        )
        return result.scalar_one_or_none()

    async def get_team_map_by_emails(self, emails: list[str]) -> dict[str, Optional[str]]:
        normalized = sorted({email.strip().lower() for email in emails if email and email.strip()})
        if not normalized:
            return {}
        result = await self.session.execute(
            select(func.lower(User.email), User.team).where(func.lower(User.email).in_(normalized))
        )
        return {email: team for email, team in result.all()}

    async def get_active_by_email(self, email: str) -> Optional[User]:
        result = await self.session.execute(
            select(User).where(
                User.email == email,
                User.account_status == UserStatus.ACTIVE,
            )
        )
        return result.scalar_one_or_none()

    async def get_by_user_name(self, user_name: str) -> Optional[User]:
        result = await self.session.execute(
            select(User).where(User.user_name == user_name)
        )
        return result.scalar_one_or_none()

    async def get_by_id(self, user_id: int) -> Optional[User]:
        result = await self.session.execute(
            select(User).where(User.id == user_id)
        )
        return result.scalar_one_or_none()

    async def list_all(
        self,
        status: Optional[str] = None,
        role: Optional[str] = None,
    ) -> List[User]:
        stmt = select(User).order_by(User.id.desc())
        if status:
            stmt = stmt.where(User.account_status == status)
        if role:
            stmt = stmt.where(User.user_role == role)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def create(
        self,
        user_name: str,
        email: str,
        role: str,
        team: str = "Others",
        team_id: Optional[int] = None,
        employee_type: str = "full_time",
        scope: str = "",
    ) -> User:
        now = int(time.time())
        row = User(
            user_name=user_name,
            email=email,
            team=team,
            team_id=team_id,
            employee_type=employee_type,
            scope=scope,
            user_role=role,
            account_status=UserStatus.ACTIVE.value,
            last_login_at=0,
            ctime=now,
            mtime=now,
        )
        self.session.add(row)
        await self.session.flush()
        await self.session.refresh(row)
        return row

    async def update_role(self, user_id: int, role: str) -> bool:
        result = await self.session.execute(
            update(User)
            .where(User.id == user_id)
            .values(user_role=role, mtime=int(time.time()))
        )
        return result.rowcount > 0

    async def update_status(self, user_id: int, status: str) -> bool:
        result = await self.session.execute(
            update(User)
            .where(User.id == user_id)
            .values(account_status=status, mtime=int(time.time()))
        )
        return result.rowcount > 0

    async def update_profile_fields(
        self,
        user_id: int,
        *,
        team: Optional[str] = None,
        team_id: Optional[int] = None,
        employee_type: Optional[str] = None,
        scope: Optional[str] = None,
    ) -> bool:
        values: dict = {"mtime": int(time.time())}
        if team is not None:
            values["team"] = team
        if team_id is not None:
            values["team_id"] = team_id
        if employee_type is not None:
            values["employee_type"] = employee_type
        if scope is not None:
            values["scope"] = scope
        if len(values) == 1:
            return False
        result = await self.session.execute(
            update(User)
            .where(User.id == user_id)
            .values(**values)
        )
        return result.rowcount > 0

    async def delete_by_id(self, user_id: int) -> bool:
        result = await self.session.execute(
            delete(User).where(User.id == user_id)
        )
        return result.rowcount > 0

    async def update_last_login(self, email: str) -> bool:
        now = int(time.time())
        result = await self.session.execute(
            update(User)
            .where(User.email == email)
            .values(last_login_at=now, mtime=now)
        )
        return result.rowcount > 0

    async def email_exists(self, email: str) -> bool:
        result = await self.session.execute(
            select(func.count()).select_from(User).where(User.email == email)
        )
        return (result.scalar() or 0) > 0

    async def get_all_active_emails(self) -> List[str]:
        result = await self.session.execute(
            select(User.email).where(User.account_status == UserStatus.ACTIVE)
        )
        return [row[0] for row in result.all()]

    async def get_emails_by_role(self, role: str) -> List[str]:
        result = await self.session.execute(
            select(User.email).where(
                User.user_role == role,
                User.account_status == UserStatus.ACTIVE,
            )
        )
        return [row[0] for row in result.all()]

    async def get_user_properties(self, user_id: int) -> Optional[dict]:
        """Get user_properties JSON as dict"""
        import json

        user = await self.get_by_id(user_id)
        if user is None or user.user_properties is None:
            return None
        try:
            return json.loads(user.user_properties)
        except (json.JSONDecodeError, TypeError):
            return None

    async def update_user_properties(self, user_id: int, properties: dict) -> bool:
        """Update user_properties with merge semantics"""
        import json

        now = int(time.time())
        existing = await self.get_user_properties(user_id)
        merged = {**(existing or {}), **properties}
        result = await self.session.execute(
            update(User)
            .where(User.id == user_id)
            .values(user_properties=json.dumps(merged), mtime=now)
        )
        return result.rowcount > 0
