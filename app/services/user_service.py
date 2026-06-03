"""User 业务逻辑层"""
from typing import List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppException
from app.infra.db.models.user import User, UserRole, UserStatus
from app.repositories.compass_team_repository import CompassTeamRepository
from app.repositories.user_repository import UserRepository
from app.schemas.user import UserItem
from app.schemas.user_experiment_property import (
    UserExperimentPropertyItem,
    WandbConfigItem,
)

_VALID_ROLES = {r.value for r in UserRole}
_VALID_STATUSES = {s.value for s in UserStatus}
_VALID_TEAMS = {"Pretrain", "SFT", "RL", "Evaluation", "Engineering", "TPM", "Others"}
_VALID_EMPLOYEE_TYPES = {"full_time", "intern"}


def _to_item(u: User) -> UserItem:
    return UserItem(
        id=u.id,
        user_name=u.user_name,
        email=u.email,
        team=u.team,
        team_id=u.team_id,
        employee_type=u.employee_type,
        scope=u.scope,
        role=u.user_role,
        status=u.account_status,
        last_login_at=u.last_login_at if u.last_login_at else None,
        ctime=u.ctime,
        mtime=u.mtime,
    )


class UserService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self._repo = UserRepository(session)
        self._team_repo = CompassTeamRepository(session)

    async def _resolve_team_assignment(
        self,
        *,
        team_id: Optional[int] = None,
        team: Optional[str] = None,
    ) -> tuple[Optional[int], Optional[str]]:
        if team_id is not None:
            team_row = await self._team_repo.get_by_id(team_id)
            if team_row is None:
                raise AppException("Team not found", status_code=400)
            if team_row.team_status != "active":
                raise AppException("Team is inactive", status_code=400)
            return team_row.id, team_row.team_name

        if team is None:
            return None, None

        cleaned_team = team.strip()
        if cleaned_team not in _VALID_TEAMS:
            raise AppException(
                f"Invalid team: {team}. Valid teams: {sorted(_VALID_TEAMS)}",
                status_code=400,
            )
        return None, cleaned_team

    async def validate_access(self, email: str) -> User:
        """校验用户是否存在且状态为 active；不满足则抛出 403。"""
        user = await self._repo.get_active_by_email(email.strip().lower())
        if user is None:
            raise AppException("User not in whitelist", status_code=403)
        return user

    async def get_user_role(self, email: str) -> Optional[str]:
        """查询用户角色，用户不存在则返回 None。"""
        user = await self._repo.get_active_by_email(email.strip().lower())
        if user is None:
            return None
        return user.user_role

    def map_to_dataset_role(self, user_role: Optional[str]) -> str:
        """将用户角色映射到数据集权限角色 (full / algorithm)。"""
        if user_role == UserRole.AE:
            return "algorithm"
        return "full"

    async def is_algorithm_user(self, email: str) -> bool:
        """判断用户是否为 AE（算法角色，对评测集受限）。"""
        role = await self.get_user_role(email)
        return role == UserRole.AE

    async def require_admin(self, email: str) -> User:
        """校验用户是否为 admin；不满足则抛出 403。"""
        user = await self._repo.get_active_by_email(email.strip().lower())
        if user is None or user.user_role != UserRole.ADMIN:
            raise AppException("Admin permission required", status_code=403)
        return user

    async def require_admin_or_be(self, email: str) -> User:
        """校验用户是否为 admin 或 BE；不满足则抛出 403。"""
        user = await self._repo.get_active_by_email(email.strip().lower())
        if user is None or user.user_role not in {UserRole.ADMIN, UserRole.BE}:
            raise AppException("Admin or BE permission required", status_code=403)
        return user

    async def update_last_login(self, email: str) -> None:
        await self._repo.update_last_login(email.strip().lower())

    async def list_users(
        self,
        status: Optional[str] = None,
        role: Optional[str] = None,
    ) -> List[UserItem]:
        users = await self._repo.list_all(status=status, role=role)
        return [_to_item(u) for u in users]

    async def create_user(
        self,
        user_name: str,
        email: str,
        role: str,
        team: str = "Others",
        team_id: Optional[int] = None,
        employee_type: str = "full_time",
        scope: str = "",
    ) -> UserItem:
        if role not in _VALID_ROLES:
            raise AppException(
                f"Invalid role: {role}. Valid roles: {sorted(_VALID_ROLES)}",
                status_code=400,
            )
        if employee_type not in _VALID_EMPLOYEE_TYPES:
            raise AppException(
                f"Invalid employee_type: {employee_type}. Valid employee types: {sorted(_VALID_EMPLOYEE_TYPES)}",
                status_code=400,
            )
        resolved_team_id, resolved_team = await self._resolve_team_assignment(
            team_id=team_id,
            team=team,
        )
        email_lower = email.strip().lower()
        if await self._repo.email_exists(email_lower):
            raise AppException(f"Email already exists: {email_lower}", status_code=409)
        existing = await self._repo.get_by_user_name(user_name.strip())
        if existing:
            raise AppException(f"User name already exists: {user_name}", status_code=409)
        user = await self._repo.create(
            user_name=user_name.strip(),
            email=email_lower,
            role=role,
            team=resolved_team or "Others",
            team_id=resolved_team_id,
            employee_type=employee_type,
            scope=scope.strip(),
        )
        return _to_item(user)

    async def update_user(
        self,
        user_id: int,
        role: Optional[str] = None,
        status: Optional[str] = None,
        team: Optional[str] = None,
        team_id: Optional[int] = None,
        employee_type: Optional[str] = None,
        scope: Optional[str] = None,
    ) -> UserItem:
        user = await self._repo.get_by_id(user_id)
        if user is None:
            raise AppException("User not found", status_code=404)
        if role is not None:
            if role not in _VALID_ROLES:
                raise AppException(
                    f"Invalid role: {role}. Valid roles: {sorted(_VALID_ROLES)}",
                    status_code=400,
                )
            await self._repo.update_role(user_id, role)
        if status is not None:
            if status not in _VALID_STATUSES:
                raise AppException(
                    f"Invalid status: {status}. Valid statuses: {sorted(_VALID_STATUSES)}",
                    status_code=400,
                )
            await self._repo.update_status(user_id, status)
        if employee_type is not None and employee_type not in _VALID_EMPLOYEE_TYPES:
            raise AppException(
                f"Invalid employee_type: {employee_type}. Valid employee types: {sorted(_VALID_EMPLOYEE_TYPES)}",
                status_code=400,
            )
        resolved_team_id, resolved_team = await self._resolve_team_assignment(
            team_id=team_id,
            team=team,
        )
        await self._repo.update_profile_fields(
            user_id,
            team=resolved_team,
            team_id=resolved_team_id,
            employee_type=employee_type,
            scope=scope.strip() if scope is not None else None,
        )
        updated = await self._repo.get_by_id(user_id)
        return _to_item(updated)  # type: ignore[arg-type]

    async def delete_user(self, user_id: int) -> None:
        user = await self._repo.get_by_id(user_id)
        if user is None:
            raise AppException("User not found", status_code=404)
        await self._repo.delete_by_id(user_id)

    def _get_experiment_property_from_dict(
        self, props: Optional[dict]
    ) -> UserExperimentPropertyItem:
        """Extract experiment_property from user_properties dict and return wandb_configs list"""
        experiment_property = props.get("experiment_property") if props else None
        if not experiment_property:
            return UserExperimentPropertyItem(wandb_configs=[])
        raw_configs = experiment_property.get("wandb_configs", [])
        configs_list = [WandbConfigItem(**cfg) for cfg in raw_configs]
        return UserExperimentPropertyItem(wandb_configs=configs_list)

    async def get_experiment_property(self, email: str) -> UserExperimentPropertyItem:
        """Get user experiment properties (wandb_configs list)"""
        user = await self._repo.get_active_by_email(email.strip().lower())
        if user is None:
            raise AppException("User not found", status_code=404)
        props = await self._repo.get_user_properties(user.id)
        return self._get_experiment_property_from_dict(props)

    async def add_wandb_config(
        self,
        email: str,
        name: str,
        wandb_api_key: Optional[str] = None,
        wandb_entity: Optional[str] = None,
        wandb_project: Optional[str] = None,
        wandb_exp_name: Optional[str] = None,
        wandb_save_dir: Optional[str] = None,
    ) -> UserExperimentPropertyItem:
        """Add a new WandB configuration to the user's wandb_configs list"""
        user = await self._repo.get_active_by_email(email.strip().lower())
        if user is None:
            raise AppException("User not found", status_code=404)
        current_props = await self._repo.get_user_properties(user.id)
        experiment_property = (
            current_props.get("experiment_property", {}) if current_props else {}
        )
        wandb_configs = experiment_property.get("wandb_configs", [])
        # Check for duplicate name
        for cfg in wandb_configs:
            if cfg.get("name") == name:
                raise AppException(
                    f"WandB config with name '{name}' already exists",
                    status_code=409,
                )
        new_config = {"name": name}
        if wandb_api_key is not None:
            new_config["wandb_api_key"] = wandb_api_key
        if wandb_entity is not None:
            new_config["wandb_entity"] = wandb_entity
        if wandb_project is not None:
            new_config["wandb_project"] = wandb_project
        if wandb_exp_name is not None:
            new_config["wandb_exp_name"] = wandb_exp_name
        if wandb_save_dir is not None:
            new_config["wandb_save_dir"] = wandb_save_dir
        wandb_configs.append(new_config)
        experiment_property["wandb_configs"] = wandb_configs
        await self._repo.update_user_properties(
            user.id, {**(current_props or {}), "experiment_property": experiment_property}
        )
        updated_props = await self._repo.get_user_properties(user.id)
        return self._get_experiment_property_from_dict(updated_props)

    async def delete_wandb_config(
        self, email: str, config_name: str
    ) -> UserExperimentPropertyItem:
        """Delete a specific WandB configuration by name"""
        user = await self._repo.get_active_by_email(email.strip().lower())
        if user is None:
            raise AppException("User not found", status_code=404)
        current_props = await self._repo.get_user_properties(user.id)
        experiment_property = (
            current_props.get("experiment_property", {}) if current_props else {}
        )
        wandb_configs = experiment_property.get("wandb_configs", [])
        new_configs = [cfg for cfg in wandb_configs if cfg.get("name") != config_name]
        if len(new_configs) == len(wandb_configs):
            raise AppException(
                f"WandB config with name '{config_name}' not found",
                status_code=404,
            )
        experiment_property["wandb_configs"] = new_configs
        await self._repo.update_user_properties(
            user.id, {**(current_props or {}), "experiment_property": experiment_property}
        )
        updated_props = await self._repo.get_user_properties(user.id)
        return self._get_experiment_property_from_dict(updated_props)

    async def delete_experiment_property(self, email: str) -> UserExperimentPropertyItem:
        """Delete user experiment property (clear wandb_configs from experiment_property)"""
        user = await self._repo.get_active_by_email(email.strip().lower())
        if user is None:
            raise AppException("User not found", status_code=404)
        current_props = await self._repo.get_user_properties(user.id)
        if current_props and "experiment_property" in current_props:
            experiment_property = current_props["experiment_property"]
            if isinstance(experiment_property, dict):
                experiment_property.pop("wandb_configs", None)
            current_props["experiment_property"] = experiment_property
            await self._repo.update_user_properties(user.id, current_props)
        updated_props = await self._repo.get_user_properties(user.id)
        return self._get_experiment_property_from_dict(updated_props)
