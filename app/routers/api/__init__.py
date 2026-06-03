"""API 路由分组。

分组命名体现鉴权方式：
- no_auth_api_router: 完全免认证
- cookie_required_api_router: 需要 Cookie（如 /api/auth 根据 Cookie 解析用户）
- token_required_api_router: 需要 Bearer Token
"""
from fastapi import APIRouter, Depends

from app.core.auth_dependencies import require_bearer_auth

# 创建主路由（按鉴权方式分组）
no_auth_api_router = APIRouter()
cookie_required_api_router = APIRouter()
token_required_api_router = APIRouter(dependencies=[Depends(require_bearer_auth)])
api_router = APIRouter()

# 导入并注册各个端点
from app.routers.api import datasets
from app.routers.api import datasets_portal
from app.routers.api import auth
from app.routers.api import experiments
from app.routers.api import experiment_queue
from app.routers.api import frameworks
from app.routers.api import model_versions
from app.routers.api import model_repos
from app.routers.api import evaluations
from app.routers.api import projects

from app.routers.api import users
from app.routers.api import ais_projects
from app.routers.api import team_management
from app.routers.api import data_quality
from app.routers.api import prompts
from app.routers.api import documents
from app.routers.api import document_folders
from app.routers.api import document_interactions
from app.routers.api import encode_metrics
from app.routers.api import mms_credentials
from app.routers.api import datatoolchain_auth
from app.routers.api import scheduled_tasks
from app.routers.api import eval_categories
from app.routers.api import inference_proxy
from app.routers.api import digests
from app.routers.api import wandb
from app.routers.api import resource_dashboard
from app.routers.api import resources
from app.routers.api import seatalk_bot

# 完全免认证
no_auth_api_router.include_router(datasets.no_auth_api_router)
no_auth_api_router.include_router(datasets_portal.router)
no_auth_api_router.include_router(resource_dashboard.router)
no_auth_api_router.include_router(experiments.no_auth_experiments_router)
no_auth_api_router.include_router(frameworks.router)
no_auth_api_router.include_router(model_versions.model_versions_router)
no_auth_api_router.include_router(model_versions.no_auth_model_versions_router)
no_auth_api_router.include_router(projects.router)
no_auth_api_router.include_router(evaluations.no_auth_evaluations_router)
no_auth_api_router.include_router(data_quality.router)
no_auth_api_router.include_router(prompts.router)
no_auth_api_router.include_router(document_interactions.router)
no_auth_api_router.include_router(documents.router)
no_auth_api_router.include_router(document_folders.router)
no_auth_api_router.include_router(encode_metrics.router)
no_auth_api_router.include_router(inference_proxy.no_auth_inference_proxy_router)
no_auth_api_router.include_router(digests.no_auth_digests_router)
no_auth_api_router.include_router(resources.router)
no_auth_api_router.include_router(seatalk_bot.router)

# 需要 Cookie
cookie_required_api_router.include_router(auth.router)
cookie_required_api_router.include_router(datasets.cookie_required_api_router)
cookie_required_api_router.include_router(users.router)
cookie_required_api_router.include_router(ais_projects.router)
cookie_required_api_router.include_router(team_management.router)
cookie_required_api_router.include_router(experiment_queue.router)
cookie_required_api_router.include_router(scheduled_tasks.router)
cookie_required_api_router.include_router(eval_categories.router)

# 需要 Bearer Token
token_required_api_router.include_router(datasets.token_required_api_router)
token_required_api_router.include_router(experiments.token_required_experiments_router)
token_required_api_router.include_router(model_repos.token_required_model_repos_router)
token_required_api_router.include_router(model_versions.token_required_model_versions_router)
token_required_api_router.include_router(mms_credentials.router)
token_required_api_router.include_router(datatoolchain_auth.router)
token_required_api_router.include_router(wandb.token_required_wandb_router)

api_router.include_router(no_auth_api_router)
api_router.include_router(cookie_required_api_router)
api_router.include_router(token_required_api_router)
