"""DataToolChain 鉴权 token：供 datasets 在未本地 export ``DATATOOLCHAIN_AUTH_TOKEN`` 时从同源服务拉取。

与 ``datasets.compass.delivery_meta_media.ensure_datatoolchain_auth_token_in_env`` 请求的
``GET /api/v1/datatoolchain/auth-token`` 对齐，响应字段 ``auth_token``。

本组路由挂在 **Bearer 鉴权** 路由器上（与 ``get_dataset_config_info``、S3 临时凭据等一致）。
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.infra.config import settings

router = APIRouter(prefix="/api/v1/datatoolchain", tags=["DataToolChain"])


class AuthTokenResponse(BaseModel):
    auth_token: str = Field(description="写入进程环境变量 DATATOOLCHAIN_AUTH_TOKEN 的值")


@router.get("/auth-token", response_model=AuthTokenResponse)
def get_datatoolchain_auth_token() -> AuthTokenResponse:
    t = (settings.datatoolchain_auth_token or "").strip()
    if not t:
        raise HTTPException(
            status_code=503,
            detail=(
                "DataToolChain auth token is not configured "
                "(set datatoolchain_auth_token / DATATOOLCHAIN_AUTH_TOKEN on the server)."
            ),
        )
    return AuthTokenResponse(auth_token=t)
