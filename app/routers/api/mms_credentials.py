"""MMS getvideoinfo 凭证：供 datasets 在未本地 export ``MMS_API_SECRET`` 时从 Compass/astrolabe 同源拉取。

与 Hub 数据集 API 相同，须 ``Authorization: Bearer <api_key>``（全局 ``require_bearer_auth``）。
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.infra.config import settings

router = APIRouter(prefix="/api/v1/mms", tags=["MMS"])


class MmsCredentialsResponse(BaseModel):
    api_secret: str = Field(description="请求体 _secretId，与 MMS 侧配置一致")
    getvideoinfo_url: str = Field(description="getvideoinfo HTTP 接口地址")


@router.get("/credentials", response_model=MmsCredentialsResponse)
def get_mms_credentials() -> MmsCredentialsResponse:
    secret = (settings.mms_api_secret or "").strip()
    if not secret:
        raise HTTPException(
            status_code=503,
            detail="MMS API secret is not configured (set MMS_API_SECRET on the server).",
        )
    url = (settings.mms_getvideoinfo_url or "").strip()
    if not url:
        raise HTTPException(
            status_code=503,
            detail="MMS getvideoinfo URL is not configured (set MMS_GETVIDEOINFO_URL on the server).",
        )
    return MmsCredentialsResponse(api_secret=secret, getvideoinfo_url=url)
