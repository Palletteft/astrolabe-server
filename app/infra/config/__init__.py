"""配置模块"""
import json
import os

from app.infra.config.config import Settings

# 创建全局配置实例
settings = Settings()

# ---- live 环境从配置中心覆盖数据库配置 ----
_env = (
    os.getenv("env", "").strip().lower()
    or os.getenv("environment", "").strip().lower()
)
print(f"[config] env={_env!r} (env={os.getenv('env')!r}, environment={os.getenv('environment')!r})")

if _env == "live":
    try:
        from sccclient import Client as SCCClient
        from sccclient import NamespaceIdentity
        from sccclient.namespace import NamespaceSecret

        _client = SCCClient()
        _ns_name = f"{settings.config_center_module}_{_env}_default"
        _raw_secret = (
            settings.config_center_namespace_secret_live.strip()
            if _env == "live"
            else settings.config_center_namespace_secret.strip()
        ) or None
        _secret = NamespaceSecret(secret=_raw_secret) if _raw_secret else None
        print(f"[config] subscribing SCC: project={settings.config_center_project}, namespace={_ns_name}")

        _ns, _ = _client.subscribe(
            NamespaceIdentity(settings.config_center_project, _ns_name),
            secret=_secret,
        )
        _raw = _ns.get("admin_database")
        print(f"[config] SCC key 'admin_database' raw type={type(_raw).__name__}, truthy={bool(_raw)}")

        if _raw:
            _db_conf = json.loads(_raw) if isinstance(_raw, str) else _raw
            print(f"[config] parsed db config: host={_db_conf.get('host')}, db={_db_conf.get('database')}")
            settings.db_host = _db_conf["host"]
            settings.db_port = int(_db_conf["port"])
            settings.db_user = _db_conf["username"]
            settings.db_password = _db_conf["password"]
            settings.db_name = _db_conf["database"]
            _charset = _db_conf.get("charset", "utf8mb4")
            if "_" in _charset:
                _charset = _charset.split("_")[0]
            settings.db_charset = _charset
            print(f"[config] DB overridden from config center: {settings.db_host}:{settings.db_port}/{settings.db_name}")
        else:
            print("[config] WARNING: SCC key 'database' is empty, keeping defaults")
    except Exception as e:
        print(f"[config] ERROR: failed to load DB from config center: {type(e).__name__}: {e}")

if _env == "live":
    settings.compass_base_url = "https://compass.llm.shopee.io"
    settings.s3_bucket_name = "datasets"
    settings.s3_pipeline_code_bucket = "pipeline_code"
    settings.s3_document_hub_bucket = "document_hub"

print(f"[config] final db_host={settings.db_host}")

__all__ = ["Settings", "settings"]
