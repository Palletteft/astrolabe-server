"""应用配置管理（配置项默认值写在此文件，环境变量可覆盖）"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置"""

    # 数据库配置
    db_host: str = "master.193c99fc91814824.mysql.cloud.test.shopee.io"
    db_port: int = 6606
    db_user: str = "sz_ci_test"
    db_password: str = "6_Dfr3Ph9tsnCbo1w8R7"
    db_name: str = "shopee_ci_solar_office_db"
    db_charset: str = "utf8mb4"

    # S3（USS 网关；密钥与 endpoint 建议生产环境用环境变量覆盖）
    s3_endpoint: str = "https://proxy.uss.s3.sz.shopee.io"
    s3_bucket_name: str = "test_datasets"
    s3_pipeline_code_bucket: str = "test_pipeline_code"
    s3_document_hub_bucket: str = "test_document_hub"
    s3_access_key: str = "50074957"
    s3_secret_key: str = "WJdtMzJEvcHRbDjJfqMuvMWfJPhWEnZB"
    s3_region: str = "us-east-1"
    # 签发给客户端的 USS 临时凭据 TTL（秒）
    s3_client_session_duration: int = 3600

    # 应用配置
    app_name: str = "Datasets Server"
    debug: bool = False

    # Data Studio / list_rows 预览：进程内 TTL 缓存（减轻重复 S3 Parquet 读）
    data_studio_preview_cache_enabled: bool = True
    data_studio_preview_cache_ttl_seconds: int = 120
    data_studio_preview_cache_max_entries: int = 200

    # Compass 鉴权（用于根据 Cookie 解析用户身份）
    compass_base_url: str = "https://compass.llm.test.shopee.io"

    # 配置中心（用于获取 compass_datasets_white_list 等）
    # 订阅 namespace: project=llmadminplt, name=compass_llm_{env}_default
    config_center_project: str = "llmadminplt"
    config_center_module: str = "compass_llm"
    config_center_namespace_secret: str = (
        "a020a1f66c69110d1a62a6a5c4d7cf6a736c909e172c23d0ed6e324f17963c7a"
    )
    config_center_namespace_secret_live: str = (
        "3752652bb4688b688c27f261c4b9526fb1f74233d4e71d42c0a71a5ac867dffb"
    )

    # AIS 数据集仓库（同步数据集到 AIS）
    ais_base_url: str = "http://ais.mlp.shopee.io/api/mfp-dataset-warehouse"
    ais_token: str = "HR91mjluHf5XJLA78EVvJ1f6vW6bsnO7"
    ais_cookie_token: str = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2NvdW50IjoiemhlbmdjaGVuQHNob3BlZS5jb20iLCJleHBpcmVkIjoxNzgwNjM0ODIyfQ._OU7PSFDu8j2FvpvPj5fXWK1snfcdbQtlGfe8ZsNqZo"
    ais_default_user_identity: str = "astrolabe-sync@shopee.io"
    ais_dsid: int = 2937  # AIS datasource id，对应名 llm-datasets；create_dataset 当前固定使用 2937
    ais_retry_max_attempts: int = 3  # 调用 AIS API 失败时最大重试次数（不含首次），仅对网络/超时/5xx 重试
    ais_retry_delay_sec: float = 2.0  # 重试间隔（秒）
    # AIS 实验/日志 API（experiment detail 页面 pod 列表 + 日志流）
    ais_experiment_base_url: str = "https://ais.mlp.shopee.io/api/experiment/v2"
    ais_log_base_url: str = "wss://ais.mlp.shopee.io/api/log/v1"
    ais_log_cluster: str = "offline-sg12"  # 可通过环境变量 AIS_LOG_CLUSTER 覆盖

    # TensorBoard Reader Service
    tb_reader_base_url: str = "http://tb-reader:8090"

    # Monitor / Prometheus proxy for experiment run charts
    monitor_prometheus_base_url: str = "https://query.monitor.shopee.io/default/api/select/11177/prometheus"
    monitor_default_cluster: str = "kube-aip-training-soc-my-ytl-live"
    monitor_query_timeout_seconds: float = 20.0
    monitor_query_concurrency: int = 8

    # Compass LLM（用于 Pod 失败日志分析）
    compass_llm_api_key: str = "a2c927588e86d3fdf540ac39c283a57d8f443c85563d82c019ed308f1ea2cd08"
    compass_llm_base_url: str = "http://compass.llm.shopee.io/compass-api/v1"
    compass_llm_model: str = "claude-haiku-4-5@20251001"

    # DataToolChain：encode_metrics 等读 AIS 存储字节；优先使用进程环境变量 DATATOOLCHAIN_AUTH_TOKEN
    datatoolchain_auth_token: str = "HR91mjluHf5XJLA78EVvJ1f6vW6bsnO7"

    # MMS：GET /api/v1/mms/credentials 返回给客户端；生产务必用环境变量 MMS_API_SECRET 覆盖，勿依赖仓库默认值
    mms_api_secret: str = "9702c480810ffbce5f86d882521d559d"
    mms_getvideoinfo_url: str = "http://inner.mms.shopee.com.br/common/api/v1/media/getvideoinfo"

    # AIS CLI 配置（用于创建训练 Run）
    ais_cli_email: str = "ray.yang@shopee.com"
    ais_cli_token: str = "soyawikfsdDfrbrEpgneBdoEyzkahwaF"
    ais_cli_host: str = "https://ais.mlp.shopee.io"

    # Model Registration（从 HuggingFace 下载并上传到 AIS）
    ais_model_upload_project_id: int = 100476
    ais_model_upload_token: str = "ilvxkawqdbxFujlEuDEeEBgwcgldryAw"

    # DataSuite Hive 查询（用于同步 Hive 表元数据到 Compass Datasets）
    hive_app_key: str = "llm_algo.dataservice.compass_engineering.EUipsBB5"
    hive_app_secret: str = "gzauej2kaamzasxm"
    hive_system_name: str = "compass-astrolabe"
    hive_end_user: str = "astrolabe"
    hive_api_version: str = "nhnpfprmpisewctu"
    hive_sample_api_version: str = "vgf1lqxxlywndyj7"
    hive_sample_limit: int = 5000

    # SeaTalk 查询 Bot（用于 contacts API 查 employee_code）
    seatalk_app_id: str = "ODM5NTU1NDE0MDkz"
    seatalk_app_secret: str = "sMs5cxwbPUoh7AriTXupwyMY6cbfMBQQ"

    seatalk_notification_group_id: str = "NjgxMzY4NTY1Njc2"
    seatalk_notification_error_group_id: str = "MDIyMTgyMTYwNjc4"

    # Vendored Compass-Tuning-compatible L1 tokenize script for "Schedule bin preprocessing".
    # Relative paths are resolved from astrolabe-server project root.
    compass_l1_tokenize_script: str = "vendor/compass_tuning_l1/run_l1_tokenize.py"
    preprocess_work_dir: str = "/tmp/astrolabe_preprocess"
    preprocess_workers: int = 1
    preprocess_partitions: int = 1
    preprocess_large_dataset_threshold_rows: int = 200000
    preprocess_large_dataset_workers: int = 2
    preprocess_large_dataset_partitions: int = 2
    preprocess_log_interval: int = 10000

    # Carbon 日志平台
    carbon_api_url: str = "https://log.shopee.io/openapi/v3/search"
    carbon_api_key: str = "lgu_LXyGTfHJ1FEfP7uvqWkwmMpOY24PXPFQPx1o"
    carbon_application: str = "shopee.large_model.llm.adminplt.adminserver.eval"

    # 默认 LLM 配置
    default_llm_provider: str = "llm-gateway"
    default_llm_model: str = "gpt-4.1-mini"

    # 数据质量评估 LLM Gateway
    llm_gateway_base_url: str = "https://compass.llm.shopee.io/compass-api/v1"
    llm_gateway_api_key: str = "80024681554b8e2e5cef76b4ba783a02e65de31d6574a975c4f391ef1bc3c219"

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def database_url(self) -> str:
        """构建数据库连接URL（异步驱动 asyncmy）"""
        return (
            f"mysql+asyncmy://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
            f"?charset={self.db_charset}"
        )

    @property
    def sync_database_url(self) -> str:
        """构建数据库连接URL（同步驱动 pymysql，供独立线程使用）"""
        return (
            f"mysql+pymysql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
            f"?charset={self.db_charset}"
        )
