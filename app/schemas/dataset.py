"""数据集相关Schema"""
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Literal

class UploadTaskResponse(BaseModel):
    """上传任务信息（DB 列 `task_status` 映射为字段 `status`；与《与ais同步数据集方案》一致）"""
    id: int
    status: Literal["pending", "running", "success", "failed", "cancelled"]
    branch: str
    version_seq: str
    total_files: Optional[int] = None
    completed_files: Optional[int] = None
    failed_files: Optional[int] = None
    error_message: Optional[str] = None
    created_by: Optional[str] = None
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    updated_at: Optional[str] = None

    model_config = ConfigDict(extra="allow")

class CreateUploadTaskFileItem(BaseModel):
    """
    创建上传任务 - 单个文件项。
    用于 POST /datasets/{namespace}/{repo}/uploads 请求体中的 files 数组。
    """
    content_hash: str  # Blake3 64 字符 hex，用于去重与 S3 路径
    filename: str
    size_bytes: int
    type: Optional[str] = None  # 如 parquet、csv、json
    split_name: Optional[str] = None  # 该文件所属 split，不传则视为 default

    model_config = ConfigDict(extra="allow")

class FileTaskItem(BaseModel):
    """
    文件任务项（创建上传任务响应中返回）。
    pending：需客户端按 s3_path 上传；skipped：data_files 已存在，可复用 s3_path。
    """
    content_hash: str
    filename: str
    status: Literal["pending", "skipped"]
    s3_path: Optional[str] = None  # pending 时为待上传目标路径，skipped 时为已有路径

    model_config = ConfigDict(extra="allow")

class CreateUploadTaskResponse(BaseModel):
    """创建上传任务响应（与 YAML 一致）"""
    task_id: int
    version_seq: str
    branch: str
    config_name: Optional[str] = None
    file_tasks: List[FileTaskItem]

    model_config = ConfigDict(extra="allow")


class AppendUploadTaskFileRequest(BaseModel):
    """
    追加上传任务文件请求（POST /datasets/{namespace}/{repo}/uploads/{task_id}/files）。
    用于流式/逐 shard 上传：先创建空上传任务，再按文件逐个注册。
    """
    content_hash: str
    filename: str
    size_bytes: int
    config_name: Optional[str] = None
    type: Optional[str] = None
    split_name: Optional[str] = None

    model_config = ConfigDict(extra="allow")


class AppendUploadTaskFileResponse(BaseModel):
    """追加上传任务文件响应。"""
    task_id: int
    file_task: FileTaskItem

    model_config = ConfigDict(extra="allow")

class UploadFileStatus(BaseModel):
    """
    完成上传请求中的文件状态（与 file_upload_tasks.task_status 语义一致；API 仍用 status）。
    客户端上报每个文件的最终上传结果，供服务端更新 file_upload_tasks。
    """
    content_hash: str
    status: Literal["pending", "uploading", "success", "failed", "skipped"]
    error_message: Optional[str] = None

    model_config = ConfigDict(extra="allow")

class UploadFileInConfig(BaseModel):
    """
    完成上传时 config.splits[].files 中的文件项（与 all_configs 中结构一致）。
    s3_path 须为 s3:// 格式，服务端会校验并拒绝本地路径。
    """
    filename: str
    s3_path: str  # 须为 s3://bucket/... 格式
    content_hash: str  # Blake3 64 字符 hex
    size_bytes: int
    type: Optional[str] = None

    model_config = ConfigDict(extra="allow")

class UploadSplitSingle(BaseModel):
    """完成上传时单个 config 下的一个 split（如 train/validation/test），包含该 split 下的文件列表及行数。"""
    name: str
    files: List[UploadFileInConfig]
    num_rows: Optional[int] = None  # 该 split 行数，由客户端如 Dataset.num_rows 提供；服务端写入 all_configs 并参与汇总 metadata.num_rows

    model_config = ConfigDict(extra="allow")

class UploadConfigSingle(BaseModel):
    """
    完成上传时提交的单个 config 元数据。
    包含 name、features（列定义）、splits（各 split 及其文件，文件需带 s3_path）。
    多模态 Energon 一期扩展：storage_format、record_profile、delivery_meta、data_verify_report 等。
    """
    name: str
    features: Optional[Dict[str, Any]] = None  # 列定义 schema
    splits: List[UploadSplitSingle]  # 如 train/validation/test，每项含 files
    storage_format: Optional[str] = None  # 如 parquet / jsonl
    record_profile: Optional[str] = None  # multimodal / text
    delivery_meta: Optional[Dict[str, Any]] = None  # jsonl_path(S3 Parquet URI)、dataset_name、task_type、dataset_id、commit_id 等
    data_verify_report: Optional[Dict[str, Any]] = None  # 本 config 校验报告；写入版本表 data_verify_report[config_name]，不入 all_configs
    verify_key: Optional[str] = None
    delivery_blend_index: Optional[int] = None  # 交付 YAML 中 blend 顺序

    model_config = ConfigDict(extra="allow")

class CreateUploadTaskRequest(BaseModel):
    """
    创建上传任务请求（POST /datasets/{namespace}/{repo}/uploads）。
    服务端会创建 version_upload_tasks、file_upload_tasks，并按 content_hash 去重返回待上传列表。
    """
    branch: Optional[str] = "main"
    config_name: str  # 本批文件所属的 config 名称
    files: Optional[List[CreateUploadTaskFileItem]] = None  # 旧模式：本批要上传的文件列表；新模式可省略后续追加
    commit_message: Optional[str] = None  # 版本提交信息，完成上传时写入 dataset_versions_tb
    parent_version_seqs: Optional[Union[List[str], Dict[str, str]]] = None  # 父版本信息，支持列表或字典
    repo_source: Optional[str] = None  # 数据来源：compass=自有，huggingface=HF；新建 repo 时写入 repo 表，默认 compass
    client_version: Optional[str] = None  # 可选，SDK 传入如 compass.__version__，创建任务时记录，完成上传时写入版本表

    description: Optional[str] = ""

    storage_mode: Optional[str] = Field(
        default=None,
        description=(
            "新建 dataset_repos 时写入的 storage_mode；仅支持省略（默认 compass_s3）或 "
            "filesystem_reference（超大 JSONL 抽样登记，见 Energon 交付设计）。已有仓库忽略此字段。"
        ),
    )

    model_config = ConfigDict(extra="allow")

class UploadCompleteRequest(BaseModel):
    """
    完成上传请求（POST /datasets/{namespace}/{repo}/uploads/{task_id}/complete）。
    提交单个 config 元数据（name/features/splits，splits 中文件需带 s3_path）及各文件状态；
    服务端合并到同分支最新版本 all_configs 后写入 dataset_versions_tb。
    """
    branch: str
    config_name: str  # 当前提交的 config 名称
    split_name: Optional[str] = None  # 若指定，则只合并该 config 下该 split；否则替换整个 config
    config: UploadConfigSingle  # 单个 config 的 name、features、splits（含文件 s3_path）
    file_statuses: List[UploadFileStatus]  # 各文件上传结果，用于更新 file_upload_tasks

    metadata_json: Optional[Dict[str, Any]] = None
    pipeline_s3_path: Optional[str] = None  # 代码快照位置：S3 路径 s3://pipeline_code/{dataset_name}/{version}
    client_version: Optional[str] = None  # 创建该版本时使用的客户端/SDK 版本，写入 version 表

    model_config = ConfigDict(extra="allow")

class UploadCompleteResponse(BaseModel):
    """完成上传响应（与 YAML 一致）"""
    task: UploadTaskResponse
    version_seq: str
    version_id: int

    model_config = ConfigDict(extra="allow")


class S3TemporaryCredentialsRequest(BaseModel):
    """申请访问 datasets 桶的临时凭证：read 按仓库前缀读；write 仅允许当前 branch 下对象键。"""

    purpose: Literal["read", "write"]
    branch: Optional[str] = None  # purpose=write 时必填，与上传任务 branch 一致

    model_config = ConfigDict(extra="forbid")


class S3TemporaryCredentialsResponse(BaseModel):
    """USS 临时凭据（``tk`` 前缀 AK + UUID SK）；USS 无 session token 时为空字符串。"""

    endpoint_url: str
    bucket: str
    region: str
    access_key_id: str
    secret_access_key: str
    session_token: str = ""
    expiration: str

    model_config = ConfigDict(extra="forbid")


class RegisterPreprocessArtifactRequest(BaseModel):
    version_seq: str = Field(description="版本号 version_seq")
    tokenizer_preset: str = Field(description="预处理 tokenizer preset")
    tokenizer_spec: str = Field(description="tokenizer 规格，如 hf:Qwen/Qwen3-0.6B")
    tokenizer_model: Optional[str] = Field(default=None, description="规范化后的 tokenizer model")
    tokenizer_family: Optional[str] = Field(default=None, description="tokenizer family，如 qwen3")
    seq_length: int = Field(ge=1, description="本次 L1 cache 对应的 seq_length")
    config_name: str = Field(default="default", description="subset / config 名")
    split_name: str = Field(default="default", description="split 名")
    artifact_kind: str = Field(default="compass_sft_l1_cache", description="产物类型")
    impl: str = Field(default="compass_run_l1_tokenize", description="产物生成实现标识")
    config_template: Optional[str] = Field(default=None, description="使用的 L1 tokenize config 模板")
    bin_path: str = Field(description="tokenized.bin 的 s3:// 路径")
    idx_path: str = Field(description="tokenized.idx 的 s3:// 路径")
    done_path: str = Field(description="compass_tokenized.done 的 s3:// 路径")
    validation_path: Optional[str] = Field(default=None, description="validation.jsonl 的 s3:// 路径")
    test_path: Optional[str] = Field(default=None, description="test.jsonl 的 s3:// 路径")
    bin_size_bytes: Optional[int] = Field(default=None, description="bin 文件大小")
    idx_size_bytes: Optional[int] = Field(default=None, description="idx 文件大小")
    done_size_bytes: Optional[int] = Field(default=None, description="done 文件大小")
    validation_size_bytes: Optional[int] = Field(default=None, description="validation 文件大小")
    test_size_bytes: Optional[int] = Field(default=None, description="test 文件大小")
    row_count: Optional[int] = Field(default=None, description="原始 JSONL 行数")
    started_at: Optional[str] = Field(default=None, description="任务开始时间，UTC ISO8601")
    finished_at: Optional[str] = Field(default=None, description="任务结束时间，UTC ISO8601")
    elapsed_seconds: Optional[float] = Field(default=None, description="耗时秒数")
    updated_at: Optional[str] = Field(default=None, description="更新时间，UTC ISO8601")

    model_config = ConfigDict(extra="forbid")


class RegisterPreprocessArtifactResponse(BaseModel):
    version_id: int
    cache_key: str

    model_config = ConfigDict(extra="forbid")


class MatchPreprocessArtifactResponse(BaseModel):
    version_id: int
    cache_key: Optional[str] = None
    artifact: Optional[Dict[str, Any]] = None

    model_config = ConfigDict(extra="forbid")


class AisSyncStatusItem(BaseModel):
    """单条 AIS 同步状态，对应 compass_admin_ais_version_commit_mapping 记录"""
    ais_project_id: int
    ais_sync_status: str  # pending/running/success/failed/skipped
    ais_sync_progress: Optional[int] = None
    ais_sync_error_message: Optional[str] = None
    ais_commit_id: Optional[str] = None
    updated_at: Optional[str] = None

    model_config = ConfigDict(extra="allow")


class PushAisReferenceRequest(BaseModel):
    """Compass 无 dataset_repos 时自动建库；每次 push 同步写入 dataset_versions_tb 版本行；AIS 侧无映射时同步 create_dataset，commit 异步；登记为 ais_reference。

    与 Parquet 上传互斥：已有 storage_mode=compass_s3 或 local 的仓库不可使用本接口。
    """

    repo_id: str = Field(
        ...,
        min_length=1,
        description=(
            "数据集路径：'namespace/repo_name'；也可仅传仓库名，此时 namespace 由 Token 绑定的 AIS 项目展示名推导，"
            "Token 无 ais_project_id 时为 'compass'。若 Compass 尚无该仓库则自动创建 dataset_repos（storage_mode=ais_reference）"
        ),
    )
    datasource_path: str = Field(..., min_length=1, description="AIS 侧数据源路径，如 hdfs://...，作为 create_commit 的 datasetDir；服务端据此调 AIS 列表做最长前缀匹配解析 dsid")
    ais_project_id: Optional[int] = Field(
        default=None,
        description="AIS 项目 ID，须已在 compass_ais_project 中配置；省略时使用 Token 关联的 ais_project_id（ds_compass_auth_tab）",
    )
    description: Optional[str] = Field(
        default=None,
        description="AIS dataset 描述；新建 Compass 仓库时亦写入 dataset_repos.repo_description；已有仓库时默认用仓库描述",
    )
    commit_message: Optional[str] = Field(default=None, description="AIS commit 描述")

    model_config = ConfigDict(extra="forbid")


class PushAisReferenceData(BaseModel):
    namespace: str
    repo_name: str
    repo_id: int
    ais_project_id: int
    ais_dataset_id: int
    ais_data_access_id: int = Field(description="本次 create_dataset 使用的 dsid（由服务端按 datasource_path 与 AIS Data Access 列表最长前缀匹配解析）")
    ais_commit_id: Optional[str] = Field(
        default=None,
        description="AIS commit id；push-ais-reference 在请求内 create_commit 返回后落库（不轮询 AIS commit 进度）",
    )
    version_seq: str
    datasource_path: str

    model_config = ConfigDict(extra="forbid")


class PushAisReferenceResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: PushAisReferenceData

    model_config = ConfigDict(extra="forbid")


class SampleFileInfo(BaseModel):
    """HDFS 注册时可选上传的 sample parquet 文件信息（已由客户端上传至 datasets S3 桶）。"""
    s3_path: str = Field(description="已上传到 datasets 桶的 s3:// URI")
    content_hash: str = Field(description="文件 SHA-256 hex")
    size_bytes: int = Field(description="sample 文件大小（字节）")
    num_rows: int = Field(description="sample 包含的行数")
    filename: str = Field(default="sample.parquet", description="文件名")

    model_config = ConfigDict(extra="forbid")


class RegisterHdfsDatasetRequest(BaseModel):
    """注册 HDFS 数据集：创建/更新 repo，写入新版本并将压缩后的 HDFS 快照存入 spec 字段。"""
    namespace: str = Field(description="命名空间")
    repo_name: str = Field(description="仓库名（数据集名）")
    description: Optional[str] = Field(default=None, description="仓库描述")
    spec: Dict[str, Any] = Field(description="压缩后的 HDFS 快照 JSON（含 path/schema/snapshots/dict）")
    sample: Optional[SampleFileInfo] = Field(default=None, description="可选的 sample parquet 文件信息")

    model_config = ConfigDict(extra="forbid")


class RegisterHdfsDatasetData(BaseModel):
    namespace: str
    repo_name: str
    repo_id: int
    version_seq: str

    model_config = ConfigDict(extra="forbid")


class RegisterHdfsDatasetResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: RegisterHdfsDatasetData

    model_config = ConfigDict(extra="forbid")


class SyncHiveReferenceRequest(BaseModel):
    """同步 Hive 表元数据到 Compass Datasets。"""
    namespace: str = Field(default="LLM", description="命名空间")
    repo_name: str = Field(description="仓库名（数据集名）")
    api_name: str = Field(description="Hive 表名，如 llm_algo.dataset_selection_prep_data_table")
    dt: str = Field(description="起始日期 (YYYY-MM-DD)，查询 grass_date >= dt 的分区")
    partition_keys: str = Field(
        default="dataset,grass_date",
        description="分区键列名，逗号分隔，用于拼 config name，如 dataset,grass_date",
    )
    description: Optional[str] = Field(default=None, description="数据集描述")

    model_config = ConfigDict(extra="forbid")


class SyncHiveReferenceData(BaseModel):
    namespace: str
    repo_name: str
    repo_id: int
    version_seq: str
    num_configs: int
    num_new_configs: int
    total_rows: int
    total_tokens: int

    model_config = ConfigDict(extra="forbid")


class SyncHiveReferenceResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: SyncHiveReferenceData

    model_config = ConfigDict(extra="forbid")
