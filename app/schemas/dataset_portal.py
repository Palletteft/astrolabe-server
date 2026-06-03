from typing import Any, Dict, List, Optional, Union
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

class BaseResponse(BaseModel):
    code: int = Field(description="业务状态码，0 表示成功", examples=[0])
    message: str = Field(description="状态描述信息", examples=["success"])

class VersionSeqItem(BaseModel):
    version_seq: str = Field(description="版本号")
    created_by: Optional[str] = Field(default=None, description="提交人，来自 version 表 created_by")
    created_at: Optional[datetime] = Field(default=None, description="提交时间，来自 version 表 created_at")
    client_version: Optional[str] = Field(default=None, description="创建该版本时使用的客户端/SDK 版本，来自 version 表 client_version")

class DatasetRepo(BaseModel):
    id: int = Field(description="数据集 ID")
    namespace: str = Field(description="数据集命名空间")
    repo_name: str = Field(description="仓库名（数据集名）")
    description: Optional[str] = Field(default=None, description="数据集描述")
    private: bool = Field(default=False, description="是否为私有仓库")
    created_by: Optional[str] = Field(default=None, description="创建者ID")
    created_at: datetime = Field(description="创建时间")
    updated_at: Optional[datetime] = Field(
        default=None,
        description="更新时间；列表接口为最新数据版本的 updated_at（空则用 created_at），无版本时为仓库表 updated_at",
    )
    repo_source: Optional[str] = Field(
        default=None,
        description="数据来源：compass=自有，huggingface=HF",
    )
    storage_mode: Optional[str] = Field(
        default=None,
        description="dataset_repos.storage_mode 原样；常见值 compass_s3、ais_reference；未设置时为 null",
    )
    schema_format: Optional[str] = Field(default=None, description="数据集 schema 格式：openai/claude/gemini/llamafactory_sharegpt 等")
    scene: Optional[str] = Field(default=None, description="数据集场景标签，多个用半角逗号分隔")
    version_seqs: List[VersionSeqItem] = Field(default_factory=list, description="所有版本列表，含 version_seq、created_by、created_at、client_version")
    is_benchmark: bool = Field(default=False, alias="isBenchmark", description="是否为 benchmark 数据集：最新版本 metadata.benchmark 存在且非空字符串、非空数组")
    task_categories: Optional[List[str]] = Field(default=None, description="最新版本 metadata.task_categories，供前端筛选")
    language: Optional[List[str]] = Field(default=None, description="最新版本 metadata.language，供前端筛选")
    size_categories: Optional[List[str]] = Field(default=None, description="最新版本 metadata.size_categories，供前端筛选")
    modalities: Optional[List[str]] = Field(default=None, description="最新版本 metadata.modalities，供前端筛选")
    num_rows: Optional[int] = Field(default=None, description="最新版本的总行数（冗余自 metadata.num_rows）")
    size_bytes: Optional[int] = Field(default=None, description="最新版本的总数据大小（字节）")
    download_count: int = Field(default=0, description="累计下载次数（read 临时 S3 凭证成功次数）")
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

class DatasetListData(BaseModel):
    total: int = Field(description="数据集总数")
    page: int = Field(description="当前页码")
    page_size: int = Field(description="每页数量")
    items: List[DatasetRepo] = Field(description="数据集列表")

class DatasetListResponse(BaseResponse):
    data: DatasetListData


class DatasetAuthorsResponse(BaseResponse):
    data: List[str] = Field(description="去重后的 latest_version_author 列表")


class DatasetVersionsResponse(BaseResponse):
    data: List[VersionSeqItem]

class FeatureDefinition(BaseModel):
    """列 / 字段 schema；支持 HuggingFace 式嵌套 Struct（含隐式 struct：无 _type 的 dict）。"""

    dtype: Optional[str] = Field(default=None, description="数据类型，如 string、int32、float64")
    feature_type: str = Field(alias="_type", description="Feature 类型标识")
    names: Optional[Union[List[str], Dict[str, str]]] = Field(default=None, description="ClassLabel 类型的标签名称列表或字典")
    fields: Optional[Dict[str, "FeatureDefinition"]] = Field(
        default=None,
        description="嵌套子字段（Struct）；叶子节点为 null",
    )
    model_config = ConfigDict(populate_by_name=True, extra="allow")


def coerce_feature_definition(value: Any) -> FeatureDefinition:
    """将 all_configs 中的单条 feature 元数据转为 FeatureDefinition（兼容嵌套与隐式 struct）。"""
    if not isinstance(value, dict):
        return FeatureDefinition(_type="Value", dtype=str(value))

    if "_type" not in value:
        return FeatureDefinition(
            _type="Struct",
            fields={k: coerce_feature_definition(v) for k, v in value.items()},
        )

    if value.get("_type") == "Struct" and isinstance(value.get("fields"), dict):
        return FeatureDefinition(
            _type="Struct",
            dtype=value.get("dtype"),
            names=value.get("names"),
            fields={
                k: coerce_feature_definition(v) for k, v in value["fields"].items()
            },
        )

    try:
        return FeatureDefinition.model_validate(value)
    except ValidationError:
        inner = {k: coerce_feature_definition(v) for k, v in value.items() if k != "_type"}
        return FeatureDefinition(_type="Struct", fields=inner)


FeatureDefinition.model_rebuild()


def coerce_features_map(features: Any) -> Dict[str, FeatureDefinition]:
    """将 config.features 整图转为 Dict[str, FeatureDefinition]。"""
    if not isinstance(features, dict):
        return {}
    return {str(k): coerce_feature_definition(v) for k, v in features.items()}


class SplitInfo(BaseModel):
    name: str = Field(description="分片名称")
    num_bytes: Optional[int] = Field(default=None, description="分片大小（字节）")
    num_rows: Optional[int] = Field(default=None, description="分片样本数（行数）")

class DatasetConfig(BaseModel):
    name: str = Field(description="配置名称")
    features: Dict[str, Any] = Field(description="特征Schema")
    splits: List[SplitInfo] = Field(description="数据切分列表")
    # 与 upload complete 写入 all_configs 的扩展字段对齐（原库 JSON 已持久化，详情 API 需原样透出）
    num_rows: Optional[int] = Field(
        default=None,
        description="该 config 下各 split 行数之和（服务端汇总写入）",
    )
    storage_format: Optional[str] = Field(
        default=None,
        description="存储格式，如 parquet / jsonl",
    )
    record_profile: Optional[str] = Field(
        default=None,
        description="记录轮廓，如 multimodal / text",
    )
    delivery_meta: Optional[Dict[str, Any]] = Field(
        default=None,
        description="交付元数据（jsonl_path、dataset_name、task_type 等）",
    )
    data_verify_report: Optional[Dict[str, Any]] = Field(
        default=None,
        description="校验报告（来自 dataset_versions_tb.data_verify_report[config.name]，与 all_configs 解耦）",
    )
    verify_key: Optional[str] = Field(
        default=None,
        description="校验键（与 stats.csv 行对齐）",
    )
    delivery_blend_index: Optional[int] = Field(
        default=None,
        description="Energon metadataset YAML 中 blend 序号",
    )
    hive_stats: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Hive sync 写入的聚合统计指标",
    )

class DatasetStats(BaseModel):
    num_configs: int = Field(description="子数据集（config）总数")
    total_rows: int = Field(description="所有 config 的总行数")
    total_dataset_size: int = Field(description="总数据集大小（bytes）")


class DatasetDownloaderInfo(BaseModel):
    """按用户聚合的下载统计（基于 read 临时凭证成功次数）"""

    downloader: str = Field(description="下载者标识，通常为 Token 对应邮箱")
    download_count: int = Field(description="该用户触发 read 凭证的次数")
    last_download_at: datetime = Field(description="该用户最近一次下载时间")

class AisSyncUrlItem(BaseModel):
    """版本在 AIS 上的 commit 详情页链接（按 project 维度）；storage_mode=ais_reference 时登记 commit 后即可展示"""
    ais_project_id: int = Field(description="AIS 项目 ID")
    url: str = Field(description="AIS commit 详情页 URL")
    ais_commit_id: Optional[str] = Field(
        default=None,
        description="AIS 侧 commit id（与 URL 中 commitId 一致）",
    )


class AisDatasetUrlItem(BaseModel):
    """仓库在 AIS 上的数据集入口链接（按 project + did）；与 compass_admin_ais_repo_mapping 一致"""
    ais_project_id: int = Field(description="AIS 项目 ID")
    ais_dataset_id: int = Field(description="AIS 侧 dataset ID (did)")
    url: str = Field(description="AIS 数据集详情页 URL")
    datasource_path: Optional[str] = Field(
        default=None,
        description="AIS 数据集数据源路径（如 hdfs://…），来自 compass_admin_ais_repo_mapping.datasource_path",
    )


class DatasetDetail(BaseModel):
    id: int = Field(description="数据集 ID（repo_id）")
    version_id: Optional[int] = Field(default=None, description="当前版本 ID（dataset_version_tb.id）")
    namespace: str = Field(description="数据集命名空间")
    repo_name: str = Field(description="仓库名（数据集名）")
    description: Optional[str] = Field(default=None, description="数据集描述")
    private: bool = Field(default=False, description="是否为私有仓库")
    created_by: Optional[str] = Field(default=None, description="创建者ID")
    created_at: datetime = Field(description="创建时间")
    updated_at: Optional[datetime] = Field(default=None, description="更新时间")
    repo_source: Optional[str] = Field(
        default=None,
        description="数据来源：compass / huggingface",
    )
    storage_mode: Optional[str] = Field(
        default=None,
        description="dataset_repos.storage_mode 原样；常见值 compass_s3、ais_reference；未设置时为 null",
    )
    configs: List[DatasetConfig] = Field(description="子数据集（config/subset）列表")
    stats: Optional[DatasetStats] = Field(default=None, description="数据集汇总统计信息")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="数据资产管理平台 portal 上的数据集额外信息")
    version: Optional[str] = Field(default=None, description="当前版本号")
    pipeline_s3_path: Optional[str] = Field(default=None, description="代码快照位置：S3 路径 s3://pipeline_code/{dataset_name}/{version}")
    schema_format: Optional[str] = Field(default=None, description="数据集 schema 格式：openai/claude/gemini/llamafactory_sharegpt 等")
    scene: Optional[str] = Field(default=None, description="数据集场景标签，多个用半角逗号分隔")
    """各 project 下该版本的 AIS commit 详情页 URL。compass_s3 仓库需同步 success；ais_reference 有有效 commit id 即展示"""
    ais_sync_urls: List[AisSyncUrlItem] = Field(
        default_factory=list,
        description="AIS commit 详情页 URL 列表（按 project）",
    )
    ais_dataset_urls: List[AisDatasetUrlItem] = Field(
        default_factory=list,
        description="AIS 数据集详情页 URL（按 project，来自 repo 级 did 映射）",
    )
    download_count: int = Field(default=0, description="累计下载次数（read 临时 S3 凭证成功次数）")
    download_users: List[DatasetDownloaderInfo] = Field(
        default_factory=list,
        description="曾下载过该数据集的用户（按最近活动时间降序，聚合次数）",
    )
    spec: Optional[Dict[str, Any]] = Field(
        default=None,
        description="HDFS 数据集规格信息，含 path、source、snapshots（压缩字符串）、dict（解码字典），前端负责解压展示",
    )
    preprocess_artifacts: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "bin/idx 等预处理任务写回的元数据，"
            "键为 ``{tokenizer_preset}:seq{seq_length}:{config_name}:{split_name}``，"
            "值含 status、tokenizer_spec、bin_path、idx_path、done_path 等；"
            "validation/test 占位文件路径若存在也会附带"
        ),
    )
    model_config = ConfigDict(from_attributes=True)


class PreprocessTokenizerPresetItem(BaseModel):
    id: str = Field(description="前端提交时使用的预设 ID，如 qwen3")
    label: str = Field(description="展示名称")
    tokenizer_spec: str = Field(description="服务端解析用，如 hf:Qwen/Qwen3-8B")
    description: str = Field(default="", description="说明文案")
    default_seq_length: Optional[int] = Field(
        default=None,
        description="前端默认展示的 seq_length；为空时表示沿用配置模板中的值",
    )


class PreprocessTokenizerPresetsData(BaseModel):
    presets: List[PreprocessTokenizerPresetItem] = Field(default_factory=list)


class PreprocessTokenizerPresetsResponse(BaseResponse):
    data: PreprocessTokenizerPresetsData


class TriggerPreprocessBinRequest(BaseModel):
    namespace: str = Field(min_length=1, description="数据集命名空间")
    name: str = Field(min_length=1, description="数据集仓库名")
    version_seq: str = Field(min_length=1, description="版本号 version_seq")
    tokenizer_preset: str = Field(min_length=1, description="预设 ID，见 GET /preprocess-tokenizers")
    config_name: str = Field(default="default", description="subset / config 名")
    splits: Optional[List[str]] = Field(
        default=None,
        description="要处理的 split 名列表；省略则该 config 下全部 split",
    )
    seq_length: Optional[int] = Field(
        default=None,
        ge=1,
        description="可选。若提供则覆盖 tokenizer config 模板中的 dataset.seq_length",
    )
    force: bool = Field(
        default=False,
        description="为 True 时强制重跑：即使已有 ready 的 bin/idx 也会重新入队并覆盖同一路径产物",
    )


class TriggerPreprocessBinResult(BaseModel):
    task_name: str
    version_id: int
    splits_scheduled: List[str]


class TriggerPreprocessBinResponse(BaseResponse):
    data: TriggerPreprocessBinResult


class DeletePreprocessBinArtifactRequest(BaseModel):
    namespace: str = Field(min_length=1, description="数据集命名空间")
    name: str = Field(min_length=1, description="数据集仓库名")
    version_seq: str = Field(min_length=1, description="版本号 version_seq")
    cache_key: str = Field(
        min_length=1,
        description="preprocess_artifacts 中的 artifact key，如 qwen3:seq32768:openai:train",
    )


class DeletePreprocessBinArtifactResult(BaseModel):
    version_id: int
    cache_key: str
    status: str
    previous_status: Optional[str] = None
    deleted_at: str
    already_deleted: bool = False


class DeletePreprocessBinArtifactResponse(BaseResponse):
    data: DeletePreprocessBinArtifactResult


class DatasetDetailResponse(BaseResponse):
    data: DatasetDetail

class LineageNode(BaseModel):
    id: str = Field(description="图节点ID")
    node_type: str = Field(description="节点类型：target/internal/external")
    label: str = Field(description="节点显示名称")
    namespace: Optional[str] = Field(default=None, description="命名空间（internal/target 节点）")
    repo_name: Optional[str] = Field(default=None, description="仓库名（internal/target 节点）")
    version: Optional[str] = Field(default=None, description="版本号（internal/target 节点）")
    client_ip: Optional[str] = Field(
        default=None,
        description="该 Compass 版本上传完成时记录的客户端地址（与 metadata.client_ip 一致，供前端直接展示）",
    )
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="附加信息")

class LineageEdge(BaseModel):
    source: str = Field(description="起点节点ID（父节点）")
    target: str = Field(description="终点节点ID（子节点）")
    relation: str = Field(default="parent", description="关系类型")

class LineageStats(BaseModel):
    node_count: int = Field(description="节点数量")
    edge_count: int = Field(description="边数量")
    max_depth: int = Field(description="实际遍历深度")

class DatasetLineageData(BaseModel):
    target_node_id: str = Field(description="目标数据集版本节点ID")
    nodes: List[LineageNode] = Field(description="节点列表")
    edges: List[LineageEdge] = Field(description="边列表")
    stats: LineageStats = Field(description="图统计")

class DatasetLineageResponse(BaseResponse):
    data: DatasetLineageData

class PipelineTreeNode(BaseModel):
    name: str = Field(description="节点名称（文件/目录名）")
    type: str = Field(description="节点类型：file/folder")
    path: Optional[str] = Field(default=None, description="相对路径")
    children: Optional[List["PipelineTreeNode"]] = Field(default=None, description="子节点（目录）")
    children_loaded: Optional[bool] = Field(default=None, description="目录子节点是否已加载")

class PipelineTreeData(BaseModel):
    pipeline_s3_path: str = Field(description="S3 路径，如 s3://pipeline_code/ns/repo/v0001")
    path: Optional[str] = Field(default=None, description="当前目录相对路径")
    tree: List[PipelineTreeNode] = Field(description="文件树")

class PipelineTreeResponse(BaseResponse):
    data: PipelineTreeData

class PipelineFileData(BaseModel):
    pipeline_s3_path: str = Field(description="S3 路径")
    file_path: str = Field(description="文件相对路径")
    content: str = Field(description="文件内容")

class PipelineFileResponse(BaseResponse):
    data: PipelineFileData

class FolderPreviewTreeData(BaseModel):
    namespace: str = Field(description="数据集命名空间")
    name: str = Field(description="数据集名称")
    config: str = Field(description="配置名")
    split: str = Field(description="split 名")
    tree: List[PipelineTreeNode] = Field(description="目录树")


class FolderPreviewTreeResponse(BaseResponse):
    data: FolderPreviewTreeData


class FolderPreviewFileData(BaseModel):
    namespace: str = Field(description="数据集命名空间")
    name: str = Field(description="数据集名称")
    config: str = Field(description="配置名")
    split: str = Field(description="split 名")
    file_path: str = Field(description="文件相对路径")
    content: str = Field(description="文件内容")


class FolderPreviewFileResponse(BaseResponse):
    data: FolderPreviewFileData

class DatasetRowsData(BaseModel):
    config: str = Field(description="子数据集名称")
    split: str = Field(description="数据分片名称")
    offset: int = Field(description="起始偏移量")
    limit: int = Field(description="返回行数限制")
    total_rows: int = Field(description="该 split 的总行数")
    features: Dict[str, FeatureDefinition] = Field(description="列定义（features schema），方便前端渲染表头")
    rows: List[Dict[str, Any]] = Field(description="实际数据行")
    role_limited: bool = Field(default=False, description="算法角色且当前为评测集时，仅可查看前 10 行（无分页）")

class DatasetRowsResponse(BaseResponse):
    data: DatasetRowsData


class UpdateDatasetRepoRequest(BaseModel):
    description: str = Field(max_length=2000, description="仓库描述")


class UpdateDatasetRepoResponse(BaseResponse):
    data: Optional[Dict[str, Any]] = Field(default=None, description="更新后的部分字段")


class DatasetsRoleData(BaseModel):
    """数据集权限角色：full=完整权限，algorithm=算法（对 benchmark:compass 类评测集：预览≤10行、禁止下载）"""
    role: str = Field(description="full 或 algorithm")


class DatasetsRoleResponse(BaseResponse):
    """GET /api/datasets/web/datasets-role 响应"""
    data: DatasetsRoleData


# ---------------------------------------------------------------------------
# SFT Dataset Statistics
# ---------------------------------------------------------------------------

class SftTokenStats(BaseModel):
    total_input_tokens: int = Field(description="Input token 总数")
    total_output_tokens: int = Field(description="Output token 总数")
    avg_input_tokens: float = Field(description="每样本平均 input token 数")
    avg_output_tokens: float = Field(description="每样本平均 output token 数")
    percentiles_input: Dict[str, int] = Field(description="Input token 分位数，如 p50/p90/p95/p99")
    percentiles_output: Dict[str, int] = Field(description="Output token 分位数")


class TurnDistribution(BaseModel):
    histogram: Dict[str, int] = Field(description="轮次分桶，如 {'1': 500, '2-5': 1200, '6-10': 300, '10+': 50}")
    mean: int = Field(description="平均轮次")
    median: int = Field(description="中位数轮次")
    p95: int = Field(description="P95 轮次")
    max_turns: int = Field(description="最大轮次")


class LengthDistributionBucket(BaseModel):
    range_label: str = Field(description="分桶标签，如 0-100, 100-500")
    count: int = Field(description="落入该桶的样本数")


class TextLengthDistribution(BaseModel):
    input_char_buckets: List[LengthDistributionBucket] = Field(description="Input 字符长度分布")
    output_char_buckets: List[LengthDistributionBucket] = Field(description="Output 字符长度分布")
    input_token_buckets: List[LengthDistributionBucket] = Field(description="Input token 长度分布")
    output_token_buckets: List[LengthDistributionBucket] = Field(description="Output token 长度分布")


class SftStatsData(BaseModel):
    namespace: str = Field(description="数据集命名空间")
    name: str = Field(description="数据集名称")
    config: str = Field(description="Config 名称")
    split: str = Field(description="Split 名称")
    version_seq: Optional[str] = Field(default=None, description="版本号")
    schema_format: Optional[str] = Field(default=None, description="检测到的 schema 格式")
    tokenizer: str = Field(description="使用的 tokenizer，如 tiktoken:cl100k_base")
    total_samples: int = Field(description="统计样本总数")
    token_stats: SftTokenStats = Field(description="Token 统计")
    turn_distribution: TurnDistribution = Field(description="对话轮次分布")
    length_distribution: TextLengthDistribution = Field(description="文本长度分布")


class SftStatsResponse(BaseResponse):
    data: Optional[SftStatsData] = None


# ---------------------------------------------------------------------------
# SFT Dashboard (aggregated view)
# ---------------------------------------------------------------------------

class SftDashboardItem(BaseModel):
    namespace: str = Field(description="数据集命名空间")
    name: str = Field(description="数据集名称")
    config: str = Field(description="Config 名称")
    split: str = Field(description="Split 名称")
    total_samples: int = Field(description="统计样本总数")
    total_input_tokens: int = Field(description="Input token 总数")
    total_output_tokens: int = Field(description="Output token 总数")
    avg_input_tokens: float = Field(description="每样本平均 input token 数")
    avg_output_tokens: float = Field(description="每样本平均 output token 数")
    schema_format: Optional[str] = Field(default=None, description="检测到的 schema 格式")
    modalities: List[str] = Field(default_factory=list, description="数据集模态（text/image/audio/video 等，来自 metadata.modalities）")
    created_by: Optional[str] = Field(default=None, description="版本创建者")
    version_date: datetime = Field(description="版本创建时间")
    turn_histogram: Dict[str, int] = Field(default_factory=dict, description="该条目的轮次分布直方图")
    input_token_buckets: List[LengthDistributionBucket] = Field(default_factory=list, description="Input token 长度分布")
    output_token_buckets: List[LengthDistributionBucket] = Field(default_factory=list, description="Output token 长度分布")
    input_char_buckets: List[LengthDistributionBucket] = Field(default_factory=list, description="Input 字符长度分布")
    output_char_buckets: List[LengthDistributionBucket] = Field(default_factory=list, description="Output 字符长度分布")
    input_lang_distribution: Dict[str, int] = Field(default_factory=dict, description="Input 语种分布 lang_code→count")
    output_lang_distribution: Dict[str, int] = Field(default_factory=dict, description="Output 语种分布 lang_code→count")
    lang_input_samples: int = Field(default=0, description="语种检测 input 有效样本数")
    lang_output_samples: int = Field(default=0, description="语种检测 output 有效样本数")
    lang_input_skipped_short: int = Field(default=0, description="Input 跳过（文本过短）")
    lang_input_skipped_low_conf: int = Field(default=0, description="Input 跳过（置信度低）")
    lang_output_skipped_short: int = Field(default=0, description="Output 跳过（文本过短）")
    lang_output_skipped_low_conf: int = Field(default=0, description="Output 跳过（置信度低）")


class LanguageDashboardSide(BaseModel):
    sample_count: int = Field(default=0, description="有效样本数")
    skipped_short: int = Field(default=0, description="跳过（文本过短）")
    skipped_low_confidence: int = Field(default=0, description="跳过（置信度低）")
    distribution: Dict[str, int] = Field(default_factory=dict, description="语种 → 样本数")


class LanguageDashboardDistribution(BaseModel):
    input: LanguageDashboardSide = Field(default_factory=LanguageDashboardSide)
    output: LanguageDashboardSide = Field(default_factory=LanguageDashboardSide)


class SftDashboardData(BaseModel):
    total_datasets: int = Field(description="SFT 数据集总数")
    total_samples: int = Field(description="全部样本总数")
    total_input_tokens: int = Field(description="全部 Input token 总数")
    total_output_tokens: int = Field(description="全部 Output token 总数")
    turn_distribution: TurnDistribution = Field(description="全局对话轮次分布")
    length_distribution: TextLengthDistribution = Field(description="全局文本长度分布")
    language_distribution: Optional[LanguageDashboardDistribution] = Field(default=None, description="全局语种分布")
    items: List[SftDashboardItem] = Field(description="各数据集 config/split 明细")


class SftDashboardResponse(BaseResponse):
    data: SftDashboardData


class SftBackfillResponse(BaseResponse):
    data: Dict[str, Any] = Field(description="回填状态")


# ---------------------------------------------------------------------------
# Overview Dashboard — dataset repos aggregate
# ---------------------------------------------------------------------------


class DatasetOverviewLabelCount(BaseModel):
    label: str = Field(description="分组键展示名，如 repo_source、storage_mode")
    count: int = Field(description="该分组下的仓库数量")


class DatasetOverviewRepoCreatedByStat(BaseModel):
    creator: str = Field(
        description="创建者标识：与 repo / version 两表 created_by 归一后一致（空为 (unknown)）"
    )
    repo_count: int = Field(description="dataset_repos 中该 created_by 的仓库数")
    version_count: int = Field(description="dataset_versions_tb 中该 created_by 的版本行数")


class DatasetOverviewDailyIncrement(BaseModel):
    """按日（UTC）增量：仓库、版本、当日新建版本上的样本行、SFT 文本 token、分模态样本行与图片 token 估计。"""

    date: str = Field(description="日期 YYYY-MM-DD（与 MySQL DATE(created_at) 一致）")
    new_repos: int = Field(description="当日新创建的 dataset_repos 行数")
    new_versions: int = Field(description="当日新创建的 dataset_versions_tb 行数")
    new_sample_rows: int = Field(
        default=0,
        description="当日新建版本 metadata.num_rows 之和（无或无效计 0）",
    )
    new_text_tokens: int = Field(
        default=0,
        description="当日新建版本 sft_stats_report 中 input+output token 之和",
    )
    new_image_sample_rows: int = Field(
        default=0,
        description="当日新建且 metadata.modalities 含 image 的版本上 metadata.num_rows 之和",
    )
    new_av_sample_rows: int = Field(
        default=0,
        description="当日新建且 modalities 含 audio 或 video 的版本上 metadata.num_rows 之和",
    )
    new_image_tokens: int = Field(
        default=0,
        description=(
            "当日新建且 modalities 含 image 的版本上 encode_metrics 按 config 累加："
            "优先 sum_image_token_positions（mask 视觉位数之和，与 avg_image_tokens×total_samples 等价）；"
            "否则 sum_image_tokens（Σ w×h/1024）；再否则 avg_image_tokens×total_samples"
        ),
    )


class DatasetOverviewStatsData(BaseModel):
    total_repos: int = Field(description="仓库（数据集）总数")
    total_versions: int = Field(description="版本总行数")
    active_repos_7d: int = Field(
        default=0,
        description="近 7 天内仓库表或任一版本有更新/创建活动的去重仓库数",
    )
    repo_source_distribution: List[DatasetOverviewLabelCount] = Field(
        default_factory=list,
        description="按 dataset_repos.repo_source 分布",
    )
    storage_mode_distribution: List[DatasetOverviewLabelCount] = Field(
        default_factory=list,
        description="按 dataset_repos.storage_mode 分布",
    )
    ais_project_sync_distribution: List[DatasetOverviewLabelCount] = Field(
        default_factory=list,
        description=(
            "AIS 同步分布：无映射为 Not synced；各 ais_project_id 为 DISTINCT repo_id 数（"
            "compass_ais_project.project_display_name）；多 project 映射的 repo 在多个 project 各计一次"
        ),
    )
    repo_created_by_stats: List[DatasetOverviewRepoCreatedByStat] = Field(
        default_factory=list,
        description="按 created_by 合并：每人创建的 repo 数与 version 数",
    )
    repos_linked_to_experiments: int = Field(
        default=0,
        description="至少出现在一个 compass_experiment_runs.dataset_list（JSON 内 repo_id）中的仓库数",
    )
    repos_linked_to_experiments_pct: float = Field(
        default=0.0,
        description="上述仓库数占 total_repos 的百分比（0–100，一位小数）",
    )
    cold_repos_no_run_idle: int = Field(
        default=0,
        description=(
            "冷数据仓库数：从未被任一 Run 的 dataset_list 引用，"
            "且仓库/版本最后活动时间早于 experiment_cold_stale_days 天前"
        ),
    )
    cold_repos_no_run_idle_pct: float = Field(
        default=0.0,
        description="冷数据仓库数占 total_repos 的百分比（0–100，一位小数）",
    )
    experiment_cold_stale_days: int = Field(
        default=90,
        description="冷数据判定所用的「无更新」天数阈值，与后端 COLD_INACTIVE_DAYS 一致",
    )
    modality_distribution: List[DatasetOverviewLabelCount] = Field(
        default_factory=list,
        description="按仓库最新冗余字段 cached_modalities 拆分后的模态标签统计（一仓多模态则各标签各计 1）",
    )
    total_sample_rows: int = Field(
        default=0,
        description="全平台各仓库最新版本 SUM(cached_num_rows)，即样本行数汇总（无则不计入）",
    )
    total_text_tokens: int = Field(
        default=0,
        description="各仓库最新版本中 sft_stats_report 汇总的 input+output token（无回填则为 0）",
    )
    total_image_sample_rows: int = Field(
        default=0,
        description="模态含 image 的仓库之 cached_num_rows 合计（多图/多帧按行口径，非独立张数探测）",
    )
    total_av_sample_rows: int = Field(
        default=0,
        description="模态含 audio 或 video 的仓库之 cached_num_rows 合计（样本行维度）",
    )
    total_image_tokens: int = Field(
        default=0,
        description=(
            "各仓库最新版本中 modalities 含 image 时 encode_metrics 按 config 累加："
            "优先 sum_image_token_positions（或等价地 avg_image_tokens×total_samples）；"
            "否则 sum_image_tokens；再否则 avg_image_tokens×total_samples"
        ),
    )
    creation_increment_trend: List[DatasetOverviewDailyIncrement] = Field(
        default_factory=list,
        description="每日增量：仓库/版本/样本行/SFT token/分模态样本行/图片 token 估计（区间同请求参数，与 SFT 概览时间维度对齐）",
    )
    creation_trend_date_from: Optional[str] = Field(
        default=None,
        description="本次趋势统计起始日 YYYY-MM-DD（含）；creation_trend_all 时为 null",
    )
    creation_trend_date_to: Optional[str] = Field(
        default=None,
        description="本次趋势统计结束日 YYYY-MM-DD（含）",
    )
    creation_trend_all: bool = Field(
        default=False,
        description="是否为「自最早记录至 creation_trend_date_to」的全时段趋势（同 SFT All Time）",
    )


class DatasetOverviewStatsResponse(BaseResponse):
    data: Optional[DatasetOverviewStatsData] = None


class DatasetVersionCreatorStat(BaseModel):
    """dataset_versions_tb 按 created_by 聚合统计"""
    creator: str
    repo_count: int = 0
    version_count: int = 0
    split_count: int = 0
    total_rows: int = 0
    total_size_bytes: int = 0


class DatasetVersionCreatorStatsResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: List[DatasetVersionCreatorStat] = []


class DatasetDailyTrendPoint(BaseModel):
    """按日聚合的 dataset repo / version / 样本行新增数量"""
    date: str
    new_repos: int = 0
    new_versions: int = 0
    new_sample_rows: int = 0


class DatasetDailyTrendResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: List[DatasetDailyTrendPoint] = []


class DatasetSceneStat(BaseModel):
    scene: str
    count: int


class DatasetSceneDistributionResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: List[DatasetSceneStat] = []


class DatasetSchemaFormatStat(BaseModel):
    schema_format: str
    count: int


class DatasetSchemaFormatDistributionResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: List[DatasetSchemaFormatStat] = []


class DatasetModalityStat(BaseModel):
    modality: str
    count: int


class DatasetModalityDistributionResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: List[DatasetModalityStat] = []
