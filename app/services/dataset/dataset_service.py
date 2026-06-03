from typing import Dict, List, Optional, Tuple, Any
from sqlalchemy.ext.asyncio import AsyncSession
from app.repositories.dataset_repo_repository import DatasetRepoRepository
from app.repositories.dataset_version_tb_repository import DatasetVersionTbRepository
from app.services.dataset.benchmark import (
    is_algorithm_role_restricted_benchmark,
    is_benchmark_metadata,
)
from app.utils.json_utils import get_configs_list_from_all_configs, parse_json_field

class DatasetService:
    def __init__(self, session: AsyncSession):
        self.session = session

    @staticmethod
    def parse_path(path: str) -> Tuple[str, str]:
        """解析 path 参数，返回 (namespace, repo)，格式错误时抛出 ValueError"""
        parts = path.split("/", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError("Invalid path format, expected 'namespace/repo'")
        return parts[0], parts[1]

    async def is_benchmark_dataset(
        self,
        namespace: str,
        repo_name: str,
        revision: Optional[str] = None,
    ) -> bool:
        """当前解析到的版本 metadata 是否为评测集（与门户 is_benchmark 一致）。"""
        repo_repository = DatasetRepoRepository(self.session)
        version_repository = DatasetVersionTbRepository(self.session)
        repo = await repo_repository.get_by_namespace_repo_name(namespace, repo_name)
        if repo is None:
            return False
        version = await self._get_version_by_revision(
            version_repository, repo.id, revision
        )
        if version is None:
            return False
        metadata = parse_json_field(version.metadata_json) or {}
        if not isinstance(metadata, dict):
            metadata = {}
        return is_benchmark_metadata(metadata)

    async def is_algorithm_restricted_benchmark_dataset(
        self,
        namespace: str,
        repo_name: str,
        revision: Optional[str] = None,
    ) -> bool:
        """算法角色是否应限制预览/下载（benchmark:compass 类标记）。"""
        repo_repository = DatasetRepoRepository(self.session)
        version_repository = DatasetVersionTbRepository(self.session)
        repo = await repo_repository.get_by_namespace_repo_name(namespace, repo_name)
        if repo is None:
            return False
        version = await self._get_version_by_revision(
            version_repository, repo.id, revision
        )
        if version is None:
            return False
        metadata = parse_json_field(version.metadata_json) or {}
        if not isinstance(metadata, dict):
            metadata = {}
        return is_algorithm_role_restricted_benchmark(metadata)

    async def get_dataset_config_info(
        self,
        namespace: str,
        repo_name: str,
        config_name: str,
        revision: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """获取数据集配置信息"""
        repo_repository = DatasetRepoRepository(self.session)
        version_repository = DatasetVersionTbRepository(self.session)

        # 获取仓库
        repo = await repo_repository.get_by_namespace_repo_name(namespace, repo_name)
        if repo is None:
            return None

        # 获取版本
        version = await self._get_version_by_revision(
            version_repository, repo.id, revision
        )
        if version is None:
            return None

        # 从 all_configs 中查找指定的 config（兼容 list 与 object 格式）
        all_configs = get_configs_list_from_all_configs(parse_json_field(version.all_configs))
        config_data = None
        for config in all_configs:
            if isinstance(config, dict) and config.get("name") == config_name:
                config_data = config
                break

        if config_data is None:
            return None

        splits = config_data.get("splits", [])
        converted_splits = []
        for split in splits:
            if isinstance(split, dict):
                split_copy = dict(split)
                files = split_copy.pop("files", [])
                num_bytes = sum(f.get("size_bytes", 0) for f in files if isinstance(f, dict))
                data_files = [
                    {
                        "filename": f.get("filename", ""),
                        "s3_path": f.get("s3_path", ""),
                        "content_hash": f.get("content_hash", ""),
                        "size_bytes": f.get("size_bytes", 0),
                        "type": f.get("type"),
                    }
                    for f in files
                    if isinstance(f, dict)
                ]
                converted_split = {
                    "name": split_copy.get("name", ""),
                    "num_bytes": num_bytes,
                    "num_examples": split_copy.get("num_rows") or split_copy.get("num_examples", 0),
                    "data_files": data_files,
                }
                for key in ["shard_lengths", "original_shard_lengths"]:
                    if key in split_copy:
                        converted_split[key] = split_copy[key]
                converted_splits.append(converted_split)
            else:
                converted_splits.append(split)

        metadata = parse_json_field(version.metadata_json) or {}
        if not isinstance(metadata, dict):
            metadata = {}

        parent_versions = parse_json_field(version.parent_versions) or {}
        if not isinstance(parent_versions, dict):
            parent_versions = {}

        schema_format = getattr(version, "schema_format", None)

        result = {
            "description": config_data.get("description", ""),
            "features": config_data.get("features", {}),
            "splits": converted_splits,
            "metadata": metadata,
            "version_seq": version.version_seq,
            "parent_versions": parent_versions,
            "schema_format": schema_format,
        }

        # Energon / compass_push 写入 config 的扩展字段：供 SDK 加载后与 mug-megatron-energon 等对齐（dataset_name、task_type 等）
        for extra_key in (
            "delivery_meta",
            "record_profile",
            "storage_format",
            "verify_key",
            "delivery_blend_index",
        ):
            if extra_key in config_data and config_data[extra_key] is not None:
                result[extra_key] = config_data[extra_key]

        return result

    async def get_dataset_config_names(
        self,
        namespace: str,
        repo_name: str,
        revision: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """获取数据集配置名称列表"""
        repo_repository = DatasetRepoRepository(self.session)
        version_repository = DatasetVersionTbRepository(self.session)

        # 获取仓库
        repo = await repo_repository.get_by_namespace_repo_name(namespace, repo_name)
        if repo is None:
            return None

        # 获取版本
        version = await self._get_version_by_revision(
            version_repository, repo.id, revision
        )
        if version is None:
            return None

        # 从 all_configs 中提取所有 config 名称（兼容 list 与 object 格式）
        all_configs = get_configs_list_from_all_configs(parse_json_field(version.all_configs))
        config_names = []
        for config in all_configs:
            if isinstance(config, dict):
                config_name = config.get("name")
                if config_name:
                    config_names.append(config_name)

        schema_format = getattr(version, "schema_format", None)
        return {
            "config_names": config_names,
            "version_seq": version.version_seq,
            "schema_format": schema_format,
        }

    async def get_dataset_default_config_name(
        self,
        namespace: str,
        repo_name: str,
        revision: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """获取默认配置名称"""
        repo_repository = DatasetRepoRepository(self.session)
        version_repository = DatasetVersionTbRepository(self.session)

        # 获取仓库
        repo = await repo_repository.get_by_namespace_repo_name(namespace, repo_name)
        if repo is None:
            return None

        # 获取版本
        version = await self._get_version_by_revision(
            version_repository, repo.id, revision
        )
        if version is None:
            return None

        # 从 all_configs 中查找第一个 config 作为默认配置（兼容 list 与 object 格式）
        all_configs = get_configs_list_from_all_configs(parse_json_field(version.all_configs))
        config_name = None
        if all_configs and isinstance(all_configs[0], dict):
            config_name = all_configs[0].get("name")

        schema_format = getattr(version, "schema_format", None)
        return {
            "config_name": config_name,
            "version_seq": version.version_seq,
            "schema_format": schema_format,
        }

    async def get_dataset_split_names(
        self,
        namespace: str,
        repo_name: str,
        config_name: Optional[str] = None,
        revision: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """获取数据集 split 名称列表"""
        repo_repository = DatasetRepoRepository(self.session)
        version_repository = DatasetVersionTbRepository(self.session)

        # 获取仓库
        repo = await repo_repository.get_by_namespace_repo_name(namespace, repo_name)
        if repo is None:
            return None

        # 获取版本
        version = await self._get_version_by_revision(
            version_repository, repo.id, revision
        )
        if version is None:
            return None

        # 从 all_configs 中查找指定的 config（兼容 list 与 object 格式）
        all_configs = get_configs_list_from_all_configs(parse_json_field(version.all_configs))
        config_data = None

        if config_name:
            # 查找指定名称的 config
            for config in all_configs:
                if isinstance(config, dict) and config.get("name") == config_name:
                    config_data = config
                    break
        else:
            # 使用第一个 config 作为默认
            if all_configs and isinstance(all_configs[0], dict):
                config_data = all_configs[0]

        if config_data is None:
            return None

        # 从 splits 字段中提取 split name
        splits = config_data.get("splits", [])
        split_names = []
        for split_item in splits:
            split_name = split_item.get("name")
            if split_name:
                split_names.append(split_name)

        schema_format = getattr(version, "schema_format", None)
        return {
            "split_names": split_names,
            "version_seq": version.version_seq,
            "schema_format": schema_format,
        }

    async def _get_version_by_revision(
        self,
        version_repository: DatasetVersionTbRepository,
        repo_id: int,
        revision: Optional[str],
    ):
        """根据 revision 获取版本，支持 version_seq 或 branch"""
        if revision:
            # 尝试按 version_seq 查找
            version = await version_repository.get_by_repo_version_seq(repo_id, revision)
            if version is None:
                # 尝试按 branch 查找最新版本
                version = await version_repository.get_latest_by_branch(repo_id, revision)
            return version
        else:
            # 获取最新版本
            return await version_repository.get_latest_by_repo_id(repo_id)
