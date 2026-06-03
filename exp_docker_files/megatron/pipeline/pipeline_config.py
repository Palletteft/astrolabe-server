#!/usr/bin/env python3
"""
Pipeline 配置模块 — Pydantic schema + YAML 单次加载 + 工厂函数

解决旧版问题：
  - YAML 多次加载 → 一次加载、缓存在 yaml_data
  - 无 schema 校验 → Pydantic field_validator
  - 类型不安全 → 所有字段有明确类型
  - checkpoint.save 延迟报错 → 构造时 fail-fast
"""

import argparse
import os
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field, field_validator


# =============================================================================
# 路径常量
# =============================================================================

PROJECT_DIR = Path("/home/work")
# PROJECT_DIR = Path("/Users/yuanrong.liu/Desktop/pythons/astrolabe/experiment_test")
SHARED_DIR = Path(os.environ.get(
    "SHARED_STORAGE_DIR",
    f"/home/work/llm_auto_verification/experiment_runs/{os.environ.get('AIS_RUN_ID', 'default')}"
))

SHARED_DIR_SAFEGUARD = "llm_auto_verification/experiment_runs"


# =============================================================================
# YAML helpers
# =============================================================================

def _load_yaml(path: Path) -> dict:
    """加载 YAML 文件，返回 dict。"""
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a dict: {path}")
    return data


def yaml_get(cfg: dict, key: str, default: Any = "") -> Any:
    """安全地从嵌套 dict 获取值，例如 'checkpoint.save'。"""
    keys = key.split(".")
    val = cfg
    for k in keys:
        if isinstance(val, dict):
            val = val.get(k)
            if val is None:
                return default
        else:
            return default
    return val


# =============================================================================
# Pydantic 配置模型
# =============================================================================

class ModelConfig(BaseModel):
    """模型配置 — 从 YAML paths/model 段读取"""
    name: str = ""
    hf_model: str = ""
    peft: str = "none"
    tp: int = 1
    pp: int = 1
    ep: int = 1
    etp: int = 1

    @field_validator("peft")
    @classmethod
    def validate_peft(cls, v: str) -> str:
        if v not in ("none", "lora", "dora"):
            raise ValueError(f"Invalid PEFT mode: {v}. Must be none|lora|dora")
        return v

    @property
    def mp_size(self) -> int:
        return self.tp * self.pp * self.ep * self.etp


class DistributedConfig(BaseModel):
    """分布式训练配置 — 从环境变量读取"""
    nnodes: int = 1
    nproc_per_node: int = 1
    rank: int = 0
    master_addr: str = "localhost"
    master_port: str = "29500"


class PathsConfig(BaseModel):
    """数据路径配置 — 统一指向共享存储"""
    shared_dir: Path = SHARED_DIR
    megatron_path: str = ""
    hf_output: str = ""
    output_dir: str = ""
    checkpoint_save: str = ""

    class Config:
        arbitrary_types_allowed = True


class AISConfig(BaseModel):
    """AIS 模型仓库配置"""
    exp_id: str = ""
    run_id: str = ""
    download_model_id: Optional[str] = None
    download_version_id: Optional[str] = None
    upload_model_id: Optional[str] = None
    upload_version_name: Optional[str] = None
    upload_version_id: Optional[str] = None
    upload_megatron_version_id: Optional[str] = None
    upload_version_desc: str = "Megatron SFT training"
    project: str = ""
    upload_checkpoints: bool = False
    checkpoint_versions: list[dict] = Field(default_factory=list)
    wandb_api_key: str = ""


class RuntimeConfig(BaseModel):
    """运行时上下文 — step 之间共享的中间状态"""
    export_output: str = ""
    checkpoint_hf_paths: dict[str, str] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    """顶层 Pipeline 配置"""
    model: ModelConfig = Field(default_factory=ModelConfig)
    distributed: DistributedConfig = Field(default_factory=DistributedConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    ais: AISConfig = Field(default_factory=AISConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    config_file: Path = Path("")
    yaml_data: dict = Field(default_factory=dict)
    from_cli: bool = False
    dry_run: bool = False

    class Config:
        arbitrary_types_allowed = True

    def hf_model_exists(self) -> bool:
        p = Path(self.model.hf_model)
        return p.exists() and any(p.iterdir())

    def megatron_exists(self) -> bool:
        if not self.paths.megatron_path:
            return False
        p = Path(self.paths.megatron_path)
        return p.exists() and any(p.iterdir())


# =============================================================================
# 内部 helper：从 yaml_data 提取各子配置
# =============================================================================

def _extract_model_config(yaml_data: dict, hf_model_override: str = "", peft_override: str = "") -> ModelConfig:
    """从 YAML 数据提取 ModelConfig。"""
    hf_model = hf_model_override or yaml_get(yaml_data, "paths.hf_model", "")
    peft = peft_override or yaml_get(yaml_data, "paths.peft", "none")
    model_type = yaml_get(yaml_data, "paths.model_type", "")
    name = model_type or (Path(hf_model).name if hf_model else "")

    return ModelConfig(
        name=name,
        hf_model=hf_model,
        peft=peft,
        tp=int(yaml_get(yaml_data, "model.tensor_model_parallel_size", 1) or 1),
        pp=int(yaml_get(yaml_data, "model.pipeline_model_parallel_size", 1) or 1),
        ep=int(yaml_get(yaml_data, "model.expert_model_parallel_size", 1) or 1),
        etp=int(yaml_get(yaml_data, "model.expert_tensor_parallel_size", 1) or 1),
    )


def _extract_distributed_config() -> DistributedConfig:
    """从环境变量提取 DistributedConfig。"""
    return DistributedConfig(
        nnodes=int(os.environ.get("AIS_INSTANCE_NUMBER", "") or 1),
        nproc_per_node=int(os.environ.get("AIS_GPU_NUMBER", "") or 1),
        rank=int(os.environ.get("RANK", "0")),
        master_addr=os.environ.get("MASTER_ADDR", "") or "localhost",
        master_port=os.environ.get("MASTER_PORT", "") or "29500",
    )


def _extract_paths_config(yaml_data: dict, model_name: str) -> PathsConfig:
    """从 YAML 数据提取 PathsConfig。"""
    megatron_path = yaml_get(yaml_data, "paths.pretrained_checkpoint", "")
    if not megatron_path and model_name:
        megatron_path = str(SHARED_DIR / "megatron_model" / f"{model_name}_megatron")

    checkpoint_save = yaml_get(yaml_data, "checkpoint.save", "")

    return PathsConfig(
        shared_dir=SHARED_DIR,
        megatron_path=megatron_path,
        checkpoint_save=checkpoint_save,
    )


# =============================================================================
# 工厂函数
# =============================================================================

def build_config_from_cli(args: argparse.Namespace) -> PipelineConfig:
    """CLI 模式：从 --config YAML 构造 PipelineConfig。"""
    config_file = Path(PROJECT_DIR / args.config)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    yaml_data = _load_yaml(config_file)

    model = _extract_model_config(yaml_data)
    distributed = _extract_distributed_config()
    paths = _extract_paths_config(yaml_data, model.name)

    # fail-fast: checkpoint.save 必须存在
    if not paths.checkpoint_save:
        raise ValueError(f"checkpoint.save is required in YAML: {config_file}")

    # AIS 参数
    ais_download_model_id = None
    ais_download_version_id = None
    ais_upload_model_id = None
    ais_upload_version_name = None

    if hasattr(args, 'ais_download') and args.ais_download:
        ais_download_model_id = args.ais_download[0]
        ais_download_version_id = args.ais_download[1]

    if hasattr(args, 'ais_upload') and args.ais_upload:
        ais_upload_model_id = args.ais_upload[0]
        ais_upload_version_name = args.ais_upload[1]

    ais = AISConfig(
        exp_id=os.environ.get("AIP_EXP_ID", ""),
        run_id=os.environ.get("AIS_RUN_ID", ""),
        download_model_id=ais_download_model_id,
        download_version_id=ais_download_version_id,
        upload_model_id=ais_upload_model_id,
        upload_version_name=ais_upload_version_name,
        upload_version_desc=getattr(args, 'ais_version_desc', "") or "Megatron SFT training",
        project=getattr(args, 'ais_project', "") or "",
    )

    return PipelineConfig(
        model=model,
        distributed=distributed,
        paths=paths,
        ais=ais,
        config_file=config_file,
        yaml_data=yaml_data,
        from_cli=True,
        dry_run=getattr(args, 'dry_run', False),
    )


def build_config_from_compass(
    exp_id: str,
    run_id: str,
    yaml_path: Path,
    yaml_data: dict,
    ais_args: dict,
    dry_run: bool = False,
) -> PipelineConfig:
    """Compass 模式：从 API 获取的配置 + 生成的 YAML 构造 PipelineConfig。

    Args:
        exp_id: 实验 ID
        run_id: 运行 ID
        yaml_path: 生成的 YAML 文件路径
        yaml_data: 已加载的 YAML 数据
        ais_args: 从 extract_pipeline_args() 获取的 AIS 参数
        dry_run: 是否 dry run
    """
    hf_model_override = ais_args.get("hf_model_path", "")
    model = _extract_model_config(yaml_data, hf_model_override=hf_model_override)
    distributed = _extract_distributed_config()
    paths = _extract_paths_config(yaml_data, model.name)

    ais = AISConfig(
        exp_id=exp_id,
        run_id=run_id,
        download_model_id=ais_args.get("ais_download_model_id"),
        download_version_id=ais_args.get("ais_download_version_id"),
        upload_model_id=ais_args.get("ais_upload_model_id"),
        upload_version_name=ais_args.get("ais_upload_version_name"),
        upload_version_desc="Megatron SFT training",
        project=ais_args.get("ais_project", ""),
        upload_checkpoints=ais_args.get("upload_checkpoints", False) or os.environ.get("UPLOAD_CHECKPOINTS", "").lower() in ("1", "true", "yes"),
        wandb_api_key=ais_args.get("wandb_api_key", ""),
    )

    return PipelineConfig(
        model=model,
        distributed=distributed,
        paths=paths,
        ais=ais,
        config_file=yaml_path,
        yaml_data=yaml_data,
        from_cli=False,
        dry_run=dry_run,
    )
