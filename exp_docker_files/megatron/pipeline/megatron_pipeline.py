#!/usr/bin/env python3
"""
Megatron SFT Pipeline - Orchestrator

复用现有的 bash 脚本串联完整流程:
  Step 1: Download model from AIS (optional, via --ais-download)
  Step 2: Convert HF to Megatron
  Step 3: Train (Full SFT or LoRA/Dora)
  Step 4: Export (Megatron to HF, or LoRA export+merge)
  Step 5: Upload model to AIS (optional, via --ais-upload)

所有脚本直接复用，不修改任何原有文件。
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any

import yaml
from compass_admin_cli import update_experiment_run
from compass_admin_cli import (
        get_exp_config, prepare_datasets,
        apply_sft_training_config, extract_pipeline_args,
    )

# =============================================================================
# Paths
# =============================================================================

PROJECT_DIR = Path("/home/work")                    # 代码/脚本路径（不变）
SHARED_DIR = Path(os.environ.get("SHARED_STORAGE_DIR",
    f"/home/work/llm_auto_verification/experiment_runs/{os.environ.get('AIS_RUN_ID', 'default')}"))

AIS_SCRIPT = PROJECT_DIR / "ais_model_upload.sh"
CONVERT_HF_TO_MEGATRON = PROJECT_DIR / "conversions/convert_hf_to_megatron.sh"
CONVERT_MEGATRON_TO_HF = PROJECT_DIR / "conversions/convert_megatron_to_hf.sh"
RUN_TRAIN_SCRIPT = PROJECT_DIR / "finetune/run_qwen3_8b_finetune.sh"
EXPORT_LORA_SCRIPT = PROJECT_DIR / "finetune/export_and_verify_lora.sh"

LOG_DIR = PROJECT_DIR / "logs/pipeline"               # 日志保留在本地

SHARED_DIR_SAFEGUARD = "llm_auto_verification/experiment_runs"

# =============================================================================
# 分布式 Barrier（基于共享存储的文件锁）
# =============================================================================

def _barrier_file(step: int) -> Path:
    """返回 step 对应的 barrier 标记文件路径。"""
    return SHARED_DIR / f".compass_tuning_step_{step}_done"


def barrier_signal(step: int, log: "Log"):
    """Rank 0 完成某 step 后写入标记文件，通知其他节点。"""
    marker = _barrier_file(step)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"done at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    log.info(f"Barrier signal: step {step} done -> {marker}")


def barrier_wait(step: int, log: "Log", timeout: int = 900, interval: int = 10):
    """Worker 节点轮询等待 rank 0 完成指定 step。"""
    marker = _barrier_file(step)
    rank = int(os.environ.get("RANK", "0"))
    log.info(f"Rank {rank}: waiting for step {step} barrier ({marker}) ...")
    elapsed = 0
    while not marker.exists():
        if elapsed >= timeout:
            log.error(f"Rank {rank}: barrier timeout ({timeout}s) waiting for step {step}")
            raise TimeoutError(f"Barrier timeout waiting for step {step}")
        time.sleep(interval)
        elapsed += interval
    log.info(f"Rank {rank}: step {step} barrier cleared (waited {elapsed}s)")


# =============================================================================
# Dataclass: PipelineConfig
# =============================================================================

@dataclass
class PipelineConfig:
    """所有配置集中在一个对象里，步骤函数只接收这个对象。"""

    # === 必需参数 ===
    config_file: Path = Path("")    # SFT YAML 路径（CLI 传入或 preparation 生成）
    train_script: Path = RUN_TRAIN_SCRIPT

    # === 从 YAML 读取的模型信息（由 apply_yaml_config 填充） ===
    hf_model: str = ""              # paths.hf_model
    peft: str = "none"              # paths.peft (none/lora/dora)
    model_name: str = ""            # model.name 或从 hf_model 推断

    # === 实验信息（Compass Admin） ===
    ais_exp_id: str = ""
    ais_run_id: str = ""

    # === 并行度（由 apply_yaml_config 填充） ===
    tp: int = 1
    pp: int = 1
    ep: int = 1
    etp: int = 1

    # === 分布式训练 ===
    nnodes: int = 1
    nproc_per_node: int = 1
    master_addr: str = "localhost"
    master_port: str = "29500"

    # === 路径 (部分从 YAML，部分自动生成) ===
    megatron_path: str = ""        # paths.pretrained_checkpoint
    hf_output: str = ""            # 全参 SFT 导出路径
    output_dir: str = ""           # LoRA merge 输出路径

    # === AIS (全部从 CLI) ===
    ais_download_model_id: Optional[str] = None
    ais_download_version_id: Optional[str] = None
    ais_upload_model_id: Optional[str] = None
    ais_upload_version_name: Optional[str] = None
    ais_upload_version_id: Optional[str] = None   # step_5 上传后回填
    ais_upload_version_desc: str = "Megatron SFT training"
    ais_project: str = ""

    # === 运行时 ===
    start_step: int = 1
    dry_run: bool = False
    from_cli: bool = False  # 在 load_config 时确定，不再从 config_file 推导

    def hf_model_exists(self) -> bool:
        return Path(self.hf_model).exists() and any(Path(self.hf_model).iterdir())

    def megatron_exists(self) -> bool:
        return bool(self.megatron_path) and Path(self.megatron_path).exists() and any(Path(self.megatron_path).iterdir())


# =============================================================================
# Logging
# =============================================================================

class Log:
    PREFIX = {
        "info": "\033[34m[INFO]\033[0m",
        "success": "\033[32m[SUCCESS]\033[0m",
        "warn": "\033[33m[WARN]\033[0m",
        "error": "\033[31m[ERROR]\033[0m",
        "step": "\033[32m[STEP]\033[0m",
    }

    def __init__(self, log_file: Optional[Path] = None):
        self.log_file = log_file
        self.rank = int(os.environ.get("RANK", "0"))
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            open(log_file, "w").close()  # Truncate on new run

    def write(self, level: str, msg: str):
        prefix = self.PREFIX.get(level, "[INFO]")
        line = f"[Rank {self.rank}] {prefix} {msg}\n"
        sys.stdout.write(line)
        sys.stdout.flush()
        if self.log_file:
            with open(self.log_file, "a") as f:
                f.write(line)

    def info(self, msg): self.write("info", msg)
    def success(self, msg): self.write("success", msg)
    def warn(self, msg): self.write("warn", msg)
    def error(self, msg): self.write("error", msg)

    def step(self, num: int, name: str):
        sep = "\033[32m" + "=" * 40 + "\033[0m"
        self.write("step", sep)
        self.write("step", f"[STEP {num}] {name}")
        self.write("step", sep)


# =============================================================================
# YAML helpers
# =============================================================================

def yaml_get(cfg: dict, key: str, default: str = "") -> str:
    """Get nested key like 'paths.hf_model' from yaml dict."""
    keys = key.split(".")
    val = cfg
    for k in keys:
        if isinstance(val, dict):
            val = val.get(k, "")
        else:
            return default
    return val if val is not None else default


# =============================================================================
# Config loading & validation
# =============================================================================

def load_config(args: argparse.Namespace) -> PipelineConfig:
    """从 CLI 参数 + 环境变量创建 PipelineConfig。

    有 --config → CLI 模式（config_file 非空，from_cli=True）
    没 --config → Compass 模式（config_file 为空，from_cli=False）
    """
    if args.config:
        # CLI 模式
        ais_download_model_id = None
        ais_download_version_id = None
        ais_upload_model_id = None
        ais_upload_version_name = None

        if args.ais_download:
            ais_download_model_id = args.ais_download[0]
            ais_download_version_id = args.ais_download[1]

        if args.ais_upload:
            ais_upload_model_id = args.ais_upload[0]
            ais_upload_version_name = args.ais_upload[1]

        # cli 模式用来创建share path
        ais_exp_id = os.environ.get("AIP_EXP_ID", "")
        ais_run_id = os.environ.get("AIS_RUN_ID", "")

        return PipelineConfig(
            config_file=Path(PROJECT_DIR / args.config),
            ais_exp_id=ais_exp_id,
            ais_run_id=ais_run_id,
            ais_download_model_id=ais_download_model_id,
            ais_download_version_id=ais_download_version_id,
            ais_upload_model_id=ais_upload_model_id,
            ais_upload_version_name=ais_upload_version_name,
            ais_upload_version_desc=args.ais_version_desc or "Megatron SFT training",
            ais_project=args.ais_project or "",
            start_step=args.step,
            dry_run=args.dry_run,
            from_cli=True,
        )
    else:
        # Compass 模式
        ais_exp_id = os.environ.get("AIP_EXP_ID", "")
        ais_run_id = os.environ.get("AIS_RUN_ID", "")
        if not ais_exp_id or not ais_run_id:
            raise ValueError("Compass mode requires env AIP_EXP_ID and AIS_RUN_ID")

        return PipelineConfig(
            ais_exp_id=ais_exp_id,
            ais_run_id=ais_run_id,
            start_step=args.step,
            dry_run=args.dry_run,
        )


def apply_yaml_config(cfg: PipelineConfig) -> None:
    """第三阶段：从 YAML（用户传入或 preparation 生成的）解析模型/并行度信息，填充到 cfg。"""

    if not cfg.config_file or not cfg.config_file.exists():
        raise ValueError(f"Config file not found: {cfg.config_file}")

    with open(cfg.config_file) as f:
        yaml_cfg = yaml.safe_load(f)

    # hf_model: preparation 可能已填充（来自 compass API），YAML 兜底
    if not cfg.hf_model:
        cfg.hf_model = yaml_get(yaml_cfg, "paths.hf_model")

    # peft: 只从 YAML 读取
    yaml_peft = yaml_get(yaml_cfg, "paths.peft", "")
    if yaml_peft:
        cfg.peft = yaml_peft

    if cfg.peft not in ("none", "lora", "dora"):
        raise ValueError(f"Invalid PEFT mode: {cfg.peft}. Must be none|lora|dora")

    # model_name: preparation 可能已填充，YAML 兜底
    if not cfg.model_name:
        cfg.model_name = yaml_get(yaml_cfg, "model.name") or (Path(cfg.hf_model).name if cfg.hf_model else "")

    # 并行度
    cfg.tp = int(yaml_get(yaml_cfg, "model.tensor_model_parallel_size", "1") or 1)
    cfg.pp = int(yaml_get(yaml_cfg, "model.pipeline_model_parallel_size", "1") or 1)
    cfg.ep = int(yaml_get(yaml_cfg, "model.expert_model_parallel_size", "1") or 1)
    cfg.etp = int(yaml_get(yaml_cfg, "model.expert_tensor_parallel_size", "1") or 1)

    # 分布式训练（从环境变量）
    cfg.nnodes = int(os.environ.get("AIS_INSTANCE_NUMBER", "") or 1)
    cfg.nproc_per_node = int(os.environ.get("AIS_GPU_NUMBER", "") or 1)
    cfg.master_addr = os.environ.get("MASTER_ADDR", "") or "localhost"
    cfg.master_port = os.environ.get("MASTER_PORT", "") or "29500"

    # megatron_path: YAML 优先，否则自动生成
    if not cfg.megatron_path:
        cfg.megatron_path = yaml_get(yaml_cfg, "paths.pretrained_checkpoint", "")
    if not cfg.megatron_path and cfg.model_name:
        cfg.megatron_path = str(SHARED_DIR / "megatron_model" / f"{cfg.model_name}_megatron")


# =============================================================================
# Subprocess runner
# =============================================================================

def run_cmd(cmd: list, log: Log, dry_run: bool = False) -> tuple:
    """执行命令，输出同时 tee 到 stdout 和主 log 文件。返回 (returncode, output)。"""
    cmd_str = " ".join(str(c) for c in cmd)
    if dry_run:
        print(cmd_str)
        return 0, ""

    log.info(f"Executing: {cmd_str}")

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )

    lines = []
    for line in proc.stdout:
        lines.append(line)
        sys.stdout.write(line)
        sys.stdout.flush()
        if log.log_file:
            with open(log.log_file, "a") as f:
                f.write(line)

    proc.wait()
    output = "".join(lines)

    if proc.returncode != 0:
        log.error(f"Command failed with exit code {proc.returncode}")
        return proc.returncode, output
    log.success(f"Command completed: {cmd_str}")
    return 0, output


# =============================================================================
# Pipeline steps
# 每个步骤只接收 PipelineConfig 和 Log，不重复读取配置
# =============================================================================

def preparation(cfg: PipelineConfig, log: Log, dry_run: bool = False):
    """准备阶段：从 Compass Admin 获取配置 + 下载数据集 + 生成 YAML + 填充 AIS 参数。仅 Compass 模式执行。"""
    if cfg.from_cli:
        return 0, None

    log.step(0, "Preparation")

    # 1. 获取实验配置
    exp_config = get_exp_config(cfg.ais_exp_id, cfg.ais_run_id)
    log.info(f"Fetched experiment config for exp={cfg.ais_exp_id}, run={cfg.ais_run_id}")

    # 2. 下载数据集并合并
    dataset_path = prepare_datasets(exp_config, data_dir=SHARED_DIR / "datasets")
    log.info(f"Datasets prepared: {dataset_path}")

    # 3. 生成训练 YAML（用合并后的 dataset_path 替换 raw_data_path）
    yaml_path = SHARED_DIR / f"megatron-{cfg.ais_exp_id}-{cfg.ais_run_id}.yaml"
    apply_sft_training_config(exp_config, dataset_path, yaml_path)
    cfg.config_file = yaml_path
    log.info(f"Training config written to {yaml_path}")

    # 4. 填充 AIS 参数（CLI 参数优先，compass admin 兜底）
    args = extract_pipeline_args(exp_config)
    cfg.ais_download_model_id = cfg.ais_download_model_id or args.get("ais_download_model_id")
    cfg.ais_download_version_id = cfg.ais_download_version_id or args.get("ais_download_version_id")
    cfg.ais_upload_model_id = cfg.ais_upload_model_id or args.get("ais_upload_model_id")
    cfg.ais_upload_version_name = cfg.ais_upload_version_name or args.get("ais_upload_version_name")
    cfg.ais_project = cfg.ais_project or args.get("ais_project", "")
    cfg.hf_model = cfg.hf_model or args.get("hf_model_path", "")

    return 0, exp_config


def load_model_config(export_output: str) -> Optional[dict]:
    """从导出目录读取 HF model config.json。"""
    config_path = Path(export_output) / "config.json"
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return json.load(f)


def post_process(cfg: PipelineConfig, log: Log, export_output: str, success: bool):
    """后处理：更新 Compass Admin 实验状态（保证能上报）。仅 Compass 模式执行。"""
    if cfg.from_cli:
        return 0

    rank = int(os.environ.get("RANK", "0"))
    if rank != 0:
        log.info(f"Rank {rank}: skip post_process")
        return 0

    log.step(6, "Post Process: Update Experiment Status")

    status = 2 if success else 3
    request = {
        "ais_experiment_id": cfg.ais_exp_id,
        "ais_experiment_run_id": cfg.ais_run_id,
        "status": status,
        "completed_at": int(time.time()),
    }

    if success and export_output:
        request["output_models"] = [{
            "ais_model_id": cfg.ais_upload_model_id or "",
            "ais_model_version": cfg.ais_upload_version_id or "",
            "checkpoint_step": 0,
        }]
        try:
            model_config = load_model_config(export_output)
            if model_config:
                request["model_config"] = model_config
        except Exception as e:
            log.warn(f"Failed to read model config: {e}")

    try:
        resp = update_experiment_run(cfg.ais_exp_id, cfg.ais_run_id, request)
        if resp.get("code") == 0 or resp.get("success"):
            log.info("Experiment status updated successfully")
        else:
            log.warn(f"Experiment status update returned: {resp}")
    except Exception as e:
        log.error(f"Failed to update experiment status: {e}")
        log.error(f"Request was: {request}")

    return 0


def step_1_download(cfg: PipelineConfig, log: Log, dry_run: bool = False):
    """Step 1: Download model from AIS."""
    if cfg.start_step > 1 and not dry_run:
        log.info("Skipping Step 1")
        return 0

    if not cfg.ais_download_model_id or not cfg.ais_download_version_id:
        if dry_run:
            print("# Step 1: skipped (no --ais-download)")
        return 0

    if cfg.hf_model_exists() and not dry_run:
        log.warn(f"HF model already exists at {cfg.hf_model}, skipping download")
        return 0

    if dry_run:
        cmd = [
            str(AIS_SCRIPT), "download",
            "--model_id", cfg.ais_download_model_id,
            "--version_id", cfg.ais_download_version_id,
            "--output_path", cfg.hf_model,
        ]
        if cfg.ais_project:
            cmd += ["--project", cfg.ais_project]
        ret, _ = run_cmd(cmd, log, dry_run=True)
        return ret

    log.step(1, "Download model from AIS")
    Path(cfg.hf_model).parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(AIS_SCRIPT), "download",
        "--model_id", cfg.ais_download_model_id,
        "--version_id", cfg.ais_download_version_id,
        "--output_path", cfg.hf_model,
    ]
    if cfg.ais_project:
        cmd += ["--project", cfg.ais_project]

    ret, _ = run_cmd(cmd, log)
    return ret


def step_2_convert_hf_to_megatron(cfg: PipelineConfig, log: Log, dry_run: bool = False):
    """Step 2: Convert HF model to Megatron format."""
    if cfg.start_step > 2 and not dry_run:
        log.info("Skipping Step 2")
        return 0

    if cfg.megatron_exists() and not dry_run:
        log.warn(f"Megatron checkpoint already exists at {cfg.megatron_path}, skipping conversion")
        return 0

    cmd = [
        "bash", str(CONVERT_HF_TO_MEGATRON),
        "--hf-model", cfg.hf_model,
        "--megatron-path", cfg.megatron_path,
        "--tp", str(cfg.tp),
        "--pp", str(cfg.pp),
        "--ep", str(cfg.ep),
        "--etp", str(cfg.etp),
    ]

    if dry_run:
        ret, _ = run_cmd(cmd, log, dry_run=True)
        return ret

    log.step(2, "Convert HF to Megatron")
    ret, _ = run_cmd(cmd, log)
    return ret


def step_3_train(cfg: PipelineConfig, log: Log, dry_run: bool = False):
    """Step 3: Train model."""
    if cfg.start_step > 3 and not dry_run:
        log.info("Skipping Step 3")
        return 0

    cmd = [
        "bash", str(cfg.train_script),
        "--config", str(cfg.config_file),
        "--peft", cfg.peft,
    ]

    if dry_run:
        ret, _ = run_cmd(cmd, log, dry_run=True)
        return ret

    log.step(3, f"Train (PEFT: {cfg.peft})")
    ret, _ = run_cmd(cmd, log)
    return ret


def step_4_export(cfg: PipelineConfig, log: Log, dry_run: bool = False) -> tuple:
    """Step 4: Export Megatron to HF, or LoRA export+merge."""
    if cfg.start_step > 4 and not dry_run:
        log.info("Skipping Step 4")
        return 0, ""

    if cfg.peft == "none":
        if not cfg.hf_output:
            cfg.hf_output = str(SHARED_DIR / "exports" / f"{cfg.model_name}_hf")

        # Step 3 输出的 Megatron checkpoint 在 checkpoint.save 目录下
        with open(cfg.config_file) as f:
            yaml_cfg = yaml.safe_load(f)
        checkpoint_save = yaml_get(yaml_cfg, "checkpoint.save", "")
        if not checkpoint_save:
            log.error("checkpoint.save not found in YAML config, cannot determine step 3 output")
            return 1, ""
        trained_megatron_path = checkpoint_save

        cmd = [
            "bash", str(CONVERT_MEGATRON_TO_HF),
            "--hf-model", cfg.hf_model,
            "--megatron-path", trained_megatron_path,
            "--hf-output", cfg.hf_output,
            "--tp", str(cfg.tp),
            "--pp", str(cfg.pp),
            "--ep", str(cfg.ep),
            "--etp", str(cfg.etp),
        ]

        if dry_run:
            ret, _ = run_cmd(cmd, log, dry_run=True)
            return ret, cfg.hf_output

        log.step(4, "Export Megatron to HF (Full SFT)")
        ret, _ = run_cmd(cmd, log)
        return ret, cfg.hf_output

    else:
        with open(cfg.config_file) as f:
            yaml_cfg = yaml.safe_load(f)

        checkpoint_save = yaml_get(yaml_cfg, "checkpoint.save", "")
        if not checkpoint_save:
            if not dry_run:
                log.error("checkpoint.save not found in YAML config")
            return 1, ""

        latest_file = Path(checkpoint_save) / "latest_checkpointed_iteration.txt"
        if latest_file.exists():
            latest_iter = int(latest_file.read_text().strip())
            lora_checkpoint = str(Path(checkpoint_save) / f"iter_{latest_iter:07d}")
        else:
            lora_checkpoint = checkpoint_save

        if not cfg.output_dir:
            cfg.output_dir = str(Path(checkpoint_save) / "merged_hf")

        cmd = [
            "bash", str(EXPORT_LORA_SCRIPT),
            "--config", str(cfg.config_file),
            "--hf-model-path", cfg.hf_model,
            "--lora-checkpoint", lora_checkpoint,
            "--output", cfg.output_dir,
        ]

        if dry_run:
            ret, _ = run_cmd(cmd, log, dry_run=True)
            return ret, cfg.output_dir

        log.step(4, "Export and Merge LoRA/Dora")
        ret, _ = run_cmd(cmd, log)
        return ret, cfg.output_dir


def step_5_upload(cfg: PipelineConfig, log: Log, export_output: str, dry_run: bool = False):
    """Step 5: Upload model to AIS (only rank 0)."""
    rank = int(os.environ.get("RANK", "0"))
    if rank != 0:
        log.info(f"Rank {rank}: skip upload, exiting.")
        return 0

    if cfg.start_step > 5 and not dry_run:
        log.info("Skipping Step 5")
        return 0

    if not cfg.ais_upload_model_id or not cfg.ais_upload_version_name:
        if dry_run:
            print("# Step 5: skipped (no --ais-upload)")
        return 0

    upload_path = export_output if export_output else cfg.hf_output
    if not upload_path:
        if cfg.peft == "none":
            upload_path = str(SHARED_DIR / "exports" / f"{cfg.model_name}_hf")
        else:
            upload_path = str(SHARED_DIR / "outputs" / f"{cfg.model_name}_merged")

    if not dry_run:
        log.step(5, "Upload model to AIS")

    if not Path(upload_path).exists() and not dry_run:
        log.error(f"Upload path does not exist: {upload_path}")
        return 1

    cmd = [
        str(AIS_SCRIPT), "upload",
        "--model_id", cfg.ais_upload_model_id,
        "--version_name", cfg.ais_upload_version_name,
        "--version_desc", cfg.ais_upload_version_desc,
        "--file", upload_path,
    ]
    if cfg.ais_project:
        cmd += ["--project", cfg.ais_project]

    ret, output = run_cmd(cmd, log, dry_run=dry_run)

    # 从输出中提取 version id，格式: "successfully create version info. id: 3905"
    if ret == 0 and output:
        match = re.search(r"successfully create version info\.\s*id:\s*(\d+)", output)
        if match:
            cfg.ais_upload_version_id = match.group(1)
            log.info(f"Extracted upload version_id: {cfg.ais_upload_version_id}")
        else:
            log.warn("Failed to extract version_id from ais upload output")

    return ret


def step_6_cleanup(cfg: PipelineConfig, log: Log):
    """Step 6: 清理实验目录，释放共享存储空间。仅 rank 0 执行。成功或失败均清理。"""
    rank = int(os.environ.get("RANK", "0"))
    if rank != 0:
        return 0

    # 三重安全校验，防止误删
    shared_dir = str(SHARED_DIR)
    if not cfg.ais_run_id:
        print("[WARN] Skip cleanup: AIS_RUN_ID 为空")
        return 0
    if SHARED_DIR_SAFEGUARD not in shared_dir:
        print(f"[WARN] Skip cleanup: 路径不包含 '{SHARED_DIR_SAFEGUARD}'，拒绝删除: {shared_dir}")
        return 0
    if not shared_dir.endswith(cfg.ais_run_id):
        print(f"[WARN] Skip cleanup: 路径末尾不是 AIS_RUN_ID({cfg.ais_run_id})，拒绝删除: {shared_dir}")
        return 0

    if not SHARED_DIR.exists():
        print(f"[INFO] Nothing to clean: {SHARED_DIR}")
        return 0

    print(f"[STEP] Cleanup shared storage: {SHARED_DIR}")
    shutil.rmtree(SHARED_DIR)
    print(f"[SUCCESS] Cleaned: {SHARED_DIR}")
    return 0


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Megatron SFT Pipeline - Orchestrates HF->Megatron->Train->Export pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Two modes (mutually exclusive):

  CLI mode (--config):
    python3 pipeline/megatron_pipeline.py --config qwen3_8b_finetune_lora.yaml
    python3 pipeline/megatron_pipeline.py --config qwen3_8b_finetune_lora.yaml --ais-download 39614 64560 --ais-upload 39614 v1.0 --ais-project 100476
    python3 pipeline/megatron_pipeline.py --config qwen3_8b_finetune_lora.yaml --step 3
    python3 pipeline/megatron_pipeline.py --config qwen3_8b_finetune_lora.yaml --dry-run

  Compass mode (env AIP_EXP_ID + AIS_RUN_ID):
    AIP_EXP_ID=351525 AIS_RUN_ID=1616262 python3 pipeline/megatron_pipeline.py

  Extra:
    python3 megatron_pipeline.py --config /home/work/llm_auto_verification/yuanrong.liu/scripts/qwen3_8b_finetune_full_sft_0331_multi_instance.yaml --ais-download 39660 64704 --ais-upload 39660 multi_instance --ais-project 100476

"""
    )
    parser.add_argument("--config", "-c", type=str, required=False, default="", help="SFT YAML configuration file (optional when using --exp-id)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ais-download", nargs=2, metavar=("MODEL_ID", "VERSION_ID"))
    parser.add_argument("--ais-upload", nargs=2, metavar=("MODEL_ID", "VERSION_NAME"))
    parser.add_argument("--ais-project", type=str, default="")
    parser.add_argument("--ais-version-desc", type=str, default="")
    parser.add_argument("--step", type=int, default=1, help="Start from step N (1-5)")
    parser.add_argument("--no-cleanup", action="store_true", help="跳过清理中间产物")

    args = parser.parse_args()

    # === 日志初始化 ===
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"pipeline_{timestamp}.log"
    log = Log(log_file)

    # === 参数加载 ===
    try:
        cfg = load_config(args)
    except ValueError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)

    if cfg.from_cli:
        # =====================================================================
        # CLI 模式：直接从 --config YAML 读取配置
        # =====================================================================
        try:
            apply_yaml_config(cfg)
        except (FileNotFoundError, ValueError) as e:
            log.error(f"Config error: {e}")
            sys.exit(1)
    else:
        # =====================================================================
        # Compass 模式：preparation → apply_yaml_config → step 1-5 → post_process
        # 仅 rank 0 执行 preparation（下载数据集、生成 YAML）
        # =====================================================================
        rank = int(os.environ.get("RANK", "0"))
        if rank == 0:
            try:
                ret, exp_config = preparation(cfg, log)
                if ret != 0:
                    log.error("Preparation failed")
                    post_process(cfg, log, "", success=False)
                    sys.exit(1)
            except Exception as e:
                log.error(f"Preparation failed: {e}")
                post_process(cfg, log, "", success=False)
                sys.exit(1)
        else:
            # 非 rank 0：直接构造 config_file 路径（rank 0 已写入共享存储）
            log.info(f"Rank {rank}: skip preparation, using shared config")
            cfg.config_file = SHARED_DIR / f"megatron-{cfg.ais_exp_id}-{cfg.ais_run_id}.yaml"
            # 填充 AIS 参数（所有 rank 都需要）
            try:
                exp_config = get_exp_config(cfg.ais_exp_id, cfg.ais_run_id)
                args_dict = extract_pipeline_args(exp_config)
                cfg.ais_download_model_id = cfg.ais_download_model_id or args_dict.get("ais_download_model_id")
                cfg.ais_download_version_id = cfg.ais_download_version_id or args_dict.get("ais_download_version_id")
                cfg.ais_upload_model_id = cfg.ais_upload_model_id or args_dict.get("ais_upload_model_id")
                cfg.ais_upload_version_name = cfg.ais_upload_version_name or args_dict.get("ais_upload_version_name")
                cfg.ais_project = cfg.ais_project or args_dict.get("ais_project", "")
                cfg.hf_model = cfg.hf_model or args_dict.get("hf_model_path", "")
            except Exception as e:
                log.warn(f"Rank {rank}: failed to fetch exp config: {e}")

        try:
            apply_yaml_config(cfg)
        except (FileNotFoundError, ValueError) as e:
            log.error(f"Config error: {e}")
            post_process(cfg, log, "", success=False)
            sys.exit(1)

    # === 清洗 version name：不允许大写字母和 '.' ===
    if cfg.ais_upload_version_name:
        cfg.ais_upload_version_name = cfg.ais_upload_version_name.lower().replace(".", "d")

    # === 打印 Banner（此时所有字段已完整） ===
    log.info("=" * 50)
    log.info(" Megatron SFT Pipeline")
    log.info("=" * 50)
    if not cfg.from_cli:
        log.info(f"  Mode:         Compass")
        log.info(f"  Exp ID:       {cfg.ais_exp_id}")
        log.info(f"  Run ID:       {cfg.ais_run_id}")
    else:
        log.info(f"  Mode:         CLI")
    log.info(f"  Config:       {cfg.config_file}")
    log.info(f"  Shared Dir:   {SHARED_DIR}")
    log.info(f"  Train Script:  {cfg.train_script}")
    log.info(f"  PEFT Mode:    {cfg.peft}")
    log.info(f"  Start Step:   {cfg.start_step}")
    log.info(f"  Dry Run:      {cfg.dry_run}")
    log.info("-" * 50)
    log.info(f"  Model:        {cfg.model_name}")
    log.info(f"  HF Model:     {cfg.hf_model}")
    log.info(f"  Megatron:     {cfg.megatron_path}")
    log.info(f"  TP={cfg.tp}, PP={cfg.pp}, EP={cfg.ep}, ETP={cfg.etp}")
    log.info(f"  NNODES={cfg.nnodes}, NPROC_PER_NODE={cfg.nproc_per_node}")
    log.info(f"  MASTER={cfg.master_addr}:{cfg.master_port}")
    log.info("-" * 50)
    log.info(f"  AIS Download: {cfg.ais_download_model_id or '<not set>'} / {cfg.ais_download_version_id or '<not set>'}")
    log.info(f"  AIS Upload:   {cfg.ais_upload_model_id or '<not set>'} / {cfg.ais_upload_version_name or '<not set>'}")
    log.info("=" * 50)

    if cfg.dry_run:
        step_1_download(cfg, log, dry_run=True)
        step_2_convert_hf_to_megatron(cfg, log, dry_run=True)
        step_3_train(cfg, log, dry_run=True)
        step_4_export(cfg, log, dry_run=True)
        step_5_upload(cfg, log, "", dry_run=True)
        sys.exit(0)

    # === 更新实验状态为 running（仅 Compass 模式，rank 0） ===
    if not cfg.from_cli:
        rank = int(os.environ.get("RANK", "0"))
        if rank == 0:
            try:
                resp = update_experiment_run(cfg.ais_exp_id, cfg.ais_run_id, {
                    "ais_experiment_id": cfg.ais_exp_id,
                    "ais_experiment_run_id": cfg.ais_run_id,
                    "status": 1,
                })
                log.info(f"Experiment status updated to running: {resp}")
            except Exception as e:
                log.warn(f"Failed to update experiment status to running: {e}")

    # === 执行 step 1-5 ===
    rank = int(os.environ.get("RANK", "0"))

    # 模型并行度，决定转换脚本走 torchrun 还是单 GPU python
    mp_size = cfg.tp * cfg.pp * cfg.ep * cfg.etp

    export_output = ""
    success = False
    try:
        # Step 1: 仅 rank 0 执行下载
        if rank == 0:
            ret = step_1_download(cfg, log)
            if ret != 0:
                log.error(f"Pipeline failed at step 1"); log.error(f"Logs: {log_file}"); return
        else:
            log.info(f"Rank {rank}: skip step 1 download")

        # Step 2: mp_size=1 时仅 rank 0 执行，完成后通知 workers
        #         mp_size>1 时所有 rank 执行（torchrun 内部等待所有节点就绪）
        if mp_size > 1:
            ret = step_2_convert_hf_to_megatron(cfg, log)
            if ret != 0:
                log.error(f"Pipeline failed at step 2"); log.error(f"Logs: {log_file}"); return
        elif rank == 0:
            ret = step_2_convert_hf_to_megatron(cfg, log)
            if ret != 0:
                log.error(f"Pipeline failed at step 2"); log.error(f"Logs: {log_file}"); return
            barrier_signal(2, log)
        else:
            log.info(f"Rank {rank}: skip step 2 convert (mp_size={mp_size}, rank 0 only)")
            barrier_wait(2, log)

        # Step 3: 所有 rank 执行（torchrun rendezvous 自然同步，等待 rank 0 完成前置步骤）
        ret = step_3_train(cfg, log)
        if ret != 0:
            log.error(f"Pipeline failed at step 3"); log.error(f"Logs: {log_file}"); return

        # Step 4: mp_size=1 时仅 rank 0 执行，mp_size>1 时所有 rank 执行
        if mp_size > 1 or rank == 0:
            ret, export_output = step_4_export(cfg, log)
            if ret != 0:
                log.error(f"Pipeline failed at step 4"); log.error(f"Logs: {log_file}"); return
        else:
            log.info(f"Rank {rank}: skip step 4 export (mp_size={mp_size}, rank 0 only)")

        ret = step_5_upload(cfg, log, export_output)
        if ret != 0:
            log.error(f"Pipeline failed at step 5"); log.error(f"Logs: {log_file}"); return

        success = True
        print("=" * 50)
        log.success("Pipeline completed successfully!")
        print("=" * 50)
        print(f"Run ID: {cfg.model_name}_{timestamp}")
        print(f"Logs:  {log_file}")
    finally:
        if not cfg.from_cli:
            # Compass 模式：先上报实验状态，再清理文件
            post_process(cfg, log, export_output, success=success)
        if not args.no_cleanup:
            step_6_cleanup(cfg, log)


if __name__ == "__main__":
    main()

    # # === 日志初始化 ===
    # timestamp = time.strftime("%Y%m%d_%H%M%S")
    # LOG_DIR.mkdir(parents=True, exist_ok=True)
    # log_file = LOG_DIR / f"pipeline_{timestamp}.log"
    # log = Log(log_file)
    # preparation(PipelineConfig(
    #     ais_exp_id="351525123",
    #     ais_run_id="1620726123"
    # ), log)
