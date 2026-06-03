#!/usr/bin/env python3
"""
Pipeline Step 函数模块

每个 step 函数签名统一：step_X(cfg, log) -> int（返回码）
step 之间通过 cfg.runtime 共享中间状态（如 export_output、checkpoint_hf_paths）。

所有 step 只接收 PipelineConfig 和 Log，不直接读取 YAML / 环境变量。
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from pipeline_config import (
    PipelineConfig, yaml_get,
    PROJECT_DIR, SHARED_DIR, SHARED_DIR_SAFEGUARD,
)


# =============================================================================
# 脚本路径（容器内固定位置）
# =============================================================================

AIS_SCRIPT = PROJECT_DIR / "ais_model_upload.sh"
CONVERT_HF_TO_MEGATRON = PROJECT_DIR / "conversions/convert_hf_to_megatron.sh"
CONVERT_MEGATRON_TO_HF = PROJECT_DIR / "conversions/convert_megatron_to_hf.sh"
RUN_SFT_SCRIPT = PROJECT_DIR / "finetuning/run_sft.sh"
EXPORT_LORA_SCRIPT = PROJECT_DIR / "finetune/export_and_verify_lora.sh"

LOG_DIR = PROJECT_DIR / "logs/pipeline"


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

    def __init__(self, log_file: Optional[Path] = None, shared_log_file: Optional[Path] = None):
        self.log_file = log_file
        self.rank = int(os.environ.get("RANK", "0"))
        # 共享存储（SPFS）不支持非 rank-0 节点写入，仅 rank 0 写共享日志
        self.shared_log_file = shared_log_file if self.rank == 0 else None
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            open(log_file, "w").close()
        if self.shared_log_file:
            self.shared_log_file.parent.mkdir(parents=True, exist_ok=True)
            open(self.shared_log_file, "w").close()

    def write(self, level: str, msg: str):
        prefix = self.PREFIX.get(level, "[INFO]")
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [Rank {self.rank}] {prefix} {msg}\n"
        sys.stdout.write(line)
        sys.stdout.flush()
        for f in (self.log_file, self.shared_log_file):
            if f:
                try:
                    with open(f, "a") as fh:
                        fh.write(line)
                except OSError:
                    # 例如 selective cleanup 已删除共享 logs/ 目录
                    pass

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
# 命令执行
# =============================================================================

def run_cmd(cmd: list, log: Log, dry_run: bool = False) -> tuple[int, str]:
    """执行命令，输出 tee 到 stdout 和 log 文件。返回 (returncode, output)。"""
    cmd_str = " ".join(str(c) for c in cmd)
    if dry_run:
        print(cmd_str)
        return 0, ""

    log.info(f"Executing: {cmd_str}")

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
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
# Step 1: Download model from AIS
# =============================================================================

def step_1_download(cfg: PipelineConfig, log: Log) -> int:
    if not cfg.ais.download_model_id or not cfg.ais.download_version_id:
        if cfg.dry_run:
            print("# Step 1: skipped (no AIS download config)")
        return 0

    if cfg.hf_model_exists() and not cfg.dry_run:
        log.warn(f"HF model already exists at {cfg.model.hf_model}, skipping download")
        return 0

    cmd = [
        str(AIS_SCRIPT), "download",
        "--model_id", cfg.ais.download_model_id,
        "--version_id", cfg.ais.download_version_id,
        "--output_path", cfg.model.hf_model,
    ]
    if cfg.ais.project:
        cmd += ["--project", cfg.ais.project]

    if cfg.dry_run:
        return run_cmd(cmd, log, dry_run=True)[0]

    log.step(1, "Download model from AIS")
    Path(cfg.model.hf_model).parent.mkdir(parents=True, exist_ok=True)
    return run_cmd(cmd, log)[0]


# =============================================================================
# Step 2: Convert HF to Megatron
# =============================================================================

def step_2_convert(cfg: PipelineConfig, log: Log) -> int:
    if cfg.megatron_exists() and not cfg.dry_run:
        log.warn(f"Megatron checkpoint already exists at {cfg.paths.megatron_path}, skipping")
        return 0

    cmd = [
        "bash", str(CONVERT_HF_TO_MEGATRON),
        "--hf-model", cfg.model.hf_model,
        "--megatron-path", cfg.paths.megatron_path,
        "--tp", str(cfg.model.tp),
        "--pp", str(cfg.model.pp),
        "--ep", str(cfg.model.ep),
        "--etp", str(cfg.model.etp),
    ]

    if cfg.dry_run:
        return run_cmd(cmd, log, dry_run=True)[0]

    log.step(2, "Convert HF to Megatron")
    return run_cmd(cmd, log)[0]


# =============================================================================
# Step 3: Train (使用统一的 finetuning/run_sft.sh)
# =============================================================================

def step_3_train(cfg: PipelineConfig, log: Log) -> int:
    # 设置 wandb 环境变量（子进程会继承）
    if cfg.ais.wandb_api_key:
        os.environ["WANDB_API_KEY"] = cfg.ais.wandb_api_key
        log.info("wandb_api_key set to environment (WANDB_API_KEY)")

    cmd = [
        "bash", str(RUN_SFT_SCRIPT),
        "--config", str(cfg.config_file),
        "--model", cfg.model.name,
        "--peft", cfg.model.peft,
        "--hf-path", cfg.model.hf_model,
        "--pretrained-checkpoint", cfg.paths.megatron_path,
    ]

    if cfg.dry_run:
        return run_cmd(cmd, log, dry_run=True)[0]

    log.step(3, f"Train (model={cfg.model.name}, peft={cfg.model.peft})")
    ret, _ = run_cmd(cmd, log)
    return ret


# =============================================================================
# Step 4: Export (Full SFT → Megatron→HF / LoRA → export+merge)
# =============================================================================

def _build_export_cmd(cfg: PipelineConfig, ckpt_dir: str, hf_output: str) -> list[str]:
    """构造单个 checkpoint 的 HF 转换命令（Full SFT 和 LoRA 统一入口）。"""
    if cfg.model.peft == "none":
        return [
            "bash", str(CONVERT_MEGATRON_TO_HF),
            "--hf-model", cfg.model.hf_model,
            "--megatron-path", ckpt_dir,
            "--hf-output", hf_output,
            "--tp", str(cfg.model.tp),
            "--pp", str(cfg.model.pp),
            "--ep", str(cfg.model.ep),
            "--etp", str(cfg.model.etp),
        ]
    else:
        return [
            "bash", str(EXPORT_LORA_SCRIPT),
            "--config", str(cfg.config_file),
            "--hf-model-path", cfg.model.hf_model,
            "--lora-checkpoint", ckpt_dir,
            "--output", hf_output,
        ]


def _convert_single_checkpoint_to_hf(
    cfg: PipelineConfig,
    log: Log,
    checkpoint_save: str,
    hf_output: str,
    iter_name: str = "",
) -> int:
    """将单个 checkpoint（Full SFT 或 LoRA）转换为 HF 格式。"""
    if cfg.model.peft == "none":
        ckpt_dir = checkpoint_save
        label = f"Convert checkpoint {iter_name} to HF" if iter_name else "Export Megatron to HF (Full SFT)"
    else:
        ckpt_dir = _resolve_latest_checkpoint(checkpoint_save)
        label = f"Export LoRA checkpoint {iter_name} to HF" if iter_name else "Export and Merge LoRA/DoRA"

    cmd = _build_export_cmd(cfg, ckpt_dir, hf_output)

    if cfg.dry_run:
        log.step(4, f"{label} (dry-run)")
        run_cmd(cmd, log, dry_run=True)
    else:
        log.step(4, label)
        ret, _ = run_cmd(cmd, log)
        if ret != 0:
            return ret

    return 0


def _resolve_latest_checkpoint(checkpoint_save: str) -> str:
    """解析 checkpoint_save 下的最新 checkpoint 路径。
    Full SFT：直接返回 checkpoint_save（checkpoint_save 本身就是 megatron checkpoint）
    LoRA：读取 latest_checkpointed_iteration.txt，返回 iter_* 子目录
    """
    latest_file = Path(checkpoint_save) / "latest_checkpointed_iteration.txt"
    if latest_file.exists():
        content = latest_file.read_text().strip()
        if not content:
            return checkpoint_save
        try:
            latest_iter = int(content)
        except ValueError:
            return checkpoint_save
        return str(Path(checkpoint_save) / f"iter_{latest_iter:07d}")
    return checkpoint_save


def step_4_export(cfg: PipelineConfig, log: Log) -> int:
    checkpoint_save = cfg.paths.checkpoint_save
    if not checkpoint_save:
        log.error("checkpoint.save not configured, cannot export")
        return 1

    hf_output = cfg.paths.hf_output or str(
        cfg.paths.shared_dir / "exports" / f"{cfg.model.name}_hf"
    )

    ret = _convert_single_checkpoint_to_hf(cfg, log, checkpoint_save, hf_output)
    if ret != 0:
        return ret
    cfg.runtime.export_output = hf_output

    if cfg.ais.upload_checkpoints and checkpoint_save:
        ret = _convert_checkpoints_to_hf(cfg, log, checkpoint_save)
        if ret != 0:
            return ret

    return 0


def _convert_checkpoints_to_hf(cfg: PipelineConfig, log: Log, checkpoint_save: str) -> int:
    # Best-effort: 单个中间 checkpoint 转换失败不中止流程，最终产物已在调用前单独导出
    ckpt_base = Path(checkpoint_save)
    if not ckpt_base.exists():
        if cfg.dry_run:
            log.info(f"[dry-run] Checkpoint dir {ckpt_base} (would convert if exists)")
            return 0
        log.warn(f"Checkpoint dir not found: {ckpt_base}")
        return 0

    iter_dirs = sorted(ckpt_base.glob("iter_*"))
    if not iter_dirs:
        log.warn(f"No iter_* checkpoint dirs found in {ckpt_base}")
        return 0

    failed_checkpoints: list[str] = []
    for ckpt_dir in iter_dirs:
        iter_name = ckpt_dir.name.replace("_", "-")
        hf_output = str(cfg.paths.shared_dir / "exports" / "hf_checkpoints" / iter_name)

        ret = _convert_single_checkpoint_to_hf(cfg, log, str(ckpt_dir), hf_output, iter_name)
        if ret != 0:
            log.error(f"Failed to convert checkpoint {iter_name}, will continue with remaining checkpoints")
            failed_checkpoints.append(iter_name)
            continue

        cfg.runtime.checkpoint_hf_paths[iter_name] = hf_output

    total = len(iter_dirs)
    succeeded = total - len(failed_checkpoints)
    if failed_checkpoints:
        log.warn(f"Checkpoint conversion summary: {succeeded}/{total} succeeded, "
                 f"{len(failed_checkpoints)} skipped — {', '.join(failed_checkpoints)}")
    else:
        log.success(f"Checkpoint conversion summary: {succeeded}/{total} all succeeded")
    return 0


# =============================================================================
# Step 5: Upload model to AIS
# =============================================================================


def _sanitize_version_name(name: str) -> str:
    """AIS version name 不允许大写字母和 '.'"""
    return name.lower().replace(".", "d").replace("_", "-")


def _parse_iter_step(iter_name: str) -> int:
    """从 iter_name (如 'iter-0000006') 解析 step 数字"""
    try:
        return int(iter_name.replace("iter-", "").lstrip("0") or "0")
    except ValueError:
        return 0


def step_5_upload(cfg: PipelineConfig, log: Log) -> int:
    if not cfg.ais.upload_model_id or not cfg.ais.upload_version_name:
        if cfg.dry_run:
            print("# Step 5: skipped (no AIS upload config)")
        return 0

    upload_path = cfg.runtime.export_output
    if not upload_path:
        upload_path = str(cfg.paths.shared_dir / "exports" / f"{cfg.model.name}_hf")

    if not cfg.dry_run:
        log.step(5, "Upload model to AIS")

    if not Path(upload_path).exists() and not cfg.dry_run:
        log.error(f"Upload path does not exist: {upload_path}")
        return 1

    version_name = _sanitize_version_name(cfg.ais.upload_version_name or "")

    cmd = [
        str(AIS_SCRIPT), "upload",
        "--model_id", cfg.ais.upload_model_id,
        "--version_name", version_name,
        "--version_desc", cfg.ais.upload_version_desc,
        "--file", upload_path,
    ]
    if cfg.ais.project:
        cmd += ["--project", cfg.ais.project]

    ret, output = run_cmd(cmd, log, dry_run=cfg.dry_run)
    if ret != 0:
        return ret

    # 提取 version id（dry_run 时 output 为空，跳过提取）
    if output:
        match = re.search(r"successfully create version info\.\s*id:\s*(\d+)", output)
        if match:
            cfg.ais.upload_version_id = match.group(1)
            log.info(f"Extracted upload version_id: {cfg.ais.upload_version_id}")
        else:
            log.error("Failed to extract version_id from upload output, treating as upload failure")
            return 1

    # ========== 上传已转好的 HF checkpoint（best-effort，失败不中止流程）==========
    if cfg.ais.upload_checkpoints and cfg.runtime.checkpoint_hf_paths:
        base_version = _sanitize_version_name(cfg.ais.upload_version_name or "ckpt")
        failed_uploads: list[str] = []
        skipped_convert: list[str] = []

        # 收集转换阶段已跳过的 checkpoint
        all_iter_names = sorted(cfg.runtime.checkpoint_hf_paths.keys())
        ckpt_base = Path(cfg.paths.checkpoint_save) if cfg.paths.checkpoint_save else None
        if ckpt_base and ckpt_base.exists():
            all_iter_names = sorted(set(
                d.name.replace("_", "-") for d in ckpt_base.glob("iter_*")
            ))
            skipped_convert = [n for n in all_iter_names if n not in cfg.runtime.checkpoint_hf_paths]

        for iter_name, hf_output in cfg.runtime.checkpoint_hf_paths.items():
            ckpt_version_name = f"{base_version}-{iter_name}"

            if not cfg.dry_run:
                log.step(5, f"Upload HF checkpoint {iter_name} to AIS")
            upload_cmd = [
                str(AIS_SCRIPT), "upload",
                "--model_id", cfg.ais.upload_model_id,
                "--version_name", ckpt_version_name,
                "--version_desc", f"checkpoint {iter_name} -> HF",
                "--file", hf_output,
            ]
            if cfg.ais.project:
                upload_cmd += ["--project", cfg.ais.project]

            ret, ckpt_output = run_cmd(upload_cmd, log, dry_run=cfg.dry_run)
            if ret != 0:
                log.error(f"Failed to upload HF checkpoint {iter_name}, will continue with remaining checkpoints")
                failed_uploads.append(iter_name)
                continue

            if ckpt_output:
                ckpt_match = re.search(r"successfully create version info\.\s*id:\s*(\d+)", ckpt_output)
                if ckpt_match:
                    ckpt_version_id = ckpt_match.group(1)
                    step = _parse_iter_step(iter_name)
                    cfg.ais.checkpoint_versions.append({
                        "ais_model_id": cfg.ais.upload_model_id or "",
                        "ais_model_version": ckpt_version_id,
                        "checkpoint_step": step,
                    })
                    log.info(f"Extracted checkpoint version_id: {ckpt_version_id} (step={step})")
                else:
                    log.warn(f"Failed to extract version_id for checkpoint {iter_name}")

        total = len(all_iter_names)
        uploaded = len(cfg.runtime.checkpoint_hf_paths) - len(failed_uploads)
        parts = [f"{uploaded}/{total} uploaded"]
        if skipped_convert:
            parts.append(f"{len(skipped_convert)} skipped at conversion ({', '.join(skipped_convert)})")
        if failed_uploads:
            parts.append(f"{len(failed_uploads)} failed at upload ({', '.join(failed_uploads)})")
        summary = ", ".join(parts)
        if failed_uploads or skipped_convert:
            log.warn(f"Checkpoint upload summary: {summary}")
        else:
            log.success(f"Checkpoint upload summary: {summary}")

    return 0


def step_6_cleanup(cfg: PipelineConfig, log: Log, success: bool = False) -> int:
    """清理共享存储中间产物。三重安全校验防止误删。
    - 成功：释放磁盘空间，仅保留 tensorboard, log 与 megatron-{exp_id}-{run_id}.yaml，方便排查问题
    - 失败：不删除，便于排查
    """
    shared_dir = str(cfg.paths.shared_dir)

    if not success:
        log.info("Pipeline failed, skipping cleanup to preserve debug files")
        return 0

    if not cfg.ais.run_id:
        log.warn("Skip cleanup: run_id 为空")
        return 0
    if SHARED_DIR_SAFEGUARD not in shared_dir:
        log.warn(f"Skip cleanup: 路径不包含 '{SHARED_DIR_SAFEGUARD}'，拒绝删除: {shared_dir}")
        return 0
    if not shared_dir.endswith(cfg.ais.run_id):
        log.warn(f"Skip cleanup: 路径末尾不是 run_id({cfg.ais.run_id})，拒绝删除: {shared_dir}")
        return 0

    if not cfg.paths.shared_dir.exists():
        log.info(f"Nothing to clean: {cfg.paths.shared_dir}")
        return 0

    yaml_filename = f"megatron-{cfg.ais.exp_id}-{cfg.ais.run_id}.yaml"
    keep = {yaml_filename, "tensorboard","log"}

    log.step(6, f"Selective cleanup (keeping: {keep})")
    # 共享日志写在 shared_dir/logs/ 下，删除该目录前必须停止写入，否则 rmtree 与 append 冲突
    log.shared_log_file = None
    for item in cfg.paths.shared_dir.iterdir():
        if item.name in keep:
            log.info(f"Keeping: {item.name}")
            continue
        try:
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
            log.info(f"Deleted: {item.name}")
        except Exception as e:
            log.warn(f"Failed to delete {item}: {e}")

    log.success(f"Selective cleanup done, retained: {[str(cfg.paths.shared_dir / k) for k in keep]}")
    return 0


# =============================================================================
# Post Process（Compass 模式专用）
# =============================================================================

def post_process(cfg: PipelineConfig, log: Log, success: bool) -> int:
    """更新 Compass Admin 实验状态。"""
    if cfg.from_cli:
        return 0

    from compass_admin_cli import update_experiment_run

    log.step(7, "Post Process: Update Experiment Status")

    status = 2 if success else 3
    request = {
        "ais_experiment_id": cfg.ais.exp_id,
        "ais_experiment_run_id": cfg.ais.run_id,
        "status": status,
        "completed_at": int(time.time()),
    }

    export_output = cfg.runtime.export_output
    if success and export_output:
        output_models: list[dict] = [{
            "ais_model_id": cfg.ais.upload_model_id or "",
            "ais_model_version": cfg.ais.upload_version_id or "",
            "checkpoint_step": 0,
        }]
        if cfg.ais.checkpoint_versions:
            output_models.extend(cfg.ais.checkpoint_versions)
        request["output_models"] = output_models
        try:
            config_path = Path(export_output) / "config.json"
            if config_path.exists():
                with open(config_path) as f:
                    request["model_config"] = json.load(f)
        except Exception as e:
            log.warn(f"Failed to read model config: {e}")

    try:
        resp = update_experiment_run(cfg.ais.exp_id, cfg.ais.run_id, request)
        if resp.get("code") == 0 or resp.get("success"):
            log.info("Experiment status updated successfully")
        else:
            log.warn(f"Experiment status update returned: {resp}")
    except Exception as e:
        log.error(f"Failed to update experiment status: {e}")
        log.error(f"Request was: {request}")

    return 0
