#!/usr/bin/env python3
"""
CPT Pipeline v2 — 分布式协调版

改造要点（相比 cpt_pipeline.py）：
  - Step 0-2 仅 rank 0 执行，其他 rank 等待
  - Step 3 (HF→Megatron) 在 mp_size=1 时仅 rank 0 执行
  - 路径统一使用共享存储（SHARED_DIR）
  - 复用 pipeline_config.PipelineConfig + pipeline_distributed.RankCoordinator

用法：
  Compass 模式:
    AIP_EXP_ID=xxx AIS_RUN_ID=yyy python3 cpt_pipeline_v2.py
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/work")
sys.path.insert(0, str(Path("/home/work") / "pipeline"))

from compass_admin_cli import (
    apply_cpt_training_config,
    extract_pipeline_args,
    get_exp_config,
    prepare_datasets,
    update_experiment_run,
)
from pipeline_config import (
    PipelineConfig,
    build_config_from_compass,
    _load_yaml,
    SHARED_DIR,
)
from pipeline_distributed import (
    STEP_POLICY_CPT,
    RankCoordinator,
    barrier_signal,
    barrier_wait,
)
from pipeline_steps import Log, LOG_DIR

import yaml

PROJECT_DIR = Path("/home/work")
AIS_SCRIPT = PROJECT_DIR / "ais_model_upload.sh"
CONVERT_HF_TO_MEGATRON = PROJECT_DIR / "conversions/convert_hf_to_megatron.sh"
PREPROCESS_DATA = PROJECT_DIR / "cpt/preprocess_data.sh"
RUN_CPT = PROJECT_DIR / "cpt/run_cpt.sh"
EXPORT_CHECKPOINT = PROJECT_DIR / "cpt/export_checkpoint.sh"


# =============================================================================
# Helpers
# =============================================================================

def run_cmd(cmd, log: Log, env=None):
    cmd_str = " ".join(str(c) for c in cmd)
    log.info(f"Executing: {cmd_str}")
    merged_env = {**os.environ, **(env or {})}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=merged_env)
    lines = []
    for line in proc.stdout:
        lines.append(line)
        sys.stdout.write(line)
        sys.stdout.flush()
    proc.wait()
    output = "".join(lines)
    if proc.returncode != 0:
        log.error(f"Command failed with exit code {proc.returncode}")
    return proc.returncode, output


def _cpt_hf_model_path(cfg: PipelineConfig) -> str:
    """CPT 下载 HF 模型的共享存储路径。"""
    return str(cfg.paths.shared_dir / "models" / cfg.model.name)


def _cpt_data_prefix(cfg: PipelineConfig) -> str:
    """CPT 预处理数据的共享存储路径前缀。"""
    return str(cfg.paths.shared_dir / "data" / "cpt" / "preprocessed")


def _cpt_export_path(cfg: PipelineConfig) -> str:
    """CPT 导出 HF checkpoint 的路径。"""
    return str(cfg.paths.shared_dir / "exports" / f"{cfg.model.name}_cpt_hf")


def _parse_yaml_from_exp_config(exp_config: dict) -> dict:
    """从实验配置中提取嵌入的 YAML 内容。"""
    data = exp_config.get("data", {})
    training_config_list = data.get("training_config_list", [])
    if isinstance(training_config_list, str):
        training_config_list = json.loads(training_config_list)
    yaml_content = training_config_list[0].get("file_content", "")
    return yaml.safe_load(yaml_content)


# =============================================================================
# Config building (Compass mode)
# =============================================================================

def _build_config_compass(log: Log) -> tuple[PipelineConfig, dict]:
    """Compass 模式构造配置：rank 0 执行 preparation，其他 rank 等待。

    Returns:
        (cfg, dataset_result)
        dataset_result: {"paths": [...], "ratios": [...]}
    """
    exp_id = os.environ.get("AIP_EXP_ID", "")
    run_id = os.environ.get("AIS_RUN_ID", "")
    if not exp_id or not run_id:
        raise ValueError("Compass mode requires env AIP_EXP_ID and AIS_RUN_ID")

    rank = int(os.environ.get("RANK", "0"))
    yaml_path = SHARED_DIR / f"cpt-{exp_id}-{run_id}.yaml"

    exp_config = get_exp_config(exp_id, run_id)
    ais_args = extract_pipeline_args(exp_config)
    dataset_result = {"paths": [], "ratios": []}

    if rank == 0:
        # Preparation: 解析嵌入 YAML 获取 model_type，派生路径
        yaml_cfg = _parse_yaml_from_exp_config(exp_config)
        paths_cfg = yaml_cfg.get("paths", {})
        model_type = paths_cfg.get("model_type", "qwen3_600m")

        # 下载数据集（CPT 模式：不合并，返回各路径+比例）
        dataset_result = prepare_datasets(exp_config, data_dir=SHARED_DIR / "datasets", task_type="cpt")
        log.info(f"Datasets prepared: {dataset_result}")

        # 生成训练 YAML（路径替换已由后端完成，此处直接写入 file_content）
        apply_cpt_training_config(
            exp_config=exp_config,
            yaml_path=yaml_path,
        )
        log.info(f"Training config written to {yaml_path}")

        # Barrier: 通知其他 rank YAML + 数据集已就绪
        barrier_signal(0, SHARED_DIR, log)
    else:
        log.info(f"Rank {rank}: waiting for preparation (YAML + datasets)")
        barrier_wait(0, SHARED_DIR, log)

    # 所有 rank: 从生成的 YAML 构建 PipelineConfig
    yaml_data = _load_yaml(yaml_path)

    cfg = build_config_from_compass(
        exp_id=exp_id,
        run_id=run_id,
        yaml_path=yaml_path,
        yaml_data=yaml_data,
        ais_args=ais_args,
    )

    return cfg, dataset_result


# =============================================================================
# Step functions
# =============================================================================

def step_1_download(cfg: PipelineConfig, log: Log) -> int:
    """从 AIS 下载 HF 基础模型到共享存储。"""
    log.step(1, "Download base model from AIS")

    if cfg.ais.download_model_id and cfg.ais.download_version_id:
        hf_model_path = _cpt_hf_model_path(cfg)
        Path(hf_model_path).mkdir(parents=True, exist_ok=True)
        ret, _ = run_cmd([
            str(AIS_SCRIPT), "download",
            "--model_id", cfg.ais.download_model_id,
            "--version_id", cfg.ais.download_version_id,
            "--output_path", hf_model_path,
            *(["--project", cfg.ais.project] if cfg.ais.project else []),
        ], log)
        return ret
    else:
        log.info("No AIS model specified, skipping download")
        return 0


def step_2_preprocess(cfg: PipelineConfig, log: Log, dataset_result: dict) -> int:
    """数据预处理（tokenize）。多数据集时逐个分词。"""
    log.step(2, "Data preprocessing")

    base_prefix = _cpt_data_prefix(cfg)
    hf_model_path = _cpt_hf_model_path(cfg)
    tokenizer_model = hf_model_path if Path(hf_model_path).exists() else cfg.model.hf_model

    paths = dataset_result.get("paths", [])
    if not paths:
        log.error("No dataset paths to preprocess")
        return 1

    for i, ds_path in enumerate(paths):
        prefix = f"{base_prefix}_{i}" if len(paths) > 1 else base_prefix
        Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        log.info(f"Preprocessing dataset {i+1}/{len(paths)}: {ds_path} -> {prefix}")
        ret, _ = run_cmd([
            "bash", str(PREPROCESS_DATA),
            "--input", ds_path,
            "--output-prefix", prefix,
            "--tokenizer-model", tokenizer_model,
            "--shuffle",
        ], log)
        if ret != 0:
            return ret
    return 0


def step_3_convert(cfg: PipelineConfig, log: Log) -> int:
    """HF -> Megatron 格式转换。"""
    log.step(3, "HF -> Megatron format conversion")

    ret, _ = run_cmd([
        "bash", str(CONVERT_HF_TO_MEGATRON),
        "--hf-model", _cpt_hf_model_path(cfg),
        "--megatron-path", cfg.paths.megatron_path,
        "--tp", str(cfg.model.tp),
        "--pp", str(cfg.model.pp),
        "--ep", str(cfg.model.ep),
        "--etp", str(cfg.model.etp),
    ], log)
    return ret


def step_4_train(cfg: PipelineConfig, log: Log) -> int:
    """CPT 训练（所有节点参与）。"""
    log.step(4, "CPT Training")

    ret, _ = run_cmd([
        "bash", str(RUN_CPT),
        "--config", str(cfg.config_file),
    ], log)
    return ret


def step_5_export(cfg: PipelineConfig, log: Log) -> tuple[int, str]:
    """导出 checkpoint (Megatron -> HF)。"""
    log.step(5, "Export checkpoint (Megatron -> HF)")

    export_path = _cpt_export_path(cfg)
    ret, _ = run_cmd([
        "bash", str(EXPORT_CHECKPOINT),
        "--config", str(cfg.config_file),
        "--hf-output", export_path,
        "--tp", str(cfg.model.tp),
        "--pp", str(cfg.model.pp),
        "--ep", str(cfg.model.ep),
        "--etp", str(cfg.model.etp),
    ], log)
    return ret, export_path if ret == 0 else ""


def step_6_upload(cfg: PipelineConfig, log: Log, export_output: str) -> tuple[int, str]:
    """上传模型到 AIS，返回 (returncode, version_id)。"""
    log.step(6, "Upload model to AIS")

    if not (cfg.ais.upload_model_id and cfg.ais.upload_version_name):
        log.info("No AIS upload target specified, skipping")
        return 0, ""

    version_name = cfg.ais.upload_version_name.lower().replace(".", "d")
    ret, upload_output = run_cmd([
        str(AIS_SCRIPT), "upload",
        "--model_id", cfg.ais.upload_model_id,
        "--version_name", version_name,
        "--version_desc", "Megatron CPT training",
        "--file", export_output,
        *(["--project", cfg.ais.project] if cfg.ais.project else []),
    ], log)
    if ret != 0:
        return ret, ""

    match = re.search(r"successfully create version info\.\s*id:\s*(\d+)", upload_output)
    if match:
        version_id = match.group(1)
        log.info(f"Extracted upload version_id: {version_id}")
    else:
        version_id = ""
        log.error("Failed to extract version_id from ais upload output")

    return ret, version_id


def post_process(cfg: PipelineConfig, log: Log, export_output: str,
                 upload_version_id: str, success: bool):
    """Rank 0: 回调实验状态。"""
    try:
        request = {
            "ais_experiment_id": cfg.ais.exp_id,
            "ais_experiment_run_id": cfg.ais.run_id,
            "status": 2 if success else 3,
            "completed_at": int(time.time()),
        }
        if success and export_output:
            request["output_models"] = [{
                "ais_model_id": cfg.ais.upload_model_id,
                "ais_model_version": upload_version_id,
                "checkpoint_step": 0,
            }]
        update_experiment_run(cfg.ais.exp_id, cfg.ais.run_id, request)
        log.info(f"Experiment status updated: {'SUCCESS' if success else 'FAILED'}")
    except Exception as e:
        log.error(f"Failed to update experiment status: {e}")


# =============================================================================
# Main
# =============================================================================

def main():
    exp_id = os.environ.get("AIP_EXP_ID", "")
    run_id = os.environ.get("AIS_RUN_ID", "")
    if not exp_id or not run_id:
        print("\033[31m[ERROR]\033[0m AIP_EXP_ID and AIS_RUN_ID environment variables are required",
              flush=True)
        sys.exit(1)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    # 本地日志 + 共享存储日志
    shared_log_dir = SHARED_DIR / "logs"
    shared_log_dir.mkdir(parents=True, exist_ok=True)
    shared_log_file = shared_log_dir / f"cpt_pipeline_{timestamp}.log"
    log = Log(LOG_DIR / f"cpt_pipeline_{timestamp}.log", shared_log_file=shared_log_file)

    # === 构造配置（含 preparation + barrier）===
    try:
        cfg, dataset_result = _build_config_compass(log)
    except Exception as e:
        log.error(f"Config error: {e}")
        if int(os.environ.get("RANK", "0")) == 0:
            try:
                update_experiment_run(exp_id, run_id, {
                    "ais_experiment_id": exp_id,
                    "ais_experiment_run_id": run_id,
                    "status": 3,
                    "completed_at": int(time.time()),
                })
                log.info("Experiment status updated to FAILED")
            except Exception as ue:
                log.error(f"Failed to update experiment status: {ue}")
        sys.exit(1)

    rank = cfg.distributed.rank

    log.info("=" * 50)
    log.info(" CPT Pipeline v2")
    log.info("=" * 50)
    log.info(f"  Rank:         {rank}")
    log.info(f"  Exp ID:       {cfg.ais.exp_id}")
    log.info(f"  Run ID:       {cfg.ais.run_id}")
    log.info(f"  Model:        {cfg.model.name}")
    log.info(f"  TP={cfg.model.tp}, PP={cfg.model.pp}, EP={cfg.model.ep}, ETP={cfg.model.etp} (mp_size={cfg.model.mp_size})")
    log.info("=" * 50)

    # === RankCoordinator ===
    coord = RankCoordinator(
        rank=rank,
        mp_size=cfg.model.mp_size,
        shared_dir=cfg.paths.shared_dir,
        policy=STEP_POLICY_CPT,
    )

    # === 编排 Steps 1-6 ===
    steps = [
        ("step_1_download",   1),
        ("step_2_preprocess", 2),
        ("step_3_convert",    3),
        ("step_4_train",      4),
        ("step_5_export",     5),
        ("step_6_upload",     6),
    ]

    export_output = ""
    upload_version_id = ""
    success = False

    try:
        for step_name, step_num in steps:
            if not coord.should_execute(step_name):
                if coord.needs_barrier_wait(step_name):
                    log.info(f"Rank {rank}: waiting for {step_name} barrier")
                    barrier_wait(step_num, cfg.paths.shared_dir, log)
                else:
                    log.info(f"Rank {rank}: skip {step_name}")
                continue

            # 执行步骤
            if step_name == "step_2_preprocess":
                ret = step_2_preprocess(cfg, log, dataset_result)
            elif step_name == "step_5_export":
                ret, export_output = step_5_export(cfg, log)
            elif step_name == "step_6_upload":
                ret, upload_version_id = step_6_upload(cfg, log, export_output)
            else:
                step_fn = {
                    "step_1_download": step_1_download,
                    "step_3_convert":  step_3_convert,
                    "step_4_train":    step_4_train,
                }[step_name]
                ret = step_fn(cfg, log)

            if ret != 0:
                raise RuntimeError(f"Pipeline failed at {step_name}")

            # 发 barrier（mp_size=1 时 rank 0 完成后通知 workers）
            if coord.needs_barrier_after(step_name):
                barrier_signal(step_num, cfg.paths.shared_dir, log)

        success = True
        log.success(f"CPT Pipeline v2 completed on node rank {rank}!")

    except Exception as e:
        log.error(f"Pipeline failed: {e}")
        success = False

    finally:
        if rank == 0:
            post_process(cfg, log, export_output, upload_version_id, success=success)

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
