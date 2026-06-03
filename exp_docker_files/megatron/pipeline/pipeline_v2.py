#!/usr/bin/env python3
"""
Megatron SFT Pipeline v2 — 入口 + 编排

用法：
  CLI 模式:
    python3 pipeline_v2.py --config qwen3_8b_lora.yaml
    python3 pipeline_v2.py --config qwen3_8b_lora.yaml --ais-download 39614 64560 --ais-upload 39614 v1.0 --ais-project 100476
    python3 pipeline_v2.py --config qwen3_8b_lora.yaml --step 3
    python3 pipeline_v2.py --config qwen3_8b_lora.yaml --dry-run

  Compass 模式:
    AIP_EXP_ID=351525 AIS_RUN_ID=1616262 python3 pipeline_v2.py
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

from pipeline_config import (
    PipelineConfig,
    build_config_from_cli,
    build_config_from_compass,
    _load_yaml,
    SHARED_DIR,
    yaml_get,
)
from pipeline_distributed import (
    RankCoordinator,
    barrier_signal,
    barrier_wait,
)
from pipeline_steps import (
    Log, LOG_DIR,
    step_1_download,
    step_2_convert,
    step_3_train,
    step_4_export,
    step_5_upload,
    step_6_cleanup,
    post_process,
)

from compass_admin_cli import (
    update_experiment_run,
    get_exp_config,
    prepare_datasets,
    prepare_missing_merged_preprocessed_sft_cache,
    prepare_missing_preprocessed_sft_cache,
    prepare_merged_preprocessed_sft_cache,
    prepare_preprocessed_sft_cache,
    apply_sft_training_config,
    extract_pipeline_args,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Megatron SFT Pipeline v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
CLI 模式 (--config):
  python3 pipeline_v2.py --config qwen3_8b_lora.yaml
  python3 pipeline_v2.py --config qwen3_8b_lora.yaml --ais-download 39614 64560 --ais-upload 39614 v1.0

Compass 模式 (env AIP_EXP_ID + AIS_RUN_ID):
  AIP_EXP_ID=351525 AIS_RUN_ID=1616262 python3 pipeline_v2.py
""",
    )
    parser.add_argument("--config", "-c", type=str, default="",
                        help="SFT YAML 配置文件路径（CLI 模式必需）")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅打印命令，不执行")
    parser.add_argument("--ais-download", nargs=2, metavar=("MODEL_ID", "VERSION_ID"),
                        help="从 AIS 下载模型")
    parser.add_argument("--ais-upload", nargs=2, metavar=("MODEL_ID", "VERSION_NAME"),
                        help="上传模型到 AIS")
    parser.add_argument("--ais-project", type=str, default="",
                        help="AIS 项目 ID")
    parser.add_argument("--ais-version-desc", type=str, default="",
                        help="AIS 版本描述")
    parser.add_argument("--no-cleanup", action="store_true",
                        help="跳过清理中间产物")
    return parser.parse_args()


def _build_config_compass(args: argparse.Namespace, log: Log) -> PipelineConfig:
    """Compass 模式构造配置：rank 0 执行 preparation，其他 rank 等待。"""
    exp_id = os.environ.get("AIP_EXP_ID", "")
    run_id = os.environ.get("AIS_RUN_ID", "")
    if not exp_id or not run_id:
        raise ValueError("Compass mode requires env AIP_EXP_ID and AIS_RUN_ID")

    rank = int(os.environ.get("RANK", "0"))
    shared_dir = SHARED_DIR
    yaml_path = shared_dir / f"megatron-{exp_id}-{run_id}.yaml"

    if rank == 0:
        # Preparation: 下载数据集、生成 YAML
        exp_config = get_exp_config(exp_id, run_id)
        log.info(f"Fetched experiment config for exp={exp_id}, run={run_id}")

        dataset_path = ""
        cache_hit = prepare_preprocessed_sft_cache(exp_config)
        if not cache_hit:
            cache_hit = prepare_merged_preprocessed_sft_cache(exp_config)
        if cache_hit:
            log.info("Preprocessed SFT cache prepared, skipping raw dataset merge")
        else:
            dataset_path = prepare_datasets(exp_config, data_dir=shared_dir / "datasets")
            log.info(f"Datasets prepared: {dataset_path}")
            local_cache_prepared = prepare_missing_preprocessed_sft_cache(exp_config, dataset_path)
            if not local_cache_prepared:
                local_cache_prepared = prepare_missing_merged_preprocessed_sft_cache(exp_config, dataset_path)
            if local_cache_prepared:
                log.info("Prepared local fallback SFT cache from raw dataset and attempted to persist it")

        apply_sft_training_config(exp_config, dataset_path, yaml_path)
        log.info(f"Training config written to {yaml_path}")

        # Barrier: 通知其他 rank YAML 已就绪
        barrier_signal(0, shared_dir, log)

        ais_args = extract_pipeline_args(exp_config)
    else:
        # 等待 rank 0 生成 YAML
        log.info(f"Rank {rank}: waiting for preparation (YAML generation)")
        barrier_wait(0, shared_dir, log)

        # 从 API 获取 AIS 参数
        exp_config = get_exp_config(exp_id, run_id)
        ais_args = extract_pipeline_args(exp_config)

    yaml_data = _load_yaml(yaml_path)

    return build_config_from_compass(
        exp_id=exp_id,
        run_id=run_id,
        yaml_path=yaml_path,
        yaml_data=yaml_data,
        ais_args=ais_args,
        dry_run=args.dry_run,
    )


def _print_banner(cfg: PipelineConfig, log: Log):
    """打印运行参数 banner。"""
    log.info("=" * 50)
    log.info(" Megatron SFT Pipeline v2")
    log.info("=" * 50)
    if cfg.from_cli:
        log.info("  Mode:         CLI")
    else:
        log.info("  Mode:         Compass")
        log.info(f"  Exp ID:       {cfg.ais.exp_id}")
        log.info(f"  Run ID:       {cfg.ais.run_id}")
    log.info(f"  Config:       {cfg.config_file}")
    log.info(f"  Shared Dir:   {cfg.paths.shared_dir}")
    log.info(f"  PEFT Mode:    {cfg.model.peft}")
    log.info(f"  Dry Run:      {cfg.dry_run}")
    log.info("-" * 50)
    log.info(f"  Model:        {cfg.model.name}")
    log.info(f"  HF Model:     {cfg.model.hf_model}")
    log.info(f"  Megatron:     {cfg.paths.megatron_path}")
    log.info(f"  Checkpoint:   {cfg.paths.checkpoint_save}")
    log.info(f"  TP={cfg.model.tp}, PP={cfg.model.pp}, EP={cfg.model.ep}, ETP={cfg.model.etp} (mp_size={cfg.model.mp_size})")
    log.info(f"  NNODES={cfg.distributed.nnodes}, NPROC_PER_NODE={cfg.distributed.nproc_per_node}")
    log.info(f"  MASTER={cfg.distributed.master_addr}:{cfg.distributed.master_port}")
    log.info("-" * 50)
    log.info(f"  AIS Download: {cfg.ais.download_model_id or '<not set>'} / {cfg.ais.download_version_id or '<not set>'}")
    log.info(f"  AIS Upload:   {cfg.ais.upload_model_id or '<not set>'} / {cfg.ais.upload_version_name or '<not set>'}")
    log.info("=" * 50)


def _copy_logs_and_tensorboard(cfg: PipelineConfig, log: Log):
    """将 tensorboard 和训练日志拷贝到 shared_dir（无论成功失败都执行）。
    每台机器拷贝到以 RANK 区分的子目录，避免互相覆盖。
    """
    rank = cfg.distributed.rank

    tb_dir = yaml_get(cfg.yaml_data, "logger.tensorboard_dir", "")
    if tb_dir:
        tb_src = Path(tb_dir)
        if tb_src.exists():
            tb_src_abs = tb_src.resolve()
            shared_dir_abs = cfg.paths.shared_dir.resolve()
            if tb_src_abs.is_relative_to(shared_dir_abs):
                log.info(f"Tensorboard already in shared_dir, skipping copy")
            else:
                try:
                    tb_dest = cfg.paths.shared_dir / "tensorboard" / f"rank_{rank}"
                    shutil.copytree(tb_src, tb_dest, dirs_exist_ok=True)
                    log.info(f"Copied tensorboard from {tb_src} to {tb_dest}")
                except Exception as e:
                    log.warn(f"Failed to copy tensorboard: {e}")

    log_src = Path("/home/work/log")
    if log_src.exists():
        try:
            log_dest = cfg.paths.shared_dir / "log" / f"rank_{rank}"
            shutil.copytree(log_src, log_dest, dirs_exist_ok=True)
            log.info(f"Copied training logs from {log_src} to {log_dest}")
        except Exception as e:
            log.warn(f"Failed to copy training logs: {e}")


def main():
    args = parse_args()

    # === 日志 ===
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"pipeline_{timestamp}.log"
    # Compass 模式：同时写到 SHARED_DIR/logs/ 下，方便从实验目录查看
    shared_log_file = None
    if not args.config and os.environ.get("AIS_RUN_ID"):
        shared_log_dir = SHARED_DIR / "logs"
        shared_log_dir.mkdir(parents=True, exist_ok=True)
        shared_log_file = shared_log_dir / f"pipeline_{timestamp}.log"
    log = Log(log_file, shared_log_file=shared_log_file)

    # 如果有最新代码，替换finetuning/config
    src_config = Path("/opt/Compass-Tuning/scripts/finetuning/config")
    if src_config.exists():
        dst_config = Path("/home/work/finetuning/config")
        shutil.copytree(src_config, dst_config, dirs_exist_ok=True)
        log.info(f"Replaced {dst_config} with latest config from {src_config}")


    # === 构造配置 ===
    try:
        if args.config:
            cfg = build_config_from_cli(args)
        else:
            cfg = _build_config_compass(args, log)
    except Exception as e:
        log.error(f"Config error: {e}")
        # Compass 模式下尝试回报失败状态
        exp_id = os.environ.get("AIP_EXP_ID", "")
        run_id = os.environ.get("AIS_RUN_ID", "")
        if exp_id and run_id and int(os.environ.get("RANK", "0")) == 0:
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

    _print_banner(cfg, log)

    # === Dry run ===
    if cfg.dry_run:
        step_1_download(cfg, log)
        step_2_convert(cfg, log)
        step_3_train(cfg, log)
        step_4_export(cfg, log)
        step_5_upload(cfg, log)
        sys.exit(0)

    # === 更新实验状态为 running（Compass rank 0）===
    if not cfg.from_cli:
        coord_rank = cfg.distributed.rank
        if coord_rank == 0:
            try:
                resp = update_experiment_run(cfg.ais.exp_id, cfg.ais.run_id, {
                    "ais_experiment_id": cfg.ais.exp_id,
                    "ais_experiment_run_id": cfg.ais.run_id,
                    "status": 1,
                })
                log.info(f"Experiment status updated to running: {resp}")
            except Exception as e:
                log.warn(f"Failed to update experiment status: {e}")

    # === RankCoordinator ===
    coord = RankCoordinator(
        rank=cfg.distributed.rank,
        mp_size=cfg.model.mp_size,
        shared_dir=cfg.paths.shared_dir,
    )

    # === 编排 steps ===
    steps = [
        ("step_1_download", 1),
        ("step_2_convert",  2),
        ("step_3_train",    3),
        ("step_4_export",   4),
        ("step_5_upload",   5),
    ]

    step_fns = {
        "step_1_download": step_1_download,
        "step_2_convert":  step_2_convert,
        "step_3_train":    step_3_train,
        "step_4_export":   step_4_export,
        "step_5_upload":   step_5_upload,
    }

    success = False

    try:
        for step_name, step_num in steps:
            if coord.should_execute(step_name):
                ret = step_fns[step_name](cfg, log)

                if ret != 0:
                    raise RuntimeError(f"Pipeline failed at {step_name}")

                # 发 barrier（mp_size=1 时 rank 0 完成后通知 workers）
                if coord.needs_barrier_after(step_name):
                    barrier_signal(step_num, cfg.paths.shared_dir, log)

            elif coord.needs_barrier_wait(step_name):
                # 等待 rank 0 完成
                log.info(f"Rank {coord.rank}: waiting for {step_name} barrier")
                barrier_wait(step_num, cfg.paths.shared_dir, log)

            else:
                log.info(f"Rank {coord.rank}: skip {step_name}")

        success = True
        log.info("=" * 50)
        log.success("Pipeline completed successfully!")
        log.info("=" * 50)
        log.info(f"Logs: {log_file}")

    except Exception as e:
        log.error(f"Pipeline failed: {e}")
        success = False

    finally:
        # 无论成功失败、无论哪个 rank，每台机器都拷贝自己的 tb/log 到 shared_dir
        if not cfg.dry_run:
            try:
                _copy_logs_and_tensorboard(cfg, log)
            except Exception as tb_err:
                log.error(f"Failed to copy logs/tensorboard: {tb_err}")

        if not cfg.from_cli and cfg.distributed.rank == 0:
            post_process(cfg, log, success=success)

        # 最后清除数据
        if not args.no_cleanup and cfg.distributed.rank == 0:
            if coord.should_execute("step_6_cleanup"):
                step_6_cleanup(cfg, log, success=success)

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
