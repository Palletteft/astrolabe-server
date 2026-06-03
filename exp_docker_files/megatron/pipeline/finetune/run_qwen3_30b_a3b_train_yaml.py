#!/usr/bin/env python3
"""
Qwen3-30B-A3B MoE Finetuning Script with YAML and CLI Configuration Overrides.

所有参数优先从 YAML 配置文件读取 (paths.hf_model, paths.pretrained_checkpoint, paths.peft)，
也可以通过 CLI 覆盖。

Examples:
    1) 只用 YAML 配置文件 (推荐):
       $ torchrun --nproc_per_node=8 run_qwen3_30b_a3b_train_yaml.py \
           --config-file scripts/qwen3/config/qwen3_30b_a3b_finetune_lora.yaml

    2) CLI 覆盖 YAML 中的路径:
       $ torchrun --nproc_per_node=8 run_qwen3_30b_a3b_train_yaml.py \
           --config-file scripts/qwen3/config/qwen3_30b_a3b_finetune_lora.yaml \
           --hf-path /path/to/another_model

    3) CLI key=value 覆盖:
       $ torchrun --nproc_per_node=8 run_qwen3_30b_a3b_train_yaml.py \
           --config-file config.yaml \
           train.train_iters=500 optimizer.finetune_lr=5e-5
"""

import argparse
import logging
import os
import sys

from omegaconf import OmegaConf

from megatron.bridge.data.datasets.packed_sequence import PackedSequenceSpecs
from megatron.bridge.recipes.qwen.qwen3_moe import qwen3_30b_a3b_finetune_config
from megatron.bridge.recipes.utils.finetune_utils import default_peft_config
from megatron.bridge.training.config import FinetuningDatasetConfig
from megatron.bridge.training.finetune import finetune
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.utils.omegaconf_utils import (
    apply_overrides,
    create_omegaconf_dict_config,
    parse_hydra_overrides,
)
from megatron.bridge.utils.common_utils import get_rank_safe


logger = logging.getLogger(__name__)


def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="Finetune Qwen3-30B-A3B MoE with YAML and CLI overrides",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--config-file",
        type=str,
        default=None,
        help="Path to the YAML override file",
    )
    parser.add_argument(
        "--hf-path",
        type=str,
        default=None,
        help="Path to HuggingFace model directory (for model config and tokenizer).",
    )
    parser.add_argument(
        "--pretrained-checkpoint",
        type=str,
        default=None,
        help="Path to Megatron-format pretrained checkpoint (required for weight loading).\n"
             "Use convert_hf_to_megatron.sh to convert HF models first.",
    )
    parser.add_argument(
        "--peft",
        type=str,
        default=None,
        choices=["lora", "dora", "none"],
        help="PEFT method: lora, dora, or none (full SFT). Default: read from YAML config, fallback to lora",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args, cli_dotlist_overrides = parser.parse_known_args()
    return args, cli_dotlist_overrides


def main():
    args, cli_overrides = parse_cli_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # Pre-read YAML config to get paths and peft when CLI args are not provided
    hf_path = args.hf_path
    pretrained_checkpoint = args.pretrained_checkpoint
    peft_str = args.peft

    if args.config_file and os.path.exists(args.config_file):
        pre_cfg = OmegaConf.load(args.config_file)
        paths_cfg = pre_cfg.get("paths", {})
        if paths_cfg:
            if hf_path is None and paths_cfg.get("hf_model"):
                hf_path = str(paths_cfg["hf_model"])
                logger.info(f"Using hf_model from YAML config: {hf_path}")
            if pretrained_checkpoint is None and paths_cfg.get("pretrained_checkpoint"):
                pretrained_checkpoint = str(paths_cfg["pretrained_checkpoint"])
                logger.info(f"Using pretrained_checkpoint from YAML config: {pretrained_checkpoint}")
            if peft_str is None and paths_cfg.get("peft") is not None:
                peft_str = str(paths_cfg["peft"])
                logger.info(f"Using peft from YAML config: {peft_str}")

    # Default peft to lora if not specified anywhere
    if peft_str is None:
        peft_str = "lora"

    if hf_path is None and pretrained_checkpoint is None:
        logger.error(
            "Must specify at least one of --hf-path or --pretrained-checkpoint.\n"
            "  --hf-path: provides model architecture config + tokenizer\n"
            "  --pretrained-checkpoint: provides Megatron-format weights (required for PEFT)\n"
            "  Both can be specified together."
        )
        sys.exit(1)

    peft_method = None if peft_str == "none" else peft_str

    cfg = qwen3_30b_a3b_finetune_config(
        hf_path=hf_path,
        pretrained_checkpoint=pretrained_checkpoint,
        peft=peft_method,
    )
    logger.info("Loaded Qwen3-30B-A3B MoE finetune base configuration")

    #if get_rank_safe() == 0:
    #    cfg.print_yaml()

    merged_omega_conf, excluded_fields = create_omegaconf_dict_config(cfg)

    if args.config_file:
        if not os.path.exists(args.config_file):
            logger.error(f"Override YAML file not found: {args.config_file}")
            sys.exit(1)
        logger.info(f"Loading YAML overrides from: {args.config_file}")
        yaml_overrides = OmegaConf.load(args.config_file)
        merged_omega_conf = OmegaConf.merge(merged_omega_conf, yaml_overrides)

    if cli_overrides:
        logger.info(f"Applying CLI overrides: {cli_overrides}")
        merged_omega_conf = parse_hydra_overrides(merged_omega_conf, cli_overrides)

    final_overrides = OmegaConf.to_container(merged_omega_conf, resolve=True)
    apply_overrides(cfg, final_overrides, excluded_fields)

    # Dataset override: when user specifies dataset_root in YAML, use local JSONL
    ds_overrides = final_overrides.get("dataset", {})
    if ds_overrides.get("dataset_root"):
        packed_specs = None
        ps = ds_overrides.get("packed_sequence_specs")
        if isinstance(ps, dict):
            ps.pop("_target_", None)
            packed_specs = PackedSequenceSpecs(**ps)
            packed_specs.packed_sequence_size = ds_overrides.get(
                "seq_length",
                cfg.model.seq_length
            )

        cfg.dataset = FinetuningDatasetConfig(
            dataset_root=ds_overrides.get("dataset_root"),
            seq_length=ds_overrides.get("seq_length", cfg.model.seq_length),
            seed=ds_overrides.get("seed", 1234),
            memmap_workers=ds_overrides.get("memmap_workers", 1),
            dataloader_type=ds_overrides.get("dataloader_type", "batch"),
            num_workers=ds_overrides.get("num_workers", 8),
            do_validation=ds_overrides.get("do_validation", False),
            do_test=ds_overrides.get("do_test", False),
            max_train_samples=ds_overrides.get("max_train_samples"),
            packed_sequence_specs=packed_specs,
            dataset_kwargs=ds_overrides.get("dataset_kwargs"),
            train_epochs=cfg.train.train_epochs,
        )
        logger.info(f"Using local dataset from: {cfg.dataset.dataset_root}")

    # Apply tokenizer overrides from YAML
    tok_overrides = final_overrides.get("tokenizer", {})
    if tok_overrides.get("tokenizer_model") or tok_overrides.get("tokenizer_type"):
        from megatron.bridge.training.config import TokenizerConfig
        cfg.tokenizer = TokenizerConfig(
            tokenizer_type=tok_overrides.get("tokenizer_type", "HuggingFaceTokenizer"),
            tokenizer_model=tok_overrides.get("tokenizer_model"),
            vocab_size=tok_overrides.get("vocab_size"),
            hf_tokenizer_kwargs=tok_overrides.get("hf_tokenizer_kwargs", {"trust_remote_code": True}),
        )
        logger.info(f"Using tokenizer from: {cfg.tokenizer.tokenizer_model}")

    # Validate tokenizer
    if cfg.tokenizer is None:
        logger.error(
            "Tokenizer is not configured. When --hf-path is not provided, "
            "you must specify tokenizer in the YAML config file:\n"
            "  tokenizer:\n"
            "    tokenizer_type: HuggingFaceTokenizer\n"
            "    tokenizer_model: /path/to/tokenizer\n"
            "    hf_tokenizer_kwargs:\n"
            "      trust_remote_code: true"
        )
        sys.exit(1)

    # Apply PEFT overrides from YAML
    peft_overrides = final_overrides.get("peft", {})
    if cfg.peft is not None and peft_overrides:
        if "dim" in peft_overrides:
            cfg.peft.dim = peft_overrides["dim"]
        if "alpha" in peft_overrides:
            cfg.peft.alpha = peft_overrides["alpha"]
        if "dropout" in peft_overrides:
            cfg.peft.dropout = peft_overrides["dropout"]
        if "target_modules" in peft_overrides:
            cfg.peft.target_modules = peft_overrides["target_modules"]
        logger.info(f"PEFT config: dim={cfg.peft.dim}, alpha={cfg.peft.alpha}, targets={cfg.peft.target_modules}")

    if get_rank_safe() == 0:
        logger.info("--- Final Merged Configuration ---")
        cfg.print_yaml()
        logger.info("----------------------------------")

    finetune(config=cfg, forward_step_func=forward_step)


if __name__ == "__main__":
    os.environ["COMPASS_DATA_OPT"] = "1"
    main()
