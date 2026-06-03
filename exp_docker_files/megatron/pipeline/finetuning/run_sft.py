#!/usr/bin/env python3
"""
Unified SFT entrypoint with YAML and CLI configuration overrides.

Examples:
    1) Use a default config selected by --model/--peft:
       $ torchrun --nproc_per_node=8 scripts/finetuning/run_sft.py \
           --config-file scripts/finetuning/config/qwen3_8b/lora.yaml \
           --model qwen3_8b

    2) Override YAML paths from CLI:
       $ torchrun --nproc_per_node=8 scripts/finetuning/run_sft.py \
           --config-file scripts/finetuning/config/compass_v4_1p5b/full.yaml \
           --model compass_v4_1p5b \
           --hf-path /path/to/model \
           --pretrained-checkpoint /path/to/megatron_ckpt

    3) Apply key=value overrides:
       $ torchrun --nproc_per_node=8 scripts/finetuning/run_sft.py \
           --config-file scripts/finetuning/config/qwen3_30b_a3b/lora.yaml \
           --model qwen3_30b_a3b \
           train.train_iters=500 optimizer.finetune_lr=5e-5
"""

import argparse
import logging
import os
import sys
from typing import Callable

from omegaconf import OmegaConf

from megatron.bridge.data.datasets.packed_sequence import PackedSequenceSpecs
from megatron.bridge.training.config import ConfigContainer, FinetuningDatasetConfig
from megatron.bridge.training.finetune import finetune
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.tokenizers.config import TokenizerConfig
from megatron.bridge.training.utils.omegaconf_utils import (
    apply_overrides,
    create_omegaconf_dict_config,
    parse_hydra_overrides,
)
from megatron.bridge.utils.common_utils import get_rank_safe


logger = logging.getLogger(__name__)


def _build_recipe_map() -> dict[str, Callable[..., ConfigContainer]]:
    """Lazily build model_type -> finetune_config function mapping."""
    from megatron.bridge.recipes.compass.compass_moe import (
        compass_245b_a72b_finetune_config,
        compass_v4_6b_a1b_finetune_config,
    )
    from megatron.bridge.recipes.compass.compass_v4 import (
        compass_v4_1p5b_finetune_config,
    )
    from megatron.bridge.recipes.qwen.qwen3 import (
        qwen3_600m_finetune_config,
        qwen3_1p7b_finetune_config,
        qwen3_4b_finetune_config,
        qwen3_8b_finetune_config,
        qwen3_14b_finetune_config,
        qwen3_32b_finetune_config,
    )
    from megatron.bridge.recipes.qwen.qwen3_moe import (
        qwen3_30b_a3b_finetune_config,
        qwen3_235b_a22b_finetune_config,
    )

    return {
        "qwen3_600m": qwen3_600m_finetune_config,
        "qwen3_1p7b": qwen3_1p7b_finetune_config,
        "qwen3_4b": qwen3_4b_finetune_config,
        "qwen3_8b": qwen3_8b_finetune_config,
        "qwen3_14b": qwen3_14b_finetune_config,
        "qwen3_32b": qwen3_32b_finetune_config,
        "qwen3_30b_a3b": qwen3_30b_a3b_finetune_config,
        "qwen3_235b_a22b": qwen3_235b_a22b_finetune_config,
        "compass_v4_1p5b": compass_v4_1p5b_finetune_config,
        "compass_v4_6b_a1b": compass_v4_6b_a1b_finetune_config,
        "compass_max": compass_245b_a72b_finetune_config,
    }


def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="Unified SFT launcher with YAML and CLI overrides",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--config-file",
        type=str,
        default=None,
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Model type. Supported: qwen3_600m, qwen3_1p7b, qwen3_4b, qwen3_8b, "
            "qwen3_14b, qwen3_32b, qwen3_30b_a3b, qwen3_235b_a22b, "
            "compass_v4_1p5b, compass_v4_6b_a1b, compass_max."
        ),
    )
    parser.add_argument(
        "--hf-path",
        type=str,
        default=None,
        help="HF model path (overrides paths.hf_model in YAML).",
    )
    parser.add_argument(
        "--pretrained-checkpoint",
        type=str,
        default=None,
        help="Megatron checkpoint path (overrides paths.pretrained_checkpoint in YAML).",
    )
    parser.add_argument(
        "--peft",
        type=str,
        default=None,
        choices=["lora", "dora", "none"],
        help="PEFT mode. Overrides paths.peft in YAML.",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging.")
    args, cli_dotlist_overrides = parser.parse_known_args()
    return args, cli_dotlist_overrides


def _load_paths_from_yaml(config_file: str | None) -> tuple[str | None, str | None, str | None, str | None]:
    if config_file is None or not os.path.exists(config_file):
        return None, None, None, None

    pre_cfg = OmegaConf.load(config_file)
    paths_cfg = pre_cfg.get("paths", {})
    if not paths_cfg:
        return None, None, None, None

    model_type = paths_cfg.get("model_type")
    hf_path = paths_cfg.get("hf_model")
    pretrained_checkpoint = paths_cfg.get("pretrained_checkpoint")
    peft = paths_cfg.get("peft")

    return (
        str(model_type) if model_type is not None else None,
        str(hf_path) if hf_path is not None else None,
        str(pretrained_checkpoint) if pretrained_checkpoint is not None else None,
        str(peft) if peft is not None else None,
    )


def _apply_dataset_override(cfg: ConfigContainer, final_overrides: dict) -> None:
    ds_overrides = final_overrides.get("dataset", {})
    if not ds_overrides.get("dataset_root"):
        return

    packed_specs = None
    packed_specs_cfg = ds_overrides.get("packed_sequence_specs")
    if isinstance(packed_specs_cfg, dict):
        packed_specs_cfg = dict(packed_specs_cfg)
        packed_specs_cfg.pop("_target_", None)
        packed_specs = PackedSequenceSpecs(**packed_specs_cfg)
        packed_specs.packed_sequence_size = ds_overrides.get(
            "seq_length",
            cfg.model.seq_length,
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
    logger.info("Using local dataset from: %s", cfg.dataset.dataset_root)


def _apply_tokenizer_override(cfg: ConfigContainer, final_overrides: dict) -> None:
    tok_overrides = final_overrides.get("tokenizer", {})
    if not (tok_overrides.get("tokenizer_model") or tok_overrides.get("tokenizer_type")):
        return

    cfg.tokenizer = TokenizerConfig(
        tokenizer_type=tok_overrides.get("tokenizer_type", "HuggingFaceTokenizer"),
        tokenizer_model=tok_overrides.get("tokenizer_model"),
        vocab_size=tok_overrides.get("vocab_size"),
        hf_tokenizer_kwargs=tok_overrides.get(
            "hf_tokenizer_kwargs",
            {"trust_remote_code": True},
        ),
    )
    logger.info("Using tokenizer from: %s", cfg.tokenizer.tokenizer_model)


def _validate_tokenizer(cfg: ConfigContainer) -> None:
    if cfg.tokenizer is not None:
        return

    logger.error(
        "Tokenizer is not configured. When --hf-path is not provided, add tokenizer to YAML:\n"
        "  tokenizer:\n"
        "    tokenizer_type: HuggingFaceTokenizer\n"
        "    tokenizer_model: /path/to/tokenizer\n"
        "    hf_tokenizer_kwargs:\n"
        "      trust_remote_code: true"
    )
    sys.exit(1)


def _apply_peft_override(cfg: ConfigContainer, final_overrides: dict) -> None:
    peft_overrides = final_overrides.get("peft", {})
    if cfg.peft is None or not peft_overrides:
        return

    if "dim" in peft_overrides:
        cfg.peft.dim = peft_overrides["dim"]
    if "alpha" in peft_overrides:
        cfg.peft.alpha = peft_overrides["alpha"]
    if "dropout" in peft_overrides:
        cfg.peft.dropout = peft_overrides["dropout"]
    if "target_modules" in peft_overrides:
        cfg.peft.target_modules = peft_overrides["target_modules"]

    logger.info(
        "PEFT config: dim=%s, alpha=%s, targets=%s",
        cfg.peft.dim,
        cfg.peft.alpha,
        cfg.peft.target_modules,
    )


def main():
    args, cli_overrides = parse_cli_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    os.environ.setdefault("COMPASS_DATA_OPT", "1")

    yaml_model_type, yaml_hf_path, yaml_pretrained_checkpoint, yaml_peft = _load_paths_from_yaml(
        args.config_file
    )

    model_type = args.model if args.model is not None else yaml_model_type
    hf_path = args.hf_path if args.hf_path is not None else yaml_hf_path
    pretrained_checkpoint = (
        args.pretrained_checkpoint
        if args.pretrained_checkpoint is not None
        else yaml_pretrained_checkpoint
    )
    peft_str = args.peft if args.peft is not None else yaml_peft

    if peft_str is None:
        peft_str = "lora"

    recipe_map = _build_recipe_map()
    if model_type is None:
        logger.error(
            "Model type not specified. Use --model or set paths.model_type in YAML.\n"
            "Supported: %s",
            ", ".join(sorted(recipe_map.keys())),
        )
        sys.exit(1)

    if model_type not in recipe_map:
        logger.error(
            "Unknown model type '%s'. Supported: %s",
            model_type,
            ", ".join(sorted(recipe_map.keys())),
        )
        sys.exit(1)

    if hf_path is None and pretrained_checkpoint is None:
        logger.error(
            "Must specify at least one of --hf-path or --pretrained-checkpoint.\n"
            "Both can also be provided via YAML paths.hf_model / paths.pretrained_checkpoint."
        )
        sys.exit(1)

    peft_method = None if peft_str == "none" else peft_str

    cfg = recipe_map[model_type](
        hf_path=hf_path,
        pretrained_checkpoint=pretrained_checkpoint,
        peft=peft_method,
    )
    logger.info("Loaded %s finetune base configuration", model_type)

    merged_omega_conf, excluded_fields = create_omegaconf_dict_config(cfg)

    if args.config_file:
        if not os.path.exists(args.config_file):
            logger.error("Config file not found: %s", args.config_file)
            sys.exit(1)
        logger.info("Loading YAML overrides from: %s", args.config_file)
        yaml_overrides = OmegaConf.load(args.config_file)
        merged_omega_conf = OmegaConf.merge(merged_omega_conf, yaml_overrides)

    if cli_overrides:
        logger.info("Applying CLI overrides: %s", cli_overrides)
        merged_omega_conf = parse_hydra_overrides(merged_omega_conf, cli_overrides)

    final_overrides = OmegaConf.to_container(merged_omega_conf, resolve=True)
    apply_overrides(cfg, final_overrides, excluded_fields)

    _apply_dataset_override(cfg, final_overrides)
    _apply_tokenizer_override(cfg, final_overrides)
    _validate_tokenizer(cfg)
    _apply_peft_override(cfg, final_overrides)

    if get_rank_safe() == 0:
        logger.info("--- Final Merged Configuration ---")
        cfg.print_yaml()
        logger.info("----------------------------------")

    finetune(config=cfg, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
