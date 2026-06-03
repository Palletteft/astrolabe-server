#!/usr/bin/env python3
import argparse
import logging
import os
import sys
from typing import Callable

from omegaconf import OmegaConf

from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.utils.omegaconf_utils import (
    apply_overrides,
    create_omegaconf_dict_config,
    parse_hydra_overrides,
)
from megatron.bridge.utils.common_utils import get_rank_safe


logger = logging.getLogger(__name__)


def _build_recipe_map() -> dict[str, Callable[..., ConfigContainer]]:
    """Lazily build model_type -> pretrain_config function mapping."""
    from megatron.bridge.recipes.qwen.qwen3 import (
        qwen3_600m_pretrain_config,
        qwen3_1p7b_pretrain_config,
        qwen3_4b_pretrain_config,
        qwen3_8b_pretrain_config,
        qwen3_14b_pretrain_config,
        qwen3_32b_pretrain_config,
    )
    from megatron.bridge.recipes.qwen.qwen3_moe import (
        qwen3_30b_a3b_pretrain_config,
        qwen3_235b_a22b_pretrain_config,
    )
    from megatron.bridge.recipes.compass.compass_v4 import (
        compass_v4_1p5b_pretrain_config,
    )
    from megatron.bridge.recipes.compass.compass_moe import (
        compass_245b_a72b_pretrain_config,
        compass_v4_6b_a1b_pretrain_config,
    )

    return {
        "qwen3_600m": qwen3_600m_pretrain_config,
        "qwen3_1p7b": qwen3_1p7b_pretrain_config,
        "qwen3_4b": qwen3_4b_pretrain_config,
        "qwen3_8b": qwen3_8b_pretrain_config,
        "qwen3_14b": qwen3_14b_pretrain_config,
        "qwen3_32b": qwen3_32b_pretrain_config,
        "qwen3_30b_a3b": qwen3_30b_a3b_pretrain_config,
        "qwen3_235b_a22b": qwen3_235b_a22b_pretrain_config,
        "compass_v4": compass_v4_1p5b_pretrain_config,
        "compass_v4_6b_a1b": compass_v4_6b_a1b_pretrain_config,
        "compass_max": compass_245b_a72b_pretrain_config,
    }


def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="Continued Pre-Training with YAML and CLI overrides",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--config-file",
        type=str,
        default=None,
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model type (e.g., qwen3_8b, compass_v4). Overrides paths.model_type in YAML.",
    )
    parser.add_argument(
        "--hf-path",
        type=str,
        default=None,
        help="HF model path (overrides paths.hf_model in YAML)",
    )
    parser.add_argument(
        "--pretrained-checkpoint",
        type=str,
        default=None,
        help="Megatron checkpoint path to continue training from (overrides paths.pretrained_checkpoint in YAML)",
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

    # ---- Pre-read YAML to get paths ----
    model_type = args.model
    hf_path = args.hf_path
    pretrained_checkpoint = args.pretrained_checkpoint

    if args.config_file and os.path.exists(args.config_file):
        pre_cfg = OmegaConf.load(args.config_file)
        paths_cfg = pre_cfg.get("paths", {})
        if paths_cfg:
            if model_type is None and paths_cfg.get("model_type"):
                model_type = str(paths_cfg["model_type"])
            if hf_path is None and paths_cfg.get("hf_model"):
                hf_path = str(paths_cfg["hf_model"])
            if pretrained_checkpoint is None and paths_cfg.get("pretrained_checkpoint"):
                pretrained_checkpoint = str(paths_cfg["pretrained_checkpoint"])

    # ---- Validate required params ----
    if model_type is None:
        logger.error(
            "Model type not specified. Use --model CLI arg or set paths.model_type in YAML.\n"
            "Supported: qwen3_600m, qwen3_1p7b, qwen3_4b, qwen3_8b, qwen3_14b, qwen3_32b,\n"
            "           qwen3_30b_a3b, qwen3_235b_a22b, compass_v4, compass_max"
        )
        sys.exit(1)

    if hf_path is None:
        logger.error("HF model path not specified. Use --hf-path or set paths.hf_model in YAML.")
        sys.exit(1)

    recipe_map = _build_recipe_map()
    if model_type not in recipe_map:
        logger.error(
            f"Unknown model type: '{model_type}'. Supported: {', '.join(sorted(recipe_map.keys()))}"
        )
        sys.exit(1)

    # ---- Build base pretrain config from recipe ----
    recipe_fn = recipe_map[model_type]
    cfg = recipe_fn(hf_path=hf_path)
    logger.info(f"Loaded {model_type} pretrain base configuration")

    # ---- Set checkpoint.load for CPT ----
    if pretrained_checkpoint:
        cfg.checkpoint.load = pretrained_checkpoint
        logger.info(f"CPT: will load weights from {pretrained_checkpoint}")

    # ---- Apply YAML + CLI overrides ----
    merged_omega_conf, excluded_fields = create_omegaconf_dict_config(cfg)

    if args.config_file:
        if not os.path.exists(args.config_file):
            logger.error(f"Config file not found: {args.config_file}")
            sys.exit(1)
        logger.info(f"Loading YAML overrides from: {args.config_file}")
        yaml_overrides = OmegaConf.load(args.config_file)
        merged_omega_conf = OmegaConf.merge(merged_omega_conf, yaml_overrides)

    if cli_overrides:
        logger.info(f"Applying CLI overrides: {cli_overrides}")
        merged_omega_conf = parse_hydra_overrides(merged_omega_conf, cli_overrides)

    final_overrides = OmegaConf.to_container(merged_omega_conf, resolve=True)
    apply_overrides(cfg, final_overrides, excluded_fields)

    # ---- Handle dataset.data_path -> dataset.blend conversion ----
    ds_overrides = final_overrides.get("dataset", {})
    data_path = ds_overrides.get("data_path")
    if data_path:
        from megatron.bridge.recipes.utils.dataset_utils import get_blend_fields_from_data_paths

        if isinstance(data_path, str):
            data_paths = [data_path]
        else:
            data_paths = list(data_path)

        blend, blend_per_split, split = get_blend_fields_from_data_paths(data_paths=data_paths)
        cfg.dataset.blend = blend
        cfg.dataset.blend_per_split = blend_per_split
        if split is not None:
            cfg.dataset.split = ds_overrides.get("split", split)
        logger.info(f"Dataset blend configured from data_path: {data_paths}")

    # ---- Ensure checkpoint save/load paths ----
    if pretrained_checkpoint:
        cfg.checkpoint.load = pretrained_checkpoint

    # Set default save path if not overridden
    if not cfg.checkpoint.save or cfg.checkpoint.save == cfg.checkpoint.load:
        default_save = os.path.join(
            os.getcwd(), "nemo_experiments", f"{model_type}_cpt", "checkpoints"
        )
        cfg.checkpoint.save = default_save
        logger.info(f"Checkpoint save path set to: {default_save}")

    # Set tensorboard dir
    ckpt_overrides = final_overrides.get("checkpoint", {})
    if not ckpt_overrides.get("save"):
        tb_dir = os.path.join(
            os.getcwd(), "nemo_experiments", f"{model_type}_cpt", "tb_logs"
        )
        cfg.logger.tensorboard_dir = tb_dir

    if get_rank_safe() == 0:
        logger.info("--- Final Configuration ---")
        cfg.print_yaml()
        logger.info("---------------------------")

    # ---- Start pre-training ----
    pretrain(config=cfg, forward_step_func=forward_step)


if __name__ == "__main__":
    main()
