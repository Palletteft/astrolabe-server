#!/usr/bin/env python3
"""Standalone L1 tokenize using vendored Compass-Tuning-compatible runtime."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import yaml

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from runtime.compass_mmap_utils import BinaryDatasetReader
from runtime.l1_cache import run_l1_tokenize_dataset

os.environ["COMPASS_DATA_OPT"] = "1"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone L1 tokenize")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--raw-data", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seq-length", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--loss-anchor-start", type=str, default=None)
    parser.add_argument("--loss-anchor-end", type=str, default=None)
    return parser.parse_args()


def load_yaml_config(yaml_path: str):
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    result = {}
    paths = cfg.get("paths", {})
    tokenizer_cfg = cfg.get("tokenizer", {})
    if paths.get("hf_model"):
        result["tokenizer"] = paths["hf_model"]
    elif tokenizer_cfg.get("tokenizer_model"):
        result["tokenizer"] = tokenizer_cfg["tokenizer_model"]

    ds = cfg.get("dataset", {})
    dk = ds.get("dataset_kwargs", {})
    if ds.get("seq_length"):
        result["seq_length"] = ds["seq_length"]
    if dk.get("raw_data_path"):
        result["raw_data"] = dk["raw_data_path"]
    if ds.get("dataset_root"):
        result["output_dir"] = ds["dataset_root"]
    if dk.get("preprocessing_workers"):
        result["workers"] = dk["preprocessing_workers"]

    anchors = dk.get("multi_turn_loss_anchor_ids")
    if anchors and len(anchors) >= 2:
        result["loss_anchor_start"] = anchors[0]
        result["loss_anchor_end"] = anchors[1]

    return result


def merge_config(args):
    config = {}
    if args.config:
        config = load_yaml_config(args.config)
        logger.info("Loaded config from %s", args.config)

    if args.tokenizer is not None:
        config["tokenizer"] = args.tokenizer
    if args.raw_data is not None:
        config["raw_data"] = args.raw_data
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.seq_length is not None:
        config["seq_length"] = args.seq_length
    if args.workers is not None:
        config["workers"] = args.workers
    if args.loss_anchor_start is not None:
        config["loss_anchor_start"] = args.loss_anchor_start
    if args.loss_anchor_end is not None:
        config["loss_anchor_end"] = args.loss_anchor_end

    config.setdefault("seq_length", 32768)
    config.setdefault("workers", 32)
    config.setdefault("loss_anchor_start", "<|im_start|>assistant\n")
    config.setdefault("loss_anchor_end", "<|im_end|>")

    missing = []
    for field in ("tokenizer", "raw_data", "output_dir"):
        if not config.get(field):
            missing.append(field)
    if missing:
        raise SystemExit(f"Missing required configuration fields: {', '.join(missing)}")

    return config


def main():
    args = parse_args()
    config = merge_config(args)

    logger.info("=" * 60)
    logger.info("Vendored L1 Tokenize")
    logger.info("  tokenizer:   %s", config["tokenizer"])
    logger.info("  raw_data:    %s", config["raw_data"])
    logger.info("  output_dir:  %s", config["output_dir"])
    logger.info("  seq_length:  %s", config["seq_length"])
    logger.info("  workers:     %s", config["workers"])
    logger.info("  loss_start:  %r", config["loss_anchor_start"])
    logger.info("  loss_end:    %r", config["loss_anchor_end"])
    logger.info("=" * 60)

    if not os.path.exists(config["raw_data"]):
        raise SystemExit(f"Raw data file not found: {config['raw_data']}")

    t0 = time.time()
    result = run_l1_tokenize_dataset(
        raw_data_path=config["raw_data"],
        output_dir=config["output_dir"],
        tokenizer_model=config["tokenizer"],
        seq_length=int(config["seq_length"]),
        workers=int(config["workers"]),
        loss_anchor_start=config["loss_anchor_start"],
        loss_anchor_end=config["loss_anchor_end"],
    )
    elapsed = time.time() - t0

    with BinaryDatasetReader(result["bin_path"], result["idx_path"]) as reader:
        n_samples = len(reader)
    bin_size_mb = os.path.getsize(result["bin_path"]) / (1024 * 1024)

    logger.info("")
    logger.info("=" * 60)
    logger.info("L1 Tokenize Complete")
    logger.info("  status:      %s", result["status"])
    logger.info("  samples:     %s", n_samples)
    logger.info("  output:      %s (%.1f MB)", result["bin_path"], bin_size_mb)
    logger.info("  time:        %.1fs", elapsed)
    logger.info("  throughput:  %.0f samples/s", n_samples / max(elapsed, 0.1))
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

