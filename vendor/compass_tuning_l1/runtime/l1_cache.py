from __future__ import annotations

import logging
import multiprocessing
import os
import queue as queue_module
import shutil
import tempfile
import time
from typing import Any, Dict

from .compass_data_utils import l1_tokenize_worker_func
from .compass_mmap_utils import BinaryDatasetReader, MMAP_Helper, merge_binary_files
from .tokenizer import build_tokenizer

logger = logging.getLogger(__name__)


def _write_placeholder_splits(output_dir: str, sample_json: str | None) -> None:
    for split_name in ("test.jsonl", "validation.jsonl"):
        output_file = os.path.join(output_dir, split_name)
        with open(output_file, "w", encoding="utf-8") as f:
            if sample_json:
                f.writelines([sample_json + "\n"] * 128)


def run_l1_tokenize_dataset(
    *,
    raw_data_path: str,
    output_dir: str,
    tokenizer_model: str,
    seq_length: int,
    workers: int,
    loss_anchor_start: str,
    loss_anchor_end: str,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)

    l1_done_path = os.path.join(output_dir, "compass_tokenized.done")
    l1_bin_path = os.path.join(output_dir, "tokenized.bin")
    l1_idx_path = os.path.join(output_dir, "tokenized.idx")

    if os.path.exists(l1_done_path) and os.path.exists(l1_bin_path) and os.path.exists(l1_idx_path):
        with BinaryDatasetReader(l1_bin_path, l1_idx_path) as reader:
            return {
                "status": "reused",
                "samples": len(reader),
                "bin_path": l1_bin_path,
                "idx_path": l1_idx_path,
                "done_path": l1_done_path,
            }

    mmap_helper = MMAP_Helper(raw_data_path)
    total_size = mmap_helper.line_count
    worker_count = max(int(workers or 1), 1)
    tmp_dir = tempfile.mkdtemp(prefix="astrolabe_compass_l1_")
    offsets_npy_path = os.path.join(tmp_dir, "_line_offsets.npy")
    mmap_helper.save_offsets(offsets_npy_path)

    tokenizer = build_tokenizer(tokenizer_model)
    multi_turn_loss_anchor_ids = [
        tokenizer.tokenize(loss_anchor_start),
        tokenizer.tokenize(loss_anchor_end),
        [],
    ]

    progress = multiprocessing.Value("l", 0)
    task_queue = multiprocessing.Queue()
    resp_queue = multiprocessing.Queue()
    workers_proc = []

    try:
        for i in range(worker_count):
            proc = multiprocessing.Process(
                target=l1_tokenize_worker_func,
                args=(
                    raw_data_path,
                    offsets_npy_path,
                    i,
                    tokenizer_model,
                    seq_length,
                    multi_turn_loss_anchor_ids,
                    task_queue,
                    resp_queue,
                    tmp_dir,
                    progress,
                ),
            )
            proc.start()
            workers_proc.append(proc)

        for line_id in range(total_size):
            task_queue.put(line_id)
        for _ in range(worker_count):
            task_queue.put(None)

        total_save = 0
        total_drop = 0
        results_collected = 0
        last_logged = 0.0
        while results_collected < worker_count:
            try:
                _, save_count, drop_count = resp_queue.get(timeout=1.0)
                results_collected += 1
                total_save += save_count
                total_drop += drop_count
            except queue_module.Empty:
                now = time.time()
                if now - last_logged >= 10:
                    logger.info(
                        "[vendored-l1] progress=%d/%d save=%d drop=%d",
                        progress.value,
                        total_size,
                        total_save,
                        total_drop,
                    )
                    last_logged = now

        for proc in workers_proc:
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(f"L1 tokenize worker {proc.name} exited with code {proc.exitcode}")

        worker_bin_paths = [os.path.join(tmp_dir, f"l1_tmp_{i}.bin") for i in range(worker_count)]
        worker_idx_paths = [os.path.join(tmp_dir, f"l1_tmp_{i}.idx") for i in range(worker_count)]
        merge_binary_files(worker_bin_paths, worker_idx_paths, l1_bin_path, l1_idx_path)

        sample_json = None
        with BinaryDatasetReader(l1_bin_path, l1_idx_path) as reader:
            n_samples = len(reader)
            if n_samples > 0:
                sample = reader.get_sample(0)
                sample_json = (
                    "{"
                    f"\"input_ids\": {sample['input_ids'].tolist()}, "
                    f"\"loss_mask\": {sample['loss_mask'].tolist()}, "
                    f"\"token_count\": {sample['token_count']}"
                    "}"
                )

        _write_placeholder_splits(output_dir, sample_json)
        with open(l1_done_path, "w", encoding="utf-8") as f:
            f.write("done")

        return {
            "status": "created",
            "samples": total_save,
            "dropped": total_drop,
            "bin_path": l1_bin_path,
            "idx_path": l1_idx_path,
            "done_path": l1_done_path,
        }
    finally:
        mmap_helper.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
