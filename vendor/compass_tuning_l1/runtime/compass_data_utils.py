from __future__ import annotations

import os
import tempfile

import numpy as np

from .compass_mmap_utils import BinaryDatasetWriter, MMAP_Helper
from .tokenizer import build_tokenizer


def build_loss_mask_v3d5(input_ids, multi_turn_loss_anchor_ids=([], [], [])):
    n = len(input_ids)
    valid = True

    if len(multi_turn_loss_anchor_ids) != 3:
        raise ValueError("multi_turn_loss_anchor_ids must have length 3")

    start_ids = multi_turn_loss_anchor_ids[0]
    mid_end_ids = multi_turn_loss_anchor_ids[1]
    start_ids_len = len(start_ids)
    mid_end_ids_len = len(mid_end_ids)
    if mid_end_ids_len != 1:
        raise ValueError("<|im_end|> length must be 1")

    if n == 0 or start_ids_len == 0:
        return [0] * n, valid

    ids_arr = np.asarray(input_ids, dtype=np.int64)
    start_ids_arr = np.asarray(start_ids, dtype=np.int64)
    end_id = mid_end_ids[0]
    loss_mask = np.zeros(n, dtype=np.int32)

    candidates = np.where(ids_arr == start_ids_arr[0])[0]
    end_positions = np.where(ids_arr == end_id)[0]

    for c in candidates:
        if c + start_ids_len > n:
            continue
        if not np.array_equal(ids_arr[c:c + start_ids_len], start_ids_arr):
            continue
        content_start = c + start_ids_len
        mask = end_positions >= content_start
        if mask.any():
            content_end = end_positions[mask][0]
            loss_mask[content_start:content_end + 1] = 1
        else:
            loss_mask[content_start:] = 1

    return loss_mask.tolist(), valid


def l1_tokenize_worker_func(
    raw_data_path,
    mmap_helper_offset_buffer,
    worker_id,
    tokenizer_model,
    limit_seq_length,
    multi_turn_loss_anchor_ids,
    task_queue,
    resp_queue,
    tmp_dir=None,
    progress=None,
):
    mmap_helper = MMAP_Helper(raw_data_path, mmap_helper_offset_buffer)
    tokenizer = build_tokenizer(tokenizer_model)

    if tmp_dir is None:
        tmp_dir = tempfile.mkdtemp(prefix="astrolabe_compass_l1_")
    os.makedirs(tmp_dir, exist_ok=True)

    bin_path = os.path.join(tmp_dir, f"l1_tmp_{worker_id}.bin")
    idx_path = os.path.join(tmp_dir, f"l1_tmp_{worker_id}.idx")
    save_count = 0
    drop_count = 0

    with BinaryDatasetWriter(bin_path, idx_path, format_type=1) as writer:
        while True:
            line_id = task_queue.get()
            if line_id is None:
                break

            example = mmap_helper.mmap_get_sample(line_id)
            messages = example["messages"]
            tools = example.get("tools")

            total_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                return_dict=True,
                tools=tools,
            )["input_ids"]

            token_count = len(total_ids)
            if token_count <= 0 or token_count > limit_seq_length:
                drop_count += 1
                if progress is not None:
                    with progress.get_lock():
                        progress.value += 1
                continue

            loss_mask, valid = build_loss_mask_v3d5(total_ids, multi_turn_loss_anchor_ids)
            if not valid:
                drop_count += 1
                if progress is not None:
                    with progress.get_lock():
                        progress.value += 1
                continue

            writer.write_tokenized_sample(
                np.asarray(total_ids, dtype=np.int32),
                np.asarray(loss_mask, dtype=np.int8),
                token_count,
            )
            save_count += 1
            if progress is not None:
                with progress.get_lock():
                    progress.value += 1

    mmap_helper.close()
    resp_queue.put((worker_id, save_count, drop_count))

