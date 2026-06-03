from __future__ import annotations

import json
import mmap
import os
import shutil
import struct
from collections import OrderedDict

import numpy as np


class MMAP_Helper:
    def __init__(self, path: str, offset_buffer=None, cache_size: int = 0):
        self.path = path
        self._f = open(self.path, "rb")
        self.mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        if offset_buffer is None:
            self.line_offsets = self._mmap_get_offsets()
        elif isinstance(offset_buffer, str):
            self.line_offsets = np.load(offset_buffer, mmap_mode="r")
        elif isinstance(offset_buffer, np.ndarray):
            self.line_offsets = offset_buffer
        else:
            self.line_offsets = np.asarray(offset_buffer, dtype=np.int64)
        self.line_count = len(self.line_offsets)
        self._closed = False
        self._cache = OrderedDict()
        self._cache_size = cache_size

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if not self._closed:
            self._closed = True
            if self.mm is not None:
                self.mm.close()
            if self._f is not None:
                self._f.close()

    def __del__(self):
        self.close()

    def _mmap_get_offsets(self):
        line_offsets = []
        while True:
            offset_ptr = self.mm.tell()
            line = self.mm.readline()
            if not line:
                break
            line_offsets.append(offset_ptr)
        return np.array(line_offsets, dtype=np.int64)

    def save_offsets(self, path: str):
        np.save(path, self.line_offsets)

    def mmap_get_sample(self, line_id: int):
        if line_id in self._cache:
            self._cache.move_to_end(line_id)
            return self._cache[line_id]

        offset = int(self.line_offsets[line_id])
        self.mm.seek(offset)
        line = self.mm.readline().decode("utf-8")
        sample = json.loads(line)

        if self._cache_size > 0:
            self._cache[line_id] = sample
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return sample


BINARY_INDEX_MAGIC = 0x42494E49
BINARY_INDEX_VERSION = 1
BINARY_INDEX_HEADER_SIZE = 32
BINARY_INDEX_ENTRY_SIZE = 16


class BinaryDatasetWriter:
    def __init__(self, bin_path: str, idx_path: str, format_type: int):
        self._bin_f = open(bin_path, "wb")
        self._idx_path = idx_path
        self._format_type = format_type
        self._entries: list[tuple[int, int]] = []

    def write_tokenized_sample(self, input_ids: np.ndarray, loss_mask: np.ndarray, token_count: int):
        offset = self._bin_f.tell()
        self._bin_f.write(struct.pack("<ii", token_count, 0))
        self._bin_f.write(input_ids.astype(np.int32).tobytes())
        self._bin_f.write(loss_mask.astype(np.int8).tobytes())
        payload_size = 8 + token_count * 5
        self._entries.append((offset, payload_size))

    def close(self):
        if self._bin_f is not None:
            self._bin_f.close()
            self._bin_f = None

        tmp_idx = self._idx_path + ".tmp"
        with open(tmp_idx, "wb") as f:
            f.write(struct.pack("<I", BINARY_INDEX_MAGIC))
            f.write(struct.pack("<H", BINARY_INDEX_VERSION))
            f.write(struct.pack("<H", self._format_type))
            f.write(struct.pack("<Q", len(self._entries)))
            f.write(b"\x00" * 16)
            for offset, size in self._entries:
                f.write(struct.pack("<QQ", offset, size))
        os.rename(tmp_idx, self._idx_path)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class BinaryDatasetReader:
    def __init__(self, bin_path: str, idx_path: str):
        with open(idx_path, "rb") as f:
            header = f.read(BINARY_INDEX_HEADER_SIZE)
            magic = struct.unpack_from("<I", header, 0)[0]
            version = struct.unpack_from("<H", header, 4)[0]
            self._format_type = struct.unpack_from("<H", header, 6)[0]
            self._num_samples = struct.unpack_from("<Q", header, 8)[0]
            if magic != BINARY_INDEX_MAGIC:
                raise ValueError(f"Invalid binary index magic: 0x{magic:08X}")
            if version != BINARY_INDEX_VERSION:
                raise ValueError(f"Unsupported binary index version: {version}")

            entry_data = f.read(self._num_samples * BINARY_INDEX_ENTRY_SIZE)
            entries = np.frombuffer(
                entry_data,
                dtype=np.dtype([("offset", "<u8"), ("size", "<u8")]),
                count=self._num_samples,
            )
            self._offsets = entries["offset"].copy()
            self._sizes = entries["size"].copy()

        self._bin_f = open(bin_path, "rb")
        self._bin_mmap = mmap.mmap(self._bin_f.fileno(), 0, access=mmap.ACCESS_READ)
        self._closed = False

    def __len__(self):
        return self._num_samples

    def get_sample(self, idx: int) -> dict:
        offset = int(self._offsets[idx])
        size = int(self._sizes[idx])
        data = self._bin_mmap[offset : offset + size]

        token_count = struct.unpack_from("<i", data, 0)[0]
        ids_start = 8
        ids_end = ids_start + token_count * 4
        mask_start = ids_end
        input_ids = np.frombuffer(data, dtype=np.int32, count=token_count, offset=ids_start)
        loss_mask = np.frombuffer(data, dtype=np.int8, count=token_count, offset=mask_start)
        return {
            "input_ids": input_ids,
            "loss_mask": loss_mask,
            "token_count": token_count,
        }

    def close(self):
        if not self._closed:
            self._closed = True
            if self._bin_mmap is not None:
                self._bin_mmap.close()
            if self._bin_f is not None:
                self._bin_f.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def merge_binary_files(worker_bin_paths, worker_idx_paths, output_bin_path, output_idx_path):
    cumulative_bin_offset = 0
    all_entries: list[tuple[int, int]] = []
    format_type = None

    for i, worker_idx_path in enumerate(worker_idx_paths):
        with open(worker_idx_path, "rb") as f:
            header = f.read(BINARY_INDEX_HEADER_SIZE)
            magic = struct.unpack_from("<I", header, 0)[0]
            fmt_type = struct.unpack_from("<H", header, 6)[0]
            num_samples = struct.unpack_from("<Q", header, 8)[0]
            if magic != BINARY_INDEX_MAGIC:
                raise ValueError(f"Invalid magic in {worker_idx_path}")
            if format_type is None:
                format_type = fmt_type

            entry_data = f.read(num_samples * BINARY_INDEX_ENTRY_SIZE)
            entries = np.frombuffer(
                entry_data,
                dtype=np.dtype([("offset", "<u8"), ("size", "<u8")]),
                count=num_samples,
            )
            for entry in entries:
                all_entries.append((int(entry["offset"]) + cumulative_bin_offset, int(entry["size"])))
        cumulative_bin_offset += os.path.getsize(worker_bin_paths[i])

    with open(output_bin_path, "wb") as outf:
        for worker_bin_path in worker_bin_paths:
            with open(worker_bin_path, "rb") as inf:
                shutil.copyfileobj(inf, outf)

    tmp_idx = output_idx_path + ".tmp"
    with open(tmp_idx, "wb") as f:
        f.write(struct.pack("<I", BINARY_INDEX_MAGIC))
        f.write(struct.pack("<H", BINARY_INDEX_VERSION))
        f.write(struct.pack("<H", format_type))
        f.write(struct.pack("<Q", len(all_entries)))
        f.write(b"\x00" * 16)
        for offset, size in all_entries:
            f.write(struct.pack("<QQ", offset, size))
    os.rename(tmp_idx, output_idx_path)

    for path in list(worker_bin_paths) + list(worker_idx_paths):
        if os.path.exists(path):
            os.remove(path)

