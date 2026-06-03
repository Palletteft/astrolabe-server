"""Multiprocessing worker for tiktoken tokenization.

This module is intentionally kept free of any ``app.*`` imports so that
spawn-mode worker processes only need to load ``tiktoken`` – avoiding the
heavy import chain (config, DB, S3, SCC, etc.) that the main application
pulls in.
"""
from __future__ import annotations

from typing import Any, Dict, List

import tiktoken

_worker_enc_cache: Dict[str, Any] = {}


def mp_tokenize_chunk(args: tuple) -> List[int]:
    """Tokenize a chunk of texts in a worker process.

    Each worker lazily creates and caches its own tiktoken encoder since
    encoder objects cannot be shared across process boundaries.
    """
    texts, encoding_name, max_chunk_chars = args
    if encoding_name not in _worker_enc_cache:
        _worker_enc_cache[encoding_name] = tiktoken.get_encoding(encoding_name)
    enc = _worker_enc_cache[encoding_name]

    results: List[int] = []
    for text in texts:
        if len(text) <= max_chunk_chars:
            try:
                results.append(len(enc.encode_ordinary(text)))
            except BaseException:
                results.append(len(text) // 4)
        else:
            total = 0
            for i in range(0, len(text), max_chunk_chars):
                chunk = text[i : i + max_chunk_chars]
                try:
                    total += len(enc.encode_ordinary(chunk))
                except BaseException:
                    total += len(chunk) // 4
            results.append(total)
    return results
