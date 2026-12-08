"""Paths and helpers shared by the scaled-tier generators."""
import contextlib
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[2]
GENERATED = BENCH / "data/generated"
DERIVED = BENCH / "data/derived"
STEP = 1 << 24  # rows per generation chunk


@contextlib.contextmanager
def words_memmap(out, name, n_bytes):
    """derived/<case>/<name>.npy holding n_bytes as little-endian uint64 words, zero padded (the layout of the
    builders' text_blob); yields a writable uint8 view of the n_bytes."""
    with out.der_memmap(name, ((n_bytes + 7) // 8,), np.uint64) as words:
        view = words.view(np.uint8)
        view[n_bytes:] = 0
        yield view[:n_bytes]


def tiled(out, name, block, copies, dtype=None):
    """derived/<case>/<name>.npy: `block` repeated `copies` times along the first axis."""
    block = np.asarray(block, dtype=dtype)
    with out.der_memmap(name, (copies * len(block), *block.shape[1:]), block.dtype) as dst:
        for c in range(copies):
            dst[c * len(block):(c + 1) * len(block)] = block
