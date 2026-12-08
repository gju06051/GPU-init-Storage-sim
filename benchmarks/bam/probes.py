"""Diagnostic probes, not catalog cases: registered only by the scripts that import this module
(bam/hit_probe.py), so the reports never list them.

90_bam_hit_probe: warm cost of one storage read by access shape (k_probe.cuh). A variant is
<chase|indep>_p<1|32>_w<warps>[_sw|_sw2]: dependent chain or independent reads, 1 or 32 pages per
warp access, warp count, and whether direct mode runs BaM's software hit path (sw2: plus its
L1-invalidation and descriptor-load costs).
"""
import itertools

import numpy as np

from bundle import Bundle, as_expected, outputs, register

PROBE = "90_bam_hit_probe"
N_PAGES, PAGE_ELEMS = 64, 512  # 64 x 4 KiB pages of int64: warm after pass 0 (64 MiB cache)


def variant(chase, spread, warps, sw):
    return f"{'chase' if chase else 'indep'}_p{32 if spread else 1}_w{warps}{('', '_sw', '_sw2')[sw]}"


CONFIGS = {}
for chase, spread, warps, sw in itertools.product((1, 0), (0, 1), (1, 352), (0, 1, 2)):
    CONFIGS[variant(chase, spread, warps, sw)] = dict(chase=chase, spread=spread, warps=warps, sw=sw,
                                                      iters=256 if warps == 1 else 64)


def probe_data():
    """Element (page, l), l < 32, holds the index of (page + 1, l)."""
    data = np.zeros((N_PAGES, PAGE_ELEMS), np.int64)
    lanes = np.arange(32)
    data[:, :32] = ((np.arange(N_PAGES)[:, None] + 1) % N_PAGES) * PAGE_ELEMS + lanes[None, :]
    return data.reshape(-1)


def probe_reference(cfg):
    """k_probe: final index of every lane's chain, or the xor of its independent reads."""
    w = np.arange(cfg["warps"])[:, None]
    lane = np.arange(32)[None, :]
    start = np.broadcast_to((w * 7 + (lane * (N_PAGES // 32) if cfg["spread"] else 0)) % N_PAGES, (cfg["warps"], 32))
    if cfg["chase"]:
        return (((start + cfg["iters"]) % N_PAGES) * PAGE_ELEMS + lane).reshape(-1).astype(np.int64)
    acc = np.zeros(start.shape, np.int64)
    for t in range(cfg["iters"]):
        acc ^= (((start + t + 1) % N_PAGES) * PAGE_ELEMS + lane)
    return acc.reshape(-1)


@register(PROBE, list(CONFIGS))
def build_hit_probe(case, name, nq):
    cfg = CONFIGS[name]
    b = Bundle("hit_probe")
    b.store("data", probe_data())
    b.inputs = {"page_slot": np.arange(N_PAGES, dtype=np.uint64)}
    b.params.update(n_pages=N_PAGES, page_elems=PAGE_ELEMS, n_warps=cfg["warps"], spread=cfg["spread"],
                    iters=cfg["iters"], chase=cfg["chase"], sw=cfg["sw"], prewarm=1)
    b.expected = {"sink": probe_reference(cfg)}
    return b


outputs("hit_probe", {"sink": (np.int64, as_expected)})
