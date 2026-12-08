"""Generators of the middle, large and xlarge input tiers (2026-10-14), one module per domain.

The tiers size each case by the bytes its BaM port keeps in storage, against a 4 GiB BaM page cache (the A100
runs of these tiers use --cache=4294967296; the small fixture keeps its 64 MiB runs): middle 2 GiB (half of the
cache: the data fits, the cold pass reads it from the SSD), large 8 GiB (twice the cache), xlarge 32 GiB (eight
times). "tiny" (8 MiB) only tests the generators against the small tier's references (scripts/check_scaled.py).
A case whose GPU buffers grow with its data stops where the image, the cache and its buffers fill the A100
(fit()); one whose kernel or reference grows faster than its data stops earlier. Either way the generator says
so in the "note" it returns (sizes and status: bam/scaled_tiers_20261014.md).

The simulator tiers (2026-11-21) keep those storage / cache ratios against the 64 MiB cache of the cycle-level
simulator runs (--cache=67108864): sim32m, sim128m and sim512m (32, 128 and 512 MiB of storage) pair with middle,
large and xlarge (SIM_TIERS). The A100's GPU budget does not apply to them. TIER_CACHE_BYTES is each tier's cache,
recorded in its manifest (cache_bytes) for the runs' --cache. The 1/8 tiers (2026-12-05) are those three cut to 1/8
for the 1/8 A100 (a100_hbm2e_eighth_5ch): sim4m, sim16m and sim64m against an 8 MiB cache, the same ratios again;
where a generator sets the amount of independent work by tier (lists, queries), its 1/8 tier takes 1/8 of it.

A generator writes what its case's bundle builder (bam/cases_wave*.py) reads at that tier, under
data/scaled/<tier>/: generated/<case>/ (inputs the fixture keeps in data/generated), derived/<case>/ (inputs the
native runner would export, plus expected_<output>.npy: the reference outputs of the BaM kernels, computed with
the kernels' exact arithmetic) and config/<case>.json (config.json keys that change with size). It is
deterministic (chunk_rng()), writes large arrays chunk by chunk (Out.gen_memmap / Out.der_memmap) and keeps its
peak memory well below the A100 host container's 96 GiB.
"""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np

MIB, GIB = 1 << 20, 1 << 30
CACHE_BYTES = 4 * GIB      # the A100 tiers' cache (tiny, middle, large, xlarge)
SIM_CACHE_BYTES = 64 * MIB  # the simulator tiers' cache
EIGHTH_CACHE_BYTES = SIM_CACHE_BYTES // 8  # the 1/8 tiers' cache
TARGET_BYTES = {"tiny": 8 * MIB, "middle": 2 * GIB, "large": 8 * GIB, "xlarge": 32 * GIB,
                "sim32m": 32 * MIB, "sim128m": 128 * MIB, "sim512m": 512 * MIB,
                "sim4m": 4 * MIB, "sim16m": 16 * MIB, "sim64m": 64 * MIB}
TIERS = tuple(TARGET_BYTES)
SIM_TIERS = {"sim32m": "middle", "sim128m": "large", "sim512m": "xlarge",  # -> the A100 tier of the same ratio
             "sim4m": "middle", "sim16m": "large", "sim64m": "xlarge"}
EIGHTH_TIERS = {"sim4m": "sim32m", "sim16m": "sim128m", "sim64m": "sim512m"}  # -> the full simulator tier it cuts to 1/8
TIER_CACHE_BYTES = {t: (EIGHTH_CACHE_BYTES if t in EIGHTH_TIERS else SIM_CACHE_BYTES) if t in SIM_TIERS else CACHE_BYTES
                    for t in TIERS}
assert all(TARGET_BYTES[s] * CACHE_BYTES == TARGET_BYTES[a] * TIER_CACHE_BYTES[s] for s, a in SIM_TIERS.items())
assert all(TARGET_BYTES[e] * 8 == TARGET_BYTES[f] for e, f in EIGHTH_TIERS.items())
# What one A100 80 GB run may hold: the SSD image (GPU memory), the 4 GiB cache and the workload's buffers, with
# room left for the CUDA context, BaM's cache metadata and the emulator's queues (--mode=direct holds the same:
# the storage arrays copied in, no cache).
GPU_BUDGET = 70 * GIB
GENERATORS = {}  # case -> fn(out, tier) -> dict (the tier's parameters; "note" when capped or reduced)
PLANS = {}       # case -> fn(tier) -> the sizes it would generate, without generating (README tables, run plans)
SKIPPED = {}     # case or case/variant -> why it has no scaled tiers
TESTS = {}       # case -> fn(root, tier) -> {check: bool}: the generator's references against the small tier's
                 # (slow, exact) reference code, on the tiny tier (scripts/check_scaled.py)
ROOT = Path(os.environ.get("BENCH_SCALED_ROOT", Path(__file__).resolve().parents[2] / "data/scaled"))


def case(name, plan=None):
    """Register a generator; plan(tier) returns its sizes without generating."""
    def wrap(fn):
        GENERATORS[name] = fn
        if plan is not None:
            PLANS[name] = plan
        return fn
    return wrap


def skip(name, reason):
    SKIPPED[name] = reason


def test(name):
    def wrap(fn):
        TESTS[name] = fn
        return fn
    return wrap


def variants(case_name, all_variants):
    """The variants a case runs at the scaled tiers."""
    if case_name in SKIPPED:
        return []
    return [v for v in all_variants if f"{case_name}/{v}" not in SKIPPED]


def seed(case_name, tier, salt=0):
    """A seed per case, tier and stream (the small tier keeps the fixtures' 20261001)."""
    h = hashlib.sha256(f"{case_name}/{tier}/{salt}".encode()).digest()
    return int.from_bytes(h[:8], "little")


def chunk_rng(case_name, tier, salt, index):
    """An independent stream per chunk, so chunked generation does not depend on the chunk order."""
    return np.random.default_rng([seed(case_name, tier, salt), index])


def fit(tier, storage_per_unit, gpu_per_unit=0, fixed=0, multiple=1, cap_units=None):
    """Units (rows, vectors, ...) of a case at a tier: the target storage bytes, unless the image, the cache
    and buffers of gpu_per_unit bytes per unit (plus fixed) exceed GPU_BUDGET (A100 tiers only), or cap_units
    (a kernel or reference limit) is lower. Returns (units, note); note is None when the target was reached."""
    target = TARGET_BYTES[tier] // storage_per_unit
    if tier in SIM_TIERS:  # the simulator holds its device memory in host memory: no A100 budget
        budget = target
    else:
        budget = (GPU_BUDGET - CACHE_BYTES - fixed) // (storage_per_unit + gpu_per_unit)
    units = min(target, budget, cap_units if cap_units is not None else target)
    units = max(multiple, units // multiple * multiple)
    note = None
    if units < target // multiple * multiple:
        why = "GPU memory" if units == max(multiple, budget // multiple * multiple) else "kernel / reference cost"
        size, unit = (GIB, "GiB") if TARGET_BYTES[tier] >= GIB else (MIB, "MiB")
        note = (f"capped at {units * storage_per_unit / size:.1f} {unit} of storage by {why} "
                f"(target {TARGET_BYTES[tier] / size:g} {unit})")
    return units, note


def chunks(n, step):
    """(start, stop) pairs covering range(n) in steps."""
    return [(i, min(n, i + step)) for i in range(0, n, step)]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(64 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Out:
    """Where one case's tier inputs go; every write is recorded for the manifest."""

    def __init__(self, root, tier, case_name):
        self.base, self.root, self.tier, self.case = Path(root), Path(root) / tier, tier, case_name
        self.files = {}

    def _record(self, path, digest=None):
        self.files[str(path.relative_to(self.root))] = {"bytes": path.stat().st_size,
                                                         "sha256": digest or sha256_file(path)}

    def _write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self._record(path)

    def _save(self, path, array):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.asarray(array), allow_pickle=False)
        self._record(path)

    def _memmap(self, path, shape, dtype, fortran_order):
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=tuple(shape),
                                        fortran_order=fortran_order)
        return _Closing(arr, lambda: self._record(path))

    def gen(self, name, array):
        """A case-specific copy of a shared fixture (bundle.gen(name) reads it first at this tier)."""
        self._save(self.root / "generated" / self.case / name, array)

    def gen_bytes(self, name, data):
        self._write(self.root / "generated" / self.case / name, bytes(data))

    def gen_memmap(self, name, shape, dtype, fortran_order=False):
        """A .npy to fill in place: `with out.gen_memmap(...) as a: a[i:j] = ...` (recorded on exit).
        fortran_order: column-major, so that a builder's .T is contiguous (no copy of GiBs)."""
        return self._memmap(self.root / "generated" / self.case / name, shape, dtype, fortran_order)

    def der(self, name, array):
        self._save(self.root / "derived" / self.case / f"{name}.npy", array)

    def der_bytes(self, name, data):
        self._write(self.root / "derived" / self.case / name, bytes(data))

    def der_memmap(self, name, shape, dtype, fortran_order=False):
        return self._memmap(self.root / "derived" / self.case / f"{name}.npy", shape, dtype, fortran_order)

    def der_path(self, name):
        return self.root / "derived" / self.case / name

    def gen_path(self, name):
        return self.root / "generated" / self.case / name

    def link(self, src, dst_rel, digest=None):
        """Hard-link a file of a shared input (shared_dir) into this case's tree: GiBs without a copy."""
        dst = self.root / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.unlink(missing_ok=True)
        os.link(src, dst)
        self._record(dst, digest)

    def lock(self, meta):
        """export.lock.json: the builder reads layout fields from it, as from a native export."""
        meta = {"source": f"benchmarks/scripts/scaled_inputs.py ({self.tier})", "native": False, **meta}
        self._write(self.root / "derived" / self.case / "export.lock.json",
                    (json.dumps(meta, indent=2) + "\n").encode())

    def config(self, overrides):
        self._write(self.root / "config" / f"{self.case}.json", (json.dumps(overrides, indent=2) + "\n").encode())


class _Closing:
    def __init__(self, arr, on_close):
        self.arr, self.on_close = arr, on_close

    def __enter__(self):
        return self.arr

    def __exit__(self, *exc):
        self.arr.flush()
        del self.arr
        if not exc[0]:
            self.on_close()
        return False


@contextlib.contextmanager
def shared_dir(root, tier, name):
    """data/scaled/<tier>/shared/<name>/: an input several cases use (one graph for 15, 16, 17 and 28), built
    by whichever generator comes first, under a lock. Yields (directory, hashes); hashes is None until built:
    the builder fills the directory and calls finish_shared(directory, hashes)."""
    d = Path(root) / tier / "shared" / name
    d.parent.mkdir(parents=True, exist_ok=True)
    with open(d.parent / f"{name}.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        done = d / "files.json"
        yield d, (json.loads(done.read_text()) if done.exists() else None)


def finish_shared(d, files):
    (d / "files.json").write_text(json.dumps(files, indent=2) + "\n")


# Domain modules register their generators on import.
from . import graphs, media, ml, spatial, tables, vectors  # noqa: E402,F401
