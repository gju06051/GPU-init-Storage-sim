#!/usr/bin/env python3
"""Bundles for bam_workloads (workloads.cu) and the checks of what it writes back.

A bundle is a directory: params.txt (key=value), image.bin (storage-backed arrays,
each at a 64 KiB aligned offset of the emulated SSD) and in_<name>.bin (inputs that
stay in GPU memory). expected.npz holds the reference outputs; verify() compares a
run's pass<p>_<name>.bin files with them.

Cases register a builder with @register(case, variants) (cases_*.py) and each
workload declares its outputs with outputs(workload, ...): dtype plus how the raw
device file maps onto the expected array.

Input tiers (2026-10-14): "small" is the correctness fixture (data/generated, data/derived from the native
runners). "middle", "large" and "xlarge" (2, 8 and 32 GiB of storage against a 4 GiB page cache; "tiny", 8 MiB,
tests the generators) and the simulator tiers "sim32m", "sim128m" and "sim512m" (32, 128 and 512 MiB against a
64 MiB cache, scripts/scaled TIER_CACHE_BYTES) read seeded inputs from data/scaled/<tier>/ (written by
scripts/scaled_inputs.py: generated/[<case>/], derived/<case>/, config/<case>.json overriding config.json),
memory-mapped. There no native framework ran: builders skip their cross-checks with framework exports (small() is
False), take the reference outputs the generator computed (derived/<case>/expected_<output>.npy, hard-linked into
the bundle) and verify() skips the framework extras. Bundles stream their image and keep expected arrays above
BIG_BYTES in expected_<name>.npy; verify() compares in chunks and checks the passes whose outputs the run saved.
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "scripts"))
import bam_reference as ref  # noqa: E402

GENERATED = BENCH / "data/generated"
DERIVED = BENCH / "data/derived"
SCALED = Path(os.environ.get("BENCH_SCALED_ROOT", BENCH / "data/scaled"))  # tests generate elsewhere
TIERS = ("small", "tiny", "middle", "large", "xlarge", "sim32m", "sim128m", "sim512m", "sim4m", "sim16m", "sim64m")
ALIGN = 1 << 16
BIG_BYTES = 256 << 20  # expected arrays above this go to their own .npy (memory-mapped by verify)
CHUNK = 64 << 20       # bytes per write / comparison step
_TIER = "small"   # set by build(); gen/der/config read the tier's inputs
_CASE = None      # the case being built: a tier may hold case-specific copies of shared inputs
CASES = {}      # case -> variants, in registration order
BUILDERS = {}   # case -> builder(case, variant, max_queries) -> Bundle
OUTPUTS = {}    # workload -> fn(params) -> {output name: (dtype, canonicalize)}
EXTRAS = {}     # workload -> fn(got, expected) -> extra comparisons with the framework's own results


def set_tier(tier, case=None):
    global _TIER, _CASE
    if tier not in TIERS:
        raise ValueError(f"unknown input tier {tier} (want {', '.join(TIERS)})")
    _TIER, _CASE = tier, case


def tier():
    return _TIER


def small():
    """The correctness fixture, whose derived inputs come from the native frameworks."""
    return _TIER == "small"


def gen_path(name):
    """A shared generated input of the current tier (a case-specific copy first)."""
    if _TIER == "small":
        return GENERATED / name
    own = SCALED / _TIER / "generated" / str(_CASE) / name
    return own if own.exists() else SCALED / _TIER / "generated" / name


def der_dir(case):
    return DERIVED / case if _TIER == "small" else SCALED / _TIER / "derived" / case


def gen(name):
    return np.load(gen_path(name), allow_pickle=False, mmap_mode=None if _TIER == "small" else "r")


def der(case, name):
    return np.load(der_dir(case) / f"{name}.npy", allow_pickle=False, mmap_mode=None if _TIER == "small" else "r")


def der_meta(case):
    return json.loads((der_dir(case) / "export.lock.json").read_text())


def config(case):
    cfg = json.loads((BENCH / case / "config.json").read_text())
    if _TIER != "small":
        override = SCALED / _TIER / "config" / f"{case}.json"
        if override.exists():
            cfg.update(json.loads(override.read_text()))
    return cfg


def register(case, variants):
    def wrap(fn):
        CASES[case] = list(variants)
        BUILDERS[case] = fn
        return fn
    return wrap


# canonicalizers: raw device output (flat) -> the shape/order of the expected array
def as_expected(value, want):
    return value.reshape(want.shape) if value.size == want.size else value


def column_major(value, want):
    return value.reshape(want.shape[1], -1).T


def rows_of(width):
    return lambda value, want: value.reshape(-1, width)


def sorted_rows(width):
    """Rows the device emits column-major in hash-slot order; canonical order sorts by the first column."""
    def canon(value, want):
        rows = value.reshape(width, -1).T
        return rows[np.argsort(rows[:, 0], kind="stable")]
    return canon


def outputs(workload, specs, extras=None):
    OUTPUTS[workload] = specs if callable(specs) else (lambda params, s=specs: s)
    if extras:
        EXTRAS[workload] = extras


class Bundle:
    def __init__(self, workload):
        self.params = {"workload": workload}
        self.storage, self.inputs, self.expected = [], {}, {}
        self.expected_paths = {}  # output -> .npy the generator wrote (scaled tiers), linked as expected_<output>.npy

    def store(self, name, array):
        array = np.ascontiguousarray(array)
        self.storage.append((name, array))

    def expect_files(self, case, *names, suffix=""):
        """Scaled tiers: the reference outputs the generator computed, derived/<case>/expected_<name><suffix>.npy
        (suffix: a variant's own, where variants share output names). Returns them memory-mapped."""
        arrays = {}
        for name in names:
            path = der_dir(case) / f"expected_{name}{suffix}.npy"
            self.expected_paths[name] = path
            arrays[name] = np.load(path, mmap_mode="r")
        return arrays

    def write(self, out):
        out.mkdir(parents=True, exist_ok=True)
        layout, pos, digest = {}, 0, hashlib.sha256()
        with open(out / "image.bin", "wb") as f:  # streamed: storage arrays may be memory-mapped GiBs
            def put(data):
                f.write(data)
                digest.update(data)
            for name, array in self.storage:
                put(bytes(-pos % ALIGN))
                pos += -pos % ALIGN
                self.params[f"storage.{name}.offset"] = pos
                self.params[f"storage.{name}.count"] = array.size
                layout[name] = {"offset": pos, "count": int(array.size), "dtype": str(array.dtype),
                                "bytes": int(array.nbytes)}
                flat = array.reshape(-1)
                step = max(1, CHUNK // max(1, array.itemsize))
                for i in range(0, flat.size, step):
                    put(np.ascontiguousarray(flat[i:i + step]).tobytes())
                pos += array.nbytes
            put(bytes(-pos % ALIGN))
            pos += -pos % ALIGN
        self.params["image_bytes"] = pos
        for name, array in self.inputs.items():
            np.ascontiguousarray(array).tofile(out / f"in_{name}.bin")
        (out / "params.txt").write_text("".join(f"{k}={v}\n" for k, v in self.params.items()))
        big = {k: v for k, v in self.expected.items() if np.asarray(v).nbytes > BIG_BYTES}
        np.savez(out / "expected.npz", **{k: v for k, v in self.expected.items() if k not in big})
        for k, v in big.items():
            np.save(out / f"expected_{k}.npy", v)
        for k, src in self.expected_paths.items():  # hard links: the scaled references are GiBs
            dst = out / f"expected_{k}.npy"
            dst.unlink(missing_ok=True)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
        meta = {"params": self.params, "layout": layout, "image_sha256": digest.hexdigest(),
                "inputs": {k: {"dtype": str(v.dtype), "shape": list(v.shape)} for k, v in self.inputs.items()}}
        if self.params.get("tier", "small") != "small":
            meta.update(tier=self.params["tier"], expected_files=sorted([*big, *self.expected_paths]))
        (out / "bundle.json").write_text(json.dumps(meta, indent=2) + "\n")
        return meta


def not_scaled(reason):
    """A builder's answer at the scaled tiers for a case or variant that has none."""
    raise ValueError(f"no scaled input tiers: {reason}")


def build(case, variant, max_queries=None, tier="small"):
    """max_queries keeps the first queries only (vector search cases): shorter simulator runs. tier: the
    input size (small = the correctness fixture; the scaled tiers' references cover every query)."""
    if tier != "small" and max_queries:
        raise ValueError("max_queries applies to the small tier only")
    set_tier(tier, case)
    try:
        b = BUILDERS[case](case, variant, max_queries or None)
    finally:
        set_tier("small")
    b.params["variant"] = variant
    if tier != "small":
        b.params["tier"] = tier
    return b


def big_equal(a, b):
    """np.array_equal in steps along the first axis (memory-mapped outputs of GiBs)."""
    if a.shape != b.shape:
        return False
    if a.nbytes <= CHUNK or a.ndim == 0:
        return bool(np.array_equal(a, b))
    rows = max(1, CHUNK // max(1, a.nbytes // a.shape[0]))
    return all(np.array_equal(a[i:i + rows], b[i:i + rows]) for i in range(0, a.shape[0], rows))


def verify(bundle_dir, out_dir, passes, saved=None):
    """Exact comparison with the references, per pass; plus framework-output agreement (small tier).
    saved: the passes whose outputs the run wrote (bam_workloads --save-passes); default all."""
    bundle_dir, out_dir = Path(bundle_dir), Path(out_dir)
    params = dict(line.split("=", 1) for line in (bundle_dir / "params.txt").read_text().splitlines())
    exp = dict(np.load(bundle_dir / "expected.npz"))
    for f in bundle_dir.glob("expected_*.npy"):
        exp[f.stem[len("expected_"):]] = np.load(f, mmap_mode="r")
    workload = params["workload"]
    specs = OUTPUTS[workload](params)
    checks, extra = {}, {}
    for p in (range(passes) if saved is None else saved):
        got = {}
        try:
            for name, (dtype, _) in specs.items():
                path = out_dir / f"pass{p}_{name}.bin"
                got[name] = np.memmap(path, dtype=dtype, mode="r") if path.stat().st_size > CHUNK \
                    else np.fromfile(path, dtype=dtype)
        except FileNotFoundError as e:
            checks[f"pass{p}"] = {"outputs_present": False, "error": str(e)}
            continue
        row = {}
        for name, (dtype, canon) in specs.items():
            want = exp[name]
            value = canon(got[name], want)
            row[name] = big_equal(value, want)
            got[name] = value
        checks[f"pass{p}"] = row
        if p == 0 and workload in EXTRAS and params.get("tier", "small") == "small":
            extra.update(EXTRAS[workload](got, exp))
    ok = bool(checks) and all(all(v.values()) if isinstance(v, dict) and "error" not in v else False
                              for v in checks.values())
    return ok, {"checks": checks, **extra}


def search_extras(got, exp):
    """Top-k outputs against the framework's own result and the exact ground truth."""
    extra = {}
    ids = got["ids"]
    if "native_ids" in exp:
        extra["rows_with_same_ids_as_framework"] = int(sum(set(a) == set(b) for a, b in
                                                           zip(ids.tolist(), exp["native_ids"].tolist())))
        extra["rows"] = int(len(ids))
    if "native_distances" in exp:
        extra["max_abs_distance_error_vs_framework"] = float(
            np.abs(np.sort(got["distances"], axis=1) - np.sort(exp["native_distances"], axis=1)).max())
    if "truth_ids" in exp:
        truth = exp["truth_ids"]
        extra["recall_at_k"] = sum(len(set(a) & set(b)) for a, b in zip(ids.tolist(), truth.tolist())) / truth.size
    return extra


SEARCH = {"ids": (np.int64, as_expected), "distances": (np.float32, as_expected)}
outputs("refine", SEARCH, search_extras)
outputs("ivf_flat", {**SEARCH, "probes": (np.uint32, as_expected)}, search_extras)
outputs("graph_search", SEARCH, search_extras)
outputs("knn", SEARCH, search_extras)
outputs("filter_gather", {"selected": (np.int64, as_expected), "columns": (np.int64, column_major)})
outputs("join_gather", {"columns": (np.int64, column_major)})
outputs("groupby", {"groups": (np.int64, sorted_rows(5))})
outputs("lz4", {"decoded": (np.uint8, as_expected), "status": (np.int32, as_expected)})
outputs("sample_gather", lambda params: {
    **({"edges": (np.int64, rows_of(3))} if params.get("sample_mode") == "online" else {}),
    "nodes": (np.int64, as_expected), "features": (np.float32, lambda v, w: v.reshape(-1, w.shape[1]))})
outputs("kmeans_assign", {"labels": (np.int32, as_expected), "min_distances": (np.float32, as_expected)},
        lambda got, exp: {"labels_equal_framework": int((got["labels"] == exp["native_labels"]).sum()),
                          "rows": int(exp["native_labels"].size)})

# Builders register themselves on import (they import this module, so this comes last).
import cases_wave1  # noqa: E402,F401
import cases_wave2  # noqa: E402,F401
import cases_wave3  # noqa: E402,F401

_ordered = dict(sorted(CASES.items()))  # run and report cases by ID
CASES.clear()
CASES.update(_ordered)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case")
    ap.add_argument("variant")
    ap.add_argument("out", type=Path)
    ap.add_argument("--tier", default="small", choices=TIERS)
    a = ap.parse_args()
    import bundle  # the registered builders live in the imported module, not in __main__
    print(json.dumps(bundle.build(a.case, a.variant, tier=a.tier).write(a.out)["params"], indent=2))
