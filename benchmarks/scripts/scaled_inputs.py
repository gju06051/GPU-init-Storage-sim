#!/usr/bin/env python3
"""Seeded inputs of the scaled tiers (2026-10-14) for the BaM ports, and optionally their bundles.

The small tier is the correctness fixture (prepare_inputs.py, the native runners' exports) and stays as it is.
middle, large and xlarge hold 2, 8 and 32 GiB of storage (the ports' image.bin) against a 4 GiB BaM page cache
(tiny, 8 MiB, tests the generators); sim32m, sim128m and sim512m hold 32, 128 and 512 MiB, the same ratios
against the simulator runs' 64 MiB cache (the manifest's cache_bytes: pass it as --cache). Per case,
scripts/scaled/<domain>.py writes data/scaled/<tier>/ (see scripts/scaled/__init__.py) including the reference
outputs, computed on the CPU with the kernels' arithmetic; no native framework runs at these sizes. Only cases
with a generator are available (scaled.GENERATORS; status: bam/scaled_tiers_20261014.md).

    benchmarks/.venv/bin/python benchmarks/scripts/scaled_inputs.py --tier middle [--cases 04_cudf_filter_gather,...]
        [--bundles DIR] [--jobs N]

--bundles also builds every scaled variant's bundle into DIR/<tier>/<case>/<variant>/ (bam/bundle.py), and the
tier's manifest (data/scaled/<tier>/manifest.json, or under BENCH_SCALED_ROOT) records each case's parameters,
files and storage bytes.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "bam"))
import scaled  # noqa: E402


def one(task):
    case_name, tier, bundles = task
    import bundle  # registers the builders
    start = time.monotonic()
    out = scaled.Out(scaled.ROOT, tier, case_name)
    params = scaled.GENERATORS[case_name](out, tier)
    gen_s = time.monotonic() - start
    variants, images = {}, {}
    for variant in scaled.variants(case_name, bundle.CASES[case_name]):
        t0 = time.monotonic()
        b = bundle.build(case_name, variant, tier=tier)
        storage = {name: int(arr.nbytes) for name, arr in b.storage}
        rec = {"storage_bytes": storage, "storage_total": sum(storage.values()),
               "cache_ratio": round(sum(storage.values()) / scaled.TIER_CACHE_BYTES[tier], 4),
               "params": {k: v for k, v in b.params.items() if not k.startswith("storage.")}}
        if bundles:
            bdir = Path(bundles) / tier / case_name / variant
            meta = b.write(bdir)
            rec["image_bytes"], rec["image_sha256"] = meta["params"]["image_bytes"], meta["image_sha256"]
            first = images.setdefault(meta["image_sha256"], bdir / "image.bin")
            if first != bdir / "image.bin":  # the same image as an earlier variant (a graph's variants): one copy
                (bdir / "image.bin").unlink()
                os.link(first, bdir / "image.bin")
                rec["image_linked_to"] = first.parent.name
        rec["build_s"] = round(time.monotonic() - t0, 2)
        variants[variant] = rec
    return case_name, {"parameters": params, "files": out.files, "variants": variants,
                       "generate_s": round(gen_s, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", action="append", choices=list(scaled.TIERS), required=True)
    ap.add_argument("--cases", default="", help="comma list; default every case with a generator")
    ap.add_argument("--bundles", default="", help="also write the bundles under DIR/<tier>/<case>/<variant>")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--plan", action="store_true",
                    help="print the generators, skipped cases and the tiers' planned sizes as JSON; generate nothing")
    a = ap.parse_args()
    if a.plan:
        import bundle
        print(json.dumps({"generators": sorted(scaled.GENERATORS), "skipped": scaled.SKIPPED,
                          "variants": {c: scaled.variants(c, bundle.CASES[c]) for c in sorted(scaled.GENERATORS)},
                          "plans": {t: {c: scaled.PLANS[c](t) for c in sorted(scaled.PLANS)} for t in a.tier}},
                         default=int))
        return
    cases = [c for c in a.cases.split(",") if c] or sorted(scaled.GENERATORS)
    unknown = [c for c in cases if c not in scaled.GENERATORS]
    if unknown:
        sys.exit(f"no generator for {unknown}")
    for tier in a.tier:
        tasks = [(c, tier, a.bundles) for c in cases]
        manifest_path = scaled.ROOT / tier / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
            "tier": tier, "target_storage_bytes": scaled.TARGET_BYTES[tier],
            "cache_bytes": scaled.TIER_CACHE_BYTES[tier],
            "gpu_budget_bytes": None if tier in scaled.SIM_TIERS else scaled.GPU_BUDGET,
            **({"same_ratio_as": scaled.SIM_TIERS[tier]} if tier in scaled.SIM_TIERS else {}),
            "note": "CPU-generated inputs and reference outputs; no native framework ran at this size", "cases": {}}
        with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as pool:
            for case_name, rec in pool.map(one, tasks):
                manifest["cases"][case_name] = rec
                tot = ", ".join(f"{v}: {r['storage_total'] / 2**20:.1f} MiB" for v, r in rec["variants"].items())
                print(f"{tier:6s} {case_name:36s} gen {rec['generate_s']:7.1f}s  {tot}", flush=True)
        manifest["cases"] = dict(sorted(manifest["cases"].items()))
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
