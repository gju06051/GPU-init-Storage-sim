#!/usr/bin/env python3
"""Checks the scaled input tiers' generators (scripts/scaled/) on this machine.

Per case: generate the tier's inputs; on the tiny tier (any tier with --tests) compare the generator's reference
outputs with the small tier's reference code (scaled.TESTS); build every variant's bundle; with --gpu, run
bam_workloads on it (BaM on the emulated SSD, and --modes direct) and verify the outputs bit for bit; then delete
the bundle and, unless --keep, the case's inputs.

    benchmarks/.venv/bin/python benchmarks/scripts/check_scaled.py --tier tiny [--cases 04_cudf_filter_gather,...]
        [--root DIR] [--gpu 0 --binary benchmarks/build_tiers86b/ubench/bam_workloads] [--modes bam,direct]
        [--cache BYTES] [--passes 2] [--keep] [--reuse] [--tests]

--root puts the inputs elsewhere than data/scaled (BENCH_SCALED_ROOT); bundles and outputs go to a temporary
directory under it. --cache defaults to the tier's (scaled.TIER_CACHE_BYTES: 4 GiB, 64 MiB at the simulator
tiers). Exit status 1 when a check fails.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", default="tiny")
    ap.add_argument("--cases", default="")
    ap.add_argument("--root", default="")
    ap.add_argument("--gpu", default="")
    ap.add_argument("--binary", default=str(BENCH / "build_tiers86b/ubench/bam_workloads"))
    ap.add_argument("--modes", default="bam")
    ap.add_argument("--cache", type=int, default=None, help="BaM cache bytes (default: the tier's)")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--keep", action="store_true", help="keep the generated inputs")
    ap.add_argument("--reuse", action="store_true", help="use inputs generated before (with --keep)")
    ap.add_argument("--tests", action="store_true", help="the reference checks at any tier (default: tiny only)")
    a = ap.parse_args()
    if a.root:
        os.environ["BENCH_SCALED_ROOT"] = str(Path(a.root).resolve())
    sys.path.insert(0, str(BENCH / "scripts"))
    sys.path.insert(0, str(BENCH / "bam"))
    import bundle  # noqa: E402
    import scaled  # noqa: E402
    root = scaled.ROOT
    if a.cache is None:
        a.cache = scaled.TIER_CACHE_BYTES[a.tier]
    cases = [c for c in a.cases.split(",") if c] or sorted(scaled.GENERATORS)
    work = root / f"_check_{a.tier}_{os.getpid()}"
    failed = []
    for case in cases:
        t0 = time.monotonic()
        if not a.reuse:
            out = scaled.Out(root, a.tier, case)
            params = scaled.GENERATORS[case](out, a.tier)
            print(f"{case}: generated in {time.monotonic() - t0:.1f}s: {json.dumps(params)}", flush=True)
        if (a.tier == "tiny" or a.tests) and case in scaled.TESTS:
            res = scaled.TESTS[case](root, a.tier)
            bad = [k for k, ok in res.items() if not ok]
            print(f"{case}: reference checks {len(res) - len(bad)}/{len(res)}" + (f" FAILED {bad}" if bad else ""),
                  flush=True)
            if bad:
                failed.append(f"{case}: {bad}")
        for variant in scaled.variants(case, bundle.CASES[case]):
            bdir = work / case / variant
            t1 = time.monotonic()
            meta = bundle.build(case, variant, tier=a.tier).write(bdir)
            msg = f"{case}/{variant}: bundle {meta['params']['image_bytes'] / 2**20:.1f} MiB image " \
                  f"in {time.monotonic() - t1:.1f}s"
            for mode in [m for m in a.modes.split(",") if m] if a.gpu != "" else []:
                odir = work / case / f"{variant}_{mode}"
                odir.mkdir(parents=True, exist_ok=True)
                cmd = [a.binary, f"--bundle={bdir}", f"--out={odir}", f"--mode={mode}", f"--passes={a.passes}",
                       f"--cache={a.cache}", f"--save-passes=0,last", f"--timeout={a.timeout}"]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if proc.returncode:
                    failed.append(f"{case}/{variant}/{mode}: rc {proc.returncode}")
                    msg += f"\n    {mode}: FAILED rc={proc.returncode}: {proc.stderr.strip()[-400:]}"
                    continue
                rec = json.loads((odir / "record.json").read_text())
                ok, checks = bundle.verify(bdir, odir, a.passes, saved=sorted({0, a.passes - 1}))
                if not ok:
                    failed.append(f"{case}/{variant}/{mode}: outputs differ")
                msg += f"\n    {mode}: {'PASS' if ok else 'FAIL ' + json.dumps(checks)[:300]} pass_ms " + \
                       ", ".join(f"{t:.1f}" for t in rec["pass_ms"])
                shutil.rmtree(odir)
            print(msg, flush=True)
            shutil.rmtree(bdir)
        if not a.keep:
            for sub in (f"generated/{case}", f"derived/{case}"):
                shutil.rmtree(root / a.tier / sub, ignore_errors=True)
            (root / a.tier / "config" / f"{case}.json").unlink(missing_ok=True)
        print(f"{case}: done in {time.monotonic() - t0:.1f}s", flush=True)
    shutil.rmtree(work, ignore_errors=True)
    if failed:
        print("FAILED:\n  " + "\n  ".join(failed))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
