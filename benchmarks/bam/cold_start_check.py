#!/usr/bin/env python3
"""Cold-start polling check on the GIDS simulator (gids_hotspot_stall_note.md; diagnostic).

Runs, in --mode=bam only (the tree's canonical config), the two access shapes that stalled the simulator before the
native-table starvation guard (fix/gids-sim-correctness, 2026-10-02) and were avoided
rather than rerun:
  binary_per_byte        26's first kernel: a thread per output byte reads 8 elements (32 B),
                         a warp 1 KiB of lane-strided addresses (params access=per_byte)
  <hit probe>_cold       hit probe variants with 352 warps and no prewarm: the warps start
                         on 64 cold pages together (params prewarm=0)
plus the coalesced binary kernel as a control. The variants are registered here only, under
92_cold_start, so the catalog and reports never list them. Writes
results/92_cold_start/<stamp>/{gids/,summary.json}.
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import bundle
import cases_wave3
import probes
import run_gids

CASE = "92_cold_start"
COLD = [probes.variant(chase, spread, 352, 0) for chase in (1, 0) for spread in (0, 1)]
VARIANTS = ["binary", "binary_per_byte"] + [v + "_cold" for v in COLD]


@bundle.register(CASE, VARIANTS)
def build_cold_start(case, name, nq):
    if name.startswith("binary"):
        b = cases_wave3.build_cuvs_quantize("26_cuvs_quantize", "binary", nq)
        if name == "binary_per_byte":
            b.params["access"] = "per_byte"
        return b
    b = probes.build_hit_probe(probes.PROBE, name.removesuffix("_cold"), nq)
    b.params["prewarm"] = 0
    return b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree", type=Path, required=True, help="simulator tree (libcudart, launcher)")
    p.add_argument("--binary", type=Path, required=True, help="bam_workloads built with access=per_byte support")
    p.add_argument("--variants", default="", help="comma list; default all")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--timeout", type=int, default=3600, help="wall seconds per run")
    p.add_argument("--max-cycle", type=int, default=200_000_000)
    p.add_argument("--gids-env", action="append", default=[], metavar="GIDS_NAME=VALUE")
    a = p.parse_args()
    run_gids.BINARY = a.binary.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = bundle.BENCH / "results" / CASE / stamp
    gdir = run_dir / "gids"
    variants = [v for v in VARIANTS if not a.variants or v in a.variants.split(",")]
    gargs = argparse.Namespace(passes=2, page=4096, cache=64 << 20, queues=16, qdepth=1024, block=128,
                               profile="bam_artifact_calibrated",
                               device_profile="bam_a100_pcie4:gids_optane_4kb_read",
                               gpgpusim_config=run_gids.canonical_config(a.tree),
                               gids_env=a.gids_env, max_cycle=a.max_cycle, timeout=a.timeout)
    for v in variants:
        bundle.build(CASE, v).write(gdir / f"bundle_{v}")
    rbb = run_gids.load_launcher(a.tree)
    rows = []
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures = {pool.submit(run_gids.run_variant, rbb, CASE, v, "bam", gargs, gdir, a.tree): v for v in variants}
        for f in futures:
            r = f.result()
            rows.append(r)
            s = r.get("summary") or {}
            print(f"{r['status']} {futures[f]} cycles={s.get('tot_sim_cycles')} pass_cycles={r.get('pass_cycles')} "
                  f"errors={r.get('simulator_errors')} wall={r.get('wall_s')}s", flush=True)
    record = {"case": CASE, "run_id": stamp, "status": "PASS" if all(r["status"] == "PASS" for r in rows) else "FAIL",
              "simulator_tree": str(a.tree),
              "simulator_revision": subprocess.run(["git", "-C", str(a.tree), "rev-parse", "HEAD"],
                                                   capture_output=True, text=True).stdout.strip(),
              "binary": str(run_gids.BINARY),
              "build": json.loads(Path(str(run_gids.BINARY) + ".build.json").read_text()),
              "options": {k: str(v) for k, v in vars(a).items()},
              "rows": [{k: v for k, v in r.items() if k != "kernels"} for r in rows]}
    (run_dir / "summary.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{record['status']} {run_dir}")
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
