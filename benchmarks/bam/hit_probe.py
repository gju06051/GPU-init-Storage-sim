#!/usr/bin/env python3
"""Warm storage-read cost probe on both backends (diagnostic; bam/hit_cost_analysis.md).

Every probe variant (bam/probes.py) runs on the real GPU (gpu_ubench: real BaM against the
emulated SSD) and on the GIDS simulator (bam_compat), in --mode=bam and --mode=direct; the
_sw variants run only --mode=direct, executing BaM's software hit path on device memory.
The grid is fixed by the variant's warp count, so both backends run the same concurrency.
Writes results/90_bam_hit_probe/<stamp>/summary.json and prints a table.
"""
import argparse
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import bundle
import probes
import run_gids
import run_ubench

SIM_GHZ = 1.41  # core clock of the canonical a100_hbm2e_1stack_8ch config (run_gids.canonical_config)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0")
    p.add_argument("--jobs", type=int, default=12, help="concurrent simulator runs")
    p.add_argument("--variants", default="", help="comma list; default all")
    p.add_argument("--skip-gids", action="store_true")
    p.add_argument("--tree", type=Path, default=run_gids.TREE)
    # Simulator sensitivity runs (2026-10-09): simulator only, other settings, a subset of modes.
    p.add_argument("--skip-ubench", action="store_true", help="simulator only (the real GPU's rows are elsewhere)")
    p.add_argument("--modes", default="bam,direct", help="modes of the non-_sw variants")
    p.add_argument("--profile", default="bam_artifact_calibrated", help="simulator feature profile")
    p.add_argument("--gids-env", action="append", default=[], metavar="GIDS_NAME=VALUE")
    p.add_argument("--config-overrides", default="",
                   help="';'-separated GPGPU-Sim options appended to the canonical config (the last value wins)")
    p.add_argument("--label", default="", help="suffix of the run directory")
    p.add_argument("--emu-arg", action="append", default=[],
                   help="extra emulator option of the real-GPU runs, e.g. --emu-arg=--emu-series-cap=0")
    p.add_argument("--gpgpusim-config", default=None,
                   help="simulator config instead of the tree's canonical 22-SM one (e.g. a100_hbm2e_full_40ch)")
    p.add_argument("--gpgpu-build", type=Path, default=None, metavar="DIR",
                   help="simulator build whose libcudart.so the runs load (run_gids.py --gpgpu-build)")
    p.add_argument("--ubench-binary", type=Path, default=None,
                   help="bam_workloads to run on the real GPU (build.sh with BUILD_DIR, e.g. UBENCH_BAM_PATCHES)")
    a = p.parse_args()
    if a.gpgpu_build:
        run_gids.GPGPU_BUILD = a.gpgpu_build.resolve()
    if a.ubench_binary:
        run_ubench.BINARY = a.ubench_binary.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = bundle.BENCH / "results" / probes.PROBE / (stamp + (f"_{a.label}" if a.label else ""))
    variants = [v for v in probes.CONFIGS if not a.variants or v in a.variants.split(",")]
    modes = tuple(m for m in a.modes.split(",") if m)
    jobs = [(v, m) for v in variants for m in (("direct",) if probes.CONFIGS[v]["sw"] else modes)]

    uargs = argparse.Namespace(passes=2, page=4096, cache=64 << 20, queues=16, qdepth=1024, block=128, timeout=120,
                               ssd="optane", emu_sms=2, emu_arg=list(a.emu_arg))
    (run_dir / "ubench").mkdir(parents=True)
    urows = {}
    if not a.skip_ubench:
        uuid = run_ubench.gpu_uuid(a.gpu)
        urows = {(v, m): run_ubench.run_variant(probes.PROBE, v, m, uargs, run_dir / "ubench", uuid) for v, m in jobs}
    for (v, m), r in urows.items():
        print(f"ubench {r['status']} {v} {m} pass_ms={r.get('pass_ms')}", flush=True)

    grows = {}
    if not a.skip_gids:
        gdir = run_dir / "gids"
        config = a.gpgpusim_config or run_gids.canonical_config(a.tree)
        if a.config_overrides:
            gdir.mkdir(parents=True, exist_ok=True)
            derived = gdir / "gpgpusim.config"
            lines = [x.strip() for x in a.config_overrides.split(";") if x.strip()]
            derived.write_text(Path(config).read_text() + "\n# hit_probe.py --config-overrides\n" + "\n".join(lines) + "\n")
            config = str(derived)
        gargs = argparse.Namespace(passes=2, page=4096, cache=64 << 20, queues=16, qdepth=1024, block=128,
                                   profile=a.profile, device_profile="bam_a100_pcie4:gids_optane_4kb_read",
                                   gpgpusim_config=config, gids_env=a.gids_env, max_cycle=200_000_000, timeout=7200)
        for v in variants:
            bundle.build(probes.PROBE, v).write(gdir / f"bundle_{v}")
        rbb = run_gids.load_launcher(a.tree)
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            futures = {pool.submit(run_gids.run_variant, rbb, probes.PROBE, v, m, gargs, gdir, a.tree): (v, m)
                       for v, m in jobs}
            for f, key in futures.items():
                grows[key] = f.result()
                print(f"gids {grows[key]['status']} {key[0]} {key[1]} pass_cycles={grows[key].get('pass_cycles')}",
                      flush=True)

    clocks = [r["emu"]["sm_cycles_per_ns"] for r in urows.values() if r.get("emu", {}).get("sm_cycles_per_ns")]
    ghz = statistics.median(clocks) if clocks else None
    table = []
    for v in variants:
        cfg = probes.CONFIGS[v]
        for m in (("direct",) if cfg["sw"] else modes):
            u, g = urows.get((v, m), {}), grows.get((v, m), {})
            u_ns = u["pass_ms"][1] * 1e6 / cfg["iters"] if u.get("status") == "PASS" else None
            # The simulator runs a warm-up launch before the two passes (three kernels, which pass_cycles
            # cannot split): the last kernel is the warm pass, as hit_probe_gids_only.py takes it.
            warm = (g["pass_cycles"][1] if g.get("pass_cycles") else (g.get("kernels") or [{}])[-1].get("cycles"))
            g_cyc = warm / cfg["iters"] if g.get("status") == "PASS" and warm else None
            table.append({"variant": v, "mode": ("", "sw", "sw2")[cfg["sw"]] or m, **cfg,
                          "ubench_status": u.get("status"), "ubench_warm_ms": (u.get("pass_ms") or [None, None])[1],
                          "ubench_ns_per_step": u_ns, "ubench_cycles_per_step": u_ns * ghz if u_ns and ghz else None,
                          "gids_status": g.get("status"), "gids_warm_cycles": warm if g.get("status") == "PASS" else None,
                          "gids_cycles_per_step": g_cyc, "gids_ns_per_step": g_cyc / SIM_GHZ if g_cyc else None})
    summary = {"stamp": stamp, "ubench_sm_ghz_median": ghz, "sim_ghz": SIM_GHZ, "rows": table,
               "simulator_settings": {"profile": a.profile, "gids_env": a.gids_env, "config_overrides": a.config_overrides,
                                      "tree": str(a.tree)},
               "ubench_binary": str(run_ubench.BINARY),
               "ubench": {f"{v}:{m}": {k: r.get(k) for k in ("status", "pass_ms", "launch", "emu")}
                          for (v, m), r in urows.items()},
               "gids": {f"{v}:{m}": {k: r.get(k) for k in ("status", "pass_cycles", "simulator_errors", "summary")}
                        for (v, m), r in grows.items()}}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(f"real GPU SM clock (median) {ghz} GHz; per step = one dependent or independent read per lane")
    print(f"{'variant':22} {'mode':6} {'ubench ns/step':>14} {'ubench cyc':>10} {'gids cyc':>10} {'gids ns':>9}")
    for r in table:
        fmt = lambda x, f: format(x, f) if x is not None else "-"  # noqa: E731
        print(f"{r['variant']:22} {r['mode']:6} {fmt(r['ubench_ns_per_step'], '14.1f')} "
              f"{fmt(r['ubench_cycles_per_step'], '10.0f')} {fmt(r['gids_cycles_per_step'], '10.0f')} "
              f"{fmt(r['gids_ns_per_step'], '9.1f')}")
    print(run_dir / "summary.json")


if __name__ == "__main__":
    main()
