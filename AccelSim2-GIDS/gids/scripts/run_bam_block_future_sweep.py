#!/usr/bin/env python3
"""BaM's block benchmark on the simulator past today's SSDs and PCIe link.

The question is what limits the GPU side once storage could deliver more than
PCIe Gen4 x16: the same `nvm-block-bench` commands as the A100 emulator rows in
gpu_emulator/a100/commands/block_scaling.jsonl (65,536 random reads, --reqs=1,
--pages=threads), on the A100 profile (108 SMs, 1410 MHz), with
- the Optane envelope (5.1 MIOPS and 11 us per SSD, 512 B),
- a future 512 B SSD (10 MIOPS, 2 us) or 4 KiB SSD (3 MIOPS, 5 us),
- an ideal device (no rate limit, 1-cycle latency),
each with the PCIe Gen4 link of the profile (18 B per core cycle) and with the
link effectively removed (GIDS_PCIE_FABRIC_BYTES_PER_CYCLE=0: one cycle per
event per lane). Overrides go through run_bam_benchmark.py --gids-env, so the
frozen device manifests stay untouched.

Unlike run_bam_block_scaling_sweep.py this writes nothing under docs/: the
plan, the per-row bottleneck counters and the report stay in --results.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import time

import run_bam_artifact_calibration_campaign as campaign
import run_bam_artifact_suite as suite

GIDS = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = GIDS / "results/block_future_20261009"
CLOCK_MHZ = 1410
THREADS = 65536
DEVICES = {512: "bam_a100_pcie4:bam_optane_512b_read", 4096: "bam_a100_pcie4:gids_optane_4kb_read"}
# (name, request bytes, per-SSD MIOPS (0: unlimited), latency ns, SSD counts, PCIe B/cycle settings)
ENVELOPES = (
    ("optane512", 512, 5.1, 11000, (2, 4, 16), (18,)),
    ("fast512", 512, 10.0, 2000, (1, 2, 4, 8, 16), (18, 0)),
    ("ideal512", 512, 0.0, 0, (1, 8, 16, 32), (0,)),
    ("fast4k", 4096, 3.0, 5000, (4, 8, 16), (18, 0)),
)
# Low load: one warp (32 threads) or 1,024 threads, 16 requests each, one SSD (Optane or ideal), the
# Gen4 link: what one command costs on the GPU side (the emulator rows are in low_load.jsonl).
LOW_LOAD = (("optane512", 512, 5.1, 11000), ("ideal512", 512, 0.0, 0))
LOW_THREADS, LOW_REQS = (32, 1024), 16
# summary.csv columns that show where the time goes (queue locks, CQ polling, PCIe lanes,
# SSD queues, control admission, per-SM micro-op issue).
COUNTER_PREFIXES = ("tot_sim_cycles", "gids_total_storage_read_requests", "analysis_gids_direct_io_",
                    "gids_total_bam_queue_lock_", "gids_total_bam_cq_pos_lock_", "gids_total_cq_poll_",
                    "gids_total_sq_doorbell", "gids_total_cq_doorbell", "gids_total_pcie_fabric_",
                    "gids_ssd_array_", "gids_total_storage_queue_delay", "gids_total_micro_op_",
                    "gids_total_control_admission_", "gids_total_bam_sq_admission", "gids_total_bam_cq_admission",
                    "gids_total_bam_cid_admission", "gids_total_direct_io_producer_blocked",
                    "gids_first_direct_io_completion_cycle", "gids_last_direct_io_completion_cycle")


def row_name(env_name: str, count: int, pcie: int, threads: int = THREADS) -> str:
    return f"blk_{env_name}_t{threads // 1024}k_n{count}_pcie{'off' if pcie == 0 else pcie}"


def build_plan(results: Path, timeout: int, low_load: bool = False, threads: int = THREADS,
               low_threads: tuple[int, ...] = LOW_THREADS, low_queues: int = 128) -> list[dict]:
    plan = []
    if low_load:
        for env_name, size, miops, lat_ns in LOW_LOAD:
            for threads in low_threads:
                env = {"GIDS_STORAGE_TARGET_MIOPS": f"{miops:g}",
                       "GIDS_STORAGE_READ_LATENCY": str(max(1, round(lat_ns * CLOCK_MHZ / 1000)))}
                args = [f"--threads={threads}", f"--page_size={size}", "--num_blks=2097152",
                        f"--num_queues={low_queues}", "--queue_depth=1024", "--random=true", "--n_ctrls=1",
                        f"--blk_size={min(64, threads)}", f"--reqs={LOW_REQS}", f"--pages={threads}", "--gpu=0"]
                queues = "" if low_queues == 128 else f"_q{low_queues}"
                r = suite.row(f"blk_{env_name}_t{threads}_r{LOW_REQS}_n1_pcie18{queues}", "block", "native_l2_v2",
                              DEVICES[size], args, env, results, timeout, kind="low_load")
                r.update({"envelope": env_name, "request_bytes": size, "per_ssd_miops": miops, "latency_ns": lat_ns,
                          "ssd_count": 1, "pcie_bytes_per_cycle": 18, "threads": threads, "reqs": LOW_REQS,
                          "queues": low_queues})
                plan.append(r)
        return plan
    for env_name, size, miops, lat_ns, counts, pcie_settings in ENVELOPES:
        for pcie in pcie_settings:
            for count in counts:
                env = {"GIDS_STORAGE_TARGET_MIOPS": f"{miops * count:g}",
                       "GIDS_STORAGE_READ_LATENCY": str(max(1, round(lat_ns * CLOCK_MHZ / 1000))),
                       "GIDS_PCIE_FABRIC_BYTES_PER_CYCLE": str(pcie)}
                args = [f"--threads={threads}", f"--page_size={size}", "--num_blks=2097152", "--num_queues=128",
                        "--queue_depth=1024", "--random=true", f"--n_ctrls={count}", "--blk_size=64", "--reqs=1",
                        f"--pages={threads}", "--gpu=0"]
                r = suite.row(row_name(env_name, count, pcie, threads), "block", "native_l2_v2", DEVICES[size], args,
                              env, results, timeout, kind="future")
                r.update({"envelope": env_name, "request_bytes": size, "per_ssd_miops": miops, "latency_ns": lat_ns,
                          "ssd_count": count, "pcie_bytes_per_cycle": pcie, "threads": threads})
                plan.append(r)
    return plan


def apply_variant(plan: list[dict], args) -> None:
    """Sensitivity variants: another feature profile, extra --gids-env settings, config overrides."""
    for r in plan:
        cmd = r["command"]
        if args.profile:
            cmd[cmd.index("--profile") + 1] = args.profile
        sep = cmd.index("--")
        extra = [x for kv in args.gids_env for x in ("--gids-env", kv)]
        if args.config_overrides:
            extra += ["--config-overrides", args.config_overrides]
        cmd[sep:sep] = extra
        r["variant"] = {"profile": args.profile or "native_l2_v2", "gids_env": args.gids_env,
                        "config_overrides": args.config_overrides}


def counters(out_dir: Path) -> dict | None:
    summary = out_dir / "raw/summary.csv"
    if not summary.is_file():
        return None
    record = list(csv.DictReader(summary.open(encoding="utf-8")))[0]
    kept = {k: v for k, v in record.items() if k.startswith(COUNTER_PREFIXES) and v not in (None, "", "None")}
    cycles = float(record.get("tot_sim_cycles") or 0)
    commands = float(record.get("gids_total_storage_read_requests") or 0)
    window = record.get("analysis_gids_direct_io_completion_window_miops")
    return {"status": record.get("status"), "cycles": cycles, "commands": commands,
            "whole_run_miops": commands * CLOCK_MHZ / cycles if cycles else None,
            "window_miops": float(window) if window not in (None, "", "None") else None, "counters": kept}


def report(results: Path, plan: list[dict]) -> dict:
    rows = []
    for r in plan:
        out_dir = Path(r["out_dir"])
        verdict_path = out_dir / "verdict.json"
        verdict = json.loads(verdict_path.read_text(encoding="utf-8")) if verdict_path.is_file() else None
        rows.append({k: r.get(k) for k in ("name", "envelope", "request_bytes", "per_ssd_miops", "latency_ns",
                                           "ssd_count", "pcie_bytes_per_cycle", "threads", "reqs", "env", "variant")}
                    | {"offered_miops": r["per_ssd_miops"] * r["ssd_count"] or None,
                       "status": verdict["status"] if verdict else ("RUNNING" if campaign.in_progress(r) else "INCOMPLETE"),
                       "wall_seconds": verdict.get("wall_seconds") if verdict else None,
                       "measurement": counters(out_dir)})
    return {"schema_version": 1, "evidence_class": "BAM_BLOCK_FUTURE_SSD_MODEL_RESPONSE_NOT_HARDWARE_CALIBRATION",
            "results_dir": str(results), "clock_mhz": CLOCK_MHZ, "rows": rows}


def markdown(document: dict) -> str:
    lines = ["| row | offered MIOPS | PCIe B/cycle | status | whole-run MIOPS | window MIOPS | cycles |",
             "| --- | ---: | ---: | --- | ---: | ---: | ---: |"]
    for r in document["rows"]:
        m = r.get("measurement") or {}
        fmt = lambda x: f"{x:.2f}" if isinstance(x, float) else "-"
        lines.append(f"| {r['name']} | {fmt(r['offered_miops'])} | {r['pcie_bytes_per_cycle']} | {r['status']} | "
                     f"{fmt(m.get('whole_run_miops'))} | {fmt(m.get('window_miops'))} | {int(m.get('cycles') or 0)} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=172800)
    parser.add_argument("--only", action="append", default=[], help="row-name prefix (repeatable)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", action="store_true", help="only collect the finished rows")
    parser.add_argument("--gpgpu-build", type=Path, default=None)
    parser.add_argument("--low-load", action="store_true", help="the one-warp and 1,024-thread rows instead")
    parser.add_argument("--profile", default=None, help="feature profile instead of native_l2_v2 (sensitivity)")
    parser.add_argument("--gids-env", action="append", default=[], metavar="KEY=VALUE",
                        help="extra simulator setting for every row (sensitivity; repeatable)")
    parser.add_argument("--config-overrides", default=None, help="run_bam_benchmark.py --config-overrides")
    parser.add_argument("--threads", type=int, default=THREADS,
                        help="requests (one per thread) of the scaling rows; the simulator slows down with more")
    parser.add_argument("--low-threads", default=",".join(map(str, LOW_THREADS)),
                        help="thread counts of the --low-load rows (comma list; 1 = one lane alone)")
    parser.add_argument("--low-queues", type=int, default=128, help="queues of the --low-load rows' SSD")
    args = parser.parse_args(argv)
    low_threads = tuple(int(t) for t in args.low_threads.split(",") if t)
    if args.jobs < 1 or args.jobs > 32:
        parser.error("--jobs must be within 1..32 (host policy)")
    results = args.results.resolve()
    results.mkdir(parents=True, exist_ok=True)
    plan = suite.with_gpgpu_build(build_plan(results, args.timeout, args.low_load, args.threads, low_threads,
                                             args.low_queues), args.gpgpu_build)
    apply_variant(plan, args)
    if args.only:
        plan = [r for r in plan if any(r["name"].startswith(prefix) for prefix in args.only)]
    (results / "sweep_plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    if not args.report:
        pending = [r for r in plan if not suite.is_done(r) and not campaign.in_progress(r)]
        # Shortest rows first: more SSDs and no PCIe limit finish in fewer cycles.
        pending.sort(key=lambda r: (r["per_ssd_miops"] * r["ssd_count"] == 0, -(r["per_ssd_miops"] * r["ssd_count"])))
        print(f"plan: {len(plan)} rows, {len(pending)} to run, jobs={args.jobs}", flush=True)
        if args.dry_run:
            for r in pending:
                print("  ", r["name"], "->", " ".join(r["command"]))
            return 0
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(suite.run_row, r, results): r for r in pending}
            for future in as_completed(futures):
                outcome = future.result()
                print(f"{time.strftime('%H:%M:%S')} {outcome['name']}: {outcome['status']} rc={outcome.get('returncode')} "
                      f"wall={outcome['wall_seconds']}s", flush=True)
                (results / "future_sweep.json").write_text(json.dumps(report(results, plan), indent=1) + "\n",
                                                          encoding="utf-8")
    document = report(results, plan)
    (results / "future_sweep.json").write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(markdown(document))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
