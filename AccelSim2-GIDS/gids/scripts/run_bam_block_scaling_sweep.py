#!/usr/bin/env python3
"""SSD-count and PCIe-generation scaling of BaM's raw-queue block benchmark.

The unmodified `nvm-block-bench` binary (through the bam_compat shim, direct-IO
raw-queue model) runs at a fixed thread count while the aggregate storage
envelope grows with `--n_ctrls` (1, 2, 4, 8 SSDs; the launcher sets the target
MIOPS to per-SSD x count) on two GPU / PCIe profiles: the A100 with PCIe Gen4
x16 (26 GB/s effective payload, 18 B per core cycle) and the H100 with PCIe
Gen5 x16 (64 GB/s, 32 B per core cycle). Two request sizes separate the two
limits: 512 B Optane reads (5.1 MIOPS per SSD = 2.6 GB/s, IOPS-bound: PCIe
never binds below ten SSDs) and 4 KiB Optane reads (1.5 MIOPS per SSD =
6.1 GB/s: Gen4 saturates at about four SSDs, Gen5 at about ten).

`--report` writes docs/data/bam_block_scaling_<date>.json and the portable
snapshot docs/data/bam_block_scaling.csv behind figures/bam_block_scaling.svg.
Completion-window MIOPS is the artifact's Ops/sec definition (the runner's
`analysis_gids_direct_io_completion_window_miops`). Evidence class
BAM_BLOCK_SCALING_MODEL_RESPONSE_NOT_HARDWARE_CALIBRATION: only the one-SSD
Optane 512 B point has an artifact log (4.90 MIOPS); every other point is the
model's response to a projected envelope.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys
import time

import run_bam_artifact_calibration_campaign as campaign
import run_bam_artifact_suite as suite
import run_bam_benchmark as launcher

GIDS = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = GIDS / "results/bam_block_scaling_20260918"
DOCS_DATA = GIDS.parent.parent / "docs/data"
EVIDENCE = "BAM_BLOCK_SCALING_MODEL_RESPONSE_NOT_HARDWARE_CALIBRATION"
THREADS = 4096
COUNTS = (1, 2, 4, 8)
GPUS = {"bam_a100_pcie4": "A100 / PCIe Gen4", "h100_pcie5": "H100 / PCIe Gen5"}
PRODUCTS = {"bam_optane_512b_read": ("512 B", 2097152), "gids_optane_4kb_read": ("4 KiB", 2097152)}
ARTIFACT_OPTANE_512B_MIOPS = 4.90356  # nvm_block_bench_1_intel.log, the only logged point


def row_name(gpu: str, product: str, count: int) -> str:
    size = "512b" if "512b" in product else "4kb"
    return f"block_{gpu}_{size}_ssd{count}"


def build_plan(results: Path, timeout: int) -> list[dict]:
    plan = []
    for gpu in GPUS:
        for product, (_, num_blks) in PRODUCTS.items():
            page_size = 512 if "512b" in product else 4096
            for count in COUNTS:
                args = [f"--threads={THREADS}", f"--page_size={page_size}", f"--num_blks={num_blks}",
                        "--num_queues=128", "--queue_depth=1024", "--random=true", f"--n_ctrls={count}",
                        "--blk_size=64", "--reqs=1", "--pages=4096", "--gpu=0"]
                r = suite.row(row_name(gpu, product, count), "block", "native_l2_v2", f"{gpu}:{product}", args,
                              None, results, timeout, kind="scaling")
                r.update({"gpu": gpu, "product": product, "ssd_count": count, "page_size": page_size})
                plan.append(r)
    return plan


def profile_facts(gpu: str, product: str) -> dict:
    device = launcher.load_device_profile(f"{gpu}:{product}")
    profiles = json.loads(launcher.SCALING_MANIFEST.read_text(encoding="utf-8"))["gpu_profiles"][gpu]
    return {"core_clock_mhz": device.core_clock_mhz, "per_ssd_miops": device.per_ssd_miops,
            "request_bytes": device.request_bytes, "pcie_bytes_per_core_cycle": device.pcie_bytes_per_core_cycle,
            "pcie_effective_payload_gb_s": float(profiles["pcie_effective_payload_gb_s"]),
            "pcie_cap_miops": float(profiles["pcie_effective_payload_gb_s"]) * 1e9 / device.request_bytes / 1e6}


def measure(out_dir: Path, core_clock_mhz: int) -> dict | None:
    summary = out_dir / "raw/summary.csv"
    if not summary.is_file():
        return None
    record = list(csv.DictReader(summary.open(encoding="utf-8")))[0]
    cycles = float(record.get("tot_sim_cycles") or 0)
    commands = float(record.get("gids_total_storage_read_requests") or 0)
    result = {"status": record.get("status"), "cycles": cycles, "commands": commands}
    value = record.get("analysis_gids_direct_io_completion_window_miops")
    if value not in (None, "", "None"):
        result["sim_miops"] = float(value)
        result["sim_miops_source"] = "completion_window"
    elif cycles and commands:
        result["sim_miops"] = commands / (cycles / (core_clock_mhz * 1e6)) / 1e6
        result["sim_miops_source"] = "whole_run"
    return result


def report(results: Path, plan: list[dict]) -> dict:
    rows = []
    for r in plan:
        out_dir = Path(r["out_dir"])
        facts = profile_facts(r["gpu"], r["product"])
        verdict_path = out_dir / "verdict.json"
        verdict = json.loads(verdict_path.read_text(encoding="utf-8")) if verdict_path.is_file() else None
        entry = {"name": r["name"], "gpu": r["gpu"], "gpu_label": GPUS[r["gpu"]], "product": r["product"],
                 "request_bytes": facts["request_bytes"], "ssd_count": r["ssd_count"], "threads": THREADS,
                 "target_miops": facts["per_ssd_miops"] * r["ssd_count"],
                 "pcie_cap_miops": facts["pcie_cap_miops"], "pcie_bytes_per_core_cycle": facts["pcie_bytes_per_core_cycle"],
                 "expected_miops": min(facts["per_ssd_miops"] * r["ssd_count"], facts["pcie_cap_miops"]),
                 "status": verdict["status"] if verdict else ("RUNNING" if campaign.in_progress(r) else "INCOMPLETE"),
                 "wall_seconds": verdict.get("wall_seconds") if verdict else None,
                 "measurement": measure(out_dir, facts["core_clock_mhz"])}
        if r["ssd_count"] == 1 and "512b" in r["product"]:
            entry["artifact_miops"] = ARTIFACT_OPTANE_512B_MIOPS
        rows.append(entry)
    return {"schema_version": 1, "evidence_class": EVIDENCE, "hardware_calibration": False,
            "results_dir": str(results), "threads": THREADS,
            "method": "unmodified nvm-block-bench through the shim's raw-queue model; --n_ctrls grows the "
                      "aggregate envelope; completion-window MIOPS = the artifact's Ops/sec definition; "
                      "PCIe cap = effective payload rate / request bytes", "rows": rows}


def snapshot_csv(document: dict, path: Path) -> None:
    fields = ["gpu", "gpu_label", "request_bytes", "ssd_count", "target_miops", "pcie_cap_miops", "expected_miops",
              "completion_window_miops", "sim_cycles", "commands", "status", "artifact_miops", "source"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in document["rows"]:
            m = r.get("measurement") or {}
            if r["status"] != "PASS" or "sim_miops" not in m:
                continue
            writer.writerow({"gpu": r["gpu"], "gpu_label": r["gpu_label"], "request_bytes": r["request_bytes"],
                             "ssd_count": r["ssd_count"], "target_miops": f"{r['target_miops']:.4f}",
                             "pcie_cap_miops": f"{r['pcie_cap_miops']:.4f}", "expected_miops": f"{r['expected_miops']:.4f}",
                             "completion_window_miops": f"{m['sim_miops']:.6f}", "sim_cycles": int(m["cycles"]),
                             "commands": int(m["commands"]), "status": r["status"],
                             "artifact_miops": r.get("artifact_miops", ""),
                             "source": f"results/{Path(document['results_dir']).name}/{r['name']}"})


def markdown(document: dict) -> str:
    lines = ["| row | GPU / PCIe | request | SSDs | target MIOPS | PCIe cap | status | completion-window MIOPS | cycles |",
             "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |"]
    for r in document["rows"]:
        m = r.get("measurement") or {}
        lines.append(f"| {r['name']} | {r['gpu_label']} | {r['request_bytes']} B | {r['ssd_count']} | {r['target_miops']:.1f} | "
                     f"{r['pcie_cap_miops']:.1f} | {r['status']} | {m.get('sim_miops', float('nan')):.3f} | {int(m.get('cycles') or 0)} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=86400)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--gpgpu-build", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.jobs > 32:
        parser.error("--jobs must be within 1..32 (host policy)")
    results = args.results.resolve()
    results.mkdir(parents=True, exist_ok=True)
    plan = suite.with_gpgpu_build(build_plan(results, args.timeout), args.gpgpu_build)
    if args.only:
        plan = [r for r in plan if any(r["name"].startswith(prefix) for prefix in args.only)]
    (results / "sweep_plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    if not args.report:
        pending = [r for r in plan if not suite.is_done(r) and not campaign.in_progress(r)]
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
                      f"done={outcome.get('done')} wall={outcome['wall_seconds']}s", flush=True)
    document = report(results, plan)
    stamp = results.name.rsplit("_", 1)[-1]
    out = DOCS_DATA / f"bam_block_scaling_{stamp}.json"
    out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    snapshot_csv(document, DOCS_DATA / "bam_block_scaling.csv")
    print(markdown(document))
    print(f"evidence: {out}\nsnapshot: {DOCS_DATA / 'bam_block_scaling.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
