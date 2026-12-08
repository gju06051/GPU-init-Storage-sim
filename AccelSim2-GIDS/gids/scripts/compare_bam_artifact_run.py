#!/usr/bin/env python3
"""Compare one bam_compat run against a BaM artifact-log reference row.

The BaM ASPLOS'23 artifact logs (docs/data/bam_artifact_references_20260916.json,
parsed by parse_bam_aoe_logs.py) are the only integrated GPU+storage
measurements this project can obtain: the machine that produced them is not
available, so the comparison is a *calibration input*, not held-out accuracy.

For a run directory written by run_bam_benchmark.py this tool reads
mapping.json (thread count, device profile, gpgpusim config), the per-kernel
`gpu_sim_cycle` lines of the simulator stdout and summary.csv, converts
simulated cycles to microseconds with the profile's core clock, and reports,
per kernel launch (the artifact benchmarks launch one kernel per iteration /
pattern), the modeled elapsed time next to the reference elapsed time.

Because the runs are reduced in thread count, two comparisons are printed and
neither is silently preferred:

* `work_scaled`: modeled elapsed x (reference threads / simulated threads) --
  valid only when the reduced run still fills the GPU (one resident wave or
  more: threads >= SMs x 2048 for BaM's `__launch_bounds__(64, 32)` kernels);
* `per_warp_iteration_cycles`: modeled cycles per (warp x iteration) at the
  run's warps-per-SM, next to the hardware value implied by the reference
  (elapsed x clock / (warps x iterations / resident waves)); this is the
  occupancy-aware quantity the hit-path calibration targets.

The A100 core clock (1410 MHz) and SM count come from the run's gpgpusim
config, so a 22-SM (`a100_hbm2e_1stack_8ch`) run is compared at its own
occupancy. The GPU model of the artifact machine is an assumption (A100).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

GIDS = Path(__file__).resolve().parent.parent
DEFAULT_REFERENCES = GIDS.parent.parent / "docs/data/bam_artifact_references_20260916.json"
EVIDENCE = "BAM_ARTIFACT_INTEGRATED_CALIBRATION_INPUT_NOT_HELD_OUT_ACCURACY"

KERNEL_RE = re.compile(r"^kernel_name = (?P<name>\S+)\s*$\n^kernel_launch_uid = (?P<uid>\d+)\s*$(?:\n.*?)*?^gpu_sim_cycle = (?P<cycles>\d+)\s*$",
                       re.M)
CLUSTERS_RE = re.compile(r"^-gpgpu_n_clusters\s+(\d+)", re.M)
CORES_RE = re.compile(r"^-gpgpu_n_cores_per_cluster\s+(\d+)", re.M)
CLOCK_RE = re.compile(r"^-gpgpu_clock_domains\s+(\d+(?:\.\d+)?):", re.M)
BAM_WARPS_PER_SM = 64  # __launch_bounds__(64, 32): 32 CTAs x 2 warps


def per_kernel_cycles(stdout: str) -> list[dict]:
    kernels = []
    for match in KERNEL_RE.finditer(stdout):
        kernels.append({"name": match.group("name"), "uid": int(match.group("uid")),
                        "gpu_sim_cycle": int(match.group("cycles"))})
    return kernels


def config_facts(config_text: str) -> dict:
    clusters = CLUSTERS_RE.search(config_text)
    cores = CORES_RE.search(config_text)
    clock = CLOCK_RE.search(config_text)
    if not (clusters and cores and clock):
        raise ValueError("gpgpusim config lacks n_clusters / n_cores_per_cluster / clock_domains")
    return {"sms": int(clusters.group(1)) * int(cores.group(1)), "core_clock_mhz": float(clock.group(1))}


def find_stdout(run_dir: Path) -> Path:
    candidates = sorted(run_dir.glob("raw/canonical/*/*/stdout.log"))
    if not candidates:
        raise FileNotFoundError(f"no stdout.log under {run_dir}/raw/canonical")
    return candidates[0]


def read_summary(run_dir: Path) -> dict[str, str]:
    rows = list(csv.DictReader((run_dir / "raw/summary.csv").open(encoding="utf-8")))
    if len(rows) != 1:
        raise ValueError("summary.csv must hold exactly one row")
    return rows[0]


def reference_row(references: dict, log_file: str) -> dict:
    for row in references["rows"]:
        if row["file"] == log_file:
            return row
    raise KeyError(f"{log_file} not in {DEFAULT_REFERENCES.name}")


def reference_iterations(row: dict) -> list[dict]:
    """One entry per kernel launch the artifact log timed, in launch order."""
    binary = row["binary"]
    if binary == "nvm-cache-bench":
        return [{"label": f"Itr{e['itr']}", "elapsed_us": float(e["elapsed_us"]), "ops": int(e["ops"]),
                 "warps": int(row["cache_rows"][i]["n_warps"]), "iterations_per_warp": 16}
                for i, e in enumerate(row["elapsed"])]
    if binary == "nvm-pattern-bench":
        rows = []
        for p in row["pattern_rows"]:
            iops = float(p["iops"]) if p["iops"] != "inf" else math.inf
            elapsed_us = int(p["ios"]) / iops * 1e6 if iops not in (0.0, math.inf) else None
            rows.append({"label": f"P{p['p']}", "elapsed_us": elapsed_us, "ops": int(p["ios"]),
                         "warps": int(p["n_warps"]), "iterations_per_warp": int(p["epp"]) // 32})
        return rows
    if binary == "nvm-array-bench":
        e = row["elapsed"][-1]
        threads = int(row["options"]["threads"])
        return [{"label": "kernel", "elapsed_us": float(e["elapsed_us"]), "ops": int(e["ops"]),
                 "warps": threads // 32, "iterations_per_warp": 1}]
    raise ValueError(f"no per-kernel reference for {binary}")


def compare(run_dir: Path, references: dict, log_file: str) -> dict:
    mapping = json.loads((run_dir / "mapping.json").read_text(encoding="utf-8"))
    if "gpgpusim_config" in mapping:
        config_path = Path(mapping["gpgpusim_config"])
    else:  # runs recorded before the launcher echoed the config
        command = mapping["runner_command"]
        config_path = Path(command[command.index("--gpgpusim-config") + 1])
    facts = config_facts(config_path.read_text(encoding="utf-8"))
    stdout = find_stdout(run_dir).read_text(encoding="utf-8", errors="replace")
    kernels = per_kernel_cycles(stdout)
    summary = read_summary(run_dir)
    reference = reference_row(references, log_file)
    ref_iterations = reference_iterations(reference)
    sim_threads = int(mapping["mapping"]["threads"])
    sim_warps = sim_threads // 32
    ref_threads = int(reference["options"].get("threads") or reference["options"].get("t"))
    clock_hz = facts["core_clock_mhz"] * 1e6
    resident_warps = facts["sms"] * BAM_WARPS_PER_SM
    sim_waves = max(1.0, sim_warps / resident_warps)
    ref_waves = max(1.0, (ref_threads // 32) / (108 * BAM_WARPS_PER_SM))
    launches = []
    for index, kernel in enumerate(kernels):
        ref = ref_iterations[index] if index < len(ref_iterations) else None
        sim_us = kernel["gpu_sim_cycle"] / clock_hz * 1e6
        entry = {"launch": index, "kernel": kernel["name"], "sim_cycles": kernel["gpu_sim_cycle"], "sim_us": sim_us,
                 "sim_warps": sim_warps, "sim_warps_per_sm": sim_warps / facts["sms"], "sim_resident_waves": sim_waves}
        if ref is not None:
            iterations = ref["iterations_per_warp"]
            entry.update({"reference_label": ref["label"], "reference_us": ref["elapsed_us"],
                          "reference_warps": ref["warps"], "reference_resident_waves": ref_waves,
                          "work_ratio": ref["warps"] / sim_warps})
            if ref["elapsed_us"]:
                # Cycles one warp-iteration costs at the SM level (throughput view).
                hw_cycles = ref["elapsed_us"] * 1e-6 * 1.41e9
                entry["reference_cycles_at_1410mhz"] = hw_cycles
                entry["reference_cycles_per_warp_iteration_per_sm"] = hw_cycles / (ref["warps"] * iterations / 108)
                entry["sim_cycles_per_warp_iteration_per_sm"] = kernel["gpu_sim_cycle"] / (sim_warps * iterations / facts["sms"])
                entry["work_scaled_sim_us"] = sim_us * entry["work_ratio"] * (108 / facts["sms"])
                entry["work_scaled_ratio_sim_over_reference"] = entry["work_scaled_sim_us"] / ref["elapsed_us"]
                entry["per_sm_throughput_ratio_sim_over_reference"] = (
                    entry["sim_cycles_per_warp_iteration_per_sm"] / entry["reference_cycles_per_warp_iteration_per_sm"])
                entry["work_scaled_valid"] = sim_waves >= 1.0
        launches.append(entry)
    # SSD-bound floor (miss-dominated rows): reads / aggregate MIOPS + one latency.
    # The hardware's own floor ratio is the target for the reduced-shape run.
    ssd_floor = None
    device = mapping.get("device_profile")
    if device and summary.get("gids_total_storage_read_requests"):
        miops = float(device["per_ssd_miops"]) * int(mapping["mapping"]["n_ctrls"])
        latency_us = float(device["effective_latency_ns"]) / 1000.0
        sim_reads = int(summary["gids_total_storage_read_requests"])
        sim_total_us = sum(k["gpu_sim_cycle"] for k in kernels) / clock_hz * 1e6
        ssd_floor = {"sim_storage_reads": sim_reads, "aggregate_miops": miops, "latency_us": latency_us,
                     "sim_floor_us": sim_reads / miops + latency_us, "sim_total_us": sim_total_us,
                     "sim_over_floor": sim_total_us / (sim_reads / miops + latency_us)}
        stats = reference.get("page_cache_stats") or []
        ref_reads = sum(int(s["read_ios"]) for s in stats) if stats else None
        ref_total_us = sum(float(e["elapsed_us"]) for e in reference.get("elapsed", []) if e.get("elapsed_us"))
        if ref_reads and ref_total_us:
            ssd_floor.update({"reference_storage_reads": ref_reads, "reference_total_us": ref_total_us,
                              "reference_floor_us": ref_reads / miops + latency_us,
                              "reference_over_floor": ref_total_us / (ref_reads / miops + latency_us)})
            ssd_floor["floor_ratio_sim_over_reference"] = ssd_floor["sim_over_floor"] / ssd_floor["reference_over_floor"]
    return {"schema_version": 1, "evidence_class": EVIDENCE, "hardware_calibration": False,
            "ssd_floor": ssd_floor,
            "gpu_model_assumption": references.get("gpu_model_assumption"),
            "run_dir": str(run_dir), "reference_log": log_file, "reference_sha256": reference["sha256"],
            "profile": mapping.get("profile"), "device_profile": mapping.get("device_profile"),
            "gpgpusim_config": str(config_path), "sms": facts["sms"], "core_clock_mhz": facts["core_clock_mhz"],
            "sim_threads": sim_threads, "reference_threads": ref_threads,
            "summary": {k: summary.get(k) for k in ("status", "tot_sim_cycles", "gids_total_accesses", "gids_total_hits",
                                                      "gids_total_misses", "gids_total_storage_read_requests")},
            "launches": launches,
            "caveats": ["reference machine GPU model assumed A100 @ 1410 MHz; only PCI ids are logged",
                        "work_scaled_* is meaningful only when sim_resident_waves >= 1 (GPU filled as on hardware)",
                        "per-SM warp-iteration cycles compare throughput at the run's own occupancy; the reference "
                        "value averages ~4.7 resident waves on 108 SMs"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--reference-log", required=True, help="artifact log file name, e.g. nvm_cache_bench.log")
    parser.add_argument("--references", type=Path, default=DEFAULT_REFERENCES)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    references = json.loads(args.references.read_text(encoding="utf-8"))
    result = compare(args.run_dir, references, args.reference_log)
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
