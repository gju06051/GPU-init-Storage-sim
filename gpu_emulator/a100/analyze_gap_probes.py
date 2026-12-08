#!/usr/bin/env python3
"""Export gap3 probe evidence, including incomplete runs, without CUDA event times in simulations.

  python3 a100/analyze_gap_probes.py --previous results/gap3_20261013 \
      --run results/gap3_20261014 --out docs/data/a100_20261009/gap3_20261014/summary.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics

from analyze_atomic import KERNEL_RE, sim as atomic_sim

INST_RE = re.compile(r"INST_LAT op=(\S+) lat_cyc=([\d.]+) tp_wops_per_cyc=([\d.]+)")
TREE = Path(__file__).resolve().parents[2]
CANONICAL = TREE / "AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config"


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def instructions(path):
    text = path.read_text(errors="replace") if path.exists() else ""
    return {op: {"latency_cycles": float(lat), "warp_ops_per_cycle_per_sm": float(tp)}
            for op, lat, tp in INST_RE.findall(text)}


def side_b():
    spec = re.search(r"^-gpgpu_l2_far_sms (.+)$", CANONICAL.read_text(), re.M).group(1)
    sms = set()
    for item in spec.split(","):
        ends = list(map(int, item.split("-")))
        sms.update(range(ends[0], ends[-1] + 1))
    return sms


def hit(row, simulator=False, log=None):
    result, config = row["result"], row["config"]
    iters = config["probe_iters"]
    factor = 4 if simulator else 1  # GPGPU-Sim's %clock64 = 4 * core cycles
    out = {"label": row.get("label", ""), "warps": config["probe_warps"], "iters": iters,
           "warp_mean_cycles_per_step": result["probe_bam_cycles_per_step"] / factor,
           "bad_words": result["bam_bad_words"], "preload": config["preload"],
           "emulator_during_measure": result["emulator_during_measure"]}
    if simulator:
        kernels = [(name, int(cycles)) for name, _, cycles in KERNEL_RE.findall(log.read_text(errors="replace"))
                   if "probe_kernelILb1E" in name]
        out["kernel_cycles_per_step"] = kernels[-1][1] / iters if kernels else None
    else:
        # Last pass, matching the per-warp array (not the median of other passes).
        out["kernel_cycles_per_step"] = result["bam_ms"][-1] * 1e6 * result["sm_cycles_per_ns"] / iters
    for key in ("p10", "p50", "p90", "max"):
        value = result.get("probe_warp_cycles_per_step_" + key)
        if value is not None:
            out["warp_" + key + "_cycles_per_step"] = value / factor
    if "probe_warp_sm" in result:
        far = side_b()
        groups = {"A": [], "B": []}
        for sm, cycles in zip(result["probe_warp_sm"], result["probe_warp_cycles_per_step"]):
            groups["B" if sm in far else "A"].append(cycles / factor)
        out["l2_side"] = {side: {"warps": len(values), "mean_cycles_per_step": statistics.mean(values),
                                  "min_cycles_per_step": min(values), "max_cycles_per_step": max(values)}
                          for side, values in groups.items() if values}
    return out


def build_summary(previous, run):
    hw_atomic = {(r["target"], r["op"], r["lanes_per_warp"], r["warps"]):
                 r["ops_per_ns"] / r["sm_cycles_per_ns"]
                 for r in records(previous / "a100/atomic.jsonl")}
    result = {"schema": 1, "full_validation": "not run, per user instruction on 2026-10-14",
              "canonical_config_changed": False, "atomic": {}, "hit": {}, "instructions": {}}
    partition_path = run / "atomic_partition.json"
    atomic_partition = json.loads(partition_path.read_text()) if partition_path.exists() else {}
    result["atomic_partition"] = atomic_partition
    for label, directory in [("m13", previous / "sim_m13"),
                              ("load1", run / "cal_load/c1"), ("load1.5", run / "cal_load/c1.5")]:
        values = atomic_sim(str(directory))
        if label != "m13" and atomic_partition.get("controls_verified"):
            # Prefer the serial observations wherever both runs completed.
            split = atomic_sim(str(run / "cal_load_parts" / directory.name))
            split.update(values)
            values = split
        result["atomic"][label] = [{"target": k[0], "op": k[1], "lanes": k[2], "warps": k[3],
                                    "sim_ops_per_cycle": value, "a100_ops_per_cycle": hw_atomic.get(k),
                                    "ratio": value / hw_atomic[k] if k in hw_atomic else None}
                                   for k, value in sorted(values.items())]
    expected_atomic = {(target, op, lanes, 1024) for target in ("pages64", "lines32") for lanes in (1, 32)
                       for op in ("red", "red_ld", "red_ldsec", "red_ldline", "red_ldfar", "add_ldsec",
                                  "cas", "cas_chain", "pair_acqrel", "pair_relaxed")}
    result["atomic_missing"] = {
        label: sorted(expected_atomic - {(r["target"], r["op"], r["lanes"], r["warps"])
                                         for r in result["atomic"][label]})
        for label in ("load1", "load1.5")}
    result["calibration_complete"] = not any(result["atomic_missing"].values())
    for label, directory in [("a100_round1", previous / "a100"), ("a100_round2", run / "a100"),
                              ("a100_remaining", run / "a100_remaining")]:
        for name in ("hit_nostats", "hit_default", "hit_relrel", "hit_relboth", "emu_running", "emu_stopped",
                     "ladder_nostats"):
            result["hit"][f"{label}/{name}"] = [hit(row) for row in records(directory / f"{name}.jsonl")]
    for label, directory in [("m13", previous / "sim_m13"), ("m19_load1", run / "hit_m19/load1"),
                              ("m19_load1.5", run / "hit_m19/load1.5"), ("m20_load1", run / "hit_m20"),
                              ("m20_current_probe", run / "hit_m20_current_probe")]:
        rows = []
        for path in sorted(directory.glob("hit_*/cache_bench.jsonl")):
            for row in records(path):
                value = hit(row, True, path.parent / "stdout.log")
                value["label"] = path.parent.name.removeprefix("hit_")
                rows.append(value)
        result["hit"][label] = rows
    result["hit_sweep_complete"] = all(len(result["hit"][label]) == 6 for label in ("m19_load1", "m19_load1.5"))
    hw_inst = instructions(previous / "a100/inst_lat.out")
    for label, path in [("m13", previous / "sim_m13/inst_lat/stdout.log"),
                         ("m20", run / "inst_m20/stdout.log")]:
        values = instructions(path)
        if label == "m20":
            for part in sorted((run / "inst_m20_parts").glob("*/stdout.log")):
                values.update(instructions(part))
        result["instructions"][label] = [{"op": op, "a100": hw_inst.get(op), "sim": row,
                                           "latency_ratio": row["latency_cycles"] / hw_inst[op]["latency_cycles"],
                                           "throughput_ratio": row["warp_ops_per_cycle_per_sm"] /
                                                               hw_inst[op]["warp_ops_per_cycle_per_sm"]}
                                          for op, row in values.items() if op in hw_inst]
        result["instructions"][label + "_missing"] = sorted(hw_inst.keys() - values.keys())
    result["run_logs"] = {str(path.relative_to(run)): path.read_text()
                           for path in sorted(run.glob("**/runs.log"))}
    result["a100_campaign_log"] = (run / "a100/campaign.log").read_text()
    remaining = run / "a100_remaining"
    if (remaining / "campaign.log").exists():
        result["a100_remaining_campaign_log"] = (remaining / "campaign.log").read_text()
        result["a100_remaining_exit_code"] = ((remaining / "exit_code").read_text().strip()
                                                if (remaining / "exit_code").exists() else None)
    framework = run / "a100_fw_source"
    if (framework / "campaign.log").exists():
        result["a100_framework_campaign"] = {
            "log": (framework / "campaign.log").read_text(),
            "exit_code": (framework / "exit_code").read_text().strip()
                         if (framework / "exit_code").exists() else None,
            "selection": "SourceCounters; first matching invocation in direct pass 1; application replay",
            "profiles": records(framework / "ncu_fw/profile.jsonl")}
    if (run / "a100_hitprobe/summary.json").exists():
        result["a100_hitprobe"] = json.loads((run / "a100_hitprobe/summary.json").read_text())
    partition = run / "inst_partition.json"
    if partition.exists():
        result["instruction_partition"] = json.loads(partition.read_text())
    result["framework_smoke"] = []
    for path in sorted((TREE / "benchmarks/results").glob("*/gids/*_gap3_smoke_20261014/result.json")):
        record = json.loads(path.read_text())
        for row in record["rows"]:
            result["framework_smoke"].append({key: row.get(key) for key in
                                              ("case", "variant", "mode", "status", "pass_cycles",
                                               "simulator_errors", "verification")})
    result["framework_previous"] = []
    selected = {"12_cudf_sort": "sort_gather", "21_cuspatial_pip_join": "pip_join",
                "29_cuml_onehot_tfidf": "tfidf", "19_cuml_pca_scaler": "scaler"}
    for case, variant in selected.items():
        path = TREE / "benchmarks/results" / case / "gids/20261011T171111Z_m13d_20261012/result.json"
        if not path.exists():
            continue
        for row in json.loads(path.read_text())["rows"]:
            if row.get("variant") == variant and row.get("mode") == "direct":
                result["framework_previous"].append({"source": str(path.relative_to(TREE)),
                    **{key: row.get(key) for key in ("case", "variant", "mode", "status", "pass_cycles")}})
    result["provenance"] = []
    paths = [CANONICAL, Path(__file__).parent / "metrics/ptx_op_costs_a100_20261013.txt",
             TREE / "AccelSim2-GIDS/gpu-simulator/build/m19/gpgpu-sim/libcudart.so",
             TREE / "AccelSim2-GIDS/gpu-simulator/build/m20_gap3/gpgpu-sim/libcudart.so",
             TREE / "gpu_emulator/build/sim/simprobe/atomic_probe",
             TREE / "gpu_emulator/build/sim_nostats/simcb/cache_bench",
             TREE / "gpu_emulator/build/gap3_m20_sim/simcb/cache_bench",
             TREE / "AccelSim2-GIDS/gids/ubench/memory_order/inst_lat_sim"]
    paths += (list((previous / "a100").glob("*.jsonl")) + list((run / "a100").glob("*.jsonl")) +
              list(remaining.glob("*.jsonl")))
    for path in paths:
        if path.exists():
            result["provenance"].append({"path": str(path.relative_to(TREE)), "bytes": path.stat().st_size,
                                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return result


def plot_warps(run, destination):
    """A scientific figure of the raw per-warp observations, without fitting a model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 10})
    rows = {row["label"]: row for row in records(run / "a100/hit_nostats.jsonl")}
    far = side_b()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), sharey=True, constrained_layout=True)
    for axis, label, title in zip(axes, ("indep_p32_w352", "chase_p32_w352"),
                                 ("Independent page steps", "Dependent page steps")):
        row = rows[label]["result"]
        for side, color in (("A", "#ae5a14"), ("B", "#147d92")):
            points = [(sm, v / 1000) for sm, v in zip(row["probe_warp_sm"], row["probe_warp_cycles_per_step"])
                      if (sm in far) == (side == "B")]
            axis.scatter([p[0] for p in points], [p[1] for p in points], s=15, alpha=0.7,
                         color=color, label=f"L2 side {side}", linewidths=0)
        axis.set(title=title, xlabel="SM ID", xlim=(-2, 109), ylim=(0, 30))
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("Warp span / step (thousand SM cycles)")
    fig.suptitle("A100 BaM hit path: 352 warps, 32 pages/warp, counters off, emulator absent\n"
                 "Final measured pass, 64 steps — 2026-10-14", fontsize=11)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination)
    plt.close(fig)
    if destination.suffix.lower() == ".svg":
        destination.write_text("\n".join(line.rstrip() for line in destination.read_text().splitlines()) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    result = build_summary(args.previous.resolve(), args.run.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if args.figure:
        plot_warps(args.run, args.figure)
    print(args.out)
    print("atomic:", {k: len(v) for k, v in result["atomic"].items()})
    print("hit:", {k: len(v) for k, v in result["hit"].items()})
    print("instructions missing:", result["instructions"]["m20_missing"])


if __name__ == "__main__":
    main()
