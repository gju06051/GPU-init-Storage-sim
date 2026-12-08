#!/usr/bin/env python3
"""Generate a Samsung PM1763 SCADA-style GIDS reproduction matrix.

The generated CSV separates paper anchor values from simulator target knobs.
It does not run AccelSim by itself; use --emit-runner-commands to include
command lines for the current GIDS runner.
"""

from __future__ import annotations

import argparse
import csv
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path


DEFAULT_QPS_SWEEP = (1, 2, 4, 8, 16)
DEFAULT_SCALE_SSDS = (1, 2, 4, 8, 14)
BLOCK_BYTES = 512
QUEUE_SIZE = 1024
REQUEST_THREADS = 512


def gib_s_from_miops(miops: float, block_bytes: int = BLOCK_BYTES) -> float:
    return miops * 1_000_000.0 * block_bytes / float(1 << 30)


@dataclass(frozen=True)
class Scenario:
    experiment: str
    scenario: str
    gpu_group: str
    ssd_count: int
    qpair_size: int
    queue_size: int
    block_bytes: int
    request_threads: int
    paper_miops: float | None
    sim_target_miops: float
    source: str
    notes: str

    def row(self, runner_command: str = "") -> dict[str, str]:
        paper_miops = "" if self.paper_miops is None else f"{self.paper_miops:.6f}"
        return {
            "experiment": self.experiment,
            "scenario": self.scenario,
            "gpu_group": self.gpu_group,
            "ssd_count": str(self.ssd_count),
            "qpair_size": str(self.qpair_size),
            "queue_size": str(self.queue_size),
            "block_bytes": str(self.block_bytes),
            "request_threads": str(self.request_threads),
            "paper_miops": paper_miops,
            "sim_target_miops": f"{self.sim_target_miops:.6f}",
            "sim_target_gib_s_512b": f"{gib_s_from_miops(self.sim_target_miops, self.block_bytes):.6f}",
            "source": self.source,
            "notes": self.notes,
            "runner_command": runner_command,
        }


def build_scenarios(args: argparse.Namespace) -> list[Scenario]:
    per_ssd = args.pm1763_single_miops
    scenarios: list[Scenario] = [
        Scenario(
            "single_ssd_anchor",
            "pm1753_previous_gen_baseline",
            "single-gpu",
            1,
            4,
            QUEUE_SIZE,
            BLOCK_BYTES,
            REQUEST_THREADS,
            args.pm1753_single_miops,
            args.pm1753_single_miops,
            "paper text: previous-generation PM1753 single-SSD baseline",
            "PCIe Gen5 anchor; QPS 4 is the text-stated peak condition for Gen5.",
        ),
        Scenario(
            "single_ssd_anchor",
            "pm1763_single_ssd_peak",
            "single-gpu",
            1,
            8,
            QUEUE_SIZE,
            BLOCK_BYTES,
            REQUEST_THREADS,
            per_ssd,
            per_ssd,
            "paper text: PM1763 single SSD reached about 6.92 MIOPS",
            "PCIe Gen6 single-SSD anchor.",
        ),
    ]

    for qps in args.qps_sweep:
        scenarios.append(
            Scenario(
                "qpair_sweep",
                f"pm1763_qps_{qps}",
                "single-gpu",
                1,
                qps,
                QUEUE_SIZE,
                BLOCK_BYTES,
                REQUEST_THREADS,
                per_ssd if qps == 8 else None,
                per_ssd,
                "paper Figure 4 procedure; QPS 8 anchor is text-stated",
                "Keep device target fixed and measure achieved simulator throughput versus QPS.",
            )
        )

    for ssds in args.scale_ssds:
        target = min(per_ssd * ssds, args.per_gpu_cap_miops)
        paper = args.per_gpu_cap_miops if ssds == 14 else None
        scenarios.append(
            Scenario(
                "ssd_count_scaling",
                f"pm1763_{ssds}_ssd_per_gpu",
                "single-gpu",
                ssds,
                8,
                QUEUE_SIZE,
                BLOCK_BYTES,
                REQUEST_THREADS,
                paper,
                target,
                "paper Figure 5 procedure plus 14-SSD per-GPU text anchor",
                "Use one modeled service unit per SSD and cap at the per-GPU anchor.",
            )
        )

    table2 = [
        ("0000:07:00.0", 96.01),
        ("0000:44:00.0", 94.07),
        ("0000:0A:00.0", 91.26),
    ]
    for gpu, miops in table2:
        scenarios.append(
            Scenario(
                "three_gpu_table2",
                f"pm1763_14ssd_{gpu}",
                gpu,
                14,
                8,
                QUEUE_SIZE,
                BLOCK_BYTES,
                REQUEST_THREADS,
                miops,
                miops,
                "paper Table 2",
                "Run as independent single-GPU groups, then aggregate.",
            )
        )
    scenarios.append(
        Scenario(
            "three_gpu_table2",
            "pm1763_42ssd_total",
            "aggregate",
            42,
            8,
            QUEUE_SIZE,
            BLOCK_BYTES,
            REQUEST_THREADS,
            281.35,
            sum(miops for _, miops in table2),
            "paper Table 2",
            "Postprocess-only aggregate row; current AccelSim GIDS does not run multi-GPU.",
        )
    )
    return scenarios


def runner_command(scenario: Scenario, args: argparse.Namespace) -> str:
    out_dir = (
        f"results/samsung_pm1763_scada/"
        f"{scenario.experiment}_{scenario.scenario}"
    )
    cmd = [
        "python3",
        "gids/scripts/run_fixed_backend_matrix.py",
        "--backend",
        "gids",
        "--gids-base-backend",
        "native",
        "--manifest",
        args.manifest,
        "--benchmarks",
        args.benchmark,
        "--latencies",
        "0",
        "--queue-limits",
        str(scenario.queue_size),
        "--config-variant",
        args.config_variant,
        "--a100-l2-8mb",
        "--max-cycle",
        str(args.max_cycle),
        "--completion-driven-gids-drain",
        "on",
        "--gids-completion-drain-max-extra-cycle",
        str(args.drain_extra_cycle),
        "--timeout",
        str(args.timeout),
        "--jobs",
        "1",
        "--summary-check-mode",
        "bounded",
        "--summary-check-fail-on",
        "never",
        "--core-granularity-profile",
        "off",
        "--gids-storage-window-file",
        "auto",
        "--gids-storage-window-fallback",
        args.storage_window_fallback,
        "--gids-page-size",
        str(scenario.block_bytes),
        "--gids-cache-capacity",
        str(args.cache_capacity),
        "--gids-num-queues",
        str(scenario.qpair_size),
        "--gids-sq-depth",
        str(scenario.queue_size),
        "--gids-cq-depth",
        str(scenario.queue_size),
        "--gids-cid-count",
        str(scenario.queue_size),
        "--gids-cache-metadata-bytes",
        "64",
        "--gids-cache-replacement",
        "clock",
        "--gids-dram-cache-path",
        "native",
        "--gids-dram-cache-native-req-bytes",
        str(scenario.block_bytes),
        "--gids-dram-cache-queue-depth",
        str(args.dram_cache_queue_depth),
        "--gids-control-path",
        "native",
        "--gids-control-native-req-bytes",
        "32",
        "--gids-target-miops",
        f"{scenario.sim_target_miops:.6f}",
        "--gids-target-partitions",
        str(args.target_partitions),
        "--gids-target-unit-bytes",
        str(scenario.block_bytes),
        "--gids-sched-instances",
        str(max(1, min(args.max_sched_instances, scenario.ssd_count))),
        "--gids-swarmio-io-unit-bytes",
        str(scenario.block_bytes),
        "--gids-swarmio-service-units",
        str(max(1, scenario.ssd_count)),
        "--gids-swarmio-workers-per-service-unit",
        "1",
        "--gids-swarmio-dsa-peak-miops",
        f"{args.pm1763_single_miops:.6f}",
        "--gids-swarmio-service-units-per-dsa",
        "1",
        "--gids-swarmio-sustained-efficiency",
        "1.0",
        "--gids-sq-doorbell-cycles",
        "2",
        "--gids-cq-poll-cycles",
        "3",
        "--extra-env",
        f"GIDS_SCADA_MODE={args.access_mode}",
        "--extra-env",
        f"GIDS_SCADA_THREADS={scenario.request_threads}",
        "--extra-env",
        f"GIDS_SCADA_READS_PER_THREAD={args.reads_per_thread}",
        "--extra-env",
        f"GIDS_SCADA_ACTIVE_SSDS={scenario.ssd_count}",
        "--extra-env",
        f"GIDS_SCADA_QUEUE_PAIRS={scenario.qpair_size}",
        "--extra-env",
        f"GIDS_SCADA_RECORD_BYTES={scenario.block_bytes}",
        "--extra-env",
        f"GIDS_SCADA_LOCALITY_PAGES={args.locality_pages}",
        "--out-dir",
        out_dir,
    ]
    if args.disable_l2:
        cmd.extend(["--l2-cache-config", "none"])
    if args.config_variant != "a100_1stack":
        cmd = [item for item in cmd if item != "--a100-l2-8mb"]
    return " ".join(shlex.quote(item) for item in cmd)


def parse_csv_ints(value: str) -> tuple[int, ...]:
    parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not parsed:
        raise argparse.ArgumentTypeError("list must not be empty")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate Samsung PM1763 SCADA reproduction matrix for GPU-init-Storage-sim."
    )
    parser.add_argument("--output", default="-", help="CSV output path, or '-' for stdout.")
    parser.add_argument("--emit-runner-commands", action="store_true")
    parser.add_argument("--pm1763-single-miops", type=float, default=6.92)
    parser.add_argument("--pm1753-single-miops", type=float, default=3.72)
    parser.add_argument("--per-gpu-cap-miops", type=float, default=96.01)
    parser.add_argument("--qps-sweep", type=parse_csv_ints, default=DEFAULT_QPS_SWEEP)
    parser.add_argument("--scale-ssds", type=parse_csv_ints, default=DEFAULT_SCALE_SSDS)
    parser.add_argument(
        "--manifest",
        default="gpu_benchmark/benchmarks/prepare/gids_scada_manifest.tsv",
        help="Runner manifest to use in emitted commands.",
    )
    parser.add_argument(
        "--benchmark",
        default="gids_scada_random_read_env",
        help="Benchmark to use in emitted commands.",
    )
    parser.add_argument("--config-variant", default="a100_1stack")
    parser.add_argument("--max-cycle", type=int, default=3_000_000)
    parser.add_argument("--drain-extra-cycle", type=int, default=1000000)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--cache-capacity", type=int, default=2 * 1024 * 1024)
    parser.add_argument(
        "--target-partitions",
        type=int,
        default=4,
        help=(
            "Number of active AccelSim memory partitions sharing the paper "
            "storage target. A100 1-stack SCADA proxy rows currently exercise "
            "four partitions with the default L2 path; use eight for L2-off "
            "diagnostic rows that expose all memory partitions."
        ),
    )
    parser.add_argument("--reads-per-thread", type=int, default=8)
    parser.add_argument(
        "--access-mode",
        choices=("read", "write", "mixed"),
        default="read",
        help=(
            "Access mode passed to gids_scada_random_read_proxy. Use write to "
            "exercise BaM-style dirty cache eviction/writeback pressure."
        ),
    )
    parser.add_argument("--locality-pages", type=int, default=8192)
    parser.add_argument("--dram-cache-queue-depth", type=int, default=1024)
    parser.add_argument("--max-sched-instances", type=int, default=14)
    parser.add_argument(
        "--disable-l2",
        action="store_true",
        help="Append --l2-cache-config none to emitted runner commands.",
    )
    parser.add_argument(
        "--storage-window-fallback",
        choices=("none", "legacy"),
        default="none",
        help=(
            "Use none for the SCADA proxy, which registers a GIDS allocation. "
            "legacy is only for older cudaMalloc fallback smoke rows."
        ),
    )
    args = parser.parse_args()

    scenarios = build_scenarios(args)
    fieldnames = list(scenarios[0].row().keys())
    fieldnames.insert(fieldnames.index("runner_command"), "access_mode")
    rows = []
    for scenario in scenarios:
        command = runner_command(scenario, args) if args.emit_runner_commands else ""
        row = scenario.row(command)
        row["access_mode"] = args.access_mode
        rows.append(row)

    if args.output == "-":
        writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    else:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
