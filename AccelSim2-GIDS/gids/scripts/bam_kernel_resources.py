#!/usr/bin/env python3
"""GIDS_BAM_EXTRA_REGS_PER_THREAD / GIDS_BAM_EXTRA_SHMEM_PER_CTA (M3-3):
measure the register / shared-memory overhead of BaM's device software and
read the simulator's per-kernel occupancy evidence.

Why a measurement recipe and not a build: the shim-built `bam_<bench>`
binaries under gpu_benchmark/benchmarks/prepare/bin/ are compiled against
gids/include/bam_compat, whose device-side page cache is a thin proxy over the
gidsSimStorage* ABI, so their ptxas register counts (the `regs=` the simulator
uses for occupancy) omit the real `page_cache_d_t` / `array_d_t` /
`nvm_parallel_queue` code that BaM inlines into every kernel.  The real
footprint needs a host with BaM's libnvm headers; it cannot be produced here.

Recipe
------
1. On a host with the BaM artifact and libnvm headers (third_party/bam/README.md,
   `cmake .. && make benchmarks`), build the benchmark binary the real way
   (`bin/nvm-<bench>-bench`, or a `bam_<bench>` compiled with
   `-I third_party/bam/include` instead of `-I gids/include/bam_compat`) for the
   same `-arch` as the shim binary (sm_90 here; check `cuobjdump -lelf`).
2. Dump both binaries' resource usage:
       cuobjdump --dump-resource-usage <real binary> > real_<bench>.txt
       cuobjdump --dump-resource-usage bin/bam_<bench> > shim_<bench>.txt
   (this script runs the second one itself when given the shim binary).
3. Feed both to this script; it pairs kernels by mangled name (or, when the
   real build renames templates, by `--match demangled-substring`), reports
   REG / SHARED per kernel and their deltas, and recommends the knob values:
       GIDS_BAM_EXTRA_REGS_PER_THREAD = max over paired page-cache kernels of
                                        (real REG - shim REG), floored at 0
       GIDS_BAM_EXTRA_SHMEM_PER_CTA   = max over paired kernels of
                                        (real SHARED - shim SHARED), floored at 0
   The max is the conservative process-wide choice: the knob applies to
   every kernel launched in the process (the simulator has no per-kernel
   override), so the kernel with the largest overhead sets it.  Use
   `--kernel <substring>` to restrict the pairing to the kernels a run
   launches (e.g. `random_warp_pc` for pattern impl_type 7).
   Mind `__launch_bounds__`: BaM's pattern / cache / vectoradd kernels carry
   `(64, 32)` and bfs / sssp `(128, 16)`, which cap ptxas at 65536 / (64 x 32)
   = 32 registers per thread on both builds, so the real build's extra state
   beyond the cap shows up as LOCAL / STACK bytes (spills), not as REG.  The
   script reports the LOCAL and STACK deltas next to REG; the knob models the
   register-count occupancy effect only, spill traffic is not modelled
   (`spill_kernels` in the recommendation names the kernels where the real
   build spills more than the shim build).
4. Pass the values through the launcher:
       run_bam_benchmark.py <bench> --profile bam_gpu_side \\
           --gids-env GIDS_BAM_EXTRA_REGS_PER_THREAD=<n> \\
           --gids-env GIDS_BAM_EXTRA_SHMEM_PER_CTA=<bytes> -- <BaM args>
   and check the `GIDS kernel resources uid=...` lines in the run's stdout
   (`--simulator-stdout` below parses them): `effective_regs` = regs + n,
   `effective_smem` = the CTA's own shared bytes + bytes (ptxas `smem`, the
   launch's `dynamic_smem` and the driver's `reserved_smem`, the last two
   printed only when non-zero, rounded up to the allocation unit),
   `max_cta_per_sm` the co-resident CTA limit the launch ran with.

cuobjdump text format parsed (`cuobjdump --dump-resource-usage`):

    Fatbin elf code:
    ================
    arch = sm_90
    ...
    Resource usage:
     Common:
      GLOBAL:65
     Function _Z21kernel_random_warp_pcImEvP9array_d_tIT_EPS1_mmPyPmmmm:
      REG:28 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:600 TEXTURE:0 SURFACE:0 SAMPLER:0

Several `Fatbin elf code` sections may appear (one per embedded arch / object);
kernels are keyed by (arch, mangled name) and `--arch` selects one arch
(default: the only arch present, else an error).

Usage
-----
    bam_kernel_resources.py --real-cuobjdump real_pattern.txt \\
        --shim-binary gpu_benchmark/benchmarks/prepare/bin/bam_pattern \\
        [--shim-cuobjdump shim_pattern.txt] [--kernel random_warp_pc] \\
        [--arch sm_90] [--cuobjdump /usr/local/cuda-12.3/bin/cuobjdump] \\
        [--out delta.json]
    bam_kernel_resources.py --simulator-stdout raw/**/stdout.log [--out ...]
    bam_kernel_resources.py --compare OFF_RUN_DIR ON_RUN_DIR [--out compare.json]

The third form compares two launcher runs (`--gids-env` off / on) on the
simulator's `GIDS BaM kernel resources` / `GIDS kernel resources uid=` lines
and `tot_sim_cycles`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ENV_REGS = "GIDS_BAM_EXTRA_REGS_PER_THREAD"
ENV_SHMEM = "GIDS_BAM_EXTRA_SHMEM_PER_CTA"
ENV_DEFAULTS = {ENV_REGS: 0, ENV_SHMEM: 0}

# Field order of the two simulator evidence lines.
TOTALS_FIELDS = ("extra_regs_per_thread", "extra_shmem_per_cta", "launches", "extra_limited_launches",
                 "occupancy_reduced_launches", "max_cta_per_sm_min", "effective_regs_per_thread_max",
                 "effective_smem_per_cta_max")
LAUNCH_FIELDS = ("uid", "threads_per_cta", "num_blocks", "regs", "effective_regs", "regs_per_cta", "smem",
                 "effective_smem", "limit_threads", "limit_shmem", "limit_regs", "limit_cta", "max_cta_resource",
                 "max_cta_per_sm", "baseline_max_cta_resource", "baseline_max_cta_per_sm", "limited_by", "name")
# Printed only for a launch that has them (0 when absent).
OPTIONAL_LAUNCH_FIELDS = ("dynamic_smem", "reserved_smem")
LIMITED_BY_VALUES = frozenset({"threads", "shmem", "regs", "cta_limit", "grid"})
# The largest unit a CTA's shared memory is rounded up to (cuda_occupancy.h: 256 B before sm_80, 128 B since).
SMEM_ALLOCATION_UNIT_MAX = 256

ARCH_RE = re.compile(r"^arch = (?P<arch>sm_\d+[a-z]?)\s*$", re.M)
FUNCTION_RE = re.compile(r"^ Function (?P<name>\S+):\s*\n(?P<body>(?:  .*\n?)+)", re.M)
RESOURCE_RE = re.compile(r"(?P<key>[A-Z]+(?:\[\d+\])?):(?P<value>\d+)")
KERNEL_LINE_RE = re.compile(r"^GIDS kernel resources (?P<body>uid=.*?)\s*$", re.M)
TOTALS_LINE_RE = re.compile(r"^GIDS BaM kernel resources: (?P<body>.*?)\s*$", re.M)
PARTITION_LINE_RE = re.compile(r"^GIDS BaM kernel resources partition (?P<partition>\d+): (?P<body>.*?)\s*$", re.M)
PTX_KERNEL_RE = re.compile(r"^GPGPU-Sim PTX: Kernel '(?P<name>[^']+)' : regs=(?P<regs>-?\d+), lmem=-?\d+, "
                           r"smem=(?P<smem>-?\d+), cmem=-?\d+\s*$", re.M)


# ---------------------------------------------------------------- cuobjdump


def parse_cuobjdump_resource_usage(text: str) -> dict[str, dict[str, dict[str, int]]]:
    """{arch: {mangled kernel name: {REG: n, SHARED: n, ...}}} from
    `cuobjdump --dump-resource-usage` text.  A kernel listed twice for one
    arch (two objects) must agree, else ValueError; a section without an
    `arch =` header is an error."""
    kernels: dict[str, dict[str, dict[str, int]]] = {}
    sections = re.split(r"^Fatbin (?P<kind>elf|ptx) code:\s*$", text, flags=re.M)
    # re.split with one group yields [head, kind, body, kind, body, ...]
    for kind, body in zip(sections[1::2], sections[2::2]):
        if kind != "elf":
            continue
        arch_match = ARCH_RE.search(body)
        if not arch_match:
            raise ValueError("Fatbin elf section without an `arch =` line")
        arch = arch_match.group("arch")
        for function in FUNCTION_RE.finditer(body):
            resources: dict[str, int] = {}
            for token in RESOURCE_RE.finditer(function.group("body")):
                key = token.group("key")
                if key in resources:
                    raise ValueError(f"duplicate resource {key} for {function.group('name')}")
                resources[key] = int(token.group("value"))
            if "REG" not in resources or "SHARED" not in resources:
                raise ValueError(f"kernel {function.group('name')} lacks REG/SHARED: {resources}")
            previous = kernels.setdefault(arch, {}).get(function.group("name"))
            if previous is not None and previous != resources:
                raise ValueError(f"kernel {function.group('name')} listed twice for {arch} with different usage")
            kernels[arch][function.group("name")] = resources
    return kernels


def run_cuobjdump(binary: Path, cuobjdump: str | None = None) -> str:
    tool = cuobjdump or shutil.which("cuobjdump")
    if tool is None:
        cuda = os.environ.get("CUDA_INSTALL_PATH")
        if cuda and (Path(cuda) / "bin" / "cuobjdump").exists():
            tool = str(Path(cuda) / "bin" / "cuobjdump")
    if tool is None:
        raise FileNotFoundError("cuobjdump not found: pass --cuobjdump or set CUDA_INSTALL_PATH")
    return subprocess.run([tool, "--dump-resource-usage", str(binary)], check=True, capture_output=True,
                          text=True).stdout


def select_arch(kernels: dict[str, dict[str, dict[str, int]]], arch: str | None) -> str:
    if arch is not None:
        if arch not in kernels:
            raise ValueError(f"arch {arch} not in dump (present: {sorted(kernels)})")
        return arch
    if len(kernels) != 1:
        raise ValueError(f"dump carries {len(kernels)} archs {sorted(kernels)}; pass --arch")
    return next(iter(kernels))


def demangle(names: list[str], tool: str = "c++filt") -> dict[str, str]:
    """Best-effort demangling through c++filt; a missing tool maps every name to itself."""
    if not names or shutil.which(tool) is None:
        return {name: name for name in names}
    result = subprocess.run([tool], input="\n".join(names) + "\n", capture_output=True, text=True)
    lines = result.stdout.splitlines()
    if result.returncode != 0 or len(lines) != len(names):
        return {name: name for name in names}
    return dict(zip(names, lines))


def pair_kernels(real: dict[str, dict[str, int]], shim: dict[str, dict[str, int]],
                 kernel_filter: str | None = None, match: str | None = None) -> list[dict]:
    """Pair real-BaM and shim kernels by mangled name, else by a demangled
    substring (`match`), and compute per-kernel REG / SHARED deltas."""
    demangled = demangle(sorted(set(real) | set(shim)))
    rows: list[dict] = []
    matched_shim: set[str] = set()
    for name in sorted(real):
        if kernel_filter and kernel_filter not in name and kernel_filter not in demangled[name]:
            continue
        partner = name if name in shim else None
        if partner is None and match:
            candidates = [other for other in shim if match in demangled[other] and other not in matched_shim
                          and demangled[other].split("(")[0] == demangled[name].split("(")[0]]
            partner = candidates[0] if len(candidates) == 1 else None
        row = {"kernel": name, "demangled": demangled[name], "real_regs": real[name]["REG"],
               "real_shared": real[name]["SHARED"], "real_local": real[name].get("LOCAL", 0),
               "real_stack": real[name].get("STACK", 0), "shim_kernel": partner}
        if partner is not None:
            matched_shim.add(partner)
            row.update(shim_regs=shim[partner]["REG"], shim_shared=shim[partner]["SHARED"],
                       shim_local=shim[partner].get("LOCAL", 0), shim_stack=shim[partner].get("STACK", 0),
                       regs_delta=real[name]["REG"] - shim[partner]["REG"],
                       shared_delta=real[name]["SHARED"] - shim[partner]["SHARED"],
                       local_delta=real[name].get("LOCAL", 0) - shim[partner].get("LOCAL", 0),
                       stack_delta=real[name].get("STACK", 0) - shim[partner].get("STACK", 0))
        else:
            row.update(shim_regs=None, shim_shared=None, shim_local=None, shim_stack=None, regs_delta=None,
                       shared_delta=None, local_delta=None, stack_delta=None)
        rows.append(row)
    return rows


def recommend(rows: list[dict]) -> dict:
    paired = [row for row in rows if row["regs_delta"] is not None]
    regs = max((row["regs_delta"] for row in paired), default=0)
    shared = max((row["shared_delta"] for row in paired), default=0)
    return {
        ENV_REGS: max(0, regs),
        ENV_SHMEM: max(0, shared),
        "paired_kernels": len(paired),
        "unpaired_kernels": [row["kernel"] for row in rows if row["regs_delta"] is None],
        "regs_delta_min": min((row["regs_delta"] for row in paired), default=None),
        "shared_delta_min": min((row["shared_delta"] for row in paired), default=None),
        # Kernels whose real build spills more than the shim build: with
        # __launch_bounds__ capping the register count, the overhead lands
        # here and the register knob cannot express it.
        "spill_kernels": [row["kernel"] for row in paired if row["local_delta"] > 0 or row["stack_delta"] > 0],
        "note": ("process-wide knobs: the largest paired delta is applied to every kernel launched in the "
                 "process; a negative delta (the shim kernel is larger) is floored at 0; LOCAL/STACK growth "
                 "(spills under __launch_bounds__) is reported, not modelled"),
    }


# ---------------------------------------------------------------- simulator


def parse_tokens(body: str, fields: tuple[str, ...], text_fields: frozenset[str]) -> dict[str, int | str]:
    parsed: dict[str, int | str] = {}
    for token in body.split():
        key, separator, value = token.partition("=")
        if not separator or key in parsed:
            raise ValueError(f"malformed kernel-resources token: {token!r}")
        parsed[key] = value if key in text_fields else int(value)
    missing = [name for name in fields if name not in parsed]
    if missing:
        raise ValueError(f"kernel-resources line lacks {missing}")
    return parsed


def parse_launch_line(body: str) -> dict:
    fields = parse_tokens(body, LAUNCH_FIELDS, frozenset({"limit_shmem", "limit_regs", "limited_by", "name"}))
    for key in OPTIONAL_LAUNCH_FIELDS:
        fields.setdefault(key, 0)
    for key in ("limit_shmem", "limit_regs"):
        fields[key] = None if fields[key] == "none" else int(fields[key])
    limited_by = fields["limited_by"]
    fields["limited_by"] = [] if limited_by == "none" else limited_by.split(",")
    unknown = set(fields["limited_by"]) - LIMITED_BY_VALUES
    if unknown:
        raise ValueError(f"unknown limited_by labels {sorted(unknown)}")
    return fields


def parse_simulator_stdout(stdout: str) -> dict:
    """Every `GIDS kernel resources uid=` launch line (in print order, one per
    kernel launch), the last `GIDS BaM kernel resources:` totals snapshot,
    the last per-partition echo, and the ptxas counts the front end printed."""
    launches = [parse_launch_line(match.group("body")) for match in KERNEL_LINE_RE.finditer(stdout)]
    totals: dict[str, int | str] = {}
    for match in TOTALS_LINE_RE.finditer(stdout):
        totals = parse_tokens(match.group("body"), TOTALS_FIELDS + ("kernels",), frozenset())
    partitions: dict[int, dict[str, int | str]] = {}
    for match in PARTITION_LINE_RE.finditer(stdout):
        partitions[int(match.group("partition"))] = parse_tokens(match.group("body"), TOTALS_FIELDS, frozenset())
    ptxas = {match.group("name"): {"regs": int(match.group("regs")), "smem": int(match.group("smem"))}
             for match in PTX_KERNEL_RE.finditer(stdout)}
    return {"launches": launches, "totals": totals, "partitions": partitions, "ptxas": ptxas}


def round4(value: int) -> int:
    return (value + 3) & ~3


def check_invariants(stats: dict) -> list[str]:
    """Fail-closed contracts of one run's evidence (empty list = consistent)."""
    errors: list[str] = []
    totals = stats["totals"]
    if not totals:
        return ["missing_kernel_resources_totals_line"]
    extra_regs, extra_smem = totals["extra_regs_per_thread"], totals["extra_shmem_per_cta"]
    launches = stats["launches"]
    if totals["launches"] != len(launches):
        errors.append("launch_lines_ne_totals_launches")
    for partition, fields in sorted(stats["partitions"].items()):
        if {k: v for k, v in fields.items()} != {k: totals[k] for k in TOTALS_FIELDS}:
            errors.append(f"partition_echo_differs:{partition}")
    uids = [launch["uid"] for launch in launches]
    if len(set(uids)) != len(uids):
        errors.append("duplicate_launch_uid")
    extra_limited = occupancy_reduced = 0
    for launch in launches:
        uid = launch["uid"]
        if launch["effective_regs"] != launch["regs"] + extra_regs:
            errors.append(f"effective_regs_ne_regs_plus_extra:{uid}")
        # A CTA with static or dynamic bytes holds them and the reserve, rounded up to the allocation unit;
        # one without holds none (the extra comes on top either way).
        own, held = launch["smem"] + launch["dynamic_smem"], launch["effective_smem"] - extra_smem
        if (not own and (launch["reserved_smem"] or held)) or (
                own and not 0 <= held - own - launch["reserved_smem"] < SMEM_ALLOCATION_UNIT_MAX):
            errors.append(f"effective_smem_ne_cta_smem_plus_extra:{uid}")
        padded = -(-launch["threads_per_cta"] // 32) * 32
        if launch["regs_per_cta"] != padded * round4(launch["effective_regs"]):
            errors.append(f"regs_per_cta_ne_padded_times_round4:{uid}")
        limits = [launch["limit_threads"], launch["limit_cta"]]
        limits += [value for value in (launch["limit_shmem"], launch["limit_regs"]) if value is not None]
        if launch["max_cta_resource"] != min(limits):
            errors.append(f"max_cta_resource_ne_min_limit:{uid}")
        if launch["max_cta_per_sm"] > launch["max_cta_resource"] or launch["max_cta_per_sm"] < 1:
            errors.append(f"max_cta_per_sm_out_of_range:{uid}")
        if launch["max_cta_resource"] > launch["baseline_max_cta_resource"]:
            errors.append(f"extras_raised_the_limit:{uid}")
        if (extra_regs, extra_smem) == (0, 0) and (launch["max_cta_resource"], launch["max_cta_per_sm"]) != (
                launch["baseline_max_cta_resource"], launch["baseline_max_cta_per_sm"]):
            errors.append(f"default_run_differs_from_baseline:{uid}")
        if launch["limit_shmem"] is None and launch["effective_smem"]:
            errors.append(f"shmem_limit_missing_with_effective_smem:{uid}")
        if launch["limit_regs"] is None and launch["effective_regs"]:
            errors.append(f"regs_limit_missing_with_effective_regs:{uid}")
        ptxas = stats["ptxas"].get(launch["name"])
        if ptxas is not None and (max(0, ptxas["regs"]), max(0, ptxas["smem"])) != (launch["regs"], launch["smem"]):
            errors.append(f"launch_counts_ne_ptxas:{uid}")
        extra_limited += launch["max_cta_resource"] < launch["baseline_max_cta_resource"]
        occupancy_reduced += launch["max_cta_per_sm"] < launch["baseline_max_cta_per_sm"]
    if totals["extra_limited_launches"] != extra_limited:
        errors.append("extra_limited_launches_ne_launch_lines")
    if totals["occupancy_reduced_launches"] != occupancy_reduced:
        errors.append("occupancy_reduced_launches_ne_launch_lines")
    if launches and totals["max_cta_per_sm_min"] != min(launch["max_cta_per_sm"] for launch in launches):
        errors.append("max_cta_per_sm_min_ne_launch_lines")
    if launches and totals["effective_regs_per_thread_max"] != max(l["effective_regs"] for l in launches):
        errors.append("effective_regs_max_ne_launch_lines")
    if launches and totals["effective_smem_per_cta_max"] != max(l["effective_smem"] for l in launches):
        errors.append("effective_smem_max_ne_launch_lines")
    return errors


def find_stdout_log(run_dir: Path) -> Path:
    logs = sorted((run_dir / "raw").rglob("stdout.log"))
    if len(logs) != 1:
        raise FileNotFoundError(f"expected one raw/**/stdout.log under {run_dir}, found {len(logs)}")
    return logs[0]


def read_summary_row(run_dir: Path) -> dict[str, str]:
    with (run_dir / "raw" / "summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"expected one summary row under {run_dir}, found {len(rows)}")
    return rows[0]


def describe_run(run_dir: Path) -> dict:
    stdout = find_stdout_log(run_dir).read_text(errors="replace")
    summary = read_summary_row(run_dir)
    stats = parse_simulator_stdout(stdout)
    launches = stats["launches"]
    return {
        "run_dir": str(run_dir),
        "tot_sim_cycles": int(summary["tot_sim_cycles"]),
        "gids_total_accesses": int(summary.get("gids_total_accesses", 0) or 0),
        "kernel_launches": int(summary.get("kernel_launches", 0) or 0),
        "totals": dict(stats["totals"]),
        "launches": launches,
        "max_cta_per_sm_by_launch": [launch["max_cta_per_sm"] for launch in launches],
        "max_cta_resource_by_launch": [launch["max_cta_resource"] for launch in launches],
        "effective_regs_by_launch": [launch["effective_regs"] for launch in launches],
        "errors": check_invariants(stats),
    }


def compare_runs(off_dir: Path, on_dir: Path) -> dict:
    off = describe_run(off_dir)
    on = describe_run(on_dir)
    errors = [f"off:{error}" for error in off["errors"]] + [f"on:{error}" for error in on["errors"]]
    if off["totals"] and (off["totals"]["extra_regs_per_thread"], off["totals"]["extra_shmem_per_cta"]) != (0, 0):
        errors.append("off_run_has_extras")
    if on["totals"] and (on["totals"]["extra_regs_per_thread"], on["totals"]["extra_shmem_per_cta"]) == (0, 0):
        errors.append("on_run_without_extras")
    if len(off["launches"]) != len(on["launches"]):
        errors.append("launch_count_differs")
    off_cycles = off["tot_sim_cycles"]
    return {
        "schema_version": 1,
        "knobs": [ENV_REGS, ENV_SHMEM],
        "off": off,
        "on": on,
        "extras_on": {ENV_REGS: on["totals"].get("extra_regs_per_thread"),
                      ENV_SHMEM: on["totals"].get("extra_shmem_per_cta")},
        "resource_limit_lowered": bool(on["totals"].get("extra_limited_launches", 0)),
        "occupancy_reduced": bool(on["totals"].get("occupancy_reduced_launches", 0)),
        "max_cta_resource_off_on": [off["max_cta_resource_by_launch"], on["max_cta_resource_by_launch"]],
        "max_cta_per_sm_off_on": [off["max_cta_per_sm_by_launch"], on["max_cta_per_sm_by_launch"]],
        "same_access_count": off["gids_total_accesses"] == on["gids_total_accesses"],
        "tot_sim_cycles_delta": on["tot_sim_cycles"] - off_cycles,
        "tot_sim_cycles_ratio": (on["tot_sim_cycles"] / off_cycles) if off_cycles else None,
        "errors": errors,
    }


# ---------------------------------------------------------------- main


def measure(args: argparse.Namespace) -> dict:
    real_text = Path(args.real_cuobjdump).read_text()
    if args.shim_cuobjdump:
        shim_text = Path(args.shim_cuobjdump).read_text()
    elif args.shim_binary:
        shim_text = run_cuobjdump(Path(args.shim_binary), args.cuobjdump)
    else:
        raise ValueError("pass --shim-cuobjdump TEXT or --shim-binary BINARY")
    real_all = parse_cuobjdump_resource_usage(real_text)
    shim_all = parse_cuobjdump_resource_usage(shim_text)
    arch = select_arch(real_all, args.arch)
    if arch not in shim_all:
        raise ValueError(f"shim dump lacks arch {arch} (present: {sorted(shim_all)})")
    rows = pair_kernels(real_all[arch], shim_all[arch], args.kernel, args.match)
    return {"schema_version": 1, "arch": arch, "kernel_filter": args.kernel, "match": args.match,
            "kernels": rows, "recommendation": recommend(rows)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real-cuobjdump", type=Path, help="cuobjdump --dump-resource-usage of the real BaM binary")
    parser.add_argument("--shim-binary", type=Path, help="shim-built bam_<bench> binary (cuobjdump is run on it)")
    parser.add_argument("--shim-cuobjdump", type=Path, help="pre-dumped resource usage of the shim binary")
    parser.add_argument("--cuobjdump", help="cuobjdump executable (default: PATH, then $CUDA_INSTALL_PATH/bin)")
    parser.add_argument("--arch", help="fatbin arch to compare (default: the only one present)")
    parser.add_argument("--kernel", help="only kernels whose (de)mangled name contains this substring")
    parser.add_argument("--match", help="pair kernels whose mangled names differ by this demangled substring")
    parser.add_argument("--simulator-stdout", type=Path, help="parse a simulator stdout log's evidence lines")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("OFF_RUN_DIR", "ON_RUN_DIR"),
                        help="compare two launcher runs (extras off / on)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.compare:
        report = compare_runs(*args.compare)
    elif args.simulator_stdout:
        stats = parse_simulator_stdout(args.simulator_stdout.read_text(errors="replace"))
        report = {"schema_version": 1, "stdout": str(args.simulator_stdout), "totals": stats["totals"],
                  "launches": stats["launches"], "partitions": stats["partitions"], "errors": check_invariants(stats)}
    elif args.real_cuobjdump:
        report = measure(args)
    else:
        parser.error("pass --real-cuobjdump (+ --shim-binary/--shim-cuobjdump), --simulator-stdout or --compare")
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 1 if report.get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
