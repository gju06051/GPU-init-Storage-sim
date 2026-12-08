#!/usr/bin/env python3
"""Generate clean Accel-Sim 2.0 configs for GIDS/native HBM pairings.

The normal matrix runner can still build a per-run config from the stock
SM80_A100 config plus inline overrides.  These generated files are the same
effective architecture configs, with duplicate GPGPU-Sim options collapsed, so
humans do not have to read stale A100 lines next to H100/A100-stack overrides.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK_ROOT = ROOT.parent
DEFAULT_BASE = (
    FRAMEWORK_ROOT
    / "gpu-simulator"
    / "gpgpu-sim"
    / "configs"
    / "tested-cfgs"
    / "SM80_A100"
    / "gpgpusim.config"
)
OUT_DIR = ROOT / "configs" / "accelsim" / "canonical"
FRAGMENT_DIR = ROOT / "configs" / "accelsim"

QUEUE_OVERRIDES = (
    "-gpgpu_dram_partition_queues 64:64:64:64",
    "-gpgpu_frfcfs_dram_sched_queue_size 64",
    "-gpgpu_dram_return_queue_size 192",
)
# The SM80/SM90 tested configs list five of the six integer fields
# <ADD,MAX,MUL,MAD,DIV,SHFL>; SHFL is the RTX 3090 measurement (dependent
# __shfl_xor_sync chain 23.9 cycles, independent issue 3.5 cycles;
# benchmarks/bam/shfl_probe.cu). It is an Ampere value, not measured on
# A100, H100 or RTX 5090.
OPCODE_OVERRIDES = (
    "-ptx_opcode_latency_int 4,4,4,4,21,24",
    "-ptx_opcode_initiation_int 2,2,2,2,2,4",
)
# PTX memory ordering (fences, release/acquire accesses, L1 bypass of .gpu/.sys
# loads): RTX 3090 measurements in SM cycles, the simulator's defaults
# (docs/memory_order_timing_20261003.md). Ampere values, not measured on A100,
# H100 or RTX 5090.
MEMORY_ORDER_OVERRIDES = (
    "-gpgpu_memory_order_model 1",
    "-gpgpu_fence_latency_cta 7",
    "-gpgpu_fence_latency_gpu 320",
    "-gpgpu_fence_latency_gpu_idle 198",
    "-gpgpu_fence_latency_sys 2210",
    "-gpgpu_fence_interval_cta 7",
    "-gpgpu_fence_interval_gpu 9",
    "-gpgpu_cctl_ivall_latency 6",
)
# A red (an atomic without a destination register) does not hold its warp: an
# RTX 3090 issues one every 11 cycles from one thread
# (docs/red_nonblocking_20261003.md).
ATOMIC_OVERRIDES = ("-gpgpu_red_nonblocking 1",)


# Measured on an A100 80GB PCIe (2026-10-09/11, gpu_emulator/docs/a100_results_20261009.md#config-microbenchmarks),
# calibrated so that the simulator reproduces the same probes (gpu_emulator/a100/sim_config_ubench.py):
# - L2: two NUMA halves; a pointer-chase hit takes 216 cycles on the SM's side, so the ROP latency. The halves
#   alternate every 8 KB of address and keep copies of each other's lines in their own room (DGNA, arXiv
#   2607.19922; NVIDIA patent US 10,915,445; gids/ubench/memory_order/numa_probe.cu and l2_sweep.cu,
#   2026-10-10; docs/l2_numa_localization_20261010.md): a weak load from the other half crosses once (+163
#   cycles, the median of 13 first remote reads) and leaves a copy; strong loads, atomics and stores reach
#   the line's half;
# - L1 path (2026-10-11): a dependent L1 hit takes 46.3 cycles (mo_ubench ld_ca), and a .cg load takes the same time
#   as a weak load to the same L2 hit (numa_probe), so .cg loads pass the L1 pipeline too (-gpgpu_l1_bypass_latency)
#   and the ROP latency loses what that adds;
# - DRAM fills: an L2 miss reads the 64-byte half line, except a .cg load from the other half, which reads its
#   sector (dram_fill.cu under Nsight Compute: 2.0 DRAM sectors per sector requested, 1.55 for .cg);
# - block placement: every launch of a grid places its blocks alike, one SM per TPC first (cta_place.cu);
# - kernel launch (2026-10-11, kernel_launch.cu under Nsight Systems): a kernel takes ~1.2 us on the GPU before
#   its blocks' work (1,690 cycles over the simulator's kernel time, grids of 108-10,800 blocks), and the GPU
#   issues about one block per cycle (1.03 cycles per block of 32-256 threads); measured with SM80_A100's 5,000
#   launch cycles zeroed (the GIDS runner's setting then), so the start latency replaces them for every runner;
# - memory ordering: one .gpu fence after a load and after none, an explicit fence 338 cycles after stores alone
#   and 421 after an atomic or reduction (mo_fence.cu; a release access's MEMBAR keeps the one value, as
#   mo_ubench.cu's st.release and atom.release show), the .sys fence, and CCTL.IVALL after an acquire load, in
#   place of the RTX 3090 values above.
A100_MEMORY_OVERRIDES = (
    "-gpgpu_l1_latency 22",
    "-gpgpu_l1_bypass_latency 22",
    "-gpgpu_l2_rop_latency 170",
    "-gpgpu_l2_dram_fill_bytes 64",
    "-gpgpu_cta_issue_restart 1",
    "-gpgpu_cta_issue_stride 2",
    "-gpgpu_kernel_launch_latency 0",
    "-gpgpu_kernel_start_latency 1690",
    "-gpgpu_cta_issue_rate 0.97",
    "-gpgpu_l2_far_latency 163",
    "-gpgpu_l2_numa_copies 2",
    "-gpgpu_l2_numa_home_stride 8192",
    "-gpgpu_fence_latency_gpu 400",
    "-gpgpu_fence_latency_gpu_idle 160",
    "-gpgpu_fence_latency_gpu_store 338",
    "-gpgpu_fence_latency_gpu_atomic 420",
    "-gpgpu_fence_latency_sys 2495",
    "-gpgpu_cctl_ivall_latency 13",
)

# Independent thread scheduling and nanosleep, measured on the A100 (2026-10-11, gids/ubench/its,
# docs/independent_thread_scheduling_20261011.md): convergence barriers at post-dominators that a yielding
# thread (a spinning loop's back edge, nanosleep) leaves, one thread group of a warp at a time, warp-synchronous
# instructions waiting for their member masks, loops that break out of a divergent branch reconverging inside the
# loop (the SASS's BSSY/BSYNC/BREAK/YIELD; NVIDIA patent US 10,067,768 B2); a nanosleep sleeps
# max(997 ns, 1.99 x its operand) (its_probe sleep: 1,406 cycles up to 512 ns).
A100_SIMT_OVERRIDES = (
    "-gpgpu_simt_its 1",
    "-gpgpu_its_loop_joins 1",
    "-gpgpu_nanosleep_min_ns 997",
    "-gpgpu_nanosleep_scale 1.99",
)

# 2026-10-12 (docs/calibration_residuals_20261012.md): a fence holds only the thread group that issued it (its
# probe scan with fences: 1,144 cycles a lane on the A100); a straight run's loads and atomics issue ahead of the
# arithmetic that does not feed them, as ptxas schedules them (the A100's SASS of the FP64 reductions), while their
# results fit 8 registers (ptxas's window in the framework kernels' sm_80 SASS, a100/sass_load_window.py); the SMs'
# global atomics are performed by 80 units over 512-byte address chunks, as the A100's L2 slices serialize them
# (atomic_probe per operation, without the launches' fixed time: 1.30 cycles an atomic on a line a unit keeps; on
# another line the 4,096-line target's saturated rates, 2.1 a reduction, 2.9 an atomic returning its value, 5.8 a
# compare-and-swap; refitted 2026-11-03, docs/validation/atomic_units_20261103.md).
A100_RESIDUAL_OVERRIDES = (
    "-gpgpu_its_group_fence 1",
    "-gpgpu_ptx_hoist_mem 1",
    "-gpgpu_ptx_hoist_regs 8",
    "-gpgpu_atomic_units 80",
    "-gpgpu_atomic_unit_shift 9",
    "-gpgpu_atomic_unit_lines 4",
    "-gpgpu_atomic_cost_hit 1.3",
    "-gpgpu_atomic_cost_red 2.1",
    "-gpgpu_atomic_cost_ret 2.9",
    "-gpgpu_atomic_cost_cas 5.8",
)

# Stores and the stack, measured on the A100 (2026-11-27, docs/data/gpu2_stack_probe_20261127/probe/local_probe.cu timed and under
# Nsight Compute, docs/data/gpu2_stack_probe_20261127/README.ko.md): the L1 is written through, and with every SM storing an
# SM's request interface to the crossbar passes one store sector in 2.0-2.1 cycles (one a cycle while active,
# stalled 45 % of the time), for stack and global stores alike, while loads keep their one request a cycle; a
# CCTL.IVALL leaves the stack lines the SM's own stores wrote (stack reloads hit 95.5 % under an acquire per
# iteration, global loads 0 %); and a full SM's stack lines use the whole L1 (99.9 % hits with 155 KB of them),
# which the per-SM contiguous layout gives and the default layout does not for 64-thread CTAs (their lines fall
# in two of the L1's four sets).
A100_STACK_STORE_OVERRIDES = (
    "-gpgpu_l1_store_interval 2.05",
    "-gpgpu_cctl_ivall_keep_local 1",
    "-gpgpu_local_mem_map 0",
)

# The GPU's PCIe link on the device-code NVMe path (-gpgpu_nvme_link_gbps). The full A100 configs leave it out: their
# device-code workloads move a few GB/s at most. The 1/8 scale-down keeps 1/8 of an A100 80GB PCIe's PCIe 4.0 x16, taken
# as 25 GB/s of payload a direction (31.5 GB/s after 128b/130b coding, less packet overhead; assumed, not measured on
# our A100; the October backend's Gen4 link moved 24-27 GB/s, gpu_emulator/docs/a100_results_20261009.md): 3.125 GB/s,
# which four Optane SSDs at 4 KiB (6.13 GB/s each) fill as they nearly fill the full GPU's link.
A100_EIGHTH_LINK_OVERRIDES = ("-gpgpu_nvme_link_gbps 3.125",)

# Shared memory on sm_80, as documented (CUDA 12.3's cuda_occupancy.h, which the CUDA occupancy API follows): a
# CTA that uses shared memory is allocated its static and dynamic bytes plus the 1 KB the driver reserves
# (cudaDevAttrReservedSharedMemoryPerBlock), rounded up to 128 bytes; an A100 SM's shared memory is one of 0, 8,
# 16, 32, 64, 100, 132 or 164 KB of its 192 KB (SM80_A100 lacks 100 and 132). gids/ubench/occupancy checks the
# resulting CTAs per SM against the calculator and an A100.
A100_SHARED_MEMORY_OVERRIDES = (
    "-gpgpu_shmem_option 0,8,16,32,64,100,132,164",
    "-gpgpu_shmem_reserved_per_cta 1024",
    "-gpgpu_shmem_alloc_granularity 128",
)


@dataclass(frozen=True)
class CanonicalConfig:
    output: str
    title: str
    fragments: tuple[Path, ...]
    inline_overrides: tuple[str, ...] = QUEUE_OVERRIDES
    # values measured on the GPU itself, after the shared overrides
    measured_overrides: tuple[str, ...] = ()
    # values the vendor documents for the GPU, after the measured ones
    documented_overrides: tuple[str, ...] = ()
    # the store path and the stack, measured on the GPU on 2026-11-27
    stack_store_overrides: tuple[str, ...] = ()
    # the GPU's PCIe link on the device-code NVMe path (a scale-down's share)
    link_overrides: tuple[str, ...] = ()


CONFIGS = (
    # The L2's side B: the 46 of the A100's 108 SMs that l2map_gpu and numa_probe put on the smaller half
    # (docs/data/a100_20261009/config_ubench/cfg_l2map), interleaved with side A in SM ids as on the A100, so
    # that a small grid's blocks land on both halves; in the 22-SM slice those among SM ids 0-21.
    CanonicalConfig(
        output="a100_hbm2e_1stack_8ch.gpgpusim.config",
        title="A100 1/5-stack style, 8 HBM2e channels, 22 SMs, 8 MiB L2",
        fragments=(FRAGMENT_DIR / "a100_1stack_8mb_l2.config",),
        measured_overrides=A100_MEMORY_OVERRIDES + A100_SIMT_OVERRIDES + A100_RESIDUAL_OVERRIDES
        + ("-gpgpu_l2_far_sms 2-5,12-13,16-19",),
        documented_overrides=A100_SHARED_MEMORY_OVERRIDES,
        stack_store_overrides=A100_STACK_STORE_OVERRIDES,
    ),
    CanonicalConfig(
        output="a100_hbm2e_full_40ch.gpgpusim.config",
        title="A100 full 5-stack style, 40 HBM2e channels, 108 SMs, 40 MiB L2",
        fragments=(FRAGMENT_DIR / "a100_5stack_hbm2e.config",),
        measured_overrides=A100_MEMORY_OVERRIDES + A100_SIMT_OVERRIDES + A100_RESIDUAL_OVERRIDES
        + ("-gpgpu_l2_far_sms 2-5,12-13,16-19,26-27,30-33,40-41,44-47,54-55,58-61,68-69,72-75,82-83,86-89,96-97,100-103",),
        documented_overrides=A100_SHARED_MEMORY_OVERRIDES,
        stack_store_overrides=A100_STACK_STORE_OVERRIDES,
    ),
    # 1/8 of the full A100 for scale-down studies: 14 SMs (one TPC pair more than 108 / 8), 5 channels, 5 MiB of L2, the
    # first 14 SM ids' L2 sides (as the 22-SM slice) and 1/8 of the PCIe link
    CanonicalConfig(
        output="a100_hbm2e_eighth_5ch.gpgpusim.config",
        title="A100 1/8 for scale-down studies, 5 HBM2e channels, 14 SMs, 5 MiB L2, 1/8 of PCIe 4.0 x16",
        fragments=(FRAGMENT_DIR / "a100_eighth_5ch.config",),
        measured_overrides=A100_MEMORY_OVERRIDES + A100_SIMT_OVERRIDES + A100_RESIDUAL_OVERRIDES
        + ("-gpgpu_l2_far_sms 2-5,12-13",),
        documented_overrides=A100_SHARED_MEMORY_OVERRIDES,
        stack_store_overrides=A100_STACK_STORE_OVERRIDES,
        link_overrides=A100_EIGHTH_LINK_OVERRIDES,
    ),
    CanonicalConfig(
        output="h100_sxm_hbm3sid_1stack_16ch.gpgpusim.config",
        title="H100 SXM 1/5-stack style, 16 HBM3SID channels, 26 SMs, 10 MiB L2",
        fragments=(FRAGMENT_DIR / "h100_sxm_hbm3_1stack_16ch.config",),
    ),
    CanonicalConfig(
        output="h100_sxm_hbm3sid_full_80ch.gpgpusim.config",
        title="H100 SXM full 5-stack style, 80 HBM3SID channels, 132 SMs, 50 MiB L2",
        fragments=(FRAGMENT_DIR / "h100_sxm_hbm3_80ch.config",),
    ),
    CanonicalConfig(
        output="rtx5090_gddr7_1of8_8ch.gpgpusim.config",
        title="RTX 5090 1/8 style, 8 GDDR7 channels, 21 SMs, 12 MiB L2",
        fragments=(FRAGMENT_DIR / "rtx5090_gddr7_1of8_8ch.config",),
    ),
    CanonicalConfig(
        output="rtx5090_gddr7_full_64ch.gpgpusim.config",
        title="RTX 5090 full style, 64 GDDR7 channels, 170 SMs, 96 MiB L2",
        fragments=(FRAGMENT_DIR / "rtx5090_gddr7_full_64ch.config",),
    ),
)


def gpgpusim_option_key(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or not stripped.startswith("-"):
        return None
    return stripped.split(maxsplit=1)[0]


def collapse_gpgpusim_config(lines: list[str]) -> list[str]:
    last_option_line: dict[str, int] = {}
    for index, line in enumerate(lines):
        key = gpgpusim_option_key(line)
        if key:
            last_option_line[key] = index

    return [
        line
        for index, line in enumerate(lines)
        if not (
            (key := gpgpusim_option_key(line))
            and last_option_line[key] != index
        )
    ]


def read_lines(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    if text and not text.endswith("\n"):
        lines.append("\n")
    return lines


def source_label(path: Path) -> str:
    try:
        return path.resolve().relative_to(FRAMEWORK_ROOT.parent).as_posix()
    except ValueError:
        return path.name


def build_config(base_config: Path, spec: CanonicalConfig) -> str:
    lines = [
        "# Canonical Accel-Sim 2.0/GPGPU-Sim config for native-HBM GIDS.\n",
        "# Generated by scripts/generate_canonical_accelsim_configs.py.\n",
        "# Duplicate GPGPU-Sim options are collapsed after applying fragments.\n",
        f"# title: {spec.title}\n",
        f"# base_config: {source_label(base_config)}\n",
        "# use with: --gpgpusim-config <this file> --config-variant canonical\n",
        "\n",
    ]
    lines.extend(read_lines(base_config))
    lines.append("\n# Canonical architecture overrides\n")
    for fragment in spec.fragments:
        lines.append(f"# fragment: {source_label(fragment)}\n")
        lines.extend(read_lines(fragment))
        lines.append("\n")
    if spec.inline_overrides:
        lines.append("# canonical queue defaults\n")
        lines.extend(f"{override}\n" for override in spec.inline_overrides)
    lines.append("# canonical integer opcode latencies (SHFL measured on RTX 3090)\n")
    lines.extend(f"{override}\n" for override in OPCODE_OVERRIDES)
    lines.append("# PTX memory ordering (measured on RTX 3090)\n")
    lines.extend(f"{override}\n" for override in MEMORY_ORDER_OVERRIDES)
    lines.append("# reds do not hold their warp (measured on RTX 3090)\n")
    lines.extend(f"{override}\n" for override in ATOMIC_OVERRIDES)
    if spec.measured_overrides:
        lines.append("# L1 path, L2 halves, DRAM fills, block placement, kernel launch and memory ordering (measured on A100, 2026-10-09/11)\n")
        lines.extend(f"{override}\n" for override in spec.measured_overrides)
    if spec.documented_overrides:
        lines.append("# shared memory per CTA and the L1 carve-outs (documented for sm_80, CUDA 12.3 cuda_occupancy.h)\n")
        lines.extend(f"{override}\n" for override in spec.documented_overrides)
    if spec.stack_store_overrides:
        lines.append("# store sectors to the L2, stack lines across CCTL.IVALL and in the L1 (measured on A100, 2026-11-27)\n")
        lines.extend(f"{override}\n" for override in spec.stack_store_overrides)
    if spec.link_overrides:
        lines.append("# the GPU's PCIe link: 1/8 of PCIe 4.0 x16, taken as 25 GB/s of payload a direction (assumed)\n")
        lines.extend(f"{override}\n" for override in spec.link_overrides)
    return "".join(collapse_gpgpusim_config(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    base_config = args.base_config.resolve()
    out_dir = args.out_dir.resolve()
    if not base_config.exists():
        parser.error(f"missing base config: {base_config}")
    missing_fragments = [
        fragment
        for spec in CONFIGS
        for fragment in spec.fragments
        if not fragment.exists()
    ]
    if missing_fragments:
        parser.error(
            "missing fragment(s): "
            + ", ".join(str(path) for path in missing_fragments)
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in CONFIGS:
        path = out_dir / spec.output
        path.write_text(build_config(base_config, spec), encoding="utf-8")
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
