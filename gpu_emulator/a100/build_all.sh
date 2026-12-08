#!/usr/bin/env bash
# The sm_80 builds the A100 plan uses (docs/a100_measurement_plan.md), through
# host.sh's home-directory toolchain (or inside dock.sh's container, as on
# 2026-10-06). Recipes are the Makefile's "Experiments" section with
# ARCHS=80. CYCLES_PER_NS sets the exact-ns back-off builds' clock (1.41 =
# 1410 MHz; use the measured sm_cycles_per_ns if the GPU runs at another clock).
set -euo pipefail
cd "$(dirname "$0")/.."
j=${JOBS:-16}
cpn=${CYCLES_PER_NS:-1.41}
fixes=$(echo bam_emu/patches/*.patch)
exp=bam_emu/patches/experiments
flags="-O3 -std=c++17 -lineinfo"

make ARCHS=80 -j"$j" all bam exp
make BUILD=build/exp_no_second_read ARCHS=80 -j"$j" BAM_PATCHES="$fixes $exp/no_second_read.patch" all bam
make BUILD=build/exp_backoff_exact ARCHS=80 -j"$j" NVCCFLAGS="$flags -DGPU_UBENCH_BACKOFF=1 -DGPU_UBENCH_CYCLES_PER_NS=$cpn" \
  BAM_PATCHES="$fixes $exp/backoff.patch" all bam
make BUILD=build/exp_backoff_none ARCHS=80 -j"$j" NVCCFLAGS="$flags -DGPU_UBENCH_BACKOFF=2" \
  BAM_PATCHES="$fixes $exp/backoff.patch" all bam
make BUILD=build/exp_no_ptrfix ARCHS=80 -j"$j" \
  BAM_PATCHES="bam_emu/patches/cq_poll_null_outputs.patch bam_emu/patches/flush_skip_unused_slots.patch" bam

# BaM without its range statistics counters (bam_emu/patches/experiments/no_stats.patch)
make BUILD=build/exp_no_stats ARCHS=80 -j"$j" BAM_PATCHES="$fixes $exp/no_stats.patch" all bam

# BaM's block program with 32 device paths instead of 10 (16- and 32-SSD rows; a100/patches/block.patch)
make BUILD=build/exp_block32 ARCHS=80 -j"$j" BAM_PATCH_DIR=a100/patches build/exp_block32/bam/block

# The hit probe's real-GPU program without the counters (benchmarks/bam/hit_probe.py --ubench-binary)
BUILD_DIR="$PWD/../benchmarks/build_no_stats" UBENCH_ARCH=80 UBENCH_BAM_PATCHES="$fixes $exp/no_stats.patch" \
  bash ../benchmarks/bam/build.sh ubench

# Every image must be sm_80 (a missing one fails only at launch).
for f in build/queue_bench build/bam/cache build/exp/cache_nobound build/exp_no_ptrfix/bam/bfs \
  ../benchmarks/build_no_stats/ubench/bam_workloads; do
  cuobjdump --list-elf "$f" | grep sm_80 > /dev/null ||  # not -q: SIGPIPE under pipefail
    { echo "no sm_80 image in $f" >&2; exit 1; }
done
echo "sm_80 builds OK"
