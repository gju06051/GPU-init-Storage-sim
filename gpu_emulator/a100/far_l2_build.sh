#!/usr/bin/env bash
# Builds the 2026-10-26 far-L2 probes for sm_80 from this tree (CPU only; no GPU use): atomic_probe and
# env_probe, cache_bench with BaM's counters off (nostats), with its release relaxed too (relrel), with
# acquire relaxed as well (relboth) and without the hit path's read of the page (nopage, on top of nostats),
# and memory_order's l2_map.
#
#   A100_GPU=1 gpu_emulator/a100/host.sh bash gpu_emulator/a100/far_l2_build.sh BUILD_DIR
#
# host.sh supplies the toolchain (NVCC, HOST_CXX). far_l2_a100.sh runs the binaries.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=$(cd "$here/../.." && pwd)
mkdir -p "${1:?build directory}"
B=$(cd "$1" && pwd)
cd "$T/gpu_emulator"
fixes=$(echo bam_emu/patches/*.patch)
exp=bam_emu/patches/experiments
nice make -s ARCHS=80 BUILD="$B/default" "$B/default/atomic_probe" "$B/default/env_probe"
nice make -s ARCHS=80 BUILD="$B/nostats" BAM_PATCHES="$fixes $exp/no_stats.patch" "$B/nostats/cache_bench"
nice make -s ARCHS=80 BUILD="$B/relrel" BAM_PATCHES="$fixes $exp/no_stats.patch $exp/hit_relaxed_release.patch" \
  "$B/relrel/cache_bench"
nice make -s ARCHS=80 BUILD="$B/relboth" \
  BAM_PATCHES="$fixes $exp/no_stats.patch $exp/hit_relaxed_release.patch $exp/hit_relaxed_acquire.patch" \
  "$B/relboth/cache_bench"
nice make -s ARCHS=80 BUILD="$B/nopage" BAM_PATCHES="$fixes $exp/no_stats.patch $exp/hit_no_page_read.patch" \
  "$B/nopage/cache_bench"
cd "$T/AccelSim2-GIDS/gids/ubench/memory_order"
nice "${NVCC:?NVCC: run under host.sh}" -O3 -std=c++17 -ccbin "${HOST_CXX:?}" -gencode arch=compute_80,code=sm_80 \
  -o "$B/l2map_gpu" l2_map.cu
ls -la "$B"/default/atomic_probe "$B"/default/env_probe "$B"/*/cache_bench "$B"/l2map_gpu
