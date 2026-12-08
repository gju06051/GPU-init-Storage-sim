#!/usr/bin/env bash
# The config microbenchmarks for sm_80 (campaign step 24): the address-translation suite
# (AccelSim2-GIDS/gids/ubench/gpu_tlb), the memory-ordering probes (.../ubench/memory_order) and
# benchmarks/bam/shfl_probe.cu. Run through a100/host.sh (NVCC, HOST_CXX, LIBRARY_PATH).
set -euo pipefail
cd "$(dirname "$0")/../.."
u=AccelSim2-GIDS/gids/ubench
make -C $u/gpu_tlb -B ARCH=80 CUDA_HOME="$(dirname "$(dirname "$NVCC")")" CUDAHOSTCXX="$HOST_CXX"
ARCH=80 $u/memory_order/build.sh
mkdir -p gpu_emulator/build/config_ubench
"$NVCC" -O3 -std=c++17 -ccbin "$HOST_CXX" -gencode arch=compute_80,code=sm_80 \
  -o gpu_emulator/build/config_ubench/shfl_probe benchmarks/bam/shfl_probe.cu
for f in $u/gpu_tlb/gpu_tlb_ubench $u/memory_order/mo_gpu gpu_emulator/build/config_ubench/shfl_probe; do
  cuobjdump --list-elf "$f" | grep sm_80 > /dev/null || { echo "no sm_80 image in $f" >&2; exit 1; }
done
echo "config ubench built for sm_80"
