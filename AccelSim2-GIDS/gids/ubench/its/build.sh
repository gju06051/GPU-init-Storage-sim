#!/usr/bin/env bash
# The independent-thread-scheduling probes: its_gpu for a real GPU (ARCH, default 80 = A100), its_sim for
# the simulator (sm_90 PTX, shared cudart, -DITS_SIM: %clock64 / 4) with --sim. Toolchain from NVCC /
# HOST_CXX (gpu_emulator/a100/host.sh sets both on the A100 host).
set -euo pipefail
cd "$(dirname "$0")"
nvcc=${NVCC:-/usr/local/cuda-12.3/bin/nvcc}
cxx=${HOST_CXX:-/usr/bin/g++-11}
arch=${ARCH:-80}
"$nvcc" -O3 -std=c++17 -ccbin "$cxx" -gencode "arch=compute_$arch,code=sm_$arch" -o its_gpu its_probe.cu
if [ "${1:-}" = --sim ]; then
  "$nvcc" -O3 -std=c++17 -ccbin "$cxx" -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
    --cudart shared -DITS_SIM -o its_sim its_probe.cu -ldl
fi
echo "built for sm_$arch${1:+ and the simulator}"
