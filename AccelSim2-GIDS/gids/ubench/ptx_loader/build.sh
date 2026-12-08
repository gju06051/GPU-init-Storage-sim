#!/usr/bin/env bash
# The PTX-loader regression probes for the simulator (sm_90 PTX, shared cudart). Toolchain from NVCC / HOST_CXX.
set -euo pipefail
cd "$(dirname "$0")"
nvcc=${NVCC:-/usr/local/cuda-12.3/bin/nvcc}
cxx=${HOST_CXX:-/usr/bin/g++-11}
"$nvcc" -O3 -std=c++17 -ccbin "$cxx" -arch=sm_90 --cudart shared -o extern_shared_sim extern_shared.cu
echo "built extern_shared_sim"
