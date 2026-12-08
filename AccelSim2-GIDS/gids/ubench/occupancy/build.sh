#!/usr/bin/env bash
# The CTA-residency probe: dynamic_shared_sim for the simulator (sm_90 PTX, shared cudart) and
# dynamic_shared_sm80 for an A100 (sm_80 SASS, static cudart). Toolchain from NVCC / HOST_CXX.
set -euo pipefail
cd "$(dirname "$0")"
nvcc=${NVCC:-/usr/local/cuda-12.3/bin/nvcc}
cxx=${HOST_CXX:-/usr/bin/g++-11}
"$nvcc" -O3 -std=c++17 -ccbin "$cxx" -arch=sm_90 --cudart shared -o dynamic_shared_sim dynamic_shared.cu
"$nvcc" -O3 -std=c++17 -ccbin "$cxx" -arch=sm_80 -o dynamic_shared_sm80 dynamic_shared.cu
"$nvcc" -O3 -std=c++17 -ccbin "$cxx" -arch=sm_90 --cudart shared -I../../include \
  -o emulator_residency_sim emulator_residency.cu -ldl
echo "built dynamic_shared_sim dynamic_shared_sm80 emulator_residency_sim"
