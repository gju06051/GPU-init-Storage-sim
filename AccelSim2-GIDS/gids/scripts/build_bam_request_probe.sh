#!/usr/bin/env bash
# Build the real BaM fixture and its instruction-matched line-information twin.
set -euo pipefail
here=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../.." && pwd)
ue="$root/gpu_emulator"
build=$(realpath -m "${1:-$ue/build/bam_request_probe_nostats}")
nvcc=${NVCC:-/usr/local/cuda-12.3/bin/nvcc}
host_cxx=${HOST_CXX:-/usr/bin/g++-11}
make -s -C "$ue" BUILD="$build" HOST_CXX="$host_cxx" NVCC="$nvcc" sim-stage
flags=(-ccbin "$host_cxx" -O3 -std=c++17 -DGPU_UBENCH_SIM_DEVICE -I"$build/sim_bam/bam_include"
       -I"$ue/include" -I"$root/AccelSim2-GIDS/gids/include")
src="$ue/src/bam_request_probe.cu"
cd "$build"
"$nvcc" "${flags[@]}" -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
    --cudart shared "$src" "$ue/src/sim_device.cu" -o bam_request_probe -ldl
"$nvcc" "${flags[@]}" -arch=compute_90 -ptx -lineinfo "$src" -o bam_request_probe.twin.ptx
"$(dirname "$nvcc")/cuobjdump" -xptx all bam_request_probe
python3 "$here/bam_request_probe_points.py" "$build"
