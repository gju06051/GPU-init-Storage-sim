#!/usr/bin/env bash
# The memory-ordering, RED and BaM software-hit-path probes behind the canonical configs' memory-order
# lines (-gpgpu_fence_latency_*, -gpgpu_fence_interval_*, -gpgpu_cctl_ivall_latency, -gpgpu_red_nonblocking):
# *_gpu for a real GPU (ARCH, default 86 = RTX 3090; 80 = A100), *_sim for the simulator (sm_90 PTX, shared
# cudart, -DMO_SIM: no %globaltimer) with --sim. Toolchain from NVCC / HOST_CXX (gpu_emulator/a100/host.sh
# sets both on the A100 host).
set -euo pipefail
cd "$(dirname "$0")"
nvcc=${NVCC:-/usr/local/cuda-12.3/bin/nvcc}
cxx=${HOST_CXX:-/usr/bin/g++-11}
arch=${ARCH:-86}
gpu=(-O3 -std=c++17 -ccbin "$cxx" -gencode "arch=compute_$arch,code=sm_$arch")
sim=(-O3 -std=c++17 -ccbin "$cxx" -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90
     --cudart shared)
for p in mo_ubench:mo mo_fence:mo_fence mo_extra:mo_extra hit_sw_probe:hit_sw red_probe:red red_tp:red_tp l2_map:l2map numa_probe:numa l2_sweep:l2sweep cta_place:cta_place dram_fill:dram_fill kernel_launch:kernel_launch half_line:half_line inst_lat:inst_lat atomic_return:atomic_return atomic_lane_order:atomic_lane_order; do
  src=${p%%:*}.cu out=${p#*:}
  "$nvcc" "${gpu[@]}" -o "${out}_gpu" "$src"
  if [ "${1:-}" = --sim ]; then
    extra=(); case "$src" in mo_ubench.cu|kernel_launch.cu) extra=(-DMO_SIM) ;; inst_lat.cu) extra=(-DINST_SIM) ;; esac
    "$nvcc" "${sim[@]}" "${extra[@]}" -o "${out}_sim" "$src" -ldl
  fi
done
echo "built for sm_$arch${1:+ and the simulator}"
