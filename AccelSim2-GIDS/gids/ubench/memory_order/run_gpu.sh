#!/usr/bin/env bash
# Every probe on the real GPU (CUDA_VISIBLE_DEVICES picks it), the RTX 3090 run's repetitions:
#   ubench/memory_order/run_gpu.sh OUT_DIR
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?output directory}
mkdir -p "$out"
nvidia-smi --query-gpu=name,uuid,driver_version,clocks.sm,clocks.max.sm --format=csv > "$out/gpu.txt"
for r in 1 2 3; do "$here/mo_gpu" > "$out/gpu_rep$r.txt"; done
for r in 1 2; do "$here/mo_fence_gpu" > "$out/gpu_fence_rep$r.txt"; done
"$here/mo_extra_gpu" > "$out/gpu_extra.txt"
for r in 1 2; do "$here/hit_sw_gpu" > "$out/gpu_hit_sw_rep$r.txt"; done
"$here/red_gpu" > "$out/red_gpu.txt"
for r in 1 2; do "$here/red_tp_gpu" > "$out/red_tp_gpu_rep$r.txt"; done
echo "done: $out"
