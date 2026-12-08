#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GIDS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${GIDS_DIR}/.." && pwd)"
OUT_DIR="${1:-${GIDS_DIR}/results/stage1_graph_workloads}"
MANIFEST="${ROOT_DIR}/gpu_benchmark/benchmarks/prepare/gids_graph_embedding_manifest.tsv"

cmake --build "${ROOT_DIR}/gpu-simulator/build/release" \
  -j"${GIDS_BUILD_JOBS:-8}"
make -C "${ROOT_DIR}/gpu_benchmark/benchmarks/prepare" \
  gids_graph_embedding_proxy

"${SCRIPT_DIR}/run_fixed_backend_matrix.py" \
  --manifest "${MANIFEST}" \
  --benchmarks gids_stage1_bfs_small,gids_stage1_cc_small \
  --backend gids \
  --gids-base-backend native \
  --latencies 1000 \
  --queue-limits 128 \
  --config-variant canonical \
  --max-cycle 1000000 \
  --completion-driven-gids-drain on \
  --gids-completion-drain-max-extra-cycle 1000000 \
  --timeout 240 \
  --jobs 2 \
  --summary-check-mode bounded \
  --gids-storage-window-file auto \
  --gids-storage-window-strict 1 \
  --gids-storage-window-fallback none \
  --gids-page-size 512 \
  --gids-cache-capacity 65536 \
  --gids-num-queues 4 \
  --gids-dram-cache-path native \
  --gids-dram-cache-native-req-bytes 128 \
  --gids-dram-cache-queue-depth 128 \
  --gids-control-path native \
  --gids-control-native-req-bytes 32 \
  --gids-control-queue-depth 512 \
  --gids-storage-backend-model target_ssd_envelope \
  --gids-target-miops 1000 \
  --gids-target-unit-bytes 512 \
  --gids-sched-instances 64 \
  --gids-storage-queue-depth 128 \
  --gids-sq-depth 128 \
  --gids-cq-depth 128 \
  --gids-cid-count 128 \
  --out-dir "${OUT_DIR}"

"${SCRIPT_DIR}/check_stage1_graph_workloads.py" \
  "${OUT_DIR}/summary.csv" | tee "${OUT_DIR}/graph_workloads_check.txt"
