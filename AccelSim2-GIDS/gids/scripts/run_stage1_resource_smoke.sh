#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GIDS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${GIDS_DIR}/.." && pwd)"
OUT_DIR="${1:-${GIDS_DIR}/results/stage1_resource_accounting_smoke}"

cmake --build "${ROOT_DIR}/gpu-simulator/build/release" -j"${GIDS_BUILD_JOBS:-8}"

"${SCRIPT_DIR}/run_fixed_backend_matrix.py" \
  --backend gids \
  --gids-base-backend native \
  --preset accelsim_gids_micro \
  --benchmarks gids_window_read_tiny \
  --latencies 100 \
  --queue-limits 8 \
  --config-variant canonical \
  --max-cycle 100000 \
  --timeout 180 \
  --jobs 1 \
  --summary-check-mode bounded \
  --gids-cache-capacity 16384 \
  --gids-page-size 4096 \
  --gids-num-queues 4 \
  --gids-cache-metadata-bytes 64 \
  --gids-cache-replacement clock \
  --gids-dram-cache-path native \
  --gids-dram-cache-native-req-bytes 128 \
  --gids-dram-cache-queue-depth 16 \
  --gids-control-path native \
  --gids-control-native-req-bytes 32 \
  --gids-target-miops 40 \
  --gids-target-unit-bytes 512 \
  --gids-sched-instances 8 \
  --gids-swarmio-io-unit-bytes 512 \
  --gids-swarmio-service-units 16 \
  --gids-swarmio-workers-per-service-unit 1 \
  --out-dir "${OUT_DIR}"

"${SCRIPT_DIR}/check_stage1_resource_accounting.py" \
  "${OUT_DIR}/summary.csv" | tee "${OUT_DIR}/resource_check.txt"
