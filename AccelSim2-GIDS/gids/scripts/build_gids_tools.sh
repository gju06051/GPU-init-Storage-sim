#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_DIR}/build/gids_tools}"
JOBS="${JOBS:-$(nproc)}"

cmake -S "${REPO_DIR}/bridge" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"${JOBS}"

echo "built GIDS tools in ${BUILD_DIR}"
echo "gids storage smoke: ${BUILD_DIR}/gids_storage_backend_smoke"
echo "gids queue smoke: ${BUILD_DIR}/gids_queue_model_smoke"
echo "gids BaM artifact calibration: ${BUILD_DIR}/gids_bam_artifact_calibration"
echo "gids microbench: ${BUILD_DIR}/gids_storage_array_microbench"
