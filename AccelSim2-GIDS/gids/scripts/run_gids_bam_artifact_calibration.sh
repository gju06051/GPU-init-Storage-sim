#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build/gids_tools"
OUT_DIR="${1:-${ROOT_DIR}/results/gids_bam_artifact_calibration}"

"${SCRIPT_DIR}/build_gids_tools.sh"

mkdir -p "${OUT_DIR}"
"${BUILD_DIR}/gids_bam_artifact_calibration" | tee "${OUT_DIR}/summary.csv"
"${SCRIPT_DIR}/check_gids_artifact_calibration.py" "${OUT_DIR}/summary.csv" | tee "${OUT_DIR}/check.txt"

echo "wrote ${OUT_DIR}/summary.csv"
echo "wrote ${OUT_DIR}/check.txt"
