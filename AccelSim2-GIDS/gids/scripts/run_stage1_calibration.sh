#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GIDS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${GIDS_DIR}/build/gids_tools"
OUT_DIR="${1:-${GIDS_DIR}/results/stage1_calibration}"

mkdir -p "${OUT_DIR}"

"${SCRIPT_DIR}/build_gids_tools.sh"

"${BUILD_DIR}/gids_storage_backend_smoke" \
  > "${OUT_DIR}/storage_backend_smoke.txt"
"${BUILD_DIR}/gids_queue_model_smoke" \
  > "${OUT_DIR}/queue_model_smoke.txt"
"${BUILD_DIR}/gids_storage_array_microbench" \
  > "${OUT_DIR}/storage_array_microbench.txt"

"${SCRIPT_DIR}/run_gids_bam_artifact_calibration.sh" "${OUT_DIR}/artifact" \
  > "${OUT_DIR}/artifact_run.txt"
cp "${OUT_DIR}/artifact/summary.csv" "${OUT_DIR}/artifact_summary.csv"
"${SCRIPT_DIR}/check_gids_artifact_calibration.py" \
  "${OUT_DIR}/artifact_summary.csv" \
  > "${OUT_DIR}/artifact_check.txt"

"${BUILD_DIR}/gids_stage1_microbench" \
  > "${OUT_DIR}/trend_summary.csv"
"${SCRIPT_DIR}/check_gids_stage1_microbench.py" \
  "${OUT_DIR}/trend_summary.csv" \
  > "${OUT_DIR}/trend_check.txt"

"${SCRIPT_DIR}/check_stage1_calibration_freeze.py" \
  --artifact-summary "${OUT_DIR}/artifact_summary.csv" \
  > "${OUT_DIR}/freeze_check.txt"

printf '%s\n' 'PASS: Stage 1 component calibration and trend requirements passed.' \
  > "${OUT_DIR}/requirements.txt"
printf 'Stage 1 calibration evidence: %s\n' "${OUT_DIR}"
