#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GIDS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${GIDS_DIR}/build/gids_tools"
OUT_DIR="${1:-${GIDS_DIR}/results/stage1_research_calibration}"
MANIFEST="${GIDS_DIR}/calibration/stage1_research_manifest.json"
LOCK="${GIDS_DIR}/calibration/stage1_research_manifest.lock.json"

mkdir -p "${OUT_DIR}"
"${SCRIPT_DIR}/build_gids_tools.sh"

"${BUILD_DIR}/gids_bam_artifact_calibration" --research-addendum \
  > "${OUT_DIR}/artifact_summary.csv"
"${SCRIPT_DIR}/check_gids_artifact_calibration.py" \
  "${OUT_DIR}/artifact_summary.csv" \
  --min-rows 8 \
  --max-final-error-pct 5 \
  --max-direct-storage-error-pct 5 \
  > "${OUT_DIR}/artifact_check.txt"

"${SCRIPT_DIR}/check_stage1_calibration_freeze.py" \
  --manifest "${MANIFEST}" \
  --lock "${LOCK}" \
  --artifact-summary "${OUT_DIR}/artifact_summary.csv" \
  > "${OUT_DIR}/freeze_check.txt"

"${SCRIPT_DIR}/check_stage1_research_guards.py" \
  --manifest "${MANIFEST}" \
  --output-csv "${OUT_DIR}/relationship_guards.csv" \
  > "${OUT_DIR}/relationship_check.txt"

"${SCRIPT_DIR}/check_summary_csv_schema.py" \
  "${OUT_DIR}/artifact_summary.csv" \
  "${OUT_DIR}/relationship_guards.csv" \
  > "${OUT_DIR}/schema_check.txt"

printf '%s\n' \
  'PASS: Stage 1 research calibration addendum requirements passed.' \
  > "${OUT_DIR}/requirements.txt"
printf 'Stage 1 research calibration evidence: %s\n' "${OUT_DIR}"
