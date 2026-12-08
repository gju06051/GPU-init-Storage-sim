#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FRAMEWORK_DIR="$(cd "${REPO_DIR}/.." && pwd)"
ACCELSIM_DIR="${GIDS_ACCELSIM_ROOT:-${FRAMEWORK_DIR}/gpu-simulator}"

echo "Integration repo: ${REPO_DIR}"
echo "Accel-Sim 2.0:    ${ACCELSIM_DIR}"
echo "GIDS tools dir:   ${REPO_DIR}/build/gids_tools"

exec "${SCRIPT_DIR}/build_runtime_artifacts.sh" "$@"
