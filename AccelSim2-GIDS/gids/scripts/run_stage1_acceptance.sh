#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GIDS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# Preserve the historical optional output path while forwarding explicit scopes.
# The default now checks the full integrated exit, not just retained baselines.
OUT_FILE="${GIDS_DIR}/results/stage1_acceptance.txt"
if [[ $# -gt 0 && "$1" != --* ]]; then
    OUT_FILE="$1"
    shift
fi

mkdir -p "$(dirname "${OUT_FILE}")"
"${SCRIPT_DIR}/check_stage1_acceptance.py" "$@" | tee "${OUT_FILE}"
