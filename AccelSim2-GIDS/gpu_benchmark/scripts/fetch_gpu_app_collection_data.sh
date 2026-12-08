#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPUAPPS="${ROOT}/gpu-app-collection"
if [[ -n "${GPU_APP_DATA_DIR:-}" ]]; then
  mkdir -p "$GPU_APP_DATA_DIR"
  if [[ ! -e "$GPUAPPS/data_dirs" && ! -L "$GPUAPPS/data_dirs" ]]; then
    ln -s "$(cd "$GPU_APP_DATA_DIR" && pwd)" "$GPUAPPS/data_dirs"
  fi
else
  mkdir -p "$GPUAPPS/data_dirs"
fi

bash "${GPUAPPS}/get_data.sh"
echo "data_dirs=$(readlink -f "${GPUAPPS}/data_dirs")"
