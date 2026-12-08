#!/usr/bin/env bash
# One-time Python environment for the A100 runs, inside dock.sh's container.
# Everything goes to $A100_WORK/opt (the home directory, as the server's
# policy asks): Miniforge and the `gids` env with the lab machine's Python
# 3.11.5 and pytest. dock.sh puts $A100_WORK/opt/envs/gids/bin first on PATH.
set -euo pipefail
work=${A100_WORK:?run through gpu_emulator/a100/dock.sh}
forge=$work/opt/miniforge3
env=$work/opt/envs/gids
mkdir -p "$work/tmp"
if [ ! -x "$forge/bin/conda" ]; then
  curl -fsSL -o "$work/tmp/Miniforge3.sh" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$work/tmp/Miniforge3.sh" -b -p "$forge"
fi
[ -x "$env/bin/python" ] || "$forge/bin/conda" create -y -p "$env" python=3.11.5 pytest
"$env/bin/python" --version
"$forge/bin/conda" --version
