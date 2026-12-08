#!/usr/bin/env bash
set -euo pipefail
bench_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python3}"
mkdir -p "$bench_root/logs" "$bench_root/wheelhouse"
if [[ ! -x "$bench_root/.venv/bin/python" ]]; then
    "$python_bin" -m venv "$bench_root/.venv"
fi
bench_python="$bench_root/.venv/bin/python"
"$bench_python" -m pip install 'pip==25.3'
requirements="$bench_root/env/requirements-cu12.txt"
if [[ -f "$bench_root/env/requirements-cu12.lock.txt" ]]; then
    requirements="$bench_root/env/requirements-cu12.lock.txt"
fi
"$bench_python" -m pip download --only-binary=:all: --extra-index-url https://pypi.nvidia.com \
    --dest "$bench_root/wheelhouse" -r "$requirements"
"$bench_python" -m pip install --no-index --find-links "$bench_root/wheelhouse" \
    --report "$bench_root/env/install-report.json" -r "$requirements"
"$bench_python" -m pip check
"$bench_python" -m pip freeze > "$bench_root/env/requirements-cu12.lock.txt"
"$bench_python" "$bench_root/scripts/record_wheels.py"
