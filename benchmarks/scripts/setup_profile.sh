#!/usr/bin/env bash
set -euo pipefail
bench_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
profile="${1:?profile required: rapids|cuspatial|dali|spark}"
case "$profile" in rapids|cuspatial|dali|spark) ;; *) exit 2;; esac
mkdir -p "$bench_root/.venvs" "$bench_root/wheelhouse/$profile"
bench_python="$bench_root/.venvs/$profile/bin/python"
[[ -x "$bench_python" ]] || python3 -m venv "$bench_root/.venvs/$profile"
"$bench_python" -m pip install 'pip==25.3'
req="$bench_root/env/profiles/$profile.txt"
[[ ! -f "$bench_root/env/profiles/$profile.lock.txt" ]] || req="$bench_root/env/profiles/$profile.lock.txt"
# wheel builds the official PySpark source distribution; other profiles use binary wheels.
args=(--only-binary=:all:)
[[ "$profile" != spark ]] || args=()
"$bench_python" -m pip wheel "${args[@]}" --extra-index-url https://pypi.nvidia.com --find-links "$bench_root/wheelhouse" --wheel-dir "$bench_root/wheelhouse/$profile" -r "$req"
"$bench_python" -m pip install --no-index --find-links "$bench_root/wheelhouse/$profile" --report "$bench_root/env/profiles/$profile.install.json" -r "$req"
"$bench_python" -m pip check
"$bench_python" -m pip freeze > "$bench_root/env/profiles/$profile.lock.txt"
