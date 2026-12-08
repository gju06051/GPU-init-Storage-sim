#!/usr/bin/env bash
# Isolated conda prefix for the faiss profile: official pytorch-channel faiss-gpu, CUDA 12.6 build, Python 3.12.
#
# Version note (checked 2026-10-01): faiss-gpu 1.14.0 is unsolvable on pytorch/nvidia/conda-forge with any Python.
# Its libfaiss pins libsvs-runtime 0.1.0.*, whose only conda-forge build (g613ed17_0_1) requires python >=3.14,
# while faiss-gpu 1.14.0 ships py3.10-3.12 only (logs/setup-faiss*.log). The 1.14.1 cuda12.6 patch release pins
# libsvs-runtime 0.2.0.* (no python pin) and solves. Later pytorch-channel releases (1.14.2+) are CUDA 13.2 only.
# libfaiss 1.14.1 declares mkl >=2024.2.2 without an upper bound but links libmkl_*.so.2 (MKL 2024 ABI); an
# unpinned solve picks MKL 2026 (.so.3) and `import faiss` fails, so MKL is pinned to 2024.2.2.
#
# Usage: scripts/setup_faiss.sh            reinstall exactly from env/profiles/faiss.lock.txt if present
#        scripts/setup_faiss.sh --resolve  solve the spec below and rewrite the lock
set -euo pipefail
bench_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
conda="${CONDA_BIN:-conda}"
prefix="$bench_root/.venvs/faiss"
lock="$bench_root/env/profiles/faiss.lock.txt"
log="$bench_root/logs/setup-faiss-py312.log"
spec=(python=3.12 'faiss-gpu=1.14.1=*cuda12.6' mkl=2024.2.2 numpy)
mkdir -p "$bench_root/logs" "$bench_root/env/profiles" "$bench_root/.venvs"
exec > >(tee -a "$log") 2>&1
echo "== $(date -u +%FT%TZ) setup_faiss.sh $* ($("$conda" --version))"
if [[ -e "$prefix" ]]; then
  echo "refusing to overwrite existing $prefix; remove it first" >&2
  exit 1
fi
resolve=1
[[ -f "$lock" && "${1:-}" != --resolve ]] && resolve=0
if (( resolve )); then
  "$conda" create -y -p "$prefix" --override-channels -c pytorch -c nvidia -c conda-forge "${spec[@]}"
else
  "$conda" create -y -p "$prefix" --file "$lock"  # explicit URLs + md5, no solve
fi
# Import check only; GPU selection happens in the runners (no device is touched here).
"$prefix/bin/python" -c 'import faiss, numpy; print("faiss", faiss.__version__, "numpy", numpy.__version__,
      "gpu_build", hasattr(faiss, "StandardGpuResources"))'
# The lock is written only after the import check passed.
(( ! resolve )) || "$conda" list -p "$prefix" --explicit --md5 > "$lock"
echo "== done; lock: $lock"
