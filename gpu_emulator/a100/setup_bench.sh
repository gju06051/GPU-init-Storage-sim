#!/usr/bin/env bash
# Framework-workload environments for the A100 runs, inside dock.sh's container:
# benchmarks/.venv and .venvs/{rapids,cuspatial,dali,spark} from the wheelhouse
# and locks copied from the lab machine, .venvs/faiss from its conda lock, and
# the sm_80 BaM port (build/ubench/bam_workloads). All of it under $A100_WORK.
set -euo pipefail
work=${A100_WORK:?run through gpu_emulator/a100/dock.sh}
cd "$(dirname "$0")/../../benchmarks"

# Each venv must hold exactly the committed lock (the lab machine's pip freeze),
# a stricter test than pip check. pip check itself fails on cuspatial, as on the
# lab machine: nvidia-nvcomp-cu12 4.2.0.11's WHEEL tag has no ABI field.
matches() { diff <("$1/bin/python" -m pip freeze 2>/dev/null) <(git show "HEAD:benchmarks/$2"); }
setup() {  # VENV LOCK COMMAND...
  local venv=$1 lock=$2; shift 2
  matches "$venv" "$lock" > /dev/null 2>&1 && { echo "$venv already matches $lock"; return; }
  "$@" || echo "warning: '$*' exited $?" >&2
  matches "$venv" "$lock" || { echo "$venv differs from $lock" >&2; exit 1; }
  echo "$venv matches $lock"
}
setup .venv env/requirements-cu12.lock.txt env PYTHON_BIN="$(command -v python3)" bash scripts/setup_native.sh
for p in rapids cuspatial dali spark; do
  setup ".venvs/$p" "env/profiles/$p.lock.txt" bash scripts/setup_profile.sh "$p"
done
[ -e .venvs/faiss ] || CONDA_BIN="$work/opt/miniforge3/bin/conda" bash scripts/setup_faiss.sh
UBENCH_ARCH=80 bash bam/build.sh ubench
cuobjdump --list-elf build/ubench/bam_workloads | grep sm_80 > /dev/null  # not -q: SIGPIPE under pipefail
echo "framework environments and sm_80 BaM port OK"
