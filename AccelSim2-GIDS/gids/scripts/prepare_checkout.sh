#!/usr/bin/env bash
# Prepare a fresh checkout or worktree for builds, unit tests and preflight rows.
#
# What git does not carry, and where this script gets it:
#   - gpu-simulator/extern/pybind11 (3.x, needed by CMake): copied from the reference checkout.
#   - gpu_benchmark/benchmarks/prepare/bin/*: symlinked to the reference checkout's binaries
#     (running campaigns keep their binary; rebuild with `make -C gpu_benchmark/benchmarks/prepare`).
#   - the 2,048-vertex graph smoke fixture: regenerated with make_emogi_graph.py into
#     gids/build/fixtures/graph/ and checked against the bytes the campaigns used.
#   - the BaM suite's raw u64 payloads: written by run_bam_artifact_suite.payload().
#   - libcudart.so (--build): build_runtime_artifacts.sh into gpu-simulator/build/release.
# The BaM AoE logs under gids/calibration/artifact_logs are tracked; they are only checked.
#
# Usage: prepare_checkout.sh [--reference DIR] [--build] [--jobs N] [--cuda PATH] [--check]
#   --reference DIR  checkout to take pybind11 and the benchmark binaries from
#                    (default: $GIDS_REFERENCE_CHECKOUT, else the repository's main worktree)
#   --build          also build libcudart.so (and its libcudart.so.12 link)
#   --check          change nothing; report and exit 1 if something is missing
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TREE="$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel)"
FRAMEWORK="${TREE}/AccelSim2-GIDS"
REFERENCE="${GIDS_REFERENCE_CHECKOUT:-$(git -C "${TREE}" worktree list --porcelain | sed -n '1s/^worktree //p')}"
BUILD=0
CHECK=0
JOBS="$(nproc)"
CUDA="${CUDA_INSTALL_PATH:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --reference) REFERENCE="$2"; shift 2 ;;
    --build) BUILD=1; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --cuda) CUDA="$2"; shift 2 ;;
    --check) CHECK=1; shift ;;
    -h|--help) sed -n "2,18p" "$0"; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done
REF_FRAMEWORK="${REFERENCE}/AccelSim2-GIDS"

missing=0
report() { printf '%-9s %s\n' "$1" "$2"; [[ "$1" == MISSING ]] && missing=1 || true; }

# 1. pybind11
PYBIND="${FRAMEWORK}/gpu-simulator/extern/pybind11"
if [[ -f "${PYBIND}/CMakeLists.txt" ]]; then
  report ok "extern/pybind11"
elif [[ "${CHECK}" -eq 0 && -f "${REF_FRAMEWORK}/gpu-simulator/extern/pybind11/CMakeLists.txt" ]]; then
  mkdir -p "$(dirname "${PYBIND}")"
  cp -a "${REF_FRAMEWORK}/gpu-simulator/extern/pybind11" "${PYBIND}"
  report copied "extern/pybind11 from ${REFERENCE}"
else
  report MISSING "extern/pybind11 (copy pybind11 3.x there, or pass --reference)"
fi

# 2. benchmark binaries
BIN="${FRAMEWORK}/gpu_benchmark/benchmarks/prepare/bin"
REF_BIN="${REF_FRAMEWORK}/gpu_benchmark/benchmarks/prepare/bin"
if [[ "${TREE}" != "$(cd "${REFERENCE}" 2>/dev/null && pwd -P)" && -d "${REF_BIN}" ]]; then
  linked=0
  absent=0
  for source in "${REF_BIN}"/*; do
    [[ -e "${source}" ]] || continue
    target="${BIN}/$(basename "${source}")"
    [[ -e "${target}" || -L "${target}" ]] && continue
    if [[ "${CHECK}" -eq 1 ]]; then
      absent=$((absent + 1))
    else
      mkdir -p "${BIN}"
      ln -s "$(readlink -f "${source}")" "${target}"
      linked=$((linked + 1))
    fi
  done
  if [[ "${absent}" -gt 0 ]]; then
    report MISSING "prepare/bin: ${absent} binaries of ${REFERENCE}"
  else
    report ok "prepare/bin ($(ls "${BIN}" 2>/dev/null | wc -l) entries, ${linked} linked now)"
  fi
elif [[ -d "${BIN}" ]]; then
  report ok "prepare/bin ($(ls "${BIN}" | wc -l) entries)"
else
  report MISSING "prepare/bin (build with make -C gpu_benchmark/benchmarks/prepare)"
fi

# 3. graph smoke fixture (make_emogi_graph.py is deterministic for these arguments)
FIXTURE="${FRAMEWORK}/gids/build/fixtures/graph/smoke"
declare -A FIXTURE_SHA=(
  [col]=17b2e82be87e85e79d3c88d60aa6aac6b517c66d2bcaf3f94e87e9c5b30d8746
  [dst]=81ba37b65056526b5b11e53cedf4a31e3aeb8a78b2ce702582db2e238d681e6c
  [val]=000d40cd6ea349328ba2f12ea1638919f95e56c7bc8de5bdc33f65dd3ad4473a
)
if [[ ! -f "${FIXTURE}.ref.json" && "${CHECK}" -eq 0 ]]; then
  mkdir -p "$(dirname "${FIXTURE}")"
  python3 "${FRAMEWORK}/gids/scripts/make_emogi_graph.py" --out "${FIXTURE}" \
    --vertices 2048 --degree 4 --source 1 >/dev/null
fi
fixture_ok=1
for part in col dst val; do
  file="${FIXTURE}.bel.${part}"
  if [[ ! -f "${file}" ]] || [[ "$(sha256sum "${file}" | cut -d' ' -f1)" != "${FIXTURE_SHA[${part}]}" ]]; then
    fixture_ok=0
  fi
done
if [[ "${fixture_ok}" -eq 1 && -f "${FIXTURE}.ref.json" ]]; then
  report ok "graph smoke fixture: ${FIXTURE}.bel (same bytes as the campaigns' fixtures)"
else
  report MISSING "graph smoke fixture ${FIXTURE}.bel (absent or not the campaigns' bytes)"
fi

# 4. raw u64 payloads the BaM artifact suite and calibration campaign read
#    (run_bam_artifact_suite.payload() writes them on first use; written here up front)
PAYLOADS="${FRAMEWORK}/gpu_benchmark/generated_inputs/bam_compat"
if [[ "${CHECK}" -eq 0 ]]; then
  (cd "${FRAMEWORK}/gids/scripts" && python3 -c \
    'import run_bam_artifact_suite as s; [s.payload(n) for n in (65536, 1441792, 7208960)]')
fi
present=0
for n in 65536 1441792 7208960; do [[ -f "${PAYLOADS}/seq_u64_n${n}.dst" ]] && present=$((present + 1)); done
if [[ "${present}" -eq 3 ]]; then
  report ok "BaM suite payloads (3) in gpu_benchmark/generated_inputs/bam_compat"
else
  report MISSING "BaM suite payloads: ${present} of 3 (run without --check)"
fi

# 5. vendored BaM AoE logs (tracked)
LOGS="${FRAMEWORK}/gids/calibration/artifact_logs/bam_asplosaoe"
count=$(find "${LOGS}" -maxdepth 1 -name '*.log' | wc -l)
if [[ "${count}" -eq 15 ]]; then
  report ok "BaM AoE logs (15)"
else
  report MISSING "BaM AoE logs: ${count} of 15 in ${LOGS}"
fi

# 6. runtime
RUNTIME="${FRAMEWORK}/gpu-simulator/build/release/gpgpu-sim"
if [[ "${BUILD}" -eq 1 && "${CHECK}" -eq 0 ]]; then
  if [[ -z "${CUDA}" ]]; then
    if command -v nvcc >/dev/null 2>&1; then CUDA="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)";
    else CUDA=/usr/local/cuda; fi
  fi
  GIDS_GPGPU_BUILD="${FRAMEWORK}/gpu-simulator/build/release" \
    "${FRAMEWORK}/gids/scripts/build_runtime_artifacts.sh" --jobs "${JOBS}" --cuda "${CUDA}" --skip-gids-tools
fi
if [[ -f "${RUNTIME}/libcudart.so" && -e "${RUNTIME}/libcudart.so.12" ]]; then
  report ok "libcudart.so in gpu-simulator/build/release"
else
  report MISSING "libcudart.so (run with --build)"
fi

exit "${missing}"
