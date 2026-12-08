#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INTEGRATION_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FRAMEWORK_DIR="$(cd "${INTEGRATION_DIR}/.." && pwd)"
ACCELSIM_ROOT="${GIDS_ACCELSIM_ROOT:-${FRAMEWORK_DIR}/gpu-simulator}"
GPGPU_ROOT="${GIDS_GPGPU_ROOT:-${ACCELSIM_ROOT}/gpgpu-sim}"
GPGPU_BUILD="${GIDS_GPGPU_BUILD:-${ACCELSIM_ROOT}/build/release}"
GPGPU_RUNTIME_DIR="${GPGPU_BUILD}/gpgpu-sim"
GIDS_TOOLS_BUILD="${GIDS_TOOLS_BUILD:-${INTEGRATION_DIR}/build/gids_tools}"
JOBS="${JOBS:-$(nproc)}"
BUILD_GPGPU=1
BUILD_GIDS_TOOLS=1

usage() {
  cat <<'USAGE'
Build the local runtime shared libraries that are intentionally not tracked:
  - gpu-simulator/build/release/gpgpu-sim/libcudart.so
  - gids/build/gids_tools/*

Usage:
  build_runtime_artifacts.sh [options]

Options:
  --jobs N             Parallel build jobs. Default: nproc or $JOBS.
  --cuda PATH          CUDA toolkit root, for example /usr/local/cuda-12.3.
  --skip-gpgpu         Do not rebuild AccelSim/GPGPU-Sim libcudart.so.
  --skip-gids-tools    Do not rebuild standalone GIDS tools.
  -h, --help           Show this help.

Environment overrides:
  GIDS_ACCELSIM_ROOT, GIDS_GPGPU_ROOT, GIDS_GPGPU_BUILD, GIDS_TOOLS_BUILD,
  GIDS_CXX_FLAGS, GIDS_LTO=1 (a fresh GIDS_GPGPU_BUILD's compiler flags / LTO)
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobs)
      JOBS="$2"
      shift 2
      ;;
    --cuda)
      export CUDA_INSTALL_PATH="$2"
      shift 2
      ;;
    --skip-gpgpu)
      BUILD_GPGPU=0
      shift
      ;;
    --skip-gids-tools)
      BUILD_GIDS_TOOLS=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

require_dir() {
  local path="$1"
  local label="$2"
  if [[ ! -d "${path}" ]]; then
    echo "error: ${label} not found: ${path}" >&2
    exit 1
  fi
}

require_dir "${ACCELSIM_ROOT}" "Accel-Sim 2.0 gpu-simulator root"
require_dir "${GPGPU_ROOT}" "Accel-Sim 2.0 GPGPU-Sim root"

if [[ "${BUILD_GPGPU}" -eq 1 ]]; then
  # Accel-Sim 2.0's top-level CMakeLists consumes both variables directly.
  export ACCELSIM_CONFIG="${ACCELSIM_CONFIG:-release}"
  export GPGPUSIM_ROOT="${GPGPU_ROOT}"

  if [[ -z "${CUDA_INSTALL_PATH:-}" ]]; then
    if command -v nvcc >/dev/null 2>&1; then
      CUDA_INSTALL_PATH="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
      export CUDA_INSTALL_PATH
    elif [[ -d /usr/local/cuda ]]; then
      export CUDA_INSTALL_PATH=/usr/local/cuda
    else
      echo "error: CUDA_INSTALL_PATH is not set and nvcc was not found" >&2
      echo "       pass --cuda /path/to/cuda or export CUDA_INSTALL_PATH" >&2
      exit 1
    fi
  fi

  echo "[1/2] Building Accel-Sim 2.0/GPGPU-Sim runtime in ${GPGPU_BUILD}"
  # GIDS_CXX_FLAGS (e.g. "-march=native -ffp-contract=off": no FMA contraction, so
  # floating-point results stay those of the default build) and GIDS_LTO=1
  # (interprocedural optimization) only apply to a fresh build directory's cache.
  cmake_extra=()
  [[ -n "${GIDS_CXX_FLAGS:-}" ]] && cmake_extra+=("-DCMAKE_CXX_FLAGS=${GIDS_CXX_FLAGS}")
  [[ "${GIDS_LTO:-0}" == 1 ]] && cmake_extra+=("-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON")
  cmake -S "${ACCELSIM_ROOT}" -B "${GPGPU_BUILD}" -DCMAKE_BUILD_TYPE=Release "${cmake_extra[@]}"
  cmake --build "${GPGPU_BUILD}" -j"${JOBS}" --target cudart
  ln -sfn libcudart.so "${GPGPU_RUNTIME_DIR}/libcudart.so.12"
else
  echo "[1/2] Skipping Accel-Sim 2.0/GPGPU-Sim runtime build"
fi

if [[ "${BUILD_GIDS_TOOLS}" -eq 1 ]]; then
  echo "[2/2] Building GIDS tools in ${GIDS_TOOLS_BUILD}"
  BUILD_DIR="${GIDS_TOOLS_BUILD}" JOBS="${JOBS}" \
    "${INTEGRATION_DIR}/scripts/build_gids_tools.sh"
else
  echo "[2/2] Skipping GIDS tools build"
fi

echo
echo "Runtime artifacts ready:"
if [[ "${BUILD_GPGPU}" -eq 1 ]]; then
  echo "  ${GPGPU_RUNTIME_DIR}/libcudart.so"
fi
if [[ "${BUILD_GIDS_TOOLS}" -eq 1 ]]; then
  echo "  ${GIDS_TOOLS_BUILD}/gids_storage_backend_smoke"
  echo "  ${GIDS_TOOLS_BUILD}/gids_queue_model_smoke"
  echo "  ${GIDS_TOOLS_BUILD}/gids_storage_array_microbench"
fi
