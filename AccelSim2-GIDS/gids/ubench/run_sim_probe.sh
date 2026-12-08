#!/usr/bin/env bash
# One microbenchmark binary (built for the simulator: sm_90 PTX, shared cudart) under GPGPU-Sim, outside the
# GIDS matrix runner: the runner's environment (gpgpu-sim/setup), a simulator build, a gpgpusim.config and
# optional extra config lines, in a fresh run directory.
#
#   ubench/run_sim_probe.sh BUILD_DIR CONFIG RUN_DIR [-o "-opt v;-opt2 v"] -- PROGRAM [ARGS...]
#
# BUILD_DIR holds libcudart.so (gpu-simulator/build/release/gpgpu-sim); stdout.log / stderr.log land in RUN_DIR.
# The probes read %clock64, which GPGPU-Sim returns as 4 x the core cycle count.
set -euo pipefail
build=$(cd "${1:?simulator build dir}" && pwd)
config=$(cd "$(dirname "${2:?gpgpusim config}")" && pwd)/$(basename "$2")
run=${3:?run directory}
shift 3
extra=""
if [ "${1:-}" = -o ]; then extra=$2; shift 2; fi
[ "${1:-}" = -- ] && shift
prog=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
shift
here=$(cd "$(dirname "$0")" && pwd)
gpgpu_root=$here/../../gpu-simulator/gpgpu-sim
mkdir -p "$run"
cd "$run"
cp "$config" gpgpusim.config
if [ -n "$extra" ]; then
  printf '\n# run_sim_probe.sh -o\n' >> gpgpusim.config
  tr ';' '\n' <<< "$extra" >> gpgpusim.config
fi
set +u
# shellcheck disable=SC1091
source "$gpgpu_root/setup" > /dev/null
set -u
export LD_LIBRARY_PATH=$build:${LD_LIBRARY_PATH:-}
echo "$(date '+%F %T') $prog $* (build $build, config $config${extra:+, extra: $extra})" > command.txt
"$prog" "$@" > stdout.log 2> stderr.log
