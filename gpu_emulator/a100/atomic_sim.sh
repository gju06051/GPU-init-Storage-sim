#!/usr/bin/env bash
# atomic_probe in the simulator on the canonical A100 config, to compare with the A100's campaign step 3
# (a100/analyze_atomic.py): per target, one-lane warps (64, 1,024, 6,912 warps, 64 atomics a thread) and 32-lane
# warps (64, 1,024 warps, 16 a thread), each target and lane count its own process, in the background.
#
#   make -C gpu_emulator BUILD=build/sim build/sim/simprobe/atomic_probe
#   gpu_emulator/a100/atomic_sim.sh OUT_DIR [SIM_BUILD] ["-opt v;-opt2 v"]
#
# Environment: TARGETS (default same sector line lines8 lines32 spread), OPS, W1 / W32 (warp counts), I1 / I32
# (atomics a thread). OUT_DIR/runs.log lists each run's exit code; "done" ends it.
set -u
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=$(cd "$here/../.." && pwd)
R=${1:?output directory}
B=${2:-$T/AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim}
OPT=${3:-}
cfg=$T/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
AP=$T/gpu_emulator/build/sim/simprobe/atomic_probe
mkdir -p "$R"
R=$(cd "$R" && pwd)
one() {  # target lanes warps iters
  local s
  s=$(date +%s)
  timeout 43200 bash "$T/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh" "$B" "$cfg" "$R/$1_l$2" ${OPT:+-o "$OPT"} -- \
    "$AP" --targets="$1" --ops="${OPS:-red,add,cas,exch,red64,add64}" --lanes="$2" --warps="$3" --iters="$4" \
    --out="$R/$1_l$2/atomic.jsonl"
  echo "$1_l$2 rc=$? wall=$(( $(date +%s) - s ))s" >> "$R/runs.log"
}
for t in ${TARGETS:-same sector line lines8 lines32 spread}; do
  one "$t" 1 "${W1:-64,1024,6912}" "${I1:-64}" &
  one "$t" 32 "${W32:-64,1024}" "${I32:-16}" &
done
wait
echo done >> "$R/runs.log"
