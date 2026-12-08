#!/usr/bin/env bash
# Reproduce the two interrupted gap3 calibrations in a new directory.
# Usage: gap_calibrate_sim.sh OUT_DIR BUILD_DIR
# BUILD_DIR holds libcudart.so; optional COSTS="1 1.5", PARTS="atomic hit".
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
tree=$(cd "$here/../.." && pwd)
out=${1:?new output directory}
build=$(cd "${2:?simulator build directory}" && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd)
[ ! -e "$out/runs.log" ] || { echo "existing campaign: $out" >&2; exit 2; }
touch "$out/runs.log"
cfg=$tree/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
ap=${AP:-$tree/gpu_emulator/build/sim/simprobe/atomic_probe}
costs=$(cat "$here/metrics/ptx_op_costs_a100_20261013.txt")
ops=red,red_ld,red_ldsec,red_ldline,red_ldfar,add_ldsec,cas,cas_chain,pair_acqrel,pair_relaxed
pids=()
atomic() {
  local c=$1 target=$2 lanes=$3 iters=16 rc=0
  [ "$lanes" = 1 ] && iters=64
  local run=$out/cal_load/c$c/${target}_l$lanes
  nice bash "$tree/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh" "$build" "$cfg" "$run" \
    -o "-gpgpu_atomic_cost_load $c;-gpgpu_atom_nonblocking 1" -- "$ap" --targets="$target" \
    --ops="$ops" --lanes="$lanes" --warps=1024 --iters="$iters" --out="$run/atomic.jsonl" || rc=$?
  echo "atomic c$c ${target}_l$lanes rc=$rc" >> "$out/runs.log"
  return "$rc"
}
for part in ${PARTS:-atomic hit}; do
  for c in ${COSTS:-1 1.5}; do
    case "$part" in
      atomic)
        for target in pages64 lines32; do
          for lanes in 1 32; do atomic "$c" "$target" "$lanes" & pids+=("$!"); done
        done ;;
      hit)
        PARTS=hit nice bash "$here/gap_probes_sim.sh" "$out/hit/load$c" "$build" \
          "-gpgpu_atom_nonblocking 1;-gpgpu_atomic_cost_load $c;-gpgpu_dep_latency_model 1;-gpgpu_ptx_op_costs $costs" &
        pids+=("$!") ;;
      *) echo "unknown PARTS entry: $part" >&2; exit 2 ;;
    esac
  done
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=$((failed + 1)); done
echo "done failed=$failed" >> "$out/runs.log"
[ "$failed" -eq 0 ]
