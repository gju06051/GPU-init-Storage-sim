#!/usr/bin/env bash
# The 2026-10-13 gap probes in the simulator on the canonical A100 config, to compare with the A100
# (a100/gap_probes_a100.sh): BaM's hit path on a preloaded cache (cache_bench --mode=probe, BaM without
# its statistics counters), loads next to atomics and compare-and-swap alone (atomic_probe), and what
# one PTX instruction costs (ubench/memory_order/inst_lat), each its own process, in the background.
#
#   make -C gpu_emulator BUILD=build/sim_nostats BAM_PATCHES="$(echo bam_emu/patches/*.patch) \
#     bam_emu/patches/experiments/no_stats.patch" build/sim_nostats/simcb/cache_bench
#   make -C gpu_emulator BUILD=build/sim build/sim/simprobe/atomic_probe
#   ARCH=80 AccelSim2-GIDS/gids/ubench/memory_order/build.sh --sim     # inst_lat_sim
#   gpu_emulator/a100/gap_probes_sim.sh OUT_DIR [SIM_BUILD] ["-opt v;-opt2 v"]
#
# Environment: PARTS (default "hit atomic inst"), CELLS (hit cells, default all). OUT_DIR/runs.log lists
# each run's exit code; "done" ends it.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=$(cd "$here/../.." && pwd)
R=${1:?output directory}
B=${2:-$T/AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim}
OPT=${3:-}
cfg=$T/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
CB=${CB:-$T/gpu_emulator/build/sim_nostats/simcb/cache_bench}
AP=${AP:-$T/gpu_emulator/build/sim/simprobe/atomic_probe}
IL=${IL:-$T/AccelSim2-GIDS/gids/ubench/memory_order/inst_lat_sim}
mkdir -p "$R"
R=$(cd "$R" && pwd)
[ ! -e "$R/runs.log" ] || { echo "refusing to overwrite an existing campaign: $R" >&2; exit 2; }
pids=()
run() {  # name, then the program and its arguments
  local name=$1 s rc=0
  shift
  s=$(date +%s)
  timeout 86400 bash "$T/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh" "$B" "$cfg" "$R/$name" ${OPT:+-o "$OPT"} -- "$@" || rc=$?
  echo "$name rc=$rc wall=$(( $(date +%s) - s ))s" >> "$R/runs.log"
  return "$rc"
}
# hit cells: <chase|indep>_p<1|32>_w<warps>, the benchmark hit probe's shapes (64 pages of 4 KiB)
cell_args() {
  local c=$1 chase spread warps
  chase=0; [ "${c%%_*}" = chase ] && chase=1
  spread=0; case "$c" in *_p32_*) spread=1 ;; esac
  warps=${c##*_w}
  local iters=64; [ "$warps" = 1 ] && iters=128
  echo "--preload --mode=probe --probe-warps=$warps --probe-spread=$spread --probe-chase=$chase --probe-iters=$iters" \
       "--probe-pages=64 --page=4096 --cache=64m --dataset=1g --queues=16 --qdepth=1024 --block=128 --passes=1" \
       "--timeout=172800" \
       "--out=$R/hit_$c/cache_bench.jsonl"
}
for part in ${PARTS:-hit atomic inst}; do
  case "$part" in
    hit)
      for c in ${CELLS:-indep_p1_w1 indep_p32_w1 chase_p32_w1 indep_p1_w352 indep_p32_w352 chase_p32_w352}; do
        mkdir -p "$R/hit_$c"
        # shellcheck disable=SC2046
        run "hit_$c" "$CB" $(cell_args "$c") &
        pids+=("$!")
      done ;;
    atomic)
      ops=ld,red,add,red_ld,red_ldsec,red_ldline,red_ldfar,add_ldsec,cas,cas_chain,cas_fail,pair_acqrel,pair_relaxed,red_fence
      for t in pages64 lines32 same; do
        mkdir -p "$R/atomic_${t}_l32" "$R/atomic_${t}_l1"
        run "atomic_${t}_l32" "$AP" --targets="$t" --ops="$ops" --lanes=32 --warps=1024 --iters=16 \
          --out="$R/atomic_${t}_l32/atomic.jsonl" &
        pids+=("$!")
        run "atomic_${t}_l1" "$AP" --targets="$t" --ops="$ops" --lanes=1 --warps=1024 --iters=64 \
          --out="$R/atomic_${t}_l1/atomic.jsonl" &
        pids+=("$!")
      done ;;
    inst)
      run inst_lat "$IL" &
      pids+=("$!") ;;
    *) echo "unknown PARTS entry: $part" >&2; exit 2 ;;
  esac
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=$((failed + 1)); done
echo "done failed=$failed" >> "$R/runs.log"
[ "$failed" -eq 0 ]
