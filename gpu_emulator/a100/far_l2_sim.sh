#!/usr/bin/env bash
# The simulator side of the 2026-10-26 far-L2 probes (a100/far_l2_a100.sh) on the canonical A100 config:
# atomic_probe cells and BaM's hit cells, each its own process in the background, with optional extra
# config lines (e.g. "-gpgpu_l2_numa_copy_serialize 130").
#
#   make -C gpu_emulator BUILD=build/sim build/sim/simprobe/atomic_probe
#   make -C gpu_emulator BUILD=build/sim_nostats BAM_PATCHES="$(echo bam_emu/patches/*.patch) \
#     bam_emu/patches/experiments/no_stats.patch" build/sim_nostats/simcb/cache_bench
#   gpu_emulator/a100/far_l2_sim.sh OUT_DIR [SIM_BUILD] ["-opt v;-opt2 v"]
#
# CELLS lists the runs: <target>:<op>:<warps>:<block>[:<lanes>[:<gap>]] for atomic_probe (32 lanes unless given,
# pair_gap_weak's --gap-cycles, ITERS iterations, default 16, targets at 0 and 8 KiB in one process),
# hit_<chase|indep>_p<1|32>_w<warps> for
# cache_bench (as gap_probes_sim.sh). AP and CB select the binaries. OUT_DIR/runs.log gets each run's exit
# code, then "done".
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=$(cd "$here/../.." && pwd)
R=${1:?output directory}
B=${2:-$T/AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim}
OPT=${3:-}
cfg=$T/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
AP=${AP:-$T/gpu_emulator/build/sim/simprobe/atomic_probe}
CB=${CB:-$T/gpu_emulator/build/sim_nostats/simcb/cache_bench}
CELLS=${CELLS:-"bam64:pair_acqrel_weak:352:128 bam64:acq_ldsec_weak:352:128 bam64:pair_acqrel:352:128
bam64:red:352:128 bam64:add_dep:352:128 pages64:pair_acqrel_weak:352:128 lines32:pair_acqrel_weak:352:128"}
mkdir -p "$R"
R=$(cd "$R" && pwd)
[ ! -e "$R/runs.log" ] || { echo "refusing to overwrite an existing campaign: $R" >&2; exit 2; }
pids=()
run() {  # name, then the program and its arguments
  local name=$1 s rc=0
  shift
  s=$(date +%s)
  timeout 172800 bash "$T/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh" "$B" "$cfg" "$R/$name" ${OPT:+-o "$OPT"} \
    -- "$@" || rc=$?
  echo "$name rc=$rc wall=$(( $(date +%s) - s ))s" >> "$R/runs.log"
  return "$rc"
}
for c in $CELLS; do
  case "$c" in
    hit_*)
      cell=${c#hit_} chase=0 spread=0 iters=64
      [ "${cell%%_*}" = chase ] && chase=1
      case "$cell" in *_p32_*) spread=1 ;; esac
      warps=${cell##*_w}
      [ "$warps" -le 32 ] && iters=128
      mkdir -p "$R/$c"
      run "$c" "$CB" --preload --mode=probe --probe-warps="$warps" --probe-spread="$spread" --probe-chase="$chase" \
        --probe-iters="$iters" --probe-pages=64 --page=4096 --cache=64m --dataset=1g --queues=16 --qdepth=1024 \
        --block=128 --passes=1 --timeout=172800 --out="$R/$c/cache_bench.jsonl" &
      pids+=("$!") ;;
    *)
      IFS=: read -r tgt op w blk ln gap <<< "$c"
      name=${tgt}_${op}_w${w}_b$blk${ln:+_l$ln}${gap:+_g$gap}
      mkdir -p "$R/$name"
      run "$name" "$AP" --targets="$tgt" --ops="$op" --lanes="${ln:-32}" --warps="$w" --block="$blk" --iters="${ITERS:-16}" \
        ${gap:+--gap-cycles="$gap"} \
        --offsets-kb=0,8 --out="$R/$name/atomic.jsonl" --label=sim &
      pids+=("$!") ;;
  esac
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=$((failed + 1)); done
echo "done failed=$failed" >> "$R/runs.log"
[ "$failed" -eq 0 ]
