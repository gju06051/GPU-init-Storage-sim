#!/usr/bin/env bash
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
# 2026-11-03: atomic_probe's contended targets (one word, one sector, a word in each sector of a line, 8 and 32
# adjacent lines) with the refitted costs: reductions, returning adds and compare-and-swap; one lane a warp at 1,024
# and 6,912 warps (64 atomics a thread), 32 lanes at 1,024 warps (16). Each measured launch follows a one-atomic
# warm-up launch of the same operation; their difference is the per-operation time. Probe and build as run_miss.sh.
set -u
T="$checkout"
R=$T/gpu_emulator/results/atomfit_20261103
sim=$T/AccelSim2-GIDS/gpu-simulator/build/atomfit/gpgpu-sim
cfg=${CFG:-$T/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config}
AP=$R/atomic_probe_66d8a40
COST=${COST-"-gpgpu_atomic_cost_hit 1.3;-gpgpu_atomic_cost_red 2.1;-gpgpu_atomic_cost_ret 2.9;-gpgpu_atomic_cost_cas 5.8"}
OUT=${OUT:-$R/cells}
export CUDA_VISIBLE_DEVICES=
one() {  # target lanes warps iters
  local run=$OUT/$1_l$2 t0
  t0=$(date +%s)
  nice -n 10 bash $T/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh $sim $cfg $run ${COST:+-o "$COST"} \
    -- $AP --targets=$1 --ops=red,add,cas --lanes=$2 --warps=$3 --iters=$4 --out=$run/atomic.jsonl
  echo "$1_l$2 rc=$? wall=$(( $(date +%s) - t0 ))s" >> $OUT/runs.log
}
mkdir -p $OUT
for t in same sector line lines8 lines32; do
  one $t 1 1024,6912 64 &
  one $t 32 1024 16 &
done
wait
echo done >> $OUT/runs.log
