#!/usr/bin/env bash
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
# 2026-11-03: the 4,096-line target (spread), 32 lanes, at 1,024, 4,096 and 6,912 warps, with the costs the A100's
# saturated rates give (hit 1.30; a reduction 2.1, a returning atomic 2.9, a compare-and-swap 5.8 on another line):
# two launch lengths each, whose difference is the per-operation time. Probe and build as run_miss.sh.
set -u
T="$checkout"
R=$T/gpu_emulator/results/atomfit_20261103
sim=$T/AccelSim2-GIDS/gpu-simulator/build/atomfit/gpgpu-sim
cfg=$T/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
AP=$R/atomic_probe_66d8a40
COST="-gpgpu_atomic_cost_hit 1.3;-gpgpu_atomic_cost_red 2.1;-gpgpu_atomic_cost_ret 2.9;-gpgpu_atomic_cost_cas 5.8"
export CUDA_VISIBLE_DEVICES=
one() {  # warps iters
  local run=$R/sat/w$1_i$2 t0
  t0=$(date +%s)
  nice -n 10 bash $T/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh $sim $cfg $run -o "$COST" \
    -- $AP --targets=spread --ops=red,add,cas --lanes=32 --warps=$1 --iters=$2 --out=$run/atomic.jsonl
  echo "w$1 i$2 rc=$? wall=$(( $(date +%s) - t0 ))s" >> $R/sat/runs.log
}
mkdir -p $R/sat
one 1024 16 & one 1024 32 &
one 4096 8 & one 4096 16 &
one 6912 8 & one 6912 16 &
wait
echo done >> $R/sat/runs.log
