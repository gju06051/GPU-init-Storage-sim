#!/usr/bin/env bash
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
# 2026-11-03: atomic_probe's 4,096-line target (spread), 32 lanes, 1,024 warps, at 16 and 32 atomics a thread, for
# the miss costs of the atomic units scaled by S from 66d8a40's (red 1.6, returning 2.9, compare-and-swap 5.8), with
# the hit cost 1.30. The difference of the two launches is the per-operation time without the launch, start and
# drain. The probe is built from 66d8a40's source (its PTX equals the m13 runs'). Main af4e57b, canonical config.
set -u
T="$checkout"
R=$T/gpu_emulator/results/atomfit_20261103
sim=$T/AccelSim2-GIDS/gpu-simulator/build/atomfit/gpgpu-sim
cfg=$T/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
AP=$R/atomic_probe_66d8a40
export CUDA_VISIBLE_DEVICES=
one() {  # scale iters
  local s=$1 it=$2 run=$R/miss/s$1_i$2 t0
  local red ret cas
  red=$(python3 -c "print(round(1.6*$s, 4))"); ret=$(python3 -c "print(round(2.9*$s, 4))")
  cas=$(python3 -c "print(round(5.8*$s, 4))")
  t0=$(date +%s)
  nice -n 10 bash $T/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh $sim $cfg $run \
    -o "-gpgpu_atomic_cost_hit 1.3;-gpgpu_atomic_cost_red $red;-gpgpu_atomic_cost_ret $ret;-gpgpu_atomic_cost_cas $cas" \
    -- $AP --targets=spread --ops=red,add,cas --lanes=32 --warps=1024 --iters=$it --out=$run/atomic.jsonl
  echo "s$s i$it rc=$? wall=$(( $(date +%s) - t0 ))s" >> $R/miss/runs.log
}
mkdir -p $R/miss
for s in 1.0 1.15 1.3 1.45; do
  for it in 16 32; do one $s $it & done
done
wait
echo done >> $R/miss/runs.log
