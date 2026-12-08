#!/usr/bin/env bash
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
# 2026-11-03: the README's 40 atomic conditions (docs/a100_gaps_20261013.md: BaM's page states, pages64, and 32
# adjacent lines; one lane and 32 lanes; ten operations, 1,024 warps) again, on the refitted canonical config
# (launch latency 0, the refitted atomic units), with gap3's experimental options off (base) and with
# -gpgpu_atom_nonblocking 1 and -gpgpu_atomic_cost_load 1 or 1.5. The probe is gap3's simulator binary
# (sha256 15c850c3..., gpu_emulator/build/sim/simprobe/atomic_probe of 2026-10-14). The 32-lane operations run in
# three processes a target, each operation after its own one-atomic warm-up launch, as gap3's partitions.
set -u
T="$checkout"
R=$T/gpu_emulator/results/atomfit_20261103
sim=$T/AccelSim2-GIDS/gpu-simulator/build/atomfit/gpgpu-sim
cfg=$T/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
AP=$R/atomic_probe_gap3
export CUDA_VISIBLE_DEVICES=
one() {  # model target lanes part ops
  local model=$1 run=$R/gap/$1/$2_l$3$4 iters=16 t0 opt=""
  [ "$3" = 1 ] && iters=64
  case $model in
    load1) opt="-gpgpu_atomic_cost_load 1;-gpgpu_atom_nonblocking 1" ;;
    load1.5) opt="-gpgpu_atomic_cost_load 1.5;-gpgpu_atom_nonblocking 1" ;;
  esac
  t0=$(date +%s)
  nice -n 10 bash $T/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh $sim $cfg $run ${opt:+-o "$opt"} -- $AP \
    --targets=$2 --ops=$5 --lanes=$3 --warps=1024 --iters=$iters --out=$run/atomic.jsonl
  echo "$model $2_l$3$4 rc=$? wall=$(( $(date +%s) - t0 ))s" >> $R/gap/runs.log
}
ALL=red,red_ld,red_ldsec,red_ldline,red_ldfar,add_ldsec,cas,cas_chain,pair_acqrel,pair_relaxed
mkdir -p $R/gap
for model in ${MODELS:-base load1 load1.5}; do
  for t in pages64 lines32; do
    one $model $t 1 "" $ALL &
    one $model $t 32 _part0 red,red_ld,red_ldsec,red_ldline,red_ldfar &
    one $model $t 32 _part1 add_ldsec,cas,cas_chain &
    one $model $t 32 _part2 pair_acqrel,pair_relaxed &
  done
done
wait
echo done >> $R/gap/runs.log
