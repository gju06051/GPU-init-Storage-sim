#!/usr/bin/env bash
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
# After chain.sh: rerun, one at a time, the runs whose stdout.log printed two kernel launches as one statistics block
# ("kernel_launch_uid = 1 2"). GPGPU-Sim prints a kernel's statistics at the host thread's next request; with two
# simulations (a host and a simulation thread each) on two CPUs the host thread sometimes asks before the simulation
# thread has flagged the finished kernel, and the next launch's statistics come out with it. Cycles are unaffected
# (the block holds both launches); host replay needs each launch's own block. One simulation at a time gives each
# thread a CPU, as in the 11-03 runs. The first runs move to merged_stats/.
set -u
ROOT="$checkout"
L=valid_storepath_20261130
R=$ROOT/gpu_emulator/results/$L
SIM=$ROOT/AccelSim2-GIDS/gpu-simulator/build/$L/gpgpu-sim
CFG=$ROOT/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
PROBE=$ROOT/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh
OPT="-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700"
M=$R/merged_stats
for v in $(env | grep -o '^\(GIDS\|GPU_UBENCH\)_[A-Za-z0-9_]*'); do unset "$v"; done
export CUDA_VISIBLE_DEVICES=
log() { echo "$(date '+%F %T') fix: $*" >> "$R/chain.log"; }
merged() { grep -qE '^kernel_launch_uid = [0-9]+ [0-9]+' "$1"; }
echo $$ > "$R/fix.pid"
while ! grep -q "chain exit" "$R/chain.log"; do sleep 300; done
kill -0 "$(cat $R/chain.pid)" 2>/dev/null && { log "chain still running, stop"; exit 1; }
mkdir -p $M/simdev $M/direct $M/cells
log "start, cpus $(taskset -pc $$ | sed 's/.*: //')"

# B: device-code variants
V=""
for d in $ROOT/gpu_emulator/results/simdev_$L/*/; do
  merged "$d/stdout.log" || continue
  n=$(basename "$d"); V="${V:+$V,}${n/__//}"; mv "$d" $M/simdev/
done
if [ -n "$V" ]; then
  log "B reruns $V"
  ( cd $ROOT && python3 gpu_emulator/a100/run_simdev_frameworks.py --label simdev_$L --build $SIM --config $CFG \
      --opts "$OPT" --jobs 1 --timeout 345600 --variants $V ) > $R/simdev_fix.log 2>&1
  log "B reruns end rc=$?"
fi

# A: direct variants (the case folder keeps its other variants; the rerun gets a folder of its own)
for f in $ROOT/benchmarks/results/*/gids/*_$L/*_direct/raw/*/*/*/stdout.log; do
  merged "$f" || continue
  vd=${f%%/raw/*}; case_dir=${vd%/*}; case=$(basename $(dirname $(dirname $case_dir))); variant=$(basename $vd); variant=${variant%_direct}
  mkdir -p $M/direct/$case; mv "$vd" $M/direct/$case/
  log "A rerun $case/$variant"
  ( cd $ROOT && python3 benchmarks/bam/run_gids.py $case --variants $variant --execution legacy --modes direct \
      --binary benchmarks/build_validation/gids/bam_workloads --gpgpusim-config $CFG --grid-sms 106 \
      --gpgpu-build $SIM --timeout 172800 --jobs 1 --no-current --label $L ) >> $R/direct_fix.log 2>&1
  log "A rerun end rc=$?"
done

# D: atomic cells
COST="-gpgpu_atomic_cost_hit 1.3;-gpgpu_atomic_cost_red 2.1;-gpgpu_atomic_cost_ret 2.9;-gpgpu_atomic_cost_cas 5.8"
for d in $R/cells/*/; do
  merged "$d/stdout.log" || continue
  n=$(basename "$d"); t=${n%_l*}; lanes=${n##*_l}
  if [ "$lanes" = 1 ]; then warps=1024,6912; iters=64; else warps=1024; iters=16; fi
  mv "$d" $M/cells/
  log "D rerun $n"; t0=$(date +%s)
  bash $PROBE $SIM $CFG $R/cells/$n -o "$COST" -- $R/atomic_probe_66d8a40 --targets=$t --ops=red,add,cas --lanes=$lanes \
    --warps=$warps --iters=$iters --out=$R/cells/$n/atomic.jsonl
  echo "$n rc=$? wall=$(( $(date +%s) - t0 ))s (rerun)" >> $R/cells/runs.log
done
log "done"
