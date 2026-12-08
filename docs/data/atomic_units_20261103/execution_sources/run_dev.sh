#!/usr/bin/env bash
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
# 2026-11-03: the snapshot's other BaM device-code rows (the hit probe's one-warp cell, BaM's block at low load and
# with one thread, queue_bench with one lane and one warp: the rows analyze_validation.py and analyze_bam_device.py
# read from --device-dir) with the refitted atomic units; binaries and arguments as groupfence_20261102's
# run_dev.sh and run_dev_extra.sh. Then its_probe and the config probes (sim_config_ubench.py), whose atomics and
# fences see the units too.
T="$checkout"
R=$T/gpu_emulator/results/atomfit_20261103
D=$R/dev
sim=$T/AccelSim2-GIDS/gpu-simulator/build/atomfit/gpgpu-sim
cfg=$T/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
vm=$T/AccelSim2-GIDS/gids/configs/vm/ampere_a100.vm.config
OPT="-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700"
BLK=$T/gpu_emulator/build/sim/simbam/block
QB=$T/gpu_emulator/build/sim/simqb/queue_bench
ITS=$T/AccelSim2-GIDS/gids/ubench/its/its_sim
export CUDA_VISIBLE_DEVICES=
mkdir -p $D $R/its
blk() {  # name profile data threads blk_size pages
  ( export GPU_UBENCH_SSD_PROFILE=$2 GPU_UBENCH_SSD_DATA=$3 GPU_UBENCH_SSD_QUEUES=1024
    s=$(date +%s)
    timeout 28800 nice -n 10 bash $T/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh $sim $cfg $D/$1 -o "$OPT" -- $BLK \
      --threads=$4 --page_size=512 --num_blks=2097152 --num_queues=128 --queue_depth=1024 --random=true --n_ctrls=1 \
      --blk_size=$5 --reqs=16 --pages=$6 --gpu=0
    echo "$1 rc=$? wall=$(( $(date +%s) - s ))s" >> $D/runs.log )
}
hit() {
  ( export GPU_UBENCH_SSD_PROFILE=optane GPU_UBENCH_SSD_QUEUES=1024
    mkdir -p $D/hit/out; s=$(date +%s)
    nice -n 10 bash $T/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh $sim $cfg $D/hit -o "$OPT" -- \
      $T/benchmarks/build_simdev/simdev/bam_workloads \
      --bundle=$T/benchmarks/results/90_bam_hit_probe/20261010T235950Z_v108calibns_20261011/gids/bundle_chase_p1_w1 \
      --out=$D/hit/out --mode=bam --passes=2 --page=4096 --cache=67108864 --queues=16 --qdepth=1024 --block=128
    echo "hit rc=$? wall=$(( $(date +%s) - s ))s" >> $D/runs.log )
}
qb() {
  s=$(date +%s)
  timeout 14400 nice -n 10 bash $T/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh $sim $cfg $D/$1 -o "$OPT" -- $QB \
    --ssd=custom --lat-ns=0 --miops=0 --ps-per-byte=0 --io=4096 --path=raw --data=none --verify=0 --emu-sms=6 \
    --threads=$2 --reqs=8 --trace-every=1 --trace-csv=$D/$1/trace.csv --label=$1 --timeout=14000
  echo "$1 rc=$? wall=$(( $(date +%s) - s ))s" >> $D/runs.log
}
its() {
  s=$(date +%s)
  nice -n 10 bash $T/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh $sim $cfg $R/its/atomfit -- $ITS
  echo "its rc=$? wall=$(( $(date +%s) - s ))s" >> $D/runs.log
}
hit &
blk blk512_ideal_t32_r16 ideal none 32 32 32 &
blk blk512_optane_t32_r16 optane pattern 32 32 32 &
blk blk512_ideal_t1024_r16 ideal none 1024 64 1024 &
blk blk512_optane_t1024_r16 optane pattern 1024 64 1024 &
blk blk512_ideal_t1_r16 ideal none 1 1 32 &
qb qb_lane1 1 &
qb qb_warp1q32 32 &
its &
nice -n 10 python3 $T/gpu_emulator/a100/sim_config_ubench.py --build $sim --config $cfg --vm-profile $vm \
  --out $R/sim_cfg --jobs 6 > $R/sim_cfg.log 2>&1 &
wait
echo done >> $D/runs.log
