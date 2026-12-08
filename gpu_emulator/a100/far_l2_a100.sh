#!/usr/bin/env bash
# The 2026-10-26 far-L2 probes on the A100 (the one GPU host.sh names; GPU 1 of the shared server since
# 2026-10-26): why warps on the L2 half away from contended lines run several times slower than the near
# half's, which sets the time of BaM's contended hit path. Steps:
#   env     env_probe (SM clock, time slicing), first and again last
#   l2map   l2_map on every SM: which SMs share an L2 half on this GPU (its own floorsweeping)
#   home    one warp per SM, one dependent add at a time: which half holds the targets at 0/8/16/24 KiB
#   matrix  three target layouts x ten operations x two launch shapes (BaM's probe: 352 warps in 128-thread
#           CTAs; the 2026-10-13 atomic campaign: 1,024 warps in 256) x two placements (0 and 8 KiB);
#           one issuing lane per warp for a subset
#   ladder  the same layouts over 32..1,024 warps for four operations
#   hit     BaM's hit path (cache_bench --mode=probe): counters off, release relaxed, both relaxed; 3 runs each
#   ncu     L2 fabric and atomic-input counters of a few cells, one cell (its measured launch) per run
#   gap     bam64's pair_gap_weak in BaM's probe shape with GAPS cycles (default 0 250 500 1000 2000 4000 8000)
#           between the slot's value and the release, where BaM's hit path reads the page, and
#           pair_acqrel_weak as the control; three processes each, the gaps in turn (2026-10-27; not a default
#           step: STEPS="env l2map home gap env")
#   page    bam64's pair_page_weak (BaM's read of the page where pair_gap_weak spins) and pair_acqrel_weak in
#           BaM's probe shape, then BaM's hit cell with and without that read (nostats, nopage); three processes
#           each, in turn (2026-10-28; not a default step: STEPS="env l2map home page env")
#
#   A100_GPU=1 gpu_emulator/a100/host.sh bash gpu_emulator/a100/far_l2_a100.sh BUILD_DIR OUT_DIR
#
# BUILD_DIR comes from far_l2_build.sh. Every command first checks that no other process uses the GPU, and
# again after it (a busy GPU then makes the last measurement suspect and stops the campaign);
# OUT_DIR/campaign.log lists the steps. STEPS selects steps (default: env l2map home matrix ladder hit ncu env).
set -euo pipefail
B=$(cd "${1:?build directory}" && pwd)
R=${2:?output directory}
: "${A100_GPU_UUID:?run under gpu_emulator/a100/host.sh}"
mkdir -p "$R"
R=$(cd "$R" && pwd)
[ ! -e "$R/campaign.log" ] || { echo "refusing to append a campaign to $R" >&2; exit 2; }
export CUDA_MODULE_LOADING=EAGER
log() { echo "$(date '+%F %T') $*" >> "$R/campaign.log"; }
gpu_free() {
  local apps busy
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader) || {
    log "GPU query failed; stopping"; exit 3;
  }
  busy=$(grep -F "$A100_GPU_UUID" <<< "$apps" || true)
  [ -z "$busy" ] && return 0
  log "GPU busy, stopping: $busy"
  exit 3
}
cmd() {  # label, then the command
  local label=$1 s rc=0
  shift
  gpu_free
  s=$(date +%s)
  "$@" >> "$R/$label.out" 2>> "$R/$label.err" || rc=$?
  log "$label rc=$rc wall=$(( $(date +%s) - s ))s: $*"
  [ "$rc" -eq 0 ] || exit "$rc"
  log "checking GPU after $label (a busy result makes this last measurement suspect)"
  gpu_free
}
cell_args() {  # <chase|indep>_p<1|32>_w<warps>: the benchmark hit probe's shapes, 64 pages of 4 KiB
  local c=$1 chase=0 spread=0 warps iters=64
  [ "${c%%_*}" = chase ] && chase=1
  case "$c" in *_p32_*) spread=1 ;; esac
  warps=${c##*_w}
  [ "$warps" -le 32 ] && iters=128
  echo "--preload --mode=probe --probe-warps=$warps --probe-spread=$spread --probe-chase=$chase --probe-iters=$iters" \
       "--probe-pages=64 --page=4096 --cache=64m --dataset=1g --queues=16 --qdepth=1024 --block=128"
}
AP=$B/default/atomic_probe
OPS=red,add,add_dep,add_ldsec,acq_ldsec,acq_ldsec_weak,pair_acqrel,pair_acqrel_weak,pair_relaxed,ld
log "start: builds $B, GPU $A100_GPU_UUID ($(nvidia-smi -i "$A100_GPU_UUID" --query-gpu=index,pci.bus_id \
  --format=csv,noheader))"
for step in ${STEPS:-env l2map home matrix ladder hit ncu env}; do
  case "$step" in
    env)
      cmd env "$B/default/env_probe" --out="$R/env.jsonl" --label="far_l2" ;;
    l2map)  # L2 hit latency of 1,024 lines from every SM (ld.global.cg chase): the two halves' SMs
      cmd l2map "$B/l2map_gpu" --all-sms --dump ;;
    home)  # low contention: per SM, the latency of a dependent atomic shows the targets' half
      cmd home "$AP" --targets=pages64,bam64,lines32 --ops=add_dep --lanes=1 --warps=108 --block=32 --iters=256 \
        --offsets-kb=0,8,16,24 --out="$R/home.jsonl" --label=home ;;
    matrix)
      cmd matrix "$AP" --targets=pages64,bam64,lines32 --ops="$OPS" --lanes=32 --warps=352 --block=128 --iters=64 \
        --offsets-kb=0,8 --out="$R/matrix.jsonl" --label=w352_b128
      cmd matrix "$AP" --targets=pages64,bam64,lines32 --ops="$OPS" --lanes=32 --warps=1024 --block=256 --iters=64 \
        --offsets-kb=0,8 --out="$R/matrix.jsonl" --label=w1024_b256
      cmd matrix "$AP" --targets=pages64,bam64 --ops=red,add,add_dep,pair_acqrel,pair_acqrel_weak --lanes=1 \
        --warps=352 --block=128 --iters=256 --offsets-kb=0,8 --out="$R/matrix.jsonl" --label=w352_b128
      cmd matrix "$AP" --targets=pages64,bam64 --ops=red,add,add_dep,pair_acqrel,pair_acqrel_weak --lanes=1 \
        --warps=1024 --block=256 --iters=256 --offsets-kb=0,8 --out="$R/matrix.jsonl" --label=w1024_b256 ;;
    ladder)
      cmd ladder "$AP" --targets=bam64,pages64,lines32 --ops=red,add,add_dep,pair_acqrel_weak --lanes=32 \
        --warps=32,64,96,128,192,256,352,512,768,1024 --block=128 --iters=64 --offsets-kb=0,8 \
        --out="$R/ladder.jsonl" --label=ladder_b128 ;;
    hit)  # three runs of each cell: every process places BaM's page states anew
      for v in nostats relrel relboth; do
        for c in indep_p32_w352 chase_p32_w352 indep_p1_w352 indep_p32_w1; do
          for r in 1 2 3; do
            # shellcheck disable=SC2046
            cmd "hit_$v" "$B/$v/cache_bench" $(cell_args "$c") --passes=3 --label="${c}_r$r" --out="$R/hit_$v.jsonl"
          done
        done
      done ;;
    ncu)  # the measured launch of one cell per run (launch 0 is its warm-up)
      mkdir -p "$R/ncu"
      metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,lts__cycles_elapsed.avg
      metrics+=,lts__t_requests_srcunit_tex_op_atom_dot_alu.sum,lts__t_sectors_srcunit_tex_op_atom_dot_alu.sum
      metrics+=,lts__t_requests_srcunit_tex_op_red.sum,lts__t_sectors_srcunit_tex_op_red.sum
      metrics+=,lts__t_requests_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_read.sum
      metrics+=,lts__t_requests_srcunit_ltcfabric.sum,lts__t_sectors_srcunit_ltcfabric.sum
      metrics+=,lts__t_sectors_srcunit_ltcfabric.max,lts__d_atomic_input_cycles_active.sum
      metrics+=,lts__d_atomic_input_cycles_active.max,lts__t_sectors_srcunit_tex.max
      for cell in bam64:pair_acqrel_weak:352:128:0 bam64:pair_acqrel_weak:352:128:8 bam64:pair_acqrel:352:128:0 \
                  bam64:red:352:128:0 bam64:add_dep:352:128:0 pages64:add:1024:256:0 pages64:pair_acqrel:1024:256:0 \
                  lines32:add:1024:256:0 lines32:pair_acqrel:1024:256:0; do
        IFS=: read -r tgt op w blk off <<< "$cell"
        cmd ncu "${NCU:?NCU: run under host.sh}" --force-overwrite --export "$R/ncu/${tgt}_${op}_w${w}_off$off" \
          --kernel-name regex:atomic_kernel --launch-skip 1 --launch-count 1 --clock-control none \
          --cache-control none --metrics "$metrics" \
          "$AP" --targets="$tgt" --ops="$op" --lanes=32 --warps="$w" --block="$blk" --iters=64 --offsets-kb="$off" \
          --records=0 --out="$R/ncu/cells.jsonl" --label=ncu
      done ;;
    gap)
      for r in 1 2 3; do
        cmd gap "$AP" --targets=bam64 --ops=pair_acqrel_weak --lanes=32 --warps=352 --block=128 --iters=64 \
          --offsets-kb=0,8 --out="$R/gap.jsonl" --label="ctl_r$r"
        for g in ${GAPS:-0 250 500 1000 2000 4000 8000}; do
          cmd gap "$AP" --targets=bam64 --ops=pair_gap_weak --gap-cycles="$g" --lanes=32 --warps=352 --block=128 \
            --iters=64 --offsets-kb=0,8 --out="$R/gap.jsonl" --label="g${g}_r$r"
        done
      done ;;
    page)
      for r in 1 2 3; do
        cmd page "$AP" --targets=bam64 --ops=pair_acqrel_weak --lanes=32 --warps=352 --block=128 --iters=64 \
          --offsets-kb=0,8 --out="$R/page.jsonl" --label="ctl_r$r"
        cmd page "$AP" --targets=bam64 --ops=pair_page_weak --lanes=32 --warps=352 --block=128 --iters=64 \
          --offsets-kb=0,8 --out="$R/page.jsonl" --label="page_r$r"
        for v in nostats nopage; do
          # shellcheck disable=SC2046
          cmd "hit_$v" "$B/$v/cache_bench" $(cell_args indep_p32_w352) --passes=3 --label="indep_p32_w352_r$r" \
            --out="$R/hit_$v.jsonl"
        done
      done ;;
    *) log "unknown step $step"; exit 2 ;;
  esac
done
log "done"
