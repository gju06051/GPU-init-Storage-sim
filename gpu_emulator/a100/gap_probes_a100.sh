#!/usr/bin/env bash
# The 2026-10-13 gap probes on the A100 (GPU 2 of the shared server), the counterpart of
# a100/gap_probes_sim.sh: what BaM's contended hit path, loads next to atomics, compare-and-swap and
# single PTX instructions cost there. Timing runs first, then Nsight Compute (--clock-control none,
# source counters) on BaM's hit path.
#
#   A100_GPU=2 gpu_emulator/a100/host.sh bash gpu_emulator/a100/gap_probes_a100.sh BUILD_DIR OUT_DIR
#
# BUILD_DIR holds the sm_80 builds: default/{cache_bench,atomic_probe} (BaM's default patches), nostats/,
# relrel/ (no_stats + hit_relaxed_release), relboth/ (+ hit_relaxed_acquire) cache_bench, and inst_lat
# (ubench/memory_order/inst_lat.cu). Every command first checks that no other process uses the GPU
# (host.sh's check, repeated; a busy GPU stops the campaign). OUT_DIR/campaign.log lists the steps.
# The ncu_fw step profiles single-thread and chain-bound framework kernels in direct mode (source counters:
# where the A100 spends the instructions the PTX does not show), from the 2026-10-09 validation's bundles
# with the checkout's sm_80 bam_workloads. The emu step runs the hit cells with the emulator running
# beside them (and stopped after the warm-up, --hit-only), hitprobe the benchmark's own hit probe
# (benchmarks/bam/hit_probe.py, the no_stats build) whose warm-pass times the 2026-10-12 hit cells took.
# Environment: STEPS (default "hit ladder atomic inst ncu ncu_fw"; also "emu hitprobe");
# FW_CASES restricts ncu_fw to a space-separated list of case names.
# FW_LAUNCH_COUNT defaults to one matching warm-pass launch per framework kernel
# (set to 0 for every invocation, potentially expensive for iterative workloads).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
B=$(cd "${1:?build directory}" && pwd)
R=${2:?output directory}
mkdir -p "$R"
R=$(cd "$R" && pwd)
[ ! -e "$R/campaign.log" ] || { echo "refusing to append a campaign to $R" >&2; exit 2; }
export CUDA_MODULE_LOADING=EAGER
log() { echo "$(date '+%F %T') $*" >> "$R/campaign.log"; }
gpu_free() {
  local busy
  local apps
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
  # Catch another user arriving during a measurement, and flag that last row.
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
CELLS="indep_p1_w1 indep_p32_w1 chase_p32_w1 indep_p1_w352 indep_p32_w352 chase_p32_w352"
log "start: builds $B, GPU $A100_GPU_UUID"
BENCH=$(cd "$here/../../benchmarks" 2>/dev/null && pwd || echo "$HOME/gids-a100/GPU-init-Storage-sim/benchmarks")
[ -d "$BENCH/results" ] || BENCH=$HOME/gids-a100/GPU-init-Storage-sim/benchmarks
FW="21_cuspatial_pip_join:pip_join:exclusive_scan_serial:a100_20261009_v_r1
29_cuml_onehot_tfidf:tfidf:exclusive_scan_serial:a100_20261009_v_r1
12_cudf_sort:sort_gather:sort_scan:a100_20261009_v_r1
17_cugraph_louvain_modularity:louvain_level0:modularity_finish:a100_20261009_v_r1
30_cuspatial_linestring_trajectory:trajectory:trajectory_stats:a100_20261009_v_r1
22_dataframe_query:single:q1_finish:a100_20261009_v_r1
19_cuml_pca_scaler:scaler:reduce_partials:a100_20261009_v_r1
90_bam_hit_probe:indep_p32_w1_sw:hit_probe_sw:a100_20261009_v1011_nostats_r3"
for step in ${STEPS:-hit ladder atomic inst ncu ncu_fw}; do
  case "$step" in
    hit)  # BaM's hit path by build: counters off, release relaxed, acquire relaxed too, counters on
      for v in nostats relrel relboth default; do
        for c in $CELLS; do
          # shellcheck disable=SC2046
          cmd "hit_$v" "$B/$v/cache_bench" $(cell_args "$c") --passes=3 --label="$c" --out="$R/hit_$v.jsonl"
        done
      done ;;
    ladder)  # where the 32-page shape saturates (counters off)
      for w in 1 2 4 8 16 32 48 64 96 128 192 256 352 512 768 1024; do
        for s in p32 p1; do
          # shellcheck disable=SC2046
          cmd ladder "$B/nostats/cache_bench" $(cell_args "indep_${s}_w$w") --passes=3 --label="indep_${s}_w$w" \
            --out="$R/ladder_nostats.jsonl"
        done
      done ;;
    atomic)  # loads next to atomics, compare-and-swap alone, BaM's page-group pair
      ops=ld,red,add,red_ld,red_ldsec,red_ldline,red_ldfar,add_ldsec,cas,cas_chain,cas_fail,pair_acqrel,pair_relaxed,red_fence
      cmd atomic "$B/default/atomic_probe" --targets=pages64,lines32,same --ops="$ops" --lanes=32 --warps=64,1024 \
        --iters=64 --out="$R/atomic.jsonl"
      cmd atomic "$B/default/atomic_probe" --targets=pages64,lines32,same --ops="$ops" --lanes=1 --warps=64,1024,6912 \
        --iters=128 --out="$R/atomic.jsonl" ;;
    inst)
      cmd inst_lat "$B/inst_lat" --lat-iters=256 --tp-iters=64 ;;
    ncu)  # source counters (stall reasons per SASS instruction) and the full set on BaM's hit path
      for c in indep_p32_w352 indep_p32_w1 indep_p1_w352; do
        # shellcheck disable=SC2046
        cmd ncu python3 "$here/../profiling/profile.py" ncu --gpu "$A100_GPU_UUID" --clock none --set full \
          --kernel regex:probe_kernel --cache-control none --out "$R/ncu" --append --name "hit_nostats_$c" -- \
          "$B/nostats/cache_bench" $(cell_args "$c") --passes=1
      done ;;
    emu)  # the same cells with the emulator on 2 SMs beside them: warm-up through it, then measured passes
      for c in indep_p1_w1 indep_p1_w352 indep_p32_w352 chase_p32_w352; do
        args=$(cell_args "$c" | sed 's/--preload //')
        # shellcheck disable=SC2086
        cmd emu "$B/nostats/cache_bench" $args --passes=3 --label="$c" --out="$R/emu_running.jsonl"
        # shellcheck disable=SC2086
        cmd emu "$B/nostats/cache_bench" $args --hit-only --passes=3 --label="$c" --out="$R/emu_stopped.jsonl"
      done ;;
    hitprobe)  # the benchmark's hit probe (real BaM against the emulated SSD), as the 2026-10-12 hit cells
      cmd hitprobe python3 "$BENCH/bam/hit_probe.py" --gpu "$A100_GPU_UUID" --skip-gids --modes bam \
        --variants chase_p32_w352,indep_p32_w352,indep_p1_w352,indep_p1_w1 \
        --ubench-binary "$BENCH/build_no_stats/ubench/bam_workloads" --label gap3_recheck ;;
    ncu_fw)
      mkdir -p "$R/ncu_fw/program_out"
      for spec in $FW; do
        IFS=: read -r case variant kernel label <<< "$spec"
        if [ -n "${FW_CASES:-}" ] && [[ " $FW_CASES " != *" $case "* ]]; then continue; fi
        if [ "$case" = 90_bam_hit_probe ]; then
          bdir=$(ls -d "$BENCH"/results/$case/*_"$label"/ubench/bundle_"$variant" 2>/dev/null | tail -1 || true)
        else
          bdir=$(ls -d "$BENCH"/results/$case/ubench/*_"$label"/bundle_"$variant" 2>/dev/null | tail -1 || true)
        fi
        [ -n "$bdir" ] || { log "ncu_fw $case $variant: no bundle; stopping"; exit 2; }
        cmd ncu_fw python3 "$here/../profiling/profile.py" ncu --gpu "$A100_GPU_UUID" --clock none --section SourceCounters \
          --replay application --cache-control none --nvtx-include "direct pass 1/" --kernel "regex:$kernel" \
          --launch-count "${FW_LAUNCH_COUNT:-1}" \
          --out "$R/ncu_fw" --append --name "${case}_${variant}_$kernel" --timeout 3600 -- \
          "$BENCH/build/ubench/bam_workloads" --bundle="$bdir" --out="$R/ncu_fw/program_out" --mode=direct --passes=2 \
          --page=4096 --cache=67108864 --queues=16 --qdepth=1024 --block=128 --timeout=600 --grid-sms=106
      done ;;
    *) log "unknown step: $step"; exit 2 ;;
  esac
done
log done
