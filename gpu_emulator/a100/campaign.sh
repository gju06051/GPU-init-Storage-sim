#!/usr/bin/env bash
# The A100 campaign of docs/a100_measurement_plan.md on one GPU of the shared
# gpu1 server. Every step runs through host.sh (home-directory toolchain,
# only $A100_GPU visible, refused while another process uses it), one at a
# time, into results/<campaign>/<step>/ with <step>.log next to it.
#
# Command recipes live in a100/commands independently of archived results.
# Profiles use --clock none; public graphs are GPU-backed (80 GB), and the
# page sweeps include 32/64 GiB footprints.
#
# A finished step (<step>.done, holding its exit status) is skipped on a
# rerun; a step's partial output is moved to _partial/ first. If another
# process shows up on the GPU, the campaign stops; nothing is forced.
#
#   cd gpu_emulator && A100_GPU=2 nohup setsid a100/campaign.sh a100_20261009 \
#       > ~/gids-a100/tmp/campaign_a100_20261009.log 2>&1 < /dev/null &
#   a100/campaign.sh a100_20261009 STEP...     # only these steps
set -uo pipefail
camp=${1:?campaign name, e.g. a100_20261009}
shift
only=" $* "
cd "$(dirname "$0")/.."
: "${A100_GPU:?A100_GPU: the GPU allocated to us (nvidia-smi index or UUID)}"
G=$(nvidia-smi -i "$A100_GPU" --query-gpu=uuid --format=csv,noheader)
res=results/$camp
mkdir -p "$res"
E="python3 scripts/run_suite.py"
B="python3 scripts/run_bam_suite.py"
P="python3 profiling/profile.py"

foreign() { nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader | grep -F "$G"; }

step() {  # NAME COMMAND...  (COMMAND gets --gpu/--out where it is a runner)
  local name=$1; shift
  [ "$only" = "  " ] || [[ $only == *" $name "* ]] || return 0
  [ -e "$res/$name.done" ] && { echo "== skip $name (done, rc $(cat "$res/$name.done"))"; return 0; }
  if [ -e "$res/$name" ]; then mkdir -p "$res/_partial"; mv "$res/$name" "$res/_partial/${name}_$(date +%s)"; fi
  echo "== $(date '+%F %T') $name"
  a100/host.sh "$@" > "$res/$name.log" 2>&1
  local rc=$?
  echo "   $(date '+%F %T') $name rc=$rc"
  if [ $rc -eq 3 ] && grep -q '^host.sh: .* in use' "$res/$name.log"; then
    echo "GPU $G in use by another process: stopped before $name"; exit 3
  fi
  local p
  if p=$(foreign); then echo "another process on GPU $G after $name: stopped"; echo "$p"; exit 3; fi
  echo "$rc" > "$res/$name.done"
}
run()  { local name=$1; shift; step "$name" $E "$@" --gpu "$G" --out "$res/$name"; }
bam()  { local name=$1; shift; step "$name" $B --gpu "$G" --out "$res/$name" "$@"; }
cmds() { local name=$1 file=$2; shift 2; run "$name" commands --commands "$file" "$@"; }
graphs=artifact_bfs_1_intel,artifact_cc_1_intel

# 0. Tools, timing environment, one short pass over every program (plan step 0, Q1, Q7)
step nsys_devices bash -c '"$NSYS" profile --gpu-metrics-device=help'
step check $P check --gpu "$G" --clock none --out "$res/check"
run env env
run smoke smoke
# 1. BaM's own programs: artifact and simulator-suite rows (Q4, Q6, E3), latency model (Q8)
bam bam
bam bam_cache_nobound --rows artifact_cache --binary cache=build/exp/cache_nobound
bam bam_cache_reg32 --rows artifact_cache --binary cache=build/exp/cache_reg32
bam bam_sum --lat-model sum
# 2. Microbenchmark suites (Q2, Q3, Q4, Q5)
run queue queue
run cache cache
run atomic atomic
# 3. Framework workloads on the emulator and the warm-hit probe (README calibration)
step frameworks bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --label $camp --no-current"
step hit_probe bash -c "cd ../benchmarks && python3 bam/hit_probe.py --gpu $G --skip-gids"
# 4. Nsight Compute / Systems (Q2-Q6) at the boost clock
step profile $P suite all --gpu "$G" --clock none --out "$res/profile"
# 5. BaM variants: no barrier read (Q8), artifact BaM without the ptr fix (Q6), back-off (Q1, E5)
bam bam_nobarrier --build build/exp_no_second_read
bam bam_nobarrier_sum --build build/exp_no_second_read --lat-model sum
bam graphs_noptrfix --rows "$graphs" --build build/exp_no_ptrfix
bam bam_backoff_exact --build build/exp_backoff_exact
bam bam_backoff_none --build build/exp_backoff_none
run queue_backoff_exact queue --build build/exp_backoff_exact
run queue_backoff_none queue --build build/exp_backoff_none
run queue_nobarrier queue --build build/exp_no_second_read
# 6. GPU pages and TLB reach (Q9)
cmds page_probe a100/commands/page_probe.txt
cmds tlb_reach a100/commands/tlb_reach.txt
cmds gpu_pages a100/commands/gpu_pages.txt
cmds gpu_pages_large a100/commands/gpu_pages_large.txt
cmds reach_curve a100/commands/reach_curve.txt
cmds split_kinds a100/commands/split_kinds.txt
cmds pad_placement a100/commands/pad_placement.txt
bam bam_gpu_pages_2m --repeat 2
step bam_gpu_pages_64k env GPU_UBENCH_GPU_PAGES=64k $B --gpu "$G" --out "$res/bam_gpu_pages_64k" --inherit-env --repeat 2
step graphs_gpu_pages_64k env GPU_UBENCH_GPU_PAGES=64k $B --gpu "$G" --out "$res/graphs_gpu_pages_64k" --inherit-env --rows "$graphs"
# 7. SSD count, latency, doorbells, gathers, BaM path without the barrier (Q10)
cmds ssd_count a100/commands/ssd_count.txt
cmds latency a100/commands/latency.txt
cmds latency_with_payload a100/commands/latency_with_payload.txt
cmds doorbells a100/commands/doorbells.txt
cmds doorbells_with_payload a100/commands/doorbells_with_payload.txt
cmds gather a100/commands/gather.txt
cmds bampath_default a100/commands/bampath_default.txt
cmds bampath_nobarrier a100/commands/bampath_nobarrier.txt --build build/exp_no_second_read
# 8. Follow-ups to the first pass on the A100 (2026-10-09)
#   The simulator suite's cache rows (-T 0: array_d_t::operator[] per element) without the launch bound
bam bam_orig_nobound --rows cache_wave1_sm22_calibrated,cache_wave1_sm108_calibrated,cache_full_sm108_calibrated \
    --binary cache=build/exp/cache_nobound
#   The artifact's BaM (no bam_ptr page-state fix) on the hit-path and 1 M-thread array rows
bam artifact_noptrfix --rows artifact_cache,artifact_pattern,artifact_array_1_intel --build build/exp_no_ptrfix
#   Profiles of those rows: GPU-wide counters over the run and timelines with GPU metrics
xrows=cache_wave1_sm108_calibrated,artifact_pattern,artifact_array_1_intel
step profile_bam_range $P suite range --bam-rows "$xrows" --bam-only --gpu "$G" --clock none --out "$res/profile_bam_range"
step profile_bam_nsys $P suite nsys --bam-rows "$xrows" --bam-only --gpu "$G" --out "$res/profile_bam_nsys"
#   The warm hit path beside a polling, stopped or sleeping emulator (pattern P1 is 1.36x the artifact)
cmds hit_interference a100/commands/hit_interference.txt
hrows=artifact_cache,artifact_pattern,artifact_array_1_intel,artifact_block_1_intel,cache_wave1_sm22_calibrated,cache_wave1_sm108_calibrated,pattern_wave1_sm108_calibrated
step bam_emu_idle2us env GPU_UBENCH_EMU_IDLE_NS=2000 $B --gpu "$G" --out "$res/bam_emu_idle2us" --inherit-env --rows "$hrows"
bam bam_emu6 --rows "$hrows" --emu-sms 6
#   ORIG (-T 0) against COAL (-T 1) over warps per SM, with and without the launch bound
bam orig_sweep --extra-rows a100/commands/orig_sweep.jsonl --only custom
bam orig_sweep_nobound --extra-rows a100/commands/orig_sweep.jsonl --only custom --binary cache=build/exp/cache_nobound
# 9. Beyond the PCIe link: BaM's GPU-side ceiling with faster or more SSDs
cmds future_ssd a100/commands/future_ssd.txt
#   16 and 32 SSDs need one emulator lane per queue (SMs x 256 >= SSDs x queues): the same rows on 8-24 SMs
cmds future_ssd_wide a100/commands/future_ssd_wide.txt
#   BaM's block program against the SSD count, as the simulator runs it (run_bam_block_future_sweep.py)
bam block_scaling --extra-rows a100/commands/block_scaling.jsonl --only custom
bam block_scaling_wide --extra-rows a100/commands/block_scaling_wide.jsonl --only custom
#   What saturates at the ceiling: GPU-wide counters (ncu app-range) and timelines (nsys GPU metrics)
#   of the protocol with 32 ideal SSDs (raw and bam paths) and 16 future 4 KiB SSDs
q512="queue_bench --ssd=ideal --io=512 --threads=131072 --ctrls=32 --emu-sms=16 --data=none --verify=0"
q4k="queue_bench --ssd=custom --lat-ns=5000 --miops=3 --ps-per-byte=0 --io=4096 --threads=131072 --ctrls=16 --emu-sms=8 --data=none --verify=0"
pf="--gpu $G --clock none --out $res/profile_future --append"
step pf_range_ideal32_raw $P range $pf --name range_ideal512_x32_raw -- $q512 --path=raw
step pf_range_ideal32_bam $P range $pf --name range_ideal512_x32_bam -- $q512 --path=bam
step pf_range_fast4k16_bam $P range $pf --name range_fast4k_x16_bam -- $q4k --path=bam
step pf_nsys_ideal32_raw $P nsys $pf --name nsys_ideal512_x32_raw -- $q512 --path=raw
step pf_nsys_ideal32_bam $P nsys $pf --name nsys_ideal512_x32_bam -- $q512 --path=bam
step pf_nsys_fast4k16_bam $P nsys $pf --name nsys_fast4k_x16_bam -- $q4k --path=bam
# 10. One command's GPU-side cost at low load, BaM's block program (paired with the simulator's --low-load rows)
bam low_load --extra-rows a100/commands/low_load.jsonl --only custom
# 11. The ORIG pathology: spill (local-memory) traffic and stalls with and without the launch bound
orows=cache_wave1_sm108_calibrated,cache_wave1_sm22_calibrated
om="--bam-only --range-metrics a100/metrics/orig_local.txt --gpu $G --clock none"
step profile_orig_bound $P suite range --bam-rows "$orows" $om --out "$res/profile_orig_bound"
step profile_orig_nobound $P suite range --bam-rows "$orows" $om --binary cache=build/exp/cache_nobound \
    --out "$res/profile_orig_nobound"
# 12. BaM's block program on 16 and 32 SSDs: its device-path table holds 10 entries, so these use
#     build/exp_block32 (a100/patches/block.patch: 32 paths, nothing else changed)
bam block_scaling_32 --extra-rows a100/commands/block_scaling_wide.jsonl --only custom --rows _n16,_n32 \
    --binary block=build/exp_block32/bam/block
# 13. The artifact's own BaM (upstream 72e11cb7, a100/build_upstream_bam.sh) on the artifact rows and on
#     the simulator suite's rows of the same programs: what the code version moves
urows=artifact_cache,artifact_pattern,artifact_array,artifact_block
bam artifact_upstream --rows "$urows" --build build/exp_upstream_bam
bam artifact_upstream_sum --rows "$urows" --build build/exp_upstream_bam --lat-model sum
bam suite_upstream --only suite --rows block_,cache_,pattern_wave1,array_optane --build build/exp_upstream_bam
# 14. The simulator's 16,384-request future-SSD rows (run_bam_block_future_sweep.py --threads 16384) here
bam block_t16k --extra-rows a100/commands/block_scaling_t16k.jsonl --only custom --binary block=build/exp_block32/bam/block
# 15. Where the A100 hit path waits: full-set kernel replay (SourceCounters per SASS instruction) of
#     seq_read rows (3-5x the RTX 3090 at the same clock), bam_ptr rows (2x) and the ORIG-like elem walk
hb="--cache=1g --dataset=4g --working-set=512m --accesses=16m --passes=1 --preload=1 --direct=0"
ps="--gpu $G --clock none --set full --out $res/profile_source --append"
step src_seqread4k $P ncu $ps --kernel regex:row_kernel --name src_row4096_seq_read_uniform -- \
    cache_bench --mode=row --row=4096 --api=seq_read --dist=uniform $hb
step src_bamptr4k $P ncu $ps --kernel regex:row_kernel --name src_row4096_bam_ptr_uniform -- \
    cache_bench --mode=row --row=4096 --api=bam_ptr --dist=uniform $hb
step src_elemseq $P ncu $ps --kernel regex:elem_kernel --name src_elem_seq -- cache_bench --mode=elem --dist=seq $hb
# 16. BaM's statistics counters (64-bit relaxed fetch_adds on every access that the warp waits for):
#     their atomic cost, and BaM without them (build/exp_no_stats)
cmds atomic64 a100/commands/atomic64.txt
bam bam_no_stats --build build/exp_no_stats
bam orig_sweep_no_stats --extra-rows a100/commands/orig_sweep.jsonl --only custom --build build/exp_no_stats
run cache_no_stats cache --build build/exp_no_stats
run queue_no_stats queue --build build/exp_no_stats
# 17. Queue choice in BaM's block program: ours (GPU-wide queue_counter) against the artifact's (smid)
bam block_queue_ours --extra-rows a100/commands/block_queue_choice.jsonl --only custom
bam block_queue_upstream --extra-rows a100/commands/block_queue_choice.jsonl --only custom --build build/exp_upstream_bam
# 18. Sensitivity study for the simulator's calibration: one knob at a time, every queue_bench row with phase
#     tracing (auto) and untraced (--trace-every=0 --emu-series-cap=0), BaM rows with the series on and off
cmds sens_protocol a100/commands/sens_protocol.txt
cmds sens_backoff_default a100/commands/sens_backoff.txt
cmds sens_backoff_exact a100/commands/sens_backoff.txt --build build/exp_backoff_exact
cmds sens_backoff_none a100/commands/sens_backoff.txt --build build/exp_backoff_none
cmds latency_untraced a100/commands/latency_untraced.txt
cmds future_ssd_untraced a100/commands/future_ssd_untraced.txt
cmds future_ssd_wide_untraced a100/commands/future_ssd_wide_untraced.txt
bam sens_block_fixed --extra-rows a100/commands/sens_block_fixed.jsonl --only custom
cmds sens_hit_counters a100/commands/sens_hit_concurrency.txt
cmds sens_hit_no_stats a100/commands/sens_hit_concurrency.txt --build build/exp_no_stats
step bam_untraced env GPU_UBENCH_EMU_SERIES_CAP=0 $B --gpu "$G" --out "$res/bam_untraced" --inherit-env
step bam_sum_untraced env GPU_UBENCH_EMU_SERIES_CAP=0 $B --gpu "$G" --out "$res/bam_sum_untraced" --inherit-env \
    --lat-model sum
# 19. One queue's contenders: lanes of one warp against one-lane warps, on one queue or one queue each
#     (queue_bench --lanes, --queue-map=thread); the ceilings' run-to-run spread; the hit probe without BaM's
#     statistics counters (benchmarks/build_no_stats, a100/build_all.sh) and once more with them
cmds sens_lanes a100/commands/sens_lanes.txt
cmds sens_repeat a100/commands/sens_repeat.txt
step hit_probe_no_stats bash -c "cd ../benchmarks && python3 bam/hit_probe.py --gpu $G --skip-gids --label no_stats \
    --ubench-binary build_no_stats/ubench/bam_workloads"
step hit_probe_rep bash -c "cd ../benchmarks && python3 bam/hit_probe.py --gpu $G --skip-gids --label rep"
# 20. One command alone (the uncontended floor) on each build: back-off, second read, statistics counters
cmds single_default a100/commands/sens_single.txt
cmds single_backoff_exact a100/commands/sens_single.txt --build build/exp_backoff_exact
cmds single_backoff_none a100/commands/sens_single.txt --build build/exp_backoff_none
cmds single_no_second_read a100/commands/sens_single.txt --build build/exp_no_second_read
cmds single_no_stats a100/commands/sens_single.txt --build build/exp_no_stats
# 21. The framework workloads' BaM port again (run-to-run) and without BaM's statistics counters: its bam mode
#     is 1.6x the RTX 3090's on the A100 (direct 0.96x), up to 9x where many warps hit the same pages
step frameworks_rep bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --label ${camp}_rep --no-current"
step frameworks_no_stats bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --label ${camp}_no_stats \
    --no-current --binary build_no_stats/ubench/bam_workloads"
# 22. Emulator-vs-simulator validation set: every workload the simulator runs on the 108-SM A100 config
#     (benchmarks' BaM ports with the same grid, --grid-sms 106; the hit probe; BaM's suite rows; the block
#     rows), unprofiled and untraced (the emulator's in-flight series off), three runs each
for i in 1 2 3; do
  step v_frameworks_r$i bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --grid-sms 106 \
      --emu-arg=--emu-series-cap=0 --label ${camp}_v_r$i --no-current"
  step v_hit_probe_r$i bash -c "cd ../benchmarks && python3 bam/hit_probe.py --gpu $G --skip-gids \
      --emu-arg=--emu-series-cap=0 --label ${camp}_v_r$i"
  step v_low_load_r$i env GPU_UBENCH_EMU_SERIES_CAP=0 $B --gpu "$G" --out "$res/v_low_load_r$i" --inherit-env \
      --extra-rows a100/commands/low_load.jsonl --only custom
  step v_block_t16k_r$i env GPU_UBENCH_EMU_SERIES_CAP=0 $B --gpu "$G" --out "$res/v_block_t16k_r$i" --inherit-env \
      --extra-rows a100/commands/block_scaling_t16k.jsonl --only custom --binary block=build/exp_block32/bam/block
done
for i in 2 3; do  # bam_untraced is the first
  step v_bam_untraced_r$i env GPU_UBENCH_EMU_SERIES_CAP=0 $B --gpu "$G" --out "$res/v_bam_untraced_r$i" --inherit-env
done
# 23. Its internal metrics (profiling/metrics/validation*.txt, Accel-Sim's hardware-correlation pairs):
#     direct mode per kernel of the warm pass (application replay, caches kept), bam mode over the emulator's
#     life (app-range; with an emulator-only baseline of the same shape) and per kernel in time (nsys)
V="python3 a100/validation_profile.py --gpu $G --label ${camp}_v_r1"
step vprof_fw_direct $V --tool ncu --mode direct --out "$res/vprof_fw_direct"
step vprof_fw_bam_range bash -c "$P range --gpu $G --out $res/vprof_fw_bam_range --append --name idle_baseline_100ms \
    --clock none --metrics validation_range -- queue_bench --threads=0 --idle-ms=100 --queues=16 --emu-sms=2 \
    --label=idle && $V --tool range --mode bam --out $res/vprof_fw_bam_range"
step vprof_fw_bam_nsys $V --tool nsys --mode bam --out "$res/vprof_fw_bam_nsys"
step vprof_fw_direct_nsys $V --tool nsys --mode direct --out "$res/vprof_fw_direct_nsys"
step vprof_probe_direct $V --tool ncu --mode direct --source hitprobe --out "$res/vprof_probe_direct"
step vprof_probe_bam_nsys $V --tool nsys --mode bam --source hitprobe --out "$res/vprof_probe_bam_nsys"
vrows=block_optane_ssd1_t16384,block_samsung_ssd1_t16384,block_samsung_ssd2_t16384,iodepth_optane_t4096_n1
vrows=$vrows,iodepth_optane_t4096_n2,iodepth_optane_t4096_n3,iodepth_optane_t4096_n4,cache_wave1_sm22_calibrated
vrows=$vrows,cache_wave1_sm108_calibrated,cache_full_sm108_calibrated,array_optane_wave1_sm22_calibrated
vrows=$vrows,array_optane_wave1_sm108_calibrated,array_optane_full_sm108_calibrated
step vprof_suite_nsys $P suite nsys --gpu "$G" --out "$res/vprof_suite_nsys" --clock none --bam-only --bam-rows "$vrows"
step vprof_suite_range $P suite range --gpu "$G" --out "$res/vprof_suite_range" --clock none --bam-only \
    --bam-rows "$vrows" --range-metrics validation_range
# 24. Config microbenchmarks: the probes behind the simulator's A100 config that never ran on an A100
#     (a100/build_config_ubench.sh): address translation (TPC/GPC sharing, the SM map, walk fill, launch
#     flush, level latencies, capacity at 2 MiB pages), memory ordering and RED, SHFL latency
u=../AccelSim2-GIDS/gids/ubench
step cfg_tlb bash -c "mkdir -p $res/cfg_tlb && python3 $u/gpu_tlb/run_gpu_tlb_ubench.py --gpu $A100_GPU \
    --out $res/cfg_tlb/tlb.json --md $res/cfg_tlb/tlb.md --reach2m"
step cfg_mo $u/memory_order/run_gpu.sh "$res/cfg_mo"
step cfg_shfl bash -c "mkdir -p $res/cfg_shfl && for r in 1 2 3; do build/config_ubench/shfl_probe; done \
    > $res/cfg_shfl/shfl.jsonl"
#     and Accel-Sim's tuner suite (util/tuner; checkout in ~/gids-a100/opt/accelsim_tuner, a100/run_accelsim_tuner.sh)
step cfg_tuner env TUNER="$HOME/gids-a100/opt/accelsim_tuner" a100/run_accelsim_tuner.sh "$res/cfg_tuner"
#     TLB follow-ups: at 2 MiB pages the GPC TLB's 2,048 ranges fall straight to walks on the 32 MiB grid,
#     so strides off it (17, 33 pages); and the sharing domains seen from SM 14 and SM 2 (SM 0's: 8 SMs)
tlb=$(cd $u/gpu_tlb && pwd)/gpu_tlb_ubench
step cfg_tlb_extra bash -c "mkdir -p $res/cfg_tlb_extra && cd $res/cfg_tlb_extra; \
    $tlb reach2m --sm 0 --reps 3 --stride-pages 17 > reach2m_s17.txt; \
    $tlb reach2m --sm 0 --reps 3 --stride-pages 33 > reach2m_s33.txt; \
    for a in 14 2; do for b in \$(seq 0 107); do $tlb flush --gap sync --sm \$a --sm2 \$b --reps 5; done \
       > sweep_sm\$a.txt; done"
#     L2 hit latency by line and SM (memory_order/l2_map.cu): mo_ubench's one-line ld_cg and the tuner's 256-line
#     l2_lat disagree on the A100 (317 vs 263 cycles); GA100's L2 is two partitions
step cfg_l2map bash -c "mkdir -p $res/cfg_l2map && $u/memory_order/l2map_gpu --all-sms --dump > $res/cfg_l2map/l2map.txt \
    && $u/memory_order/l2map_gpu --sm 0 --lines 4096 --dump > $res/cfg_l2map/l2map_sm0_4096.txt"
#     ... the same SM repeated (is the far-side mixture fixed per line?) and every load of a chase timed alone
step cfg_l2map_series bash -c "mkdir -p $res/cfg_l2map_series && for s in 0 2 14 66; do \
    $u/memory_order/l2map_gpu --sm \$s --passes 3 --dump --series 16 --reps 64; done > $res/cfg_l2map_series/series.txt"
# 25. The L2 halves under the frameworks (2026-10-10): per kernel of the warm direct pass, the share of the SMs'
#     L2 sectors a slice of the other half served over the LTC fabric (profiling/metrics/l2_fabric.txt). The
#     simulator's -gpgpu_l2_far_latency charges every access to the other half's slices; GA100's halves also
#     cache each other's lines (NVIDIA's A100 whitepaper; cfg_l2map's near-latency returns from the far side)
step l2fabric_fw_direct $V --tool ncu --mode direct --metrics l2_fabric --out "$res/l2fabric_fw_direct"
# 26. Where each workload's bam-mode time goes (2026-10-10, a100/analyze_breakdown.py): the passes again with an
#     ideal SSD (the NVMe path without device time) and with BaM's statistics counters compiled out, three runs
#     each under v_frameworks' options; and the warps' stall states over a run in both modes (range; in bam mode
#     with an emulator-only baseline)
for i in 1 2 3; do
  step bd_ideal_r$i bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --grid-sms 106 --modes bam \
      --ssd ideal --emu-arg=--emu-series-cap=0 --label ${camp}_bd_ideal_r$i --no-current"
  step bd_no_stats_r$i bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --grid-sms 106 --modes bam \
      --emu-arg=--emu-series-cap=0 --label ${camp}_bd_no_stats_r$i --no-current \
      --binary build_no_stats/ubench/bam_workloads"
done
S="python3 a100/validation_profile.py --gpu $G --label ${camp}_v_r1 --metrics stalls"
step bd_stalls_bam bash -c "$P range --gpu $G --out $res/bd_stalls_bam --append --name idle_baseline_100ms \
    --clock none --metrics stalls -- queue_bench --threads=0 --idle-ms=100 --queues=16 --emu-sms=2 \
    --label=idle && $S --tool range --mode bam --out $res/bd_stalls_bam"
step bd_stalls_direct $S --tool range --mode direct --out "$res/bd_stalls_direct"
#     The cold pass varies from run to run more than a small workload's IO costs (and starts on the GPU's idle
#     clock), so the breakdown takes each run's own cold - warm difference and repeats the four configurations
#     eight times, interleaved, in one session
for i in 1 2 3 4 5 6 7 8; do
  step bd2_optane_r$i bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --grid-sms 106 \
      --emu-arg=--emu-series-cap=0 --label ${camp}_bd2_optane_r$i --no-current"
  step bd2_ideal_r$i bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --grid-sms 106 --modes bam \
      --ssd ideal --emu-arg=--emu-series-cap=0 --label ${camp}_bd2_ideal_r$i --no-current"
  step bd2_no_stats_r$i bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --grid-sms 106 --modes bam \
      --emu-arg=--emu-series-cap=0 --label ${camp}_bd2_no_stats_r$i --no-current \
      --binary build_no_stats/ubench/bam_workloads"
done
# 27. The breakdown again with the 2026-10-11 emulator, which posts what is due before fetching and copies two 4 KiB
#     pages per memory round trip (docs/a100_followups_20261011.md): the same configurations, eight interleaved runs
#     (run from a clone of this commit with its own build of the same sources)
for i in 1 2 3 4 5 6 7 8; do
  step bd3_optane_r$i bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --grid-sms 106 \
      --emu-arg=--emu-series-cap=0 --label ${camp}_bd3_optane_r$i --no-current"
  step bd3_ideal_r$i bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --grid-sms 106 --modes bam \
      --ssd ideal --emu-arg=--emu-series-cap=0 --label ${camp}_bd3_ideal_r$i --no-current"
  step bd3_no_stats_r$i bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --grid-sms 106 --modes bam \
      --emu-arg=--emu-series-cap=0 --label ${camp}_bd3_no_stats_r$i --no-current \
      --binary build_no_stats/ubench/bam_workloads"
done
# 28. The follow-ups' probes (docs/a100_followups_20261011.md): block placement launch after launch, the DRAM fill
#     granularity under Nsight Compute (no clock or cache setting changed beyond ncu's per-kernel cache flush), and
#     one emulator warp's copy of 4 KiB pages
mo=../AccelSim2-GIDS/gids/ubench/memory_order
step fu_cta_place bash -c "\$NVCC -O3 -std=c++17 -ccbin \$HOST_CXX -gencode arch=compute_80,code=sm_80 \
    -o $res/cta_place_gpu $mo/cta_place.cu && $res/cta_place_gpu --grids 108,216,424,432 --launches 4"
step fu_dram_fill bash -c "\$NVCC -O3 -std=c++17 -ccbin \$HOST_CXX -gencode arch=compute_80,code=sm_80 \
    -o $res/dram_fill_gpu $mo/dram_fill.cu && for ld in weak cg; do for s in 128 64 32; do \$NCU --clock-control none \
    --cache-control all -k regex:touch --metrics dram__sectors_read.sum,lts__t_sectors_srcunit_tex_op_read.sum,\
lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,lts__t_sectors_srcunit_ltcfabric.sum --csv \
    $res/dram_fill_gpu --mb 256 --stride \$s --ld \$ld; done; done"
step fu_copy_probe bash -c "\$NVCC -O3 -std=c++17 -ccbin \$HOST_CXX -gencode arch=compute_80,code=sm_80 \
    -o $res/copy_probe src/copy_probe.cu && $res/copy_probe --cmds 2048 --src-mb 1 --groups 1,2,4,8,16,32 && \
    $res/copy_probe --cmds 2048 --src-mb 512 --groups 1,2,4,8,16,32"
# 29. Performance analyses without BaM's statistics counters (no_stats.patch; they exist only to print metrics):
#     the breakdown's configurations, eight interleaved runs (bd4), the warps' stall states in bam mode with the
#     emulator-only baseline, the bam-mode kernel times for the validation's BaM path, and BaM's programs for the
#     validation (three untraced runs and their kernel times, build/exp_no_stats); the kernel launch's own cost
#     (kernel_launch.cu under Nsight Systems, docs/calibration_gaps_20261011.md)
for i in 1 2 3 4 5 6 7 8; do
  step bd4_optane_r$i bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --grid-sms 106 \
      --emu-arg=--emu-series-cap=0 --label ${camp}_bd4_optane_r$i --no-current --binary build_no_stats/ubench/bam_workloads"
  step bd4_ideal_r$i bash -c "cd ../benchmarks && python3 bam/run_ubench.py --gpu $G --grid-sms 106 --modes bam \
      --ssd ideal --emu-arg=--emu-series-cap=0 --label ${camp}_bd4_ideal_r$i --no-current \
      --binary build_no_stats/ubench/bam_workloads"
done
step bd_stalls_bam_nostats bash -c "$P range --gpu $G --out $res/bd_stalls_bam_nostats --append \
    --name idle_baseline_100ms --clock none --metrics stalls -- queue_bench --threads=0 --idle-ms=100 --queues=16 \
    --emu-sms=2 --label=idle && $S --tool range --mode bam --binary ../benchmarks/build_no_stats/ubench/bam_workloads \
    --out $res/bd_stalls_bam_nostats"
step vprof_fw_bam_nostats_nsys $V --tool nsys --mode bam --binary ../benchmarks/build_no_stats/ubench/bam_workloads \
    --out "$res/vprof_fw_bam_nostats_nsys"
for i in 1 2 3; do
  step v_bam_nostats_r$i env GPU_UBENCH_EMU_SERIES_CAP=0 $B --gpu "$G" --out "$res/v_bam_nostats_r$i" --inherit-env \
      --build build/exp_no_stats
done
step vprof_suite_nostats_nsys $P suite nsys --gpu "$G" --out "$res/vprof_suite_nostats_nsys" --clock none --bam-only \
    --bam-rows "$vrows" --build build/exp_no_stats
step kernel_launch bash -c "\$NVCC -O3 -std=c++17 -ccbin \$HOST_CXX -gencode arch=compute_80,code=sm_80 \
    -o $res/kernel_launch_gpu $mo/kernel_launch.cu && \$NSYS profile -t cuda --force-overwrite true \
    -o $res/kernel_launch $res/kernel_launch_gpu --reps 20 && \$NSYS stats -r cuda_gpu_trace -f csv \
    -o $res/kernel_launch $res/kernel_launch.nsys-rep"
# 30. The README's calibration and emulator references again on the emulator of 2026-10-11, BaM without its
#     statistics counters wherever a performance comparison runs its cache (docs/calibration_gaps_20261011.md):
#     the raw-queue validation rows, the frameworks' direct-mode kernel times, the hit probe without and with the
#     counters, one command alone (default and no_stats builds), the artifact graphs with our BaM without the
#     pointer fix
for i in 1 2 3; do
  step v1011_low_load_r$i env GPU_UBENCH_EMU_SERIES_CAP=0 $B --gpu "$G" --out "$res/v1011_low_load_r$i" --inherit-env \
      --extra-rows a100/commands/low_load.jsonl --only custom
  step v1011_block_t16k_r$i env GPU_UBENCH_EMU_SERIES_CAP=0 $B --gpu "$G" --out "$res/v1011_block_t16k_r$i" \
      --inherit-env --extra-rows a100/commands/block_scaling_t16k.jsonl --only custom \
      --binary block=build/exp_block32/bam/block
  step v1011_hit_nostats_r$i bash -c "cd ../benchmarks && python3 bam/hit_probe.py --gpu $G --skip-gids \
      --emu-arg=--emu-series-cap=0 --label ${camp}_v1011_nostats_r$i --ubench-binary build_no_stats/ubench/bam_workloads"
  step v1011_hit_stats_r$i bash -c "cd ../benchmarks && python3 bam/hit_probe.py --gpu $G --skip-gids \
      --emu-arg=--emu-series-cap=0 --label ${camp}_v1011_stats_r$i"
done
step vprof_fw_direct_nostats_nsys $V --tool nsys --mode direct --binary ../benchmarks/build_no_stats/ubench/bam_workloads \
    --out "$res/vprof_fw_direct_nostats_nsys"
cmds v1011_single_default a100/commands/sens_single.txt
cmds v1011_single_no_stats a100/commands/sens_single.txt --build build/exp_no_stats
bam v1011_graphs_noptrfix --lat-model sum --rows "$graphs" --repeat 3 --build build/exp_no_ptrfix
echo "== $(date '+%F %T') campaign $camp finished"
