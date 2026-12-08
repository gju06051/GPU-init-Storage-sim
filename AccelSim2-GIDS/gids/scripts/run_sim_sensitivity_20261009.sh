#!/usr/bin/env bash
# The simulator's side of the 2026-10-09 calibration sensitivity study: one knob at a time on the
# workloads where the A100 and the simulator disagree most (gpu_emulator/docs/a100_results_20261009.md).
#   A  one command's protocol cost: BaM block with one warp (ideal, Optane) and 1,024 threads (ideal),
#      16 reads each (run_bam_block_future_sweep.py --low-load; baseline in results/block_lowload_20261009)
#   B  the warm hit path with BaM's statistics counters: the suite's 22-SM ORIG cache and pattern rows
#      (run_bam_suite_variant.py; baseline in docs/data/bam_artifact_suite_20261006.json)
#   C  one hit's cost: the hit probe's bam mode (benchmarks/bam/hit_probe.py --skip-ubench;
#      baseline in benchmarks/results/90_bam_hit_probe/20261008T044516Z_main_c6bd985)
#   D  one queue's contenders, against the A100's queue_bench --lanes rows (sens_lanes): one lane alone
#      (--low-threads 1), and one warp's lanes on one queue as BaM's block puts them
#      (GIDS_DIRECT_IO_QUEUE_POLICY=bam_sm_mod; the launcher's bam_round_robin spreads them over all queues)
# Usage: run_sim_sensitivity_20261009.sh A|B|C|D   (one group per user unit; variants run one after another)
set -uo pipefail
group=${1:?group A, B or C}
gids=$(cd "$(dirname "$0")/.." && pwd)
py=${PYTHON:-python3}
fence="-gpgpu_fence_latency_gpu 1280;-gpgpu_fence_latency_gpu_idle 792"
cd "$gids"
case "$group" in
  A)
    only=(--only blk_ideal512_t32 --only blk_optane512_t32 --only blk_ideal512_t1024)
    run() { local tag=$1; shift; "$py" scripts/run_bam_block_future_sweep.py --low-load "${only[@]}" --jobs 3 \
              --results "results/sens_lowload_${tag}_20261009" "$@"; }
    run gpuside --profile bam_gpu_side
    run calibrated --profile bam_artifact_calibrated
    run cqpoll30 --gids-env GIDS_CQ_POLL_CYCLES=30
    run cqpoll300 --gids-env GIDS_CQ_POLL_CYCLES=300
    run sqdb200 --gids-env GIDS_SQ_DOORBELL_CYCLES=200
    run sleepns --gids-env GIDS_BAM_NANOSLEEP_UNIT=ns
    run lockretry --gids-env GIDS_BAM_LOCK_RETRY_READS=1
    run fence4 --config-overrides "$fence"
    ;;
  B)
    only=(--only cache_wave1_sm22 --only pattern_wave1_sm22)
    run() { local tag=$1; shift; "$py" scripts/run_bam_suite_variant.py "${only[@]}" --jobs 2 \
              --results "results/sens_suite_${tag}_20261009" "$@"; }
    run nostat --gids-env GIDS_BAM_STAT_ATOMICS=0
    run unit2 --gids-env GIDS_METADATA_ATOMIC_UNIT_CYCLES=2
    run unit4 --gids-env GIDS_METADATA_ATOMIC_UNIT_CYCLES=4
    run count_unit4 --gids-env GIDS_BAM_COMPAT_COUNT_ACCESSES=1 --gids-env GIDS_METADATA_ATOMIC_UNIT_CYCLES=4
    run fence4 --config-overrides "$fence"
    ;;
  C)
    bpy=${BENCH_PYTHON:-$gids/../../benchmarks/.venv/bin/python}
    run() { local tag=$1; shift; (cd "$gids/../../benchmarks/bam" && "$bpy" hit_probe.py --skip-ubench --modes bam \
              --variants chase_p1_w1,chase_p1_w352,chase_p32_w352,indep_p32_w352 --jobs 4 --label "sens_$tag" "$@"); }
    run count --gids-env GIDS_BAM_COMPAT_COUNT_ACCESSES=1
    run unit4 --gids-env GIDS_METADATA_ATOMIC_UNIT_CYCLES=4
    run fence4 --config-overrides "$fence"
    run nostat --gids-env GIDS_BAM_STAT_ATOMICS=0
    run count_unit4 --gids-env GIDS_BAM_COMPAT_COUNT_ACCESSES=1 --gids-env GIDS_METADATA_ATOMIC_UNIT_CYCLES=4
    ;;
  D)
    run() { local tag=$1; shift; "$py" scripts/run_bam_block_future_sweep.py --low-load --jobs 3 \
              --results "results/sens_lowload_${tag}_20261009" "$@"; }
    t1=(--low-threads 1 --only blk_ideal512_t1_ --only blk_optane512_t1_)
    t32=(--low-threads 32,1024 --only blk_ideal512_t32 --only blk_optane512_t32 --only blk_ideal512_t1024)
    smmod=(--gids-env GIDS_DIRECT_IO_QUEUE_POLICY=bam_sm_mod)
    run t1 "${t1[@]}"
    run smmod "${t32[@]}" "${smmod[@]}"
    run t1_gpuside "${t1[@]}" --profile bam_gpu_side
    run smmod_gpuside "${t32[@]}" "${smmod[@]}" --profile bam_gpu_side
    ;;
  *) echo "group A, B, C or D" >&2; exit 2 ;;
esac
echo "== group $group finished $(date '+%F %T')"
