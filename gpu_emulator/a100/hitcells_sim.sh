#!/usr/bin/env bash
# The hit probe's cells (benchmarks/bam/hit_probe.py: one warp or 352 warps on 1 or 32 pages, pointer chase or
# independent reads) with BaM's own device code in the simulator, on the canonical A100 config with the emulator's
# turnaround, each cell its own process, in the background.
#
#   gpu_emulator/a100/hitcells_sim.sh BUNDLES OUT_DIR [SIM_BUILD] ["-opt v;-opt2 v"]
#
# BUNDLES: a hit_probe.py run's gids/ directory (bundle_<cell>/), e.g.
# benchmarks/results/90_bam_hit_probe/<run>_v108calibns_20261011/gids. The program is the device-code build
# (benchmarks/build_simdev/simdev/bam_workloads, as a100/run_simdev_frameworks.py). Environment: CELLS.
set -u
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=$(cd "$here/../.." && pwd)
BUN=$(cd "${1:?bundle directory}" && pwd)
R=${2:?output directory}
B=${3:-$T/AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim}
OPT=${4:-}
cfg=$T/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
mkdir -p "$R"
R=$(cd "$R" && pwd)
cell() {
  ( export GPU_UBENCH_SSD_PROFILE=optane GPU_UBENCH_SSD_QUEUES=1024
    mkdir -p "$R/$1/out"
    s=$(date +%s)
    timeout 43200 bash "$T/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh" "$B" "$cfg" "$R/$1" \
      -o "-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700${OPT:+;$OPT}" -- \
      "$T/benchmarks/build_simdev/simdev/bam_workloads" --bundle="$BUN/bundle_$1" --out="$R/$1/out" --mode=bam \
      --passes=2 --page=4096 --cache=67108864 --queues=16 --qdepth=1024 --block=128
    echo "$1 rc=$? wall=$(( $(date +%s) - s ))s" >> "$R/runs.log" )
}
for v in ${CELLS:-chase_p1_w352 chase_p32_w352 indep_p1_w352 indep_p32_w352 chase_p32_w1 indep_p1_w1 indep_p32_w1}; do
  cell "$v" &
done
wait
echo done >> "$R/runs.log"
