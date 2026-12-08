#!/usr/bin/env bash
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
# The README's validation, simulator side only, on the A100 configs of 5954866f (the store path to the L2 and the
# stack's lines in the L1: -gpgpu_l1_store_interval 2.05, -gpgpu_cctl_ivall_keep_local 1, -gpgpu_local_mem_map 0).
# CPU only, no GPU; run under taskset on CPUs 2 and 4, at most two simulations at a time.
# As the 2026-11-03 snapshot (docs/validation/atomic_units_20261103.md, its execution_sources): the same workload
# binaries (PTX identical to that run's), the m12ns input bundles, the same options and arguments.
#   0  build the simulator of HEAD into AccelSim2-GIDS/gpu-simulator/build/valid_storepath_20261130
#   C  the device rows (BaM's block at low load, the hit cell, queue_bench), its_probe, the config probes
#   A  the 47 framework variants' direct runs (run_gids.py, legacy direct mode)
#   B  the 47 variants with BaM's device code (run_simdev_frameworks.py), only if the bundles it will pick equal the
#      m12ns bundles file for file
#   D  atomic_probe's contended cells
set -u
ROOT="$checkout"
L=valid_storepath_20261130
R=$ROOT/gpu_emulator/results/$L
SIM=$ROOT/AccelSim2-GIDS/gpu-simulator/build/$L/gpgpu-sim
CFG=$ROOT/AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config
VM=$ROOT/AccelSim2-GIDS/gids/configs/vm/ampere_a100.vm.config
PROBE=$ROOT/AccelSim2-GIDS/gids/ubench/run_sim_probe.sh
OPT="-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700"
D=$R/dev
for v in $(env | grep -o '^\(GIDS\|GPU_UBENCH\)_[A-Za-z0-9_]*'); do unset "$v"; done
export CUDA_VISIBLE_DEVICES=
mkdir -p "$D" "$R/its" "$R/cells"
log() { echo "$(date '+%F %T') $*" >> "$R/chain.log"; }
pool() { while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done; }
echo $$ > "$R/chain.pid"
trap 'log "chain exit rc=$?"' EXIT
log "chain start pid $$, cpus $(taskset -pc $$ | sed 's/.*: //')"
VARIANTS=28_cugraph_triangle_jaccard/jaccard,28_cugraph_triangle_jaccard/triangles,16_cugraph_pagerank_cc/pagerank,17_cugraph_louvain_modularity/louvain_level0,12_cudf_sort/sort_gather,03_cuvs_cagra/graph_search,18_cuml_dbscan/dbscan,20_cuml_umap_knn_graph/knn_graph,21_cuspatial_pip_join/pip_join,25_cuvs_ivf_build/ivf_build,22_dataframe_query/partitioned,23_nvcomp_codecs/lz4_encode,10_cuml_kmeans_assign/kmeans_assign,05_cudf_join_gather/join_gather,23_nvcomp_codecs/snappy_decode,22_dataframe_query/single,30_cuspatial_linestring_trajectory/trajectory,08_cuvs_bruteforce_knn/knn,27_cudf_transform_rolling/transform,07_nvcomp_decompress/text,02_cuvs_ivf_flat/ivf_flat,29_cuml_onehot_tfidf/tfidf,27_cudf_transform_rolling/rolling,09_cudf_groupby_agg/groupby,29_cuml_onehot_tfidf/onehot,04_cudf_filter_gather/filter_gather,26_cuvs_quantize/scalar,26_cuvs_quantize/binary,30_cuspatial_linestring_trajectory/nearest_linestring,19_cuml_pca_scaler/pca,01_cuvs_refine/refine,19_cuml_pca_scaler/scaler,24_dali_resize_normalize/resize_normalize,11_faiss_ivfpq/ivf_pq,13_cudf_strings/strings_match,31_nvcomp_crc32/crc32c,16_cugraph_pagerank_cc/components,31_nvcomp_crc32/crc32,21_cuspatial_pip_join/grid_build,17_cugraph_louvain_modularity/leiden,17_cugraph_louvain_modularity/louvain,15_cugraph_bfs/bfs,14_cudf_csv_decode/csv_decode,21_cuspatial_pip_join/grid_join,07_nvcomp_decompress/fixture,06_cugraph_sample_gather/online,06_cugraph_sample_gather/replay

# 0. the simulator
log "0 build start, HEAD $(git -C $ROOT rev-parse --short HEAD)"
HOST_CXX=/usr/bin/g++-11 GIDS_GPGPU_BUILD=$ROOT/AccelSim2-GIDS/gpu-simulator/build/$L \
  bash $ROOT/AccelSim2-GIDS/gids/scripts/build_runtime_artifacts.sh --jobs 2 --cuda /usr/local/cuda-12.3 --skip-gids-tools \
  > "$R/build.log" 2>&1
rc=$?
if [ $rc -ne 0 ] || [ ! -f "$SIM/libcudart.so" ]; then log "0 build FAILED rc=$rc"; log "stopped"; exit 1; fi
python3 - "$ROOT" "$R" "$SIM" "$CFG" "$VM" > "$R/build.json" <<'PYREC'
import hashlib, json, subprocess, sys
from pathlib import Path
root, out, sim, cfg, vm = sys.argv[1:]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bins = {p: sha(Path(root) / p) for p in (
    "benchmarks/build_validation/gids/bam_workloads", "benchmarks/build_simdev/simdev/bam_workloads",
    "gpu_emulator/build/sim/simbam/block", "gpu_emulator/build/sim/simqb/queue_bench",
    "AccelSim2-GIDS/gids/ubench/its/its_sim", "AccelSim2-GIDS/gids/ubench/memory_order/l2map_sim",
    "AccelSim2-GIDS/gids/ubench/memory_order/mo_sim", "AccelSim2-GIDS/gids/ubench/memory_order/mo_fence_sim",
    "AccelSim2-GIDS/gids/ubench/memory_order/mo_extra_sim",
    "AccelSim2-GIDS/gpu_benchmark/benchmarks/prepare/bin/gids_vm_translation_probe")}
bins["atomic_probe_66d8a40"] = sha(Path(out) / "atomic_probe_66d8a40")
print(json.dumps({"git_head": subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip(),
                  "simulator_dirty": bool(subprocess.check_output(["git", "-C", root, "status", "--porcelain", "--",
                                                                   "AccelSim2-GIDS/gpu-simulator"], text=True).strip()),
                  "libcudart_sha256": sha(Path(sim) / "libcudart.so"), "config": cfg, "config_sha256": sha(cfg),
                  "vm_profile": vm, "vm_sha256": sha(vm), "binaries_sha256": bins}, indent=1))
PYREC
log "0 build done"

# C. device rows, its_probe, config probes (as the 11-03 run_dev.sh; the config probes one run at a time)
blk() {  # name profile data threads blk_size pages
  ( export GPU_UBENCH_SSD_PROFILE=$2 GPU_UBENCH_SSD_DATA=$3 GPU_UBENCH_SSD_QUEUES=1024
    s=$(date +%s)
    timeout 28800 bash $PROBE $SIM $CFG $D/$1 -o "$OPT" -- $ROOT/gpu_emulator/build/sim/simbam/block \
      --threads=$4 --page_size=512 --num_blks=2097152 --num_queues=128 --queue_depth=1024 --random=true --n_ctrls=1 \
      --blk_size=$5 --reqs=16 --pages=$6 --gpu=0
    echo "$1 rc=$? wall=$(( $(date +%s) - s ))s" >> $D/runs.log )
}
hit() {
  ( export GPU_UBENCH_SSD_PROFILE=optane GPU_UBENCH_SSD_QUEUES=1024
    mkdir -p $D/hit/out; s=$(date +%s)
    bash $PROBE $SIM $CFG $D/hit -o "$OPT" -- $ROOT/benchmarks/build_simdev/simdev/bam_workloads \
      --bundle=$ROOT/benchmarks/results/90_bam_hit_probe/20261010T235950Z_v108calibns_20261011/gids/bundle_chase_p1_w1 \
      --out=$D/hit/out --mode=bam --passes=2 --page=4096 --cache=67108864 --queues=16 --qdepth=1024 --block=128
    echo "hit rc=$? wall=$(( $(date +%s) - s ))s" >> $D/runs.log )
}
qb() {  # name threads
  s=$(date +%s)
  timeout 14400 bash $PROBE $SIM $CFG $D/$1 -o "$OPT" -- $ROOT/gpu_emulator/build/sim/simqb/queue_bench \
    --ssd=custom --lat-ns=0 --miops=0 --ps-per-byte=0 --io=4096 --path=raw --data=none --verify=0 --emu-sms=6 \
    --threads=$2 --reqs=8 --trace-every=1 --trace-csv=$D/$1/trace.csv --label=$1 --timeout=14000
  echo "$1 rc=$? wall=$(( $(date +%s) - s ))s" >> $D/runs.log
}
its() {
  s=$(date +%s)
  bash $PROBE $SIM $CFG $R/its/storepath -- $ROOT/AccelSim2-GIDS/gids/ubench/its/its_sim
  echo "its rc=$? wall=$(( $(date +%s) - s ))s" >> $D/runs.log
}
cfgprobes() {
  s=$(date +%s)
  python3 $ROOT/gpu_emulator/a100/sim_config_ubench.py --build $SIM --config $CFG --vm-profile $VM --out $R/sim_cfg \
    --jobs 1 > $R/sim_cfg.log 2>&1
  echo "sim_cfg rc=$? wall=$(( $(date +%s) - s ))s" >> $D/runs.log
}
log "C start"
pool; cfgprobes &
pool; blk blk512_optane_t1024_r16 optane pattern 1024 64 1024 &
pool; blk blk512_ideal_t1024_r16 ideal none 1024 64 1024 &
pool; hit &
pool; its &
pool; blk blk512_ideal_t32_r16 ideal none 32 32 32 &
pool; blk blk512_optane_t32_r16 optane pattern 32 32 32 &
pool; qb qb_warp1q32 32 &
pool; blk blk512_ideal_t1_r16 ideal none 1 1 32 &
pool; qb qb_lane1 1 &
wait
log "C end"

# A. direct (as the 11-03 launch_direct.sh)
log "A start"
( cd $ROOT && python3 benchmarks/bam/run_gids.py --execution legacy --modes direct \
    --binary benchmarks/build_validation/gids/bam_workloads --gpgpusim-config $CFG --grid-sms 106 \
    --gpgpu-build $SIM --timeout 172800 --jobs 2 --no-current --label $L ) > $R/direct.log 2>&1
log "A end rc=$?"

# B. BaM's device code (as the 11-03 launch_simdev.sh), on the bundles the runner picks: must equal m12ns's
python3 - "$ROOT" "$VARIANTS" > $R/bundle_check.txt 2>&1 <<'PYCHECK'
import hashlib, importlib.util, sys
from pathlib import Path
root, variants = Path(sys.argv[1]), sys.argv[2].split(",")
spec = importlib.util.spec_from_file_location("rsf", root / "gpu_emulator/a100/run_simdev_frameworks.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
bad = 0
for cv in variants:
    c, v = cv.split("/")
    picked, ref = m.bundle_dir(c, v), root / f"benchmarks/results/{c}/gids/20261011T171956Z_m12ns_20261012/bundle_{v}"
    names = sorted(p.name for p in ref.iterdir())
    same = picked is not None and sorted(p.name for p in picked.iterdir()) == names and \
        all(sha(picked / n) == sha(ref / n) for n in names)
    print(("same " if same else "DIFF ") + cv + " " + str(picked)); bad += not same
print("mismatches", bad)
sys.exit(1 if bad else 0)
PYCHECK
if [ $? -eq 0 ]; then
  log "B start"
  ( cd $ROOT && python3 gpu_emulator/a100/run_simdev_frameworks.py --label simdev_$L --build $SIM --config $CFG \
      --opts "$OPT" --jobs 2 --timeout 345600 --variants $VARIANTS ) > $R/simdev.log 2>&1
  log "B end rc=$?"
else
  log "B skipped: the bundles differ from m12ns's (bundle_check.txt)"
fi

# D. atomic_probe's contended cells (as the 11-03 run_cells.sh), longest first
AP=$R/atomic_probe_66d8a40
COST="-gpgpu_atomic_cost_hit 1.3;-gpgpu_atomic_cost_red 2.1;-gpgpu_atomic_cost_ret 2.9;-gpgpu_atomic_cost_cas 5.8"
one() {  # target lanes warps iters
  local run=$R/cells/$1_l$2 t0
  t0=$(date +%s)
  bash $PROBE $SIM $CFG $run -o "$COST" -- $AP --targets=$1 --ops=red,add,cas --lanes=$2 --warps=$3 --iters=$4 \
    --out=$run/atomic.jsonl
  echo "$1_l$2 rc=$? wall=$(( $(date +%s) - t0 ))s" >> $R/cells/runs.log
}
log "D start"
for spec in "same 1 1024,6912 64" "line 1 1024,6912 64" "sector 1 1024,6912 64" "lines8 1 1024,6912 64" \
            "line 32 1024 16" "same 32 1024 16" "lines8 32 1024 16" "lines32 1 1024,6912 64" "lines32 32 1024 16" \
            "sector 32 1024 16"; do
  pool; one $spec &
done
wait
log "D end"
log "done"
