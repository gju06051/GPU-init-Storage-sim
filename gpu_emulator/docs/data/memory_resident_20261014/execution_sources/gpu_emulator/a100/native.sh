#!/usr/bin/env bash
# The native framework runs of benchmarks/ (NN_*/native/run.py and the catalog's frameworks/*/native/run.py)
# on one A100 of the shared measurement-host server, in dock.sh's container: RAPIDS, DALI and Spark wheels need glibc
# 2.28 and the host has 2.17. Each step is one runner in its own container (only $A100_GPU attached), one at a
# time; a step is refused while another process uses the GPU, and the run stops if one shows up.
#
# The runners write their records next to the case (the committed RTX 3090 results) and their outputs into
# data/derived (the BaM stages' inputs), so they run in a copy of benchmarks/ under $A100_WORK/native/<run>:
# the code and data/{generated,derived} copied, the venvs, sources and runtimes linked. The checkout stays as
# it is. Records: <copy>/benchmarks/results/<case>/native/<stamp>/; logs: gpu_emulator/results/<run>/.
#
#   cd gpu_emulator && A100_GPU=2 nohup setsid a100/native.sh native_20261009 \
#       > /workspace/measurement/tmp/native_20261009.log 2>&1 < /dev/null &
#   a100/native.sh native_20261009 STEP...     # only these steps (case or framework names, preflight, locks)
set -uo pipefail
run=${1:?run name, e.g. native_20261009}
shift
only=" $* "
here=$(cd "$(dirname "$0")" && pwd)
main=$(cd "$here/../.." && pwd)
work=${A100_WORK:-$HOME/gids-a100}
: "${A100_GPU:?A100_GPU: the GPU allocated to us (nvidia-smi index or UUID)}"
G=$(nvidia-smi -i "$A100_GPU" --query-gpu=uuid --format=csv,noheader)
copy=$work/native/$run
B=$copy/benchmarks
res=$main/gpu_emulator/results/$run
mkdir -p "$res"

# Runners check that their processes (Polars, Dask workers, the Spark JVM) hold a context on the pinned GPU by
# matching their PIDs with nvidia-smi's compute apps, which needs the host's PID namespace (the first run of
# 2026-10-09 failed exactly these checks without it).
docker_args=${NATIVE_DOCKER_ARGS---pid=host}
if [ ! -d "$B" ]; then
  mkdir -p "$copy"
  rsync -a --exclude=/.venv --exclude=/.venvs --exclude=/wheelhouse --exclude=/upstream --exclude=/runtimes \
    --exclude=/results --exclude='/build*' --exclude=/logs --exclude=__pycache__ "$main/benchmarks/" "$B/"
  for d in .venv .venvs wheelhouse upstream runtimes; do ln -s "$main/benchmarks/$d" "$B/$d"; done
  { echo "source: $main"; git -C "$main" log -1 --format='commit: %H %s'; git -C "$main" status --porcelain -- benchmarks
    echo "docker run options: ${docker_args:-none}"; } > "$copy/provenance.txt"
fi
cp "$copy/provenance.txt" "$res/"

foreign() { nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader | grep -F "$G"; }

step() {  # NAME COMMAND...  (in the container, from the copy)
  local name=$1; shift
  [ "$only" = "  " ] || [[ $only == *" $name "* ]] || return 0
  [ -e "$res/$name.done" ] && { echo "== skip $name (done, rc $(cat "$res/$name.done"))"; return 0; }
  echo "== $(date '+%F %T') $name"
  A100_GPU=$G A100_CWD=$copy A100_DOCKER_ARGS=$docker_args timeout -s TERM "${STEP_TIMEOUT:-7200}" "$here/dock.sh" "$@" \
    > "$res/$name.log" 2>&1
  local rc=$?
  echo "   $(date '+%F %T') $name rc=$rc"
  if [ $rc -eq 3 ] && grep -q '^dock.sh: GPU .* in use' "$res/$name.log"; then
    echo "GPU $G in use by another process: stopped before $name"; exit 3
  fi
  local p
  if p=$(foreign); then echo "another process on GPU $G after $name: stopped"; echo "$p"; exit 3; fi
  echo "$rc" > "$res/$name.done"
}
py() { echo "$B/$1/bin/python"; }

# 0. The venvs hold exactly the committed locks (the lab machine's pip freeze; a100/setup_bench.sh), and
#    the preflight's imports and one CuPy kernel
step locks bash -c 'cd '"$B"' && rc=0; for v in .venv:env/requirements-cu12.lock.txt .venvs/rapids:env/profiles/rapids.lock.txt \
    .venvs/cuspatial:env/profiles/cuspatial.lock.txt .venvs/dali:env/profiles/dali.lock.txt .venvs/spark:env/profiles/spark.lock.txt; do
  if diff <("${v%%:*}/bin/python" -m pip freeze 2>/dev/null) "${v#*:}" > /dev/null; then echo "${v%%:*} matches ${v#*:}";
  else echo "${v%%:*} differs from ${v#*:}"; rc=1; fi; done; .venvs/faiss/bin/python -c "import faiss; print(\"faiss\", faiss.__version__)"; exit $rc'
step preflight "$(py .venv)" "$B/scripts/preflight.py" --gpu 0 --output "$B/results/preflight_a100.json"

# 1. The 31 cases, in order (23 reads 07's outputs, 29 reads 13's); 22's Dask engine gets the one GPU
while read -r name venv extra; do
  # shellcheck disable=SC2086
  step "$name" "$(py "$venv")" "$B/$name/native/run.py" --gpu 0 $extra
done <<'EOF'
01_cuvs_refine .venv
02_cuvs_ivf_flat .venv
03_cuvs_cagra .venv
04_cudf_filter_gather .venv
05_cudf_join_gather .venv
06_cugraph_sample_gather .venv
07_nvcomp_decompress .venv
08_cuvs_bruteforce_knn .venv
09_cudf_groupby_agg .venv
10_cuml_kmeans_assign .venvs/rapids
11_faiss_ivfpq .venvs/faiss
12_cudf_sort .venv
13_cudf_strings .venv
14_cudf_csv_decode .venv
15_cugraph_bfs .venv
16_cugraph_pagerank_cc .venv
17_cugraph_louvain_modularity .venv
18_cuml_dbscan .venvs/rapids
19_cuml_pca_scaler .venvs/rapids
20_cuml_umap_knn_graph .venvs/rapids
21_cuspatial_pip_join .venvs/cuspatial
22_dataframe_query .venv --dask-gpus 0
23_nvcomp_codecs .venv
24_dali_resize_normalize .venvs/dali
25_cuvs_ivf_build .venv
26_cuvs_quantize .venv
27_cudf_transform_rolling .venv
28_cugraph_triangle_jaccard .venv
29_cuml_onehot_tfidf .venvs/rapids
30_cuspatial_linestring_trajectory .venvs/cuspatial
31_nvcomp_crc32 .venv
EOF

# 2. The catalog's native smoke runs (frameworks/<fw>/native)
while read -r fw venv; do
  step "fw_$fw" "$(py "$venv")" "$B/frameworks/$fw/native/run.py" --gpu 0
done <<'EOF'
cuml .venvs/rapids
cuspatial .venvs/cuspatial
dali .venvs/dali
dask_cudf .venvs/rapids
faiss .venvs/faiss
polars_gpu .venvs/rapids
spark_gpu .venvs/spark
EOF
echo "== $(date '+%F %T') native run $run finished"
