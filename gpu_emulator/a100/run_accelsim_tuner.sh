#!/usr/bin/env bash
# Accel-Sim's tuner microbenchmarks (AccelSim2-GIDS/util/tuner) on the A100, through a100/host.sh:
#
#   TUNER=~/gids-a100/opt/accelsim_tuner a100/run_accelsim_tuner.sh OUT_DIR
#
# $TUNER holds util/tuner's get_ubench.sh checkout (gpu-app-collection-partial, accel-sim dev branch;
# third-party, outside this repository) and copies of run_all.sh, tuner.py and config_template/. The script
# selects the A100 hw_def (upstream's hw_def.h includes the B200's), builds every microbenchmark for sm_80 only
# (setup_environment would add old architectures CUDA 12.3 lacks), runs run_all.sh's config list plus the
# latency, bandwidth and atomic benchmarks behind other config lines, and lets tuner.py write
# <OUT_DIR>/tuned/{gpgpusim,trace}.config from the "-" lines.
set -uo pipefail
out=${1:?output directory}
mkdir -p "$out" && out=$(cd "$out" && pwd)  # absolute: tuner.py runs from $TUNER
tuner=${TUNER:?TUNER: the tuner directory with gpu-app-collection-partial}
ub=$tuner/gpu-app-collection-partial/src/cuda/GPU_Microbenchmark
cuda=$(dirname "$(dirname "$NVCC")")
export CUDA_INSTALL_PATH=$cuda CUDA_PATH=$cuda
# curand_kernel.h is not in the conda CUDA; only its headers come from the host's CUDA 12.3 (device API, no library)
mkdir -p "$tuner/extra_include"
for h in /usr/local/cuda-12.3/include/curand*.h; do ln -sf "$h" "$tuner/extra_include/"; done
export CUDA_CPPFLAGS="-gencode=arch=compute_80,code=sm_80 -I$tuner/extra_include"
export NVCC_PREPEND_FLAGS="-ccbin $HOST_CXX"
export LD_LIBRARY_PATH=$cuda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

sed -i 's|^#include "[a-z_]*[A-Z0-9]*_hw_def.h"|#include "ampere_A100_hw_def.h"|' "$ub/hw_def/hw_def.h"
# upstream's dev branch reads the clocks from the device (gpuConfig.h config.CLK_FREQUENCY); the A100 hw_def's
# leftover CLK_FREQUENCY macro turns config.CLK_FREQUENCY into config.1410 (as in the B200 hw_def, drop it)
sed -i '/^#define CLK_FREQUENCY/d' "$ub/hw_def/ampere_A100_hw_def.h"
grep '^#include' "$ub/hw_def/hw_def.h" > "$out/hw_def_selected.txt"
make -C "$ub" -k -j16 > "$out/build.log" 2>&1  # tma/mbarrier are Hopper-only and fail
echo "build rc=$? ($(ls "$ub/bin" | wc -l) binaries)"

config_list="system_config core_config config_dpu config_fpu config_int config_sfu config_tensor config_udp
  regfile_bw l1_config l1_lat l2_config l2_copy_engine l2_lat mem_config mem_lat shd_config shared_lat kernel_lat"
extra_list="l1_bw_32f l1_bw_64f l1_bw_64v l1_bw_128 l1_sector l1_associativity l1_mshr l1_access_grain
  l1_write_policy l1_banks l1_shared_bw l1_adaptive l2_bw_32f l2_bw_64f l2_bw_128 l2_access_grain l2_write_policy
  mem_bw mem_atom_size shared_bw shared_bw_64 shared_bank_conflicts atomic_add_lat atomic_add_bw
  atomic_add_bw_conflict atomic_add_bw_diverge lat_int32 lat_float lat_double lat_half sfu_lat_fsqrt
  tensor_lat_half MaxFlops_float MaxFlops_double MaxFlops_half MaxIops_int32 sfu_bw_fsqrt tensor_bw_half"
run_one() {  # NAME -> its output in stats.txt (run_all.sh's format) and NAME.log
  local b=$1 args=()
  case $b in config_dpu|config_fpu|config_int|config_sfu|config_tensor|config_udp) args=(--blocks 1) ;; esac
  [ -x "$ub/bin/$b" ] || { echo "missing $b" | tee -a "$out/missing.txt"; return; }
  echo "running $b"
  (cd "$ub/bin" && timeout 1800 "./$b" ${args[@]+"${args[@]}"}) > "$out/$b.log" 2>&1  # bash 4.2: empty array
  echo "rc=$? $b" >> "$out/rc.txt"
  cat "$out/$b.log"
  echo "/////////////////////////////////"
}
for b in $config_list; do run_one "$b"; done > "$out/stats.txt"
for b in $extra_list; do run_one "$b"; done > "$out/extra.txt"
mkdir -p "$out/csv" && cp "$ub"/bin/*.csv "$out/csv/" 2>/dev/null  # l1_sector, l1_associativity, l1_mshr raw data
(cd "$tuner" && python3 tuner.py -s "$out/stats.txt" > "$out/tuner.log" 2>&1)
dev=$(find "$tuner" -maxdepth 2 -name gpgpusim.config -newer "$out/stats.txt" -printf '%h\n' | head -1)
[ -n "$dev" ] && mkdir -p "$out/tuned" && cp "$dev"/*.config "$out/tuned/"
echo "tuner: ${dev:-no config written}; $(grep -c . "$out/missing.txt" 2>/dev/null || echo 0) missing"
