#!/usr/bin/env bash
# The host-mode toolchain of host.sh, installed in $A100_WORK/opt only (no
# sudo, nothing system-wide): the lab machine's CUDA 12.3.2 components and
# Nsight Compute from NVIDIA's cuda-12.3.2 conda label, conda-forge g++ 11.4
# against a glibc 2.17 sysroot, make 4.4, and numpy 2.4.6 (the benchmark
# venv's version) in the Python env of setup_env.sh. Needs setup_env.sh first.
set -euo pipefail
work=${A100_WORK:-$HOME/gids-a100}
conda=$work/opt/miniforge3/bin/conda
export TMPDIR=$work/tmp
mkdir -p "$TMPDIR"
[ -x "$work/opt/envs/cuda1232/bin/nvcc" ] || "$conda" create -y -q -p "$work/opt/envs/cuda1232" --override-channels \
  -c nvidia/label/cuda-12.3.2 -c conda-forge \
  cuda-nvcc=12.3.107 cuda-cudart-dev=12.3.101 cuda-cudart-static=12.3.101 cuda-driver-dev=12.3.101 \
  cuda-cuobjdump=12.3.101 cuda-nvdisasm=12.3.101 cuda-cccl=12.3.101 cuda-profiler-api=12.3.101 cuda-nvtx=12.3.101 \
  nsight-compute=2023.3.1.1 gxx_linux-64=11 sysroot_linux-64=2.17 make
"$conda" install -y -q -p "$work/opt/envs/gids" --override-channels -c conda-forge numpy=2.4.6
"$work/opt/envs/cuda1232/bin/nvcc" --version | tail -1
"$work/opt/envs/cuda1232/nsight-compute/2023.3.1/ncu" --version | tail -1
