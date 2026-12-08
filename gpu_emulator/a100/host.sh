#!/usr/bin/env bash
# Run a command directly on the shared gpu1 server (no container), confined
# to one GPU, with the home-directory toolchain.
#
#   A100_GPU=2 gpu_emulator/a100/host.sh bash -c 'python3 gpu_emulator/scripts/run_suite.py env --gpu "$A100_GPU_UUID"'
#
# Toolchain (setup_host.sh): a conda env in $A100_WORK/opt/envs/cuda1232 with
# the lab machine's CUDA 12.3.2 (nvcc V12.3.107), g++ 11.4 against a glibc
# 2.17 sysroot (hostcxx.sh links libstdc++ statically) and ncu 2023.3.1.1,
# plus the host's nsys 2023.4.4. Python is $A100_WORK/opt/envs/gids.
#
# The server is shared: nothing is written outside $A100_WORK on purpose
# (TMPDIR and tmux sockets go to $A100_WORK/tmp), no GPU setting is changed,
# CUDA programs see only the GPU named by A100_GPU, and the wrapper refuses
# to start while any other process uses that GPU.
set -euo pipefail
work=${A100_WORK:-$HOME/gids-a100}
gpu=${A100_GPU:?A100_GPU: the nvidia-smi index or UUID of the GPU allocated to us}
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
busy=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader | grep -F "$uuid" || true)
if [ -n "$busy" ]; then
  echo "host.sh: $uuid is in use by other processes; not starting:" >&2
  echo "$busy" >&2
  exit 3
fi
cuda=$work/opt/envs/cuda1232
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$work/tmp"
export A100_WORK="$work" A100_GPU_UUID="$uuid"
export PATH="$work/opt/envs/gids/bin:$cuda/bin:$PATH"
# Pinned, or find_tool takes the newest install. ncu: the binary itself (conda's bin/ncu wrapper
# looks for nsight-compute-<version>/ and fails). nsys: 2023.4.4 of CUDA 12.4 (driver 550's
# generation); the lab's 2023.3.3 records all-zero GPU metrics with this driver.
export NCU="$cuda/nsight-compute/2023.3.1/ncu" NSYS=/usr/local/cuda-12.4/bin/nsys
export NVCC="$cuda/bin/nvcc" HOST_CXX="$here/hostcxx.sh" LIBRARY_PATH="$cuda/lib/stubs"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid"
export TMPDIR="$work/tmp" TMUX_TMPDIR="$work/tmp"
exec "$@"
