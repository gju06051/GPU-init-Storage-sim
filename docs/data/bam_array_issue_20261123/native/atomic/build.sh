#!/bin/bash
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
set -euo pipefail
cd "$(dirname "$0")"
tool="${CUDA_HOME:-/usr/local/cuda}"
cc="${checkout}/gpu_emulator/a100/hostcxx.sh"
export CUDA_VISIBLE_DEVICES='' PATH="$tool/bin:$PATH" LIBRARY_PATH="$tool/lib/stubs"
"$tool/bin/nvcc" -O3 -std=c++17 -lineinfo -gencode arch=compute_80,code=sm_80 -ccbin "$cc" -I../headers -I../include probe.cu -o probe
"$tool/bin/cuobjdump" --dump-sass probe > sass.txt
sha256sum probe probe.cu > sha256.txt
