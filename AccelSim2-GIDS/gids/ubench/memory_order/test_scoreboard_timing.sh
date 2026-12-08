#!/usr/bin/env bash
# Exercise the production scoreboard without a GPU. BUILD contains libcudart.so.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../../gpu-simulator/gpgpu-sim" && pwd)
build=$(cd "${1:?simulator build directory containing libcudart.so}" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda}
"${CXX:-g++}" -std=c++17 -I"$cuda/include" -I"$root/src" -I"$root/libcuda" \
  "$here/scoreboard_timing_test.cc" -L"$build" -lcudart -o "$tmp/test"
LD_LIBRARY_PATH="$build:${LD_LIBRARY_PATH:-}" "$tmp/test"
