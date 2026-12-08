#!/usr/bin/env bash
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../../../.." && pwd)"
# Builds benchmarks/bam/workloads.cu for both backends into benchmarks/build/:
#   ubench/bam_workloads  sm_$UBENCH_ARCH (86; 80 for the A100), BaM device headers staged by gpu_ubench (bam_emu host side)
#   gids/bam_workloads    sm_90 + PTX, bam_compat shim, --cudart shared (GIDS libcudart)
#   simdev/bam_workloads  sm_90 + PTX, BaM's own device code and the emulator's host side as ubench, the
#                         simulator playing the SSD (gpu_emulator/src/sim_device.cu), --cudart shared
#                         (UBENCH_ROOT and GIDS_TREE must name trees that have sim_device.cu and nvme_sim_abi.h)
# Neither the gpu_ubench worktree nor the simulator tree is modified: staging goes
# to our own BUILD directory and the shim headers are only read.
set -euo pipefail
bench_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# The emulator is in main: gpu_ubench/ until c6bd985, gpu_emulator/ after the 2026-10-05 rename.
# On the lab machine the bench-main worktree; elsewhere (the A100 server) this checkout.
bench_main="$checkout"
ubench_root="${UBENCH_ROOT:-}"
if [ -z "$ubench_root" ]; then
  for d in "$bench_main/gpu_emulator" "$bench_main/gpu_ubench" "$bench_root/../gpu_emulator"; do
    [ -d "$d" ] && { ubench_root="$(cd -- "$d" && pwd)"; break; }
  done
fi
gids_tree="${GIDS_TREE:-}"  # bench-sim (5eca991) until 2026-10-05
if [ -z "$gids_tree" ]; then
  gids_tree="$bench_main"; [ -d "$gids_tree" ] || gids_tree="$(cd -- "$bench_root/.." && pwd)"
fi
ubench_arch="${UBENCH_ARCH:-86}"
host_cxx="${HOST_CXX:-/usr/bin/g++-11}"
nvcc="${NVCC:-/usr/local/cuda-12.3/bin/nvcc}"
src="$bench_root/bam/workloads.cu"
out="${BUILD_DIR:-$bench_root/build}"  # another directory leaves running batches' binary alone
targets="${*:-ubench gids}"
mkdir -p "$out/ubench" "$out/gids" "$out/simdev"

for target in $targets; do
  case "$target" in
    ubench)
      # UBENCH_BAM_PATCHES: the BaM patches to stage instead of the emulator's default set (e.g. its
      # experiments/no_stats.patch on top); paths relative to $ubench_root.
      make -s -C "$ubench_root" ARCHS="$ubench_arch" BUILD="$out/ubench" \
        ${UBENCH_BAM_PATCHES:+BAM_PATCHES="$UBENCH_BAM_PATCHES"} "$out/ubench/bam_include/.stamp" \
        "$out/ubench/bam_include/provenance.h"
      flags=(-O3 -std=c++17 -lineinfo -ccbin "$host_cxx" -gencode "arch=compute_$ubench_arch,code=sm_$ubench_arch"
             -DBW_BACKEND_UBENCH -I"$out/ubench/bam_include" -I"$ubench_root/include" -I"$bench_root/bam")
      flags+=(${BW_NVCC_FLAGS:-})
      "$nvcc" "${flags[@]}" -o "$out/ubench/bam_workloads" "$src" -lcuda -ldl
      rev="$(git -C "$ubench_root" rev-parse HEAD)"
      ;;
    gids)
      flags=(-O3 -std=c++17 -ccbin "$host_cxx" -gencode arch=compute_90,code=sm_90
             -gencode arch=compute_90,code=compute_90 --cudart shared -DBW_BACKEND_GIDS
             -I"$gids_tree/AccelSim2-GIDS/gids/include/bam_compat" -I"$gids_tree/AccelSim2-GIDS/gids/include"
             -I"$bench_root/bam")
      flags+=(${BW_NVCC_FLAGS:-})  # e.g. -DBW_SIM_WORKAROUNDS=1 BW_PTX_LINT=1 for bench-sim
      "$nvcc" "${flags[@]}" -o "$out/gids/bam_workloads" "$src" -ldl
      rev="$(git -C "$gids_tree" rev-parse HEAD)"
      # PTX the simulator executes wrongly, not at all, or cannot parse (memory-order
      # qualifiers fail the whole binary at registration; fixed on fix/gids-ptx-memory-order,
      # not in bench-sim): bam/README.md#simulator-제약
      bad="$("${nvcc%/nvcc}/cuobjdump" -ptx "$out/gids/bam_workloads" | awk '
        /^\.(visible )?\.entry/ { name = $NF }
        /^[[:space:]]*(@%p[0-9]+ )?(mul\.hi\.[su]64|cvt\.r[nzmp]\.f(16|32|64)\.[su]64|ld\.[a-z.]*s8|(fma|mad)\.[a-z.]*f(32|64)|[a-z]+\.[a-z0-9.]*(relaxed|acquire|release|acq_rel)[a-z0-9.]*)[[:space:]]/ {
          print name, $1 }' | sort -u)"
      # main's simulator runs all of these (fix/gids-sim-correctness, fix/gids-ptx-memory-order), so the
      # check is off by default; BW_PTX_LINT=1 restores it for a bench-sim (5eca991) build.
      if [ -n "$bad" ] && [ "${BW_PTX_LINT:-0}" != 0 ]; then
        echo "PTX the GIDS simulator mis-executes or cannot parse:" >&2
        echo "$bad" >&2
        exit 1
      fi
      ;;
    simdev)
      make -s -C "$ubench_root" BUILD="$out/simdev" \
        ${UBENCH_BAM_PATCHES:+BAM_PATCHES="$UBENCH_BAM_PATCHES"} "$out/simdev/bam_include/.stamp" \
        "$out/simdev/bam_include/provenance.h"
      flags=(-O3 -std=c++17 -ccbin "$host_cxx" -gencode arch=compute_90,code=sm_90
             -gencode arch=compute_90,code=compute_90 --cudart shared -DBW_BACKEND_SIMDEV -DGPU_UBENCH_SIM_DEVICE
             -I"$out/simdev/bam_include" -I"$ubench_root/include" -I"$gids_tree/AccelSim2-GIDS/gids/include"
             -I"$bench_root/bam")
      flags+=(${BW_NVCC_FLAGS:-})
      "$nvcc" "${flags[@]}" -o "$out/simdev/bam_workloads" "$src" "$ubench_root/src/sim_device.cu" -ldl
      rev="$(git -C "$ubench_root" rev-parse HEAD)"
      ;;
    *) echo "unknown target $target (ubench|gids|simdev)" >&2; exit 2 ;;
  esac
  python3 - "$out/$target/bam_workloads" "$target" "$rev" "$nvcc" "${flags[*]}" "$bench_root/bam" <<'EOF'
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
binary, target, rev, nvcc, flags, src = sys.argv[1:]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
record = {"target": target, "built_at_utc": datetime.now(timezone.utc).isoformat(), "binary_sha256": sha(binary),
          "sources": {p.name: sha(p) for p in sorted(Path(src).iterdir()) if p.suffix in (".cu", ".cuh", ".inc")},
          "backend_tree_revision": rev, "nvcc": nvcc, "flags": flags}
Path(binary + ".build.json").write_text(json.dumps(record, indent=2) + "\n")
print(f"built {binary}")
EOF
done
