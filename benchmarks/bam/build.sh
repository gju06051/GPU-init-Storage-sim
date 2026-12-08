#!/usr/bin/env bash
# Builds benchmarks/bam/workloads.cu for the emulator and device-code simulator:
#   ubench/bam_workloads  sm_$UBENCH_ARCH (80 by default), BaM device headers staged by gpu_ubench (bam_emu host side)
#   gids/bam_workloads    sm_90 + PTX, bam_compat shim, --cudart shared (GIDS libcudart)
#   simdev/bam_workloads  sm_90 + PTX, BaM's own device code and the emulator's host side as ubench, the
#                         simulator playing the SSD (gpu_emulator/src/sim_device.cu), --cudart shared
#                         (UBENCH_ROOT and GIDS_TREE must name trees that have sim_device.cu and nvme_sim_abi.h)
# Neither the gpu_ubench worktree nor the simulator tree is modified: staging goes
# to our own BUILD directory and the shim headers are only read.
set -euo pipefail
bench_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Resolve this checkout first; overrides support deliberately separate builds.
repo_root="$(cd -- "$bench_root/.." && pwd)"
ubench_root="${UBENCH_ROOT:-$repo_root/gpu_emulator}"
gids_tree="${GIDS_TREE:-$repo_root}"
ubench_arch="${UBENCH_ARCH:-80}"
host_cxx="${HOST_CXX:-/usr/bin/g++-11}"
nvcc="${NVCC:-/usr/local/cuda-12.3/bin/nvcc}"
src="$bench_root/bam/workloads.cu"
out="${BUILD_DIR:-$bench_root/build}"  # another directory leaves running batches' binary alone
targets="${*:-ubench simdev}"
mkdir -p "$out/ubench" "$out/gids" "$out/simdev"

source_revision() {
  local root="$1"
  if git -C "$root" rev-parse --show-toplevel >/dev/null 2>&1; then
    git -C "$root" rev-parse HEAD
  elif [ -f "$repo_root/.release-version" ]; then
    cat "$repo_root/.release-version"
  else
    printf '%s\n' 'source-archive'
  fi
}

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
      rev="$(source_revision "$ubench_root")"
      ;;
    gids|legacy)
      echo "legacy BaM shim selected explicitly; use simdev for the baseline" >&2
      target=gids
      flags=(-O3 -std=c++17 -ccbin "$host_cxx" -gencode arch=compute_90,code=sm_90
             -gencode arch=compute_90,code=compute_90 --cudart shared -DBW_BACKEND_GIDS
             -I"$gids_tree/AccelSim2-GIDS/gids/include/bam_compat" -I"$gids_tree/AccelSim2-GIDS/gids/include"
             -I"$bench_root/bam")
      flags+=(${BW_NVCC_FLAGS:-})  # e.g. -DBW_SIM_WORKAROUNDS=1 BW_PTX_LINT=1 for bench-sim
      "$nvcc" "${flags[@]}" -o "$out/gids/bam_workloads" "$src" -ldl
      rev="$(source_revision "$gids_tree")"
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
      # Match the published device-code baseline; callers can explicitly stage
      # another patch set for diagnostics, with provenance in the build output.
      sim_patches="${UBENCH_BAM_PATCHES:-$(printf '%s ' "$ubench_root"/bam_emu/patches/*.patch) $ubench_root/bam_emu/patches/experiments/no_stats.patch}"
      make -s -C "$ubench_root" BUILD="$out/simdev" \
        BAM_PATCHES="$sim_patches" "$out/simdev/bam_include/.stamp" \
        "$out/simdev/bam_include/provenance.h"
      flags=(-O3 -std=c++17 -ccbin "$host_cxx" -gencode arch=compute_90,code=sm_90
             -gencode arch=compute_90,code=compute_90 --cudart shared -DBW_BACKEND_SIMDEV -DGPU_UBENCH_SIM_DEVICE
             -I"$out/simdev/bam_include" -I"$ubench_root/include" -I"$gids_tree/AccelSim2-GIDS/gids/include"
             -I"$bench_root/bam")
      flags+=(${BW_NVCC_FLAGS:-})
      "$nvcc" "${flags[@]}" -o "$out/simdev/bam_workloads" "$src" "$ubench_root/src/sim_device.cu" -ldl
      rev="$(source_revision "$ubench_root")"
      ;;
    *) echo "unknown target $target (ubench|simdev|legacy; gids is a legacy alias)" >&2; exit 2 ;;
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
staged = Path(binary).parent / "bam_include"
for name in ("BAM_SHA256", "BAM_PATCHES_SHA256"):
    if (staged / name).is_file():
        record[name.lower()] = (staged / name).read_text()
Path(binary + ".build.json").write_text(json.dumps(record, indent=2) + "\n")
print(f"built {binary}")
EOF
done
