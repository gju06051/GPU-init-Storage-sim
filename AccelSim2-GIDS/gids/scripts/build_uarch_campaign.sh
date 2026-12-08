#!/usr/bin/env bash
# Binaries of run_uarch_campaign.py, built from this checkout into
# their own directories (a running campaign's binaries stay untouched):
#   AccelSim2-GIDS/gpu-simulator/build/<label>/gpgpu-sim   the simulator (libcudart.so)
#   gpu_emulator/build/<label>/simbam/                     the 14 BaM programs
#   benchmarks/build_<label>/simdev/bam_workloads          the framework workloads
#   AccelSim2-GIDS/gids/results/<label>/lineinfo/          -lineinfo twins (ptx_lineinfo_map.py)
#
#   bash build_uarch_campaign.sh [LABEL] [JOBS]
set -euo pipefail
jobs=${2:-24}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
campaign=$here/../configs/campaigns/bam_a100/campaign.json
label=${1:-$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["artifacts"]["build_label"])' "$campaign")}
if [[ ! -v SIM_SM80_READ_APPS ]]; then
  SIM_SM80_READ_APPS=$(python3 - "$campaign" "$label" <<'PYREADS'
import json, sys
profile = json.load(open(sys.argv[1])).get("gpu2_emulator", {})
labels = (profile.get("build_label"), profile.get("copy_service", {}).get("build_label"))
print(" ".join(profile.get("sm80_read_apps", [])) if sys.argv[2] in labels else "")
PYREADS
  )
  export SIM_SM80_READ_APPS
fi
root=$(cd "$here/../../.." && pwd)
cuda=/usr/local/cuda-12.3
head=$(git -C "$root" rev-parse HEAD)
echo "building $label at $head"
export HOST_CXX=${HOST_CXX:-/usr/bin/g++-11}
GIDS_GPGPU_BUILD="$root/AccelSim2-GIDS/gpu-simulator/build/$label" \
  bash "$here/build_runtime_artifacts.sh" --jobs "$jobs" --cuda "$cuda" --skip-gids-tools
make -C "$root/gpu_emulator" BUILD="build/$label" -j "$jobs" simbam
BUILD_DIR="$root/benchmarks/build_$label" bash "$root/benchmarks/bam/build.sh" simdev
out="$root/AccelSim2-GIDS/gids/results/$label/lineinfo"
mkdir -p "$out"
programs=(array bfs block cache cc iodepth-block pagerank pattern readwrite reduction scan sssp sssp_float vectoradd)
bash "$here/build_lineinfo_twins.sh" "$root/gpu_emulator/build/$label" "$root/benchmarks/build_$label" "$out" \
  "${programs[@]}"
python3 - "$root" "$label" "$head" "${programs[@]}" <<'PYMANIFEST'
import hashlib, json, os, subprocess, sys
from pathlib import Path
root, label, head, *programs = sys.argv[1:]
root = Path(root)
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
gids = root / 'AccelSim2-GIDS/gids/results' / label
simbam = root / 'gpu_emulator/build' / label / 'simbam'
record = {
    "label": label, "git_head": head,
    "git_dirty": bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=root)),
    "cxx_flags": os.environ.get("GIDS_CXX_FLAGS", ""), "lto": os.environ.get("GIDS_LTO", "0"),
    "simulator_sha256": sha(root / 'AccelSim2-GIDS/gpu-simulator/build' / label / 'gpgpu-sim/libcudart.so'),
    "simdev_sha256": sha(root / f'benchmarks/build_{label}/simdev/bam_workloads'),
    "bfs_settings": json.loads((simbam / 'bfs.build.json').read_text())['settings'],
    "simbam_sha256": {p: sha(simbam / p) for p in programs},
    "simbam_build_settings_sha256": {p: sha(simbam / (p + '.build.json')) for p in programs},
    "bam_range_statistics": "off" if "GDIO_BAM_RANGE_STATS_DISABLED" in
                            (simbam.parent / 'sim_bam/bam_include/page_cache.h').read_text() else "on",
    "simbam_patches": (simbam.parent / 'sim_bam/bam_include/BAM_PATCHES_SHA256').read_text().splitlines(),
}
(gids / 'build.json').write_text(json.dumps(record, indent=2) + '\n')
PYMANIFEST
echo "done: $root/AccelSim2-GIDS/gids/results/$label/build.json"
