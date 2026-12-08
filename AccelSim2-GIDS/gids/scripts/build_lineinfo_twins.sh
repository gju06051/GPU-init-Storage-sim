#!/usr/bin/env bash
# -ptx -lineinfo twins of the simulated device-code binaries, for
# ptx_lineinfo_map.py: the same nvcc options as gpu_emulator/Makefile's simbam
# rule for each workload and benchmarks/bam/build.sh's simdev target.
# Also extracts each binary's own PTX modules (cuobjdump -xptx), the files
# GPGPU-Sim parses, and checks that every twin matches them instruction for
# instruction.
#
#   bash build_lineinfo_twins.sh SIMBAM_BUILD SIMDEV_BUILD OUT [PROGRAMS...]
#
# SIMBAM_BUILD is a `make -C gpu_emulator BUILD=...` directory (simbam/,
# sim_bam/bam_include/), SIMDEV_BUILD a benchmarks/bam/build.sh BUILD_DIR (simdev/).
# PROGRAMS default to: bfs cc sssp pagerank block array.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
simbam=$(cd "$1" && pwd); simdev=$(cd "$2" && pwd); out=$3; shift 3
progs=("${@:-bfs cc sssp pagerank block array}")
read -r -a progs <<< "${progs[*]}"
nvcc=${NVCC:-/usr/local/cuda-12.3/bin/nvcc}
cxx=${HOST_CXX:-/usr/bin/g++-11}
mkdir -p "$out"
out=$(cd "$out" && pwd)
common=(-ccbin "$cxx" -O3 -std=c++17 -ptx -lineinfo -DGPU_UBENCH_SIM_DEVICE)
ue=$root/gpu_emulator

cd "$ue"
for p in "${progs[@]}"; do
  headers=$simbam/sim_bam/bam_include
  [[ -d "$headers" ]] || headers=$simbam/bam_include  # pre-split build archives
  src=../third_party/bam/benchmarks/$p
  [[ ! -d "$simbam/bam_src/$p" ]] || src=$simbam/bam_src/$p
  program_flags=(-arch=compute_90)
  if [[ -f "$simbam/simbam/$p.build.json" ]]; then
    mapfile -t program_flags < <(python3 - "$simbam/simbam/$p.build.json" "$p" <<'PYFLAGS'
import json, shlex, sys
settings = json.load(open(sys.argv[1]))["settings"]
legacy_bfs = sys.argv[2] == "bfs"
arch = settings.get("SIM_DEVICE_ARCH", settings.get("SIM_BFS_ARCH", "90") if legacy_bfs else "90")
flags = settings.get("SIM_DEVICE_FLAGS", settings.get("SIM_BFS_FLAGS", "") if legacy_bfs else "")
print("-arch=compute_" + arch)
for flag in shlex.split(flags):
    print(flag)
PYFLAGS
    )
    if [[ " ${program_flags[*]} " == *" -DGDIO_BAM_SM80_COALESCE_SPILLS=1 "* ]]; then
      headers=$simbam/sim_bfs/bam_include
    fi
  fi
  "$nvcc" "${common[@]}" "${program_flags[@]}" -I"$headers" -Iinclude -I"$src" -I../AccelSim2-GIDS/gids/include \
          "$src/main.cu" -o "$out/$p.twin.main.ptx"
  "$nvcc" "${common[@]}" "${program_flags[@]}" -I"$headers" -Iinclude -I"$src" -I../AccelSim2-GIDS/gids/include \
          src/sim_device.cu -o "$out/$p.twin.sim_device.ptx"
  # Extract into a clean set when recompiling a workload for another PTX target.
  (cd "$out" && rm -f -- "$p".*.sm_*.ptx && /usr/local/cuda-12.3/bin/cuobjdump -xptx all "$simbam/simbam/$p" > /dev/null)
done
bam=$root/benchmarks
flags=(-arch=compute_90 -DBW_BACKEND_SIMDEV -I"$simdev/simdev/bam_include" -I"$ue/include" -I"$root/AccelSim2-GIDS/gids/include"
       -I"$bam/bam")
"$nvcc" "${common[@]}" "${flags[@]}" "$bam/bam/workloads.cu" -o "$out/bam_workloads.twin.main.ptx"
"$nvcc" "${common[@]}" "${flags[@]}" "$ue/src/sim_device.cu" -o "$out/bam_workloads.twin.sim_device.ptx"
(cd "$out" && /usr/local/cuda-12.3/bin/cuobjdump -xptx all "$simdev/simdev/bam_workloads" > /dev/null)

# pair each extracted module with the twin that defines the same functions
cd "$out"
python3 - "$out" "${progs[@]}" bam_workloads <<EOF
import json, sys
sys.path.insert(0, "$here")
from pathlib import Path
import ptx_lineinfo_map as m
out = Path(sys.argv[1]); pairs = {}; ok = True
for prog in sys.argv[2:]:
    twins = [m.parse(out / f"{prog}.twin.{k}.ptx") for k in ("main", "sim_device")]
    modules = sorted(out.glob(f"{prog}.*.sm_*.ptx"))
    if len(modules) != 2:
        sys.exit(f"{prog}: expected the workload and sim-device PTX modules, found {modules}")
    for sim_path in modules:
        sim = m.parse(sim_path)
        best = min(twins, key=lambda t: len(t.funcs.keys() ^ sim.funcs.keys()))
        bad = m.check(sim, best)
        pairs[sim_path.name] = best.path.name
        print(f"{sim_path.name:32s} -> {best.path.name:34s} functions {len(sim.funcs):4d} "
              f"instructions {sum(len(v) for v in sim.funcs.values()):7d} differ {len(bad)}")
        ok &= not bad
(out / "pairs.json").write_text(json.dumps(pairs, indent=1) + "\n")
sys.exit(0 if ok else 1)
EOF
