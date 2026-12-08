# Local GPU Benchmark Setup

This note describes the `gpu_benchmark/` root. Run the commands below from that
directory unless a command says otherwise.

The benchmark tree is organized around two benchmark sources:

- `suites/graphBIG`: the existing GraphBIG GPU benchmarks.
- `gpu-app-collection`: the source tree for the non-GraphBIG CUDA workloads.

Generated logs and traces go in the ignored `traces/` directory. To store
large traces on another filesystem, create that directory there and link
`traces/` to it before running the scripts.

## Build Environment

The CUDA compiler is 12.3; build for the GPU in use (`sm_80` on an A100). Source:

```bash
source ./scripts/setup_gpu_app_collection_env.sh
```

The wrapper sets CUDA 12.3, uses `/usr/bin/g++-11` as nvcc's host compiler, and
creates the empty `gpu-app-collection/4.2` directory that prevents the old CUDA
4.2 SDK auto-download path from firing.

## Build

Build a subset:

```bash
./scripts/build_gpu_app_collection.sh polybench ispass-2009
```

Build the default local set:

```bash
./scripts/build_gpu_app_collection.sh
```

List built binaries:

```bash
./scripts/list_gpu_app_binaries.sh
```

## Run

Run a checked smoke set from `gpu-app-collection`:

```bash
./scripts/run_gpu_app_collection_smoke.sh
```

If binaries are already built and you only want to run:

```bash
BUILD=0 ./scripts/run_gpu_app_collection_smoke.sh
```

Run matching binaries directly with no arguments:

```bash
./scripts/run_gpu_app_collection_binaries.sh '^polybench-'
```

Run PolyBench-only helpers:

```bash
./scripts/run_polybench_cuda_smoke.sh
./scripts/run_polybench_cuda_all.sh
```

Logs are written under `traces/run_logs`.

## Data

Fetch the official gpu-app-collection dataset into `gpu-app-collection/data_dirs`:

```bash
./scripts/fetch_gpu_app_collection_data.sh
```

The archive is about 2.4 GB. To use a separate storage volume, set
`GPU_APP_DATA_DIR` to a directory on that volume before the first download.
The helper links `gpu-app-collection/data_dirs` to this location.

Rodinia 3.1 also has a few bundled local generators. Generate the small NN and
LUD inputs with:

```bash
./scripts/generate_rodinia_3_1_inputs.sh
```

## NVBit Memory Traces

The NVBit scripts expect NVBit 1.7.7.3 unpacked under
`../tools/nvbit_release_x86_64` and the helpers `../tools/nvbit_memtrace_to_trace.py`
and `../tools/row_sector_opportunity.py`. This repository does not carry
`../tools/`; provide it first.

Build/check command used locally:

```bash
make -C ../tools/nvbit_release_x86_64/tools/mem_trace ARCH=sm_80 CXX=/usr/bin/g++-11   # ARCH: the GPU's
```

Run a benchmark, convert NVBit `mem_trace` output to compact memory trace, and
compute 32B/16B/8B row-local packing opportunities:

```bash
./scripts/run_nvbit_row_opportunity.sh graphbig_bfs_small traces -- \
  ./suites/graphBIG/gpu_bench/gpu_BFS/bfs_topo_frontier \
  --dataset ./suites/graphBIG/dataset/small --root 31
```

The compact trace format is:

```text
0xaddress R size_in_bytes
0xaddress W size_in_bytes
```

## Status (as of 2026-06-17)

- PolyBench CUDA builds and runs.
- ISPASS 2009 builds these binaries: `BFS`, `LIB`, `LPS`, `NN`, `NQU`, `RAY`,
  `STO`.
- ISPASS `WP` still fails under CUDA 12.3 because its old Fortran/CUDA path
  calls nvcc without the patched host compiler path and then fails later in the
  generated Fortran/CUDA objects.
- Input-dependent workloads such as ISPASS `BFS`/`NN` need the official data
  package before full runs.
