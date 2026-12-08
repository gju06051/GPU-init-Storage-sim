# Install and run

Use a Git clone or a source archive produced by `scripts/package_source.py`.
Commands below run from the repository root. The A100 toolchain used for the
retained results is CUDA 12.3.2 with GCC 11; CUDA 12.2 or newer is needed for
BaM's `st.mmio` instructions. Python 3.11 is used for the offline release checks.

## Prerequisites

On Ubuntu, the simulator build needs a C++ compiler, CMake 3.17 or newer,
Make, Git, Bison, Flex, Python development headers, zlib development headers
and OpenGL development headers. Install CUDA separately and select its root.
The GPU emulator needs nvcc, a supported host compiler, Make and patch.

```bash
# Example system packages (requires administrator privileges):
sudo apt-get install build-essential g++-11 cmake git bison flex patch \
  python3-dev python3-venv zlib1g-dev libgl1-mesa-dev
python3 scripts/bootstrap.py simulator --cuda /usr/local/cuda-12.3 --check
```

The bootstrap script installs no system packages. It fetches pybind11 at the
pinned revision in [dependencies.json](../../third_party/dependencies.json),
builds into ignored directories and leaves existing dependencies intact.

## Simulator

```bash
python3 scripts/bootstrap.py simulator --cuda /usr/local/cuda-12.3 --jobs 4
python3 scripts/run_simulator.py --out results/array_smoke -- \
  gpu_emulator/build/sim/simbam/array \
  --threads 64 --blk_size 64 --reqs 1 --pages 64 --queue_depth 16 \
  --page_size 512 --num_elems 4096 --gpu 0 --n_ctrls 1 --num_queues 4 --random false
```

Check `result.json`, `stdout.log` and `stderr.log` in the new run directory.
`RAN` means normal simulator exit and drained NVMe commands; the raw array
program has no output oracle. Framework runs additionally verify their
outputs. Use recorded kernel cycles for GPU timing; a simulated binary's
CUDA event times are host wall times. This short example checks setup, not
full-workload accuracy, and needs no physical GPU or SSD.

The runner supplies the measured emulator turnaround (900 ns fetch,
1,700 ns completion) on top of the selected GPU config. Override these with
`--fetch-ns` / `--post-ns` only for an explicitly different experiment; the
effective config hash and values are recorded.

The default build produces all 14 BaM programs with their actual device code
and statistics counters disabled, matching the calibration baseline.
For standalone CPU component tools, run
`python3 scripts/bootstrap.py tools --jobs 4` from the root.

## BaM and AGILE

Build the simulator as above. The following builds install the two PTX workloads under
`gpu_emulator/build/io_software`. AGILE's build fetches the pinned research source from
ARC Lab. To build offline, pass `--agile-source /path/to/AGILE` at the pinned commit.
The source license is PolyForm Noncommercial 1.0.0. [Dependency revisions](../../third_party/dependencies.json) · [Third-party notices](../../THIRD_PARTY_NOTICES.md)

```bash
python3 scripts/bootstrap.py io-software --software-mode bam --cuda /usr/local/cuda-12.3
python3 scripts/bootstrap.py io-software --software-mode agile --cuda /usr/local/cuda-12.3

profiles=AccelSim2-GIDS/gids/configs/io_software
for mode in bam agile; do
  python3 scripts/run_simulator.py --software-mode "$mode" --out "results/page_read_$mode"
  python3 scripts/run_simulator.py --software-mode "$mode" --io-config "$profiles/page_read_eviction.json" --out "results/evict_$mode"
done
python3 scripts/run_simulator.py --io-config "$profiles/agile_prefetch.json" --out results/prefetch_agile
```

Use a fresh output directory for each run. The default
[workload config](../../AccelSim2-GIDS/gids/configs/io_software/page_read.json) specifies
the software mode, working set (`pages`), capacity (`cache_pages`) and number of
`passes`. The CLI mode overrides the JSON mode. Each pass uses one application warp
to read 32 adjacent 64-bit words from each 4 KiB page in ascending order. The cache
persists across passes. The SSD, queue depth (64), single I/O queue, PATTERN data and
A100 configuration are common to both modes. `--config` selects the GPGPU-Sim
hardware configuration. `--io-config` selects the software experiment.

BaM executes its page cache and `seq_read`. AGILE uses the upstream CLOCK cache,
GPU array lookup, SQ submission and CQ poller, with its CPU cache disabled. Each
AGILE kernel launches an application CTA and a polling CTA. On a miss, the host-side
adapter provides simulator queue addresses and the endpoint performs functional DMA.
The software paths execute on simulated SMs. Running requires neither a physical
SSD nor the upstream kernel driver. In the
[prefetch profile](../../AccelSim2-GIDS/gids/configs/io_software/agile_prefetch.json)
the application calls AGILE's nonblocking `prefetch()` one page before use.
Set the lookahead to zero for demand reads. A positive distance must reach at
least one page in the working set. [Source survey and application coverage](../architecture/gpu_io_software.md)

A configured workload returns **PASS** after normal simulator exit, drained NVMe I/O,
verified data on every pass, enough cold-read traffic to fill the working set,
and zero warm reads when it fits in cache. Read `result.json` fields `passes` for kernel cycles and per-pass
NVMe counter deltas, `controllers` for peak in-flight requests, and `verified_output`
for checked words and mismatches. Repeated reads served from the cache can have
positive cycles and zero SSD reads. BaM can issue a 512-byte ordering read in
addition to a page fill. AGILE acknowledges CQ entries in groups of 32, so short
runs can complete with zero CQ doorbells. The default workload measures a single
application warp. AGILE's cycles include its polling CTA, and its timings have yet
to be calibrated against AGILE on hardware.

To compare address translation, apply the same A100 TLB and page-walker
profile to both software stacks. The GPU VM page size in this profile is 2 MiB.
The software cache and SSD transfer unit in the workload is 4 KiB.
The per-kernel `gpu_vm_*` counters in `stdout.log` include GPU accesses from
application and queue-handling code. [Translation model and DMA scope](../address_translation/README.md)

```bash
configs=AccelSim2-GIDS/gids/configs
vm_config=$(mktemp)
cat "$configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config" > "$vm_config"
printf '\n-vm_mode full\n' >> "$vm_config"
cat "$configs/vm/ampere_a100.vm.config" >> "$vm_config"
for mode in bam agile; do
  python3 scripts/run_simulator.py --config "$vm_config" --software-mode "$mode" --out "results/vm_$mode"
done
```

## GPU emulator

```bash
python3 scripts/bootstrap.py emulator --cuda /usr/local/cuda-12.3 --arch 80 --jobs 4
python3 gpu_emulator/scripts/run_suite.py env --gpu 0
```

Execution requires a compatible NVIDIA GPU and driver. Select your own GPU;
no fixed server, GPU ordinal or personal worktree is required. See the
[emulator guide](../../gpu_emulator/README.md) for workload commands. The
[A100 server recipes](../../gpu_emulator/a100/README.md) are optional laboratory
recipes, not prerequisites for this installation.

## Framework workloads and native libraries

[Framework setup](../../benchmarks/README.md#running) documents the per-library
Python environments. `python3 scripts/bootstrap.py native` prepares the base
native environment; Faiss, cuSpatial, Spark and DALI use their documented
separate profiles. `CONDA_BIN` can select the Faiss installer; its default is
`conda` on PATH. Native-library installation is optional for the simulator
and emulator. Use `GIDS_TREE`, `UBENCH_ROOT` or `--tree` only to select a
separate checkout deliberately.

The framework runner defaults to **device code and the full 108-SM A100
configuration**, with a 106-SM workload grid cap matching the measured
emulator geometry. It writes fresh `results/<case>/simdev` records and leaves
the historical per-case `gids/result.json` files unchanged:

```bash
bash benchmarks/bam/build.sh simdev
python3 benchmarks/bam/run_gids.py 01_cuvs_refine --max-queries 1 --jobs 1
```

Framework input preparation is required as described in the framework guide.
Use `--gpgpusim-config` for an explicitly different GPU configuration and
`--grid-sms` to select its workload grid. A smaller smoke geometry is not a
new full-A100 calibration.

## Documentation and offline checks

```bash
python3 scripts/bootstrap.py docs
.venvs/docs/bin/python scripts/check_release.py
```

This checks the packaged measurement fixtures, documentation links, generated
figures and CPU-only Python tests. To check only the bundled evidence hashes,
run `python3 scripts/fetch_artifacts.py --check --bundled`.
The optional A100 logs are included in a separate archive. To restore and
verify one campaign from that archive, run:

```bash
python3 scripts/fetch_artifacts.py --group a100_20261009
python3 scripts/fetch_artifacts.py --check --group a100_20261009
```

[Evidence files and provenance](../../artifacts/README.md)
