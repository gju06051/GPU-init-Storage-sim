# A100 runs on the shared A100 server

Scripts for the [A100 measurement plan](../docs/a100_measurement_plan.md) on a shared server
without sudo (CentOS 7, glibc 2.17). Everything stays in `~/gids-a100`; no GPU setting is changed.
Results: [A100 results](../docs/a100_results_20261009.md) (latest:
[on the 2026-10-12 model](../docs/a100_results_20261009.md#on-the-2026-10-12-model)),
[time breakdown](../docs/a100_breakdown_20261010.md),
[calibration residuals](../../docs/calibration_residuals_20261012.md); data in
[`docs/data/a100_20261009/`](../docs/data/a100_20261009/).

Memory-resident workloads: [October 14 direct/BaM and original-framework results](../docs/a100_memory_resident_20261014.md), with [complete timing tables](../docs/data/memory_resident_20261014/TABLES.ko.md). `run_memory_resident.py` measures both paths serially on hardware; `analyze_memory_resident.py` validates the snapshot and exports CSV/Markdown. It does not launch simulator validation.

SSD scaling: [October 14 bandwidth + IOPS sweep](../docs/a100_ssd_scaling_20261014.md), covering all 47 framework variants and 40 BaM suite/artifact rows at 1×/2×/4×/8×, three processes per setting. `run_ssd_scaling.py` uses existing emulator options; latency, emulator implementation, and PCIe behavior stay unchanged. `analyze_ssd_scaling.py` exports the [complete comparison tables](../docs/data/ssd_scaling_20261014/TABLES.ko.md).

Larger inputs: [October 26–28 scaled tiers](../docs/a100_scaled_tiers_20261026.md) — the framework ports at 2·8·32 GiB of storage with a 4 GiB cache at SSD 1×–8×, one process at a time on one GPU (`run_scaled_tiers.py`, `analyze_scaled_tiers.py`).

Working sets: [October 28–29 WSS90 per variant × tier](../docs/a100_working_sets_20261028.md) at 4 KiB, 64 KiB and 2 MiB pages, from page traces of the same runs (`run_scaled_tiers.py --trace auto`, `pull_traces.py`, `working_set_tables.py`).

- **Host mode (current):** [`host.sh`](host.sh) runs a command on the server with a conda toolchain in
  `~/gids-a100/opt` (CUDA 12.3.2 nvcc V12.3.107, g++ 11.4 on a glibc 2.17 sysroot via [`hostcxx.sh`](hostcxx.sh),
  ncu 2023.3.1.1; [`setup_host.sh`](setup_host.sh)), the lab machine's versions. Its sm_80 SASS equals the
  container build's for all 92 emulator binaries and the BaM port. nsys is the host's 2023.4.4: the lab's
  2023.3.3 records all-zero GPU metrics with this driver (550).
- **GPU confinement:** `A100_GPU` names the GPU (ours: 2); CUDA sees only it, and `host.sh` refuses to start while
  another process uses it. nsys numbers GPUs differently from nvidia-smi there (PCI c1 is nsys 3,
  nvidia-smi 2), so `profile.py` maps the GPU by PCI bus.
- **Container mode:** [`Dockerfile`](Dockerfile) and [`dock.sh`](dock.sh), used for the 2026-10-06 setup and,
  once Docker access returned on 2026-10-09, for the native framework runs ([`native.sh`](native.sh): one runner
  per container, in a copy of `benchmarks/`, `--pid=host` for the runners' GPU-placement checks).

| Step | Command (from `./gpu_emulator`) |
| --- | --- |
| sm_80 builds | `A100_GPU=2 JOBS=8 a100/host.sh a100/build_all.sh` |
| BaM port | `cd ../benchmarks && UBENCH_ARCH=80 A100_GPU=2 ../gpu_emulator/a100/host.sh bash bam/build.sh ubench` |
| Campaign | `A100_GPU=2 nohup setsid a100/campaign.sh a100_<date> > ~/gids-a100/tmp/campaign.log 2>&1 < /dev/null &` |
| Native frameworks | `A100_GPU=2 nohup setsid a100/native.sh native_<date> > ~/gids-a100/tmp/native.log 2>&1 < /dev/null &` |

- **Campaign:** [`campaign.sh`](campaign.sh) runs numbered groups of steps: 0–7 the plan's runs for Q1–Q10 (tools and
  timing, BaM's programs and variants, the microbenchmark suites, the framework workloads, profiles, GPU pages, SSD
  count and doorbells), 8–30 the A100 follow-ups (beyond PCIe, sensitivity, validation, config microbenchmarks, the
  time breakdown, runs without BaM's statistics counters). It skips finished steps on a rerun
  (`a100/campaign.sh <campaign> STEP...` runs only those) and stops if another process appears on the GPU.
- **Inputs:** copied from the lab machine (git-ignored): `generated_inputs/bam_compat`, the public graphs'
  `.bel.{col,dst}`, and `benchmarks/{data,upstream,runtimes,wheelhouse}`.
- **Not on the host:** RAPIDS, DALI and Spark wheels need glibc 2.28, so native framework runs need the container
  ([`native.sh`](native.sh)).
- **Also here:** `commands/` (the campaign's command files and custom rows), `metrics/orig_local.txt` (step 11's
  spill profiles), `patches/block.patch` (BaM's `block` with 32 device paths),
  [`build_upstream_bam.sh`](build_upstream_bam.sh) (the artifact's own BaM, upstream 72e11cb7).

## Analysis and simulator-side tools

Run from `gpu_emulator/`; each script's `--help` gives its inputs and outputs. The commands of the 2026-10-12 round:
[residuals, Reproduce](../../docs/calibration_residuals_20261012.md#reproduce).

| Tools | Use |
| --- | --- |
| `validation_profile.py`, `analyze_validation.py` | emulator-vs-simulator validation: profiles (step 23), tables; `--snapshot` / `--from-snapshot`, `--snapshot-name` (latest: `validation_atomfit_20261103`) |
| `far_l2_build.sh`, `far_l2_a100.sh`, `analyze_far_l2.py` | [October 26 far-L2 probes](../../docs/a100_far_l2_20261026.md): warps by L2 half, the targets' home moved by 8 KiB, weak and volatile loads beside atomics, BaM's hit cells |
| `gap_probes_a100.sh`, `gap_probes_sim.sh`, `gap_calibrate_sim.sh`, `analyze_gap_probes.py` | [October 13–14 experimental gap probes](../../docs/a100_gaps_20261013.md): per-warp hit spans, loads beside atomics, and PTX costs; whole validation deferred, canonical configs unchanged |
| `ncu_source_stalls.py` | per-instruction warp-state sampling from an existing Nsight Compute report; importing a report needs no GPU |
| `nsys_host_timeline.py`, `nsys_host_gaps.py` | from Nsight Systems exports, a pass's host calls in order (BaM's programs cut at their `cudaEventRecord` pair) and its GPU-idle gaps (standard library: run on the A100 host) |
| `host_replay.py` | those host calls replayed around other kernel times (the simulator's, in `analyze_validation.py`; `--check`: the A100's own) |
| `analyze_breakdown.py`, `analyze_design_gaps.py` | the frameworks' bam-mode time split; the simulator's design gaps |
| `working_set_pilot.py` | tables of the [working-set pilot](../../benchmarks/bam/working_set_20261026.md) (2026-10-28) from its run snapshots |
| `trace_plan.py`, `pull_traces.py` | [working-set](../../benchmarks/bam/working_set_20261026.md) runs (`run_scaled_tiers.py --trace auto`): the page trace's samples per run; on the lab machine, the traces pulled, analyzed and freed on the server |
| `working_set_tables.py` | tables, CSV and figures of the [working-set runs](../docs/a100_working_sets_20261028.md) from their analyses and snapshot (`--overview`: the top README's figure) |
| `atomic_sim.sh`, `hitcells_sim.sh`, `analyze_atomic.py` | simulator runs of `atomic_probe` (`make BUILD=build/sim build/sim/simprobe/atomic_probe`) and of the hit probe's cells (BaM's own device code); `atomic_probe`, A100 against simulator (`--export` JSON) |
| `run_simdev_frameworks.py`, `analyze_bam_device.py` | the framework workloads with BaM's own device code on the simulator; tables against the A100 (`--write`, `--name`) |
| `sass_load_window.py` | ptxas's load window from `cuobjdump -sass` (the simulator's `-gpgpu_ptx_hoist_regs`) |
| `build_config_ubench.sh`, `run_accelsim_tuner.sh`, `analyze_config_ubench.py`, `sim_config_ubench.py`, `analyze_numa_probe.py` | config microbenchmarks and the Accel-Sim tuner (step 24), the same probes on the simulator, GA100's L2 halves |
| `analyze_memory_resident.py`, `analyze_sensitivity.py`, `compare_direct_runs.py`, `compare_its_trace.py` | frameworks (native and direct/BaM ports) on the A100; the sensitivity study; two direct-mode simulator runs; a warp's queue protocol lane by lane |
