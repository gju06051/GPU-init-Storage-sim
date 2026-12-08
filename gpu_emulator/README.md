# gpu_emulator

**BaM's GPU-side execution on real hardware, with a GPU-resident SSD emulator.**

CUDA microbenchmarks that run **BaM's own GPU code** — the NVMe queue protocol
and the software page cache that GIDS builds on — on a real GPU, with the SSD
replaced by a **GPU-resident NVMe SSD emulator**. The target is a machine that
has an A100 but cannot run BaM (no spare NVMe devices, no kernel module, no
root). Everything on the GPU side executes for real and can be timed and
profiled: queues in GPU memory, doorbell writes, completion polling,
page-cache lookups, metadata atomics, the HBM cache itself. Only the device is
modelled.

Uses:

- **Motivation analysis** — what the GPU-side protocol and cache cost on real
  hardware, independent of SSD speed.
- **Calibration input for the GIDS simulator** — the emulator's service model
  is the simulator's (`max(fetch + latency, rate-limited completion)` with the
  reviewed Optane / Samsung envelopes), so the same BaM code can be compared
  on both with the device held fixed.
- **BaM's own programs** — the 14 benchmark programs of the BaM artifact build
  unmodified against the emulator and run the rows the simulator runs.

The directory does not modify the simulator, and its GPU builds do not link
it. It stages BaM's vendored headers from `third_party/bam`; for BaM's programs
it also reads the simulator's `vectoradd.patch`, its input generator and,
when a checkout has them, its generated inputs. Only the builds for the
simulator (`make simbam` and the probes beside it, see
[On the simulator](#bams-own-benchmark-programs)) load its CUDA runtime.

This directory was renamed from `gpu_ubench` to `gpu_emulator`. Use the new
path for builds, runners and profiling. The `GPU_UBENCH_*` environment variables,
the internal `ubench` Python package and the emulated NVMe model identifier
retain their names for compatibility. The [evidence files](../artifacts/README.md) record measurements from the original campaigns.

[Quick start](#quick-start) · [How it works](#how-it-works) ·
[Profiling](profiling/README.md) · [Simulator and project overview](../README.md)

## Results on the A100 (2026-10-09–12)

One A100 80GB PCIe on the shared server (108 SMs, 1410 MHz throughout,
driver 550), every run through [`a100/campaign.sh`](a100/campaign.sh).
Details: [campaign and validation](docs/a100_results_20261009.md) (latest:
[on the 2026-10-12 model](docs/a100_results_20261009.md#on-the-2026-10-12-model)),
[where the framework workloads' time goes](docs/a100_breakdown_20261010.md),
[calibration residuals](../docs/calibration_residuals_20261012.md); data in
[docs/data/a100_20261009](docs/data/a100_20261009); the server's scripts and
analysis tools: [a100/README.md](a100/README.md).

BaM's artifact commands against the artifact logs (A100 + real SSDs), `sum`
latency model
([against the logs](docs/a100_results_20261009.md#against-the-bam-artifact-logs)):

| BaM artifact command | A100 + emulated SSD, time / log |
| --- | ---: |
| block: 512 B on 1 Optane; 4 KiB on 1 / 2 Samsung 980 Pro | 1.00 / 1.00 / 0.96 |
| array, 1 M threads, 1 Optane | 1.33 |
| array, 128 M threads, 1 / 2 Samsung | 1.02 / 1.01 |
| cache Itr0 / pattern P0 (cold) | 1.06 / 1.04 |
| cache Itr1 / pattern P1 (warm) | 1.00 / 1.36 |

- Relative MSE over these ten: 0.024, and 0.009 with the artifact's own BaM
  (upstream 72e11cb7). The warm `cache` iteration takes 0.737 ms (log 0.738).
- BaM's programs: 40 rows (the simulator suite's and the artifact commands),
  9 VERIFIED (result checked), 31 RAN, 0 FAIL. `bfs` and `cc` on the public
  graphs are VERIFIED with the SSD image in GPU memory, at 1.88 / 1.94× the
  artifact's time (1.21 / 1.31× with the artifact's BaM, without the pointer
  fix).

GPU-side findings
([answers to the plan](docs/a100_results_20261009.md#answers-to-the-plan),
[bottlenecks](docs/a100_results_20261009.md#gpu-side-bottlenecks-on-the-a100);
what the simulator models since: [model changes](../docs/simulator_model_changes.md)):

| topic | A100 |
| --- | --- |
| `__nanosleep(n)` | 1410 cycles (1.0 µs) for any n ≤ 1 µs, then 2.0, 4.1, 8.2, 16.4 µs (10 µs asks get 16.4) |
| contended atomics | 80 L2 slices; one address 1.07 ops/ns, CAS 0.34; 8 adjacent lines use 2.9 slices, 32 use 11.4 |
| queue protocol | one command alone 16.3 µs, 32.8 through `read_data` (a second read); one warp 163–173 µs per command, its lanes taking turns on one queue |
| page-cache hits | 41–76× a direct access for 8 B words; BaM's 64-bit statistics counters, which the warp waits for (~250 ns each), take the largest share of the warm path's stall samples |
| launch bound | BaM's `cache` kernel under `__launch_bounds__(64,32)`: 32 registers, 184 B of spills; the suite's ORIG (`-T 0`) warm iteration 0.65 ms at 16 warps/SM, 11.0 ms at 64 (0.70–0.73 ms without the bound) |
| 64 KiB GPU pages | TLB reach 16 / ~2,048 / ~4,096 16-page ranges (+33, +90, +330 cycles); direct random reads 5.8× the 2 MiB pages' time at 4 GiB, 196× at 8 GiB (2 MiB pages: flat to 32 GiB) |
| SSD count | the raw path follows the Optane envelope to 12 SSDs (59.3 MIOPS); `read_data` reaches 94 % of it at 4, 86 % at 12 |
| emulator | posts 2–15 µs late (bfs 39 µs); idle, it slows the warm hit path by ≤ 4 % |

- **Framework workloads** (`benchmarks/`, 47 variants): the BaM port passes
  47/47 in both modes. With BaM's statistics counters off, 22 are NVMe-bound
  (latency-bound, not device-bound), 13 bound by the cache API, 10 by
  compute, 2 by the host ([breakdown](docs/a100_breakdown_20261010.md)).
- **Against the simulator** (the 2026-10-12 model, median simulator / A100):
  framework kernels without storage 0.92; their BaM path 0.88 with BaM's own
  device code on the simulated SMs, rerun on 2026-11-03 with the atomic units
  refitted per operation ([calibration](../docs/readme_calibration.md)).
- **BaM's code itself:** every page-cache access executes one `CCTL.IVALL`
  (the acquire in `acquire_page`, an L1 invalidation) and one
  `MEMBAR.ALL.GPU` (the release in `release_page`); `bam_ptr` reads mark
  their pages dirty, so evicting a page that was only read writes it back.
- BaM has three GPU-execution bugs addressed by patches in
  [`bam_emu/patches`](bam_emu/patches); see
  [BaM's own benchmark programs](#bams-own-benchmark-programs).

## Quick start

Requirements: a GPU of compute capability 8.0 or newer (the target is the
A100); CUDA 12.2 or newer (BaM's doorbell stores use `st.mmio`); a host
compiler that nvcc accepts (the Makefile uses `g++-12` or `g++-11` when
installed; set `HOST_CXX=` otherwise); Python 3; this repository (BaM is
staged from `third_party/bam`). No SSD, kernel module or root.

```bash
cd gpu_emulator
make ARCHS=80 -j8          # build/{env_probe,queue_bench,cache_bench,atomic_probe,page_probe}
make ARCHS=80 -j8 bam      # build/bam/<bench>: BaM's 14 benchmark programs
```

`ARCHS` selects the GPU architectures to build for (compute capability without
the dot): `80` for the A100; `"80 90"` adds H100. Changing `ARCHS`, compiler
commands/flags, BaM source paths or `BAM_PATCHES` automatically restages the
headers and rebuilds the requested targets. Repeating the same settings
leaves existing binaries untouched. `BUILD=build/<experiment>` keeps variants
side by side; do not run concurrent makes with different settings in the same
`BUILD` directory.

The effective Make settings are saved in `<BUILD>/build_config.json`, with a
snapshot beside each successfully built binary (`<binary>.build.json`). Runners
copy those snapshots into `environment_<run_id>.json` as `binary_builds`, keyed
the same way as the binary hashes. This preserves each binary's own settings
after a partial rebuild and also covers `--binary` overrides outside `--build`.
Older binaries without a snapshot have a null entry. These are the declared
build settings; replacing a compiler installation in place still needs a clean
build. Details and follow-up work: [build review](docs/build_refactor_20260927.md).

Suites (before every command each checks that no other process uses the GPU
and waits up to 2 minutes for it; `--gpu` takes an nvidia-smi index, a PCI
bus id or a UUID):

```bash
python3 scripts/run_suite.py env --gpu 0          # environment checks: run first on a new GPU
python3 scripts/run_suite.py smoke --gpu 0        # every program once, a few minutes
python3 scripts/run_suite.py all --gpu 0          # queue, cache and atomic suites (--repeat N for spreads)
python3 scripts/run_bam_suite.py --list --gpu 0   # BaM rows and whether they fit this GPU
python3 scripts/run_bam_suite.py --gpu 0          # BaM programs: simulator suite rows + artifact commands
python3 scripts/summarize.py results/<run>        # tables (--format md for docs)
python3 scripts/compare.py <run A> <run B>        # two runs by configuration: before/after a change, or two GPUs
python3 profiling/profile.py check --gpu 0        # profilers: permission, versions, metric names, one run of each method
python3 profiling/profile.py suite all --gpu 0    # Nsight Compute + Nsight Systems runs; profile.py summarize <dir>
python3 -m pytest tests -q                        # offline tests (no GPU): runners, build, service model, a100 host tools
```

The runners pass the programs only the `GPU_UBENCH_*` variables they set
(inherited ones are dropped with a warning unless `--inherit-env`), exit with
status 1 when a command failed, and refuse to reuse a non-empty `--out`
without `--append`.

Single runs: every program lists its options with `--help`. For example,
BaM's queue protocol at 16,384 threads against the Optane envelope, and a
GIDS-style gather over an 8 GiB working set through a 1 GiB cache:

```bash
./build/queue_bench --ssd=optane --io=4096 --threads=16384 --path=raw
./build/cache_bench --mode=row --api=bam_ptr --row=4096 --dist=zipf --working-set=8589934592 --cache=1073741824
```

### On the A100 machine

On the shared A100 server (no sudo, GPU 2 only), [a100/README.md](a100/README.md)
wraps these steps: the home-directory toolchain (`a100/host.sh`), the campaign
(`a100/campaign.sh`) and the native framework runs (`a100/native.sh`).

1. Clone the repository and use `main`. BaM's sources and
   the simulator files the BaM programs use are tracked; the simulator does
   not need to be built.
2. Build with `ARCHS=80`, then run `run_suite.py env`, `smoke`, `all` and
   `run_bam_suite.py`, as above.
3. Inputs of the suite rows are copied from the simulator's generated inputs
   when the checkout named by `GIDS_SIM_MAIN` (default: the main checkout of
   this repository) has them. Otherwise they are regenerated into
   `gpu_emulator/inputs` with `AccelSim2-GIDS/gids/scripts/make_emogi_graph.py`
   and the suite's payload formula, byte-identical to the simulator's.
4. The artifact `pattern`, `bfs` and `cc` commands need the public-graph
   EMOGI files in
   `$GIDS_SIM_MAIN/AccelSim2-GIDS/gpu_benchmark/generated_inputs/bam_public_graphs_20260921/`:
   `GAP-kron/GAP-kron.bel.{col,dst}` (1.1 + 33.8 GB) and
   `MOLIERE_2016/MOLIERE_2016.bel.{col,dst}` (0.24 + 53.4 GB). Copy them from
   the lab machine; without them the three rows are reported as missing
   inputs. With the SSD image in GPU memory, `bfs` needs ~60 GiB and `cc`
   ~45 GiB: an 80 GB A100 fits both, a 40 GB A100 needs
   `run_bam_suite.py --backing host` (34–53 GB of pinned host memory).

## How it works

```
 workload kernels (BaM code, unchanged)          emulator kernel (2-4 SMs, exclusive)
 ─────────────────────────────────────           ─────────────────────────────────────
 sq_enqueue: ticket, 64 B SQE, tail lock  ──SQ──▶ poll SQ tail doorbells (GPU memory)
             st.mmio SQ tail doorbell            fetch SQEs: CID, SLBA, NLB, PRP1/PRP2
 cq_poll:    scan CQ for CID+phase               due = max(fetch+latency, rate completion)
 cq_dequeue: pos lock, head marks, CQ doorbell   payload → PRP pages (pattern / copy / none)
 page cache: acquire_page / find_slot /    ◀─CQ── fence, 16 B CQE: phase, SQHD, CID
             read_data / enqueue_second             (dw0/dw1: fetch/post timestamps)
```

- **BaM's device code is BaM's.** `make` stages BaM's headers from
  `third_party/bam/include` next to the replacements in `bam_emu/`, records the
  originals' SHA-256 in `build/bam_include/BAM_SHA256`, applies the
  documented patches of `bam_emu/patches` (hashes in `BAM_PATCHES_SHA256`) and
  embeds a digest of both in every result record (`bam_sha256`).
  `make BUILD=build/unpatched BAM_PATCHES=` stages the unpatched originals.
- **`bam_emu/`** replaces BaM's host side. `ctrl.h` keeps BaM's `Controller`
  members and constructor signature but emulates the controller; `queue.h`
  keeps `QueuePair` (same sizing, same `init_gpu_specific_struct`) and sets
  the descriptors as libnvm's `nvm_queue_clear()` does; `buffer.h` makes DMA
  regions plain `cudaMalloc` memory whose "I/O addresses" are GPU virtual
  addresses; `simt/atomic` maps `simt::` onto libcu++ (SwarmIO's patch does
  the same by rewriting sources). The doorbell region is laid out like NVMe
  BAR0 (DSTRD 0), in GPU memory or, with `--doorbells=host`, in mapped host
  memory.
- **`include/emu_ssd.cuh`** is the device: one persistent kernel whose CTAs
  each take a whole SM (all of its shared memory). Lane *j* of a warp serves
  one queue pair. Per emulated SSD a virtual clock implements the rate limits
  (`max(ps_per_cmd, bytes × ps_per_byte)` per command, no banked idle
  credit); the latency is fixed. Payload is written right after the fetch
  (BaM only reads a buffer after its completion entry); completion entries
  are posted in fetch order when due, never into a full CQ, after a fence.
  A queue visit fetches at most 32 commands (`--emu-fetch-cap`), so one deep
  queue cannot hold up the completions of the warp's other queues; a
  command's fetch time is the time of its queue's visit. Since 2026-10-11 a
  visit first posts what is already due, then fetches and copies, then posts
  what fell due meanwhile (`--emu-post-first`), and two 4 KiB reads copy per
  memory round trip (`--emu-pair-copy`): bursts on one queue were posted up
  to ~100 µs late ([A100 follow-ups](../docs/a100_followups_20261011.md#4-the-emulators-completions)).
- Every run reports the emulator's own **post lag** (post time − due time)
  and each queue-owning warp's busy fraction (`warp_busy_fraction`), so a
  saturated emulator is visible instead of silently inflating latencies,
  the **SM clock** it ran at (`sm_cycles_per_ns`; a boost clock can move
  between runs), and every effective option. It also reports
  **internal metrics** of the device side:
  - the active window and the device's own MIOPS;
  - commands in flight, sampled every 10 µs (mean, percentiles, idle
    fraction; `GPU_UBENCH_EMU_SERIES` writes the series);
  - the per-queue distribution;
  - the emulator's time per command.

  The A100 results use them: the emulator's lag per row
  ([answers to the plan](docs/a100_results_20261009.md#answers-to-the-plan),
  Q7) and the commands in flight of the framework workloads
  ([breakdown](docs/a100_breakdown_20261010.md#io-concurrency)).

Device profiles (`--ssd`, or `GPU_UBENCH_SSD_PROFILE` for BaM's programs)
mirror the simulator's reviewed configs:

| profile | latency (max model) | unloaded latency (sum model) | rate | source |
| --- | ---: | ---: | --- | --- |
| `optane` | 11 us | 11 us | 5.1 MIOPS @512 B, 1.5 MIOPS @4 KiB | `AccelSim2-GIDS/gids/configs/storage/intel_optane_p5800x.json` |
| `samsung980` | 324 us | 70 us (fitted to the artifact's `array` rows) | 0.8 MIOPS | `.../samsung_980pro.json` |
| `ideal` | 0 | 0 | unlimited | protocol ceiling |
| `custom` | `--lat-ns` | `--lat-ns` | `--miops`, `--ps-per-byte` | |

As in the simulator, 11 and 324 us are BaM's loaded mean latencies used as
effective inputs: by default (`max` model) a command is due at
`max(fetch + latency, rate completion)`. `--lat-model=sum`
(`GPU_UBENCH_SSD_LAT_MODEL=sum`) makes it due at the rate completion plus
the unloaded latency instead, i.e. queueing plus an unloaded latency. With
the Samsung envelope's fitted 70 µs the A100 runs the artifact's
latency-bound `array` rows (128 M threads, 1 / 2 SSDs) in 537 / 389 ms
against the logs' 525 / 385; the default gives 1219 / 1184 ms, 2.3–3.1× the
logs ([Q8](docs/a100_results_20261009.md#answers-to-the-plan)). `--lat-ns`
(`GPU_UBENCH_SSD_LAT_NS`) sets the latency of the selected model. The default
stays the simulator's rule.

Writes inherit the read envelope by default. To study dirty-page writeback
with a different service cost, set `--write-lat-ns`, `--write-miops`, and/or
`--write-ps-per-byte` on queue/cache benchmarks, or
`GPU_UBENCH_SSD_WRITE_LAT_NS`, `GPU_UBENCH_SSD_WRITE_MIOPS`, and
`GPU_UBENCH_SSD_WRITE_PS_PER_BYTE` for BaM programs (suite runners require
`--inherit-env` for inherited variables). Explicit zero disables that component;
omitted components inherit the read settings. Read and write costs consume the
same per-device virtual clock; completions remain FIFO within each queue.
Effective write settings are included in every emulator record, and comparisons
flag changed or mixed service envelopes. These overrides are experiment inputs,
not calibrated write profiles for the named SSDs.

See [capabilities, limitations and extension ideas](docs/emulator_capabilities_20260927.md)
for the supported experiments and the boundaries of the model, including shared
resource interference, payload ordering and NVMe command coverage.

`copy` images now have independent backing per controller (initialized from the
same image specification); memory consumption scales with the controller count.
Image overlap, alignment, size and read failures are checked before use. Unsupported
commands, namespace/LBA violations and malformed PRP shapes stop the run with a
CUDA error instead of producing a successful CQE. This is fail-fast validation,
not NVMe status/recovery emulation. The explicit GPU correctness checks are:

```bash
make build/emu_validate
python3 scripts/check_emulator.py --gpu 0
```

The checker tests GPU/host image isolation and saved contents, then expects
nonzero exits from six malformed-command probes; timeouts are failures.
See [correctness hardening](docs/emulator_hardening_20260927.md) for compatibility,
save-file naming and remaining limits.

## Programs

| program | measures | key options |
| --- | --- | --- |
| `env_probe` | `%globaltimer` step, SM clock, **GPU stalls** (time slicing, preemption), actual `__nanosleep(n)` in SM cycles and ns for n = 0 … 32 µs, whether a max-shared-memory CTA keeps its SM, eager module loading | `--stall-ms`, `--hogs` |
| `queue_bench` | BaM's queue protocol: IOPS and per-command phases (`cid`, `submit`, `db_to_fetch`, `device`, `poll_detect`, `dequeue`, `cid_release`) with p50/p90/p99 over a 1-in-N sample spread evenly over the iterations (~16 k samples by default); payload checked word by word | `--path=raw\|bam`, `--io`, `--threads`, `--queues`, `--qdepth`, `--queue-map=smid\|warp\|thread`, `--lanes`, `--ctrls`, `--data`, `--doorbells`, `--trace-every`, `--trace-csv`, `--profile-range`, `--threads=0 --idle-ms=N` (emulator alone), `--debug`, and the emulator options below |
| `cache_bench` | BaM's page cache (`page_cache_t`/`range_t`/`array_t`): hit path against a plain device array, miss path through the emulator, hit rate, reads and write-backs issued, SM clock per pass; every value checked | `--mode=elem\|row`, `--api=seq_read\|bam_ptr`, `--dist=seq\|uniform\|zipf`, `--working-set`, `--cache`, `--page`, `--row`, `--preload`, `--hit-only`, `--fresh-passes`, `--gpu-pages=2m\|64k` (and `--gpu-pages-dma`, `--gpu-pages-buffer`), `--profile-range`, and the emulator options below |
| `atomic_probe` | contended global atomics per target set (one word, one sector, one line, 2/8/32 lines, spread) and operation (32-bit by default; 64-bit `red64`/`add64`, and `ref64`/`ref64_used`, the `atomic_ref` fetch_add of BaM's statistics counters), 1 or 32 lanes per warp, with the SM clock of each launch | `--ops`, `--targets`, `--warps` (list or `full`), `--lanes` |
| `page_probe` | `--test=page`: the GPU page size each allocation method gives (`cudaMalloc`, managed memory split per 1 MiB, managed memory), read from L1 TLB misses of a one-thread pointer chase; `--test=reach`: cycles per access against the number of 16-page ranges touched, which gives each TLB level's entries and costs at that page size | `--test=page\|reach`, `--alloc=2m,64k,managed`, `--mib`, `--reps`, `--lines`, `--layouts=range,pages`, `--sm` |

Emulator options of `queue_bench` and `cache_bench` (`include/emu_cli.h`;
their defaults come from the `GPU_UBENCH_SSD_*` / `GPU_UBENCH_EMU_*` variables
below, so both routes set the same fields): `--ssd`, `--lat-model`,
`--lat-ns`, `--miops`, `--ps-per-byte`, `--lba`, `--emu-sms`, `--emu-warps`,
`--emu-idle-ns`, `--emu-post-batch`, `--emu-fetch-cap`, `--emu-fifo-cap`,
`--emu-sample-us`, `--emu-series-cap`, `--emu-debug-q`, `--emu-post-first`,
`--emu-pair-copy`. Every record holds
the effective values (`emu`), the command line (`cmdline`) and the
`GPU_UBENCH_*`/`CUDA_*` environment (`env`). Exit codes: 0 ok, 1 a data
check failed, 2 an error (bad option, CUDA error), 3 a timeout (the run is
abandoned with `_Exit`, since process teardown would wait for the emulator).

- `queue_bench --path=raw` times the calls of BaM's `access_data()` sequence
  one by one; `--path=bam` runs `read_data()` unchanged, including its
  `enqueue_second()` re-read.
- `cache_bench --api=bam_ptr` is GIDS's feature-gather pattern (one `bam_ptr`
  per row). `--preload` builds the warm cache state directly, without the
  emulator, for Nsight Compute; `--hit-only` stops the emulator before the
  measured passes; `--fresh-passes` (default) gives each pass its own segment
  of the index stream, so misses are misses.
- Profiling hooks: NVTX ranges mark the emulator's start and stop, the
  workload, the preload, the warm-up and every pass, and each measured
  `atomic_probe` launch (`<target>/<op>/lanes<l>/warps<w>`).
  `--profile-range` brackets a window with cudaProfilerStart/Stop for Nsight
  Compute's range replay: `run` holds the emulator's whole life, and
  `passes` makes each pass its own range (`cache_bench` without a running
  emulator). See [Profiling](#profiling).

## BaM's own benchmark programs

The 14 programs of `third_party/bam/benchmarks` (block, iodepth-block, readwrite,
array, cache, pattern, reduction, scan, vectoradd, bfs, cc, sssp, sssp_float,
pagerank) build unmodified against `bam_emu` with `make bam`:

- `src/auto_emu.cu` is linked into each program with `--wrap` for
  `cudaFree`, `cudaFreeHost`, `cudaDeviceSynchronize` and `cudaDeviceReset`.
  The emulator (re)starts after every `Controller` construction and stops at
  the last destruction or at exit; while it runs, frees are deferred and a
  device synchronization waits for everything but the emulator.
- `scripts/run_bam_suite.py` runs the simulator suite's 30 rows
  (`AccelSim2-GIDS/gids/scripts/run_bam_artifact_suite.py`, same BaM
  arguments) and the commands of the BaM artifact logs, whose printed numbers
  it records next to ours, run by run. Verdicts: `VERIFIED` (a result check
  passed: bfs iterations and cc components against the CPU reference or the
  artifact log, the image readwrite_write saved, readwrite's read-back,
  vectoradd's flushed C = A + B), `RAN` (clean, no check for that row), `FAIL`
  (non-zero exit, a timeout, `GPUassert`/`Assert:`/`Unexpected error` in the
  output, a required metric missing, or an emulator that completed fewer
  commands than BaM's READ IOs) and `NOT_RUNNABLE` (too little memory,
  missing inputs, or `readwrite_read` without a `readwrite_write` that passed
  in the same run). `--lat-model` sets the latency model of every row,
  `--backing host` keeps SSD images in pinned host memory, and `--build DIR` /
  `--binary BENCH=PATH` run other builds (the experiments of `make exp`).
  `--extra-rows FILE` adds custom rows (JSON lines
  `{name, bench, ssd, args[, env]}`, e.g. `a100/commands/*.jsonl`;
  `--only custom` runs just them).
- Device per row: the simulator row's envelope (Optane → `optane`, Samsung →
  `samsung980`; rows without one → Optane). Payload: `pattern` for programs
  that do not depend on data values, otherwise an SSD image built with the
  simulator's rule (`derive_ssd_image`: the file BaM opens, after its 16-byte
  EMOGI header, at the `-l/-w/-A/-B` offset; the raw file for readwrite).
- vectoradd gets the simulator's documented `vectoradd.patch` (an int
  overflow puts array C on top of A).
- **On the simulator:** `make BUILD=build/sim simbam` builds the same
  programs for GPGPU-Sim, with `src/sim_device.cu` registering each
  `Controller`'s queues so that the simulator plays the SSD with this
  emulator's service model; BaM's page cache and queue code then run on the
  simulated SMs ([BaM's device code](../docs/bam_device_code_20261011.md)).
  `make BUILD=build/sim build/sim/simqb/queue_bench` builds `queue_bench` the
  same way, and `build/sim/simprobe/<prog>` a stand-alone probe such as
  `atomic_probe` ([`a100/atomic_sim.sh`](a100/atomic_sim.sh) runs it).

Environment variables read by the emulated controller and `auto_emu`
(`run_bam_suite.py` sets them per row; `run_bam_suite.py --dry-run --rows
<row>` prints a row's command with them):

| variable | meaning | default |
| --- | --- | --- |
| `GPU_UBENCH_SSD_PROFILE` | `optane`, `samsung980`, `ideal`, `custom` | `optane` |
| `GPU_UBENCH_SSD_LAT_MODEL` | `max`: due = max(fetch + latency, rate completion); `sum`: rate completion + unloaded latency | `max` |
| `GPU_UBENCH_SSD_LAT_NS`, `_MIOPS`, `_PS_PER_BYTE` | override the selected model's latency, the per-command rate, the byte cost (the profile is then reported as `<name>+`) | profile |
| `GPU_UBENCH_SSD_LBA` | LBA size (bytes) | 512 |
| `GPU_UBENCH_SSD_QUEUES` | queue pairs the controller grants (BaM asks for 1024) | 128 |
| `GPU_UBENCH_SSD_DATA` | payload: `pattern` (word w holds w), `none`, `copy` | `pattern` |
| `GPU_UBENCH_SSD_IMAGE` | device contents, `<off>=<file>:<skip>;<off>=zero:<bytes>` (implies `copy`) | — |
| `GPU_UBENCH_SSD_BACKING` | image in `gpu` or pinned `host` memory | `gpu` |
| `GPU_UBENCH_SSD_IMAGE_SAVE` | at stop, write each image region to `<prefix>.r<k>`; the report gets an image spec for a later run | — |
| `GPU_UBENCH_SSD_CAPACITY` | namespace size (bytes) | 1 TiB |
| `GPU_UBENCH_SSD_DOORBELL` | doorbell region in `gpu` or `host` memory | `gpu` |
| `GPU_UBENCH_EMU_SMS`, `GPU_UBENCH_EMU_WARPS` | emulator SMs; warps per emulator SM (≤ 8) | 2, 8 |
| `GPU_UBENCH_EMU_FETCH_CAP` | commands fetched per queue visit (0: all new ones) | 32 |
| `GPU_UBENCH_EMU_IDLE_NS`, `_POST_BATCH`, `_FIFO_CAP` | idle sleep; completions per post round; commands in flight per queue (0: SQ size) | 0, 32, 0 |
| `GPU_UBENCH_EMU_SAMPLE_US`, `GPU_UBENCH_EMU_SERIES_CAP` | in-flight sampling interval (µs); samples kept | 10; 2^20 |
| `GPU_UBENCH_EMU_DEBUG_Q` | record the posts of this global queue index (`queue_bench --debug` prints them) | off |
| `GPU_UBENCH_EMU_POST_FIRST` | a visit posts what is due before fetching, due times against the time of posting (0: fetch first, against the visit's start) | 1 |
| `GPU_UBENCH_EMU_PAIR_COPY` | copy mode: two 4 KiB reads copied per memory round trip (0: one at a time) | 1 |
| `GPU_UBENCH_EMU_SERIES` | write the commands-in-flight series to `<prefix>.<start>.csv` at every stop | — |
| `GPU_UBENCH_REPORT` | append one JSON line per emulator life to this file: the emulator record, `git`, `bam_sha256`, `device`, `env`, `cmdline` | — |
| `GPU_UBENCH_PROFILE_RANGE` | `run`: bracket each emulator life with cudaProfilerStart/Stop (Nsight Compute app-range replay) | — |
| `GPU_UBENCH_GPU_PAGES` | GPU page size of BaM's device memory (`createDma`, `createBuffer`): `2m` (`cudaMalloc`) or `64k` (managed memory with a preferred-location advice per 1 MiB); `run_bam_suite.py` passes it with `--inherit-env` | `2m` |
| `GPU_UBENCH_GPU_PAGES_DMA`, `GPU_UBENCH_GPU_PAGES_BUFFER` | the same for one kind only, overriding `GPU_UBENCH_GPU_PAGES`: `createDma` memory (cache pages, queues, PRP lists) or `createBuffer` memory (page states, translation arrays, counters) | `GPU_UBENCH_GPU_PAGES` |

If the emulator cannot start or stop cleanly, a BaM program exits with code 3
at once.

Patches for BaM bugs that only a real GPU shows (the originals' hashes stay
in `BAM_SHA256`):

| patch | symptom | cause |
| --- | --- | --- |
| `cq_poll_null_outputs` | iodepth-block, readwrite: unspecified launch failure | `poll_async()`/`access_data()` call `cq_poll()` without the head outputs, and `cq_poll()` stores through NULL |
| `flush_skip_unused_slots` | vectoradd: illegal memory access in `flush_cache` | `__flush` indexes `ranges[][]` with the uninitialized translation of never-used cache slots |
| `bam_ptr_page_state_index` | vectoradd: 32 of C's 128 pages never written back | `array_d_t::acquire_page` hands `bam_ptr` the state of the page whose index equals the cache slot, so the wrong page is marked DIRTY |

## Results and evidence

Runs write to `results/<stamp>_<label>/` (git-ignored): one JSONL record per
program run (`<suite>.jsonl`, or `rows.jsonl` for BaM's programs with the
command, binary hash, SSD image, per-run metrics, emulator record, checks
and verdict). Every record carries `run_id`, `rep`, the GPU's clocks,
throttle reasons, power and temperature before and after
(`gpu_state`), its `GPU_UBENCH_*`/`CUDA_*` environment, the revision its
binary was built from (`git`) and `warnings` (stale binary, wrong GPU, lag,
occupancy, bad data, ...). The directory also holds
`environment_<run_id>.json` (GPU, driver, nvcc, git and source revision,
binary and staged BaM hashes, inherited variables),
`nvidia_smi_<run_id>.txt` (`nvidia-smi -q -d CLOCK,PERFORMANCE,ECC,COMPUTE`),
`manifest.jsonl` (one line per command, failed ones too) and `commands.txt`.
`scripts/summarize.py <dir>` prints the tables with medians over repeats and
derived metrics (program time − device window, program/device MIOPS,
Little's law); `scripts/compare.py A B` matches two runs by configuration.

[docs/data/a100_20261009](docs/data/a100_20261009) holds the A100 campaign
(one directory per step), the simulator-side snapshots and the validation
snapshots (`validation_*`, latest `validation_atomfit_20261103`).

## Profiling

[profiling/](profiling) runs the programs under Nsight Compute and Nsight
Systems with fixed settings and extracts the metrics to JSON
(`profile.py`, metric lists in `profiling/metrics/`). The emulator is a
persistent kernel, and that decides which method works:

| method | with the emulator running | use |
| --- | --- | --- |
| Nsight Compute kernel replay | no: every launch is serialized | kernels that run alone: the hit path on a preloaded cache, `atomic_probe`, direct baselines |
| Nsight Compute app-range replay | yes, with the emulator's whole life inside the range; totals include the emulator, and an emulator-only baseline is subtracted | the queue protocol and the miss path, per device command |
| Nsight Systems | yes | timelines, NVTX ranges, GPU metrics (SM active/issue, warps, DRAM, PCIe) per pass and per kernel |

Before profiling on a new machine, run `python3 profiling/profile.py check --gpu N`.
It checks counter permission and the metric names on the chips of `--chips`
(the A100's is ga100), and runs each method once. Use the newest nsys:
2023.3.3 (CUDA 12.3's) records all-zero GPU metrics with the A100 server's
driver 550; the server's 2023.4.4 records them.
[profiling/README.md](profiling/README.md) has the details, and
[docs/a100_measurement_plan.md](docs/a100_measurement_plan.md) says what to
measure on the A100 ([results](docs/a100_results_20261009.md)).

## Checks before trusting a number

- `env_probe`: `stalls.max_gap_ns` near the timer step, `sm_exclusivity.ok`,
  `eager_module_loading`. `run_suite.py` stops when these fail (`--force`
  overrides).
- `emu.post_lag_mean_ns` small against the modelled latency, and
  `emu.cq_full` / `fifo_full_polls` zero unless that is the experiment;
  `ideal` runs at high IOPS need `--emu-sms=4` or more and `--data=none`
  (on the A100, 2 emulator SMs cap ideal-device rows near 75 MIOPS;
  [emulator notes](docs/a100_results_20261009.md#emulator-notes)).
- `emu.device_miops` at the envelope when the device should be the limit,
  and `emu.inflight` large enough for the latency (Little's law). A
  program-level rate below the device's own rate means GPU-side start-up
  and drain.
- `result.bad_data_words` / `bam_bad_words` = 0.
- `result.sm_overlap_with_emulator` = 0. `workload_sms` is what the workload
  had (the emulator's SMs are excluded), so compare runs with the same
  `--emu-sms`; `--preload` runs use every SM.
- One process per GPU: two contexts time-slice, and `env_probe` sees that as
  gaps in its 500 ms spin per SM (on the A100: none beyond the 1.024 µs timer
  step). `env_probe` is repeated up to three times. After background runs,
  check `nvidia-smi --query-compute-apps=pid,name --format=csv` for leftovers.
- The SM clock of the run (`emu.sm_cycles_per_ns`, `cache_bench`'s
  `sm_cycles_per_ns`, `atomic_probe`'s per row): GPU-side results scale with
  it, and a boost clock can move from run to run (normalize, or compare runs
  at the same clock). The A100 of the campaign held 1410 MHz throughout.
- `queue_bench`: `all_threads_resident` (else the rows beyond
  `workload_resident_threads` are occupancy-bound). After changing a
  benchmark kernel, compare `scripts/kernel_resources.py OLD NEW`: extra
  registers cost resident CTAs, and with them the protocol ceiling. On the
  A100, untraced runs (`--trace-every=0 --emu-series-cap=0`) give the traced
  runs' throughput (median ratio 1.000 over 208 pairs;
  [profiling off](docs/a100_results_20261009.md#profiling-off));
  `--trace-every=0` gives exact ceilings, the default takes ~16 k samples.

For profiler numbers, [profiling/README.md](profiling/README.md) lists the
checks: nsys's sanity flag, base clocks under Nsight Compute, and range
totals that include the emulator.

## Pitfalls the framework handles

A persistent kernel never lets the context go idle, and several CUDA
operations silently wait for idle:

- lazy module loading (the CUDA 12 default): the first launch of each kernel
  waits → programs call `emu::require_eager_loading()` first
  (`CUDA_MODULE_LOADING=EAGER`);
- the device printf buffer is set up at the first launch of a kernel that
  uses printf (BaM's page cache does) → `emu::warm_up()` launches one first
  (from `Runtime::start()`, and in `--preload` runs, where it used to delay
  the first measured pass);
- growing the local-memory reservation → `emu::warm_up()` raises the stack
  limit first, and outside profiler ranges, since the driver clears the new
  local memory (DRAM writes);
- `cudaDeviceSynchronize`, `cudaFree` and `exit()` wait for the emulator →
  only after `join()`; watchdogs leave with `std::_Exit`.

Register spills of 1024-thread emulator CTAs went to L2 (the L1 is small once
all shared memory is reserved), so the emulator runs at most 8 warps per SM.

## Limitations

- The emulated SSD has a fixed latency (no tail distribution) and completes
  each queue's commands in fetch order. With the default rule the latency
  does not depend on the queue depth, which overestimates latency-bound
  phases with the Samsung envelope (`--lat-model=sum`, fitted for the
  Samsung envelope only, is the alternative).
- Payload is written at fetch time, so HBM write timing shifts earlier by up
  to the latency. PRPs are GPU virtual addresses: no IOMMU, ATS or P2P
  mapping.
- With doorbells in GPU memory, no PCIe MMIO is involved and data does not
  cross PCIe; the emulator's own polling adds L2 traffic, and it occupies 2–4
  SMs.
- `%globaltimer` advances in 1.024 us steps on the A100; phases shorter
  than ~1 us are only meaningful as means over many commands.
- The BaM version is SwarmIO's vendored copy (`third_party/bam`), plus the three
  patches above.

## Layout

```
Makefile        stages BaM's headers, builds the programs (make), BaM's programs (make bam), experiments (make exp) and the simulator builds (make simbam; simqb/, simprobe/)
bam_emu/        emulated host side of BaM (ctrl.h, queue.h, buffer.h, emu_config.h, gpu_pages.h, simt/atomic), patches/ (experiments/: not applied by default)
include/        emu_ssd.cuh (device emulator and its host runtime), emu_service.h, emu_request.h, emu_image.h (service model, command and image checks), emu_cli.h (shared emulator options), ubench_common.h, ub_profile.h (NVTX, profiler ranges)
src/            env_probe, queue_bench, cache_bench, atomic_probe, page_probe, copy_probe; emu_validate (check_emulator.py); auto_emu.cu (BaM's programs); sim_device.cu (the simulator plays the SSD)
scripts/        run_suite.py, run_bam_suite.py, summarize.py, compare.py, kernel_resources.py, check_emulator.py
ubench/         the runners' shared Python package (GPU selection, provenance, run directories, checks, BaM rows)
tests/          offline tests: runners, build, service model, a100 host tools (python3 -m pytest tests)
profiling/      profile.py (Nsight Compute / Nsight Systems runs and extraction), nsight.py, metrics/*.txt
a100/           the shared A100 server (host.sh, campaign.sh, native.sh), simulator-side probes and the A100 analyses (a100/README.md)
docs/           A100 plan, results and time breakdown; emulator design and review notes; data/ holds the evidence of the documented runs
build/          build output (git-ignored)
inputs/         inputs of BaM's programs, copied or regenerated (git-ignored)
results/        run output (git-ignored)
```

## Documents

- [docs/a100_measurement_plan.md](docs/a100_measurement_plan.md) — pre-flight
  checks, what to measure per question (Q1–Q10), run order.
- [docs/a100_results_20261009.md](docs/a100_results_20261009.md) — the A100
  campaign, the emulator against the simulator (latest: on the 2026-10-12
  model), configs and microbenchmarks.
- [docs/a100_breakdown_20261010.md](docs/a100_breakdown_20261010.md) — the
  framework workloads' bam-mode time split into host, compute, cache API and
  NVMe path, with I/O, stall and instruction metrics.
- [../docs/calibration_residuals_20261012.md](../docs/calibration_residuals_20261012.md) —
  the 2026-10-12 model: atomic units, the A100's host calls replayed, loads
  issued ahead, ITS.
- [a100/README.md](a100/README.md) — the shared A100 server: toolchain,
  campaign, native framework runs and the analysis tools.
- [profiling/README.md](profiling/README.md) — Nsight Compute / Nsight
  Systems setup, methods, metric lists, extraction.
