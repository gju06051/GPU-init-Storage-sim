# Profiling gpu_emulator with Nsight Compute and Nsight Systems

`profile.py` runs the gpu_emulator programs (and BaM's own programs; the
benchmarks' BaM port through `a100/validation_profile.py`) under
Nsight Compute (`ncu`) or Nsight Systems (`nsys`) with fixed settings, and
turns the reports into JSON records next to the program's own record.
`nsight.py` is the library behind it; `metrics/*.txt` are the metric lists.

## Which method for which run

The emulated SSD is a persistent kernel, and that decides what each tool
can do:

| method | runs with the emulator? | gives | use it for |
| --- | --- | --- | --- |
| the program's own JSON record | yes | IOPS, per-phase latencies (`queue_bench`), hit rates, pass times, emulator lag and counts | every experiment; the primary source for time |
| `ncu` kernel replay (`profile.py ncu`) | **no**: ncu serializes every kernel launch, so a workload kernel would wait forever behind the emulator | per-kernel hardware metrics, sections, source-level counters | kernels that run alone: the hit path on a preloaded cache (`cache_bench --preload`), `atomic_probe`, the direct baselines |
| `ncu` app-range replay (`profile.py range`) | **yes**, if the emulator's whole life is inside the range | GPU-wide totals over the range (all SMs, L2, DRAM, PCIe) | the miss path and the queue protocol: counts per device command |
| `nsys` (`profile.py nsys`) | yes | timeline (kernels, NVTX ranges, API calls) and GPU metrics sampled at up to 200 kHz (SM active/issue, warps in flight, DRAM and PCIe throughput, clock) | overlap of emulator and workload, per-pass and per-kernel activity, BaM's programs |

What was found while setting this up:

- A profiler range cannot start while the emulator runs: ncu reports
  "Failed to prepare range" and the process hangs. The programs therefore
  put the emulator's start and stop inside the range (`--profile-range=run`),
  and every range metric includes the emulator. `profile.py` subtracts an
  emulator-only baseline (`queue_bench --threads=0 --idle-ms=N`) per unit
  of time.
- `smsp__sass_*` metrics (SASS instrumentation) are not available in range
  replay; `metrics/range.txt` uses hardware counters only.
- Range metrics have no per-SM instance values, so the emulator's SMs cannot
  be separated from the workload's inside one range.
- Raising the stack limit makes the driver reallocate and clear local
  memory, which a range would count as DRAM writes. The programs do this
  warm-up (and the device printf buffer's) before a range starts.
- **nsys 2023.3.3 (bundled with CUDA 12.3) records all-zero GPU metrics with
  the A100 server's driver 550**; the server's nsys 2023.4.4 records them
  ([a100/README.md](../a100/README.md)). `profile.py` uses the newest
  installation and checks every nsys run: SM Active must be above 1 % while
  the longest workload kernel runs.

The A100's profiles are in
[`docs/data/a100_20261009/`](../docs/data/a100_20261009/): the predefined
suite in `profile/` (campaign step 4, at the boost clock), BaM rows in
`profile_bam_range/` and `profile_bam_nsys/`, source counters in
`profile_source/`, the validation's in `validation/profiles/`; findings in
the [A100 results](../docs/a100_results_20261009.md) and the
[time breakdown](../docs/a100_breakdown_20261010.md#warp-stalls-and-instructions).

## Setup on a new machine

1. **Tools.** `ncu` 2023.3 or newer and the newest `nsys` available.
   `profile.py` searches `PATH`, `/usr/local/cuda*/`, `/opt/nvidia/nsight-*`
   and the HPC SDK, and takes the newest; `NCU=/path/ncu` and
   `NSYS=/path/nsys` override it. On the shared A100 server, `a100/host.sh`
   provides them ([a100/README.md](../a100/README.md)).
2. **Counter permission.** `grep RmProfilingAdminOnly /proc/driver/nvidia/params`
   must show `0`. Otherwise ncu fails with `ERR_NVGPUCTRPERM` and nsys GPU
   metrics are empty. Either an administrator sets
   `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in
   `/etc/modprobe.d/` and reloads the driver (or reboots), or the runs use
   `sudo -E` (keeps the environment; `profile.py` sets `CUDA_VISIBLE_DEVICES`
   itself and drops inherited `GPU_UBENCH_*` variables unless `--inherit-env`).
3. **GPU state.** Use a GPU nobody else uses: before every run `profile.py`
   checks that no other compute process uses it and that little memory is in
   use (other containers' processes do not show up in the process list),
   waits up to two minutes, then stops (`--force` runs anyway and marks the
   records), because profiles and time slices would mix. Persistence mode on,
   MIG disabled. `--gpu` takes the nvidia-smi index (PCI order), the PCI bus
   id or the UUID.
4. **Check.** Run this before anything else:
   ```bash
   python3 profiling/profile.py check --gpu 0
   ```
   The check prints the tools, the permission and whether every metric of
   `metrics/{hit_path,atomics,range}.txt` exists on the chips of `--chips`,
   the A100's ga100 among them (`ncu --query-metrics --chips`; no A100
   needed). With `--gpu` it also runs each method briefly: kernel replay,
   app-range replay, nsys GPU metrics. On a shared GPU, pass `--clock none` to `check` and to the ncu
   runs (`ncu`, `range`, `suite`), as the A100 campaign does: locking the
   clock to base changes a GPU setting.

## Running

Predefined runs (the A100 plan in
[../docs/a100_measurement_plan.md](../docs/a100_measurement_plan.md) uses
these):

```bash
python3 profiling/profile.py suite all --gpu 0
```

| suite | runs | tool |
| --- | --- | --- |
| `hit` | `cache_bench --preload` for 8 B words, 4 KiB rows (`seq_read`, `bam_ptr`) and 512 B rows (`bam_ptr`), uniform and Zipf: BaM kernel and direct kernel; plus two `--set full` reports with source counters | ncu kernel replay, `metrics/hit_path.txt` |
| `atomic` | `atomic_probe --warps=full`, 7 target sets × red/add/cas × 1 and 32 lanes | ncu kernel replay, `metrics/atomics.txt` |
| `range` | emulator-only baseline (100 ms); `queue_bench` raw and bam paths (Optane 4 KiB) and the ideal device; `cache_bench` miss path (4 KiB rows, 8 GiB working set, 1 GiB cache); BaM rows (default: the `block` and `cache` artifact commands) | ncu app-range, `metrics/range.txt` |
| `nsys` | `queue_bench` (Optane 4 KiB), `cache_bench` hit and miss, BaM rows as for `range` | nsys, GPU metrics at 20 kHz |

`--quick` skips the full-set reports and BaM's programs. `--bam-rows` names
the BaM rows of `range` and `nsys`: any `run_bam_suite.py` artifact or suite
row, with pattern payload or the SSD image copied from its inputs (rows whose
inputs are missing, and `readwrite`, are skipped; a `run_bam_suite.py` run
creates the suite's). `--bam-only` runs just those rows, and
`--range-metrics` sets their range metric list. `--clock none`
leaves the GPU boost clock on; the default `base` locks the SM clock to base
during ncu runs, which makes counts reproducible but durations slower than
unprofiled runs. Durations come from the program's own record; ncu is for
counts and ratios.

Single runs: put the program and its arguments after `--`. The program is a
path, or a name under `build/` (`--build DIR` for another build directory,
`--binary BENCH=PATH` for another binary of one of BaM's programs).
`--repeat N` runs everything N times (files get a `_r<k>` suffix, records a
`rep`).

```bash
python3 profiling/profile.py ncu --gpu 0 --metrics hit_path --kernel regex:row_kernel -- cache_bench --preload=1 --mode=row --api=bam_ptr --working-set=512m --cache=1g
```

```bash
python3 profiling/profile.py range --gpu 0 -- queue_bench --ssd=optane --threads=16384 --reqs=4
```

```bash
python3 profiling/profile.py nsys --gpu 0 --freq 50000 -- cache_bench --mode=row --api=bam_ptr --working-set=8g --cache=1g
```

`ncu --set full` instead of a list (`profile.py ncu --set full ...`) adds
source counters (`-lineinfo` is on) for the Nsight Compute UI.
`profile.py ncu --replay application --cache-control none` reruns the
program once per metric pass and keeps each launch's cache state;
`--nvtx-include 'direct pass 1/'` limits it to one pass (the A100
validation's direct mode, `a100/validation_profile.py`). BaM's programs
need the emulated device in the environment, and inherited `GPU_UBENCH_*`
variables only reach the program with `--inherit-env`, for example
`GPU_UBENCH_SSD_PROFILE=optane GPU_UBENCH_SSD_QUEUES=1024 profile.py nsys --inherit-env -- bam/cache ...`
(`run_bam_suite.py --dry-run --rows <row>` prints a row's variables; the
suites' BaM runs set them from the same row definitions, with `--emu-sms`).
`profile.py range` sets `GPU_UBENCH_PROFILE_RANGE=run` for them and deletes
the emulator report (`GPU_UBENCH_REPORT`) of an earlier run first.

## Output and extraction

Every invocation writes `results/<stamp>_profile*/` (git-ignored; `--out`,
`--append` and `--label` as for the other runners; an existing non-empty
directory needs `--append`):

- `profile.jsonl`: one record per run, with these fields:
  - `tool`, `name`, the exact `command`, `env` (the program's `GPU_UBENCH_*`
    and `CUDA_*` variables), `rc`, `timed_out`, `wall_s`,
    `tool_errors`/`tool_warnings` (the tool's `==ERROR==`/`==WARNING==`
    lines; records before 2026-09-27 call them `errors`/`warnings`);
  - `run_id`, `rep`, `cmd_id`, `gpu_state` (clocks, throttle reasons, power,
    temperature and P-state before and after the run) and `warnings` (the
    checks of `ubench/checks.py` on the program's record: stale binary,
    wrong GPU, late emulator, truncated in-flight series, ...);
  - `report` and `log` (and `emu_report` for BaM's programs): paths relative
    to the run directory, so `summarize --reextract` also works on a copied
    directory. A report older than the run is not attached; an extraction
    error is stored in `extract_error` and the run counts as failed;
  - `program`: the gpu_emulator program's own JSON record (the last one, since
    app-range runs the application once per pass), or `bam_output` (parsed
    BaM output of the last application run, `app_runs` passes) plus
    `emu_reports` for BaM's programs;
  - `rows` (ncu): one entry per profiled kernel or range, with numeric
    `metrics` in base units (the unit row of the CSV is applied), `units`,
    text values in `attrs`, `nvtx` (the enclosing NVTX ranges), launch
    attributes (`launch__*`) and device attributes (SMs, L2 size and slices,
    clocks); `rows_filter` records a filter applied at run time, and
    `replay`, `cache_control`, `nvtx_include` the ncu settings;
  - `summary` (nsys): kernels by name, NVTX ranges, and `windows`. Each
    window is an NVTX range or the instances of one workload kernel, with
    the mean of every sampled GPU metric inside it, plus `sanity`;
    `nsys_gpu_index` is the GPU nsys sampled (null: no GPU metrics).
- `environment_<run_id>.json`, written when the run starts: GPU (index, bus
  id, UUID), driver, nvcc, tool versions (selected and installed) and the
  nsys GPU-metrics flag, `RmProfilingAdminOnly`, git and source revision,
  binary hashes, inherited variables; `nvidia_smi_<run_id>.txt`
  (`nvidia-smi -q -d CLOCK,PERFORMANCE,ECC,COMPUTE`); `manifest.jsonl` (one
  line per run, failed ones too); `commands.txt`; one `.log` per run.
  `profile.py` exits with status 1 if a run failed.
- The reports: `*.ncu-rep` (open with `ncu-ui`, or `ncu -i X.ncu-rep --page raw --csv`)
  and `*.nsys-rep` + `*.sqlite` (open with `nsys-ui`; the SQLite tables are
  `CUPTI_ACTIVITY_KIND_KERNEL`, `NVTX_EVENTS`, `GPU_METRICS`,
  `TARGET_INFO_GPU_METRICS`).

```bash
python3 profiling/profile.py summarize results/<stamp>_profile_all
```

```bash
python3 profiling/profile.py extract results/<dir>/hit_row_4096_bam_ptr_uniform.ncu-rep
```

`summarize` prints the derived quantities below (`--format md` or `csv` for
documents); `extract` turns any report into the same JSON.

## Program hooks

| hook | where |
| --- | --- |
| NVTX ranges | `queue_bench`: emulator start/stop, `workload <path>`; `cache_bench`: preload, warmup, `bam pass k`, `direct pass k`, emulator start/stop; `atomic_probe`: `<target>/<op>/lanes<l>/warps<w>` around each measured launch (warm-ups have none); BaM's programs: `bam_emu emulator` around each emulator life |
| `--profile-range=run` | `queue_bench`, `cache_bench`: one cudaProfilerStart/Stop range from before the emulator starts to after it stops |
| `--profile-range=passes` | `cache_bench --preload` or `--hit-only`: one range per measured pass (no emulator running) |
| `--profile-range=workload` | `queue_bench`: the workload kernel alone. For nsys `--capture-range=cudaProfilerApi` only; ncu cannot use it (emulator already running) |
| `GPU_UBENCH_PROFILE_RANGE=run` | BaM's programs (`src/auto_emu.cu`): the same as `--profile-range=run` |
| `queue_bench --threads=0 --idle-ms=N` | the emulator alone for N ms: the baseline of range metrics |
| `atomic_probe --warps=full` | only the full-GPU warp count |

## Metric lists and derived quantities

`metrics/hit_path.txt` (kernel replay; BaM kernel and direct kernel):
duration, instructions, active threads per instruction, issue activity,
achieved occupancy, global load/atomic/reduction instruction counts, branch
uniformity, 15 warp-stall reasons (cycles per issued instruction), L1 hit
rate and requests, local-memory bytes, L2 sectors by operation, L2 hit rate,
DRAM bytes. The summary shows BaM/direct ratios (`x`, `inst_x`, `L2rd_x`,
`dram_x`), active threads per instruction (`thr/ins`), L2 atomic sectors per
word read (`atom/w`), the L1 hit rate and the three largest stall reasons.

`metrics/atomics.txt` (kernel replay; `atomic_probe`): L2 atomic and
reduction requests and sectors as `.sum`, `.avg` and `.max` over the L2
slices, the atomic unit's busy cycles, and the L2 clock. Derived:
- `slices` = sum/avg: the chip's L2 slices (80 on the A100);
- `used` = sum/max: slices the target set effectively uses;
- `ops/L2clk/hot slice` = max / (duration × L2 clock);
- `atom unit busy %`: the busiest slice's atomic unit.

This is the direct test of how contended atomics serialize per L2 slice: on
the A100, 8 adjacent lines use 2.9 slices and 32 use 11.4
([answers to the plan](../docs/a100_results_20261009.md#answers-to-the-plan),
Q2); the simulator's A100 configs model it with 80 atomic units
([residuals §1](../../docs/calibration_residuals_20261012.md#1-atomics-on-few-lines)).

`metrics/range.txt` (app-range): duration, SM active cycles, instructions,
L1 atomic/reduction requests, L2 sectors by operation, L2 hit rate, DRAM
bytes, PCIe bytes. The summary subtracts the rate × duration of an
emulator-only baseline with the same emulator (CTAs, warps per CTA, queues)
and divides by the device commands the emulator completed; without such a
baseline it shows raw totals and says so. This is an approximation: the idle
rate also depends on how many queues are active.

Lists of the A100 validation and time breakdown (`a100/validation_profile.py`,
`a100/campaign.sh` steps 23, 25 and 26): `validation.txt` (per kernel,
Accel-Sim's hardware-correlation statistics), `validation_range.txt` (the
same as app-range totals), `l2_fabric.txt` (L2 sectors that crossed GA100's
two halves) and `stalls.txt` (warp-cycles per stall state over a range).

nsys windows: SM Active, SM Issue, compute warps in flight, unallocated
warps, DRAM read/write and PCIe throughput (% of peak), GPC clock. The
metrics are device-wide: the emulator's SMs are always active, so SM Active
has a floor of emu_sms/SMs (2/108 = 1.9 % on the A100).

## Caveats

- Kernel replay uses `--cache-control all` (caches flushed before every
  pass) and base clocks: hit rates describe a cold L2, durations are not the
  unprofiled ones.
- App-range replay reruns the whole application once per pass; the runs
  must be deterministic (they are: seeded streams, fixed arguments), and the
  range totals mix emulator and workload.
- nsys numbers GPUs its own way (on the shared A100 server not as
  nvidia-smi does), so `profile.py` finds the run's GPU by PCI bus in nsys's
  device list (`nsys profile --gpu-metrics-device(s)=help`) and passes that
  number to `--gpu-metrics-device` (nsys 2024.1 and older) or
  `--gpu-metrics-devices` (newer; chosen from `nsys profile --help`); a GPU
  nsys does not list gets no GPU metrics. The program sees only that GPU
  (`CUDA_VISIBLE_DEVICES=<UUID>`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`).
