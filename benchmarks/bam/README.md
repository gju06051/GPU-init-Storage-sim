# BaM ports: emulator and device-code simulator

BaM API ports of 31 cases (47 variants). The default build produces the
GPU emulator (`ubench`) and actual BaM device-code simulator (`simdev`).

The latest real-A100 measurements comparing GPU-memory-resident `direct` against BaM+emulator are in the [2026-10-14 memory-resident report](../../gpu_emulator/docs/a100_memory_resident_20261014.md). Coverage: 47 variants × two modes × 3 runs, plus 31 original native-framework cases × 3 runs, with each path's timing scope distinguished.

Also available: [SSD scaling measurements](../../gpu_emulator/docs/a100_ssd_scaling_20261014.md) with the existing emulator's bandwidth and IOPS scaled together by 2·4·8×. The emulator implementation and PCIe behavior are unchanged; latency is fixed.

| Execution | Build output | Execution environment |
| --- | --- | --- |
| `ubench` | `build/ubench/bam_workloads` (A100: `UBENCH_ARCH=80`, sm_80) | Real GPU + emulated SSD from the GPU emulator (`gpu_emulator/`, formerly `gpu_ubench/`) |
| `simdev` (default simulator) | `build/simdev/bam_workloads` (sm_90 PTX) | BaM device code on simulated SMs, modeled SSD; statistics counters disabled |

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh                    # Build ubench (A100) and simdev
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py --gpu 0  # Stage 2
benchmarks/.venv/bin/python benchmarks/bam/run_gids.py            # Stage 3
benchmarks/.venv/bin/python benchmarks/bam/report.py              # Native/emulator reports
```

- A100 records and timing boundaries: [measurements](../../gpu_emulator/docs/a100_results_20261009.md), [memory-resident results](../../gpu_emulator/docs/a100_memory_resident_20261014.md).
- `run_gids.py` uses device code, the 108-SM A100 configuration and a 106-SM workload grid cap. Records go to `results/<case>/simdev/<run>/`.
- `report.py` updates native/emulator correctness and timing summaries. Simulator records and [device-code calibration](../../docs/readme_calibration.md) are reported separately.

## Components

- Device kernels: `bam_workloads.cuh` (01–10) and `k_table.cuh`, `k_graph.cuh`, `k_ml.cuh`, `k_media.cuh` (11–31). Storage arrays are read through `Bam<T>` (BaM `array_d_t::seq_read`) or `Direct<T>` (ordinary device arrays).
- Host: `workloads.cu` and `host_*.inc`. `--mode=bam` uses the BaM page cache; `--mode=direct` is the native control running the same kernels.
- Bundles: `bundle.py` (format/verification) and `cases_wave1.py`, `cases_wave2.py`, `cases_wave3.py` (per-case builders). A bundle contains `params.txt`, `image.bin`, `in_*.bin`, and `expected.npz`.
- CPU references: `../scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`. They follow the kernels' operation order; PASS requires **bitwise-identical** outputs.
- Each pass uses the same kernel sequence. Pass 0 has a cold cache; pass 1 has a warm cache.
- `run_gids.py` uses the portable device-code runner in `scripts/run_simulator.py` and checks bundle outputs.
- Probes (not benchmarks): `sim_probe.cu`/`shfl_probe.cu` (opcode costs), `sim_check.cu` (shared addresses), `fma_probe.cu` (FMA), `sim_check2.cu` (integer conversions and `ld.s8`).
- BaM hit-cost probes: `k_probe.cuh`, `host_probe.inc`, `probes.py`, `hit_probe.py`, `hit_probe_report.py`. Results: [hit_cost_analysis.md](hit_cost_analysis.md).

Per-case porting details are in [../PROGRESS.md](../PROGRESS.md) and each case's `ubench/README.md`.

- Proxies: 03 (best-first search on the CAGRA graph), 06 (Floyd sampling). Compare bitwise against CPU references of the same algorithms, and compare recall/contracts against the originals.
- 07/23 use public LZ4/Snappy block-format codecs, not nvCOMP kernels.
- Framework library kernels do not run in the simulator (PTX is extracted only from the main binary).

## Simulator constraints

The simulator extracts PTX from the main executable; original Python/JVM
framework library kernels are not executed directly. Ports use the BaM
accessor or ordinary device arrays and keep their own output oracle.
Independent thread scheduling, memory-order timing and the supported PTX
operations are described in [model changes](../../docs/simulator_model_changes.md).

`ubench` uses non-blocking streams and event waits around the emulator's
persistent kernel. Framework cases use small correctness fixtures; they do
not establish large-input performance.

## Adding a workload

1. Create `<NN>_<name>/` with `config.json` and `native/run.py`. The native runner exports values for the BaM stage to `data/derived/<case>/` (`scripts/native_common.py`).
2. Add kernels to `k_*.cuh`. Read storage arrays through accessor templates.
3. Add a `Workload` struct (`declare`, `setup`, `pass`, `save`) to `host_*.inc` and register it in `make_<group>`.
4. Add a `@register(case, variants)` builder and `outputs(...)`, following `cases_wave3.py`; write a CPU reference with the same operation order, following `scripts/ref_wave3.py`.
5. Run `build.sh` → `run_ubench.py <case>` → `run_gids.py <case>` → `report.py`. Also add entries to `PORTS`, `CATALOG_CASES`, and `GROUPS` in `report.py`. Keep the native/emulator correctness report separate from simulator timing evidence.
