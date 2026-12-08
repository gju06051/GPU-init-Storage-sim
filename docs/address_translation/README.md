# GPU address translation in GIDS

A single-GPU virtual-memory timing model for the Accel-Sim 2.0 backend:
per-SM L1 TLBs, a shared L2 TLB, translation MSHRs, a hardware page-walker
pool with a page-walk queue and page-walk cache, and a 4-level radix page table
whose PTE reads travel through the ordinary interconnect, L2 and HBM. It is off
by default; with `-vm_mode off` the simulator is bit-identical to the version
it was built on.

| Document | Contents |
| --- | --- |
| [design.md](design.md) | Architecture, request semantics, capacities, statistics, what is not modelled |
| [source_manifest.md](source_manifest.md) | Zoon17 baseline provenance and license; the papers behind the paper profile's defaults |
| [validation.md](validation.md) | Validation commands, results and the binaries they apply to |
| [refactoring_validation.md](refactoring_validation.md) | 2026-09-27 refactoring, boundary regressions and before/after verification |
| [hardening_validation.md](hardening_validation.md) | Follow-up fixes: L1 reply routing, same-cycle LRU, queue bounds, mapping/address guards and stricter validation |
| [hw_profile.md](hw_profile.md) | Hardware profiles: `ampere_a100` (topology and latencies measured on an A100 since 2026-10-10) and `ampere_h100` (published reverse engineering): parameters, sources, open questions |
| [A100 config microbenchmarks](../../gpu_emulator/docs/a100_results_20261009.md#config-microbenchmarks) | TLB probes on an A100: an L1 TLB per SM, GPC TLBs of 8 SMs, pages filled per walk, launch flushes, latency per level |
| [bam_campaign.md](bam_campaign.md) | The server's BaM artifact campaigns re-run with translation on: setup, checks, state, how to follow and compare the results |

The baseline is in `main` (merged from `feat/address-translation` on
2026-10-04). The Avatar and SoftWalker re-implementations that branched from
it were removed on 2026-10-26.

## Build

The runtime is the usual `libcudart.so` of the GIDS build. Build it into its
own build directory so that running experiments keep their binary:

```bash
cd AccelSim2-GIDS
GIDS_GPGPU_BUILD=$PWD/gpu-simulator/build/vm \
  ./gids/scripts/build_runtime_artifacts.sh --jobs 16 --cuda /usr/local/cuda-12.3 --skip-gids-tools
make -C gpu_benchmark/benchmarks/prepare gids_vm_translation_probe
```

## Run

Append options to `gpgpusim.config` (or pass them with the runners'
`--config-overrides`):

```text
-vm_mode full                 # off | ideal | ideal_l2tlb | full
-vm_page_size 65536           # 4096 | 65536 | 2097152 (one size per run)
-vm_mapping_policy contiguous # contiguous | chunk_shuffle | page_shuffle | identity
-vm_mapping_seed 1
```

All structure sizes, latencies and ports have `-vm_*` options (see
`design.md` §2.1 or the option dump at the top of every run). A run with
translation enabled prints a `gpu_vm_*` statistics block after every kernel
and a final `gpu_vm_drain: clean=1 ...` line.

GIDS fixture runners forward extra config lines:

```bash
python3 gids/scripts/run_stage1_v2_native_validation.py --out-dir OUT \
  --gpgpu-build gpu-simulator/build/vm/gpgpu-sim --config-overrides "-vm_mode full"
python3 gids/scripts/run_native_writeback_validation.py --out-dir OUT \
  --gpgpu-build gpu-simulator/build/vm/gpgpu-sim --config-overrides "-vm_mode full"
```

The defaults are the paper profile (design §2.1). The published-hardware
profile adds:
- a per-GPC TLB level;
- 16 sub-entries, filled together by one walk;
- XOR set indexing;
- a sliced shared TLB with victim buffers;
- TPC-shared L1 TLBs;
- NVIDIA's page-table formats and 2 MiB pages.

Kernel launches do not flush the TLBs, as measured on an A100
([config microbenchmarks](../../gpu_emulator/docs/a100_results_20261009.md#config-microbenchmarks)).
See [hw_profile.md](hw_profile.md). Append its lines to a
config together with `-vm_mode full`:

```bash
grep -v '^#' gids/configs/vm/ampere_a100.vm.config >> gpgpusim.config   # A100
grep -v '^#' gids/configs/vm/ampere_h100.vm.config >> gpgpusim.config   # H100
```

`run_vm_translation_validation.py --profile ampere_a100` applies the A100
translation profile to its probe runs. For a BaM device-code experiment,
combine the GPU configuration with the required `-vm_mode full` and profile
settings, then pass that configuration to `scripts/run_simulator.py --config`.
BaM's own metadata and cache loads follow the same SM translation path as
other GPU instructions. Device DMA has a separate address/visibility contract
in the [I/O design](../architecture/io_model.md).

## Validate

```bash
python3 gids/scripts/run_vm_translation_validation.py --out-dir OUT \
  --build gpu-simulator/build/vm/gpgpu-sim \
  --ref-build <unmodified build>/gpgpu-sim --jobs 16
python3 -m unittest gids/scripts/test_vm_translation_invariants.py
python3 gids/scripts/vm_translation_invariants.py path/to/stdout.txt
```

The first command runs the probe under every mode, page size, placement policy
and a minimum-capacity stress configuration, and checks equivalence,
host-verified data, conservation invariants and behavioural properties
(`report.json`, `summary.md`). The probe's `--pattern random|linear|small|mixed`
option only changes the data values (and hence their compressibility); the
default `random` is what the baseline runs use.
