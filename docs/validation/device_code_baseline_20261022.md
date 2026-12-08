# Device-code baseline verification — 2026-10-22

This verifies the default execution-path change, reusable I/O primitives and
experiment definitions. It is not a new workload accuracy campaign or a
physical PCIe/DMA calibration. No GPU measurements or full validation ran.

## Build and offline checks

- CUDA 12.3: the simulator runtime, all 14 BaM device-code programs and the
  framework `simdev/bam_workloads` binary build successfully.
- The public `bootstrap.py simulator` entry point completes with the pinned
  pybind11 dependency and stages the baseline BaM patches, including disabled
  statistics counters.
- Release checks: **227 tests pass**, plus public links, vendored-source
  hashes, 302 bundled evidence hashes and generated-figure checks.
- The release tests include **24 new checks** for environment isolation,
  incomplete-run rejection, I/O primitives and topology definitions. C++
  checks cover interval gaps, parallel lanes, out-of-order reservations,
  overflow and 20,000 comparisons against the original SSD envelope formula.
- The device-code runner isolates inherited settings from each recorded run.
- A source-only export without Git metadata passes the static release checks
  and all 24 new baseline/I/O tests, including compilation of the C++ primitives.

## Bounded simulator runs

| Run | Result | Simulated kernel cycles | Verification scope |
| --- | --- | ---: | --- |
| Device-code array | RAN | 97,746 | Normal exit, 2 reads and 2 completions; no output oracle |
| Framework refine, BaM | PASS | 1,492,715 | Bit-exact IDs/distances in both passes; normal exit and command drain |
| Framework refine, direct | PASS | 88,107 | Bit-exact IDs/distances in both passes; normal exit |

The device-code runs use the full 108-SM A100 GPU configuration with 900 ns
fetch and 1,700 ns completion turnaround. Array parameters are the small
example in the [installation guide](../getting-started/README.md). It is a
setup smoke, not a workload performance measurement.

The framework run uses the existing `01_cuvs_refine` correctness input with
one query, 64 candidates, 64 dimensions and a 1 MiB cache. Its two BaM passes
take 1,339,376 and 153,339 cycles; direct passes take 45,847 and 42,260 cycles.
The workload grid is deliberately bounded for this smoke and does not match
the published framework-validation geometry:

```bash
python3 benchmarks/bam/run_gids.py 01_cuvs_refine \
  --max-queries 1 --passes 2 --block 32 --cache 1048576 \
  --queues 4 --qdepth 16 --grid-sms 1 --jobs 1 \
  --max-cycle 2000000 --timeout 300 --label device_baseline_20261022
```

New records are stored under `benchmarks/results/<case>/simdev/<run>/`.
Each simulator record includes binary, runtime and effective-config hashes.
Published calibration uses the 98 direct/device-code workload pairs.
CUDA event wall times are not simulated GPU timing.

## Remaining integration

The extracted SSD envelope retains its existing timing semantics. The
topology planner validates synthetic shared and independent links, and
keeps SSD scaling independent of PCIe bandwidth. Its output is explicitly
`DESIGN_ONLY`: it does not predict achieved GPU performance.

Timed transport and native DMA admission/completion remain implementation
work under the [I/O model contract](../architecture/io_model.md). Current
device-code payload movement remains functional. Reusable I/O service and
native-memory mechanisms remain available for that integration.
