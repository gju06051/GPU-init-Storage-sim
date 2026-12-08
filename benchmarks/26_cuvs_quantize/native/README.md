# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/26_cuvs_quantize.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/26_cuvs_quantize.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/26_cuvs_quantize.json), runner [run.py](run.py)

API: `cuvs.preprocessing.quantize.scalar.train / transform`, `binary.transform` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- scalar: quantile 0.99 → min −2.5730963, max 2.5733442 (matching values at sorted positions 1310, 260833). 1311 elements clamped to −128 and 1311 to 127
- Oracle: NumPy emulation matches all 262144 codes. DFMA and double rounding both yield 0 mismatches, so this fixture cannot distinguish them
- Evidence for `scalar_fma: true`: libcuvs sm_80 SASS. All 3 quantize kernels use DFMA only, with no DMUL/DADD. The host offset is computed with `mulsd`/`subsd`
- binary: the Python API exposes only `transform`, so it uses a zero threshold (the configured mean cannot be used). All 4096 × 8 bytes match
- scalar train 0.56 ms, transform 0.067 ms, binary transform 0.069 ms
- BaM-stage inputs: min/max, scalar codes, threshold (0), and binary codes (`data/derived/26_cuvs_quantize/`). Metadata includes double-precision hex values and formulas for scale/offset

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/26_cuvs_quantize/native/run.py --gpu 0
```
