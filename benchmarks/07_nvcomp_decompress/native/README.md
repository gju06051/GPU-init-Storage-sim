# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/07_nvcomp_decompress.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/07_nvcomp_decompress.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/07_nvcomp_decompress.json), runner [run.py](run.py)

API: `nvidia.nvcomp.Codec(LZ4, BitstreamKind.RAW)` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- 2 inputs × 16 chunks of 64 KiB: repeated-pattern fixture (compression ratio 125.5) and cuDF header text (compression ratio 2.86)
- Oracle: GPU decompression and a CPU decoder for the public LZ4 block format both reproduce every input byte
- decode 0.57 ms (fixture), 4.16 ms (text)
- BaM-stage inputs: raw LZ4 chunk blob (`data/derived/07_nvcomp_decompress/`)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/07_nvcomp_decompress/native/run.py --gpu 0
```
