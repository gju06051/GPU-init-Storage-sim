# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/23_nvcomp_codecs.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/23_nvcomp_codecs.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/23_nvcomp_codecs.json), runner [run.py](run.py)

API: `nvidia.nvcomp.Codec(Snappy / LZ4, BitstreamKind.RAW)` (nvCOMP 5.3 wheel, `benchmarks/.venv`).

- Input: 1 MiB of cuDF header text, 16 chunks of 64 KiB
- Snappy 329,667 B (compression ratio 3.18), LZ4 366,984 B (compression ratio 2.86, per-chunk sizes match the 07 export)
- Oracle: GPU Snappy decompression and the CPU decoder for the public raw Snappy format both reproduce every input byte. LZ4 blocks also round-trip through the CPU decoder
- Snappy encode 7.05 ms, decode 0.77 ms (1.36 GB/s), LZ4 encode 8.60 ms
- BaM-stage inputs (`data/derived/23_nvcomp_codecs/`): `compression_text.snappychunks` (16 B alignment per chunk, zero padding), `snappy_comp_offsets`/`snappy_comp_sizes`/`raw_sizes`/`lz4_comp_sizes` (int64 [16])

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/23_nvcomp_codecs/native/run.py --gpu 0
```
