# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/28_cugraph_triangle_jaccard.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/28_cugraph_triangle_jaccard.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/28_cugraph_triangle_jaccard.json), runner [run.py](run.py)

API: `cugraph.triangle_count + cugraph.jaccard` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Input: shared email-Eu-core CSR (V 986, m 16,064). Same float32 unit-weight graph as 17; jaccard runs with `use_weight=False`.
- Triangle: 105,461 total (matching the published SNAP value), per-vertex maximum 5,549, 111 vertices with no triangles. All 986 vertices match the CPU.
- Jaccard: 16,064 pairs (u < v, ascending u/v) return in the supplied order. Returned dtype: float32.
- Jaccard oracle: all 16,064 values match CPU `float32(intersection) / float32(union)` bitwise. Division in float64 followed by conversion to float32 also matches all values; reciprocal multiplication (`intersection × (1/union)`) matches only 12,988. 288 pairs have coefficient 0; maximum 0.923.
- All 24 calls (first call + 3 warmups + 20 measurements) produced identical results.
- triangle_count 4.69 ms, jaccard 4.78 ms
- BaM-stage inputs (`data/derived/28_cugraph_triangle_jaccard/`): `csr_offsets` int64 [987], `csr_indices` int64 [32128], `triangles` int64 [986] (cuGraph), `pairs` int64 [16064, 2], `jaccard` float32 [16064] (cuGraph, in `pairs` order), `intersections` int64 [16064] (CPU)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/28_cugraph_triangle_jaccard/native/run.py --gpu 0
```
