# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/16_cugraph_pagerank_cc.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/16_cugraph_pagerank_cc.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/16_cugraph_pagerank_cc.json), runner [run.py](run.py)

API: `cugraph.pagerank + cugraph.connected_components` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Input: shared email-Eu-core CSR (V 986, CSR 32,128; minimum degree 1, so no dangling vertices)
- PageRank (α 0.85, max_iter 500, tol 1e-10): maximum error 2.1e-12 against CPU float64 (67 iterations, final L1 7.5e-15)
- Graph configuration: cuGraph iterates in float32 for an unweighted graph, but tol 1e-10 is below float32 rounding precision. `store_transposed=False` failed to converge within 500 iterations (`FailedToConvergeError`); `True` converged only after reaching a float32 fixed point (error 4.2e-9). The PageRank graph therefore uses float64 unit weights + `store_transposed=True`. All file weights are 1.0, so the formula is unchanged. Diagnostics are recorded under `float32_unweighted_diagnostic`.
- CC: 1 component, same partition as union-find. cuGraph label values vary between runs (two values across 3 A100 runs), so comparison normalizes each component to its minimum ID.
- pagerank 4.62 ms, connected_components 10.4 ms
- BaM-stage inputs (`data/derived/16_cugraph_pagerank_cc/`): `csr_offsets`/`csr_indices` int64, `pagerank`/`cpu_pagerank` float64 [986], `cc_labels`/`cpu_cc_min_labels` int64 [986]

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/16_cugraph_pagerank_cc/native/run.py --gpu 0
```
