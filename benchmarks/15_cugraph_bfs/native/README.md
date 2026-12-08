# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/15_cugraph_bfs.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/15_cugraph_bfs.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/15_cugraph_bfs.json), runner [run.py](run.py)

API: `cugraph.bfs` (RAPIDS 26.08 wheel, `benchmarks/.venv`).

- Input: 25,571 email-Eu-core lines → remove 642 self-loops, symmetrize, and deduplicate → V 986, 16,064 undirected edges (CSR 32,128). The 19 IDs appearing only in self-loops are excluded from the vertex set.
- The cuGraph graph uses `renumber=False`; its vertex/edge counts and per-vertex degrees match the CSR.
- Oracle: 986/986 distances match CPU BFS; verified the predecessor BFS tree. From source 0: max level 4, 0 unreachable vertices (per-level counts 1/42/595/334/14)
- bfs 4.77 ms
- BaM-stage inputs (`data/derived/15_cugraph_bfs/`): `csr_offsets` int64 [987], `csr_indices` int64 [32128], `bfs_distances` int32 [986] (-1 = unreachable), `vertex_map` int64 [986] (original IDs)

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venv/bin/python benchmarks/15_cugraph_bfs/native/run.py --gpu 0
```
