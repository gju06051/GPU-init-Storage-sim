# Scaled Figure 11 graph experiment

This experiment runs the authors’ CUDA BFS and one-iteration PageRank/SpMV kernels on GPU-init-Storage-sim. The release configuration models an A100, with the canonical `-vm_mode off` setting for SM address translation. The source paper reports RTX 5000 Ada with a physical SSD. This experiment uses one simulated Optane-profile endpoint, one queue of depth 64, 4 KiB pages and 32 application threads per CTA. Figure 11’s SpMV artifact script configures 32 queues of depth 256. The measured times here cover GPU kernel cycles, including the AGILE polling CTA and its termination. The artifact keeps its CQ kernel running in a separate stream. Here one additional resident CTA runs the same `pollingService2` during each application launch and a device signal stops it when all application CTAs finish. [SC ’25 paper, §4.5](https://doi.org/10.1145/3712285.3759778) · [AGILE graph scripts and kernels](https://github.com/arc-research-lab/AGILE/tree/c644255b45f345fcd3c178159ab277ece2cb1d3d/experiments)

**Inputs.** The GAPBS commit pinned by AGILE generates uniform and Kronecker graphs at scale 7 and edge factor 8. Both have 128 vertices. The uniform graph has 1,924 CSR arcs and the Kronecker graph has 1,170. Their adjacency and edge weights each span two 4 KiB pages. In the SpMV case the image stores columns first, then weights at a page boundary. Row offsets, vectors, output and the norm reside in GPU memory. The input vector starts at (1/N) for every vertex as in the paper artifact. A third correctness pass uses different vector values at different vertices to test the column reads. The norm and every output element are checked against an independent double-precision CPU calculation. The third pass is excluded from the timing breakdown.

For BFS the image contains the adjacency only. Vertex 1 reaches 128 vertices in the uniform graph and 118 in the Kronecker graph. The experiment runs each traversal to the final unchanged frontier and checks all 128 distance labels against a CPU queue-based traversal, including the unreachable vertices.

**Phases.** In each process the first traversal or SpMV iteration starts with an empty software cache, then the application state and outputs are reset and the exact same calculation is repeated with the software cache retained. The cache is sized to fit all touched pages. The runner verifies the cold byte and completion counts and checks that no extra SSD read occurred during warm execution. BaM can additionally issue 512-byte ordering reads. A separate native GPU run reads directly from device-resident arrays. Each graph’s first complete native GPU run is the common denominator (R). With software-cache times (W) (warm) and (C) (cold), the Figure 11 segments are (1), ((W-R)/R) and ((C-W)/R). The cumulative boundaries are (W/R) and (C/R). For BFS all frontier kernel cycles in a traversal are summed, including the final unchanged frontier. The raw warm time is also recorded.

**Reproduction.** Supply an AGILE checkout containing commit `c644255b45f345fcd3c178159ab277ece2cb1d3d`, a built GAPBS checkout at `b5e3e19c2845f22fb338f4a4bc4b1ccee861d026`, a built release simulator and the BaM headers staged by the repository's I/O software bootstrap. From the repository root:

```bash
out=results/agile_sc25_20261201/graph
exp=scripts/experiments/agile_sc25/graph
python3 "$exp/prepare_gap.py" --gapbs /path/to/gapbs --out "$out"
for kind in spmv bfs; do
    python3 "$exp/run.py" --agile /path/to/AGILE --out "$out" --kind "$kind" \
        --tag "release_$kind" --sim AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim
done
```

The runner extracts the original implementation for each mode from AGILE’s pinned Git objects and applies the existing GPU-init-Storage-sim MMIO compatibility patch. In the AGILE kernel only, it moves the application body into a device function and adjusts the CTA index to account for the CQ service CTA. The BaM and native GPU kernels retain their original source bodies. Each result directory contains `summary.json`, compiler commands, kernel and binary hashes, the effective simulator configuration, raw kernel-cycle logs and controller counters. Runs that include a native GPU baseline also produce `breakdown.csv`.

**SpMV launch sensitivity.** The pinned `experiments/run_spmv.sh` passes BaM `--threads=768`. For AGILE it passes `-bd 128`, while `benchmarks/graph-pr/main.cu` sets the compute CTA width from `cfg.thread_dim`. The `-td` default is 1,024. The `-bd` setting contributes to an unused argument of the PageRank kernel. The source-derived pair uses one compute CTA per implementation on the 512-vertex Kronecker fixture. AGILE adds one service CTA with a single polling warp for the one queue pair. A separate 128-thread sensitivity has four compute CTAs. The default simulation uses 32 threads per compute CTA.

Use the same scale-9 fixture for these runs. The 1,024-thread AGILE specialization uses CUDA `__launch_bounds__(1024)` to fit the A100 register budget. Pass `--agile-large-cta` for the 32- and 128-thread controls to use the same generated device instructions and register allocation across AGILE launches. The runner records each requested width and checks the simulator’s actual launch dimensions.

```bash
out=results/agile_sc25_20261201/graph_scale9
exp=scripts/experiments/agile_sc25/graph
python3 "$exp/prepare_gap.py" --gapbs /path/to/gapbs --out "$out" --scale 9
common=(--kind spmv --datasets kronecker --out "$out" --agile /path/to/AGILE
        --sim AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim)
python3 "$exp/run.py" "${common[@]}" --modes bam agile --tag cta_source \
    --app-threads bam=768 --app-threads agile=1024
for width in 32 128; do
    python3 "$exp/run.py" "${common[@]}" --modes agile --tag "cta_${width}_matched" \
        --app-threads "agile=$width" --agile-large-cta
done
```
