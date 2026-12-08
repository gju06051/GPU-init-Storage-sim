# Scaled DLRM inference experiment

This experiment follows the batch-size axis of Figure 8 in the AGILE SC ’25 paper. Each run processes two minibatches on GPU-init-Storage-sim. It reads FP32 embedding vectors through either upstream AGILE or BaM, computes their component-wise means, projects the dense features with ReLU, and concatenates the two vectors. A CPU implementation checks every output component for both minibatches. [AGILE paper, §4.4](https://doi.org/10.1145/3712285.3759778)

| Parameter | This experiment |
| --- | --- |
| Samples per minibatch | 1, 2, 16 |
| Input per sample | 26 categorical IDs and 13 dense features |
| Embedding table | 16 rows of 1,024 FP32 values on the simulator’s COPY-backed SSD |
| Cache | 32 slots of 4 KiB; the full 64 KiB table fits |
| Storage | One Optane-profile endpoint, one queue pair, depth 64, 512-byte LBAs |
| GPU | Canonical 108-SM A100 at 1.41 GHz |

The input is synthetic. Each sample selects four rows repeatedly across its 26 IDs. Minibatch 2 reads a disjoint group of rows. At batch sizes 2 and 16, samples alternate between two groups, so additional samples at batch 16 increase reuse of the same table. An independent formula generates the expected values for every row and component.

At build time the script extracts the pinned artifact’s `mean_embedding_kernel` and `concate_kernel` for each stack and the AGILE `prefetch_embedding_kernel` for asynchronous execution. It checks that the synchronous and asynchronous AGILE mean and concatenation definitions agree. In synchronous runs, data arrives on demand. In asynchronous runs, the compute stream submits lookup IDs for minibatch *n* before computing minibatch *n−1*. A separate GPU stream executes AGILE’s completion service throughout each run. The shared simulator adapter uses the upstream clock replacement cache and a share-table implementation that is idle on this read-only path. [AGILE DLRM implementation](https://github.com/arc-research-lab/AGILE/tree/c644255b45f345fcd3c178159ab277ece2cb1d3d/benchmarks/app-dlrm-criteo-async) · [BaM DLRM implementation](https://github.com/arc-research-lab/AGILE/tree/c644255b45f345fcd3c178159ab277ece2cb1d3d/baseline/benchmarks/dlrm-criteo-bam)

The measurement spans from a GPU clock marker before the first operation through another marker after the last concatenation, including asynchronous startup and drain of the minibatch pipeline. Controller registration and image setup precede the stream launches. The stop signal is written after the final timestamp. Host output verification follows device synchronization. Each speedup divides BaM cycles by the corresponding mode’s cycles at the same batch size. The simulator reports four `clock64` ticks per core cycle. The paper timed Criteo inference on physical hardware and included bottom and top multi-layer cuBLAS networks, a final output and sigmoid, a 2 GiB cache, and a much longer input stream. The experimental driver substitutes one 13→1,024 projection and finishes at feature concatenation.

From the repository root, point the runner at a local checkout of the pinned AGILE commit. CUDA 12.3, a compatible host C++ compiler and a built GPU-init-Storage-sim runtime are required.

```bash
python3 scripts/experiments/agile_sc25/dlrm/run.py \
  --source /path/to/AGILE --batches 1 2 16 --jobs 3
```

`results/agile_sc25_20261201/dlrm/comparison.csv` records cycles, checked values, SSD commands and bytes, peak requests in flight, and BaM-normalized speedups. Each run retains its simulator config and logs. The build and measurement manifests record source and executable hashes. A smaller `--width 64` setting is available for diagnostic runs.

## Recorded Figure 8 comparison

| Batch | BaM cycles | AGILE sync cycles | AGILE async cycles | Sim sync / paper sync speedup | Sim async / paper async speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,172,201 | 1,143,947 | 652,939 | 1.025× / 1.263× | 1.795× / 1.456× |
| 2 | 1,191,317 | 1,593,134 | 692,418 | 0.748× / 1.249× | 1.721× / 1.465× |
| 16 | 1,270,897 | 4,736,804 | 873,820 | 0.268× / 1.302× | 1.454× / 1.749× |

All nine runs finished with zero output mismatches. For each stack the oracle checked 4,096, 8,192 and 65,536 FP32 components at batch sizes 1, 2 and 16, respectively. Asynchronous AGILE beat BaM at all three sizes. Its speedup declined across the three simulated points, while the paper’s speedup increased. Synchronous AGILE was slower than BaM at batches 2 and 16. The two-minibatch input and increasing row reuse limit interpretation of this trend. [Authors’ Figure 8 data](https://github.com/arc-research-lab/AGILE/blob/c644255b45f345fcd3c178159ab277ece2cb1d3d/demo/html/data/dlrm_charts.json)

In the December 1 run, batches 1 and 2 used the default output directory and batch 16 used its `batch16/` subdirectory. `results/agile_sc25_20261201/dlrm/all_batches.csv` combines the nine measurements and links each to its manifest. The example command above writes all requested batches into a single `comparison.csv`.
