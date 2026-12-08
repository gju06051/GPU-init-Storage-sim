# GPU-init-Storage-sim

GPU-init-Storage-sim is a cycle-level simulator for GPU-initiated storage I/O. It measures the cost of reads and writes issued by GPU threads through BaM. It runs BaM's page-cache and NVMe queue code on modeled A100 SMs. A companion SSD emulator runs the same code on a physical A100 for timing comparisons.

[Build and run](#build-and-run) · [Campaign settings](#configure-an-a100-bam-campaign) · [Reading a run](#reading-a-campaign-run) · [Benchmarks](#benchmark-list) · [A100 measurements](#a100-measurements) · [Calibration](#calibration-results) · [Documentation](docs/README.md)

## Simulator

![BaM kernels executing on simulated SMs, with GPU memory and NVMe request paths](docs/figures/architecture.svg)

### BaM application API

Consider a warp gathering feature vectors whose IDs were computed by an earlier kernel. The host maps the vectors' SSD range into a GPU-resident software cache and passes the kernel an `array_d_t<T>` view. The GPU does the following work for a read. [BaM API and array example](docs/programming_api.md)

1. **Look up the page.** BaM groups lanes accessing the same page and checks its metadata. On a hit the lanes read the requested elements from GPU memory. Even a warm hit executes lookup and reference-count instructions.
2. **Submit a miss.** The GPU claims a cache slot, writes an NVMe submission-queue entry and rings the controller's doorbell. The SSD endpoint fetches the command and schedules it against that controller's latency and service rate.
3. **Complete the read.** The endpoint delivers the data and posts a completion-queue entry. GPU threads poll the queue, make the filled page available and resume the gather. The cache atomics, fences and polling instructions all execute on the modeled SMs. [Device-code execution](docs/bam_device_code_20261011.md) · [Timing model](docs/timing_model.md)

### Simulated GPU and physical A100

| Execution path | Where the application runs | Where SSD requests are served |
| --- | --- | --- |
| Cycle-level simulator | Accel-Sim / GPGPU-Sim executes BaM's PTX on modeled SMs | A simulated NVMe controller observes queue traffic and posts completions on the GPU simulation clock |
| GPU-resident emulator | A physical A100 executes the BaM workload | A persistent GPU kernel serves the queues. The A100 reference experiments reserve two SMs for this work |

The simulator models all **108 SMs at 1,410 MHz**, **40 MiB of L2** and **40 HBM2e channels**. For comparable framework launches, the campaign uses a grid sized for 106 SMs (424 blocks maximum, 128 threads per block) on both paths. The simulated GPU retains all 108 SMs. [A100 configuration](AccelSim2-GIDS/gids/configs/CONFIG_MATRIX.md) · [Emulator implementation](gpu_emulator/README.md)

- **L2 locality.** The model places 62 SMs on one side of the L2 and 46 on the other. Ordinary reads can use a local copy. An atomic update to shared page metadata goes to its home slice, so the same cache hit can cost different amounts depending on which SM issues it. [L2 measurements](docs/l2_numa_localization_20261010.md)
- **Address translation.** The A100 profile models per-SM, GPC-level and GPU-wide TLBs. A miss through all three triggers a page-table walk. GPU allocations use 2 MiB virtual-memory pages in this profile. The BaM page-size sweep changes the unit of storage caching while holding this translation geometry fixed. [A100 translation profile](AccelSim2-GIDS/gids/configs/vm/ampere_a100.vm.config)
- **Independent thread scheduling.** Lanes that update a queue can make progress while other lanes wait on a lock or poll for completion. The interval before the waiting lanes run again affects the cost of a completion even at the same SSD latency. [BaM queue measurements](docs/independent_thread_scheduling_20261011.md#bams-queue-protocol)

## Build and run

From the repository root, build the simulator and run a small BaM array read. The example uses CUDA 12.3 and runs on the CPU without a physical GPU or SSD. [Prerequisites and installation](docs/getting-started/README.md)

```bash
python3 scripts/bootstrap.py simulator --cuda /usr/local/cuda-12.3 --jobs 4
python3 scripts/run_simulator.py --out results/array_smoke -- \
  gpu_emulator/build/sim/simbam/array \
  --threads 64 --blk_size 64 --reqs 1 --pages 64 --queue_depth 16 \
  --page_size 512 --num_elems 4096 --gpu 0 --n_ctrls 1 --num_queues 4 --random false
```

Open `results/array_smoke/result.json`. For this raw benchmark, `RAN` means the simulator exited normally and the SSD completed its commands. Read `kernel_cycles` for the GPU cycle count and `controllers` for per-SSD activity. Framework runs also check application outputs against a reference. [Operator guide](AccelSim2-GIDS/gids/README.md) · [Running the emulator on a GPU](gpu_emulator/README.md)

To compare BaM and AGILE on the same verified page reads, select `--software-mode bam` or `--software-mode agile`. Configurations cover warm reuse, eviction, and AGILE prefetch. [Build and run both modes](docs/getting-started/README.md#bam-and-agile) · [GPU I/O software survey (한국어)](docs/architecture/gpu_io_software.md)

## Configure an A100 BaM campaign

Edit `campaign.json` for storage experiments. The supplied campaign fixes the full A100 and enables the calibrated `ampere_a100` address-translation profile in `full` mode. [Open campaign.json](AccelSim2-GIDS/gids/configs/campaigns/bam_a100/campaign.json)

| Experiment variable | JSON field | Campaign default |
| --- | --- | --- |
| BaM cache capacity on the GPU | `framework.cache_bytes` | 67,108,864 bytes (64 MiB) for framework ports. Original BaM programs use per-workload sizes |
| BaM cache page size | `page_bytes` | `4k`, `2k`, `1k`, `512` (4,096 to 512 bytes). Select with `--configs` |
| SSDs per GPU | `ssd.default_count`, `ssd.counts` | 4 by default. Select 1, 2, 4 or 10 at any page size with `--ssds` |
| NVMe queues | `ssd.queues_per_ssd`, `ssd.queue_depth` | 16 queue pairs per SSD, 1,024 entries per queue |
| Per-SSD latency, IOPS and bandwidth | `ssd.profile`, `ssd.service_overrides` | `optane` (11 µs, up to 5.1 MIOPS, 163 ps/byte). Set `latency_ns`, `miops` or `ps_per_byte` individually. A `null` value uses the profile default |
| Framework workload and input size | `framework.workloads`, `framework.tiers` | 13 variants across `fixture`, `sim32m`, `sim128m` and `sim512m` |

### Designing an ablation

The scaled simulator tiers preserve the target input-to-cache ratios of the A100 measurements. For example, 32 MiB against a 64 MiB cache represents the same 0.5× ratio as 2 GiB against a 4 GiB cache. This keeps the GPU geometry fixed and makes capacity pressure practical to vary. Absolute I/O volume, available parallelism and hit rate still depend on the workload. [Tier definitions](benchmarks/bam/scaled_tiers_20261014.md)

| Variable | What to hold fixed | What the comparison reveals |
| --- | --- | --- |
| Cache capacity | Same bundle, page size and SSD settings | A second pass reuses pages from the first. Compare both passes to see whether the reused data remained in the cache. The scaled tiers target 32, 128 and 512 MiB, or **0.5×, 2× and 8×** the default 64 MiB cache. Use the run's `bundle_bytes` for the actual image size. [Scaled inputs](benchmarks/scripts/scaled_inputs.py) |
| Cache page size | Same cache **bytes**, access pattern and SSD count | A 64 MiB cache holds 16,384 pages at 4 KiB or 131,072 at 512 B. Smaller pages can fetch fewer unused bytes for a sparse gather, while adjacent reads can require more page lookups and commands. Compare transferred bytes and completed commands together. |
| SSD count and queues | Same workload, input, page size and per-SSD profile | Keeping 16 queue pairs **per SSD** gives 16 pairs at one drive and 160 at ten. This sweep increases aggregate queue resources as well as service capacity. To study queue pressure alone, fix the SSD count and vary `queues_per_ssd` or `queue_depth` in a separate run. |
| IOPS, bandwidth or latency | Same SSD count, queue geometry and request size | Change one field in `ssd.service_overrides` at a time. For example, setting `ps_per_byte` to 250 gives a 4 GB/s per-drive bandwidth ceiling. Leave `miops` and `latency_ns` at `null` to inherit the profile's command rate and latency. |

**Where the SSD limit applies.** Every controller reserves the larger of its command period and the transfer size multiplied by its byte period. At 512 B the default Optane profile is command-rate-limited to about 5.1 MIOPS (2.61 GB/s per drive). At 4 KiB its bandwidth limit gives about 1.50 MIOPS (6.13 GB/s). Reaching either ceiling requires enough requests in flight. The campaign also models 900 ns from doorbell to command fetch and 1,700 ns of completion turnaround to match the GPU-resident emulator. [SSD timing equations](docs/timing_model.md#ssd-command-service)

For a ten-drive sweep at 4 KiB, the independent endpoints have about 61 GB/s of nominal aggregate service. The simulator moves payloads functionally and updates L2. Shared PCIe bandwidth and DMA contention with L2/HBM are outside this timing model. Use per-controller activity to establish how many drives actually served requests. [I/O model and scope](docs/architecture/io_model.md)

### Preview and run a sweep

For example, set `framework.cache_bytes` to `33554432` (32 MiB), then preview the cuGraph replay fixture at 4 KiB with four SSD counts.

```bash
python3 AccelSim2-GIDS/gids/scripts/run_uarch_campaign.py \
  --label replay_cache32m --only 06_cugraph_sample_gather__replay --tiers fixture \
  --configs 4k --ssds 1,2,4,10 --list
```

The preview works before building. To run it, prepare the workload inputs and campaign binaries, then remove `--list`. The default uses the `bam_a100_nostats` build with BaM’s range statistics counters disabled. To use your own, build it with `bash AccelSim2-GIDS/gids/scripts/build_uarch_campaign.sh <build-name>` and pass `--build-label <build-name>` to the runner. [Framework input preparation](benchmarks/bam/README.md) · [Campaign guide (한국어)](AccelSim2-GIDS/gids/configs/campaigns/bam_a100/README.md)

Results go under `AccelSim2-GIDS/gids/results/replay_cache32m/`, in separate directories such as `4k-2ssd/`. Use a fresh `--label` when changing cache capacity, queues or SSD service settings.

### Reading a campaign run

After executing the sweep, check the label's status and generate the analysis tables.

```bash
python3 AccelSim2-GIDS/gids/scripts/run_uarch_campaign.py --label replay_cache32m --status
python3 AccelSim2-GIDS/gids/scripts/analyze_uarch_campaign.py --label replay_cache32m
```

| Where to look | How to read it |
| --- | --- |
| Each run's `record.json` | Check `status` first. A framework `PASS` includes output verification for every configured pass. A `PARTIAL` record contains only the kernels that finished before timeout. Sum `kernels[].cycles` over matching kernels and divide by 1,410 to get simulated µs. `wall_s` measures time spent running the simulator on the host. |
| `controllers` in that record | Inspect cumulative `completed`, `reads`, `writes` and `bytes` per SSD. Compare the observed `max_inflight_per_queue` with the configured queue depth when asking whether deeper queues would help. |
| `analysis/tables.csv` under the label | The default sampling period is 64 core cycles. `sw_cache` and `sw_storage` give fractions of all warp samples attributed to BaM cache code and queue code using the build's line information. `stall_translation` and `stall_dram` give fractions of the smaller set of samples with an annotated blocking stage. [Analysis output](AccelSim2-GIDS/gids/scripts/analyze_uarch_campaign.py) |

**Example from the cuGraph replay fixture.** With the default **64 MiB cache**, a 128 KiB bundle, 4 KiB BaM pages and ten SSDs, the controllers completed just four reads across two passes. Three drives handled them (2, 1 and 1 reads). The feature-gather kernel took **93,784 cycles on the first pass and 9,952 on the second**. The node IDs and gathered features matched the reference on both passes. This fixture exposes the cost of a cold gather and the benefit of reuse. A throughput experiment needs enough independent misses to keep the selected drives busy. [Replay workload and verification](benchmarks/06_cugraph_sample_gather/ubench/README.md)

## Benchmark list

### BaM main benchmarks

The original BaM suite contains **14 programs**. [Program sources](third_party/bam/benchmarks)

| Group | Programs |
| --- | --- |
| Storage I/O and queues | `block`, `iodepth-block`, `readwrite` |
| Array, cache and access patterns | `array`, `cache`, `pattern` |
| Parallel primitives | `reduction`, `scan`, `vectoradd` |
| Graph algorithms | `bfs`, `cc`, `pagerank`, `sssp`, `sssp_float` |

### Framework ports

These **31 cases (47 variants)** reimplement selected framework operations in CUDA using the BaM API. [Full port catalog](benchmarks/PROGRESS.md) · [Porting guide](benchmarks/PORTING.md)

| Source framework | Ported operations |
| --- | --- |
| cuVS | Brute-force kNN, reranking, IVF-Flat search and index build, CAGRA search proxy, scalar and binary quantization |
| Faiss | IVF-PQ search |
| cuGraph | Neighbor sampling and feature gather (online/replay), BFS, connected components, PageRank, triangle count, Jaccard, Louvain vertex moves, modularity of Louvain/Leiden partitions |
| cuDF / libcudf | Filter, join and sort with gather, groupby, string operations, CSV decoding, column transforms, rolling windows |
| cuML | K-means assignment, DBSCAN, PCA covariance, StandardScaler, UMAP kNN graph, one-hot encoding, TF-IDF |
| cuSpatial | Point-in-polygon joins, spatial index build and query, nearest linestring, trajectory distance and speed |
| Polars GPU / Spark RAPIDS / Dask-cuDF | Shared TPC-H Q1-style filter and aggregation, single or partitioned |
| nvCOMP | LZ4 encode/decode, Snappy decode, CRC-32 and CRC-32C |
| DALI | Image resize, crop and normalization |

The A100 campaign selects **34 BaM workload configurations** and **13 framework port variants**. [BaM configurations](AccelSim2-GIDS/gids/configs/campaigns/bam_a100/bam_rows.json) · [Selected framework variants](AccelSim2-GIDS/gids/configs/campaigns/bam_a100/campaign.json)

## A100 measurements

**How much does a faster SSD help?** On a physical A100 with the GPU-resident emulator, one experiment raised SSD bandwidth and IOPS together by 8× and held latency at 11 µs. The BaM cache was **4 GiB**. The table gives median speedup over the original service rate across the same 43 port variants. Cold is pass 0. Warm is the median of passes 1 and 2. This experiment varies per-drive service speed, whereas the campaign's `--ssds` varies the number of drives. [SSD scaling measurements and per-workload results](gpu_emulator/docs/a100_scaled_tiers_20261026.md)

| A100 input tier | Target storage / cache | Cold-pass speedup | Warm-pass speedup |
| --- | ---: | ---: | ---: |
| 2 GiB | 0.5× | 1.25× | 1.00× |
| 8 GiB | 2× | 1.36× | 1.35× |
| Up to 32 GiB | 8× | 1.46× | 1.45× |

At 2 GiB the working data fit in cache. Faster SSD service helped the first pass, while warm BaM still took **2.7×** the direct GPU-memory time at the median. At the largest tier and the baseline SSD rate, BFS read **211× its storage size per pass** and triangle counting read **124×**. Their cold-pass speedups at 8× service were **4.22×** and **1.17×**, respectively. These two workloads have different sensitivity to the SSD even though both reread large volumes of data. [Per-pass reads and speedups](gpu_emulator/docs/a100_scaled_tiers_20261026.md)

A separate cold-fixture study used direct vs. BaM, cold vs. warm and Optane vs. ideal-device timings to estimate where time went. The largest estimated component was the NVMe path for 22 variants, cache API work for 13, compute for 10 and host work for two. The campaign's warp samples and request traces can then locate the costly queue, cache or memory operations within a kernel. [Breakdown method and limitations](gpu_emulator/docs/a100_breakdown_20261010.md)

## Calibration results

The figure checks three levels of the model. Panel (a) pairs each simulated workload with its measured A100 run. For framework ports the comparison sums matching kernel times and excludes host launch and synchronization gaps. A ratio below 1 means the simulated workload finished sooner than its reference. [Timing boundaries and reproduction](docs/readme_calibration.md)

| Workload comparison | Paired cases | Median simulated / measured time |
| --- | ---: | ---: |
| Framework kernels, direct GPU memory | 47 | 0.92 |
| Same framework kernels, BaM with A100 SSD emulator | 47 | 0.87 |
| Low-load BaM raw queues with A100 SSD emulator | 4 | 1.01 |

![Calibration against A100 workloads, core-operation probes and BaM physical-SSD artifact measurements](docs/figures/readme_comparison.svg)

Panel (b) checks mechanisms in isolation. **15 of 19** probe ratios fall within ±10% of their A100 references. The cached-hit probe gives **0.769×** measured time, an important residual for workloads dominated by contention on cache metadata. Panel (c) checks the **A100 emulator** against ten physical-SSD BaM artifact cases. With the artifact's BaM revision the relative mean squared error is **0.012**. The comparison includes two Samsung array cases used to fit the SSD latency. [Core probes and physical-SSD reference data](docs/readme_calibration.md)

Every point and check ran again on 2026-11-30 with the A100 store path and stack lines added on 2026-11-28; the groups moved by less than 0.01, while BaM's all-hit `cache` pass at 1 M threads went from 0.34× to 0.96× its A100 time. [Rerun](docs/validation/storepath_20261130.md) · [Hit-path calibration](docs/data/gpu2_stack_probe_20261127/REPORT.ko.md)

## Attribution and licenses

Cite GPU-init-Storage-sim and the upstream systems used, and record the commit, configuration and measurement data behind the result. Accel-Sim requests cumulative citations for Accel-Sim 2.0, Accel-Sim 1.0 and GPGPU-Sim. [Project citation](CITATION.cff) · [Accel-Sim bibliography](AccelSim2-GIDS/CITATION.bib) · [BaM paper](https://arxiv.org/abs/2203.04910) · [BaM source](https://github.com/ZaidQureshi/bam)

The GPU-resident emulator is implemented in this repository. SwarmIO provided SSD-emulation reference material, and GIDS provided workload and calibration references. The A100 model and address-translation notes document the sources of each mechanism and parameter. [SwarmIO provenance](docs/references/swarmio/PROVENANCE.md) · [GIDS paper](https://www.vldb.org/pvldb/vol17/p1227-park.pdf) · [A100 model sources](docs/simulator_model_changes.md#sources) · [Translation sources](docs/address_translation/source_manifest.md)

Third-party components retain their own licenses. Original contributions were developed with assistance from Claude and Codex. [Project license scope](LICENSE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

**Contact** · Boyeol Choi, PhD student at Sungkyunkwan University (SKKU). [Email](mailto:gju06051@gmail.com) · [LinkedIn](https://www.linkedin.com/in/boyeolchoi)
