# BaM storage-device family profiles

Two configurations select a **complete read-only device envelope**, rather
than changing latency while retaining another product's IOPS or request size:

| Config | Media and interface | Read MIOPS, 512 B / 4 KiB | Effective latency input |
| --- | --- | ---: | ---: |
| [intel_optane_p5800x.json](../AccelSim2-GIDS/gids/configs/storage/intel_optane_p5800x.json) | Optane / 3D XPoint, NVMe PCIe Gen4 x4 | 5.1 / 1.5 | 11 us |
| [samsung_980pro.json](../AccelSim2-GIDS/gids/configs/storage/samsung_980pro.json) | NAND flash, NVMe PCIe Gen4 x4 | 0.8 / 0.8 | 324 us |

These are separate **homogeneous-array experiments**, not a heterogeneous
Optane/NAND placement policy. Optane here is an NVMe SSD, not a CPU-addressable
persistent-memory DIMM. BaM also evaluates Samsung PM1735; it is not merged
with 980 PRO or the separate PM1763/SCADA exploration.
[BaM, Section 2.2, Table 2 and artifact appendix](https://arxiv.org/pdf/2203.04910v3).

## Evidence and latency boundary

BaM's 11/324 us values are **mean latency measured at maximum throughput**,
not independently measured unloaded media service times. Both profiles label
them `loaded_mean_effective_anchor`. The generic scheduler still adds
controller/rate queueing, and additional transport stages may introduce further queueing.
Consequently, parts of observed latency can be counted again; these settings
are qualified effective-envelope inputs, not an established decomposition of
hardware latency. QD-dependent hardware data is required to separate those
components in Stage 2. No new end-to-end hardware MSE is inferred here.

The Samsung 0.8 MIOPS setting selects the upper end of the paper's 0.7--0.8
MIOPS range. Raw artifact observations are retained **separately**:

| Artifact observation | Size | SSDs | Reported MIOPS |
| --- | ---: | ---: | ---: |
| [Optane block benchmark](https://github.com/ZaidQureshi/bam/blob/asplos/asplosaoe/nvm_block_bench_1_intel.log) | 512 B | 1 | 4.90356 |
| [Samsung block benchmark](https://github.com/ZaidQureshi/bam/blob/asplos/asplosaoe/nvm_block_bench_1_sam.log) | 4 KiB | 1 | 0.798519 |
| [Two-Samsung block benchmark](https://github.com/ZaidQureshi/bam/blob/asplos/asplosaoe/nvm_block_bench_2_sam.log) | 4 KiB | 2 | 1.52355 |

Thus 1.6 MIOPS for two Samsung devices is a **linear configured envelope**,
not that artifact's measured output. Local copies of these logs are hash-pinned
in the profiles. No frozen baseline, research-addendum, or 108-row manifest
has been rewritten or refitted. Older manifest `measured_anchor` labels refer
to retained calibration inputs; they must not turn rounded/projected settings
into exact raw observations.

The paper's write-throughput points are reference metadata only. Directional
write latency and steady-state write conditions are not established, so these
two executable profiles reject writes. The generic SSD model still supports
read/write asymmetry and synthetic mixed-I/O tests. Missing independent
byte-bandwidth caps and latency distributions stay explicitly uncalibrated:
no cap is derived a second time from IOPS times request size, and no guessed
NAND tail, TurboWrite, FTL, GC, endurance or persistence-ordering model is added.

## Use in the I/O architecture study

These profiles preserve source-qualified device-envelope parameters for
component work. They are not the GPU emulator's unloaded-latency calibration
or a drop-in physical controller model. The active device-code run selects
its SSD envelope through `GPU_UBENCH_SSD_*` settings and records those values.

The [I/O design](architecture/io_model.md) keeps controller admission, SSD
service, PCIe serialization and native DMA separate. Its synthetic topology
examples explicitly scale BW and IOPS independently of PCIe link capacity.
Loaded latency inputs require an overlap analysis before adding explicit
transport and memory-system delays.
