# BaM programming interface

The simulator and GPU emulator run the same BaM device code. In the array
benchmark, the host creates the controllers and page cache, then passes the
array view to a kernel that reads storage through `array_d_t`.
[Complete host and device example](../third_party/bam/benchmarks/array/main.cu)

| Interface | Role |
| --- | --- |
| `Controller` | Host setup for an NVMe controller and its queue pairs |
| `page_cache_t` | GPU-resident software page cache shared by storage ranges |
| `range_t<T>` | Maps an array extent to SSD pages and a cache |
| `array_t<T>` | Host owner of the device-accessible array view |
| `array_d_t<T>` | Device page lookup, acquisition and reads/writes |
| `bam_ptr<T>` | Pointer-style access retaining an acquired page |
| Raw queue operations | Build and submit NVMe commands directly |

On a cache miss the kernel submits an NVMe command and polls its completion.
These operations are GPU instructions in the simulator. The SSD endpoint
is supplied through `gids/nvme_sim_abi.h`; the emulator's host integration
registers queue memory, doorbells and the SSD service profile.

The framework ports select `Bam<T>` for storage-backed data and `Direct<T>`
for arrays already in GPU memory. Both use the same operation kernels and
compare outputs against the bundle's CPU reference. Some ports implement
selected stages or proxy algorithms; see the [workload scope](../benchmarks/README.md).

Follow the [installation guide](getting-started/README.md) to build and run.
The [device-code implementation](bam_device_code_20261011.md) documents the
controller ABI and functional DMA boundary.
