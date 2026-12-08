# GPU-init-Storage-sim simulator integration

BaM page-cache and queue code executes on the simulated GPU. The NVMe
endpoint models SSD command service; ordinary device memory uses the native
GPU hierarchy. The [installation guide](../../docs/getting-started/README.md)
is the entry point for building and running from the repository root.

```bash
python3 scripts/bootstrap.py simulator --cuda /usr/local/cuda-12.3 --jobs 4
python3 scripts/run_simulator.py --out results/array_smoke -- \
  gpu_emulator/build/sim/simbam/array \
  --threads 64 --blk_size 64 --reqs 1 --pages 64 --queue_depth 16 \
  --page_size 512 --num_elems 4096 --gpu 0 --n_ctrls 1 --num_queues 4 --random false
```

The build produces all 14 BaM programs with statistics counters disabled.
`result.json` records kernel cycles, controller counters, settings and source
binary/runtime/config hashes. `RAN` requires normal simulator exit and drained
commands; it does not assert application correctness without an output oracle.
Framework runs additionally require bit-exact bundle outputs.

- [BaM API](../../docs/programming_api.md)
- [Device-code integration](../../docs/bam_device_code_20261011.md)
- [Timing boundaries](../../docs/timing_model.md)
- [Source map](../../docs/gids_code_map.md)
- [GPU configuration](configs/CONFIG_MATRIX.md)
- [Calibration results](../../docs/readme_calibration.md)
- [Controller, PCIe, SSD and DMA design](../../docs/architecture/io_model.md)

The current SSD payload path is functional and updates L2; timed PCIe and
DMA contention with native L2/HBM remain implementation work.
