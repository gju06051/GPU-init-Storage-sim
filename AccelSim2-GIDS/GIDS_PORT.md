# Simulator integration

The current execution path runs BaM's device code through GPGPU-Sim's CUDA
runtime. The NVMe endpoint supplies the SSD service model. See the
[source map](../docs/gids_code_map.md), [timing model](../docs/timing_model.md)
and [device-code implementation](../docs/bam_device_code_20261011.md).

Build verification and bounded simulator checks are recorded in the
[validation index](../docs/validation/README.md). Current A100 accuracy uses
[98 direct/device-code comparisons](../docs/readme_calibration.md).
The [I/O design](../docs/architecture/io_model.md) tracks transport and DMA
integration separately from completed calibration.
