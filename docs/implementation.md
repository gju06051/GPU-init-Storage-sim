# Simulator implementation

BaM device code executes on the GPU model, while the NVMe endpoint supplies
SSD command service. The current implementation is described in:

- [Source map](gids_code_map.md)
- [BaM API](programming_api.md)
- [Device-code endpoint](bam_device_code_20261011.md)
- [Timing boundaries](timing_model.md)
- [Address translation](address_translation/README.md)
- [Controller, PCIe and native-DMA design](architecture/io_model.md)

The I/O design distinguishes implemented SSD service from planned transport
and DMA contention. See [calibration](readme_calibration.md) for measured scope.
