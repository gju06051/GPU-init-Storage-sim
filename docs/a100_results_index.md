# Current A100 evidence

The repository's hardware-result baseline is the A100 80GB PCIe.

- [README](../README.md): current result overview and figures.
- [Calibration sources](readme_calibration.md): raw BaM logs, simulator and emulator.
- [Resident-memory/native campaign](../gpu_emulator/docs/a100_memory_resident_20261014.md).
- [SSD rate scaling](../gpu_emulator/docs/a100_ssd_scaling_20261014.md).
- [Latest focused probes](a100_gaps_20261013.md).

Per-case native/ubench `result.json` files now copy the A100 resident-memory
campaign's third run; all three runs and summary medians remain in its archive.
The seven catalog native-smoke records use the A100 2026-10-09 third run.
BaM parser tests use original A100 logs with the matching archived JSON records.

A100 measurement recipes are in `gpu_emulator/a100/commands/`. The
[evidence manifest](../artifacts/README.md) lists the packaged records.
