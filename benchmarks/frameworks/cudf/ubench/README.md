# 2. cuDF / libcudf — Table processing / ubench

Status: no framework-level runner. Per-operation BaM ports in cases 04·05·09·12·13·14·27 PASS (A100 80GB PCIe + emulated SSD, 2026-10-09, all 2 runs). Dates and measurements: each case's `ubench/README.md`; table: [PROGRESS](../../../PROGRESS.md#cudf--libcudf).

First identify storage-backed arrays and GPU-resident metadata. Port raw global-pointer loads to BaM array/iterator accesses, or implement an explicit staging boundary. Keep inputs and oracles identical; collect emulator request/cache/drain metrics.
