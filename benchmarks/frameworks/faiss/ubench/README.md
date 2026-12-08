# 7. Faiss — Vector-search comparison / ubench

Status: no framework-level runner. Per-operation BaM ports in cases 11 PASS (A100 80GB PCIe + emulated SSD, 2026-10-09, all 2 runs). Flat/IVF-Flat/index add/conversion have no BaM port. Dates and measurements: each case's `ubench/README.md`; table: [PROGRESS](../../../PROGRESS.md#cuvs--faiss).

First identify storage-backed arrays and GPU-resident metadata. Port raw global-pointer loads to BaM array/iterator accesses, or implement an explicit staging boundary. Keep inputs and oracles identical; collect emulator request/cache/drain metrics.
