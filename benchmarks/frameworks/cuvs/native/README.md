# 1. cuVS — Vector search and processing / native

Status: no framework-level smoke runner. Per-operation native runs are in cases 01·02·03·08·11·25·26 under `native/`, all PASS (A100 80GB PCIe, 2026-10-09, all 3 runs): [PROGRESS](../../../PROGRESS.md#cuvs--faiss).

Run small inputs through the official API and compare against a CPU/reference oracle. Record unsupported CPU fallback as a separate status.
