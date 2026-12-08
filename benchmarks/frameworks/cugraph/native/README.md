# 3. cuGraph — Graph analytics / native

Status: no framework-level smoke runner. Per-operation native runs are in cases 06·15·16·17·28 under `native/`, all PASS (A100 80GB PCIe, 2026-10-09, all 3 runs): [PROGRESS](../../../PROGRESS.md#cugraph).

Run small inputs through the official API and compare against a CPU/reference oracle. Record unsupported CPU fallback as a separate status.
