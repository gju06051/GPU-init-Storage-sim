# 2. cuDF / libcudf — Table processing / native

Status: no framework-level smoke runner. Per-operation native runs are in cases 04·05·09·12·13·14·27 under `native/`, all PASS (A100 80GB PCIe, 2026-10-09, all 3 runs): [PROGRESS](../../../PROGRESS.md#cudf--libcudf).

Run small inputs through the official API and compare against a CPU/reference oracle. Record unsupported CPU fallback as a separate status.
