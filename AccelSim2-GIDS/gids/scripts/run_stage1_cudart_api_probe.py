#!/usr/bin/env python3
"""Run the libcudart API probe (BaM's pre-storage runtime calls) under the simulator.

Checks the simulator's cudaDeviceGetPCIBusId (synthetic id, truncation and
argument validation), cudaMallocManaged (device allocation reachable through
cudaMemcpy), cudaMemAdvise / cudaMemPrefetchAsync (accepted no-ops), and
cudaHostRegister / cudaHostGetDevicePointer / cudaHostUnregister (registered
host pointers alias themselves and a kernel reads the registered snapshot).
API correctness regression, not calibration.
"""
from __future__ import annotations

from pathlib import Path

from run_stage1_ptx_atomic_probe import FRAMEWORK, PREPARE_SRC, ProbeSpec, build_parser, run_probe

RUNTIME_SOURCE = FRAMEWORK / "gpu-simulator/gpgpu-sim/libcuda/cuda_runtime_api.cc"
REQUIRED_CASES = (
    "pci_bus_id_device0", "pci_bus_id_truncated_to_len",
    "pci_bus_id_zero_len_rejected", "pci_bus_id_bad_device_rejected",
    "malloc_managed_allocates", "malloc_managed_memcpy_roundtrip",
    "mem_advise_noop_succeeds", "mem_prefetch_async_noop_succeeds",
    "host_register_succeeds", "host_register_twice_rejected", "host_register_null_rejected",
    "registered_pointer_aliases_itself", "registered_interior_pointer_aliases_itself",
    "kernel_reads_registered_snapshot",
    "host_unregister_succeeds", "host_unregister_twice_rejected",
)
CUDART_API_PROBE = ProbeSpec(
    name="gids_cudart_api_probe",
    source=PREPARE_SRC / "gids_cudart_api_probe.cu",
    marker="GIDS_CUDART_API_PROBE",
    evidence_role="libcudart_stub_api_correctness",
    required_cases=REQUIRED_CASES,
    tracked_sources=(RUNTIME_SOURCE,),
)


def main() -> int:
    parser = build_parser(__doc__)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    return run_probe(CUDART_API_PROBE, args)


if __name__ == "__main__":
    raise SystemExit(main())
