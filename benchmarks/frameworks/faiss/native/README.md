# 7. Faiss — Vector-search comparison / native

Status: **PASS** (2026-10-09, A100 80GB PCIe, all 3 runs PASS, A100 records [r1](../../../../gpu_emulator/docs/data/a100_20261009/native/r1/fw_faiss.json) · [r2](../../../../gpu_emulator/docs/data/a100_20261009/native/r2/fw_faiss.json) · [r3](../../../../gpu_emulator/docs/data/a100_20261009/native/r3/fw_faiss.json)).

- Environment: conda cannot resolve faiss-gpu 1.14.0 (the conda-forge build of libsvs-runtime 0.1.0 pinned by libfaiss requires python ≥ 3.14). Use official pytorch-channel faiss-gpu 1.14.1 py3.12 cuda12.6 + mkl 2024.2.2: [setup_faiss.sh](../../../scripts/setup_faiss.sh), lock `env/profiles/faiss.lock.txt`.
- Execution: `vectors.npy` (4096×64), `queries.npy` (32), k=10. Flat, IVF-Flat/IVF-PQ (nlist 64, nprobe 8, PQ M8×8bit), 2 add calls, CPU↔GPU conversions.
- Oracle: fixture exact top-10; CPU search on the same index copied with `index_gpu_to_cpu`.
- Results: Flat recall@10 1.0. IVF-Flat/IVF-PQ GPU = CPU (32/32 rows); IVF-Flat nprobe 64 recall 1.0. Conversion results are bitwise identical. Search medians 0.09/0.09/0.15 ms. Multi-GPU not run.
- A100 80GB PCIe, container ([native.sh](../../../../gpu_emulator/a100/native.sh)), 3 runs. Times are the median of the 3 run medians: [A100 results](../../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)
- Rerun: `benchmarks/.venvs/faiss/bin/python benchmarks/frameworks/faiss/native/run.py --gpu 0`

Run small inputs through the official API and compare against a CPU/reference oracle. Record unsupported CPU fallback as a separate status.
