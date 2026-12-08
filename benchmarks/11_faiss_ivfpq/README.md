# Faiss IVF-PQ search

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/faiss/` (v1.14.0 source, faiss-gpu 1.14.1 runtime binary; commit recorded in ../sources.lock.json)
- API: `faiss.GpuIndexIVFPQ train / add / search` (fp32 LUT, no precomputed table, non-interleaved layout)
- Official documentation: https://github.com/facebookresearch/faiss/wiki/Faiss-on-the-GPU
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/`

## Upstream source files

- [faiss/gpu/GpuIndexIVFPQ.cu](../upstream/faiss/faiss/gpu/GpuIndexIVFPQ.cu)
- [faiss/gpu/impl/PQScanMultiPassNoPrecomputed-inl.cuh](../upstream/faiss/faiss/gpu/impl/PQScanMultiPassNoPrecomputed-inl.cuh)
- [faiss/IndexIVFPQ.cpp](../upstream/faiss/faiss/IndexIVFPQ.cpp)
- [faiss/gpu/test/TestGpuIndexIVFPQ.cpp](../upstream/faiss/faiss/gpu/test/TestGpuIndexIVFPQ.cpp)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Compare per-row ID sets and distances (rtol/atol 1e-3) against CPU search with the same nprobe on the same index copied via `index_gpu_to_cpu`. Since PQ is lossy, exact top-10 recall on the fixture is reported only (sanity threshold > 0.2 at nprobe 8).

Metrics: recall@k (nprobe 8 / nlist), probed lists, scanned codes·bytes, latency.

## Porting scope

Port coarse selection → per-list residual LUT (M × 256) → code scan → top-k using trained coarse centroids, the PQ codebook, and list codes. K-means training and add (encoding) are excluded. The environment is the faiss profile (`.venvs/faiss`).
