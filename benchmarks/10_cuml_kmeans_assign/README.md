# cuML K-Means assignment

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuml/` (commit recorded in ../sources.lock.json)
- API: `cuml.cluster.KMeans fit / predict`
- Official documentation: https://docs.rapids.ai/api/cuml/stable/api/#k-means-clustering
- Input configuration: [config.json](config.json), shared fixture: `../data/generated/`

## Upstream source files

- [python/cuml/cuml/cluster/kmeans.pyx](../upstream/cuml/python/cuml/cuml/cluster/kmeans.pyx)
- [cpp/include/cuml/cluster/kmeans.hpp](../upstream/cuml/cpp/include/cuml/cluster/kmeans.hpp)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

Compute the nearest centroid on the CPU using cuML centroids (allow discrepancies only near ties).

Metrics: labels, inertia, scanned rows, latency.

## Porting scope

Port only the assignment (predict) stage using centroids trained by cuML. Centroid updates (Lloyd updates) are excluded. The environment is the rapids profile (`.venvs/rapids`).
