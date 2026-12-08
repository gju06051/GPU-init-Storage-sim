#!/usr/bin/env python3
"""Small seeded correctness fixtures, not production benchmark datasets."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/generated"
SEED = 20261001


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    entries = []

    def save(name, data, origin, shape=None, dtype=None):
        path = OUT / name
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError(f"Refusing to overwrite different input: {path}")
        path.write_bytes(data)
        entries.append({"file": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                        "origin": origin, "shape": shape, "dtype": dtype})

    def array(name, value, origin="synthetic seeded NumPy fixture"):
        handle = io.BytesIO()
        np.save(handle, value, allow_pickle=False)
        save(name + ".npy", handle.getvalue(), origin, list(value.shape), str(value.dtype))

    vectors = rng.standard_normal((4096, 64), dtype=np.float32)
    queries = rng.standard_normal((32, 64), dtype=np.float32)
    distances = ((queries[:, None, :] - vectors[None, :, :]) ** 2).sum(axis=2)
    exact = np.argsort(distances, axis=1, kind="stable")[:, :64].astype(np.int64)
    candidates = exact.copy()
    for row in candidates:
        rng.shuffle(row)
    array("vectors", vectors)
    array("queries", queries)
    array("candidate_ids", candidates)
    array("ground_truth_ids", exact[:, :10], "CPU exact squared-L2 top-10 on synthetic vectors")
    array("ground_truth_distances", np.take_along_axis(distances, exact[:, :10], axis=1),
          "CPU exact squared-L2 top-10 distances")
    array("fact_row_ids", np.arange(65536, dtype=np.int64))
    array("fact_keys", rng.integers(0, 8192, size=65536, dtype=np.int64))
    array("fact_predicate", rng.integers(0, 100, size=65536, dtype=np.int32))
    array("fact_payload", rng.integers(0, 100000, size=(65536, 4), dtype=np.int64))
    array("dimension_keys", np.arange(4096, dtype=np.int64))
    array("dimension_values", np.arange(4096, dtype=np.int64) * 3)
    graph = ROOT / "upstream/cugraph/datasets/karate.csv"
    save("karate.csv", graph.read_bytes(), "downloaded upstream cugraph v26.08.00 datasets/karate.csv; vertex IDs 0-based")
    graph_array = np.loadtxt(graph)
    node_count = int(graph_array[:, :2].max()) + 1
    array("node_features", rng.standard_normal((node_count, 64), dtype=np.float32),
          "synthetic node features; graph topology is upstream karate")
    # Repeated byte sequence is deliberately compressible, not an unbiased corpus.
    payload = np.tile(np.arange(256, dtype=np.uint8), 4096).tobytes()
    save("compression_input.bin", payload, "synthetic repeated 0..255; 1 MiB; compressible smoke only")
    # Real source text gives LZ4 a realistic literal/match mix and compressed size.
    headers = sorted((ROOT / "upstream/cudf/cpp/include/cudf").rglob("*.hpp"))
    text = b"".join(h.read_bytes() for h in headers)[:1 << 20]
    save("compression_text.bin", text,
         "first 1 MiB of upstream cudf v26.08.01 cpp/include/cudf/**/*.hpp concatenated in sorted path order")
    manifest = {"seed": SEED, "numpy_version": np.__version__, "evidence_class": "correctness_fixtures_not_performance_data",
                "files": entries}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (ROOT / "data/inputs.lock.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(entries)} input files ({sum(e['bytes'] for e in entries)} bytes)")


if __name__ == "__main__":
    main()
