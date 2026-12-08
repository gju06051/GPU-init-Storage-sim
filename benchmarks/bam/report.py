#!/usr/bin/env python3
"""Generate native/emulator correctness reports and A100 emulator timing tables.

Simulator accuracy is reported separately from recorded direct/device-code
measurements in docs/readme_calibration.md. This tool never launches a run.
"""
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import bundle

BENCH = bundle.BENCH
# The A100 runs of the BaM port (gpu_emulator/a100/campaign.sh steps frameworks, frameworks_rep and
# frameworks_no_stats, 2026-10-09; run_ubench.py --no-current), read from the A100 data directory.
A100_UBENCH = BENCH.parent / "gpu_emulator/docs/data/a100_20261009/frameworks_ubench"
A100_UBENCH_RUNS = ("r1", "rep")
A100_UBENCH_NO_STATS = "no_stats"
PORTS = {
    "01_cuvs_refine": ("vector table",
        "queries, candidate IDs, distance buffer",
        "refinement port (1 candidate per warp, warp-wide top-k)"),
    "02_cuvs_ivf_flat": ("cuVS interleaved list data and list indices",
        "queries, centers, list offsets",
        "coarse selection → interleaved scan → top-k port using the same cuVS index"),
    "03_cuvs_cagra": ("vector table and CAGRA graph",
        "queries, visited bitmap, candidate list (global scratch)",
        "best-first search proxy on the CAGRA graph (not the original CAGRA kernel)"),
    "04_cudf_filter_gather": ("4 payload columns (column-major)",
        "predicates, selected IDs, outputs",
        "ordered compaction → column gather port"),
    "05_cudf_join_gather": ("fact key and payload columns",
        "dimension hash table and outputs",
        "hash build/probe (scan keys from storage) → compaction → gather port"),
    "06_cugraph_sample_gather": ("CSR neighbors and node features",
        "CSR offsets, seeds, frontier",
        "online: Floyd sampling proxy + gather / replay: cuGraph node-ID gather"),
    "07_nvcomp_decompress": ("raw LZ4 chunk blob (8 B words)",
        "chunk offsets/sizes, staging, outputs",
        "stage through BaM, then decode with a public LZ4 block decoder (not an nvCOMP kernel)"),
    "08_cuvs_bruteforce_knn": ("vector table",
        "queries and distance matrix",
        "1 sequential table scan, evaluating all queries per row → warp-wide top-k"),
    "09_cudf_groupby_agg": ("key and value columns",
        "group hash table and aggregate values",
        "key/value scan → hash aggregation (integer atomics) → compaction"),
    "10_cuml_kmeans_assign": ("feature matrix",
        "centroids and labels",
        "nearest-centroid assignment (predict) port using cuML centroids"),
    "11_faiss_ivfpq": ("PQ codes (8 B per vector) and list IDs",
        "queries, coarse centroids, PQ codebook, LUT",
        "coarse selection → residual LUT → code scan → top-k port using a Faiss index"),
    "12_cudf_sort": ("key and payload columns",
        "radix intermediate keys, permutation, outputs",
        "stable LSD radix sort (8-bit digits) → payload gather port"),
    "13_cudf_strings": ("string bytes (8 B words)",
        "offsets, patterns, results",
        "per-row contains/find/length port"),
    "14_cudf_csv_decode": ("CSV bytes (8 B words)",
        "line positions and output columns",
        "newline compaction → per-row integer parsing port"),
    "15_cugraph_bfs": ("CSR neighbors",
        "CSR offsets and distances",
        "level-synchronous top-down BFS port (one warp per vertex)"),
    "16_cugraph_pagerank_cc": ("CSR neighbors",
        "CSR offsets, ranks, labels",
        "pull PageRank (float64, 100 iterations) / min-label connected-components port"),
    "17_cugraph_louvain_modularity": ("CSR neighbors",
        "CSR offsets, communities, Σ",
        "modularity computation for cuGraph partitions / Louvain stage 1 (vertex-move sweeps) port"),
    "18_cuml_dbscan": ("2-D points",
        "neighbor counts, CSR adjacency, labels",
        "brute-force eps neighbors → CSR → core-label propagation → border assignment port"),
    "19_cuml_pca_scaler": ("feature matrix",
        "column statistics, covariance, outputs",
        "StandardScaler (mean/std/transform) / PCA covariance port; eigendecomposition on the host"),
    "20_cuml_umap_knn_graph": ("feature matrix",
        "queries (= all points) and distance matrix",
        "compute UMAP's first stage, the kNN graph, using the 08 kNN kernel"),
    "21_cuspatial_pip_join": ("pip_join: ring coordinates / grid_join: sorted points / grid_build: points",
        "points, bboxes, index, pairs",
        "bbox filter → crossing-number PIP join; grid-index queries (Morton order) and GPU index construction"),
    "22_dataframe_query": ("7 lineitem columns",
        "group aggregates",
        "TPC-H Q1-style filter → group aggregation; per-partition aggregation followed by merging (distributed plan) port"),
    "23_nvcomp_codecs": ("Snappy chunk blob / original bytes",
        "chunk offsets, staging, outputs",
        "Snappy block decoder and greedy LZ4 block encoder (not nvCOMP kernels)"),
    "25_cuvs_ivf_build": ("vector table",
        "trained centers, labels, list structures",
        "assignment using trained centers → label radix sort → cuVS interleaved-list construction port"),
    "26_cuvs_quantize": ("vector table",
        "min/max, scale, thresholds, codes",
        "cuVS scalar int8 (double-FMA emulation) / binary quantization port"),
    "27_cudf_transform_rolling": ("price/discount/quantity/null-mask/timestamp columns / amount column",
        "output columns",
        "per-row arithmetic/fillna/cast/date extraction / trailing-window sum/min/max/mean port"),
    "28_cugraph_triangle_jaccard": ("CSR neighbors",
        "CSR offsets, vertex pairs, outputs",
        "per-vertex triangle counts / per-pair Jaccard via sorted-neighbor-list intersections"),
    "29_cuml_onehot_tfidf": ("category columns / document bytes",
        "categories, vocabulary, idf, outputs",
        "one-hot via binary search of sorted categories / tokenize → vocabulary lookup → TF-IDF port"),
    "30_cuspatial_linestring_trajectory": ("point coordinates / trajectory points and timestamps",
        "linestrings, sort keys, outputs",
        "nearest linestring across all segments / (id, time) radix sort → distance/speed port"),
    "31_nvcomp_crc32": ("original bytes (8 B words)",
        "chunk offsets and CRC table",
        "per-lane slice CRC → crc32_combine warp-tree port (CRC-32, CRC-32C)"),
    "24_dali_resize_normalize": ("uint8 images (HWC)",
        "resize results, normalization constants, outputs",
        "DALI linear resize (x→y pass) → crop → normalize (CHW) port, bitwise identical to DALI outputs"),
}


# Catalog operators covered by a case; the note says when the port is a proxy or partial.
CATALOG_CASES = {
    "cuvs_01": (["08_cuvs_bruteforce_knn"], ""),
    "cuvs_02": (["03_cuvs_cagra"], "BaM port: best-first search proxy on the CAGRA graph"),
    "cuvs_03": (["02_cuvs_ivf_flat"], ""),
    "cuvs_05": (["01_cuvs_refine"], ""),
    "cudf_01": (["04_cudf_filter_gather"], ""),
    "cudf_03": (["04_cudf_filter_gather", "05_cudf_join_gather"], ""),
    "cudf_04": (["05_cudf_join_gather"], "BaM port: hash join port"),
    "cudf_05": (["09_cudf_groupby_agg"], "BaM port: hash aggregation port"),
    "cugraph_07": (["06_cugraph_sample_gather"], "BaM port: Floyd sampler proxy + cuGraph-sample replay gather"),
    "cuml_01": (["10_cuml_kmeans_assign"], "BaM port: assignment (predict) step only"),
    "nvcomp_01": (["07_nvcomp_decompress", "23_nvcomp_codecs"],
                  "BaM port: public LZ4/Snappy block decoders and a greedy LZ4 encoder, not nvCOMP kernels"),
    "faiss_03": (["11_faiss_ivfpq"], ""),
    "cuvs_04": (["11_faiss_ivfpq"], "native: accepted case 11 uses Faiss; cuVS runner available at 11/native/run_cuvs.py (no accepted A100 timing); BaM port: the port reads "
                                    "the Faiss IVF-PQ index of the same data"),
    "cudf_06": (["12_cudf_sort"], "BaM port: stable LSD radix sort port"),
    "cudf_08": (["13_cudf_strings"], "BaM port: contains / find / length"),
    "cudf_09": (["14_cudf_csv_decode"], "CSV decode only (no Parquet/ORC)"),
    "cugraph_01": (["15_cugraph_bfs"], "BFS only (no SSSP)"),
    "cugraph_02": (["16_cugraph_pagerank_cc"], ""),
    "cugraph_03": (["16_cugraph_pagerank_cc"], "BaM port: min-label propagation"),
    "cugraph_05": (["17_cugraph_louvain_modularity"], "BaM port: Louvain's first level (vertex moves with "
                                                      "cuGraph's up/down rule, no coarsening) and the modularity of "
                                                      "cuGraph's Louvain/Leiden partitions"),
    "cuml_02": (["18_cuml_dbscan"], "DBSCAN only (no HDBSCAN)"),
    "cuml_03": (["19_cuml_pca_scaler"], "BaM port: covariance; eigendecomposition on the host"),
    "cuml_04": (["20_cuml_umap_knn_graph"], "BaM port: UMAP's kNN-graph stage"),
    "cuml_05": (["19_cuml_pca_scaler"], ""),
    "cuspatial_01": (["21_cuspatial_pip_join"], ""),
    "cuspatial_02": (["21_cuspatial_pip_join"], "BaM port: bounding-box filter, and a Morton-order grid index "
                                                "(query and GPU build), not the quadtree"),
    "cuspatial_03": (["21_cuspatial_pip_join"], "native: cuSpatial quadtree join in 21; BaM port: fixed-depth Morton "
                                                "grid (the quadtree's leaf level without the hierarchy)"),
    "polars_gpu_01": (["22_dataframe_query"], "BaM port: the query's operators, not the engine"),
    "spark_gpu_01": (["22_dataframe_query"], "BaM port: the query's operators, not the engine"),
    "dask_cudf_01": (["22_dataframe_query"], "BaM port: partitioned variant = per-partition partials + merge"),
    "dali_02": (["24_dali_resize_normalize"], "resize / crop / normalize (no color ops)"),
    "cuvs_06": (["25_cuvs_ivf_build"], "BaM port: list construction from cuVS's trained centers; k-means training "
                                       "stays native"),
    "cuvs_07": (["26_cuvs_quantize"], "scalar int8 and binary quantization (no PCA / PQ training)"),
    "cudf_02": (["27_cudf_transform_rolling"], "arithmetic, fillna, cast, datetime fields"),
    "cudf_07": (["27_cudf_transform_rolling"], "trailing window over an int64 column: sum / min / max / mean"),
    "cugraph_04": (["28_cugraph_triangle_jaccard"], ""),
    "cugraph_06": (["28_cugraph_triangle_jaccard"], "Jaccard of every edge"),
    "cuml_06": (["29_cuml_onehot_tfidf"], ""),
    "cuml_07": (["29_cuml_onehot_tfidf"], "BaM port: TF-IDF transform with the fitted vocabulary and idf"),
    "cuspatial_04": (["30_cuspatial_linestring_trajectory"], "BaM port: brute force over all segments; native "
                                                            "also runs the quadtree API"),
    "cuspatial_06": (["30_cuspatial_linestring_trajectory"], "derive_trajectories + distances and speeds"),
    "nvcomp_02": (["31_nvcomp_crc32"], "CRC-32 and CRC-32C"),
}


def update_catalog(cases):
    path = BENCH / "frameworks/catalog.json"
    catalog = json.loads(path.read_text())
    for fw in catalog["frameworks"]:
        for op in fw["operators"]:
            op.pop("gids", None)
            if op["id"] not in CATALOG_CASES:
                continue
            ids, note = CATALOG_CASES[op["id"]]
            op["cases"] = ids
            for stage in ("native", "ubench"):
                states = [cases.get(c, {}).get(stage, "pending") for c in ids]
                if all(st == "pass" for st in states):
                    op[stage] = "pass"
                elif stage != "native":  # a native smoke may have passed on its own
                    op[stage] = "fail" if "fail" in states else "pending"
            if note:
                op["port_note"] = note
    path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")


NOTES = {
    "03_cuvs_cagra": "The candidate list remains in global scratch instead of shared memory because bench-sim "
        "mishandled decreasing 32-bit shared addresses (fixed on `main`); the port structure is retained: "
        "[sim_addr_note.md](../../bam/sim_addr_note.md).",
    "11_faiss_ivfpq": "On bench-sim, GIDS `bam` mode stalled in a page-state polling livelock in `pq_scan`; fixed on "
        "`main`: [gids_hotspot_stall_note.md](../../bam/gids_hotspot_stall_note.md).",
    "16_cugraph_pagerank_cc": "The input graph (986 vertices excluding self-loops) is connected, so the components result has 1 "
        "component. The default build converts 64-bit integer degrees to double with `__ll2double_rn`; "
        "only `BW_SIM_WORKAROUNDS=1` splits the computation into 32-bit halves (bench-sim returned 0 for "
        "this conversion: [sim_int_note.md](../../bam/sim_int_note.md)).",
    "23_nvcomp_codecs": "Snappy varints are checked using byte masks (bench-sim lacked sign extension for `ld.s8`; fixed "
        "on `main`: [sim_int_note.md](../../bam/sim_int_note.md)).",
    "17_cugraph_louvain_modularity": "Leiden: cuGraph reports a modularity value 8.0e-5 different from that of its returned partition. "
        "The port computes directly from the partition and therefore matches the CPU value. Integer "
        "counts are converted to double with `__ull2double_rn` in the default build; the workaround is "
        "used only with `BW_SIM_WORKAROUNDS=1` ([sim_int_note.md](../../bam/sim_int_note.md)).",
    "24_dali_resize_normalize": "DALI `fmaf` uses `__fmaf_rn` in the default build; only `BW_SIM_WORKAROUNDS=1` computes it with "
        "double operations (TwoSum, round-to-odd), because bench-sim did not fuse `fma.rn`: "
        "[fma_note.md](../../bam/fma_note.md). The port avoids 64-bit constant division (`mul.hi.u64`, "
        "unimplemented on bench-sim).",
}

# Native-stage details the progress list repeats (framework evidence beyond the oracle).
NATIVE_NOTES = {  # as measured on the A100 (gpu_emulator/docs/data/a100_20261009/native/)
    "20_cuml_umap_knn_graph": "입력: 2차원 latent를 64차원에 넣은 512행, UMAP trustworthiness 0.996",
    "21_cuspatial_pip_join": "cuSpatial point_in_polygon·quadtree join·shapely 결과 일치(1,974 pair)",
    "22_dataframe_query": "Polars GPU·Dask-cuDF(GPU 1개, 8 partition)·Spark RAPIDS가 pandas와 같은 결과",
}


def load(case, stage):
    path = BENCH / case / stage / "result.json"
    return json.loads(path.read_text()) if path.exists() else None


EXTRA_LABELS = {
    "max_abs_distance_error_vs_framework": "maximum distance difference from framework {:.1e}",
    "recall_at_k": "recall@10 {:.4f}",
    "max_abs_diff_vs_cugraph": "maximum difference from cuGraph PageRank {:.1e}",
    "abs_diff_vs_cugraph": "difference from cuGraph-reported modularity {:.1e}",
    "same_partition_as_cuml": "same partition as cuML: {}",
    "max_abs_diff_scaled_vs_cuml": "maximum difference from cuML transformed output {:.1e}",
    "max_rel_diff_scale_vs_cuml": "relative difference from cuML scale {:.1e}",
    "max_rel_err_explained_variance_vs_cuml": "relative difference from cuML explained variance {:.1e}",
    "min_abs_cos_components_vs_cuml": "minimum |cos| against cuML components {:.9f}",
    "bam_compressed_bytes": "port compressed size {:,} B",
    "nvcomp_lz4_compressed_bytes": "nvCOMP LZ4 compressed size {:,} B",
    "level0_modularity": "level 0 Q {:.4f}",
    "level0_sweeps": "{} sweeps",
    "level0_communities": "{} communities",
    "cugraph_louvain_modularity": "cuGraph full Louvain Q {:.4f}",
    "max_rel_diff_vs_cuml": "relative difference from cuML values {:.1e}",
    "max_rel_diff_distance_vs_cuspatial": "relative difference from cuSpatial distances {:.1e}",
    "max_rel_diff_speed_vs_cuspatial": "relative difference from cuSpatial speeds {:.1e}",
    "order_equal_cuspatial": "same sort order as cuSpatial: {}",
    "max_abs_diff_resized_vs_dali": "maximum difference from DALI resize output {}",
    "max_abs_diff_normalized_vs_dali": "maximum difference from DALI normalize output {}",
}


def extras(verification):
    ex = []
    if "rows_with_same_ids_as_framework" in verification:
        ex.append(f"ID sets matching the framework: {verification['rows_with_same_ids_as_framework']}/"
                  f"{verification['rows']} rows")
    for key, total, text in (("rows_with_same_list_as_cuvs", "rows", "lists matching cuVS: {}/{} rows"),
                             ("pairs_equal_cugraph", "pairs", "Jaccard values matching cuGraph: {}/{} pairs"),
                             ("points_same_nearest_as_cuspatial", "points", "nearest linestrings matching cuSpatial: {}/{} points")):
        if key in verification:
            ex.append(text.format(verification[key], verification[total]))
    if "labels_equal_framework" in verification:
        ex.append(f"labels matching the framework: {verification['labels_equal_framework']}/{verification['rows']} rows")
    ex += [label.format(verification[key]) for key, label in EXTRA_LABELS.items() if key in verification]
    return ex


def variant_extras(rows):
    """extras() of each variant's first row, prefixed with the variant when a case has several."""
    variants = list(dict.fromkeys(row["variant"] for row in rows))
    out = []
    for variant in variants:
        row = next(r for r in rows if r["variant"] == variant)
        ex = extras(row.get("verification") or {})
        if ex:
            out.append((f"{variant}: " if len(variants) > 1 else "") + ", ".join(ex))
    return out


def a100_ubench(case):
    """A case's A100 runs of the BaM port by run directory (those of A100_UBENCH_RUNS that exist), and its run
    without BaM's statistics counters (or None)."""
    def rec(run):
        path = A100_UBENCH / run / f"{case}.json"
        return json.loads(path.read_text()) if path.exists() else None
    runs = {run: rec(run) for run in A100_UBENCH_RUNS}
    return {run: r for run, r in runs.items() if r}, rec(A100_UBENCH_NO_STATS)


def ssd_reads(row):
    """4 KiB page reads of the cold pass (BaM's range counters), or '-' (direct mode)."""
    rc = (row or {}).get("range_counts_per_pass") or []
    return sum(v["read_io"] for v in rc[0].values()) if rc else "-"


def pass_ms(runs, variant, mode):
    """Per pass, the median over the runs of a variant and mode; None when a run has no PASS row for it."""
    rows = [next((x for x in r["rows"] if x["variant"] == variant and x["mode"] == mode), None) for r in runs]
    if not rows or any(x is None or x["status"] != "PASS" or not x.get("pass_ms") for x in rows):
        return None
    return [statistics.median(x["pass_ms"][i] for x in rows) for i in range(len(rows[0]["pass_ms"]))]


def ubench_readme(case, runs, no_stats):
    """The stage page from the A100 runs: per pass the median of the runs, the cold pass's SSD reads, the warm
    BaM pass of the build without BaM's statistics counters."""
    storage, native, port = PORTS[case]
    names, runs = list(runs), list(runs.values())
    first = runs[0]
    a100 = "../../../" + str(A100_UBENCH.relative_to(BENCH.parent))
    lines = ["| Variant | Mode | pass 0 (ms) | pass 1 (ms) | pass 1, counters off (ms) | SSD read (pass 0) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in first["rows"]:
        ms = pass_ms(runs, row["variant"], row["mode"])
        cells = [f"{ms[0]:.3f}", f"{ms[1]:.3f}"] if ms else ["FAIL", "FAIL"]
        ns = pass_ms([no_stats], row["variant"], row["mode"]) if no_stats and row["mode"] == "bam" else None
        cells.append(f"{ns[1]:.3f}" if ns else "-")
        lines.append(f"| {row['variant']} | {row['mode']} | " + " | ".join(cells) + f" | {ssd_reads(row)} |")
    ex = variant_extras(first["rows"])
    device = (first["rows"][0].get("record") or {}).get("device", {}).get("name", "GPU").removeprefix("NVIDIA ")
    opts = first.get("options", {})
    passed = sum(r["status"] == "PASS" for r in runs)
    dates = "/".join(dict.fromkeys(r["run_id"][:8] for r in runs))
    links = " · ".join([f"[{run}]({a100}/{run}/{case}.json)" for run in names]
                       + ([f"[counters off]({a100}/{A100_UBENCH_NO_STATS}/{case}.json)"] if no_stats else []))
    return f"""# BaM API → GPU ubench

**{dates}, {device} + emulated SSD ({opts.get('ssd')} profile, emulator {opts.get('emu_sms')} SM): {passed}/{len(runs)} runs PASS** — A100 records {links}

- Port: {port}
- Storage (BaM): {storage} / GPU memory: {native}
- Verification: outputs from all passes match the CPU reference bitwise (`scripts/bam_reference.py`, `ref_wave2.py`, `ref_wave3.py`){('; ' + '; '.join(ex)) if ex else ''}
- `bam`: BaM page cache (4 KiB pages, 64 MiB) + emulated NVMe. Pass 0 is cold; pass 1 is warm.
- `direct`: native control running the same kernels on ordinary device arrays.
- Times are medians across {len(runs)} runs. `counters off` is the `bam` warm pass from a build without BaM statistics counters ([no_stats.patch](../../../gpu_emulator/bam_emu/patches/experiments/no_stats.patch), 1 run; [A100 results](../../../gpu_emulator/docs/a100_results_20261009.md#framework-workloads)).

{chr(10).join(lines)}

{''.join('- ' + n + chr(10) for n in ([NOTES[case]] if case in NOTES else []))}
At fixture scale, launch overhead and dependency latency dominate. Performance comparisons require larger inputs.
Shared sources and constraints: [../../bam/README.md](../../bam/README.md).

```bash
UBENCH_ARCH=80 bash benchmarks/bam/build.sh ubench
benchmarks/.venv/bin/python benchmarks/bam/run_ubench.py {case} --gpu 0 --no-current
```
"""


def summary_table(path):
    lines = ["# A100 BaM-port timings", "",
             "Recorded emulator runs: cold = pass 0, warm = pass 1, direct = the same kernel's",
             "memory-resident control (pass 1). Values are medians of the two A100 runs with",
             "BaM statistics enabled. These fixture timings are separate from",
             "[device-code simulator calibration](../../docs/readme_calibration.md).", "",
             "| Case | Variant | Cold / warm / direct (ms) | Warm / direct | Cold SSD page reads |",
             "| --- | --- | ---: | ---: | ---: |"]
    for case in bundle.CASES:
        runs = list(a100_ubench(case)[0].values())
        for variant in bundle.CASES[case]:
            bam, direct = pass_ms(runs, variant, "bam"), pass_ms(runs, variant, "direct")
            if bam and direct:
                times = f"{bam[0]:.3f} / {bam[1]:.3f} / {direct[1]:.3f}"
                ratio = f"{bam[1] / direct[1]:.2f}"
            else:
                times, ratio = "—", "—"
            row = next((r for r in (runs[0]["rows"] if runs else [])
                        if r["variant"] == variant and r["mode"] == "bam"), None)
            reads = ssd_reads(row) if row else "—"
            lines.append(f"| {case[:2]} | {variant} | {times} | {ratio} | {reads} |")
    path.write_text("\n".join(lines).rstrip() + "\n")


# The requested groups (2026-10-01) -> (operation, case, variant or None, note on what the port covers).
GROUPS = [
    ("cuVS / Faiss", "ANN, distance/top-k, IVF/CAGRA, refinement; 추가: index 구축, 전처리", [
        ("Brute-force kNN (distance + top-k)", "08_cuvs_bruteforce_knn", None, ""),
        ("IVF-Flat search", "02_cuvs_ivf_flat", None, "cuVS index의 interleaved list를 그대로 읽음"),
        ("IVF-PQ search", "11_faiss_ivfpq", None, "Faiss index를 읽음"),
        ("CAGRA search", "03_cuvs_cagra", None, "CAGRA graph 위 best-first search proxy"),
        ("Refinement / reranking", "01_cuvs_refine", None, ""),
        ("IVF-Flat index build", "25_cuvs_ivf_build", None, "cuVS가 학습한 center로 list 구성; k-means 학습은 native"),
        ("Scalar int8 quantization", "26_cuvs_quantize", "scalar", "cuVS code와 비트 단위 일치"),
        ("Binary quantization", "26_cuvs_quantize", "binary", "cuVS code와 비트 단위 일치")]),
    ("cuDF / libcudf", "filter/gather, join/groupby/sort, strings, file decoding; 추가: column transform, "
                       "rolling window", [
        ("Filter → gather", "04_cudf_filter_gather", None, ""),
        ("Join → gather", "05_cudf_join_gather", None, "hash join"),
        ("GroupBy aggregation", "09_cudf_groupby_agg", None, "hash aggregation"),
        ("Sort → gather", "12_cudf_sort", None, "stable LSD radix sort"),
        ("Strings contains / find / length", "13_cudf_strings", None, ""),
        ("CSV decoding", "14_cudf_csv_decode", None, "정수 column CSV (Parquet/ORC 없음)"),
        ("Column transform", "27_cudf_transform_rolling", "transform", "산술·fillna·cast·날짜; cuDF와 비트 단위 일치"),
        ("Rolling window", "27_cudf_transform_rolling", "rolling", "sum·min·max·mean, window 16")]),
    ("cuGraph", "traversal, PageRank/CC, community, sampling; 추가: triangle counting, Jaccard", [
        ("BFS", "15_cugraph_bfs", None, ""),
        ("PageRank", "16_cugraph_pagerank_cc", "pagerank", "float64 pull, 100회"),
        ("Connected components", "16_cugraph_pagerank_cc", "components", "min-label 전파; 입력 graph는 component 1개"),
        ("Louvain level 0 (vertex moves)", "17_cugraph_louvain_modularity", "louvain_level0",
         "cuGraph의 up/down 이동 규칙, 정수 ΔQ; coarsening 없음"),
        ("Louvain partition → modularity", "17_cugraph_louvain_modularity", "louvain", "partition은 native"),
        ("Leiden partition → modularity", "17_cugraph_louvain_modularity", "leiden", "partition은 native"),
        ("Neighbor sampling → feature gather", "06_cugraph_sample_gather", None, "Floyd sampler proxy + replay"),
        ("Triangle count", "28_cugraph_triangle_jaccard", "triangles", "vertex별 triangle 수"),
        ("Jaccard similarity", "28_cugraph_triangle_jaccard", "jaccard", "모든 edge의 vertex pair")]),
    ("cuML", "KMeans/DBSCAN, PCA/UMAP, feature preprocessing; 추가: one-hot, TF-IDF", [
        ("K-Means assignment", "10_cuml_kmeans_assign", None, "predict 단계"),
        ("DBSCAN", "18_cuml_dbscan", None, ""),
        ("PCA", "19_cuml_pca_scaler", "pca", "covariance까지, 고유분해는 host"),
        ("UMAP kNN graph", "20_cuml_umap_knn_graph", None, "UMAP의 kNN graph 단계 (SGD 없음)"),
        ("StandardScaler", "19_cuml_pca_scaler", "scaler", ""),
        ("One-hot encoding", "29_cuml_onehot_tfidf", "onehot", "column 3개, category 1,057개"),
        ("TF-IDF", "29_cuml_onehot_tfidf", "tfidf", "fit된 vocabulary·idf로 transform")]),
    ("cuSpatial", "spatial indexing, point-in-polygon, spatial join; 추가: nearest linestring, trajectory", [
        ("Point-in-polygon join", "21_cuspatial_pip_join", "pip_join", "bbox filter → crossing test"),
        ("Spatial index query → join", "21_cuspatial_pip_join", "grid_join",
         "host에서 만든 Morton grid index를 storage에서 probe"),
        ("Spatial index build → join", "21_cuspatial_pip_join", "grid_build",
         "GPU에서 Morton key → radix sort → cell offset; native는 cuSpatial quadtree"),
        ("Nearest linestring", "30_cuspatial_linestring_trajectory", "nearest_linestring",
         "모든 segment brute force; native는 quadtree API도 실행"),
        ("Trajectory derive → distance/speed", "30_cuspatial_linestring_trajectory", "trajectory",
         "(id, 시각) 정렬 → 객체별 거리·속도")]),
    ("Polars GPU / Spark GPU / Dask cuDF", "dataframe query 및 분산 실행", [
        ("Q1-style query, single plan", "22_dataframe_query", "single", "engine이 아니라 query 연산자 port"),
        ("Q1-style query, 8 partitions + merge", "22_dataframe_query", "partitioned", "Dask식 partial 집계 → 병합")]),
    ("nvCOMP / DALI", "compression/decompression, multimedia preprocessing; 추가: CRC32", [
        ("LZ4 decompression", "07_nvcomp_decompress", None, "공개 LZ4 decoder (nvCOMP kernel 아님)"),
        ("Snappy decompression", "23_nvcomp_codecs", "snappy_decode", "공개 Snappy decoder"),
        ("LZ4 compression", "23_nvcomp_codecs", "lz4_encode", "greedy encoder, 출력은 nvCOMP와 다름(둘 다 유효)"),
        ("Resize / crop / normalize", "24_dali_resize_normalize", None, "DALI 출력과 비트 단위 일치"),
        ("CRC-32", "31_nvcomp_crc32", "crc32", "nvCOMP·zlib와 같은 값"),
        ("CRC-32C", "31_nvcomp_crc32", "crc32c", "nvCOMP와 같은 값")]),
]
MARK = {"pass": "PASS", "fail": "FAIL", "pending": "—"}


def link_text(href):
    """A finding's link text: the note's name under bam/, or the A100 results page."""
    return href.removeprefix("bam/") if href.startswith("bam/") else "A100 결과"


def stage_mark(case, stage, variant):
    r = load(case, stage)
    if not r:
        return "—"
    if stage == "native" or variant is None:
        return MARK.get(r["status"].lower(), r["status"])
    rows = [row for row in r["rows"] if row["variant"] == variant]
    if not rows:
        return "—"
    return "PASS" if all(row["status"] == "PASS" for row in rows) else "FAIL"


def progress(path):
    lines = ["# Workload coverage", "",
             "Native and emulator PASS marks describe recorded fixture correctness checks.",
             "Simulator kernel-time accuracy is evaluated separately over 47 direct and 47 BaM",
             "device-code variants in [calibration](../docs/readme_calibration.md).", ""]
    for title, _, rows in GROUPS:
        lines += [f"## {title}", "", "| Operation | Case | Native | Emulator | Port scope |",
                  "| --- | --- | --- | --- | --- |"]
        for label, case, variant, _ in rows:
            marks = [stage_mark(case, st, variant) for st in ("native", "ubench")]
            lines.append(f"| {label} | [{case[:2]}]({case}/) | " + " | ".join(marks) + f" | {PORTS[case][2]} |")
        lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n")


def readme_status(path):
    """Rewrites the block between the status markers of benchmarks/README.md: one row per requested group."""
    begin, end = "<!-- status:begin -->", "<!-- status:end -->"
    text = path.read_text()
    if begin not in text or end not in text:
        return
    lines = ["| Area | Native · emulator PASS |", "| --- | --- |"]
    totals = [0, 0, 0]
    for title, _, rows in GROUPS:
        marks = [[stage_mark(case, st, variant) for st in ("native", "ubench")] for _, case, variant, _ in rows]
        counts = [sum(m[i] == "PASS" for m in marks) for i in range(2)]
        totals = [totals[0] + len(rows)] + [totals[i + 1] + counts[i] for i in range(2)]
        cases = ", ".join(sorted({case[:2] for _, case, _, _ in rows}))
        lines.append(f"| {title} ({cases}) | {len(rows)} operations: {counts[0]} · {counts[1]} |")
    lines.append(f"| Total | {totals[0]} operations: {totals[1]} · {totals[2]} |")
    head, rest = text.split(begin, 1)
    path.write_text(head + begin + "\n" + "\n".join(lines) + "\n" + end + rest.split(end, 1)[1])


def main():
    status = json.loads((BENCH / "status.json").read_text())
    cases = {}
    for case in bundle.CASES:
        stages = {}
        for stage in ("native", "ubench"):
            r = load(case, stage)
            stages[stage] = r["status"].lower() if r else "pending"
        cases[case] = stages
        cfg_path = BENCH / case / "config.json"
        cfg = json.loads(cfg_path.read_text())
        cfg["stages"] = stages
        cfg["evidence_class"] = "fixture_correctness_native_emulator" if all(v == "pass" for v in stages.values()) \
            else "fixture_correctness_partial"
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    update_catalog(cases)
    summary_table(BENCH / "bam" / "summary.md")
    progress(BENCH / "PROGRESS.md")
    readme_status(BENCH / "README.md")
    status["cases"] = cases
    status["simulator_calibration"] = "../docs/readme_calibration.md"
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    status["stage_pass_counts"] = {s: sum(c[s] == "pass" for c in cases.values()) for s in ("native", "ubench")}
    (BENCH / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
    for case, st in cases.items():
        print(f"{case:28s} {st['native']:8s} {st['ubench']:8s}")


if __name__ == "__main__":
    main()
