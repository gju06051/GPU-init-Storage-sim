#!/usr/bin/env python3
"""14 native: cudf.read_csv of an all-int64 CSV from a file and from a host buffer, checked against the integers."""
import argparse
import io
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["fact_row_ids.npy", "fact_keys.npy", "fact_payload.npy"]
C1_SHIFT = 50000  # c1 = payload[:, 1] - 50000 puts negative numbers in the text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cudf

    cfg = nc.load_config(CASE_DIR)
    names, rows = cfg["columns"], cfg["rows"]
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        row_ids, keys, payload = (nc.load_input(n) for n in INPUTS)
    expected = np.stack([row_ids[:rows], keys[:rows], payload[:rows, 0], payload[:rows, 1] - C1_SHIFT],
                        axis=1).astype(np.int64)
    header = (",".join(names) + "\n").encode()
    csv = header + "".join(",".join(map(str, r)) + "\n" for r in expected.tolist()).encode()
    dtype = {c: "int64" for c in names}
    tmp = Path(tempfile.mkdtemp(prefix="cudf_csv_decode_"))
    path = tmp / "table.csv"
    path.write_bytes(csv)  # freshly written: the file read is served from the page cache

    def read_file():  # host file read + H2D + GPU parse
        return cudf.read_csv(path, dtype=dtype, compression=None)

    def read_buffer():  # parse from host memory (H2D + GPU parse)
        return cudf.read_csv(io.BytesIO(csv), dtype=dtype, compression=None)

    try:
        with ph.phase("first_read"):
            read_file()
        timings = {"read_csv_file": ph.repeat("read_csv_file", read_file, args.warmup, args.repeats),
                   "read_csv_buffer": ph.repeat("read_csv_buffer", read_buffer, args.warmup, args.repeats)}
        with ph.phase("d2h"):
            frames = {"file": read_file().to_pandas(), "buffer": read_buffer().to_pandas()}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    checks = {"numpy_loadtxt_equals_expected": bool(np.array_equal(
        np.loadtxt(io.BytesIO(csv), delimiter=",", skiprows=1, dtype=np.int64), expected))}
    for src, frame in frames.items():
        checks[f"{src}_columns_equal"] = list(frame.columns) == names
        checks[f"{src}_dtypes_int64"] = all(str(t) == "int64" for t in frame.dtypes)
        checks[f"{src}_values_equal"] = bool(np.array_equal(frame.to_numpy(), expected))
    passed = all(checks.values())
    nc.export_derived(CASE, {"expected_columns": expected}, {"table.csv": csv},
                      meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS),
                            "header_bytes": len(header), "n_rows": rows, "n_cols": len(names), "columns": names,
                            "values": f"id=fact_row_ids, key=fact_keys, c0=fact_payload[:, 0], "
                                      f"c1=fact_payload[:, 1] - {C1_SHIFT}; first {rows} rows",
                            "format": "ASCII; header line then one line per row; ',' delimiter, '\\n' terminator, no "
                                      "quoting or blanks; decimal integers with an optional leading '-'",
                            "layout": "table.csv is the raw file; expected_columns[r, c] is field c of data line r"})
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "cudf.read_csv(path | io.BytesIO, dtype=int64 for every column, compression=None)", "config": cfg,
        "environment": nc.environment(gpu), "inputs": nc.input_hashes(INPUTS), "oracle": checks,
        "access": {"csv_bytes": len(csv), "header_bytes": len(header), "rows": rows, "columns": len(names),
                   "mean_line_bytes": round((len(csv) - len(header)) / rows, 3),
                   "negative_values": int((expected < 0).sum()), "decoded_bytes": int(expected.nbytes)},
        "file_note": "temp file from tempfile.mkdtemp (TMPDIR), written just before the reads, so the path read "
                     "comes from the page cache",
        "phases_ms": ph.phases, "timing": timings,
        "outputs": {"csv_sha256": nc.sha256_bytes(csv), "output_sha256": nc.sha256_array(expected)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} read_csv file {timings['read_csv_file']['median']} ms buffer "
          f"{timings['read_csv_buffer']['median']} ms, {len(csv)} B; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
