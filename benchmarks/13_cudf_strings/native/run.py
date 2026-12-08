#!/usr/bin/env python3
"""13 native: cuDF string contains / find / len over text lines, checked against Python str methods."""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["compression_text.bin"]


def text_lines(data, rows):
    """First `rows` non-empty lines of the text (split on \\n, trailing \\r stripped); they must be ASCII."""
    lines = [line[:-1] if line.endswith(b"\r") else line for line in data.split(b"\n")]
    lines = [line for line in lines if line][:rows]
    if len(lines) != rows:
        raise AssertionError(f"only {len(lines)} non-empty lines, need {rows}")
    if not all(line.isascii() for line in lines):
        raise AssertionError("non-ASCII line: byte and character indices would differ")
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cudf
    import cupy as cp

    def host(col, dtype):
        return cp.asarray(col.data()).view(dtype)[col.offset():col.offset() + col.size()].get()

    cfg = nc.load_config(CASE_DIR)
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        lines = text_lines(nc.load_input(INPUTS[0]), cfg["rows"])
    strings = [line.decode("ascii") for line in lines]
    with ph.phase("h2d"):
        series = cudf.Series(strings)
    pat_contains, pat_find = cfg["contains_pattern"], cfg["find_pattern"]

    def contains():
        return series.str.contains(pat_contains, regex=False)

    def find():
        return series.str.find(pat_find)

    def length():
        return series.str.len()

    with ph.phase("first_ops"):
        contains(), find(), length()
    timings = {"str_contains": ph.repeat("str_contains", contains, args.warmup, args.repeats),
               "str_find": ph.repeat("str_find", find, args.warmup, args.repeats),
               "str_len": ph.repeat("str_len", length, args.warmup, args.repeats)}
    with ph.phase("d2h"):
        got = {"contains": contains().to_numpy(), "find": find().to_numpy(), "len": length().to_numpy()}
        col = series._column.to_pylibcudf()  # libcudf strings column: offsets child + chars buffer
        offsets_child = col.children()[0]
        offsets_dtype = np.int64 if offsets_child.type().id().name == "INT64" else np.int32
        cudf_offsets = host(offsets_child, offsets_dtype)
        cudf_chars = cp.asarray(col.data()).view(cp.uint8)[:int(cudf_offsets[-1])].get()

    lengths = np.array([len(line) for line in lines], np.int64)
    chars = np.frombuffer(b"".join(lines), np.uint8)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    expected = {"contains": np.array([pat_contains in s for s in strings], np.uint8),
                "find": np.array([s.find(pat_find) for s in strings], np.int32),
                "len": np.array([len(s) for s in strings], np.int32)}
    byte_find = np.array([line.find(pat_find.encode()) for line in lines], np.int32)
    checks = {"contains_equal": bool(np.array_equal(got["contains"].astype(np.uint8), expected["contains"])),
              "find_equal": bool(np.array_equal(got["find"], expected["find"])),
              "len_equal": bool(np.array_equal(got["len"], expected["len"])),
              "ascii_byte_index_equals_char_index": bool(np.array_equal(byte_find, expected["find"])
                                                         and np.array_equal(lengths, expected["len"])),
              "export_equals_libcudf_strings_layout": bool(np.array_equal(cudf_offsets, offsets)
                                                           and np.array_equal(cudf_chars, chars))}
    passed = all(checks.values())
    nc.export_derived(CASE, {"chars": chars, "offsets": offsets, "expected_contains": expected["contains"],
                             "expected_find": expected["find"], "expected_len": expected["len"]},
                      meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS),
                            "rows": cfg["rows"], "contains_pattern": pat_contains, "find_pattern": pat_find,
                            "lines": "first non-empty lines of compression_text.bin split on \\n, trailing \\r "
                                     "stripped; all ASCII, so byte index == character index",
                            "layout": "line i = chars[offsets[i]:offsets[i+1]], no separators (the libcudf strings "
                                      f"column layout; libcudf itself holds {np.dtype(offsets_dtype)} offsets here)",
                            "semantics": {"expected_contains": "1 if contains_pattern is a substring (regex=False)",
                                          "expected_find": "first index of find_pattern, -1 when absent",
                                          "expected_len": "characters per line"}})
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "cudf.Series.str.contains(regex=False) / str.find / str.len", "config": cfg,
        "environment": nc.environment(gpu), "inputs": nc.input_hashes(INPUTS), "oracle": checks,
        "access": {"rows": len(lines), "chars_bytes": int(chars.size), "offsets_bytes": int(offsets.nbytes),
                   "mean_line_bytes": round(float(lengths.mean()), 3), "max_line_bytes": int(lengths.max()),
                   "lines_containing": int(expected["contains"].sum()),
                   "lines_found": int((expected["find"] >= 0).sum())},
        "native_dtypes": {**{k: str(v.dtype) for k, v in got.items()}, "offsets": str(np.dtype(offsets_dtype))},
        "phases_ms": ph.phases, "timing": timings,
        "outputs": {f"expected_{k}_sha256": nc.sha256_array(v) for k, v in expected.items()},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} contains {timings['str_contains']['median']} ms find "
          f"{timings['str_find']['median']} ms len {timings['str_len']['median']} ms; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
