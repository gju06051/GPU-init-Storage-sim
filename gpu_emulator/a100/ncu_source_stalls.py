#!/usr/bin/env python3
"""Where an A100 kernel's warps wait, instruction by instruction: an Nsight Compute report's source page (SASS,
warp-state sampling) summarized per kernel (2026-10-13 gap analysis, docs/a100_gaps_20261013.md).

For each kernel launch in the report: the sampled stall reasons over the whole kernel, then the SASS instructions
that hold most of the samples (executions, samples, their reasons). With --json, the same as records.

  python3 a100/ncu_source_stalls.py REPORT.ncu-rep [--kernel REGEX] [--top N] [--launch K] [--json FILE]

Needs ncu (NCU=..., else ncu on PATH or /usr/local/cuda*/bin/ncu); reads reports of any GPU, no GPU needed.
"""
import argparse
import csv
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys


def find_ncu():
    if os.environ.get("NCU"):
        return os.environ["NCU"]
    exe = shutil.which("ncu")
    if exe:
        return exe
    found = sorted(glob.glob("/usr/local/cuda*/bin/ncu"))
    if not found:
        sys.exit("ncu not found: set NCU")
    return found[-1]


def blocks(report):
    """(kernel name, header, rows) per kernel launch of the report's SASS source page."""
    out = subprocess.run([find_ncu(), "--import", report, "--page", "source", "--csv", "--print-source", "sass"],
                         capture_output=True, text=True, check=True).stdout
    rows = list(csv.reader(io.StringIO(out)))
    res, i = [], 0
    while i < len(rows):
        if rows[i] and rows[i][0] == "Kernel Name":
            name, hdr, data = rows[i][1], rows[i + 1], []
            i += 2
            while i < len(rows) and not (rows[i] and rows[i][0] == "Kernel Name"):
                if len(rows[i]) == len(hdr):
                    data.append(rows[i])
                i += 1
            res.append((name, hdr, data))
        else:
            i += 1
    return res


def summarize(name, hdr, data, top):
    col = {h: k for k, h in enumerate(hdr)}
    reasons = [h for h in hdr if h.startswith("stall_") and "Not Issued" not in h]
    num = lambda r, h: float(r[col[h]] or 0) if r[col[h]] not in ("", "-") else 0.0
    total = {h[6:]: sum(num(r, h) for r in data) for h in reasons}
    samples = sum(num(r, "Warp Stall Sampling (All Samples)") for r in data)
    insts = []
    for r in data:
        s = num(r, "Warp Stall Sampling (All Samples)")
        if s:
            insts.append({"sass": r[col["Source"]].strip(), "executed": num(r, "Instructions Executed"),
                          "samples": s, "reasons": {h[6:]: num(r, h) for h in reasons if num(r, h)}})
    insts.sort(key=lambda x: -x["samples"])
    return {"kernel": name, "samples": samples, "executed": sum(num(r, "Instructions Executed") for r in data),
            "reasons": {k: v for k, v in sorted(total.items(), key=lambda kv: -kv[1]) if v},
            "top": insts[:top]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report")
    ap.add_argument("--kernel", default="", help="only kernels whose name matches")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--launch", type=int, default=None, help="only the K-th matching launch (0-based)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    recs = []
    k = -1
    for name, hdr, data in blocks(a.report):
        if a.kernel and not re.search(a.kernel, name):
            continue
        k += 1
        if a.launch is not None and k != a.launch:
            continue
        s = summarize(name, hdr, data, a.top)
        recs.append(s)
        n = s["samples"] or 1
        print(f"== {name[:110]}  launch {k}: {s['executed']:.0f} warp instructions, {s['samples']:.0f} samples")
        print("   reasons: " + ", ".join(f"{r} {v / n:.0%}" for r, v in s["reasons"].items() if v / n >= 0.01))
        for t in s["top"]:
            rs = ", ".join(f"{r} {v:.0f}" for r, v in sorted(t["reasons"].items(), key=lambda kv: -kv[1]))
            print(f"   {t['samples'] / n:5.1%} {t['executed']:9.0f}x  {t['sass'][:70]:70s} {rs}")
    if not recs:
        sys.exit("no matching kernel source records; check the report and --kernel/--launch filter")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(recs, f, indent=1)


if __name__ == "__main__":
    main()
