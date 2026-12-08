#!/usr/bin/env python3
"""Where a pass's time goes outside the GPU's kernels, from Nsight Systems exports (.sqlite, `nsys export` or
`nsys stats` leaves one next to each report): per NVTX pass range (or the whole program when it has none), the
workload kernels' busy time, the GPU-idle gaps between them and the CUDA API calls the host made in each gap.

  python3 a100/nsys_host_gaps.py DIR_OR_SQLITE ... --out gaps.jsonl

Standard library only (runs on the A100 host). The emulator's kernels (emulator_kernel, printf_setup_kernel,
stop_kernel) are not workload: their time counts as idle. One record per pass:
  dur_ns, kernels, kernel_busy_ns, memcpy (count, bytes, gpu_ns by kind), memset count, idle_ns, gaps (count),
  api (name -> [count, total_ns]), and per gap the API calls inside it, summarised as gap_events: a list of
  [idle_ns, launches, syncs, memcpys, memcpy_bytes, other_api_ns] for each gap before a workload kernel.
"""
import argparse
import glob
import json
import os
import re
import sqlite3

EMULATOR = {"emulator_kernel", "printf_setup_kernel", "stop_kernel"}
SYNC_API = re.compile(r"^cuda(DeviceSynchronize|StreamSynchronize|EventSynchronize|ThreadSynchronize)")
MEMCPY_API = re.compile(r"^cudaMemcpy")
LAUNCH_API = re.compile(r"^(cudaLaunchKernel|cudaLaunch|cuLaunchKernel)")


def strings(c):
    return {i: s for i, s in c.execute("select id, value from StringIds")}


def tables(c):
    return {r[0] for r in c.execute("select name from sqlite_master where type='table'")}


def analyse(path):
    c = sqlite3.connect(path)
    s = strings(c)
    t = tables(c)
    kernels = []
    for start, end, short in c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
        kernels.append((start, end, s.get(short, str(short))))
    api = [(start, end, s.get(n, str(n))) for start, end, n in
           c.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME")]
    memcpy = list(c.execute("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY")) \
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in t else []
    memset = list(c.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMSET")) \
        if "CUPTI_ACTIVITY_KIND_MEMSET" in t else []
    ranges = []
    if "NVTX_EVENTS" in t:
        for start, end, text, text_id in c.execute("select start, end, text, textId from NVTX_EVENTS"):
            name = text if text is not None else s.get(text_id)
            if end and name and re.search(r"pass \d+$", name):
                ranges.append((start, end, name))
    if not ranges:  # the whole program: first to last workload kernel
        work = [k for k in kernels if k[2] not in EMULATOR]
        if work:
            ranges = [(min(k[0] for k in work), max(k[1] for k in work), "program")]
    out = []
    for r0, r1, name in sorted(ranges):
        ks = sorted(k for k in kernels if k[2] not in EMULATOR and k[0] >= r0 and k[1] <= r1)
        busy, cur = 0, None
        for k0, k1, _ in ks:
            if cur is None or k0 > cur[1]:
                if cur:
                    busy += cur[1] - cur[0]
                cur = [k0, k1]
            else:
                cur[1] = max(cur[1], k1)
        if cur:
            busy += cur[1] - cur[0]
        calls = sorted(a for a in api if a[0] >= r0 and a[0] <= r1)
        summary = {}
        for a0, a1, n in calls:
            e = summary.setdefault(n, [0, 0])
            e[0] += 1
            e[1] += a1 - a0
        mc = [m for m in memcpy if m[0] >= r0 and m[1] <= r1]
        by_kind = {}
        for m0, m1, b, kind in mc:
            e = by_kind.setdefault(str(kind), [0, 0, 0])
            e[0] += 1
            e[1] += b
            e[2] += m1 - m0
        # the gap before each workload kernel: from the previous kernel's end (or the range start) to its start,
        # with the host's API calls that began in it
        gaps, prev_end = [], r0
        for k0, k1, kname in ks:
            if k0 > prev_end:
                inside = [a for a in calls if prev_end <= a[0] < k0]
                gaps.append([k0 - prev_end,
                             sum(1 for a in inside if LAUNCH_API.match(a[2])),
                             sum(1 for a in inside if SYNC_API.match(a[2])),
                             sum(1 for a in inside if MEMCPY_API.match(a[2])),
                             sum(b for m0, m1, b, kind in mc if prev_end <= m0 < k0),
                             sum(a[1] - a[0] for a in inside
                                 if not (LAUNCH_API.match(a[2]) or SYNC_API.match(a[2]) or MEMCPY_API.match(a[2])))])
            prev_end = max(prev_end, k1)
        tail = r1 - prev_end
        out.append({"range": name, "dur_ns": r1 - r0, "kernels": len(ks), "kernel_busy_ns": busy,
                    "idle_ns": (r1 - r0) - busy, "tail_ns": tail, "gaps": len(gaps),
                    "memcpy": by_kind, "memsets": sum(1 for m in memset if m[0] >= r0 and m[1] <= r1),
                    "api": summary, "gap_events": gaps})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = []
    for i in a.inputs:
        files += sorted(glob.glob(os.path.join(i, "*.sqlite"))) if os.path.isdir(i) else [i]
    with open(a.out, "w") as f:
        for p in files:
            try:
                recs = analyse(p)
            except Exception as exc:  # noqa: BLE001 - one bad export should not stop the rest
                recs = [{"error": str(exc)}]
            for r in recs:
                r["file"] = os.path.relpath(p, os.path.dirname(os.path.dirname(os.path.abspath(p))))
                f.write(json.dumps(r) + "\n")
    print(f"{len(files)} exports -> {a.out}")


if __name__ == "__main__":
    main()
