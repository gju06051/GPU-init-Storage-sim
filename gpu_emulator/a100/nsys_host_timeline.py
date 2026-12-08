#!/usr/bin/env python3
"""The host's side of each pass, in order, from Nsight Systems exports (.sqlite): every CUDA API call of the host
thread inside an NVTX pass range (BaM's programs, without one: each run they time with a cudaEventRecord pair, from
the start record to the cudaEventSynchronize on the end record; else from the program's first workload operation to
its last), with the CPU time before it, its own duration and the GPU operation it started, so that a pass can be
replayed against other kernel durations (a100/host_replay.py).

  python3 a100/nsys_host_timeline.py DIR_OR_SQLITE ... --out timeline.jsonl

Standard library only (runs on the A100 host). One record per range:
  range, dur_ns, file, events: [[api, cpu_before_ns, api_ns, op]], op = null or
  {"type": "kernel"|"memcpy"|"memset", "name", "gpu_ns", "lag_ns" (GPU start - API start), "bytes", "kind"};
  a synchronizing call also gets {"wait_ns": its time spent waiting for the GPU's earlier work}.
The emulator's kernels (emulator_kernel, printf_setup_kernel, stop_kernel) and calls on other host threads are
left out.
"""
import argparse
import glob
import json
import os
import re
import sqlite3

EMULATOR = {"emulator_kernel", "printf_setup_kernel", "stop_kernel"}


def analyse(path):
    c = sqlite3.connect(path)
    s = {i: v for i, v in c.execute("select id, value from StringIds")}
    t = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    ops = {}  # correlationId -> op
    for start, end, short, corr in c.execute("select start, end, shortName, correlationId from CUPTI_ACTIVITY_KIND_KERNEL"):
        ops[corr] = {"type": "kernel", "name": s.get(short, str(short)), "start": start, "end": end}
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in t:
        for start, end, b, kind, corr in c.execute(
                "select start, end, bytes, copyKind, correlationId from CUPTI_ACTIVITY_KIND_MEMCPY"):
            ops[corr] = {"type": "memcpy", "name": f"memcpy{kind}", "start": start, "end": end, "bytes": b, "kind": kind}
    if "CUPTI_ACTIVITY_KIND_MEMSET" in t:
        for start, end, b, corr in c.execute("select start, end, bytes, correlationId from CUPTI_ACTIVITY_KIND_MEMSET"):
            ops[corr] = {"type": "memset", "name": "memset", "start": start, "end": end, "bytes": b}
    work = sorted((o["start"], o["end"]) for o in ops.values() if o["name"] not in EMULATOR)
    calls = sorted((start, end, s.get(n, str(n)), corr, tid) for start, end, n, corr, tid in
                   c.execute("select start, end, nameId, correlationId, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"))
    # the host thread: the one that launches the workload kernels
    launches = {}
    for start, end, name, corr, tid in calls:
        o = ops.get(corr)
        if o and o["type"] == "kernel" and o["name"] not in EMULATOR:
            launches[tid] = launches.get(tid, 0) + 1
    host = max(launches, key=launches.get) if launches else None
    calls = [x for x in calls if x[4] == host]
    ranges = []
    if "NVTX_EVENTS" in t:
        for start, end, text, text_id in c.execute("select start, end, text, textId from NVTX_EVENTS"):
            name = text if text is not None else s.get(text_id)
            if end and name and re.search(r"pass \d+$", name):
                ranges.append((start, end, name))
    if not ranges:
        # BaM's programs time a run with an event pair: cudaEventRecord(start), the run, cudaEventRecord(end),
        # cudaEventSynchronize(end) (cudaEventElapsedTime is not traced). The emulator's cudaDeviceSynchronize
        # records one event of its own (created on first use: the record right after cudaEventCreateWithFlags) on
        # the program's stream and waits for it: those records are no run's start or end. One range per run that
        # launched workload kernels, from its start record to the synchronization on its end record ("run N")
        event = {}  # cudaEventRecord's correlationId -> eventId
        if "CUPTI_ACTIVITY_KIND_CUDA_EVENT" in t:
            event = {corr: e for corr, e in c.execute("select correlationId, eventId from CUPTI_ACTIVITY_KIND_CUDA_EVENT")}
        names = [x[2].split("_v")[0] for x in calls]
        runs, cur, device_sync = [], None, set()
        for i, (start, end, api, corr, tid) in enumerate(calls):
            if names[i] != "cudaEventRecord":
                continue
            ev = event.get(corr, ("call", i))
            if i and names[i - 1] == "cudaEventCreateWithFlags":
                device_sync.add(ev)
            if ev in device_sync:
                continue
            if i + 1 < len(calls) and names[i + 1] == "cudaEventSynchronize":
                if cur is not None:
                    runs.append((cur, calls[i + 1][1]))
                cur = None
            else:
                cur = start
        for r0, r1 in runs:
            if any(o["type"] == "kernel" and o["name"] not in EMULATOR and r0 <= o["start"] <= r1 for o in ops.values()):
                ranges.append((r0, r1, f"run {len(ranges)}"))
    if not ranges and work:
        ranges = [(work[0][0], work[-1][1], "program")]
    out = []
    for r0, r1, name in sorted(ranges):
        events, prev = [], r0
        for start, end, api, corr, tid in calls:
            if start < r0 or start > r1:
                continue
            o = ops.get(corr)
            op = None
            if o and o["name"] not in EMULATOR:
                op = {"type": o["type"], "name": o["name"], "gpu_ns": o["end"] - o["start"], "lag_ns": o["start"] - start}
                for k in ("bytes", "kind"):
                    if k in o:
                        op[k] = o[k]
            ev = [api.split("_v")[0], max(0, start - prev), end - start, op]
            done = [e for s0, e in work if e <= end and e > start]  # earlier GPU work that finished inside the call
            if done:
                ev.append({"wait_ns": max(done) - start})
            events.append(ev)
            prev = end
        out.append({"range": name, "dur_ns": r1 - r0, "tail_cpu_ns": max(0, r1 - prev), "events": events})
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
                r["file"] = os.path.basename(p)
                f.write(json.dumps(r) + "\n")
    print(f"{len(files)} exports -> {a.out}")


if __name__ == "__main__":
    main()
