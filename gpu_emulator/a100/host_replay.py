#!/usr/bin/env python3
"""The host's side of a pass, replayed against other GPU times: a pass's CUDA API calls on the A100 (Nsight
Systems, a100/nsys_host_timeline.py), in order, with the CPU time between them, driving an in-order GPU queue whose
kernels take the simulator's time instead of the A100's. The pass then costs what the A100's host would have
waited for the simulated GPU: launches and copies queue behind each other, synchronous copies and
synchronizations wait for the queue, and the harness's kernel waits (ub::wait_event: cudaEventQuery, a 200 us
sleep, again) take as many polls as the GPU needs.

  python3 a100/host_replay.py --check TIMELINE.jsonl ...      # replay with the A100's own GPU times

Rules, per call (h: host time, q: when the GPU's queue drains; times from the trace unless said otherwise):
  cpu time before the call               h += cpu_before
  cudaLaunchKernel, cudaMemsetAsync,     the op starts at max(q, h + lag): its own latency where the GPU was idle
  cudaMemcpyAsync                        in the trace, else the median of its kind on an idle GPU; q = start + its
                                         GPU time; h += the call's time
  cudaMemcpy                             starts as above; q = start + GPU time; h = q + its own return latency
                                         (pageable copies return after the host's staging copy)
  cuda*Synchronize, cudaFree             h = max(h + the call's own time, q + return latency)
  cudaEventRecord                        the event is done at max(q + 6 us, the call + 9.5 us) (the traces'
                                         first queries)
  a run of cudaEventQuery (wait_event)   the first query at h; while the recorded event is not done, sleep the
                                         trace's poll period and query again
  anything else                          h += the call's time
  after the last call                    h += the CPU time to the range's end
"""
import argparse
import json
import statistics
from collections import defaultdict

ASYNC = ("cudaLaunchKernel", "cudaMemsetAsync", "cudaMemcpyAsync")
# When a recorded event completes on the A100 (from the traces' wait_event loops: a first query 9.7-14 us after
# the record and >= 5.9 us after the GPU's queue drained found it done; 336 of 343 earlier ones did not)
EVENT_AFTER_DRAIN_NS, EVENT_AFTER_RECORD_NS = 6000, 9500
# Nsight Systems stretches the host's own time (CUPTI's API tracing): the replay of the traces' own GPU times
# meets the unprofiled pass times (the harness's cudaEventElapsedTime) with the host's CPU and API times at 0.8 of
# the traced (94 bam-mode passes: median 1.009, relative MSE 0.0036; 94 direct-mode passes: 1.034)
HOST_SCALE = 0.8
SYNC = ("cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize", "cudaThreadSynchronize", "cudaFree")


def load(paths):
    out = []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if "error" not in r:
                out.append(r)
    return out


def constants(recs):
    """Medians from the traces: the GPU start latency of each op kind when the GPU was idle (no earlier op still
    running when the call began, from the trace's own times), a synchronous copy's and a synchronization's return
    latency, and the wait_event poll period."""
    lag, ret_copy, ret_sync, period = defaultdict(list), [], [], []
    for r in recs:
        t, busy_until = 0, 0  # trace time from the range start; the latest end of the ops so far
        evs = r["events"]
        for i, ev in enumerate(evs):
            api, cpu, dur, op = ev[0], ev[1], ev[2], ev[3]
            t += cpu
            if op:
                if busy_until <= t:
                    lag[op["type"]].append(op["lag_ns"])
                busy_until = max(busy_until, t + op["lag_ns"] + op["gpu_ns"])
            if api == "cudaMemcpy" and op:
                ret_copy.append(dur - op["lag_ns"] - op["gpu_ns"])
            wait = ev[4]["wait_ns"] if len(ev) > 4 else 0
            if api in SYNC and wait:
                ret_sync.append(dur - wait)
            if api == "cudaEventQuery" and i and evs[i - 1][0] == "cudaEventQuery":
                period.append(cpu)
            t += dur
    med = lambda xs, d: statistics.median(xs) if xs else d
    return {"lag": {k: med(v, 5000) for k, v in lag.items()}, "ret_copy": max(0, med(ret_copy, 2000)),
            "ret_sync": max(0, med(ret_sync, 2000)), "period": med(period, 275000)}


def own_lags(rec):
    """Per event: the op's start latency where the GPU was idle at the call in the trace (else None), and a
    synchronous copy's own return latency (pageable copies return after the host's staging copy)."""
    t, busy_until, lags, rets = 0, 0, [], []
    for ev in rec["events"]:
        api, cpu, dur, op = ev[0], ev[1], ev[2], ev[3]
        t += cpu
        lag = ret = None
        if op:
            if busy_until <= t:
                lag = op["lag_ns"]
            busy_until = max(busy_until, t + op["lag_ns"] + op["gpu_ns"])
            if api == "cudaMemcpy":
                ret = max(0, dur - op["lag_ns"] - op["gpu_ns"])
        lags.append(lag)
        rets.append(ret)
        t += dur
    return lags, rets


def replay(rec, c, kernel_ns=None, window="range", host_scale=1.0):
    """Pass time (ns). kernel_ns: the GPU time of each kernel launch in order (default: the A100's).
    window "range": the host's time over the NVTX range; "events": the GPU time between the range's first and
    last cudaEventRecord (cudaEventElapsedTime of the harness's pass marks: the marker's timestamp is when the
    GPU reaches it, max(q, the call + a small op's latency))."""
    h, q, k, marker = 0.0, 0.0, 0, 0.0
    stamps = []
    evs = [[e[0], e[1] * host_scale, e[2] * host_scale] + list(e[3:]) for e in rec["events"]]
    lags, rets = own_lags(rec)
    i = 0
    while i < len(evs):
        api, cpu, dur, op = evs[i][0], evs[i][1], evs[i][2], evs[i][3]
        if api == "cudaEventQuery":  # a wait_event loop: this query and the ones right after it
            j = i
            while j + 1 < len(evs) and evs[j + 1][0] == "cudaEventQuery":
                j += 1
            h += cpu + dur
            period = statistics.median([evs[x][1] for x in range(i + 1, j + 1)]) if j > i else c["period"]
            while marker > h:
                h += period + dur
            i = j + 1
            continue
        h += cpu
        if op:
            gpu = op["gpu_ns"]
            if op["type"] == "kernel":
                if kernel_ns is not None:
                    gpu = kernel_ns[k] if k < len(kernel_ns) else gpu
                k += 1
            lag = lags[i] if lags[i] is not None else c["lag"].get(op["type"], 5000)
            start = max(q, h + lag)
            q = start + gpu
        if api == "cudaMemcpy" and op:
            h = q + (rets[i] if rets[i] is not None else c["ret_copy"])
        elif api in SYNC:
            wait = evs[i][4]["wait_ns"] if len(evs[i]) > 4 else 0
            h = max(h + dur - wait, q + c["ret_sync"])
        else:
            h += dur
        if api == "cudaEventRecord":  # the marker completes after the queue drains and after its own submission
            marker = max(q + EVENT_AFTER_DRAIN_NS, h - dur + EVENT_AFTER_RECORD_NS)
            stamps.append(max(q, h - dur + c["lag"].get("memset", 5000)))
        i += 1
    if window == "events":
        return stamps[-1] - stamps[0] if len(stamps) >= 2 else None
    return h + rec.get("tail_cpu_ns", 0)


def kernel_names(rec):
    return [e[3]["name"] for e in rec["events"] if e[3] and e[3]["type"] == "kernel"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", nargs="+", required=True, help="timelines to replay with their own GPU times")
    a = ap.parse_args()
    recs = load(a.check)
    c = constants(recs)
    print("constants:", json.dumps({k: ({x: round(y) for x, y in v.items()} if isinstance(v, dict) else round(v))
                                    for k, v in c.items()}))
    errs = []
    for r in recs:
        p = replay(r, c)
        errs.append((p / r["dur_ns"], r["file"], r["range"], r["dur_ns"]))
    rs = [e[0] for e in errs]
    print(f"{len(rs)} ranges: replay / trace median {statistics.median(rs):.3f}, "
          f"p10 {sorted(rs)[len(rs) // 10]:.3f}, p90 {sorted(rs)[9 * len(rs) // 10]:.3f}")
    for e in sorted(errs)[:5] + sorted(errs)[-5:]:
        print(f"   {e[0]:.3f} {e[1]} {e[2]} {e[3] / 1e3:.1f} us")


if __name__ == "__main__":
    main()
