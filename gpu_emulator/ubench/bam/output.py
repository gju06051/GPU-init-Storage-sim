"""BaM's program output -> metrics.

parse_output() keeps every run or pass the program prints in `runs` (cc and
bfs/sssp runs, cache iterations, pattern passes P0..P10, the scan/vector
"VA k" passes, readwrite steps) and derives headline numbers from them
(headline(): run 0, which is what the artifact references are too). Under
Nsight Compute's app-range replay the application runs once per pass;
split_replays() separates those runs and parse_last() parses the last.
"""
import re

N = r"([-+0-9.eE]+|[-+]?inf|nan)"
ERROR_RE = re.compile(r"GPUassert|Assert:|Unexpected error")
REPLAY_RE = re.compile(r"^==PROF== Connected to process.*$", re.M)

REQUIRED = {
    "block": ("miops", "elapsed_us"), "iodepth-block": ("miops", "elapsed_us"), "array": ("elapsed_us",),
    "cache": ("itr0_us", "itr1_us"), "pattern": ("p0_us", "p1_us"), "reduction": ("total_ms",),
    "scan": ("total_ms",), "vectoradd": ("total_ms",), "bfs": ("runs",), "sssp": ("runs",), "sssp_float": ("runs",),
    "cc": ("components", "total_ms"), "pagerank": ("total_ms",), "readwrite": ("time_us",),
}


def _f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def headline(bench, runs):
    """The scalar metrics of a bench from its runs (run 0 where there are several)."""
    m = {}
    if not runs:
        return m
    r0 = runs[0]
    if bench in ("block", "iodepth-block"):
        m.update(elapsed_us=runs[-1].get("elapsed_us"))
        if runs[-1].get("miops") is not None:
            m["miops"] = runs[-1]["miops"]
    elif bench == "array":
        m["elapsed_us"] = runs[-1].get("elapsed_us")
    elif bench == "cache":
        m.update({f"itr{r['itr']}_us": r["us"] for r in runs})
    elif bench == "pattern":
        m.update({f"p{r['pass']}_us": r["us"] for r in runs if r["pass"] < 2})
    elif bench in ("reduction", "scan", "vectoradd", "pagerank"):
        m["total_ms"] = r0.get("ms")
    elif bench in ("bfs", "sssp", "sssp_float"):
        m["ms"] = r0.get("ms")
    elif bench == "cc":
        m.update(components=r0.get("components"), total_ms=r0.get("ms"))
    elif bench == "readwrite":
        m["time_us"] = sum(r["us"] for r in runs if r.get("us") is not None)
    return {k: v for k, v in m.items() if v is not None}


def parse_runs(bench, text):
    runs = []
    if bench in ("block", "iodepth-block", "array"):
        rates = [_f(x) for x in re.findall(rf"Ops/sec:\s*{N}", text)]
        for i, (el, ops) in enumerate(re.findall(rf"Elapsed Time:\s*{N}\s+Number of (?:Read )?Ops:\s*(\d+)", text)):
            r = {"elapsed_us": _f(el), "ops": int(ops)}
            if bench != "array" and i < len(rates) and rates[i] is not None:
                r["miops"] = rates[i] / 1e6
            runs.append(r)
    elif bench == "cache":
        for itr, t, ops in re.findall(rf"Itr:(\d+) type: \d+ Elapsed Time:\s*{N}\s+Number of Read Ops:\s*(\d+)", text):
            runs.append({"itr": int(itr), "us": _f(t), "ops": int(ops)})
    elif bench == "pattern":
        for p, ios, iops in re.findall(rf"^P:(\d+) .*?ios:\s*(\d+)\s.*?IOPs:\s*{N}", text, re.M):
            x = _f(iops)
            runs.append({"pass": int(p), "ios": int(ios), "iops": x, "us": int(ios) / x * 1e6 if x else None})
    elif bench in ("reduction", "scan", "vectoradd"):
        for k, t in re.findall(rf"^VA (\d+) .*TotalTime\s*{N}\s*ms", text, re.M):
            runs.append({"run": int(k), "ms": _f(t)})
    elif bench in ("bfs", "sssp", "sssp_float"):
        pat = rf"^run\s+(\d+):\s+src\s+(\d+),\s+iteration\s+(\d+),\s+time\s+{N}\s*ms"
        for k, src, it, t in re.findall(pat, text, re.M):
            runs.append({"run": int(k), "src": int(src), "iterations": int(it), "ms": _f(t)})
    elif bench == "cc":
        pat = rf"^total cc iterations:\s*(\d+)\s*\ntotal components:\s*(\d+)\s*\ntotal time:\s*{N}\s*ms"
        for it, comp, t in re.findall(pat, text, re.M):
            runs.append({"run": len(runs), "iterations": int(it), "components": int(comp), "ms": _f(t)})
    elif bench == "pagerank":
        its = re.findall(r"pg iteration\s+(\d+)", text)
        for k, t in enumerate(re.findall(rf"^PageRank Graph:.*TotalTime\s*{N}\s*ms", text, re.M)):
            runs.append({"run": k, "ms": _f(t), "iterations": int(its[k]) if k < len(its) else None})
    elif bench == "readwrite":
        for rd, t in re.findall(rf"^(Read )?Completed:\s*[-+0-9.eE]+%\s+(?:Read )?Time:\s*{N}", text, re.M):
            runs.append({"step": len(runs), "read": bool(rd), "us": _f(t)})
    return runs


def parse_output(bench, text):
    """{runs, <headline>, bam_read_ios} of one application run's output."""
    runs = parse_runs(bench, text)
    m = {"runs": runs, **headline(bench, runs)}
    ios = [int(x) for x in re.findall(r"#READ IOs:\s*(\d+)", text)]
    if ios:
        m["bam_read_ios"] = ios
    return m


def split_replays(text):
    """The application runs of an ncu app-range replay (one per pass); [text] otherwise."""
    parts = REPLAY_RE.split(text)
    return parts[1:] if len(parts) > 2 else [text]


def parse_last(bench, text):
    """Metrics of the last application run; app_runs when there were several."""
    apps = split_replays(text)
    m = parse_output(bench, apps[-1])
    if len(apps) > 1:
        m["app_runs"] = len(apps)
    return m


def error_lines(text, limit=5):
    return [l.strip() for l in text.splitlines() if ERROR_RE.search(l)][:limit]


def missing_metrics(bench, m):
    return [k for k in REQUIRED.get(bench, ()) if (m.get(k) in (None, []) if k == "runs" else m.get(k) is None)]
