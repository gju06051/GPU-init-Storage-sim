"""Nsight Compute / Nsight Systems helpers for gpu_emulator.

Finds the tools, builds their command lines, and turns their reports into
plain records:
  ncu_rows(report)       one record per profiled kernel (or range): metrics
                         with units, launch attributes, NVTX range names
  nsys_summary(sqlite)   kernels by name, NVTX ranges, and the GPU-metric
                         samples averaged over every NVTX range and over the
                         instances of every non-emulator kernel
Used by profile.py; importable on its own (it puts gpu_emulator on sys.path for
ubench.runio).
"""
import csv
import glob
import io
import os
import re
import shutil
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS_DIR = os.path.join(HERE, "metrics")
if os.path.dirname(HERE) not in sys.path:
    sys.path.insert(0, os.path.dirname(HERE))
from ubench.gpu import bus_key  # noqa: E402
from ubench.runio import run_cmd  # noqa: E402

TOOL_TIMEOUT = 600  # tool queries and report exports

# Kernels of the emulator runtime (include/emu_ssd.cuh), not of the workload.
EMULATOR_KERNELS = ("emulator_kernel", "stop_kernel", "printf_setup_kernel")

_TOOL_GLOBS = {
    "ncu": ["/usr/local/cuda*/bin/ncu", "/usr/local/cuda*/nsight-compute-*/ncu", "/opt/nvidia/nsight-compute/*/ncu",
            "/opt/nvidia/hpc_sdk/Linux_x86_64/*/profilers/Nsight_Compute/ncu"],
    "nsys": ["/usr/local/cuda*/bin/nsys", "/usr/local/cuda*/nsight-systems-*/bin/nsys",
             "/opt/nvidia/nsight-systems/*/bin/nsys",
             "/opt/nvidia/hpc_sdk/Linux_x86_64/*/profilers/Nsight_Systems/bin/nsys"],
}


def tool_version(path):
    out = run_cmd([path, "--version"], timeout=60)["stdout"]
    m = re.search(r"(20\d\d)\.(\d+)\.(\d+)", out)
    return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)


def find_tools(name):
    """Every installed ncu/nsys, newest first: [(version, path)]."""
    paths = set()
    p = shutil.which(name)
    if p:
        paths.add(os.path.realpath(p))
    for pat in _TOOL_GLOBS[name]:
        paths.update(os.path.realpath(c) for c in glob.glob(pat))
    found = [(tool_version(c), c) for c in paths if os.access(c, os.X_OK)]
    return sorted(found, reverse=True)


def find_tool(name):
    """$NCU / $NSYS if set, else the newest installation. nsys 2023.3.3 (CUDA
    12.3) records all-zero SM metrics with driver 580; 2024.1.1 does not."""
    env = os.environ.get(name.upper())
    if env:
        return env, tool_version(env)
    found = find_tools(name)
    if not found:
        raise SystemExit(f"{name} not found (set ${name.upper()})")
    version, path = found[0]
    return path, version


def version_str(v):
    return ".".join(str(x) for x in v)


def metric_list(name):
    """metrics/<name>.txt (or a path): one metric per line, # comments."""
    path = name if (os.sep in name or name.endswith(".txt")) else os.path.join(METRICS_DIR, name + ".txt")
    out = []
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def metric_base(name):
    return name.split(".", 1)[0]


def query_metrics(ncu, chip):
    """Base metric names ncu knows for a chip (no device needed)."""
    out = run_cmd([ncu, "--query-metrics", "--chips", chip], timeout=TOOL_TIMEOUT)["stdout"]
    names = set()
    for line in out.splitlines():
        tok = line.split()
        if tok and "__" in tok[0]:
            names.add(tok[0])
    return names


def validate_metrics(ncu, metrics, chips):
    """{chip: [metrics whose base name the chip does not have]}."""
    return {chip: [m for m in metrics if metric_base(m) not in known]
            for chip in chips for known in [query_metrics(ncu, chip)]}


def default_metrics_set(gpu_name):
    """nsys --gpu-metrics-set for a GPU name."""
    n = gpu_name.upper()
    if any(k in n for k in ("A100", "A30", "A800")):
        return "ga100"
    if any(k in n for k in ("H100", "H200", "H800", "GH200")):
        return "gh100"
    if any(k in n for k in ("RTX 40", "L40", "L4", "ADA", "RTX 6000 ADA")):
        return "ad10x"
    if any(k in n for k in ("T4", "RTX 20", "TITAN RTX", "QUADRO RTX")):
        return "tu10x"
    return "ga10x"  # RTX 30xx, A40, A10, A6000, ...


# ----------------------------------------------------------------- Nsight Compute


def ncu_command(ncu, prog, export, *, metrics=None, sets=None, sections=None, kernel=None, replay="kernel",
                clock="base", cache="all", launch_count=None, import_source=False, nvtx_include=None):
    cmd = [ncu, "--force-overwrite", "--export", export, "--replay-mode", replay, "--clock-control", clock, "--nvtx"]
    for pattern in nvtx_include or []:
        cmd += ["--nvtx-include", pattern]
    if replay in ("kernel", "application"):
        cmd += ["--cache-control", cache]
    if sets:
        cmd += ["--set", sets]
    for s in sections or []:
        cmd += ["--section", s]
    if metrics:
        cmd += ["--metrics", ",".join(metrics)]
    if kernel:
        cmd += ["--kernel-name", kernel]
    if launch_count:
        cmd += ["--launch-count", str(launch_count)]
    if import_source:
        cmd += ["--import-source", "yes"]
    return cmd + list(prog)


def _num(v):
    """A CSV cell as a float; None for empty or non-numeric cells."""
    v = v.strip().replace(",", "")
    try:
        return float(v) if v else None
    except ValueError:
        return None


# Units ncu may print without --print-units base, as factors to the base unit.
_UNIT_SCALE = {"usecond": ("nsecond", 1e3), "msecond": ("nsecond", 1e6), "second": ("nsecond", 1e9),
               "Kbyte": ("byte", 1e3), "Mbyte": ("byte", 1e6), "Gbyte": ("byte", 1e9), "Tbyte": ("byte", 1e12),
               "KB": ("byte", 1e3), "MB": ("byte", 1e6), "GB": ("byte", 1e9),
               "Kbyte/second": ("byte/second", 1e3), "Mbyte/second": ("byte/second", 1e6),
               "Gbyte/second": ("byte/second", 1e9), "Tbyte/second": ("byte/second", 1e12),
               "Kcycle": ("cycle", 1e3), "Mcycle": ("cycle", 1e6), "Kinst": ("inst", 1e3), "Minst": ("inst", 1e6),
               "Ginst": ("inst", 1e9), "Ksector": ("sector", 1e3), "Msector": ("sector", 1e6),
               "Kcycle/second": ("cycle/second", 1e3), "Mcycle/second": ("cycle/second", 1e6),
               "Gcycle/second": ("cycle/second", 1e9), "cycle/nsecond": ("cycle/second", 1e9),
               "cycle/usecond": ("cycle/second", 1e6)}


_KEEP_ATTRS = ("device__attribute_display_name", "device__attribute_multiprocessor_count",
               "device__attribute_l2_cache_size", "device__attribute_l2s_count", "device__attribute_clock_rate",
               "device__attribute_memory_clock_rate", "device__attribute_max_threads_per_multiprocessor")


def _nvtx_names(cell):
    """'pid "<default domain>:a/b:none:none:none:none:none:none" ...' -> ['a/b', ...]:
    fields are Domain:Range:PL_Type:PL_Value:CLR_Type:Color:Msg_Type:Msg."""
    names = []
    for q in re.findall(r'"([^"]*)"', cell):
        parts = q.split(":")
        names.append(":".join(parts[1:-6]) if len(parts) >= 8 else (parts[1] if len(parts) > 1 else q))
    return names


def parse_ncu_raw(text):
    """ncu --page raw --csv: header row, unit row, one row per kernel/range.
    Numbers go to metrics (in base units: the unit row is respected), text
    cells (display name, cache configuration, ...) to attrs."""
    lines = [l for l in text.splitlines() if l.startswith('"')]
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    if len(rows) < 3:
        return []
    hdr, units = rows[0], rows[1]
    col = {h: i for i, h in enumerate(hdr)}
    nvtx_cols = [i for i, h in enumerate(hdr) if "Push/Pop" in h or "Start/Stop" in h]
    out = []
    for r in rows[2:]:
        rec = {"id": int(r[col["ID"]]), "kernel": r[col["Kernel Name"]], "nvtx": [], "metrics": {}, "units": {},
               "attrs": {}}
        for i in nvtx_cols:
            rec["nvtx"] += _nvtx_names(r[i])
        for h, i in col.items():
            if "__" not in h or i >= len(r) or (h.startswith("device__attribute_") and h not in _KEEP_ATTRS):
                continue
            v, unit = _num(r[i]), units[i] if i < len(units) else ""
            if v is None:
                if r[i].strip() and r[i].strip().lower() != "n/a":
                    rec["attrs"][h] = r[i].strip()
                continue
            if unit in _UNIT_SCALE:
                unit, scale = _UNIT_SCALE[unit]
                v *= scale
            rec["metrics"][h] = v
            if unit:
                rec["units"][h] = unit
        out.append(rec)
    return out


def ncu_rows(ncu, report):
    p = run_cmd([ncu, "-i", report, "--page", "raw", "--csv", "--print-units", "base"], timeout=TOOL_TIMEOUT)
    if p["rc"] != 0 or p["timed_out"]:
        raise RuntimeError(f"ncu -i {report}: rc={p['rc']} {p['stderr'][-500:]}")
    return parse_ncu_raw(p["stdout"])


# ----------------------------------------------------------------- Nsight Systems


def nsys_metrics_flag(nsys, version=None, help_text=None):
    """--gpu-metrics-devices (newer nsys) or --gpu-metrics-device (2024.1 and
    older): what `nsys profile --help` offers, else by version."""
    if help_text is None and nsys:
        help_text = run_cmd([nsys, "profile", "--help"], timeout=60)["stdout"]
    if help_text and "--gpu-metrics-device" in help_text:
        return "--gpu-metrics-devices" if "--gpu-metrics-devices" in help_text else "--gpu-metrics-device"
    return "--gpu-metrics-devices" if (version or (0,)) >= (2024, 2, 0) else "--gpu-metrics-device"


def nsys_gpu_index(nsys, bus_id, metrics_flag="--gpu-metrics-device"):
    """nsys's own number for the GPU on PCI bus BUS_ID, or None if its device
    list has no such GPU. nsys does not number GPUs like nvidia-smi: on the
    shared A100 server it lists 0000:e1:00.0 as 2 and 0000:c1:00.0 as 3, the
    reverse of nvidia-smi, so nvidia-smi's index would sample another user's GPU."""
    r = run_cmd([nsys, "profile", f"{metrics_flag}=help"], timeout=120)
    for line in (r["stdout"] + "\n" + r["stderr"]).splitlines():
        m = re.match(r"\s*(\d+):.*PCI\[([0-9A-Fa-f:.]+)\]", line)
        if m and bus_key(m.group(2)) == bus_key(bus_id):
            return int(m.group(1))
    return None


def nsys_command(nsys, prog, out, *, gpu_index=None, metrics_set=None, freq=20000, trace="cuda,nvtx",
                 metrics_flag="--gpu-metrics-device"):
    cmd = [nsys, "profile", "--trace", trace, "--force-overwrite=true", "-o", out]
    if gpu_index is not None:
        cmd += [f"{metrics_flag}={gpu_index}", f"--gpu-metrics-set={metrics_set}", f"--gpu-metrics-frequency={freq}"]
    return cmd + list(prog)


def nsys_export(nsys, report):
    base = report[:-len(".nsys-rep")] if report.endswith(".nsys-rep") else report
    out = base + ".sqlite"
    p = run_cmd([nsys, "export", "--type", "sqlite", "--force-overwrite=true", "-o", out, report], timeout=TOOL_TIMEOUT)
    if p["rc"] != 0 or p["timed_out"] or not os.path.exists(out):
        raise RuntimeError(f"nsys export {report}: rc={p['rc']} {p['stderr'][-500:]}")
    return out


def _tables(c):
    return {r[0] for r in c.execute("select name from sqlite_master where type='table'")}


def nsys_summary(sqlite_path, emulator_kernels=EMULATOR_KERNELS, max_nvtx=200, max_instances=8):
    """Kernels, NVTX ranges and GPU metrics of an exported nsys report.

    windows: every NVTX range instance (up to max_nvtx) and, per
    non-emulator kernel name, the union of its instances plus, when there
    are at most max_instances, each instance (name#i: BaM's cache program
    runs Itr0 and Itr1 as the same kernel); for each window the mean of every
    GPU metric over the samples inside. sanity flags GPU metrics that stay
    idle while a workload kernel runs.
    """
    c = sqlite3.connect(sqlite_path)
    tabs = _tables(c)
    strings = dict(c.execute("select id, value from StringIds")) if "StringIds" in tabs else {}
    res = {"kernels": {}, "nvtx": [], "windows": [], "gpu_metrics": [], "sanity": {}}

    kernels = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tabs:
        for a, b, n, gx, bx, dev in c.execute("select start, end, shortName, gridX, blockX, deviceId "
                                               "from CUPTI_ACTIVITY_KIND_KERNEL order by start"):
            kernels.append({"start": a, "end": b, "name": strings.get(n, str(n)), "grid": gx, "block": bx,
                            "device": dev})
    t0 = min((k["start"] for k in kernels), default=0)
    for k in kernels:
        s = res["kernels"].setdefault(k["name"], {"count": 0, "total_ms": 0.0, "max_ms": 0.0,
                                                  "emulator": k["name"] in emulator_kernels})
        d = (k["end"] - k["start"]) / 1e6
        s["count"] += 1
        s["total_ms"] += d
        s["max_ms"] = max(s["max_ms"], d)
    for s in res["kernels"].values():
        s["mean_ms"] = s["total_ms"] / s["count"]

    nvtx = []
    if "NVTX_EVENTS" in tabs:
        for a, b, text, tid in c.execute("select start, end, text, textId from NVTX_EVENTS "
                                          "where end is not null and end > start order by start"):
            nvtx.append({"name": text if text is not None else strings.get(tid, ""), "start": a, "end": b})
    res["nvtx"] = [{"name": n["name"], "start_ms": (n["start"] - t0) / 1e6, "dur_ms": (n["end"] - n["start"]) / 1e6}
                   for n in nvtx[:max_nvtx]]

    if "GPU_METRICS" not in tabs or "TARGET_INFO_GPU_METRICS" not in tabs:
        return res
    names = {(t, m): n for t, m, n in c.execute("select typeId, metricId, metricName from TARGET_INFO_GPU_METRICS")}
    res["gpu_metrics"] = sorted(set(names.values()))
    c.execute("create index if not exists gpu_metrics_ts on GPU_METRICS(timestamp)")
    c.execute("create temp table win(id integer, a integer, b integer)")
    windows = []
    for n in nvtx[:max_nvtx]:
        windows.append({"kind": "nvtx", "name": n["name"], "spans": [(n["start"], n["end"])]})
    by_name = {}
    for k in kernels:
        if k["name"] not in emulator_kernels:
            by_name.setdefault(k["name"], []).append((k["start"], k["end"]))
    for name, spans in by_name.items():
        windows.append({"kind": "kernel", "name": name, "spans": spans})
        if 1 < len(spans) <= max_instances:
            for i, sp in enumerate(spans):
                windows.append({"kind": "kernel_instance", "name": f"{name}#{i}", "spans": [sp]})
    for i, w in enumerate(windows):
        c.executemany("insert into win values (?, ?, ?)", [(i, a, b) for a, b in w["spans"]])
    agg = {}
    for wid, t, m, avg, n in c.execute(
            "select w.id, g.typeId, g.metricId, avg(g.value), count(*) from GPU_METRICS g "
            "join win w on g.timestamp between w.a and w.b group by w.id, g.typeId, g.metricId"):
        agg.setdefault(wid, {})[names.get((t, m), f"{t}:{m}")] = (avg, n)
    for i, w in enumerate(windows):
        dur = sum(b - a for a, b in w["spans"]) / 1e6
        vals = agg.get(i, {})
        res["windows"].append({"kind": w["kind"], "name": w["name"], "instances": len(w["spans"]),
                               "start_ms": (w["spans"][0][0] - t0) / 1e6, "dur_ms": dur,
                               "samples": max((n for _, n in vals.values()), default=0),
                               "metrics": {k: v for k, (v, _) in sorted(vals.items())}})
    # Sanity: SM Active during the longest workload kernel window.
    kw = [w for w in res["windows"] if w["kind"] == "kernel" and w["samples"] > 0]
    if kw:
        w = max(kw, key=lambda x: x["dur_ms"])
        sm = next((v for k, v in w["metrics"].items() if k.startswith("SM Active")), None)
        res["sanity"] = {"window": w["name"], "dur_ms": w["dur_ms"], "sm_active_pct": sm,
                         "ok": sm is not None and (sm > 1.0 or w["dur_ms"] < 1.0)}
        if not res["sanity"]["ok"]:
            res["sanity"]["warning"] = ("GPU metrics show an idle GPU while a workload kernel runs: wrong "
                                        "--gpu-metrics-device(s), or an nsys too old for the driver (2023.3.3 with "
                                        "driver 580 records zeros); use a newer nsys ($NSYS)")
    return res
