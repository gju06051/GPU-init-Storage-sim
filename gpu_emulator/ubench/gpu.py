"""GPU selection and state through nvidia-smi.

resolve_gpu() accepts an nvidia-smi index (PCI order), a PCI bus id
(00000000:41:00.0 or 41:00.0) or a UUID. Children see only that GPU
(child_env: CUDA_VISIBLE_DEVICES=<UUID>, CUDA_DEVICE_ORDER=PCI_BUS_ID), and
every nvidia-smi query here names it by bus id, so all scripts and queries
agree on the physical device whatever CUDA's default device order is.
"""
import csv
import dataclasses
import datetime
import io
import os

SMI_TIMEOUT = 30
BUSY_MIB = 300  # memory.used above this means someone else holds the GPU

STATE = (("sm_mhz", "clocks.sm"), ("mem_mhz", "clocks.mem"), ("throttle", "clocks_throttle_reasons.active"),
         ("power_w", "power.draw"), ("temp_c", "temperature.gpu"), ("pstate", "pstate"))


class GpuError(RuntimeError):
    pass


@dataclasses.dataclass
class Gpu:
    index: int
    uuid: str
    bus_id: str
    name: str
    memory_total_mib: int = None
    driver_version: str = ""
    resolved: bool = True  # False: a placeholder (dry run without nvidia-smi)

    def asdict(self):
        return dataclasses.asdict(self)


def smi(args, timeout=SMI_TIMEOUT):
    """stdout of nvidia-smi ARGS; GpuError if it is missing, fails or hangs."""
    from .runio import run_cmd  # runio imports this module
    r = run_cmd(["nvidia-smi"] + list(args), timeout=timeout, grace=2)
    if r["rc"] != 0 or r["timed_out"]:
        why = "timeout" if r["timed_out"] else f"rc={r['rc']}"
        msg = (r["stdout"] + r["stderr"]).strip().replace("\n", " ")
        raise GpuError(f"nvidia-smi {' '.join(args)}: {why}: {msg[-300:]}")
    return r["stdout"]


def _csv(text):
    return [[c.strip() for c in row] for row in csv.reader(io.StringIO(text)) if row and any(c.strip() for c in row)]


def query(fields, target=None):
    """--query-gpu FIELDS (for the GPU with index/bus id/UUID TARGET, or all): [{field: text}]."""
    args = (["-i", target] if target is not None else []) + [f"--query-gpu={','.join(fields)}",
                                                             "--format=csv,noheader,nounits"]
    return [dict(zip(fields, row)) for row in _csv(smi(args))]


def num(v):
    """nvidia-smi value -> int/float, None for [N/A], [Not Supported], ..."""
    try:
        f = float(str(v).split()[0])
    except (ValueError, IndexError):
        return None
    return int(f) if f.is_integer() else f


def bus_key(bus):
    """'00000000:41:00.0', '0000:41:00.0' (CUDA) and '41:00.0' -> '0000:41:00.0'."""
    parts = str(bus).strip().lower().split(":")
    if len(parts) < 2:
        return str(bus).strip().lower()
    dom = int(parts[0], 16) if len(parts) == 3 and parts[0] else 0
    return f"{dom:04x}:{parts[-2]}:{parts[-1]}"


def resolve_gpu(spec=None):
    """The GPU named by SPEC: nvidia-smi index, PCI bus id or UUID (default 0)."""
    spec = "0" if spec in (None, "") else str(spec).strip()
    rows = query(["index", "uuid", "pci.bus_id", "name", "memory.total", "driver_version"])
    if spec.isdigit():
        match = [r for r in rows if r["index"] == spec]
    elif spec.upper().startswith(("GPU-", "MIG-")):
        match = [r for r in rows if r["uuid"].lower().startswith(spec.lower())]
    elif ":" in spec:
        match = [r for r in rows if bus_key(r["pci.bus_id"]) == bus_key(spec)]
    else:
        raise GpuError(f"--gpu {spec}: want an nvidia-smi index, a PCI bus id (41:00.0) or a UUID (GPU-...)")
    if len(match) != 1:
        have = "; ".join(f"{r['index']}: {r['pci.bus_id']} {r['uuid']} {r['name']}" for r in rows)
        raise GpuError(f"--gpu {spec}: {'no' if not match else 'more than one'} matching GPU ({have})")
    r = match[0]
    return Gpu(int(r["index"]), r["uuid"], r["pci.bus_id"], r["name"], num(r["memory.total"]), r["driver_version"])


def placeholder(spec):
    """A stand-in for dry runs on a machine without a usable nvidia-smi."""
    s = "0" if spec in (None, "") else str(spec)
    return Gpu(int(s) if s.isdigit() else -1, s if not s.isdigit() else f"<GPU {s}>", s, "?", resolved=False)


def child_env(gpu, extra=None, base=None, inherit=False):
    """Environment of a child: only GPU visible; inherited GPU_UBENCH_*
    variables dropped unless INHERIT; then EXTRA."""
    env = dict(os.environ if base is None else base)
    if not inherit:
        for k in [k for k in env if k.startswith("GPU_UBENCH_")]:
            del env[k]
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu.uuid
    env.update({k: str(v) for k, v in (extra or {}).items()})
    return env


def processes(gpu):
    """Compute processes on the GPU: ['pid name MiB', ...]."""
    out = smi(["--query-compute-apps=pid,gpu_bus_id,process_name,used_memory", "--format=csv,noheader,nounits"])
    mine = bus_key(gpu.bus_id)
    return [f"{r[0]} {r[2]} ({r[3]} MiB)" for r in _csv(out) if len(r) >= 4 and bus_key(r[1]) == mine]


def busy(gpu, threshold_mib=BUSY_MIB):
    """Why the GPU is not free (empty: free): other compute processes, or
    memory in use, which also catches processes of other containers that the
    process list does not show."""
    why = []
    procs = processes(gpu)
    if procs:
        why.append("compute processes: " + "; ".join(procs))
    used = num(query(["memory.used"], gpu.bus_id)[0]["memory.used"])
    if used is not None and used > threshold_mib:
        why.append(f"{used} MiB of GPU memory in use (> {threshold_mib} MiB)")
    return why


def memory(gpu):
    """(free, total) bytes."""
    r = query(["memory.free", "memory.total"], gpu.bus_id)[0]
    return int(num(r["memory.free"]) or 0) << 20, int(num(r["memory.total"]) or 0) << 20


def state(gpu):
    """Clocks, throttle reasons, power, temperature and P-state now."""
    rec = {"time": datetime.datetime.now().isoformat(timespec="milliseconds")}
    fields = [f for _, f in STATE]
    try:
        try:
            r = query(fields, gpu.bus_id)[0]
        except GpuError:  # newer drivers renamed the throttle reasons
            fields = [f.replace("clocks_throttle_reasons", "clocks_event_reasons") for f in fields]
            r = query(fields, gpu.bus_id)[0]
    except (GpuError, IndexError) as e:
        rec["error"] = str(e)
        return rec
    for (key, _), f in zip(STATE, fields):
        rec[key] = r.get(f) if key in ("throttle", "pstate") else num(r.get(f))
    return rec


def mig_mode(gpu):
    try:
        return query(["mig.mode.current"], gpu.bus_id)[0]["mig.mode.current"]
    except (GpuError, IndexError, KeyError) as e:
        return f"unknown ({e})"


def lock_clocks(gpu, mhz):
    """nvidia-smi -lgc MHZ,MHZ (needs root). The result, never an exception."""
    try:
        out = smi(["-i", gpu.bus_id, "-lgc", f"{mhz},{mhz}"])
        return {"requested_mhz": mhz, "ok": True, "output": out.strip()[-300:]}
    except GpuError as e:
        return {"requested_mhz": mhz, "ok": False, "error": str(e)}


def reset_clocks(gpu):
    try:
        return {"ok": True, "output": smi(["-i", gpu.bus_id, "-rgc"]).strip()[-300:]}
    except GpuError as e:
        return {"ok": False, "error": str(e)}
