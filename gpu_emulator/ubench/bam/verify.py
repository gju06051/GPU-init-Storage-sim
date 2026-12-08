"""Verdicts of BaM rows.

VERIFIED      ran cleanly and passed a result check
RAN           ran cleanly; this row has no result check
FAIL          non-zero exit, timeout, error output (BaM's cuda_err_chk prints
              GPUassert and carries on), a required metric missing, an emulator
              that completed no command or fewer than BaM's READ IOs, or a
              failed result check
NOT_RUNNABLE  decided before running: inputs missing, too little memory, or
              readwrite_read without a readwrite_write that passed in the run

Result checks: bfs iterations and cc components against the CPU reference
(suite rows) or the artifact log at the same run index (artifact rows), the
image readwrite_write saved, readwrite_read's read-back, and vectoradd's
flushed C = A + B.
"""
import json
import os
import struct

from . import output
from .inputs import EMOGI_HEADER
from .plan import num

EXIT = {1: "data check failed", 2: "error", 3: "timeout or abort (the emulator failed to start or stop)"}


def run_errors(bench, r, metrics, reports):
    """Errors of a finished run (R: runio.run_cmd result), before result checks."""
    errors = []
    if r["timed_out"]:
        errors.append(f"timeout after {r['wall_s']:.0f} s")
    elif r["rc"] != 0:
        errors.append(f"exit {r['rc']}" + (f" ({EXIT[r['rc']]})" if r["rc"] in EXIT else ""))
    bad = output.error_lines(r["stdout"] + "\n" + r["stderr"])
    if bad:
        errors.append("error output: " + " | ".join(bad))
    missing = output.missing_metrics(bench, metrics)
    if missing:
        errors.append("no " + ", ".join(missing) + " in the output")
    if not reports:
        errors.append("no emulator report")
    else:
        done = sum((x.get("emu") or {}).get("completed") or 0 for x in reports)
        reads = sum(metrics.get("bam_read_ios") or [])
        if done == 0:
            errors.append("the emulator completed no command")
        elif done < reads:
            errors.append(f"the emulator completed {done} commands, fewer than BaM's {reads} READ IOs")
    return errors


def image_files(spec):
    """Region files of a saved image spec '<off>=<file>:0;...', in region order."""
    return [item.split("=", 1)[1].rsplit(":", 1)[0] for item in (spec or "").split(";") if "=" in item]


def _read(path, n=None):
    with open(path, "rb") as f:
        return f.read() if n is None else f.read(n)


def result_checks(row, p, metrics, *, rw_input=None, saved_image=None, image_save=None):
    """[{check, ok, detail}] of the row's result checks (a check that cannot be
    evaluated fails with the reason)."""
    bench, vals, runs = row["bench"], p["vals"], metrics.get("runs") or []
    out = []

    def check(name, fn):
        try:
            ok, detail = fn()
        except (OSError, ValueError, KeyError, struct.error) as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        out.append({"check": name, "ok": bool(ok), "detail": detail})

    if bench == "bfs" and row.get("ref"):
        def bfs_ref():
            ref = json.load(open(row["ref"]))["bfs"]
            want, src = int(ref["levels"]) + 1, int(ref["source"])
            got = [r["iterations"] for r in runs if r.get("src") == src]
            return bool(got) and all(x == want for x in got), f"iterations {got}, reference levels + 1 = {want} (src {src})"
        check("bfs iterations = CPU reference", bfs_ref)
    if bench == "cc" and row.get("ref"):
        def cc_ref():
            want = int(json.load(open(row["ref"]))["cc"]["component_count"])
            got = [r.get("components") for r in runs]
            return bool(got) and all(x == want for x in got), f"components {got}, reference {want}"
        check("cc components = CPU reference", cc_ref)
    art = row.get("artifact") or {}
    if bench in ("bfs", "cc") and art.get("runs"):
        key = "iterations" if bench == "bfs" else "components"

        def vs_artifact():
            pairs = list(zip(runs, art["runs"]))
            ok = bool(pairs) and all(a.get(key) == b.get(key) and a.get("src") == b.get("src") for a, b in pairs)
            return ok, f"{key} {[a.get(key) for a, _ in pairs]}, artifact log {[b.get(key) for _, b in pairs]}"
        check(f"{key} = artifact log, run by run", vs_artifact)
    if bench == "readwrite" and num(vals.get("access_type")) == 1:
        def written():
            files = image_files(saved_image)
            if not files:
                return False, "the emulator report has no saved image"
            want = _read(rw_input)
            return _read(files[0], len(want)) == want, f"{os.path.basename(files[0])} against the written file"
        check("saved image = written file", written)
    if bench == "readwrite" and num(vals.get("access_type")) == 0:
        def readback():
            want, nvme = _read(rw_input), rw_input + ".nvme"
            return _read(nvme)[:len(want)] == want, f"{os.path.basename(nvme)} against the file readwrite_write wrote"
        check("read-back = written file", readback)
    if bench == "vectoradd":
        def c_is_a_plus_b():
            n = num(vals.get("n_elems"), 1048576)
            c = struct.unpack(f"<{n}Q", _read(f"{image_save}.r2", 8 * n))
            a = struct.unpack(f"<{n}Q", _read(vals["input_a"] + ".dst")[EMOGI_HEADER:EMOGI_HEADER + 8 * n])
            b = struct.unpack(f"<{n}Q", _read(vals["input_b"] + ".dst")[EMOGI_HEADER:EMOGI_HEADER + 8 * n])
            bad = sum(1 for i in range(n) if c[i] != (a[i] + b[i]) & 0xffffffffffffffff)
            return bad == 0, f"{bad} of {n} elements of C differ from A + B"
        check("C = A + B (flushed output region)", c_is_a_plus_b)
    return out


def verdict(errors, checks):
    if errors or any(not c["ok"] for c in checks):
        return "FAIL"
    return "VERIFIED" if checks else "RAN"
