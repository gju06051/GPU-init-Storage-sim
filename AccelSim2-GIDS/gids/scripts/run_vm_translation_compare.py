#!/usr/bin/env python3
"""Same-input comparison of address-translation variants.

A variant is a simulator build plus configuration lines, for example the
baseline with translation on, or another build with its own options. Every workload runs under every variant, and all variants share:
- the workload binary and arguments, including the input data and seeds;
- the base GPU, cache and memory configuration;
- the page size and physical mapping (the baseline defaults unless a
  variant's lines change them).

A difference between two variants therefore comes only from their builds and
their own lines.

Workloads:
- probe: the synthetic cases of ``gids_vm_translation_probe``, with the
  probe's data pattern(s) given by ``--patterns``;
- app: representative kernels, sized so that one run takes minutes:
  - memory proxies of ``official_memory_proxy`` from the application
    manifest (gpu_benchmark/benchmarks/main/manifest.tsv);
  - compute-bound kernels of gpu_benchmark/benchmarks/prepare
    (``finance_monte_carlo``, ``sha256_batch``).

  They must be built with ``--cudart shared`` so that the simulator's
  runtime is used.

Each run is gated by:
- the invariant checker of the tree the variant's build came from
  (``gids/scripts/vm_translation_invariants.py`` next to the build);
- the workload's own result check. The probe verifies its output on the
  host. An app prints a result (an output sample, a price or a checksum),
  which must equal the one of the ``--vmoff`` variant.

A workload counts as translation-sensitive when the ``--reference``
variant's cycles exceed the ``--vmoff`` variant's by at least
``--sensitive-threshold`` (default 10 %).

Results are simulator self-consistency evidence, not hardware accuracy.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import run_vm_translation_validation as base
import vm_translation_invariants as local_inv

PREPARE_BIN = base.FRAMEWORK / "gpu_benchmark/benchmarks/prepare/bin"
_SAMPLE = r" sample=(\S+)$"

# name -> (binary in PREPARE_BIN, access pattern, arguments, printed result,
# description). The pattern is what the kernel does; the translation class
# reported is measured (--sensitive-threshold).
APP_WORKLOADS = {
    "dlrm_embedding": (
        "official_memory_proxy", "irregular",
        "--mode dlrm_embedding_fixed --bags 512 --lookups 32 --dim 64 --entries 1048576 --iters 1",
        _SAMPLE, "DLRM-v2 embedding bag: 512 bags of 32 random rows of a 256 MiB table"),
    "dlrm_sequence": (
        "official_memory_proxy", "irregular",
        "--mode dlrm_v3_sequence_gather --sequences 1024 --seq-len 64 --dim 32 --entries 1048576 --iters 1",
        _SAMPLE, "DLRM-v3 sequence gather: 1,024 sequences of 64 random rows of a 128 MiB table"),
    "gnn_feature_fetch": (
        "official_memory_proxy", "irregular",
        "--mode gnn_feature_fetch --edges 65536 --nodes 262144 --dim 64 --iters 1",
        _SAMPLE, "R-GAT feature fetch: 65,536 edges, each one random row of a 64 MiB feature table"),
    "stream_triad": (
        "official_memory_proxy", "streaming",
        "--mode coral_stream_triad --elements 4194304 --iters 1",
        _SAMPLE, "CORAL-2 RAJAPerf STREAM triad over three 16 MiB arrays"),
    "monte_carlo": (
        "finance_monte_carlo", "compute",
        "--paths 65536 --steps 16",
        r" price=(\S+ stderr=\S+)$", "Asian-option Monte Carlo: 65,536 paths of 16 steps"),
    "sha256": (
        "sha256_batch", "compute",
        "--messages 65536 --iters 1",
        r" checksum=(\S+)$", "SHA-256 of 65,536 generated messages"),
}

_NUM = re.compile(r"^(gpu_tot_sim_cycle|gpu_tot_sim_insn|L2_total_cache_accesses) = (\d+)$", re.M)
_STAT = re.compile(r"^(gpu_vm_[a-z0-9_]+) = (-?\d+(?:\.\d+)?)$", re.M)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_of(build: Path) -> Path:
    """AccelSim2-GIDS directory a build directory belongs to."""
    return build.resolve().parents[2].parent


def load_checker(build: Path):
    """Invariant checker of the tree the build came from (or the local one)."""
    path = tree_of(build) / "gids/scripts/vm_translation_invariants.py"
    if not path.is_file():
        return local_inv, str(Path(local_inv.__file__).resolve())
    name = "vm_inv_" + hashlib.sha1(str(path).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, str(path)


def git_state(tree: Path) -> dict:
    def run(*args):
        out = subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else None
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"head": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "tracked_changes": None if status is None else len(status.splitlines())}


def parse_variant(spec: str) -> dict:
    """NAME|BUILD_DIR|CONFIG LINES (';'-separated)."""
    parts = spec.split("|")
    if len(parts) != 3 or not parts[0] or not parts[1]:
        raise argparse.ArgumentTypeError(f"variant must be NAME|BUILD|LINES: {spec!r}")
    return {"name": parts[0], "build": Path(parts[1]).resolve(), "lines": parts[2]}


def workload_matrix(names: list[str], patterns: list[str]) -> dict:
    """name -> (binary, arguments, extra config lines, kind, result regex, description)."""
    out = {}
    for name in names:
        if name in APP_WORKLOADS:
            binary, cls, args, result, desc = APP_WORKLOADS[name]
            out[name] = (PREPARE_BIN / binary, args, "", "app/" + cls, result, desc)
            continue
        case = name.removeprefix("probe_")
        if case not in base.CASES_FULL:
            raise SystemExit(f"unknown workload {name}")
        args, lines = base.CASES_FULL[case]
        for pattern in patterns:
            suffix = "" if pattern == "random" else " --pattern " + pattern
            out[f"probe_{case}/{pattern}"] = (base.PROBE, args + suffix, lines, "probe", None,
                                              f"probe {case}, {pattern} data")
    return out


def run_one(variant: dict, checker, cfg_name: str, run_dir: Path, binary: Path, args: str,
            lines: str, result_re: str | None, timeout: int) -> dict:
    run_dir.mkdir(parents=True, exist_ok=False)
    source = base.CONFIGS[cfg_name]
    if source.is_dir():
        for item in source.iterdir():
            shutil.copy(item, run_dir / item.name)
    else:
        shutil.copy(source, run_dir / "gpgpusim.config")
    extra = [line for line in (variant["lines"] + ";" + lines).split(";") if line.strip()]
    if extra:
        with (run_dir / "gpgpusim.config").open("a") as out:
            out.write("\n" + "\n".join(extra) + "\n")
    cmd = (f"set +u; source {shlex.quote(str(base.GPGPU_ROOT / 'setup'))} >/dev/null; "
           f"export LD_LIBRARY_PATH={shlex.quote(str(variant['build']))}:${{LD_LIBRARY_PATH:-}}; "
           f"exec {shlex.quote(str(binary))} {args}")
    start = time.time()
    with (run_dir / "stdout.txt").open("w") as out, (run_dir / "stderr.txt").open("w") as err:
        try:
            code = subprocess.run(["bash", "-c", cmd], cwd=run_dir, stdout=out, stderr=err,
                                  timeout=timeout or None).returncode
        except subprocess.TimeoutExpired:
            code = "wall_timeout"
    text = (run_dir / "stdout.txt").read_text(errors="replace")
    nums = {k: int(v) for k, v in _NUM.findall(text)}
    stats: dict = {}
    for k, v in _STAT.findall(text):  # last value wins (statistics are cumulative)
        stats[k] = float(v) if "." in v else int(v)
    probe = base._PROBE.findall(text)
    result = re.findall(result_re, text, re.M) if result_re else []
    parsed = checker.parse(text)
    return {
        "dir": str(run_dir), "exit": code, "wall_seconds": round(time.time() - start, 1),
        "cycles": nums.get("gpu_tot_sim_cycle"), "insn": nums.get("gpu_tot_sim_insn"),
        "l2_accesses": nums.get("L2_total_cache_accesses"),
        "probe_status": probe[-1][1] if probe else None,
        "checksum": probe[-1][4] if probe else None,
        "result": result[-1] if result else None,
        "deadlock": "deadlock detected" in text,
        "stats": stats,
        "invariant_errors": checker.check(parsed) if parsed["stats"] else [],
    }


def gate(res: dict, vmoff_name: str | None) -> dict:
    """Per-run pass/fail with reasons."""
    out = {}
    for wl, per in res.items():
        ref_result = (per.get(vmoff_name) or {}).get("result") if vmoff_name else None
        for name, r in per.items():
            why = []
            if r["exit"] != 0 or r["deadlock"] or r["cycles"] is None:
                why.append(f"exit={r['exit']} deadlock={r['deadlock']}")
            if r["invariant_errors"]:
                why.append("invariants: " + "; ".join(r["invariant_errors"][:3]))
            if wl.startswith("probe_") and r["probe_status"] != "PASS":
                why.append(f"probe={r['probe_status']}")
            if not wl.startswith("probe_"):
                if r["result"] is None:
                    why.append("no printed result")
                elif ref_result is not None and r["result"] != ref_result:
                    why.append(f"result {r['result']} != {ref_result} (translation off)")
            out.setdefault(wl, {})[name] = why
    return out


def fmt_speedup(v, ref):
    if v is None:
        return "-"
    return f"{v} ({ref / v:.2f}x)" if ref else str(v)


def summary(meta: dict, res: dict, gates: dict) -> str:
    names = [v["name"] for v in meta["variants"]]
    ref, off = meta["reference"], meta["vmoff"]
    ok = all(not why for per in gates.values() for why in per.values())
    lines = [f"# Translation variant comparison ({meta['config']}): {'PASS' if ok else 'FAIL'}", "",
             "Evidence class: simulator self-consistency, not hardware accuracy.", "",
             "| Variant | Build (sha256) | Tree HEAD | Tracked changes | Lines |",
             "| --- | --- | --- | ---: | --- |"]
    for v in meta["variants"]:
        lines.append(f"| {v['name']} | `{v['sha256'][:16]}` | `{(v['git']['head'] or '?')[:7]}` "
                     f"({v['git']['branch']}) | {v['git']['tracked_changes']} | `{v['lines']}` |")
    lines += ["", "| Workload | Kind | "
              + (f"translation cost ({ref} / {off}) | " if off else "")
              + " | ".join(names) + " |",
              "| --- | --- | " + ("---: | " if off else "") + " | ".join("---:" for _ in names) + " |"]
    for wl in res:
        per = res[wl]
        r0 = (per.get(ref) or {}).get("cycles")
        row = [wl, meta["workloads"][wl]["kind"]]
        if off:
            c_off = (per.get(off) or {}).get("cycles")
            if r0 and c_off:
                cost = r0 / c_off
                cls = "sensitive" if cost >= 1 + meta["sensitive_threshold"] else "insensitive"
                row.append(f"{cost:.2f}x ({cls})")
            else:
                row.append("-")
        for n in names:
            c = (per.get(n) or {}).get("cycles")
            mark = "" if not gates[wl].get(n) else " **FAIL**"
            row.append(("-" if c is None else (str(c) if n in (ref, off) else fmt_speedup(c, r0))) + mark)
        lines.append("| " + " | ".join(row) + " |")
    fails = [(wl, n, why) for wl, per in gates.items() for n, why in per.items() if why]
    lines += ["", f"Runs: {sum(len(p) for p in res.values())}, failed gates: {len(fails)}"]
    for wl, n, why in fails:
        lines.append(f"- {wl} / {n}: {'; '.join(why)}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--variant", action="append", type=parse_variant, required=True,
                    help="NAME|BUILD_DIR|CONFIG LINES; repeat for every variant")
    ap.add_argument("--reference", help="variant speedups are relative to (default: first)")
    ap.add_argument("--vmoff", help="translation-off variant: translation cost and app result check")
    ap.add_argument("--config", choices=sorted(base.CONFIGS), default="sm90")
    ap.add_argument("--workloads", default="app,probe",
                    help="comma list of workload names, or the sets 'app' and 'probe' "
                         "(listed first, started first: apps run longest)")
    ap.add_argument("--patterns", default="random,linear", help="probe data patterns")
    ap.add_argument("--sensitive-threshold", type=float, default=0.10)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=0, help="per-run wall timeout, 0 = none")
    a = ap.parse_args(argv)

    names = []
    for item in a.workloads.split(","):
        if item == "probe":
            names += list(base.CASES_FULL)
        elif item == "app":
            names += list(APP_WORKLOADS)
        elif item:
            names.append(item)
    workloads = workload_matrix(names, [p for p in a.patterns.split(",") if p])
    variants = a.variant
    if len({v["name"] for v in variants}) != len(variants):
        raise SystemExit("variant names must be unique")
    ref = a.reference or variants[0]["name"]
    for v in variants:
        lib = v["build"] / "libcudart.so"
        if not lib.is_file():
            raise SystemExit(f"{v['name']}: no libcudart.so in {v['build']}")
        v["sha256"] = sha256(lib)
        v["tree"] = str(tree_of(v["build"]))
        v["git"] = git_state(tree_of(v["build"]))
        v["checker_module"], v["checker"] = load_checker(v["build"])

    a.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "config": a.config, "config_source": str(base.CONFIGS[a.config]),
        "reference": ref, "vmoff": a.vmoff, "sensitive_threshold": a.sensitive_threshold,
        "evidence_class": "SIMULATOR_SELF_CONSISTENCY_NOT_HARDWARE_ACCURACY",
        "binaries": {str(b): sha256(b) for b in sorted({w[0] for w in workloads.values()})
                     if b.is_file()},
        "variants": [{k: (str(val) if isinstance(val, Path) else val) for k, val in v.items()
                      if k != "checker_module"} for v in variants],
        "workloads": {wl: {"binary": str(b), "args": args, "lines": lines, "kind": kind,
                           "result_pattern": rr, "description": desc}
                      for wl, (b, args, lines, kind, rr, desc) in workloads.items()},
    }
    jobs = []
    for wl, (binary, args, lines, _, result_re, _) in workloads.items():
        if not binary.is_file():
            raise SystemExit(f"{wl}: missing binary {binary}")
        for v in variants:
            jobs.append((wl, v, binary, args, lines, result_re))
    res: dict = {wl: {} for wl in workloads}
    with futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        todo = {pool.submit(run_one, v, v["checker_module"], a.config,
                            a.out_dir / v["name"] / wl.replace("/", "_"), binary, args, lines,
                            result_re, a.timeout): (wl, v["name"])
                for wl, v, binary, args, lines, result_re in jobs}
        for fut in futures.as_completed(todo):
            wl, name = todo[fut]
            r = fut.result()
            res[wl][name] = r
            print(f"  {name:>18} {wl:<28} exit={r['exit']} cycles={r['cycles']} "
                  f"inv={'ok' if not r['invariant_errors'] else 'FAIL'}", flush=True)
    res = {wl: {v["name"]: res[wl][v["name"]] for v in variants} for wl in workloads}
    gates = gate(res, a.vmoff)
    report = dict(meta, runs=res, gates=gates)
    (a.out_dir / "report.json").write_text(json.dumps(report, indent=1))
    text = summary(meta, res, gates)
    (a.out_dir / "summary.md").write_text(text)
    ok = all(not why for per in gates.values() for why in per.values())
    print(("PASS: " if ok else "FAIL: ") + str(a.out_dir / "summary.md"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
