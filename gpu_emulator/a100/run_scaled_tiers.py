#!/usr/bin/env python3
"""A100: the framework BaM ports at the scaled input tiers (benchmarks/bam/scaled_tiers_20261014.md), one process
at a time on one GPU.

Per tier and case (CASE_ORDER): generate the case's inputs and bundles in the toolchain container (dock.sh without
a GPU; the generators need numba, which needs glibc >= 2.27), then per variant and repeat run --mode=direct and
--mode=bam at SSD x1/x2/x4/x8 (run_ssd_scaling.py's Optane envelope) with a 4 GiB BaM cache, check the saved
passes bit for bit against the generator's references and delete the outputs; after the case, delete its inputs
and bundles (inputs shared by a group of cases after the group). Every run starts only when no other process uses
the GPU and is redone when another process appeared on the GPU during it. A file named PAUSE in the work
directory stops the campaign before its next step; --resume continues (finished runs are kept; the case being
run is generated again, and its images must hash as before).

    A100_GPU=1 nohup setsid gpu_emulator/a100/host.sh python3 gpu_emulator/a100/run_scaled_tiers.py \
        --gpu 1 --run scaled_tiers_20261026 \
        > ~/gids-a100/tmp/scaled_tiers_20261026.log 2>&1 < /dev/null &

Results: gpu_emulator/results/<run>/: logs/ (each step's output) and snapshot/ (manifest.json, the generator's
manifest entry per case in inputs/<tier>/<case>.json, one record per run in runs/<tier>/<case>.json). Inputs,
bundles and outputs go to --work (default ~/gids-a100/scaled/<run>).

--trace auto (a -DBW_PAGE_TRACE binary; benchmarks/bam/working_set_20261026.md): every BaM run records the page
trace with trace_plan.py's samples (4 KiB, 64 KiB, 2 MiB) and record buffer: every reference when the requests fit,
else the previous tier's exact request count times the campaign's direct-mode pass-time ratio (x1.5); a run whose
trace overflows is run again with the plan from its exact count. Traces go to results/<run>/traces/<tier>/<case>/
<variant>_x<factor>_r<rep>/ with a COMPLETE file; --analyze none leaves them to pull_traces.py (on the lab
machine), and the next run waits while they hold more than --trace-budget-gib.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import run_memory_resident as common
import trace_plan
from run_ssd_scaling import check_envelope, envelope

import bundle  # benchmarks/bam, on the path through run_memory_resident

ROOT, BENCH = common.ROOT, common.BENCH
GIB = 1 << 30
CACHE = 4 * GIB  # scaled.CACHE_BYTES
ORDERS = ((1, 2, 4, 8), (8, 4, 2, 1), (2, 8, 1, 4))  # factor order per repeat, as run_ssd_scaling.py
# Run order: groups of cases; a group's shared inputs (data/<tier>/shared) are deleted after it.
CASE_ORDER = {
    "tables": ["04_cudf_filter_gather", "05_cudf_join_gather", "09_cudf_groupby_agg", "12_cudf_sort",
               "13_cudf_strings", "14_cudf_csv_decode", "22_dataframe_query", "27_cudf_transform_rolling"],
    "vectors": ["01_cuvs_refine", "02_cuvs_ivf_flat", "03_cuvs_cagra", "08_cuvs_bruteforce_knn",
                "10_cuml_kmeans_assign", "11_faiss_ivfpq", "25_cuvs_ivf_build", "26_cuvs_quantize"],
    "graphs": ["15_cugraph_bfs", "16_cugraph_pagerank_cc", "17_cugraph_louvain_modularity",
               "28_cugraph_triangle_jaccard", "06_cugraph_sample_gather"],
    "media": ["07_nvcomp_decompress", "23_nvcomp_codecs", "24_dali_resize_normalize", "31_nvcomp_crc32"],
    "spatial": ["21_cuspatial_pip_join", "30_cuspatial_linestring_trajectory"],
    "ml": ["18_cuml_dbscan", "19_cuml_pca_scaler", "20_cuml_umap_knn_graph", "29_cuml_onehot_tfidf"],
}
SMALL_GUARD = 1 << 30  # disk the small tier (the fixture, 3.5 MiB at most) may need


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    print(f"{utc()} {msg}", flush=True)


class Paused(Exception):
    pass


def apps(uuid):
    """The compute processes on the GPU (pid, name, memory); a query failure raises, never reads as idle."""
    out = common.capture(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid,process_name,used_memory",
                          "--format=csv,noheader"])
    return [line.strip() for line in out.splitlines() if line.strip()]


class Watch(threading.Thread):
    """Samples the GPU while a run is in flight: peak memory and processes other than the run's own."""

    def __init__(self, uuid, pid, interval=2.0):
        super().__init__(daemon=True)
        self.uuid, self.pid, self.interval = uuid, pid, interval
        self.peak_mib, self.foreign, self.errors = 0, set(), 0
        self.halt = threading.Event()

    def run(self):
        while not self.halt.wait(self.interval):
            try:
                used = common.capture(["nvidia-smi", "-i", self.uuid, "--query-gpu=memory.used",
                                       "--format=csv,noheader,nounits"])
                self.peak_mib = max(self.peak_mib, int(used))
                for line in apps(self.uuid):
                    if int(line.split(",")[0]) != self.pid:
                        self.foreign.add(line)
            except Exception:  # noqa: BLE001 - a missed sample is counted, not fatal
                self.errors += 1

    def stop(self):
        self.halt.set()
        self.join()


class Campaign:
    def __init__(self, args):
        self.a = args
        self.uuid = common.capture(["nvidia-smi", "-i", args.gpu, "--query-gpu=uuid", "--format=csv,noheader"])
        self.out = ROOT / "gpu_emulator/results" / args.run
        self.snap = self.out / "snapshot"
        self.logs = self.out / "logs"
        self.work = Path(args.work or Path.home() / "gids-a100/scaled" / args.run).resolve()
        self.binary = (ROOT / args.binary).resolve()
        build = json.loads(Path(str(self.binary) + ".build.json").read_text())
        if common.sha(self.binary) != build["binary_sha256"]:
            raise RuntimeError("binary does not match its build record")
        stale = [n for n, d in build["sources"].items() if common.sha(BENCH / "bam" / n) != d]
        if stale:
            raise RuntimeError(f"built workload sources differ from the checkout: {stale}")
        config = json.loads((self.binary.parent / "build_config.json").read_text())
        if "bam_emu/patches/experiments/no_stats.patch" not in config["settings"]["BAM_PATCHES"].split():
            raise RuntimeError("use a no-stats build (BaM's range counters off), as the 2026-10-14 campaigns")
        self.build = {"binary": str(self.binary), "binary_sha256": build["binary_sha256"], "record": build,
                      "config": config}
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GPU_UBENCH_")}
        self.env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=self.uuid)
        self.storage_of = {}  # (tier, case, variant) -> storage bytes (the trace plan's page count)
        self.campaign = {}  # (tier, case, variant) -> the untraced campaign's direct pass ms and BaM x1 GPU peak
        if args.trace == "auto":
            if "experiments/page_trace.patch" not in config["settings"]["BAM_PATCHES"]:
                raise RuntimeError("--trace auto needs a -DBW_PAGE_TRACE build (BaM's page_trace.patch)")
            with open(ROOT / args.campaign_runs) as f:
                for r in csv.DictReader(f):
                    c = self.campaign.setdefault((r["tier"], r["case"], r["variant"]), {})
                    if r["rep"] == "1" and r["mode"] == "direct":
                        c["direct_ms"] = max(float(x) for x in r["pass_ms"].split(";"))
                    elif r["rep"] == "1" and r["mode"] == "bam" and r["factor"] == "1" and r["gpu_peak_mib"]:
                        c["peak_mib"] = int(r["gpu_peak_mib"])

    # -------------------------------------------------------------- bookkeeping
    def save_manifest(self):
        common.write(self.snap / "manifest.json", self.manifest)

    def event(self, kind, **info):
        self.manifest["events"].append({"utc": utc(), "event": kind, **info})
        self.save_manifest()

    def check_pause(self, now=False):
        """PAUSE stops at the next case; a PAUSE that says "now", before the next run (the case's inputs are then
        generated again on --resume)."""
        pause = self.work / "PAUSE"
        if pause.exists() and (not now or pause.read_text().strip() == "now"):
            raise Paused()

    def free_bytes(self):
        return shutil.disk_usage(self.work).free

    def need_disk(self, need, what):
        free = self.free_bytes()
        if free < need:
            raise RuntimeError(f"{what}: {free / GIB:.0f} GiB free on {self.work}, want {need / GIB:.0f}")

    def container(self, name, args):
        """benchmarks/.venv's python in the toolchain container, no GPU attached; output to logs/<name>.log."""
        env = {k: v for k, v in os.environ.items() if k not in ("A100_GPU", "A100_ALLOW_BUSY")}
        env.update(A100_CWD=str(ROOT), A100_CPUS=str(self.a.cpus), A100_MEM=self.a.mem,
                   A100_DOCKER_ARGS=f"-e BENCH_SCALED_ROOT={self.work / 'data'} -e NUMBA_NUM_THREADS={self.a.cpus}")
        cmd = [str(ROOT / "gpu_emulator/a100/dock.sh"), "benchmarks/.venv/bin/python", *map(str, args)]
        path = self.logs / f"{name}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        with path.open("w") as f:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"{name} failed with {proc.returncode}; see {path}")
        return time.monotonic() - start, path

    # -------------------------------------------------------------- inputs
    def plan(self, tiers):
        _, path = self.container("plan", ["benchmarks/scripts/scaled_inputs.py", *sum((["--tier", t] for t in tiers),
                                                                                       []), "--plan"])
        lines = [line for line in path.read_text().splitlines() if line.startswith("{")]
        return json.loads(lines[-1])

    def clean_case(self, tier, case):
        for d in (self.work / "bundles" / tier / case, self.work / "data" / tier / "generated" / case,
                  self.work / "data" / tier / "derived" / case):
            shutil.rmtree(d, ignore_errors=True)
        (self.work / "data" / tier / "config" / f"{case}.json").unlink(missing_ok=True)

    def clean_shared(self, tier):
        shutil.rmtree(self.work / "data" / tier / "shared", ignore_errors=True)

    def fixture_bundles(self, case):
        """The small tier: the correctness fixture's bundles (bundle.py on this host, as run_ubench.py), no
        generator; recorded in the generator manifest's shape."""
        start, variants = time.monotonic(), {}
        for variant in bundle.CASES[case]:
            b = bundle.build(case, variant)
            storage = {name: int(arr.nbytes) for name, arr in b.storage}
            meta = b.write(self.work / "bundles" / "small" / case / variant)
            variants[variant] = {"storage_bytes": storage, "storage_total": sum(storage.values()),
                                 "cache_ratio": round(sum(storage.values()) / CACHE, 6),
                                 "params": {k: v for k, v in b.params.items() if not k.startswith("storage.")},
                                 "image_bytes": meta["params"]["image_bytes"], "image_sha256": meta["image_sha256"]}
        return {"parameters": {"note": None, "fixture": True}, "variants": variants,
                "generate_s": round(time.monotonic() - start, 2)}

    def generate(self, tier, case, storage):
        self.check_pause()
        self.clean_case(tier, case)
        if tier == "small":
            entry = self.fixture_bundles(case)
            entry["generate_wall_s"] = entry["generate_s"]
            common.write(self.snap / "inputs" / tier / f"{case}.json", entry)
            return entry
        # the inputs, the image and the references, with room for the outputs
        self.need_disk(int(4 * storage) + 60 * GIB, f"generate {tier}/{case}")
        log(f"GENERATE {tier} {case} (~{storage / GIB:.1f} GiB of storage)")
        seconds, _ = self.container(f"generate_{tier}_{case}", [
            "benchmarks/scripts/scaled_inputs.py", "--tier", tier, "--cases", case,
            "--bundles", self.work / "bundles"])
        entry = json.loads((self.work / "data" / tier / "manifest.json").read_text())["cases"][case]
        entry["generate_wall_s"] = round(seconds, 1)
        target = self.snap / "inputs" / tier / f"{case}.json"
        if target.exists():  # a resumed case: deterministic generators must give the same images
            before = json.loads(target.read_text())
            for v, rec in before["variants"].items():
                if entry["variants"][v]["image_sha256"] != rec["image_sha256"]:
                    raise RuntimeError(f"{tier}/{case}/{v}: the regenerated image differs from the first one")
        common.write(target, entry)
        log(f"GENERATED {tier} {case} in {seconds:.0f}s: " + ", ".join(
            f"{v} {r['storage_total'] / GIB:.2f} GiB" for v, r in entry["variants"].items()))
        return entry

    # -------------------------------------------------------------- runs
    def save_passes(self, tier):
        """Passes whose outputs a run writes and the check reads: both ends where the outputs are small, the last
        (after the cache has turned over at large and xlarge) where they are GiBs."""
        last = self.a.passes - 1
        return [0, last] if tier in ("small", "tiny", "middle") else [last]

    def wait_idle(self):
        """Seconds waited until no compute process uses the GPU (PAUSE is honoured while waiting)."""
        start, said = time.monotonic(), False
        while True:
            self.check_pause(now=True)
            busy = apps(self.uuid)
            if not busy:
                try:
                    return time.monotonic() - start, common.gpu_state(self.uuid)
                except RuntimeError:  # taken between the two queries
                    busy = ["(appeared between queries)"]
            if not said:
                log(f"WAIT the GPU is in use: {busy}")
                self.event("wait", apps=busy)
                said = True
            time.sleep(30)

    # -------------------------------------------------------------- page traces
    def predict_refs(self, tier, case, variant):
        """Requests a pass of this run: the previous tier's exact count (this campaign's trace) times the untraced
        campaign's direct-mode pass-time ratio (the accesses without the SSD's waits), times 1.5; None before."""
        prev = {"large": "middle", "xlarge": "large"}.get(tier)
        path = self.snap / "runs" / str(prev) / f"{case}.json"
        if not prev or not path.exists():
            return None
        refs = [max(r["record"]["trace"]["refs"]) for r in json.loads(path.read_text())
                if r["variant"] == variant and r["status"] == "PASS" and "trace" in r.get("record", {})]
        if not refs:
            return None
        now, before = self.campaign.get((tier, case, variant), {}), self.campaign.get((prev, case, variant), {})
        ratio = now["direct_ms"] / before["direct_ms"] if "direct_ms" in now and "direct_ms" in before else 4.0
        return refs[-1] * ratio * 1.5

    def plan_trace(self, tier, case, variant, refs=None):
        """The run's samples and record buffer (trace_plan.py); refs: a known request count (an overflowed run)."""
        key = f"{tier}/{case}/{variant}"
        cap = self.a.trace_cap or trace_plan.cap_for(self.campaign.get((tier, case, variant), {}).get("peak_mib"))
        pages = self.storage_of.get((tier, case, variant), CACHE) // 4096
        if refs is None and key in self.a.trace_override:
            return {"bits": list(self.a.trace_override[key]), "cap": cap, "source": "override"}
        source = "exact" if refs is not None else "predicted"
        refs = refs if refs is not None else self.predict_refs(tier, case, variant)
        return {"bits": list(trace_plan.bits_for(refs, pages, cap)), "cap": cap, "refs": refs, "pages": pages,
                "source": source if refs is not None else "unknown: every reference"}

    def traces_bytes(self):
        return sum(f.stat().st_size for f in (self.out / "traces").rglob("*.bin")) if (self.out / "traces").exists() \
            else 0

    def wait_traces(self):
        """Holds the next traced run while the traces not yet pulled exceed --trace-budget-gib."""
        said = False
        while self.traces_bytes() > self.a.trace_budget_gib * GIB:
            self.check_pause(now=True)
            if not said:
                log(f"WAIT {self.traces_bytes() / GIB:.0f} GiB of traces wait to be pulled")
                said = True
            time.sleep(60)

    def run_once(self, tier, case, variant, mode, factor, rep):
        plan = self.plan_trace(tier, case, variant) if (self.a.trace == "auto" and mode == "bam") else None
        while True:
            rec = self.run_traced(tier, case, variant, mode, factor, rep, plan)
            tr = rec.get("record", {}).get("trace")
            if rec["status"] != "PASS" or not tr or max(tr["counts"]) <= tr["cap"]:
                return rec
            # the trace overflowed its buffer: plan again from the device's exact count and run again
            plan = self.plan_trace(tier, case, variant, refs=max(tr["refs"]) * 1.1)
            log(f"TRACE OVERFLOW {rec['name']}: {max(tr['counts'])} records, cap {tr['cap']}; again with bits "
                f"{plan['bits']}")
            self.event("trace_overflow", run=rec["name"], counts=tr["counts"], refs=tr["refs"], plan=plan)
            self.a.trace_override[f"{tier}/{case}/{variant}"] = plan["bits"]
            self.manifest.setdefault("trace_overrides", {})[f"{tier}/{case}/{variant}"] = plan["bits"]
            self.save_manifest()

    def run_traced(self, tier, case, variant, mode, factor, rep, plan=None):
        name = f"{tier}_{case}_{variant}_{mode}" + (f"_x{factor}" if mode == "bam" else "") + f"_r{rep}"
        bdir = self.work / "bundles" / tier / case / variant
        odir = self.work / "outputs" / name
        saved = self.save_passes(tier)
        cmd = [str(self.binary), f"--bundle={bdir}", f"--out={odir}", f"--mode={mode}", f"--passes={self.a.passes}",
               "--page=4096", f"--cache={CACHE}", "--queues=16", "--qdepth=1024", "--block=128", "--grid-sms=106",
               f"--timeout={self.a.pass_timeout}", "--save-passes=" + ",".join(map(str, saved))]
        target = envelope("optane", factor) if mode == "bam" else None
        if mode == "bam":
            cmd += ["--ssd=optane", "--emu-sms=2", f"--miops={target['miops_option']}",
                    f"--ps-per-byte={target['ps_per_byte']}"]
            if plan:  # a -DBW_PAGE_TRACE binary (bam/working_set_20261026.md)
                cmd += ["--trace-bits=" + ",".join(map(str, plan["bits"])),
                        "--trace-unit=" + ",".join(map(str, trace_plan.UNITS)), f"--trace-cap={plan['cap']}"]
        interruptions = []
        while True:
            waited, before = self.wait_idle()
            shutil.rmtree(odir, ignore_errors=True)
            odir.mkdir(parents=True)
            (self.logs / tier).mkdir(parents=True, exist_ok=True)
            out_log, err_log = self.logs / tier / f"{name}.out", self.logs / tier / f"{name}.err"
            start = time.monotonic()
            with out_log.open("w") as fo, err_log.open("w") as fe:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=self.env, stdout=fo, stderr=fe)
                watch = Watch(self.uuid, proc.pid)
                watch.start()
                try:
                    rc = proc.wait(timeout=self.a.passes * self.a.pass_timeout + 1800)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait()
                    rc = rc if rc else -9
                watch.stop()
            wall = time.monotonic() - start
            after = apps(self.uuid)
            if not watch.foreign and not after:
                break
            info = {"run": name, "foreign": sorted(watch.foreign), "after": after, "returncode": rc}
            interruptions.append(info)
            log(f"REDO {name}: another process used the GPU during the run: {info}")
            self.event("interrupted", **info)
        rec = {"tier": tier, "case": case, "variant": variant, "mode": mode, "factor": factor if mode == "bam" else None,
               "rep": rep, "name": name, "command": cmd, "returncode": rc, "wall_s": round(wall, 2),
               "waited_s": round(waited, 1), "gpu_peak_mib": watch.peak_mib, "gpu_samples_failed": watch.errors,
               "before": before, "interruptions": interruptions, "saved_passes": saved}
        if plan:
            rec["trace_plan"] = plan
        data = [json.loads(line[10:]) for line in out_log.read_text().splitlines() if line.startswith("BW_RECORD ")]
        if rc or len(data) != 1:
            rec.update(status="FAIL", error=f"returncode {rc}, {len(data)} records; see {err_log}")
            return rec
        record = data[0]
        if target is not None:
            check_envelope(record["emu"], target)
            rec["envelope"] = target
        t0 = time.monotonic()
        ok, checks = bundle.verify(bdir, odir, self.a.passes, saved=saved)
        rec.update(status="PASS" if ok else "FAIL", verify_s=round(time.monotonic() - t0, 1), verification=checks,
                   pass_ms=record["pass_ms"], record={k: v for k, v in record.items() if k != "range_counts"})
        tr = record.get("trace")
        if ok and tr and max(tr["counts"]) <= tr["cap"]:  # the page trace stays (results/<run>/traces)
            keep = self.out / "traces" / tier / case / f"{variant}_x{factor}_r{rep}"
            shutil.rmtree(keep, ignore_errors=True)
            keep.mkdir(parents=True)
            for f in odir.glob("pass*_trace.bin"):
                if f.name[4:-len("_trace.bin")].isdigit():  # not a workload output named *_trace
                    shutil.move(str(f), keep / f.name)
            shutil.copyfile(odir / "record.json", keep / "record.json")
            # pull_traces.py takes a directory once this is there
            common.write(keep / "COMPLETE", {"run": name, "utc": utc(),
                                             "files": {f.name: f.stat().st_size for f in keep.glob("*.bin")}})
            rec["trace_dir"] = str(keep.relative_to(self.out))
        if ok:  # the outputs go (an overflowed trace with them: the run is repeated)
            shutil.rmtree(odir)
        else:
            rec["error"] = f"outputs differ from the references; kept in {odir}"
        return rec

    def run_case(self, tier, case, variants, storage):
        path = self.snap / "runs" / tier / f"{case}.json"
        records = json.loads(path.read_text()) if path.exists() else []
        done = {(r["variant"], r["mode"], r["factor"], r["rep"]) for r in records if r["status"] == "PASS"}
        records = [r for r in records if r["status"] == "PASS"]  # a failed run is tried again on resume
        todo = []
        for variant in variants:
            for rep in range(1, self.a.repeats + 1):
                if "direct" in self.a.modes:
                    todo.append((variant, "direct", None, rep))
                if "bam" in self.a.modes:
                    todo += [(variant, "bam", f, rep) for f in ORDERS[(rep - 1) % len(ORDERS)] if f in self.a.factors]
        todo = [t for t in todo if t not in done]
        if not todo:
            log(f"KEEP {tier} {case}: all runs recorded")
            return records
        self.check_pause()
        self.generate(tier, case, storage)
        failed, first_rep_s, reduced = set(), {}, self.manifest.setdefault("reduced", {})
        for r in records:
            if r["rep"] == 1:
                first_rep_s[r["variant"]] = first_rep_s.get(r["variant"], 0.0) + r["wall_s"]
        for variant, mode, factor, rep in todo:
            if variant in failed:
                continue
            key = f"{tier}/{case}/{variant}"
            if rep > 1 and self.a.max_variant_s and first_rep_s.get(variant, 0.0) > self.a.max_variant_s:
                if key not in reduced:  # its other repetitions would take hours: the first one stands alone
                    reduced[key] = {"first_repetition_s": round(first_rep_s[variant]),
                                    "threshold_s": self.a.max_variant_s, "kept_repetitions": 1}
                    self.save_manifest()
                    log(f"LONG {key}: first repetition {first_rep_s[variant]:.0f}s > {self.a.max_variant_s}s, "
                        f"repetitions 2-{self.a.repeats} skipped")
                continue
            self.check_pause(now=True)
            traced = self.a.trace == "auto" and mode == "bam"
            if traced:
                self.wait_traces()
            # a traced run also keeps up to its record buffer a pass
            self.need_disk(int(1.5 * storage) + 30 * GIB + (self.a.passes * 8 * trace_plan.CAP_MAX if traced else 0),
                           f"run {tier}/{case}/{variant}")
            rec = self.run_once(tier, case, variant, mode, factor, rep)
            records.append(rec)
            common.write(path, records)
            if rep == 1:
                first_rep_s[variant] = first_rep_s.get(variant, 0.0) + rec["wall_s"]
            ms = ", ".join(f"{t:.1f}" for t in rec.get("pass_ms", []))
            log(f"{rec['status']} {rec['name']}: pass_ms [{ms}] wall {rec['wall_s']:.0f}s peak "
                f"{rec['gpu_peak_mib']} MiB" + (f" {rec['error']}" if rec["status"] != "PASS" else ""))
            if rec["status"] != "PASS":
                failed.add(variant)  # the variant's other runs are skipped; the campaign goes on
                self.manifest["failures"].append({"run": rec["name"], "error": rec.get("error")})
                self.save_manifest()
        if self.a.trace == "auto" and self.a.analyze == "server":
            self.analyze_traces(tier, case)
        self.clean_case(tier, case)
        return records

    def analyze_traces(self, tier, case):
        """The case's page traces through benchmarks/scripts/working_set.py (numba: in the container); a failure
        is recorded and the traces stay for another try."""
        dirs = sorted((self.out / "traces" / tier / case).glob("*"))
        target = self.snap / "working_set" / tier / f"{case}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.container(f"working_set_{tier}_{case}", ["benchmarks/scripts/working_set.py", *dirs, "--json", target])
            log(f"WORKING SET {tier} {case}: {target}")
        except RuntimeError as exc:
            log(f"WORKING SET FAILED {tier} {case}: {exc}")
            self.event("working_set_failed", tier=tier, case=case, error=str(exc))

    # -------------------------------------------------------------- campaign
    def main(self):
        a = self.a
        self.work.mkdir(parents=True, exist_ok=True)
        if (self.snap / "manifest.json").exists() and not a.resume:
            raise RuntimeError(f"{self.snap} exists: --resume to continue it")
        if a.resume:
            self.manifest = json.loads((self.snap / "manifest.json").read_text())
            if self.manifest["gpu_uuid"] != self.uuid or self.manifest["build"]["binary_sha256"] != \
                    self.build["binary_sha256"]:
                raise RuntimeError("resume needs the same GPU and binary")
            self.manifest["resumes"].append({"utc": utc(), "runner_sha256": common.sha(__file__)})
            for k, bits in self.manifest.get("trace_overrides", {}).items():  # plans from overflowed runs
                a.trace_override.setdefault(k, bits)
        else:
            self.manifest = {"run": a.run, "gpu_uuid": self.uuid, "build": self.build, "work": str(self.work),
                             "options": {k: v for k, v in vars(a).items() if k != "resume"},
                             "cache_bytes": CACHE, "orders": ORDERS,
                             "source_commit": common.capture(["git", "-C", ROOT, "rev-parse", "HEAD"]),
                             "source_status": common.capture(["git", "-C", ROOT, "status", "--porcelain", "--",
                                                              "benchmarks", "gpu_emulator/a100"]),
                             "runner_sha256": common.sha(__file__), "started_utc": utc(), "status": "RUNNING",
                             "tiers": {}, "events": [], "failures": [], "resumes": []}
        src = self.snap / "execution_sources" / f"start{len(self.manifest['resumes'])}"
        src.mkdir(parents=True, exist_ok=True)
        for f in (Path(__file__), ROOT / "benchmarks/scripts/scaled_inputs.py", ROOT / "benchmarks/bam/bundle.py"):
            shutil.copyfile(f, src / f.name)
        self.manifest["status"] = "RUNNING"
        self.save_manifest()
        try:
            scaled_tiers = [t for t in a.tiers if t != "small"]
            plan = self.plan(scaled_tiers) if scaled_tiers else {"generators": [], "variants": {}, "plans": {}}
            common.write(self.snap / "plan.json", plan)
            for tier in a.tiers:
                state = self.manifest["tiers"].setdefault(tier, {})
                for group, names in CASE_ORDER.items():
                    for case in names:
                        if case not in a.cases:
                            continue
                        if tier == "small":
                            variants, storage = bundle.CASES[case], SMALL_GUARD
                            sizes = SMALL_GUARD
                        elif case not in plan["generators"]:
                            state[case] = "no generator"
                            continue
                        elif not plan["variants"][case]:
                            state[case] = "no scaled tiers"
                            continue
                        else:
                            variants = plan["variants"][case]
                            sizes = plan["plans"][tier].get(case, {}).get("storage_bytes", 32 * GIB)
                            storage = max(sizes.values()) if isinstance(sizes, dict) else sizes
                        for v in variants:
                            self.storage_of[(tier, case, v)] = sizes.get(v, storage) if isinstance(sizes, dict) \
                                else sizes
                        state[case] = "running"
                        self.save_manifest()
                        records = self.run_case(tier, case, variants, storage)
                        bad = [r["name"] for r in records if r["status"] != "PASS"]
                        state[case] = "PASS" if not bad else f"FAIL ({len(bad)} runs)"
                        self.save_manifest()
                    self.clean_shared(tier)
            self.manifest["status"] = "PASS" if not self.manifest["failures"] else "FAIL"
        except Paused:
            self.manifest["status"] = "PAUSED"
            log("PAUSED (PAUSE file); --resume continues")
        except BaseException as exc:
            self.manifest.update(status="FAIL", error=repr(exc))
            raise
        finally:
            self.manifest["stopped_utc"] = utc()
            self.save_manifest()
        log(f"{self.manifest['status']} {self.snap}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", required=True, help="nvidia-smi index or UUID of the one GPU to use")
    p.add_argument("--run", required=True)
    p.add_argument("--tiers", default="middle,large,xlarge", help="small (the fixture), tiny, middle, large, xlarge")
    p.add_argument("--cases", default="all", help="comma list of cases or groups (" + ", ".join(CASE_ORDER) + ")")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--factors", default="1,2,4,8")
    p.add_argument("--passes", type=int, default=3, help="pass 0 cold, the rest warm")
    p.add_argument("--pass-timeout", type=int, default=3600, help="seconds per pass (bam_workloads --timeout)")
    p.add_argument("--binary", default="benchmarks/build_scaled_20261026/ubench/bam_workloads")
    p.add_argument("--work", default="", help="inputs, bundles and outputs (default ~/gids-a100/scaled/<run>)")
    p.add_argument("--cpus", type=int, default=16, help="the generation container's CPUs")
    p.add_argument("--mem", default="96g", help="the generation container's memory")
    p.add_argument("--max-variant-s", type=float, default=0,
                   help="a variant whose first repetition (all its modes and factors) took longer keeps that one only "
                        "(0: every repetition)")
    p.add_argument("--modes", default="direct,bam")
    p.add_argument("--trace", choices=("off", "auto"), default="off",
                   help="page traces of the BaM runs (a -DBW_PAGE_TRACE binary), samples by trace_plan.py")
    p.add_argument("--trace-override", default="",
                   help="tier/case/variant=b4:b64:b2M,... sampling bits instead of the plan; @file: a JSON object")
    p.add_argument("--trace-cap", type=int, default=0, help="trace records kept a pass (0: as GPU memory leaves)")
    p.add_argument("--trace-budget-gib", type=float, default=120,
                   help="traces not yet pulled (results/<run>/traces) that hold the next traced run")
    p.add_argument("--analyze", choices=("server", "none"), default="server",
                   help="the traces through working_set.py here after each case, or not (pull_traces.py)")
    p.add_argument("--campaign-runs", default="gpu_emulator/docs/data/scaled_tiers_20261026/runs.csv",
                   help="the untraced campaign's runs: direct pass times and BaM x1 GPU peaks per run")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    a.tiers = [t for t in a.tiers.split(",") if t]
    a.factors = [int(f) for f in a.factors.split(",") if f]
    a.modes = [m for m in a.modes.split(",") if m]
    if a.trace_override.startswith("@"):
        a.trace_override = json.loads(Path(a.trace_override[1:]).read_text())
    else:
        a.trace_override = {k: v for k, v in (kv.split("=") for kv in a.trace_override.split(",") if kv)}
    a.trace_override = {k: [int(b) for b in (v.split(":") if isinstance(v, str) else v)]
                        for k, v in a.trace_override.items()}
    if any(len(v) != len(trace_plan.UNITS) for v in a.trace_override.values()):
        p.error(f"--trace-override needs {len(trace_plan.UNITS)} sampling bits a run")
    if not a.modes or not set(a.modes) <= {"direct", "bam"}:
        p.error("--modes from direct,bam")
    names = [c for c in a.cases.split(",") if c]
    groups = {c for g in names if g in CASE_ORDER for c in CASE_ORDER[g]}
    every = {c for v in CASE_ORDER.values() for c in v}
    a.cases = sorted(every if "all" in names else groups | {c for c in names if c in every})
    unknown = [c for c in names if c not in every and c not in CASE_ORDER and c != "all"]
    if unknown or not a.cases:
        p.error(f"unknown cases {unknown}")
    if a.passes < 2 or a.repeats < 1 or not set(a.factors) <= {1, 2, 4, 8}:
        p.error("passes >= 2, repeats >= 1, factors from 1,2,4,8")
    if not set(a.tiers) <= set(bundle.TIERS):
        p.error(f"tiers from {', '.join(bundle.TIERS)}")
    Campaign(a).main()


if __name__ == "__main__":
    main()
