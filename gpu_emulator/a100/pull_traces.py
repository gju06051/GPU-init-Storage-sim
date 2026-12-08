#!/usr/bin/env python3
"""Lab machine: pull a running A100 campaign's page traces, analyze them here and free the server's disk
(benchmarks/bam/working_set_20261026.md; run_scaled_tiers.py --trace auto --analyze none).

Each trace directory the driver finished (results/<run>/traces/<tier>/<case>/<variant>_x<f>_r<rep>/ with its
COMPLETE file, on the server) is copied over ssh to the same path in this checkout and checked against COMPLETE's
file sizes; then its .bin files are deleted on the server. benchmarks/scripts/working_set.py analyzes it here,
--jobs at a time, into results/<run>/working_set/<tier>/<case>/<dir>.json; the local .bin files go afterwards
unless the tier is in --keep-tiers. Once the server's manifest has stopped and every directory is done, the run's
snapshot/ and logs/ are copied too and the puller ends. State: results/<run>/pull_state.json.

    nohup python3 gpu_emulator/a100/pull_traces.py --host my-gpu-host --remote-root ~/GPU-init-Storage-sim --run wss4_20261028 > /tmp/.../pull.log 2>&1 &
"""
import argparse
import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = re.compile(r"^pass\d+_trace\.bin$")
STRAY = re.compile(r"^pass\d+_[0-9A-Za-z_]+\.bin$")
REL = re.compile(r"^(small|tiny|middle|large|xlarge)/[0-9A-Za-z_]+/[0-9A-Za-z_]+$")


def log(msg):
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}", flush=True)


class Puller:
    def __init__(self, a):
        self.a = a
        self.remote = f"{a.remote_root.rstrip('/')}/gpu_emulator/results/{a.run}"
        self.local = ROOT / "gpu_emulator/results" / a.run
        self.state_path = self.local / "pull_state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else \
            {"pulled": {}, "analyzed": {}, "failed": {}}
        self.pool = ThreadPoolExecutor(max_workers=a.jobs)
        self.pending = {}
        self.lock = threading.Lock()  # the state and pending, shared with the analyses' callbacks

    def save(self):  # under self.lock
        self.local.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1) + "\n")
        tmp.replace(self.state_path)

    def ssh(self, cmd, **kw):
        return subprocess.run(["ssh", self.a.host, cmd], check=True, **kw)

    def remote_dirs(self):
        out = self.ssh(f"cd {self.remote}/traces 2>/dev/null && find . -mindepth 4 -maxdepth 4 -name COMPLETE || true",
                       capture_output=True, text=True).stdout
        return sorted(p[2:-len("/COMPLETE")] for p in out.split() if p.startswith("./"))

    def remote_status(self):
        out = self.ssh(f"cat {self.remote}/snapshot/manifest.json", capture_output=True, text=True).stdout
        return json.loads(out)["status"]

    def pull(self, rel):
        if not REL.match(rel):
            raise RuntimeError(f"unexpected trace directory {rel!r}")
        done = json.loads(self.ssh(f"cat {self.remote}/traces/{rel}/COMPLETE", capture_output=True,
                                   text=True).stdout)
        # a workload output named *_trace (louvain_level0's modularity_trace: pass<p>_modularity_trace.bin) came
        # along with the 374dbea driver's glob: it is not pulled, and goes with the traces on the server
        files = {f: n for f, n in done["files"].items() if BIN.match(f)}
        stray = sorted(f for f in done["files"] if f not in files)
        if not files or not all(STRAY.match(f) for f in stray):
            raise RuntimeError(f"{rel}: unexpected files {sorted(done['files'])}")
        dst = self.local / "traces" / rel
        dst.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        with subprocess.Popen(["ssh", self.a.host, f"cd {self.remote}/traces/{rel} && tar -cf - record.json COMPLETE "
                               + " ".join(sorted(files))], stdout=subprocess.PIPE) as src:
            subprocess.run(["tar", "-xf", "-", "-C", str(dst)], stdin=src.stdout, check=True)
            if src.wait():
                raise RuntimeError(f"{rel}: ssh tar failed")
        got = {f: (dst / f).stat().st_size for f in files if (dst / f).exists()}
        if got != files:
            raise RuntimeError(f"{rel}: copied sizes {got} differ from COMPLETE's {files}")
        seconds = time.monotonic() - start
        # the copy is complete and checked: the server's .bin files go (record.json and COMPLETE stay there)
        self.ssh(f"cd {self.remote}/traces/{rel} && rm -f -- " + " ".join(sorted(files) + stray) + " && touch PULLED")
        size = sum(files.values())
        log(f"PULLED {rel}: {size / 2**30:.2f} GiB in {seconds:.0f} s")
        with self.lock:
            self.state["pulled"][rel] = {"bytes": size, "seconds": round(seconds, 1), "run": done.get("run")}
            self.save()

    def elsewhere(self, rel):
        """An analysis of rel that is not this puller's (a puller restarted under a running one): "running", or
        "done" when its output is newer than the traces; None otherwise."""
        trace = self.local / "traces" / rel
        if subprocess.run(["pgrep", "-f", f"working_set.py {trace} "], capture_output=True).returncode == 0:
            return "running"
        tier, case, name = rel.split("/")
        out = self.local / "working_set" / tier / case / f"{name}.json"
        bins = list(trace.glob("pass*_trace.bin"))
        try:
            if out.exists() and bins and out.stat().st_mtime > max(b.stat().st_mtime for b in bins):
                json.loads(out.read_text())
                return "done"
        except (OSError, ValueError):
            pass
        return None

    def analyze(self, rel):
        tier, case, name = rel.split("/")
        out = self.local / "working_set" / tier / case / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        lg = out.with_suffix(".log")
        start = time.monotonic()
        with lg.open("w") as f:
            rc = subprocess.run(["nice", "-n", "10", self.a.python, str(ROOT / "benchmarks/scripts/working_set.py"),
                                 str(self.local / "traces" / rel), "--json", str(out),
                                 f"--max-records={self.a.max_records}"], stdout=f,
                                stderr=subprocess.STDOUT, cwd=ROOT).returncode
        return rel, rc, time.monotonic() - start

    def finish(self, fut):
        rel, rc, seconds = fut.result()
        with self.lock:
            self.pending.pop(rel, None)
            if rc:
                log(f"ANALYSIS FAILED {rel} (rc {rc}); traces kept")
                self.state["failed"][rel] = {"rc": rc}
            else:
                log(f"ANALYZED {rel} in {seconds:.0f} s")
                self.state["analyzed"][rel] = {"seconds": round(seconds, 1)}
                self.state["failed"].pop(rel, None)
                if rel.split("/")[0] not in self.a.keep_tiers:
                    for f in (self.local / "traces" / rel).glob("pass*_trace.bin"):
                        f.unlink()
            self.save()

    def copy_snapshot(self):
        for sub in ("snapshot", "logs"):
            with subprocess.Popen(["ssh", self.a.host, f"cd {self.remote} && tar -cf - {sub}"],
                                  stdout=subprocess.PIPE) as src:
                subprocess.run(["tar", "-xf", "-", "-C", str(self.local)], stdin=src.stdout, check=True)
        log(f"COPIED snapshot/ and logs/ to {self.local}")

    def submit(self):
        """Starts the analyses of the pulled directories (the ones an earlier puller finished are taken as done)."""
        with self.lock:
            new = [r for r in self.state["pulled"] if r not in self.state["analyzed"] and r not in self.pending
                   and r not in self.state["failed"]]
        for rel in list(new):
            other = self.elsewhere(rel)
            if other:
                new.remove(rel)
            if other == "done":
                log(f"ANALYZED {rel} (by an earlier puller)")
                with self.lock:
                    self.state["analyzed"][rel] = {"seconds": None}
                    if rel.split("/")[0] not in self.a.keep_tiers:
                        for f in (self.local / "traces" / rel).glob("pass*_trace.bin"):
                            f.unlink()
                    self.save()
        with self.lock:
            for rel in new:
                self.pending[rel] = None
        for rel in new:
            fut = self.pool.submit(self.analyze, rel)
            with self.lock:
                if rel in self.pending:
                    self.pending[rel] = fut
            fut.add_done_callback(self.finish)

    def main(self):
        log(f"pulling {self.a.host}:{self.remote} into {self.local}")
        stopped_seen = 0
        while True:
            self.submit()  # what is here already, before the next pulls
            try:
                status = self.remote_status()
                todo = [r for r in self.remote_dirs() if r not in self.state["pulled"]]
            except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
                log(f"ssh failed ({exc}); again in {self.a.poll} s")
                time.sleep(self.a.poll)
                continue
            for rel in todo:
                try:
                    self.pull(rel)
                    self.submit()
                except (subprocess.CalledProcessError, RuntimeError) as exc:
                    log(f"PULL FAILED {rel}: {exc}")  # tried again at the next look
            with self.lock:
                busy = bool(self.pending)
            if status != "RUNNING" and not todo:
                stopped_seen += 1
                if stopped_seen >= 2 and not busy:  # a second look: nothing arrived meanwhile
                    self.copy_snapshot()
                    log(f"DONE: campaign {status}, {len(self.state['analyzed'])} analyzed, "
                        f"{len(self.state['failed'])} failed")
                    return 0 if not self.state["failed"] else 1
            else:
                stopped_seen = 0
            time.sleep(self.a.poll)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--host", required=True, help="SSH destination for the A100 campaign")
    p.add_argument("--remote-root", default="~/GPU-init-Storage-sim", help="the server checkout that runs the campaign")
    p.add_argument("--python", default=str(ROOT / "benchmarks/.venv/bin/python"),
                   help="a python with numba for working_set.py")
    p.add_argument("--jobs", type=int, default=3, help="analyses at a time")
    p.add_argument("--max-records", type=int, default=7 * 10**8,
                   help="working_set.py --max-records: the middle tier's full traces stay exact (~50 GB a job)")
    p.add_argument("--keep-tiers", default="small,middle", help="tiers whose traces stay here after the analysis")
    p.add_argument("--poll", type=int, default=60, help="seconds between looks at the server")
    a = p.parse_args()
    a.keep_tiers = set(t for t in a.keep_tiers.split(",") if t)
    return Puller(a).main()


if __name__ == "__main__":
    sys.exit(main())
